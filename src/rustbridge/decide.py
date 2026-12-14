"""Evidence-backed migration verdict per task: fixed cases + fuzzing + parity-gated benchmark at several sizes."""
import math
import re
from pathlib import Path

from .eval import benchmark, environment, verify
from .fuzz import fuzz
from .integrity import DEFAULT_SUITE
from .runner import DEFAULT_TIMEOUT

RULES_VERSION = "verdict-rules/4"
RULES = (
    "REJECT if the candidate fails any public case or fuzz example, or crashes, times out, raises or disagrees with the reference on a benchmark "
    "workload (correctness is a gate, not a score).",
    "Gates are per task: a task is timed when it passes its own public cases and fuzzing, whatever the suite's other tasks do (verdict-rules/3 timed "
    "nothing when any task failed a public case). NO_TIMING if a correct task could not be timed.",
    "Timing evidence: each implementation is timed in several rounds (fresh processes with process isolation); a speed ratio is a ratio of median "
    "call times with a 95% hierarchical-bootstrap interval. A ratio is conclusive when its whole interval lies on one side of `min_gain`.",
    "Per size: KEEP_PYTHON if the candidate's speedup over the Python reference is conclusively below `min_gain`.",
    "Per size: PREFER_<baseline> if the candidate's advantage over a verified baseline (e.g. Numba) is conclusively below `min_gain`: similar or "
    "better speed without a Rust build. The fastest such baseline is named.",
    "Per size: MIGRATE_<candidate> if the candidate is conclusively at least `min_gain` times faster than the Python reference and every verified "
    "baseline. The label names the candidate (`--label`); verdict-rules/2 called this MIGRATE_RUST.",
    "Per size: INSUFFICIENT_EVIDENCE if an interval that decides the verdict contains `min_gain` (vs Python, or vs a baseline when none is "
    "conclusively within `min_gain`): treat as a tie, or rerun with more rounds.",
    "Baselines are gated per task: a baseline counts for a task only if it passes that task's public cases, fuzzing and workload parity.",
    "Final verdict: REJECT if any size rejects; the per-size verdict when all sizes agree; INSUFFICIENT_EVIDENCE when the conclusive sizes agree "
    "and the others are inconclusive; otherwise DEPENDS_ON_SIZE (never a single favourable size).",
    "CONTRACT_ERROR if the Python reference itself contradicts the declared contract (fix the contract or the reference first).",
    "Cold start and peak memory are reported, not scored. When the warm verdict is PREFER_<baseline> or INSUFFICIENT_EVIDENCE and the candidate's "
    "cold start (import + first call in a fresh process) is at least `min_gain` times faster than that baseline's, the reason says so.",
)
OUTCOMES = ("REJECT", "NO_TIMING", "KEEP_PYTHON", "PREFER_BASELINE", "MIGRATE", "INSUFFICIENT_EVIDENCE", "DEPENDS_ON_SIZE", "CONTRACT_ERROR")


def _label(name: str) -> str:
    return Path(name).stem if name.endswith(".py") else name


def _tag(name: str) -> str:
    return re.sub(r"\W+", "_", _label(name)).strip("_").upper() or "CANDIDATE"


def outcome(verdict_label: str) -> str:
    """The rule a verdict label came from (stable across candidate and baseline names)."""
    if verdict_label.startswith("PREFER_"):
        return "PREFER_BASELINE"
    if verdict_label.startswith("MIGRATE_"):
        return "MIGRATE"
    return verdict_label


def _interval(point: float, ci) -> tuple[float, float, float]:
    lo, hi = ci if ci else (point, point)
    return point, lo, hi


def _fmt(point: float, lo: float, hi: float) -> str:
    return f"{point:.2f}x" if lo == hi == point else f"{point:.2f}x (95% CI {lo:.2f}-{hi:.2f})"


def _cold_total(stats: dict | None) -> float | None:
    cold = (stats or {}).get("cold") or {}
    if cold.get("import_ms") is None or cold.get("first_call_ms") is None:
        return None
    return cold["import_ms"] + cold["first_call_ms"]


def _cold_note(entry: dict, baseline: str | None, min_gain: float) -> str:
    if not baseline:
        return ""
    cand, base = _cold_total(entry.get("candidate")), _cold_total(entry["baselines"][baseline].get("stats"))
    if cand is None or base is None or cand <= 0 or base / cand < min_gain:
        return ""
    return (f"; cold start (import + first call, fresh process): candidate {cand:.1f} ms vs {_label(baseline)} {base:.1f} ms "
            f"({base / cand:.0f}x), which matters for short-lived processes")


def verdict(correct: bool, why_not: str, entry: dict | None, min_gain: float, no_timing: str = "", label: str = "RUST") -> tuple[str, str]:
    """Verdict for one task at one benchmark size (rules in RULES). Entries without intervals use point estimates."""
    if not correct:
        return "REJECT", why_not
    if entry is None:
        return "NO_TIMING", no_timing or "correct, but no benchmark workload for this task"
    if entry.get("status") == "failed":
        return "REJECT", f"benchmark: {entry['failure']}"
    py_ms, cand_ms = entry["python_median_ms"], entry["candidate_median_ms"]
    vs_py = _interval(py_ms / cand_ms, entry.get("speedup_ci95"))
    if vs_py[2] < min_gain:
        return "KEEP_PYTHON", f"candidate is {_fmt(*vs_py)} the Python reference (needs >= {min_gain}x)"
    if vs_py[1] < min_gain:
        return "INSUFFICIENT_EVIDENCE", f"candidate vs Python {_fmt(*vs_py)} straddles the {min_gain}x threshold"
    timed = {name: b for name, b in entry["baselines"].items() if b.get("status") == "ok"}
    if not timed:
        return f"MIGRATE_{label}", f"candidate is {_fmt(*vs_py)} Python; no verified baseline for this task"
    vs = {name: _interval(b["median_ms"] / cand_ms, b.get("candidate_advantage_ci95")) for name, b in timed.items()}
    within = [name for name, v in vs.items() if v[2] < min_gain]
    if within:
        best = min(within, key=lambda n: timed[n]["median_ms"])
        base = _label(best)
        return f"PREFER_{_tag(best)}", (f"{base} is within {min_gain}x of the candidate (candidate/{base} speed {_fmt(*vs[best])}); "
                                         f"candidate is {_fmt(*vs_py)} Python" + _cold_note(entry, best, min_gain))
    unsure = [name for name, v in vs.items() if v[1] < min_gain]
    if unsure:
        name = min(unsure, key=lambda n: vs[n][0])
        return "INSUFFICIENT_EVIDENCE", (f"candidate vs {_label(name)} {_fmt(*vs[name])} straddles the {min_gain}x threshold; "
                                         f"candidate is {_fmt(*vs_py)} Python" + _cold_note(entry, name, min_gain))
    best = min(timed, key=lambda n: timed[n]["median_ms"])
    return f"MIGRATE_{label}", f"candidate is {_fmt(*vs_py)} Python and {_fmt(*vs[best])} the best baseline ({_label(best)})"


def combine(per_size: list[dict]) -> tuple[str, str]:
    labels = [p["verdict"] for p in per_size]
    detail = "; ".join(f"{p['size']}: {p['verdict']}" for p in per_size)
    if "REJECT" in labels:
        return "REJECT", next(p["reason"] for p in per_size if p["verdict"] == "REJECT")
    if len(set(labels)) == 1:
        return labels[0], per_size[-1]["reason"]
    conclusive = {v for v in labels if v != "INSUFFICIENT_EVIDENCE"}
    if len(conclusive) == 1 and "INSUFFICIENT_EVIDENCE" in labels:
        return "INSUFFICIENT_EVIDENCE", "inconclusive at some sizes: " + detail
    return "DEPENDS_ON_SIZE", detail


def decide(root: Path, candidate: str, suite: str = DEFAULT_SUITE, protocol: str = "list", baselines: tuple[str, ...] = (), examples: int = 200,
           rows: int = 1024, cols: int = 16, repeats: int = 15, min_gain: float = 1.5, sizes: tuple[tuple[int, int], ...] | None = None, *,
           rounds: int = 5, warmups: int = 3, isolation: str = "inprocess", timeout: float = DEFAULT_TIMEOUT, cold_runs: int = 1,
           label: str | None = None) -> dict:
    if not (isinstance(min_gain, (int, float)) and math.isfinite(min_gain) and min_gain >= 1.0):
        raise ValueError("min_gain must be a finite number >= 1.0")
    tag = _tag(label or candidate)
    sizes = tuple(sizes or ((rows, cols),))
    fixed = verify(root, candidate, suite=suite, isolation=isolation, timeout=timeout)
    fuzzed = fuzz(root, candidate, suite=suite, examples=examples, protocol=protocol, isolation=isolation, timeout=timeout)
    timings: list[tuple[str, dict | None, str]] = []
    # Only tasks that pass their own public cases and fuzzing are timed; a failed task is rejected anyway.
    failed_tasks = {r["task"] for r in fixed["results"] if not r["passed"]}
    ok_tasks = tuple(r["task"] for r in fuzzed["results"] if r["passed"] and r["task"] not in failed_tasks)
    # Baselines must clear the same gates as the candidate (public cases, then fuzzing), per task, before they can
    # influence that task's verdict. A baseline wrong on one task still counts for the others.
    exclusions: dict[str, dict[str, str]] = {}
    for name in baselines:
        failed = {r["task"]: f"failed public case {r['id']}: {r['reason']}" for r in verify(root, name, suite=suite, isolation=isolation, timeout=timeout)["results"] if not r["passed"]}
        report = fuzz(root, name, suite=suite, examples=examples, protocol="ndarray", isolation=isolation, timeout=timeout)
        for r in report["results"]:
            if not r["passed"]:
                failed.setdefault(r["task"], "failed fuzzing: " + (r.get("counterexample") or {}).get("reason", r.get("reason", "failed")))
        exclusions[name] = failed
    for r, c in sizes:
        size_label = f"{r}x{c}"
        if not ok_tasks:
            timings.append((size_label, None, ""))
            continue
        try:
            timings.append((size_label, benchmark(root, candidate, r, c, repeats, suite, protocol, tuple(baselines), ok_tasks, rounds=rounds, warmups=warmups,
                                                  isolation=isolation, timeout=timeout, cold_runs=cold_runs, baseline_exclusions=exclusions,
                                                  verify_first=False), ""))
        except ValueError as exc:
            timings.append((size_label, None, str(exc)))
    tasks = sorted({r["task"] for r in fixed["results"]}, key=[r["task"] for r in fuzzed["results"]].index)
    decisions = []
    for task in tasks:
        cases = [r for r in fixed["results"] if r["task"] == task]
        fz = next(r for r in fuzzed["results"] if r["task"] == task)
        failed_cases = [f"{r['id']}: {r['reason']}" for r in cases if not r["passed"]]
        why_not = "; ".join(failed_cases[:3])
        if not fz["passed"]:
            why_not = (why_not + "; " if why_not else "") + f"fuzz: {fz.get('counterexample', {}).get('reason', fz.get('reason', 'failed'))}"
        per_size = []
        for size_label, timing, error in timings:
            entry = next((e for e in timing["results"] if e["task"] == task), None) if timing else None
            v, reason = verdict(not why_not, why_not, entry, min_gain, error, tag)
            per_size.append({"size": size_label, "verdict": v, "outcome": outcome(v), "reason": reason, "timing": entry})
        final, reason = combine(per_size)
        if fz.get("contract_mismatch"):
            final, reason = "CONTRACT_ERROR", fz["counterexample"]["reason"]
        decisions.append({
            "task": task,
            "verdict": final,
            "outcome": outcome(final),
            "reason": reason,
            "public_cases": f"{sum(r['passed'] for r in cases)}/{len(cases)}",
            "fuzz": f"{'pass' if fz['passed'] else 'FAIL'} ({fz['examples']} examples)",
            "counterexample": fz.get("counterexample"),
            **({"note": fz["note"]} if "note" in fz else {}),
            "by_size": per_size,
        })
    first = next((t for _, t, _ in timings if t), None)
    excluded = {name: "; ".join(f"{t}: {why}" for t, why in failed.items()) for name, failed in exclusions.items() if failed}
    counts: dict[str, int] = {}
    for d in decisions:
        counts[d["outcome"]] = counts.get(d["outcome"], 0) + 1
    return {
        "suite": suite,
        "candidate": candidate,
        "label": tag,
        "protocol": protocol,
        "isolation": isolation,
        "baselines": list(baselines),
        "sizes": [f"{r}x{c}" for r, c in sizes],
        "rules_version": RULES_VERSION,
        "rules": list(RULES),
        "min_gain": min_gain,
        "summary": counts,
        "decisions": decisions,
        "benchmark_measurement": first["measurement"] if first else None,
        "excluded_baselines": excluded,
        "environment": environment(),
        "corpus_hashes": fixed["corpus_hashes"],
    }


def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if value < 10 else f"{value:.1f}"


def _mb(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _speed(timing: dict | None) -> str:
    if not timing or timing.get("status") == "failed" or timing.get("speedup") is None:
        return "-"
    ci = timing.get("speedup_ci95")
    return f"{timing['speedup']:.2f}x" + (f" [{ci[0]:.2f}-{ci[1]:.2f}]" if ci else "")


def to_markdown(report: dict) -> str:
    names = report["baselines"]
    env = report["environment"]
    lines = [
        f"# RustBridge migration report: `{report['candidate']}` on `{report['suite']}`",
        "",
        f"Protocol `{report['protocol']}` | isolation `{report.get('isolation', 'inprocess')}` | rules `{report['rules_version']}` | min gain {report['min_gain']}x | "
        f"sizes {', '.join(report['sizes'])} | Python {env['python'].split()[0]} | NumPy {env['numpy']} | {env['platform']}",
        "",
        "## Verdicts",
        "",
        "Speedup = Python time / candidate time, with the 95% bootstrap interval in brackets.",
        "",
        "| Task | Public cases | Fuzz | " + " | ".join(f"vs Python @ {s}" for s in report["sizes"]) + " | Verdict |",
        "|" + "---|" * (4 + len(report["sizes"])),
    ]
    for d in report["decisions"]:
        lines.append(f"| {d['task']} | {d['public_cases']} | {d['fuzz']} | " + " | ".join(_speed(p["timing"]) for p in d["by_size"]) + f" | **{d['verdict']}** |")
    lines += ["", "## Reasons", ""] + [f"- `{d['task']}`: {d['reason']}" for d in report["decisions"]]
    for i, size in enumerate(report["sizes"]):
        head = ["Task", "Workload", "Python ms"] + [f"{_label(n)} ms" for n in names] + ["Candidate ms"] + [f"candidate/{_label(n)}" for n in names] + ["Verdict at this size"]
        lines += ["", f"## Warm timings at {size}", "", "Medians of all timed calls; brackets: 95% interval of the ratio.", "",
                  "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for d in report["decisions"]:
            p = d["by_size"][i]
            t = p["timing"] or {}
            bases = [(t.get("baselines", {}).get(n) or {}) for n in names]
            adv = [f"{b['candidate_advantage']:.2f}x [{b['candidate_advantage_ci95'][0]:.2f}-{b['candidate_advantage_ci95'][1]:.2f}]"
                   if b.get("candidate_advantage") is not None else (b.get("status") or "-")[:40] for b in bases]
            lines.append("| " + " | ".join([d["task"], t.get("size") or "-", _ms(t.get("python_median_ms"))] + [_ms(b.get("median_ms")) for b in bases]
                                           + [_ms(t.get("candidate_median_ms"))] + adv + [p["verdict"]]) + " |")
        rows = []
        for d in report["decisions"]:
            t = d["by_size"][i]["timing"] or {}
            impls = [("Python", t.get("python"))] + [(_label(n), ((t.get("baselines") or {}).get(n) or {}).get("stats")) for n in names] + [("candidate", t.get("candidate"))]
            for who, s in impls:
                cold = (s or {}).get("cold")
                if cold:
                    rows.append(f"| {d['task']} | {who} | {_ms(cold['import_ms'])} | {_ms(cold['first_call_ms'])} | {_ms(s['median_ms'])} | "
                                f"{_mb(cold['cold_peak_mb'])} | {_mb(cold['warm_peak_mb'])} |")
        if rows:
            lines += ["", f"### Cold start and memory at {size}", "",
                      "Fresh process, empty Numba cache. Import = loading the module (NumPy already loaded); first call includes JIT compilation; "
                      "peak MB = peak RSS increase during the first (cold) and the second (warm) call.", "",
                      "| Task | Implementation | Import ms | First call ms | Warm median ms | Cold call peak MB | Warm call peak MB |", "|---|---|---|---|---|---|---|"] + rows
    failures = [d for d in report["decisions"] if d.get("counterexample")]
    if failures:
        lines += ["", "## Minimal counterexamples (shrunk by Hypothesis)", ""]
        for d in failures:
            c = d["counterexample"]
            note = " (not shrunk: crash or timeout)" if c.get("shrunk") is False else ""
            args = dict(zip(c["arg_names"], c["args"])) if "arg_names" in c else c["args"]
            lines.append(f"- `{d['task']}` ({c.get('phase', '')} inputs{note}): {c['reason']}; args = `{str(args)[:400]}`")
            if "note" in d:
                lines.append(f"  - {d['note']}")
    if report["excluded_baselines"]:
        lines += ["", "## Excluded baselines", ""] + [f"- `{k}`: {v}" for k, v in report["excluded_baselines"].items()]
    lines += ["", "## Method", "", f"- Timing: {report['benchmark_measurement'] or 'not run'}", f"- Rules (`{report['rules_version']}`):"] + [f"  - {r}" for r in report["rules"]]
    lines += ["- Fixed cases are public, not held out. Fuzzing is evidence on the sampled domain, not a proof of equivalence.",
              "- Warm timings exclude JIT compilation and the Rust build; cold-start figures include JIT compilation but not the Rust build.",
              "- Process isolation protects the harness from crashes and hangs; it is not a security sandbox."]
    return "\n".join(lines) + "\n"
