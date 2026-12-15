import importlib
import importlib.util
import json
import platform
import shutil
import sys
import tempfile
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import contract as contract_suite
from . import pipeline, stats
from .integrity import DEFAULT_SUITE, check, suite_info
from .runner import DEFAULT_TIMEOUT, MIN_SAMPLE_MS, Isolated, WorkerFailure, adapt, open_target  # noqa: F401 - adapt re-exported
from .workloads import describe, workloads

PROTOCOLS = ("list", "ndarray")


def _load_file(path: Path, module_name: str, local_imports: bool = False):
    """Import a file as `module_name`; with `local_imports`, its folder is importable (like `python file.py`)."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered like a normal import so tools that look modules up by name (e.g. Numba's cache) work.
    sys.modules[module_name] = module
    folder = str(Path(path).resolve().parent)
    added = local_imports and folder not in sys.path
    if added:
        sys.path.insert(0, folder)
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    finally:
        if added:
            sys.path.remove(folder)
    return module


def load_reference(root: Path, suite: str = DEFAULT_SUITE):
    if contract_suite.is_contract(suite):
        c = contract_suite.kind(suite).load_for(root, suite)
        module = _load_file(c.reference, "rustbridge_contract_reference_" + "".join(ch if ch.isalnum() else "_" for ch in c.name), local_imports=True)
        return _bound(module, root, suite)
    name = "rustbridge_public_reference_" + suite.replace("-", "_")
    return _load_file(root / suite_info(suite)["dir"] / "reference.py", name)


def _bound(module, root: Path, suite: str):
    """Pipeline suites add a `chain` task: the module's own steps composed."""
    if not pipeline.is_pipeline(suite):
        return module
    return pipeline.bind(module, pipeline.load_for(root, suite))


def load_candidate(name: str, root: Path, suite: str = DEFAULT_SUITE):
    """`reference` (harness smoke test), a path to a .py file, or an importable module name."""
    if name == "reference":
        return load_reference(root, suite)
    return _bound(_import_candidate(name), root, suite)


def _import_candidate(name: str):
    if name.endswith(".py"):
        path = Path(name)
        if not path.is_file():
            raise ImportError(f"candidate file not found: {name}")
        path = path.resolve()
        # Load under the file's natural module name when free (or already this file): tools that cache by
        # module name, such as Numba's on-disk cache, then agree with a normal `import` of the same file.
        existing = sys.modules.get(path.stem)
        if existing is None or Path(getattr(existing, "__file__", "") or "").resolve() == path:
            return existing if existing is not None else _load_file(path, path.stem)
        return _load_file(path, "rustbridge_candidate_" + path.stem)
    return importlib.import_module(name)


def load_corpus(root: Path, suite: str = DEFAULT_SUITE):
    hashes = check(root, suite)
    if contract_suite.is_contract(suite):
        suites = contract_suite.kind(suite)
        c = suites.load_for(root, suite)
        return suites.tolerances(c), suites.load_cases(c), hashes
    base = root / suite_info(suite)["dir"]
    contracts = json.loads((base / "contracts.json").read_text())
    cases = json.loads((base / "cases.json").read_text())["cases"]
    return {t["id"]: t for t in contracts["tasks"]}, cases, hashes


def compare(actual, expected, contract: dict) -> tuple[bool, str, float | None]:
    """Shape, finiteness and tolerance check; with `outputs` > 1 in the contract, per output of a tuple.

    Pipeline suites add: `dtypes` (the output's dtype, checked on arrays; "text" for lists of strings or None),
    `allow_nan` (NaN must be at exactly the same positions) and `exact_integers` (no tolerance on integers).
    """
    outputs = int(contract.get("outputs", 1))
    dtypes = contract.get("dtypes") or [None] * outputs
    if outputs > 1:
        if not isinstance(actual, (tuple, list)) or len(actual) != outputs:
            return False, f"expected a tuple of {outputs} outputs", None
        if not isinstance(expected, (tuple, list)) or len(expected) != outputs:
            return False, f"reference did not return {outputs} outputs", None
        worst = 0.0
        for i, (a, b) in enumerate(zip(actual, expected)):
            ok, reason, error = compare(a, b, {**contract, "outputs": 1, "dtypes": [dtypes[i]]})
            if not ok:
                return False, f"output {i}: {reason}", error
            worst = max(worst, error or 0.0)
        return True, "pass", worst
    if dtypes[0] == "text":
        return _compare_text(actual, expected)
    try:
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape:
            return False, f"shape mismatch: {a.shape} != {b.shape}", None
        if dtypes[0] and isinstance(actual, (np.ndarray, np.generic)) and a.dtype != np.dtype(dtypes[0]):
            return False, f"dtype mismatch: expected {dtypes[0]}, got {a.dtype}", None
        if dtypes[0] == "bool" and a.dtype.kind == b.dtype.kind == "b":
            ok = bool(np.array_equal(a, b))
            return ok, "pass" if ok else "numeric mismatch", 0.0 if ok else 1.0
        if contract.get("allow_nan") and a.dtype.kind == b.dtype.kind == "f":
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                return False, "missing values (NaN) at different positions", None
            a, b = np.where(np.isnan(a), 0.0, a), np.where(np.isnan(b), 0.0, b)
        if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            return False, "non-numeric or non-finite output", None
        if b.dtype.kind in "iu":
            if a.dtype.kind == "f":
                return False, f"expected an integer output, got {a.dtype}", None
            if contract.get("exact_integers") or (contract["atol"] == 0 and contract["rtol"] == 0):  # exact, without a lossy float64 round trip above 2**53
                ok = bool(np.array_equal(a, b))
                return ok, "pass" if ok else "numeric mismatch", 0.0 if ok else float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        a, b = a.astype(np.float64), b.astype(np.float64)
        error = float(np.max(np.abs(a - b))) if a.size else 0.0
        ok = bool(np.allclose(a, b, atol=contract["atol"], rtol=contract["rtol"], equal_nan=False))
        return ok, "pass" if ok else "numeric mismatch", error
    except (ValueError, TypeError, OverflowError) as exc:
        return False, f"invalid output: {exc}", None


def _compare_text(actual, expected) -> tuple[bool, str, float | None]:
    for who, value in (("output", actual), ("reference output", expected)):
        if not isinstance(value, (list, tuple)) or not all(v is None or isinstance(v, str) for v in value):
            return False, f"{who} is not a list of strings or None", None
    if len(actual) != len(expected):
        return False, f"shape mismatch: ({len(actual)},) != ({len(expected)},)", None
    for i, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            return False, f"text mismatch at position {i}: {a!r} != {b!r}", None
    return True, "pass", 0.0


def verify(root: Path, candidate: str, split: str = "all", task: str | None = None, suite: str = DEFAULT_SUITE,
           isolation: str = "inprocess", timeout: float = DEFAULT_TIMEOUT):
    contracts, cases, hashes = load_corpus(root, suite)
    results = []
    timed_out: set[str] = set()
    with open_target(candidate, root, suite, isolation, timeout) as target:
        for case in cases:
            if (split != "all" and case["split"] != split) or (task and case["task"] != task):
                continue
            error = None
            if not target.has(case["task"]):
                passed, reason = False, "missing function"
            elif case["task"] in timed_out:
                # One timeout already rejects the task; do not spend another full timeout per remaining case.
                passed, reason = False, "skipped after a timeout on an earlier case of this task"
            else:
                out = target.call(case["task"], deepcopy(case["args"]))
                if out.fatal:
                    passed, reason = False, f"{out.kind}: {out.value}"
                    if out.kind == "timeout":
                        timed_out.add(case["task"])
                elif out.kind != "ok":
                    passed = out.kind == "ValueError" and case.get("expected_error") == "ValueError"
                    reason = "expected error" if passed else f"unexpected {out.value if out.kind == 'error' else 'ValueError: ' + str(out.value)}"
                elif "expected_error" in case:
                    passed, reason = False, f"expected {case['expected_error']}"
                else:
                    passed, reason, error = compare(out.value, case["expected"], contracts[case["task"]])
                if out.mutated:
                    passed, reason = False, "input mutation"
            results.append({"id": case["id"], "task": case["task"], "split": case["split"], "passed": passed, "reason": reason, "max_abs_error": error})
    check(root, suite)
    if not results:
        raise ValueError("No cases selected")
    return {"suite": suite, "candidate": candidate, "split": split, "task": task, "isolation": isolation, "passed": sum(r["passed"] for r in results),
            "total": len(results), "all_passed": all(r["passed"] for r in results), "corpus_hashes": hashes, "results": results}


@lru_cache(maxsize=2)
def _cached_workloads(root: str, suite: str, rows: int, cols: int):
    if pipeline.is_pipeline(suite):
        p = pipeline.load_for(Path(root), suite)
        return pipeline.describe(p, rows), pipeline.workloads(p, load_reference(Path(root), suite), rows)
    if contract_suite.is_contract(suite):
        c = contract_suite.load_for(Path(root), suite)
        return contract_suite.describe(c, rows, cols), contract_suite.workloads(c, rows, cols)
    return describe(suite, rows, cols), workloads(suite, rows, cols)


def bench_workloads(root: Path, suite: str, rows: int, cols: int) -> tuple[dict, dict]:
    """(size descriptions, seeded workload arguments per task) for a benchmark size, cached per process.

    The arrays stay writeable like a caller's arrays would be; implementations reach the benchmark only
    after the mutation checks of `verify` (and, in `decide`, fuzzing).
    """
    return _cached_workloads(str(Path(root).resolve()), str(suite), rows, cols)


def _cold_probe(spec: str, root: Path, suite: str, task: str, protocol: str, rows: int, cols: int, timeout: float) -> dict:
    """Import + first call in a fresh process with an empty Numba cache, with peak-memory readings."""
    cache = tempfile.mkdtemp(prefix="rb-jit-")
    try:
        with Isolated(spec, root, suite, timeout, env={"NUMBA_CACHE_DIR": cache}) as target:
            reply = target.bench(task, protocol, rows, cols, 0, 0, memory=True)
            return {"import_ms": target.import_ms, "first_call_ms": reply["first_call_ms"], "second_call_ms": reply["second_call_ms"],
                    "cold_peak_mb": reply["cold_memory"]["peak_increase_mb"], "warm_peak_mb": reply["warm_memory"]["peak_increase_mb"],
                    "memory_method": reply["cold_memory"]["method"]}
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def _median_cold(runs: list[dict]) -> dict:
    out = {"runs": len(runs)}
    for key in ("import_ms", "first_call_ms", "second_call_ms", "cold_peak_mb", "warm_peak_mb"):
        values = [r[key] for r in runs if r[key] is not None]
        out[key] = float(np.median(values)) if values else None
    out["memory_method"] = runs[0]["memory_method"]
    return out


def benchmark(root: Path, candidate: str, rows: int = 1024, cols: int = 16, repeats: int = 15, suite: str = DEFAULT_SUITE, protocol: str = "list",
              baselines: tuple[str, ...] = (), tasks: tuple[str, ...] | None = None, *, rounds: int = 5, warmups: int = 3,
              isolation: str = "inprocess", timeout: float = DEFAULT_TIMEOUT, cold_runs: int = 1,
              baseline_exclusions: dict[str, dict[str, str]] | None = None, verify_first: bool = True):
    """Parity-gated timing of the Python reference, optional baselines and the candidate.

    Each implementation is timed in `rounds` rounds (`warmups` untimed calls, then `repeats` timed calls per
    task). With isolation="process" every round runs in a fresh process, rounds rotate the order of
    implementations, and `cold_runs` extra fresh processes per task measure import time, the first call
    (with an empty Numba cache, so JIT compilation is included) and peak memory. The candidate must pass
    every public case of the suite. A baseline is not timed on a task whose public cases it fails, or that
    `baseline_exclusions` ({baseline: {task: reason}}, e.g. from fuzzing) lists.
    A candidate that crashes, times out, raises or disagrees with the reference on the workload gets a
    failed entry for that task instead of a timing. `verify_first=False` skips the public-case gate for a
    caller (such as `decide`) that has already run it and passes the baseline failures in `baseline_exclusions`.
    """
    if not (1 <= rows <= 100000 and 1 <= cols <= 512 and rows * cols <= 2_000_000 and 3 <= repeats <= 1000):
        raise ValueError("invalid benchmark size or repeats")
    if not (1 <= rounds <= 100 and 0 <= warmups <= 100 and 0 <= cold_runs <= 20):
        raise ValueError("rounds must be 1-100, warmups 0-100, cold_runs 0-20")
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    if verify_first and not verify(root, candidate, suite=suite, isolation=isolation, timeout=timeout)["all_passed"]:
        raise ValueError("Benchmark refused: public acceptance cases failed")
    contracts, _, hashes = load_corpus(root, suite)
    sizes, work = bench_workloads(root, suite, rows, cols)
    selected = [t for t in work if not tasks or t in tasks]
    # Baselines are gated per task: one that fails a task's public cases is not timed for that task only.
    gated, excluded = [], {}
    skip: dict[str, dict[str, str]] = {}
    for name in baselines:
        skip[name] = dict((baseline_exclusions or {}).get(name, {}))
        report = verify(root, name, suite=suite, isolation=isolation, timeout=timeout) if verify_first else {"results": []}
        for r in report["results"]:
            if not r["passed"]:
                skip[name].setdefault(r["task"], f"failed public case {r['id']}: {r['reason']}")
        bad = [t for t in selected if t in skip[name]]
        if len(bad) < len(selected):
            gated.append(name)
        if bad:
            excluded[name] = "; ".join(f"{t}: {skip[name][t]}" for t in bad)
    ref = load_reference(root, suite)
    expected = {}
    for task in selected:
        try:
            expected[task] = getattr(ref, task)(*deepcopy(work[task]))
        except Exception as exc:  # noqa: BLE001 - a broken workload is a suite problem, not a candidate verdict
            raise ValueError(f"reference failed on the benchmark workload for {task}: {type(exc).__name__}: {exc}") from None

    impls = [("reference", "reference", "ndarray")] + [(n, n, "ndarray") for n in gated] + [("candidate", candidate, protocol)]
    samples: dict[str, dict[str, list]] = {key: {t: [] for t in selected} for key, _, _ in impls}
    failed: dict[str, dict[str, str]] = {key: dict(skip.get(key, {})) for key, _, _ in impls}
    errors: dict[str, float | None] = {}
    targets = {} if isolation == "process" else {key: open_target(spec, root, suite, isolation, timeout) for key, spec, _ in impls}
    try:
        for r in range(rounds):
            for key, spec, proto in impls[r % len(impls):] + impls[: r % len(impls)]:
                target = targets.get(key) or open_target(spec, root, suite, isolation, timeout)
                try:
                    for task in selected:
                        if task in failed[key]:
                            continue
                        if not target.has(task):
                            failed[key][task] = "missing function"
                            continue
                        try:
                            reply = target.bench(task, proto, rows, cols, warmups, repeats, output=r == 0)
                        except WorkerFailure as exc:
                            failed[key][task] = f"{exc.kind} on the benchmark workload: {exc}"
                            continue
                        if r == 0:
                            rules = {**contracts[task], "dtypes": None} if proto == "list" and "text" not in (contracts[task].get("dtypes") or ()) else contracts[task]
                            ok, why, err = compare(reply["output"], expected[task], rules)
                            if not ok:
                                failed[key][task] = f"workload parity failed: {why}"
                                continue
                            if key == "candidate":
                                errors[task] = err
                        samples[key][task].append(reply["samples_ms"])
                finally:
                    if key not in targets:
                        target.close()
        cold: dict[str, dict[str, dict]] = {key: {} for key, _, _ in impls}
        if isolation == "process" and cold_runs:
            for key, spec, proto in impls:
                for task in selected:
                    if task in failed[key]:
                        continue
                    try:
                        cold[key][task] = _median_cold([_cold_probe(spec, root, suite, task, proto, rows, cols, timeout) for _ in range(cold_runs)])
                    except (WorkerFailure, ImportError) as exc:
                        failed[key][task] = f"cold-start run failed: {exc}"
    finally:
        for target in targets.values():
            target.close()

    if failed["reference"]:
        task, why = next(iter(failed["reference"].items()))
        raise ValueError(f"reference failed in the benchmark for {task}: {why}")
    results = []
    for task in selected:
        entry = {"task": task, "size": sizes.get(task, sizes.get("matrix")), "baselines": {}}
        py = {**stats.summarize(samples["reference"][task]), "cold": cold["reference"].get(task)}
        if task in failed["candidate"]:
            entry.update(status="failed", failure=failed["candidate"][task], python_median_ms=py["median_ms"], candidate_median_ms=None,
                         speedup=None, speedup_ci95=None, max_abs_error=None, python=py, candidate=None)
            results.append(entry)
            continue
        cand = {**stats.summarize(samples["candidate"][task]), "cold": cold["candidate"].get(task)}
        speedup, ci = stats.ratio(samples["reference"][task], samples["candidate"][task])
        entry.update(status="ok", python_median_ms=py["median_ms"], candidate_median_ms=cand["median_ms"], speedup=speedup, speedup_ci95=ci,
                     max_abs_error=errors.get(task), python=py, candidate=cand)
        for name in gated:
            if task in failed[name]:
                entry["baselines"][name] = {"status": failed[name][task]}
                continue
            base = {**stats.summarize(samples[name][task]), "cold": cold[name].get(task)}
            adv, adv_ci = stats.ratio(samples[name][task], samples["candidate"][task])
            entry["baselines"][name] = {"status": "ok", "median_ms": base["median_ms"], "speedup": py["median_ms"] / base["median_ms"],
                                        "candidate_advantage": adv, "candidate_advantage_ci95": adv_ci, "stats": base}
        results.append(entry)
    return {
        "suite": suite,
        "candidate": candidate,
        "protocol": protocol,
        "isolation": isolation,
        "measurement": measurement(protocol, isolation, rounds, warmups, repeats, cold_runs),
        "rows": rows,
        "cols": cols,
        "repeats": repeats,
        "rounds": rounds,
        "warmups": warmups,
        "cold_runs": cold_runs if isolation == "process" else 0,
        "timeout_s": timeout,
        "seed": 2718,
        "excluded_baselines": excluded,
        "environment": environment(),
        "corpus_hashes": hashes,
        "results": results,
    }


def measurement(protocol: str, isolation: str, rounds: int, warmups: int, repeats: int, cold_runs: int) -> str:
    where = f"{rounds} fresh worker processes per implementation (implementation order rotated per round)" if isolation == "process" \
        else f"{rounds} rounds in the harness process"
    text = (f"wall time of one call; {where}; per round {warmups} warmup calls then {repeats} timed samples (calls shorter than "
            f"{MIN_SAMPLE_MS:g} ms are timed in batches and averaged per sample, like timeit); point estimate = median of all samples; 95% intervals from a hierarchical bootstrap ({stats.N_BOOT} resamples of rounds, then of calls within rounds); "
            f"protocol '{protocol}' " + ("passes NumPy arrays directly" if protocol == "ndarray" else "converts arrays to Python lists and the result back to arrays inside the timed call")
            + "; the Python reference and baselines receive NumPy arrays")
    if isolation == "process" and cold_runs:
        text += (f"; cold start = median of {cold_runs} fresh process(es) per task with an empty Numba cache: import time and the first call "
                 "(including JIT compilation); peak memory = peak RSS increase during the first (cold) and second (warm) call")
    return text


def environment() -> dict:
    return {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "processor": platform.processor(), "machine": platform.machine()}
