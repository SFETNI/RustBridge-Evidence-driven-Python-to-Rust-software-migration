"""verdict-rules/3 and later: bootstrap intervals, INSUFFICIENT_EVIDENCE, candidate-named verdicts, per-task baselines."""
import json
from pathlib import Path

import numpy as np
import pytest

from rustbridge_ml import stats
from rustbridge_ml.cli import main
from rustbridge_ml.decide import RULES, RULES_VERSION, combine, decide, outcome, to_markdown, verdict

ROOT = Path(__file__).resolve().parents[1]


def rounds(center: float, spread: float, n_rounds: int = 5, calls: int = 15, seed: int = 0) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    return [list(center * (1 + rng.uniform(-spread, spread)) * (1 + rng.normal(0, spread / 4, calls))) for _ in range(n_rounds)]


def test_bootstrap_interval_is_deterministic_and_contains_the_truth():
    a, b = rounds(3.0, 0.05, seed=1), rounds(2.0, 0.05, seed=2)
    point, ci = stats.ratio(a, b)
    assert (point, ci) == stats.ratio(a, b)
    assert ci[0] < point < ci[1] and abs(point - 1.5) < 0.1
    s = stats.summarize(a)
    assert s["rounds"] == 5 and s["calls_per_round"] == 15 and s["ci95_ms"][0] <= s["median_ms"] <= s["ci95_ms"][1]


def test_interval_widens_with_round_to_round_noise():
    _, tight = stats.ratio(rounds(3.0, 0.01, seed=3), rounds(1.0, 0.01, seed=4))
    _, loose = stats.ratio(rounds(3.0, 0.30, seed=3), rounds(1.0, 0.30, seed=4))
    assert loose[1] - loose[0] > 3 * (tight[1] - tight[0])
    with pytest.raises(ValueError):
        stats.ratio([[1.0, 2.0], [1.0]], [[1.0]])


def entry(speedup_ci, baselines=None, py=10.0):
    point = sum(speedup_ci) / 2
    return {"status": "ok", "python_median_ms": py, "candidate_median_ms": py / point, "speedup_ci95": list(speedup_ci), "baselines": baselines or {}}


def base(adv_ci, cand_ms):
    adv = sum(adv_ci) / 2
    return {"status": "ok", "median_ms": cand_ms * adv, "candidate_advantage_ci95": list(adv_ci)}


@pytest.mark.parametrize("ci, expected", [((1.2, 1.4), "KEEP_PYTHON"), ((1.4, 1.6), "INSUFFICIENT_EVIDENCE"), ((1.5, 1.9), "MIGRATE_RUSTBRIDGE_ND"),
                                          ((1.6, 2.0), "MIGRATE_RUSTBRIDGE_ND")])
def test_python_comparison_uses_the_whole_interval(ci, expected):
    assert verdict(True, "", entry(ci), 1.5, label="RUSTBRIDGE_ND")[0] == expected


@pytest.mark.parametrize("adv_ci, expected", [((0.8, 1.2), "PREFER_NUMBA_LOOPS"), ((1.3, 1.7), "INSUFFICIENT_EVIDENCE"), ((1.6, 2.4), "MIGRATE_RUST")])
def test_baseline_comparison_uses_the_whole_interval(adv_ci, expected):
    e = entry((4.0, 6.0))
    e["baselines"] = {"examples/baselines/numba_loops.py": base(adv_ci, e["candidate_median_ms"])}
    v, reason = verdict(True, "", e, 1.5)
    assert v == expected
    if expected == "INSUFFICIENT_EVIDENCE":
        assert "numba_loops" in reason and "straddles" in reason


def test_one_conclusively_equal_baseline_decides_even_if_another_is_unclear():
    e = entry((4.0, 6.0))
    e["baselines"] = {"numba": base((0.9, 1.1), e["candidate_median_ms"]), "other": base((1.3, 1.8), e["candidate_median_ms"])}
    assert verdict(True, "", e, 1.5)[0] == "PREFER_NUMBA"


def test_cold_start_note_when_candidate_starts_much_faster():
    e = entry((4.0, 6.0))
    e["candidate"] = {"cold": {"import_ms": 2.0, "first_call_ms": 1.0}}
    e["baselines"] = {"numba.py": {**base((0.9, 1.1), e["candidate_median_ms"]), "stats": {"cold": {"import_ms": 400.0, "first_call_ms": 900.0}}}}
    v, reason = verdict(True, "", e, 1.5)
    assert v == "PREFER_NUMBA" and "cold start" in reason and "433x" in reason


def test_failed_benchmark_entry_rejects():
    assert verdict(True, "", {"status": "failed", "failure": "crash on the benchmark workload"}, 1.5)[0] == "REJECT"


def test_combine_rules():
    def per(*labels):
        return [{"size": f"s{i}", "verdict": v, "reason": v.lower()} for i, v in enumerate(labels)]

    assert combine(per("KEEP_PYTHON", "REJECT"))[0] == "REJECT"
    assert combine(per("INSUFFICIENT_EVIDENCE", "MIGRATE_X"))[0] == "INSUFFICIENT_EVIDENCE"
    assert combine(per("INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE"))[0] == "INSUFFICIENT_EVIDENCE"
    assert combine(per("INSUFFICIENT_EVIDENCE", "KEEP_PYTHON", "MIGRATE_X"))[0] == "DEPENDS_ON_SIZE"


def test_outcome_classes_and_rules_document_every_verdict():
    assert [outcome(v) for v in ("MIGRATE_SIGNAL_FEATURES_RS", "PREFER_NUMBA", "KEEP_PYTHON", "INSUFFICIENT_EVIDENCE")] == \
        ["MIGRATE", "PREFER_BASELINE", "KEEP_PYTHON", "INSUFFICIENT_EVIDENCE"]
    text = " ".join(RULES)
    assert RULES_VERSION == "verdict-rules/4"
    for name in ("REJECT", "NO_TIMING", "KEEP_PYTHON", "PREFER_<baseline>", "MIGRATE_<candidate>", "INSUFFICIENT_EVIDENCE", "DEPENDS_ON_SIZE", "CONTRACT_ERROR"):
        assert name in text


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.9])
def test_min_gain_must_be_finite_and_at_least_one(bad):
    with pytest.raises(ValueError, match="min_gain"):
        decide(ROOT, "reference", suite="loops-v1", min_gain=bad)


def test_decide_labels_report_and_strict_exit(tmp_path):
    out, md = tmp_path / "d.json", tmp_path / "d.md"
    argv = ["--root", str(ROOT), "--suite", "loops-v1", "--output", str(out), "decide", "--candidate", "reference", "--examples", "10", "--rows", "16",
            "--cols", "2", "--repeats", "5", "--rounds", "2", "--isolation", "inprocess", "--label", "py ref", "--markdown", str(md)]
    assert main(argv) == 0
    report = json.loads(out.read_text())
    assert report["label"] == "PY_REF" and report["rules_version"] == "verdict-rules/4" and report["isolation"] == "inprocess"
    assert sum(report["summary"].values()) == 4
    t = report["decisions"][0]["by_size"][0]["timing"]
    assert t["python"]["rounds"] == 2 and t["candidate"]["cold"] is None and len(t["speedup_ci95"]) == 2
    text = md.read_text(encoding="utf-8")
    assert "95%" in text and "verdict-rules/4" in text and "INSUFFICIENT_EVIDENCE" in text
    assert main(argv + ["--strict"]) == 1  # reference vs itself is never MIGRATE


def test_counterexample_with_nan_still_produces_a_json_report(tmp_path, monkeypatch):
    import sys
    import types

    from rustbridge_ml.eval import load_reference

    ref = load_reference(ROOT, "loops-v1")
    lax = types.ModuleType("lax_nonfinite")  # accepts NaN and infinity where the reference raises ValueError
    lax.rolling_max = lambda x, window: ref.rolling_max(np.nan_to_num(np.asarray(x, dtype=float)), window)
    monkeypatch.setitem(sys.modules, "lax_nonfinite", lax)
    out = tmp_path / "fuzz.json"
    assert main(["--root", str(ROOT), "--suite", "loops-v1", "--output", str(out), "fuzz", "--candidate", "lax_nonfinite",
                 "--task", "rolling_max", "--isolation", "inprocess"]) == 1
    values = json.loads(out.read_text())["results"][0]["counterexample"]["args"][0]["values"]
    assert {"NaN", "Infinity", "-Infinity"} & set(values)
