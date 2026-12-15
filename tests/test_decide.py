import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rustbridge_ml.cli import main
from rustbridge_ml.decide import decide, to_markdown, verdict
from rustbridge_ml.eval import benchmark, load_candidate, load_reference, verify
from rustbridge_ml.fuzz import fuzz
from rustbridge_ml.integrity import check

ROOT = Path(__file__).resolve().parents[1]
NUMBA = str(ROOT / "examples/baselines/numba_loops.py")


def module(name, **functions):
    mod = types.ModuleType(name)
    for key, fn in functions.items():
        setattr(mod, key, fn)
    return mod


def test_loops_suite_frozen_and_reference_passes():
    assert len(check(ROOT, "loops-v1")) == 4
    report = verify(ROOT, "reference", suite="loops-v1")
    assert report["passed"] == report["total"] == 41


def test_unknown_suite_rejected():
    with pytest.raises(ValueError, match="unknown suite"):
        check(ROOT, "nope")


def test_loops_tampering_detected(tmp_path):
    shutil.copytree(ROOT / "benchmarks", tmp_path / "benchmarks")
    p = tmp_path / "benchmarks/loops-v1/reference.py"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(ValueError, match="integrity failed"):
        check(tmp_path, "loops-v1")


def test_file_candidate_missing():
    with pytest.raises(ImportError, match="not found"):
        load_candidate("does/not/exist.py", ROOT)


@pytest.mark.parametrize("suite", ["core-v1", "loops-v1"])
@pytest.mark.parametrize("protocol", ["list", "ndarray"])
def test_reference_fuzzes_clean_against_itself(suite, protocol):
    report = fuzz(ROOT, "reference", suite=suite, examples=25, protocol=protocol)
    assert report["all_passed"], [r for r in report["results"] if not r["passed"]]


def test_fuzz_finds_numeric_bug_and_shrinks(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")

    def ewma(x, alpha):  # wrong recurrence weight once the series has 3+ points
        out = np.array(ref.ewma(x, alpha), dtype=float)
        if out.size > 2:
            out[2:] += 1e-3
        return out

    monkeypatch.setitem(sys.modules, "bad_ewma", module("bad_ewma", ewma=ewma))
    report = fuzz(ROOT, "bad_ewma", suite="loops-v1", task="ewma", examples=100, invalid=False)
    result = report["results"][0]
    assert not result["passed"]
    assert result["counterexample"]["reason"] == "numeric mismatch"
    assert result["counterexample"]["args"][0]["shape"] == [3]  # shrunk to the smallest failing length


def test_fuzz_flags_wrong_exception_type(monkeypatch):
    ref = load_reference(ROOT)

    def standardize(x):
        a = np.asarray(x, dtype=float)
        if a.ndim != 2:
            raise TypeError("expected 2-D")
        return ref.standardize(a)

    monkeypatch.setitem(sys.modules, "wrong_exc", module("wrong_exc", standardize=standardize))
    result = fuzz(ROOT, "wrong_exc", task="standardize", examples=200)["results"][0]
    assert not result["passed"]
    assert "TypeError" in result["counterexample"]["reason"]


def test_fuzz_detects_in_place_mutation(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")

    def rolling_max(x, window):
        result = ref.rolling_max(x, window)
        if isinstance(x, np.ndarray) and x.flags.writeable:
            x[...] = 0.0
        return result

    monkeypatch.setitem(sys.modules, "mutator", module("mutator", rolling_max=rolling_max))
    result = fuzz(ROOT, "mutator", suite="loops-v1", task="rolling_max", examples=50, protocol="ndarray", invalid=False)["results"][0]
    assert not result["passed"]
    assert result["counterexample"]["reason"].startswith("input mutation")


def test_fuzz_exercises_strided_layouts(monkeypatch):
    seen = set()
    ref = load_reference(ROOT)

    def row_l2(x):
        seen.add("C" if x.flags.c_contiguous else "F" if x.flags.f_contiguous else "strided")
        return ref.row_l2(x)

    monkeypatch.setitem(sys.modules, "layout_spy", module("layout_spy", row_l2=row_l2))
    assert fuzz(ROOT, "layout_spy", task="row_l2", examples=100, protocol="ndarray", invalid=False)["all_passed"]
    assert "strided" in seen


@pytest.mark.parametrize(
    "rust_ms,baselines,expected",
    [
        (10.0, {}, "KEEP_PYTHON"),
        (1.0, {}, "MIGRATE_RUST"),
        (1.0, {"numba": {"status": "ok", "median_ms": 1.2}}, "PREFER_NUMBA"),
        (1.0, {"numba": {"status": "ok", "median_ms": 5.0}}, "MIGRATE_RUST"),
        (1.0, {"numba": {"status": "workload parity failed"}}, "MIGRATE_RUST"),
    ],
)
def test_verdict_rules(rust_ms, baselines, expected):
    entry = {"python_median_ms": 10.0, "candidate_median_ms": rust_ms, "baselines": baselines}
    assert verdict(True, "", entry, 1.5)[0] == expected


def test_verdict_rejects_incorrect_before_timing():
    assert verdict(False, "fuzz: numeric mismatch", None, 1.5) == ("REJECT", "fuzz: numeric mismatch")


def test_numba_baseline_verified_and_timed():
    pytest.importorskip("numba", reason="install the baselines extra: pip install -e .[baselines]")
    report = benchmark(ROOT, "reference", rows=16, cols=2, repeats=3, suite="loops-v1", protocol="ndarray", baselines=(NUMBA,))
    assert not report["excluded_baselines"]
    assert all(r["baselines"][NUMBA]["status"] == "ok" for r in report["results"])


def test_broken_baseline_is_excluded(monkeypatch):
    monkeypatch.setitem(sys.modules, "empty_baseline", module("empty_baseline"))
    report = benchmark(ROOT, "reference", rows=8, cols=2, repeats=3, suite="loops-v1", baselines=("empty_baseline",))
    assert "empty_baseline" in report["excluded_baselines"]


def test_decide_end_to_end_reference_keeps_python(tmp_path):
    # Large enough to time reliably: with 16x2 and 3 repeats, a busy machine sometimes gave INSUFFICIENT_EVIDENCE.
    out, md = tmp_path / "d.json", tmp_path / "d.md"
    argv = ["--root", str(ROOT), "--suite", "loops-v1", "--output", str(out), "decide", "--candidate", "reference", "--examples", "15", "--rows", "256", "--cols", "4", "--repeats", "9", "--markdown", str(md)]
    assert main(argv) == 0
    report = json.loads(out.read_text())
    assert {d["verdict"] for d in report["decisions"]} == {"KEEP_PYTHON"}
    assert "| ewma |" in md.read_text(encoding="utf-8")


@pytest.mark.parametrize("wrong_at", [{0}, {60}], ids=["first call", "later call"])
def test_fuzz_reports_a_candidate_that_is_wrong_only_once(monkeypatch, wrong_at):
    ref, calls = load_reference(ROOT, "loops-v1"), iter(range(10**6))

    def unstable(values, alpha):
        out = ref.ewma(values, alpha)
        return np.append(out, 0.0) if next(calls) in wrong_at else out  # one value too many

    monkeypatch.setitem(sys.modules, "unstable", module("unstable", ewma=unstable))
    result, = fuzz(ROOT, "unstable", suite="loops-v1", task="ewma", examples=100)["results"]
    assert not result["passed"] and "different answers for the same input" in result["counterexample"]["reason"]
    assert result["counterexample"]["args"]


def test_decide_rejects_and_reports_counterexample(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")
    bad = module("half_bad", ewma=ref.ewma, dtw_distance=lambda a, b: ref.dtw_distance(a, b) * 1.01, tree_predict=ref.tree_predict, rolling_max=ref.rolling_max)
    monkeypatch.setitem(sys.modules, "half_bad", bad)
    report = decide(ROOT, "half_bad", suite="loops-v1", examples=15, rows=16, cols=2, repeats=3)
    by_task = {d["task"]: d for d in report["decisions"]}
    assert by_task["dtw_distance"]["verdict"] == "REJECT"
    assert by_task["dtw_distance"]["by_size"][0]["timing"] is None  # a wrong task is never timed
    assert by_task["ewma"]["by_size"][0]["timing"]["status"] == "ok"  # rules/4: another task's failure does not hide this one's evidence
    assert "Minimal counterexamples" in to_markdown(report) or by_task["dtw_distance"]["public_cases"] != "7/7"


def test_verdict_depends_on_size_is_never_collapsed():
    from rustbridge_ml.decide import combine
    per = [{"size": "8x2", "verdict": "KEEP_PYTHON", "reason": "a"}, {"size": "64x4", "verdict": "MIGRATE_RUST", "reason": "b"}]
    assert combine(per)[0] == "DEPENDS_ON_SIZE"
    assert combine(per[:1]) == ("KEEP_PYTHON", "a")


def test_decide_multiple_sizes_cli(tmp_path):
    out = tmp_path / "d.json"
    argv = ["--root", str(ROOT), "--suite", "loops-v1", "--output", str(out), "decide", "--candidate", "reference", "--examples", "10", "--repeats", "3", "--size", "8x2", "--size", "16x2"]
    assert main(argv) == 0
    report = json.loads(out.read_text())
    assert report["sizes"] == ["8x2", "16x2"]
    assert all(len(d["by_size"]) == 2 for d in report["decisions"])
    assert main(argv[:-2] + ["--size", "bad"]) == 2


# --- regressions from the independent Codex review (2026-12-10) ---------------------------------


def test_fuzz_rejects_coerced_window_types(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")
    lenient = module("lenient_window", rolling_max=lambda x, window: ref.rolling_max(x, int(window)))
    monkeypatch.setitem(sys.modules, "lenient_window", lenient)
    result = fuzz(ROOT, "lenient_window", suite="loops-v1", task="rolling_max", examples=100)["results"][0]
    assert not result["passed"] and result["counterexample"]["phase"] == "invalid"


def test_fuzz_rejects_ignored_dtw_length_limit(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")

    def dtw_distance(a, b):
        if len(a) > 2000 or len(b) > 2000:
            return 0.0
        return ref.dtw_distance(a, b)

    monkeypatch.setitem(sys.modules, "no_limit", module("no_limit", dtw_distance=dtw_distance))
    result = fuzz(ROOT, "no_limit", suite="loops-v1", task="dtw_distance", examples=100)["results"][0]
    assert not result["passed"]


def test_fuzz_rejects_malformed_trees_accepted(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")

    def tree_predict(x, feature, threshold, left, right, value):
        try:
            return ref.tree_predict(x, feature, threshold, left, right, value)
        except ValueError:
            return np.zeros(np.asarray(x).shape[0] if np.ndim(x) == 2 else 1)

    monkeypatch.setitem(sys.modules, "lax_tree", module("lax_tree", tree_predict=tree_predict))
    result = fuzz(ROOT, "lax_tree", suite="loops-v1", task="tree_predict", examples=100)["results"][0]
    assert not result["passed"]


def test_fuzz_detects_writeability_change_and_reports_pristine_input(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")

    def freeze(x, window):
        out = ref.rolling_max(x, window)
        if isinstance(x, np.ndarray):
            x.setflags(write=False)
        return out

    def scribble(x, window):
        out = ref.rolling_max(x, window)
        if isinstance(x, np.ndarray) and x.flags.writeable:
            x[...] = 123.0
        return out

    monkeypatch.setitem(sys.modules, "freezer", module("freezer", rolling_max=freeze))
    monkeypatch.setitem(sys.modules, "scribbler", module("scribbler", rolling_max=scribble))
    frozen = fuzz(ROOT, "freezer", suite="loops-v1", task="rolling_max", examples=30, protocol="ndarray", invalid=False)["results"][0]
    assert not frozen["passed"] and frozen["counterexample"]["reason"].startswith("input mutation")
    scribbled = fuzz(ROOT, "scribbler", suite="loops-v1", task="rolling_max", examples=30, protocol="ndarray", invalid=False)["results"][0]
    assert 123.0 not in scribbled["counterexample"]["args"][0]["values"]


def test_invalid_generators_are_rejected_by_reference():
    # check_example raises GeneratorDefect if an "invalid" example is accepted; the reference self-test runs that path.
    for suite in ("core-v1", "loops-v1"):
        assert fuzz(ROOT, "reference", suite=suite, examples=40)["all_passed"]


def test_decide_excludes_baseline_that_fails_fuzzing(monkeypatch):
    ref = load_reference(ROOT, "loops-v1")

    def rolling_max(x, window):
        out = ref.rolling_max(x, window)
        return out + 1.0 if window == 7 else out

    sneaky = module("sneaky_baseline", ewma=ref.ewma, dtw_distance=ref.dtw_distance, tree_predict=ref.tree_predict, rolling_max=rolling_max)
    monkeypatch.setitem(sys.modules, "sneaky_baseline", sneaky)
    report = decide(ROOT, "reference", suite="loops-v1", baselines=("sneaky_baseline",), examples=200, rows=16, cols=2, repeats=3)
    assert "rolling_max" in report["excluded_baselines"]["sneaky_baseline"]
    # Gated per task (rules/3): never timed where it is wrong, still compared where it is correct.
    for d in report["decisions"]:
        for p in d["by_size"]:
            status = ((p["timing"] or {}).get("baselines", {}).get("sneaky_baseline") or {}).get("status")
            assert status != "ok" if d["task"] == "rolling_max" else status == "ok"
