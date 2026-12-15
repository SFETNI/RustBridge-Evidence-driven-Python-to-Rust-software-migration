import json
from pathlib import Path
import shutil
import sys
import types

import numpy as np
import pytest

from rustbridge_ml.analyze import analyze
from rustbridge_ml.cli import main
from rustbridge_ml.eval import benchmark, compare, load_reference, verify
from rustbridge_ml.integrity import check

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = {"atol": 1e-10, "rtol": 1e-9}


def test_frozen_corpus():
    assert len(check(ROOT)) == 4
    report = verify(ROOT, "reference")
    assert report["passed"] == report["total"] == 42


def test_split_and_task():
    dev = verify(ROOT, "reference", "dev")
    assert dev["total"] == 18
    assert verify(ROOT, "reference", "challenge")["total"] == 24
    assert verify(ROOT, "reference", task="standardize")["total"] == 9
    with pytest.raises(ValueError, match="No cases selected"):
        verify(ROOT, "reference", task="not_a_task")


@pytest.mark.parametrize("actual,expected", [([[1]], [1]), ([float("nan")], [1]), (["1"], [1]), ([True], [1]), ([2], [1])])
def test_invalid_results(actual, expected):
    assert not compare(actual, expected, CONTRACT)[0]


def test_tolerance():
    assert compare([1.0 + 1e-11], [1.0], CONTRACT)[0]


def test_missing_functions_fail(monkeypatch):
    monkeypatch.setitem(sys.modules, "empty_candidate", types.ModuleType("empty_candidate"))
    assert verify(ROOT, "empty_candidate")["passed"] == 0


def test_incorrect_candidate_fails(monkeypatch):
    bad = types.ModuleType("bad_candidate")
    bad.standardize = lambda x: np.zeros_like(x)
    monkeypatch.setitem(sys.modules, "bad_candidate", bad)
    report = verify(ROOT, "bad_candidate", task="standardize")
    assert not report["all_passed"]
    with pytest.raises(ValueError, match="Benchmark refused"):
        benchmark(ROOT, "bad_candidate", rows=8, cols=2, repeats=3)


def test_wrong_error_type(monkeypatch):
    def fail(*args):
        raise TypeError("wrong")
    bad = types.ModuleType("wrong_error")
    bad.standardize = fail
    monkeypatch.setitem(sys.modules, "wrong_error", bad)
    assert verify(ROOT, "wrong_error", task="standardize")["passed"] == 0


def test_tampering_detected(tmp_path):
    shutil.copytree(ROOT / "benchmarks", tmp_path / "benchmarks")
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/build_fixtures.py", tmp_path / "scripts/build_fixtures.py")
    p = tmp_path / "benchmarks/cases.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="integrity failed"):
        check(tmp_path)


def test_analyzer_does_not_execute(tmp_path):
    source = tmp_path / "sample.py"
    source.write_text('import numpy as np\nraise RuntimeError("never execute")\ndef f(x: float) -> float:\n    return x * 2\ndef g(x):\n    return eval(x)\n')
    result = analyze(source)["files"][0]["functions"]
    assert result[0]["recommendation"] == "candidate_for_contract_review"
    assert "dynamic_calls" in result[1]["risk_flags"]


def test_analyzer_parse_error(tmp_path):
    path = tmp_path / "broken.py"
    path.write_text("def bad(")
    assert analyze(path)["files"][0]["status"] == "parse_error"


def test_cli_report(tmp_path):
    report = tmp_path / "nested/report.json"
    assert main(["--root", str(ROOT), "--output", str(report), "verify", "--candidate", "reference"]) == 0
    assert json.loads(report.read_text())["total"] == 42


def test_benchmark_smoke():
    result = benchmark(ROOT, "reference", rows=16, cols=3, repeats=3)
    assert len(result["results"]) == 6
    assert all(r["speedup"] > 0 for r in result["results"])


def test_benchmark_rejects_bad_size():
    with pytest.raises(ValueError, match="invalid benchmark"):
        benchmark(ROOT, "reference", rows=0)


def test_reference_fixture_reproducibility():
    ref = load_reference(ROOT)
    assert np.array_equal(ref.minmax([[1, 2], [3, 4]]), [[0, 0], [1, 1]])


def test_input_mutation_fails(monkeypatch):
    ref = load_reference(ROOT)
    def mutate(x):
        result = ref.standardize(x)
        x[0][0] = 123456
        return result
    bad = types.ModuleType("mutating_candidate")
    bad.standardize = mutate
    monkeypatch.setitem(sys.modules, "mutating_candidate", bad)
    report = verify(ROOT, "mutating_candidate", task="standardize")
    assert any(r["reason"] == "input mutation" for r in report["results"])
