"""Bring-your-own-function mode: contract parsing, freezing, fuzzing and verdicts on a user suite."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from rustbridge_ml import contract
from rustbridge_ml.cli import main
from rustbridge_ml.decide import decide
from rustbridge_ml.eval import benchmark, load_candidate, verify
from rustbridge_ml.fuzz import fuzz
from rustbridge_ml.integrity import check

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "byof"


@pytest.fixture(scope="module")
def suite(tmp_path_factory) -> str:
    """A private, freshly frozen copy of the example (the committed frozen files are never touched)."""
    d = tmp_path_factory.mktemp("byof")
    for name in ("signal_features.py", "signal_features.contract.toml"):
        shutil.copy(EXAMPLE / name, d / name)
    path = d / "signal_features.contract.toml"
    contract.freeze(path, examples=60)
    return str(path)


def write(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_committed_example_is_frozen_and_reference_passes():
    suite = str(EXAMPLE / "signal_features.contract.toml")
    assert set(check(ROOT, suite)) == {"signal_features.py", "signal_features.contract.toml", "signal_features.cases.json"}
    report = verify(ROOT, "reference", suite=suite)
    assert report["all_passed"] and report["total"] == 54


def test_freeze_writes_cases_and_manifest(suite):
    c = contract.load(Path(suite))
    cases = json.loads(c.cases_path.read_text())["cases"]
    assert {x["task"] for x in cases} == {"detect_peaks", "haversine_km", "knn_mean_distance"}
    assert any("expected_error" in x for x in cases) and any("expected" in x for x in cases)
    assert verify(ROOT, "reference", suite=suite)["all_passed"]


def test_refreeze_requires_force(suite):
    with pytest.raises(ValueError, match="immutable"):
        contract.freeze(Path(suite))


def test_tampering_with_contract_is_detected(tmp_path, suite):
    d = tmp_path / "copy"
    shutil.copytree(Path(suite).parent, d)
    path = d / "signal_features.contract.toml"
    path.write_text(path.read_text().replace("atol = 1e-3", "atol = 1.0"))
    with pytest.raises(ValueError, match="integrity failed"):
        check(ROOT, str(path))


def test_unfrozen_suite_is_refused(tmp_path):
    shutil.copy(EXAMPLE / "signal_features.py", tmp_path)
    shutil.copy(EXAMPLE / "signal_features.contract.toml", tmp_path)
    with pytest.raises(ValueError, match="contract freeze"):
        verify(ROOT, "reference", suite=str(tmp_path / "signal_features.contract.toml"))


def test_reference_fuzzes_clean_on_both_protocols(suite):
    for protocol in ("ndarray", "list"):
        report = fuzz(ROOT, "reference", suite=suite, examples=40, protocol=protocol)
        assert report["all_passed"], report
        assert all(r["phases"] == ["valid", "invalid"] and r["invalid"] > 0 for r in report["results"])


BUGGY = '''
import numpy as np
import signal_features_ref as ref

def detect_peaks(x, threshold, refractory):
    return ref.detect_peaks(x, threshold, int(refractory))   # accepts refractory=True / 2.0

def haversine_km(lat1, lon1, lat2, lon2):
    return ref.haversine_km(lat1, lon1, lat2, lon2) * (6371.0 / 6371.0088)   # wrong Earth radius

def knn_mean_distance(points, k):
    return ref.knn_mean_distance(points, k)
'''


def test_fuzz_catches_buggy_candidate_with_minimal_examples(tmp_path, suite, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    shutil.copy(Path(suite).parent / "signal_features.py", tmp_path / "signal_features_ref.py")
    candidate = write(tmp_path, "buggy_features.py", BUGGY)
    results = {r["task"]: r for r in fuzz(ROOT, candidate, suite=suite, examples=100, protocol="ndarray")["results"]}
    assert results["knn_mean_distance"]["passed"]
    assert not results["detect_peaks"]["passed"] and results["detect_peaks"]["counterexample"]["phase"] == "invalid"
    hav = results["haversine_km"]
    assert not hav["passed"] and hav["counterexample"]["reason"] == "numeric mismatch"
    assert hav["counterexample"]["args"][0]["shape"] == [1]  # shrunk to a single pair of points


def test_contract_mismatch_at_freeze_reports_minimal_example(tmp_path):
    shutil.copy(EXAMPLE / "signal_features.py", tmp_path)
    text = (EXAMPLE / "signal_features.contract.toml").read_text()
    text = text.replace("n = { min = 2, max = 25, bench_max = 2000 }", "n = { min = 1, max = 25, bench_max = 2000 }").replace('max = "n-1"', 'max = "n"')
    path = write(tmp_path, "signal_features.contract.toml", text)
    with pytest.raises(ValueError, match=r"contract mismatch in knn_mean_distance.*minimal args = \[\[\[0\.0\]\], 1\]"):
        contract.freeze(Path(path), examples=60)
    assert not (tmp_path / "signal_features.cases.json").exists()


def test_contract_mismatch_during_fuzz_gives_contract_error(suite, monkeypatch):
    from hypothesis import strategies as st

    import rustbridge_ml.fuzz as fuzz_module

    real = fuzz_module.for_suite

    def lying(root, s, task, invalid=False):
        if task == "detect_peaks" and not invalid:
            return st.just((np.array([1.0, 2.0]), 0.0, 5))  # refractory > len(x): the reference rejects it
        return real(root, s, task, invalid)

    monkeypatch.setattr(fuzz_module, "for_suite", lying)
    report = decide(ROOT, "reference", suite=suite, examples=20, rows=64, cols=2, repeats=3)
    verdicts = {d["task"]: d["verdict"] for d in report["decisions"]}
    assert verdicts["detect_peaks"] == "CONTRACT_ERROR"
    assert verdicts["haversine_km"] != "CONTRACT_ERROR"


@pytest.mark.parametrize("snippet, message", [
    ('[functions.f]\natol = 0.0\nrtol = 0.0\nargs = [{ name = "x", kind = "vector", size = "m" }]\ndims = { n = {} }', "must name one of the function's dims"),
    ('[functions.f]\nrtol = 0.0\nargs = [{ name = "x", kind = "float" }]', "`atol` is required"),
    ('[functions.f]\natol = 0.0\nrtol = 0.0\nargs = [{ name = "x", kind = "float", bogus = 1 }]', "unknown key"),
    ('[functions.f]\natol = 0.0\nrtol = 0.0\nargs = [{ name = "k", kind = "int", max = "m+1" }]', "dim name"),
    ('[functions.f]\natol = 0.0\nrtol = 0.0\nskip_invalid = ["nope"]\nargs = [{ name = "x", kind = "float" }]', "skip_invalid"),
])
def test_contract_parser_rejects_mistakes(tmp_path, snippet, message):
    write(tmp_path, "m.py", "def f(x):\n    return x\n")
    path = write(tmp_path, "m.contract.toml", '[suite]\nname = "m"\nreference = "m.py"\n\n' + snippet + "\n")
    with pytest.raises(ValueError, match=message):
        contract.load(Path(path))


def test_init_drafts_from_annotations_without_executing(tmp_path):
    source = write(tmp_path, "user_code.py", "import numpy as np\nraise SystemExit('must not run')\n\n"
                   "def score(x: np.ndarray, alpha: float, k: int) -> np.ndarray:\n    return x\n\ndef _private(y):\n    return y\n")
    out = contract.init(Path(source))
    text = out.read_text()
    assert out.name == "user_code.contract.toml" and "_private" not in text
    assert '{ name = "x", kind = "vector", size = "n" }' in text and '{ name = "alpha", kind = "float" }' in text
    assert '{ name = "k", kind = "int", min = 0, max = "n" }' in text
    contract.load(out)  # the draft parses as-is when every argument is annotated
    with pytest.raises(ValueError, match="already exists"):
        contract.init(Path(source))


def test_benchmark_workloads_follow_dims(suite):
    c = contract.load(Path(suite))
    work = contract.workloads(c, 4096, 8)
    assert work["detect_peaks"][0].shape == (4096 * 8,) and work["detect_peaks"][2] == 25
    assert work["knn_mean_distance"][0].shape == (2000, 8)  # rows capped by bench_max
    assert all(w.shape == (4096 * 8,) for w in work["haversine_km"])
    assert np.abs(work["haversine_km"][0]).max() <= 90
    report = benchmark(ROOT, "reference", 64, 2, 3, suite, "ndarray")
    assert {r["task"] for r in report["results"]} == set(c.functions)


def test_cli_contract_flow(tmp_path, capsys):
    shutil.copy(EXAMPLE / "signal_features.py", tmp_path)
    shutil.copy(EXAMPLE / "signal_features.contract.toml", tmp_path)
    path = str(tmp_path / "signal_features.contract.toml")
    assert main(["contract", "freeze", path, "--examples", "40"]) == 0
    assert main(["--suite", path, "verify", "--candidate", "reference"]) == 0
    assert main(["--suite", path, "fuzz", "--candidate", "reference", "--examples", "20", "--task", "haversine_km"]) == 0
    assert main(["contract", "freeze", path]) == 2
    capsys.readouterr()


def test_py_candidate_loads_under_its_natural_module_name(tmp_path, monkeypatch):
    path = write(tmp_path, "my_numba_like.py", "VALUE = 1\n")
    monkeypatch.delitem(sys.modules, "my_numba_like", raising=False)
    module = load_candidate(path, ROOT)
    assert module.__name__ == "my_numba_like" and sys.modules["my_numba_like"] is module
    assert load_candidate(path, ROOT) is module
