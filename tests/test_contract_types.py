"""Contracts 0.2: integer arrays, multiple outputs, dependency hashing and stricter validation."""
import json
from pathlib import Path

import numpy as np
import pytest

from rustbridge_ml import contract
from rustbridge_ml.eval import compare, verify
from rustbridge_ml.fuzz import fuzz
from rustbridge_ml.integrity import check

ROOT = Path(__file__).resolve().parents[1]

REFERENCE = '''
import numpy as np
from helpers import check_values


def _index(idx, n):
    a = np.asarray(idx)
    if a.ndim == 1 and a.size == 0:
        return np.zeros(0, dtype=np.int64)  # an empty list carries no dtype (list protocol, JSON fixed cases)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError("idx: expected a 1-D integer array")
    if a.size and (a.min() < 0 or a.max() > n - 1):
        raise ValueError("idx: out of range")
    return a.astype(np.int64)


def gather(x, idx):
    """x[idx] for a float vector x and an integer index vector."""
    a = check_values(x)
    return a[_index(idx, a.size)]


def split_sign(x):
    """(indices of negative values, the absolute values): two outputs of different shapes and dtypes."""
    a = check_values(x)
    return np.flatnonzero(a < 0).astype(np.int64), np.abs(a)
'''

HELPERS = '''
import numpy as np


def check_values(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all() or np.abs(a).max() > 1e3:
        raise ValueError("x: expected a nonempty finite vector with abs <= 1e3")
    return a
'''

CONTRACT = '''
[suite]
name = "typed"
reference = "typed.py"
depends = ["helpers.py"]
fixtures_per_function = 6

[functions.gather]
atol = 0.0
rtol = 0.0
validates_inputs = true
dims = { n = { min = 1, max = 12 }, m = { min = 0, max = 12 } }
args = [
  { name = "x", kind = "vector", size = "n", min = -1e3, max = 1e3 },
  { name = "idx", kind = "vector", size = "m", dtype = "int", min = 0, max = "n-1", strict_type = true },
]

[functions.split_sign]
atol = 0.0
rtol = 0.0
validates_inputs = true
outputs = 2
dims = { n = { min = 1, max = 12 } }
args = [{ name = "x", kind = "vector", size = "n", min = -1e3, max = 1e3 }]
'''

BUGGY = '''
import numpy as np
import typed as ref


def gather(x, idx):
    return np.asarray(x, dtype=np.float64)[np.asarray(idx).astype(np.int64)]   # accepts float and bool indices


def split_sign(x):
    neg, mag = ref.split_sign(x)
    return neg.astype(np.float64), mag                                          # indices as floats
'''


@pytest.fixture(scope="module")
def typed(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("typed")
    (d / "typed.py").write_text(REFERENCE, encoding="utf-8")
    (d / "helpers.py").write_text(HELPERS, encoding="utf-8")
    (d / "typed.contract.toml").write_text(CONTRACT, encoding="utf-8")
    summary = contract.freeze(d / "typed.contract.toml", examples=60)
    assert summary["per_function"]["gather"]["valid"] == 6 and summary["per_function"]["gather"]["invalid"] >= 3
    return d


def test_integer_arrays_and_tuples_freeze_and_verify(typed):
    suite = str(typed / "typed.contract.toml")
    assert set(check(ROOT, suite)) == {"typed.py", "typed.contract.toml", "typed.cases.json", "helpers.py"}
    cases = json.loads((typed / "typed.cases.json").read_text())["cases"]
    valid = [c for c in cases if c["task"] == "split_sign" and "expected" in c]
    assert valid and all(len(c["expected"]) == 2 for c in valid)
    assert verify(ROOT, "reference", suite=suite)["all_passed"]


@pytest.mark.parametrize("protocol", ["ndarray", "list"])
def test_reference_fuzzes_clean_including_empty_index_arrays(typed, protocol):
    report = fuzz(ROOT, "reference", suite=str(typed / "typed.contract.toml"), examples=60, protocol=protocol)
    assert report["all_passed"], report["results"]


def test_fuzz_catches_lenient_index_types_and_wrong_output_dtype(typed, monkeypatch):
    monkeypatch.syspath_prepend(str(typed))
    path = typed / "buggy_typed.py"
    path.write_text(BUGGY, encoding="utf-8")
    results = {r["task"]: r for r in fuzz(ROOT, str(path), suite=str(typed / "typed.contract.toml"), examples=60, protocol="ndarray")["results"]}
    assert not results["gather"]["passed"] and results["gather"]["counterexample"]["phase"] == "invalid"
    assert not results["split_sign"]["passed"] and "integer output" in results["split_sign"]["counterexample"]["reason"]


def test_changing_a_declared_dependency_breaks_integrity(typed, tmp_path):
    for name in ("typed.py", "helpers.py", "typed.contract.toml", "typed.cases.json", "typed.frozen.sha256.json"):
        (tmp_path / name).write_bytes((typed / name).read_bytes())
    check(ROOT, str(tmp_path / "typed.contract.toml"))
    (tmp_path / "helpers.py").write_text(HELPERS.replace("1e3", "1e4"), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity failed: helpers.py"):
        check(ROOT, str(tmp_path / "typed.contract.toml"))


def write_suite(tmp_path: Path, reference: str, functions: str) -> Path:
    (tmp_path / "m.py").write_text(reference, encoding="utf-8")
    path = tmp_path / "m.contract.toml"
    path.write_text('[suite]\nname = "m"\nreference = "m.py"\n\n' + functions, encoding="utf-8")
    return path


@pytest.mark.parametrize("snippet, message", [
    ('args = [{ name = "x", kind = "vector", size = "n", dtype = "complex" }]', "dtype must be one of"),
    ('args = [{ name = "x", kind = "vector", size = "n", strict_type = true }]', "strict_type` applies to integer"),
    ('args = [{ name = "a", kind = "float", min = 0.0, max = 1.0, exclusive_max = true, bench = 1.0 }]', "bench = 1.0 is outside"),
    ('args = [{ name = "k", kind = "int", min = 0, max = 5, bench = 9 }]', "bench = 9 is above max"),
    ('args = [{ name = "k", kind = "int", min = 2, max = "n-1" }]', "below min = 2"),
    ('validates_inputs = "false"\nargs = [{ name = "a", kind = "float" }]', "must be true or false"),
    ('skip_invalid = "range"\nargs = [{ name = "a", kind = "float" }]', "list of strings"),
    ('outputs = 0\nargs = [{ name = "a", kind = "float" }]', "outputs must be an integer >= 1"),
])
def test_parser_rejects_inconsistent_contracts(tmp_path, snippet, message):
    path = write_suite(tmp_path, "def f(x):\n    return x\n", "[functions.f]\natol = 0.0\nrtol = 0.0\ndims = { n = { min = 1 } }\n" + snippet + "\n")
    with pytest.raises(ValueError, match=message):
        contract.load(path)


def test_missing_dependency_is_reported(tmp_path):
    (tmp_path / "m.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    path = tmp_path / "m.contract.toml"
    path.write_text('[suite]\nname = "m"\nreference = "m.py"\ndepends = ["nope.py"]\n[functions.f]\natol = 0.0\nrtol = 0.0\nargs = [{ name = "a", kind = "float" }]\n')
    with pytest.raises(ValueError, match="dependency file"):
        contract.load(path)


@pytest.mark.parametrize("reference, arg, message", [
    ("import numpy as np\ndef f(a):\n    return np.nan\n", '{ name = "a", kind = "float" }', "cannot compare"),
    ("def f(a):\n    return (a, a)\n", '{ name = "a", kind = "float" }', "declare `outputs = 2`"),
    ("import numpy as np\ndef f(x):\n    np.asarray(x)[...] = 0.0\n    return 1.0\n", '{ name = "x", kind = "vector", size = "n" }', "modified its input"),
])
def test_freeze_rejects_unusable_reference_behaviour(tmp_path, reference, arg, message):
    path = write_suite(tmp_path, reference, f"[functions.f]\natol = 0.0\nrtol = 0.0\ndims = {{ n = {{ min = 1 }} }}\nargs = [{arg}]\n")
    with pytest.raises(ValueError, match=message):
        contract.freeze(path, examples=20)


def test_workload_for_integer_index_arrays_respects_dim_bounds(typed):
    c = contract.load(typed / "typed.contract.toml")
    x, idx = contract.workloads(c, 64, 4)["gather"]
    assert x.shape == (256,) and idx.dtype == np.int64 and idx.shape == (256,) and 0 <= idx.min() and idx.max() <= 255


def test_compare_integers_exactly_and_outputs_per_element():
    big = 2**53
    assert not compare(np.array([big + 1]), np.array([big]), {"atol": 0.0, "rtol": 0.0})[0]
    assert compare(np.array([1, 2], dtype=np.int32), [1, 2], {"atol": 0.0, "rtol": 0.0})[0]
    assert compare(np.array([1.0]), [1], {"atol": 0.0, "rtol": 0.0})[1] == "expected an integer output, got float64"
    two = {"atol": 0.0, "rtol": 0.0, "outputs": 2}
    assert compare((np.array([0]), np.array([1.5, 2.0])), [[0], [1.5, 2.0]], two)[0]
    assert compare((np.array([0]), np.array([1.5, 2.5])), [[0], [1.5, 2.0]], two)[1] == "output 1: numeric mismatch"
    assert compare(np.array([0, 1]), [[0], [1]], two)[1] == "expected a tuple of 2 outputs"


def test_built_in_suites_outside_the_repository_are_explained(tmp_path):
    for suite in ("core-v1", "loops-v1"):
        with pytest.raises(ValueError, match="in the RustBridge repository"):
            check(tmp_path, suite)
    (tmp_path / "benchmarks").mkdir()  # a repository without its manifest must still fail
    with pytest.raises(ValueError, match="no integrity manifest"):
        check(tmp_path, "core-v1")
