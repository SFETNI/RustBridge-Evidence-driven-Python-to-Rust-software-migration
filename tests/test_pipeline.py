"""Pipeline suites: steps tested on inputs that really reach them, fitted state, missing and unseen values, whole-pipeline tasks."""
import json
import textwrap
from pathlib import Path

import numpy as np
import pytest

from rustbridge_ml import pipeline
from rustbridge_ml.cli import main
from rustbridge_ml.eval import bench_workloads, compare, verify
from rustbridge_ml.fuzz import fuzz
from rustbridge_ml.integrity import check

ROOT = Path(__file__).resolve().parents[1]
CREDIT = ROOT / "examples/pipelines/credit_risk/credit_risk.pipeline.toml"

REFERENCE = '''
import numpy as np

def fit(table):
    x = table["x"]
    return {"median": float(np.nanmedian(x)), "mean": float(np.nanmean(x)), "std": float(np.nanstd(x)), "kinds": sorted(set(k for k in table["kind"] if k))}

def fill(x, median):
    return np.where(np.isnan(x), median, np.asarray(x, dtype=float))

def scale(filled, mean, std):
    return (filled - mean) / (std if std > 0 else 1.0)

def encode(kind, kinds):
    return np.array([kinds.index(k) if k in kinds else -1 for k in kind], dtype=np.int64)

def decide(scaled, code):
    return np.asarray(scaled) + np.asarray(code), (np.asarray(scaled) >= 0).astype(np.int64)

def predict(x, median, mean, std, kind, kinds):
    if len(x) != len(kind) or np.isinf(x).any():
        raise ValueError("malformed table")
    return decide(scale(fill(x, median), mean, std), encode(kind, kinds))
'''
CONTRACT = '''
[pipeline]
name = "toy"
reference = "toy.py"
fit = "fit"
fixtures_per_task = 4
max_rows = 6
train_rows = 10
fitted_models = 8
validates_inputs = true

[columns.x]
kind = "float"
min = -100.0
max = 100.0
missing = true

[columns.kind]
kind = "category"
values = ["a", "b", "c"]
missing = true
unseen = true

[[steps]]
name = "fill"
args = ["x", "state.median"]
outputs = ["filled"]
atol = 1e-12
rtol = 1e-12

[[steps]]
name = "scale"
args = ["filled", "state.mean", "state.std"]
outputs = ["scaled"]
atol = 1e-12
rtol = 1e-12

[[steps]]
name = "encode"
args = ["kind", "state.kinds"]
outputs = ["code"]
dtypes = ["int64"]
atol = 0.0
rtol = 0.0

[[steps]]
name = "decide"
args = ["scaled", "code"]
outputs = ["value", "positive"]
dtypes = ["float64", "int64"]
atol = 1e-9
rtol = 1e-9

[result]
outputs = ["value", "positive"]
atol = 1e-9
rtol = 1e-9
entry = "predict"
'''


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("toy")
    (folder / "toy.py").write_text(REFERENCE, encoding="utf-8")
    contract = folder / "toy.pipeline.toml"
    contract.write_text(CONTRACT, encoding="utf-8")
    summary = pipeline.freeze(contract, examples=60)
    assert set(summary["per_function"]) == {"fill", "scale", "encode", "decide", "chain", "predict"}
    return contract


def port(toy: Path, name: str, old: str = "", new: str = "") -> str:
    """The reference's own code with one change, as a candidate."""
    assert not old or REFERENCE.count(old) == 1
    path = toy.parent / f"{name}.py"
    path.write_text(REFERENCE.replace(old, new) if old else REFERENCE, encoding="utf-8")
    return str(path)


def failed(toy: Path, candidate: str, **kwargs) -> set[str]:
    report = fuzz(ROOT, candidate, suite=str(toy), examples=120, protocol="ndarray", **kwargs)
    json.dumps(report, allow_nan=False)
    assert not any(r.get("contract_mismatch") for r in report["results"])
    return {r["task"] for r in report["results"] if not r["passed"]}


def test_correct_port_passes_every_task(toy):
    candidate = port(toy, "same")
    assert verify(ROOT, candidate, suite=str(toy))["all_passed"]
    assert failed(toy, candidate) == set()
    assert failed(toy, candidate, seed=7) == set()


@pytest.mark.parametrize("name, old, new, expected", [
    ("batch_mean", "return (filled - mean)", "mean = np.mean(filled) if len(filled) else mean\n    return (filled - mean)", {"scale", "chain", "predict"}),
    ("nan_as_zero", "np.where(np.isnan(x), median,", "np.where(np.isnan(x), 0.0,", {"fill", "chain", "predict"}),
    ("no_zero_guard", "(std if std > 0 else 1.0)", "np.float64(std)", {"scale", "chain", "predict"}),
    ("float32_input", "np.asarray(x, dtype=float)", "np.asarray(x, dtype=np.float32)", {"fill", "chain", "predict"}),
    ("unseen_is_zero", "else -1", "else 0", {"encode", "chain", "predict"}),
    ("strict_compare", "np.asarray(scaled) >= 0", "np.asarray(scaled) > 0", {"decide", "chain", "predict"}),
    ("int32_codes", "for k in kind], dtype=np.int64)", "for k in kind], dtype=np.int32)", {"encode"}),
    ("accepts_infinity", " or np.isinf(x).any()", "", {"predict"}),
])
def test_planted_ml_bugs_are_rejected_in_the_right_tasks(toy, name, old, new, expected):
    assert failed(toy, port(toy, name, old, new)) == expected


def test_state_kept_from_an_earlier_model_is_rejected(toy):
    candidate = port(toy, "stale", "def encode(kind, kinds):\n", "CACHE = []\n\ndef encode(kind, kinds):\n    CACHE.append(kinds)\n    kinds = CACHE[0]\n")
    assert "encode" in failed(toy, candidate)


def test_rounding_that_crosses_a_tree_threshold_is_rejected_and_explained(tmp_path):
    """x * (1 / std) is within every step's tolerance, yet moves rows that repeat training values to another leaf."""
    source = (CREDIT.parent / "credit_risk.py").read_text(encoding="utf-8")
    assert source.count("(numeric - mean) / safe") == 1
    (tmp_path / "reciprocal.py").write_text(source.replace("(numeric - mean) / safe", "(numeric - mean) * (1.0 / safe)"), encoding="utf-8")
    # Over 40 seeds the first failing table was number 50 (median), but once number 383. Which tables are generated also depends on the
    # source files that are loaded, so with 300 tables a full test run could miss it.
    results = {r["task"]: r for r in fuzz(ROOT, str(tmp_path / "reciprocal.py"), suite=str(CREDIT), examples=600, protocol="ndarray")["results"]}
    assert {t for t, r in results.items() if not r["passed"]} == {"chain", "predict"}
    assert "Every step passed alone" in results["chain"]["note"]


def test_shrinking_stops_after_its_time_limit(toy, monkeypatch):
    monkeypatch.setattr("rustbridge_ml.fuzz.SHRINK_SECONDS", 0.0)
    report = fuzz(ROOT, port(toy, "zero3", "np.where(np.isnan(x), median,", "np.where(np.isnan(x), 0.0,"), suite=str(toy), task="fill", examples=100, protocol="ndarray")
    example = report["results"][0]["counterexample"]
    assert not report["results"][0]["passed"] and example["shrink_stopped"] and "NaN" in example["args"][0]["values"]


def test_counterexample_names_its_arguments(toy):
    report = fuzz(ROOT, port(toy, "zero2", "np.where(np.isnan(x), median,", "np.where(np.isnan(x), 0.0,"), suite=str(toy), task="predict", examples=100, protocol="ndarray")
    example = report["results"][0]["counterexample"]
    assert example["arg_names"] == ["x", "state.median", "state.mean", "state.std", "kind", "state.kinds"]
    assert example["args"][0]["values"] == ["NaN"]  # shrunk to one missing value


def test_freeze_refuses_a_reference_that_depends_on_the_batch(tmp_path):
    (tmp_path / "toy.py").write_text(REFERENCE.replace("return (filled - mean)", "mean = np.mean(filled) if len(filled) else mean\n    return (filled - mean)"), encoding="utf-8")
    (tmp_path / "toy.pipeline.toml").write_text(CONTRACT, encoding="utf-8")
    with pytest.raises(pipeline.PipelineError, match="other rows of the batch"):
        pipeline.freeze(tmp_path / "toy.pipeline.toml", examples=60)
    assert not (tmp_path / "toy.cases.json").exists()


def test_freeze_refuses_an_entry_that_disagrees_with_the_steps(tmp_path):
    (tmp_path / "toy.py").write_text(REFERENCE.replace("return decide(scale(fill(x, median)", "return decide(scale(fill(x, mean)"), encoding="utf-8")
    (tmp_path / "toy.pipeline.toml").write_text(CONTRACT, encoding="utf-8")
    with pytest.raises(pipeline.PipelineError, match="disagree"):
        pipeline.freeze(tmp_path / "toy.pipeline.toml", examples=60)


@pytest.mark.parametrize("old, new, message", [
    ('args = ["filled", "state.mean", "state.std"]', 'args = ["code", "state.mean", "state.std"]', "unknown argument 'code'"),
    ('outputs = ["code"]', 'outputs = ["filled"]', "new identifier"),
    ('entry = "predict"', 'entry = "scale"', "entry must be"),
    ('missing = true\nunseen', 'missing = 1\nunseen', "missing"),
    ('fit = "fit"', 'fit = "fit"\nrow_indep = true', "row_indep"),
    ('dtypes = ["int64"]', 'dtypes = ["int8"]', "dtypes"),
])
def test_contract_errors_are_explained(toy, tmp_path, old, new, message):
    assert CONTRACT.count(old) == 1
    (tmp_path / "toy.py").write_text(REFERENCE, encoding="utf-8")
    (tmp_path / "toy.pipeline.toml").write_text(CONTRACT.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        pipeline.load(tmp_path / "toy.pipeline.toml")


def test_comparison_rules_for_pipeline_outputs():
    rules = {"atol": 1e-3, "rtol": 1e-3, "exact_integers": True}
    nan = float("nan")
    assert compare(np.array([nan, 1.0]), np.array([nan, 1.0]), {**rules, "allow_nan": True})[0]
    assert not compare(np.array([1.0, nan]), np.array([nan, 1.0]), {**rules, "allow_nan": True})[0]
    assert not compare(np.array([nan]), np.array([nan]), rules)[0]
    assert not compare(np.array([100001]), np.array([100000]), rules)[0]  # within rtol, but integers are exact
    assert not compare(np.ones(2, np.float32), np.ones(2), {**rules, "dtypes": ["float64"]})[0]
    text = {**rules, "dtypes": ["text"]}
    assert compare(["a", None], ["a", None], text)[0] and not compare(["a", "None"], ["a", None], text)[0]


def test_typed_values_round_trip_through_json():
    values = [np.array([np.nan, np.inf, -0.0], np.float32), np.zeros((0, 3)), ["é", None], (np.array([1]), 2.5), 3]
    back = pipeline.decode(json.loads(json.dumps(pipeline.encode(values), allow_nan=False)))
    assert back[0].dtype == np.float32 and np.array_equal(back[0], values[0], equal_nan=True) and np.signbit(back[0][2])
    assert back[1].shape == (0, 3) and back[2:3] == [["é", None]] and isinstance(back[3], tuple) and back[4] == 3


def test_workloads_have_the_requested_rows_and_decide_runs(toy, tmp_path):
    _, loads = bench_workloads(ROOT, str(toy), 1, 1)
    assert set(loads) == {"fill", "scale", "encode", "decide", "chain", "predict"} and len(loads["predict"][0]) == 1
    out = tmp_path / "report.json"
    assert main(["--suite", str(toy), "--output", str(out), "decide", "--candidate", port(toy, "wrong_code", "else -1", "else 0"), "--size", "64x1",
                 "--examples", "60", "--repeats", "3", "--rounds", "2", "--cold-runs", "1"]) in (0, 1)
    verdicts = {d["task"]: d for d in json.loads(out.read_text())["decisions"]}
    assert {t for t, d in verdicts.items() if d["verdict"] == "REJECT"} == {"encode", "chain", "predict"}
    assert verdicts["scale"]["by_size"][0]["timing"]["status"] == "ok"  # one wrong step does not hide the others' timings


def test_credit_risk_example_is_frozen_and_passes():
    check(ROOT, str(CREDIT))
    assert verify(ROOT, "reference", suite=str(CREDIT))["all_passed"]
