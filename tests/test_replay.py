"""Saved failures: exact inputs, reproducible on their own, and usable without scikit-learn."""
import json

import numpy as np
import pytest

from rustbridge_ml import replay
from rustbridge_ml.cli import main


def right(X):
    return (X[:, 0] > 2).astype(int), None


def wrong(X):
    return (X[:, 0] >= 2).astype(int), None


def port(path, body):
    path.write_text(f"import numpy as np\ndef predict(X):\n    {body}\n", encoding="utf-8")
    return str(path)


def saved(tmp_path, **changes):
    """A file written by hand: the format is a promise, so it is spelled out here."""
    content = {"format": "rustbridge-failures/1", "model": {"type": "DecisionTreeClassifier", "file": "m.joblib", "sha256": None},
               "replacement": {"file": "port.py", "sha256": None}, "versions": {}, "tolerance": 0.01, "classes": [0, 1],
               "input": {"kind": "array", "dtype": "int64"}, "columns": [{"name": "count"}],
               "cases": [{"name": "sample row 0 with count = 2 (was 1)", "row": {"count": 2}, "expected": {"label": 0, "probabilities": [1.0, 0.0]}, "replacement": 1}]}
    path = tmp_path / "failures.json"
    path.write_text(json.dumps(content | changes), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------- without scikit-learn


def test_replay_needs_only_the_file_and_the_replacement(tmp_path, capsys):
    path = saved(tmp_path)
    good, bad = port(tmp_path / "good_replay_port.py", "return (X[:, 0] > 2).astype(int)"), port(tmp_path / "bad_replay_port.py", "return (X[:, 0] >= 2).astype(int)")
    assert main(["replay", str(path), "--replacement", good]) == 0
    assert "FIXED" in capsys.readouterr().out
    assert main(["replay", str(path), "--replacement", bad]) == 1
    out = capsys.readouterr().out
    assert "STILL CHANGED: 1 of 1" in out and "count = 2 (was 1)" in out and "scikit-learn: 0   replacement: 1" in out


def test_the_test_helper(tmp_path):
    path = saved(tmp_path)
    replay.assert_fixed(path, right)
    with pytest.raises(AssertionError, match="STILL CHANGED: 1 of 1"):
        replay.assert_fixed(path, wrong)


def test_a_replacement_that_fails_is_not_fixed(tmp_path):
    def broken(X):
        raise RuntimeError("no such luck")

    r = replay.replay(saved(tmp_path), broken)
    assert not r["all_passed"] and "no such luck" in r["cases"][0]["replacement"]


@pytest.mark.parametrize("change", [{"format": "rustbridge-failures/9"}, {"cases": []}, {"columns": [{"name": "other"}]}, {"classes": None},
                                    {"input": {"kind": "array", "dtype": "no such type"}}], ids=["format", "no cases", "columns", "classes", "dtype"])
def test_a_damaged_file_is_refused_and_never_counts_as_fixed(tmp_path, change, capsys):
    good = port(tmp_path / "good_replay_port2.py", "return (X[:, 0] > 2).astype(int)")
    assert main(["replay", str(saved(tmp_path, **change)), "--replacement", good]) == 2
    assert "failures.json" in capsys.readouterr().err


def test_files_that_are_missing_or_not_json(tmp_path, capsys):
    (tmp_path / "text.json").write_text("hello", encoding="utf-8")
    for name in ("absent.json", "text.json"):
        assert main(["replay", str(tmp_path / name), "--replacement", "x.py"]) == 2
        assert name in capsys.readouterr().err


@pytest.mark.parametrize("X", [np.array([[0.1 + 0.2, np.nan, -0.0, np.inf, 5e-324]]), np.array([[0.1, np.nan, 16777216.0]], dtype=np.float32), np.array([[2**53 + 1, -3]]),
                               np.array([[2**64 - 1]], dtype=np.uint64), np.array([[True, False]]), np.array([["é \"x\"", None, np.nan, 3, 2.5, True, -np.inf]], dtype=object)],
                         ids=["float64", "float32", "int64", "uint64", "bool", "object"])
def test_arrays_come_back_exactly(X):
    spec = json.loads(json.dumps(replay._describe(X, [f"c{j}" for j in range(X.shape[1])]), allow_nan=False))
    back = replay._input(spec, json.loads(json.dumps(replay._row(X, spec), allow_nan=False)))
    assert back.dtype == X.dtype and back.shape == X.shape
    assert [repr(v) for v in back[0].tolist()] == [repr(v) for v in X[0].tolist()]


def test_data_frames_come_back_exactly():
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"n": pd.Series([7], dtype="int32"), "x": pd.Series([0.1], dtype="float32"), "gap": [np.nan], "maybe": pd.array([None], dtype="Int64"), "flag": [True],
                      "text": ["Zürich"], "none": pd.Series([None], dtype=object), "day": pd.to_datetime(["2026-12-15 10:11:12.5"]), "zone": pd.to_datetime(["2026-12-15"]).tz_localize("Europe/Berlin"),
                      "kind": pd.Categorical(["b"], categories=["c", "b", "a"], ordered=True), "level": pd.Categorical([2], categories=[1, 2, 3])})
    spec = json.loads(json.dumps(replay._describe(X, list(X.columns)), allow_nan=False))
    back = replay._input(spec, json.loads(json.dumps(replay._row(X, spec), allow_nan=False)))
    pd.testing.assert_frame_equal(back, X)


def test_missing_text_saved_with_pandas_3_stays_missing_in_every_version():
    pd = pytest.importorskip("pandas")
    back = replay._input({"input": {"kind": "dataframe"}, "columns": [{"name": "city", "dtype": "str"}]}, {"city": {"float": "nan"}})
    assert pd.isna(back["city"][0])


def test_values_that_cannot_be_saved_are_named():
    X = np.array([[1.0, 2 + 3j]], dtype=object)
    with pytest.raises(ValueError, match="z.*complex"):
        replay._row(X, replay._describe(X, ["a", "z"]))


# ------------------------------------------------------------------------------------- with scikit-learn


@pytest.fixture
def tree(tmp_path):
    pytest.importorskip("sklearn")
    import joblib
    from sklearn.tree import DecisionTreeClassifier

    X = np.array([[1], [3]])
    model = DecisionTreeClassifier(random_state=0).fit(X, [0, 1])  # threshold 2
    joblib.dump(model, tmp_path / "m.joblib")
    np.save(tmp_path / "rows.npy", X)
    return model


def call(tmp_path, replacement, name="failures.json"):
    return ["check-model", str(tmp_path / "m.joblib"), "--data", str(tmp_path / "rows.npy"), "--replacement", replacement, "--save-failures", str(tmp_path / name)]


def test_save_repair_and_replay(tmp_path, tree, capsys):
    bad, good = port(tmp_path / "bad_replay_port3.py", "return (X[:, 0] >= 2).astype(int)"), port(tmp_path / "good_replay_port3.py", "return (X[:, 0] > 2).astype(int)")
    path = tmp_path / "failures.json"
    assert main(call(tmp_path, bad)) == 1
    out, content = capsys.readouterr().out, json.loads(path.read_text(encoding="utf-8"))
    assert "rows from your data" in out and [c["row"] for c in content["cases"]] == [{"column 0": 2}]
    assert str(tmp_path) not in path.read_text(encoding="utf-8") and content["model"]["file"] == "m.joblib"  # no personal paths in a file made to be shared
    assert main(["replay", str(path), "--replacement", bad]) == 1
    assert "same file as when the failures were saved" in capsys.readouterr().out
    for more in ([], ["--model", str(tmp_path / "m.joblib")]):
        assert main(["replay", str(path), "--replacement", good, *more]) == 0
    before = path.read_bytes()
    assert main(call(tmp_path, bad)) == 2 and path.read_bytes() == before  # saved cases are never overwritten


def test_nothing_is_written_when_nothing_changed(tmp_path, tree, capsys):
    assert main(call(tmp_path, port(tmp_path / "good_replay_port4.py", "return (X[:, 0] > 2).astype(int)"))) == 0
    assert not (tmp_path / "failures.json").exists() and "no failures to save" in capsys.readouterr().out


def test_a_failure_that_needs_a_batch_is_not_saved_as_a_row(tmp_path, tree, capsys):
    assert main(call(tmp_path, port(tmp_path / "batch_replay_port.py", "return (X[:, 0] <= 2).astype(int) if len(X) > 1 else (X[:, 0] > 2).astype(int)"))) == 1
    assert not (tmp_path / "failures.json").exists()
    assert "2 failures did not happen again when their rows were sent alone, so they were not saved" in capsys.readouterr().out


def test_another_model_is_refused(tmp_path, tree, capsys):
    import joblib
    from sklearn.tree import DecisionTreeClassifier

    assert main(call(tmp_path, port(tmp_path / "bad_replay_port5.py", "return (X[:, 0] >= 2).astype(int)"))) == 1
    joblib.dump(DecisionTreeClassifier(random_state=0).fit([[1], [2]], [0, 1]), tmp_path / "new.joblib")  # says 1 at 2
    good = port(tmp_path / "good_replay_port5.py", "return (X[:, 0] > 2).astype(int)")
    capsys.readouterr()
    assert main(["replay", str(tmp_path / "failures.json"), "--replacement", good, "--model", str(tmp_path / "new.joblib")]) == 2
    assert "no longer gives the saved answers" in capsys.readouterr().err


def test_a_pipeline_with_text_and_missing_values(tmp_path, capsys):
    pytest.importorskip("sklearn")
    pd = pytest.importorskip("pandas")
    import joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"age": rng.integers(18, 90, 300), "price": np.where(rng.random(300) < 0.1, np.nan, rng.uniform(0, 50, 300).round(1)), "color": rng.choice(["blue", "red"], 300)})
    y = np.where(X["age"] + X["price"].fillna(20) > 80, "yes", "no")
    model = make_pipeline(ColumnTransformer([("n", SimpleImputer(), ["age", "price"]), ("t", OneHotEncoder(handle_unknown="ignore"), ["color"])]), RandomForestClassifier(5, random_state=0)).fit(X, y)
    joblib.dump(model, tmp_path / "m.joblib")
    X.to_csv(tmp_path / "rows.csv", index=False)
    (tmp_path / "zero_replay_port.py").write_text(f"import joblib\nM = joblib.load(r'{tmp_path / 'm.joblib'}')\ndef predict_proba(X):\n    return M.predict_proba(X.assign(price=X['price'].fillna(0)))\n", encoding="utf-8")
    path = tmp_path / "failures.json"
    assert main(["check-model", str(tmp_path / "m.joblib"), "--data", str(tmp_path / "rows.csv"), "--replacement", str(tmp_path / "zero_replay_port.py"), "--save-failures", str(path)]) == 1
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    assert cases and all(c["row"]["price"] == {"float": "nan"} and isinstance(c["row"]["age"], int) for c in cases)
    replay.assert_fixed(path, lambda Z: (model.predict(Z), model.predict_proba(Z)), model)
    assert not replay.replay(path, str(tmp_path / "zero_replay_port.py"), model)["all_passed"]


def test_an_onnx_file(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    to_onnx = pytest.importorskip("skl2onnx").to_onnx
    import joblib
    from sklearn.tree import DecisionTreeClassifier

    X = np.array([[1.0], [3.0]], dtype=np.float32)
    models = {name: DecisionTreeClassifier(random_state=0).fit(X, y) for name, y in (("right", ["a", "b"]), ("wrong", ["b", "a"]))}
    for name, model in models.items():
        (tmp_path / f"{name}.onnx").write_bytes(to_onnx(model, X[:1]).SerializeToString())
    joblib.dump(models["right"], tmp_path / "m.joblib")
    np.save(tmp_path / "rows.npy", X)
    assert main(call(tmp_path, str(tmp_path / "wrong.onnx"))) == 1
    assert main(["replay", str(tmp_path / "failures.json"), "--replacement", str(tmp_path / "wrong.onnx")]) == 1
    assert main(["replay", str(tmp_path / "failures.json"), "--replacement", str(tmp_path / "right.onnx"), "--model", str(tmp_path / "m.joblib")]) == 0
