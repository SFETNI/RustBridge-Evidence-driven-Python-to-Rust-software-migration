"""`rustbridge check-model`: right replacements pass, wrong ones are found, and the model is read correctly."""
import json

import numpy as np
import pytest

pytest.importorskip("sklearn")
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, OneHotEncoder, PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from rustbridge_ml import model_check as mc
from rustbridge_ml.cli import main

COLORS = ["blue", "green", "red"]


def table(n=400, seed=0):
    """age (whole number), price (one decimal, sometimes missing), color (text)"""
    rng = np.random.default_rng(seed)
    X = np.empty((n, 3), dtype=object)
    X[:, 0] = rng.integers(18, 90, n).astype(float)
    X[:, 1] = np.where(rng.random(n) < 0.1, np.nan, np.round(rng.uniform(0, 50, n), 1))
    X[:, 2] = rng.choice(COLORS, n)
    score = X[:, 0].astype(float) / 30 + np.nan_to_num(X[:, 1].astype(float)) / 25 + (X[:, 2] == "red")
    return X, (score + rng.normal(0, 0.4, n) > 2.8).astype(int)


def mixed(model):
    X, y = table()
    prepare = ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [0, 1]), ("t", OneHotEncoder(handle_unknown="ignore"), [2])])
    return make_pipeline(prepare, model).fit(X, y), X


def same(model):
    return lambda X: (model.predict(X), model.predict_proba(X))


def changed(report):
    return {g: c["changed"] for g, c in report["groups"].items()}


@pytest.mark.parametrize("model", [DecisionTreeClassifier(random_state=0), RandomForestClassifier(20, random_state=0), ExtraTreesClassifier(20, random_state=0),
                                   GradientBoostingClassifier(n_estimators=10, random_state=0), LogisticRegression()], ids=lambda m: type(m).__name__)
def test_same_model_passes_and_uses_every_group(model):
    pipe, X = mixed(model)
    r = mc.check_model(pipe, same(pipe), X)
    assert r["all_passed"], r["examples"][:2]
    assert r["groups"]["sample"]["rows"] == len(X) and r["groups"]["random"]["rows"] == mc.RANDOM_ROWS
    assert ("targeted" in r["groups"]) == (type(model) is not LogisticRegression)


def test_a_threshold_shifted_by_one_unit_is_found_only_at_the_split():
    X = np.array([[v] for v in (*range(0, 1001, 100), *range(1003, 2004, 100))], dtype=float)
    tree = DecisionTreeClassifier(random_state=0).fit(X, (X[:, 0] > 1000).astype(int))
    assert tree.tree_.threshold[0] == 1001.5

    def shifted(Z):
        p = (Z[:, 0] > 1002.5).astype(float)
        return p.astype(int), np.column_stack([1 - p, p])

    r = mc.check_model(tree, shifted, X, ["amount"])
    assert changed(r) == {"sample": 0, "random": 0, "targeted": 1}
    assert r["examples"][0]["to"] == 1002.0 and not r["examples"][0]["agree_beside_value"]


def test_a_tie_excuses_only_the_tied_classes():
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    tree = DecisionTreeClassifier(random_state=0).fit(X, ["a", "b", "c", "c"])  # at 0: a and b at 0.5, c at 0

    def says(label, with_probabilities):
        return lambda Z: (np.where(Z[:, 0] <= 0.5, label, "c"), tree.predict_proba(Z) if with_probabilities else None)

    for with_probabilities in (True, False):
        for label, right in (("a", True), ("b", True), ("c", False), ("no such class", False)):
            r = mc.check_model(tree, says(label, with_probabilities), X)
            assert r["all_passed"] == right, (label, with_probabilities)
            assert right or changed(r)["sample"] == 2


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint8", "bool", "float32", "float64"])
def test_the_replacement_gets_the_samples_number_type(dtype):
    X = (np.arange(40) % (2 if dtype == "bool" else 20)).reshape(-1, 1).astype(dtype)
    tree, seen = DecisionTreeClassifier(random_state=0).fit(X, X[:, 0] >= (1 if dtype == "bool" else 7)), set()

    def right(Z):
        seen.add(str(Z.dtype))
        return tree.predict(Z), None

    r = mc.check_model(tree, right, X)
    assert r["all_passed"] and seen == {dtype}
    r = mc.check_model(tree, lambda Z: (tree.predict(Z) if Z.dtype != dtype else ~tree.predict(Z), None), X)
    assert changed(r)["sample"] == len(X)


def test_large_whole_numbers_are_not_rounded():
    X = np.array([[2**53 + 1], [2**53 + 3], [5], [9]])
    tree, seen = DecisionTreeClassifier(random_state=0).fit(X, [1, 1, 0, 0]), set()
    r = mc.check_model(tree, lambda Z: (seen.update(Z[:, 0].tolist()), tree.predict(Z))[1:] + (None,), X)
    assert r["all_passed"] and {2**53 + 1, 2**53 + 3} <= seen


def test_a_wrong_comparison_is_not_called_rounding():
    X = np.array([[1], [3]])
    tree = DecisionTreeClassifier(random_state=0).fit(X, [0, 1])  # threshold 2
    for sample in (X, X.astype(float)):
        r = mc.check_model(tree, lambda Z: ((Z[:, 0] >= 2).astype(int), None), sample)
        e = r["examples"][0]
        assert changed(r)["targeted"] == 1 and e["to"] == 2 and e["agree_beside_value"]
        assert "rounding decides" not in mc.to_text(r) and "`<` instead of `<=`" in mc.to_text(r)


def test_coverage_counts_only_the_splits_that_were_tested(monkeypatch):
    rng = np.random.default_rng(42)
    X = rng.integers(0, 100, (500, 4)).astype(float)
    forest = RandomForestClassifier(5, random_state=0).fit(X, rng.integers(0, 2, 500))
    whole = mc.check_model(forest, same(forest), X)
    splits = sum(int((t.tree_.children_left >= 0).sum()) for t in forest.estimators_)
    assert whole["coverage"]["splits"] == splits and whole["coverage"]["targeted"] == whole["groups"]["targeted"]["rows"] > 100
    monkeypatch.setattr(mc, "MAX_TARGETED", 100)
    r = mc.check_model(forest, same(forest), X)
    assert r["coverage"]["targeted"] == r["groups"]["targeted"]["rows"] == 100
    assert sum(r["coverage"]["skipped"].values()) == splits - 100
    assert "limit of 100 targeted rows" in mc.to_text(r)


def test_float32_rounding_is_found_and_named():
    """Midpoints of whole numbers are whole numbers: a float64 port and the float32 tree part ways exactly there."""
    rng = np.random.default_rng(3)
    X = rng.integers(0, 60, (300, 3)).astype(float)
    y = (X[:, 0] + X[:, 1] * 0.7 + rng.normal(0, 8, 300) > 50).astype(int)
    pipe = make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=0)).fit(X, y)
    scaler, tree = pipe[0], pipe[-1].tree_

    def float64_port(Z):
        out = []
        for z in (Z - scaler.mean_) / scaler.scale_:
            n = 0
            while tree.children_left[n] >= 0:
                n = tree.children_left[n] if z[tree.feature[n]] <= tree.threshold[n] else tree.children_right[n]
            out.append(tree.value[n, 0])
        return None, np.array(out)

    r = mc.check_model(pipe, float64_port, X)
    assert changed(r)["targeted"] > 0
    assert any(e.get("agree_beside_value") for e in r["examples"])
    assert "only this exact value is treated differently. Usual causes: rounding" in mc.to_text(r)


def break_missing(X):
    X = X.copy()
    X[np.array([v != v for v in X[:, 1]]), 1] = 0.0
    return X


def break_unseen(X):
    X = X.copy()
    X[~np.isin(X[:, 2].astype(str), COLORS), 2] = "red"
    return X


@pytest.mark.parametrize("damage, kind", [(break_missing, "missing"), (break_unseen, "unseen category")])
def test_wrong_missing_and_unseen_handling_is_found(damage, kind):
    pipe, X = mixed(DecisionTreeClassifier(random_state=0))
    r = mc.check_model(pipe, lambda Z: same(pipe)(damage(Z)), X)
    assert not r["all_passed"]
    X2 = X[np.array([v == v for v in X[:, 1]])]  # no missing value in the sample: none is invented
    r2 = mc.check_model(pipe, lambda Z: same(pipe)(damage(Z)), X2)
    assert (changed(r2)["targeted"] > 0) == (kind == "unseen category")


def test_swapped_categories_are_found():
    pipe, X = mixed(RandomForestClassifier(10, random_state=0))
    swap = {"red": "blue", "blue": "red"}

    def damaged(Z):
        Z = Z.copy()
        Z[:, 2] = [swap.get(v, v) for v in Z[:, 2]]
        return same(pipe)(Z)

    assert changed(mc.check_model(pipe, damaged, X))["targeted"] > 0


def test_nan_probabilities_and_errors_count_as_changes():
    pipe, X = mixed(DecisionTreeClassifier(random_state=0))

    def nan_when_old(Z):
        label, p = same(pipe)(Z)
        p[Z[:, 0].astype(float) > 80] = np.nan
        return label, p

    def raises_when_old(Z):
        if (Z[:, 0].astype(float) > 80).any():
            raise RuntimeError("too old")
        return same(pipe)(Z)

    X = X[np.argsort(X[:, 0].astype(float))]  # the first row works
    old = int((X[:, 0].astype(float) > 80).sum())
    assert changed(mc.check_model(pipe, nan_when_old, X))["sample"] == old
    r = mc.check_model(pipe, raises_when_old, X)
    assert changed(r)["sample"] == old and "too old" in r["examples"][0]["replacement"]
    json.dumps(r, allow_nan=False)


def test_a_replacement_that_only_fails_on_batches_is_found():
    pipe, X = mixed(DecisionTreeClassifier(random_state=0))

    def one_row_only(Z):
        if len(Z) > 1:
            raise RuntimeError("one row at a time")
        return same(pipe)(Z)

    r = mc.check_model(pipe, one_row_only, X)
    assert changed(r)["sample"] == len(X) and "batch" in r["examples"][0]["replacement"]


def test_examples_are_real_changes_and_do_not_repeat():
    pipe, X = mixed(DecisionTreeClassifier(random_state=0))

    def wrong_for_the_old_and_for_30(Z):
        age = Z[:, 0].astype(float)
        return np.where((age > 80) | (age == 30), 1 - pipe.predict(Z), pipe.predict(Z)), None

    r = mc.check_model(pipe, wrong_for_the_old_and_for_30, X)
    already = set(np.flatnonzero((X[:, 0].astype(float) > 80) | (X[:, 0].astype(float) == 30)))
    changes = [e for e in r["examples"] if "column" in e]
    assert changes and not any(e["sample_row"] in already for e in changes)
    assert set(r["changes_by_column"]) == {"column 0"} == {e["column"] for e in changes}
    for group in ("random", "targeted"):
        values = [(e["column"], repr(e["to"])) for e in changes if e["group"] == group]
        assert len(values) == len(set(values))
    assert "What to do" in mc.to_text(r) and "What to do" not in mc.to_text(mc.check_model(pipe, same(pipe), X))


def test_the_replacement_cannot_change_the_users_rows(tmp_path):
    pipe, X = mixed(DecisionTreeClassifier(random_state=0))
    (tmp_path / "vandal.py").write_text("def predict(X):\n    X[:] = 0\n    return [0] * len(X)\n")
    before = X.copy()
    mc.check_model(pipe, mc.load_replacement(str(tmp_path / "vandal.py"), pipe.classes_), X)
    assert all(a == b or (a != a and b != b) for a, b in zip(before.ravel(), X.ravel()))


@pytest.mark.parametrize("scaler", [StandardScaler(), StandardScaler(with_mean=False), StandardScaler(with_std=False), RobustScaler(), RobustScaler(with_centering=False),
                                    MinMaxScaler((-1, 3)), MaxAbsScaler()], ids=str)
def test_scalers_are_read_correctly(scaler):
    X = np.random.default_rng(0).normal(5, 3, (50, 4))
    step = make_pipeline(SimpleImputer(), scaler).fit(X)
    sources = mc._trace(step, X, [mc.Source(j) for j in range(4)], set())
    again = np.column_stack([X[:, s.column] * s.scale + s.offset for s in sources])
    assert np.allclose(again, step.transform(X), atol=1e-12)


def test_column_transformer_is_read_correctly():
    X, _ = table()
    X = np.column_stack([X, X[:, 0] * 2, X[:, 0] + 1]).astype(object)
    ct = ColumnTransformer([("t", OneHotEncoder(), [2]), ("gone", "drop", [3]), ("n", make_pipeline(SimpleImputer(add_indicator=True), StandardScaler()), slice(0, 2)),
                            ("poly", PolynomialFeatures(include_bias=False), [4])], remainder="passthrough").fit(X)
    sources = mc._trace(ct, X, [mc.Source(j) for j in range(5)], set())
    Z = mc._dense(ct.transform(X)).astype(float)
    assert len(sources) == Z.shape[1] == 3 + 3 + 2
    rows = np.array([v == v for v in X[:, 1]])
    for j, s in enumerate(sources):
        if s is not None:
            want = X[rows, s.column] == s.category if s.one_hot else X[rows, s.column].astype(float) * s.scale + s.offset
            assert np.allclose(Z[rows, j], want.astype(float)), j
    assert [s is None for s in sources] == [False] * 3 + [False, False, True] + [True, True]


def test_dropped_categories_are_reported_as_not_targeted():
    X, y = table()
    pipe = make_pipeline(ColumnTransformer([("t", OneHotEncoder(drop="first"), [2])]), DecisionTreeClassifier(random_state=0)).fit(X, y)
    r = mc.check_model(pipe, same(pipe), X)
    assert r["coverage"]["targeted"] == 0 and "preprocessing not understood" in r["notes"][0]


def test_histogram_boosting_rows_follow_the_model_with_missing_values():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    X[rng.random(X.shape) < 0.15] = np.nan
    y = (np.nan_to_num(X[:, 0], nan=1.0) + np.nan_to_num(X[:, 1]) > 0.4).astype(int)
    model = HistGradientBoostingClassifier(max_iter=5, early_stopping=False, random_state=0).fit(X, y)
    for predictor in mc._trees(model):
        reached = sorted(len(rows) for _, _, rows in mc._splits([predictor], X))
        assert reached == sorted(int(n["count"]) for n in predictor.nodes if not n["is_leaf"])


def test_chosen_values_are_ones_the_column_can_hold():
    pipe, X = mixed(RandomForestClassifier(20, random_state=0))
    Z = mc._dense(pipe[:-1].transform(X))
    unseen = set()
    sources = mc._trace(pipe[:-1], X, [mc.Source(j) for j in range(3)], unseen)
    changes, coverage = mc.targeted_changes(X, Z, mc._trees(pipe[-1]), sources, mc._Columns(X), unseen, np.random.default_rng(0))
    assert unseen == {2} and coverage["targeted"] > 100
    assert {c.kind for c in changes} == {"threshold", "category", "missing", "unseen category"}
    for c in changes:
        if c.kind == "threshold":
            assert c.new == round(c.new, 0 if c.column == 0 else 1) and (18 <= c.new <= 90 if c.column == 0 else 0 <= c.new <= 50)
        elif c.kind == "category":
            assert c.new in COLORS and c.new != c.old


@pytest.mark.parametrize("change, message", [
    (lambda pipe, X: (pipe, lambda Z: (pipe.predict(Z)[:-1], None), X[:1].repeat(3, 0)[:, :2]), "takes 3 columns"),
    (lambda pipe, X: (pipe, lambda Z: (None, np.zeros((len(Z), 5))), X), "one column per class"),
    (lambda pipe, X: (pipe, lambda Z: (None, None), X), "neither labels nor probabilities"),
    (lambda pipe, X: (pipe, lambda Z: 1 / 0, X), "fails on the first sample row"),
    (lambda pipe, X: (SimpleImputer(), same(pipe), X), "fitted single-output classifier"),
], ids=["columns", "shape", "nothing", "raises", "not a classifier"])
def test_unusable_input_is_an_error_not_a_verdict(change, message):
    pipe, X = mixed(DecisionTreeClassifier(random_state=0))
    with pytest.raises(ValueError, match=message):
        mc.check_model(*change(pipe, X))


def test_a_replacement_file_can_import_its_neighbour(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.path", list(__import__("sys").path))
    (tmp_path / "neighbour_of_port.py").write_text("ANSWER = 7\n")
    (tmp_path / "port_with_neighbour.py").write_text("import neighbour_of_port\ndef predict(X):\n    return [neighbour_of_port.ANSWER] * len(X)\n")
    label, prob = mc.load_replacement(str(tmp_path / "port_with_neighbour.py"), np.array([0, 1]))(np.zeros((2, 1)))
    assert label == [7, 7] and prob is None


@pytest.mark.parametrize("zipmap", [True, False], ids=["dictionaries", "array"])
@pytest.mark.parametrize("grouped", [True, False], ids=["one input per type", "one input per column"])
def test_onnx_files(tmp_path, zipmap, grouped):
    pytest.importorskip("onnxruntime")
    to_onnx = pytest.importorskip("skl2onnx").to_onnx
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType

    pipe, X = mixed(LogisticRegression())
    types = [("n", FloatTensorType([None, 2])), ("t", StringTensorType([None, 1]))]
    if not grouped:
        types = [("a", FloatTensorType([None, 1])), ("b", FloatTensorType([None, 1])), ("c", StringTensorType([None, 1]))]
    path = tmp_path / "m.onnx"
    path.write_bytes(to_onnx(pipe, initial_types=types, options={id(pipe): {"zipmap": zipmap}}).SerializeToString())
    r = mc.check_model(pipe, mc.load_replacement(str(path), pipe.classes_), X)
    assert r["all_passed"], r["examples"][:2]
    other, _ = mixed(LogisticRegression(C=0.001))
    assert not mc.check_model(other, mc.load_replacement(str(path), pipe.classes_), X)["all_passed"]
    path.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="cannot load"):
        mc.load_replacement(str(path), pipe.classes_)


def test_command_line_with_csv(tmp_path, capsys):
    pipe, X = mixed(DecisionTreeClassifier(random_state=0))
    joblib.dump(pipe, tmp_path / "m.joblib")
    lines = ["age,price,color,target"] + [f"{a:.0f},{'' if b != b else b},{c},1" for a, b, c in X]
    (tmp_path / "rows.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    body = "import joblib\nM = joblib.load(r'{}')\ndef predict(X):\n    return {}\n"
    (tmp_path / "good_port.py").write_text(body.format(tmp_path / "m.joblib", "M.predict(X)"), encoding="utf-8")
    (tmp_path / "bad_port.py").write_text(body.format(tmp_path / "m.joblib", "1 - M.predict(X)"), encoding="utf-8")
    call = ["check-model", str(tmp_path / "m.joblib"), "--data", str(tmp_path / "rows.csv"), "--replacement"]
    assert main([*call, str(tmp_path / "good_port.py"), "--drop", "target"]) == 0
    assert "NO DIFFERENCE FOUND" in capsys.readouterr().out
    assert main(["--output", str(tmp_path / "r.json"), *call, str(tmp_path / "bad_port.py"), "--drop", "target"]) == 1
    assert "CHANGED" in capsys.readouterr().out
    assert json.loads((tmp_path / "r.json").read_text())["groups"]["sample"]["changed"] == len(X)
    assert main([*call, str(tmp_path / "good_port.py")]) == 2 and "--drop" in capsys.readouterr().err
    assert main([*call, str(tmp_path / "good_port.py"), "--drop", "nope"]) == 2
