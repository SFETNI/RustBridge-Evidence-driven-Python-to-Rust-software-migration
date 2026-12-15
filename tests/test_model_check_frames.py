"""`rustbridge check-model` for models fitted on a pandas DataFrame."""
import numpy as np
import pytest

pytest.importorskip("sklearn")
pd = pytest.importorskip("pandas")
import joblib
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from rustbridge_ml import model_check as mc
from rustbridge_ml.cli import main


def frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "age": rng.integers(18, 90, n),
        "price": np.where(rng.random(n) < 0.1, np.nan, np.round(rng.uniform(0, 50, n), 1)),
        "rate": np.round(rng.uniform(0, 1, n), 2).astype(np.float32),
        "member": rng.random(n) < 0.5,
        "color": rng.choice(["blue", "green", "red"], n),
        "note": "free text",
    })
    score = X["age"] / 30 + X["price"].fillna(0) / 25 + X["rate"] + (X["color"] == "red") + 0.3 * X["member"]
    return X, (score + rng.normal(0, 0.4, n) > 3.4).astype(int).to_numpy()


NUMBERS, TEXT = ["age", "price", "rate", "member"], ["color"]


def fitted(model=None, numbers=NUMBERS, text=TEXT, X=None):
    data, y = frame()
    prepare = ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers), ("t", OneHotEncoder(handle_unknown="ignore"), text)])
    X = data if X is None else X
    return make_pipeline(prepare, DecisionTreeClassifier(random_state=0) if model is None else model).fit(X, y), X


def same(model):
    return lambda X: (model.predict(X), model.predict_proba(X))


def targeted(r):
    return r["groups"]["targeted"]["changed"]


@pytest.mark.parametrize("numbers, text", [(NUMBERS, TEXT), ([0, 1, 2, 3], [4]), (slice("age", "member"), [False] * 4 + [True, False]),
                                           (make_column_selector(dtype_include=["number", "bool"]), make_column_selector(pattern="color"))],
                         ids=["names", "positions", "slice and mask", "selector"])
def test_columns_may_be_chosen_in_any_way(numbers, text):
    pipe, X = fitted(numbers=numbers, text=text)
    r = mc.check_model(pipe, same(pipe), X)
    assert r["all_passed"], r["examples"][:2]
    assert r["coverage"]["targeted"] == r["coverage"]["splits"] > 10, r["coverage"]


def test_the_replacement_gets_the_same_kind_of_table():
    pipe, X = fitted()
    seen = []

    def spy(Z):
        seen.append(dict(Z.dtypes))
        return same(pipe)(Z)

    mc.check_model(pipe, spy, X)
    assert all(s == dict(X.dtypes) for s in seen)


def test_extra_columns_and_column_order_do_not_matter():
    pipe, X = fitted()
    r = mc.check_model(pipe, same(pipe), X.assign(target=1)[["target", *reversed(X.columns)]])
    assert r["all_passed"] and "target" not in str(r["examples"])
    with pytest.raises(ValueError, match="no column named age"):
        mc.check_model(pipe, same(pipe), X.drop(columns="age"))
    with pytest.raises(ValueError, match="must be a DataFrame"):
        mc.check_model(pipe, same(pipe), X.to_numpy())


def damage_missing(X):
    return X.assign(price=X["price"].fillna(0.0))


def damage_unseen(X):
    return X.assign(color=X["color"].where(X["color"].isin(["blue", "green", "red"]), "red"))


def damage_flag(X):
    return X.assign(member=~X["member"])


@pytest.mark.parametrize("damage", [damage_missing, damage_unseen, damage_flag])
def test_wrong_replacements_are_found(damage):
    pipe, X = fitted(RandomForestClassifier(20, random_state=0))
    assert targeted(mc.check_model(pipe, lambda Z: same(pipe)(damage(Z)), X)) > 0


def test_rounding_on_a_whole_number_column_is_named():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.integers(0, 60, (300, 3)), columns=["a", "b", "c"])
    y = (X["a"] + X["b"] * 0.7 + rng.normal(0, 8, 300) > 50).astype(int)
    pipe = make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=0)).fit(X, y)
    tree = pipe[-1].tree_

    def float64_port(Z):
        out = []
        for z in (Z.to_numpy(dtype=float) - pipe[0].mean_) / pipe[0].scale_:
            n = 0
            while tree.children_left[n] >= 0:
                n = tree.children_left[n] if z[tree.feature[n]] <= tree.threshold[n] else tree.children_right[n]
            out.append(tree.value[n, 0])
        return None, np.array(out)

    r = mc.check_model(pipe, float64_port, X)
    assert targeted(r) > 0 and any(e.get("agree_beside_value") for e in r["examples"])


def recolored(X, change):
    """`X` with `change` applied to each color, keeping None and the column's type (pandas' own methods turn None into NaN)."""
    return X.assign(color=pd.Series([change(c) for c in X["color"]], index=X.index, dtype=object).astype(X["color"].dtype))


@pytest.mark.parametrize("dtype, marker", [("category", np.nan), ("object", None), ("object", np.nan), ("str", np.nan)], ids=["category", "None", "NaN", "str"])
def test_text_types_with_missing_values(dtype, marker):
    X, y = frame()
    colors = pd.Series([marker if i % 9 == 0 else c for i, c in enumerate(X["color"])], dtype=object)
    if dtype == "str" and not hasattr(pd, "StringDtype"):
        pytest.skip("no text type in this pandas")
    X["color"] = colors.astype(pd.StringDtype(na_value=np.nan) if dtype == "str" and pd.__version__ >= "3" else "object" if dtype == "str" else dtype)
    text = make_pipeline(SimpleImputer(strategy="constant", fill_value="none", missing_values=marker), OneHotEncoder(handle_unknown="ignore"))
    pipe = make_pipeline(ColumnTransformer([("t", text, ["color"]), ("n", "passthrough", ["age"])]), DecisionTreeClassifier(random_state=0)).fit(X, y)
    r = mc.check_model(pipe, same(pipe), X)
    assert r["all_passed"] and r["coverage"]["targeted"] == r["coverage"]["splits"], (r["examples"][:1], r["coverage"])
    for wrong in (lambda c: "blue" if c == "red" else c, lambda c: "green" if c is None or c != c else c):
        assert targeted(mc.check_model(pipe, lambda Z: same(pipe)(recolored(Z, wrong)), X)) > 0


def test_nullable_whole_numbers():
    X, y = frame()
    X["age"] = X["age"].astype("Int64").where(X.index % 7 != 0)
    pipe = make_pipeline(ColumnTransformer([("n", SimpleImputer(strategy="median"), ["age", "price"])]), DecisionTreeClassifier(random_state=0)).fit(X, y)
    r = mc.check_model(pipe, same(pipe), X)
    assert r["all_passed"] and r["coverage"]["targeted"] > 0
    assert targeted(mc.check_model(pipe, lambda Z: same(pipe)(Z.assign(age=Z["age"].fillna(18))), X)) > 0


def test_boosting_with_its_own_categories_is_compared_but_not_targeted():
    X, y = frame()
    X = X[["age", "price", "color"]].astype({"color": "category"})
    model = HistGradientBoostingClassifier(max_iter=5, categorical_features="from_dtype", random_state=0).fit(X, y)
    r = mc.check_model(model, same(model), X)
    assert r["all_passed"] and "targeted" not in r["groups"] and "no tree splits to target" in r["notes"][0]


def test_command_line_needs_no_drop(tmp_path, capsys):
    pipe, X = fitted()
    joblib.dump(pipe, tmp_path / "m.joblib")
    X.assign(target=1).to_csv(tmp_path / "rows.csv", index=False)
    body = "import joblib\nM = joblib.load(r'{}')\ndef predict(X):\n    return {}\n"
    (tmp_path / "good_frame_port.py").write_text(body.format(tmp_path / "m.joblib", "M.predict(X)"), encoding="utf-8")
    (tmp_path / "bad_frame_port.py").write_text(body.format(tmp_path / "m.joblib", "M.predict(X.assign(age=X['age'] + 1))"), encoding="utf-8")
    call = ["check-model", str(tmp_path / "m.joblib"), "--data", str(tmp_path / "rows.csv"), "--replacement"]
    assert main([*call, str(tmp_path / "good_frame_port.py")]) == 0
    assert main([*call, str(tmp_path / "bad_frame_port.py")]) == 1
    assert "CHANGED" in capsys.readouterr().out


def test_onnx_file_with_named_inputs(tmp_path):
    pytest.importorskip("onnxruntime")
    to_onnx = pytest.importorskip("skl2onnx").to_onnx
    from skl2onnx.common.data_types import FloatTensorType, Int64TensorType, StringTensorType

    X, y = frame()
    prepare = ColumnTransformer([("a", StandardScaler(), ["age"]), ("p", make_pipeline(SimpleImputer(), StandardScaler()), ["price"]), ("t", OneHotEncoder(handle_unknown="ignore"), ["color"])])
    pipe = make_pipeline(prepare, RandomForestClassifier(10, random_state=0)).fit(X, y)
    types = [("age", Int64TensorType([None, 1])), ("price", FloatTensorType([None, 1])), ("color", StringTensorType([None, 1]))]
    (tmp_path / "m.onnx").write_bytes(to_onnx(pipe, initial_types=types).SerializeToString())
    r = mc.check_model(pipe, mc.load_replacement(str(tmp_path / "m.onnx"), pipe.classes_), X, tolerance=1.0)
    assert r["groups"]["sample"]["changed"] <= len(X) * 0.02  # it runs; rounding may change a few rows


def test_date_columns_are_carried_along():
    X, y = frame()
    X["since"] = pd.Series(pd.date_range("2020-01-01", periods=len(X))).where(X.index % 5 != 0)
    prepare = ColumnTransformer([("n", SimpleImputer(), ["age", "price"])])  # drops the date
    pipe = make_pipeline(prepare, DecisionTreeClassifier(random_state=0)).fit(X, y)
    seen = []
    r = mc.check_model(pipe, lambda Z: (seen.append(Z["since"].dtype), same(pipe)(Z))[1], X)
    assert r["all_passed"] and set(seen) == {X["since"].dtype}


def test_repeated_column_names_are_refused():
    pipe, X = fitted()
    with pytest.raises(ValueError, match="same name"):
        mc.check_model(pipe, same(pipe), pd.concat([X, X[["age"]] + 1], axis=1))


def test_pandas_na_in_an_object_column():
    X, y = frame()
    X["color"] = pd.Series([pd.NA if i % 9 == 0 else c for i, c in enumerate(X["color"])], dtype=object)
    text = make_pipeline(SimpleImputer(strategy="constant", fill_value="none", missing_values=pd.NA), OneHotEncoder(handle_unknown="ignore"))
    pipe = make_pipeline(ColumnTransformer([("t", text, ["color"]), ("n", "passthrough", ["age"])]), DecisionTreeClassifier(random_state=0)).fit(X, y)
    r = mc.check_model(pipe, same(pipe), X)
    assert r["all_passed"] and r["coverage"]["targeted"] > 0
    assert targeted(mc.check_model(pipe, lambda Z: same(pipe)(recolored(Z, lambda c: "green" if c is pd.NA else c)), X)) > 0
