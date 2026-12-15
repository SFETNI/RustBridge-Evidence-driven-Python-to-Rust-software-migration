"""Three ways to convert a scikit-learn pipeline to ONNX, checked on three public tables (downloads about 5 MB from OpenML).

pip install pandas skl2onnx onnxruntime
python examples/model_check/public_datasets.py [plain] [cast] [double]
"""
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from skl2onnx import to_onnx
from skl2onnx.common.data_types import DoubleTensorType, FloatTensorType, StringTensorType
from skl2onnx.sklapi import CastTransformer
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from rustbridge_ml.model_check import check_model, load_replacement

TABLES = {"titanic": (40945, ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]), "credit-g": (31, None), "bank-marketing": (1461, None)}
MODELS = [DecisionTreeClassifier(random_state=0), RandomForestClassifier(random_state=0), GradientBoostingClassifier(random_state=0),
          HistGradientBoostingClassifier(random_state=0), LogisticRegression(max_iter=1000)]


def numeric_steps(conversion: str) -> list:
    impute, scale = SimpleImputer(strategy="median"), StandardScaler()
    if conversion == "plain":
        return [impute, scale]
    if conversion == "cast":  # the recipe of the sklearn-onnx documentation
        return [impute, CastTransformer(dtype=np.float64), scale, CastTransformer(dtype=np.float32)]
    return [scale, CastTransformer(dtype=np.float32), impute]  # double: ONNX Runtime has no double imputer, so it comes last


def convert(pipe, X, numbers: list[str], conversion: str) -> bytes:
    number = DoubleTensorType if conversion == "double" else FloatTensorType
    options = {id(pipe): {"zipmap": False}}
    if conversion == "cast":
        options[id(pipe[0].named_transformers_["numbers"][2])] = {"div": "div_cast"}
    return to_onnx(pipe, initial_types=[(c, number([None, 1]) if c in numbers else StringTensorType([None, 1])) for c in X], options=options).SerializeToString()


def main() -> None:
    warnings.filterwarnings("ignore")
    for table, (number, columns) in TABLES.items():
        data = fetch_openml(data_id=number, as_frame=True, parser="auto")
        X = data.data[columns] if columns else data.data
        numbers = list(X.select_dtypes("number"))
        text = [c for c in X if c not in numbers]
        X = X.assign(**{c: X[c].astype(object).where(X[c].notna(), "missing") for c in text})
        X_train, X_test, y_train, _ = train_test_split(X, data.target.astype(str), random_state=0, stratify=data.target)
        for conversion in sys.argv[1:] or ["plain", "cast", "double"]:
            for model in MODELS:
                prepare = ColumnTransformer([("numbers", make_pipeline(*numeric_steps(conversion)), numbers), ("text", OneHotEncoder(handle_unknown="ignore"), text)])
                pipe = make_pipeline(prepare, model).fit(X_train, y_train)
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "model.onnx"
                    path.write_bytes(convert(pipe, X, numbers, conversion))
                    report = check_model(pipe, load_replacement(str(path), pipe.classes_), X_test)
                print(f"{table:15} {conversion:7} {type(model).__name__:31}", "  ".join(f"{g} {c['changed']}/{c['rows']}" for g, c in report["groups"].items()), flush=True)


if __name__ == "__main__":
    main()
