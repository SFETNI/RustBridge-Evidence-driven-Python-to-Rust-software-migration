"""Trains a small credit model with scikit-learn and writes what `rustbridge check-model` needs into this folder:
model.joblib, sample.csv and the arrays the Rust version reads (model.npz). The data is synthetic."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
NAMES = ["age", "income", "utilization", "late_payments", "region", "employment"]


def table(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.empty((n, 6), dtype=object)
    X[:, 0] = rng.integers(18, 81, n).astype(float)
    X[:, 1] = np.round(rng.lognormal(10.3, 0.5, n), -2)
    X[:, 2] = np.where(rng.random(n) < 0.08, np.nan, np.round(rng.beta(2, 4, n), 2))
    X[:, 3] = rng.poisson(0.7, n).astype(float)
    X[:, 4] = rng.choice(["north", "south", "east", "west"], n)
    X[:, 5] = rng.choice(["salaried", "self-employed", "retired"], n, p=[0.7, 0.2, 0.1])
    risk = 2.5 * np.nan_to_num(X[:, 2].astype(float), nan=0.3) + 0.8 * X[:, 3].astype(float) - X[:, 1].astype(float) / 40_000 - 1.2
    return X, (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)


def main() -> None:
    X, y = table(3000, 0)
    prepare = ColumnTransformer([("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [0, 1, 2, 3]),
                                 ("text", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [4, 5])])
    model = make_pipeline(prepare, GradientBoostingClassifier(n_estimators=40, random_state=0)).fit(X, y)
    joblib.dump(model, HERE / "model.joblib")

    sample, _ = table(500, 1)
    lines = [",".join(NAMES)] + [",".join("" if v != v else str(v) for v in row) for row in sample]
    (HERE / "sample.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    boosting, arrays, at = model[-1], {k: [] for k in ("feature", "threshold", "left", "right", "value", "roots")}, 0
    for tree in (t.tree_ for t in boosting.estimators_.ravel()):
        leaf = tree.children_left < 0
        arrays["roots"].append(at)
        arrays["feature"] += np.where(leaf, -1, tree.feature).tolist()
        arrays["threshold"] += np.where(leaf, 0.0, tree.threshold).tolist()
        arrays["left"] += np.where(leaf, -1, tree.children_left + at).tolist()
        arrays["right"] += np.where(leaf, -1, tree.children_right + at).tolist()
        arrays["value"] += (boosting.learning_rate * tree.value[:, 0, 0]).tolist()
        at += tree.node_count
    imputer, scaler = model[0].named_transformers_["numbers"]
    regions, employments = model[0].named_transformers_["text"].categories_
    base = np.log(boosting.init_.class_prior_[1] / boosting.init_.class_prior_[0])
    whole = ("feature", "left", "right", "roots")
    np.savez(HERE / "model.npz", medians=imputer.statistics_, mean=scaler.mean_, std=scaler.scale_, base=base, regions=np.array(regions, dtype=str),
             employments=np.array(employments, dtype=str), **{k: np.array(v, dtype=np.int64 if k in whole else np.float64) for k, v in arrays.items()})


if __name__ == "__main__":
    main()
