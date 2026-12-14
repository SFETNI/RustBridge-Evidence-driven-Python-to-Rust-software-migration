"""The same model served by Rust: the kernels of examples/pipelines/credit_risk/native.

scikit-learn rounds the prepared values to float32 before its trees compare them. This version does the same.
"""
from pathlib import Path

import credit_risk_rs as rs
import numpy as np

M = dict(np.load(Path(__file__).with_name("model.npz")))
FLOAT32 = True


def predict_proba(X, float32=None):
    numbers = X[:, :4].astype(np.float64)
    numbers = np.where(np.isnan(numbers), M["medians"], numbers)
    scaled = rs.scale(numbers, M["mean"], M["std"])
    if FLOAT32 if float32 is None else float32:
        scaled = scaled.astype(np.float32).astype(np.float64)
    texts = rs.one_hot(X[:, 4].tolist(), X[:, 5].tolist(), M["regions"].tolist(), M["employments"].tolist())
    p = rs.probability(rs.score(scaled, texts, M["feature"], M["threshold"], M["left"], M["right"], M["value"], M["roots"], float(M["base"])))
    return np.column_stack([1 - p, p])


def predict(X):
    return (predict_proba(X)[:, 1] > 0.5).astype(int)
