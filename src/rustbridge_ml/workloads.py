"""Deterministic benchmark workloads per suite. Inputs are NumPy arrays; protocols adapt them."""
import numpy as np


def _tree(rng: np.random.Generator, depth: int, n_features: int) -> tuple:
    feature, threshold, left, right, value = [], [], [], [], []

    def build(level: int) -> int:
        node = len(feature)
        feature.append(-2)
        threshold.append(0.0)
        left.append(-1)
        right.append(-1)
        value.append(float(rng.normal()))
        if level < depth:
            feature[node] = int(rng.integers(n_features))
            threshold[node] = float(rng.normal(scale=0.5))
            left[node] = build(level + 1)
            right[node] = build(level + 1)
        return node

    build(0)
    as_int = lambda xs: np.asarray(xs, dtype=np.int64)
    return as_int(feature), np.asarray(threshold), as_int(left), as_int(right), np.asarray(value)


def workloads(suite: str, rows: int, cols: int, seed: int = 2718) -> dict[str, tuple]:
    rng = np.random.default_rng(seed)
    if suite == "core-v1":
        matrix = rng.normal(size=(rows, cols))
        vector = rng.normal(size=rows)
        weights = rng.normal(size=cols)
        return {
            "standardize": (matrix,),
            "minmax": (matrix,),
            "row_l2": (matrix,),
            "linear_scores": (matrix, weights, 0.25),
            "clip_vector": (vector, -0.5, 0.5),
            "moving_average": (vector, min(5, rows)),
        }
    if suite == "loops-v1":
        n = rows * cols
        series = rng.normal(size=n).cumsum() / 10.0
        dtw_len = max(2, min(2000, rows // 2))
        a, b = np.sin(np.linspace(0, 12, dtw_len)), np.sin(np.linspace(0.5, 12.5, dtw_len)) + rng.normal(scale=0.05, size=dtw_len)
        return {
            "ewma": (series, 0.05),
            "dtw_distance": (a, b),
            "tree_predict": (rng.normal(size=(rows * 4, cols)),) + _tree(rng, 10, cols),
            "rolling_max": (series, min(64, n)),
        }
    raise ValueError(f"no workloads for suite {suite!r}")


def describe(suite: str, rows: int, cols: int) -> dict[str, str]:
    if suite == "core-v1":
        return {"matrix": f"{rows}x{cols}", "vector": f"{rows}"}
    return {
        "ewma": f"n={rows * cols}",
        "dtw_distance": f"{max(2, min(2000, rows // 2))}x{max(2, min(2000, rows // 2))}",
        "tree_predict": f"{rows * 4} samples x {cols} features, depth-10 tree (2047 nodes)",
        "rolling_max": f"n={rows * cols}, window={min(64, rows * cols)}",
    }
