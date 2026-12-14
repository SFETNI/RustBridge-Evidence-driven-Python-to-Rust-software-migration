"""Credit-risk scoring: preprocessing and boosted-tree inference, written as ordinary Python and NumPy.

`fit` trains in Python and stays there. The functions after it are the serving path a port replaces: every
statistic they need comes from the fitted state, never from the batch being scored.
"""
import numpy as np

TREES, DEPTH, RATE = 12, 3, 0.4


def fit(table: dict) -> dict:
    numeric = np.column_stack([table["age"], table["income"], table["utilization"], table["late_payments"]]).astype(float)
    medians = np.nanmedian(numeric, axis=0)
    filled = impute(table["age"], table["income"], table["utilization"], table["late_payments"], medians)
    mean, std = filled.mean(axis=0), filled.std(axis=0)
    regions = sorted({r for r in table["region"] if r is not None})
    employments = sorted({e for e in table["employment"] if e is not None})
    x = np.hstack([scale(filled, mean, std), one_hot(table["region"], table["employment"], regions, employments)])
    y = np.asarray(table["defaulted"], dtype=float)
    rate = (y.sum() + 1.0) / (len(y) + 2.0)
    base = float(np.log(rate / (1.0 - rate)))
    trees = {"feature": [], "threshold": [], "left": [], "right": [], "value": [], "roots": []}
    margin = np.full(len(y), base)
    for _ in range(TREES):
        trees["roots"].append(len(trees["feature"]))
        p = 1.0 / (1.0 + np.exp(-margin))
        _grow(trees, x, y - p, p * (1.0 - p), np.arange(len(y)), DEPTH, margin)
    return {
        "medians": medians, "mean": mean, "std": std, "regions": regions, "employments": employments, "base": base, "cutoff": 0.5,
        "feature": np.asarray(trees["feature"], dtype=np.int64), "threshold": np.asarray(trees["threshold"]),
        "left": np.asarray(trees["left"], dtype=np.int64), "right": np.asarray(trees["right"], dtype=np.int64),
        "value": np.asarray(trees["value"]), "roots": np.asarray(trees["roots"], dtype=np.int64),
    }


def _grow(trees: dict, x, grad, hess, rows, depth: int, margin) -> int:
    node = len(trees["feature"])
    g, h = grad[rows].sum(), hess[rows].sum()
    leaf = RATE * g / (h + 1.0)
    for key, v in (("feature", -1), ("threshold", 0.0), ("left", -1), ("right", -1), ("value", float(leaf))):
        trees[key].append(v)
    best = (1e-9, None, None)
    if depth and len(rows) > 1:
        for j in range(x.shape[1]):
            for t in np.unique(np.quantile(x[rows, j], [0.1, 0.3, 0.5, 0.7, 0.9], method="lower")):
                goes_left = x[rows, j] <= t
                if goes_left.all():
                    continue
                gl, hl = grad[rows][goes_left].sum(), hess[rows][goes_left].sum()
                gain = gl**2 / (hl + 1.0) + (g - gl) ** 2 / (h - hl + 1.0) - g**2 / (h + 1.0)
                if gain > best[0]:
                    best = (gain, j, float(t))
    if best[1] is None:
        margin[rows] += leaf
        return node
    goes_left = x[rows, best[1]] <= best[2]
    trees["feature"][node], trees["threshold"][node] = best[1], best[2]
    trees["left"][node] = _grow(trees, x, grad, hess, rows[goes_left], depth - 1, margin)
    trees["right"][node] = _grow(trees, x, grad, hess, rows[~goes_left], depth - 1, margin)
    return node


def impute(age, income, utilization, late_payments, medians):
    """Columns to a matrix: missing values become the training median, income goes to a log scale."""
    x = np.column_stack([np.asarray(c, dtype=float) for c in (age, income, utilization, late_payments)])
    x = np.where(np.isnan(x), medians, x)
    x[:, 1] = np.log1p(x[:, 1])
    return x


def scale(numeric, mean, std):
    """Standardize with the training statistics; a constant training column is only centred. Clipped at 8."""
    safe = np.where(np.asarray(std) > 0, std, 1.0)
    return np.clip((numeric - mean) / safe, -8.0, 8.0)


def one_hot(region, employment, regions, employments):
    """One column per known category; a missing or unseen category is all zeros."""
    out = np.zeros((len(region), len(regions) + len(employments)))
    for offset, values, known in ((0, region, regions), (len(regions), employment, employments)):
        index = {c: i for i, c in enumerate(known)}
        for row, v in enumerate(values):
            if v in index:
                out[row, offset + index[v]] = 1.0
    return out


def score(scaled, categories, feature, threshold, left, right, value, roots, base):
    """Sum of the leaf values each row reaches, one leaf per tree, plus the base margin."""
    x = np.hstack([scaled, categories])
    out = np.empty(len(x))
    for i in range(len(x)):
        total = base
        for root in roots:
            node = root
            while feature[node] >= 0:
                node = left[node] if x[i, feature[node]] <= threshold[node] else right[node]
            total += value[node]
        out[i] = total
    return out


def probability(margin):
    """Logistic function, stable for large margins of either sign."""
    m = np.asarray(margin, dtype=float)
    e = np.exp(-np.abs(m))
    return np.where(m >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def label(prob, cutoff):
    """1 (default expected) when the probability reaches the cutoff."""
    return (np.asarray(prob) >= cutoff).astype(np.int64)


def predict(age, income, utilization, late_payments, region, employment, medians, mean, std, regions, employments,
            feature, threshold, left, right, value, roots, base, cutoff):
    """The whole serving path in one call; rejects malformed tables with ValueError."""
    columns = (age, income, utilization, late_payments, region, employment)
    if len({len(c) for c in columns}) != 1:
        raise ValueError("columns must have the same length")
    if any(np.isinf(np.asarray(c, dtype=float)).any() for c in columns[:4]):
        raise ValueError("numeric columns must not contain infinity")
    if np.isnan(np.asarray(age, dtype=float)).any():
        raise ValueError("age is required")
    if any(e is None for e in employment):
        raise ValueError("employment is required")
    x = scale(impute(*columns[:4], medians), mean, std)
    p = probability(score(x, one_hot(region, employment, regions, employments), feature, threshold, left, right, value, roots, base))
    return p, label(p, cutoff)
