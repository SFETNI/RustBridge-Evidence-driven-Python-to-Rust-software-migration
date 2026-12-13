"""Numba baseline: the same algorithm as the Rust port, with text handled in Python and everything numeric compiled."""
import numpy as np
from numba import njit

WIDTH = 4


@njit(cache=True)
def _impute(age, income, utilization, late_payments, medians):
    out = np.empty((len(age), WIDTH))
    for i in range(len(age)):
        for j, v in enumerate((age[i], income[i], utilization[i], late_payments[i])):
            v = medians[j] if np.isnan(v) else v
            out[i, j] = np.log1p(v) if j == 1 else v
    return out


@njit(cache=True)
def _scale(numeric, mean, std):
    out = np.empty(numeric.shape)
    for i in range(numeric.shape[0]):
        for j in range(numeric.shape[1]):
            out[i, j] = min(max((numeric[i, j] - mean[j]) / (std[j] if std[j] > 0 else 1.0), -8.0), 8.0)
    return out


@njit(cache=True)
def _margin(row, feature, threshold, left, right, value, roots, base):
    total = base
    for root in roots:
        node = root
        while feature[node] >= 0:
            node = left[node] if row[feature[node]] <= threshold[node] else right[node]
        total += value[node]
    return total


@njit(cache=True)
def _score(scaled, categories, feature, threshold, left, right, value, roots, base):
    n, c = scaled.shape[1], categories.shape[1]
    row, out = np.empty(n + c), np.empty(len(scaled))
    for i in range(len(scaled)):
        row[:n] = scaled[i]
        row[n:] = categories[i]
        out[i] = _margin(row, feature, threshold, left, right, value, roots, base)
    return out


@njit(cache=True)
def _probability(m):
    out = np.empty(len(m))
    for i in range(len(m)):
        e = np.exp(-abs(m[i]))
        out[i] = 1.0 / (1.0 + e) if m[i] >= 0 else e / (1.0 + e)
    return out


@njit(cache=True)
def _predict(age, income, utilization, late_payments, region, employment, n_regions, width, medians, mean, std,
             feature, threshold, left, right, value, roots, base, cutoff):
    numeric = _impute(age, income, utilization, late_payments, medians)
    row, prob, default = np.empty(width), np.empty(len(age)), np.empty(len(age), np.int64)
    for i in range(len(age)):
        row[:] = 0.0
        for j in range(WIDTH):
            row[j] = min(max((numeric[i, j] - mean[j]) / (std[j] if std[j] > 0 else 1.0), -8.0), 8.0)
        if region[i] >= 0:
            row[WIDTH + region[i]] = 1.0
        if employment[i] >= 0:
            row[WIDTH + n_regions + employment[i]] = 1.0
        m = _margin(row, feature, threshold, left, right, value, roots, base)
        e = np.exp(-abs(m))
        prob[i] = 1.0 / (1.0 + e) if m >= 0 else e / (1.0 + e)
        default[i] = prob[i] >= cutoff
    return prob, default


def _f(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def _i(a):
    return np.ascontiguousarray(a, dtype=np.int64)


def _codes(values, known):
    index = {c: i for i, c in enumerate(known)}
    return np.fromiter((index.get(v, -1) for v in values), dtype=np.int64, count=len(values))


def impute(age, income, utilization, late_payments, medians):
    return _impute(_f(age), _f(income), _f(utilization), _f(late_payments), _f(medians))


def scale(numeric, mean, std):
    return _scale(_f(numeric), _f(mean), _f(std))


def one_hot(region, employment, regions, employments):
    out = np.zeros((len(region), len(regions) + len(employments)))
    for offset, codes in ((0, _codes(region, regions)), (len(regions), _codes(employment, employments))):
        rows = np.flatnonzero(codes >= 0)
        out[rows, offset + codes[rows]] = 1.0
    return out


def score(scaled, categories, feature, threshold, left, right, value, roots, base):
    return _score(_f(scaled), _f(categories), _i(feature), _f(threshold), _i(left), _i(right), _f(value), _i(roots), float(base))


def probability(margin):
    return _probability(_f(margin))


def label(prob, cutoff):
    return (np.asarray(prob) >= cutoff).astype(np.int64)


def predict(age, income, utilization, late_payments, region, employment, medians, mean, std, regions, employments,
            feature, threshold, left, right, value, roots, base, cutoff):
    if len({len(c) for c in (age, income, utilization, late_payments, region, employment)}) != 1:
        raise ValueError("columns must have the same length")
    numeric = [_f(c) for c in (age, income, utilization, late_payments)]
    if any(np.isinf(c).any() for c in numeric) or np.isnan(numeric[0]).any() or any(e is None for e in employment):
        raise ValueError("age and employment are required and numbers must be finite")
    return _predict(*numeric, _codes(region, regions), _codes(employment, employments), len(regions), WIDTH + len(regions) + len(employments),
                    _f(medians), _f(mean), _f(std), _i(feature), _f(threshold), _i(left), _i(right), _f(value), _i(roots), float(base), float(cutoff))
