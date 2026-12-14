"""Hypothesis input generators per task, derived from the suites' contracts.

Valid strategies yield argument tuples inside the contract. Arrays vary in dtype (float64, float32, int64,
all of which the references convert to float64) and memory layout (C order, Fortran order, strided view),
so array-native candidates are exercised on real conversions and strides.

Invalid strategies yield inputs every reference must reject with ValueError: corrupted array values or
shapes, and task-specific violations (bad scalars, window types, DTW lengths, malformed trees, mismatched
lengths). The fuzzer treats an "invalid" example the reference accepts as a generator defect.
"""
import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from .pipeline import is_pipeline

LIMIT = 1e6
FINITE = st.floats(-LIMIT, LIMIT, allow_nan=False, allow_infinity=False)
# Values that stress cancellation and rounding: large magnitudes near the limit plus tiny ones.
STRESS = st.one_of(FINITE, st.sampled_from([LIMIT, -LIMIT, LIMIT - 0.5, 1e-300, -1e-300, 0.0, 1.0, 0.1]))
NOT_FINITE = st.sampled_from([float("nan"), float("inf"), -float("inf"), 2 * LIMIT, -2 * LIMIT])


def _layout(draw, a: np.ndarray) -> np.ndarray:
    kind = draw(st.sampled_from(["c", "f", "strided"]))
    if kind == "f":
        return np.asfortranarray(a)
    if kind == "strided":
        return np.repeat(a, 2, axis=-1)[..., ::2]
    return a


def _dtype(draw, a: np.ndarray) -> np.ndarray:
    kind = draw(st.sampled_from(["float64", "float64", "float32", "int64"]))
    if kind == "float32":
        return a.astype(np.float32)
    if kind == "int64":
        return np.trunc(a).astype(np.int64)
    return a


def _vector(draw, min_size: int = 1, max_size: int = 40) -> np.ndarray:
    n = draw(st.integers(min_size, max_size))
    return _layout(draw, _dtype(draw, draw(hnp.arrays(np.float64, n, elements=STRESS))))


def _matrix(draw, max_rows: int = 12, max_cols: int = 6, cols: int | None = None) -> np.ndarray:
    shape = (draw(st.integers(1, max_rows)), cols or draw(st.integers(1, max_cols)))
    return _layout(draw, _dtype(draw, draw(hnp.arrays(np.float64, shape, elements=STRESS))))


def _broken(draw, a) -> np.ndarray:
    """A copy of float array `a` that violates the array contract (value, emptiness or rank)."""
    b = np.array(a, dtype=np.float64, order="C")  # C-contiguous copy: reshape(-1) below is a view
    how = draw(st.sampled_from(["value", "empty", "wrong_ndim"]))
    if how == "empty":
        return np.empty((0,) * b.ndim)
    if how == "wrong_ndim":
        return b.reshape(-1, 1) if b.ndim == 1 else b.reshape(1, *b.shape)
    b.reshape(-1)[draw(st.integers(0, b.size - 1))] = draw(NOT_FINITE)
    return _layout(draw, b)


def _bad_window(draw, n: int):
    return draw(st.sampled_from([0, -1, n + 1, True, False, float(min(2, n)), np.int64(1), "2", None]))


# ---------------------------------------------------------------- valid inputs


@st.composite
def standardize(draw):
    return (_matrix(draw),)


@st.composite
def linear_scores(draw):
    x = _matrix(draw)
    return (x, _layout(draw, draw(hnp.arrays(np.float64, x.shape[1], elements=STRESS))), draw(FINITE))


@st.composite
def clip_vector(draw):
    lo, hi = sorted((draw(FINITE), draw(FINITE)))
    return (_vector(draw), lo, hi)


@st.composite
def windowed(draw):
    x = _vector(draw)
    return (x, draw(st.integers(1, x.size)))


@st.composite
def ewma(draw):
    # Python float() semantics: bools and ints in range are valid alphas.
    alpha = draw(st.one_of(st.floats(0.0, 1.0, exclude_min=True), st.sampled_from([1.0, 1e-12, 0.5, 1, True, np.float32(0.25)])))
    return (_vector(draw, max_size=60), alpha)


@st.composite
def dtw_distance(draw):
    return (_vector(draw, max_size=25), _vector(draw, max_size=25))


def _tree_arrays(draw, n_features: int, samples: list) -> tuple:
    depth = draw(st.integers(0, 4))
    feature, threshold, left, right, value = [], [], [], [], []

    def build(level: int) -> int:
        node = len(feature)
        feature.append(-2)
        threshold.append(0.0)
        left.append(-1)
        right.append(-1)
        value.append(draw(FINITE))
        if level < depth and draw(st.booleans() if level else st.just(True)):
            feature[node] = draw(st.integers(0, n_features - 1))
            # Thresholds equal to sample values exercise the `<=` boundary.
            threshold[node] = draw(st.one_of(FINITE, st.sampled_from(samples)))
            left[node] = build(level + 1)
            right[node] = build(level + 1)
        return node

    build(0)
    ints = lambda xs: np.asarray(xs, dtype=np.int64)
    return [ints(feature), np.asarray(threshold), ints(left), ints(right), np.asarray(value)]


@st.composite
def tree_predict(draw):
    n_features = draw(st.integers(1, 4))
    x = _matrix(draw, cols=n_features)
    samples = [float(v) for v in np.asarray(x, dtype=np.float64).reshape(-1)]
    return (x, *_tree_arrays(draw, n_features, samples))


VALID = {
    "standardize": standardize(),
    "minmax": standardize(),
    "row_l2": standardize(),
    "linear_scores": linear_scores(),
    "clip_vector": clip_vector(),
    "moving_average": windowed(),
    "ewma": ewma(),
    "dtw_distance": dtw_distance(),
    "tree_predict": tree_predict(),
    "rolling_max": windowed(),
}

# ---------------------------------------------------------------- invalid inputs


@st.composite
def bad_first_array(draw, task: str):
    args = draw(VALID[task])
    return (_broken(draw, args[0]),) + tuple(args[1:])


@st.composite
def bad_linear_scores(draw):
    x, w, bias = draw(linear_scores())
    how = draw(st.sampled_from(["weights_len", "weights_value", "bias"]))
    if how == "weights_len":
        return (x, np.zeros(x.shape[1] + draw(st.sampled_from([1, -1])) if x.shape[1] > 1 else 2), bias)
    if how == "weights_value":
        return (x, _broken(draw, w), bias)
    return (x, w, draw(NOT_FINITE))


@st.composite
def bad_clip_vector(draw):
    x, lo, hi = draw(clip_vector())
    how = draw(st.sampled_from(["order", "lo", "hi"]))
    if how == "order":
        return (x, hi + 1.0, lo) if lo == hi else (x, hi, lo)
    return (x, draw(NOT_FINITE), hi) if how == "lo" else (x, lo, draw(NOT_FINITE))


@st.composite
def bad_window(draw):
    x, _ = draw(windowed())
    return (x, _bad_window(draw, x.size))


@st.composite
def bad_ewma(draw):
    x, _ = draw(ewma())
    return (x, draw(st.sampled_from([0.0, -0.1, 1.5, 2, float("nan"), float("inf"), False, -1e-300])))


@st.composite
def bad_dtw(draw):
    a, b = draw(dtw_distance())
    how = draw(st.sampled_from(["second", "too_long_a", "too_long_b"]))
    if how == "second":
        return (a, _broken(draw, b))
    long = np.zeros(2001 + draw(st.integers(0, 3)))
    return (long, b) if how == "too_long_a" else (a, long)


@st.composite
def bad_tree(draw):
    x, feature, threshold, left, right, value = draw(tree_predict())
    k = feature.size
    arrays = [feature.copy(), threshold.copy(), left.copy(), right.copy(), value.copy()]
    internal = [i for i in range(k) if left[i] != -1]
    options = ["length", "float_index", "bool_index", "threshold_value", "leaf_mismatch"]
    if internal:
        options += ["backward_edge", "feature_range", "child_range"]
    how = draw(st.sampled_from(options))
    if how == "length":
        which = draw(st.integers(0, 4))
        arrays[which] = np.append(arrays[which], arrays[which][-1:])
    elif how == "float_index":
        which = draw(st.sampled_from([0, 2, 3]))
        arrays[which] = arrays[which].astype(np.float64)
    elif how == "bool_index":
        which = draw(st.sampled_from([0, 2, 3]))
        arrays[which] = arrays[which] != 0
    elif how == "threshold_value":
        arrays[draw(st.sampled_from([1, 4]))] = _broken(draw, arrays[1])
    elif how == "leaf_mismatch":
        leaf = draw(st.sampled_from([i for i in range(k) if left[i] == -1]))
        arrays[2][leaf] = 0 if k == 1 else draw(st.integers(0, k - 1))
        arrays[3][leaf] = -1
    else:
        node = draw(st.sampled_from(internal))
        if how == "backward_edge":
            arrays[draw(st.sampled_from([2, 3]))][node] = draw(st.integers(0, node))
        elif how == "feature_range":
            arrays[0][node] = draw(st.sampled_from([-1, x.shape[1], x.shape[1] + 5]))
        else:
            arrays[draw(st.sampled_from([2, 3]))][node] = draw(st.sampled_from([k, k + 3]))
    return (x, *arrays)


TASK_INVALID = {
    "linear_scores": bad_linear_scores(),
    "clip_vector": bad_clip_vector(),
    "moving_average": bad_window(),
    "rolling_max": bad_window(),
    "ewma": bad_ewma(),
    "dtw_distance": bad_dtw(),
    "tree_predict": bad_tree(),
}


def strategy(task: str, invalid: bool = False):
    """Valid inputs for `task`, or (invalid=True) inputs every reference must reject with ValueError."""
    if task not in VALID:
        raise ValueError(f"no input strategy for task {task!r}")
    if not invalid:
        return VALID[task]
    if task in TASK_INVALID:
        return st.one_of(bad_first_array(task), TASK_INVALID[task])
    return bad_first_array(task)


def _pipeline(root, suite: str, task: str, what: str):
    """Pipeline inputs come from running the reference, so its module is needed to build them."""
    from . import pipeline
    from .eval import load_reference

    p = pipeline.load_for(root, suite)
    if task not in p.tasks:
        raise ValueError(f"no task {task!r} in pipeline {suite}")
    return getattr(pipeline, what)(p, load_reference(root, suite), task)


def for_suite(root, suite: str, task: str, invalid: bool = False):
    """Strategy for a built-in suite task or a contract suite function; None when there is no invalid phase."""
    from .contract import is_contract, load_for, strategy as contract_strategy

    if is_pipeline(suite):
        return _pipeline(root, suite, task, "strategy")
    if is_contract(suite):
        functions = load_for(root, suite).functions
        if task not in functions:
            raise ValueError(f"no function {task!r} in contract {suite}")
        return contract_strategy(functions[task], invalid)
    return strategy(task, invalid)


def invalid_for_suite(root, suite: str, task: str) -> list:
    """Invalid-input strategies to fuzz one after another: one per violation kind for a contract suite."""
    from .contract import invalid_strategies, is_contract, load_for

    if is_pipeline(suite):
        return list(_pipeline(root, suite, task, "invalid_strategies").values())
    if is_contract(suite):
        functions = load_for(root, suite).functions
        if task not in functions:
            raise ValueError(f"no function {task!r} in contract {suite}")
        return list(invalid_strategies(functions[task]).values())
    return [strategy(task, invalid=True)]
