"""`rustbridge check-model`: does a faster version of a fitted scikit-learn classifier still give the same predictions?

No contract is needed: the fitted model and some sample rows say what a valid input looks like. Both versions
predict three groups of rows:

- `sample`: the rows the user supplies;
- `random`: sample rows with one value replaced by another value of the same column;
- `targeted`: for the splits of every tree (at most MAX_TARGETED of them), a sample row that really reaches that split,
  with the split's column set to the nearest value the column can hold. Rounding, a wrong comparison or float32 change
  a prediction only there, and ordinary rows rarely reach most splits. Only the scikit-learn model is read, so the
  replacement can be anything that predicts: an ONNX file, a Rust extension, Python code.

A pass means that no difference was found, not that the two versions are equivalent.
"""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TIE = 2e-5  # classes this close to the most likely one are tied with it: the label of any of them is accepted. Also the width of a decision limit
MAX_TARGETED, MAX_MISSING, UNSEEN_PER_COLUMN, RANDOM_ROWS, MAX_DECIMALS, EXAMPLES = 2500, 500, 20, 1000, 6, 10
NEAREST = 5  # with a decision limit, a targeted row starts from one of this many sample rows nearest to the limit
UNSEEN = "rustbridge-unseen"


@dataclass(frozen=True)
class Source:
    """Where a model feature comes from: raw column `column` times `scale` plus `offset`, or "equals `category`"."""

    column: int
    scale: float = 1.0
    offset: float = 0.0
    one_hot: bool = False
    category: object = None


@dataclass(frozen=True)
class Change:
    kind: str
    row: int
    column: int | None = None
    old: object = None
    new: object = None


# ------------------------------------------------------------------------------------- loading


def load_model(path: Path):
    """A fitted scikit-learn classifier or Pipeline saved with joblib. Loading runs code from the file: trusted files only."""
    try:
        import joblib
        import sklearn  # noqa: F401
    except ImportError:
        raise ImportError("check-model needs scikit-learn: pip install 'ai-assisted-rustbridge[sklearn]'") from None
    if not Path(path).is_file():
        raise ValueError(f"model file not found: {path}")
    return joblib.load(path)


def load_rows(path: Path, drop: tuple[str, ...] = (), frame: bool = False):
    """Sample rows from .csv (with a header), .npy or .joblib, and the column names.

    A CSV column is numeric when every non-empty cell is a number; empty cells are then missing values (NaN).
    `frame`: the model was fitted on a DataFrame, so pandas reads the CSV, as it most likely did for training.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"data file not found: {path}")
    if path.suffix == ".csv" and frame:
        X = _pandas().read_csv(path)
        if unknown := [d for d in drop if d not in X.columns]:
            raise ValueError(f"--drop: no column named {', '.join(unknown)} in {path.name}")
        return X.drop(columns=list(drop)), None
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as f:
            header, *rows = [r for r in csv.reader(f) if r]
        if unknown := [d for d in drop if d not in header]:
            raise ValueError(f"--drop: no column named {', '.join(unknown)} in {path.name}")
        if bad := next((i for i, r in enumerate(rows, 2) if len(r) != len(header)), None):
            raise ValueError(f"{path.name}: line {bad} does not have {len(header)} cells")
        names = [h for h in header if h not in drop]
        columns = [_csv_column([r[header.index(n)] for r in rows]) for n in names]
        if all(c.dtype.kind == "f" for c in columns):
            return np.column_stack(columns), names
        out = np.empty((len(rows), len(names)), dtype=object)
        for j, c in enumerate(columns):
            out[:, j] = c
        return out, names
    if drop:
        raise ValueError("--drop needs a .csv file with a header")
    if path.suffix == ".npy":
        X = np.load(path, allow_pickle=False)
    elif path.suffix in (".joblib", ".pkl"):
        import joblib

        X = joblib.load(path)
    else:
        raise ValueError(f"unsupported data file {path.name}: use .csv, .npy or .joblib")
    if hasattr(X, "iloc") and hasattr(X, "columns"):
        return X, None
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise ValueError(f"{path.name} must contain a two-dimensional NumPy array or a DataFrame")
    return X, [f"column {j}" for j in range(X.shape[1])]


def _pandas():
    try:
        import pandas
    except ImportError:
        raise ImportError("this model was fitted on a DataFrame: pandas is needed to check it") from None
    return pandas


def _csv_column(cells: list[str]) -> np.ndarray:
    try:
        return np.array([float(c) if c.strip() else np.nan for c in cells], dtype=np.float64)
    except ValueError:
        return np.array(cells, dtype=object)


def load_replacement(name: str, classes) -> object:
    """A function X -> (labels or None, probabilities or None) around an .onnx file, a .py file or a module."""
    if str(name).endswith(".onnx"):
        return _onnx(Path(name), classes)
    from .eval import _import_candidate

    if str(name).endswith(".py") and (folder := str(Path(name).resolve().parent)) not in sys.path:
        sys.path.insert(0, folder)  # as when Python runs the file: it can import its neighbours
    module = _import_candidate(str(name))
    proba, label = getattr(module, "predict_proba", None), getattr(module, "predict", None)
    if not callable(proba) and not callable(label):
        raise ValueError(f"{name} must define predict_proba(X), predict(X) or both")
    return lambda X: (label(X.copy()) if callable(label) else None, proba(X.copy()) if callable(proba) else None)


def _onnx(path: Path, classes):
    try:
        import onnxruntime
    except ImportError:
        raise ImportError("checking an .onnx file needs ONNX Runtime: pip install onnxruntime") from None
    if not path.is_file():
        raise ValueError(f"replacement file not found: {path}")
    try:
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:  # noqa: BLE001 - ONNX Runtime has its own exception types
        raise ValueError(f"ONNX Runtime cannot load {path.name}: {str(exc)[:400]}") from None
    dtypes = {"tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(string)": object}
    inputs = session.get_inputs()
    if unknown := [i.type for i in inputs if i.type not in dtypes]:
        raise ValueError(f"{path.name}: unsupported input type {unknown[0]}")
    widths = [i.shape[1] if len(i.shape) > 1 and isinstance(i.shape[1], int) else 1 for i in inputs]

    def call(X):
        feed, at = {}, 0
        if hasattr(X, "iloc") and all(i.name in X.columns for i in inputs):  # one input per named column; unused columns have none
            feed = {i.name: X[[i.name]].to_numpy(dtype=dtypes[i.type]) for i in inputs}
        else:
            block = (lambda a, b, t: X.iloc[:, a:b].to_numpy(dtype=t)) if hasattr(X, "iloc") else (lambda a, b, t: X[:, a:b].astype(t))
            for i, width in zip(inputs, widths if len(inputs) > 1 else [X.shape[1]]):
                feed[i.name] = block(at, at + width, dtypes[i.type])
                at += width
            if at != X.shape[1]:
                raise ValueError(f"the ONNX inputs take {at} columns, the sample has {X.shape[1]}")
        out = session.run(None, feed)
        prob = next((o for o in out if isinstance(o, list) or (getattr(o, "ndim", 0) == 2 and o.dtype.kind == "f")), None)
        label = next((o for o in out if o is not prob and not isinstance(o, list)), None)
        if isinstance(prob, list):  # the converter's default: one dictionary per row
            prob = np.array([[row[c] for c in classes.tolist()] for row in prob])
        return label, prob

    return call


# ------------------------------------------------------------------------------------- reading the model


def _width(Z) -> int:
    return Z.shape[1]


def _dense(Z):
    return Z.toarray() if hasattr(Z, "toarray") else Z if hasattr(Z, "iloc") else np.asarray(Z)


def _positions(columns, Z) -> list[int]:
    width, names = Z.shape[1], list(Z.columns) if hasattr(Z, "iloc") else []
    if isinstance(columns, slice):
        if isinstance(columns.start, str) or isinstance(columns.stop, str):  # names: the last one is included
            return list(range(0 if columns.start is None else names.index(columns.start), width if columns.stop is None else names.index(columns.stop) + 1))
        return list(range(width))[columns]
    values = list(columns) if isinstance(columns, (list, tuple, np.ndarray)) else [columns]
    if values and all(isinstance(v, (bool, np.bool_)) for v in values):
        return [j for j, v in enumerate(values) if v]
    return [names.index(v) if isinstance(v, str) else int(v) % width for v in values]


def _trace(step, Z, sources: list, unseen: set) -> list:
    """The source of every output feature of a fitted preprocessing step; None where the step is not understood."""
    kind = type(step).__name__
    if step in ("passthrough", None) or kind == "CastTransformer" or (kind == "FunctionTransformer" and step.func is None):
        return sources
    if kind == "Pipeline":
        for _, s in step.steps:
            sources = _trace(s, Z, sources, unseen)
            Z = Z if s in ("passthrough", None) else _dense(s.transform(Z))
        return sources
    if kind == "ColumnTransformer":
        out = [None] * _width(step.transform(Z))
        for name, part, columns in step.transformers_:
            where = step.output_indices_.get(name, slice(0, 0))
            if part == "drop" or where.stop == where.start:
                continue
            at = _positions(columns, Z)
            traced = _trace(part, Z.iloc[:, at] if hasattr(Z, "iloc") else Z[:, at], [sources[j] for j in at], unseen)
            if len(traced) == where.stop - where.start:
                out[where] = traced
        return out
    width = _width(step.transform(Z[:1]))
    numeric = lambda s: s is not None and not s.one_hot
    if kind in ("StandardScaler", "RobustScaler", "MaxAbsScaler", "MinMaxScaler"):
        n = len(sources)
        if kind == "MinMaxScaler":
            a, b = step.scale_, step.min_
        else:
            centre = step.mean_ if kind == "StandardScaler" and step.with_mean else step.center_ if kind == "RobustScaler" and step.with_centering else None
            a = 1.0 / (np.ones(n) if step.scale_ is None else step.scale_)
            b = -a * (np.zeros(n) if centre is None else centre)
        return [Source(s.column, s.scale * a[j], s.offset * a[j] + b[j]) if numeric(s) else None for j, s in enumerate(sources)]
    if kind == "SimpleImputer":
        kept = [s for s, v in zip(sources, step.statistics_) if step.keep_empty_features or v == v]
        return kept + [None] * (width - len(kept))  # then the missing-value indicators
    if kind == "OneHotEncoder":
        raw = all(numeric(s) and s.scale == 1.0 and s.offset == 0.0 for s in sources)
        if raw and step.handle_unknown != "error":
            unseen.update(s.column for s in sources)
        out = [Source(s.column, one_hot=True, category=c) for s, known in zip(sources, step.categories_) for c in known] if raw else []
        return out if len(out) == width else [None] * width  # `drop` or merged rare categories
    return [None] * width


def _trees(model):
    """The fitted trees, or None when the model is not made only of trees this module can read."""
    if hasattr(model, "_predictors"):
        return None if getattr(model, "is_categorical_", None) is not None else [p for stage in model._predictors for p in stage]
    if hasattr(model, "tree_"):
        return [model]
    trees = list(np.ravel(model.estimators_)) if hasattr(model, "estimators_") and not hasattr(model, "estimators_features_") else []
    return trees if trees and all(hasattr(t, "tree_") for t in trees) else None


def _splits(trees: list, Z):
    """Per split of every tree: (feature, threshold, indices of the sample rows that reach it)."""
    for t in trees:
        if hasattr(t, "tree_"):
            path = t.decision_path(Z.astype(np.float32)).tocsc()
            for n in np.flatnonzero(t.tree_.children_left >= 0):
                yield int(t.tree_.feature[n]), float(t.tree_.threshold[n]), path.indices[path.indptr[n]:path.indptr[n + 1]]
            continue
        stack = [(0, np.arange(len(Z)))]
        while stack:
            i, rows = stack.pop()
            n = t.nodes[i]
            if n["is_leaf"]:
                continue
            v = Z[rows, n["feature_idx"]].astype(np.float64)
            left = np.where(np.isnan(v), bool(n["missing_go_to_left"]), v <= n["num_threshold"])
            stack += [(int(n["right"]), rows[~left]), (int(n["left"]), rows[left])]
            yield int(n["feature_idx"]), float(n["num_threshold"]), rows


# ------------------------------------------------------------------------------------- choosing rows


def _decimals(values: np.ndarray, single: bool = False) -> int | None:
    kind = np.float32 if single else float
    return next((k for k in range(MAX_DECIMALS + 1) if all(kind(f"{v:.{k}f}") == v for v in values)), None)


def _is_missing(x) -> bool:
    if x is None or type(x).__name__ == "NAType":  # comparing pandas.NA gives neither True nor False
        return True
    return bool(x != x)


def _differ(a, b) -> bool:
    return not (_is_missing(a) and _is_missing(b)) if _is_missing(a) or _is_missing(b) else bool(a != b)


class _Table:
    """The sample as a matrix that rows are built from, and the way back to what the model takes: an array or a DataFrame."""

    def __init__(self, X):
        self.frame = hasattr(X, "iloc")
        if not self.frame:
            X = np.asarray(X)
            if X.ndim != 2:
                raise ValueError("the sample must have two dimensions")
            self.matrix = X if X.dtype == object or X.dtype.kind in "fiub" else X.astype(object)  # the replacement must get the sample's own type
            self.single = [X.dtype == np.float32] * X.shape[1]
            return
        self.names, self.dtypes = list(X.columns), list(X.dtypes)
        self.single = [str(t) in ("float32", "Float32") for t in self.dtypes]
        # None and NaN are different categories in an object column, so it is taken as is; pandas' own missing marker becomes NaN
        columns = [X.iloc[:, j].to_numpy(dtype=object) if t == object else X.iloc[:, j].to_numpy(dtype=object, na_value=np.nan) for j, t in enumerate(self.dtypes)]
        self.matrix = np.empty(X.shape, dtype=object)
        for j, c in enumerate(columns):
            self.matrix[:, j] = c

    def view(self, rows: np.ndarray, loose: int | None = None):
        """`rows` as the model takes them, with the sample's dtypes; column `loose` as float64, to look just beside a whole number."""
        if not self.frame:
            return rows
        pandas = _pandas()
        return pandas.DataFrame({n: pandas.Series(list(rows[:, j]), dtype=object).astype("float64" if j == loose else t)
                                 for j, (n, t) in enumerate(zip(self.names, self.dtypes))}, columns=self.names)

    def closed(self, j: int) -> bool:
        """A pandas `category` column cannot hold a category it does not list."""
        return self.frame and str(self.dtypes[j]) == "category"


class _Columns:
    """What the sample says about each raw column: numeric or not, range, decimals, missing values, observed values."""

    def __init__(self, X: np.ndarray, single: list[bool] | None = None):
        single = single or [X.dtype == np.float32] * X.shape[1]
        self.numeric, self.low, self.high, self.decimals, self.missing, self.seen = [], [], [], [], [], []
        for j in range(X.shape[1]):
            try:
                v = X[:, j].astype(np.float64)
                missing = np.isnan(v)
                v = v[~missing]
                self.numeric.append(len(v) > 0 and not any(isinstance(x, (str, bytes)) for x in X[:, j]))
            except (TypeError, ValueError):
                self.numeric.append(False)
            numeric = self.numeric[-1]
            self.low.append(v.min() if numeric else None)
            self.high.append(v.max() if numeric else None)
            self.decimals.append(_decimals(np.unique(v), single[j]) if numeric else None)
            self.missing.append(bool(numeric and missing.any()))
            gap = next(([x] for x in X[:, j] if _is_missing(x)), [])  # a missing text value is one more category
            self.seen.append([] if numeric else sorted({x for x in X[:, j] if isinstance(x, str)}) + gap)


def _apply(X: np.ndarray, changes: list[Change]) -> np.ndarray:
    out = X[[c.row for c in changes]].copy()
    for i, c in enumerate(changes):
        if c.column is not None:
            out[i, c.column] = c.new
    return out


def random_changes(X: np.ndarray, n: int, rng) -> list[Change]:
    rows, columns = rng.integers(0, len(X), n), rng.integers(0, X.shape[1], n)
    other = rng.integers(0, len(X), n)
    return [Change("random", int(r), int(c), X[r, c], X[o, c]) for r, c, o in zip(rows, columns, other)]


def targeted_changes(X, Z, trees, sources, info: _Columns, unseen: set, rng, gap=None) -> tuple[list[Change], dict]:
    """`gap`: how far the probability of each sample row is from the user's decision limit; the nearest rows are then used."""
    chosen, missing, splits, skipped = [], [], 0, {}
    for feature, threshold, rows in _splits(trees, Z):
        splits += 1
        s = sources[feature]
        why = ("preprocessing not understood" if s is None else "no sample row reaches the split" if not len(rows) else
               "threshold not finite" if not np.isfinite(threshold) else None)
        if why is None and not s.one_hot:
            j = s.column
            if not info.numeric[j] or s.scale == 0:
                why = "column not numeric"
            elif info.decimals[j] is None:
                why = f"values with more than {MAX_DECIMALS} decimals"
            else:
                value = float(f"{(threshold - s.offset) / s.scale:.{info.decimals[j]}f}")
                if not info.low[j] <= value <= info.high[j]:
                    why = "nearest value outside the sample's range"
                elif X.dtype.kind in "iu":
                    value = int(value)
                    why = "whole number above 2**53" if abs(value) > 2**53 else None
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        r = int(rng.choice(rows if gap is None else rows[np.argsort(gap[rows], kind="stable")[:NEAREST]]))
        if s.one_hot:
            others = [v for v in info.seen[s.column] if _differ(v, s.category)]
            if _differ(X[r, s.column], s.category):
                chosen.append(Change("category", r, s.column, X[r, s.column], s.category))
            elif others:
                chosen.append(Change("category", r, s.column, X[r, s.column], others[int(rng.integers(len(others)))]))
            else:
                skipped["only one category in the sample"] = skipped.get("only one category in the sample", 0) + 1
        else:
            chosen.append(Change("threshold", r, s.column, X[r, s.column], value))
            if info.missing[s.column]:
                missing.append(Change("missing", r, s.column, X[r, s.column], np.nan))
    if len(chosen) > MAX_TARGETED:
        skipped[f"limit of {MAX_TARGETED} targeted rows"] = len(chosen) - MAX_TARGETED
    cut = lambda items, most: items if len(items) <= most else [items[i] for i in rng.choice(len(items), most, replace=False)]
    unknown = [Change("unseen category", int(r), j, X[r, j], UNSEEN) for j in sorted(unseen) if any(isinstance(v, str) for v in info.seen[j]) for r in rng.integers(0, len(X), UNSEEN_PER_COLUMN)]
    return cut(chosen, MAX_TARGETED) + cut(missing, MAX_MISSING) + unknown, {"splits": splits, "targeted": splits - sum(skipped.values()), "skipped": skipped}


# ------------------------------------------------------------------------------------- comparing


class _Pair:
    """Both versions, and the rule that says whether they agree on a row."""

    def __init__(self, model, replacement, tolerance: float, table: _Table, decision: dict | None = None):
        self.model, self.replacement, self.tolerance, self.table, self.decision = model, replacement, tolerance, table, decision
        self.on_the_limit = 0  # rows of the last comparison whose scikit-learn probability lies on the decision limit

    def _call(self, X, loose: int | None = None) -> tuple:
        label, prob = self.replacement(self.table.view(X, loose))
        n, k = len(X), len(self.model.classes_)
        if label is None and prob is None:
            raise ValueError("the replacement returned neither labels nor probabilities")
        if label is not None:
            label = np.asarray(label, dtype=object).reshape(-1)
            if len(label) != n:
                raise ValueError(f"the replacement returned {len(label)} labels for {n} rows")
        if prob is not None:
            prob = np.asarray(prob, dtype=np.float64)
            if prob.shape != (n, k):
                raise ValueError(f"the replacement returned probabilities of shape {prob.shape}, expected {(n, k)}: one column per class, in the order of classes_")
        return label, prob

    def compare(self, X, loose: int | None = None) -> tuple[np.ndarray, list[dict]]:
        """(which rows differ, what each version says about each row)."""
        given = self.table.view(X, loose)
        p, expected = self.model.predict_proba(given), np.asarray(self.model.predict(given), dtype=object)
        error = [None] * len(X)
        try:
            label, prob = self._call(X, loose)
        except Exception as batch:  # noqa: BLE001 - find the rows that make it fail
            label, prob = np.empty(len(X), dtype=object), np.full(p.shape, np.nan)
            for i in range(len(X)):
                try:
                    one, q = self._call(X[i:i + 1], loose)
                    label[i], prob[i] = expected[i] if one is None else one[0], p[i] if q is None else q[0]
                except Exception as exc:  # noqa: BLE001
                    error[i] = f"{type(exc).__name__}: {str(exc)[:300]}"
            if not any(error):  # only whole batches fail
                error = [f"on a batch of {len(X)} rows, {type(batch).__name__}: {str(batch)[:300]}"] * len(X)
        bad = np.array([e is not None for e in error])
        crossed = np.zeros(len(X), dtype=bool)
        if self.decision:
            if prob is None:
                raise ValueError("a decision limit needs probabilities, and the replacement returns only labels")
            limit, column = self.decision["limit"], list(self.model.classes_).index(self.decision["class"])
            a, b = p[:, column], prob[:, column]
            touching = np.abs(a - limit) <= TIE
            self.on_the_limit = int(touching.sum())
            crossed = np.isfinite(b) & ((a >= limit) != (b >= limit)) & ~(touching & (np.abs(b - limit) <= TIE))
            bad |= crossed
        if label is not None:
            tied = p >= p.max(axis=1, keepdims=True) - TIE
            bad |= np.array([a != b and not any(t and c == b for c, t in zip(self.model.classes_, tied[i]))
                             for i, (a, b) in enumerate(zip(expected, label))], dtype=bool)
        gap = None if prob is None else np.abs(p - prob).max(axis=1)
        if gap is not None:
            bad |= ~(gap <= self.tolerance)  # written so that NaN counts as a difference
        said = [{"expected": _plain(expected[i]), "replacement": error[i] or (None if label is None else _plain(label[i])),
                 "largest_probability_change": None if gap is None or not np.isfinite(gap[i]) else float(gap[i])}
                | ({"decision": {"class": _plain(self.decision["class"]), "expected": float(a[i]), "replacement": float(b[i])}} if crossed[i] else {})
                for i in np.flatnonzero(bad)]
        return bad, said

    def agrees(self, row, loose: int) -> bool:
        return not self.compare(row[None, :], loose)[0][0]


def _plain(v):
    v = v.item() if isinstance(v, np.generic) else v
    return "missing" if _is_missing(v) else v


def _only_there(pair: _Pair, X, c: Change) -> bool:
    """True when both versions agree one millionth to each side of the value. That shows where they differ, not why."""
    if c.kind not in ("threshold", "random") or not isinstance(_plain(c.new), (int, float)) or _plain(c.new) == 0:
        return False
    row = _apply(X, [c])[0]
    if row.dtype.kind in "iu":
        row = row.astype(np.float64)
    if row.dtype.kind not in "fO":
        return False
    near = []
    for e in (1e-6, -1e-6):
        r = row.copy()
        r[c.column] = float(c.new) * (1 + e)
        near.append(pair.agrees(r, c.column))
    return all(near)


def _decision(classes, limit: float | None, positive) -> dict | None:
    """The class and limit of a user who acts when a probability is at or above the limit."""
    if limit is None:
        if positive is not None:
            raise ValueError("--positive-class needs --decide-at")
        return None
    if not 0 < limit <= 1:
        raise ValueError("the decision limit must be between 0 and 1")
    listed = ", ".join(str(c) for c in classes)
    if positive is None:
        if len(classes) != 2:
            raise ValueError(f"the model has more than two classes: choose one with --positive-class ({listed})")
        return {"class": classes[1], "limit": limit}
    found = [c for c in classes if c == positive or str(c) == str(positive)]
    if not found:
        raise ValueError(f"the model has no class {positive!r}: choose one of {listed}")
    return {"class": found[0], "limit": limit}


def check_model(model, replacement, X, names: list[str] | None = None, tolerance: float = 0.01, seed: int = 1, collect: list | None = None,
                decide_at: float | None = None, positive=None) -> dict:
    """Compare a fitted classifier with `replacement`, a function X -> (labels or None, probabilities or None).

    `X` holds the sample rows: an array, or a DataFrame when the model was fitted on one. The replacement gets the same type.
    `decide_at`: also report rows where the probability of class `positive` (the second of two classes by default) is at or
    above this limit in one version and below it in the other.
    `collect`: a list that receives every example with its exact input row, for `replay.save`.
    """
    fitted_names = getattr(model, "feature_names_in_", None)
    if fitted_names is not None:
        if not hasattr(X, "iloc"):
            raise ValueError("the model was fitted on a DataFrame: the sample must be a DataFrame too")
        if absent := [n for n in fitted_names if n not in X.columns]:
            raise ValueError(f"the sample has no column named {', '.join(absent)}")
        if len(set(X.columns)) != len(X.columns):
            raise ValueError("the sample has several columns with the same name")
        X = X[list(fitted_names)]  # other columns, such as the target, are ignored
        names = list(fitted_names)
    elif hasattr(X, "iloc"):
        names, X = [str(n) for n in X.columns], X.to_numpy()
    table = _Table(X)
    X, given = table.matrix, X
    if len(X) < 2:
        raise ValueError("the sample must have at least 2 rows")
    if not tolerance >= 0:
        raise ValueError("tolerance must be >= 0")
    if not hasattr(model, "predict_proba") or getattr(model, "classes_", None) is None or isinstance(model.classes_, list):
        raise ValueError("the model must be a fitted single-output classifier with predict_proba")
    if getattr(model, "n_features_in_", X.shape[1]) != X.shape[1]:
        raise ValueError(f"the model takes {model.n_features_in_} columns, the sample has {X.shape[1]} (use --drop for the target column)")
    names = names or [f"column {j}" for j in range(X.shape[1])]
    decision = _decision(list(model.classes_), decide_at, positive)
    pair = _Pair(model, replacement, tolerance, table, decision)
    try:
        pair._call(X[:1])
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"the replacement fails on the first sample row: {type(exc).__name__}: {str(exc)[:400]}") from None

    info, unseen, notes = _Columns(X, table.single), set(), []
    prep, last = (model[:-1], model[-1]) if hasattr(model, "steps") else (None, model)
    has_prep = prep is not None and len(prep.steps) > 0
    given = given if table.frame else X
    sources = [Source(j) for j in range(X.shape[1])]
    sources = _trace(prep, given, sources, unseen) if has_prep else sources
    unseen = {j for j in unseen if not table.closed(j)}
    groups = {"sample": [Change("sample", i) for i in range(len(X))], "random": random_changes(X, RANDOM_ROWS, np.random.default_rng(100 + seed))}
    coverage, trees = None, _trees(last)
    if trees is None:
        notes.append(f"{type(last).__name__}: no tree splits to target, so only sample and random rows were compared")
    else:
        Z = np.asarray(_dense(prep.transform(given)) if has_prep else given, dtype=np.float64)
        near = None if decision is None else np.abs(model.predict_proba(table.view(X))[:, list(model.classes_).index(decision["class"])] - decision["limit"])
        groups["targeted"], coverage = targeted_changes(X, Z, trees, sources, info, unseen, np.random.default_rng(seed), near)
        if coverage["targeted"] < coverage["splits"]:
            notes.append(f"{coverage['splits'] - coverage['targeted']} of {coverage['splits']} tree splits were not targeted: "
                         + ", ".join(f"{why} ({n})" for why, n in sorted(coverage["skipped"].items())))

    counts, examples, by_column, already = {}, [], {}, set()
    moved, on_the_limit = {g: 0 for g in groups}, 0
    for group, changes in groups.items():
        if not changes:
            counts[group] = {"rows": 0, "changed": 0}
            continue
        rows = _apply(X, changes)
        bad, said = pair.compare(rows)
        at = np.flatnonzero(bad)
        moved[group], on_the_limit = sum("decision" in s for s in said), on_the_limit + pair.on_the_limit
        already |= set(at.tolist()) if group == "sample" else set()
        counts[group] = {"rows": len(rows), "changed": len(at)}
        told = set()
        for i, what in sorted(zip(at, said), key=lambda t: "decision" not in t[1]):  # changed decisions first
            c = changes[i]
            if c.column is not None:
                if c.row in already:  # this sample row differs as it is, so the new value is not the cause
                    continue
                by_column[names[c.column]] = by_column.get(names[c.column], 0) + 1
            value = (c.column, repr(_plain(c.new)))
            if len(told) < EXAMPLES and (c.column is None or value not in told):  # one example per new value
                told.add(value if c.column is not None else i)
                example = {"group": group, "kind": c.kind, "sample_row": c.row, **what}
                if c.column is not None:
                    example |= {"column": names[c.column], "from": _plain(c.old), "to": _plain(c.new), "agree_beside_value": _only_there(pair, X, c)}
                examples.append(example | {"row": {n: _plain(v) for n, v in zip(names, rows[i])}})
                if collect is not None:
                    collect.append((example, table.view(rows[i:i + 1])))
    return {"all_passed": not any(c["changed"] for c in counts.values()), "model": type(last).__name__, "tolerance": tolerance, "seed": seed,
            "decision": decision and {"class": _plain(decision["class"]), "limit": decision["limit"], "changed": moved, "on_the_limit": on_the_limit}, "groups": counts, "coverage": coverage, "changes_by_column": dict(sorted(by_column.items(), key=lambda kv: -kv[1])), "notes": notes, "examples": examples}


def _example_name(e: dict) -> str:
    return f"sample row {e['sample_row']}" + (f" with {e['column']} = {e['to']!r} (was {e['from']!r})" if "column" in e else "")


def _example_text(e: dict) -> str:
    change = "" if e["largest_probability_change"] is None else f", probability change {e['largest_probability_change']:.3g}"
    text = f"  scikit-learn: {e['expected']!r}   replacement: {e['replacement']!r}{change}"
    if d := e.get("decision"):
        text += f"\n  probability of {d['class']!r}: {d['expected']:.6g} and {d['replacement']:.6g}, on either side of your limit"
    return text


def to_text(result: dict) -> str:
    titles = {"sample": "your sample rows", "random": "sample rows with one random change", "targeted": "rows aimed at the model's tree splits"}
    lines = ["CHANGED: the two versions disagree on realistic inputs" if not result["all_passed"] else "NO DIFFERENCE FOUND (this is a test, not a proof)", ""]
    lines += [f"  {titles[g]:<40} {c['changed']:>6} of {c['rows']} changed" for g, c in result["groups"].items()]
    if d := result["decision"]:
        what, n = f"Your decision (probability of {d['class']!r} at or above {d['limit']:g})", sum(d["changed"].values())
        lines += ["", f"{what} changed for {n} row{'s' * (n != 1)}: " + ", ".join(f"{k} {g}" for g, k in d["changed"].items()) if n else f"{what} did not change in any row."]
        if d["on_the_limit"]:
            lines.append(f"Note: {d['on_the_limit']} compared rows lie exactly on your limit, where the last digit decides. That alone is not counted as a change. A limit between two possible\n"
                         "probabilities avoids it.")
    if result["changes_by_column"]:
        lines += ["", "Columns whose new value caused a change: " + ", ".join(f"{k} ({n})" for k, n in list(result["changes_by_column"].items())[:8])]
    lines += [f"Note: {n}" for n in result["notes"]]
    shown = sorted(result["examples"], key=lambda e: ("decision" not in e, e["expected"] == e["replacement"], e["group"] != "sample"))[:3]
    for e in shown:
        lines += ["", f"Example: {_example_name(e)}", _example_text(e)]
        if e.get("agree_beside_value"):
            lines.append("  Both agree just beside this value, so only this exact value is treated differently. Usual causes: rounding, or `<` instead of `<=`.")
    if shown:
        lines += ["", "What to do: see 'When predictions change' in docs/CHECK_MODEL.md. Sample rows are counted from 0."]
    return "\n".join(lines) + "\n"


def run(model: Path, replacement: str, data: Path, drop: tuple[str, ...] = (), tolerance: float = 0.01, seed: int = 1, save_failures: Path | None = None,
        decide_at: float | None = None, positive: str | None = None) -> dict:
    from . import replay

    if save_failures:
        replay.check_target(save_failures)
    fitted = load_model(model)
    X, names = load_rows(data, drop, hasattr(fitted, "feature_names_in_"))
    if getattr(fitted, "classes_", None) is None:
        raise ValueError("the model must be a fitted classifier")
    function, found = load_replacement(replacement, fitted.classes_), []
    result = {"model_file": str(model), "replacement": str(replacement), "data": str(data), **check_model(fitted, function, X, names, tolerance, seed, found, decide_at, positive)}
    if save_failures:
        columns = list(next(iter(result["examples"]))["row"]) if found else []
        result["saved_failures"] = replay.save(save_failures, found, fitted, function, columns, tolerance, model, replacement, _decision(list(fitted.classes_), decide_at, positive))
    return result
