"""Pipeline suites: an ML preprocessing + inference pipeline described by NAME.pipeline.toml.

The reference module has a `fit` function (training stays in Python: it is never migrated) and one function
per serving step. The contract declares the raw table columns, the steps with their inputs and outputs, and
the final result. Each step is a task; two more tasks cover the whole pipeline:

- `chain`: the implementation's own steps composed, so errors that each step's tolerance hides still add up;
- the `entry` function, when declared: one fused call from raw columns to the result.

Inputs are never drawn per step. The reference is fitted on a few generated training tables, serving tables
are generated separately (missing values, unseen categories), and the reference pipeline is run so that every
step receives values that really reach it. `verify`, `fuzz`, `bench` and `decide` then run unchanged.
"""
from __future__ import annotations

import json
import re
import tomllib
import types
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .contract import _bool, _fail, _int, _keys, _layout, _number, _pick, resolve, st

SUFFIX = ".pipeline.toml"
CHAIN = "chain"
COLUMN_KINDS = ("float", "int", "category")
OUTPUT_DTYPES = ("float64", "float32", "int64", "int32", "bool", "text")
INVALID_KINDS = ("length", "infinite", "missing")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def is_pipeline(suite) -> bool:
    return str(suite).endswith(SUFFIX)


class PipelineError(ValueError):
    """The contract and the reference pipeline disagree: never the candidate's fault."""


@dataclass(frozen=True)
class Column:
    name: str
    kind: str
    min: float = 0.0
    max: float = 0.0
    dtype: str = "float64"
    missing: bool = False
    values: tuple[str, ...] = ()
    unseen: bool = False
    target: bool = False


@dataclass(frozen=True)
class Step:
    """A function: `args` name columns, outputs of earlier steps or "state.KEY"; `outputs` name its results."""

    name: str
    args: tuple[str, ...]
    outputs: tuple[str, ...]
    dtypes: tuple[str | None, ...]
    atol: float
    rtol: float
    allow_nan: bool = False
    description: str = ""


@dataclass(frozen=True)
class Pipeline:
    path: Path
    name: str
    version: int
    reference: Path
    fit: str
    fixtures: int
    min_rows: int
    max_rows: int
    train_rows: int
    fitted_models: int
    row_independent: bool
    validates_inputs: bool
    skip_invalid: tuple[str, ...]
    columns: dict[str, Column]
    steps: tuple[Step, ...]
    chain: Step
    entry: Step | None
    depends: tuple[Path, ...] = ()

    @property
    def base(self) -> str:
        return self.path.name[: -len(SUFFIX)]

    @property
    def cases_path(self) -> Path:
        return self.path.parent / f"{self.base}.cases.json"

    @property
    def manifest_path(self) -> Path:
        return self.path.parent / f"{self.base}.frozen.sha256.json"

    @property
    def tasks(self) -> dict[str, Step]:
        return {s.name: s for s in (*self.steps, self.chain, *([self.entry] if self.entry else []))}

    @property
    def features(self) -> tuple[Column, ...]:
        return tuple(c for c in self.columns.values() if not c.target)

    def frozen_files(self) -> list[tuple[str, Path]]:
        import os

        key = lambda p: Path(os.path.relpath(p, self.path.parent)).as_posix()
        return [(key(p), p) for p in (self.reference, self.path, self.cases_path, *self.depends)]


# ------------------------------------------------------------------------------------- parsing


def _column(where: str, name: str, raw: dict) -> Column:
    where = f"{where} column {name!r}"
    if not _NAME.match(name):
        _fail(where, "names must be identifiers")
    kind = raw.get("kind")
    if kind not in COLUMN_KINDS:
        _fail(where, f"kind must be one of {', '.join(COLUMN_KINDS)} (got {kind!r})")
    common = {"kind", "role"}
    _keys(where, raw, common | {"float": {"min", "max", "dtype", "missing"}, "int": {"min", "max"}, "category": {"values", "missing", "unseen"}}[kind])
    if raw.get("role", "feature") not in ("feature", "target"):
        _fail(where, "role must be \"feature\" or \"target\"")
    target = raw.get("role") == "target"
    if kind == "category":
        values = raw.get("values")
        if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values) or len(set(values)) != len(values):
            _fail(where, "`values` must be a non-empty list of distinct strings (the categories seen in training)")
        return Column(name, kind, missing=_bool(where, raw, "missing"), values=tuple(values), unseen=_bool(where, raw, "unseen"), target=target)
    if "min" not in raw or "max" not in raw:
        _fail(where, "numeric columns need `min` and `max`")
    if kind == "int":
        lo, hi = _int(where, raw["min"], "min", lo=-(2**62)), _int(where, raw["max"], "max", lo=-(2**62))
        if hi < lo:
            _fail(where, "max must be >= min")
        return Column(name, kind, lo, hi, dtype="int64", target=target)
    lo, hi = _number(where, raw["min"], "min"), _number(where, raw["max"], "max")
    if not lo < hi:
        _fail(where, "min must be < max")
    dtype = raw.get("dtype", "float64")
    if dtype not in ("float64", "float32"):
        _fail(where, "dtype must be float64 or float32")
    if dtype == "float32" and (float(np.float32(lo)) != lo or float(np.float32(hi)) != hi):
        _fail(where, "min and max must be exactly representable in float32")
    return Column(name, kind, lo, hi, dtype=dtype, missing=_bool(where, raw, "missing"), target=target)


def _names(where: str, raw: dict, key: str) -> list[str]:
    value = raw.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        _fail(where, f"`{key}` must be a non-empty list of strings")
    return value


def _tolerance(where: str, raw: dict) -> tuple[float, float]:
    for key in ("atol", "rtol"):
        if key not in raw or _number(where, raw[key], key) < 0:
            _fail(where, f"`{key}` is required and must be >= 0 (use 0.0 for exact match)")
    return float(raw["atol"]), float(raw["rtol"])


def load(path: Path) -> Pipeline:
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"pipeline contract not found: {path}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"contract {path.name}: invalid TOML: {exc}") from None
    where = path.name
    _keys(where, raw, {"pipeline", "columns", "steps", "result"})
    head = raw.get("pipeline") or {}
    _keys(f"{where} [pipeline]", head, {"name", "version", "reference", "fit", "description", "depends", "fixtures_per_task", "min_rows", "max_rows",
                                        "train_rows", "fitted_models", "row_independent", "validates_inputs", "skip_invalid"})
    for key in ("name", "reference", "fit"):
        if not isinstance(head.get(key), str):
            _fail(where, f"[pipeline] needs `{key}` (a string)")
    reference = (path.parent / head["reference"]).resolve()
    if not reference.is_file():
        _fail(where, f"reference file not found: {reference}")
    depends_raw = head.get("depends", [])
    if not isinstance(depends_raw, list) or not all(isinstance(d, str) for d in depends_raw):
        _fail(where, "[pipeline] depends must be a list of file paths (relative to the contract)")
    depends = tuple((path.parent / d).resolve() for d in depends_raw)
    if missing := [str(d) for d in depends if not d.is_file()]:
        _fail(where, f"dependency file(s) not found: {', '.join(missing)}")
    min_rows = _int(where, head.get("min_rows", 1), "min_rows")
    max_rows = _int(where, head.get("max_rows", 12), "max_rows", lo=max(1, min_rows))
    train_rows = _int(where, head.get("train_rows", 20), "train_rows", lo=2)
    fitted = _int(where, head.get("fitted_models", 24), "fitted_models", lo=2)
    skip = head.get("skip_invalid", [])
    if not isinstance(skip, list) or any(s not in INVALID_KINDS for s in skip):
        _fail(where, f"skip_invalid entries must be among {', '.join(INVALID_KINDS)}")

    raw_columns = raw.get("columns") or {}
    columns = {name: _column(where, name, c if isinstance(c, dict) else {}) for name, c in raw_columns.items()}
    if short := [c.name for c in columns.values() if c.kind == "category" and not c.unseen and len(c.values) > train_rows]:
        _fail(where, f"train_rows must be at least the number of categories of {', '.join(short)}")
    features = [c.name for c in columns.values() if not c.target]
    if not features:
        _fail(where, "declare at least one feature column in [columns.<name>]")

    known: dict[str, str | None] = {name: None for name in features}
    used: list[str] = []
    steps = []
    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        _fail(where, "declare the pipeline's steps, in order, as [[steps]] tables")
    for s in raw_steps:
        name = s.get("name") if isinstance(s, dict) else None
        swhere = f"{where}: step {name!r}"
        if not isinstance(name, str) or not _NAME.match(name) or name in (CHAIN, head["fit"]) or name in {x.name for x in steps}:
            _fail(swhere, f"each step needs a distinct function name (not {CHAIN!r} or the fit function)")
        _keys(swhere, s, {"name", "args", "outputs", "atol", "rtol", "allow_nan", "dtypes", "description"})
        args, outputs = _names(swhere, s, "args"), _names(swhere, s, "outputs")
        for a in args:
            if not a.startswith("state.") and a not in known:
                _fail(swhere, f"unknown argument {a!r}: use a feature column, an earlier step's output or \"state.KEY\"")
            if a not in used and (a.startswith("state.") or a in columns):
                used.append(a)
        dtypes = s.get("dtypes", [None] * len(outputs))
        if not isinstance(dtypes, list) or len(dtypes) != len(outputs) or any(d is not None and d not in OUTPUT_DTYPES for d in dtypes):
            _fail(swhere, f"`dtypes` must list one of {', '.join(OUTPUT_DTYPES)} per output")
        for o, d in zip(outputs, dtypes):
            if o in known or o in columns or not _NAME.match(o):
                _fail(swhere, f"output {o!r} must be a new identifier")
            known[o] = d
        atol, rtol = _tolerance(swhere, s)
        steps.append(Step(name, tuple(args), tuple(outputs), tuple(dtypes), atol, rtol, _bool(swhere, s, "allow_nan"), str(s.get("description", ""))))

    result = raw.get("result") or {}
    rwhere = f"{where} [result]"
    _keys(rwhere, result, {"outputs", "atol", "rtol", "allow_nan", "entry", "entry_args"})
    finals = _names(rwhere, result, "outputs")
    for o in finals:
        if o not in known or o in columns:
            _fail(rwhere, f"output {o!r} is not produced by a step")
    atol, rtol = _tolerance(rwhere, result)
    entry_name, entry_args = result.get("entry"), result.get("entry_args")
    if entry_args is not None:
        entry_args = _names(rwhere, result, "entry_args")
        if sorted(entry_args) != sorted(used):
            _fail(rwhere, f"entry_args must list exactly the raw columns and state the steps use: {', '.join(used)}")
    order = tuple(entry_args or used)
    dtypes = tuple(known[o] for o in finals)
    chain = Step(CHAIN, order, tuple(finals), dtypes, atol, rtol, _bool(rwhere, result, "allow_nan"), "all steps composed, raw columns to result")
    entry = None
    if entry_name is not None:
        if not isinstance(entry_name, str) or not _NAME.match(entry_name) or entry_name in {CHAIN, head["fit"], *(s.name for s in steps)}:
            _fail(rwhere, "entry must be the name of a function other than the steps, the fit function and `chain`")
        entry = Step(entry_name, order, tuple(finals), dtypes, atol, rtol, chain.allow_nan, "one fused call, raw columns to result")
    independent = head.get("row_independent", True)
    if not isinstance(independent, bool):
        _fail(where, "`row_independent` must be true or false")
    return Pipeline(path, head["name"], _int(where, head.get("version", 1), "version", lo=1), reference, head["fit"],
                    _int(where, head.get("fixtures_per_task", 12), "fixtures_per_task", lo=1), min_rows, max_rows, train_rows, fitted, independent,
                    _bool(where, head, "validates_inputs"), tuple(skip), columns, tuple(steps), chain, entry, depends)


@lru_cache(maxsize=8)
def _cached(path: Path, stamp: int) -> Pipeline:
    return load(path)


def load_for(root: Path, suite: str) -> Pipeline:
    path = resolve(root, suite)
    return _cached(path, path.stat().st_mtime_ns) if path.is_file() else load(path)


def tolerances(p: Pipeline) -> dict[str, dict]:
    return {t.name: {"id": t.name, "description": t.description, "args": list(t.args), "atol": t.atol, "rtol": t.rtol, "outputs": len(t.outputs), "allow_nan": t.allow_nan,
                     "dtypes": list(t.dtypes), "exact_integers": True, "strategy": "pipeline"} for t in p.tasks.values()}


# ------------------------------------------------------------------------------------- execution


def _store(env: dict, step: Step, value) -> None:
    if len(step.outputs) == 1:
        env[step.outputs[0]] = value
        return
    if not isinstance(value, (tuple, list)) or len(value) != len(step.outputs):
        raise TypeError(f"step {step.name!r} must return {len(step.outputs)} outputs")
    env.update(zip(step.outputs, value))


def compose(module, p: Pipeline):
    """`chain` for an implementation: its own steps, each fed with its own earlier outputs."""

    def chain(*args):
        env = dict(zip(p.chain.args, args, strict=True))
        for step in p.steps:
            _store(env, step, getattr(module, step.name)(*(env[a] for a in step.args)))
        out = tuple(env[o] for o in p.chain.outputs)
        return out if len(out) > 1 else out[0]

    return chain


def bind(module, p: Pipeline):
    """A view of an implementation module that also has `chain` (when it implements every step)."""
    view = types.ModuleType(module.__name__)
    view.__dict__.update({k: v for k, v in vars(module).items() if not k.startswith("__")})
    if all(callable(getattr(module, s.name, None)) for s in p.steps):
        view.chain = compose(module, p)
    return view


def _state(p: Pipeline, module, table: dict) -> dict:
    """Fit the reference; return the declared state entries as "state.KEY"."""
    fit = getattr(module, p.fit, None)
    if not callable(fit):
        raise PipelineError(f"reference {p.reference.name} has no function {p.fit!r}")
    try:
        state = fit(deepcopy(table))
    except Exception as exc:  # noqa: BLE001 - whatever the reference raises is a contract problem
        raise PipelineError(f"{p.fit} failed on a training table the contract allows: {type(exc).__name__}: {exc}; table = {_show(table)}") from None
    out = {}
    for key in (a for a in p.chain.args if a.startswith("state.")):
        if not isinstance(state, dict) or key[6:] not in state:
            raise PipelineError(f"{p.fit} must return a dict with the key {key[6:]!r}")
        value = state[key[6:]]
        value = value.item() if isinstance(value, np.generic) else value
        numeric = np.asarray(value).dtype.kind in "fiub" if not isinstance(value, (str, list, type(None))) else False
        text = isinstance(value, list) and all(isinstance(v, str) for v in value)
        if not (numeric or text) or (numeric and not np.isfinite(np.asarray(value, dtype=float)).all()):
            raise PipelineError(f"{p.fit}: state {key[6:]!r} must be finite numbers, an array of them, or a list of strings; table = {_show(table)}")
        out[key] = value
    return out


def _show(table: dict) -> str:
    return str({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in table.items()})[:600]


def _run(p: Pipeline, module, env: dict, stop: str | None = None) -> dict:
    """The reference pipeline on `env`, keeping every intermediate value; stops before step `stop`."""
    env = dict(env)
    for step in p.steps:
        if step.name == stop:
            break
        try:
            value = getattr(module, step.name)(*deepcopy([env[a] for a in step.args]))
            _store(env, step, value)
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(f"reference step {step.name!r} failed on a serving table the contract allows: {type(exc).__name__}: {exc}; "
                                f"table = {_show({c.name: env[c.name] for c in p.features})}") from None
    return env


# ------------------------------------------------------------------------------------- generation


def _numeric(draw, c: Column, n: int) -> np.ndarray:
    import hypothesis.extra.numpy as hnp

    if c.kind == "int":
        lo, hi = int(c.min), int(c.max)
        special = [v for v in (lo, hi, 0, 1) if lo <= v <= hi]
        return draw(hnp.arrays(np.int64, n, elements=st.one_of(st.integers(lo, hi), st.sampled_from(special))))
    width = 32 if c.dtype == "float32" else 64
    special = [v for v in (c.min, c.max, 0.0, -0.0, 1.0, (c.min + c.max) / 2) if c.min <= v <= c.max and (width == 64 or float(np.float32(v)) == v)]
    return draw(hnp.arrays(np.dtype(c.dtype), n, elements=st.one_of(st.floats(c.min, c.max, allow_nan=False, width=width), st.sampled_from(special))))


def _near(values: tuple[str, ...]) -> list[str]:
    """Strings that look like a known category but are not: case, whitespace, empty, non-ASCII."""
    known = set(values)
    return [s for s in dict.fromkeys([""] + [f(v) for v in values for f in (str.upper, str.lower, str.title, lambda s: s + " ", lambda s: " " + s, lambda s: s[:-1], lambda s: s + "é")])
            if s not in known]


def _column_values(draw, c: Column, n: int):
    if c.kind == "category":
        options = [st.sampled_from(c.values)]
        if c.missing:
            options.append(st.none())
        if c.unseen:
            options += [st.sampled_from(_near(c.values)), st.text(st.characters(codec="utf-8", exclude_characters="\x00"), max_size=6).filter(lambda s: s not in c.values)]
        return draw(st.lists(st.one_of(*options), min_size=n, max_size=n))
    a = _numeric(draw, c, n)
    if c.missing:
        a[np.array(draw(st.lists(st.booleans(), min_size=n, max_size=n)), dtype=bool)] = np.nan
    return a


def _table(draw, p: Pipeline) -> dict:
    n = draw(st.integers(p.min_rows, p.max_rows))
    return {c.name: _column_values(draw, c, n) for c in p.features}


def _training_table(rng: np.random.Generator, p: Pipeline, i: int) -> dict:
    """Training table number `i`: varied sizes and spreads, and every fourth one has a constant column.

    A training column always has at least one value, and contains every declared category unless `unseen`. Then
    every second table lacks one category, a different one each time: vocabularies of the same size but different
    content expose a port that keeps the first one it saw.
    """
    least = max([2, *(len(c.values) for c in p.columns.values() if c.kind == "category" and not c.unseen)])
    n = int(rng.integers(least, p.train_rows + 1)) if i else p.train_rows
    table = {}
    for c in p.columns.values():
        if c.kind == "category":
            known = c.values
            if c.unseen and len(known) > 1 and i % 2 == 0:
                known = [v for j, v in enumerate(known) if j != (i // 2) % len(known)]
            values = [known[j] for j in rng.integers(0, len(known), size=n)]
            if c.unseen and n >= len(known):
                values[: len(known)] = known
            if c.missing:
                values = [None if r < 0.2 else v for v, r in zip(values, rng.random(n))]
            if not c.unseen:
                values = (list(c.values) + values)[:n]
            elif all(v is None for v in values):
                values[0] = known[0]
            table[c.name] = values
        else:
            lo, hi = c.min, c.max
            if i % 2 and not c.target:  # a narrow range, so serving values fall outside what training saw
                mid = rng.uniform(lo, hi)
                lo, hi = max(lo, mid - (hi - lo) / 20), min(hi, mid + (hi - lo) / 20)
            a = np.clip(rng.uniform(lo, hi, size=n), c.min, c.max)
            a = np.clip(np.rint(a), c.min, c.max).astype(np.int64) if c.kind == "int" else a.astype(c.dtype)
            if c.missing:
                a[1:][rng.random(n - 1) < 0.2] = np.nan
            table[c.name] = a
    numeric = [c for c in p.features if c.kind != "category"]
    if i % 4 == 3 and numeric:
        a = table[numeric[(i // 4) % len(numeric)].name]
        a[~np.isnan(a) if a.dtype.kind == "f" else slice(None)] = a[0]
    return table


_MODELS: dict[tuple, list[tuple[dict, dict]]] = {}


def models(p: Pipeline, module) -> list[tuple[dict, dict]]:
    """(state, training table) of `fitted_models` models, fitted once per process: real training is too slow to run per example.

    Examples switch between them, so a port that keeps state from an earlier model is caught too.
    """
    key = (p.path, p.path.stat().st_mtime_ns, p.reference.stat().st_mtime_ns)
    if key not in _MODELS:
        rng = np.random.default_rng(20_260_301)
        tables = [_training_table(rng, p, i) for i in range(p.fitted_models)]
        _MODELS[key] = [(_state(p, module, t), t) for t in tables]
    return _MODELS[key]


def _relayout(draw, value):
    """Memory layouts callers really pass: C, Fortran, strided, and read-only (e.g. arrays taken from pandas)."""
    if not isinstance(value, np.ndarray) or value.ndim == 0:
        return value
    a = _layout(draw, value)
    if draw(st.integers(0, 3)) == 0:
        a = a.copy(order="K") if a is value else a
        a.flags.writeable = False
    return a


SCENARIOS = ("plain", "plain", "shifted", "blank", "single", "repeated", "repeated")


def _env(draw, p: Pipeline, module) -> dict:
    """A generated serving table plus the state of one of the fitted models.

    Independent random tables rarely separate fitted state from batch statistics, so some examples are steered:
    a column far from its training range, a column with every value missing, a one-row batch, and integer columns
    that repeat training values. Those land exactly on thresholds a model took from its training data, where a
    last-digit difference in scaling changes the branch and so the prediction.
    """
    serve = _table(draw, p)
    scenario = draw(st.sampled_from(SCENARIOS))
    numeric = [c for c in p.features if c.kind != "category"]
    if scenario == "shifted" and numeric:
        c = draw(st.sampled_from(numeric))
        a, edge = serve[c.name], draw(st.sampled_from([c.min, c.max]))
        moved = np.clip(edge + (a.astype(np.float64) - edge) * 0.05, c.min, c.max)
        serve[c.name] = np.rint(moved).astype(a.dtype) if c.kind == "int" else moved.astype(a.dtype)
    elif scenario == "blank" and any(c.missing for c in p.features):
        c = draw(st.sampled_from([c for c in p.features if c.missing]))
        serve[c.name] = [None] * len(serve[c.name]) if c.kind == "category" else np.full_like(serve[c.name], np.nan)
    elif scenario == "single" and p.min_rows <= 1:
        serve = {k: _rows(v, 0) for k, v in serve.items()}
    fitted = models(p, module)
    state, train = fitted[draw(st.integers(0, len(fitted) - 1))]
    if scenario == "repeated":
        for c in (c for c in numeric if c.kind == "int"):
            picks = draw(st.lists(st.integers(0, len(train[c.name]) - 1), min_size=len(serve[c.name]), max_size=len(serve[c.name])))
            serve[c.name] = train[c.name][np.array(picks, dtype=np.intp)]
    return {**serve, **state}


def _ties(draw, module, step: Step, env: dict) -> dict:
    """Sometimes set elements of a float input equal to a fitted value, or so close that float32 cannot tell.

    `<` and `<=` differ only at a tie, and a float32 comparison only just beside one. Both are rare in generated
    data but normal in production (a probability equal to the cutoff, a value next to a tree threshold). Dropped
    when the reference does not accept the result.
    """
    floats = {a: env[a] for a in step.args if np.asarray(env[a]).dtype.kind == "f" and np.size(env[a])}
    data = [a for a, v in floats.items() if not a.startswith("state.") and isinstance(v, np.ndarray)]
    fitted = [a for a in floats if a.startswith("state.")]
    if not data or not fitted or draw(st.integers(0, 2)):
        return env
    name = draw(st.sampled_from(data))
    a = np.array(env[name], order="C")
    flat, pool = a.reshape(-1), np.asarray(env[draw(st.sampled_from(fitted))]).reshape(-1)
    for i in draw(st.lists(st.integers(0, flat.size - 1), min_size=min(8, flat.size), max_size=24)):
        v = pool[draw(st.integers(0, pool.size - 1))]
        flat[i] = v + draw(st.sampled_from([0.0, 1e-9, -1e-9])) * max(abs(v), 1e-3)
    tied = {**env, name: a}
    try:
        getattr(module, step.name)(*deepcopy([tied[x] for x in step.args]))
    except Exception:  # noqa: BLE001 - not a value this step accepts
        return env
    return tied


def strategy(p: Pipeline, module, task: str):
    """Argument tuples for `task`: values that reach it in the reference pipeline on a generated table."""
    step = p.tasks[task]

    @st.composite
    def good(draw):
        env = _env(draw, p, module)
        if step in p.steps:
            env = _run(p, module, env, stop=task)
            env = _ties(draw, module, step, env)
        return tuple(_relayout(draw, env[a]) for a in step.args)

    return good()


def _invalid_kinds(p: Pipeline) -> dict[str, list[Column]]:
    used = [c for c in p.features if c.name in p.chain.args]
    kinds = {
        "length": used if len(used) > 1 else [],
        "infinite": [c for c in used if c.kind == "float"],
        "missing": [c for c in used if c.kind in ("float", "category") and not c.missing],
    }
    return {k: v for k, v in kinds.items() if v and k not in p.skip_invalid}


def invalid_strategies(p: Pipeline, module, task: str) -> dict[str, object]:
    """Raw tables that break the contract, for the task a caller would hand them to (the entry, else the chain)."""
    if not p.validates_inputs or task != (p.entry or p.chain).name:
        return {}

    def bad(kind: str, columns: list[Column]):
        @st.composite
        def build(draw):
            from hypothesis import assume

            env = _env(draw, p, module)
            c = draw(st.sampled_from(columns))
            value = env[c.name]
            if kind == "length":
                value = np.concatenate([value, value[-1:]]) if isinstance(value, np.ndarray) else value + value[-1:]
                assume(len(value) > len(env[c.name]))
            else:
                assume(len(value) > 0)
                value = value.copy() if isinstance(value, np.ndarray) else list(value)
                i = draw(st.integers(0, len(value) - 1))
                value[i] = draw(st.sampled_from([np.inf, -np.inf])) if kind == "infinite" else np.nan if c.kind == "float" else None
            env[c.name] = value
            return tuple(env[a] for a in p.chain.args)

        return build()

    return {kind: bad(kind, columns) for kind, columns in _invalid_kinds(p).items()}


# ------------------------------------------------------------------------------------- workloads


def _realistic(rng: np.random.Generator, c: Column, n: int, training: bool):
    if c.kind == "category":
        weights = 1.0 / np.arange(1, len(c.values) + 1)
        values = [c.values[i] for i in rng.choice(len(c.values), size=n, p=weights / weights.sum())]
        if c.missing:
            values = [None if r < 0.05 else v for v, r in zip(values, rng.random(n))]
        if c.unseen and not training:
            values = ["unseen-category" if r < 0.01 else v for v, r in zip(values, rng.random(n))]
        return values
    mid, spread = (c.min + c.max) / 2, (c.max - c.min) / 8
    a = np.clip(rng.normal(mid, spread, size=n), c.min, c.max)
    if c.kind == "int":
        return np.rint(a).astype(np.int64)
    a = a.astype(c.dtype)
    if c.missing:
        a[rng.random(n) < 0.1] = np.nan
    return a


def workloads(p: Pipeline, module, rows: int, seed: int = 2718) -> dict[str, tuple]:
    """Per task, its arguments for a serving table of `rows` rows (fitted on 2000 seeded training rows)."""
    rng = np.random.default_rng(seed)
    state = _state(p, module, {c.name: _realistic(rng, c, 2000, True) for c in p.columns.values()})
    env = _run(p, module, {**{c.name: _realistic(rng, c, rows, False) for c in p.features}, **state})
    return {name: tuple(env[a] for a in t.args) for name, t in p.tasks.items()}


def describe(p: Pipeline, rows: int) -> dict[str, str]:
    return {name: f"table of {rows} row{'s' if rows != 1 else ''}" for name in p.tasks}


# ------------------------------------------------------------------------------------- freezing


def encode(value):
    """A typed, strict-JSON form of a value: arrays keep dtype and shape, non-finite floats are strings."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        flat = [encode(v) for v in value.reshape(-1).tolist()]
        return {"$array": {"dtype": str(value.dtype), "shape": list(value.shape), "data": flat}}
    if isinstance(value, float) and not np.isfinite(value):
        return {"$float": "nan" if np.isnan(value) else "inf" if value > 0 else "-inf"}
    if isinstance(value, tuple):
        return {"$tuple": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    return value


def decode(value):
    if isinstance(value, dict):
        if "$array" in value:
            a = value["$array"]
            return np.array([decode(v) for v in a["data"]], dtype=a["dtype"]).reshape(a["shape"])
        if "$float" in value:
            return float(value["$float"])
        return tuple(decode(v) for v in value["$tuple"])
    return [decode(v) for v in value] if isinstance(value, list) else value


def load_cases(p: Pipeline) -> list[dict]:
    cases = json.loads(p.cases_path.read_text(encoding="utf-8"))["cases"]
    return [{**c, "args": [decode(a) for a in c["args"]], **({"expected": decode(c["expected"])} if "expected" in c else {})} for c in cases]


def _rows(value, i: int):
    return value[i:i + 1]


def _check_reference(p: Pipeline, module, args: tuple) -> object:
    """The reference's result for a raw table; also entry == chain and batch == row by row."""
    from .eval import compare

    rules = tolerances(p)[CHAIN]
    out = module.chain(*deepcopy(args))
    if p.entry:
        ok, why, _ = compare(getattr(module, p.entry.name)(*deepcopy(args)), out, rules)
        if not ok:
            raise PipelineError(f"the reference's {p.entry.name!r} and its composed steps disagree: {why}; args = {str(args)[:500]}")
    columns = {c.name for c in p.features}
    n = next(len(a) for a, name in zip(args, p.chain.args) if name in columns)
    if p.row_independent and n > 1:
        single = [module.chain(*deepcopy([_rows(a, i) if name in columns else a for a, name in zip(args, p.chain.args)])) for i in range(n)]
        parts = [out] if len(p.chain.outputs) == 1 else list(out)
        alone = [single] if len(p.chain.outputs) == 1 else list(zip(*single))
        joined = tuple(sum(s, []) if isinstance(s[0], list) else np.concatenate(s) for s in alone)
        ok, why, _ = compare(joined if len(joined) > 1 else joined[0], tuple(parts) if len(parts) > 1 else parts[0], rules)
        if not ok:
            raise PipelineError(f"the reference's result for a row depends on the other rows of the batch ({why}); set row_independent = false if intended; "
                                f"args = {str(args)[:500]}")
    return out


def _collect(p: Pipeline, module, task: str, strat, expect: str, budget: int) -> list[tuple[tuple, object]]:
    from hypothesis import HealthCheck, given, settings

    from .eval import compare
    from .runner import call_checked

    rules, whole, seen = tolerances(p)[task], task not in {s.name for s in p.steps}, []

    @settings(max_examples=budget, deadline=None, database=None, derandomize=True, suppress_health_check=list(HealthCheck), print_blob=False, report_multiple_bugs=False)
    @given(strat)
    def prop(args):
        work = deepcopy(args)
        out = call_checked(getattr(module, task), work)
        if out.mutated:
            raise PipelineError(f"reference {task!r} modified its input arguments")
        if out.kind != expect:
            got = "a result" if out.kind == "ok" else f"{out.kind}: {out.value}"
            raise PipelineError(f"contract mismatch in {task}: expected {'a result' if expect == 'ok' else 'ValueError'}, the reference gave {got}; args = {str(args)[:600]}")
        if expect == "ok":
            ok, why, _ = compare(out.value, out.value, {**rules, "atol": 0.0, "rtol": 0.0})
            if not ok:
                raise PipelineError(f"reference {task!r} returned an output outside the contract ({why}); args = {str(args)[:600]}")
            if whole:
                _check_reference(p, module, args)
        seen.append((args, out.value if expect == "ok" else None))

    prop()
    return seen


def freeze(path: Path, force: bool = False, examples: int = 300) -> dict:
    """Check the reference against the contract on generated tables, then write typed fixed cases and hashes."""
    import hypothesis

    from .eval import load_reference
    from .integrity import sha256

    p = load(path)
    if p.cases_path.exists() and not force:
        raise ValueError(f"{p.cases_path.name} already exists: frozen cases are immutable. Re-freeze with --force only for a "
                         "deliberate new revision (bump [pipeline].version and record why)")
    module = load_reference(p.path.parent, str(p.path))
    for t in p.tasks:
        if not callable(getattr(module, t, None)):
            raise PipelineError(f"reference {p.reference.name} has no function {t!r}")
    cases, summary = [], {}
    for name in p.tasks:
        groups = [("ok", strategy(p, module, name), examples, p.fixtures)]
        groups += [("ValueError", s, max(20, examples // 4), 2) for s in invalid_strategies(p, module, name).values()]
        chosen = []
        for expect, strat, budget, count in groups:
            unique = {json.dumps(encode(list(args)), sort_keys=True): (args, value) for args, value in _collect(p, module, name, strat, expect, budget)}
            chosen += [(expect, args, value) for args, value in _pick(list(unique.values()), count)]
        for i, (expect, args, value) in enumerate(chosen):
            case = {"id": f"{name}-{i + 1:02d}", "task": name, "split": "dev" if i < 3 else "challenge", "args": [encode(a) for a in args]}
            case.update({"expected": encode(value)} if expect == "ok" else {"expected_error": "ValueError"})
            cases.append(case)
        summary[name] = {"valid": sum(e == "ok" for e, _, _ in chosen), "invalid": sum(e != "ok" for e, _, _ in chosen)}
    payload = {"schema_version": 2, "suite": p.name, "version": p.version, "generated_by": "rustbridge contract freeze",
               "generator": {"hypothesis": hypothesis.__version__, "examples": examples}, "cases": cases}
    p.cases_path.write_text(json.dumps(payload, indent=None, separators=(",", ":"), allow_nan=False).replace('{"id":', '\n{"id":') + "\n", encoding="utf-8", newline="\n")
    p.manifest_path.write_text(json.dumps({key: sha256(f) for key, f in p.frozen_files()}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"suite": p.name, "version": p.version, "cases_file": str(p.cases_path), "manifest": str(p.manifest_path), "cases": len(cases), "per_function": summary}


def explain(p: Pipeline, results: list[dict]) -> None:
    """Add a note to whole-pipeline failures when every step passed alone: the usual cause is not a wrong step."""
    passed = {r["task"]: r["passed"] for r in results}
    if not all(passed.get(s.name) for s in p.steps):
        return
    for r in results:
        if r["task"] == CHAIN and not r["passed"] and r.get("counterexample", {}).get("phase") == "valid":
            r["note"] = ("Every step passed alone, so a difference within a step's tolerance changed the result: typically rounding that moves a value "
                         "across a model threshold. Real rows can hit this when they repeat training values. Use the same formula as the reference in the "
                         "steps before the model, or loosen [result] if the change is acceptable.")
