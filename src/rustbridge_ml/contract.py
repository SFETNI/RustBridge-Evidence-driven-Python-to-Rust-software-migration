"""Bring-your-own-function suites: a TOML contract that describes a user's Python functions.

A contract names a reference module and, for each function, its arguments (kind, symbolic sizes, value
bounds), tolerances, the number of outputs and whether the reference validates its inputs. From it
RustBridge derives Hypothesis strategies (valid and out-of-contract inputs), frozen fixed cases and
benchmark workloads, so `verify`, `fuzz`, `bench` and `decide` run unchanged with
`--suite path/to/name.contract.toml`.

The contract is a claim about the reference. `freeze` and `fuzz` test that claim: an input declared valid
that the reference rejects, or an invalid input it accepts, is reported as a contract mismatch with a
minimal example, never silently skipped.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import re
import tomllib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class _Lazy:
    """Imports a module on first attribute access: worker processes load contracts but never need Hypothesis."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr: str):
        return getattr(importlib.import_module(self._name), attr)


st = _Lazy("hypothesis.strategies")
hnp = _Lazy("hypothesis.extra.numpy")

SUFFIX = ".contract.toml"
KINDS = ("vector", "matrix", "float", "int")
DTYPES = ("float", "int")
DEFAULT_BOUND = 1e6
DEFAULT_INT_BOUND = 10**6
INVALID_KINDS = ("nonfinite", "range", "ndim", "size", "mismatch", "type")
_EXPR = re.compile(r"^\s*([A-Za-z_]\w*)\s*(?:([+-])\s*(\d+))?\s*$")


def is_contract(suite: str) -> bool:
    return str(suite).endswith(".toml")


def kind(suite):
    """The module that implements a contract suite: function contracts here, pipelines in rustbridge_ml.pipeline."""
    from . import contract, pipeline

    return pipeline if pipeline.is_pipeline(suite) else contract


@dataclass(frozen=True)
class Dim:
    name: str
    min: int
    max: int
    bench_max: int | None


@dataclass(frozen=True)
class Arg:
    name: str
    kind: str
    min: float
    max: float | str
    declared_min: bool
    declared_max: bool
    size: str | None = None
    rows: str | None = None
    cols: str | None = None
    strict_type: bool = False
    exclusive_min: bool = False
    exclusive_max: bool = False
    bench: float | int | None = None
    dtype: str = "float"

    @property
    def is_array(self) -> bool:
        return self.kind in ("vector", "matrix")

    @property
    def is_integer(self) -> bool:
        """Integer values: an `int` scalar or an array with `dtype = "int"`."""
        return self.kind == "int" or (self.is_array and self.dtype == "int")

    def axes(self) -> list[str]:
        return [self.size] if self.kind == "vector" else [self.rows, self.cols] if self.kind == "matrix" else []


@dataclass(frozen=True)
class Function:
    name: str
    atol: float
    rtol: float
    validates_inputs: bool
    skip_invalid: tuple[str, ...]
    dims: dict[str, Dim]
    args: tuple[Arg, ...]
    description: str
    outputs: int = 1


@dataclass(frozen=True)
class Contract:
    path: Path
    name: str
    version: int
    reference: Path
    fixtures: int
    functions: dict[str, Function]
    depends: tuple[Path, ...] = ()

    @property
    def base(self) -> str:
        n = self.path.name
        return n[: -len(SUFFIX)] if n.endswith(SUFFIX) else self.path.stem

    @property
    def cases_path(self) -> Path:
        return self.path.parent / f"{self.base}.cases.json"

    @property
    def manifest_path(self) -> Path:
        return self.path.parent / f"{self.base}.frozen.sha256.json"

    def frozen_files(self) -> list[tuple[str, Path]]:
        key = lambda p: Path(os.path.relpath(p, self.path.parent)).as_posix()
        return [(key(p), p) for p in (self.reference, self.path, self.cases_path, *self.depends)]


# ------------------------------------------------------------------------------------- parsing


def _fail(where: str, message: str):
    raise ValueError(f"contract {where}: {message}")


def _keys(where: str, table: dict, allowed: set[str]):
    unknown = sorted(set(table) - allowed)
    if unknown:
        _fail(where, f"unknown key(s) {', '.join(unknown)}; allowed: {', '.join(sorted(allowed))}")


def _number(where: str, value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        _fail(where, f"{what} must be a finite number")
    return float(value)


def _int(where: str, value, what: str, lo: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo:
        _fail(where, f"{what} must be an integer >= {lo}")
    return value


def _bool(where: str, raw: dict, key: str) -> bool:
    value = raw.get(key, False)
    if not isinstance(value, bool):
        _fail(where, f"`{key}` must be true or false (got {value!r})")
    return value


def _int_bounds(where: str, raw: dict, dims: dict[str, Dim], default_min: int) -> tuple[int, int | str]:
    """Integer bounds: `min` an integer, `max` an integer or a dim expression such as "n-1"."""
    lo = _int(where, raw.get("min", default_min), "min", lo=-(2**62))
    hi = raw.get("max")
    if isinstance(hi, str):
        m = _EXPR.match(hi)
        if not m or m.group(1) not in dims:
            _fail(where, f"max expression {hi!r} must be a dim name, optionally +/- an integer (e.g. \"n-1\")")
        smallest = dims[m.group(1)].min + int(m.group(3) or 0) * (-1 if m.group(2) == "-" else 1)
        if smallest < lo:
            _fail(where, f"max {hi!r} is {smallest} when {m.group(1)} = {dims[m.group(1)].min} (its min), below min = {lo}; raise the dim's min")
    elif hi is None or isinstance(hi, bool) or not isinstance(hi, int) or hi < lo:
        _fail(where, "max must be an integer >= min or a dim expression like \"n\"")
    return lo, hi


def _parse_arg(where: str, raw: dict, dims: dict[str, Dim]) -> Arg:
    if not isinstance(raw, dict) or "name" not in raw or "kind" not in raw:
        _fail(where, "each arg needs at least `name` and `kind`")
    name, kind = raw["name"], raw["kind"]
    where = f"{where} arg {name!r}"
    if kind not in KINDS:
        _fail(where, f"kind must be one of {', '.join(KINDS)} (got {kind!r})")
    common = {"name", "kind", "min", "max"}
    extra = {"vector": {"size", "dtype", "strict_type"}, "matrix": {"rows", "cols", "dtype", "strict_type"},
             "float": {"exclusive_min", "exclusive_max", "bench"}, "int": {"strict_type", "bench"}}[kind]
    _keys(where, raw, common | extra)
    for key in ("size", "rows", "cols"):
        if key in extra and (key not in raw or raw[key] not in dims):
            _fail(where, f"`{key}` must name one of the function's dims ({', '.join(dims) or 'none declared'})")
    dtype = raw.get("dtype", "float")
    if dtype not in DTYPES:
        _fail(where, f"dtype must be one of {', '.join(DTYPES)} (got {dtype!r})")
    strict = _bool(where, raw, "strict_type")
    if kind in ("vector", "matrix") and strict and dtype != "int":
        _fail(where, "`strict_type` applies to integer arguments only (int, or arrays with dtype = \"int\")")
    if kind == "int":
        lo, hi = _int_bounds(where, raw, dims, 0)
        bench = raw.get("bench")
        if bench is not None:
            _int(where, bench, "bench", lo=lo)
            if isinstance(hi, int) and bench > hi:
                _fail(where, f"bench = {bench} is above max = {hi}")
        return Arg(name, kind, lo, hi, "min" in raw, True, strict_type=strict, bench=bench)
    if dtype == "int":
        lo, hi = _int_bounds(where, {"min": -DEFAULT_INT_BOUND, "max": DEFAULT_INT_BOUND, **raw}, dims, -DEFAULT_INT_BOUND)
        return Arg(name, kind, lo, hi, "min" in raw, "max" in raw, size=raw.get("size"), rows=raw.get("rows"), cols=raw.get("cols"),
                   strict_type=strict, dtype="int")
    lo = _number(where, raw.get("min", -DEFAULT_BOUND), "min")
    hi = _number(where, raw.get("max", DEFAULT_BOUND), "max")
    if not lo < hi:
        _fail(where, "min must be < max")
    ex_lo, ex_hi = _bool(where, raw, "exclusive_min"), _bool(where, raw, "exclusive_max")
    bench = _number(where, raw["bench"], "bench") if "bench" in raw else None
    if bench is not None and not ((lo < bench or (bench == lo and not ex_lo)) and (bench < hi or (bench == hi and not ex_hi))):
        _fail(where, f"bench = {bench} is outside the declared range")
    return Arg(name, kind, lo, hi, "min" in raw, "max" in raw, size=raw.get("size"), rows=raw.get("rows"), cols=raw.get("cols"),
               exclusive_min=ex_lo, exclusive_max=ex_hi, bench=bench)


def _parse_function(path: Path, name: str, raw: dict) -> Function:
    where = f"{path.name}: function {name!r}"
    if not isinstance(raw, dict):
        _fail(where, "must be a table")
    _keys(where, raw, {"atol", "rtol", "validates_inputs", "skip_invalid", "dims", "args", "description", "outputs"})
    for key in ("atol", "rtol"):
        if key not in raw or _number(where, raw[key], key) < 0:
            _fail(where, f"`{key}` is required and must be >= 0 (use 0.0 for exact match)")
    dims = {}
    for dname, d in (raw.get("dims") or {}).items():
        dwhere = f"{where} dim {dname!r}"
        if not isinstance(d, dict):
            _fail(dwhere, "must be a table like { min = 1, max = 40 }")
        _keys(dwhere, d, {"min", "max", "bench_max"})
        lo, hi = _int(dwhere, d.get("min", 1), "min"), _int(dwhere, d.get("max", 40), "max", lo=1)
        if hi < lo:
            _fail(dwhere, "max must be >= min")
        bench_max = _int(dwhere, d["bench_max"], "bench_max", lo=max(1, lo)) if "bench_max" in d else None
        dims[dname] = Dim(dname, lo, hi, bench_max)
    raw_args = raw.get("args")
    if not isinstance(raw_args, list) or not raw_args:
        _fail(where, "`args` must be a non-empty list in call order")
    args = tuple(_parse_arg(where, a, dims) for a in raw_args)
    if len({a.name for a in args}) != len(args):
        _fail(where, "argument names must be unique")
    skip = raw.get("skip_invalid", [])
    if not isinstance(skip, list) or not all(isinstance(s, str) for s in skip):
        _fail(where, "skip_invalid must be a list of strings")
    if bad := [s for s in skip if s not in INVALID_KINDS]:
        _fail(where, f"skip_invalid entries must be among {', '.join(INVALID_KINDS)} (got {', '.join(bad)})")
    outputs = _int(where, raw.get("outputs", 1), "outputs", lo=1)
    return Function(name, float(raw["atol"]), float(raw["rtol"]), _bool(where, raw, "validates_inputs"), tuple(skip), dims, args,
                    str(raw.get("description", "")), outputs)


def load(path: Path) -> Contract:
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"contract file not found: {path}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"contract {path.name}: invalid TOML: {exc}") from None
    _keys(path.name, raw, {"suite", "functions"})
    suite = raw.get("suite") or {}
    _keys(f"{path.name} [suite]", suite, {"name", "version", "reference", "fixtures_per_function", "description", "depends"})
    if "reference" not in suite or "name" not in suite:
        _fail(path.name, "[suite] needs `name` and `reference` (path to your Python file, relative to the contract)")
    reference = (path.parent / suite["reference"]).resolve()
    if not reference.is_file():
        _fail(path.name, f"reference file not found: {reference}")
    depends_raw = suite.get("depends", [])
    if not isinstance(depends_raw, list) or not all(isinstance(d, str) for d in depends_raw):
        _fail(path.name, "[suite] depends must be a list of file paths (relative to the contract)")
    depends = tuple((path.parent / d).resolve() for d in depends_raw)
    if missing := [str(d) for d in depends if not d.is_file()]:
        _fail(path.name, f"dependency file(s) not found: {', '.join(missing)}")
    functions = raw.get("functions") or {}
    if not functions:
        _fail(path.name, "declare at least one [functions.<name>] table")
    parsed = {name: _parse_function(path, name, f) for name, f in functions.items()}
    fixtures = _int(path.name, suite.get("fixtures_per_function", 12), "fixtures_per_function", lo=1)
    return Contract(path, str(suite["name"]), _int(path.name, suite.get("version", 1), "version", lo=1), reference, fixtures, parsed, depends)


def resolve(root: Path, suite: str) -> Path:
    path = Path(suite)
    if path.is_absolute():
        return path
    return root / path if (root / path).exists() else path.resolve()


def load_for(root: Path, suite: str) -> Contract:
    return load(resolve(root, suite))


def load_cases(c: Contract) -> list[dict]:
    return json.loads(c.cases_path.read_text(encoding="utf-8"))["cases"]


def tolerances(c: Contract) -> dict[str, dict]:
    return {f.name: {"id": f.name, "description": f.description, "atol": f.atol, "rtol": f.rtol, "outputs": f.outputs, "strategy": "contract"}
            for f in c.functions.values()}


def _int_max(arg: Arg, dims: dict[str, int]) -> int:
    if isinstance(arg.max, int):
        return arg.max
    m = _EXPR.match(arg.max)
    offset = int(m.group(3) or 0) * (-1 if m.group(2) == "-" else 1)
    return dims[m.group(1)] + offset


# ------------------------------------------------------------------------------------- strategies


def _layout(draw, a: np.ndarray) -> np.ndarray:
    kind = draw(st.sampled_from(["c", "f", "strided"]))
    if kind == "f":
        return np.asfortranarray(a)
    if kind == "strided":
        return np.repeat(a, 2, axis=-1)[..., ::2]
    return a


def _int_array(draw, arg: Arg, shape: tuple[int, ...], dims: dict[str, int]) -> np.ndarray:
    from hypothesis import assume

    lo, hi = int(arg.min), _int_max(arg, dims)
    assume(lo <= hi)
    special = [v for v in (lo, hi, 0, 1, -1) if lo <= v <= hi]
    a = draw(hnp.arrays(np.int64, shape, elements=st.one_of(st.integers(lo, hi), st.sampled_from(special))))
    dtypes = ["int64", "int64"]
    if -(2**31) <= lo and hi < 2**31:
        dtypes.append("int32")
    return _layout(draw, a.astype(draw(st.sampled_from(dtypes))))


def _array(draw, arg: Arg, shape: tuple[int, ...], dims: dict[str, int]) -> np.ndarray:
    if arg.dtype == "int":
        return _int_array(draw, arg, shape, dims)
    lo, hi = float(arg.min), float(arg.max)
    special = [v for v in (lo, hi, 0.0, 1.0, -1.0, (lo + hi) / 2) if lo <= v <= hi]
    a = draw(hnp.arrays(np.float64, shape, elements=st.one_of(st.floats(lo, hi, allow_nan=False, allow_infinity=False), st.sampled_from(special))))
    dtypes = ["float64", "float64"]
    if np.float32(lo) == lo and np.float32(hi) == hi:
        dtypes.append("float32")  # rounding is monotone, so float32 values stay inside [lo, hi]
    if lo <= 0 <= hi:
        dtypes.append("int64")  # truncation moves values toward 0, so they stay inside [lo, hi]
    dtype = draw(st.sampled_from(dtypes))
    if dtype == "float32":
        a = a.astype(np.float32)
    elif dtype == "int64":
        a = np.trunc(a).astype(np.int64)
    return _layout(draw, a)


def _shape(arg: Arg, dims: dict[str, int]) -> tuple[int, ...]:
    return tuple(dims[d] for d in arg.axes())


def _scalar(draw, arg: Arg, dims: dict[str, int]):
    if arg.kind == "int":
        from hypothesis import assume

        lo, hi = int(arg.min), _int_max(arg, dims)
        assume(lo <= hi)
        return draw(st.integers(lo, hi))
    lo, hi = float(arg.min), float(arg.max)
    special = [v for v in (lo, hi, 0.0, 1.0) if (lo < v or (v == lo and not arg.exclusive_min)) and (v < hi or (v == hi and not arg.exclusive_max))]
    return draw(st.one_of(st.floats(lo, hi, exclude_min=arg.exclusive_min, exclude_max=arg.exclusive_max, allow_nan=False), st.sampled_from(special or [(lo + hi) / 2])))


def _draw_valid(draw, fn: Function) -> tuple[dict[str, int], list]:
    dims = {name: draw(st.integers(d.min, d.max)) for name, d in fn.dims.items()}
    args = [_array(draw, a, _shape(a, dims), dims) if a.is_array else _scalar(draw, a, dims) for a in fn.args]
    return dims, args


def _beyond(value: float, direction: int) -> float:
    return value + direction * max(1.0, abs(value))


def _invalid_options(fn: Function) -> list[tuple[str, str]]:
    skip = set(fn.skip_invalid)
    options = []
    for a in fn.args:
        if not a.is_integer and "nonfinite" not in skip:
            options.append((a.name, "nonfinite"))
        if "range" not in skip:
            if a.declared_min:
                options.append((a.name, "below_min"))
            if a.declared_max or a.kind == "int":
                options.append((a.name, "above_max"))
        if a.is_array and "ndim" not in skip:
            options.append((a.name, "wrong_ndim"))
        if a.is_integer and a.strict_type and "type" not in skip:
            options.append((a.name, "wrong_type"))
    for d in fn.dims.values():
        users = [(a, ax) for a in fn.args if a.is_array for ax, name in enumerate(a.axes()) if name == d.name]
        if users and d.min >= 1 and "size" not in skip:
            options.append((d.name, "dim_below_min"))
        if len(users) >= 2 and "mismatch" not in skip:
            options.append((d.name, "shape_mismatch"))
    return options


def _break(draw, fn: Function, dims: dict[str, int], args: list, target: str, how: str) -> list:
    from hypothesis import assume

    args = list(args)
    pos = {a.name: i for i, a in enumerate(fn.args)}
    if how in ("dim_below_min", "shape_mismatch"):
        users = [(pos[a.name], ax) for a in fn.args if a.is_array for ax, name in enumerate(a.axes()) if name == target]
        if how == "dim_below_min":
            keep = fn.dims[target].min - 1
            for i, ax in users:
                args[i] = np.take(np.asarray(args[i]), np.arange(keep), axis=ax)
        else:
            i, ax = draw(st.sampled_from(users))
            a = np.asarray(args[i])
            assume(a.shape[ax] > 0)  # an empty axis has no element to repeat
            args[i] = np.concatenate([a, np.take(a, [a.shape[ax] - 1], axis=ax)], axis=ax)
        return args
    i = pos[target]
    arg = fn.args[i]
    if arg.kind == "int":
        if how == "wrong_type":
            args[i] = draw(st.sampled_from([True, float(args[i]), str(args[i]), None]))
        else:
            args[i] = int(arg.min) - 1 if how == "below_min" else _int_max(arg, dims) + 1
        return args
    if arg.dtype == "int":  # integer array
        if how == "wrong_ndim":
            args[i] = np.asarray(args[i]).reshape(1, *np.shape(args[i]))
            return args
        assume(np.size(args[i]) > 0)  # corrupting one element needs an element (dims may allow size 0)
        if how == "wrong_type":
            args[i] = _layout(draw, np.asarray(args[i]).astype(draw(st.sampled_from([np.float64, np.bool_]))))
            return args
        b = np.array(args[i], dtype=np.int64, order="C")
        b.reshape(-1)[draw(st.integers(0, b.size - 1))] = int(arg.min) - 1 if how == "below_min" else _int_max(arg, dims) + 1
        args[i] = _layout(draw, b)
        return args
    bad = {
        "nonfinite": draw(st.sampled_from([float("nan"), float("inf"), -float("inf")])),
        "below_min": _beyond(float(arg.min), -1) if not arg.exclusive_min else float(arg.min),
        "above_max": _beyond(float(arg.max), +1) if not arg.exclusive_max else float(arg.max),
    }
    if arg.kind == "float":
        args[i] = bad[how]
        return args
    if how == "wrong_ndim":
        args[i] = np.asarray(args[i]).reshape(1, *np.shape(args[i]))
        return args
    assume(np.size(args[i]) > 0)  # corrupting one element needs an element (dims may allow size 0)
    b = np.array(args[i], dtype=np.float64, order="C")  # C copy: reshape(-1) is a view we can write through
    b.reshape(-1)[draw(st.integers(0, b.size - 1))] = bad[how]
    args[i] = _layout(draw, b)
    return args


def _bad(fn: Function, options: list[tuple[str, str]]):
    @st.composite
    def bad(draw):
        dims, args = _draw_valid(draw, fn)
        target, how = draw(st.sampled_from(options))
        return tuple(_break(draw, fn, dims, args, target, how))

    return bad()


def invalid_strategies(fn: Function) -> dict[str, object]:
    """One strategy per way of violating the contract ("arg:how"), so each gets its own fuzzing budget."""
    options = _invalid_options(fn) if fn.validates_inputs else []
    return {f"{target}:{how}": _bad(fn, [(target, how)]) for target, how in options}


def strategy(fn: Function, invalid: bool = False):
    """Argument tuples for `fn`: inside the contract, or (invalid=True) violating exactly one declared rule."""
    if invalid:
        options = _invalid_options(fn) if fn.validates_inputs else []
        return _bad(fn, options) if options else None

    @st.composite
    def good(draw):
        return tuple(_draw_valid(draw, fn)[1])

    return good()


# ------------------------------------------------------------------------------------- workloads


def _bench_dims(fn: Function, rows: int, cols: int) -> dict[str, int]:
    role = {}
    for a in fn.args:
        if a.kind == "matrix":
            role.setdefault(a.rows, rows)
            role.setdefault(a.cols, cols)
    out = {}
    for name, d in fn.dims.items():
        n = role.get(name, rows * cols)
        if d.bench_max is not None:
            n = min(n, d.bench_max)
        out[name] = max(n, d.min)
    return out


def workloads(c: Contract, rows: int, cols: int, seed: int = 2718) -> dict[str, tuple]:
    rng = np.random.default_rng(seed)
    out = {}
    for fn in c.functions.values():
        dims = _bench_dims(fn, rows, cols)
        args = []
        for a in fn.args:
            if a.is_array and a.dtype == "int":
                lo = int(a.min) if a.declared_min else -1000
                hi = _int_max(a, dims) if a.declared_max else 1000
                if hi < lo:
                    raise ValueError(f"contract {c.path.name}: {fn.name}.{a.name}: empty integer range at the benchmark size")
                args.append(rng.integers(lo, hi, size=_shape(a, dims), endpoint=True, dtype=np.int64))
            elif a.is_array:
                lo, hi = max(float(a.min), -1e3), min(float(a.max), 1e3)
                args.append(rng.uniform(lo, hi, size=_shape(a, dims)))
            elif a.kind == "int":
                hi = _int_max(a, dims)
                value = a.bench if a.bench is not None else a.min
                if not a.min <= value <= hi:
                    raise ValueError(f"contract {c.path.name}: {fn.name}.{a.name}: bench = {value} is outside [{a.min}, {hi}] at the benchmark size")
                args.append(int(value))
            else:
                args.append(float(a.bench) if a.bench is not None else (float(a.min) + float(a.max)) / 2)
        out[fn.name] = tuple(args)
    return out


def describe(c: Contract, rows: int, cols: int) -> dict[str, str]:
    out = {}
    for fn in c.functions.values():
        dims = _bench_dims(fn, rows, cols)
        parts = [f"{a.name}={'x'.join(str(dims[d]) for d in a.axes())}" for a in fn.args if a.is_array]
        out[fn.name] = ", ".join(parts) + (" (" + ", ".join(f"{k}={v}" for k, v in dims.items()) + ")" if dims else "")
    return out


# ------------------------------------------------------------------------------------- freezing


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _outcome(fn, args) -> tuple[str, object]:
    from .runner import call_checked

    out = call_checked(fn, deepcopy(args))
    if out.mutated:
        return "mutated", "the reference modified its input arguments"
    return out.kind, out.value


def _expected(fn: Function, value) -> list:
    """The reference's output as JSON, checked against the output policy that verification applies."""
    from .eval import compare

    if fn.outputs > 1:
        if not isinstance(value, (tuple, list)) or len(value) != fn.outputs:
            raise ValueError(f"contract mismatch in {fn.name}: `outputs = {fn.outputs}` but the reference returned {type(value).__name__}")
        parts = [np.asarray(v) for v in value]
    elif isinstance(value, tuple):
        raise ValueError(f"contract {fn.name}: the reference returns a tuple of {len(value)}; declare `outputs = {len(value)}`")
    else:
        parts = [np.asarray(value)]
    for p in parts:
        ok, why, _ = compare(p, p, {"atol": 0.0, "rtol": 0.0})
        if not ok:
            raise ValueError(f"contract {fn.name}: the reference returned an output that verification cannot compare ({why}); "
                             "outputs must be finite numbers or arrays of them")
    return [p.tolist() for p in parts] if fn.outputs > 1 else parts[0].tolist()


def _collect(ref_fn, strat, expect: str, budget: int) -> list[tuple]:
    """Run the reference on `budget` generated inputs; every one must have the expected outcome.

    On a mismatch Hypothesis shrinks to a minimal example, which is reported as a contract error.
    """
    from hypothesis import HealthCheck, given, settings

    seen: list[tuple] = []
    failure: dict = {}

    @settings(max_examples=budget, deadline=None, database=None, derandomize=True, suppress_health_check=list(HealthCheck), print_blob=False)
    @given(strat)
    def prop(args):
        kind, detail = _outcome(ref_fn, args)
        if kind != expect:
            failure.update(kind=kind, detail=detail, args=[_jsonable(a) for a in args])
            raise AssertionError(detail)
        seen.append(args)

    try:
        prop()
    except AssertionError:
        wanted = "a result" if expect == "ok" else "ValueError"
        got = "a result" if failure["kind"] == "ok" else failure["detail"]
        raise ValueError(f"contract mismatch in {ref_fn.__name__}: expected {wanted}, the reference gave {got}; minimal args = {json.dumps(failure['args'])[:600]}") from None
    return seen


def _pick(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    idx = sorted({int(round(i)) for i in np.linspace(0, len(items) - 1, count)})
    return [items[i] for i in idx]


def freeze(path: Path, force: bool = False, examples: int = 300) -> dict:
    """Generate fixed cases from the reference and write the cases file and integrity manifest."""
    from .eval import _load_file
    from .integrity import sha256

    if kind(path) is not importlib.import_module(__name__):
        return kind(path).freeze(path, force, examples)
    c = load(path)
    if c.cases_path.exists() and not force:
        raise ValueError(f"{c.cases_path.name} already exists: frozen cases are immutable. Re-freeze with --force only for a "
                         "deliberate new revision (bump [suite].version and record why)")
    module = _load_file(c.reference, "rustbridge_contract_reference_" + re.sub(r"\W", "_", c.name), local_imports=True)
    cases, summary = [], {}
    for fn in c.functions.values():
        ref_fn = getattr(module, fn.name, None)
        if not callable(ref_fn):
            raise ValueError(f"reference {c.reference.name} has no function {fn.name!r}")
        groups = [("ok", _collect(ref_fn, strategy(fn), "ok", examples), c.fixtures)]
        bad = strategy(fn, invalid=True)
        if bad is not None:
            groups.append(("ValueError", _collect(ref_fn, bad, "ValueError", max(50, examples // 2)), max(4, c.fixtures // 2)))
        chosen: list[tuple[str, list]] = []
        dropped = 0
        for expect, generated, count in groups:
            unique, keys = [], set()
            for args in generated:
                encoded = json.loads(json.dumps([_jsonable(a) for a in args]))
                key = json.dumps(encoded, sort_keys=True)
                if key in keys:
                    continue
                if _outcome(ref_fn, encoded)[0] != expect:  # fixed cases are stored as JSON: the round trip must keep the outcome
                    dropped += 1
                    continue
                keys.add(key)
                unique.append(encoded)
            if not unique:
                raise ValueError(f"contract {fn.name}: none of the generated {'valid' if expect == 'ok' else 'invalid'} inputs keeps its outcome "
                                 "when passed as JSON lists (fixed cases are stored as JSON); make the reference accept lists, e.g. with np.asarray")
            chosen += [(expect, a) for a in _pick(unique, count)]
        for i, (expect, args) in enumerate(chosen):
            case = {"id": f"{fn.name}-{i + 1:02d}", "task": fn.name, "split": "dev" if i < 3 else "challenge", "args": args}
            if expect == "ok":
                case["expected"] = _expected(fn, ref_fn(*deepcopy(args)))
            else:
                case["expected_error"] = "ValueError"
            cases.append(case)
        summary[fn.name] = {"valid": sum(e == "ok" for e, _ in chosen), "invalid": sum(e != "ok" for e, _ in chosen), "dropped_by_json_round_trip": dropped}
    import hypothesis

    payload = {"schema_version": 1, "suite": c.name, "version": c.version, "generated_by": "rustbridge contract freeze",
               "generator": {"hypothesis": hypothesis.__version__, "examples": examples}, "cases": cases}
    c.cases_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    hashes = {key: sha256(p) for key, p in c.frozen_files()}
    c.manifest_path.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"suite": c.name, "version": c.version, "cases_file": str(c.cases_path), "manifest": str(c.manifest_path), "cases": len(cases), "per_function": summary}


# ------------------------------------------------------------------------------------- scaffolding


def _guess(annotation: str | None) -> dict:
    text = annotation or ""
    if any(t in text for t in ("ndarray", "NDArray", "ArrayLike", "Sequence", "list", "List")):
        return {"kind": "vector", "size": "n", "_todo": "vector or matrix? dtype = \"int\" for integer arrays; set min/max bounds"}
    if text in ("float", "np.float64", "numpy.float64"):
        return {"kind": "float", "_todo": "set min/max bounds"}
    if text in ("int", "np.int64", "numpy.int64"):
        return {"kind": "int", "min": 0, "max": "n", "_todo": "check bounds; strict_type = true if bools/floats must be rejected"}
    return {"kind": "TODO", "_todo": f"unknown annotation {text or '(none)'}: choose vector, matrix, float or int"}


def _toml_value(v) -> str:
    return json.dumps(v) if isinstance(v, str) else repr(v)


def init(source: Path, output: Path | None = None, force: bool = False) -> Path:
    """Draft a contract from the public functions of `source` (static AST read: the file is not executed)."""
    source = Path(source).resolve()
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    if not funcs:
        raise ValueError(f"no public top-level functions found in {source.name}")
    output = Path(output) if output else source.with_name(source.stem + SUFFIX)
    if output.exists() and not force:
        raise ValueError(f"{output} already exists (use --force to overwrite)")
    lines = [
        "# RustBridge function contract (draft generated by `rustbridge contract init`).",
        "# Review every TODO: the contract is your claim about what inputs each function accepts.",
        f"# Then freeze fixed cases with:  rustbridge contract freeze {output.name}",
        "",
        "[suite]",
        f"name = {json.dumps(source.stem)}",
        "version = 1",
        f"reference = {json.dumps(Path(os.path.relpath(source, output.resolve().parent)).as_posix())}",
        "fixtures_per_function = 12",
        "# depends = [\"helpers.py\"]   # other local files the reference imports: hashed with it",
    ]
    for f in funcs:
        returns = ast.unparse(f.returns) if f.returns else ""
        lines += ["", f"[functions.{f.name}]", "atol = 1e-9            # TODO: absolute tolerance (0.0 = exact)", "rtol = 1e-9",
                  "validates_inputs = false   # TODO: true if the function raises ValueError outside the contract"]
        if returns.startswith(("tuple", "Tuple")):
            lines.append("outputs = 2               # TODO: number of arrays in the returned tuple")
        lines += ["dims = { n = { min = 1, max = 40 } }   # symbolic sizes shared by array arguments", "args = ["]
        for a in f.args.args:
            spec = {"name": a.arg, **_guess(ast.unparse(a.annotation) if a.annotation else None)}
            todo = spec.pop("_todo")
            body = ", ".join(f"{k} = {_toml_value(v)}" for k, v in spec.items())
            lines.append(f"  {{ {body} }},   # TODO: {todo}")
        lines.append("]")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return output
