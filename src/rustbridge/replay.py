"""Failures found by `check-model`, saved as a file and tried again after a repair.

The file holds the exact input rows and what scikit-learn answered, so a replay needs neither scikit-learn nor the
model. When the model is given, it must still give the saved answers: otherwise the saved cases are out of date.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

from . import __version__
from .model_check import TIE, _example_name, _example_text, _Pair, _pandas, _plain, _Table, load_model, load_replacement

FORMAT = "rustbridge-failures/1"


# ------------------------------------------------------------------------------------- values in JSON


def _cell(v):
    """A value as JSON. Values JSON does not have are written as {type: text}."""
    v = v.item() if isinstance(v, np.generic) else v
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else {"float": repr(v)}
    if type(v).__name__ in ("NAType", "NaTType"):
        return {"missing": type(v).__name__}
    if type(v).__name__ in ("Timestamp", "datetime"):
        return {"datetime": v.isoformat()}
    raise ValueError(f"values of type {type(v).__name__} cannot be saved")


def _value(c):
    if not isinstance(c, dict):
        return c
    (kind, text), = c.items()
    if kind == "float":
        return float(text)
    if kind == "datetime":
        return _pandas().Timestamp(text)
    if kind == "missing":
        return {"NAType": _pandas().NA, "NaTType": _pandas().NaT}[text]
    raise ValueError(f"unknown value {c}")


def _describe(X, names: list[str]) -> dict:
    """What is needed to build the same kind of input again."""
    if len(set(names)) != len(names):
        raise ValueError("failures can only be saved when the columns have different names")
    if not hasattr(X, "iloc"):
        return {"input": {"kind": "array", "dtype": X.dtype.name}, "columns": [{"name": n} for n in names]}
    columns = []
    for n, t in zip(names, X.dtypes):
        columns.append({"name": n, "dtype": str(t)})
        if str(t) == "category":
            columns[-1] |= {"categories": [_cell(c) for c in t.categories], "categories_dtype": str(t.categories.dtype), "ordered": bool(t.ordered)}
    return {"input": {"kind": "dataframe"}, "columns": columns}


def _row(X, spec: dict) -> dict:
    out = {}
    for c, v in zip(spec["columns"], _Table(X).matrix[0]):
        try:
            out[c["name"]] = _cell(v)
        except ValueError as exc:
            raise ValueError(f"column {c['name']}: {exc}") from None
    return out


def _input(spec: dict, row: dict):
    if set(row) != {c["name"] for c in spec["columns"]}:
        raise ValueError("a row does not have the listed columns")
    values = [_value(row[c["name"]]) for c in spec["columns"]]
    if spec["input"]["kind"] == "array":
        out = np.empty((1, len(values)), dtype=np.dtype(spec["input"]["dtype"]))
        for j, v in enumerate(values):
            out[0, j] = v
        return out
    pandas, data = _pandas(), {}
    for c, v in zip(spec["columns"], values):
        dtype = c["dtype"]
        if dtype == "category":
            dtype = pandas.CategoricalDtype(pandas.Series([_value(x) for x in c["categories"]], dtype=object).astype(c["categories_dtype"]), c["ordered"])
        column = pandas.Series([v], dtype=object)
        typed = column.astype(dtype)
        data[c["name"]] = column if dtype == "str" and str(typed.dtype) != "str" else typed  # before pandas 3, text columns are object columns
    return pandas.DataFrame(data)


# ------------------------------------------------------------------------------------- saving


class _Saved:
    """The saved scikit-learn answer for one row, in place of the model."""

    def __init__(self, classes, expected: dict):
        self.classes_ = classes
        self.label, self.prob = _value(expected["label"]), np.array([expected["probabilities"]], dtype=np.float64)
        if self.prob.shape != (1, len(classes)):
            raise ValueError("a saved answer does not have one probability per class")

    def predict(self, X):
        return [self.label]

    def predict_proba(self, X):
        return self.prob


def _compare(content: dict, case: dict, replacement, tolerance: float, decision: dict | None = None) -> tuple[bool, dict | None]:
    """(does the replacement still differ from the saved answer, what both say)"""
    table = _Table(_input(content, case["row"]))
    if decision:
        decision = {"class": _value(decision["class"]), "limit": decision["limit"]}
    bad, said = _Pair(_Saved(np.array([_value(c) for c in content["classes"]]), case["expected"]), replacement, tolerance, table, decision).compare(table.matrix)
    return bool(bad[0]), said[0] if said else None


def _file(path) -> dict:
    """Name and hash only: a full path can contain personal names."""
    path = Path(str(path))
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None}


def _versions() -> dict:
    out = {"rustbridge": __version__, "python": ".".join(map(str, sys.version_info[:3]))}
    for name in ("numpy", "scikit-learn", "pandas", "onnxruntime", "skl2onnx"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def check_target(path: Path) -> None:
    if Path(path).exists():
        raise ValueError(f"{path} already exists: saved failures are not overwritten, choose another name")
    if not Path(path).parent.is_dir():
        raise ValueError(f"folder not found: {Path(path).parent}")


def save(path: Path, found: list, model, replacement, names: list[str], tolerance: float, model_file, replacement_file, decision: dict | None = None) -> dict:
    """Write the failures that happen again when their row is read back from JSON and sent alone.

    `found` holds (example, one-row input) pairs from `check_model`. No file is written when none of them does.
    """
    check_target(path)
    if not found:
        return {"file": None, "saved": 0, "not_reproduced": 0}
    last = model[-1] if hasattr(model, "steps") else model
    content = {"format": FORMAT, "model": {"type": type(last).__name__, **_file(model_file)}, "replacement": _file(replacement_file), "versions": _versions(),
               "tolerance": tolerance, "decision": decision and {"class": _cell(decision["class"]), "limit": decision["limit"]},
               "classes": [_cell(c) for c in model.classes_], **_describe(found[0][1], names), "cases": []}
    for example, X in found:
        case = {"name": _example_name(example), "row": json.loads(json.dumps(_row(X, content), allow_nan=False))}
        again = _input(content, case["row"])
        case["expected"] = {"label": _cell(np.asarray(model.predict(again), dtype=object)[0]), "probabilities": np.asarray(model.predict_proba(again), dtype=np.float64)[0].tolist()}
        bad, said = _compare(content, case, replacement, tolerance, content["decision"])
        if bad:
            content["cases"].append(case | {"replacement": _cell(said["replacement"]), "largest_probability_change": said["largest_probability_change"]}
                                    | ({"decision": said["decision"] | {"class": _cell(said["decision"]["class"])}} if "decision" in said else {}))
    if content["cases"]:
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return {"file": str(path) if content["cases"] else None, "saved": len(content["cases"]), "not_reproduced": len(found) - len(content["cases"])}


def saved_text(saved: dict) -> str:
    lines = []
    if saved["file"]:
        n = saved["saved"]
        lines += [f"Saved {n} failure{'s' * (n != 1)} to {saved['file']}. It contains rows from your data: check it before you share it.",
                  f"After a repair: rustbridge replay {saved['file']} --replacement <the new version>"]
    if n := saved["not_reproduced"]:
        lines.append(f"{n} failure{'s' * (n != 1)} did not happen again when {'its row was' if n == 1 else 'their rows were'} sent alone, so {'it was' if n == 1 else 'they were'} not saved.")
    return "\n" + "\n".join(lines or ["There were no failures to save."]) + "\n"


# ------------------------------------------------------------------------------------- replaying


def load(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"failures file not found: {path}")
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        if content["format"] != FORMAT:
            raise ValueError(f"format {content['format']!r}, expected {FORMAT!r}")
        if not content["cases"]:
            raise ValueError("it contains no cases")
        if not content["tolerance"] >= 0:
            raise ValueError("the tolerance must be >= 0")
        classes = [_value(c) for c in content["classes"]]
        if (d := content.get("decision")) and not (_value(d["class"]) in classes and 0 < d["limit"] <= 1):
            raise ValueError("the decision limit does not fit the classes")
        for case in content["cases"]:
            str(case["name"])
            _input(content, case["row"])
            _Saved(classes, case["expected"])
    except ImportError:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever is wrong with the file, it must not look like a pass
        raise ValueError(f"{path} is not a usable failures file: {type(exc).__name__}: {str(exc)[:300]}") from None
    return content


def replay(path: Path, replacement, model=None) -> dict:
    """Send every saved row to `replacement`: a file or module, or a function X -> (labels or None, probabilities or None).

    `model`, a fitted model or its joblib file, is optional. It must still give the saved answers.
    """
    content = load(path)
    if model is not None:
        fitted = load_model(Path(model)) if isinstance(model, (str, Path)) else model
        if list(getattr(fitted, "classes_", [])) != [_value(c) for c in content["classes"]]:
            raise ValueError("the model does not have the saved classes: run check-model again")
        for case in content["cases"]:
            if _compare(content, case, lambda X: (fitted.predict(X), fitted.predict_proba(X)), TIE)[0]:
                raise ValueError(f"the model no longer gives the saved answers ({case['name']}): run check-model again and save new failures")
    function, now = replacement, None
    if not callable(replacement):
        function, now = load_replacement(str(replacement), np.array([_value(c) for c in content["classes"]])), _file(replacement)
    cases = []
    for case in content["cases"]:
        bad, said = _compare(content, case, function, content["tolerance"], content.get("decision"))
        said = said or {"expected": _plain(_value(case["expected"]["label"])), "replacement": None, "largest_probability_change": None}
        cases.append({"name": case["name"], "changed": bad, **said})
    return {"all_passed": not any(c["changed"] for c in cases), "failures_file": str(path), "replacement": now,
            "same_file_as_saved": bool(now and now["sha256"] and now["sha256"] == content["replacement"]["sha256"]), "reference": "saved answers" if model is None else "model and saved answers",
            "cases": cases}


def to_text(result: dict) -> str:
    cases, still = result["cases"], [c for c in result["cases"] if c["changed"]]
    if not still:
        what = "the saved failure now gives" if len(cases) == 1 else f"all {len(cases)} saved failures now give"
        return f"FIXED: {what} the scikit-learn answer\n\nA repair can change other rows: run check-model again as well.\n"
    lines = [f"STILL CHANGED: {len(still)} of {len(cases)} saved failures"]
    if result["same_file_as_saved"]:
        lines.append("Note: this replacement is the same file as when the failures were saved.")
    for c in sorted(still, key=lambda c: c["expected"] == c["replacement"])[:3]:  # changed labels first
        lines += ["", f"Example: {c['name']}", _example_text(c)]
    return "\n".join(lines) + "\n"


def assert_fixed(path: Path, replacement, model=None) -> None:
    """For a test suite: fails when a saved failure is back. Takes the same arguments as `replay`."""
    result = replay(path, replacement, model)
    if not result["all_passed"]:
        raise AssertionError(to_text(result))
