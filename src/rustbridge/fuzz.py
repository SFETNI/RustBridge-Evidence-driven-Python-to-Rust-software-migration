"""Property-based differential testing: reference vs candidate on generated inputs."""
import math
import time
from pathlib import Path

import hypothesis
import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis.errors import Flaky

from . import pipeline
from .eval import compare, load_corpus, load_reference
from .integrity import DEFAULT_SUITE, check
from .runner import DEFAULT_TIMEOUT, Outcome, call_checked, open_target
from .runner import snapshot as _snapshot, unchanged as _unchanged  # noqa: F401 - kept for callers of the 0.1 names
from .strategies import for_suite, invalid_for_suite


def _to_protocol(args: tuple, protocol: str) -> tuple:
    if protocol == "list":
        return tuple(a.tolist() if isinstance(a, np.ndarray) else a for a in args)
    if protocol != "ndarray":
        raise ValueError(f"unknown protocol {protocol!r}")
    return args


class GeneratorDefect(RuntimeError):
    """The input generator produced an example on the wrong side of the contract (a harness bug)."""


def _outcome(fn, args: tuple):
    out = call_checked(fn, args)
    return out.kind, out.value


def check_example(ref_fn, cand, args: tuple, contract: dict, protocol: str, expect_invalid: bool | None = None) -> tuple[bool, str, float | None]:
    """Compare one example. `cand` is a callable or a function of the arguments returning an `Outcome`."""
    ref_args = tuple(np.array(a, copy=True) if isinstance(a, np.ndarray) else a for a in args)
    ref = call_checked(ref_fn, ref_args)
    if ref.kind == "error":
        raise GeneratorDefect(f"reference raised a non-ValueError exception: {ref.value}")
    if ref.mutated:
        raise GeneratorDefect("the reference modified its input arguments")
    if expect_invalid is True and ref.kind != "ValueError":
        raise GeneratorDefect("an 'invalid' example was accepted by the reference")
    if expect_invalid is False and ref.kind != "ok":
        raise GeneratorDefect(f"a 'valid' example was rejected by the reference: {ref.value}")
    outputs = int(contract.get("outputs", 1))
    if ref.kind == "ok" and outputs > 1 and not (isinstance(ref.value, (tuple, list)) and len(ref.value) == outputs):
        raise GeneratorDefect(f"the contract declares {outputs} outputs, the reference returned {type(ref.value).__name__}")
    cand_args = _to_protocol(args, protocol)
    out = cand(cand_args) if getattr(cand, "returns_outcome", False) else call_checked(cand, cand_args)
    if out.fatal:
        return False, f"candidate {out.kind}: {out.value}", None
    if out.mutated:
        return False, "input mutation (values, shape, strides, dtype or writeability changed)", None
    if ref.kind == "ValueError":
        if out.kind == "ValueError":
            return True, "both raised ValueError", None
        got = out.value if out.kind == "error" else "a result"
        return False, f"reference raised ValueError, candidate gave {got}", None
    if out.kind != "ok":
        return False, f"candidate raised {out.kind}: {out.value}", None
    return compare(out.value, ref.value, contract)


def _json_safe(value):
    """`value` with non-finite floats as "NaN", "Infinity" or "-Infinity": reports are strict JSON."""
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    return value if isinstance(value, (int, float, str, bool, type(None))) else repr(value)


def _describe(args: tuple) -> list:
    out = []
    for a in args:
        if isinstance(a, np.ndarray):
            layout = "C" if a.flags.c_contiguous else "F" if a.flags.f_contiguous else "strided"
            out.append({"dtype": str(a.dtype), "shape": list(a.shape), "layout": layout, "values": _json_safe(a.tolist())})
        else:
            out.append(_json_safe(a.item() if isinstance(a, np.generic) else a))
    return out


SHRINK_SECONDS = 30.0  # the verdict is known at the first failure; this only bounds the search for a smaller input


def _run_phase(ref_fn, cand, inputs, contract: dict, protocol: str, budget: int, stats: dict, failure: dict, invalid: bool,
               seed: int | None = None) -> bool:
    aborted, first_failure = {"fatal": False}, {}

    @settings(max_examples=budget, deadline=None, database=None, derandomize=seed is None, suppress_health_check=list(HealthCheck), print_blob=False,
              report_multiple_bugs=False)
    @given(inputs)
    def prop(args):
        reason = _check(args)
        if reason is not None:
            raise AssertionError(reason)  # one raise site: Hypothesis treats every failure of a phase as the same bug

    def _check(args) -> str | None:
        if aborted["fatal"]:
            # After a crash or timeout the candidate is not called again: shrinking would restart (or wait out)
            # a worker per step. The first crashing input is reported as is, marked as not shrunk.
            return failure["reason"]
        if failure and time.monotonic() > first_failure["at"] + SHRINK_SECONDS:
            failure["shrink_stopped"] = True  # the smallest failing input confirmed so far is reported
            return failure["reason"]
        stats["examples"] += 1
        before = _describe(args)  # the input as supplied, before the candidate can touch it
        try:
            ok, reason, error = check_example(ref_fn, cand, args, contract, protocol, invalid)
        except GeneratorDefect as exc:
            # The reference disagrees with the declared contract: not the candidate's fault, reported separately.
            first_failure.setdefault("at", time.monotonic())
            failure.clear()
            failure.update({"reason": f"contract mismatch: {exc}", "max_abs_error": None, "args": before, "contract_mismatch": True})
            return str(exc)
        if reason.startswith("both raised"):
            stats["invalid"] += 1
        if error is not None:
            stats["max_abs_error"] = max(stats["max_abs_error"], error)
        if ok:
            return None
        first_failure.setdefault("at", time.monotonic())
        failure.clear()
        failure.update({"reason": reason, "max_abs_error": error, "args": before})
        if reason.startswith(("candidate crash", "candidate timeout")):
            aborted["fatal"] = True
            failure["shrunk"] = False
        return reason

    if seed is not None:
        prop = hypothesis.seed(seed)(prop)
    try:
        prop()
        return True
    except AssertionError:
        return False
    except Flaky:  # Hypothesis could not repeat a failure
        if not failure:
            raise
        if not failure.get("shrink_stopped"):  # after the time limit every input is answered with the known failure, which looks the same
            failure["reason"] += "; it did not happen again with the same input, so the candidate seems to give different answers for the same input"
        return False


def fuzz(root: Path, candidate: str, suite: str = DEFAULT_SUITE, task: str | None = None, examples: int = 200, protocol: str = "list", invalid: bool = True,
         isolation: str = "inprocess", timeout: float = DEFAULT_TIMEOUT, seed: int | None = None) -> dict:
    """Run `examples` generated inputs per task. Reproducible: derandomized by default, or drawn from `seed`.

    On a failure Hypothesis shrinks to a minimal counterexample, which is reported. With
    isolation="process" the candidate runs in a worker process: a crash or a call exceeding `timeout`
    seconds is a failure (reported unshrunk) instead of taking the harness down.
    """
    if not 1 <= examples <= 100000:
        raise ValueError("examples must be between 1 and 100000")
    contracts, _, hashes = load_corpus(root, suite)
    ref = load_reference(root, suite)
    tasks = [task] if task else list(contracts)
    results = []
    with open_target(candidate, root, suite, isolation, timeout) as target:
        for name in tasks:
            if name not in contracts:
                raise ValueError(f"unknown task {name!r} for suite {suite}")
            if not target.has(name):
                results.append({"task": name, "passed": False, "examples": 0, "reason": "missing function"})
                continue

            def cand(args, _name=name) -> Outcome:
                return target.call(_name, args)

            cand.returns_outcome = True
            stats = {"examples": 0, "invalid": 0, "max_abs_error": 0.0}
            failure: dict = {}
            bad_inputs = invalid_for_suite(root, suite, name) if invalid else []
            # The invalid budget is split evenly over the violation kinds (at least 5 examples each), so that a rare
            # kind (e.g. a bool where an int is required) is never left to chance.
            per_kind = max(5, max(20, examples // 4) // max(1, len(bad_inputs)))
            phases = [("valid", [(examples, for_suite(root, suite, name))])] + ([("invalid", [(per_kind, s) for s in bad_inputs])] if bad_inputs else [])
            passed = True
            for phase, parts in phases:
                if not all(_run_phase(getattr(ref, name), cand, inputs, contracts[name], protocol, budget, stats, failure, phase == "invalid", seed) for budget, inputs in parts):
                    failure["phase"] = phase
                    passed = False
                    break
            result = {"task": name, "passed": passed, "phases": [p for p, _ in phases], **stats}
            if not passed:
                result["counterexample"] = failure
                if "args" in contracts[name] and "args" in failure:
                    failure["arg_names"] = list(contracts[name]["args"])
                if failure.get("contract_mismatch"):
                    result["contract_mismatch"] = True
            results.append(result)
    check(root, suite)
    if pipeline.is_pipeline(suite):
        pipeline.explain(pipeline.load_for(root, suite), results)
    layouts = ("arrays in float64/float32/int64 and C, Fortran and strided layouts" if protocol == "ndarray"
               else "arrays converted to Python lists before the call (dtype and memory layout are not exercised with the list protocol)")
    return {
        "suite": suite,
        "candidate": candidate,
        "protocol": protocol,
        "isolation": isolation,
        "examples_per_task": examples,
        "seed": seed,
        "invalid_inputs": invalid,
        "method": f"Hypothesis property-based differential testing against the frozen reference; {'derandomized' if seed is None else f'seed {seed}'}; a valid-input phase, then an out-of-contract phase "
                  f"(examples/4, min 20; for contract suites split evenly over the violation kinds, min 5 each) where the candidate must raise ValueError like the reference; {layouts}"
                  + ("; candidate in a worker process with a per-call timeout" if isolation == "process" else "; candidate in the harness process"),
        "all_passed": all(r["passed"] for r in results),
        "corpus_hashes": hashes,
        "results": results,
    }
