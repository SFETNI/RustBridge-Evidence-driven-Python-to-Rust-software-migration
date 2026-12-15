"""Worker process: `python -m rustbridge_ml.worker`, driven by rustbridge_ml.runner.Isolated over stdin/stdout.

The protocol channel is a duplicate of the original stdout; file descriptor 1 is redirected to stderr so
that prints from the implementation (Python or native) cannot corrupt it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from time import perf_counter_ns


def _serve(proto_in, proto_out) -> None:
    import pickle

    import numpy as np

    from . import pipeline, runner
    from .eval import bench_workloads, load_candidate

    module = root = suite = None
    while (message := runner.read_frame(proto_in)) is not None:
        op = message.get("op")
        if op == "exit":
            break
        if op == "init":
            for entry in reversed(message["sys_path"]):
                if entry not in sys.path:
                    sys.path.insert(0, entry)
            root, suite = Path(message["root"]), message["suite"]
            if pipeline.is_pipeline(suite):
                pipeline.load_for(root, suite)  # parsed before the clock: import time is the implementation's
            start = perf_counter_ns()
            try:
                module = load_candidate(message["spec"], root, suite)
            except BaseException as exc:  # noqa: BLE001 - reported to the harness as an import failure
                reply = {"status": "error", "error": f"cannot import {message['spec']}: {type(exc).__name__}: {exc}"}
            else:
                callables = [name for name in dir(module) if not name.startswith("_") and callable(getattr(module, name, None))]
                reply = {"status": "ok", "import_ms": (perf_counter_ns() - start) / 1e6, "callables": callables}
        elif op == "call":
            out = runner.call_checked(getattr(module, message["task"]), runner.decode_args(message["args"]))
            value = out.value
            try:
                pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:  # noqa: BLE001 - an unpicklable result is compared as a non-numeric output
                value = f"<unpicklable {type(value).__name__}: {value!r:.200}>"
            reply = {"kind": out.kind, "value": value, "mutated": out.mutated}
        elif op == "bench":
            try:
                args = bench_workloads(root, suite, message["rows"], message["cols"])[1][message["task"]]
                reply = runner.bench_call(getattr(module, message["task"]), args, message["protocol"], message["warmups"],
                                          message["repeats"], message["memory"], message["output"])
                if "output" in reply:
                    reply["output"] = runner._as_arrays(reply["output"])
                reply["status"] = "ok"
            except BaseException as exc:  # noqa: BLE001
                reply = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        else:
            reply = {"status": "error", "error": f"unknown op {op!r}"}
        runner.write_frame(proto_out, reply)


def _no_core_dump() -> None:
    """A crashed process ends only once its core dump is written, which can outlast the call's timeout.

    Linux skips the dump for a limit of 1 byte, also when it is piped to a crash reporter; a limit of 0 is ignored there.
    """
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0 if hard == 0 else 1, hard))


def main() -> None:
    if sys.platform == "win32":
        import ctypes

        # No Windows Error Reporting dialog on a crash: the process must die so the harness sees the crash.
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)  # FAILCRITICALERRORS | NOGPFAULTERRORBOX | NOOPENFILEERRORBOX
    else:
        _no_core_dump()
    proto_in = sys.stdin.buffer
    proto_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    _serve(proto_in, proto_out)


if __name__ == "__main__":
    main()
