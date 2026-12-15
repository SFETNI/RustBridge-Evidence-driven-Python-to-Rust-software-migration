"""Calling implementations under test: in-process, or in a separate worker process with per-call timeouts.

`InProcess` imports the implementation into the harness. `Isolated` runs it in a child process
(`python -m rustbridge_ml.worker`): a crash (segfault, abort, `std::process::exit`) or a hang becomes an
`Outcome` of kind "crash" or "timeout" instead of killing or freezing the harness. Isolation is about
robustness, not security: the child has the same rights as the harness, so only run trusted code.

Arrays cross the process boundary with their exact memory layout (strides, byte order, Fortran/strided
views, writeability), so a candidate sees in the child the same array the fuzzer generated.
"""
from __future__ import annotations

import ctypes
import math
import os
import pickle
import queue
import struct
import subprocess
import sys
import tempfile
import threading
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ISOLATION_MODES = ("process", "inprocess")
DEFAULT_TIMEOUT = 60.0
STARTUP_TIMEOUT = 120.0  # starting the interpreter and importing NumPy and the implementation, on top of `timeout`
MIN_SAMPLE_MS = 2.0
MAX_INNER = 10000
_HEADER = struct.Struct("<Q")


@dataclass
class Outcome:
    """Result of one call: kind is ok, ValueError, error (any other exception), crash or timeout."""

    kind: str
    value: object = None
    mutated: bool = False

    @property
    def fatal(self) -> bool:
        return self.kind in ("crash", "timeout")


class WorkerFailure(RuntimeError):
    """The worker process died or exceeded its time budget."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


# ------------------------------------------------------------------------------- input mutation


def snapshot(args) -> list:
    """Everything a caller can observe about its arguments: values, shape, strides, dtype, writeability."""
    snap = []
    for a in args:
        if isinstance(a, np.ndarray):
            snap.append(("ndarray", np.array(a, copy=True), a.shape, a.strides, a.dtype, a.flags.writeable))
        else:
            snap.append(("object", repr(a)))
    return snap


def unchanged(args, snap: list) -> bool:
    for a, s in zip(args, snap):
        if s[0] == "ndarray":
            _, values, shape, strides, dtype, writeable = s
            if not isinstance(a, np.ndarray) or (a.shape, a.strides, a.dtype, a.flags.writeable) != (shape, strides, dtype, writeable):
                return False
            if not np.array_equal(a, values, equal_nan=True):
                return False
        elif repr(a) != s[1]:
            return False
    return True


def call_checked(fn, args) -> Outcome:
    """Call `fn(*args)`; classify the outcome and check that the arguments were left untouched."""
    snap = snapshot(args)
    try:
        out = Outcome("ok", fn(*args))
    except KeyboardInterrupt:
        raise
    except ValueError as exc:
        out = Outcome("ValueError", str(exc))
    except BaseException as exc:  # noqa: BLE001 - e.g. PyO3's PanicException derives from BaseException
        out = Outcome("error", f"{type(exc).__name__}: {exc}")
    out.mutated = not unchanged(args, snap)
    return out


# ------------------------------------------------------------------------------- array transport


@dataclass
class _Array:
    """An ndarray with its exact layout: the raw bytes it spans plus dtype, shape, strides and flags."""

    dtype: str
    shape: tuple
    strides: tuple
    offset: int
    raw: bytes
    writeable: bool

    @classmethod
    def encode(cls, a: np.ndarray):
        if a.size == 0 or a.dtype.hasobject:
            return a
        lo = sum((n - 1) * s for n, s in zip(a.shape, a.strides) if s < 0)
        hi = sum((n - 1) * s for n, s in zip(a.shape, a.strides) if s > 0) + a.itemsize
        # Every byte between the first and last element lies inside the array's allocation.
        raw = ctypes.string_at(a.__array_interface__["data"][0] + lo, hi - lo)
        return cls(a.dtype.str, a.shape, a.strides, -lo, raw, bool(a.flags.writeable))

    def decode(self) -> np.ndarray:
        a = np.ndarray(self.shape, dtype=np.dtype(self.dtype), buffer=bytearray(self.raw), offset=self.offset, strides=self.strides)
        if not self.writeable:
            a.flags.writeable = False
        return a


def encode_args(args) -> tuple:
    return tuple(_Array.encode(a) if isinstance(a, np.ndarray) else a for a in args)


def decode_args(args) -> tuple:
    return tuple(a.decode() if isinstance(a, _Array) else a for a in args)


def write_frame(stream, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_HEADER.pack(len(data)) + data)
    stream.flush()


def read_frame(stream):
    head = stream.read(_HEADER.size)
    if len(head) < _HEADER.size:
        return None
    (size,) = _HEADER.unpack(head)
    data = stream.read(size)
    if len(data) < size:
        return None
    return pickle.loads(data)


# ------------------------------------------------------------------------------- memory


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t)
        for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                     "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
    ]


def rss() -> tuple[int | None, int | None]:
    """(current, peak) resident set size of this process in bytes; None where the platform does not say."""
    if sys.platform == "win32":
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_uint32]
        if kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize, pmc.PeakWorkingSetSize
        return None, None
    try:
        fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
        return int(fields["VmRSS"].split()[0]) * 1024, int(fields["VmHWM"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return None, peak if sys.platform == "darwin" else peak * 1024


def _reset_peak() -> bool:
    try:
        Path("/proc/self/clear_refs").write_text("5")  # Linux: reset VmHWM to the current RSS
        return True
    except OSError:
        return False


def peak_increase(call) -> tuple[object, dict]:
    """Run `call()` and measure how far it raises the process's peak RSS above the RSS before the call.

    Where the peak cannot be reset (Windows), a ballast of touched memory first lifts the current RSS to the
    old peak, so any new peak is caused by the call. Without a current-RSS reading (macOS) the value is a
    lower bound.
    """
    exact = _reset_peak()
    ballast = None
    cur, peak = rss()
    if not exact and cur is not None and peak is not None and peak > cur:
        ballast = np.ones(peak - cur, dtype=np.uint8)
        cur, peak = rss()
    result = call()
    _, after = rss()
    del ballast
    base = cur if cur is not None else peak
    info = {"peak_increase_mb": None if after is None or base is None else max(0, after - base) / 2**20,
            "method": "peak reset" if exact else "ballast" if cur is not None else "peak delta (lower bound)"}
    return result, info


# ------------------------------------------------------------------------------- benchmarking


def _as_arrays(out):
    """An implementation's result as arrays; lists of text (strings or None) stay lists."""
    if isinstance(out, tuple):
        return tuple(_as_arrays(o) for o in out)
    if isinstance(out, list) and any(o is None or isinstance(o, str) for o in out):
        return out
    return np.asarray(out)


def adapt(fn, protocol: str):
    """Wrap an implementation so it receives the workload in its declared protocol.

    With the list protocol the conversions both ways (arrays to lists, the result back to arrays) are part
    of the call, as they would be for a caller holding NumPy arrays.
    """
    if protocol == "ndarray":
        return fn
    if protocol != "list":
        raise ValueError(f"unknown protocol {protocol!r}")
    return lambda *args: _as_arrays(fn(*(x.tolist() if isinstance(x, np.ndarray) else x for x in args)))


def _ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1e6


def bench_call(fn, args, protocol: str, warmups: int, repeats: int, memory: bool = False, output: bool = False) -> dict:
    """First call (timed, optionally with peak memory), then `warmups` warmup calls and `repeats` timed samples."""
    call = adapt(fn, protocol)
    reply: dict = {}

    def first():
        start = perf_counter_ns()
        value = call(*args)
        return value, _ms(start)

    if memory:
        (value, reply["first_call_ms"]), reply["cold_memory"] = peak_increase(first)
        (_, reply["second_call_ms"]), reply["warm_memory"] = peak_increase(first)
    else:
        value, reply["first_call_ms"] = first()
    warm = [first()[1] for _ in range(warmups)]
    # Like timeit: very short calls are timed in batches of `inner` calls so one sample spans at least
    # MIN_SAMPLE_MS, far above the timer resolution and scheduling jitter.
    estimate = min(warm) if warm else reply["first_call_ms"]
    inner = 1 if estimate >= MIN_SAMPLE_MS else min(MAX_INNER, math.ceil(MIN_SAMPLE_MS / max(estimate, 1e-4)))
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for _ in range(inner):
            call(*args)
        samples.append(_ms(start) / inner)
    reply["samples_ms"] = samples
    reply["inner_loops"] = inner
    if output:
        reply["output"] = value
    return reply


# ------------------------------------------------------------------------------- targets


class InProcess:
    """An implementation imported into the harness process."""

    isolated = False

    def __init__(self, spec: str, root: Path, suite: str, timeout: float = DEFAULT_TIMEOUT):
        from .eval import load_candidate

        self.spec, self.root, self.suite = spec, root, suite
        self.module = load_candidate(spec, root, suite)
        self.import_ms = None

    def has(self, task: str) -> bool:
        return callable(getattr(self.module, task, None))

    def call(self, task: str, args) -> Outcome:
        return call_checked(getattr(self.module, task), args)

    def bench(self, task: str, protocol: str, rows: int, cols: int, warmups: int, repeats: int, output: bool = False, memory: bool = False) -> dict:
        """Time `task` on the seeded benchmark workload of size rows x cols."""
        from .eval import bench_workloads

        args = deepcopy(bench_workloads(self.root, self.suite, rows, cols)[1][task])  # implementations share the cached workload
        try:
            return bench_call(getattr(self.module, task), args, protocol, warmups, repeats, memory, output)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001
            raise WorkerFailure("error", f"{type(exc).__name__}: {exc}") from None

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Isolated(InProcess):
    """An implementation running in a worker process; restarted after a crash or timeout."""

    isolated = True

    def __init__(self, spec: str, root: Path, suite: str, timeout: float = DEFAULT_TIMEOUT, env: dict | None = None):
        if not timeout > 0:
            raise ValueError("timeout must be > 0 seconds")
        self.spec, self.root, self.suite, self.timeout, self.env = spec, Path(root).resolve(), suite, timeout, env
        self.proc = None
        self.callables: set[str] = set()
        self.import_ms = None
        self._start()

    # -- process management
    def _start(self) -> None:
        self._stderr = tempfile.TemporaryFile()
        env = dict(os.environ, **(self.env or {}))
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen([sys.executable, "-m", "rustbridge_ml.worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self._stderr, env=env, cwd=os.getcwd())
        self._replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc.stdout, self._replies), daemon=True).start()
        try:
            reply = self._request({"op": "init", "spec": self.spec, "root": str(self.root), "suite": str(self.suite), "sys_path": list(sys.path)}, self.timeout + STARTUP_TIMEOUT)
        except WorkerFailure as exc:
            raise ImportError(f"{self.spec}: worker {exc.kind} while importing: {exc}") from None
        if reply.get("status") != "ok":
            raise ImportError(reply.get("error", f"cannot import {self.spec}"))
        self.callables, self.import_ms = set(reply["callables"]), reply["import_ms"]

    @staticmethod
    def _pump(stream, replies: queue.Queue) -> None:
        try:
            while (frame := read_frame(stream)) is not None:
                replies.put(frame)
        except Exception as exc:  # noqa: BLE001 - corrupted stream: treated like a crash
            replies.put(("corrupt", repr(exc)))
        replies.put(None)

    def _stderr_tail(self) -> str:
        try:
            self._stderr.seek(0)
            text = self._stderr.read().decode("utf-8", "replace").strip()
        except (OSError, ValueError):
            return ""
        return text[-600:]

    def _kill(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            for stream in (self.proc.stdin, self.proc.stdout):
                try:
                    stream.close()
                except OSError:
                    pass

    def _request(self, message: dict, timeout: float) -> dict:
        try:
            write_frame(self.proc.stdin, message)
        except (OSError, ValueError):
            pass  # the worker is gone; the reply queue reports it
        try:
            reply = self._replies.get(timeout=timeout)
        except queue.Empty:
            self._kill()
            self.proc = None
            raise WorkerFailure("timeout", f"no result within {timeout:g} s (worker killed)") from None
        if reply is None or isinstance(reply, tuple):
            try:
                code = self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._kill()
                code = None
            tail = self._stderr_tail()
            self._kill()
            self.proc = None
            raise WorkerFailure("crash", f"worker process died (exit code {_exit_code(code)})" + (f"; stderr: {tail}" if tail else ""))
        return reply

    def _ensure(self) -> None:
        if self.proc is None:
            self._start()

    # -- calls
    def has(self, task: str) -> bool:
        return task in self.callables

    def call(self, task: str, args) -> Outcome:
        self._ensure()
        try:
            reply = self._request({"op": "call", "task": task, "args": encode_args(args)}, self.timeout)
        except WorkerFailure as exc:
            return Outcome(exc.kind, str(exc))
        return Outcome(reply["kind"], reply["value"], reply["mutated"])

    def bench(self, task: str, protocol: str, rows: int, cols: int, warmups: int, repeats: int, output: bool = False, memory: bool = False) -> dict:
        """Time `task` on the seeded benchmark workload of size rows x cols, built inside the worker."""
        self._ensure()
        budget = self.timeout * (2 + warmups + repeats)
        reply = self._request({"op": "bench", "task": task, "protocol": protocol, "rows": rows, "cols": cols, "warmups": warmups,
                               "repeats": repeats, "output": output, "memory": memory}, budget)
        if reply.get("status") != "ok":
            raise WorkerFailure("error", reply.get("error", "benchmark failed"))
        return reply

    def close(self) -> None:
        if self.proc is not None:
            try:
                write_frame(self.proc.stdin, {"op": "exit"})
                self.proc.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self._kill()
            self.proc = None
        try:
            self._stderr.close()
        except (OSError, AttributeError):
            pass


def _exit_code(code: int | None) -> str:
    if code is None:
        return "unknown"
    if sys.platform == "win32":
        return f"0x{code & 0xFFFFFFFF:08X}" if code < 0 or code > 0xFFFF else str(code)
    return f"{code} (signal {-code})" if code < 0 else str(code)


def open_target(spec: str, root: Path, suite: str, isolation: str = "inprocess", timeout: float = DEFAULT_TIMEOUT, env: dict | None = None):
    if isolation not in ISOLATION_MODES:
        raise ValueError(f"isolation must be one of {', '.join(ISOLATION_MODES)}")
    if isolation == "process":
        return Isolated(spec, root, suite, timeout, env)
    return InProcess(spec, root, suite, timeout)
