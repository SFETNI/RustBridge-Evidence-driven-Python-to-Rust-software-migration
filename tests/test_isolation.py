"""Process isolation: crashes and hangs in a candidate become reported failures, never a dead or stuck harness."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rustbridge_ml.cli import main
from rustbridge_ml.decide import decide
from rustbridge_ml.eval import benchmark, verify
from rustbridge_ml.fuzz import fuzz
from rustbridge_ml.runner import Isolated, _Array, rss

ROOT = Path(__file__).resolve().parents[1]
LOOPS_REF = (ROOT / "benchmarks/loops-v1/reference.py").as_posix()
CORE_REF = (ROOT / "benchmarks/reference.py").as_posix()


def candidate(tmp_path: Path, name: str, body: str, ref: str = LOOPS_REF) -> str:
    """A .py candidate that re-exports the reference's functions, then overrides some with `body`."""
    source = Path(ref).read_text()
    names = [fn for fn in ("ewma", "dtw_distance", "tree_predict", "rolling_max", "standardize", "minmax", "row_l2", "linear_scores",
                           "clip_vector", "moving_average") if f"def {fn}(" in source]
    text = ("import importlib.util, os, sys, time\nimport numpy as np\n"
            f"_spec = importlib.util.spec_from_file_location('_ref_{name}', {ref!r})\n_ref = importlib.util.module_from_spec(_spec)\n"
            "_spec.loader.exec_module(_ref)\n" + "".join(f"{fn} = _ref.{fn}\n" for fn in names) + body)
    path = tmp_path / f"{name}.py"
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("layout", ["C", "F", "strided", "reversed", "readonly", "bigendian", "int32", "empty"])
def test_arrays_cross_the_process_boundary_with_their_exact_layout(layout):
    a = np.arange(24, dtype=np.float64).reshape(4, 6)
    a = {"C": a, "F": np.asfortranarray(a), "strided": np.repeat(a, 2, axis=-1)[..., ::2], "reversed": a[::-1, ::-2],
         "readonly": a.copy(), "bigendian": a.astype(">f8"), "int32": a.astype(np.int32), "empty": np.empty((0, 3))}[layout]
    if layout == "readonly":
        a.flags.writeable = False
    b = _Array.encode(a)
    b = b.decode() if isinstance(b, _Array) else b
    assert (b.shape, b.strides, b.dtype, b.flags.writeable) == (a.shape, a.strides, a.dtype, a.flags.writeable)
    assert np.array_equal(a, b)


def test_worker_reports_mutation_and_layout(tmp_path):
    path = candidate(tmp_path, "spy", "def standardize(x):\n    out = _ref.standardize(x)\n"
                     "    if x.flags.f_contiguous and not x.flags.c_contiguous: x[0, 0] = 99.0\n    return out\n", ref=CORE_REF)
    with Isolated(path, ROOT, "core-v1", timeout=60) as w:
        x = np.asfortranarray(np.arange(6.0).reshape(3, 2))
        assert w.call("standardize", (x,)).mutated
        assert not w.call("standardize", (np.ascontiguousarray(x),)).mutated
        assert x[0, 0] == 0.0  # the harness's own array is never touched by the worker


def test_crash_and_hang_become_failures_in_verify(tmp_path):
    path = candidate(tmp_path, "fragile", "def ewma(x, alpha):\n    if len(x) > 3: os._exit(7)\n    return _ref.ewma(x, alpha)\n"
                     "def rolling_max(x, window):\n    if len(x) > 3: time.sleep(600)\n    return _ref.rolling_max(x, window)\n"
                     "def dtw_distance(a, b):\n    if len(a) > 3:\n        import faulthandler; faulthandler._sigsegv()\n    return _ref.dtw_distance(a, b)\n"
                     "def tree_predict(x, *tree):\n    if len(x) > 3: os.abort()\n    return _ref.tree_predict(x, *tree)\n")
    report = verify(ROOT, path, suite="loops-v1", isolation="process", timeout=3)
    by_task: dict[str, list] = {}
    for r in report["results"]:
        by_task.setdefault(r["task"], []).append(r["reason"])

    def reported(task: str, start: str) -> bool:
        return any(reason.startswith(start) for reason in by_task[task])

    assert reported("ewma", "crash: worker process died (exit code 7)"), by_task["ewma"]
    assert reported("dtw_distance", "crash: worker process died"), by_task["dtw_distance"]  # SIGSEGV
    assert reported("tree_predict", "crash: worker process died"), by_task["tree_predict"]  # abort()
    assert reported("rolling_max", "timeout: no result within 3 s"), by_task["rolling_max"]
    assert sum(reason.startswith("timeout") for reason in by_task["rolling_max"]) == 1  # later cases are skipped, not waited for
    assert any(r["passed"] for r in report["results"] if r["task"] == "dtw_distance")  # small inputs still run in a restarted worker


@pytest.mark.skipif(sys.platform == "win32", reason="core dumps are a POSIX feature")
def test_worker_writes_no_core_dump(tmp_path):
    path = candidate(tmp_path, "limits", "def ewma(x, alpha):\n    import resource\n    return np.array([float(resource.getrlimit(resource.RLIMIT_CORE)[0])])\n")
    with Isolated(path, ROOT, "loops-v1", timeout=60) as w:
        assert w.call("ewma", (np.arange(3.0), 0.5)).value[0] in (0.0, 1.0)


def test_fuzz_reports_a_crash_unshrunk_and_keeps_going(tmp_path):
    path = candidate(tmp_path, "crashy", "def ewma(x, alpha):\n    if len(x) > 5: os._exit(11)\n    return _ref.ewma(x, alpha)\n")
    report = fuzz(ROOT, path, suite="loops-v1", examples=40, protocol="ndarray", isolation="process", timeout=30)
    results = {r["task"]: r for r in report["results"]}
    assert not results["ewma"]["passed"]
    assert results["ewma"]["counterexample"]["reason"].startswith("candidate crash")
    assert results["ewma"]["counterexample"]["shrunk"] is False
    assert results["rolling_max"]["passed"] and results["tree_predict"]["passed"]


def test_crash_on_the_benchmark_workload_rejects_the_task(tmp_path):
    # Correct on every small input, killed by the larger benchmark workload: REJECT, not a dead harness.
    path = candidate(tmp_path, "big_crash", "def ewma(x, alpha):\n    if np.size(x) > 500: os._exit(9)\n    return _ref.ewma(x, alpha)\n")
    report = decide(ROOT, path, suite="loops-v1", protocol="ndarray", examples=10, rows=64, cols=16, repeats=3, rounds=1, cold_runs=0,
                    isolation="process", timeout=60)
    by_task = {d["task"]: d for d in report["decisions"]}
    assert by_task["ewma"]["verdict"] == "REJECT" and "crash" in by_task["ewma"]["reason"]
    assert by_task["rolling_max"]["verdict"] != "REJECT"


def test_cold_start_and_peak_memory_are_measured(tmp_path):
    hog = candidate(tmp_path, "hog", "def standardize(x):\n    tmp = np.ones(64 * 2**20 // 8)\n    return _ref.standardize(x) + 0 * tmp[0]\n", ref=CORE_REF)
    report = benchmark(ROOT, hog, rows=64, cols=4, repeats=3, protocol="ndarray", tasks=("standardize",), rounds=2, isolation="process", cold_runs=1)
    entry = report["results"][0]
    cold = entry["candidate"]["cold"]
    assert cold["import_ms"] > 0 and cold["first_call_ms"] > 0
    if cold["memory_method"] != "peak delta (lower bound)":  # exact methods: Linux peak reset, Windows ballast
        assert cold["warm_peak_mb"] >= 50 and cold["cold_peak_mb"] >= 50  # the 64 MiB temporary is seen
        assert entry["python"]["cold"]["warm_peak_mb"] < 50
    assert entry["candidate"]["rounds"] == 2 and len(entry["speedup_ci95"]) == 2
    assert "fresh worker processes" in report["measurement"]


def test_memory_reading_is_available_on_this_platform():
    current, peak = rss()
    assert peak is not None and peak > 0
    if sys.platform != "darwin":
        assert current is not None and 0 < current <= peak


def test_cli_rejects_nonpositive_timeout(capsys):
    assert main(["--root", str(ROOT), "verify", "--candidate", "reference", "--timeout", "0"]) == 2
    assert "timeout" in capsys.readouterr().err


def test_cli_verify_defaults_to_process_isolation(tmp_path):
    out = tmp_path / "v.json"
    assert main(["--root", str(ROOT), "--output", str(out), "verify", "--candidate", "reference", "--task", "minmax"]) == 0
    assert json.loads(out.read_text())["isolation"] == "process"
