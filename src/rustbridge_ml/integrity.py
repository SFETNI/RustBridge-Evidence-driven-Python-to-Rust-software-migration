import hashlib
import json
from pathlib import Path

# Each suite is an immutable corpus: oracle, contracts, fixtures and the script that generated them.
SUITES = {
    "core-v1": {
        "dir": "benchmarks",
        "manifest": "benchmarks/frozen.sha256.json",
        "frozen": ("benchmarks/reference.py", "benchmarks/contracts.json", "benchmarks/cases.json", "scripts/build_fixtures.py"),
    },
    "loops-v1": {
        "dir": "benchmarks/loops-v1",
        "manifest": "benchmarks/loops-v1/frozen.sha256.json",
        "frozen": tuple(f"benchmarks/loops-v1/{name}" for name in ("reference.py", "contracts.json", "cases.json", "build_fixtures.py")),
    },
}
DEFAULT_SUITE = "core-v1"
FROZEN = SUITES[DEFAULT_SUITE]["frozen"]


def suite_info(suite: str) -> dict:
    """Built-in suites only; contract suites (`*.contract.toml`) are described by rustbridge_ml.contract."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {', '.join(SUITES)} or pass a path to a .contract.toml file")
    return SUITES[suite]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files(root: Path, suite: str) -> tuple[list[tuple[str, Path]], Path]:
    from .contract import is_contract, kind

    if is_contract(suite):
        c = kind(suite).load_for(root, suite)
        return c.frozen_files(), c.manifest_path
    info = suite_info(suite)
    return [(p, root / p) for p in info["frozen"]], root / info["manifest"]


def manifest(root: Path, suite: str = DEFAULT_SUITE) -> dict:
    files, _ = _files(root, suite)
    missing = [key for key, path in files if not path.is_file()]
    if missing:
        raise ValueError(f"suite {suite} is not frozen yet (missing {', '.join(missing)}): run `rustbridge contract freeze {suite}`")
    return {key: sha256(path) for key, path in files}


def check(root: Path, suite: str = DEFAULT_SUITE) -> dict:
    _, manifest_path = _files(root, suite)
    if suite in SUITES and not (root / SUITES[suite]["dir"]).is_dir():
        raise ValueError(f"the built-in suite {suite} is in the RustBridge repository, not in the installed package: run from a clone or pass --root. "
                         "For your own code, pass --suite NAME.contract.toml or NAME.pipeline.toml")
    if not manifest_path.is_file():
        raise ValueError(f"suite {suite} has no integrity manifest: run `rustbridge contract freeze {suite}`")
    saved = json.loads(manifest_path.read_text())
    actual = manifest(root, suite)
    if saved != actual:
        changed = sorted(k for k in set(saved) | set(actual) if saved.get(k) != actual.get(k))
        raise ValueError(f"Frozen corpus integrity failed: {', '.join(changed)}")
    return actual
