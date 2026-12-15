"""How many wrong ports does RustBridge reject? Builds each variant of the Rust port in port_variants.json and runs `verify` and `fuzz` on it.

  python examples/pipelines/credit_risk/check_variants.py WORK_DIR [--seeds 1 2 3] [--jobs 4]

`wrong` variants must be rejected with every seed and `correct` ones never. `unreachable` marks a defect that no valid table can show.
Needs Rust; about 15 s per variant to build and a few minutes to check. Finished builds in WORK_DIR are reused.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "credit_risk.pipeline.toml"
RUSTBRIDGE = [sys.executable, "-c", "import sys; from rustbridge_ml.cli import main; sys.exit(main())", "--suite", str(CONTRACT)]


def variants() -> list[dict]:
    listed = json.loads((HERE / "port_variants.json").read_text(encoding="utf-8"))
    return [{"id": "original-port", "author": "claude", "kind": "correct", "why": "The published port.", "edits": []}, *listed]


def patched(variant: dict) -> str:
    source = (HERE / "native/src/kernels.rs").read_text(encoding="utf-8")
    for edit in variant["edits"]:
        if source.count(edit["find"]) != 1:
            raise SystemExit(f"{variant['id']}: edit does not apply exactly once")
        source = source.replace(edit["find"], edit["replace"])
    return source


def build(variant: dict, work: Path) -> Path:
    out, crate, kernels = work / "built" / variant["id"], work / "crate", patched(variant)
    stamp = out / "kernels.rs"
    if stamp.exists() and stamp.read_text(encoding="utf-8") == kernels:
        return out
    shutil.copytree(HERE / "native", crate, dirs_exist_ok=True, ignore=shutil.ignore_patterns("target", "*.pyd", "*.so"))
    (crate / "src/kernels.rs").write_text(kernels, encoding="utf-8")
    env = {**os.environ, "CARGO_TARGET_DIR": str(work / "target"), "PYO3_PYTHON": sys.executable}
    run = subprocess.run(["cargo", "build", "--release", "--features", "python"], cwd=crate, env=env, capture_output=True, text=True, encoding="utf-8")
    if run.returncode:
        raise SystemExit(f"{variant['id']} does not compile:\n{run.stderr[-3000:]}")
    library = {"win32": "credit_risk_rs.dll", "darwin": "libcredit_risk_rs.dylib"}.get(sys.platform, "libcredit_risk_rs.so")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(work / "target/release" / library, out / ("credit_risk_rs" + sysconfig.get_config_var("EXT_SUFFIX")))
    stamp.write_text(kernels, encoding="utf-8")
    return out


def rejected(folder: Path, command: list[str]) -> bool:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(folder), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    run = subprocess.run([*RUSTBRIDGE, *command, "--candidate", "credit_risk_rs"], env=env, capture_output=True, text=True, encoding="utf-8")
    if run.returncode not in (0, 1):
        raise SystemExit(f"{folder.name}: {run.stderr[-2000:]}")
    return run.returncode == 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--examples", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    folders = {v["id"]: build(v, args.work.resolve()) for v in variants()}

    def check(v: dict) -> tuple[dict, bool, int]:
        fixed = rejected(folders[v["id"]], ["verify"])
        fuzzed = sum(rejected(folders[v["id"]], ["fuzz", "--examples", str(args.examples), "--seed", str(s)]) for s in args.seeds)
        return v, fixed, fuzzed

    rows, as_expected = [], True
    with ThreadPoolExecutor(args.jobs) as pool:
        for v, fixed, fuzzed in pool.map(check, variants()):
            rows.append((v, fixed, fuzzed))
            ok = {"wrong": fixed or fuzzed == len(args.seeds), "correct": not fixed and not fuzzed}.get(v["kind"], True)
            as_expected &= ok
            print(f"{v['id']:<40} {v['kind']:<12} fixed cases: {'reject' if fixed else 'pass':<7} fuzz: {fuzzed}/{len(args.seeds)} reject{'' if ok else '   <-- unexpected'}", flush=True)
    for author in sorted({v["author"] for v, _, _ in rows}):
        wrong = [fixed or fuzzed == len(args.seeds) for v, fixed, fuzzed in rows if v["author"] == author and v["kind"] == "wrong"]
        correct = [fixed or fuzzed > 0 for v, fixed, fuzzed in rows if v["author"] == author and v["kind"] == "correct"]
        print(f"{author}: {sum(wrong)}/{len(wrong)} wrong ports rejected with every seed, {sum(correct)}/{len(correct)} correct ports rejected by mistake")
    return 0 if as_expected else 1


if __name__ == "__main__":
    sys.exit(main())
