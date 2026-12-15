import argparse
import json
from pathlib import Path
import sys

from .analyze import analyze
from .contract import freeze as freeze_contract, init as init_contract
from .decide import decide, to_markdown
from .fuzz import fuzz
from .eval import benchmark, load_corpus, verify
from .integrity import DEFAULT_SUITE, SUITES, check
from .pipeline import is_pipeline
from .runner import DEFAULT_TIMEOUT, ISOLATION_MODES


def _size(text: str) -> tuple[int, int]:
    try:
        rows, cols = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise ValueError(f"invalid --size {text!r}; expected ROWSxCOLS like 1024x16") from None
    return rows, cols


def _isolation(p: argparse.ArgumentParser) -> None:
    p.add_argument("--isolation", choices=ISOLATION_MODES, default="process",
                   help="process (default): candidates and baselines run in worker processes, so a crash or hang is reported as a failure; "
                        "inprocess: import them into the harness (faster, no protection)")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"Seconds allowed per call with --isolation process (default {DEFAULT_TIMEOUT:g})")


def _timing(p: argparse.ArgumentParser) -> None:
    p.add_argument("--rounds", type=int, default=5, help="Timing rounds per implementation; each in a fresh process with --isolation process (default 5)")
    p.add_argument("--warmups", type=int, default=3, help="Untimed calls before the timed calls of each round (default 3)")
    p.add_argument("--cold-runs", type=int, default=1, help="Fresh processes per task measuring import, first call (incl. JIT) and peak memory; 0 disables")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rustbridge")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root containing benchmarks/")
    parser.add_argument("--output", type=Path, help="Write JSON report to this path")
    parser.add_argument("--suite", default=DEFAULT_SUITE, help=f"Built-in suite ({', '.join(SUITES)}) or path to your NAME.contract.toml or NAME.pipeline.toml")
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("analyze", help="Static AST inventory; does not execute source")
    inv.add_argument("path", type=Path)
    sub.add_parser("check-integrity")
    sub.add_parser("tasks")
    val = sub.add_parser("verify")
    val.add_argument("--candidate", required=True, help="Trusted local importable module or reference (harness smoke test)")
    val.add_argument("--split", choices=["all", "dev", "challenge"], default="all")
    val.add_argument("--task")
    _isolation(val)
    bench = sub.add_parser("bench")
    bench.add_argument("--candidate", required=True)
    bench.add_argument("--rows", type=int, default=1024)
    bench.add_argument("--cols", type=int, default=16)
    bench.add_argument("--repeats", type=int, default=15)
    bench.add_argument("--protocol", choices=["list", "ndarray"], help="How the candidate receives arrays (default: list; ndarray for pipeline suites)")
    bench.add_argument("--baseline", action="append", default=[], help="Extra implementation to time (module or .py path); repeatable")
    _isolation(bench)
    _timing(bench)
    fz = sub.add_parser("fuzz", help="Property-based differential testing against the reference")
    fz.add_argument("--candidate", required=True)
    fz.add_argument("--task")
    fz.add_argument("--examples", type=int, default=200)
    fz.add_argument("--protocol", choices=["list", "ndarray"])
    fz.add_argument("--seed", type=int, help="Draw the inputs from this seed instead of the fixed default sequence")
    fz.add_argument("--valid-only", action="store_true", help="Do not generate out-of-contract inputs")
    _isolation(fz)
    dec = sub.add_parser("decide", help="Verify + fuzz + benchmark, then a migrate/keep verdict per task")
    dec.add_argument("--candidate", required=True)
    dec.add_argument("--protocol", choices=["list", "ndarray"])
    dec.add_argument("--baseline", action="append", default=[])
    dec.add_argument("--examples", type=int, default=200)
    dec.add_argument("--rows", type=int, default=1024)
    dec.add_argument("--cols", type=int, default=16)
    dec.add_argument("--repeats", type=int, default=15)
    dec.add_argument("--min-gain", type=float, default=1.5)
    dec.add_argument("--size", action="append", default=[], help="Benchmark size ROWSxCOLS; repeatable (default: --rows x --cols)")
    dec.add_argument("--markdown", type=Path, help="Also write a Markdown report to this path")
    dec.add_argument("--label", help="Name used in the winning verdict, MIGRATE_<LABEL> (default: the candidate's module or file name)")
    dec.add_argument("--strict", action="store_true", help="Exit with status 1 unless every task's verdict is MIGRATE_<LABEL>")
    _isolation(dec)
    _timing(dec)
    con = sub.add_parser("contract", help="Bring your own function: draft and freeze a contract for your Python code")
    con_sub = con.add_subparsers(dest="contract_command", required=True)
    con_init = con_sub.add_parser("init", help="Draft NAME.contract.toml from a Python file's public functions (not executed)")
    con_init.add_argument("source", type=Path)
    con_init.add_argument("--out", type=Path, help="Contract path (default: next to the source file)")
    con_init.add_argument("--force", action="store_true", help="Overwrite an existing contract")
    con_freeze = con_sub.add_parser("freeze", help="Check the reference against the contract, then freeze fixed cases and hashes")
    con_freeze.add_argument("contract", type=Path)
    con_freeze.add_argument("--examples", type=int, default=300, help="Generated inputs per function used to check the contract")
    con_freeze.add_argument("--force", action="store_true", help="Replace existing frozen cases (a deliberate new revision)")
    cm = sub.add_parser("check-model", help="Find realistic inputs where a faster version of a scikit-learn classifier predicts something else")
    cm.add_argument("model", type=Path, help="Fitted classifier or Pipeline saved with joblib. Loading it runs code from the file: trusted files only")
    cm.add_argument("--replacement", required=True, help="An .onnx file, or a .py file or module with predict_proba(X) and/or predict(X)")
    cm.add_argument("--data", type=Path, required=True, help="Sample rows with the model's input columns: .csv with a header, .npy or .joblib (array or DataFrame)")
    cm.add_argument("--drop", action="append", default=[], help="CSV column the model does not take, such as the target; repeatable. Not needed for models fitted on a DataFrame")
    cm.add_argument("--tolerance", type=float, default=0.01, help="Largest accepted probability change (default 0.01). A changed label always counts, except in a tie")
    cm.add_argument("--seed", type=int, default=1)
    cm.add_argument("--decide-at", type=float, metavar="LIMIT", help="You act when a probability is at or above this limit, such as 0.2: also report rows where that decision changes")
    cm.add_argument("--positive-class", help="The class --decide-at refers to. Default: the second of two classes")
    cm.add_argument("--save-failures", type=Path, help="Write the failing rows to this JSON file, for `rustbridge replay`. It contains rows from your data")
    rp = sub.add_parser("replay", help="Try the failures saved by check-model again, after a repair")
    rp.add_argument("failures", type=Path, help="The file written by check-model --save-failures")
    rp.add_argument("--replacement", required=True, help="The new version: an .onnx file, or a .py file or module with predict_proba(X) and/or predict(X)")
    rp.add_argument("--model", type=Path, help="Optional: also check that this model still gives the saved answers. Loading it runs code from the file: trusted files only")
    args = parser.parse_args(argv)
    if getattr(args, "protocol", "") is None:
        args.protocol = "ndarray" if is_pipeline(args.suite) else "list"
    try:
        if args.command == "contract":
            if args.contract_command == "init":
                result = {"contract": str(init_contract(args.source, args.out, args.force)), "next": "review every TODO, then run `rustbridge contract freeze <contract>`"}
            else:
                result = freeze_contract(args.contract, args.force, args.examples)
        elif args.command == "check-model":
            from . import model_check, replay

            result = model_check.run(args.model, args.replacement, args.data, tuple(args.drop), args.tolerance, args.seed, args.save_failures, args.decide_at, args.positive_class)
            print(model_check.to_text(result), end="")
            if args.save_failures:
                print(replay.saved_text(result["saved_failures"]), end="")
        elif args.command == "replay":
            from . import replay

            result = replay.replay(args.failures, args.replacement, args.model)
            print(replay.to_text(result), end="")
        elif args.command == "analyze":
            result = analyze(args.path)
        elif args.command == "check-integrity":
            result = {"ok": True, "suite": args.suite, "hashes": check(args.root, args.suite)}
        elif args.command == "tasks":
            tasks, cases, _ = load_corpus(args.root, args.suite)
            result = {"tasks": list(tasks.values()), "case_count": len(cases)}
        elif args.command == "verify":
            result = verify(args.root, args.candidate, args.split, args.task, args.suite, args.isolation, args.timeout)
        elif args.command == "fuzz":
            result = fuzz(args.root, args.candidate, args.suite, args.task, args.examples, args.protocol, not args.valid_only, args.isolation, args.timeout, args.seed)
        elif args.command == "decide":
            sizes = tuple(_size(s) for s in args.size) or None
            result = decide(args.root, args.candidate, args.suite, args.protocol, tuple(args.baseline), args.examples, args.rows, args.cols, args.repeats, args.min_gain, sizes,
                            rounds=args.rounds, warmups=args.warmups, isolation=args.isolation, timeout=args.timeout, cold_runs=args.cold_runs, label=args.label)
            if args.strict:
                result["all_passed"] = all(d["outcome"] == "MIGRATE" for d in result["decisions"])
            if args.markdown:
                args.markdown.parent.mkdir(parents=True, exist_ok=True)
                args.markdown.write_text(to_markdown(result), encoding="utf-8")
        else:
            result = benchmark(args.root, args.candidate, args.rows, args.cols, args.repeats, args.suite, args.protocol, tuple(args.baseline),
                               rounds=args.rounds, warmups=args.warmups, isolation=args.isolation, timeout=args.timeout, cold_runs=args.cold_runs)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text)
        elif args.command not in ("check-model", "replay"):  # already printed in words
            print(text, end="")
        return 1 if result.get("all_passed") is False else 0
    except (OSError, ValueError, ImportError) as exc:
        print(f"rustbridge: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
