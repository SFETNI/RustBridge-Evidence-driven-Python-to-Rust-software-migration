# AI-Assisted RustBridge

**Should this Python function be rewritten in Rust? Get the answer from evidence, not from enthusiasm.**

[![CI](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/actions/workflows/ci.yml/badge.svg)](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![Status: preview](https://img.shields.io/badge/status-0.2.0%20preview-orange)

AI coding agents can now port a numeric Python function to Rust in minutes. Whether the port is **correct**, and
whether it is **worth having**, are separate questions. RustBridge answers both:

1. It checks a candidate implementation (Rust via PyO3, Numba, anything importable) against your Python function
   with frozen test cases and thousands of generated inputs, including the awkward ones.
2. It times the candidate against your Python *and* against a fair alternative such as Numba, at several input sizes,
   in fresh processes, with confidence intervals, plus cold start and peak memory.
3. It returns one verdict per function: migrate, use Numba, keep Python, reject, or "the evidence is not enough".
   A candidate that crashes or hangs is rejected with the input that did it; the harness keeps running.

The agent writes the code; the harness decides. Keeping Python is a valid, often correct, outcome.

```mermaid
flowchart LR
    P["Your Python function<br/>(the reference)"] --> V
    C["Candidate<br/>Rust / Numba / ..."] --> V
    V["1 · Fixed cases<br/>frozen, hash-protected"] --> F["2 · Fuzzing<br/>generated valid and invalid inputs"]
    F --> B["3 · Benchmark<br/>Python vs baselines vs candidate<br/>fresh processes, several sizes,<br/>95% intervals, cold start, memory"]
    B --> D{"4 · Verdict"}
    D --> M["MIGRATE_&lt;candidate&gt;"]
    D --> N["PREFER_NUMBA"]
    D --> K["KEEP_PYTHON"]
    D --> I["INSUFFICIENT_EVIDENCE"]
    D --> S["DEPENDS_ON_SIZE"]
    V -. any failure .-> R["REJECT<br/>+ minimal failing input"]
    F -. any failure .-> R
```

## What a result looks like

From the worked example in [`examples/byof/`](examples/byof/): three functions, a Rust port written by Codex, and a
Numba baseline. Warm medians per call on a Windows laptop at the larger size; brackets are 95% intervals; the verdict
combines both sizes (1024x16 and 16384x64).

| Function | Python | Numba | Rust | Verdict |
|---|---|---|---|---|
| `detect_peaks` (sequential scan, 1M samples) | 153.7 ms | 4.8 ms | 8.9 ms | **PREFER_NUMBA**: Rust is 17x faster than Python, Numba faster still (Rust at 0.54x [0.52–0.57] Numba's speed) |
| `haversine_km` (vectorized NumPy, 1M pairs) | 101.2 ms | 42.5 ms | 55.5 ms | **INSUFFICIENT_EVIDENCE**: at 1024 pairs Rust vs Python is 1.46x [1.40–1.51], on the threshold; at 1M pairs Numba is faster |
| `knn_mean_distance` (O(n²·d), 2000 × 64) | 404.1 ms | 120.2 ms | 79.4 ms | **INSUFFICIENT_EVIDENCE**: Rust leads Numba 2.44x [2.38–2.49] at 1024 points but only 1.51x [1.33–1.54] at 2000 |

Cold start tells a different story: in a fresh process, importing the Numba module and compiling the first call took
5.3–8.4 s; the Rust extension took 0.3–0.4 s. The report shows this next to the warm verdict instead of mixing it in.

Every Rust function first passed 54/54 frozen cases and 1,250 generated inputs each. A failing candidate never gets
timed: it gets `REJECT` and the smallest input that breaks it. Real output for a port that converts its integer
argument with `int(...)` instead of rejecting non-integers:

```text
detect_peaks, invalid inputs: reference raised ValueError, candidate gave a result
args = [{"shape": [1], "values": [0.0]}, 0.0, true]      # refractory=True must be rejected
```

## Verdicts

| Verdict | Meaning | What to do |
|---|---|---|
| `REJECT` | The candidate disagrees with your function on at least one input, or crashes or hangs | Fix the candidate; the report contains a minimal failing input |
| `KEEP_PYTHON` | Correct, but conclusively less than 1.5x faster than your Python | Keep Python |
| `PREFER_NUMBA` (`PREFER_<baseline>`) | Correct and fast, but a verified baseline is conclusively within 1.5x of it | Use the simpler option: no Rust build to maintain |
| `MIGRATE_<candidate>` | Correct and conclusively at least 1.5x faster than Python and every verified baseline, at every size | Migrate. Named after the candidate (`--label rust` gives `MIGRATE_RUST`, the 0.1 name) |
| `INSUFFICIENT_EVIDENCE` | The 95% interval of a deciding speed ratio contains the 1.5x threshold | Treat as a tie, or rerun with more `--rounds`; never pick the favourable run |
| `DEPENDS_ON_SIZE` | The verdict changes with input size | Decide from your real data sizes; never pick the favourable size |
| `CONTRACT_ERROR` | Your own Python function contradicts its declared contract | Fix the contract or the function first |
| `NO_TIMING` | Correct for this function, but not timed because another function failed a public case | Fix the other function, then rerun |

"Conclusively" means the whole 95% bootstrap interval of the ratio is on one side of the threshold. Rules are
versioned (`verdict-rules/4`), listed in every report, and the 1.5x threshold is configurable (`--min-gain`). Cold
start and peak memory are reported next to the warm timings; they do not change the verdict, but the reason says so
when a tie with Numba hides a much faster cold start.

## Quick start

Requirements: Python 3.11–3.13 and Git. For your own Rust ports you also need Rust and
[maturin](https://www.maturin.rs/); on Windows without administrator rights see [docs/WINDOWS.md](docs/WINDOWS.md).

**Windows (PowerShell)**

```powershell
git clone https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration.git
cd RustBridge-Evidence-driven-Python-to-Rust-software-migration
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,baselines]"
python -m pytest -q
```

**Linux / macOS**

```bash
git clone https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration.git
cd RustBridge-Evidence-driven-Python-to-Rust-software-migration
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev,baselines]'
python -m pytest -q
```

**Check a port without any Rust** (the Numba version of the example functions):

```powershell
rustbridge --suite examples/byof/signal_features.contract.toml verify --candidate examples/byof/signal_features_numba.py
rustbridge --suite examples/byof/signal_features.contract.toml fuzz --candidate examples/byof/signal_features_numba.py --protocol ndarray --examples 500
```

**Full verdict with the Rust port** (needs Rust):

```powershell
cd examples/byof/native
maturin develop --release
cd ../../..
rustbridge --suite examples/byof/signal_features.contract.toml decide --candidate signal_features_rs --protocol ndarray `
  --baseline examples/byof/signal_features_numba.py --size 1024x16 --size 16384x64 --markdown runs/report.md
```

(On Linux/macOS replace the trailing backtick with `\`.) Open `runs/report.md` for the verdicts, timings and any
counterexamples.

## Check a faster version of a scikit-learn model

No contract needed: give it the fitted classifier, some sample rows and the faster version (an ONNX file, a Rust extension or Python code). Models trained on
pandas DataFrames or NumPy arrays both work.

```bash
python -m pip install -e '.[sklearn]'
rustbridge check-model model.joblib --replacement model.onnx --data sample.csv
```

It shows realistic inputs whose prediction changes, such as this one from the [Rust example](docs/CHECK_MODEL.md):

```text
Example: sample row 441 with income = 56100.0 (was 23400.0)
  scikit-learn: 1   replacement: 0, probability change 0.122
  Both agree just beside this value: it sits on a tree threshold, and rounding decides.
```

## Use it on your own functions

Describe what your function accepts in a short TOML contract. RustBridge generates the tests from it.

```mermaid
flowchart TD
    A["my_features.py<br/>your numeric functions"] -->|rustbridge contract init| B["my_features.contract.toml<br/>draft: argument kinds, sizes, bounds, tolerances"]
    B -->|you review the TODOs| B2["contract"]
    B2 -->|rustbridge contract freeze| C{"Does your code<br/>match the contract?"}
    C -->|no| E["Stops with a minimal example<br/>to fix the contract or the code"]
    C -->|yes| F["Frozen cases + SHA-256 manifest"]
    F --> G["Port with a coding agent<br/>Rust via PyO3, or Numba"]
    G -->|rustbridge decide| H["Verdict report<br/>JSON + Markdown"]
```

```powershell
rustbridge contract init my_features.py                 # reads signatures only; your code is not executed
# edit my_features.contract.toml
rustbridge contract freeze my_features.contract.toml    # checks your code against the contract, freezes cases
rustbridge --suite my_features.contract.toml decide --candidate my_features_rs --protocol ndarray --baseline my_features_numba.py
```

A contract entry looks like this:

```toml
[functions.knn_mean_distance]
atol = 1e-9
rtol = 1e-9
validates_inputs = true     # the function raises ValueError outside the contract; candidates must too
dims = { n = { min = 2, max = 25, bench_max = 2000 }, d = { min = 1, max = 5 } }
args = [
  { name = "points", kind = "matrix", rows = "n", cols = "d", min = -1e3, max = 1e3 },
  { name = "k", kind = "int", min = 1, max = "n-1", strict_type = true, bench = 10 },
]
```

Full guide and contract reference: [docs/BRING_YOUR_OWN_FUNCTION.md](docs/BRING_YOUR_OWN_FUNCTION.md).

## Where the AI fits

RustBridge does not call any LLM itself. It is built to sit next to a coding agent (Codex, Claude Code, ...) and to
be the part of the loop that the agent cannot argue with.

```mermaid
sequenceDiagram
    participant H as You
    participant A as Coding agent
    participant R as RustBridge
    H->>A: Port these functions (contract + skills + AGENTS.md)
    A->>A: Writes the Rust crate, builds it
    A->>R: rustbridge fuzz
    R-->>A: REJECT + minimal failing input
    A->>A: Repairs (at most 3 rounds)
    A->>R: rustbridge decide
    R-->>H: Verdict report with evidence
    H->>H: Accept, prefer Numba, or keep Python
```

- [`AGENTS.md`](AGENTS.md) (also read by Claude Code via [`CLAUDE.md`](CLAUDE.md)): the engineering policy, e.g. never
  edit frozen cases or tolerances to get a pass, no `unsafe`, no speed claims without measurements.
- [`skills/`](skills/): reusable agent skills (NumPy semantics, PyO3 integration, differential testing,
  benchmarking, migration decisions), synchronized into `.agents/skills/` and `.claude/skills/`.
- [`prompts/`](prompts/) and [`START_HERE.md`](START_HERE.md): ready-made prompts and the two-agent
  (implementer + independent reviewer) workflow.

The Rust crates in `examples/native_nd/` and `examples/byof/native/` were written by Codex from a written
specification and then verified by the harness; an independent Codex review of the harness itself found gaps that
were fixed with regression tests.

## What the fuzzer checks

For each function, Hypothesis generates hundreds to thousands of inputs and compares the candidate with your function:

- **Values** within your tolerances (`atol`, `rtol`), and the same output shape.
- **Dtypes and memory layouts** (`--protocol ndarray`): float64, float32 and int64 arrays (int64/int32 for integer
  arrays); C order, Fortran order and strided views, reproduced exactly inside the worker process.
- **Errors**: out-of-contract inputs (NaN/inf, out-of-range values, wrong rank, empty or mismatched sizes, wrong
  argument types) must raise `ValueError` exactly where your function does: not `TypeError`, not a crash, not a
  silent result.
- **No input mutation**: values, shape, strides, dtype and writeability are compared before and after the call.
- **Crashes and hangs**: the candidate runs in a worker process with a per-call timeout; a segfault, abort or hang is
  a failure with the input that caused it.
- **Minimal counterexamples**: any other failure is shrunk to the smallest input that still fails.

## What's in the repository

| Path | Contents |
|---|---|
| `src/rustbridge/` | The harness: `verify`, `fuzz`, `bench`, `decide`, `contract`, `analyze` |
| `benchmarks/` | Built-in suites: `core-v1` (6 vectorized NumPy tasks, 42 cases) and `loops-v1` (4 loop-heavy tasks, 41 cases) |
| `examples/byof/` | Worked bring-your-own-function example: reference, contract, Numba baseline, Codex's Rust port |
| `examples/pipelines/credit_risk/` | Worked ML pipeline: reference, pipeline contract, Numba baseline, Rust port |
| `examples/native_nd/` | Rust (PyO3 + `numpy` crate) for all 10 built-in tasks, reading NumPy arrays without copying to lists |
| `examples/native/` | The original list-based Rust starter (rejected by fuzzing: wrong exception types) |
| `examples/baselines/` | Numba baseline for `loops-v1` |
| `skills/`, `rules/`, `mappings/`, `schemas/` | Agent knowledge: skills, rule registry, NumPy→Rust mappings, schemas |
| `docs/` | [Results](docs/RESULTS.md), [bring your own function](docs/BRING_YOUR_OWN_FUNCTION.md), [ML pipelines](docs/PIPELINES.md), [architecture](docs/ARCHITECTURE.md), [evaluation](docs/EVALUATION.md), [roadmap](docs/ROADMAP.md), [Windows setup](docs/WINDOWS.md) |

All commands: `rustbridge --help`. Every command accepts `--suite core-v1`, `--suite loops-v1` or
`--suite path/to/NAME.contract.toml` (or `NAME.pipeline.toml`), and `--output FILE.json` for a JSON report.

## Findings so far

Details and method in [docs/RESULTS.md](docs/RESULTS.md).

- **A port can pass every step and still change predictions.** In the [ML pipeline example](docs/PIPELINES.md), `x * (1 / std)`
  instead of `x / std` stayed within 1e-12 in its step, yet moved rows across tree thresholds: the probability changed for 4.3% of the rows and the label for 0.8%.
- **For that pipeline, Rust wins on small requests and Numba matches it on large batches** (2.3x Numba's speed for 1 row, 1.8x for
  100, about even for 10,000).
- **Fuzzing finds what fixed cases miss.** The starter Rust crate passed 42/42 fixed cases and was still rejected on
  every task: malformed inputs raised `TypeError` instead of `ValueError`.
- **For loop-heavy numeric code, Rust and Numba run at about the same warm speed** (Rust at 0.5–1x Numba's speed on
  5 of 6 loop tasks, intervals included), both 3–50x faster than pure Python loops. The question is usually
  "Rust or Numba?", not "Rust or Python?". **Cold, Rust starts 16–23x sooner** (no JIT, no `numba` import).
- **For code that is already vectorized NumPy, gains are small and change with input size.** With intervals, the
  0.1 borderline `standardize` win became `INSUFFICIENT_EVIDENCE` (1.62x [1.23–1.71]).
- **Unfair baselines produce false wins.** Twice, a clear Rust "win" shrank or disappeared once the Numba baseline
  was written as carefully as the Rust. Baselines need the same algorithm, not only the same answer.

## Limits

- Preview release: published numbers come from one development machine. Intervals capture run-to-run noise on that
  machine, not differences between machines.
- Contract arguments: float and integer vectors and matrices, float and int scalars; tuples of outputs. Not yet: 3-D+
  arrays, strings, keyword-only or optional arguments.
- Fixed cases are public and fuzzing samples a bounded domain: strong evidence, not a proof of equivalence.
- Process isolation protects the harness from crashes and hangs; it is not a security sandbox. Your function,
  candidates and baselines run with your rights. Use RustBridge only on code you trust.
- CI passes on Linux, Windows and macOS. One macOS test run failed once and passed on the next commit; the cause is not known yet.

## Contributing and license

**Tried it on your own code or model?** [Open an issue](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/issues) and tell us what happened,
good or bad. No private data needed.

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and the [roadmap](docs/ROADMAP.md).
Released under the [MIT License](LICENSE). Not affiliated with the unrelated `rustbridge` FFI library on PyPI and
crates.io; this project's command and Python package are named `rustbridge`, its distribution `ai-assisted-rustbridge`.
