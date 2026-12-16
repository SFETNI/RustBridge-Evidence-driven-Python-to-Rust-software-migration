# AI-Assisted RustBridge

**Moving Python machine-learning or numerical code to Rust, ONNX or Numba? Find out whether it still gives the same results, and whether it was worth it.**

[![CI](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/actions/workflows/ci.yml/badge.svg)](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
[![PyPI](https://img.shields.io/pypi/v/rustbridge-ml)](https://pypi.org/project/rustbridge-ml/)
![Status: preview](https://img.shields.io/badge/status-preview-orange)

A faster version is easy to get today: a coding agent writes the Rust, a converter writes the ONNX file. The hard questions come after. Does it
still give the same results, also on the inputs your tests do not contain? Is it really faster than the simpler options? RustBridge answers
with evidence, at three levels:

| You want to replace | You give | You get | Command |
|---|---|---|---|
| **A trained model**: a scikit-learn classifier with its preprocessing | the model, some sample rows, the new version | realistic inputs whose prediction changes, or "no difference found" | `check-model` |
| **An ML pipeline**: imputation, scaling, encoding, model, threshold | your Python and a short description of the table and steps | every step and the whole chain tested, then a verdict | `verify`, `fuzz`, `decide` |
| **Numerical functions** | your Python and a short description of the arguments | tests, fair timings, then a verdict | `verify`, `fuzz`, `decide` |

Your Python stays the reference. The new version can be Rust, Numba, ONNX (for `check-model`) or any Python-callable code. "Keep Python" is a valid, often
correct, answer.

```mermaid
flowchart LR
    P["Your Python<br/>model, pipeline or functions"] --> T
    C["New version<br/>Rust, ONNX, Numba, ..."] --> T
    T["Same results?<br/>real rows, generated inputs,<br/>values at tree thresholds"]
    T -- no --> X["The input that breaks it<br/>(repair, then check again)"]
    T -- "yes (models)" --> N["No difference found"]
    T -- "yes (pipelines, functions)" --> B["Worth it?<br/>fair timings against<br/>Python and Numba"]
    B --> D["Verdict<br/>migrate, use Numba, keep Python<br/>or not enough evidence"]
```

**What it does not do:** it does not translate code for you, and it does not check whole applications. Databases, files, web requests and user
interfaces are outside its scope; see [Limits](#limits).

## 1. Check a trained model

```bash
python -m pip install "rustbridge-ml[onnx]"
rustbridge check-model model.joblib --replacement model.onnx --data sample.csv
```

A test set can look perfect and still hide changed predictions: rounding, or `<` instead of `<=`, changes a tree only at its split points. `check-model` reads those points from the
model and builds realistic rows around them:

```text
Example: sample row 424 with income = 7250.0 (was 10100.0)
  scikit-learn: 0   replacement: 1, probability change 0.039
  Both agree just beside this value, so only this exact value is treated differently. Usual causes: rounding, or `<` instead of `<=`.
```

Add `--save-failures failures.json` to keep those rows. After a repair, `rustbridge replay` tries them again, and
[one line in your test suite](docs/CHECK_MODEL.md#keep-a-failure-as-a-test) stops the same error from coming back.

On three public tables we converted 12 tree models to ONNX in three ways and counted the models with changed predictions:

| Conversion | On held-out rows | On the targeted rows |
|---|---:|---:|
| float32 inputs, no precautions | 12 of 12 | 12 of 12 |
| float32 inputs with the casts described in the sklearn-onnx documentation | 0 of 12 | 4 of 12 |
| double inputs, the recipe in our guide | 0 of 12 | 0 of 12 |

[The guide](docs/CHECK_MODEL.md) explains how to run it, how to repair a version that changes predictions, and how to reproduce this table.

## 2. Check an ML pipeline

Every step can be right on its own while the final decision changes. In the [worked example](docs/PIPELINES.md), replacing `x / std` by `x * (1 / std)` stayed
within 1e-12 in its step, yet changed the probability for 4.3% of the rows and the label for 0.8%. RustBridge therefore tests each step, the steps
chained together and the complete call, with missing values, unseen categories and one-row requests.

Whether Rust was worth it there depends on the request size:

| Rows per request | Rust vs Python | Rust vs Numba | Verdict |
|---:|---:|---:|---|
| 1 | 8.0x | 2.3x [2.2–2.4] | `MIGRATE_RUST` |
| 100 | 75x | 1.8x [1.8–1.8] | `MIGRATE_RUST` |
| 10,000 | 133x | 0.81x [0.77–1.17] | `PREFER_NUMBA` |

These are the second of two runs on one laptop; the first was too noisy to decide for the two small sizes. The Python reference walks its trees in a plain
Python loop, which explains the large factors. Both runs are in [docs/RESULTS.md](docs/RESULTS.md).

## 3. Check numerical functions

Describe what your functions accept in a short TOML contract. RustBridge generates the tests from it.

```powershell
rustbridge contract init my_features.py                 # reads signatures only; your code is not executed
# edit my_features.contract.toml
rustbridge contract freeze my_features.contract.toml    # checks your code against the contract, freezes cases
rustbridge --suite my_features.contract.toml decide --candidate my_features_rs --protocol ndarray --baseline my_features_numba.py
```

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

Guide and reference: [docs/BRING_YOUR_OWN_FUNCTION.md](docs/BRING_YOUR_OWN_FUNCTION.md). In the worked example, [`examples/byof/`](examples/byof/), a coding agent
ported three functions to Rust. All three were correct and faster than Python, yet none got a "migrate" verdict: Numba was as fast or faster, or Rust's
lead was not clear at every size.

A wrong port is never timed. It gets `REJECT` and the smallest input that breaks it. This one converts an argument with `int(...)` instead of
rejecting it:

```text
detect_peaks, invalid inputs: reference raised ValueError, candidate gave a result
args = [{"shape": [1], "values": [0.0]}, 0.0, true]      # refractory=True must be rejected
```

## Verdicts for pipelines and functions

| Verdict | Meaning | What to do |
|---|---|---|
| `REJECT` | The new version disagrees with your Python on at least one input, or crashes or hangs | Fix it; the report contains the failing input |
| `KEEP_PYTHON` | Correct, but conclusively less than 1.5x faster than your Python | Keep Python |
| `PREFER_NUMBA` (`PREFER_<baseline>`) | Correct and fast, but a verified baseline is conclusively within 1.5x of it | Use the simpler option: no Rust build to maintain |
| `MIGRATE_<candidate>` | Correct and conclusively at least 1.5x faster than Python and every verified baseline, at every size | Migrate (`--label rust` gives `MIGRATE_RUST`) |
| `INSUFFICIENT_EVIDENCE` | The 95% interval of a deciding speed ratio contains the 1.5x threshold | Treat as a tie, or rerun with more `--rounds`; never pick the favourable run |
| `DEPENDS_ON_SIZE` | The verdict changes with input size | Decide from your real data sizes |
| `CONTRACT_ERROR` | Your own Python contradicts its declared contract | Fix the contract or the Python first |
| `NO_TIMING` | Correct, but it could not be timed | See the reason in the report |

"Conclusively" means the whole 95% bootstrap interval of the ratio is on one side of the threshold. Rules are versioned (`verdict-rules/4`), listed in
every report, and the threshold is configurable (`--min-gain`). Cold start and peak memory are reported next to the timings; they do not change
the verdict.

## Quick start

Requirements: Python 3.11–3.13, and Git for the examples. To build Rust versions you also need Rust and [maturin](https://www.maturin.rs/); on Windows without administrator
rights see [docs/WINDOWS.md](docs/WINDOWS.md).

**Only `check-model`, in your own environment** (the one that has your scikit-learn version):

```bash
python -m pip install "rustbridge-ml[onnx]"      # without .onnx files: "rustbridge-ml[sklearn]"
```

**Everything, with the examples**

Windows (PowerShell):

```powershell
git clone https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration.git
cd RustBridge-Evidence-driven-Python-to-Rust-software-migration
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,baselines]"
python -m pytest -q
```

Linux / macOS:

```bash
git clone https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration.git
cd RustBridge-Evidence-driven-Python-to-Rust-software-migration
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev,baselines]'
python -m pytest -q
```

Try it without any Rust, on the Numba version of the example functions:

```powershell
rustbridge --suite examples/byof/signal_features.contract.toml verify --candidate examples/byof/signal_features_numba.py
rustbridge --suite examples/byof/signal_features.contract.toml fuzz --candidate examples/byof/signal_features_numba.py --protocol ndarray --examples 500
```

Full verdict on the Rust port (needs Rust; on Linux/macOS replace the trailing backtick with `\`):

```powershell
cd examples/byof/native
maturin develop --release
cd ../../..
rustbridge --suite examples/byof/signal_features.contract.toml decide --candidate signal_features_rs --protocol ndarray `
  --baseline examples/byof/signal_features_numba.py --size 1024x16 --size 16384x64 --markdown runs/report.md
```

## Where the AI fits

RustBridge does not call any LLM itself. It sits next to a coding agent (Codex, Claude Code, ...) and is the part of the loop that the agent cannot
argue with: the agent writes the code, the harness decides.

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

## Findings so far

Details and method in [docs/RESULTS.md](docs/RESULTS.md).

- **Rounding can change a prediction** even when every step looks right, in ONNX conversions and in Rust ports alike.
- **Fuzzing finds what fixed cases miss.** The starter Rust crate passed 42/42 fixed cases and was still rejected on every task: malformed inputs
  raised `TypeError` instead of `ValueError`.
- **For loop-heavy numeric code, the question is usually "Rust or Numba?", not "Rust or Python?".** Rust ran at 0.5–1x Numba's warm speed on 5 of 6 loop
  tasks, both 3–50x faster than pure Python loops. Cold, Rust started 16–23x sooner (no JIT, no `numba` import).
- **For code that is already vectorized NumPy, gains are small and change with input size.**
- **Unfair baselines produce false wins.** Twice, a clear Rust "win" shrank or disappeared once the Numba baseline was written as carefully as the
  Rust.

## What's in the repository

| Path | Contents |
|---|---|
| `src/rustbridge_ml/` | The harness: `check-model`, `verify`, `fuzz`, `bench`, `decide`, `contract`, `analyze` |
| `examples/model_check/` | A credit model with a wrong and a right Rust version; the ONNX comparison on three public tables |
| `examples/pipelines/credit_risk/` | Worked ML pipeline: reference, contract, Numba baseline, Rust port |
| `examples/byof/` | Worked function example: reference, contract, Numba baseline, Rust port |
| `benchmarks/`, `examples/native_nd/`, `examples/native/`, `examples/baselines/` | Built-in suites (10 tasks, 83 fixed cases) with Rust and Numba versions |
| `skills/`, `prompts/`, `rules/`, `mappings/`, `schemas/` | Knowledge for coding agents |
| `docs/` | [Trained models](docs/CHECK_MODEL.md), [ML pipelines](docs/PIPELINES.md), [functions](docs/BRING_YOUR_OWN_FUNCTION.md), [results](docs/RESULTS.md), [architecture](docs/ARCHITECTURE.md), [evaluation](docs/EVALUATION.md), [roadmap](docs/ROADMAP.md), [Windows setup](docs/WINDOWS.md) |

All commands: `rustbridge --help`. Add `--output FILE.json` before the command for a JSON report.

## Limits

- **Components, not whole applications.** It checks code that turns arrays or tables into results. Input/output, state shared between requests, databases and
  user interfaces are not covered.
- **Strong evidence, not proof.** Generated inputs sample a bounded domain, and the fixed cases are public.
- `check-model`: classifiers only; targeted rows need decision trees; it runs in your process. [Full list](docs/CHECK_MODEL.md#limits).
- Pipelines: no dates or nullable integers yet. Functions: numeric vectors, matrices and scalars; no 3-D arrays, strings or optional arguments yet.
- Published timings come from one laptop. Intervals capture the noise of that machine, not differences between machines.
- Process isolation protects the harness from crashes and hangs; it is not a security sandbox. Use RustBridge only on code and model files you trust.
- Preview release. CI runs on Linux, Windows and macOS.

## Contributing and license

**Tried it on your own code or model?** [Open an issue](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/issues) and tell us what happened,
good or bad. No private data needed.

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and the [roadmap](docs/ROADMAP.md).
Released under the [MIT License](LICENSE).

**Names:** install `rustbridge-ml`, run the command `rustbridge`, import `rustbridge_ml`. The packages named `rustbridge` on PyPI and crates.io, for calling Rust
libraries from other languages, are a different project and not related to this one.
