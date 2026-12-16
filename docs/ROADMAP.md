# Roadmap

Each phase is gated by evidence, not by elapsed time. The 12-week roadmap is aspirational; progress depends on toolchain availability and experiments.

| Phase | Deliverable | Acceptance gate |
|---|---|---|
| P0 (done 2026-12-10, local) | Reproducible starter | Python tests, immutable corpus, native release build, 42/42 public cases, one timing report; native build not yet verified |
| P1 (runner done in 0.2.0) | General migration contracts and isolated candidate runner | Typed plan validation, explicit unsupported outcomes, per-run subprocess timeouts, tests against wrong implementations; trusted candidates only until robust isolation |
| P2 (largely done locally: `examples/native_nd`) | NumPy → ndarray/rust-numpy | 2D float64 arrays, shape/stride/layout, non-contiguous views, explicit copy policy, no claims of zero-copy without measurement |
| P3 (in progress: `rustbridge fuzz`, `decide`) | Numerical verification | Hypothesis/property tests, randomized inputs, cancellation/near-zero/large/small values, per-operation error budgets, NaN/Inf policy; independent challenge generation |
| P4 | Focused data/ML migration | Feature engineering and small inference paths; evaluate Polars and ONNX Runtime alternatives before attempting training migration |
| P5 | Skill evaluation | Preregister baseline vs skill vs verification ablations; held-out tasks, repeated trials, fixed budget, independent test runner |
| P6 (CI passed on Linux, Windows and macOS on 2026-12-14) | Public alpha | Clean-install CI on Linux/macOS/Windows, dependency locks and notices, documentation, examples, contributor workflow, tested packaging |

Status 2026-12-10: see [RESULTS.md](RESULTS.md) for the local evaluations (0.1.0: fuzzing, Numba baseline, multi-size
verdicts; 0.2.0: process isolation, fresh-process rounds with bootstrap intervals and `INSUFFICIENT_EVIDENCE`, cold
start and memory). Remaining items below are still open unless noted.

## 0.3.0: ML pipelines first

Decision: [ADR 0001](adr/0001-ml-pipelines-first.md).

- Done: pipeline contracts ([PIPELINES.md](PIPELINES.md)), the credit-risk example, per-task fixed-case gates and typed fixed cases for
  pipelines.
- Done: `check-model`, a check of fitted scikit-learn classifiers without a contract ([ADR 0002](adr/0002-check-model-without-a-contract.md)).
- Next for `check-model`: regressors, process isolation, date columns.
- Next: a pipeline from a real, licensed project, compared with Numba, Polars or ONNX Runtime (new dependencies need approval).
- Next: malformed arguments for each step, dates and nullable integers, Arrow or Polars columns.

## 0.4: from a failure to a lasting test

- Done: save the rows that fail, replay them after a repair, keep them as a test ([guide](CHECK_MODEL.md#keep-a-failure-as-a-test)).
- Done: decision limits, for users who act on a probability ([guide](CHECK_MODEL.md#if-you-act-on-a-probability)).
- Done: a name that does not collide with another package: install `rustbridge-ml`, import `rustbridge_ml`.
- Done: [on PyPI](https://pypi.org/project/rustbridge-ml/) since 0.4.0.
- Later: say at which step of an ONNX graph the two versions part.

Other open items:


- Linux CI timing run published next to the local numbers (needs approval for remote work).
- Several workloads per size (value distributions, layouts, dtypes) with parity checked on each (Codex review,
  design suggestion 3).
- Paired protocol measurements: end-to-end in the declared protocol and like-for-like kernel timing (suggestion 2).
- Fixed cases that keep array dtypes in function contracts (today JSON lists; an empty integer array arrives as `[]`).
- Exact peak memory on macOS (current RSS reading).

## Earlier tickets

- RB-001 (P0): compile the provided Rust crate; address PyO3/compiler/API issues without editing frozen corpus.
- RB-002 (P0): format, run Clippy on core and extension where supported, build release wheel, record Cargo.lock and toolchain.
- RB-003 (P0): execute all acceptance tests and benchmark shapes 16x4, 1024x16, 16384x32; record conversion overhead, regressions and hardware. No speedup requirement.
- RB-004 (P1, done in 0.2.0: `runner.py`, `worker.py`): implement isolated candidate subprocess protocol with explicit timeouts, nonzero exits, malformed output, and process cleanup; do not call it a sandbox. Add malicious/buggy candidate tests without running dangerous code.
- RB-005 (P1): implement schema-validated migration plan, eligibility and abstention reasons. Add an example plan and deterministic fixture tests.
- RB-006 (P2): implement safe ndarray/rust-numpy alternative for standardize and row_l2. Preserve contracts, distinguish dtype/stride cases, compare against list adapter.
- RB-007 (P3): build independent property-based oracle and held-out task procedure; test repeatability, input mutation and exception policy.
- RB-008 (P5): design agent experiments with fixed model version, budget, tool permissions, task selection and reviewer independence; publish protocol before claims.

## Stop conditions

Do not expand scope while P0 is blocked. Do not migrate merely because code compiles. Keep Python when the performance or maintenance case is negative. Do not assume Rust is universally faster than NumPy, pandas, or PyTorch (already backed by optimized native libraries).
