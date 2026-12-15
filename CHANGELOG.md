# Changelog

## 0.4.0 (2026-12-15): from a changed prediction to a lasting test

**New name for installing and importing.** Another project on PyPI is already called `rustbridge`. This one is now installed as `rustbridge-ml` and imported as
`rustbridge_ml`. The command is still `rustbridge`.

- If you installed an earlier version, remove it first: `python -m pip uninstall ai-assisted-rustbridge`.
- In your own code, change `import rustbridge` to `import rustbridge_ml`.

**New in `check-model`**

- `check-model --decide-at 0.2` also reports rows where a decision based on a probability changes, even when the predicted class and the tolerance agree.
  See [the guide](docs/CHECK_MODEL.md#if-you-act-on-a-probability).
- `check-model --save-failures failures.json` saves the rows whose prediction changed, and `rustbridge replay` tries them again after a repair. One line keeps them as a
  test: `rustbridge_ml.replay.assert_fixed`. See [the guide](docs/CHECK_MODEL.md#keep-a-failure-as-a-test).
- The extra `[onnx]` installs scikit-learn and ONNX Runtime together.

**Fixed**

- `rustbridge fuzz` stopped with a technical error when a replacement gave different answers for the same input, and rarely when the search for a smaller
  example reached its time limit. Both are now reported as a failure, the first with its cause.

## 0.3.1 (2026-12-15): corrections to `check-model`

An external review found four defects in 0.3.0. **Please run your checks again if your model has three or more classes or your sample is a whole-number NumPy array:**
these two could hide a wrong replacement.

- When the two most likely classes were tied, any label was accepted, even one the model does not know. Now only the tied classes are.
- Whole-number and boolean NumPy arrays reached the replacement as float64. They now keep their type, and large whole numbers keep all their digits.
- A difference at one exact value was always blamed on rounding. The report now says what was observed and names the usual causes. In the JSON report,
  `rounding_at_threshold` is now `agree_beside_value`.
- For models with more than 2,500 splits, the report counted all of them as targeted. It now counts the tested ones and says how many were left out.
- The ONNX tests now run on GitHub for every change.

## 0.3.0 (2026-12-14): trained models and ML pipelines

The second public release. It also contains everything listed under 0.2.0, which was never released on its own.

**Changed since 0.1.0: check these if you already use RustBridge**
- The verdict rules went from `verdict-rules/2` to `verdict-rules/4`, so a verdict can differ from 0.1.0. `INSUFFICIENT_EVIDENCE` is new.
- The winning verdict is named after the candidate: `MIGRATE_<candidate>`. Add `--label rust` to keep `MIGRATE_RUST`.
- Candidates and baselines run in separate processes. `--isolation inprocess` gives the old behaviour.

**`rustbridge check-model`** ([docs/CHECK_MODEL.md](docs/CHECK_MODEL.md))
- Compares a fitted scikit-learn classifier with a faster version (ONNX file, Rust extension, Python code) without a contract file, and shows realistic
  inputs whose prediction changes. It builds rows that reach each tree split, next to the threshold.
- Works with models fitted on NumPy arrays or pandas DataFrames.
- The guide explains how to repair an ONNX or Rust version whose predictions change, with results on three public tables.
- scikit-learn is an optional dependency: `[sklearn]`.
- Example: `examples/model_check`, where a float64 Rust port changes predictions and a float32-faithful one does not.

**Process isolation**
- The worker writes no core dump on Linux and macOS, so a crash is reported at once instead of possibly as a timeout.

**Pipeline contracts** ([docs/PIPELINES.md](docs/PIPELINES.md))
- `NAME.pipeline.toml` describes a table, a Python `fit`, the serving steps and the result. `verify`, `fuzz`, `bench` and `decide` then
  test every step on values that really reach it, the candidate's steps composed (`chain`), and one fused entry function.
- Missing values, unseen categories, float32 columns, several fitted models, constant training columns, exact ties with fitted values,
  text columns, declared output dtypes, NaN positions (`allow_nan`) and exact integers.
- `contract freeze` also checks the reference: entry and steps agree, and a row's result does not depend on its batch.
- When every step passes but the whole pipeline does not, the report says so: usually rounding that moves a value across a model
  threshold.
- Example: `examples/pipelines/credit_risk` with a Rust port, a Numba baseline and 40 right and wrong variants of the port.
  `check_variants.py` builds them and reports which ones RustBridge rejects.

**Verdicts (`verdict-rules/4`)**
- Tasks are gated one by one: a wrong function no longer leaves the correct ones untimed.

**Fixes and additions**
- `fuzz` ended with an error instead of a report when the failing input contained NaN or infinity. Such values are now written as
  `"NaN"`, `"Infinity"` and `"-Infinity"`.
- The search for a smaller failing input stops after 30 seconds per phase; the verdict does not depend on it.
- `fuzz --seed N` draws another reproducible sequence of inputs.
- On GitHub Actions, failing tests are named in public annotations.
- Outside the repository, the built-in suites are reported as missing instead of suggesting to freeze them.

## 0.2.0 (not released on its own, part of 0.3.0): trustworthy measurements and verdicts

**Process isolation**
- Candidates and baselines run in worker processes (`python -m rustbridge.worker`) by default (`--isolation process`,
  `--timeout` seconds per call, default 60). A segfault, abort, `os._exit` or hang is reported as a `crash` or
  `timeout` failure with the input that caused it (REJECT with reason) instead of killing or freezing the harness.
  Arrays cross the process boundary with their exact layout (strides, byte order, Fortran/strided views,
  writeability), and input mutation is checked inside the worker. `--isolation inprocess` keeps the 0.1 behaviour.
  The Python reference (the oracle) runs in-process for verification and fuzzing; for timing it runs in worker
  processes like everything else. Isolation is robustness, not a security sandbox.

**Uncertainty-aware benchmarking (`verdict-rules/3`)**
- Each implementation is timed in `--rounds` rounds (default 5), each in a fresh process, with the order of
  implementations rotated per round. Calls shorter than 2 ms are timed in batches (like `timeit`).
- Speedups are ratios of medians with 95% hierarchical-bootstrap intervals (rounds, then calls within rounds).
- New verdict `INSUFFICIENT_EVIDENCE` when an interval that decides the verdict contains `--min-gain`.
  `combine` across sizes: REJECT if any size rejects; INSUFFICIENT_EVIDENCE when the conclusive sizes agree and the
  rest are inconclusive.
- Every rule is listed in the JSON and Markdown reports; reports carry a stable `outcome` class per verdict and a
  `summary` count.

**Beyond warm speed**
- Cold start per task in a fresh process with an empty Numba cache (`--cold-runs`, default 1): import time and the
  first call, including JIT compilation. Peak memory: peak RSS increase during the first (cold) and second (warm) call
  (exact on Linux and Windows, a lower bound on macOS). Reported, not scored; when the warm verdict is a tie with a
  baseline and the candidate starts at least `min_gain` times faster, the reason says so.

**Verdict label**
- The winning verdict is named after the candidate, `MIGRATE_<candidate>` (`--label` to choose, e.g. `--label rust`
  gives `MIGRATE_RUST`). Same meaning as `MIGRATE_RUST` in `verdict-rules/2`.

**Contracts**
- Integer arrays: `kind = "vector"`/`"matrix"` with `dtype = "int"` (bounds may be dim expressions such as
  `"n-1"`, `strict_type` rejects float/bool arrays).
- Multiple outputs: `outputs = N` for functions returning a tuple; compared output by output.
- `[suite] depends = [...]`: local files the reference imports, hashed with it; the reference's folder is importable.
- Integer outputs are compared exactly (no float64 round trip) and a float output where the reference returns
  integers fails.

**Fixes from an independent Codex review of 0.1.0** (triage in docs/RESULTS.md)
- Baselines are gated per task: a baseline wrong on one function is no longer dropped for all functions (which could
  produce a false `MIGRATE` verdict for the others).
- `--min-gain nan` (or inf) is rejected.
- Freeze and fuzz check that the reference does not modify its inputs; the benchmark gives every implementation its
  own copy of the workload.
- Freeze fails when no generated input survives the JSON round trip, and rejects non-finite or non-numeric reference
  outputs; it reports how many inputs the round trip dropped.
- Contract validation: booleans must be TOML booleans, `skip_invalid` a list, `bench` values inside the declared
  range, dim expressions not below `min` at the dim's minimum.
- Generators no longer fail on dims that allow size 0.
- Fuzz reports qualify dtype/layout coverage by protocol (lists carry neither).
- `decide --strict` exits with status 1 unless every verdict is `MIGRATE_<candidate>`.
- The out-of-contract fuzzing budget of contract suites is split over the violation kinds (at least 5 each), so a
  rare kind is not left to chance.

**CI**: Windows (MSVC) and macOS jobs (tests, plus building and verifying the PyO3 extensions).

## 0.1.0 (2026-12-10): first public preview

- `rustbridge verify`: frozen fixed cases with SHA-256 integrity checks (`core-v1`: 42 cases, `loops-v1`: 41 cases).
- `rustbridge fuzz`: Hypothesis property-based differential testing against the Python reference: valid and
  out-of-contract inputs, float64/float32/int64 dtypes, C/Fortran/strided layouts, exception parity, input-mutation
  checks (values, shape, strides, dtype, writeability), minimal counterexamples.
- `rustbridge bench`: parity-gated timing of the reference, verified baselines (e.g. Numba) and the candidate;
  `list` and `ndarray` calling protocols.
- `rustbridge decide`: one verdict per task at several input sizes (`verdict-rules/2`): `REJECT`, `KEEP_PYTHON`,
  `PREFER_<baseline>`, `MIGRATE_RUST`, `DEPENDS_ON_SIZE`, `CONTRACT_ERROR`; JSON and Markdown reports.
  Baselines must pass the same correctness gates as the candidate.
- Bring your own function: `rustbridge contract init` / `contract freeze` and `--suite NAME.contract.toml`.
- Examples: starter list-based Rust crate, a zero-copy PyO3 + `numpy` crate for 10 tasks, Numba baselines, and a
  worked bring-your-own-function example; the Rust crates were written by Codex and verified by the harness.
- Results of the first local evaluation in `docs/RESULTS.md`.
