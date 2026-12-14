# Results

Three evaluations on the same Windows 11 laptop (Intel x86-64, Python 3.13.18, NumPy 2.5.5, Numba 0.68.1,
Rust 1.100.1 `windows-gnu`, release builds), newest first; older ones are kept unchanged as history. One machine only: no Linux or macOS timings yet.

## 0.3.0 (2026-12-14): an ML pipeline

The credit-risk example ([`examples/pipelines/credit_risk`](../examples/pipelines/credit_risk/)): imputation, scaling, one-hot encoding
and 12 boosted trees. We wrote the pipeline, so this shows how the tool behaves, not how common these results are.

### Does it reject wrong ports?

`check_variants.py` builds 41 versions of the Rust port and runs `verify` and `fuzz` (300 inputs per task, seeds 1, 2, 3). Codex wrote
19 of them from the reference, the contract and the kernels only, without seeing how inputs are generated.

| | Wrong ports rejected with every seed | Correct ports rejected |
|---|---|---|
| First version of the generator | 28/32 counting `naive-exponential-ratio` (Codex's: 14/14) | 0/9 |
| Current generator | 31/31 (Codex's: 14/14) | 0/9 |

- The generator was improved after the first run, on these same variants. The second line shows that the gaps are closed; it is not
  independent evidence.
- `naive-exponential-ratio` overflows only for margins this pipeline cannot produce. It is listed as `unreachable` and no longer
  counted. If that step were called from elsewhere, RustBridge would not warn about it.
- `reciprocal-deviation` was first labelled correct. It computes `x * (1 / std)` instead of `x / std`, which stays within 1e-12 in the
  step but changed the probability of 4.3% of the rows and the label of 0.8% (322 of 40,000) over 40 fitted models
  ([why](PIPELINES.md#when-every-step-passes-but-chain-fails)).

### Is it faster?

Warm median of `predict`, raw columns to label, in two runs of `rustbridge decide` (`verdict-rules/4`). Run 1 (5 rounds) was noisy, so
it was repeated once with 10 rounds; both are shown. Brackets are 95% intervals.

| Rows | Python (run 2) | Numba | Rust | Rust vs Python, run 1 / run 2 | Rust vs Numba, run 1 / run 2 | Verdict, run 1 / run 2 |
|---|---|---|---|---|---|---|
| 1 | 0.051 ms | 0.014 ms | 0.006 ms | 10x [5.0-12.7] / 8.0x [7.6-8.6] | 2.5x [1.3-3.9] / 2.3x [2.2-2.4] | `INSUFFICIENT_EVIDENCE` / `MIGRATE_RUST` |
| 100 | 1.77 ms | 0.042 ms | 0.024 ms | 93x [57-132] / 75x [74-76] | 2.4x [1.3-3.5] / 1.8x [1.8-1.8] | `INSUFFICIENT_EVIDENCE` / `MIGRATE_RUST` |
| 10,000 | 376 ms | 2.30 ms | 2.83 ms | 48x [43-60] / 133x [123-165] | 0.88x [0.59-1.15] / 0.81x [0.77-1.17] | `PREFER_NUMBA` / `PREFER_NUMBA` |

- **Small requests favour Rust, large batches do not.** At 10,000 rows Numba is at least as fast.
- The large gains over Python come from the tree loop, written in plain Python here. A model from a library with a compiled predictor
  would show much smaller gains. For one row, the saving is 0.05 ms.
- The two intervals against Python at 10,000 rows do not overlap: the laptop's speed changed during the runs, which the intervals
  cannot show. Read it as "tens of times faster".
- A first call in a fresh process took Numba 1.7 to 8.3 s (import and compilation) and Rust 0.003 to 0.29 s, depending on what the
  system had already loaded.

```powershell
python examples/pipelines/credit_risk/check_variants.py WORK_DIR
rustbridge --suite examples/pipelines/credit_risk/credit_risk.pipeline.toml decide --candidate credit_risk_rs --label rust `
  --baseline examples/pipelines/credit_risk/credit_risk_numba.py --size 1x1 --size 100x1 --size 10000x1 --examples 300 --rounds 10
```

## 0.2.0 (2026-12-10): intervals, process isolation, cold start

Produced by `rustbridge decide` with `verdict-rules/3`: process isolation (every implementation in worker
processes, per-call timeout 60 s), 5 rounds per implementation and size, each in a fresh process with the order of
implementations rotated, 95% hierarchical-bootstrap intervals for every speed ratio, min gain 1.5x, sizes 1024x16
and 16384x64, plus one cold-start probe per implementation (fresh process, empty Numba cache). Suites `core-v1`,
`loops-v1` (r2) and the bring-your-own-function example `examples/byof`. Candidates: `rustbridge_nd` (written by
Codex in 0.1), `signal_features_rs` (Codex), and the list-based starter `rustbridge_native`. Commands at the end.

### Headline

1. **The two borderline 0.1 verdicts are now `INSUFFICIENT_EVIDENCE`, not wins.** 0.1 reported core-v1
   `standardize` as `MIGRATE_RUST` (1.59x one run, 1.50x the next) and byof `knn_mean_distance` at 16384x64 as
   1.48x Numba. With intervals: `standardize` at 16384x64 is 1.62x with 95% CI [1.23–1.71], and `knn_mean_distance`
   vs Numba is 1.51x [1.33–1.54]. Both intervals contain 1.5x, so neither is reported as a migration.
2. **Every other 0.1 verdict was confirmed with a tight interval.** All four loops-v1 tasks: `PREFER_NUMBA_LOOPS`
   (Rust at 0.69–1.01x Numba's warm speed, intervals 0.66–1.05). byof `detect_peaks`: `PREFER_..._NUMBA` (Rust at
   0.54x [0.52–0.57] Numba at 16384x64). The starter list crate: `REJECT` on all six tasks (`TypeError` instead of
   `ValueError`).
3. **Cold start is where Rust clearly wins, and the report now says so.** Importing the Numba module and running
   the first call (JIT compilation) took 5.2–5.4 s per task in a fresh process (8.4 s for `knn_mean_distance`); the Rust extension
   took 0.30–0.37 s (16–23x less). Cold peak memory: Numba 43–100 MB, Rust 0.1–40 MB. This does not change the warm verdict (a tie
   with Numba is still `PREFER_<baseline>`), but the reason line flags it for short-lived processes (CLI tools,
   serverless, batch jobs that run once).
4. **Crashes and hangs are now verdicts, not harness failures.** Tests drive candidates that segfault, abort, call
   `os._exit` and loop forever; each becomes `REJECT` with the input that caused it (see `tests/test_isolation.py`).
   None of the real candidates crashed or timed out.

### loops-v1 r2: `rustbridge_nd` vs the Numba baseline

| Task | Rust vs Python @1024x16 | Rust vs Python @16384x64 | Rust/Numba speed @1024x16 | Rust/Numba speed @16384x64 | Verdict |
|---|---|---|---|---|---|
| ewma | 51.8x [51.0–52.7] | 27.1x [25.2–29.6] | 1.01x [0.99–1.03] | 0.96x [0.90–1.05] | PREFER_NUMBA_LOOPS |
| dtw_distance | 42.7x [42.2–43.4] | 44.0x [43.1–48.1] | 0.98x [0.98–1.00] | 0.99x [0.97–1.00] | PREFER_NUMBA_LOOPS |
| tree_predict | 17.3x [16.7–17.8] | 18.9x [17.9–20.4] | 0.86x [0.81–0.89] | 0.69x [0.66–0.71] | PREFER_NUMBA_LOOPS |
| rolling_max | 2.69x [2.61–2.80] | 2.72x [2.44–2.94] | 0.96x [0.92–0.99] | 0.99x [0.96–1.02] | PREFER_NUMBA_LOOPS |

Warm medians at 16384x64, Python / Numba / Rust (ms): ewma 88.3 / 3.13 / 3.25, dtw 414.0 / 9.30 / 9.41,
tree_predict 204.6 / 7.43 / 10.8, rolling_max 36.4 / 13.2 / 13.4.

### core-v1: `rustbridge_nd` vs NumPy (no baseline: the reference is already vectorized)

| Task | Rust vs NumPy @1024x16 | Rust vs NumPy @16384x64 | Verdict |
|---|---|---|---|
| standardize | 1.62x [1.52–1.71] | 1.62x [1.23–1.71] | INSUFFICIENT_EVIDENCE (0.1: MIGRATE_RUST, borderline) |
| minmax | 1.29x [1.24–1.34] | 1.32x [1.09–1.41] | KEEP_PYTHON |
| row_l2 | 1.07x [1.00–1.12] | 1.88x [1.84–1.95] | DEPENDS_ON_SIZE |
| linear_scores | 0.85x [0.83–1.01] | 2.87x [2.73–3.12] | DEPENDS_ON_SIZE |
| clip_vector | 3.84x [3.74–3.89] | 0.93x [0.85–0.98] | DEPENDS_ON_SIZE |
| moving_average | 5.10x [4.98–5.30] | 2.24x [2.17–2.33] | MIGRATE_RUST |

The `standardize` interval at 16384x64 is wide because one of the five Rust rounds was slow (round medians 11.9,
11.5, 12.0, 11.3, **18.2** ms; Python 19.2–20.0 ms). The point estimate alone would have said "migrate";
the interval says one bad round is enough to doubt it. `minmax` shows the same outlier pattern (8.1 → 11.9 ms in
one round) but its whole interval is below 1.5x, so `KEEP_PYTHON` stands. The 0.1 caveats still apply:
`moving_average` wins algorithmically (the reference recomputes every window), `clip_vector` at 1024 is a
6 µs vs 2 µs call.

### examples/byof: `signal_features_rs` vs `signal_features_numba`

| Function | Rust vs Python @1024x16 / @16384x64 | Rust/Numba speed @1024x16 / @16384x64 | Per size | Verdict |
|---|---|---|---|---|
| detect_peaks | 35.1x / 17.3x | 0.58x [0.49–0.75] / 0.54x [0.52–0.57] | PREFER / PREFER | PREFER_SIGNAL_FEATURES_NUMBA |
| haversine_km | 1.46x [1.40–1.51] / 1.82x [1.76–2.00] | 1.01x [0.97–1.03] / 0.77x [0.74–0.78] | INSUFFICIENT / PREFER | INSUFFICIENT_EVIDENCE |
| knn_mean_distance | 5.17x / 5.09x [4.23–16.18] | 2.44x [2.38–2.49] / 1.51x [1.33–1.54] | MIGRATE / INSUFFICIENT | INSUFFICIENT_EVIDENCE |

Warm medians at 16384x64, Python / Numba / Rust (ms): detect_peaks 153.7 / 4.83 / 8.89, haversine_km
101.2 / 42.5 / 55.5, knn_mean_distance 404.1 / 120.2 / 79.4.

- `haversine_km` at 1024x16: Rust vs Python straddles 1.5x, so the size is inconclusive, even though Numba is
  conclusively tied with Rust there. Neither reading would migrate (it would be `KEEP_PYTHON` or `PREFER_..._NUMBA`);
  `verdict-rules/3` reports the straddle rather than guessing. 0.1 said `DEPENDS_ON_SIZE`.
- `knn_mean_distance`: Rust leads Numba conclusively at 1024 points (2.44x) but not at 2000 points (1.51x
  [1.33–1.54]), so the combined verdict is `INSUFFICIENT_EVIDENCE` rather than a size-dependent win. The
  Rust-vs-Python interval at 16384x64 is very wide because one Python round took 1288 ms instead of 346–411 ms;
  it does not matter for the verdict (Numba is the deciding comparison).

### Cold start and peak memory (16384x64, one fresh process each)

Import of the module under test plus the first call, then peak RSS increase during the first (cold) and second
(warm) call. NumPy is already imported in the worker, so "import" is the candidate module itself.

| Task | Rust import + first call | Numba import + first call | Rust peak cold / warm | Numba peak cold / warm |
|---|---|---|---|---|
| ewma | 297 + 3 ms | 4664 + 561 ms | 8.2 / 8.0 MB | 49.3 / 8.0 MB |
| dtw_distance | 290 + 10 ms | 4494 + 709 ms | 0.1 / 0.0 MB | 45.6 / 0.0 MB |
| tree_predict | 292 + 12 ms | 4569 + 725 ms | 0.8 / 0.5 MB | 46.0 / 0.5 MB |
| rolling_max | 296 + 14 ms | 4587 + 692 ms | 8.7 / 8.6 MB | 51.0 / 8.6 MB |
| detect_peaks | 301 + 10 ms | 4640 + 653 ms | 8.8 / 8.3 MB | 43.3 / 0.6 MB |
| haversine_km | 288 + 52 ms | 4615 + 764 ms | 40.2 / 40.0 MB | 54.3 / 8.0 MB |
| knn_mean_distance | 285 + 81 ms | 4328 + 4119 ms | 1.2 / 1.0 MB | 100.2 / 0.0 MB |

- Numba's cost is the `numba` import (~4.5 s on this machine) plus JIT compilation of the first call (0.56–0.76 s,
  4.1 s for `knn_mean_distance`). With an on-disk cache already filled, later processes pay much less JIT time;
  this probe deliberately measures the empty-cache case.
- The ~290 ms Rust import is high for a small extension; on this machine every new DLL load is slow (also visible as
  0.6 s for a bare `python` start), so treat it as an upper bound.
- `haversine_km` in Rust holds 40 MB extra at 1M pairs because the crate copies inputs into Rust-owned buffers
  before releasing the GIL; Numba works on the NumPy arrays directly (8 MB, the output).
- One cold run per task (`--cold-runs 1`): these are single observations, not intervals.

### Noise

The bootstrap interval is only as good as the rounds behind it. Five rounds is enough to expose a single slow round
(standardize, minmax, knn Python) as a wide interval instead of a silently wrong point estimate, but a quieter
machine or more `--rounds` would narrow these intervals; `INSUFFICIENT_EVIDENCE` means "this run cannot tell",
not "these are equal". Do not rerun until a favourable result appears.

### Independent review of 0.1.0 (Codex, read-only) and triage

| # | Finding | Decision |
|---|---|---|
| 1 (high) | A baseline failing one task was dropped for all tasks, which could hand other tasks a false MIGRATE | Fixed: baselines are gated per task. The existing test `test_decide_excludes_baseline_that_fails_fuzzing` was changed to the stricter semantics (excluded only for the failing task, still compared elsewhere) |
| 2 (high) | `--min-gain nan` forced MIGRATE | Fixed: finite and >= 1 required |
| 3 (high) | Contract integrity ignored local modules imported by the reference | Fixed with `[suite] depends = [...]`, hashed with the reference. Not automatic import discovery |
| 4 (high) | Reference input mutation unchecked; benchmark workload shared between implementations | Fixed: freeze and fuzz check the reference; every implementation gets its own copy |
| 5 (med) | Freeze silently dropped inputs that did not survive the JSON round trip | Partly: freeze fails when a group ends empty and reports the count; dtype-preserving fixtures deferred |
| 6 (med) | Integer outputs compared via float64; float accepted where int expected | Fixed: exact comparison, float output fails |
| 7 (med) | Dims allowing size 0 broke invalid-input generators | Fixed, tested |
| 8 (med) | Freeze accepted NaN or non-numeric reference outputs | Fixed |
| 9 (med) | Dim expressions and `bench` values not validated against bounds | Fixed |
| 10 (med) | One failing fixed case leaves every task `NO_TIMING` | Not changed in 0.2 (documented; candidate for 0.3) |
| 11 (low) | Boolean contract fields accepted strings | Fixed |
| 12 (low) | List-protocol fuzz reports overstated dtype/layout coverage | Fixed |
| D1 | Order effects and no uncertainty in timings | Done: rounds, rotation, bootstrap, `INSUFFICIENT_EVIDENCE` |
| D2–D3 | Paired measurements; several workloads per size | Deferred (ROADMAP) |
| D4 | No machine-readable decide status | Done: `summary`, `outcome`, `decide --strict` |

### Agent work, as evidence

| Step | Agent | Outcome |
|---|---|---|
| Read-only review of v0.1.0 | Codex | 12 findings and 4 design notes; 10 fixed, 1 partly, 1 deferred, see above |
| Runner, statistics, verdict rules/3, contracts, CI, docs | Claude Code | 123 Python tests (70 from 0.1, one assertion tightened per finding 1) |
| Candidates | — | Unchanged from 0.1: no candidate was rewritten for this run |

### Reproduce (0.2.0)

```powershell
rustbridge --suite loops-v1 --output runs/v02-loops-nd.json decide --candidate rustbridge_nd --protocol ndarray --baseline examples/baselines/numba_loops.py --label rust --examples 1000 --repeats 10 --size 1024x16 --size 16384x64 --markdown runs/v02-loops-nd.md
rustbridge --suite core-v1 --output runs/v02-core-nd.json decide --candidate rustbridge_nd --protocol ndarray --label rust --examples 1000 --repeats 15 --size 1024x16 --size 16384x64 --markdown runs/v02-core-nd.md
rustbridge --suite examples/byof/signal_features.contract.toml --output runs/v02-byof.json decide --candidate signal_features_rs --protocol ndarray --baseline examples/byof/signal_features_numba.py --label rust --examples 1000 --repeats 10 --size 1024x16 --size 16384x64 --markdown runs/v02-byof.md
rustbridge --suite core-v1 --output runs/v02-core-native.json decide --candidate rustbridge_native --protocol list --label rust --examples 1000 --repeats 15 --size 1024x16 --size 16384x64 --markdown runs/v02-core-native.md
```

Defaults used: `--isolation process --timeout 60 --rounds 5 --warmups 3 --cold-runs 1 --min-gain 1.5`. Wall time on
this machine: 7 min (loops), 4 min (core), 7 min (byof), 21 s (starter, rejected before timing).

## 0.1.0 (2026-12-10): first local evaluation, `verdict-rules/2`


All numbers come from one Windows 11 laptop (Intel x86-64, Python 3.13.18, NumPy 2.5.5, Numba 0.68.1,
Rust 1.100.1 `windows-gnu`, release builds), produced by `rustbridge decide` with `verdict-rules/2`
(min gain 1.5x, sizes 1024x16 and 16384x64, medians of 10–15 warm calls), suites `core-v1` and `loops-v1` r2.
Single machine, one run per configuration: treat differences under ~10–20% as noise (see "Noise" below).
Reproduce with the commands at the end; raw reports are written to `runs/` (git-ignored).

### Headline

1. **Generated-input testing finds what fixed cases miss.** The starter's list-based Rust passes 42/42 public cases,
   yet `decide` rejects all 6 tasks: malformed inputs (e.g. a 3-D array where a matrix is expected) raise
   `TypeError` instead of the contracted `ValueError`. Hypothesis shrinks each failure to a one-element example.
2. **A coding agent produced a correct native implementation from a written spec.** Codex wrote `rustbridge_nd`
   (PyO3 + `numpy` crate, 10 tasks) in one session. It passes 83/83 public cases and 1,250 generated examples per
   task (valid inputs in float64/float32/int64 and C/Fortran/strided layouts, plus task-specific invalid inputs),
   with 0 failures. Outputs are bit-identical to the Python reference on 8 of 10 tasks; the other two differ by at
   most 4.4e-15 (standardize) and 4.9e-4 absolute on values near 1e12 (linear_scores), inside contract tolerances.
3. **The verdicts mostly say "don't port to Rust", which is the useful answer.**
   - Loop-heavy Python (`loops-v1`): Rust is 2.7–50x faster than the Python loops, but a plain Numba `@njit`
     version is as fast or faster (Rust runs at 0.73–0.96x Numba's speed). Verdict: `PREFER_NUMBA` for all four tasks
     at both sizes.
   - Already-vectorized NumPy (`core-v1`): zero-copy Rust gains are small and often flip with input size.
     Two `MIGRATE_RUST` (one borderline), one `KEEP_PYTHON`, three `DEPENDS_ON_SIZE`.
4. **The gates caught methodology errors before they became claims.** A single benchmark size made microsecond NumPy
   calls look like 3–5x Rust wins; a Numba baseline that validated inputs with NumPy temporaries handed Rust two
   false `MIGRATE_RUST` verdicts at 1M elements. An independent Codex review then found that the fuzzer never
   generated invalid scalars, window types, over-long DTW inputs or malformed trees, so a wrong candidate could pass.
   All were fixed with regression tests before these final numbers were produced.

### Verdicts: `rustbridge_nd` (Codex), ndarray protocol

#### loops-v1 r2, with the Numba baseline (itself fuzz-gated)

| Task | Rust vs Python @1024x16 | Rust vs Python @16384x64 | Numba ms / Rust ms @16384x64 | Verdict |
|---|---|---|---|---|
| ewma | 50.4x | 27.9x | 3.13 / 3.27 | PREFER_NUMBA |
| dtw_distance | 43.4x | 44.3x | 9.99 / 10.47 | PREFER_NUMBA |
| tree_predict | 17.5x | 19.5x | 8.13 / 11.10 | PREFER_NUMBA |
| rolling_max | 3.0x | 2.7x | 13.78 / 14.38 | PREFER_NUMBA |

#### core-v1 (no Numba baseline: the reference is already vectorized NumPy)

| Task | Rust vs NumPy @1024x16 | Rust vs NumPy @16384x64 | Verdict |
|---|---|---|---|
| standardize | 1.59x | 1.59x | MIGRATE_RUST (borderline: 1.50x in an earlier run) |
| minmax | 1.27x | 1.31x | KEEP_PYTHON |
| row_l2 | 1.05x | 1.82x | DEPENDS_ON_SIZE |
| linear_scores | 0.83x | 3.15x | DEPENDS_ON_SIZE |
| clip_vector | 3.43x | 0.97x | DEPENDS_ON_SIZE |
| moving_average | 5.16x | 2.23x | MIGRATE_RUST |

`moving_average` wins mainly because the reference (`sliding_window_view(...).mean`) recomputes every window;
the gain is algorithmic, and a NumPy `cumsum` rewrite would likely remove most of it. `clip_vector` at 1024
elements is a 7 µs vs 2 µs call: per-call overhead, not throughput.

#### Starter `rustbridge_native` (list protocol)

All six core tasks: `REJECT` on the exception-type contract (valid inputs are numerically fine). Its earlier timing
at 1024x16 was 0.02x–0.24x of NumPy, because converting arrays to Python lists dominates.

### Noise

`standardize` measured 1.50x in one full run and 1.59x in the next, straddling the 1.5x threshold. Single-run verdicts
within ~10% of the threshold should be read as "about even". Repeated runs with confidence intervals are the next
methodology step (see "Next").

### Agent work, as evidence

| Step | Agent | Outcome |
|---|---|---|
| Implement 10 kernels from a spec | Codex | 0 verification failures; 2 compile/lint repair rounds |
| One optimization round after a `PREFER_NUMBA` report | Codex | Rust at 1024x16 before → after: ewma 0.036 → 0.022 ms, dtw 0.894 → 0.570 ms, tree_predict 0.269 → 0.228 ms, rolling_max 0.204 → 0.162 ms; outputs stayed bit-identical; verdicts unchanged (parity with Numba, not a 1.5x lead) |
| Independent read-only review | Codex | 1 high and 3 medium confirmed harness findings (fuzzer coverage, invalid-example defects, baseline gate, mutation snapshot), 1 contract clarification, 1 fairness issue; all addressed |
| Harness, suites, baselines, verdict rules, integration | Claude Code | 52 Python tests |

### What this does and does not show

- On these workloads the decisive question is "Rust or Numba?", not "Rust or Python?", and for single-machine
  numeric loops the measured answer is "same speed". Reasons to still choose Rust (no LLVM JIT at runtime, no Numba
  dependency, cold start, reuse from Rust services, deployment without Python) are real but not measured here.
- Public cases are visible to agents; fuzzing samples a bounded domain (|x| <= 1e6, small shapes); neither proves
  equivalence. Numba timings exclude JIT compilation (warm calls, on-disk cache).
- One machine, `windows-gnu` toolchain, no memory measurements, in-process execution without timeouts.

### Bring-your-own-function run: `examples/byof` (same day)

A user-style suite generated from a contract file (`contract freeze`: 54 cases). Codex wrote the Rust port
(`signal_features_rs`) from the reference and the contract only. RustBridge then checked it independently:
54/54 fixed cases and 1,250 generated inputs per function on both protocols, 0 failures (max error 0 on
detect_peaks and haversine_km, 4.5e-13 on knn_mean_distance). Verdicts with the Numba baseline (ndarray protocol,
median of 10):

| Function | Python ms / Numba ms / Rust ms @1024x16 | Python ms / Numba ms / Rust ms @16384x64 | Verdict |
|---|---|---|---|
| detect_peaks (sequential scan) | 2.57 / 0.052 / 0.080 | 171.5 / 5.20 / 9.99 | PREFER_NUMBA |
| haversine_km (vectorized NumPy) | 0.69 / 0.71 / 0.64 | 109.0 / 47.5 / 62.2 | DEPENDS_ON_SIZE (keep Python, then Numba) |
| knn_mean_distance (O(n^2 d)) | 32.2 / 15.3 / 6.46 | 298.8 / 132.5 / 89.3 | DEPENDS_ON_SIZE (Rust 2.4x Numba, then 1.48x) |

The first run of this comparison said `MIGRATE_RUST` for knn_mean_distance (Rust 3.2x Numba). Reading the kernels
showed why: the Rust candidate selects the k smallest distances in linear time, while the Numba baseline sorted every
row. With the same algorithm in Numba (`np.partition`) the lead fell to 2.4x and 1.48x. Same lesson as the loops
suite: an unfair baseline produces a false migration verdict, and the harness cannot detect that by itself. Baselines
need the same algorithm, not just the same answer.

The Rust crate copies inputs into Rust-owned buffers before releasing the GIL (reported by Codex), which likely
explains part of its gap to Numba on detect_peaks.

### Next (as written for 0.1; items 1 and 2 are done in 0.2.0)

1. Repeated benchmark runs with confidence intervals; treat threshold-straddling results as ties.
2. Measure what favours Rust beyond speed: cold-start time (first call including Numba JIT), memory, binary size.
3. Held-out tasks written after the agent prompt, for the skill ablation (`prompts/04-skill-ablation.md`).
4. Linux CI timings (only once GitHub work is approved).

### Reproduce

```powershell
rustbridge --suite loops-v1 --output runs/final-loops-nd.json decide --candidate rustbridge_nd --protocol ndarray --baseline examples/baselines/numba_loops.py --examples 1000 --repeats 10 --size 1024x16 --size 16384x64 --markdown runs/final-loops-nd.md
rustbridge --suite core-v1 --output runs/final-core-nd.json decide --candidate rustbridge_nd --protocol ndarray --examples 1000 --repeats 15 --size 1024x16 --size 16384x64 --markdown runs/final-core-nd.md
rustbridge --suite core-v1 --output runs/final-core-native.json decide --candidate rustbridge_native --protocol list --examples 1000 --repeats 15 --size 1024x16 --size 16384x64 --markdown runs/final-core-native.md
```
