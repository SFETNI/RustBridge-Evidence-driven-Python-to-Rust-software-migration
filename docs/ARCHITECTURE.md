# Architecture and interfaces

## Layers

| Layer | Current implementation | Planned evolution |
|---|---|---|
| Inventory | `src/rustbridge_ml/analyze.py` static AST | Import graph, type inference, profiles, eligibility scoring |
| Contracts | `benchmarks/contracts.json`, `schemas/migration-plan.schema.json` | Explicit shapes, dtypes, mutation, errors, dependency versions, abstention |
| Knowledge | `skills/`, `mappings/`, `rules/` | Versioned API references, semantic risk notes, skill evaluation |
| Candidate | `examples/native/` | Isolated workspaces, safe ndarray/rust-numpy bridge, targeted templates |
| Verification | `eval.py`, `fuzz.py`, `integrity.py`, `runner.py`, `worker.py` (worker processes with per-call timeouts, 0.2.0) | Hidden cases, sandbox/container |
| Timing | `eval.py`, `stats.py` (fresh-process rounds, bootstrap intervals, cold start, peak memory, 0.2.0) | Kernel vs end-to-end latency, workload matrices |
| Reporting | JSON files via `--output` | Typed run manifests, provenance, migration decisions, comparative dashboards |

## Boundaries

- `rustbridge analyze` parses source without importing it. It is heuristic and misses dynamic behavior. Do not infer safety from a lack of flags.
- Candidates and baselines run in worker processes (`python -m rustbridge_ml.worker`, default `--isolation process`): a crash, abort or hang becomes a reported failure. The Python reference, the oracle, runs in the harness process for verification and fuzzing, and in worker processes like every other implementation for timing. Workers have the same rights as the harness: isolation is about robustness, not security.
- `rustbridge verify --candidate <module>` imports a trusted local module. The callable names match task IDs. Argument data are JSON lists/scalars. Return lists, arrays or numeric sequences with matching shape; only the declared selected `ValueError` cases are checked. PyO3 conversion errors outside the list protocol are not guaranteed equivalent. Float precision uses task tolerance; dtype and signed-zero bit-level parity are not claimed.
- The reference is loaded from a repository root; the CLI intentionally operates as a development tool, not a self-contained wheel with corpus data. Pass `--root /path/to/repo` if running from elsewhere.
- Reference inputs are bounded; pathological ill-conditioned or very small values, cancellation, floating-point reductions, NaN and infinity handling require more detailed contracts and stress tests. Identical constant columns become exactly zero.
- The native example uses safe `Vec`/slice kernels and copies lists at the Python boundary. It is intentionally not an optimized ndarray implementation. Build the simpler version first; measure and improve before adopting rust-numpy or parallelism.
- The corpus hash detects accidental edits only; it is not a signature, security boundary, or proof against a malicious contributor who changes the manifest too. Anchor it to a reviewed commit and use protected CI externally for research.
- No autonomous LLM provider calls, no credentials. Codex/Claude write and review candidate code in your local checkout. The harness stays model-independent.

## Future interface

A run should produce `migration_plan.json`, `contract.json`, `candidate/`, `verification.json`, `benchmark.json`, `run_manifest.json` and `decision.md`. Use `schemas/migration-plan.schema.json` for future plan generation. Do not introduce a workflow engine until the basic CLI interfaces and error classifications are stable.
