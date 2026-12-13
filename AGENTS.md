# RustBridge engineering policy

## Mission
Migrate selected Python scientific/ML components to idiomatic Rust only when the migration has evidence of behavioral fidelity, maintainability and measured benefit. Keep Python as reference, not as an enemy. Hybrid PyO3 integration and retaining Python are valid outcomes.

## Before editing
Read `START_HERE.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, `rules/registry.json` and the relevant skill in `skills/`. Inspect `git status --short` and current tests. Identify the phase and scope. Report blockers rather than invent results.

## Non-negotiable rules
- Never alter `benchmarks/reference.py`, `benchmarks/contracts.json`, `benchmarks/cases.json`, `benchmarks/frozen.sha256.json`, or `scripts/build_fixtures.py` during candidate generation or repair. A corpus revision is a separate maintainer-approved change with version and rationale. Run `rustbridge check-integrity` before and after changes.
- Never weaken acceptance tests, tolerances, contracts, dependency checks, or CI to get a pass. Don't hard-code outputs or inspect case IDs at runtime. The public challenge set is visible; do not claim independent held-out performance.
- Separate agent guidance (skills) from executable evidence. Never claim formal equivalence, security, speedup, or benchmark pass without actual checks.
- Keep generated candidate code isolated from the oracle. No calls back to NumPy/Python reference for purported native implementations. No unauthorized `unsafe`, panics for invalid public inputs, network calls or hidden fallback. Document unavoidable differences and unsupported domains.
- Analyze and test only trusted code. No executing untrusted repositories, disabling sandbox protections, exposing credentials or modifying global configuration. The harness is not a security sandbox. Request approval for new external dependencies or network/toolchain operations if needed.
- Do not publish, push, tag, release, rewrite history, or change user-owned files without explicit approval. Avoid broad refactors.
- Preserve user changes. Write implementation and tests with clear types and concise explanations for non-obvious decisions; no gratuitous comments.

## Workflow
Inventory -> contract review -> migration strategy -> implementation -> compile -> static checks -> frozen parity -> benchmark -> human decision. Use the smallest reproducible failure to repair. Maximum 3 repair attempts per task without a new plan; record each attempt. Stop and mark blocked when correctness cannot be established.

## Commands
```bash
python -m pytest -q
rustbridge check-integrity
cargo test --manifest-path examples/native/Cargo.toml --no-default-features
cargo fmt --manifest-path examples/native/Cargo.toml -- --check
cargo clippy --manifest-path examples/native/Cargo.toml --no-default-features --all-targets -- -D warnings
(cd examples/native && maturin develop --release)
rustbridge verify --candidate rustbridge_native
rustbridge --output runs/native-benchmark.json bench --candidate rustbridge_native
```
Run applicable commands and report actual exit codes, failed cases, and files changed. Do not report skipped checks as passed. Prefer `--output` reports in `runs/`.

## Review checklist
Correctness (shape, axes, dtype contract, error behavior, input mutation), idiomatic ownership, dependency/license provenance, deterministic behavior, performance methodology, test independence, limitations and reproducibility. Check that copied skills remain synchronized (`python scripts/sync_skills.py --check`).

## Scope
Current phase: 0.3.0, numerical Python and ML serving pipelines (verification, fuzzing, process isolation, verdicts with intervals, bring-your-own-function and pipeline contracts are in place; see `docs/ROADMAP.md` and `docs/adr/`). General application migration is out of scope. No LLM orchestration, network service, RAG, vector database, multi-agent framework, zero-copy promise, general transpilation, or full ML framework migration until a separate reviewed proposal.
