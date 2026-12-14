---
name: migration-decision
description: "Decide whether a verified Rust candidate should replace Python, using rustbridge decide (fixed cases + property-based fuzzing + parity-gated benchmark vs NumPy/Numba). Use before recommending or reporting any migration."
---

# Migration Decision

1. Build the candidate in release mode and confirm `rustbridge --suite <suite> verify --candidate <module>` passes. Never edit frozen suites (`rustbridge --suite <suite> check-integrity`).
2. Fuzz before timing: `rustbridge --suite <suite> fuzz --candidate <module> --protocol ndarray --examples 500`. A failure comes with a shrunk counterexample: reproduce it in a Rust unit test, fix the implementation, not the contract.
3. Decide with baselines: `rustbridge --suite <suite> --output runs/decision.json decide --candidate <module> --protocol ndarray --baseline examples/baselines/numba_loops.py --markdown runs/decision.md`. Use `--protocol list` only for list-based candidates.
4. Report the verdict exactly as produced (`REJECT`, `KEEP_PYTHON`, `PREFER_<baseline>`, `MIGRATE_<candidate>`, `INSUFFICIENT_EVIDENCE`, `DEPENDS_ON_SIZE`) with its reason, the 95% intervals, timing environment and the rules version (`verdict-rules/4`). KEEP_PYTHON, PREFER_NUMBA and INSUFFICIENT_EVIDENCE are successful outcomes, not failures to hide; for INSUFFICIENT_EVIDENCE say "about even", or rerun with more `--rounds`, never pick the favourable run.
5. Keep the default `--isolation process`: a crash or hang in the candidate becomes a REJECT with a reason instead of taking the harness down. Report cold start and peak memory alongside warm timings when they differ materially.
6. Do not change `--min-gain`, example budgets or tolerances to flip a verdict. Say that fixed cases are public and fuzzing samples a bounded domain; neither proves equivalence.

Use repository-root-relative paths. Follow AGENTS.md and the phase gates.
