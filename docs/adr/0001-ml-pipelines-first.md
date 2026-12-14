# ADR 0001: numerical and ML pipelines first

Date: 2026-12-13. Status: accepted.

## Context

Checking one function on random arguments is a solved problem. ML serving code breaks in other places: values that were fitted in
training, missing and unseen data, float32, and steps that are each within tolerance but change the final prediction together.
Generic generated arguments rarely reach that code, because trees, scaler statistics and category lists only make sense together.

## Decision

1. RustBridge specializes in numerical Python and ML serving pipelines: contracts with fitted state, missing values, categories,
   array types, tolerances per step and end to end, and a verdict that includes "use Numba" and "keep Python".
2. Training stays in Python.
3. General application migration, agent orchestration, web services and other source languages are out of scope.

## Consequences

Pipeline suites reuse the existing engine (`verify`, `fuzz`, `bench`, `decide`), so there is one set of rules to maintain. Text
crosses as Python lists; dates, nullable integers and Polars or Arrow columns are future work.
