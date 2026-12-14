# ADR 0002: check a fitted model without a contract

Date: 2026-12-14. Status: accepted.

## Context

A pipeline contract takes about 110 lines for a small model. A fitted scikit-learn model already says which columns, categories and thresholds matter. When we
compared fitted tree models with converted versions, generated tables from a contract found nothing that a comparison on held-out rows had missed, because
they rarely reach deep tree splits. Rows built to reach each split did: with rules and code fixed before the data was loaded, they found changes
that all dataset rows and 1,000 random rows missed in 9 of 24 model and conversion pairs, and none in 8 equivalent control pairs.

## Decision

1. `rustbridge check-model` takes a fitted classifier, sample rows and a replacement. It needs no contract and reads only the scikit-learn model.
2. scikit-learn is an optional dependency (`[sklearn]`); ONNX Runtime is imported only for `.onnx` files.
3. What the command does not understand is reported, never guessed.
4. Contracts stay for code without a fitted scikit-learn model, for invalid inputs, and for speed verdicts.

## Consequences

The replacement runs in the same process, without the isolation of `verify` and `fuzz`. Regressors, DataFrame models and other libraries' trees are future work.
