# RustBridge

**You trained a scikit-learn classifier and now serve a faster version of it: ONNX, Rust, generated code. Does it still give the same predictions?**

A test set can look perfect and still hide changed predictions. Rounding, or `<` instead of `<=`, changes a decision tree only at its split points, and few test rows land there.
RustBridge reads those points from your model and builds realistic rows around them.

```bash
python -m pip install "rustbridge-ml[onnx]"      # without .onnx files: "rustbridge-ml[sklearn]"
rustbridge check-model model.joblib --replacement model.onnx --data sample.csv
```

```text
Example: sample row 424 with income = 7250.0 (was 10100.0)
  scikit-learn: 0   replacement: 1, probability change 0.039
  Both agree just beside this value, so only this exact value is treated differently. Usual causes: rounding, or `<` instead of `<=`.
```

You need the fitted model, some real rows and the new version: an `.onnx` file, or Python code that calls it. Install it in the environment that has your scikit-learn version. Only use
model files you trust: loading one runs code stored in it.

## From a failure to a lasting test

```bash
rustbridge check-model model.joblib --replacement model.onnx --data sample.csv --save-failures failures.json
rustbridge replay failures.json --replacement repaired.onnx
```

```python
from rustbridge_ml.replay import assert_fixed

def test_saved_failures():
    assert_fixed("failures.json", "model.onnx")
```

The file contains rows from your data, so look at it before you share it.

If you act on a probability, for example from 0.2 upwards, add `--decide-at 0.2`: rows whose decision changes are then reported even when the predicted class stays the same.

## What we saw

We converted 12 tree models, trained on three public tables, to ONNX. Without precautions, all 12 changed some predictions on held-out rows. With the recipe in
[the guide](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/blob/main/docs/CHECK_MODEL.md), we found no change. Three tables are not a survey: please try
yours.

## Also for pipelines and numerical functions

RustBridge tests Rust and Numba versions of [ML pipelines](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/blob/main/docs/PIPELINES.md) and
[numerical functions](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/blob/main/docs/BRING_YOUR_OWN_FUNCTION.md) against your Python, then measures whether the
change was worth it. "Keep Python" is a valid answer.

## Limits

- It gives strong evidence, not a proof. This is a preview.
- `check-model` supports classifiers. Rows aimed at split points need decision trees, forests or gradient boosting from scikit-learn.
- It does not translate code for you.

Tried it on your own model? [Tell us what happened](https://github.com/SFETNI/RustBridge-Evidence-driven-Python-to-Rust-software-migration/issues), good or bad.

**Names:** install `rustbridge-ml`, run `rustbridge`, import `rustbridge_ml`. The package named `rustbridge`, for calling Rust libraries from Python, is a different project.
