# Migrating an ML pipeline

`rustbridge` can check a whole preprocessing and inference pipeline, not only single functions. Training stays in Python; the
serving path (imputation, scaling, encoding, model, threshold) is what a port replaces. The worked example is
[`examples/pipelines/credit_risk/`](../examples/pipelines/credit_risk/): mixed columns, missing values, unseen categories and
boosted trees, with a Rust port and a Numba baseline.

If your model is a fitted scikit-learn classifier, try [`rustbridge check-model`](CHECK_MODEL.md) first: it needs no contract.

## Why a pipeline needs its own contract

Testing each function on random arguments is not enough for ML code:

- **Arguments belong together.** Trees, scaler means and category lists come from one `fit`. Random lists for them are rejected
  by the first length check, and the numeric code is never reached.
- **Typical bugs hide in the state.** Using the batch's mean instead of the fitted one gives plausible numbers.
- **Errors add up.** Each step can be within tolerance while the final label flips.

## Write the contract

`NAME.pipeline.toml` next to the reference, a Python file with a `fit(table) -> dict` function and one function per serving step:

```toml
[pipeline]
name = "credit-risk"
reference = "credit_risk.py"
fit = "fit"                  # run on the reference only, never migrated
row_independent = true       # a row's result must not depend on the rest of the batch
validates_inputs = true      # the entry raises ValueError on malformed tables

[columns.income]
kind = "float"               # float, int or category
min = 0.0
max = 1e7
missing = true               # NaN; None for a category

[columns.region]
kind = "category"
values = ["south", "north"]  # categories that training can see
unseen = true                # serving tables may contain others

[columns.defaulted]
kind = "int"
min = 0
max = 1
role = "target"              # passed to fit only

[[steps]]
name = "scale"                                  # function name
args = ["numeric", "state.mean", "state.std"]   # columns, earlier outputs, or keys of fit's dict
outputs = ["scaled"]
dtypes = ["float64"]         # optional: float64, float32, int64, int32, bool or text
atol = 1e-12
rtol = 1e-12

[result]
outputs = ["prob", "default"]
atol = 1e-9
rtol = 1e-9
entry = "predict"            # optional: one fused function, raw columns to result
```

Then use the usual commands; pipeline suites pass real NumPy arrays by default:

```bash
rustbridge contract freeze credit_risk.pipeline.toml
rustbridge --suite credit_risk.pipeline.toml verify --candidate credit_risk_rs
rustbridge --suite credit_risk.pipeline.toml fuzz   --candidate credit_risk_rs --examples 500
rustbridge --suite credit_risk.pipeline.toml decide --candidate credit_risk_rs --baseline credit_risk_numba.py --size 1x1 --size 10000x1
```

## What is tested

| Task | What it runs |
| --- | --- |
| each step | the candidate's step, on values that reach that step in the reference pipeline |
| `chain` | the candidate's own steps composed, so small errors can add up |
| the entry | the fused call, plus malformed tables: different column lengths, infinity, missing values where none are allowed |

`freeze` first checks the reference itself: steps and entry agree, a row scored alone gives the same result as in a batch (train/serve
skew), outputs stay inside the contract. It refuses to freeze otherwise.

Inputs come from a fixed set of models (`fitted_models`, default 24) fitted on generated training tables, including narrow and
constant columns. Serving tables include missing and unseen values, near-miss categories (case, spaces, accents), columns far from
their training range, integers that repeat training values, all-missing columns and one-row batches. Some step inputs are set equal to fitted values or just beside them, where `<` and
`<=`, or float32 and float64, differ. Arrays come in C, Fortran, strided and read-only layouts.

Integers are always compared exactly. `allow_nan = true` accepts NaN in an output, at exactly the same positions.

## When every step passes but `chain` fails

A tree model often takes its thresholds from training values, and a new row can repeat one (the same age, the same count). Then the
last digit decides the branch. In the credit-risk example, replacing `(x - mean) / std` by `(x - mean) * (1 / std)` stays within
1e-12 in every step, yet over 40 fitted models it changed the predicted probability of 4.3% of the rows and the label of 0.8%. This model is
an extreme case, as all its thresholds are training values. Libraries that place thresholds halfway between training values are exposed too when a column
holds whole numbers or few decimals: halfway between 3 and 5 is 4.

`fuzz` reports this with a note. Keep the reference's formula in the steps before the model, or loosen `[result]` if the change is
acceptable for your use.

## Limits

- The reference must be a Python file with plain functions; state values must be finite numbers, arrays or lists of strings.
- Text columns cross as lists of `str | None`. Dates and nullable integers are not supported yet.
- Malformed tables are tested on the entry only, not on each step.
- A step is tested on values the pipeline can produce. If other code calls that step directly with other values, write a function
  contract for it ([BRING_YOUR_OWN_FUNCTION.md](BRING_YOUR_OWN_FUNCTION.md)).
