# Does the faster version still give the same predictions?

You trained a classifier with scikit-learn and serve a faster version of it: an ONNX file, a Rust extension, generated code. Comparing
both on held-out data is a good start, but decision trees can disagree on inputs your test set does not contain.

`rustbridge check-model` looks for those inputs. No contract file is needed.

```bash
pip install -e '.[onnx]'           # in a copy of this repository; without .onnx files, '.[sklearn]' is enough
rustbridge check-model model.joblib --replacement model.onnx --data sample.csv
```

- **`model.joblib`**: the fitted classifier or `Pipeline`, saved with joblib. Loading it runs code stored in the file, so only use files you trust, with
  the scikit-learn version that saved them.
- **`--replacement`**: an `.onnx` file, or a `.py` file or module that defines `predict_proba(X)`, `predict(X)` or both. It runs in the same process.
- **`--data`**: a few hundred to a few thousand real rows: `.csv` with a header, `.npy`, or a DataFrame or array saved as `.joblib`.

**Models fitted on a pandas DataFrame** find their columns by name, so other columns, such as the target, are ignored. pandas reads the CSV, and the replacement
receives a DataFrame with the same column types as your sample. If the types differ from training (a `category` column, for instance), save the DataFrame as `.joblib`.

**Models fitted on a NumPy array** need the same columns in the same order. Use `--drop target` to leave out CSV columns the model does not take. Empty cells in
a numeric column are missing values.

Sample rows in the report are counted from 0.

The exit status is 0 when no difference was found, 1 when predictions change, 2 when the check could not run. `--output report.json` keeps the details.

## Example: a Rust port that looks right

[`examples/model_check/`](../examples/model_check/) trains a small credit model on synthetic data and serves it with Rust. The obvious port uses float64 everywhere:

```text
CHANGED: the two versions disagree on realistic inputs

  your sample rows                              3 of 500 changed
  sample rows with one random change            3 of 1000 changed
  rows aimed at the model's tree splits        24 of 386 changed

Example: sample row 424 with income = 7250.0 (was 10100.0)
  scikit-learn: 0   replacement: 1, probability change 0.039
  Both agree just beside this value, so only this exact value is treated differently. Usual causes: rounding, or `<` instead of `<=`.
```

scikit-learn's trees compare float32 values. [`rust_version.py`](../examples/model_check/rust_version.py) rounds the same way, and no difference is found.

```bash
python examples/model_check/train.py
(cd examples/pipelines/credit_risk/native && maturin develop --release)
rustbridge check-model examples/model_check/model.joblib --data examples/model_check/sample.csv --replacement examples/model_check/rust_version_float64.py
rustbridge check-model examples/model_check/model.joblib --data examples/model_check/sample.csv --replacement examples/model_check/rust_version.py
```

## How it chooses inputs

| Rows | What they are |
| --- | --- |
| your sample | as supplied |
| random | 1,000 sample rows with one value replaced by another value of the same column |
| targeted | for each tree split, up to 2,500, a sample row that reaches it, with that column moved to the value nearest the threshold |

Rounding or a wrong comparison changes a tree's answer only at its splits, and ordinary rows rarely land on most of them. scikit-learn places thresholds halfway
between two training values. Between 3 and 5 that is 4, a perfectly normal input, and then the last digit decides. Other mistakes, such as a wrong leaf value,
change whole groups of rows; the sample and random rows are there for those.

Targeted values have the same number of decimals as the column and stay inside the range of your sample. For text columns, the category is switched. If a
column has missing values in your sample, rows with a missing value are added. If the encoder accepts unknown categories, so are rows with one.

If a model has more than 2,500 splits that can be tested, 2,500 are drawn at random. The report says how many were left out; `--seed` draws others.

Arrays and DataFrames reach the replacement with the number types of your sample. A CSV has no types: for a model fitted on an array, its numbers are read
as float64, so use a `.npy` file to test whole-number arrays.

A row counts as changed when the label differs (unless that class is within 2e-5 of the most likely one), a probability moves by more than `--tolerance` (default
0.01), a probability is NaN, or the replacement fails.

## When predictions change

The changes we have seen so far come from number precision. scikit-learn prepares numbers in float64, then its trees compare float32 values. A faster version has to do the same.

**Rust or other code:** prepare the numbers in float64, round the result to float32, then walk the trees with the float64 thresholds. See
[`rust_version.py`](../examples/model_check/rust_version.py).

**ONNX:** give numbers to the graph in double precision and round just before the trees. Train the pipeline with these steps:

```python
from skl2onnx import to_onnx
from skl2onnx.common.data_types import DoubleTensorType, StringTensorType
from skl2onnx.sklapi import CastTransformer

numeric = make_pipeline(StandardScaler(), CastTransformer(dtype=np.float32), SimpleImputer(strategy="median"))
text = OneHotEncoder(handle_unknown="ignore")
model = make_pipeline(ColumnTransformer([("n", numeric, numbers), ("t", text, texts)]), RandomForestClassifier()).fit(X, y)

types = [(c, DoubleTensorType([None, 1]) if c in numbers else StringTensorType([None, 1])) for c in X.columns]
onnx_model = to_onnx(model, initial_types=types)
```

The imputer comes last because ONNX Runtime cannot fill missing values in double precision. The trained model now contains a step from `skl2onnx`, so
`skl2onnx` must be installed wherever you load it. Then run the check again.

### What we saw on three public tables

Titanic, German credit and bank marketing from OpenML; a decision tree, random forest, gradient boosting and histogram gradient boosting on each; held-out rows
as the sample. At most 2,500 splits per model are tested, which is only part of the larger forests and histogram gradient boosting models. The table counts the
models for which `check-model` found a change:

| Conversion to ONNX | Changes in the held-out rows | Changes in the targeted rows |
| --- | ---: | ---: |
| float32 inputs, no precautions | 12 of 12 | 12 of 12 |
| float32 inputs with the casts described in the sklearn-onnx documentation | 0 of 12 | 4 of 12 (all Titanic) |
| double inputs, as above | 0 of 12 | 0 of 12 |

Logistic regression never changed. With float32 inputs, a fare such as 23.35 is already rounded before the graph starts, so casts inside the graph cannot repair it.
These counts say nothing about other data or versions (here scikit-learn 1.10.0, skl2onnx 1.21.0, ONNX Runtime 1.32.0).
Reproduce them with `python examples/model_check/public_datasets.py`; the large random forest takes a few minutes.

## If you act on a probability

Many applications do not use the predicted class. They act when a probability reaches a limit, for example "review the case from 0.2 upwards". A change from 0.199 to
0.201 is within the default tolerance and keeps the same class, but it changes that decision. Give the limit to check for it:

```bash
rustbridge check-model model.joblib --replacement model.onnx --data sample.csv --decide-at 0.2 --positive-class yes
```

- Rows whose decision changes are then reported too, first in the list, and counted on their own line. The other rules stay the same.
- The decision is "at or above the limit". With two classes, `--positive-class` can be left out and means the second one in `classes_`.
- Targeted rows start from the sample rows nearest to the limit, where a small change is enough.
- **Choose a limit that no probability hits exactly.** A forest of 10 trees often gives exactly 0.2, and then the last digit decides. Rows where both versions are within
  2e-5 of the limit are not counted as changed; the report says how many rows lie on it. A limit of 0.25 avoids this for that forest.
- The replacement must return probabilities. `--save-failures` keeps the limit, and `replay` applies it.

## Keep a failure as a test

Add `--save-failures` to write the failing rows to a file, repair your version, then try the same rows again:

```bash
rustbridge check-model model.joblib --replacement model.onnx --data sample.csv --save-failures failures.json
rustbridge replay failures.json --replacement repaired.onnx
```

The exit status of `replay` is 0 when every saved row now gives the scikit-learn answer, 1 when one still differs, 2 when it could not run.

To stop the same error from coming back, keep the file in your project and add a test:

```python
from rustbridge_ml.replay import assert_fixed

def test_saved_failures():
    assert_fixed("failures.json", "model.onnx")
```

- **The file contains rows from your data.** Nothing is saved unless you ask. Look at the file before you share or commit it.
- It holds up to 10 examples from each group of rows, with their exact values, the scikit-learn answers, the tolerance and the versions used. Replaying it needs
  neither scikit-learn nor the model, only pandas if the model was fitted on a DataFrame, and ONNX Runtime for an `.onnx` file.
- After retraining, the saved answers are out of date. Add `--model model.joblib`, or pass the model as the third argument of `assert_fixed`: it is refused if it
  no longer gives the saved answers.
- Every row is sent again alone before it is saved. A failure that only happens inside a larger batch is counted, but not saved.
- Replaying old failures does not look for new ones, so run `check-model` again after a repair.

## Limits

- **A pass is not a proof**, and a change says nothing about how often it happens in production. The sample line is the closest thing to that.
- Classifiers only. Date columns only ever receive dates from other rows of your sample.
- Targeted rows need trees: decision trees, random forests, extra trees, gradient boosting and histogram gradient boosting (without its own categorical
  support). Other models are compared on the sample and random rows, and the report says so.
- Understood preprocessing: `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`,
  `MaxAbsScaler`. Splits behind anything else are counted as "not targeted" in the report.
- Columns with more than 6 decimals are not targeted.
- Tested with scikit-learn 1.5.2 (pandas 2.3) and 1.10.0 (pandas 3.1).
