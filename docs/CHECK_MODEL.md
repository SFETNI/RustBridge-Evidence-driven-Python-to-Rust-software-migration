# Does the faster version still give the same predictions?

You trained a classifier with scikit-learn and serve a faster version of it: an ONNX file, a Rust extension, generated code. Comparing
both on held-out data is a good start, but decision trees can disagree on inputs your test set does not contain.

`rustbridge check-model` looks for those inputs. No contract file is needed.

```bash
pip install -e '.[sklearn]'        # plus onnxruntime if the replacement is an .onnx file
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

The exit status is 0 when no difference was found, 1 when predictions change, 2 when the check could not run. `--output report.json` keeps the details.

## Example: a Rust port that looks right

[`examples/model_check/`](../examples/model_check/) trains a small credit model on synthetic data and serves it with Rust. The obvious port uses float64 everywhere:

```text
CHANGED: the two versions disagree on realistic inputs

  your sample rows                              3 of 500 changed
  sample rows with one random change            3 of 1000 changed
  rows aimed at the model's tree splits        24 of 386 changed

Example: sample row 441 with income = 56100.0 (was 23400.0)
  scikit-learn: 1   replacement: 0, probability change 0.122
  Both agree just beside this value: it sits on a tree threshold, and rounding decides.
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
| targeted | for each tree split, a sample row that reaches it, with that column moved to the value nearest the threshold |

Two versions of a tree can only disagree at its splits, and ordinary rows rarely land on most of them. scikit-learn places thresholds halfway between two
training values. Between 3 and 5 that is 4, a perfectly normal input, and then the last digit decides.

Targeted values have the same number of decimals as the column and stay inside the range of your sample. For text columns, the category is switched. If a
column has missing values in your sample, rows with a missing value are added. If the encoder accepts unknown categories, so are rows with one.

A row counts as changed when the label differs (unless two classes are within 2e-5 of each other), a probability moves by more than `--tolerance` (default
0.01), a probability is NaN, or the replacement fails.

## Limits

- **A pass is not a proof**, and a change says nothing about how often it happens in production. The sample line is the closest thing to that.
- Classifiers only. Date columns only ever receive dates from other rows of your sample.
- Targeted rows need trees: decision trees, random forests, extra trees, gradient boosting and histogram gradient boosting (without its own categorical
  support). Other models are compared on the sample and random rows, and the report says so.
- Understood preprocessing: `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`,
  `MaxAbsScaler`. Splits behind anything else are counted as "not targeted" in the report.
- Columns with more than 6 decimals are not targeted.
- Tested with scikit-learn 1.5.2 (pandas 2.3) and 1.10.0 (pandas 3.1).
