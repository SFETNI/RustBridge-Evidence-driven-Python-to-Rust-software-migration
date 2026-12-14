//! Serving path of the credit-risk pipeline. Matrices are row-major `&[f64]` with an explicit width.

pub type KernelResult<T> = Result<T, String>;

pub const NUMERIC: usize = 4;
const INCOME: usize = 1;
const CLIP: f64 = 8.0;

fn impute_value(column: usize, value: f64, medians: &[f64]) -> f64 {
    let filled = if value.is_nan() {
        medians[column]
    } else {
        value
    };
    if column == INCOME {
        filled.ln_1p()
    } else {
        filled
    }
}

fn scale_value(value: f64, mean: f64, std: f64) -> f64 {
    let safe = if std > 0.0 { std } else { 1.0 };
    ((value - mean) / safe).clamp(-CLIP, CLIP)
}

fn check_len(name: &str, actual: usize, expected: usize) -> KernelResult<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!("{name} must have length {expected}, got {actual}"))
    }
}

/// Columns to a row-major matrix: missing values become the training median, income goes to a log scale.
pub fn impute(columns: [&[f64]; NUMERIC], medians: &[f64]) -> KernelResult<Vec<f64>> {
    let rows = columns[0].len();
    for column in columns {
        check_len("column", column.len(), rows)?;
    }
    check_len("medians", medians.len(), NUMERIC)?;
    let mut out = Vec::with_capacity(rows * NUMERIC);
    for row in 0..rows {
        for (j, column) in columns.iter().enumerate() {
            out.push(impute_value(j, column[row], medians));
        }
    }
    Ok(out)
}

/// Standardize with the training statistics; a constant training column is only centred.
pub fn scale(numeric: &[f64], mean: &[f64], std: &[f64]) -> KernelResult<Vec<f64>> {
    check_len("std", std.len(), mean.len())?;
    if mean.is_empty() || !numeric.len().is_multiple_of(mean.len()) {
        return Err("numeric must have one column per mean".into());
    }
    let mut out = Vec::with_capacity(numeric.len());
    for row in numeric.chunks_exact(mean.len()) {
        for (j, &value) in row.iter().enumerate() {
            out.push(scale_value(value, mean[j], std[j]));
        }
    }
    Ok(out)
}

fn category_index(value: Option<&str>, known: &[String]) -> Option<usize> {
    value.and_then(|v| known.iter().position(|k| k == v))
}

/// One column per known category; a missing or unseen category is all zeros.
pub fn one_hot(
    region: &[Option<String>],
    employment: &[Option<String>],
    regions: &[String],
    employments: &[String],
) -> KernelResult<Vec<f64>> {
    check_len("employment", employment.len(), region.len())?;
    let width = regions.len() + employments.len();
    let mut out = vec![0.0; region.len() * width];
    for (row, (r, e)) in region.iter().zip(employment).enumerate() {
        if let Some(j) = category_index(r.as_deref(), regions) {
            out[row * width + j] = 1.0;
        }
        if let Some(j) = category_index(e.as_deref(), employments) {
            out[row * width + regions.len() + j] = 1.0;
        }
    }
    Ok(out)
}

/// Boosted trees as flat arrays; `feature < 0` marks a leaf.
pub struct Trees<'a> {
    pub feature: &'a [i64],
    pub threshold: &'a [f64],
    pub left: &'a [i64],
    pub right: &'a [i64],
    pub value: &'a [f64],
    pub roots: &'a [i64],
    pub base: f64,
}

impl Trees<'_> {
    /// Checked once, so walking the trees can neither go out of range nor loop forever.
    pub fn validate(&self, features: usize) -> KernelResult<()> {
        let nodes = self.feature.len();
        check_len("threshold", self.threshold.len(), nodes)?;
        check_len("left", self.left.len(), nodes)?;
        check_len("right", self.right.len(), nodes)?;
        check_len("value", self.value.len(), nodes)?;
        let inside =
            |child: i64, low: usize| usize::try_from(child).is_ok_and(|c| c >= low && c < nodes);
        if !self.roots.iter().all(|&root| inside(root, 0)) {
            return Err("tree root out of range".into());
        }
        for node in 0..nodes {
            if self.feature[node] < 0 {
                continue;
            }
            let known = usize::try_from(self.feature[node]).is_ok_and(|f| f < features);
            if !known || !inside(self.left[node], node + 1) || !inside(self.right[node], node + 1) {
                return Err("malformed tree".into());
            }
        }
        Ok(())
    }

    fn margin(&self, row: &[f64]) -> f64 {
        let mut total = self.base;
        for &root in self.roots {
            let mut node = root as usize;
            while self.feature[node] >= 0 {
                let goes_left = row[self.feature[node] as usize] <= self.threshold[node];
                node = if goes_left {
                    self.left[node]
                } else {
                    self.right[node]
                } as usize;
            }
            total += self.value[node];
        }
        total
    }
}

/// Margin per row, from the scaled numeric columns followed by the one-hot columns.
pub fn score(
    scaled: &[f64],
    categories: &[f64],
    rows: usize,
    trees: &Trees<'_>,
) -> KernelResult<Vec<f64>> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    if !scaled.len().is_multiple_of(rows) || !categories.len().is_multiple_of(rows) {
        return Err("matrices must have the same number of rows".into());
    }
    let (n, c) = (scaled.len() / rows, categories.len() / rows);
    trees.validate(n + c)?;
    let mut row = vec![0.0; n + c];
    let mut out = Vec::with_capacity(rows);
    for i in 0..rows {
        row[..n].copy_from_slice(&scaled[i * n..(i + 1) * n]);
        row[n..].copy_from_slice(&categories[i * c..(i + 1) * c]);
        out.push(trees.margin(&row));
    }
    Ok(out)
}

fn probability_value(margin: f64) -> f64 {
    let e = (-margin.abs()).exp();
    if margin >= 0.0 {
        1.0 / (1.0 + e)
    } else {
        e / (1.0 + e)
    }
}

pub fn probability(margin: &[f64]) -> Vec<f64> {
    margin.iter().map(|&m| probability_value(m)).collect()
}

fn label_value(prob: f64, cutoff: f64) -> i64 {
    i64::from(prob >= cutoff)
}

pub fn label(prob: &[f64], cutoff: f64) -> Vec<i64> {
    prob.iter().map(|&p| label_value(p, cutoff)).collect()
}

/// Everything `fit` learned.
pub struct Model<'a> {
    pub medians: &'a [f64],
    pub mean: &'a [f64],
    pub std: &'a [f64],
    pub regions: &'a [String],
    pub employments: &'a [String],
    pub trees: Trees<'a>,
    pub cutoff: f64,
}

/// The whole serving path, one row at a time with a single reused buffer.
pub fn predict(
    columns: [&[f64]; NUMERIC],
    region: &[Option<String>],
    employment: &[Option<String>],
    model: &Model<'_>,
) -> KernelResult<(Vec<f64>, Vec<i64>)> {
    let rows = columns[0].len();
    for column in columns {
        check_len("column", column.len(), rows)?;
        if column.iter().any(|v| v.is_infinite()) {
            return Err("numeric columns must not contain infinity".into());
        }
    }
    check_len("region", region.len(), rows)?;
    check_len("employment", employment.len(), rows)?;
    if columns[0].iter().any(|v| v.is_nan()) {
        return Err("age is required".into());
    }
    if employment.iter().any(Option::is_none) {
        return Err("employment is required".into());
    }
    for (name, values) in [
        ("medians", model.medians),
        ("mean", model.mean),
        ("std", model.std),
    ] {
        check_len(name, values.len(), NUMERIC)?;
    }
    let width = NUMERIC + model.regions.len() + model.employments.len();
    model.trees.validate(width)?;
    let mut features = vec![0.0; width];
    let mut probs = Vec::with_capacity(rows);
    let mut labels = Vec::with_capacity(rows);
    for row in 0..rows {
        features.fill(0.0);
        for (j, column) in columns.iter().enumerate() {
            let filled = impute_value(j, column[row], model.medians);
            features[j] = scale_value(filled, model.mean[j], model.std[j]);
        }
        if let Some(j) = category_index(region[row].as_deref(), model.regions) {
            features[NUMERIC + j] = 1.0;
        }
        if let Some(j) = category_index(employment[row].as_deref(), model.employments) {
            features[NUMERIC + model.regions.len() + j] = 1.0;
        }
        let p = probability_value(model.trees.margin(&features));
        probs.push(p);
        labels.push(label_value(p, model.cutoff));
    }
    Ok((probs, labels))
}

#[cfg(test)]
mod tests {
    use super::*;

    const STUMP: Trees<'static> = Trees {
        feature: &[0, -1, -1],
        threshold: &[0.5, 0.0, 0.0],
        left: &[1, -1, -1],
        right: &[2, -1, -1],
        value: &[0.0, -1.0, 1.0],
        roots: &[0],
        base: 0.25,
    };

    #[test]
    fn missing_values_use_the_training_median() {
        let nan = [f64::NAN];
        let out = impute([&[30.0], &nan, &nan, &[2.0]], &[40.0, 0.0, 0.5, 1.0]);
        assert_eq!(out, Ok(vec![30.0, 0.0, 0.5, 2.0]));
    }

    #[test]
    fn constant_columns_are_centred_and_outliers_clipped() {
        assert_eq!(
            scale(&[3.0, 1e9], &[1.0, 0.0], &[0.0, 1.0]),
            Ok(vec![2.0, 8.0])
        );
    }

    #[test]
    fn a_value_equal_to_the_threshold_goes_left() {
        assert_eq!(score(&[0.5, 0.6], &[], 2, &STUMP), Ok(vec![-0.75, 1.25]));
    }

    #[test]
    fn probability_is_stable_for_large_margins() {
        assert_eq!(probability(&[-800.0, 0.0, 800.0]), vec![0.0, 0.5, 1.0]);
        assert_eq!(label(&[0.5, 0.4], 0.5), vec![1, 0]);
    }

    #[test]
    fn malformed_trees_are_rejected() {
        let cyclic = Trees {
            left: &[0, -1, -1],
            ..STUMP
        };
        assert!(cyclic.validate(1).is_err());
        assert!(STUMP.validate(0).is_err());
    }
}
