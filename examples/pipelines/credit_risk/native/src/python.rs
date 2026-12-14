use numpy::ndarray::{Ix1, Ix2};
use numpy::{AllowTypeChange, PyArray1, PyArray2, PyArrayLikeDyn, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::kernels::{self, Model, Trees};

type Any<'a, 'py> = &'a Bound<'py, PyAny>;
type Matrix<'py> = Bound<'py, PyArray2<f64>>;
type Text = Vec<Option<String>>;

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn floats(value: Any<'_, '_>) -> PyResult<Vec<f64>> {
    let array: PyArrayLikeDyn<'_, f64, AllowTypeChange> = value.extract().map_err(value_error)?;
    let view = array
        .as_array()
        .into_dimensionality::<Ix1>()
        .map_err(value_error)?;
    Ok(view.iter().copied().collect())
}

fn integers(value: Any<'_, '_>) -> PyResult<Vec<i64>> {
    let array: PyArrayLikeDyn<'_, i64, AllowTypeChange> = value.extract().map_err(value_error)?;
    let view = array
        .as_array()
        .into_dimensionality::<Ix1>()
        .map_err(value_error)?;
    Ok(view.iter().copied().collect())
}

fn matrix(value: Any<'_, '_>) -> PyResult<(Vec<f64>, usize, usize)> {
    let array: PyArrayLikeDyn<'_, f64, AllowTypeChange> = value.extract().map_err(value_error)?;
    let view = array
        .as_array()
        .into_dimensionality::<Ix2>()
        .map_err(value_error)?;
    let (rows, cols) = view.dim();
    Ok((view.iter().copied().collect(), rows, cols))
}

fn to_matrix(py: Python<'_>, data: Vec<f64>, rows: usize, cols: usize) -> PyResult<Matrix<'_>> {
    PyArray1::from_vec(py, data)
        .reshape([rows, cols])
        .map_err(value_error)
}

#[pyfunction]
fn impute<'py>(
    py: Python<'py>,
    age: Any<'_, 'py>,
    income: Any<'_, 'py>,
    utilization: Any<'_, 'py>,
    late_payments: Any<'_, 'py>,
    medians: Any<'_, 'py>,
) -> PyResult<Matrix<'py>> {
    let columns = [
        floats(age)?,
        floats(income)?,
        floats(utilization)?,
        floats(late_payments)?,
    ];
    let out = kernels::impute(columns.each_ref().map(Vec::as_slice), &floats(medians)?)
        .map_err(value_error)?;
    to_matrix(py, out, columns[0].len(), kernels::NUMERIC)
}

#[pyfunction]
fn scale<'py>(
    py: Python<'py>,
    numeric: Any<'_, 'py>,
    mean: Any<'_, 'py>,
    std: Any<'_, 'py>,
) -> PyResult<Matrix<'py>> {
    let (data, rows, cols) = matrix(numeric)?;
    let mean = floats(mean)?;
    if cols != mean.len() {
        return Err(value_error("numeric must have one column per mean"));
    }
    let out = kernels::scale(&data, &mean, &floats(std)?).map_err(value_error)?;
    to_matrix(py, out, rows, cols)
}

#[pyfunction]
fn one_hot(
    py: Python<'_>,
    region: Text,
    employment: Text,
    regions: Vec<String>,
    employments: Vec<String>,
) -> PyResult<Matrix<'_>> {
    let out =
        kernels::one_hot(&region, &employment, &regions, &employments).map_err(value_error)?;
    to_matrix(py, out, region.len(), regions.len() + employments.len())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)] // the pipeline's flat Python signature
fn score<'py>(
    py: Python<'py>,
    scaled: Any<'_, 'py>,
    categories: Any<'_, 'py>,
    feature: Any<'_, 'py>,
    threshold: Any<'_, 'py>,
    left: Any<'_, 'py>,
    right: Any<'_, 'py>,
    value: Any<'_, 'py>,
    roots: Any<'_, 'py>,
    base: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (scaled, rows, _) = matrix(scaled)?;
    let (categories, category_rows, _) = matrix(categories)?;
    if rows != category_rows {
        return Err(value_error("matrices must have the same number of rows"));
    }
    let trees = Trees {
        feature: &integers(feature)?,
        threshold: &floats(threshold)?,
        left: &integers(left)?,
        right: &integers(right)?,
        value: &floats(value)?,
        roots: &integers(roots)?,
        base,
    };
    let out = kernels::score(&scaled, &categories, rows, &trees).map_err(value_error)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn probability<'py>(py: Python<'py>, margin: Any<'_, 'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(PyArray1::from_vec(
        py,
        kernels::probability(&floats(margin)?),
    ))
}

#[pyfunction]
fn label<'py>(
    py: Python<'py>,
    prob: Any<'_, 'py>,
    cutoff: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    Ok(PyArray1::from_vec(
        py,
        kernels::label(&floats(prob)?, cutoff),
    ))
}

type Prediction<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);

#[pyfunction]
#[allow(clippy::too_many_arguments)] // the pipeline's flat Python signature
fn predict<'py>(
    py: Python<'py>,
    age: Any<'_, 'py>,
    income: Any<'_, 'py>,
    utilization: Any<'_, 'py>,
    late_payments: Any<'_, 'py>,
    region: Text,
    employment: Text,
    medians: Any<'_, 'py>,
    mean: Any<'_, 'py>,
    std: Any<'_, 'py>,
    regions: Vec<String>,
    employments: Vec<String>,
    feature: Any<'_, 'py>,
    threshold: Any<'_, 'py>,
    left: Any<'_, 'py>,
    right: Any<'_, 'py>,
    value: Any<'_, 'py>,
    roots: Any<'_, 'py>,
    base: f64,
    cutoff: f64,
) -> PyResult<Prediction<'py>> {
    let columns = [
        floats(age)?,
        floats(income)?,
        floats(utilization)?,
        floats(late_payments)?,
    ];
    let model = Model {
        medians: &floats(medians)?,
        mean: &floats(mean)?,
        std: &floats(std)?,
        regions: &regions,
        employments: &employments,
        trees: Trees {
            feature: &integers(feature)?,
            threshold: &floats(threshold)?,
            left: &integers(left)?,
            right: &integers(right)?,
            value: &floats(value)?,
            roots: &integers(roots)?,
            base,
        },
        cutoff,
    };
    let (probs, labels) = py
        .detach(|| {
            let columns = columns.each_ref().map(Vec::as_slice);
            kernels::predict(columns, &region, &employment, &model)
        })
        .map_err(value_error)?;
    Ok((
        PyArray1::from_vec(py, probs),
        PyArray1::from_vec(py, labels),
    ))
}

#[pymodule]
fn credit_risk_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(impute, module)?)?;
    module.add_function(wrap_pyfunction!(scale, module)?)?;
    module.add_function(wrap_pyfunction!(one_hot, module)?)?;
    module.add_function(wrap_pyfunction!(score, module)?)?;
    module.add_function(wrap_pyfunction!(probability, module)?)?;
    module.add_function(wrap_pyfunction!(label, module)?)?;
    module.add_function(wrap_pyfunction!(predict, module)?)?;
    Ok(())
}
