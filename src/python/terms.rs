//! Term tuples from Python → typed `TermSpec`s.
//!
//! Python boundary: `terms` is a list of `(col, basis_name, k, pc)` tuples
//! (k ignored for `bs="re"`; `pc` optional, univariate CR bases only). The string `basis_name` is converted to the
//! typed `TermSpec` enum at this FFI boundary and never leaks into the Rust
//! core — matches the project rule "strings ok at the Python FFI only".

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::Bound;

use crate::design::{MarginKind, TermSpec};

use super::map_err;

/// mgcv's `s(x, pc=)` value, the optional 4th element of a univariate
/// term tuple. Absent (or `None`) leaves the smooth centred.
fn point_constraint(tup: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Option<f64>> {
    if tup.len() < 4 {
        return Ok(None);
    }
    tup.get_item(3)?.extract()
}

/// mgcv's numeric `s(x, by=)` column, the optional 5th element of a
/// univariate term tuple. Absent (or `None`) means no by-variable.
fn by_column(tup: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Option<usize>> {
    if tup.len() < 5 {
        return Ok(None);
    }
    tup.get_item(4)?.extract()
}

/// mgcv's numeric `te(.., by=)` column, the optional 4th element of a
/// `(cols, "te", k, by)` tuple.
fn tensor_by_column(tup: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Option<usize>> {
    if tup.len() < 4 {
        return Ok(None);
    }
    tup.get_item(3)?.extract()
}

fn parse_shape(s: &str) -> PyResult<crate::design::Shape> {
    match s {
        "increasing" => Ok(crate::design::Shape::Increasing),
        "decreasing" => Ok(crate::design::Shape::Decreasing),
        other => Err(PyValueError::new_err(format!(
            "shape must be 'increasing' or 'decreasing'; got {other:?}"
        ))),
    }
}

/// The engine's own check of a response and its weights, for callers that use
/// them before the fit does. Returns whether all of `x` is finite; if not,
/// [`check_columns`] says whether a column that matters is to blame.
#[pyfunction]
#[pyo3(signature = (x, y, weights=None))]
pub(super) fn check_response(
    x: PyReadonlyArray2<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    weights: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<bool> {
    let x = x.as_array();
    let weights = weights.as_ref().map(|w| w.as_array());
    crate::input::check_response(x.nrows(), y.as_array(), weights).map_err(map_err)?;
    Ok(crate::input::all_finite(&x))
}

/// The engine's own check of the columns that `terms` read, calling them by
/// name.
#[pyfunction]
pub(super) fn check_columns(
    x: PyReadonlyArray2<'_, f64>,
    terms: &Bound<'_, pyo3::types::PyList>,
    names: Vec<String>,
) -> PyResult<()> {
    let terms = build_term_specs(terms)?;
    let cols = terms.iter().flat_map(TermSpec::cols);
    crate::input::check_columns(x.as_array(), cols, |c| format!("column {:?}", names[c]))
        .map_err(map_err)
}

/// mgcv's default `k` for a thin-plate term of `n_cols` columns.
#[pyfunction]
pub(super) fn thin_plate_default_k(n_cols: usize) -> usize {
    crate::basis::thin_plate::default_k(n_cols)
}

pub(super) fn build_term_specs(terms: &Bound<'_, pyo3::types::PyList>) -> PyResult<Vec<TermSpec>> {
    let mut out: Vec<TermSpec> = Vec::with_capacity(terms.len());
    for (j, item) in terms.iter().enumerate() {
        let tup: &Bound<'_, pyo3::types::PyTuple> =
            item.cast::<pyo3::types::PyTuple>().map_err(|_| {
                PyValueError::new_err(format!(
                    "fit_additive: term {j} must be a tuple; got {item:?}"
                ))
            })?;
        if tup.len() < 2 {
            return Err(PyValueError::new_err(format!(
                "fit_additive: term {j} tuple must have at least 2 elements"
            )));
        }
        // Tensor terms use a sentinel basis name "te" with a 2-tuple of
        // columns, (optionally) a 2-tuple of k values and a by column:
        //   (cols_tuple, "te", k_tuple, by)
        // where cols_tuple = (col_a, col_b) and k_tuple = (k_a, k_b).
        let first = tup.get_item(0)?;
        let basis: String = tup.get_item(1)?.extract()?;
        let term = if basis == "tp" {
            // (cols_tuple, "tp", k)
            let cols_tup: &Bound<'_, pyo3::types::PyTuple> =
                first.cast::<pyo3::types::PyTuple>().map_err(|_| {
                    PyValueError::new_err(format!(
                        "fit_additive: tps term {j} first element must be a tuple of column indices"
                    ))
                })?;
            let mut cols: Vec<usize> = Vec::with_capacity(cols_tup.len());
            for ci in 0..cols_tup.len() {
                cols.push(cols_tup.get_item(ci)?.extract()?);
            }
            let k: usize = tup.get_item(2)?.extract()?;
            TermSpec::Tps { cols, k }
        } else if basis == "te_multi" || basis == "ti" {
            // N-margin te(...) / ti(...): (cols_tuple, "te_multi"|"ti", k_tuple)
            // where cols_tuple has length D >= 2 and k_tuple has the same
            // length (one marginal basis dim per margin).
            let cols_tup: &Bound<'_, pyo3::types::PyTuple> =
                first.cast::<pyo3::types::PyTuple>().map_err(|_| {
                    PyValueError::new_err(format!(
                        "fit_additive: term {j} first element must be a tuple of column indices"
                    ))
                })?;
            if cols_tup.len() < 2 {
                return Err(PyValueError::new_err(format!(
                    "fit_additive: term {j} cols tuple must have at least 2 elements"
                )));
            }
            let mut cols: Vec<usize> = Vec::with_capacity(cols_tup.len());
            for ci in 0..cols_tup.len() {
                cols.push(cols_tup.get_item(ci)?.extract()?);
            }
            let k: Vec<usize> = if tup.len() >= 3 {
                let k_item = tup.get_item(2)?;
                let k_tup = k_item.cast::<pyo3::types::PyTuple>().map_err(|_| {
                    PyValueError::new_err(format!(
                        "fit_additive: term {j} k must be a tuple of marginal basis dims"
                    ))
                })?;
                if k_tup.len() != cols.len() {
                    return Err(PyValueError::new_err(format!(
                        "fit_additive: term {j} k tuple length ({}) must match cols length ({})",
                        k_tup.len(),
                        cols.len()
                    )));
                }
                let mut kv = Vec::with_capacity(k_tup.len());
                for ki in 0..k_tup.len() {
                    kv.push(k_tup.get_item(ki)?.extract()?);
                }
                kv
            } else {
                vec![5; cols.len()]
            };
            let bs = vec![MarginKind::Cr; cols.len()];
            if basis == "ti" {
                TermSpec::Ti { cols, k, bs }
            } else {
                TermSpec::TeMulti { cols, k, bs }
            }
        } else if basis == "te_sc" {
            // ((col_a, col_b), "te_sc", (k_a, k_b), (shape_a, shape_b)), each
            // shape "increasing" / "decreasing" / None.
            let (cols, k): ((usize, usize), (usize, usize)) =
                (first.extract()?, tup.get_item(2)?.extract()?);
            let (sa, sb): (Option<String>, Option<String>) = tup.get_item(3)?.extract()?;
            TermSpec::Tensor {
                col_a: cols.0,
                col_b: cols.1,
                k_a: k.0,
                k_b: k.1,
                bs_a: MarginKind::Sc(sa.as_deref().map(parse_shape).transpose()?),
                bs_b: MarginKind::Sc(sb.as_deref().map(parse_shape).transpose()?),
                by: None,
            }
        } else if basis == "te" {
            let cols_tup: &Bound<'_, pyo3::types::PyTuple> =
                first.cast::<pyo3::types::PyTuple>().map_err(|_| {
                    PyValueError::new_err(format!(
                        "fit_additive: tensor term {j} first element must be a (col_a, col_b) tuple"
                    ))
                })?;
            if cols_tup.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "fit_additive: tensor term {j} cols tuple must have exactly 2 elements"
                )));
            }
            let col_a: usize = cols_tup.get_item(0)?.extract()?;
            let col_b: usize = cols_tup.get_item(1)?.extract()?;
            let (k_a, k_b): (usize, usize) = if tup.len() >= 3 {
                let k_item = tup.get_item(2)?;
                let k_tup = k_item.cast::<pyo3::types::PyTuple>().map_err(|_| {
                    PyValueError::new_err(format!(
                        "fit_additive: tensor term {j} k must be a (k_a, k_b) tuple"
                    ))
                })?;
                if k_tup.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "fit_additive: tensor term {j} k tuple must have exactly 2 elements"
                    )));
                }
                (k_tup.get_item(0)?.extract()?, k_tup.get_item(1)?.extract()?)
            } else {
                (10, 10)
            };
            TermSpec::Tensor {
                col_a,
                col_b,
                k_a,
                k_b,
                bs_a: MarginKind::Cr,
                bs_b: MarginKind::Cr,
                by: tensor_by_column(tup)?,
            }
        } else {
            // Univariate term — first element is a single column index.
            let col: usize = first.extract().map_err(|_| {
                PyValueError::new_err(format!(
                    "fit_additive: univariate term {j} first element must be an integer column index"
                ))
            })?;
            match basis.as_str() {
                "cr" => {
                    let k: usize = if tup.len() >= 3 {
                        tup.get_item(2)?.extract()?
                    } else {
                        10
                    };
                    TermSpec::Cr {
                        col,
                        k,
                        pc: point_constraint(tup)?,
                        by: by_column(tup)?,
                    }
                }
                "cr_stable" => {
                    let k: usize = if tup.len() >= 3 {
                        tup.get_item(2)?.extract()?
                    } else {
                        10
                    };
                    TermSpec::CrStable {
                        col,
                        k,
                        pc: point_constraint(tup)?,
                        by: by_column(tup)?,
                    }
                }
                "re" => TermSpec::Re {
                    col,
                    by: by_column(tup)?,
                },
                "parametric" | "linear" => TermSpec::Parametric { col },
                // (col, "sc", k, shape)
                "sc" => TermSpec::Sc {
                    col,
                    k: tup.get_item(2)?.extract()?,
                    shape: parse_shape(&tup.get_item(3)?.extract::<String>()?)?,
                },
                other => {
                    return Err(PyValueError::new_err(format!(
                        "fit_additive: term {j} basis must be 'cr', 'cr_stable', 're', \
                         'parametric' (alias 'linear'), 'sc', 'te', 'te_sc', 'te_multi', \
                         'ti', or 'tp'; got {other:?}"
                    )))
                }
            }
        };
        out.push(term);
    }
    if out.is_empty() {
        return Err(PyValueError::new_err(
            "fit_additive: terms list must be non-empty",
        ));
    }
    Ok(out)
}
