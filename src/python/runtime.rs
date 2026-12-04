//! Process- and thread-wide knobs: outer-loop overrides and BLAS threads.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// Diagnostic: override outer-Newton tolerances for all subsequent fits
/// on this thread. Pass `grad_tol=None, reml_tol=None` to clear. Intended
/// for the tolerance-sweep script in `scripts/sweep_tolerances.py` —
/// production callers should leave this alone.
#[pyfunction]
#[pyo3(signature = (grad_tol=None, reml_tol=None))]
pub(super) fn set_outer_tuning_override(grad_tol: Option<f64>, reml_tol: Option<f64>) {
    match (grad_tol, reml_tol) {
        (None, None) => crate::outer::clear_tuning_override(),
        _ => {
            let mut t = crate::outer::OuterTuning::mgcv_default();
            if let Some(g) = grad_tol {
                t.grad_tol = g;
            }
            if let Some(r) = reml_tol {
                t.reml_tol = r;
            }
            crate::outer::set_tuning_override(t);
        }
    }
}

/// Override the outer-Newton algorithm. Pass `"REML"` for the default
/// damped Newton (mgcv R `gam()` equivalent) or `"fREML"` for the Wood &
/// Fasiolo (2017) Fellner-Schall updates of mgcv's `gam(optimizer = "efs")`
/// (cheaper per iteration, wins on GLM families at large n).
/// Pass `None` to clear the override and revert to Newton.
#[pyfunction]
#[pyo3(signature = (algorithm=None))]
pub(super) fn set_outer_algorithm(algorithm: Option<&str>) -> PyResult<()> {
    match algorithm {
        None => {
            crate::outer::clear_algorithm_override();
            Ok(())
        }
        Some("REML") | Some("Newton") => {
            crate::outer::set_algorithm_override(crate::outer::OuterAlgorithm::Newton);
            Ok(())
        }
        Some("efs") | Some("fREML") | Some("FellnerSchall") | Some("fellner-schall") => {
            crate::outer::set_algorithm_override(crate::outer::OuterAlgorithm::FellnerSchall);
            Ok(())
        }
        Some(other) => Err(PyValueError::new_err(format!(
            "algorithm must be 'REML' or 'efs' (got {other:?})"
        ))),
    }
}

#[cfg(any(feature = "blas-static", feature = "blas-system"))]
pub(super) mod openblas {
    use std::os::raw::c_int;
    extern "C" {
        fn openblas_set_num_threads(n: c_int);
        fn openblas_get_num_threads() -> c_int;
    }
    pub fn set(n: usize) -> bool {
        unsafe { openblas_set_num_threads(n as c_int) };
        true
    }
    pub fn get() -> Option<usize> {
        Some(unsafe { openblas_get_num_threads() } as usize)
    }
}

#[cfg(not(any(feature = "blas-static", feature = "blas-system")))]
pub(super) mod openblas {
    pub fn set(_n: usize) -> bool {
        false
    }
    pub fn get() -> Option<usize> {
        None
    }
}

/// Set the number of threads OpenBLAS uses for every later fit in this process.
#[pyfunction]
pub(super) fn set_blas_threads(n: usize) -> PyResult<()> {
    if n == 0 {
        return Err(PyValueError::new_err("n must be at least 1"));
    }
    if !openblas::set(n) {
        return Err(PyRuntimeError::new_err("this build does not use OpenBLAS"));
    }
    Ok(())
}

/// The number of threads OpenBLAS uses, or None when this build does not use OpenBLAS.
#[pyfunction]
pub(super) fn get_blas_threads() -> Option<usize> {
    openblas::get()
}
