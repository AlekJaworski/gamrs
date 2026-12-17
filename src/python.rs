//! PyO3 bindings — `gamrs._gamrs_native` Python extension module.
//!
//! Wraps gamrs's canonical typed Rust API (`gamrs::fit{,_with_design}` +
//! `FittedGam`) behind a single `fit(family, ...)` function that takes
//! string family / design names at the Python boundary and dispatches to
//! the typed `gamrs::fit_with_design(...)` call internally. This is the
//! only place strings cross into the type layer — the Rust core stays
//! fully typed (project standard: zero-string config in Rust).
//!
//! Surface (mirrors v0.x's `mgcv_rust.GAM` shape where it makes sense):
//!
//! - `fit(family_name, x, y, weights=None, k=None, design="cr")` →
//!   `PyFittedGam`.
//! - `PyFittedGam` exposes `beta`, `rho`, `scale`, `edf_total`,
//!   `n_iters`, `converged`, `reml_value` as getters; `predict(x)`,
//!   `predict_ci(x, level, scale)`, `predict_diff(x_a, x_b, level)`,
//!   `vcov()` as methods.
//!
//! Errors map gamrs's `GamrsError::InvalidParameter` (which already carries
//! row-aware guidance — "Gamma requires y > 0; got y=-0.3 at row 42") to
//! Python's `ValueError`, so callers see actionable messages.

use ndarray::ArrayView1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use pyo3::Bound;

use crate::error::GamrsError;
use crate::fit::scat_response_scale;

/// The basis dimension of `fit` when none is passed.
const DEFAULT_K: usize = 10;

/// scat's default starting ν — mgcv's `scat()$preinitialize`, `Theta[1] = 1.5`
/// on `log(ν − min.df)`, i.e. `ν = 3 + e^1.5`.
const SCAT_DEFAULT_NU: f64 = 3.0 + 4.481_689_070_338_064_5;

/// scat's default starting σ², in `y`'s units — mgcv's `preinitialize`,
/// `σ = 0.8·sd(y)`.
fn scat_default_sigma2(y: ArrayView1<f64>) -> f64 {
    (0.8 * scat_response_scale(y)).powi(2)
}

// =============================================================================
// Error mapping — GamrsError → PyValueError / PyRuntimeError.
// =============================================================================

fn map_err(e: GamrsError) -> PyErr {
    match e {
        GamrsError::InvalidParameter(msg) => PyValueError::new_err(msg),
        GamrsError::SingularSystem(msg) => {
            PyRuntimeError::new_err(format!("singular system: {msg}"))
        }
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

mod additive;
mod distributional;
mod fit;
mod fitted;
mod options;
mod reml_probe;
mod residuals;
mod runtime;
mod terms;

pub use distributional::PyShashGamFit;
pub use fitted::PyFittedGam;

use runtime::openblas;

// =============================================================================
// Module entry point. The name must match the `[lib].name = "gamrs"` in
// Cargo.toml, prefixed with an underscore so Python imports it as
// `gamrs._gamrs_native` after the `python/gamrs/` package layer re-exports.
// =============================================================================

#[pymodule]
fn _gamrs_native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFittedGam>()?;
    m.add_class::<PyShashGamFit>()?;
    m.add_function(wrap_pyfunction!(fit::fit, m)?)?;
    m.add_function(wrap_pyfunction!(additive::fit_additive, m)?)?;
    m.add_function(wrap_pyfunction!(terms::thin_plate_default_k, m)?)?;
    m.add_function(wrap_pyfunction!(terms::check_response, m)?)?;
    m.add_function(wrap_pyfunction!(terms::check_columns, m)?)?;
    m.add_function(wrap_pyfunction!(distributional::fit_gaulss, m)?)?;
    m.add_function(wrap_pyfunction!(distributional::fit_quantile_qgam, m)?)?;
    m.add_function(wrap_pyfunction!(distributional::shash_mle, m)?)?;
    m.add_function(wrap_pyfunction!(distributional::qgam_err_param, m)?)?;
    m.add_function(wrap_pyfunction!(distributional::fit_shash, m)?)?;
    m.add_function(wrap_pyfunction!(residuals::deviance_residuals, m)?)?;
    m.add_function(wrap_pyfunction!(runtime::set_outer_tuning_override, m)?)?;
    m.add_function(wrap_pyfunction!(runtime::set_outer_algorithm, m)?)?;
    m.add_function(wrap_pyfunction!(runtime::set_blas_threads, m)?)?;
    m.add_function(wrap_pyfunction!(runtime::get_blas_threads, m)?)?;
    // Threaded OpenBLAS in several processes at once oversubscribes the cores (worker pools).
    if [
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "GOTO_NUM_THREADS",
    ]
    .iter()
    .all(|v| std::env::var_os(v).is_none())
    {
        openblas::set(1);
    }
    Ok(())
}
