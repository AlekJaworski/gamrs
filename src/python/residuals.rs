//! Deviance residuals, mgcv's `residuals.gam` default, for the families whose
//! `dev.resids` gamrs ports.

use ndarray::{Array1, Zip};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::family::{
    bernoulli_logit, gamma_inverse, gamma_log, gaussian_identity, inverse_gaussian_log, negbin_log,
    poisson_log, quasibinomial_logit, quasipoisson_log, tdist_identity, tweedie_log,
    tweedie_log_fixed_p, Family,
};
use crate::traits::{Link, Loss, VarianceFn};

/// `sign(y − μ)·√(w·D(y, μ))` at the fitted shape parameters.
fn signed_root_deviance<L, K, V>(
    mut family: Family<L, K, V>,
    shape_params: &[f64],
    y: &Array1<f64>,
    mu: &Array1<f64>,
    w: Option<&Array1<f64>>,
) -> Array1<f64>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
{
    if !shape_params.is_empty() {
        family.set_shape_params(shape_params);
    }
    let mut r = Zip::from(y).and(mu).map_collect(|&yi, &mi| {
        (yi - mi).signum() * family.loss.deviance_per_obs(yi, mi).max(0.0).sqrt()
    });
    if let Some(w) = w {
        r.zip_mut_with(w, |ri, &wi| *ri *= wi.max(0.0).sqrt());
    }
    r
}

/// Deviance residuals of a fit of `family_name` with response `y`, fitted
/// means `mu`, prior weights and the fit's `shape_params`. `theta` is a fixed
/// negative binomial θ and `tweedie_p` the fixed power of a `Tweedie(p)` fit,
/// both read only when `shape_params` does not carry them. Raises `ValueError` for a family with
/// no ported `dev.resids` (ocat, elf).
#[pyfunction]
#[pyo3(signature = (family_name, y, mu, weights=None, shape_params=None, theta=None, tweedie_p=None))]
pub(super) fn deviance_residuals<'py>(
    py: Python<'py>,
    family_name: &str,
    y: PyReadonlyArray1<'py, f64>,
    mu: PyReadonlyArray1<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    shape_params: Option<Vec<f64>>,
    theta: Option<f64>,
    tweedie_p: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let y = y.as_array().to_owned();
    let mu = mu.as_array().to_owned();
    if y.len() != mu.len() {
        return Err(PyValueError::new_err("y and mu differ in length"));
    }
    let w = weights.map(|w| w.as_array().to_owned());
    let sp = shape_params.unwrap_or_default();
    let (y, mu, w) = (&y, &mu, w.as_ref());
    let r = match family_name {
        "gaussian" => signed_root_deviance(gaussian_identity(), &sp, y, mu, w),
        "bernoulli" | "binomial" => signed_root_deviance(bernoulli_logit(), &sp, y, mu, w),
        "poisson" => signed_root_deviance(poisson_log(), &sp, y, mu, w),
        "quasipoisson" => signed_root_deviance(quasipoisson_log(), &sp, y, mu, w),
        "quasibinomial" => signed_root_deviance(quasibinomial_logit(), &sp, y, mu, w),
        "Gamma" => signed_root_deviance(gamma_inverse(), &sp, y, mu, w),
        "gamma" => signed_root_deviance(gamma_log(), &sp, y, mu, w),
        "inverse_gaussian" | "inverse.gaussian" => {
            signed_root_deviance(inverse_gaussian_log(), &sp, y, mu, w)
        }
        "negbin" | "nb" => signed_root_deviance(negbin_log(theta.unwrap_or(1.0)), &sp, y, mu, w),
        "tdist" | "scat" => signed_root_deviance(tdist_identity(5.0, 1.0), &sp, y, mu, w),
        "tweedie" | "tw" => match tweedie_p {
            None => signed_root_deviance(tweedie_log(1.5, 1.0), &sp, y, mu, w),
            Some(p) => signed_root_deviance(tweedie_log_fixed_p(p, 1.0), &sp, y, mu, w),
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "no deviance residuals for family {other:?}"
            )))
        }
    };
    Ok(r.into_pyarray(py))
}
