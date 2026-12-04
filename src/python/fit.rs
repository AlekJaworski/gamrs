//! `fit(family_name, ...)`: the single-smooth string→type dispatch boundary.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::design::{Cr, CrStable, DesignStrategy, Re};
use crate::family::{
    bernoulli_logit, elf_identity, gamma_inverse, gamma_log, gaussian_identity,
    inverse_gaussian_log, negbin_log, ocat_identity, poisson_log, quasibinomial_logit,
    quasipoisson_log, tdist_identity, tweedie_log, tweedie_log_fixed_p,
};
use crate::fit::{FamilyFit, FittedGam};

use super::fitted::PyFittedGam;
use super::options::{family_kwargs_passed, reject_no_effect, reject_unused_family_kwargs};
use super::{map_err, scat_default_sigma2, DEFAULT_K, SCAT_DEFAULT_NU};

// =============================================================================
// Internal helpers — design-strategy dispatch and a per-family fit macro.
// =============================================================================

/// Run `gamrs::fit_with_design` for a typed family using one of the
/// canonical design strategies, with the string `design` keyword
/// mediated at this single boundary.
/// Design choice resolved from the FFI string under the GIL, so the
/// GIL-released closure below never captures a Python-borrowed `&str`.
#[derive(Clone, Copy)]
enum DesignChoice {
    Cr,
    Re,
    CrStable,
}

fn fit_dispatch_design<'py, L, K, V>(
    py: Python<'py>,
    family: crate::family::Family<L, K, V>,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    weights: Option<ArrayView1<f64>>,
    design_name: &str,
    k: usize,
) -> PyResult<FittedGam>
where
    // `+ Send` so the GIL-released closure satisfies pyo3's `Ungil`
    // (`unsafe impl<T: Send> Ungil`). The family/link/variance types are plain
    // Rust structs, so Send holds.
    L: FamilyFit<K, V> + Send,
    K: crate::traits::Link + Clone + Send,
    V: crate::traits::VarianceFn + Clone + Send,
{
    // Resolve the design string under the GIL (cheap) — keeps the
    // GIL-released section below free of any Python-borrowed data.
    let choice = match design_name {
        "cr" => DesignChoice::Cr,
        "re" => DesignChoice::Re,
        "cr_stable" => DesignChoice::CrStable,
        other => {
            return Err(PyValueError::new_err(format!(
                "design must be 'cr', 're', or 'cr_stable'; got {other:?}"
            )))
        }
    };
    // Release the GIL for the heavy basis build + PIRLS/REML solve so Python
    // threads can fit GAMs in parallel (e.g. a parallel DAG). `x` / `y` /
    // `weights` are views into caller-OWNED Rust arrays (copied off the numpy
    // buffers before this call), so nothing in the closure aliases a live
    // Python object while the GIL is dropped.
    py.detach(move || {
        let prep = match choice {
            DesignChoice::Cr => Cr { k }.prepare(x)?,
            DesignChoice::Re => Re.prepare(x)?,
            DesignChoice::CrStable => CrStable { k }.prepare(x)?,
        };
        L::fit_from_prep(family, prep, x, y, weights)
    })
    .map_err(map_err)
}

// =============================================================================
// The single string→type dispatch boundary — `fit(family_name, ...)`.
// =============================================================================

/// Fit a gamrs GAM. The only string-keyed entry into the typed core.
///
/// `family_name` accepts the v0.x-compatible names:
/// - `"gaussian"` → `gaussian_identity()`
/// - `"bernoulli"` / `"binomial"` → `bernoulli_logit()`
/// - `"poisson"` → `poisson_log()`
/// - `"quasipoisson"` → `quasipoisson_log()`
/// - `"quasibinomial"` → `quasibinomial_logit()`
/// - `"Gamma"` → `gamma_inverse()` (mgcv's canonical default for `Gamma()`)
/// - `"gamma"` → `gamma_log()` (backwards-compatible log-link alias)
/// - `"inverse_gaussian"` / `"inverse.gaussian"` → `inverse_gaussian_log()`
/// - `"negbin"` / `"nb"` → `negbin_log(theta=2.0)` (or user-passed theta)
/// - `"tdist"` / `"scat"` → `tdist_identity(nu=5, sigma2=1)`
/// - `"tweedie"` / `"tw"` → Tweedie + log link. `tweedie_p` toggles the
///   mode (mgcv_rust convention): `tweedie_p=None` → **profile-p** (mgcv
///   `tw()`): `p` is estimated jointly with `φ` and the smoothing params,
///   initialised at 1.5. `tweedie_p=Some(val)` → **fixed-p** (mgcv
///   `Tweedie(p=val)`): `p` is held CONSTANT at `val` (must be in `(1, 2)`)
///   and only `φ` + smoothing params are estimated.
/// - `"ocat"` → `ocat_identity(n_cats=r)` — requires `r`.
/// - `"elf"` / `"quantile"` → `elf_identity(tau=0.5, sigma=0, lambda=0)`
///   (auto-tuned warm start).
///
/// `design` accepts `"cr"` (default), `"re"`, or `"cr_stable"`. `x` has
/// one column. `k` defaults to 10; `"re"` has no `k`.
#[pyfunction]
#[pyo3(signature = (
    family_name,
    x,
    y,
    weights=None,
    k=None,
    design="cr",
    theta=None,
    nu=None,
    sigma2=None,
    tweedie_p=None,
    tweedie_phi=None,
    r=None,
    tau=None,
    elf_sigma=None,
    elf_lambda=None,
))]
pub(super) fn fit<'py>(
    py: Python<'py>,
    family_name: &str,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    k: Option<usize>,
    design: &str,
    theta: Option<f64>,
    nu: Option<f64>,
    sigma2: Option<f64>,
    tweedie_p: Option<f64>,
    tweedie_phi: Option<f64>,
    r: Option<usize>,
    tau: Option<f64>,
    elf_sigma: Option<f64>,
    elf_lambda: Option<f64>,
) -> PyResult<PyFittedGam> {
    // The single-smooth designs read column 0; more columns would be dropped.
    if x.as_array().ncols() != 1 {
        return Err(PyValueError::new_err(format!(
            "fit takes one predictor column; x has {}. Use fit_additive with one term per column.",
            x.as_array().ncols()
        )));
    }
    reject_unused_family_kwargs(
        py,
        family_name,
        &family_kwargs_passed(
            theta,
            nu,
            sigma2,
            tweedie_p,
            tweedie_phi,
            r,
            tau,
            elf_sigma,
            elf_lambda,
        ),
    )?;
    if design == "re" && k.is_some() {
        reject_no_effect(py, &["k"], "design=\"re\" has no basis dimension")?;
    }
    let k = k.unwrap_or(DEFAULT_K);
    // Copy the numpy inputs into owned Rust arrays so the per-family dispatch
    // can release the GIL during the solve (see `fit_dispatch_design`) without
    // aliasing the live numpy buffers. The copy is O(n·p), negligible next to
    // the fit.
    let x_owned: Array2<f64> = x.as_array().to_owned();
    let y_owned: Array1<f64> = y.as_array().to_owned();
    let w_owned: Option<Array1<f64>> = weights.map(|w| w.as_array().to_owned());
    let x_view: ArrayView2<f64> = x_owned.view();
    let y_view: ArrayView1<f64> = y_owned.view();
    let w_view: Option<ArrayView1<f64>> = w_owned.as_ref().map(|a| a.view());

    let fitted: FittedGam = match family_name {
        "gaussian" => {
            fit_dispatch_design(py, gaussian_identity(), x_view, y_view, w_view, design, k)?
        }
        "bernoulli" | "binomial" => {
            fit_dispatch_design(py, bernoulli_logit(), x_view, y_view, w_view, design, k)?
        }
        "poisson" => fit_dispatch_design(py, poisson_log(), x_view, y_view, w_view, design, k)?,
        "quasipoisson" => {
            fit_dispatch_design(py, quasipoisson_log(), x_view, y_view, w_view, design, k)?
        }
        "quasibinomial" => {
            fit_dispatch_design(py, quasibinomial_logit(), x_view, y_view, w_view, design, k)?
        }
        "Gamma" => fit_dispatch_design(py, gamma_inverse(), x_view, y_view, w_view, design, k)?,
        "gamma" => fit_dispatch_design(py, gamma_log(), x_view, y_view, w_view, design, k)?,
        "inverse_gaussian" | "inverse.gaussian" => fit_dispatch_design(
            py,
            inverse_gaussian_log(),
            x_view,
            y_view,
            w_view,
            design,
            k,
        )?,
        "negbin" | "nb" => {
            let theta_val = theta.unwrap_or(2.0);
            if theta_val <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "negbin theta must be > 0; got theta={theta_val}"
                )));
            }
            fit_dispatch_design(py, negbin_log(theta_val), x_view, y_view, w_view, design, k)?
        }
        "tdist" | "scat" => {
            let nu_val = nu.unwrap_or(SCAT_DEFAULT_NU);
            // scat (TDist + identity) standardizes the response internally for
            // raw-scale conditioning — see `TDist::fit_from_prep_canonical`. We
            // pass y and σ² in original units; the defaults are mgcv's.
            let sigma2_init = sigma2.unwrap_or_else(|| scat_default_sigma2(y_view));
            fit_dispatch_design(
                py,
                tdist_identity(nu_val, sigma2_init),
                x_view,
                y_view,
                w_view,
                design,
                k,
            )?
        }
        "tweedie" | "tw" => {
            let phi_val = tweedie_phi.unwrap_or(1.0);
            // tweedie_p semantics (mgcv_rust convention):
            //   None      → profile-p (mgcv `tw()`): p estimated jointly.
            //   Some(val) → fixed-p   (mgcv `Tweedie(p=val)`): p held = val.
            match tweedie_p {
                None => fit_dispatch_design(
                    py,
                    tweedie_log(1.5, phi_val),
                    x_view,
                    y_view,
                    w_view,
                    design,
                    k,
                )?,
                Some(p_val) => {
                    if !(1.0 < p_val && p_val < 2.0) {
                        return Err(PyValueError::new_err(format!(
                            "tweedie fixed p must be in (1, 2); got tweedie_p={p_val}"
                        )));
                    }
                    fit_dispatch_design(
                        py,
                        tweedie_log_fixed_p(p_val, phi_val),
                        x_view,
                        y_view,
                        w_view,
                        design,
                        k,
                    )?
                }
            }
        }
        "ocat" => {
            let n_cats = r.ok_or_else(|| {
                PyValueError::new_err(
                    "family='ocat' requires r=K (number of ordered categories, K >= 3)",
                )
            })?;
            if n_cats < 3 {
                return Err(PyValueError::new_err(format!(
                    "ocat requires r >= 3, got r={n_cats}"
                )));
            }
            let thresholds = Array1::<f64>::zeros(n_cats - 2);
            fit_dispatch_design(
                py,
                ocat_identity(thresholds, n_cats),
                x_view,
                y_view,
                w_view,
                design,
                k,
            )?
        }
        "elf" | "quantile" => {
            let tau_val = tau.unwrap_or(0.5);
            if !(0.0 < tau_val && tau_val < 1.0) {
                return Err(PyValueError::new_err(format!(
                    "elf/quantile tau must be in (0, 1); got tau={tau_val}"
                )));
            }
            let sigma_val = elf_sigma.unwrap_or(0.0);
            let lambda_val = elf_lambda.unwrap_or(0.0);
            fit_dispatch_design(
                py,
                elf_identity(tau_val, sigma_val, lambda_val),
                x_view,
                y_view,
                w_view,
                design,
                k,
            )?
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown family {other:?}; supported: gaussian, bernoulli, poisson, \
                 quasipoisson, quasibinomial, gamma, Gamma, inverse_gaussian, negbin, tdist, \
                 tweedie, ocat, elf"
            )))
        }
    };

    Ok(PyFittedGam { inner: fitted })
}
