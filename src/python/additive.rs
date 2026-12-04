//! `fit_additive(family_name, ...)`: the multi-smooth entry point.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::Bound;

use crate::design::{Additive, DesignStrategy, TermSpec};
use crate::error::GamrsError;
use crate::family::{
    bernoulli_logit, elf_identity, gamma_inverse, gamma_log, gaussian_identity,
    inverse_gaussian_log, negbin_log, ocat_identity, poisson_log, quasibinomial_logit,
    quasipoisson_log, tdist_identity, tweedie_log, tweedie_log_fixed_p,
};
use crate::fit::{FamilyFit, FittedGam};

use super::fitted::PyFittedGam;
use super::options::{family_kwargs_passed, reject_no_effect, reject_unused_family_kwargs};
use super::terms::build_term_specs;
use super::{map_err, scat_default_sigma2, SCAT_DEFAULT_NU};

/// The terms of an additive fit, and whether to add mgcv's `select` penalties.
struct AdditiveSpec {
    terms: Vec<TermSpec>,
    select: bool,
}

/// Run `gamrs::fit_with_design(..., Additive { terms })` for a typed family.
/// String dispatch on `family_name` happens here at the FFI boundary.
fn fit_additive_dispatch<'py, L, K, V>(
    py: Python<'py>,
    family: crate::family::Family<L, K, V>,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    weights: Option<ArrayView1<f64>>,
    spec: AdditiveSpec,
) -> PyResult<FittedGam>
where
    // `+ Send` so the GIL-released closure satisfies pyo3's `Ungil` — see
    // `fit_dispatch_design`.
    L: FamilyFit<K, V> + Send,
    K: crate::traits::Link + Clone + Send,
    V: crate::traits::VarianceFn + Clone + Send,
{
    // GIL released for the basis build + solve (the heavy part); `x` / `y` /
    // `weights` view caller-owned arrays and `terms` is owned, so the closure
    // never touches a live Python object. See `fit_dispatch_design`.
    py.detach(move || {
        let additive = Additive { terms: spec.terms };
        let prep = if spec.select {
            crate::design::Select(additive).prepare(x)?
        } else {
            additive.prepare(x)?
        };
        L::fit_from_prep(family, prep, x, y, weights)
    })
    .map_err(map_err)
}

/// Fit a multi-smooth additive gamrs GAM: `y ~ s(x_{c_0}) + s(x_{c_1}) + …`.
///
/// `terms` is a Python list of `(col, basis_name, k)` tuples — one tuple
/// per smoothing term. `basis_name` is one of `"cr"`, `"cr_stable"`, or
/// `"re"`. The `k` element is required for `"cr"`/`"cr_stable"` and ignored
/// for `"re"`. Strings live ONLY at this FFI boundary — the typed
/// `TermSpec` enum flows into the Rust core.
///
/// `family_name` accepts the same set as `fit(...)`. Shape-aware
/// families (tdist/scat, negbin, tweedie, ocat, elf) take the same
/// shape kwargs as `fit(...)` and run the multi-smooth outer Newton
/// over `[ρ_1, …, ρ_T, shape_params]`.
#[pyfunction]
#[pyo3(signature = (
    family_name,
    x,
    y,
    terms,
    weights=None,
    theta=None,
    nu=None,
    sigma2=None,
    tweedie_p=None,
    tweedie_phi=None,
    r=None,
    tau=None,
    elf_sigma=None,
    elf_lambda=None,
    bam=false,
    select=false,
))]
pub(super) fn fit_additive<'py>(
    py: Python<'py>,
    family_name: &str,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    terms: Bound<'py, pyo3::types::PyList>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    theta: Option<f64>,
    nu: Option<f64>,
    sigma2: Option<f64>,
    tweedie_p: Option<f64>,
    tweedie_phi: Option<f64>,
    r: Option<usize>,
    tau: Option<f64>,
    elf_sigma: Option<f64>,
    elf_lambda: Option<f64>,
    bam: bool,
    select: bool,
) -> PyResult<PyFittedGam> {
    // Own the numpy inputs so the dispatch can release the GIL during the solve
    // (see `fit_dispatch_design`). `term_specs` is built under the GIL (it reads
    // the Python list) and is already owned.
    let x_owned: Array2<f64> = x.as_array().to_owned();
    let y_owned: Array1<f64> = y.as_array().to_owned();
    let w_owned: Option<Array1<f64>> = weights.map(|w| w.as_array().to_owned());
    let x_view: ArrayView2<f64> = x_owned.view();
    let y_view: ArrayView1<f64> = y_owned.view();
    let w_view: Option<ArrayView1<f64>> = w_owned.as_ref().map(|a| a.view());
    let term_specs = AdditiveSpec {
        terms: build_term_specs(&terms)?,
        select,
    };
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

    if bam {
        if theta.is_some() || nu.is_some() || sigma2.is_some() {
            return Err(PyValueError::new_err(
                "bam does not support fixed shape values: it estimates theta like mgcv's nb() and scat()",
            ));
        }
        if select {
            return Err(PyValueError::new_err(
                "bam does not support select=True: it fits one penalty per term",
            ));
        }
        if let Some(p) = tweedie_p.filter(|p| !(1.0 < *p && *p < 2.0)) {
            return Err(PyValueError::new_err(format!(
                "tweedie fixed p must be in (1, 2); got tweedie_p={p}"
            )));
        }
        if tweedie_phi.is_some() && matches!(family_name, "tweedie" | "tw") {
            reject_no_effect(
                py,
                &["tweedie_phi"],
                "under bam the Tweedie scale always starts at 1",
            )?;
        }
        let design = Additive {
            terms: term_specs.terms,
        };
        let fitted = py
            .detach(|| match family_name {
                "gaussian" => {
                    crate::fit::fit_bam(gaussian_identity(), &design, x_view, y_view, w_view)
                }
                "poisson" => crate::fit::fit_bam(poisson_log(), &design, x_view, y_view, w_view),
                "bernoulli" | "binomial" => {
                    crate::fit::fit_bam(bernoulli_logit(), &design, x_view, y_view, w_view)
                }
                "gamma" => crate::fit::fit_bam(gamma_log(), &design, x_view, y_view, w_view),
                "Gamma" => crate::fit::fit_bam(gamma_inverse(), &design, x_view, y_view, w_view),
                "negbin" | "nb" => {
                    crate::fit::fit_bam(negbin_log(1.0), &design, x_view, y_view, w_view)
                }
                "tdist" | "scat" => crate::fit::fit_bam(
                    tdist_identity(SCAT_DEFAULT_NU, 1.0),
                    &design,
                    x_view,
                    y_view,
                    w_view,
                ),
                // tw() estimates p between working fits; Tweedie(p) holds it.
                "tweedie" | "tw" => match tweedie_p {
                    None => {
                        crate::fit::fit_bam(tweedie_log(1.5, 1.0), &design, x_view, y_view, w_view)
                    }
                    Some(p) => crate::fit::fit_bam(
                        tweedie_log_fixed_p(p, 1.0),
                        &design,
                        x_view,
                        y_view,
                        w_view,
                    ),
                },
                other => Err(GamrsError::InvalidParameter(format!(
                    "bam does not support family {other:?}; bam is implemented for gaussian, \
                     poisson, binomial, gamma, Gamma, negbin, scat and tweedie"
                ))),
            })
            .map_err(map_err)?;
        return Ok(PyFittedGam { inner: fitted });
    }

    let fitted: FittedGam = match family_name {
        "gaussian" => {
            fit_additive_dispatch(py, gaussian_identity(), x_view, y_view, w_view, term_specs)?
        }
        "bernoulli" | "binomial" => {
            fit_additive_dispatch(py, bernoulli_logit(), x_view, y_view, w_view, term_specs)?
        }
        "poisson" => fit_additive_dispatch(py, poisson_log(), x_view, y_view, w_view, term_specs)?,
        "quasipoisson" => {
            fit_additive_dispatch(py, quasipoisson_log(), x_view, y_view, w_view, term_specs)?
        }
        "quasibinomial" => fit_additive_dispatch(
            py,
            quasibinomial_logit(),
            x_view,
            y_view,
            w_view,
            term_specs,
        )?,
        "Gamma" => fit_additive_dispatch(py, gamma_inverse(), x_view, y_view, w_view, term_specs)?,
        "gamma" => fit_additive_dispatch(py, gamma_log(), x_view, y_view, w_view, term_specs)?,
        "inverse_gaussian" | "inverse.gaussian" => fit_additive_dispatch(
            py,
            inverse_gaussian_log(),
            x_view,
            y_view,
            w_view,
            term_specs,
        )?,
        "negbin" | "nb" => {
            let theta_val = theta.unwrap_or(2.0);
            if theta_val <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "negbin theta must be > 0; got theta={theta_val}"
                )));
            }
            fit_additive_dispatch(
                py,
                negbin_log(theta_val),
                x_view,
                y_view,
                w_view,
                term_specs,
            )?
        }
        "tdist" | "scat" => {
            let nu_val = nu.unwrap_or(SCAT_DEFAULT_NU);
            // scat standardizes the response in-core — see the single-smooth
            // arm above. Pass y / σ² in original units.
            let sigma2_init = sigma2.unwrap_or_else(|| scat_default_sigma2(y_view));
            fit_additive_dispatch(
                py,
                tdist_identity(nu_val, sigma2_init),
                x_view,
                y_view,
                w_view,
                term_specs,
            )?
        }
        "tweedie" | "tw" => {
            let phi_val = tweedie_phi.unwrap_or(1.0);
            // tweedie_p semantics (mgcv_rust convention):
            //   None      → profile-p (mgcv `tw()`): p estimated jointly.
            //   Some(val) → fixed-p   (mgcv `Tweedie(p=val)`): p held = val.
            match tweedie_p {
                None => fit_additive_dispatch(
                    py,
                    tweedie_log(1.5, phi_val),
                    x_view,
                    y_view,
                    w_view,
                    term_specs,
                )?,
                Some(p_val) => {
                    if !(1.0 < p_val && p_val < 2.0) {
                        return Err(PyValueError::new_err(format!(
                            "tweedie fixed p must be in (1, 2); got tweedie_p={p_val}"
                        )));
                    }
                    fit_additive_dispatch(
                        py,
                        tweedie_log_fixed_p(p_val, phi_val),
                        x_view,
                        y_view,
                        w_view,
                        term_specs,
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
            fit_additive_dispatch(
                py,
                ocat_identity(thresholds, n_cats),
                x_view,
                y_view,
                w_view,
                term_specs,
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
            fit_additive_dispatch(
                py,
                elf_identity(tau_val, sigma_val, lambda_val),
                x_view,
                y_view,
                w_view,
                term_specs,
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
