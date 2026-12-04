//! Distributional and quantile fits: gaulss, shash and qgam-calibrated ELF.

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::Bound;

use crate::design::{Additive, TermSpec};

use super::fitted::PyFittedGam;
use super::map_err;
use super::terms::build_term_specs;

/// Fit a Gaussian location-scale (`gaulss`) GAMLSS model: two linear
/// predictors (μ via `mu_terms`, log σ via `sigma_terms`), fit jointly by
/// orthogonal alternating Fisher scoring. Returns the two block fits (`μ` and
/// `log σ`, each a `FittedGam`) plus `(n_iters, converged)`. The Python
/// `gamrs.fit_gaulss` wrapper composes them into quantiles.
#[pyfunction]
#[pyo3(signature = (x, y, mu_terms, sigma_terms, max_iter=50, tol=1e-6))]
pub(super) fn fit_gaulss<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    mu_terms: Bound<'py, pyo3::types::PyList>,
    sigma_terms: Bound<'py, pyo3::types::PyList>,
    max_iter: usize,
    tol: f64,
) -> PyResult<(PyFittedGam, PyFittedGam, usize, bool)> {
    let x_owned: Array2<f64> = x.as_array().to_owned();
    let y_owned: Array1<f64> = y.as_array().to_owned();
    let mu_specs = build_term_specs(&mu_terms)?;
    let sigma_specs = build_term_specs(&sigma_terms)?;
    let opts = crate::fit::GaulssOpts { max_iter, tol };
    let fit = py
        .detach(move || {
            crate::fit::fit_gaulss(mu_specs, sigma_specs, x_owned.view(), y_owned.view(), opts)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        PyFittedGam { inner: fit.loc },
        PyFittedGam { inner: fit.scale },
        fit.n_iters,
        fit.converged,
    ))
}

/// SHASH maximum likelihood `[μ, log σ, ε, log δ]` of a sample, from
/// qgam's start, solved to convergence (the solver behind qgam's `err`).
#[pyfunction]
pub(super) fn shash_mle(r: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    crate::fit::qgam::err::fit_shash(r.as_array())
        .map(|p| p.to_vec())
        .map_err(map_err)
}

/// qgam's `.getErrParam` for quantile `tau`, from standardised pilot
/// residuals `r` and the pilot's degrees of freedom `d`.
#[pyfunction]
pub(super) fn qgam_err_param(r: PyReadonlyArray1<'_, f64>, d: f64, tau: f64) -> PyResult<f64> {
    crate::fit::qgam::err::err_param(r.as_array(), d, tau).map_err(map_err)
}

/// Fit the `tau` quantile with the ELF learning rate σ calibrated as qgam's
/// `tuneLearnFast` does (see `gamrs::fit_quantile_qgam_with`). `version` is
/// the qgam release, "2.0.0" or "1.3.4"; `pilot` the Gaussian pilot's
/// method, "GCV.Cp" or "REML"; `units` the units of y mgcv's tolerances see,
/// "standardized" (scale-invariant) or "raw" (y as given, as qgam: not
/// scale-invariant); `log_sigma` fixes qgam's `lsig` instead of calibrating it;
/// `weights` are prior weights, as qgam's `argGam = list(weights = w)` (see
/// `gamrs::fit_quantile_qgam_weighted`). Returns the fit and the calibration:
/// `{log_sigma, err, co, evaluations: [(log σ, loss)]}`.
#[pyfunction]
#[pyo3(signature = (x, y, terms, tau, version="2.0.0", pilot="GCV.Cp", log_sigma=None, units="standardized", weights=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_quantile_qgam<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    terms: Bound<'py, pyo3::types::PyList>,
    tau: f64,
    version: &str,
    pilot: &str,
    log_sigma: Option<f64>,
    units: &str,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<(PyFittedGam, Bound<'py, pyo3::types::PyDict>)> {
    let opts = crate::fit::QgamOpts {
        version: version.parse().map_err(map_err)?,
        pilot: pilot.parse().map_err(map_err)?,
        units: units.parse().map_err(map_err)?,
        log_sigma,
    };
    let x_owned: Array2<f64> = x.as_array().to_owned();
    let y_owned: Array1<f64> = y.as_array().to_owned();
    let w_owned: Option<Array1<f64>> = weights.map(|w| w.as_array().to_owned());
    let design = Additive {
        terms: build_term_specs(&terms)?,
    };
    let (fit, cal) = py
        .detach(move || {
            let w = w_owned.as_ref().map(|w| w.view());
            crate::fit::fit_quantile_qgam_weighted(
                &design,
                x_owned.view(),
                y_owned.view(),
                w,
                tau,
                opts,
            )
        })
        .map_err(map_err)?;
    let info = pyo3::types::PyDict::new(py);
    info.set_item("log_sigma", cal.log_sigma)?;
    info.set_item("err", cal.err)?;
    info.set_item("co", cal.co)?;
    info.set_item("evaluations", cal.evaluations)?;
    Ok((PyFittedGam { inner: fit }, info))
}

// =============================================================================
// PyShashGamFit — Python-visible wrapper around the Rust `ShashGamFit`.
// =============================================================================

/// A fitted sinh-arcsinh (`shash`) GAMLSS model: the NATIVE joint fit over four
/// linear predictors (μ, log σ via the `logeb` link, skewness ε, log-kurtosis
/// φ), fitted by the dense block-Newton inner solve under outer REML. Exposes
/// `predict_eta` / `predict_params` / `predict_quantile` plus REML diagnostics.
///
/// Distinct from the two-stage per-residual `fit_quantile_lss(shape="shash")`
/// helper (`gamrs._shash`): this is the genuine joint GAMLSS MLE.
#[pyclass(name = "ShashGamFit", module = "gamrs._gamrs_native")]
pub struct PyShashGamFit {
    inner: crate::fit::ShashGamFit,
}

#[pymethods]
impl PyShashGamFit {
    /// The four fitted linear predictors on new `x`: an `(n, 4)` float64 ndarray
    /// with columns `(η_μ, η_τ, η_ε, η_φ)`.
    fn predict_eta<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let eta = self.inner.predict_eta(x.as_array()).map_err(map_err)?;
        Ok(eta.into_pyarray(py))
    }

    /// The four fitted parameters on new `x` as a tuple of four 1-D float64
    /// ndarrays `(μ, σ, ε, δ)` (σ = exp(τ) via the `logeb` link, δ = exp(φ)).
    fn predict_params<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let (mu, sigma, eps, del) = self.inner.predict_params(x.as_array()).map_err(map_err)?;
        Ok((
            mu.into_pyarray(py),
            sigma.into_pyarray(py),
            eps.into_pyarray(py),
            del.into_pyarray(py),
        ))
    }

    /// The fitted `p`-quantile per observation on new `x` (1-D float64 ndarray).
    /// `p` must lie in the open interval `(0, 1)`; otherwise raises `ValueError`.
    fn predict_quantile<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        p: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let q = self
            .inner
            .predict_quantile(x.as_array(), p)
            .map_err(map_err)?;
        Ok(q.into_pyarray(py))
    }

    /// Selected log-smoothing-parameters ρ̂ (one per penalised block, in block
    /// order μ, τ, ε, φ). 1-D float64 ndarray; empty when no block is penalised.
    #[getter]
    fn rho<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.rho.clone().into_pyarray(py)
    }

    /// Per-block coefficient counts `[p_μ, p_τ, p_ε, p_φ]` as a length-4 tuple.
    #[getter]
    fn block_p(&self) -> (usize, usize, usize, usize) {
        let bp = self.inner.block_p;
        (bp[0], bp[1], bp[2], bp[3])
    }

    /// Total effective degrees of freedom `total_p − tr(Hp⁻¹ S_ρ)`.
    #[getter]
    fn edf(&self) -> f64 {
        self.inner.edf
    }

    /// The LAML / REML criterion `V(ρ̂)` at the optimum.
    #[getter]
    fn laml(&self) -> f64 {
        self.inner.laml
    }

    /// The `logeb` bound `b` used for the τ (log-scale) link.
    #[getter]
    fn b(&self) -> f64 {
        self.inner.b
    }

    /// Whether the outer REML (smoothing-parameter) ascent converged.
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    /// Whether the inner penalised Newton converged at ρ̂.
    #[getter]
    fn inner_converged(&self) -> bool {
        self.inner.inner_converged
    }
}

/// Fit a sinh-arcsinh (`shash`) GAMLSS model end-to-end: four predictor term
/// lists (μ, τ, ε, φ), a covariate matrix `x` (`n × d`) and response `y`. Each
/// term list uses the SAME tuple form as `fit_additive` (parsed by
/// `build_term_specs`); an EMPTY list is an intercept-only predictor (handled
/// by `crate::fit::fit_shash`). `b` is the τ-link `logeb` bound (default 1e-2).
/// Returns a `ShashGamFit`.
#[pyfunction]
#[pyo3(signature = (mu_terms, tau_terms, eps_terms, phi_terms, x, y, b=None))]
pub(super) fn fit_shash<'py>(
    py: Python<'py>,
    mu_terms: Bound<'py, pyo3::types::PyList>,
    tau_terms: Bound<'py, pyo3::types::PyList>,
    eps_terms: Bound<'py, pyo3::types::PyList>,
    phi_terms: Bound<'py, pyo3::types::PyList>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    b: Option<f64>,
) -> PyResult<PyShashGamFit> {
    // Own the numpy inputs so the solve can release the GIL (see
    // `fit_additive`). The four term lists are parsed under the GIL first (they
    // read live Python objects); an empty list → an intercept-only predictor, so
    // — unlike `build_term_specs`, which rejects empty lists — we map empty to an
    // empty `Vec<TermSpec>` here.
    let x_owned: Array2<f64> = x.as_array().to_owned();
    let y_owned: Array1<f64> = y.as_array().to_owned();
    let parse = |terms: &Bound<'py, pyo3::types::PyList>| -> PyResult<Vec<TermSpec>> {
        if terms.is_empty() {
            Ok(Vec::new())
        } else {
            build_term_specs(terms)
        }
    };
    let mu_specs = parse(&mu_terms)?;
    let tau_specs = parse(&tau_terms)?;
    let eps_specs = parse(&eps_terms)?;
    let phi_specs = parse(&phi_terms)?;

    let opts = crate::fit::ShashGamOpts {
        b: b.unwrap_or(1e-2),
        ..crate::fit::ShashGamOpts::default()
    };
    let fit = py
        .detach(move || {
            crate::fit::fit_shash(
                mu_specs,
                tau_specs,
                eps_specs,
                phi_specs,
                x_owned.view(),
                y_owned.view(),
                opts,
            )
        })
        .map_err(map_err)?;
    Ok(PyShashGamFit { inner: fit })
}
