//! `FittedGam`: the Python-visible wrapper around the Rust `FittedGam`.

use ndarray::{Array1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyType};
use pyo3::Bound;

use crate::design::Predictor;
use crate::fit::{FittedGam, PredictScale};

use super::{map_err, reml_probe};

// =============================================================================
// PyFittedGam — Python-visible wrapper around the Rust `FittedGam`.
// =============================================================================

#[pyclass(name = "FittedGam", module = "gamrs._gamrs_native")]
pub struct PyFittedGam {
    pub(super) inner: FittedGam,
}

#[pymethods]
impl PyFittedGam {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.beta.clone().into_pyarray(py)
    }

    /// Indices into `beta` of coefficients the design could not identify;
    /// they are fitted as exactly 0 with zero variance.
    #[getter]
    fn aliased_coefficients(&self) -> Vec<usize> {
        self.inner.aliased_coefficients()
    }

    /// Composable post-fit primitive: add `delta` to the model intercept
    /// (β₀), shifting every prediction by `delta`. Family-agnostic mechanism
    /// — the *policy* for choosing `delta` lives in the caller. The quantile
    /// module (`gamrs._quantile`) uses it for qgam-style coverage calibration
    /// (set β₀ so empirical training coverage matches τ), keeping that policy
    /// out of the core fit. No-op on an (impossible) empty coefficient vector.
    fn shift_intercept(&mut self, delta: f64) {
        if !self.inner.beta.is_empty() {
            self.inner.beta[0] += delta;
        }
    }

    /// Fitted log smoothing parameters (one per term). Returns a 1-D
    /// float64 ndarray of length `n_terms` — `len 1` for single-smooth
    /// fits (`Cr` / `Re` / `CrStable`), `len T` for `Additive { terms }`.
    #[getter]
    fn rho<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.rho.clone().into_pyarray(py)
    }

    /// Fitted smoothing parameters `λ_j = exp(ρ_j)` per term. 1-D float64
    /// ndarray of length `n_terms`.
    #[getter]
    fn lambda<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lambda.clone().into_pyarray(py)
    }

    /// Per-term effective degrees of freedom. 1-D float64 ndarray of
    /// length `n_terms`. Sums to `edf_total - 1` (excluding intercept).
    #[getter]
    fn edf_per_term<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.edf_per_term.clone().into_pyarray(py)
    }

    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }

    #[getter]
    fn edf_total(&self) -> f64 {
        self.inner.edf_total
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    #[getter]
    fn n_iters(&self) -> usize {
        self.inner.n_iters
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn reml_value(&self) -> f64 {
        self.inner.reml_value
    }

    /// Posterior covariance of β̂ — `σ̂² · A⁻¹`. Returns a `(p, p)`
    /// float64 ndarray.
    fn vcov<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.vcov.clone().into_pyarray(py)
    }

    /// Family-specific fitted shape parameters. Empty for families without
    /// any (Gaussian, Bernoulli, Poisson, …). For Ocat: the `R − 2` log-gap
    /// thresholds `θ_j` that map to the `R + 1` category boundaries (mgcv
    /// convention). For TDist: `[log_nu, log_sigma2]`.
    #[getter]
    fn shape_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.shape_params.clone().into_pyarray(py)
    }

    /// Diagnostic counters captured during the fit. Always present;
    /// dict has keys: outer_iterations, line_search_trials,
    /// no_refresh_attempts, no_refresh_hits, inner_pirls_calls,
    /// inner_pirls_iterations_total, plus derived:
    /// pirls_iters_per_call, no_refresh_hit_rate.
    #[getter]
    fn fit_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let s = &self.inner.stats;
        let d = pyo3::types::PyDict::new(py);
        d.set_item("outer_iterations", s.outer_iterations)?;
        d.set_item("line_search_trials", s.line_search_trials)?;
        d.set_item("no_refresh_attempts", s.no_refresh_attempts)?;
        d.set_item("no_refresh_hits", s.no_refresh_hits)?;
        d.set_item("inner_pirls_calls", s.inner_pirls_calls)?;
        d.set_item(
            "inner_pirls_iterations_total",
            s.inner_pirls_iterations_total,
        )?;
        d.set_item("pirls_iters_per_call", s.pirls_iters_per_call())?;
        d.set_item("no_refresh_hit_rate", s.no_refresh_hit_rate())?;
        Ok(d)
    }

    /// Diagnostic: evaluate the ocat REML score at an arbitrary
    /// `theta = [ρ_1, …, ρ_T, θ_ocat_1, …]` without re-fitting the
    /// outer Newton. Re-runs the inner PIRLS at the requested θ and
    /// returns the score value. Used for parity diagnostics against
    /// v0.x's `evaluate_reml_ocat_proper_at`.
    ///
    /// Requires the fit to be an ocat fit (the caller's responsibility);
    /// otherwise returns an error.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_reml_at_ocat<'py>(
        &self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
        x: PyReadonlyArray2<'py, f64>,
        theta: PyReadonlyArray1<'py, f64>,
        n_cats: usize,
        k_per_term: Vec<usize>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        reml_probe::ocat(py, y, x, theta, n_cats, k_per_term)
    }

    /// Diagnostic: evaluate the Tweedie REML score at an arbitrary
    /// `theta = [ρ_1, …, ρ_T, log_φ, p_transform]` without re-fitting the
    /// outer Newton. Re-runs the inner PIRLS at the requested θ and
    /// returns a dict with every additive component of mgcv's score
    /// formula `Dp/(2φ) - ls + log|H|/2 - log|λS|+/2 - Mp/2·log(2πφ)`.
    /// Used for parity diagnostics against v0.x's
    /// `evaluate_reml_tweedie_components_at`.
    ///
    /// Requires the family to be Tweedie. The shape part of `theta` is
    /// the standard gamrs Tweedie shape vector — `[log φ, p_transform]`
    /// where `p = (1.01 + 1.99·e^θ)/(1 + e^θ)` (mgcv `tw()`), θ = `p_transform`
    /// (`tweedie.rs::set_shape_params`).
    #[allow(clippy::too_many_arguments)]
    fn evaluate_reml_at_tweedie<'py>(
        &self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
        x: PyReadonlyArray2<'py, f64>,
        theta: PyReadonlyArray1<'py, f64>,
        k_per_term: Vec<usize>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        reml_probe::tweedie(py, y, x, theta, k_per_term)
    }

    /// Diagnostic: evaluate the scat (TDist) LAML score at an arbitrary
    /// `theta = [ρ_1, …, ρ_T, log_σ², log(ν - 2)]` without re-fitting the
    /// outer Newton. Re-runs the inner PIRLS at the requested θ and
    /// returns a dict with every additive component of mgcv's GamFit5
    /// formula `Dp/2 - ls + log|H|/2 - log|λS|+/2 - Mp/2·log(2π)`.
    /// Used for parity diagnostics against v0.x's
    /// `evaluate_reml_scat_components_at`.
    ///
    /// Requires the family to be scat/TDist. The shape part of `theta` is
    /// the standard gamrs TDist shape vector — `[log σ², log(ν - 2)]`
    /// (`tdist.rs::set_shape_params`).
    #[allow(clippy::too_many_arguments)]
    fn evaluate_reml_at_scat<'py>(
        &self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
        x: PyReadonlyArray2<'py, f64>,
        theta: PyReadonlyArray1<'py, f64>,
        k_per_term: Vec<usize>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        reml_probe::scat(py, y, x, theta, k_per_term)
    }

    /// Diagnostic: evaluate the NegBin REML score at an arbitrary
    /// `theta = [ρ_1, …, ρ_T, log_θ]` without re-fitting the outer Newton.
    /// Re-runs the inner PIRLS at the requested θ and returns a dict with
    /// every additive component of mgcv's score formula
    /// `Dp/(2φ) - ls - 0.5·Mp·log(2πφ) + 0.5·log|H| - 0.5·log|λS|+` with
    /// φ=1 fixed for NegBin. Used for parity diagnostics against v0.x's
    /// `evaluate_reml_negbin_components_at`.
    ///
    /// Requires the family to be NegBin. The shape part of `theta` is the
    /// standard gamrs NegBin shape vector — `[log θ]` (`negbin.rs::set_shape_params`).
    #[allow(clippy::too_many_arguments)]
    fn evaluate_reml_at_negbin<'py>(
        &self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
        x: PyReadonlyArray2<'py, f64>,
        theta: PyReadonlyArray1<'py, f64>,
        k_per_term: Vec<usize>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        reml_probe::negbin(py, y, x, theta, k_per_term)
    }

    /// Per-term column ranges into the lpmatrix `[1 | C_1 | C_2 | …]`.
    /// Returns a list of `(first, last_exclusive)` tuples — one per term
    /// for an Additive fit, or a single `[(1, p)]` for a single-smooth fit.
    /// The intercept always sits at column 0, outside any term range.
    fn term_col_ranges(&self) -> Vec<(usize, usize)> {
        let p = self.inner.beta.len();
        match &self.inner.predictor {
            Predictor::Additive(ap) => ap.term_col_ranges.clone(),
            _ => vec![(1, p)],
        }
    }

    /// Rebuild the design matrix (lpmatrix) at new `x_new`. Shape
    /// `(n_new, p)` with column 0 = intercept and columns 1..p = the
    /// per-term blocks. Use with `coef_` for partial / subset predictions
    /// or with `vcov` for posterior sampling.
    fn evaluate_lpmatrix<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x_view: ArrayView2<f64> = x_new.as_array();
        let lp = self.inner.predictor.design(x_view).map_err(map_err)?;
        Ok(lp.into_pyarray(py))
    }

    /// Predict η (linear predictor) on new x. `x_new` is a 2-D float64
    /// ndarray of shape `(n_new, n_input_dims)`. Returns a 1-D float64
    /// ndarray of length `n_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_view: ArrayView2<f64> = x_new.as_array();
        let eta = self.inner.predict(x_view).map_err(map_err)?;
        Ok(eta.into_pyarray(py))
    }

    /// Predict μ (response scale) by inverse-linking η elementwise.
    fn predict_response<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_view: ArrayView2<f64> = x_new.as_array();
        let eta = self.inner.predict(x_view).map_err(map_err)?;
        let link = self.inner.link_kind;
        let mu: Array1<f64> = eta.mapv(|e| link.inverse(e));
        Ok(mu.into_pyarray(py))
    }

    /// Wald-style CI for predictions at `x_new`. Returns `(mean, lo, hi)`
    /// as three 1-D float64 arrays on the requested scale.
    ///
    /// `scale` accepts `"link"` (η) or `"response"` (μ).
    #[pyo3(signature = (x_new, level=0.95, scale="response"))]
    fn predict_ci<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
        level: f64,
        scale: &str,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let x_view: ArrayView2<f64> = x_new.as_array();
        let s = match scale {
            "link" => PredictScale::Link,
            "response" => PredictScale::Response,
            other => {
                return Err(PyValueError::new_err(format!(
                    "scale must be 'link' or 'response', got {other:?}"
                )))
            }
        };
        let (mean, lo, hi) = self.inner.predict_ci(x_view, level, s).map_err(map_err)?;
        Ok((
            mean.into_pyarray(py),
            lo.into_pyarray(py),
            hi.into_pyarray(py),
        ))
    }

    /// Serialize the fit to a length-framed binary buffer (magic +
    /// version + JSON body). Round-trips bit-for-bit through
    /// :meth:`deserialize` — predictions are FP-identical after a
    /// reload. See `crates/gamrs/src/fit/persistence.rs` for the wire
    /// format.
    fn serialize<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.serialize().map_err(map_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Classmethod: rebuild a :class:`FittedGam` from the bytes produced
    /// by :meth:`serialize`. Raises ``ValueError`` (mapped from
    /// ``GamrsError::InvalidParameter``) on a bad magic / version /
    /// truncated body / unparseable JSON.
    #[classmethod]
    fn deserialize(_cls: &Bound<'_, PyType>, bytes: &[u8]) -> PyResult<Self> {
        let inner = FittedGam::deserialize(bytes).map_err(map_err)?;
        Ok(Self { inner })
    }

    /// Serialize the fit to a plain UTF-8 JSON string (unframed,
    /// human-debuggable). Carries the same fitted state as
    /// :meth:`serialize` — β, vcov, knots, centring, reparam — so
    /// predictions after a JSON round-trip are numerically identical
    /// (mod f64 round-tripping through decimal representation, which
    /// `serde_json` performs losslessly).
    fn serialize_json(&self) -> PyResult<String> {
        self.inner.serialize_json().map_err(map_err)
    }

    /// Classmethod: rebuild a :class:`FittedGam` from a JSON string
    /// produced by :meth:`serialize_json`. Raises ``ValueError`` on
    /// unparseable input.
    #[classmethod]
    fn deserialize_json(_cls: &Bound<'_, PyType>, s: &str) -> PyResult<Self> {
        let inner = FittedGam::deserialize_json(s).map_err(map_err)?;
        Ok(Self { inner })
    }

    /// Python pickle protocol — `pickle.dumps(fit)` / `pickle.loads(...)`
    /// work transparently by routing through :meth:`serialize` /
    /// :meth:`deserialize`. Returns ``(_reconstruct, (bytes,))`` so the
    /// pickle stream is the same compact binary frame.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let bytes = self.inner.serialize().map_err(map_err)?;
        let cls = py.get_type::<PyFittedGam>();
        let reconstruct = cls.getattr("deserialize")?.unbind();
        Ok((reconstruct, (PyBytes::new(py, &bytes),)))
    }

    /// Wald CI for the contrast `Δ = predict(x_a) - predict(x_b)` on the
    /// η scale. Returns `(diff, lo, hi)` as three 1-D float64 arrays.
    /// Broadcasts when one of the arrays has a single element.
    #[pyo3(signature = (x_a, x_b, level=0.95))]
    fn predict_diff<'py>(
        &self,
        py: Python<'py>,
        x_a: PyReadonlyArray2<'py, f64>,
        x_b: PyReadonlyArray2<'py, f64>,
        level: f64,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let a: ArrayView2<f64> = x_a.as_array();
        let b: ArrayView2<f64> = x_b.as_array();
        let (diff, lo, hi) = self.inner.predict_diff(a, b, level).map_err(map_err)?;
        Ok((
            diff.into_pyarray(py),
            lo.into_pyarray(py),
            hi.into_pyarray(py),
        ))
    }
}
