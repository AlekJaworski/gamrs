//! Bodies of the `FittedGam.evaluate_reml_at_*` diagnostics: re-run the inner
//! PIRLS at a given θ and return the score's components, for parity checks.

use ndarray::ArrayView2;
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::Bound;

use crate::input::check_response;

use super::map_err;

pub(super) fn ocat<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    theta: PyReadonlyArray1<'py, f64>,
    n_cats: usize,
    k_per_term: Vec<usize>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use crate::design::{Additive, Cr, DesignStrategy, TermSpec};
    use crate::family::ocat_identity;
    use crate::inner::{CholeskySolver, OcatInner, PirlsOpts};
    use crate::traits::InnerSolver;
    use ndarray::Array1;
    use std::marker::PhantomData;

    let _ = Cr { k: 0 };
    let y_arr: Array1<f64> = y.as_array().to_owned();
    let x_view: ArrayView2<f64> = x.as_array();
    let theta_arr: Array1<f64> = theta.as_array().to_owned();

    let terms: Vec<TermSpec> = k_per_term
        .iter()
        .enumerate()
        .map(|(i, &k)| TermSpec::Cr {
            col: i,
            k,
            pc: None,
            by: None,
        })
        .collect();
    check_response(x_view.nrows(), y_arr.view(), None).map_err(map_err)?;
    let prep = Additive { terms }.prepare(x_view).map_err(map_err)?;
    let n_terms = prep.s_list.len();
    let rho_slice: Array1<f64> = theta_arr.slice(ndarray::s![..n_terms]).to_owned();
    let thresholds: Array1<f64> = if theta_arr.len() > n_terms {
        theta_arr.slice(ndarray::s![n_terms..]).to_owned()
    } else {
        Array1::zeros(n_cats.saturating_sub(2))
    };
    let family = ocat_identity(thresholds, n_cats);
    let inner = OcatInner::<CholeskySolver> {
        x_design: prep.x_design.clone(),
        y: y_arr.clone(),
        prior_weights: None,
        s_list: prep.s_list.clone().into(),
        family,
        opts: PirlsOpts::default(),
        _solver: PhantomData,
    };
    let fit = inner.fit(&rho_slice).map_err(map_err)?;

    // Decompose the score components per
    // `reml/ocat_joint.rs::reml_criterion_ocat_proper`. Apply the
    // family's mgcv-style rank adjustment (ocat: -1) at the
    // `Σ rank·log λ` term so the diagnostic matches what the
    // outer-Newton score path actually uses.
    let mut bsb_total = 0.0_f64;
    let mut bsb_per_term: Vec<f64> = Vec::with_capacity(n_terms);
    let mut log_det_lambda_s = 0.0_f64;
    let rank_adj = {
        use crate::traits::Loss;
        crate::family::OcatLoss::new(Array1::zeros(n_cats.saturating_sub(2)), n_cats)
            .score_rank_adjustment()
    };
    for j in 0..n_terms {
        let s_beta = prep.s_list[j].dot(&fit.beta);
        let bsb_j: f64 = fit.beta.iter().zip(s_beta.iter()).map(|(a, b)| a * b).sum();
        bsb_per_term.push(bsb_j);
        let lambda_j = rho_slice[j].exp();
        bsb_total += lambda_j * bsb_j;
        let adj_rank_j = ((prep.rank_s_list[j] as i32 + rank_adj).max(1)) as f64;
        log_det_lambda_s += adj_rank_j * rho_slice[j] + prep.log_pseudo_det_s_list[j];
    }
    let dp = fit.deviance + bsb_total;
    let log_det_h = fit.log_det_a();
    let mp = prep.mp;
    let two_pi_ln = (2.0_f64 * std::f64::consts::PI).ln();
    let score = dp / 2.0 + 0.5 * log_det_h - 0.5 * log_det_lambda_s - 0.5 * (mp as f64) * two_pi_ln;

    // Reuse the same envelope ρ-gradient helper the outer Newton uses,
    // so the diagnostic and the optimiser stay byte-equivalent (DRY).
    use crate::score::{FixedAtOneProfile, OcatInnerBuilder, ShapeAwareEnvelopeScore};
    use crate::traits::CoordsKind;
    // Need per-term tr(H⁻¹S_j) too, which trace_a_inv computes for us.
    let mut tr_hinv_s_per_term: Vec<f64> = Vec::with_capacity(n_terms);
    for j in 0..n_terms {
        tr_hinv_s_per_term.push(fit.trace_a_inv(prep.s_list[j].view()));
    }
    let score_holder = ShapeAwareEnvelopeScore::<
        crate::family::OcatLoss,
        crate::family::IdentityLink,
        crate::family::OcatVariance,
        OcatInnerBuilder,
        FixedAtOneProfile,
        CholeskySolver,
    > {
        x_design: prep.x_design.clone(),
        y: y_arr.clone(),
        prior_weights: None,
        s_list: prep.s_list.clone().into(),
        s_blocks: Default::default(),
        family_base: crate::family::ocat_identity(Array1::zeros(n_cats.saturating_sub(2)), n_cats),
        rank_s_list: prep.rank_s_list.clone(),
        mp: prep.mp,
        log_pseudo_det_s_list: prep.log_pseudo_det_s_list.clone(),
        coords: CoordsKind::Identity,
        pirls_opts: PirlsOpts::default(),
        inner_builder: OcatInnerBuilder,
        profile: FixedAtOneProfile,
        _solver: PhantomData,
        accepted_state: std::cell::RefCell::new(None),
        last_eta: std::cell::RefCell::new(None),
        stats: crate::stats::FitStats::new(),
    };
    let family_ocat = crate::family::ocat_identity(
        {
            let mut a = Array1::<f64>::zeros(n_cats.saturating_sub(2));
            for k in 0..n_cats.saturating_sub(2) {
                a[k] = theta_arr[n_terms + k];
            }
            a
        },
        n_cats,
    );
    let rho_vec = rho_slice.to_vec();
    let grad_rho = score_holder.compute_rho_envelope_gradient(
        &fit,
        &family_ocat,
        &rho_vec,
        &bsb_per_term,
        &tr_hinv_s_per_term,
        1.0,
        None,
    );

    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("score", score)?;
    dict.set_item("beta", fit.beta.into_pyarray(py))?;
    dict.set_item("eta", fit.eta.into_pyarray(py))?;
    dict.set_item("deviance", fit.deviance)?;
    dict.set_item("bsb_total", bsb_total)?;
    dict.set_item("bsb_per_term", bsb_per_term)?;
    dict.set_item("log_det_h", log_det_h)?;
    dict.set_item("log_det_lambda_s", log_det_lambda_s)?;
    dict.set_item("mp", mp)?;
    dict.set_item("iters", fit.iterations)?;
    dict.set_item("converged", fit.converged)?;
    dict.set_item("grad_rho", grad_rho)?;
    Ok(dict)
}

pub(super) fn tweedie<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    theta: PyReadonlyArray1<'py, f64>,
    k_per_term: Vec<usize>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use crate::design::{Additive, DesignStrategy, TermSpec};
    use crate::family::tweedie_log;
    use crate::inner::{CholeskySolver, PirlsInner, PirlsOpts};
    use crate::traits::{InnerSolver, Loss};
    use ndarray::Array1;
    use std::marker::PhantomData;

    let y_arr: Array1<f64> = y.as_array().to_owned();
    let x_view: ArrayView2<f64> = x.as_array();
    let theta_arr: Array1<f64> = theta.as_array().to_owned();

    let terms: Vec<TermSpec> = k_per_term
        .iter()
        .enumerate()
        .map(|(i, &k)| TermSpec::Cr {
            col: i,
            k,
            pc: None,
            by: None,
        })
        .collect();
    check_response(x_view.nrows(), y_arr.view(), None).map_err(map_err)?;
    let prep = Additive { terms }.prepare(x_view).map_err(map_err)?;
    let n_terms = prep.s_list.len();
    if theta_arr.len() != n_terms + 2 {
        return Err(PyValueError::new_err(format!(
            "evaluate_reml_at_tweedie expects theta=[ρ_1..ρ_T, log_φ, p_transform] \
             (length {}); got {}",
            n_terms + 2,
            theta_arr.len()
        )));
    }
    let rho_slice: Array1<f64> = theta_arr.slice(ndarray::s![..n_terms]).to_owned();
    let shape_slice: Vec<f64> = theta_arr.iter().skip(n_terms).copied().collect();

    // Build the Tweedie family with the supplied shape params. Use any
    // valid init (p=1.5, φ=1.0); set_shape_params rewrites both.
    let mut family = tweedie_log(1.5, 1.0);
    family.set_shape_params(&shape_slice);
    let p_value = family.loss.p;
    let phi_value = family.loss.phi;

    // Per-family inner-PIRLS tolerance via the typed hook (Tweedie
    // currently uses the default 1e-9; the override pathway is in
    // place if v0.x parity ever needs tighter).
    let opts = PirlsOpts {
        dev_rel_tol: family.loss.pirls_dev_rel_tol(),
        ..PirlsOpts::default()
    };

    let inner = PirlsInner::<_, _, _, CholeskySolver> {
        x_design: prep.x_design.clone(),
        y: y_arr.clone(),
        prior_weights: None,
        s_list: prep.s_list.clone().into(),
        family: family.clone(),
        opts,
        _solver: PhantomData,
    };
    let fit = inner.fit(&rho_slice).map_err(map_err)?;

    // Score decomposition — mirrors `score/shape_aware.rs::score_value`
    // for Tweedie/OwnedByLossProfile. Apply the family's mgcv-style
    // rank adjustment so the diagnostic matches the outer-Newton
    // path. Tweedie's default `score_rank_adjustment() = 0`; the
    // typed hook lets future families override.
    let rank_adj = family.loss.score_rank_adjustment();
    let mut bsb_total = 0.0_f64;
    let mut bsb_per_term: Vec<f64> = Vec::with_capacity(n_terms);
    let mut log_det_lambda_s = 0.0_f64;
    for j in 0..n_terms {
        let s_beta = prep.s_list[j].dot(&fit.beta);
        let bsb_j: f64 = fit.beta.iter().zip(s_beta.iter()).map(|(a, b)| a * b).sum();
        bsb_per_term.push(bsb_j);
        let lambda_j = rho_slice[j].exp();
        bsb_total += lambda_j * bsb_j;
        let adj_rank_j = ((prep.rank_s_list[j] as i32 + rank_adj).max(1)) as f64;
        log_det_lambda_s += adj_rank_j * rho_slice[j] + prep.log_pseudo_det_s_list[j];
    }
    let dp = fit.deviance + bsb_total;
    let log_det_h = fit.log_det_a();
    let mp = prep.mp;

    // OwnedByLossProfile reads φ live off the family — same as the
    // shape-aware score body.
    let phi = phi_value.max(1e-12);

    // Saturated log-lik: Σ_i ls_i(y_i; φ, p).
    let ls_sum: f64 = y_arr
        .iter()
        .map(|&yi| family.loss.saturated_log_lik(yi, phi))
        .sum();

    // One definition of the score, shared with the fitter — a diagnostic
    // that re-derives it is not a diagnostic of it.
    let score =
        crate::score::reml_score_from_parts(dp, phi, mp, log_det_h, log_det_lambda_s, ls_sum);

    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("score", score)?;
    dict.set_item("beta", fit.beta.clone().into_pyarray(py))?;
    dict.set_item("eta", fit.eta.clone().into_pyarray(py))?;
    dict.set_item("mu", fit.mu.clone().into_pyarray(py))?;
    dict.set_item("deviance", fit.deviance)?;
    dict.set_item("bsb_total", bsb_total)?;
    dict.set_item("bsb_per_term", bsb_per_term)?;
    dict.set_item("dp", dp)?;
    dict.set_item("log_det_h", log_det_h)?;
    dict.set_item("log_det_lambda_s", log_det_lambda_s)?;
    dict.set_item("ls", ls_sum)?;
    dict.set_item("phi", phi)?;
    dict.set_item("p", p_value)?;
    dict.set_item("mp", mp)?;
    dict.set_item("iters", fit.iterations)?;
    dict.set_item("converged", fit.converged)?;
    Ok(dict)
}

pub(super) fn scat<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    theta: PyReadonlyArray1<'py, f64>,
    k_per_term: Vec<usize>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use crate::design::{Additive, DesignStrategy, TermSpec};
    use crate::family::tdist_identity;
    use crate::inner::{CholeskySolver, PirlsInner, PirlsOpts};
    use crate::traits::{InnerSolver, Loss};
    use ndarray::Array1;
    use std::marker::PhantomData;

    let y_arr: Array1<f64> = y.as_array().to_owned();
    let x_view: ArrayView2<f64> = x.as_array();
    let theta_arr: Array1<f64> = theta.as_array().to_owned();

    let terms: Vec<TermSpec> = k_per_term
        .iter()
        .enumerate()
        .map(|(i, &k)| TermSpec::Cr {
            col: i,
            k,
            pc: None,
            by: None,
        })
        .collect();
    check_response(x_view.nrows(), y_arr.view(), None).map_err(map_err)?;
    let prep = Additive { terms }.prepare(x_view).map_err(map_err)?;
    let n_terms = prep.s_list.len();
    if theta_arr.len() != n_terms + 2 {
        return Err(PyValueError::new_err(format!(
            "evaluate_reml_at_scat expects theta=[ρ_1..ρ_T, log_σ², log(ν-2)] \
             (length {}); got {}",
            n_terms + 2,
            theta_arr.len()
        )));
    }
    let rho_slice: Array1<f64> = theta_arr.slice(ndarray::s![..n_terms]).to_owned();
    let shape_slice: Vec<f64> = theta_arr.iter().skip(n_terms).copied().collect();

    // Build the TDist family with the supplied shape params. Use any
    // valid init (ν=5, σ²=1); set_shape_params rewrites both.
    let mut family = tdist_identity(5.0, 1.0);
    family.set_shape_params(&shape_slice);
    let nu_value = family.loss.nu;
    let sigma2_value = family.loss.sigma2;

    // Per-family inner-PIRLS tolerance via the typed hook.
    let opts = PirlsOpts {
        dev_rel_tol: family.loss.pirls_dev_rel_tol(),
        ..PirlsOpts::default()
    };

    let inner = PirlsInner::<_, _, _, CholeskySolver> {
        x_design: prep.x_design.clone(),
        y: y_arr.clone(),
        prior_weights: None,
        s_list: prep.s_list.clone().into(),
        family: family.clone(),
        opts,
        _solver: PhantomData,
    };
    let fit = inner.fit(&rho_slice).map_err(map_err)?;

    // Score decomposition — mirrors `score/shape_aware.rs::score_value`
    // for TDist/FixedAtOneProfile. Apply the family's mgcv-style
    // rank adjustment so the diagnostic matches the outer-Newton path.
    // TDist's default `score_rank_adjustment() = 0`; the typed hook
    // lets future families override.
    let rank_adj = family.loss.score_rank_adjustment();
    let mut bsb_total = 0.0_f64;
    let mut bsb_per_term: Vec<f64> = Vec::with_capacity(n_terms);
    let mut log_det_lambda_s = 0.0_f64;
    for j in 0..n_terms {
        let s_beta = prep.s_list[j].dot(&fit.beta);
        let bsb_j: f64 = fit.beta.iter().zip(s_beta.iter()).map(|(a, b)| a * b).sum();
        bsb_per_term.push(bsb_j);
        let lambda_j = rho_slice[j].exp();
        bsb_total += lambda_j * bsb_j;
        let adj_rank_j = ((prep.rank_s_list[j] as i32 + rank_adj).max(1)) as f64;
        log_det_lambda_s += adj_rank_j * rho_slice[j] + prep.log_pseudo_det_s_list[j];
    }
    let dp = fit.deviance + bsb_total;
    // Same `log|H|` precedence as `ShapeAwareEnvelopeScore` — this
    // diagnostic has to evaluate the SAME criterion the fitter optimises,
    // or a profile taken with it is a profile of a different function.
    let prior_w_ones = Array1::<f64>::ones(fit.n);
    let log_det_h = crate::inner::pirls::score_log_det_h(
        &family,
        &y_arr,
        &fit.eta,
        &fit.mu,
        &prior_w_ones,
        &prep.x_design,
        &prep.s_list,
        &crate::design::penalty_blocks(&prep.s_list),
        &Array1::from(rho_slice.to_vec()),
        &fit,
    );
    let mp = prep.mp;

    // FixedAtOneProfile sets φ=1 for scat — σ² lives inside the loss.
    let phi: f64 = 1.0;

    // Saturated log-lik: Σ_i ls_i(y_i; sigma2, nu). For scat this is
    // location-scale, independent of y — same formula v0.x uses
    // (`pirls/mod.rs:521-528`).
    let ls_sum: f64 = y_arr
        .iter()
        .map(|&yi| family.loss.saturated_log_lik(yi, phi))
        .sum();

    // One definition of the score, shared with the fitter — a diagnostic
    // that re-derives it is not a diagnostic of it.
    let score =
        crate::score::reml_score_from_parts(dp, phi, mp, log_det_h, log_det_lambda_s, ls_sum);

    // Analytic gradient from the SAME score type the outer Newton drives,
    // so a diagnostic FD compares against what the optimiser is actually
    // handed rather than a re-derivation. Needed because the shape axes are
    // a catastrophic cancellation: on the real sale_date term the log-sigma2
    // gradient is 310.000 - 306.534 - 3.467 = -8.7e-4, a residual 3e-6 the
    // size of its own terms, so nothing but the real gradient will do.
    let grad_vec: crate::error::Result<Vec<f64>> = {
        use crate::score::{FixedAtOneProfile, PirlsInnerBuilder, ShapeAwareEnvelopeScore};
        use crate::traits::{CoordsKind, ScoreDerivatives};
        let holder = ShapeAwareEnvelopeScore::<
            crate::family::TDist,
            crate::family::IdentityLink,
            crate::family::TVariance,
            PirlsInnerBuilder,
            FixedAtOneProfile,
            CholeskySolver,
        > {
            x_design: prep.x_design.clone(),
            y: y_arr.clone(),
            prior_weights: None,
            s_list: prep.s_list.clone().into(),
            s_blocks: Default::default(),
            family_base: tdist_identity(5.0, 1.0),
            rank_s_list: prep.rank_s_list.clone(),
            mp: prep.mp,
            log_pseudo_det_s_list: prep.log_pseudo_det_s_list.clone(),
            coords: CoordsKind::Identity,
            pirls_opts: PirlsOpts {
                dev_rel_tol: family.loss.pirls_dev_rel_tol(),
                ..PirlsOpts::default()
            },
            inner_builder: PirlsInnerBuilder,
            profile: FixedAtOneProfile,
            _solver: PhantomData,
            accepted_state: std::cell::RefCell::new(None),
            last_eta: std::cell::RefCell::new(None),
            stats: crate::stats::FitStats::new(),
        };
        holder.value_and_grad(&theta_arr).map(|(_v, g)| g.to_vec())
    };

    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("score", score)?;
    // Report the failure instead of omitting the key: a caller defaulting a
    // missing `grad` to NaN cannot tell "not computed" from "computed NaN".
    match grad_vec {
        Ok(g) => dict.set_item("grad", g)?,
        Err(e) => dict.set_item("grad_error", format!("{e}"))?,
    }
    dict.set_item("beta", fit.beta.clone().into_pyarray(py))?;
    dict.set_item("eta", fit.eta.clone().into_pyarray(py))?;
    dict.set_item("mu", fit.mu.clone().into_pyarray(py))?;
    dict.set_item("deviance", fit.deviance)?;
    dict.set_item("bsb_total", bsb_total)?;
    dict.set_item("bsb_per_term", bsb_per_term)?;
    dict.set_item("dp", dp)?;
    dict.set_item("log_det_h", log_det_h)?;
    dict.set_item("log_det_lambda_s", log_det_lambda_s)?;
    dict.set_item("ls", ls_sum)?;
    dict.set_item("nu", nu_value)?;
    dict.set_item("sigma2", sigma2_value)?;
    dict.set_item("mp", mp)?;
    dict.set_item("iters", fit.iterations)?;
    dict.set_item("converged", fit.converged)?;
    Ok(dict)
}

pub(super) fn negbin<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    theta: PyReadonlyArray1<'py, f64>,
    k_per_term: Vec<usize>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use crate::design::{Additive, DesignStrategy, TermSpec};
    use crate::family::negbin_log;
    use crate::inner::{CholeskySolver, PirlsInner, PirlsOpts};
    use crate::traits::{InnerSolver, Loss};
    use ndarray::Array1;
    use std::marker::PhantomData;

    let y_arr: Array1<f64> = y.as_array().to_owned();
    let x_view: ArrayView2<f64> = x.as_array();
    let theta_arr: Array1<f64> = theta.as_array().to_owned();

    let terms: Vec<TermSpec> = k_per_term
        .iter()
        .enumerate()
        .map(|(i, &k)| TermSpec::Cr {
            col: i,
            k,
            pc: None,
            by: None,
        })
        .collect();
    check_response(x_view.nrows(), y_arr.view(), None).map_err(map_err)?;
    let prep = Additive { terms }.prepare(x_view).map_err(map_err)?;
    let n_terms = prep.s_list.len();
    if theta_arr.len() != n_terms + 1 {
        return Err(PyValueError::new_err(format!(
            "evaluate_reml_at_negbin expects theta=[ρ_1..ρ_T, log_θ] \
             (length {}); got {}",
            n_terms + 1,
            theta_arr.len()
        )));
    }
    let rho_slice: Array1<f64> = theta_arr.slice(ndarray::s![..n_terms]).to_owned();
    let shape_slice: Vec<f64> = theta_arr.iter().skip(n_terms).copied().collect();

    // Build the NegBin family with the supplied shape param. Use any
    // valid init (θ=2.0); set_shape_params rewrites it.
    let mut family = negbin_log(2.0);
    family.set_shape_params(&shape_slice);
    let theta_value = family.loss.theta;

    // Per-family inner-PIRLS tolerance via the typed hook (uses
    // `NegBin::pirls_dev_rel_tol` — overridable per family without
    // touching the diagnostic).
    let opts = PirlsOpts {
        dev_rel_tol: family.loss.pirls_dev_rel_tol(),
        ..PirlsOpts::default()
    };

    let inner = PirlsInner::<_, _, _, CholeskySolver> {
        x_design: prep.x_design.clone(),
        y: y_arr.clone(),
        prior_weights: None,
        s_list: prep.s_list.clone().into(),
        family: family.clone(),
        opts,
        _solver: PhantomData,
    };
    let fit = inner.fit(&rho_slice).map_err(map_err)?;

    // Score decomposition — mirrors `score/shape_aware.rs::score_value`
    // for NegBin/FixedAtOneProfile. Apply the family's mgcv-style rank
    // adjustment so the diagnostic matches the outer-Newton path.
    // NegBin's `score_rank_adjustment()` is family-overridable; the
    // typed hook lets the value flow through both the score body and
    // this diagnostic by construction.
    let rank_adj = family.loss.score_rank_adjustment();
    let mut bsb_total = 0.0_f64;
    let mut bsb_per_term: Vec<f64> = Vec::with_capacity(n_terms);
    let mut log_det_lambda_s = 0.0_f64;
    for j in 0..n_terms {
        let s_beta = prep.s_list[j].dot(&fit.beta);
        let bsb_j: f64 = fit.beta.iter().zip(s_beta.iter()).map(|(a, b)| a * b).sum();
        bsb_per_term.push(bsb_j);
        let lambda_j = rho_slice[j].exp();
        bsb_total += lambda_j * bsb_j;
        let adj_rank_j = ((prep.rank_s_list[j] as i32 + rank_adj).max(1)) as f64;
        log_det_lambda_s += adj_rank_j * rho_slice[j] + prep.log_pseudo_det_s_list[j];
    }
    let dp = fit.deviance + bsb_total;
    // log|H| — `fit.log_det_a()` returns the Fisher-W A's log|det|
    // via the stored factorisation. When `use_newton_irls() = true`
    // we lazily compute the Newton-W path via the trait method
    // (mgcv_rust port: Newton-A is built at score time, not PIRLS
    // time — see `src/reml/mod.rs:460-483`). Mirrors the score body
    // in `envelope.rs`.
    let log_det_h = inner
        .lazy_newton_log_det_h(
            &fit,
            &rho_slice,
            &crate::design::penalty_blocks(&prep.s_list),
        )
        .unwrap_or_else(|| fit.log_det_a());
    let mp = prep.mp;

    // FixedAtOneProfile: φ=1 for NegBin (dispersion lives in θ).
    let phi: f64 = 1.0;

    // Saturated NB log-lik per `negbin.rs::saturated_log_lik`. v0.x's
    // closed form keeps the lgamma(y+θ)-lgamma(θ) θ-dependent block
    // and the y·log(y/(y+θ)) + θ·log(θ/(y+θ)) terms; the lgamma(y+1)
    // term is dropped (constant in θ). The two-engine score comparison
    // already accounts for the dropped constant — both sides drop it.
    let ls_sum: f64 = y_arr
        .iter()
        .map(|&yi| family.loss.saturated_log_lik(yi, phi))
        .sum();

    // One definition of the score, shared with the fitter — a diagnostic
    // that re-derives it is not a diagnostic of it.
    let score =
        crate::score::reml_score_from_parts(dp, phi, mp, log_det_h, log_det_lambda_s, ls_sum);

    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("score", score)?;
    dict.set_item("beta", fit.beta.clone().into_pyarray(py))?;
    dict.set_item("eta", fit.eta.clone().into_pyarray(py))?;
    dict.set_item("mu", fit.mu.clone().into_pyarray(py))?;
    dict.set_item("deviance", fit.deviance)?;
    dict.set_item("bsb_total", bsb_total)?;
    dict.set_item("bsb_per_term", bsb_per_term)?;
    dict.set_item("dp", dp)?;
    dict.set_item("log_det_h", log_det_h)?;
    dict.set_item("log_det_lambda_s", log_det_lambda_s)?;
    dict.set_item("ls", ls_sum)?;
    dict.set_item("theta", theta_value)?;
    dict.set_item("mp", mp)?;
    dict.set_item("iters", fit.iterations)?;
    dict.set_item("converged", fit.converged)?;
    Ok(dict)
}
