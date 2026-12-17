//! Quantile/ELF fit helper — qgam warm start + ArmijoElfInner.
//!
//! `fit_quantile_from_prep` is the shared ELF driver consumed by the
//! `FamilyFitWithSolver` impl for `ElfLoss` in `canonical.rs`. Not a
//! public entry point — the canonical surface is `gamrs::fit(...)`.

use std::marker::PhantomData;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::design::{penalty_space, shared_coef_groups, PreparedDesign};
use crate::error::{GamrsError, Result};
use crate::family::{elf_identity, ElfLoss};
use crate::inner::{ArmijoElfInner, ArmijoElfOpts, DesignMatrix, GaussianInnerFit, LinearSolver};
use crate::outer::NewtonWithHalving;
use crate::score::{EnvelopeScore, FixedAtOneProfile};
use crate::traits::{InnerSolver, OuterSolver};

use super::{compute_vcov, FittedGam, LinkKind};

/// qgam-style warm start (v0.x `fit_pirls_quantile_impl` Steps 1-4):
/// Gaussian-init β + empirical τ-quantile shift. Returns `(β_init,
/// σ̂_residuals²)` — `σ̂²` feeds the (σ, λ_elf) heuristic in
/// `derive_elf_sigma_lambda`.
fn qgam_warm_start(
    prep: &PreparedDesign,
    y: ArrayView1<f64>,
    prior_weights: Option<ArrayView1<f64>>,
    tau: f64,
) -> Result<(Array1<f64>, f64)> {
    use crate::inner::{chol_back_solve, chol_forward_solve};
    use ndarray_linalg::{Cholesky, UPLO};

    let n = y.len();
    let p = prep.x_design.ncols();

    // 1) Solve the (prior-weighted) Gaussian at λ_pen = 1 (default outer start).
    let wx: Option<Array2<f64>> =
        prior_weights.map(|w| &*prep.x_design * &w.view().insert_axis(ndarray::Axis(1)));
    let xtx: Array2<f64> = match &wx {
        Some(wx) => prep.x_design.t().dot(wx),
        None => prep.x_design.t().dot(&*prep.x_design),
    };
    // S_total at ρ = 0 (i.e. λ_j = 1 for every term). `combined_s` with a
    // zero rho of length `s_list.len()` yields `Σ_j S_j` (each `exp(0)=1`),
    // so this warm start is correct for both single- and multi-smooth.
    let rho_init: Array1<f64> = Array1::zeros(prep.s_list.len());
    let s_total_init = crate::design::combined_s(&prep.s_list, &rho_init, prep.x_design.ncols());
    let mut a_gauss = &xtx + &s_total_init;
    let mut max_diag = 1.0_f64;
    for i in 0..p {
        max_diag = max_diag.max(a_gauss[[i, i]].abs());
    }
    let ridge_g = 1e-7 * max_diag;
    for i in 0..p {
        a_gauss[[i, i]] += ridge_g;
    }
    let xty: Array1<f64> = match &wx {
        Some(wx) => wx.t().dot(&y),
        None => prep.x_design.t().dot(&y.to_owned()),
    };
    let chol_g = a_gauss
        .cholesky(UPLO::Lower)
        .map_err(|e| GamrsError::SingularSystem(format!("ELF warm-start Cholesky: {e}")))?;
    let zg = chol_forward_solve(&chol_g, xty.view());
    let beta_gauss = chol_back_solve(&chol_g, zg.view());

    // 2) Residuals + variance.
    let mu_gauss: Array1<f64> = prep.x_design.dot(&beta_gauss);
    let r_vec: Vec<f64> = y
        .iter()
        .zip(mu_gauss.iter())
        .map(|(&yi, &mi)| yi - mi)
        .collect();
    let sigma2_hat = match prior_weights {
        Some(w) => {
            r_vec
                .iter()
                .zip(w)
                .map(|(&ri, &wi)| wi * ri * ri)
                .sum::<f64>()
                / w.sum()
        }
        None => r_vec.iter().map(|&ri| ri * ri).sum::<f64>() / (n as f64).max(1.0),
    };

    // 3) Empirical τ-quantile of residuals → per-obs constant shift on η.
    let mut r_sorted = r_vec.clone();
    r_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let qi_r = ((n as f64 - 1.0) * tau).round() as usize;
    let q_r = r_sorted[qi_r.min(n.max(1) - 1)];

    // 4) β_init = β_gauss + (X'X + λS + ridge)⁻¹ · X'·(q_r · 1)
    let q_const = Array1::from_elem(n, q_r);
    let xtq = prep.x_design.t().dot(&q_const);
    let zq = chol_forward_solve(&chol_g, xtq.view());
    let delta_beta = chol_back_solve(&chol_g, zq.view());
    let beta_init: Array1<f64> = &beta_gauss + &delta_beta;

    Ok((beta_init, sigma2_hat))
}

/// Pick `(σ, λ_elf)` for the ELF loss. Uses qgam's `co` formula with
/// `err=0.05` and a τ-tail widening factor when the caller passes
/// non-positive `init_sigma` / `init_lambda`.
fn derive_elf_sigma_lambda(
    init_sigma: f64,
    init_lambda: f64,
    sigma2_hat: f64,
    tau: f64,
) -> (f64, f64) {
    if init_sigma > 0.0 {
        let lambda_eff = if init_lambda > 0.0 {
            init_lambda
        } else {
            init_sigma
        };
        return (init_sigma, lambda_eff);
    }
    let err = 0.05_f64;
    let sigma2_floor = sigma2_hat.max(1e-6);
    let co_default =
        err * (2.0 * std::f64::consts::PI * sigma2_floor).sqrt() / (2.0 * 2.0_f64.ln());
    let tail_scale = (1.0 / (4.0 * tau * (1.0 - tau))).max(1.0);
    let sigma_auto = co_default * tail_scale;
    let lambda_auto = if init_lambda > 0.0 {
        init_lambda
    } else {
        sigma_auto
    };
    (sigma_auto, lambda_auto)
}

/// Population standard deviation of `y`, weighted by the prior weights when
/// given (rows of weight 0 do not set the units), or 1 when it is zero or not
/// finite. All-one weights give the unweighted value bit for bit.
pub(crate) fn response_scale(y: ArrayView1<f64>, prior_weights: Option<ArrayView1<f64>>) -> f64 {
    let sd = match prior_weights {
        Some(w) => {
            let total = w.sum();
            let mean = (&y * &w).sum() / total;
            (y.iter()
                .zip(w)
                .map(|(&v, &wi)| wi * (v - mean) * (v - mean))
                .sum::<f64>()
                / total)
                .sqrt()
        }
        None => {
            let n = y.len().max(1) as f64;
            let mean = y.sum() / n;
            (y.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt()
        }
    };
    if sd.is_finite() && sd > 0.0 {
        sd
    } else {
        1.0
    }
}

/// One ELF REML fit at fixed `(τ, σ, λ)`, on a response already in the units
/// the caller fits in. The pieces the calibration of σ reads as well as the
/// driver below: the converged inner fit at the outer optimum.
pub(crate) struct ElfReml<S: LinearSolver> {
    pub outer: crate::traits::OuterFit,
    /// The inner fit in the basis of [`penalty_space`](crate::design::penalty_space):
    /// [`ElfReml::beta`] and [`ElfReml::a_inv`] are in the design's.
    pub fit: GaussianInnerFit<S>,
    pub stats: crate::stats::FitStatsSnapshot,
    /// `β = tβ̃`, `t` orthogonal.
    pub t: Array2<f64>,
}

impl<S: LinearSolver> ElfReml<S> {
    pub fn beta(&self) -> Array1<f64> {
        self.t.dot(&self.fit.beta)
    }

    /// `A⁻¹`, the posterior covariance of β.
    pub fn a_inv(&self) -> Array2<f64> {
        self.t.dot(self.fit.a_inv_ref()).dot(&self.t.t())
    }
}

/// Where an ELF REML fit starts: the outer `ρ` and the inner `β`.
pub(crate) struct ElfStart {
    pub rho: Array1<f64>,
    pub beta: Array1<f64>,
}

pub(crate) fn elf_reml<S: LinearSolver, O: OuterSolver>(
    prep: &PreparedDesign,
    y: ArrayView1<f64>,
    prior_weights: Option<ArrayView1<f64>>,
    loss: ElfLoss,
    start: ElfStart,
    outer_solver: &O,
) -> Result<ElfReml<S>> {
    // Fitted in mgcv's total penalty space, as `gam.fit4` fits.
    let (t, s_list) = penalty_space(prep.x_design.ncols(), &prep.s_list, &prep.rank_s_list)?;
    let inner = ArmijoElfInner::<S> {
        x_design: DesignMatrix::new(prep.x_design.dot(&t)),
        y: y.to_owned(),
        prior_weights: prior_weights.map(|w| w.to_owned()),
        s_list: s_list.clone(),
        family: elf_identity(loss.tau, loss.sigma, loss.lambda),
        opts: ArmijoElfOpts::default(),
        beta_init: Some(t.t().dot(&start.beta)),
        _solver: PhantomData,
    };
    let score = EnvelopeScore::<ElfLoss, ArmijoElfInner<S>, FixedAtOneProfile, S>::with_inner(
        inner,
        loss,
        FixedAtOneProfile,
        y.to_owned(),
        s_list,
        prep.rank_s_list.clone(),
        prep.mp,
        prep.log_pseudo_det_s_list.clone(),
    );

    let outer = outer_solver.minimize(&score, start.rho)?;

    let cold: GaussianInnerFit<S> = score.inner.fit(&outer.theta)?;
    // An unconverged cold solve is redone from where the search left off, as in driver.rs.
    let fit = if cold.converged {
        cold
    } else {
        let warm = score.ift_propagated_beta(&outer.theta).unwrap_or(cold.beta);
        score.inner.fit_warm(&outer.theta, Some(&warm))?
    };
    Ok(ElfReml {
        outer,
        fit,
        stats: score.stats.snapshot(),
        t,
    })
}

pub(crate) fn check_tau(tau: f64) -> Result<()> {
    if tau > 0.0 && tau < 1.0 {
        return Ok(());
    }
    Err(GamrsError::InvalidParameter(format!(
        "Quantile (ELF) tau must be in the open interval (0, 1) — \
         0/1 are degenerate (point mass at min/max); got tau={tau}"
    )))
}

/// Prior weights of a quantile fit: finite, non-negative, not all zero. Each
/// multiplies its row's ELF deviance, as in qgam's `elf`, so they are not
/// normalised: scaling them all by `c` is the fit at σ/c.
pub(crate) fn check_prior_weights(prior_weights: Option<ArrayView1<f64>>) -> Result<()> {
    let Some(w) = prior_weights else {
        return Ok(());
    };
    if let Some(&bad) = w.iter().find(|v| !(v.is_finite() && **v >= 0.0)) {
        return Err(GamrsError::InvalidParameter(format!(
            "quantile (ELF) prior weights must be finite and >= 0; got {bad}"
        )));
    }
    if w.sum() <= 0.0 {
        return Err(GamrsError::InvalidParameter(
            "quantile (ELF) prior weights are all zero".into(),
        ));
    }
    Ok(())
}

/// σ and λ are positive, or 0 to have them derived from the data.
fn check_elf_scale(sigma: f64, lambda: f64) -> Result<()> {
    for (name, v) in [("sigma", sigma), ("lambda", lambda)] {
        if !(v >= 0.0 && v.is_finite()) {
            return Err(GamrsError::InvalidParameter(format!(
                "quantile (ELF) {name} must be > 0, or 0 to derive it from the data; got {v}"
            )));
        }
    }
    Ok(())
}

/// ELF (quantile) driver. `tau`, `init_sigma`, `init_lambda` are read
/// off `family.loss` at the canonical dispatch site.
pub(crate) fn fit_quantile_from_prep<S: LinearSolver>(
    prep: PreparedDesign,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    prior_weights: Option<ArrayView1<f64>>,
    tau: f64,
    init_sigma: f64,
    init_lambda: f64,
) -> Result<FittedGam> {
    check_tau(tau)?;
    check_prior_weights(prior_weights)?;
    check_elf_scale(init_sigma, init_lambda)?;

    // Fit in units of sd(y). The ELF working weights scale as 1/y², so in raw
    // units the optimal λ moves by 1/c² when y is multiplied by c, while the
    // outer Newton starts at ρ = 0 inside a fixed box: on house prices in
    // dollars it stopped at λ ≈ 1 with the smooth shrunk to nothing. A
    // quantile is equivariant to rescaling y, so the fit is done on y/s and
    // mapped back.
    let y_scale = response_scale(y, prior_weights);
    let y_std: Array1<f64> = y.mapv(|v| v / y_scale);
    let (beta, sigma2_hat) = qgam_warm_start(&prep, y_std.view(), prior_weights, tau)?;
    let (sigma, lambda) =
        derive_elf_sigma_lambda(init_sigma / y_scale, init_lambda / y_scale, sigma2_hat, tau);
    let loss = ElfLoss { tau, sigma, lambda };
    let start = ElfStart {
        rho: Array1::zeros(prep.s_list.len()),
        beta,
    };
    crate::outer::reject_unsupported_algorithm("quantile (ELF)")?;
    let outer = NewtonWithHalving::new(crate::outer::resolve_tuning(&loss).to_newton_opts());
    let reml = elf_reml::<S, _>(&prep, y_std.view(), prior_weights, loss, start, &outer)?;
    Ok(elf_fitted_gam(prep, x.nrows(), reml, sigma, y_scale))
}

/// The `FittedGam` of an ELF REML fit made in units of `y_scale`.
pub(crate) fn elf_fitted_gam<S: LinearSolver>(
    prep: PreparedDesign,
    n: usize,
    reml: ElfReml<S>,
    sigma: f64,
    y_scale: f64,
) -> FittedGam {
    let beta = reml.beta();
    let ElfReml {
        outer,
        fit,
        stats,
        t,
    } = reml;
    // edf = diag(A⁻¹X'WX) summed (the ELF fit has no separate Fisher pair).
    // The fit's basis rotates each smooth's coefficients among themselves,
    // so each smooth's sum is the same in the design's.
    let xtwx = DesignMatrix::new(prep.x_design.dot(&t))
        .split()
        .xtwx(fit.a_weights.view());
    let f_diag = (fit.a_inv_ref() * &xtwx).sum_axis(Axis(1));
    let edf = f_diag.sum();
    let edf_per_term = shared_coef_groups(&prep.s_list, &prep.rank_s_list)
        .iter()
        .map(|g| g.coefs.iter().map(|&i| f_diag[i]).sum())
        .collect();

    // scale = σ (the ELF likelihood scale). Quantile users want it for
    // diagnostics; mgcv reports `scale = 1`, we deliberately diverge. The
    // covariance does not take it: the loss is already divided by σ, so
    // A = X'WX + λS is the posterior precision and Vp = A⁻¹, as mgcv's.
    // Back to the units of y: β and σ scale by s; the working weights carry
    // 1/s², so the raw-unit λ is λ/s² and A⁻¹ picks up s².
    let vcov = t.dot(&compute_vcov(&fit, 1.0)).dot(&t.t()) * y_scale.powi(2);
    let rho_vec: Array1<f64> = outer.theta.mapv(|r| r - 2.0 * y_scale.ln());
    let lambda_vec: Array1<f64> = rho_vec.iter().map(|&r| r.exp()).collect();
    FittedGam {
        beta: beta * y_scale,
        rho: rho_vec,
        lambda: lambda_vec,
        scale: sigma * y_scale,
        edf_total: edf,
        edf_per_term,
        n,
        n_iters: outer.iterations,
        converged: outer.converged && fit.converged,
        reml_value: outer.value,
        predictor: prep.predictor,
        vcov,
        link_kind: LinkKind::Identity,
        shape_params: Array1::zeros(0),
        stats,
    }
}
