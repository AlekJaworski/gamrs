//! Armijo-backtracking IRLS for ELF (Extended Log-F) quantile families.
//!
//! Ported from v0.x `fit_pirls_quantile` (`src/pirls/mod.rs:2397-2723`).
//!
//! Internally uses a safety-ridge Cholesky for the per-iter linear solve
//! (mgcv's `pirls_ridge_scale` shape — saturation can collapse ELF working
//! weights to ~0, and a tiny diagonal lift is the documented stabiliser).
//! The **emitted** `GaussianInnerFit<S>` uses the configured `S` backend
//! by re-factoring `A` once at convergence; this keeps the score body
//! backend-consistent without losing the in-loop safety ridge.

use std::marker::PhantomData;

use ndarray::{Array1, Array2};
use ndarray_linalg::Cholesky;

use crate::error::{GamrsError, Result};
use crate::family::{ElfLoss, ElfVariance, Family, IdentityLink};
use crate::traits::InnerSolver;

use super::{
    add_penalty, chol_back_solve, chol_forward_solve, cholesky_with_safety_ridge, CholeskySolver,
    GaussianInnerFit, LinearSolver,
};

/// `InnerSolver` for the qgam-style Quantile/ELF family.
///
/// At residual `r = y - η` (identity link), the ELF working IRLS
/// quantities derived analytically (Fasiolo et al. 2021):
///
/// ```text
///   s_i = sigmoid((y_i - η_i) / λ)
///   w_i = s_i(1 - s_i) / (σ λ)        (PSD Hessian; can go to 0 at saturation)
///   g_i = (s_i - (1 - τ)) / σ          ("working gradient", bounded)
///   Newton step solves: (X' W X + λ_pen S) β = X' (W·η + g)
/// ```
///
/// Reform of `X' W z` with `z = η + g/w` to avoid divide-by-zero when
/// `w → 0` at saturation. Per-iter Armijo backtracking on the penalised
/// ELF deviance — at extreme τ the full Newton step can overshoot into
/// the logistic's saturation regime and diverge on the next solve; the
/// halving prevents that.
///
/// Returns `GaussianInnerFit<S>` so it composes with `EnvelopeScore`.
pub struct ArmijoElfInner<S: LinearSolver = CholeskySolver> {
    pub x_design: crate::inner::DesignMatrix,
    pub y: Array1<f64>,
    pub prior_weights: Option<Array1<f64>>,
    /// Per-term penalty blocks. Multi-smooth quantile is supported: `fit`
    /// combines them as `Σ_j exp(ρ_j) S_j` via `combined_s` (one entry per
    /// smoothing parameter), and the Armijo objective penalises with that
    /// `s_total` — so the loop below is term-count agnostic.
    pub s_list: Vec<Array2<f64>>,
    /// Family carries (τ, σ, λ). Prior weights multiply each row's ELF
    /// deviance, as in qgam's `elf` (`2·wt·term/σ`), and so its gradient,
    /// working weight and their η-derivatives.
    pub family: Family<ElfLoss, IdentityLink, ElfVariance>,
    pub opts: ArmijoElfOpts,
    /// Warm-start β. When supplied, skips the Gaussian-init linear solves
    /// inside `fit`. Used by the `fit_quantile_cr` driver to seed the
    /// τ-shifted Gaussian fit per v0.x's qgam-style warm start.
    pub beta_init: Option<Array1<f64>>,
    /// Where the last converged fit ended: the next one starts there, as
    /// mgcv's outer iteration passes `start` on.
    pub last_beta: std::cell::RefCell<Option<Array1<f64>>>,
    pub _solver: PhantomData<S>,
}

#[derive(Clone)]
pub struct ArmijoElfOpts {
    pub max_iters: usize,
    /// Max-β-change tolerance for convergence (mirrors v0.x).
    pub tol: f64,
    /// Max Armijo backtracking halvings per iteration. v0.x uses 20.
    pub max_halvings: usize,
}

impl Default for ArmijoElfOpts {
    fn default() -> Self {
        Self {
            max_iters: 200,
            tol: 1e-7,
            max_halvings: 20,
        }
    }
}

impl<S: LinearSolver> InnerSolver for ArmijoElfInner<S> {
    type Fit = GaussianInnerFit<S>;

    fn prior_weights(&self) -> Option<&Array1<f64>> {
        self.prior_weights.as_ref()
    }

    fn fit(&self, rho: &Array1<f64>) -> Result<Self::Fit> {
        debug_assert_eq!(
            rho.len(),
            self.s_list.len(),
            "ArmijoElfInner: rho length {} must equal s_list length {}",
            rho.len(),
            self.s_list.len()
        );
        let s_total = crate::design::combined_s(&self.s_list, rho, self.x_design.ncols());
        self.armijo_loop(s_total)
    }

    /// The ELF working weight depends on β, so `log|A|` does too: without
    /// this term the outer search stops where the β-frozen gradient vanishes,
    /// not at mgcv's LAML optimum. Identity link and Newton weights make `A`
    /// the exact penalised Hessian, so `dβ̂/dρ_k = −λ_k A⁻¹ S_k β̂`.
    fn fisher_log_det_beta_chain(
        &self,
        fit: &Self::Fit,
        rho: &Array1<f64>,
        s_blocks: &[crate::design::PenaltyBlock],
    ) -> Option<Vec<f64>> {
        let dw_deta = fit.dw_deta.as_ref()?;
        let xs = self.x_design.split();
        let a_inv = fit.a_inv_ref();
        let lev = fit.leverage(&self.x_design);
        Some(
            (self.s_list.iter().zip(s_blocks).enumerate())
                .map(|(k, (s_k, b))| {
                    let rhs = b
                        .s_dot(s_k.view(), fit.beta.view())
                        .mapv(|v| -rho[k].exp() * v);
                    let db = a_inv.dot(&rhs);
                    (dw_deta * &xs.dot_vec(db.view()) * lev).sum()
                })
                .collect(),
        )
    }

    /// The exact `∂²log|A|/∂ρ∂ρ'`: `A` is the penalised Hessian of the ELF
    /// objective, so it is the Newton form, with `∂²W/∂η² = u(1−6u)/(λ³σ)`,
    /// `u = s(1−s)`. qgam's small σ makes the second-order weight terms
    /// large; without them the outer Newton takes mgcv's gradient with a
    /// different curvature.
    fn log_det_beta_chain_hessian(
        &self,
        fit: &Self::Fit,
        rho: &Array1<f64>,
        s_blocks: &[crate::design::PenaltyBlock],
    ) -> Option<Array2<f64>> {
        let a1 = fit.dw_deta.clone()?;
        let ElfLoss { tau, sigma, lambda } = self.family.loss;
        let a2 = Array1::from_shape_fn(self.y.len(), |i| {
            let s = crate::family::elf_parts(self.y[i], fit.eta[i], tau, sigma, lambda).sigmoid;
            let u = s * (1.0 - s);
            self.prior_weight(i) * u * (1.0 - 6.0 * u) / (lambda.powi(3) * sigma)
        });
        let xs = self.x_design.split();
        let a_inv = fit.a_inv_ref().clone();
        let (eta1_per_term, tr_a_newton_inv_s_per_term) =
            (self.s_list.iter().zip(s_blocks).enumerate())
                .map(|(k, (s_k, b))| {
                    let db = a_inv.dot(&b.s_dot(s_k.view(), fit.beta.view())) * (-rho[k].exp());
                    (xs.dot_vec(db.view()), b.trace(a_inv.view(), s_k.view()))
                })
                .unzip();
        let tk = super::TkKKTInputs {
            a1,
            a2,
            lev_uw: fit.leverage(&self.x_design).clone(),
            eta1_per_term,
            tr_a_newton_inv_s_per_term,
            a_newton_inv: a_inv,
            log_det: None,
            working_weights_sign: Array1::ones(self.y.len()),
        };
        Some(super::pirls::newton_log_det_rho_hessian(
            &self.x_design,
            &self.s_list,
            s_blocks,
            rho,
            &fit.beta,
            &tk,
        ))
    }
}

/// `β + (A + μI)⁻¹·grad` at the `μ` on a grid of tens where the objective is
/// lowest, and the objective there, if that is below `obj`. The objective is convex, so where the
/// iteration ends does not depend on the damping.
fn damped_step(
    a: &Array2<f64>,
    grad: &Array1<f64>,
    beta: &Array1<f64>,
    obj: f64,
    objective: impl Fn(&Array1<f64>) -> f64,
) -> Option<(Array1<f64>, f64)> {
    let top = a.diag().iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let trials = (-14..=4).filter_map(|e| {
        let mut damped = a.clone();
        damped.diag_mut().mapv_inplace(|v| v + top * 10f64.powi(e));
        let chol = damped.cholesky(ndarray_linalg::UPLO::Lower).ok()?;
        let z = chol_forward_solve(&chol, grad.view());
        let trial = beta + &chol_back_solve(&chol, z.view());
        let value = objective(&trial);
        (value < obj).then_some((trial, value))
    });
    trials.min_by(|a, b| a.1.total_cmp(&b.1))
}

impl<S: LinearSolver> ArmijoElfInner<S> {
    fn prior_weight(&self, i: usize) -> f64 {
        self.prior_weights.as_ref().map_or(1.0, |w| w[i])
    }

    fn armijo_loop(&self, s_total: Array2<f64>) -> Result<GaussianInnerFit<S>> {
        // s_total absorbs `Σ_j λ_j S_j`; keep `lambda_pen = 1` to match
        // the single-smooth algebra below verbatim.
        let lambda_pen = 1.0_f64;
        let xs = self.x_design.split();
        let n = self.x_design.nrows();
        let p = self.x_design.ncols();
        let tau = self.family.loss.tau;
        let sigma = self.family.loss.sigma;
        let lambda_elf = self.family.loss.lambda;

        if !(tau > 0.0 && tau < 1.0) {
            return Err(GamrsError::InvalidParameter(format!(
                "ELF τ must be in (0, 1); got {tau}"
            )));
        }
        if sigma <= 0.0 || lambda_elf <= 0.0 {
            return Err(GamrsError::InvalidParameter(format!(
                "ELF σ and λ must be > 0; got σ={sigma} λ={lambda_elf}"
            )));
        }

        // β init: warm-start if provided, else zero. The fit_quantile_cr
        // driver always supplies a Gaussian-warm-start β; this branch
        // is only for direct trait-stack callers (smoke tests).
        let last = self.last_beta.borrow().clone();
        let mut beta = last
            .or_else(|| self.beta_init.clone())
            .unwrap_or_else(|| Array1::zeros(p));

        // Penalised ELF deviance — the Armijo objective.
        let elf_pen_deviance = |b: &Array1<f64>| -> f64 {
            let eta_t = xs.dot_vec(b.view());
            let mut total = 0.0_f64;
            for i in 0..n {
                let d =
                    crate::family::elf_parts(self.y[i], eta_t[i], tau, sigma, lambda_elf).deviance;
                if !d.is_finite() {
                    return f64::INFINITY;
                }
                total += self.prior_weight(i) * d;
            }
            let sb = s_total.dot(b);
            let pen: f64 = b.iter().zip(sb.iter()).map(|(&bi, &sbi)| bi * sbi).sum();
            total + lambda_pen * pen
        };

        let mut obj_cur = elf_pen_deviance(&beta);
        let mut converged = false;
        let mut iter = 0usize;

        for outer_iter in 0..self.opts.max_iters {
            iter = outer_iter + 1;
            let eta: Array1<f64> = xs.dot_vec(beta.view());

            // Per-obs working pieces. Saturation-safe (qgam elf.R:159-162):
            //   w_i goes to 0 at saturation; we use the working-gradient
            //   form X'(Wη + g) instead of X'Wz to dodge the divide.
            let mut w = Array1::<f64>::zeros(n);
            let mut g = Array1::<f64>::zeros(n);
            for i in 0..n {
                let s_i =
                    crate::family::elf_parts(self.y[i], eta[i], tau, sigma, lambda_elf).sigmoid;
                // w_i = wt_i·s_i(1-s_i) / (σ λ),  g_i = wt_i·(s_i - (1-τ)) / σ
                let wt = self.prior_weight(i);
                w[i] = wt * s_i * (1.0 - s_i) / (sigma * lambda_elf);
                g[i] = wt * (s_i - (1.0 - tau)) / sigma;
            }

            // X'WX + λ_pen S + ridge.
            let mut a = xs.xtwx(w.view());
            add_penalty(&mut a, &s_total, lambda_pen);

            // Newton direction on the penalised objective: A·Δ = X'g − Sβ.
            // Solving for β itself as A·β = X'(Wη + g) is the same step, but a
            // safety ridge r then becomes an extra penalty r·|β|² at the fixed
            // point. The ridge is only a fallback for a failed factorisation:
            // ridged steps converge linearly along A's weakest directions.
            let grad = xs.t_dot_vec(g.view()) - s_total.dot(&beta) * lambda_pen;
            let chol_trial = match a.cholesky(ndarray_linalg::UPLO::Lower) {
                Ok(c) => c,
                Err(_) => cholesky_with_safety_ridge(a.clone(), "ELF")?,
            };
            let z = chol_forward_solve(&chol_trial, grad.view());
            let direction = chol_back_solve(&chol_trial, z.view());

            // Armijo backtracking on the penalised ELF objective. Direction
            // is the full Newton step; α starts at 1, halves until the
            // objective does not increase (per v0.x's `1e-10` slack).
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            let mut beta_new = beta.clone();
            let mut obj_new = obj_cur;
            for _ in 0..self.opts.max_halvings {
                for j in 0..p {
                    beta_new[j] = beta[j] + alpha * direction[j];
                }
                obj_new = elf_pen_deviance(&beta_new);
                if obj_new.is_finite() && obj_new <= obj_cur + 1.0e-10 {
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            // At the minimum, rounding refuses every step. Short of it, a row
            // whose weight has gone to 0 leaves `A` near singular along a
            // coefficient only that row informs: the Newton step is too long
            // for any halving, or crawls.
            let short_of_minimum = grad.dot(&direction) > 1e-7 * (1.0 + obj_cur.abs());
            if short_of_minimum && (!accepted || alpha < 0.125) {
                let best = if accepted { obj_new } else { obj_cur };
                if let Some((b, obj)) = damped_step(&a, &grad, &beta, best, elf_pen_deviance) {
                    (beta_new, obj_new) = (b, obj);
                    accepted = true;
                }
            }
            if !accepted {
                converged = true;
                break;
            }

            let max_change = beta_new
                .iter()
                .zip(beta.iter())
                .map(|(b, b_old)| (b - b_old).abs())
                .fold(0.0_f64, f64::max);
            beta = beta_new;
            obj_cur = obj_new;

            if max_change < self.opts.tol {
                converged = true;
                break;
            }
        }

        if converged {
            self.last_beta.replace(Some(beta.clone()));
        }

        // Final quantities. ELF identity-link: μ = η; the fitted "deviance"
        // is the ELF sum (gives a sensible score-formula input even though
        // there's no Gaussian-style RSS here).
        let eta: Array1<f64> = xs.dot_vec(beta.view());
        let mu = eta.clone();
        let mut working_weights = Array1::<f64>::zeros(n);
        let mut working_response = Array1::<f64>::zeros(n);
        let mut deviance = 0.0_f64;
        for i in 0..n {
            let parts = crate::family::elf_parts(self.y[i], eta[i], tau, sigma, lambda_elf);
            // ELF working weight w_i = ∂²L/∂μ² / 2 (since deviance = 2L,
            // the working weight should be d²(L)/dμ² to match the
            // Fisher-info Hessian shape used in PIRLS).
            let wt = self.prior_weight(i);
            let w_i = 0.5 * parts.d2l_dmu;
            working_weights[i] = wt * w_i;
            // working response: η + g/w  where  g = (s - (1-τ))/σ, well-defined
            // when w > 0; the prior weight cancels in the ratio.
            let g_i = (parts.sigmoid - (1.0 - tau)) / sigma;
            working_response[i] = if wt * w_i > 1e-12 {
                eta[i] + g_i / w_i
            } else {
                eta[i]
            };
            deviance += wt * parts.deviance;
        }

        // A at the converged β, unridged as in mgcv: it is the surface the
        // score's log|A| and the covariance read. The ridge is only a fallback.
        let mut a_final = xs.xtwx(working_weights.view());
        add_penalty(&mut a_final, &s_total, lambda_pen);
        let a_factor = match S::factorize(a_final.clone()) {
            Ok(f) => f,
            Err(_) => {
                let max_diag = a_final
                    .diag()
                    .iter()
                    .map(|v| v.abs())
                    .fold(1.0_f64, f64::max);
                for i in 0..p {
                    a_final[[i, i]] += 1e-7 * max_diag;
                }
                S::factorize(a_final)?
            }
        };

        // `W = s(1−s)/(λσ)` with `s = sigmoid((y−η)/λ)`, so
        // `∂W/∂η = −(1−2s)·s(1−s)/(λ²σ)` (qgam's `Dmu3 / 2`).
        let dw_deta: Array1<f64> = Array1::from_shape_fn(n, |i| {
            let s = crate::family::elf_parts(self.y[i], eta[i], tau, sigma, lambda_elf).sigmoid;
            -self.prior_weight(i) * (1.0 - 2.0 * s) * s * (1.0 - s)
                / (lambda_elf * lambda_elf * sigma)
        });

        Ok(GaussianInnerFit::<S> {
            beta,
            eta,
            mu,
            // Factor and its weights travel together — see `a_weights`.
            a_weights: working_weights.clone(),
            // No separate expected curvature on this path — edf/vcov keep
            // using `a_factor`, as before. See `GaussianInnerFit::fisher`.
            fisher: None,
            working_weights,
            working_response,
            deviance,
            rss: deviance, // ELF has no RSS; reuse the deviance.
            n,
            p,
            iterations: iter,
            converged,
            a_factor,
            log_det_h_override: None,
            tk_kkt_inputs: None,
            dw_deta: Some(dw_deta),
            x_design: Some(self.x_design.clone()),
            a_inv_cache: Default::default(),
            leverage_cache: Default::default(),
        })
    }
}
