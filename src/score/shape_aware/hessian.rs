//! Hessian paths for `ShapeAwareEnvelopeScore`.
//!
//! Entry point is `compute_value_grad_hess_analytical` — one PIRLS solve
//! at θ produces (value, gradient, FrozenBetaCtx); the Hessian is then
//! closed-form when the family supplies Level-1 and Level-2 derivatives,
//! otherwise a central FD variant.

use ndarray::{Array1, Array2};

use crate::error::{GamrsError, Result};
use crate::inner::{GaussianInnerFit, LinearSolver};
use crate::traits::{shape_pair_index, Link, Loss, VarianceFn};

use super::super::hess_ift::{
    build_xtwx, compute_dev_grad_beta_working_rss, hess_ift_rho, HessIftCtx,
};
use super::super::profile::Profile;
use super::builder::ShapeInnerBuilder;
use super::score::{FrozenBetaCtx, ShapeAwareEnvelopeScore};

mod ift;
mod level2;

impl<L, K, V, B, P, S> ShapeAwareEnvelopeScore<L, K, V, B, P, S>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
    B: ShapeInnerBuilder<L, K, V, S>,
    P: Profile<L>,
    S: LinearSolver,
{
    /// Coupled `(value, grad, hess)` — three-way dispatch chosen at the
    /// per-family level to match mgcv_rust's PIRLS-economy pattern.
    ///
    /// Recipe (per v0.x `src/reml/tweedie_joint.rs::
    /// tweedie_theta_grad_hess_analytic` and mgcv_rust's NegBin path at
    /// `src/smooth.rs:1866-1869` / `3562-3639`): ONE PIRLS solve at
    /// θ_center → value + gradient. Hessian dispatch then matches the
    /// cheapest correct FD pattern given what the family supplies:
    ///
    /// 0. **Level-1 + Level-2** derivatives (TDist, Tweedie, Ocat): closed-form
    ///    joint Hessian, no extra PIRLS (`hess_via_ift_level2`).
    /// 1. **Closed-form shape-grad** (`Loss::analytic_shape_score_gradient
    ///    = Some`) without Level-2: partial-freeze FD on the analytic
    ///    gradient — log-λ row re-converges PIRLS (2·M solves); shape rows
    ///    freeze β̂ (0 solves). Total: 1 + 2·M PIRLS.
    /// 2. **Level-1 IFT shape-grad** (`level1_shape_derivatives = Some`):
    ///    NegBin. The shape gradient is analytic via
    ///    the IFT path (`analytic_shape_grad_via_ift` at gradient.rs:278),
    ///    so FD on `compute_value_grad` is FD-on-analytic. Total: 1 + 2·d
    ///    PIRLS solves.
    /// 3. Neither: an error.
    ///
    /// `Loss::analytic_shape_score_hessian` is an optional override for
    /// the shape×shape block (defaults `None`; currently no gamrs family
    /// uses it — v0.x's FD-on-analytic-grad converges without it).
    pub(super) fn compute_value_grad_hess_analytical(
        &self,
        theta: &Array1<f64>,
    ) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let _phase_total = crate::profile::scoped("value_grad_hess_total");
        let (fit, family) = {
            let _t = crate::profile::scoped("fit_inner_at");
            self.fit_inner_at(theta)?
        };
        self.accepted_fit.replace(self.last_fit.borrow().clone());
        let n_terms = self.s_list.len();
        let rho_slice: Vec<f64> = theta.slice(ndarray::s![..n_terms]).to_vec();
        let newton_tk = self.newton_tk(&fit, &family, &rho_slice);
        let value = {
            let _t = crate::profile::scoped("score_value");
            self.score_value(&fit, &family, &rho_slice, newton_tk.as_ref())
        };

        // **Tier 1a cache**: compute Level-1 derivatives ONCE here and
        // share between the gradient assembly (`eval_grad_with_fit_cached`)
        // and the Hessian dispatch (both consumers need it at the same
        // θ; this eliminates the second `family.loss.level1_shape_derivatives`
        // call that was costing ~50-100 μs per outer iter on scat).
        let n_shape = family.n_shape_params();
        let level1_cached = if n_shape > 0 {
            let _t = crate::profile::scoped("level1_compute_once");
            family.loss.level1_shape_derivatives(
                self.y.view(),
                fit.eta.view(),
                self.prior_weights.as_ref().map(|w| w.view()),
            )
        } else {
            None
        };

        let (g_center, ctx) = {
            let _t = crate::profile::scoped("eval_grad_with_fit");
            self.eval_grad_with_fit_cached(
                theta,
                &fit,
                &family,
                level1_cached.as_ref(),
                newton_tk.as_ref(),
            )?
        };

        let has_analytic_shape_grad = n_shape == 0
            || family
                .loss
                .analytic_shape_score_gradient(
                    self.y.view(),
                    fit.mu.view(),
                    fit.deviance,
                    1.0,
                    ctx.phi_center,
                    self.prior_weights.as_ref().map(|w| w.view()),
                )
                .is_some();
        // The IFT analytic shape-gradient path fires when the family
        // supplies `level1_shape_derivatives` — already cached above.
        let has_ift_shape_grad = n_shape == 0 || level1_cached.is_some();

        let _t_hess = crate::profile::scoped("hess_dispatch");
        let level2 = match level1_cached.as_ref() {
            Some(_) => family.loss.level2_shape_derivatives(
                self.y.view(),
                fit.eta.view(),
                self.prior_weights.as_ref().map(|w| w.view()),
            ),
            None => None,
        };
        let mut hess = if let (Some(lv1), Some(lv2)) = (level1_cached.as_ref(), level2.as_ref()) {
            // Closed-form joint Hessian (mgcv `gdi2`): TDist, Tweedie, Ocat.
            self.hess_via_ift_level2(
                theta,
                &fit,
                &family,
                lv1,
                lv2,
                n_shape,
                &ctx,
                newton_tk.as_ref(),
            )?
        } else if has_analytic_shape_grad {
            // 2·M PIRLS + 0 shape solves.
            self.hess_via_fd_frozen_beta(theta, &fit, &ctx)?
        } else if has_ift_shape_grad {
            // Analytic ρ block + frozen-β FD of the IFT gradient along the
            // shape axes (NegBin: Level-1 only).
            self.hess_via_ift_analytic(theta, &fit, &family, n_shape, &ctx)?
        } else {
            return Err(GamrsError::InvalidParameter(
                "a family with shape parameters needs their first derivatives".into(),
            ));
        };

        // Optional family-supplied closed-form shape×shape block. Lives
        // at hess[n_terms..n_terms+n_shape, n_terms..n_terms+n_shape].
        // Currently `None` for every gamrs family — hook for future ports.
        if n_shape > 0 {
            let dp = fit.deviance + ctx.bsb_total;
            if let Some(block) = family.loss.analytic_shape_score_hessian(
                self.y.view(),
                fit.mu.view(),
                dp,
                ctx.n_minus_mp,
                ctx.phi_center,
            ) {
                debug_assert_eq!(block.shape(), &[n_shape, n_shape]);
                for j in 0..n_shape {
                    for k in 0..n_shape {
                        hess[[n_terms + j, n_terms + k]] = block[[j, k]];
                    }
                }
            }
        }

        Ok((value, g_center, hess))
    }

    /// **Partial-freeze** central FD on the analytic gradient.
    ///
    /// - Log-λ row/column (`i == 0`): re-converge PIRLS at θ ± h — the
    ///   β-chain through `dβ̂/dλ` matters far from the optimum (the
    ///   penalty acts directly on β), and freezing β̂ here would make
    ///   Newton stall (verified by canonical_api::tweedie failing in
    ///   the 2026-05-25 v0.x port). Cost: 2 PIRLS solves for this row.
    ///
    /// - Shape rows/columns (`i ≥ 1`): freeze β̂ at θ_center, evaluate
    ///   the analytic shape-gradient at perturbed shape params. The
    ///   envelope theorem makes this exact in the gradient and O(h) in
    ///   the Hessian — mirrors v0.x `tweedie_theta_grad_hess_analytic`
    ///   (`src/reml/tweedie_joint.rs:347-486`). Cost: 0 PIRLS solves
    ///   for these 2·(d-1) entries; only Wright-series / closed-form
    ///   evaluations per probe.
    ///
    /// Total: **2 PIRLS solves per outer Newton iter** (vs v0.1's 2d
    /// + 1 = 7 for Tweedie d=3). The dropped 4 PIRLS solves per outer
    /// iter are the speedup. The off-diagonal log-λ↔shape Hessian
    /// entries fill in symmetrically from the log-λ row (which is
    /// computed with re-converge, so it's correct).
    fn hess_via_fd_frozen_beta(
        &self,
        theta: &Array1<f64>,
        fit: &GaussianInnerFit<S>,
        ctx: &FrozenBetaCtx,
    ) -> Result<Array2<f64>> {
        let d = theta.len();
        let n_terms = self.s_list.len();
        let mut hess = Array2::<f64>::zeros((d, d));
        // Re-converge for each log-λ direction (i ∈ 0..n_terms).
        let eps_rho = 1.0e-4;
        for i in 0..n_terms {
            let mut t_plus = theta.clone();
            let mut t_minus = theta.clone();
            t_plus[i] += eps_rho;
            t_minus[i] -= eps_rho;
            let g_plus_rho = self.compute_grad(&t_plus)?;
            let g_minus_rho = self.compute_grad(&t_minus)?;
            for j in 0..d {
                hess[[j, i]] = (g_plus_rho[j] - g_minus_rho[j]) / (2.0 * eps_rho);
            }
        }
        // Frozen-β̂ for shape directions (i ∈ n_terms..d).
        let eps_shape = 1.0e-5;
        for i in n_terms..d {
            let mut t_plus = theta.clone();
            let mut t_minus = theta.clone();
            t_plus[i] += eps_shape;
            t_minus[i] -= eps_shape;
            let g_plus = self.eval_grad_frozen_beta(&t_plus, fit, ctx)?;
            let g_minus = self.eval_grad_frozen_beta(&t_minus, fit, ctx)?;
            for j in 0..d {
                hess[[j, i]] = (g_plus[j] - g_minus[j]) / (2.0 * eps_shape);
            }
        }
        // Symmetrise — off-diagonal log-λ↔shape gets a clean average.
        for i in 0..d {
            for j in i + 1..d {
                let avg = 0.5 * (hess[[i, j]] + hess[[j, i]]);
                hess[[i, j]] = avg;
                hess[[j, i]] = avg;
            }
        }
        Ok(hess)
    }

    /// Central FD on the gradient with FULL PIRLS re-converge at each
    /// ±h probe. Active for families whose `compute_value_grad` returns
    /// an analytic gradient end-to-end (NegBin / scat / Ocat via the IFT
    /// path at `gradient.rs:278`). Cost: `2·d` PIRLS solves per outer
    /// Newton iter. Tweedie
    /// uses the cheaper `hess_via_fd_frozen_beta` instead (closed-form
    /// shape-grad bypasses the shape-row PIRLS solves entirely).
    ///
    /// Kept as a fallback / reference for `hess_via_ift_analytic` parity.
    #[allow(dead_code)]
    fn hess_via_fd_on_grad(&self, theta: &Array1<f64>) -> Result<Array2<f64>> {
        let d = theta.len();
        let mut h = Array2::<f64>::zeros((d, d));
        let eps = 1.0e-4;
        for i in 0..d {
            let mut t_plus = theta.clone();
            let mut t_minus = theta.clone();
            t_plus[i] += eps;
            t_minus[i] -= eps;
            let g_plus = self.compute_grad(&t_plus)?;
            let g_minus = self.compute_grad(&t_minus)?;
            for j in 0..d {
                h[[j, i]] = (g_plus[j] - g_minus[j]) / (2.0 * eps);
            }
        }
        for i in 0..d {
            for j in i + 1..d {
                let avg = 0.5 * (h[[i, j]] + h[[j, i]]);
                h[[i, j]] = avg;
                h[[j, i]] = avg;
            }
        }
        Ok(h)
    }
}
