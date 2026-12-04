//! Value + gradient paths for `ShapeAwareEnvelopeScore`.
//!
//! `compute_rho_envelope_gradient` is the single source of truth for the
//! per-term ρ-gradient (called from `compute_value_grad`, `eval_grad_with_fit`,
//! `eval_grad_frozen_beta`, and the python-side diagnostic). Every
//! gradient path lives here so the formula stays in one place.

use ndarray::{Array1, Array2};

use crate::error::Result;
use crate::family::Family;
use crate::inner::{GaussianInnerFit, LinearSolver};
use crate::traits::{Level1ShapeDerivs, Link, Loss, VarianceFn};

use super::super::profile::Profile;
use super::builder::ShapeInnerBuilder;
use super::score::{FrozenBetaCtx, ShapeAwareEnvelopeScore};

mod no_refresh;
mod shape_ift;

impl<L, K, V, B, P, S> ShapeAwareEnvelopeScore<L, K, V, B, P, S>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
    B: ShapeInnerBuilder<L, K, V, S>,
    P: Profile<L>,
    S: LinearSolver,
{
    /// SINGLE SOURCE OF TRUTH for the per-term envelope ρ-gradient.
    /// Called from `compute_value_grad`, `eval_grad_with_fit`,
    /// `eval_grad_frozen_beta`, and the python-side diagnostic — every
    /// gradient evaluation path goes through here.
    ///
    /// Formula (at PIRLS-converged β):
    /// ```text
    ///   ∂REML/∂ρ_j = λ_j·β'S_jβ/(2φ)
    ///              + 0.5·λ_j·tr(H⁻¹S_j)                ← Fisher envelope
    ///              + 0.5·∂ridge/∂ρ_j · tr(H⁻¹)         ← ridge derivative
    ///              + 0.5·Tk·KK'_j                        ← β-chain in log|H|
    ///              − 0.5·adj_rank_j
    /// ```
    ///
    /// The two "extra" terms — beyond gamrs's prior simple-envelope form —
    /// are the non-canonical-link / non-Gaussian corrections:
    ///
    /// 1. **`∂ridge/∂ρ_j · tr(H⁻¹) / 2`**: post-penalty `max_diag(A)`
    ///    ridge depends on λ. At `i* = argmax_i |A[i,i]|` (post-pen),
    ///    `∂A[i*,i*]/∂ρ_j = λ_j·S_j[i*,i*]` (W constant by envelope).
    ///    **Only for inner solvers that actually ridge the factor the
    ///    score reads** — see `ShapeInnerBuilder::score_ridge_scale`.
    ///
    /// 2. **`Tk·KK'_j / 2`**: W = ½·Dmu2(η) depends on β through η = Xβ,
    ///    so `∂(X'WX)/∂ρ_j` is non-zero via the chain:
    ///    `∂β/∂ρ_j = −λ_j·H⁻¹·S_j·β` (IFT on PIRLS score equation),
    ///    `η₁_j = X·∂β/∂ρ_j`,
    ///    `Tk·KK'_j = Σᵢ (∂W_i/∂μ_i) · η₁_j[i] · h_diag[i]`,
    ///    where `h_diag_i = (X·H⁻¹·X')_ii`.
    ///    Fires when the Loss supplies `level1_shape_derivatives` (ocat:
    ///    `∂W/∂μ = ½·Dmu3`) or `ift_trace_weight_derivs` (scat/TDist:
    ///    `dw_dmu`, which respects the observed→expected weight switch).
    ///    Families with neither (NegBin, InverseGaussian, Tweedie) fall
    ///    back to the pure envelope — gamrs's documented parity floor.
    /// `d log|A| / dθ_k` for each shape axis, at the converged fit: the
    /// weight's own θ-dependence plus its β-chain through dβ̂/dθ. Added to a
    /// closed-form shape gradient that differentiates everything but `log|H|`
    /// (Tweedie's): at an interior p that omission left ∂V/∂θ_p ≈ −0.3 at
    /// "convergence". `None` unless the family supplies both hooks.
    pub(crate) fn shape_log_det_chain(
        &self,
        fit: &GaussianInnerFit<S>,
        family: &Family<L, K, V>,
        rho_slice: &[f64],
        newton_tk: Option<&crate::inner::TkKKTInputs>,
    ) -> Option<Vec<f64>> {
        use ndarray_linalg::Solve;
        let prior_v = self.prior_weights.as_ref().map(|w| w.view());
        let (dw_dtheta, dw_deta) =
            family
                .loss
                .ift_trace_weight_derivs(self.y.view(), fit.eta.view(), prior_v)?;
        let dr_dtheta =
            family
                .loss
                .shape_score_residual_derivs(self.y.view(), fit.eta.view(), prior_v)?;
        let xs = self.x_design.split();
        let chain_k = |db: Array1<f64>, k: usize, h: &Array1<f64>| {
            let eta_k = xs.dot_vec(db.view());
            ((&dw_dtheta.column(k).to_owned() + &(&dw_deta * &eta_k)) * h).sum()
        };
        if let Some(tk) = newton_tk {
            return Some(
                (0..dr_dtheta.ncols())
                    .map(|k| {
                        let rhs = xs.t_dot_vec(dr_dtheta.column(k));
                        chain_k(tk.a_newton_inv.dot(&rhs), k, &tk.lev_uw)
                    })
                    .collect(),
            );
        }
        let n = fit.n;
        let prior = self
            .prior_weights
            .clone()
            .unwrap_or_else(|| Array1::ones(n));
        let w_obs = crate::inner::pirls::newton_score_weights(family, &self.y, &fit.mu, &prior);
        let rho_arr = Array1::from(rho_slice.to_vec());
        let a_obs = xs.xtwx(w_obs.view())
            + crate::design::combined_s(&self.s_list, &rho_arr, self.x_design.ncols());
        // Leverages from the factor whose log-determinant the score takes.
        let a_inv = if family.loss.use_newton_irls() {
            use ndarray_linalg::Inverse;
            a_obs.inv().ok()?
        } else {
            fit.a_inv()
        };
        let h = xs.leverage(a_inv.view());
        let mut out = Vec::with_capacity(dr_dtheta.ncols());
        for k in 0..dr_dtheta.ncols() {
            let db = a_obs
                .solve(&self.x_design.t().dot(&dr_dtheta.column(k)))
                .ok()?;
            out.push(chain_k(db, k, &h));
        }
        Some(out)
    }

    /// The Newton-A inputs of a `use_newton_irls` family at the converged
    /// fit; `None` for any other family or when A_newton cannot be factored.
    pub(crate) fn newton_tk(
        &self,
        fit: &GaussianInnerFit<S>,
        family: &Family<L, K, V>,
        rho_slice: &[f64],
    ) -> Option<crate::inner::TkKKTInputs> {
        if !family.loss.use_newton_irls() {
            return None;
        }
        let prior = self
            .prior_weights
            .clone()
            .unwrap_or_else(|| Array1::ones(fit.n));
        crate::inner::pirls::lazy_tk_kkt_inputs(
            family,
            &self.y,
            &fit.mu,
            &fit.beta,
            &prior,
            &self.x_design,
            &self.s_list,
            self.penalty_blocks(),
            &Array1::from(rho_slice.to_vec()),
        )
    }

    /// The ρ-gradient of a Newton-weight family, differentiating the score's
    /// Newton `log|X'W_newton X + λS|` (see [`Self::newton_tk`]).
    pub(crate) fn newton_rho_gradient(
        &self,
        tk: &crate::inner::TkKKTInputs,
        family: &Family<L, K, V>,
        rho_slice: &[f64],
        bsb_per_term: &[f64],
        phi: f64,
    ) -> Vec<f64> {
        let rank_adj = family.loss.score_rank_adjustment();
        (0..self.s_list.len())
            .map(|j| {
                let lambda_j = rho_slice[j].exp();
                let adj_rank_j = ((self.rank_s_list[j] as i32 + rank_adj).max(1)) as f64;
                let tk_j = (&tk.a1 * &tk.eta1_per_term[j] * &tk.lev_uw).sum();
                lambda_j * bsb_per_term[j] / (2.0 * phi)
                    + 0.5 * lambda_j * tk.tr_a_newton_inv_s_per_term[j]
                    + 0.5 * tk_j
                    - 0.5 * adj_rank_j
            })
            .collect()
    }

    pub(crate) fn compute_rho_envelope_gradient(
        &self,
        fit: &GaussianInnerFit<S>,
        family: &Family<L, K, V>,
        rho_slice: &[f64],
        bsb_per_term: &[f64],
        tr_hinv_s_per_term: &[f64],
        phi: f64,
        newton_tk: Option<&crate::inner::TkKKTInputs>,
    ) -> Vec<f64> {
        let n_terms = self.s_list.len();
        let rank_adj = family.loss.score_rank_adjustment();
        let n = fit.n;
        let p = fit.p;

        // The ridge term only exists for inner solvers that actually bake a
        // λ-dependent ridge into the factor the score reads `log|A|` and
        // `tr(A⁻¹S_j)` off (ocat does; PIRLS hands back an unridged factor —
        // see `ShapeInnerBuilder::score_ridge_scale`). Differentiating a ridge
        // that is not in `A` adds a term growing like λ·tr(A⁻¹) to a gradient
        // whose true value decays to zero as λ → ∞, which is how it flipped
        // the sign of scat's ρ-gradient on a shallow ridge.
        let ridge_scale = self.inner_builder.score_ridge_scale(n_terms);
        let (i_star, tr_h_inv) = if ridge_scale == 0.0 {
            (0_usize, 0.0_f64)
        } else {
            // Rebuild A_diag = X'WX_diag + Σ λ_j S_j_diag to find i*.
            // Broadcast: A_diag[c] = Σ_i X[i,c]² · W[i] = (X² · W).col_sum.
            let mut a_diag = Array1::<f64>::zeros(p);
            for c in 0..p {
                let xc = self.x_design.column(c);
                a_diag[c] = (&xc * &xc * &fit.working_weights).sum();
            }
            for j in 0..n_terms {
                let lambda_j = rho_slice[j].exp();
                for c in 0..p {
                    a_diag[c] += lambda_j * self.s_list[j][[c, c]];
                }
            }
            let mut i_star = 0_usize;
            let mut best = a_diag[0].abs();
            for c in 1..p {
                let v = a_diag[c].abs();
                if v > best {
                    best = v;
                    i_star = c;
                }
            }
            // tr(H⁻¹) — diag of A⁻¹ via the fit's factor.
            let mut id_eye = Array2::<f64>::zeros((p, p));
            for c in 0..p {
                id_eye[[c, c]] = 1.0;
            }
            (i_star, fit.trace_a_inv(id_eye.view()))
        };

        // Tk·KK' contribution — the β-chain in `log|H|`. `W` depends on β
        // through η = Xβ, so `∂(X'WX)/∂ρ_j` is non-zero even at converged β̂
        // (the envelope theorem kills the β-chain in `D + Σλβ'Sβ`, not in
        // `log|H|`). Per-row coefficient is `∂W_i/∂μ_i`, taken from whichever
        // hook the Loss supplies:
        //   - `ift_trace_weight_derivs` (scat/TDist) FIRST where present: it
        //     honours the family's observed→expected weight switch, where the
        //     outlier rows carry a μ-INDEPENDENT expected weight and so
        //     contribute nothing. `½·Dmu3` differentiates the observed
        //     curvature on every row, which is not the `W` that is in `A`.
        //   - `level1_shape_derivatives` otherwise (ocat): `∂W/∂μ = ½·Dmu3`.
        //   - Tweedie supplies the hook for its Fisher weight (see
        //     `Tweedie::ift_trace_weight_derivs`).
        // Families with neither hook (NegBin, InverseGaussian) keep the pure
        // envelope form — the documented parity floor for them.
        // `ift_trace_weight_derivs` returns the derivatives of the weight
        // actually in the matrix the score differentiates — including, under
        // the migration switch, the unswitched observed ones — so this needs
        // no branch of its own.
        // Newton-weight families (NegBin): the score's log|H| is the Newton
        // log|X'W_newton X + λS| (see `score_value`), so differentiate THAT —
        // trace, β-chain and dβ̂/dρ all from A_newton, in η coordinates. The
        // Level-1 route below is μ-coordinate ½·Dμμμ against the PIRLS factor:
        // right for identity-link scat/ocat, not for a log-link Newton score
        // (NegBin stopped with a true gradient of 0.01–0.04 against a 8e-5 bar).
        if let Some(tk) = newton_tk {
            return self.newton_rho_gradient(tk, family, rho_slice, bsb_per_term, phi);
        }
        let ift_rows = family
            .loss
            .ift_trace_weight_derivs(
                self.y.view(),
                fit.eta.view(),
                self.prior_weights.as_ref().map(|w| w.view()),
            )
            .map(|(_dw_dtheta, dw_dmu)| dw_dmu);
        let from_ift_hook = ift_rows.is_some();
        let dw_dmu_rows: Option<Array1<f64>> = ift_rows.or_else(|| {
            family
                .loss
                .level1_shape_derivatives(
                    self.y.view(),
                    fit.eta.view(),
                    self.prior_weights.as_ref().map(|w| w.view()),
                )
                .map(|level1| level1.dmu3.mapv(|v| 0.5 * v))
        });

        let tk_kkt_per_term: Vec<f64> = if let Some(dw_dmu) = dw_dmu_rows {
            let xs = self.x_design.split();
            let h_diag = xs.leverage(fit.a_inv_ref().view());
            // tk_kkt[j] = Σᵢ ∂W_i/∂μ_i · η1_j[i] · h_diag[i]  (broadcast sum),
            // where η1_j = X·∂β/∂ρ_j and ∂β/∂ρ_j = −λ_j·A⁻¹·S_j·β (IFT on the
            // PIRLS score equation). The caller applies the outer ½.
            // The IFT bracket is the observed penalised Hessian — and since
            // `pirls.rs` now builds `fit.a_factor` from
            // `observed_curvature_weights`, that factor already IS it. This used
            // to re-form a p×p matrix and LU-factorise it here, per gradient
            // call, to get a bit-identical result: measured 1.988e-8 from both
            // paths at ρ=0 and 3.227e-5 at ρ=4, equal to every digit. Deleted
            // with the criterion switch, which is what made the two coincide.
            // dβ̂/dρ comes from the OBSERVED penalised Hessian — β̂ minimises
            // the penalised deviance. That is `fit.a_factor` for a family that
            // supplies observed curvature weights; a Fisher-factor family on the
            // hook (Tweedie, log link) needs it built here, or dβ̂/dρ is 5–9% off.
            // The Level-1 families (ocat, NegBin) keep their own factor.
            let observed_a: Option<Array2<f64>> = if from_ift_hook
                && family
                    .loss
                    .observed_curvature_weights(
                        self.y.view(),
                        fit.eta.view(),
                        self.prior_weights.as_ref().map(|w| w.view()),
                    )
                    .is_none()
            {
                let prior = self
                    .prior_weights
                    .clone()
                    .unwrap_or_else(|| Array1::ones(n));
                let w_obs =
                    crate::inner::pirls::newton_score_weights(family, &self.y, &fit.mu, &prior);
                let rho_arr = Array1::from(rho_slice.to_vec());
                Some(
                    crate::score::hess_ift::build_xtwx(&self.x_design, &w_obs)
                        + crate::design::combined_s(&self.s_list, &rho_arr, self.x_design.ncols()),
                )
            } else {
                None
            };
            let mut tk_kkt = vec![0.0_f64; n_terms];
            for j in 0..n_terms {
                let lambda_j = rho_slice[j].exp();
                let s_beta = self.s_list[j].dot(&fit.beta);
                let rhs = s_beta.mapv(|v| -lambda_j * v);
                let dbeta_drho_j: Array1<f64> = match observed_a.as_ref() {
                    Some(a) => {
                        use ndarray_linalg::Solve;
                        a.solve(&rhs)
                            .unwrap_or_else(|_| S::solve(&fit.a_factor, rhs.view()))
                    }
                    None => S::solve(&fit.a_factor, rhs.view()),
                };
                let eta1_j = xs.dot_vec(dbeta_drho_j.view());
                tk_kkt[j] = (&dw_dmu * &eta1_j * &h_diag).sum();
            }
            tk_kkt
        } else {
            vec![0.0_f64; n_terms]
        };

        let mut g = Vec::with_capacity(n_terms);
        for j in 0..n_terms {
            let lambda_j = rho_slice[j].exp();
            let adj_rank_j = ((self.rank_s_list[j] as i32 + rank_adj).max(1)) as f64;
            let d_ridge_d_rho_j = ridge_scale * lambda_j * self.s_list[j][[i_star, i_star]];
            g.push(
                lambda_j * bsb_per_term[j] / (2.0 * phi)
                    + 0.5 * lambda_j * tr_hinv_s_per_term[j]
                    + 0.5 * d_ridge_d_rho_j * tr_h_inv
                    + 0.5 * tk_kkt_per_term[j]
                    - 0.5 * adj_rank_j,
            );
        }
        g
    }

    pub(crate) fn compute_value(&self, theta: &Array1<f64>) -> Result<f64> {
        let n_terms = self.s_list.len();
        let (fit, family) = self.fit_inner_at(theta)?;
        let rho_slice = theta.slice(ndarray::s![..n_terms]).to_vec();
        Ok(self.score_value(&fit, &family, &rho_slice, None))
    }

    pub(super) fn compute_value_grad(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let (v, g) = self.value_grad(theta, true)?;
        Ok((v.unwrap_or(f64::NAN), g))
    }

    /// The gradient alone, for FD-Hessian probes that discard the value (Tweedie's
    /// saturated log-likelihood makes the value cost as much as the gradient).
    pub(super) fn compute_grad(&self, theta: &Array1<f64>) -> Result<Array1<f64>> {
        Ok(self.value_grad(theta, false)?.1)
    }

    fn value_grad(
        &self,
        theta: &Array1<f64>,
        with_value: bool,
    ) -> Result<(Option<f64>, Array1<f64>)> {
        let (fit, family) = self.fit_inner_at(theta)?;
        let n_terms = self.s_list.len();
        let n_shape = family.n_shape_params();
        let rho_slice: Vec<f64> = theta.slice(ndarray::s![..n_terms]).to_vec();
        let tk = self.newton_tk(&fit, &family, &rho_slice);
        let v = with_value.then(|| self.score_value(&fit, &family, &rho_slice, tk.as_ref()));

        // Per-term bsb_j, tr_hinv_s_j → envelope ∂REML/∂ρ_j.
        let mut bsb_per_term: Vec<f64> = Vec::with_capacity(n_terms);
        let mut tr_hinv_s_per_term: Vec<f64> = Vec::with_capacity(n_terms);
        let mut bsb_total = 0.0_f64;
        for j in 0..n_terms {
            let s_beta = self.s_list[j].dot(&fit.beta);
            let bsb_j: f64 = fit.beta.iter().zip(s_beta.iter()).map(|(a, b)| a * b).sum();
            // The Newton gradient takes its traces from A_newton⁻¹; don't invert the PIRLS factor.
            if tk.is_none() {
                tr_hinv_s_per_term.push(fit.trace_a_inv(self.s_list[j].view()));
            }
            bsb_per_term.push(bsb_j);
            bsb_total += rho_slice[j].exp() * bsb_j;
        }
        let tr_hinv_xtwx = fit.p as f64;
        let phi = self
            .profile
            .dispersion(
                &family.loss,
                &fit,
                1.0,
                bsb_total,
                tr_hinv_xtwx,
                self.mp,
                self.prior_weights.as_ref().map(|w| w.view()),
            )
            .unwrap_or(1.0);
        let rho_grad = self.compute_rho_envelope_gradient(
            &fit,
            &family,
            &rho_slice,
            &bsb_per_term,
            &tr_hinv_s_per_term,
            phi,
            tk.as_ref(),
        );
        let mut g = Array1::<f64>::zeros(n_terms + n_shape);
        for j in 0..n_terms {
            g[j] = rho_grad[j];
        }

        if n_shape > 0 {
            let n_minus_mp = (fit.n as f64) - (self.mp as f64);
            let dp = fit.deviance + bsb_total;
            // First try the analytic envelope-gradient (Tweedie has one
            // closed-form path; Loss::analytic_shape_score_gradient).
            if let Some(analytic) = family.loss.analytic_shape_score_gradient(
                self.y.view(),
                fit.mu.view(),
                dp,
                n_minus_mp,
                phi,
                self.prior_weights.as_ref().map(|w| w.view()),
            ) {
                debug_assert_eq!(
                    analytic.len(),
                    n_shape,
                    "analytic_shape_score_gradient returned wrong length"
                );
                for k in 0..n_shape {
                    g[n_terms + k] = analytic[k];
                }
                if let Some(chain) =
                    self.shape_log_det_chain(&fit, &family, &rho_slice, tk.as_ref())
                {
                    for k in 0..n_shape {
                        g[n_terms + k] += 0.5 * chain[k];
                    }
                }
            } else if let Some(level1) = family.loss.level1_shape_derivatives(
                self.y.view(),
                fit.eta.view(),
                self.prior_weights.as_ref().map(|w| w.view()),
            ) {
                // IFT-based analytic θ-gradient — ports v0.x's
                // `reml_grad_ocat_theta_block_analytic` (ocat_joint.rs:123-236)
                // generalised to any Loss that supplies Level-1 derivatives.
                let shape_grad =
                    self.analytic_shape_grad_via_ift(&fit, &family, &level1, n_terms, tk.as_ref())?;
                debug_assert_eq!(shape_grad.len(), n_shape);
                for k in 0..n_shape {
                    g[n_terms + k] = shape_grad[k];
                }
            } else {
                // FD fallback (no analytic path — scat, NegBin).
                let h = 1.0e-5;
                for k in 0..n_shape {
                    let mut t_plus = theta.clone();
                    let mut t_minus = theta.clone();
                    t_plus[n_terms + k] += h;
                    t_minus[n_terms + k] -= h;
                    let v_plus = self.compute_value(&t_plus)?;
                    let v_minus = self.compute_value(&t_minus)?;
                    g[n_terms + k] = (v_plus - v_minus) / (2.0 * h);
                }
            }
        }
        Ok((v, g))
    }
}

/// First-divergence dissection of the residual ρ-gradient error.
///
/// After the `score_ridge_scale` fix the scat ρ-gradient still sits ~9.5e-4
/// relative from a Richardson FD of its own score, stable across `h`, so it is
/// not FD noise. The gradient is a chain, and this walks it in execution order
/// so the FIRST stage that disagrees is the one to fix:
///
///   (a) β̂(ρ)          — the inner PIRLS solve
///   (b) ∂β/∂ρ         — analytic IFT `−λ_j·A⁻¹·S_jβ` vs FD of β̂ from (a)
///   (c) η₁ = X·∂β/∂ρ  — mechanical, no independent error
///   (d) Tk·KK'        — `Σ ∂W/∂μ · η₁ · h_diag`
///
/// The standing hypothesis is (b): `A = X'WX + λS` uses scat's *expected*
/// curvature on the outlier rows, so `A` is not the Hessian of the penalised
/// deviance there and the implicit-function solve is against the wrong matrix.
/// If (b) agrees, the hypothesis is dead and the error is in (d).
#[cfg(test)]
mod ift_ladder;
