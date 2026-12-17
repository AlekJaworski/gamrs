//! The IFT-based analytic θ-gradient of `ShapeAwareEnvelopeScore`, and the gradient
//! evaluations on a given or frozen-β fit.

use super::*;

impl<L, K, V, B, P, S> ShapeAwareEnvelopeScore<L, K, V, B, P, S>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
    B: ShapeInnerBuilder<L, K, V, S>,
    P: Profile<L>,
    S: LinearSolver,
{
    /// IFT-based analytic θ-gradient assembly from Level-1 derivatives.
    /// Ports v0.x's `reml_grad_ocat_theta_block_analytic` mathematical core.
    ///
    /// For each θ_k:
    /// - `g_k = 0.5·Σᵢ Dth[i,k] + 0.5·tr(H⁻¹ · ∂H/∂θ_k)`
    /// - `∂H/∂θ_k = X' · diag(½·∂Dmu²/∂θ_k) · X` with chain through β:
    ///   `s_ki = ½·(Dmu2th[i,k] + Dmu3[i] · (X · dβ/dθ_k)[i])`
    /// - `dβ/dθ_k = −H⁻¹ · X' · Dmuth[:,k] / 2` (IFT on score equation).
    /// - `tr(H⁻¹ · dH/dθ_k) ≈ Σᵢ s_ki · h_diag[i]` where `h_diag[i] = X_i' H⁻¹ X_i`.
    pub(super) fn analytic_shape_grad_via_ift(
        &self,
        fit: &GaussianInnerFit<S>,
        family: &Family<L, K, V>,
        level1: &Level1ShapeDerivs,
        _n_terms_for_layout: usize,
        newton_tk: Option<&crate::inner::TkKKTInputs>,
    ) -> Result<Array1<f64>> {
        let n = fit.n;
        let p = fit.p;
        let n_theta = level1.dth.ncols();
        debug_assert_eq!(level1.dth.nrows(), n);
        debug_assert_eq!(level1.dmuth.shape(), level1.dth.shape());
        debug_assert_eq!(level1.dmu2th.shape(), level1.dth.shape());
        debug_assert_eq!(level1.dmu3.len(), n);

        // Newton-A inverse (and per-row Newton leverage) if the family is
        // on the Newton-IRLS path (NegBin, IG, scat). The score-side
        // `log|H|` override uses Newton-A's `Σ log|λ_i|`, so the analytic
        // θ-gradient MUST differentiate the same A — `fit.a_factor` is
        // Fisher-A which doesn't match. mgcv R's `gam.fit4.r:gdi2` does
        // the same: passes Newton observed-info weights into the C IFT
        // routine which differentiates Newton-A's log|H|.
        //
        // **Computed LAZILY here** (mgcv_rust pattern: `src/reml/mod.rs:
        // 2347-2487`'s `reml_gradient_mgcv_exact_ift_newton_at_beta`
        // builds Newton-A pieces at gradient time, not in PIRLS) — port
        // of v0.x's `compute_tk_kkt_inputs` moved out of `pirls::fit()`
        // so value-FD probes don't pay the O(p³) eigh cost.
        let newton_a_inv: Option<&ndarray::Array2<f64>> = newton_tk.map(|t| &t.a_newton_inv);

        // η-coord conversion of the μ-coord Level-1 derivatives. mgcv R's
        // `gam.fit4.r::dDeta()` (lines 5-78) converts via the link-Jacobian
        // factors before plugging into the C `gdi2` IFT machinery — this
        // is exactly the missing piece for non-identity-link families.
        //
        // Per-row factors (g'(μ) = `d_link_dmu`, etc):
        //   ig1 = 1 / g'(μ) = dμ/dη
        //   g2g = g''(μ) / g'(μ)²
        //   g3g = g'''(μ) / g'(μ)³
        //
        // η-coord derivatives (gam.fit4.r:47-51 + `Deta3` at :49):
        //   Detath  = Dmuth · ig1
        //   Deta2th = Dmu2th · ig1²  −  Dmuth · g2g · ig1
        //   Deta3   = Dmu3 · ig1³ − 3·Dmu2·g2g·ig1² + Dmu·(3·g2g² − g3g)·ig1
        //
        // For identity link (`ig1=1, g2g=g3g=0`) all three collapse to
        // the μ-coord values, preserving ocat behaviour exactly. For log
        // link (`ig1=μ, g2g=−1, g3g=2`) the factors above match the
        // hand-derived chain rule for W = ½·D_ηη.
        //
        // Note: mgcv_rust's `tweedie_joint.rs` plugs μ-coord derivs into
        // the IFT formula directly (no `dDeta` conversion) and its parity
        // tests only check μ predictions, so the bug was never exposed
        // there. gamrs diverges from mgcv_rust here and follows mgcv R.
        // mapv-style — see hess_via_ift_level2 for the rationale.
        let ig1: Array1<f64> = fit.mu.mapv(|mu_i| {
            let gp = self.family_base.link.d_link_dmu(mu_i);
            if gp.abs() < 1e-300 {
                0.0
            } else {
                1.0 / gp
            }
        });
        let g2g: Array1<f64> = fit.mu.mapv(|mu_i| {
            let gp = self.family_base.link.d_link_dmu(mu_i);
            if gp.abs() < 1e-300 {
                0.0
            } else {
                self.family_base.link.d2_link_dmu(mu_i) / (gp * gp)
            }
        });
        let g3g: Array1<f64> = fit.mu.mapv(|mu_i| {
            let gp = self.family_base.link.d_link_dmu(mu_i);
            if gp.abs() < 1e-300 {
                0.0
            } else {
                self.family_base.link.d3_link_dmu(mu_i) / (gp * gp * gp)
            }
        });
        let prior_w_view = self.prior_weights.as_ref().map(|w| w.view());
        let dmu_arr: Array1<f64> = Array1::from_shape_fn(n, |i| {
            let wt_i = prior_w_view.as_ref().map(|w| w[i]).unwrap_or(1.0);
            wt_i * family.loss.d_loss_dmu(self.y[i], fit.mu[i])
        });
        let dmu2_arr: Array1<f64> = Array1::from_shape_fn(n, |i| {
            let wt_i = prior_w_view.as_ref().map(|w| w[i]).unwrap_or(1.0);
            wt_i * family.loss.d2_loss_dmu(self.y[i], fit.mu[i])
        });

        // Per-row Deta3[i] = Dmu3·ig1³ − 3·Dmu2·g2g·ig1² + Dmu·(3·g2g² − g3g)·ig1.
        // Broadcast-expression form — autovectorises; indexed loops don't
        // (mgcv_rust pattern at `reml/mod.rs:1443`).
        let ig1_2: Array1<f64> = &ig1 * &ig1;
        let ig1_3: Array1<f64> = &ig1_2 * &ig1;
        let g2g_2: Array1<f64> = &g2g * &g2g;
        let deta3: Array1<f64> = &level1.dmu3 * &ig1_3 - 3.0 * (&dmu2_arr * &g2g) * &ig1_2
            + &dmu_arr * (3.0 * &g2g_2 - &g3g) * &ig1;

        let xs = self.x_design.split();
        // dβ/dθ_k = −H⁻¹ · X' · Detath[:, k] / 2 (η-coord IFT).
        // Broadcast for Detath build; matvec for X' · Detath.
        let mut dbeta_dtheta = Array2::<f64>::zeros((p, n_theta));
        for k in 0..n_theta {
            let detath_k: Array1<f64> = &level1.dmuth.column(k) * &ig1;
            let rhs: Array1<f64> = xs.t_dot_vec(detath_k.view()) * 0.5;
            let v: Array1<f64> = if let Some(a_inv) = newton_a_inv {
                a_inv.dot(&rhs)
            } else {
                S::solve(&fit.a_factor, rhs.view())
            };
            let mut col = dbeta_dtheta.column_mut(k);
            col.assign(&v);
            col.mapv_inplace(|x| -x);
        }

        // h_diag[i] = X_i' H⁻¹ X_i. With Newton-A, this is the precomputed
        // `lev_uw` from the lazy TkKKTInputs above (`lazy_tk_kkt_inputs`
        // computed it as `x_iᵀ · A_newton⁻¹ · x_i` — port of v0.x
        // `compute_tk_kkt_inputs`).
        let h_diag: Array1<f64> = if let Some(tk) = newton_tk {
            tk.lev_uw.clone()
        } else {
            xs.leverage(fit.a_inv_ref().view())
        };

        // `Σᵢ ∂ls_i/∂θ_k` per shape axis — the `-ls$d1` row of mgcv
        // `gam.fit5.r:1668`. Ocat returns zeros (ls≡0) so the original
        // Level1 client never needed this; NegBin / scat / TDist do.
        //
        // **Must read the PERTURBED family** (caller-provided `family`),
        // NOT `self.family_base`: `family_base` holds the construction-time
        // shape params (e.g. θ=3.0 from `negbin_log(3.0)`) and never sees
        // outer-Newton probes. Without this fix, NegBin's analytic shape
        // gradient on the `log θ` axis used `dls/dθ` at the original θ
        // everywhere — which is *constant in the perturbed θ*, contributing
        // an O(10) error on the shape axis (was 6-23% rel-err on the
        // `negbin_multismooth_analytic_grad_matches_fd` test).
        let sum_dls_dtheta = family.loss.sum_saturated_log_lik_dtheta(
            self.y.view(),
            1.0,
            self.prior_weights.as_ref().map(|w| w.view()),
        );
        debug_assert_eq!(
            sum_dls_dtheta.len(),
            n_theta,
            "sum_saturated_log_lik_dtheta must return n_shape_params entries"
        );

        // Trace-term weights consistent with the family's observed/expected
        // IRLS weight switch (scat). The override returns ∂W/∂θ and ∂W/∂μ of
        // the SAME W the score's `log|H|` factorises, so the trace term
        // differentiates the right A on the outlier (expected-weight) rows —
        // the generic ½·(Deta2th + Deta3·x_db) path is wrong there. `None` ⇒
        // generic path (NegBin/IG/Tweedie). See `Loss::ift_trace_weight_derivs`.
        let trace_override = family.loss.ift_trace_weight_derivs(
            self.y.view(),
            fit.eta.view(),
            self.prior_weights.as_ref().map(|w| w.view()),
        );

        let mut grad = Array1::<f64>::zeros(n_theta);
        for k in 0..n_theta {
            // Envelope: Σᵢ Dth[i, k] = ∂(D + P)/∂θ_k.
            let sum_dth_k: f64 = level1.dth.column(k).sum();
            // tr(H⁻¹ ∂H/∂θ_k) = Σᵢ ∂W_i/∂θ_k|_total · h_diag[i], where the
            // total weight derivative folds in the μ-chain via
            // x_db = X · dbeta_dtheta[:,k] (hoisted as a single matvec).
            let x_db: Array1<f64> = xs.dot_vec(dbeta_dtheta.column(k));
            let s_arr: Array1<f64> = if let Some((dw_dtheta, dw_dmu)) = trace_override.as_ref() {
                // ∂W_i/∂θ_k + ∂W_i/∂μ_i · x_db_i (working-weight coords;
                // identity link, so no ig1/g2g conversion needed).
                &dw_dtheta.column(k) + &(dw_dmu * &x_db)
            } else {
                let dmu2th_k = level1.dmu2th.column(k);
                let dmuth_k = level1.dmuth.column(k);
                // Deta2th_k = Dmu2th·ig1² − Dmuth·g2g·ig1 (broadcast).
                let deta2th_k: Array1<f64> = &dmu2th_k * &ig1_2 - &dmuth_k * &g2g * &ig1;
                // s_arr = ½·(Deta2th_k + Deta3·x_db).
                (&deta2th_k + &deta3 * &x_db) * 0.5
            };
            let trace_term: f64 = (&s_arr * &h_diag).sum();
            grad[k] = 0.5 * sum_dth_k + 0.5 * trace_term - sum_dls_dtheta[k];
        }
        Ok(grad)
    }

    /// Gradient at θ given an already-converged inner fit at θ. Mirrors
    /// `compute_value_grad`'s gradient block (no second PIRLS solve).
    /// Returns the gradient plus a `FrozenBetaCtx` that the FD probes
    /// reuse to skip the per-probe inner solve.
    ///
    /// Thin `None`-cache wrapper kept for API symmetry with
    /// `eval_grad_with_fit_cached` (the variant the FD-Hessian path calls);
    /// currently no in-crate caller, hence `allow(dead_code)`.
    #[allow(dead_code)]
    pub(in crate::score::shape_aware) fn eval_grad_with_fit(
        &self,
        theta: &Array1<f64>,
        fit: &GaussianInnerFit<S>,
        family: &Family<L, K, V>,
    ) -> Result<(Array1<f64>, FrozenBetaCtx)> {
        let rho_slice: Vec<f64> = theta.iter().take(self.s_list.len()).copied().collect();
        let tk = self.newton_tk(fit, family, &rho_slice);
        self.eval_grad_with_fit_cached(theta, fit, family, None, tk.as_ref())
    }

    /// Cached variant of [`Self::eval_grad_with_fit`] — accepts a
    /// pre-computed `Level1ShapeDerivs` to skip the internal
    /// `family.loss.level1_shape_derivatives(...)` call. Used by
    /// `compute_value_grad_hess_analytical` to share Level-1 with the
    /// Hessian dispatch (both consumers need it at the same θ; cost was
    /// being paid twice).
    pub(in crate::score::shape_aware) fn eval_grad_with_fit_cached(
        &self,
        theta: &Array1<f64>,
        fit: &GaussianInnerFit<S>,
        family: &Family<L, K, V>,
        level1_cached: Option<&Level1ShapeDerivs>,
        newton_tk: Option<&crate::inner::TkKKTInputs>,
    ) -> Result<(Array1<f64>, FrozenBetaCtx)> {
        let n_terms = self.s_list.len();
        let n_shape = family.n_shape_params();
        let rho_slice: Vec<f64> = theta.slice(ndarray::s![..n_terms]).to_vec();

        let mut bsb_per_term: Vec<f64> = Vec::with_capacity(n_terms);
        let mut tr_hinv_s_per_term: Vec<f64> = Vec::with_capacity(n_terms);
        let mut bsb_total = 0.0_f64;
        for j in 0..n_terms {
            let s_beta = self.s_list[j].dot(&fit.beta);
            let bsb_j: f64 = fit.beta.iter().zip(s_beta.iter()).map(|(a, b)| a * b).sum();
            let tr_hinv_s_j = fit.trace_a_inv(self.s_list[j].view());
            bsb_per_term.push(bsb_j);
            tr_hinv_s_per_term.push(tr_hinv_s_j);
            bsb_total += rho_slice[j].exp() * bsb_j;
        }
        let tr_hinv_xtwx = fit.p as f64;
        let phi_center = self
            .profile
            .dispersion(
                &family.loss,
                fit,
                1.0,
                bsb_total,
                tr_hinv_xtwx,
                self.mp,
                self.prior_weights.as_ref().map(|w| w.view()),
            )
            .unwrap_or(1.0);

        let rho_grad = self.compute_rho_envelope_gradient(
            fit,
            family,
            &rho_slice,
            &bsb_per_term,
            &tr_hinv_s_per_term,
            phi_center,
            newton_tk,
        )?;
        let mut g = Array1::<f64>::zeros(n_terms + n_shape);
        for j in 0..n_terms {
            g[j] = rho_grad[j];
        }
        if n_shape > 0 {
            let n_minus_mp = (fit.n as f64) - (self.mp as f64);
            let dp = fit.deviance + bsb_total;
            // Mirror `compute_value_grad`'s shape-gradient dispatch: prefer
            // the closed-form `analytic_shape_score_gradient`, then the
            // Level-1 IFT path (`analytic_shape_grad_via_ift`), then fall
            // back to FD on the score value. Before v0.10 this dropped
            // straight from analytic to FD-on-value — which forced TDist /
            // NegBin / Ocat (Level-1 families with no closed-form
            // envelope-gradient) to re-converge PIRLS `2·n_shape` times
            // for the centre gradient. The IFT path needs only the already
            // converged `fit`, so plumbing it here saves those probes
            // verbatim. (For TDist n_shape=2 that's 4 PIRLS / outer iter —
            // the dominant cost in the v0.10 scat bench row.)
            if let Some(analytic) = family.loss.analytic_shape_score_gradient(
                self.y.view(),
                fit.mu.view(),
                dp,
                n_minus_mp,
                phi_center,
                self.prior_weights.as_ref().map(|w| w.view()),
            ) {
                debug_assert_eq!(analytic.len(), n_shape);
                for k in 0..n_shape {
                    g[n_terms + k] = analytic[k];
                }
                if let Some(chain) = self.shape_log_det_chain(fit, family, &rho_slice, newton_tk) {
                    for k in 0..n_shape {
                        g[n_terms + k] += 0.5 * chain[k];
                    }
                }
            } else {
                // Try the cached Level-1 (if caller supplied); else
                // compute on demand. The cached path eliminates one
                // per-row Level-1 pass (~50-100 μs on scat 1d n=2000)
                // when the caller already needs Level-1 elsewhere
                // (e.g. for the Hessian assembly).
                let level1_owned;
                let level1_ref: Option<&Level1ShapeDerivs> = match level1_cached {
                    Some(lv) => Some(lv),
                    None => match family.loss.level1_shape_derivatives(
                        self.y.view(),
                        fit.eta.view(),
                        self.prior_weights.as_ref().map(|w| w.view()),
                    ) {
                        Some(lv) => {
                            level1_owned = lv;
                            Some(&level1_owned)
                        }
                        None => None,
                    },
                };
                if let Some(level1) = level1_ref {
                    let shape_grad =
                        self.analytic_shape_grad_via_ift(fit, family, level1, n_terms, newton_tk)?;
                    debug_assert_eq!(shape_grad.len(), n_shape);
                    for k in 0..n_shape {
                        g[n_terms + k] = shape_grad[k];
                    }
                } else {
                    // Last-resort FD fallback: runs PIRLS at θ ± h. None
                    // of gamrs's shipped families hit this — every
                    // shape-aware family supplies either
                    // `analytic_shape_score_gradient` or `level1_shape_derivatives`.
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
        }
        Ok((
            g,
            FrozenBetaCtx {
                bsb_per_term,
                tr_hinv_s_per_term,
                bsb_total,
                phi_center,
                n_minus_mp: (fit.n as f64) - (self.mp as f64),
                deviance: fit.deviance,
            },
        ))
    }

    /// Evaluate the analytic envelope gradient at `theta` using a FROZEN
    /// inner fit (β̂, μ̂, tr(H⁻¹S), bsb, deviance from θ_center). The
    /// family is cloned and `set_shape_params(θ[1..])` is called so the
    /// shape-gradient sees the perturbed state.
    ///
    /// Shape-gradient dispatch mirrors `compute_value_grad` /
    /// `eval_grad_with_fit`: closed-form `analytic_shape_score_gradient`
    /// → Level-1 `analytic_shape_grad_via_ift` → panic. The IFT branch
    /// recomputes the per-row Level-1 derivatives at frozen `eta` but with
    /// the perturbed family so the resulting gradient picks up the shape
    /// perturbation — exactly what the Hessian FD probes need from a
    /// frozen-β evaluator. Without the IFT branch, TDist / NegBin / Ocat
    /// (which only provide Level-1, not closed-form, shape derivatives)
    /// would have no way to drive `hess_via_fd_frozen_beta`'s shape FD
    /// probes and the dispatch had to fall back to `hess_via_ift_analytic`
    /// (2·n_shape PIRLS per outer iter).
    pub(in crate::score::shape_aware) fn eval_grad_frozen_beta(
        &self,
        theta: &Array1<f64>,
        fit: &GaussianInnerFit<S>,
        ctx: &FrozenBetaCtx,
    ) -> Result<Array1<f64>> {
        let n_terms = self.s_list.len();
        let n_shape = self.family_base.n_shape_params();
        debug_assert_eq!(theta.len(), n_terms + n_shape);
        debug_assert_eq!(ctx.bsb_per_term.len(), n_terms);
        let rho_slice: Vec<f64> = theta.slice(ndarray::s![..n_terms]).to_vec();
        let shape_slice: Vec<f64> = theta.iter().skip(n_terms).copied().collect();

        let mut family = self.family_base.clone();
        if n_shape > 0 {
            family.set_shape_params(&shape_slice);
        }

        // bsb_total at perturbed ρ but frozen-β bsb_j per term.
        let bsb_total: f64 = (0..n_terms)
            .map(|j| rho_slice[j].exp() * ctx.bsb_per_term[j])
            .sum();

        // φ at the perturbed family — OwnedByLossProfile (Tweedie) reads
        // `loss.phi`; FixedAtOneProfile stays at 1. Either way the
        // frozen-fit handles (bsb_per_term, tr_hinv_s_per_term) are reused.
        let phi = self
            .profile
            .dispersion(
                &family.loss,
                fit,
                1.0,
                bsb_total,
                fit.p as f64,
                self.mp,
                self.prior_weights.as_ref().map(|w| w.view()),
            )
            .unwrap_or(ctx.phi_center);

        // Reuse the same envelope ρ-gradient helper so the formula stays
        // in one place (commit message: DRY).
        let tk = self.newton_tk(fit, &family, &rho_slice);
        let rho_grad = self.compute_rho_envelope_gradient(
            fit,
            &family,
            &rho_slice,
            &ctx.bsb_per_term,
            &ctx.tr_hinv_s_per_term,
            phi,
            tk.as_ref(),
        )?;
        let mut g = Array1::<f64>::zeros(n_terms + n_shape);
        for j in 0..n_terms {
            g[j] = rho_grad[j];
        }
        if n_shape > 0 {
            let dp = ctx.deviance + bsb_total;
            if let Some(analytic) = family.loss.analytic_shape_score_gradient(
                self.y.view(),
                fit.mu.view(),
                dp,
                ctx.n_minus_mp,
                phi,
                self.prior_weights.as_ref().map(|w| w.view()),
            ) {
                debug_assert_eq!(analytic.len(), n_shape);
                for k in 0..n_shape {
                    g[n_terms + k] = analytic[k];
                }
                if let Some(chain) = self.shape_log_det_chain(fit, &family, &rho_slice, tk.as_ref())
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
                // IFT analytic shape gradient at frozen β̂ / μ̂ / η̂ but
                // PERTURBED family. The Level-1 derivs above already
                // reflect the perturbed (ν, σ²) / θ_NB / etc; the IFT
                // pieces (A⁻¹, h_diag) are recomputed inside via the
                // frozen `fit`. This is the structural twin of
                // `compute_value_grad`'s IFT path but without re-running
                // PIRLS at θ ± h.
                let shape_grad =
                    self.analytic_shape_grad_via_ift(fit, &family, &level1, n_terms, tk.as_ref())?;
                debug_assert_eq!(shape_grad.len(), n_shape);
                for k in 0..n_shape {
                    g[n_terms + k] = shape_grad[k];
                }
            } else {
                panic!(
                    "eval_grad_frozen_beta called for a family without \
                     analytic_shape_score_gradient or level1_shape_derivatives \
                     — gate this with has_analytic_shape_grad / has_ift_shape_grad \
                     in the caller."
                );
            }
        }
        Ok(g)
    }
}
