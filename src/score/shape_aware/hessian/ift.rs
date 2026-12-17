//! The IFT-based Hessians of `ShapeAwareEnvelopeScore`: the analytic ρ block with
//! FD shape rows, and the full Level-2 analytic joint Hessian.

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
    /// Hybrid Hessian: analytic IFT for the M×M ρ block + FD-on-grad for
    /// shape rows/cols.
    ///
    /// Mathematical decomposition of the joint (ρ, θ_shape) Hessian:
    ///
    /// ```text
    ///   H = [ H_ρρ   H_ρθ ]    H_ρρ : M × M     ← analytic IFT
    ///       [ H_θρ   H_θθ ]    H_θρ = H_ρθ'     ← FD-on-grad probes
    ///                          H_θθ : n_shape × n_shape
    /// ```
    ///
    /// - **H_ρρ** comes from [`super::super::super::hess_ift::hess_ift_rho`], a
    ///   line-by-line port of mgcv_rust `reml_hessian_mgcv_exact_ift`
    ///   (`src/reml/mod.rs:2511-2813`). Zero PIRLS solves.
    /// - **H_θθ and H_ρθ** come from `2·n_shape` central-FD probes on the
    ///   analytic gradient along the shape axes only. Each probe runs
    ///   PIRLS to convergence at perturbed θ_shape, which captures the
    ///   full β-chain through `dβ/dθ_shape` (envelope theorem keeps the
    ///   shape ρ-gradient exact to O(h) when the shape gradient is
    ///   analytic via `analytic_shape_grad_via_ift`).
    /// - **H_θρ** is filled from the FD-on-grad probes' ρ entries of
    ///   `g_plus / g_minus`, then symmetrised with H_ρθ for numerical
    ///   stability (matches `hess_via_fd_on_grad`'s symmetrise pass).
    ///
    /// Total cost: `2 · n_shape` PIRLS solves per outer-Newton iter, vs
    /// `hess_via_fd_on_grad`'s `2 · (M + n_shape)`. NegBin 1-D (M=1,
    /// n_shape=1) drops from 4 to 2 PIRLS; NegBin 2-D from 6 to 2.
    ///
    /// **A consistency choice**: when the loss is on the Newton-IRLS path
    /// (NegBin / TDist), the IFT helper uses the **Newton A** (NOT Fisher
    /// A from `fit.a_factor`) so it differentiates the SAME `log|H|`
    /// the score formula uses (`score.rs:265-282`). The Newton A is
    /// materialised via `lazy_tk_kkt_inputs` (gradient.rs:314), matching
    /// the analytic shape-gradient path's choice. For Ocat (Fisher==Newton)
    /// `fit.a_factor` is used directly.
    pub(super) fn hess_via_ift_analytic(
        &self,
        theta: &Array1<f64>,
        fit: &GaussianInnerFit<S>,
        family: &crate::family::Family<L, K, V>,
        n_shape: usize,
        frozen_ctx: &FrozenBetaCtx,
    ) -> Result<Array2<f64>> {
        let d = theta.len();
        let n_terms = self.s_list.len();
        debug_assert_eq!(d, n_terms + n_shape);
        let mut h = Array2::<f64>::zeros((d, d));

        // -----------------------------------------------------------------
        // 1) Analytic M×M ρ block via the IFT Hessian helper.
        // -----------------------------------------------------------------
        // Build the score's `λ_j = exp(ρ_j)` and σ². Mirrors the gradient
        // path's `bsb_total` aggregation (gradient.rs:200) and the score's
        // dispersion read (`Profile::dispersion`).
        let rho_slice: Vec<f64> = theta.slice(ndarray::s![..n_terms]).to_vec();
        let lambda: Vec<f64> = rho_slice.iter().map(|&r| r.exp()).collect();
        let mut bsb_total = 0.0_f64;
        for j in 0..n_terms {
            let s_beta = self.s_list[j].dot(&fit.beta);
            let bsb_j: f64 = fit.beta.iter().zip(s_beta.iter()).map(|(a, b)| a * b).sum();
            bsb_total += lambda[j] * bsb_j;
        }
        let sigma2 = self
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
            .unwrap_or(1.0);

        // Newton-A path for `use_newton_irls()` families (NegBin, TDist).
        // Falls back to Fisher A for Ocat. Mirrors `analytic_shape_grad_via_ift`
        // (gradient.rs:298-329): the score's `log|H|` is the Newton one for
        // these families, so the IFT Hessian MUST differentiate the SAME A.
        let use_newton = family.loss.use_newton_irls();
        let lazy_tk = if use_newton {
            let prior_w = self
                .prior_weights
                .clone()
                .unwrap_or_else(|| Array1::ones(fit.n));
            let rho_arr = Array1::from(rho_slice.clone());
            crate::inner::pirls::lazy_tk_kkt_inputs(
                family,
                &self.y,
                &fit.mu,
                &fit.beta,
                &prior_w,
                &self.x_design,
                &self.s_list,
                self.penalty_blocks(),
                &rho_arr,
            )
        } else {
            None
        };

        // Materialise `xtwx` and `a_inv` consistently. Newton path: pull
        // `A⁻¹` from `lazy_tk` (which already built A_newton⁻¹), rebuild
        // `w_newton` to derive `xtwx_newton = X' diag(w_newton) X`. Fisher
        // path: build xtwx from `fit.working_weights` and use `fit.a_inv()`.
        // `dev_grad_beta` then uses the SAME W/working_response pair so
        // the term-2 `(dev_grad)·b2` piece stays consistent.
        let (a_inv, xtwx_owned, dev_grad_beta) = if let Some(ref tk) = lazy_tk {
            let a_inv = &tk.a_newton_inv;
            // PIRLS's own Newton working weight (α ≤ 0 falls back to Fisher),
            // which is what `fit.working_response` was stamped with.
            let n = fit.n;
            let mut w_newton = Array1::<f64>::zeros(n);
            for i in 0..n {
                let mu_i = fit.mu[i];
                let var_i = family.variance.variance(mu_i).max(1e-300);
                let g_prime_mu = family.link.d_link_dmu(mu_i);
                let wf = 1.0 / (var_i * g_prime_mu * g_prime_mu);
                let v_prime = family.variance.d_variance(mu_i);
                let v1n = v_prime / var_i;
                let g_double_prime = family.link.d2_link_dmu(mu_i);
                let g2n = g_double_prime / g_prime_mu;
                let c_resid = self.y[i] - mu_i;
                let alpha_raw = 1.0 + c_resid * (v1n + g2n);
                let alpha = if alpha_raw > 0.0 && alpha_raw.is_finite() {
                    alpha_raw
                } else {
                    1.0
                };
                w_newton[i] = self.prior_weights.as_ref().map_or(1.0, |w| w[i]) * wf * alpha;
            }
            let xtwx_n = build_xtwx(&self.x_design, &w_newton);
            // Newton normal equation: `X'·W_n·(z_n − Xβ) = λSβ` at converged β.
            // `fit.working_response` was stamped at the Newton fixed point
            // (pirls.rs:567 / :707), so `compute_dev_grad_beta_working_rss`
            // returns `-2·λSβ` here.
            let dev_grad = compute_dev_grad_beta_working_rss(
                &self.x_design,
                &w_newton,
                &fit.working_response,
                &fit.beta,
            );
            (a_inv, xtwx_n, dev_grad)
        } else {
            // Fisher / Ocat path.
            let a_inv = fit.a_inv_ref();
            let xtwx_f = build_xtwx(&self.x_design, &fit.working_weights);
            let dev_grad = compute_dev_grad_beta_working_rss(
                &self.x_design,
                &fit.working_weights,
                &fit.working_response,
                &fit.beta,
            );
            (a_inv, xtwx_f, dev_grad)
        };

        let ctx = HessIftCtx {
            s_list: &self.s_list,
            s_blocks: self.penalty_blocks(),
            lambda: &lambda,
            beta: &fit.beta,
            a_inv,
            xtwx: &xtwx_owned,
            sigma2,
            dev_grad_beta: &dev_grad_beta,
        };
        let rho = theta.slice(ndarray::s![..n_terms]).to_owned();
        let log_det_s = self.log_det_s.eval(&rho)?;
        let h_rho = hess_ift_rho(&ctx) - 0.5 * log_det_s.hess;
        for i in 0..n_terms {
            for j in 0..n_terms {
                h[[i, j]] = h_rho[[i, j]];
            }
        }

        // -----------------------------------------------------------------
        // 2) Frozen-β IFT FD for shape rows/cols (n_shape probes, 0 PIRLS).
        // -----------------------------------------------------------------
        // Previous implementation ran `compute_value_grad(θ ± h)` per shape
        // axis, which re-converges PIRLS at the perturbed shape (2·n_shape
        // PIRLS / outer iter). `eval_grad_frozen_beta` returns the IFT
        // analytic gradient at frozen β̂ / μ̂ / η̂ with perturbed family,
        // so the FD now costs only level-1 evaluations + one A_inv·X'·v
        // solve per probe — zero PIRLS. Envelope-theorem analysis: the
        // gradient error from frozen β is O(h), which becomes O(h²) under
        // central FD — the same bound the IFT shape probes against
        // converged β̂ already achieve.
        if n_shape > 0 {
            let eps = 1.0e-4;
            for k in 0..n_shape {
                let mut t_plus = theta.clone();
                let mut t_minus = theta.clone();
                t_plus[n_terms + k] += eps;
                t_minus[n_terms + k] -= eps;
                let g_plus = self.eval_grad_frozen_beta(&t_plus, fit, frozen_ctx)?;
                let g_minus = self.eval_grad_frozen_beta(&t_minus, fit, frozen_ctx)?;
                let col = n_terms + k;
                for j in 0..d {
                    h[[j, col]] = (g_plus[j] - g_minus[j]) / (2.0 * eps);
                }
            }
            // Symmetrise the cross block (n_terms × n_shape) — the FD column
            // for shape axis k carries `H_ρ_k = ∂g_ρ/∂θ_k`; H[i, n_terms+k]
            // was just filled, and H[n_terms+k, i] should equal it.
            for i in 0..n_terms {
                for k in 0..n_shape {
                    let col = n_terms + k;
                    h[[col, i]] = h[[i, col]];
                }
            }
            // Symmetrise within the shape block too (in case the FD probe
            // introduced asymmetry — matches `hess_via_fd_on_grad`'s pass).
            for a in 0..n_shape {
                for b in (a + 1)..n_shape {
                    let r = n_terms + a;
                    let c = n_terms + b;
                    let avg = 0.5 * (h[[r, c]] + h[[c, r]]);
                    h[[r, c]] = avg;
                    h[[c, r]] = avg;
                }
            }
        }

        Ok(h)
    }

    /// **Full Level-2 analytic** REML/LAML Hessian over the joint
    /// `(M + n_shape)` outer-Newton coordinates — port of mgcv_rust
    /// `src/reml/mod.rs::tdist_gdi2_native` (the Hessian half, lines
    /// 1434-1562), translated into gamrs's outer ordering
    /// `[ρ_1, …, ρ_M, θ_1, …, θ_n_shape]` directly so there's no
    /// permutation step.
    ///
    /// Mathematical sketch. At PIRLS-converged β̂ the score is
    /// `S = Dp/(2φ) − ls + ½ log|A| − ½ log|λS|+ − ½·Mp·log(2πφ)` where
    /// `A = X' W X + Σλ_k S_k` and `W = ½·d2_loss_dmu` (mgcv convention).
    /// The total derivative w.r.t. an outer axis `θ` chains through β
    /// via the IFT first-order `b1[k] = ∂β/∂θ_k`:
    ///   - **λ axis**: `b1[k] = −λ_k · A⁻¹ S_k β`
    ///   - **shape axis**: `b1[k] = −½ · A⁻¹ X' Dmuth[k]`
    /// `η1[k] = X·b1[k]` is the linear-predictor sensitivity per axis,
    /// `a1[k] = ∂A/∂θ_k` the matrix sensitivity, and `b2[i,k]` /
    /// `eta2[i,k]` / `a2[i,k]` the matched second-order quantities (with
    /// `b2` solved against the same `A`). The Hessian assembles as
    /// `hess[i,k] = ½·(d2[i,k] + p2[i,k]) − ls2[i,k] + ½·ldet2[i,k]`,
    /// each component a Level-1 / Level-2 chain — see comments inline.
    ///
    /// PIRLS economy: **0 inner solves** (the converged fit's A_inv is
    /// reused; b2 is solved via the same factorisation). One pass over
    /// the `(M + n_shape)²` upper-triangular Hessian entries.
    ///
    /// **A convention**: uses `fit.a_factor` (Fisher A for use_newton_irls
    /// = false families, Newton A otherwise) to match the existing
    /// `analytic_shape_grad_via_ift` IFT gradient. This is the same
    /// matrix the score formula's `log|H|` differentiates, so the
    /// Hessian and gradient share a single A throughout.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hess_via_ift_level2(
        &self,
        theta: &Array1<f64>,
        fit: &GaussianInnerFit<S>,
        family: &crate::family::Family<L, K, V>,
        lv1: &crate::traits::Level1ShapeDerivs,
        lv2: &crate::traits::Level2ShapeDerivs,
        n_shape: usize,
        ctx: &FrozenBetaCtx,
        newton_tk: Option<&crate::inner::TkKKTInputs>,
    ) -> Result<Array2<f64>> {
        use ndarray::s;
        let n_terms = self.s_list.len();
        let ntot = n_terms + n_shape;
        debug_assert_eq!(theta.len(), ntot);
        let n = fit.n;
        let p = fit.p;
        let xs = self.x_design.split();

        // ---- Pick A_inv (Newton-A for use_newton_irls families, else
        // the Fisher A from the converged fit). Mirrors
        // `analytic_shape_grad_via_ift` — keeps grad/Hess consistent.
        let rho_slice: Vec<f64> = theta.slice(s![..n_terms]).to_vec();
        let lambda: Vec<f64> = rho_slice.iter().map(|&r| r.exp()).collect();
        let phi = ctx.phi_center;
        let a_inv_fisher;
        let a_inv: &Array2<f64> = match newton_tk {
            Some(tk) => &tk.a_newton_inv,
            None => {
                a_inv_fisher = fit.a_inv();
                &a_inv_fisher
            }
        };

        // ---- Level-1/2 arrays to η coordinates (mgcv `gam.fit4` `dDeta`):
        // Faà di Bruno with μ_η, μ_ηη, … from the link. Identity: unchanged.
        let link = &self.family_base.link;
        let prior_w_view = self.prior_weights.as_ref().map(|w| w.view());
        let mut m = Array2::<f64>::zeros((n, 4));
        for i in 0..n {
            let mu_i = fit.mu[i];
            let g1 = link.d_link_dmu(mu_i);
            let (g2, g3, g4) = (
                link.d2_link_dmu(mu_i),
                link.d3_link_dmu(mu_i),
                link.d4_link_dmu(mu_i),
            );
            m[[i, 0]] = 1.0 / g1;
            m[[i, 1]] = -g2 / g1.powi(3);
            m[[i, 2]] = (3.0 * g2 * g2 - g1 * g3) / g1.powi(5);
            m[[i, 3]] = (10.0 * g1 * g2 * g3 - g1 * g1 * g4 - 15.0 * g2.powi(3)) / g1.powi(7);
        }
        let col = |k: usize| m.column(k).to_owned();
        let (m1, m2, m3, m4) = (col(0), col(1), col(2), col(3));
        let wt = |i: usize| prior_w_view.as_ref().map_or(1.0, |w| w[i]);
        let d1 = Array1::from_shape_fn(n, |i| wt(i) * family.loss.d_loss_dmu(self.y[i], fit.mu[i]));
        let d2 =
            Array1::from_shape_fn(n, |i| wt(i) * family.loss.d2_loss_dmu(self.y[i], fit.mu[i]));
        let dmu_arr = &d1 * &m1;
        let dmu2_arr = &d2 * &m1 * &m1 + &d1 * &m2;
        let eta3 = |d3: ndarray::ArrayView1<f64>,
                    d2: ndarray::ArrayView1<f64>,
                    d1: ndarray::ArrayView1<f64>| {
            &d3 * &m1 * &m1 * &m1 + 3.0 * &d2 * &m1 * &m2 + &d1 * &m3
        };
        let eta_cols = |a: &Array2<f64>, f: &dyn Fn(usize, usize) -> f64| {
            Array2::from_shape_fn(a.dim(), |(i, k)| f(i, k))
        };
        let lv1_eta = crate::traits::Level1ShapeDerivs {
            dmu3: eta3(lv1.dmu3.view(), d2.view(), d1.view()),
            dth: lv1.dth.clone(),
            dmuth: eta_cols(&lv1.dmuth, &|i, k| lv1.dmuth[[i, k]] * m1[i]),
            dmu2th: eta_cols(&lv1.dmu2th, &|i, k| {
                lv1.dmu2th[[i, k]] * m1[i] * m1[i] + lv1.dmuth[[i, k]] * m2[i]
            }),
        };
        let lv2_eta = crate::traits::Level2ShapeDerivs {
            dmu4: &lv2.dmu4 * &m1 * &m1 * &m1 * &m1
                + 6.0 * &lv1.dmu3 * &m1 * &m1 * &m2
                + &d2 * &(3.0 * &m2 * &m2 + 4.0 * &m1 * &m3)
                + &d1 * &m4,
            dmu3_th: eta_cols(&lv2.dmu3_th, &|i, k| {
                lv2.dmu3_th[[i, k]] * m1[i].powi(3)
                    + 3.0 * lv1.dmu2th[[i, k]] * m1[i] * m2[i]
                    + lv1.dmuth[[i, k]] * m3[i]
            }),
            dth2: lv2.dth2.clone(),
            dmu_th2: eta_cols(&lv2.dmu_th2, &|i, k| lv2.dmu_th2[[i, k]] * m1[i]),
            dmu2_th2: eta_cols(&lv2.dmu2_th2, &|i, k| {
                lv2.dmu2_th2[[i, k]] * m1[i] * m1[i] + lv2.dmu_th2[[i, k]] * m2[i]
            }),
        };
        let (lv1, lv2) = (&lv1_eta, &lv2_eta);

        // ---- b1[k]:  k=0..M-1 → ρ_k axis,  k=M..M+n_shape-1 → shape (k-M).
        // Layout: b1 is (p × ntot), column k is ∂β/∂axis_k.
        let mut b1 = Array2::<f64>::zeros((p, ntot));
        for k in 0..n_terms {
            // ρ axis: b1 = -λ_k · A_inv · S_k · β
            let s_k_beta: Array1<f64> = self.s_list[k].dot(&fit.beta);
            let ainv_sk_beta: Array1<f64> = a_inv.dot(&s_k_beta);
            let lam = lambda[k];
            for r in 0..p {
                b1[[r, k]] = -lam * ainv_sk_beta[r];
            }
        }
        for kk in 0..n_shape {
            // shape axis: b1 = -0.5 · A_inv · X' · Dmuth[:, kk]
            let dmuth_kk: Array1<f64> = lv1.dmuth.column(kk).to_owned();
            let xt_v: Array1<f64> = xs.t_dot_vec(dmuth_kk.view());
            let ainv_v: Array1<f64> = a_inv.dot(&xt_v);
            let col = n_terms + kk;
            for r in 0..p {
                b1[[r, col]] = -0.5 * ainv_v[r];
            }
        }
        // η1[k] = X · b1[k] (n × ntot). One matvec per axis instead of
        // a per-row dot product — ndarray's .dot() uses contiguous BLAS-
        // friendly iteration even at small p.
        let mut eta1 = Array2::<f64>::zeros((n, ntot));
        for k in 0..ntot {
            let b1k = b1.column(k).to_owned();
            let eta1_k = xs.dot_vec(b1k.view());
            eta1.column_mut(k).assign(&eta1_k);
        }

        // ---- s_beta_total = (Σ λ_j S_j) · β — reused throughout p1, p2.
        let mut s_beta_total = Array1::<f64>::zeros(p);
        for j in 0..n_terms {
            let s_j_beta = self.s_list[j].dot(&fit.beta);
            for r in 0..p {
                s_beta_total[r] += lambda[j] * s_j_beta[r];
            }
        }

        // ---- a1[k]: ∂A/∂axis_k — stored as a single weight vector w1[k]
        // representing the diagonal of X' diag(w1[k]) X plus a separate
        // penalty contribution for ρ axes. We never materialise the dense
        // a1; instead carry (w1, lam_penalty_idx) and compute traces on
        // the fly.
        //   ρ axis k:    a1[k] = X' diag(0.5·dmu3·η1[k]) X + λ_k·S_k
        //   shape k:     a1[k] = X' diag(0.5·dmu3·η1[k] + 0.5·Dmu2th[:, k-M]) X
        // We accumulate the LEVERAGE diag(X·A_inv·X') = h_diag and the
        // factored A_inv to compute tr(A_inv · a1) and tr((A_inv·a1)·(A_inv·a1')).
        let dmu3 = &lv1.dmu3;
        let mut w1 = Array2::<f64>::zeros((n, ntot)); // per-axis diag-weights
        for k in 0..n_terms {
            // w1[:, k] = 0.5 · dmu3 · eta1[:, k]  (broadcast).
            let col = 0.5 * dmu3 * eta1.column(k);
            w1.column_mut(k).assign(&col);
        }
        for kk in 0..n_shape {
            let col = n_terms + kk;
            for i in 0..n {
                w1[[i, col]] = 0.5 * dmu3[i] * eta1[[i, col]] + 0.5 * lv1.dmu2th[[i, kk]];
            }
        }

        // ---- Precompute A_inv · A_1[k]  (p × p) per axis (used by ldet2).
        // For ρ axis k, A_1[k] includes the λ_k·S_k term; that's a separate
        // contribution: A_inv·(X'·diag(w1)·X + λ_k·S_k).
        let mut ai_a1: Vec<Array2<f64>> = Vec::with_capacity(ntot);
        for k in 0..ntot {
            // A_1[k] = X' diag(w1[:, k]) X + (λ_k·S_k if k < M)
            let mut a1_k = xs.xtwx(w1.column(k));
            if k < n_terms {
                let lam = lambda[k];
                a1_k = a1_k + lam * &self.s_list[k];
            }
            ai_a1.push(crate::inner::split::dot_sparse_cols(
                a_inv.view(),
                a1_k.view(),
            ));
        }

        // ---- ls2: the saturated log-likelihood's Hessian over the shape axes.
        // Zero on ρ axes: it is λ-independent.
        let sum_d2ls = family.loss.sum_saturated_log_lik_d2theta(
            self.y.view(),
            1.0,
            self.prior_weights.as_ref().map(|w| w.view()),
        );
        debug_assert_eq!(sum_d2ls.len(), n_shape * (n_shape + 1) / 2);
        let mut ls2_full = Array2::<f64>::zeros((ntot, ntot));
        for a in 0..n_shape {
            for b in a..n_shape {
                let v = sum_d2ls[shape_pair_index(a, b, n_shape)];
                let r = n_terms + a;
                let c = n_terms + b;
                ls2_full[[r, c]] = v;
                ls2_full[[c, r]] = v;
            }
        }

        // ---- Main symmetric loop: for each (i, k) with i ≤ k, fill the
        // Hessian entry. Mirrors `tdist_gdi2_native` lines 1441-1551 with
        // index ranges adjusted to gamrs's `[ρ; θ]` layout.
        // S_m·b1[k] and S_j·β, reused across the (i, k) pairs.
        let s_b1: Vec<Array2<f64>> = self.s_list.iter().map(|s_m| s_m.dot(&b1)).collect();
        let s_beta: Vec<Array1<f64>> = self.s_list.iter().map(|s_j| s_j.dot(&fit.beta)).collect();
        let ai_a1_t: Vec<Array2<f64>> = ai_a1
            .iter()
            .map(|m| m.t().as_standard_layout().into_owned())
            .collect();
        let h = xs.leverage(a_inv.view());
        let tr_ainv_s: Vec<f64> = self
            .s_list
            .iter()
            .map(|s_j| (a_inv * &s_j.t()).sum())
            .collect();
        let mut hess = Array2::<f64>::zeros((ntot, ntot));
        for i in 0..ntot {
            for k in i..ntot {
                // ── Build RHS for b2[i,k] solve ──────────────────────
                // mgcv: rhs_w starts as -det3 · η1[i] · η1[k] (n-vector).
                // Then μ-cross-θ corrections: -Dmuth[k]·η1[i] (if k shape)
                // and -Dmuth[i]·η1[k] (if i shape).
                //
                // **Broadcast-expression form** instead of indexed for-loops.
                // ndarray's `&a * &b * &c` compiles to SIMD-friendly
                // element-wise iteration without bounds-check overhead per
                // step. The mgcv_rust port uses this exact pattern at
                // `nn_exploring/src/reml/mod.rs:1443`.
                let eta1_i = eta1.column(i);
                let eta1_k = eta1.column(k);
                // dmu3 is `&Array1<f64>`; -& doesn't apply to a reference,
                // so use `-1.0 * &dmu3` to negate inline.
                let mut rhs_w: Array1<f64> = (-1.0 * dmu3) * eta1_i * eta1_k;
                if k >= n_terms {
                    let kk = k - n_terms;
                    let dmuth_k = lv1.dmu2th.column(kk);
                    rhs_w = rhs_w - &dmuth_k * &eta1_i;
                }
                if i >= n_terms {
                    let ii = i - n_terms;
                    let dmuth_i = lv1.dmu2th.column(ii);
                    rhs_w = rhs_w - &dmuth_i * &eta1_k;
                }
                // rhs (length p) = X' · rhs_w
                let mut rhs: Array1<f64> = xs.t_dot_vec(rhs_w.view());
                // Penalty contributions to RHS:
                //   if k is ρ: -2 λ_k · S_k · b1[i]
                //   if i is ρ: -2 λ_i · S_i · b1[k]
                //   if i == k AND ρ: extra -2 λ_i · S_i · β
                if k < n_terms {
                    let s_k_b1_i = s_b1[k].column(i);
                    let lam = lambda[k];
                    for r in 0..p {
                        rhs[r] -= 2.0 * lam * s_k_b1_i[r];
                    }
                }
                if i < n_terms {
                    let s_i_b1_k = s_b1[i].column(k);
                    let lam = lambda[i];
                    for r in 0..p {
                        rhs[r] -= 2.0 * lam * s_i_b1_k[r];
                    }
                }
                if i == k && i < n_terms {
                    // mgcv `tdist_gdi2_native:1467-1469`: extra -2λ_i·S_i·β
                    // for the diagonal ρ entry (catches the second λ in
                    // ρ_i's RHS — `2·λ_i·S_i·β` total counted twice via b1[i]
                    // already gives one; the diagonal needs one more).
                    let s_i_beta = &s_beta[i];
                    let lam = lambda[i];
                    for r in 0..p {
                        rhs[r] -= 2.0 * lam * s_i_beta[r];
                    }
                }
                // Level-2 shape×shape cross term: -X' · Dmu_th2[pair]
                if i >= n_terms && k >= n_terms {
                    let ii = i - n_terms;
                    let kk = k - n_terms;
                    let pair = shape_pair_index(ii.min(kk), ii.max(kk), n_shape);
                    let dmu_th2_p: Array1<f64> = lv2.dmu_th2.column(pair).to_owned();
                    let xt_v: Array1<f64> = xs.t_dot_vec(dmu_th2_p.view());
                    for r in 0..p {
                        rhs[r] -= xt_v[r];
                    }
                }
                // b2[i,k] = 0.5 · A_inv · rhs
                let b2_ik: Array1<f64> = a_inv.dot(&rhs);
                let b2_ik: Array1<f64> = &b2_ik * 0.5;
                // η2[i,k] = X · b2[i,k]
                let eta2_ik: Array1<f64> = xs.dot_vec(b2_ik.view());

                // ── d2[i,k]: second deriv of D ────────────────────────
                // Broadcast-expr form — see rhs_w build comment above for
                // why this beats indexed for-loops.
                let mut d2_ik = (&dmu2_arr * &eta1_i * eta1_k).sum() + (&dmu_arr * &eta2_ik).sum();
                if i >= n_terms && k >= n_terms {
                    let ii = i - n_terms;
                    let kk = k - n_terms;
                    let pair = shape_pair_index(ii.min(kk), ii.max(kk), n_shape);
                    d2_ik += lv2.dth2.column(pair).sum();
                }
                if i >= n_terms {
                    let ii = i - n_terms;
                    d2_ik += (&lv1.dmuth.column(ii) * &eta1_k).sum();
                }
                if k >= n_terms {
                    let kk = k - n_terms;
                    d2_ik += (&lv1.dmuth.column(kk) * &eta1_i).sum();
                }

                // ── p2[i,k]: second deriv of P = β'(Σ λ S)β ──────────
                // p2 = 2·b2'·s_beta_total + 2·b1[i]'·(Σ λ_m S_m · b1[k])
                //      + extra λ terms when i or k is ρ.
                let mut p2_ik = 0.0_f64;
                for r in 0..p {
                    p2_ik += 2.0 * b2_ik[r] * s_beta_total[r];
                }
                // 2 · b1[i]' · (Σ λ_m S_m · b1[k])
                let mut s_b1_k = Array1::<f64>::zeros(p);
                for m in 0..n_terms {
                    let s_m_b1_k = s_b1[m].column(k);
                    for r in 0..p {
                        s_b1_k[r] += lambda[m] * s_m_b1_k[r];
                    }
                }
                for r in 0..p {
                    p2_ik += 2.0 * b1[[r, i]] * s_b1_k[r];
                }
                if k < n_terms {
                    let s_k_beta = &s_beta[k];
                    let lam = lambda[k];
                    let mut acc = 0.0_f64;
                    for r in 0..p {
                        acc += b1[[r, i]] * s_k_beta[r];
                    }
                    p2_ik += 2.0 * lam * acc;
                }
                if i < n_terms {
                    let s_i_beta = &s_beta[i];
                    let lam = lambda[i];
                    let mut acc = 0.0_f64;
                    for r in 0..p {
                        acc += b1[[r, k]] * s_i_beta[r];
                    }
                    p2_ik += 2.0 * lam * acc;
                }
                if i == k && i < n_terms {
                    let s_i_beta = &s_beta[i];
                    let lam = lambda[i];
                    let mut acc = 0.0_f64;
                    for r in 0..p {
                        acc += fit.beta[r] * s_i_beta[r];
                    }
                    p2_ik += lam * acc;
                }

                // ── ldet2[i,k]: ½ ∂² log|A| via trace identity.
                //   ldet2 = tr(A_inv · a2[i,k]) - tr((A_inv·a1[i])·(A_inv·a1[k]))
                // Build w2[r] = ∂²(W's diag)/(∂θ_i ∂θ_k) — broadcast-expr form.
                let mut w2: Array1<f64> = &lv2.dmu4 * &eta1_i * eta1_k + dmu3 * &eta2_ik;
                if i >= n_terms {
                    let ii = i - n_terms;
                    w2 = w2 + &lv2.dmu3_th.column(ii) * &eta1_k;
                }
                if k >= n_terms {
                    let kk = k - n_terms;
                    w2 = w2 + &lv2.dmu3_th.column(kk) * &eta1_i;
                }
                if i >= n_terms && k >= n_terms {
                    let ii = i - n_terms;
                    let kk = k - n_terms;
                    let pair = shape_pair_index(ii.min(kk), ii.max(kk), n_shape);
                    w2 = w2 + lv2.dmu2_th2.column(pair);
                }
                // a2[i,k] = X' · diag(0.5·w2) · X  (+ λ_i·S_i if diagonal ρ),
                // so tr(A_inv · a2[i,k]) = 0.5·Σ w2·h (+ λ_i·tr(A_inv·S_i)).
                let mut tr_term1: f64 = 0.5 * (&w2 * &h).sum();
                if i == k && i < n_terms {
                    tr_term1 += lambda[i] * tr_ainv_s[i];
                }
                // tr((A_inv·a1[i])·(A_inv·a1[k])) — symmetric matrix prod.
                let tr_term2: f64 = ndarray::Zip::from(&ai_a1[i])
                    .and(&ai_a1_t[k])
                    .fold(0.0, |acc, a, b| acc + a * b);
                let ldet2_ik = tr_term1 - tr_term2;

                // ── Assemble Hessian entry ────────────────────────────
                let v = (d2_ik + p2_ik) / (2.0 * phi) - ls2_full[[i, k]] + 0.5 * ldet2_ik;
                hess[[i, k]] = v;
                hess[[k, i]] = v;
            }
        }

        let rho = theta.slice(ndarray::s![..n_terms]).to_owned();
        let log_det_s = self.log_det_s.eval(&rho)?;
        hess.slice_mut(ndarray::s![..n_terms, ..n_terms])
            .scaled_add(-0.5, &log_det_s.hess);

        // `Dp/(2φ)` with φ = e^τ: `∂²/∂τ² = Dp/(2φ)`, `∂²/∂τ∂x = −∂_x Dp/(2φ)`.
        if let Some(a) = family.loss.log_scale_shape_axis() {
            let t = n_terms + a;
            let dp_x = |x: usize| -> f64 {
                if x < n_terms {
                    lambda[x] * ctx.bsb_per_term[x]
                } else {
                    lv1.dth.column(x - n_terms).sum()
                }
            };
            hess[[t, t]] += (ctx.deviance + ctx.bsb_total) / (2.0 * phi);
            for x in (0..ntot).filter(|&x| x != t) {
                let v = -dp_x(x) / (2.0 * phi);
                hess[[t, x]] += v;
                hess[[x, t]] += v;
            }
        }

        Ok(hess)
    }
}
