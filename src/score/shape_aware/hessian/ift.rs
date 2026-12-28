//! The analytic joint Hessian of `ShapeAwareEnvelopeScore`.

use super::level2::Level2Parts;
use super::*;
use crate::inner::split::SplitDesign;

impl<L, K, V, B, P, S> ShapeAwareEnvelopeScore<L, K, V, B, P, S>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
    B: ShapeInnerBuilder<L, K, V, S>,
    P: Profile<L>,
    S: LinearSolver,
{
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
        ctx: &AtBetaHat,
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

        let (lv1_eta, lv2_eta, dmu_arr, dmu2_arr) = self.level2_eta_coords(fit, family, lv1, lv2);
        let lv1 = &lv1_eta;

        let (b1, eta1) = self.first_order_beta(&xs, fit, a_inv, &lambda, lv1, n_shape);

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
            let mut a1_k = xs.xtwx_blocked(w1.column(k));
            if k < n_terms {
                let lam = lambda[k];
                a1_k = a1_k + lam * &self.s_list[k];
            }
            ai_a1.push(crate::inner::split::dot_sparse_cols(
                a_inv.view(),
                a1_k.view(),
            ));
        }

        let ls2_full = self.ls2_full(family, n_shape);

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
        let parts = Level2Parts {
            xs,
            a_inv,
            beta: &fit.beta,
            lambda,
            lv1: lv1_eta,
            lv2: lv2_eta,
            dmu_arr,
            dmu2_arr,
            b1,
            eta1,
            s_beta_total,
            ai_a1,
            ai_a1_t,
            s_b1,
            s_beta,
            h,
            tr_ainv_s,
            ls2_full,
            phi,
            n_terms,
            n_shape,
        };
        let mut hess = parts.hessian();

        let rho = theta.slice(ndarray::s![..n_terms]).to_owned();
        let log_det_s = self.log_det_s.eval(&rho)?;
        hess.slice_mut(ndarray::s![..n_terms, ..n_terms])
            .scaled_add(-0.5, &log_det_s.hess);

        // `Dp/(2φ)` with φ = e^τ: `∂²/∂τ² = Dp/(2φ)`, `∂²/∂τ∂x = −∂_x Dp/(2φ)`.
        if let Some(a) = family.loss.log_scale_shape_axis() {
            let t = n_terms + a;
            let dp_x = |x: usize| -> f64 {
                if x < n_terms {
                    parts.lambda[x] * ctx.bsb_per_term[x]
                } else {
                    parts.lv1.dth.column(x - n_terms).sum()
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

    /// Level-1/2 arrays to η coordinates (mgcv `gam.fit4` `dDeta`): Faà di
    /// Bruno with μ_η, μ_ηη, … from the link. Identity: unchanged. Also
    /// returns the deviance's first and second η-derivatives per row.
    fn level2_eta_coords(
        &self,
        fit: &GaussianInnerFit<S>,
        family: &crate::family::Family<L, K, V>,
        lv1: &crate::traits::Level1ShapeDerivs,
        lv2: &crate::traits::Level2ShapeDerivs,
    ) -> (
        crate::traits::Level1ShapeDerivs,
        crate::traits::Level2ShapeDerivs,
        Array1<f64>,
        Array1<f64>,
    ) {
        let n = fit.n;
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
        let wt = |i: usize| prior_w_view.as_ref().map_or(1.0, |w| w[i]);
        let d1 = Array1::from_shape_fn(n, |i| wt(i) * family.loss.d_loss_dmu(self.y[i], fit.mu[i]));
        let d2 =
            Array1::from_shape_fn(n, |i| wt(i) * family.loss.d2_loss_dmu(self.y[i], fit.mu[i]));
        // Identity link: η is μ, and every array is already the answer.
        if m.outer_iter()
            .all(|r| r[0] == 1.0 && r[1] == 0.0 && r[2] == 0.0 && r[3] == 0.0)
        {
            return (lv1.clone(), lv2.clone(), d1, d2);
        }
        let col = |k: usize| m.column(k).to_owned();
        let (m1, m2, m3, m4) = (col(0), col(1), col(2), col(3));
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
        (lv1_eta, lv2_eta, dmu_arr, dmu2_arr)
    }

    /// b1[k]:  k=0..M-1 → ρ_k axis,  k=M..M+n_shape-1 → shape (k-M).
    /// Layout: b1 is (p × ntot), column k is ∂β/∂axis_k.
    fn first_order_beta(
        &self,
        xs: &SplitDesign<'_>,
        fit: &GaussianInnerFit<S>,
        a_inv: &Array2<f64>,
        lambda: &[f64],
        lv1: &crate::traits::Level1ShapeDerivs,
        n_shape: usize,
    ) -> (Array2<f64>, Array2<f64>) {
        let n_terms = self.s_list.len();
        let ntot = n_terms + n_shape;
        let (n, p) = (fit.n, fit.p);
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
        (b1, eta1)
    }

    /// ls2: the saturated log-likelihood's Hessian over the shape axes.
    /// Zero on ρ axes: it is λ-independent.
    fn ls2_full(&self, family: &crate::family::Family<L, K, V>, n_shape: usize) -> Array2<f64> {
        let n_terms = self.s_list.len();
        let ntot = n_terms + n_shape;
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
        ls2_full
    }
}
