//! The outer-Newton Hessians of `EnvelopeScore`: analytic (envelope and Newton
//! `log|H|` forms) and the central-FD fallback.

use super::*;

impl<L, I, P, S> EnvelopeScore<L, I, P, S>
where
    L: Loss,
    I: InnerSolver<Fit = GaussianInnerFit<S>>,
    P: Profile<L>,
    S: LinearSolver,
{
    /// The nonzero columns of `A⁻¹S_j`: `p × k_j` for `S_j`'s `k_j`-wide block.
    fn ainv_s_block(&self, a_inv: &Array2<f64>, j: usize) -> Array2<f64> {
        let b = &self.s_blocks[j];
        b.times_s(a_inv.slice(s![.., b.range.clone()]), self.s_list[j].view())
    }

    /// Analytic outer-Newton Hessian `H[i,j] = ∂g[j]/∂ρ_i`, assembled from
    /// the converged inner fit's cached quantities — NO extra inner fits.
    ///
    /// Ported from mgcv_rust's analytic REML Hessian
    /// (`nn_exploring/src/reml/mod.rs::reml_hessian_multi_qr` and
    /// `reml/fastreml.rs::compute_d_det_xxs`). The gamrs gradient is the
    /// frozen-σ² envelope form
    ///
    /// ```text
    ///   g[j] = λ_j·β'S_jβ /(2σ²) + ½·λ_j·tr(A⁻¹S_j) − ½·rank_j
    /// ```
    ///
    /// so differentiating wrt ρ_i (β via the IFT `dβ/dρ_i = −λ_i A⁻¹ S_i β`,
    /// W frozen at convergence — the Gaussian / observed-info Hessian mgcv
    /// uses for the profiled fREML score) gives three pieces:
    ///
    /// 1. **Trace (`log|X'WX+S|`) curvature** — mgcv `compute_d_det_xxs`'s
    ///    `dxxs_d2`:
    ///    `½·[δ_ij·λ_j·tr(A⁻¹S_j) − λ_iλ_j·tr(A⁻¹S_i A⁻¹S_j)]`.
    /// 2. **Data-fit at fixed σ²** — `∂(λ_j β'S_jβ)/∂ρ_i / (2σ²)` with
    ///    `∂(λ_j β'S_jβ)/∂ρ_i = δ_ij·λ_j·β'S_jβ − 2λ_iλ_j·β'S_i A⁻¹ S_jβ`.
    ///    This is the surviving `bSb2` content of mgcv `Sl.iftChol`
    ///    specialised to the envelope (the `rss2` cross-terms fold into the
    ///    σ² chain below for the profiled families and vanish for σ²≡1).
    /// 3. **σ² chain** — `−(λ_j β'S_jβ /(2σ⁴))·∂σ²/∂ρ_i` (zero for σ²≡1).
    ///
    /// The `log|λS|+` term is linear in ρ for penalties that overlap no
    /// other; overlapping ones (a tensor's margins) add its curvature.
    ///
    /// A gradient that differentiated the Newton `log|H|` (non-canonical
    /// link) gets the exact [`Self::hess_newton`] instead, unless the loss
    /// keeps this envelope form (`envelope_hessian_with_newton_chain`). Returns `None`
    /// when `∂σ²/∂ρ` has no closed form — the caller then keeps the FD Hessian.
    pub(crate) fn hess_analytic(
        &self,
        inner: &GaussianInnerFit<S>,
        hin: &HessInputs,
    ) -> Option<Array2<f64>> {
        let dsigma2 = hin.dsigma2_drho.as_ref()?;
        if let Some(tk) = hin.tk.as_ref() {
            if !self.loss.envelope_hessian_with_newton_chain() {
                return self.hess_newton(inner, hin, tk, dsigma2);
            }
        }

        let m = self.s_list.len();
        let sigma2 = hin.sigma2;
        let lambda = &hin.lambda_j;
        let bsb = &hin.bsb_per_term;
        let tr_per = &hin.tr_hinv_s_per_term;

        // A⁻¹ once (dense) — reused for every `A⁻¹ S_j β` and the
        // `tr(A⁻¹ S_i A⁻¹ S_j)` products. Re-uses the inversion already
        // materialised by `compute_value_grad_from_fit` (stored in
        // `hin.a_inv`) so the analytic Hessian's linear-algebra cost is one
        // O(p³) inversion total, not two. Borrows when the cached version
        // is usable to avoid an O(p²) clone per outer iter.
        let a_inv_owned: Array2<f64>;
        let a_inv: &Array2<f64> = if hin.a_inv.nrows() == inner.p {
            &hin.a_inv
        } else {
            a_inv_owned = inner.a_inv();
            &a_inv_owned
        };

        // Per-term: A⁻¹ S_j β  (the dβ/dρ_j direction without the −λ_j) and
        // S_j β.
        let mut s_beta: Vec<Array1<f64>> = Vec::with_capacity(m);
        let mut ainv_s_beta: Vec<Array1<f64>> = Vec::with_capacity(m);
        for j in 0..m {
            let sjb = self.s_list[j].dot(&inner.beta);
            let ainv_sjb = a_inv.dot(&sjb);
            s_beta.push(sjb);
            ainv_s_beta.push(ainv_sjb);
        }

        // Per-term A⁻¹ S_j (its nonzero columns) for `tr(A⁻¹S_i A⁻¹S_j)`.
        let ainv_s: Vec<Array2<f64>> = (0..m).map(|j| self.ainv_s_block(a_inv, j)).collect();

        // === W-chain prep (GLM / quantile families only) ===
        // `dW/dρ_i = diag(dw_deta · (X·dβ/dρ_i))`, `dβ/dρ_i = −λ_i A⁻¹S_iβ`.
        // The trace term picks up `−tr(A⁻¹·X'(dW_i)X·A⁻¹·S_j)
        //   = −Σ_k dW_i[k]·(X·A⁻¹S_jA⁻¹·X')_{kk}`.
        // We precompute, per term, the n-vectors:
        //   xdbeta[i][k] = (X·dβ/dρ_i)_k                 (so dW_i = dw_deta⊙xdbeta[i])
        //   lev_mj[j][k] = (X·A⁻¹S_jA⁻¹·X')_{kk}         (leverage-like)
        //
        // Gated on `loss.skip_w_chain_in_hessian()`: Gamma opts out per
        // `nn_exploring/src/smooth.rs:48-53` ("keep paired derivatives on
        // the consistent closed-form path") because its working-response
        // REML treats W as β-frozen, so the analytic Hessian must too.
        let skip_w_chain = self.loss.skip_w_chain_in_hessian();
        let has_w_chain = inner.dw_deta.is_some() && inner.x_design.is_some() && !skip_w_chain;
        // The inner's exact log|A| curvature, where it has one, replaces the
        // trace and first-order W-chain pieces below.
        let log_det_h2 = has_w_chain
            .then(|| {
                let rho = Array1::from_iter(lambda.iter().map(|l| l.ln()));
                self.inner
                    .log_det_beta_chain_hessian(inner, &rho, &self.s_blocks)
            })
            .flatten();
        let w_chain: Option<(Vec<Array1<f64>>, Vec<Array1<f64>>)> = match (
            inner.dw_deta.as_ref(),
            inner.x_design.as_ref(),
            skip_w_chain || log_det_h2.is_some(),
        ) {
            (Some(_dw), Some(x), false) => {
                let xs = x.split();
                // xdbeta[i] = X·(−λ_i A⁻¹S_iβ) = −λ_i · X·ainv_s_beta[i]
                let mut xdbeta: Vec<Array1<f64>> = Vec::with_capacity(m);
                for i in 0..m {
                    let mut v = xs.dot_vec(ainv_s_beta[i].view());
                    v.mapv_inplace(|t| -lambda[i] * t);
                    xdbeta.push(v);
                }
                // lev_mj[j][k] = (X·A⁻¹S_jA⁻¹·X')_{kk}
                let lev_mj = xs.penalty_leverages(a_inv.view(), &self.s_list, &self.s_blocks);
                Some((xdbeta, lev_mj))
            }
            _ => None,
        };

        // The W-chain Hessian contribution below reads `inner.dw_deta`; if
        // we skipped the W-chain prep, hide `dw_deta` so the contribution
        // also evaluates to zero (avoids assembling a half-formed chain).
        let dw_deta_for_hess: Option<&Array1<f64>> = if skip_w_chain {
            None
        } else {
            inner.dw_deta.as_ref()
        };

        let mut h = Array2::<f64>::zeros((m, m));
        for i in 0..m {
            for j in i..m {
                // --- 1) trace curvature (dxxs_d2) ---
                // tr(A⁻¹S_i A⁻¹S_j) = Σ (A⁻¹S_i) ⊙ (A⁻¹S_j)ᵀ
                // over the nonzero columns only: r in block j, c in block i.
                let mut tr_prod = 0.0_f64;
                let ai = &ainv_s[i];
                let aj = &ainv_s[j];
                let (ri, rj) = (&self.s_blocks[i].range, &self.s_blocks[j].range);
                for r in rj.clone() {
                    for c in ri.clone() {
                        tr_prod += ai[[r, c - ri.start]] * aj[[c, r - rj.start]];
                    }
                }
                let mut term_trace = -lambda[i] * lambda[j] * tr_prod;
                if i == j {
                    term_trace += lambda[i] * tr_per[i];
                }
                // W-chain contribution to the trace term. The gradient's
                // trace piece is `g_tr[j] = ½·λ_j·tr(A⁻¹S_j)`, so its raw
                // ρ_i-derivative through W is
                //   ∂g_tr[j]/∂ρ_i = ½·λ_j·(−Σ_k dW_i[k]·lev_mj[j][k]),
                // with dW_i[k] = dw[k]·xdbeta[i][k]. The exact Hessian is
                // symmetric; the envelope form is not term-by-term, so we
                // symmetrise H[i,j] = ½(∂g_tr[j]/∂ρ_i + ∂g_tr[i]/∂ρ_j) to
                // match the FD reference (which symmetrises too).
                let mut term_w = 0.0_f64;
                if let (Some((xdbeta, lev_mj)), Some(dw)) = (w_chain.as_ref(), dw_deta_for_hess) {
                    let mut s_ij = 0.0; // Σ_k dW_i[k]·lev_mj[j][k]
                    let mut s_ji = 0.0; // Σ_k dW_j[k]·lev_mj[i][k]
                    let n = dw.len();
                    for k in 0..n {
                        s_ij += dw[k] * xdbeta[i][k] * lev_mj[j][k];
                        s_ji += dw[k] * xdbeta[j][k] * lev_mj[i][k];
                    }
                    let dgtr_j_drho_i = -0.5 * lambda[j] * s_ij;
                    let dgtr_i_drho_j = -0.5 * lambda[i] * s_ji;
                    term_w = 0.5 * (dgtr_j_drho_i + dgtr_i_drho_j);
                }
                let term1 = match &log_det_h2 {
                    Some(l) => 0.5 * l[[i, j]],
                    None => 0.5 * term_trace + term_w,
                };

                // --- 2) data-fit at fixed σ² ---
                // ∂(λ_j β'S_jβ)/∂ρ_i = δ_ij·λ_j·β'S_jβ
                //                      − 2 λ_iλ_j · β'S_i A⁻¹ S_jβ
                let bsi_ainv_sj: f64 = s_beta[i].dot(&ainv_s_beta[j]);
                let mut d_bj = -2.0 * lambda[i] * lambda[j] * bsi_ainv_sj;
                if i == j {
                    d_bj += lambda[j] * bsb[j];
                }
                let term2 = d_bj / (2.0 * sigma2);

                // --- 3) σ² chain ---
                // −(λ_j β'S_jβ /(2σ⁴)) · ∂σ²/∂ρ_i
                let term3 = -(lambda[j] * bsb[j]) / (2.0 * sigma2 * sigma2) * dsigma2[i];

                let val = term1 + term2 + term3 - 0.5 * hin.log_det_s_hess[[i, j]];
                h[[i, j]] = val;
                if i != j {
                    h[[j, i]] = val;
                }
            }
        }

        Some(h)
    }

    /// Exact `∂g/∂ρ` when the gradient differentiates the Newton
    /// `log|X'W_newton X + λS|`: the data-fit and σ² pieces of
    /// [`Self::hess_analytic`] with `A_newton`, plus the full second
    /// derivative of `log|H|` from the inner solver.
    fn hess_newton(
        &self,
        inner: &GaussianInnerFit<S>,
        hin: &HessInputs,
        tk: &crate::inner::TkKKTInputs,
        dsigma2: &[f64],
    ) -> Option<Array2<f64>> {
        let m = self.s_list.len();
        let rho = Array1::from_iter(hin.lambda_j.iter().map(|l| l.ln()));
        let log_det_h2 = self
            .inner
            .newton_log_det_hessian(inner, &rho, &self.s_blocks, tk)?;
        let (sigma2, lambda, bsb) = (hin.sigma2, &hin.lambda_j, &hin.bsb_per_term);
        let s_beta: Vec<Array1<f64>> = (0..m)
            .map(|j| self.s_blocks[j].s_dot(self.s_list[j].view(), inner.beta.view()))
            .collect();
        let ainv_s_beta: Vec<Array1<f64>> =
            s_beta.iter().map(|sb| tk.a_newton_inv.dot(sb)).collect();
        let mut h = Array2::<f64>::zeros((m, m));
        for i in 0..m {
            for j in i..m {
                let mut d_bj = -2.0 * lambda[i] * lambda[j] * s_beta[i].dot(&ainv_s_beta[j]);
                if i == j {
                    d_bj += lambda[j] * bsb[j];
                }
                let val = d_bj / (2.0 * sigma2)
                    - lambda[j] * bsb[j] / (2.0 * sigma2 * sigma2) * dsigma2[i]
                    + 0.5 * log_det_h2[[i, j]]
                    - 0.5 * hin.log_det_s_hess[[i, j]];
                h[[i, j]] = val;
                h[[j, i]] = val;
            }
        }
        Some(h)
    }

    pub(super) fn hess_via_fd(&self, theta: &Array1<f64>) -> Result<Array2<f64>> {
        let d = theta.len();
        let mut h = Array2::<f64>::zeros((d, d));
        let eps = 1.0e-5;
        for i in 0..d {
            let mut t_plus = theta.clone();
            let mut t_minus = theta.clone();
            t_plus[i] += eps;
            t_minus[i] -= eps;
            let (_, g_plus) = self.compute_value_grad(&t_plus)?;
            let (_, g_minus) = self.compute_value_grad(&t_minus)?;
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
