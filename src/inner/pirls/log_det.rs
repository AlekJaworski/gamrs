//! The Newton and observed-curvature `log|H|` helpers PIRLS fits feed to the score:
//! Newton score weights, lazy `log|H|` / Tk·KK' inputs, and the observed-PD counters.

use super::*;

/// Vectorised Newton score weights `w_newton[i] = wf · α` at converged β.
/// No Fisher fallback — negative α stay negative. Port of mgcv_rust
/// `src/pirls/row_step.rs::compute_newton_score_weights` (line 117-127);
/// consumed by the lazy Newton log|H| / Tk·KK' helpers below.
pub(crate) fn newton_score_weights<L, K, V>(
    family: &Family<L, K, V>,
    y: &Array1<f64>,
    mu: &Array1<f64>,
    prior_w: &Array1<f64>,
) -> Array1<f64>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
{
    let n = y.len();
    let mut w_newton = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mu_i = mu[i];
        let var_i = family.variance.variance(mu_i).max(1e-300);
        let g_prime_mu = family.link.d_link_dmu(mu_i);
        let wf = 1.0 / (var_i * g_prime_mu * g_prime_mu);
        let v_prime = family.variance.d_variance(mu_i);
        let v1n = v_prime / var_i;
        let g_double_prime = family.link.d2_link_dmu(mu_i);
        let g2n = g_double_prime / g_prime_mu;
        let c_resid = y[i] - mu_i;
        let alpha = 1.0 + c_resid * (v1n + g2n);
        w_newton[i] = prior_w[i] * wf * alpha;
    }
    w_newton
}

/// Lazy Newton log|H| at converged β. Standalone port of mgcv_rust
/// `src/reml/mod.rs:460-483`. Builds `A_score = X' diag(W_newton) X + λS`
/// then factors:
/// - **Cholesky first** (`2·Σ log L_ii`) — succeeds when α > 0 everywhere
///   (NegBin: always; IG + log: ~57% of fixtures). O(p³/3).
/// - **eigh fallback** (`Σ log|λᵢ|`) when Cholesky fails (indefinite A).
///   O(~3p³).
///
/// Returns `None` if neither path produces finite output (caller falls back
/// to the Fisher H's log|H|).
/// Counters for how often the observed penalised Hessian is usable.
///
/// The observed-curvature criterion is CONDITIONALLY defined: when
/// `X'diag(½D_μμ)X + λS` loses positive-definiteness the fit keeps the
/// working-weight factor instead, which means the objective changed under the
/// optimiser's feet. These count the two branches so that discontinuity is
/// measured rather than assumed — it has never been observed to fire.
///
/// Incremented at the `a_factor` rebuild, which is where the decision lives
/// now that the score reads `log|H|` straight off that factor.
pub(crate) static OBS_PD_OK: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
pub(crate) static OBS_PD_FALLBACK: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// `(pd_ok, pd_fallback)` since the last reset.
pub fn observed_pd_counts() -> (usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (OBS_PD_OK.load(Relaxed), OBS_PD_FALLBACK.load(Relaxed))
}

pub fn reset_observed_pd_counts() {
    use std::sync::atomic::Ordering::Relaxed;
    OBS_PD_OK.store(0, Relaxed);
    OBS_PD_FALLBACK.store(0, Relaxed);
}

/// The observed curvature the score should differentiate, or `None` to leave
/// the working-weight factor alone — the single seam that decides which matrix
/// `fit.a_factor` is, and therefore what `log|H|`, `tr(H⁻¹S)`, `a_inv`, the
/// gradient's `h_diag` and the Hessian all read. One place, so they cannot
/// disagree.
pub(super) fn family_observed_score_weights<L, K, V>(
    family: &Family<L, K, V>,
    y: &Array1<f64>,
    eta: &Array1<f64>,
    prior_w: &Array1<f64>,
) -> Option<Array1<f64>>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
{
    let w = family
        .loss
        .observed_curvature_weights(y.view(), eta.view(), Some(prior_w.view()))?;
    if w.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(w)
}

/// **The** `log|H|` the score differentiates. One definition of the precedence.
///
/// Newton-A (`use_newton_irls`) → the fit's own factor. There used to be a
/// third, leading branch that rebuilt the observed penalised Hessian here; it
/// went when `pirls.rs` started building `fit.a_factor` from the observed
/// curvature directly, which makes `fit.log_det_a()` that same number without
/// an O(n·p²) product and a Cholesky per score evaluation.
///
/// The precedence lives in ONE place because the scat Python diagnostic's copy
/// of it had drifted to a bare `fit.log_det_a()`, so a profile taken with it
/// measured a different function than the fitter optimised.
pub(crate) fn score_log_det_h<L, K, V, S>(
    family: &Family<L, K, V>,
    y: &Array1<f64>,
    eta: &Array1<f64>,
    mu: &Array1<f64>,
    prior_w: &Array1<f64>,
    x_design: &super::super::DesignMatrix,
    s_list: &[Array2<f64>],
    s_blocks: &[crate::design::PenaltyBlock],
    rho: &Array1<f64>,
    fit: &crate::inner::GaussianInnerFit<S>,
) -> f64
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
    S: crate::inner::LinearSolver,
{
    let _ = eta;
    if family.loss.use_newton_irls() {
        lazy_newton_log_det_h(family, y, mu, prior_w, x_design, s_list, s_blocks, rho)
            .unwrap_or_else(|| fit.log_det_a())
    } else {
        fit.log_det_a()
    }
}

/// Cheap precondition for [`score_log_det_h`]: when this is false the caller
/// must skip it entirely rather than pay for nothing.
///
/// A family with `observed_curvature_weights` needs the observed `log|H|`; a
/// `use_newton_irls` family needs the Newton one. Everything else keeps the
/// fit's own factor and pays nothing.
pub(crate) fn score_log_det_h_applies<L: Loss + Clone>(loss: &L) -> bool {
    // NOT `has_observed_curvature()`. For such a family `pirls.rs` already
    // built `fit.a_factor` FROM the observed curvature, so `fit.log_det_a()` is
    // `log|H_obs|` — measured equal to a fresh `observed_log_det_h` to
    // 0.000e0 at every probe. Asking for it again re-does an O(n·p²) weighted
    // product plus a Cholesky, per score evaluation, to reproduce a number the
    // fit is holding. Only the Newton-A path needs a separate build.
    loss.use_newton_irls()
}

pub(crate) fn lazy_newton_log_det_h<L, K, V>(
    family: &Family<L, K, V>,
    y: &Array1<f64>,
    mu: &Array1<f64>,
    prior_w: &Array1<f64>,
    x_design: &super::super::DesignMatrix,
    s_list: &[Array2<f64>],
    s_blocks: &[crate::design::PenaltyBlock],
    rho: &Array1<f64>,
) -> Option<f64>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
{
    use ndarray_linalg::{Cholesky, Eigh, UPLO};
    let a_score = newton_a(family, y, mu, prior_w, x_design, s_list, s_blocks, rho)?;
    if let Ok(l) = a_score.cholesky(UPLO::Lower) {
        return cholesky_log_det(&l);
    }
    let (eigs, _) = a_score.eigh(UPLO::Lower).ok()?;
    eigen_log_det(&eigs)
}

/// `X' diag(w_newton) X + λS`, symmetrised; `None` on a non-finite weight.
#[allow(clippy::too_many_arguments)]
fn newton_a<L, K, V>(
    family: &Family<L, K, V>,
    y: &Array1<f64>,
    mu: &Array1<f64>,
    prior_w: &Array1<f64>,
    x_design: &super::super::DesignMatrix,
    s_list: &[Array2<f64>],
    s_blocks: &[crate::design::PenaltyBlock],
    rho: &Array1<f64>,
) -> Option<Array2<f64>>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
{
    let p = x_design.ncols();
    let w_newton = newton_score_weights(family, y, mu, prior_w);
    if w_newton.iter().any(|w| !w.is_finite()) {
        return None;
    }
    let mut a = x_design.split().xtwx(w_newton.view());
    crate::design::add_penalties(&mut a, s_list, s_blocks, rho);
    for j in 0..p {
        for l in (j + 1)..p {
            let avg = 0.5 * (a[[j, l]] + a[[l, j]]);
            a[[j, l]] = avg;
            a[[l, j]] = avg;
        }
    }
    Some(a)
}

/// `2·Σ log L_ii`; `None` on a vanishing or non-finite pivot.
fn cholesky_log_det(l: &Array2<f64>) -> Option<f64> {
    let mut log_det = 0.0_f64;
    for &lii in l.diag() {
        if !lii.is_finite() || lii.abs() < 1e-300 {
            return None;
        }
        log_det += lii.ln();
    }
    Some(2.0 * log_det)
}

/// `Σ log|λ_i|` of an indefinite spectrum; `None` on a zero or non-finite eigenvalue.
fn eigen_log_det(eigs: &Array1<f64>) -> Option<f64> {
    let mut log_det = 0.0_f64;
    for e in eigs.iter() {
        let ae = e.abs();
        if ae < 1e-300 || !ae.is_finite() {
            return None;
        }
        log_det += ae.ln();
    }
    Some(log_det)
}

/// Lazy Tk·KK' / IFT inputs at converged β. Standalone port of mgcv_rust
/// `src/reml/mod.rs::reml_gradient_mgcv_exact_ift_newton_at_beta`
/// (`src/reml/mod.rs:2347-2487`) — builds `A_newton = X' diag(w_newton) X +
/// λS`, factors via Cholesky-first (eigh fallback), forms `A_newton⁻¹`,
/// then assembles `{a1, lev_uw, eta1_per_term, tr_a_newton_inv_s_per_term}`.
///
/// Returns `None` on factor failure (caller bails to no-Tk·KK' branch).
pub(crate) fn lazy_tk_kkt_inputs<L, K, V>(
    family: &Family<L, K, V>,
    y: &Array1<f64>,
    mu: &Array1<f64>,
    beta: &Array1<f64>,
    prior_w: &Array1<f64>,
    x_design: &super::super::DesignMatrix,
    s_list: &[Array2<f64>],
    s_blocks: &[crate::design::PenaltyBlock],
    rho: &Array1<f64>,
) -> Option<super::super::TkKKTInputs>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
{
    use ndarray_linalg::{Cholesky, Eigh, UPLO};

    let a_newton = newton_a(family, y, mu, prior_w, x_design, s_list, s_blocks, rho)?;

    // A_newton⁻¹ — Cholesky-first (PSD common case for NegBin α>0); eigh
    // fallback for indefinite spectra (IG + log ~43% negative-α path).
    let (a_inv, log_det): (Array2<f64>, Option<f64>) = if let Ok(l) = a_newton.cholesky(UPLO::Lower)
    {
        (CholeskySolver::invert(&l), cholesky_log_det(&l))
    } else {
        let (eigs, eigvecs) = match a_newton.eigh(UPLO::Lower) {
            Ok(p) => p,
            Err(_) => return None,
        };
        if eigs.iter().any(|l| !l.is_finite() || l.abs() < 1e-300) {
            return None;
        }
        ((&eigvecs / &eigs).dot(&eigvecs.t()), eigen_log_det(&eigs))
    };
    let lev_uw = x_design.split().leverage(a_inv.view());
    Some(tk_kkt_inputs_from(
        family, y, mu, beta, prior_w, x_design, s_list, s_blocks, rho, a_inv, lev_uw, log_det,
    ))
}

/// [`lazy_tk_kkt_inputs`] from an `A⁻¹` that is already formed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tk_kkt_inputs_from<L, K, V>(
    family: &Family<L, K, V>,
    y: &Array1<f64>,
    mu: &Array1<f64>,
    beta: &Array1<f64>,
    prior_w: &Array1<f64>,
    x_design: &super::super::DesignMatrix,
    s_list: &[Array2<f64>],
    s_blocks: &[crate::design::PenaltyBlock],
    rho: &Array1<f64>,
    a_inv: Array2<f64>,
    lev_uw: Array1<f64>,
    log_det: Option<f64>,
) -> super::super::TkKKTInputs
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
{
    let n = x_design.nrows();
    let xs = x_design.split();

    // a1[i]: v0.x `src/reml/mod.rs:2392-2415`. Newton branch uses
    // w_newton[i] (signed).
    let mut a1 = Array1::<f64>::zeros(n);
    let mut a2 = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mu_i = mu[i];
        let var_i = family.variance.variance(mu_i).max(1e-300);
        let g_prime_mu = family.link.d_link_dmu(mu_i);
        if g_prime_mu.abs() < 1e-12 || family.link.is_held(mu_i) {
            continue;
        }
        let v_prime = family.variance.d_variance(mu_i);
        let v1n = v_prime / var_i;
        let v_double_prime = family.variance.d2_variance(mu_i);
        let v2n = v_double_prime / var_i;
        let g_double_prime = family.link.d2_link_dmu(mu_i);
        let g2n = g_double_prime / g_prime_mu;
        let g_triple_prime = family.link.d3_link_dmu(mu_i);
        let g3n = g_triple_prime / g_prime_mu;
        let c_resid = y[i] - mu_i;
        // d(wf·α)/dη for the SAME signed α the score's log|H| uses. Clamping α
        // to 1 where it is ≤ 0 differentiated a different matrix from the one
        // factorised: on an inverse-Gaussian fit 88 of 400 rows have α < 0.
        let wf = 1.0 / (var_i * g_prime_mu * g_prime_mu);
        let alpha = 1.0 + c_resid * (v1n + g2n);
        let xx = v2n - v1n * v1n + g3n - g2n * g2n;
        let dalpha_dmu = -(v1n + g2n) + c_resid * xx;
        a1[i] = prior_w[i] * wf * (alpha * (-v1n - 2.0 * g2n) + dalpha_dmu) * g_prime_mu.recip();

        // d²(wf·α)/dη² = [f'' − f'·g''/g'] / g'², f = wf·α, with wf' = q·wf.
        let v3n = family.variance.d3_variance(mu_i) / var_i;
        let g4n = family.link.d4_link_dmu(mu_i) / g_prime_mu;
        let q = -v1n - 2.0 * g2n;
        let dv1n = v2n - v1n * v1n;
        let dg2n = g3n - g2n * g2n;
        let dq = -dv1n - 2.0 * dg2n;
        let d2v1n = v3n - 3.0 * v1n * v2n + 2.0 * v1n * v1n * v1n;
        let d2g2n = g4n - 3.0 * g2n * g3n + 2.0 * g2n * g2n * g2n;
        let d2alpha = -2.0 * (dv1n + dg2n) + c_resid * (d2v1n + d2g2n);
        let f1 = alpha * q + dalpha_dmu;
        let f2 = (q * q + dq) * alpha + 2.0 * q * dalpha_dmu + d2alpha;
        a2[i] = prior_w[i] * wf * (f2 - f1 * g2n) / (g_prime_mu * g_prime_mu);
    }

    // Per-term b1_k = -λ_k · A_newton⁻¹ · S_k · β; eta1_k = X · b1_k;
    // tr(A_newton⁻¹ · S_k). Multi-smooth port of mgcv_rust
    // `src/reml/mod.rs:2401-2484`.
    let m = s_list.len();
    debug_assert_eq!(
        rho.len(),
        m,
        "lazy_tk_kkt_inputs: rho.len()={} must match s_list.len()={m}",
        rho.len()
    );
    let mut eta1_per_term: Vec<Array1<f64>> = Vec::with_capacity(m);
    let mut tr_a_newton_inv_s_per_term: Vec<f64> = Vec::with_capacity(m);
    for k in 0..m {
        let b = &s_blocks[k];
        let r = b.range.clone();
        // b1_k = -λ_k · A⁻¹ · S_k · β, then eta1_k = X · b1_k.
        let s_k_beta = b.s_dot(s_list[k].view(), beta.view());
        let a_inv_s_k_beta = a_inv.slice(s![.., r.clone()]).dot(&s_k_beta.slice(s![r]));
        let lambda_k = rho[k].exp();
        let b1_k = a_inv_s_k_beta.mapv(|v| -lambda_k * v);
        eta1_per_term.push(xs.dot_vec(b1_k.view()));
        tr_a_newton_inv_s_per_term.push(b.trace(a_inv.view(), s_list[k].view()));
    }
    let sign_w = Array1::<f64>::ones(n);
    super::super::TkKKTInputs {
        a1,
        a2,
        lev_uw,
        eta1_per_term,
        tr_a_newton_inv_s_per_term,
        a_newton_inv: a_inv,
        log_det,
        working_weights_sign: sign_w,
    }
}

/// `∂²log|A|/∂ρ_j∂ρ_k` for `A = X'W(η̂)X + Σλ_jS_j` with Newton weights, β̂
/// and `W` moving with ρ: `δ_jk·λ_j·tr(A⁻¹S_j) − tr(A⁻¹A_j·A⁻¹A_k)
/// + tr(A⁻¹X'diag(W_ηη·η_j·η_k + W_η·η_jk)X)`, where `A_j = X'diag(W_η·η_j)X
/// + λ_jS_j` and `η_jk = X·∂²β̂/∂ρ_j∂ρ_k` from differentiating `A·∂β̂/∂ρ_j =
/// −λ_jS_jβ̂` once more.
pub(crate) fn newton_log_det_rho_hessian(
    x_design: &super::super::DesignMatrix,
    s_list: &[Array2<f64>],
    s_blocks: &[crate::design::PenaltyBlock],
    rho: &Array1<f64>,
    beta: &Array1<f64>,
    tk: &super::super::TkKKTInputs,
) -> Array2<f64> {
    let xs = x_design.split();
    let m = s_list.len();
    let a_inv = &tk.a_newton_inv;
    let lambda: Vec<f64> = rho.iter().map(|r| r.exp()).collect();
    let b1: Vec<Array1<f64>> = (0..m)
        .map(|j| {
            let sb = s_blocks[j].s_dot(s_list[j].view(), beta.view());
            a_inv.dot(&sb) * (-lambda[j])
        })
        .collect();
    let ai_aj: Vec<Array2<f64>> = (0..m)
        .map(|j| {
            let dw = &tk.a1 * &tk.eta1_per_term[j];
            // tr(A⁻¹X'|dW|X): leaving the product out changes an entry by at most
            // this times A_k's size relative to A (`skip_bound` in proofs/).
            // It is 0 to rounding for a λ at either end of its range.
            let reach: f64 = dw.iter().zip(&tk.lev_uw).map(|(d, h)| (d * h).abs()).sum();
            let mut a_j = if reach < 1e-10 {
                Array2::zeros(a_inv.raw_dim())
            } else {
                xs.xtwx_blocked(dw.view())
            };
            let r = s_blocks[j].range.clone();
            a_j.slice_mut(s![r.clone(), r.clone()])
                .scaled_add(lambda[j], &s_list[j].slice(s![r.clone(), r]));
            super::super::split::dot_sparse_cols(a_inv.view(), a_j.view())
        })
        .collect();
    let z = a_inv.dot(&xs.t_dot_vec((&tk.a1 * &tk.lev_uw).view()));
    let row_w = &tk.lev_uw * &tk.a2 - &(&xs.dot_vec(z.view()) * &tk.a1);
    let mut h = Array2::<f64>::zeros((m, m));
    for j in 0..m {
        for k in j..m {
            let tr_jk = ndarray::Zip::from(&ai_aj[j])
                .and(ai_aj[k].t())
                .fold(0.0, |acc, &a, &b| acc + a * b);
            let rows = (&row_w * &tk.eta1_per_term[j] * &tk.eta1_per_term[k]).sum();
            let skbj = s_blocks[k].s_dot(s_list[k].view(), b1[j].view());
            let sjbk = s_blocks[j].s_dot(s_list[j].view(), b1[k].view());
            let mut v = rows - tr_jk - z.dot(&(skbj * lambda[k] + sjbk * lambda[j]));
            if j == k {
                v += lambda[j] * tk.tr_a_newton_inv_s_per_term[j]
                    + (&tk.a1 * &tk.lev_uw * &tk.eta1_per_term[j]).sum();
            }
            h[[j, k]] = v;
            h[[k, j]] = v;
        }
    }
    h
}
