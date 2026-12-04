//! `shash` GAMLSS outer REML / LAML criterion and numerical smoothing-parameter
//! selection (TDD phase 5a) — choosing the per-block log-smoothing-parameters ρ
//! that maximise the (Laplace-approximate) marginal likelihood.
//!
//! Above the joint inner solve ([`crate::gamlss::shash_inner::fit_inner`], which
//! returns the penalised MLE β̂ at *fixed* penalties) sits the outer problem of
//! selecting the smoothing parameters themselves. mgcv does this by maximising
//! the LAML / REML criterion `V(ρ)` over the log-smoothing-parameters; here we
//! port that criterion verbatim and drive it with a compact finite-difference
//! damped-Newton ascent.
//!
//! ## The criterion (mgcv `gam.fit4.r:1408-1414`, gamma = 1)
//!
//! ```text
//!   V(ρ) = ℓ(β̂)
//!          − ½ β̂ᵀ S_ρ β̂            (penalty quadratic at β̂)
//!          + ½ log|S_ρ|₊            (generalised log-det of the penalty)
//!          − ½ log|Hp|              (Hp = −∇²(penalised loglik) at β̂)
//!          + (Mp/2)·log(2π)
//! ```
//! where:
//!   - β̂ = β̂(ρ) is the penalised MLE from `fit_inner` at the penalties `S_ρ`;
//!   - `ℓ(β̂) = Σᵢ ℓ₀(...)` is the UNPENALISED log-likelihood, recovered as
//!     `penalized_loglik(...) + ½ β̂ᵀ S_ρ β̂` (the inner objective adds the
//!     `−½ βᵀSβ` penalty back in);
//!   - `S_ρ` is block-diagonal over the four predictors. For a penalised block
//!     `b` with one penalty, `S_ρ block = exp(ρ_b)·S0_b`; unpenalised blocks
//!     (e.g. intercept-only) contribute a zero penalty and carry NO ρ entry;
//!   - `Hp = −hess` (the penalised Hessian from `penalized_grad_hess`, which is
//!     negative-definite near the maximum so `Hp` is SPD), and
//!     `log|Hp| = CholeskySolver::logdet(&factorize(Hp))`;
//!   - `|S_ρ|₊` is the *generalised* determinant (product of the POSITIVE
//!     eigenvalues). Its ρ-DEPENDENT part is exactly `Σ_b rank(S0_b)·ρ_b`
//!     (scaling `S0_b` by `exp(ρ_b)` scales each of its `rank` nonzero
//!     eigenvalues by `exp(ρ_b)`). **We OMIT the ρ-independent constant
//!     `Σ_b log|S0_b|₊`.** That constant shifts the absolute value of `V` by a
//!     fixed amount but affects neither `argmax_ρ V` nor the fit β̂(ρ̂); our
//!     `laml` therefore differs from mgcv's reported REML by this constant.
//!   - `Mp = total_p − Σ_b rank(S0_b)` is the penalty null-space dimension.
//!
//! The effective degrees of freedom is
//!   `EDF = total_p − tr(Hp⁻¹ S_ρ) = total_p − trace_a_inv(Hp_fact, S_ρ)`.
//!
//! ## The analytic gradient `∂V/∂ρ` (phase 5b)
//!
//! [`reml_grad`] computes the REML gradient analytically (mgcv
//! `gam.fit4.r:1346-1365,1408-1413`), replacing the central-difference gradient
//! the outer optimiser used in phase 5a. Per smoothing parameter `i` (penalised
//! block `b(i)`, `λ_i = exp(ρ_i)`):
//! ```text
//!   ∂V/∂ρ_i = −½·λ_i·β̂_b(i)ᵀ S0_b(i) β̂_b(i)     (penalty quadratic)
//!             + ½·rank_i                            (from ½ Σ rank ρ)
//!             − ½·d log|Hp|/dρ_i
//!
//!   d log|Hp|/dρ_i = tr(Hp⁻¹ dS_i) + tr(Hp⁻¹ M_i)
//! ```
//! where `dS_i` is the dense (tp×tp) matrix carrying `λ_i S0_i` in block `b(i)`
//! (zero elsewhere) and `M_i = d(−∇²ℓ_data)/dρ_i`. Since `−∇²ℓ_data` depends on
//! ρ only through β̂, implicit differentiation of the inner stationarity
//! condition gives `dβ̂/dρ_i = −Hp⁻¹·(dS_i·β̂)`, hence
//! `dη_c[obs]/dρ_i = X_c[obs]·(dβ̂/dρ_i)_block_c`, and
//! ```text
//!   M_i[block a, block b] = −Σ_obs X_a[obs]ᵀ X_b[obs]·(Σ_c l3_eta[a,b,c]·dη_c/dρ_i)
//! ```
//! i.e. the same block assembly as `penalized_grad_hess`'s `−∇²ℓ_data`, but
//! weighting each observation's 4×4 by `Σ_c l3_eta[a,b,c]·dη_c/dρ_i` instead of
//! `l2_eta[a,b]`. The traces are taken with `CholeskySolver::trace_a_inv`
//! against the `Hp` factorisation. [`reml_grad`] is FD-gated against
//! `reml_eval(...).laml` (`reml_grad_matches_finite_difference`) and drives the
//! [`fit_reml`] outer optimiser (the FD Hessian from `fd_grad_hess` is retained
//! only for the Newton step).

use ndarray::{Array1, Array2};

use super::shash::{ShashDensity, L3_INDEX};
use super::shash_inner::{
    fit_inner, penalized_grad_hess, penalized_loglik, ShashBlocks, ShashInnerOpts,
};
use crate::error::{GamrsError, Result};
use crate::inner::{CholeskySolver, LinearSolver};

mod outer;

pub use outer::{fit_reml, ShashRemlFit, ShashRemlOpts};

/// One unscaled penalty `S0` plus its (caller-supplied) rank.
///
/// `rank` is the rank of the *unscaled* penalty `s0`; it is a plain input —
/// we deliberately do NOT recompute it via an eigendecomposition here. For a
/// 2nd-difference penalty on a length-`k` block this is `k − 2`; for a full-
/// rank ridge it is `k`; for a single penalised direction it is `1`.
#[derive(Clone, Debug)]
pub struct ShashPenalty {
    /// Unscaled penalty matrix `S0` (`p_k × p_k` for block `k`).
    pub s0: Array2<f64>,
    /// Rank of `s0` (number of strictly-positive eigenvalues). Caller-supplied.
    pub rank: usize,
}

/// The outer REML problem: the four per-predictor designs, an optional single
/// penalty per block (`None` = unpenalised, e.g. an intercept-only block), and
/// the `logeb` bound `b` for the τ link.
///
/// The smoothing-parameter vector ρ has one entry per `Some` penalty, in block
/// order `0..4`; [`ShashProblem::combined_penalties`] maps a ρ slice back to the
/// four `S_ρ` blocks that [`ShashBlocks`] consumes.
#[derive(Clone, Debug)]
pub struct ShashProblem {
    /// Per-block design matrices `Xᵦ`, each `n×pᵦ`.
    pub x: [Array2<f64>; 4],
    /// The response vector `y` (length `n`).
    pub y: Array1<f64>,
    /// Per-block penalty (`None` for an unpenalised block).
    pub penalties: [Option<ShashPenalty>; 4],
    /// `logeb` bound `b` for the τ link (mgcv default 1e-2).
    pub b: f64,
}

impl ShashProblem {
    /// Per-block coefficient counts `[p₁,p₂,p₃,p₄]`.
    pub fn p(&self) -> [usize; 4] {
        [
            self.x[0].ncols(),
            self.x[1].ncols(),
            self.x[2].ncols(),
            self.x[3].ncols(),
        ]
    }

    /// Total coefficient count `Σ pᵦ`.
    pub fn total_p(&self) -> usize {
        self.p().iter().sum()
    }

    /// Number of smoothing parameters = number of penalised blocks. ρ has this
    /// length and is laid out in block order `0..4` over the `Some` penalties.
    pub fn n_sp(&self) -> usize {
        self.penalties.iter().filter(|p| p.is_some()).count()
    }

    /// Per-smoothing-parameter upper bound on ρ, in ρ order: where `exp(ρ)·S0`
    /// starts swamping `X'X` in the factorisation. Past
    /// `ln((grad_tol / eps) · max diag X'X / max diag S0)` the smooth's null-space
    /// directions come out of a cancellation of order `eps·λ·max S0 / max X'X`,
    /// and the criterion is round-off: a fit pinned at ρ = 30 moved its laml by
    /// 2.8e-3 when y was scaled by (1 + 1e-10). Same bound as the scat outer
    /// (`ShapeAwareEnvelopeScore::axis_bounds`), capped at the old ±30.
    pub fn rho_upper_bounds(&self, rho_abs_max: f64) -> Vec<f64> {
        let cond_limit = crate::outer::NewtonOpts::default().grad_tol / f64::EPSILON;
        (0..4)
            .filter_map(|k| {
                let pen = self.penalties[k].as_ref()?;
                let x = &self.x[k];
                let xtx = (0..x.ncols())
                    .map(|c| x.column(c).mapv(|v| v * v).sum())
                    .fold(f64::MIN_POSITIVE, f64::max);
                let s = pen.s0.diag().iter().cloned().fold(0.0_f64, f64::max);
                Some(if s > 0.0 {
                    (cond_limit * xtx / s).ln().min(rho_abs_max)
                } else {
                    rho_abs_max
                })
            })
            .collect()
    }

    /// Build the four λ-combined penalty blocks `S_ρ[k]` from a ρ slice:
    /// `exp(ρ_i)·s0` for penalised block `k` (consuming ρ in block order), a
    /// `p_k×p_k` zero matrix for an unpenalised block. Returns them owned so the
    /// caller can build the borrowed [`ShashBlocks`] views.
    ///
    /// Panics if `rho.len()` differs from [`Self::n_sp`].
    pub fn combined_penalties(&self, rho: &[f64]) -> [Array2<f64>; 4] {
        assert_eq!(
            rho.len(),
            self.n_sp(),
            "rho length {} must equal the number of penalised blocks {}",
            rho.len(),
            self.n_sp()
        );
        let p = self.p();
        let mut out: [Array2<f64>; 4] = [
            Array2::zeros((p[0], p[0])),
            Array2::zeros((p[1], p[1])),
            Array2::zeros((p[2], p[2])),
            Array2::zeros((p[3], p[3])),
        ];
        let mut ri = 0usize;
        for k in 0..4 {
            if let Some(pen) = &self.penalties[k] {
                let lam = rho[ri].exp();
                out[k] = pen.s0.mapv(|v| v * lam);
                ri += 1;
            }
        }
        out
    }

    /// Build the borrowed [`ShashBlocks`] for given owned penalty blocks `s`.
    fn blocks<'a>(&'a self, s: &'a [Array2<f64>; 4]) -> ShashBlocks<'a> {
        ShashBlocks {
            x: [
                self.x[0].view(),
                self.x[1].view(),
                self.x[2].view(),
                self.x[3].view(),
            ],
            s: [s[0].view(), s[1].view(), s[2].view(), s[3].view()],
            b: self.b,
        }
    }
}

/// The result of one REML evaluation at a fixed ρ.
#[derive(Clone, Debug)]
pub struct ShashRemlEval {
    /// Penalised MLE β̂(ρ) (flat, block `b` at the [`ShashBlocks`] offset).
    pub beta: Array1<f64>,
    /// The LAML / REML criterion `V(ρ)` (up to the omitted ρ-independent
    /// `½ Σ_b log|S0_b|₊` constant — see the module doc).
    pub laml: f64,
    /// Effective degrees of freedom `total_p − tr(Hp⁻¹ S_ρ)`.
    pub edf: f64,
    /// Unpenalised log-likelihood `ℓ(β̂) = Σᵢ ℓ₀(...)`.
    pub loglik: f64,
    /// `log|Hp|` at β̂ (`Hp = −∇²(penalised loglik)`).
    pub log_det_hp: f64,
    /// Whether the inner penalised Newton converged at this ρ.
    pub inner_converged: bool,
}

/// Cholesky-factorise the penalised Hessian `Hp = −∇²(penalised loglik)`,
/// inflating its diagonal by a growing `τ` until it is SPD — mgcv's "ensure
/// negative-definiteness" step for the Laplace approximation. Returns the
/// factor and the `τ` used (0 when `Hp` was already SPD).
///
/// `Hp` is SPD at a clean penalised maximum, but the outer REML search probes
/// ρ values (and warm-starts) where the *observed* Hessian can be indefinite or
/// merely positive-semidefinite — most notably on near-Gaussian data, where the
/// skewness/kurtosis directions are weakly identified and carry ~0 curvature.
/// Erroring there would abort an otherwise-fine fit; a minimal perturbation
/// (tiny `τ`, negligible effect on `log|Hp|`/EDF) lets the criterion stay finite
/// so the outer optimiser can step away from / settle near such points.
fn factorize_hp_spd(hp: Array2<f64>, tp: usize) -> Result<(Array2<f64>, f64)> {
    let diag_max = (0..tp).map(|i| hp[[i, i]].abs()).fold(1.0_f64, f64::max);
    let mut tau = 0.0_f64;
    for _ in 0..40 {
        let mut a = hp.clone();
        if tau > 0.0 {
            for i in 0..tp {
                a[[i, i]] += tau;
            }
        }
        if let Ok(fact) = CholeskySolver::factorize(a) {
            return Ok((fact, tau));
        }
        tau = if tau == 0.0 {
            1e-8 * diag_max
        } else {
            tau * 10.0
        };
    }
    Err(GamrsError::SingularSystem(
        "shash REML: −Hess (Hp) could not be stabilised to SPD even with a large \
         diagonal perturbation"
            .into(),
    ))
}

/// Evaluate the REML / LAML criterion `V(ρ)` at a fixed ρ.
///
/// Steps (mgcv `gam.fit4.r:1408-1414`):
///   1. build the four `S_ρ` blocks from ρ → [`ShashBlocks`];
///   2. `fit_inner` → β̂ (warm-started from `beta0`);
///   3. recompute `(grad, hess) = penalized_grad_hess` at β̂; form `Hp = −hess`;
///   4. factorise `Hp`, perturbing to SPD if needed ([`factorize_hp_spd`]);
///   5. `pen_quad = Σ_b β_bᵀ S_ρ_b β_b`,
///      `loglik = penalized_loglik(β̂) + ½ pen_quad`,
///      `ldetS_dep = Σ_b rank_b·ρ_b`, `Mp = total_p − Σ rank_b`,
///      `laml = loglik − ½ pen_quad + ½ ldetS_dep − ½ log|Hp| + (Mp/2)·ln(2π)`,
///      `edf = total_p − tr(Hp⁻¹ S_ρ)`.
pub fn reml_eval(
    density: &ShashDensity,
    problem: &ShashProblem,
    rho: &[f64],
    beta0: ndarray::ArrayView1<f64>,
    inner_opts: ShashInnerOpts,
) -> Result<ShashRemlEval> {
    let y = problem.y.view();
    let s = problem.combined_penalties(rho);
    let blocks = problem.blocks(&s);
    let tp = blocks.total_p();

    // Inner penalised MLE at this ρ.
    let fit = fit_inner(density, &blocks, beta0, y, inner_opts)?;
    let beta = fit.beta;

    // Penalised loglik and its Hessian at β̂; Hp = −∇²(penalised loglik).
    let pen_loglik = penalized_loglik(density, &blocks, beta.view(), y);
    let (_grad, hess) = penalized_grad_hess(density, &blocks, beta.view(), y);
    let hp = hess.mapv(|v| -v);
    let (hp_fact, _tau) = factorize_hp_spd(hp, tp)?;
    let log_det_hp = CholeskySolver::logdet(&hp_fact);

    // Penalty quadratic ½ β̂ᵀ S_ρ β̂ → recover the unpenalised loglik.
    let mut pen_quad = 0.0;
    let off = [
        blocks.offset(0),
        blocks.offset(1),
        blocks.offset(2),
        blocks.offset(3),
    ];
    let pblk = blocks.p();
    for b in 0..4 {
        let beta_b = beta.slice(ndarray::s![off[b]..off[b] + pblk[b]]);
        let sbeta = s[b].dot(&beta_b);
        pen_quad += beta_b.dot(&sbeta);
    }
    let loglik = pen_loglik + 0.5 * pen_quad;

    // ρ-dependent part of ½ log|S_ρ|₊ and the null-space dimension.
    // (The ρ-independent ½ Σ_b log|S0_b|₊ constant is omitted — see module doc.)
    let mut ldet_s_dep = 0.0;
    let mut rank_sum = 0usize;
    let mut ri = 0usize;
    for k in 0..4 {
        if let Some(pen) = &problem.penalties[k] {
            ldet_s_dep += pen.rank as f64 * rho[ri];
            rank_sum += pen.rank;
            ri += 1;
        }
    }
    let mp = tp - rank_sum;

    let laml = loglik - 0.5 * pen_quad + 0.5 * ldet_s_dep - 0.5 * log_det_hp
        + 0.5 * mp as f64 * (2.0 * std::f64::consts::PI).ln();

    // Build the flat S_ρ matrix once for the EDF trace.
    let mut s_rho = Array2::<f64>::zeros((tp, tp));
    for b in 0..4 {
        for r in 0..pblk[b] {
            for c in 0..pblk[b] {
                s_rho[[off[b] + r, off[b] + c]] = s[b][[r, c]];
            }
        }
    }
    let edf = tp as f64 - CholeskySolver::trace_a_inv(&hp_fact, s_rho.view());

    Ok(ShashRemlEval {
        beta,
        laml,
        edf,
        loglik,
        log_det_hp,
        inner_converged: fit.converged,
    })
}

/// Analytic REML / LAML gradient `∂V/∂ρ` (length [`ShashProblem::n_sp`]) at a
/// converged β̂.
///
/// `beta_hat` MUST be the penalised MLE returned by [`reml_eval`] at this same
/// ρ — then `Hp = −∇²(penalised loglik)` is SPD and the implicit-function
/// derivative `dβ̂/dρ_i = −Hp⁻¹(dS_i β̂)` is well defined. See the module doc
/// (and mgcv `gam.fit4.r:1346-1365,1408-1413`) for the full derivation; in
/// brief, per smoothing parameter `i` (penalised block `b(i)`):
/// ```text
///   ∂V/∂ρ_i = −½ λ_i β̂_b(i)ᵀ S0_b(i) β̂_b(i) + ½ rank_i − ½ d log|Hp|/dρ_i
///   d log|Hp|/dρ_i = tr(Hp⁻¹ dS_i) + tr(Hp⁻¹ M_i)
/// ```
/// with `dS_i = λ_i S0_i` embedded in block `b(i)` and `M_i` the third-
/// derivative-weighted data-Hessian sensitivity (assembled exactly like
/// `penalized_grad_hess`'s `−∇²ℓ_data`, but per-obs weight
/// `Σ_c l3_eta[a,b,c]·dη_c/dρ_i`).
pub fn reml_grad(
    density: &ShashDensity,
    problem: &ShashProblem,
    rho: &[f64],
    beta_hat: ndarray::ArrayView1<f64>,
) -> Result<Array1<f64>> {
    let n_sp = problem.n_sp();
    assert_eq!(
        rho.len(),
        n_sp,
        "rho length {} must equal the number of penalised blocks {}",
        rho.len(),
        n_sp
    );
    let s = problem.combined_penalties(rho);
    let blocks = problem.blocks(&s);
    let y = problem.y.view();
    let tp = blocks.total_p();
    let p = blocks.p();
    let off = [
        blocks.offset(0),
        blocks.offset(1),
        blocks.offset(2),
        blocks.offset(3),
    ];

    // Hp = −∇²(penalised loglik) at β̂; SPD near the inner optimum, perturbed to
    // SPD otherwise (matches `reml_eval` — the gradient must stay defined wherever
    // the criterion is, e.g. near-Gaussian data with weakly-identified ε/φ).
    let (_grad, hess) = penalized_grad_hess(density, &blocks, beta_hat, y);
    let hp = hess.mapv(|v| -v);
    let (hp_fact, _tau) = factorize_hp_spd(hp, tp)?;

    // Linear predictors at β̂ (shared across all smoothing parameters).
    let eta = blocks.eta(beta_hat);

    // Map each smoothing-parameter index i → its penalised block k and the
    // corresponding unscaled penalty S0 and rank.
    let mut grad = Array1::<f64>::zeros(n_sp);
    let mut i = 0usize; // smoothing-parameter index
    for k in 0..4 {
        let Some(pen) = &problem.penalties[k] else {
            continue;
        };
        let lam = rho[i].exp();
        let pk = p[k];
        let offk = off[k];
        let beta_k = beta_hat.slice(ndarray::s![offk..offk + pk]);

        // (1) Penalty-quadratic term: −½ λ_i β̂_kᵀ S0_k β̂_k.
        let s0beta = pen.s0.dot(&beta_k);
        let pen_quad = lam * beta_k.dot(&s0beta);
        let mut gi = -0.5 * pen_quad;

        // (2) Rank term: +½ rank_i.
        gi += 0.5 * pen.rank as f64;

        // (3) −½ d log|Hp|/dρ_i = −½ [tr(Hp⁻¹ dS_i) + tr(Hp⁻¹ M_i)].
        //
        // dS_i: the dense (tp×tp) penalty derivative, λ_i S0_k in block k.
        let mut ds_i = Array2::<f64>::zeros((tp, tp));
        for r in 0..pk {
            for c in 0..pk {
                ds_i[[offk + r, offk + c]] = lam * pen.s0[[r, c]];
            }
        }
        let tr_ds = CholeskySolver::trace_a_inv(&hp_fact, ds_i.view());

        // dβ̂/dρ_i = −Hp⁻¹ (dS_i · β̂). (rhs is the full vector dS_i·β̂; only
        // block k of β̂ contributes since dS_i is block-k only.)
        let mut rhs = Array1::<f64>::zeros(tp);
        for r in 0..pk {
            rhs[offk + r] = lam * s0beta[r];
        }
        let dbeta = CholeskySolver::solve(&hp_fact, rhs.view()).mapv(|v| -v);

        // dη_c[obs]/dρ_i = X_c[obs] · (dβ̂/dρ_i)_block_c   →  n×4.
        let n = blocks.n();
        let mut deta = Array2::<f64>::zeros((n, 4));
        for (c, &pc) in p.iter().enumerate() {
            let dbeta_c = dbeta.slice(ndarray::s![off[c]..off[c] + pc]);
            let de_c = blocks.x[c].dot(&dbeta_c);
            deta.column_mut(c).assign(&de_c);
        }

        // M_i[block a, block b] = −Σ_obs X_a[obs]ᵀ X_b[obs] · W_i[obs][a,b],
        // with W_i[obs][a,b] = Σ_c l3_eta[obs][a,b,c]·dη_c[obs]/dρ_i.
        let mut m_i = Array2::<f64>::zeros((tp, tp));
        for obs in 0..n {
            let eta_obs = [eta[[obs, 0]], eta[[obs, 1]], eta[[obs, 2]], eta[[obs, 3]]];
            let l3_packed = density.l3_eta(y[obs], eta_obs, blocks.b);
            // Unpack l3_eta → dense symmetric 4×4×4.
            let mut l3 = [[[0.0_f64; 4]; 4]; 4];
            for (idx, &(a, bb, cc)) in L3_INDEX.iter().enumerate() {
                let v = l3_packed[idx];
                // 6 permutations (duplicates collapse on assignment).
                l3[a][bb][cc] = v;
                l3[a][cc][bb] = v;
                l3[bb][a][cc] = v;
                l3[bb][cc][a] = v;
                l3[cc][a][bb] = v;
                l3[cc][bb][a] = v;
            }
            let deta_obs = [
                deta[[obs, 0]],
                deta[[obs, 1]],
                deta[[obs, 2]],
                deta[[obs, 3]],
            ];
            // W[a][b] = Σ_c l3[a][b][c]·dη_c, then M block += −X_aᵀ X_b · W[a][b].
            for a in 0..4 {
                let xa_row = blocks.x[a].row(obs);
                for b in 0..4 {
                    let mut w = 0.0;
                    for c in 0..4 {
                        w += l3[a][b][c] * deta_obs[c];
                    }
                    if w == 0.0 {
                        continue;
                    }
                    let w = -w; // the leading minus of −∇²ℓ_data.
                    let xb_row = blocks.x[b].row(obs);
                    for r in 0..p[a] {
                        let xar_w = xa_row[r] * w;
                        let mrow = off[a] + r;
                        for sc in 0..p[b] {
                            m_i[[mrow, off[b] + sc]] += xar_w * xb_row[sc];
                        }
                    }
                }
            }
        }
        let tr_m = CholeskySolver::trace_a_inv(&hp_fact, m_i.view());

        gi -= 0.5 * (tr_ds + tr_m);
        grad[i] = gi;
        i += 1;
    }

    Ok(grad)
}
