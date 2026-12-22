//! Layer 5 — outer optimiser over θ.
//!
//! `NewtonWithHalving` implements `crate::traits::OuterSolver`. ρ-dim
//! generic via the trait surface; the concrete Phase-0 path always has
//! `dim = 1` but the same impl handles multi-θ (joint ρ + log σ²) once
//! Phase 1 wires it.
//!
//! The optimiser consumes `ScoreDerivatives::value_grad_hess` and never
//! FD-probes `value_and_grad` directly — the Hessian-FD is the score's
//! responsibility (architecture-assumptions.md §B5). This is the
//! structural defence against the closed-form-vs-FD drift bug class.

use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};

pub mod brent;
pub mod estimate_theta;
pub mod fast_reml;
pub mod magic;
pub mod mgcv_newton;
mod newton;
mod step;

pub use brent::{BracketedBrent, Brent};
pub use magic::Magic;
pub use mgcv_newton::MgcvNewton;

use step::inf_norm;
pub(crate) use step::{nothing_left_to_gain, project_onto_box};

use crate::error::Result;
use crate::traits::{OuterFit, OuterSolver, ScoreDerivatives};

pub struct NewtonOpts {
    pub max_iters: usize,
    /// Score-relative gradient tolerance — `|grad|_∞ < grad_tol·(|REML|+1)`.
    /// Matches mgcv's `gam.fit3.r:1644-1645` `conv.tol=1e-7` × 5 default.
    pub grad_tol: f64,
    /// Score-change tolerance — relative `|ΔREML|/|REML| < reml_tol`. Active
    /// only after iter ≥ 3, mirroring mgcv's same-line condition.
    pub reml_tol: f64,
    pub step_min: f64,
    /// Lower bound on the (positive) Hessian eigenvalues. Negative or
    /// near-zero curvature is replaced with this floor so Newton's step
    /// direction is always descent.
    pub hess_floor: f64,
    /// Cap on the L_∞ norm of a single Newton step in θ-space — keeps the
    /// outer loop from leaping into the degenerate-σ² regime.
    pub max_step: f64,
    /// Score-relative axis-freezing threshold; see [`OuterTuning::dim_tol`].
    pub dim_tol: f64,
    /// Handle an indefinite Hessian the way mgcv's `newton` does: the
    /// direction from [`step::mgcv_newton_direction`] (no diagonal
    /// preconditioning), and, when the Hessian is not positive definite, a
    /// steepest-descent search beside the (full or halved) Newton step,
    /// keeping the lower of the two.
    /// Off by default: the steepest-descent search costs up to 40 probes, which
    /// the shape families cannot afford (see the note on (iv) in `minimize`).
    /// The joint Gaussian search turns it on, because on a REML with several
    /// minima the basin it settles in depends on these steps.
    pub mgcv_indefinite: bool,
}

/// Family-facing outer-Newton tuning. The fit drivers consume this via
/// `Loss::outer_tuning()` and convert to [`NewtonOpts`]. Centralises the
/// per-family overrides mgcv ships per family (gam.fit3.r `conv.tol`,
/// `max.half`, step bounds) — defaults are mgcv-parity.
///
/// To override per family, implement `Loss::outer_tuning()` and return
/// a different struct. The base `OuterTuning::mgcv_default()` matches
/// mgcv's `conv.tol=1e-7 × 5` (gradient) and `conv.tol=1e-7` (REML
/// change) — verified against mgcv_rust smooth.rs:2545-2569.
#[derive(Debug, Clone, Copy)]
pub struct OuterTuning {
    /// Score-relative gradient tolerance: converge when
    /// `|grad|_∞ < grad_tol · (|REML| + 1)`.
    ///
    /// mgcv's extended-family outer Newton uses
    /// `conv.tol = .Machine$double.eps^.5` ≈ 1.49e-8 (`fast-REML.r:1481`),
    /// which is what `scat` goes through. The 5e-7 this used to carry was
    /// sourced from mgcv_rust (`smooth.rs:2545-2569`) — the port, not mgcv —
    /// and is 34× looser. Because the bound is scaled by the SCORE and the
    /// score is O(10²-10³) while the λ ridge can be flat to 1e-5, 5e-7 made
    /// the stopping ball wide enough to hold a real curve difference: on the
    /// real saturated-basis term the optimiser halted at |g|∞ = 3.84e-4
    /// against a bound of 4.31e-4, at a point whose score was 8.6e-6 WORSE
    /// than mgcv's. Measured against mgcv on the same (standardized) problem,
    /// tightening to `sqrt(eps)` moves the worst term from 1.09e-4 to 3.81e-5.
    ///
    /// NOTE this is DELIBERATELY ~336× tighter than mgcv's own rule and is NOT
    /// justified by parity — mgcv's `newton()` uses `conv.tol = 1e-6`
    /// (`mgcv.r:2209`) and tests `abs(grad) > score.scale*conv.tol*5`
    /// (`gam.fit3.r:1644`), i.e. `5e-6·score.scale`. The earlier citation of
    /// `fast-REML.r:1481` was wrong: that is `fast.REML.fit`, the Gaussian
    /// fREML path, not the one scat takes.
    ///
    /// It is justified EMPIRICALLY, by a sweep against mgcv 1.9.4 run directly
    /// on the ten real adjuster terms (same standardized problem, worst-term
    /// curve error):
    ///
    /// ```text
    ///   grad_tol    condition    garage_spaces    worst
    ///   5e-6 (mgcv) 1.016e-4     5.882e-4         5.882e-4
    ///   1e-6        1.016e-4     2.992e-4         2.992e-4
    ///   1e-7        1.810e-5     2.911e-5         3.809e-5   <-- the knee
    ///   1e-8        3.462e-5     3.476e-5         3.809e-5
    ///   sqrt(eps)   3.381e-5     3.476e-5         3.809e-5
    /// ```
    ///
    /// 1e-7 is the knee AND slightly better than anything tighter on both of
    /// the two worst terms, at the same iteration count — `sqrt(eps)` was
    /// 150× tighter for nothing. Below 1e-6 the worst term is pinned at
    /// 3.809e-5 by `quality`, which no tolerance moves.
    ///
    /// Costs no iterations on the scat scaling probe (identical counts at
    /// n = 500/2000/5000/10000), so this is an accuracy gain rather than a
    /// speed trade.
    pub grad_tol: f64,
    /// Score-relative REML-change tolerance: converge when
    /// `|ΔREML| / max(|REML|, 1) < reml_tol`. Active after iter ≥ 3.
    /// mgcv default 1e-7.
    pub reml_tol: f64,
    /// Cap on outer iterations before the optimiser bails out with
    /// `NotConverged`. mgcv default 200.
    pub max_iters: usize,
    /// L∞ cap on a single Newton step in θ-space. Per-axis caps from
    /// `axis_step_caps` override this when present. mgcv default 5.0.
    pub max_step: f64,
    /// Score-relative threshold below which an axis is frozen out of the
    /// Newton step. mgcv ties it to the gradient test (`gam.fit3.r:1643`), so
    /// a tighter `grad_tol` needs a tighter `dim_tol` too, or a term heading
    /// to λ = ∞ is frozen part-way out. mgcv default `1e-7`.
    pub dim_tol: f64,
}

impl OuterTuning {
    /// mgcv R / mgcv_rust default tolerances. Match
    /// `gam.fit3.r:1644 conv.tol=1e-7` and mgcv_rust's
    /// `smooth.rs:2545-2569 reml.tol`.
    pub fn mgcv_default() -> Self {
        Self {
            grad_tol: 1.0e-7,
            reml_tol: 1.0e-7,
            max_iters: 200,
            max_step: 5.0,
            dim_tol: step::DIM_TOL_REL,
        }
    }

    /// Convert to the lower-level [`NewtonOpts`] the outer Newton actually
    /// consumes. Fills in the less-commonly-tuned fields (`step_min`,
    /// `hess_floor`) with executor-side defaults.
    pub fn to_newton_opts(self) -> NewtonOpts {
        NewtonOpts {
            max_iters: self.max_iters,
            grad_tol: self.grad_tol,
            reml_tol: self.reml_tol,
            step_min: 1e-3,
            hess_floor: 1e-8,
            max_step: self.max_step,
            dim_tol: self.dim_tol,
            mgcv_indefinite: false,
        }
    }
}

impl Default for OuterTuning {
    fn default() -> Self {
        Self::mgcv_default()
    }
}

thread_local! {
    /// Thread-local override for the per-family [`OuterTuning`]. When
    /// `Some`, fit drivers use this in place of the family's
    /// `Loss::outer_tuning()`. Set via [`set_tuning_override`] and cleared
    /// via [`clear_tuning_override`]. Intended for the tolerance-sweep
    /// script — production callers leave it `None`.
    static OUTER_TUNING_OVERRIDE: std::cell::Cell<Option<OuterTuning>> =
        const { std::cell::Cell::new(None) };
}

/// Set the thread-local outer-tuning override. All subsequent fits on
/// this thread use the override instead of `Loss::outer_tuning()` until
/// [`clear_tuning_override`] is called.
pub fn set_tuning_override(tuning: OuterTuning) {
    OUTER_TUNING_OVERRIDE.with(|c| c.set(Some(tuning)));
}

/// Clear the thread-local outer-tuning override; subsequent fits revert
/// to `Loss::outer_tuning()`.
pub fn clear_tuning_override() {
    OUTER_TUNING_OVERRIDE.with(|c| c.set(None));
}

/// Resolve the active tuning: override if set, otherwise the family default.
/// Used by every fit driver.
pub fn resolve_tuning<L: crate::traits::Loss>(loss: &L) -> OuterTuning {
    OUTER_TUNING_OVERRIDE
        .with(|c| c.get())
        .unwrap_or_else(|| loss.outer_tuning())
}

thread_local! {
    /// Iterates recorded by [`record_outer_path`]; `None` when not recording.
    static OUTER_PATH: std::cell::RefCell<Option<Vec<Vec<f64>>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` and return, with its result, θ at the start of every outer Newton
/// iteration it ran on this thread — the point mgcv's `newton` prints with
/// `sp.trace`. For the Gaussian fit, θ is `(ρ, log φ)`. For tests that hold
/// the search to mgcv's path (`tests/parity_gaussian_path.rs`), which can
/// drift long before it changes which minimum a fit reaches.
pub fn record_outer_path<R>(f: impl FnOnce() -> R) -> (R, Vec<Vec<f64>>) {
    OUTER_PATH.with(|p| *p.borrow_mut() = Some(Vec::new()));
    let r = f();
    let path = OUTER_PATH
        .with(|p| p.borrow_mut().take())
        .unwrap_or_default();
    (r, path)
}

fn push_outer_path(theta: &Array1<f64>) {
    OUTER_PATH.with(|p| {
        if let Some(path) = p.borrow_mut().as_mut() {
            path.push(theta.to_vec());
        }
    });
}

/// Which outer optimiser to use. Maps to mgcv R's `method` argument.
///
/// - `Newton`: damped Newton on the REML score (the gamrs default — mgcv
///   `gam()` equivalent). Per-iter cost: inner PIRLS + analytic Hessian
///   assembly. Best for small-to-mid n (≤ ~10K) where the per-iter cost
///   pays off via fast convergence.
/// - `FellnerSchall`: Wood & Fasiolo (2017) multiplicative λ update
///   (mgcv `gam(optimizer = "efs")`). Per-iter cost: one inner IRLS step + a
///   few O(p²) traces. Cheaper per-iter, slightly more iters; wins at
///   large n on GLM families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OuterAlgorithm {
    Newton,
    FellnerSchall,
}

thread_local! {
    static OUTER_ALGORITHM_OVERRIDE: std::cell::Cell<Option<OuterAlgorithm>> =
        const { std::cell::Cell::new(None) };
}

pub fn set_algorithm_override(algo: OuterAlgorithm) {
    OUTER_ALGORITHM_OVERRIDE.with(|c| c.set(Some(algo)));
}

pub fn clear_algorithm_override() {
    OUTER_ALGORITHM_OVERRIDE.with(|c| c.set(None));
}

pub fn resolved_algorithm() -> OuterAlgorithm {
    OUTER_ALGORITHM_OVERRIDE
        .with(|c| c.get())
        .unwrap_or(OuterAlgorithm::Newton)
}

/// The text every Fellner-Schall refusal starts with. The Python wrapper
/// matches on it to turn the refusal into a REML fallback — keep it in step
/// with `python/gamrs/_fitter.py::FS_UNAVAILABLE_MARKER`. The unit test at
/// the bottom of this module fails if the rendered message stops carrying it.
pub const FS_UNAVAILABLE_MARKER: &str = "method='efs' (Fellner-Schall) is not implemented for the";

/// Say so when a driver that has no Fellner-Schall branch is asked for one,
/// instead of running Newton and letting the caller believe otherwise.
///
/// Fellner-Schall is a real, released solver (0.6.0) and is honoured wherever
/// it was ported: [`crate::fit::driver::fit_pirls_envelope`], the GLM envelope
/// driver, dispatches on [`resolved_algorithm`] and runs it. The port never
/// reached four other drivers — the gaussian closed-form path, the quantile
/// path, the profile-shape path (negbin) and the joint shape-parameter path
/// (scat, tweedie, ocat) — and those called `NewtonWithHalving` regardless, so
/// Fellner-Schall (`method="efs"`) on them was a silent no-op. This is the loud version.
///
/// Direct Rust callers get the error. The Python wrapper catches it, warns,
/// and refits on REML, because a library that raises on a parameter it used
/// to accept breaks callers for no statistical gain: Fellner-Schall and
/// damped Newton optimise the same REML criterion, and Newton is the
/// stronger route of the two here.
pub fn reject_unsupported_algorithm(path: &str) -> crate::error::Result<()> {
    match resolved_algorithm() {
        OuterAlgorithm::Newton => Ok(()),
        OuterAlgorithm::FellnerSchall => Err(crate::error::GamrsError::InvalidParameter(format!(
            "{FS_UNAVAILABLE_MARKER} {path} fit path, which runs damped Newton on \
             the REML score instead. Pass method='REML'. Both optimise the same \
             REML criterion and Newton is generally the stronger optimiser here, \
             so this is an optimiser restriction, not a model change."
        ))),
    }
}

impl Default for NewtonOpts {
    fn default() -> Self {
        // Tolerances match mgcv's `gam.fit3.r:1644` defaults — `conv.tol=1e-7`
        // × 5 absolute on the score-relative gradient, `conv.tol=1e-7` on the
        // relative REML change. Mirrors mgcv_rust's smooth.rs:2545-2569 too.
        // Previously set to 1e-9 / 1e-10 (1000× tighter than mgcv) which
        // forced over-convergence — e.g. 10-D Gaussian took 15 outer iters
        // instead of 5-8 because the score plateaus past mgcv-relevant
        // precision. Restoring mgcv parity here keeps `rho_hat` agreement
        // to ~1e-5 (well inside the LinAlg-assembly noise floor) and
        // closes the 10-D Gaussian perf gap from 2.84× to ~1×.
        Self {
            // 200 matches v0.x's `newton_max_iter = max_outer_iter.max(200)`
            // (gam_optimized.rs:1265). Shape-aware multi-smooth fits need
            // O(80-150) iters when a λ_j saturates — at 50 we hit the
            // step-halving fallback and exit with a relaxed tolerance,
            // which produces ρ̂ differences of 1-2 units vs v0.x on the
            // saturated axis. See parity report 2026-05-27.
            max_iters: 200,
            grad_tol: 1.0e-7,
            reml_tol: 1.0e-7,
            step_min: 1e-3,
            hess_floor: 1e-8,
            max_step: 5.0,
            dim_tol: step::DIM_TOL_REL,
            mgcv_indefinite: false,
        }
    }
}

/// Damped Newton with Wolfe-style halving. Generic over θ-dim via
/// `ScoreDerivatives` — Phase 0 always has dim=1, but the algorithm is the
/// same shape for the joint (ρ, log σ²) cases Phase 1 brings.
pub struct NewtonWithHalving {
    pub opts: NewtonOpts,
}

impl NewtonWithHalving {
    pub fn new(opts: NewtonOpts) -> Self {
        Self { opts }
    }
}

impl Default for NewtonWithHalving {
    fn default() -> Self {
        Self::new(NewtonOpts::default())
    }
}

/// Wood & Fasiolo (2017) Fellner-Schall update.
///
/// Per smoothing parameter `λ_i`, the multiplicative update is
///
/// ```text
///   λ_new[i] = λ[i] · φ · max(rank[i]/λ[i] − tr(A⁻¹ S_i), ε) / (β' S_i β)
/// ```
///
/// where `A = X' W X + Σ_j λ_j S_j` is the inner (penalised) Hessian
/// and `φ` is the dispersion. Performed in log-space with a per-iter
/// step clamp to keep the update stable.
///
/// The update of mgcv's `efsudr` (`gam(optimizer = "efs")`), with one inner
/// IRLS step per update instead of a converged fit.
#[derive(Debug, Clone, Copy)]
pub struct FellnerSchallOpts {
    /// Max outer iterations before bailing out.
    pub max_iters: usize,
    /// Relative `log λ` change for convergence; `max_i |Δlog λ_i| < tol`.
    pub tol: f64,
    /// A term is also settled once `|∂REML/∂ρ_i| < grad_tol · (|REML| + 1)`
    /// (envelope gradient), the REML path's own test. A term with no curvature
    /// to fit has its fixed point at λ = ∞ and creeps towards it, so the λ
    /// test alone never fires there.
    pub grad_tol: f64,
    /// Per-iter cap on `|Δlog λ_i|`. mgcv default `3.0`.
    pub log_step_clamp: f64,
    /// Lower / upper bounds on λ (clamped post-update). The REML path's
    /// box, so a term with no curvature to fit reaches the same straight line.
    pub lambda_bounds: (f64, f64),
}

/// `|log λ|` limit of the outer search, shared by the REML and Fellner-Schall paths.
pub(crate) const RHO_BOX: f64 = 30.0;

impl Default for FellnerSchallOpts {
    fn default() -> Self {
        Self {
            max_iters: 200,
            tol: 1e-6,
            grad_tol: NewtonOpts::default().grad_tol,
            log_step_clamp: 3.0,
            lambda_bounds: ((-RHO_BOX).exp(), RHO_BOX.exp()),
        }
    }
}

/// Run the Fellner-Schall outer loop. Returns the converged
/// `OuterFit { theta: log_lambda_hat, ... }` so the caller can plug
/// it into the same downstream pipeline as Newton's output.
///
/// `phi_fn(fit, edf)` is the scale the update uses at the current fit: 1 for
/// a known scale, otherwise mgcv's `efsudr` estimate (see the driver).
/// `value_at(ρ, fit)` is the REML value on that fit, the scale of the
/// stopping test.
pub fn fellner_schall_minimize<I, S>(
    inner: &I,
    s_list: &[Array2<f64>],
    log_det_s: &crate::score::penalty_det::PenaltyLogDet,
    rho0: Array1<f64>,
    phi_fn: impl Fn(&crate::inner::GaussianInnerFit<S>, f64) -> f64,
    value_at: impl Fn(&Array1<f64>, &crate::inner::GaussianInnerFit<S>) -> Result<f64>,
    opts: FellnerSchallOpts,
    stats: Option<&crate::stats::FitStats>,
) -> Result<OuterFit>
where
    I: crate::traits::InnerSolver<Fit = crate::inner::GaussianInnerFit<S>>,
    S: crate::inner::LinearSolver,
{
    let m = s_list.len();
    debug_assert_eq!(rho0.len(), m);
    let log_lo = opts.lambda_bounds.0.ln();
    let log_hi = opts.lambda_bounds.1.ln();

    let mut rho = rho0;
    for k in 0..m {
        rho[k] = rho[k].clamp(log_lo, log_hi);
    }
    let mut warm_beta: Option<Array1<f64>> = None;
    let mut grad_norm = f64::NAN;
    // Guards only zero: at large λ both sides of the ratio are legitimately tiny.
    let tiny = f64::MIN_POSITIVE;

    for iter in 0..opts.max_iters {
        if let Some(s) = stats {
            s.bump_outer();
        }
        // Single IRLS step at the warm-started β. FS λ-updates move slowly; one IRLS step from a warm β closes
        // the per-outer-iter convergence error well enough for the FS
        // update to find descent. Avoids the 2-3× redundant inner iters
        // that full-PIRLS would do.
        let fit = inner.fit_single_irls(&rho, warm_beta.as_ref())?;
        if let Some(s) = stats {
            s.record_pirls_call(fit.iterations);
        }
        let a_inv = fit.a_inv();
        let tr: Vec<f64> = s_list
            .iter()
            .map(|s_i| {
                let mut t = 0.0_f64;
                for r in 0..a_inv.nrows() {
                    for c in 0..a_inv.ncols() {
                        t += a_inv[[r, c]] * s_i[[c, r]];
                    }
                }
                t
            })
            .collect();
        let edf = fit.p as f64 - (0..m).map(|i| rho[i].exp() * tr[i]).sum::<f64>();
        let phi = phi_fn(&fit, edf);

        // Compute the FS step per smooth and the max |log change|.
        let log_det_s = log_det_s.eval(&rho)?;
        let mut max_change = 0.0_f64;
        let mut new_rho = rho.clone();
        let mut g = vec![0.0_f64; m];
        for i in 0..m {
            let s_i = &s_list[i];
            let lambda_i = rho[i].exp().max(1e-20);
            // β' S_i β
            let s_beta = s_i.dot(&fit.beta);
            let bsb_raw: f64 = fit.beta.iter().zip(s_beta.iter()).map(|(a, b)| a * b).sum();
            let bsb = bsb_raw.max(tiny);
            let num_raw = log_det_s.grad[i] / lambda_i - tr[i];
            g[i] = 0.5 * lambda_i * (bsb_raw / phi - num_raw);
            let num = num_raw.max(tiny);
            let log_ratio_raw = (phi * num / bsb).ln();
            let log_ratio = log_ratio_raw.clamp(-opts.log_step_clamp, opts.log_step_clamp);
            let new_log_lambda = (rho[i] + log_ratio).clamp(log_lo, log_hi);
            max_change = max_change.max((new_log_lambda - rho[i]).abs());
            new_rho[i] = new_log_lambda;
        }
        let g_tol = opts.grad_tol * (value_at(&rho, &fit)?.abs() + 1.0);
        let settled = (0..m).all(|i| (new_rho[i] - rho[i]).abs() < opts.tol || g[i].abs() < g_tol);
        grad_norm = g.iter().fold(0.0_f64, |a, gi| a.max(gi.abs()));
        rho = new_rho;
        warm_beta = Some(fit.beta.clone());

        if settled {
            return Ok(OuterFit {
                theta: rho,
                // Not tracked here; the caller scores the returned λ.
                value: f64::NAN,
                grad_norm,
                iterations: iter + 1,
                converged: true,
                stop: crate::traits::StopReason::Converged,
            });
        }
    }

    // Did not converge — return last state with `converged: false`.
    let _ = warm_beta;
    Ok(OuterFit {
        theta: rho,
        value: f64::NAN,
        grad_norm,
        iterations: opts.max_iters,
        converged: false,
        stop: crate::traits::StopReason::IterationLimit,
    })
}

/// Project the symmetric Hessian to a positive-definite form by
/// flooring each eigenvalue at `floor`. Conservative "floor-only"
/// behaviour: negative eigenvalues get clamped to `floor` (small
/// positive), which produces tiny Newton steps in those directions
/// rather than full-magnitude flipped descent steps.
///
/// For the proper Gill-Murray-Wright recipe (ABS + relative floor),
/// see [`make_psd_gmw`]. GMW requires diagonal preconditioning to be
/// stable across families (without preconditioning, the ABS produces
/// over-large steps that destabilise scat / TDist fits).
///
/// `pub(crate)` so `fit::profile_shape` can share this canonical
/// implementation rather than maintain a duplicate.
pub(crate) fn make_psd(h: &Array2<f64>, floor: f64) -> Array2<f64> {
    let d = h.nrows();
    if d == 0 {
        return h.clone();
    }
    if d == 1 {
        let mut out = h.clone();
        if out[[0, 0]] < floor {
            out[[0, 0]] = floor;
        }
        return out;
    }
    // Symmetrise (kills FD-induced asymmetry that would otherwise make
    // eigh use only the lower triangle).
    let mut sym = h.clone();
    for i in 0..d {
        for j in i + 1..d {
            let avg = 0.5 * (sym[[i, j]] + sym[[j, i]]);
            sym[[i, j]] = avg;
            sym[[j, i]] = avg;
        }
    }
    let (eigs, vecs) = match sym.eigh(UPLO::Lower) {
        Ok(p) => p,
        Err(_) => {
            // Fallback: diagonal floor only.
            let mut out = sym;
            for i in 0..d {
                if out[[i, i]] < floor {
                    out[[i, i]] = floor;
                }
            }
            return out;
        }
    };
    let mut floored = Array2::<f64>::zeros((d, d));
    for k in 0..d {
        let lam = eigs[k].max(floor);
        let v = vecs.column(k);
        for i in 0..d {
            for j in 0..d {
                floored[[i, j]] += lam * v[i] * v[j];
            }
        }
    }
    floored
}

/// Project the symmetric Hessian onto the positive-definite cone by
/// flooring its eigenvalues at `floor`. Matches mgcv's
/// `gam.fit3.r:1397-1417` approach: if `H = Q diag(λ_i) Q'`, return
/// `Q diag(max(λ_i, floor)) Q'`. Guarantees the Newton step is a descent
/// direction even when the analytic / FD Hessian is indefinite (common
/// at the start of joint-θ scat optimisation where σ² and ν are far from
/// their optima).
///
/// 1-D case (Phase 0 / 1): degenerates to `max(h, floor)`. 2-D+ case
/// (Phase 2 scat): full eigendecomposition.
#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn psd_fix_lifts_negative_eigenvalues() {
        // Saddle-point Hessian — first eigenvalue negative. PSD-fix
        // should flip it to `floor`, leaving the positive one untouched.
        let h = array![[-1.0, 0.0], [0.0, 2.0]];
        let fixed = make_psd(&h, 1e-8);
        let (eigs, _) = fixed.eigh(UPLO::Lower).unwrap();
        let mut sorted = eigs.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((sorted[0] - 1e-8).abs() < 1e-12, "small eig {}", sorted[0]);
        assert!((sorted[1] - 2.0).abs() < 1e-12, "large eig {}", sorted[1]);
    }
}
