//! `EnvelopeScore` — 1-D outer Newton REML/LAML closed-form score,
//! no shape parameters.
//!
//! Important identity used throughout: since `A := H = X'WX + λS`,
//!
//! ```text
//!   tr(H⁻¹ X'WX) = tr(H⁻¹ (A - λS)) = p - λ·tr(H⁻¹ S)
//! ```
//!
//! So we never need to form `X'WX` separately — one `tr(H⁻¹ S)` solve
//! gives both quantities. This is what lets PIRLS-iterative families
//! (where W changes each iteration) share the Gaussian score body
//! without re-allocating.
//!
//! `S: LinearSolver` (default `CholeskySolver`) flows through the inner
//! fit — the score body calls `inner_fit.log_det_a()` and
//! `inner_fit.trace_a_inv(...)` rather than touching the factor directly.

use std::marker::PhantomData;

use ndarray::{s, Array1, Array2};

use crate::design::PenaltyBlock;
use crate::error::Result;
use crate::family::Gaussian;
use crate::inner::{CholeskySolver, GaussianClosedFormInner, GaussianInnerFit, LinearSolver};
use crate::traits::{CoordsKind, InnerSolver, Loss, ScoreDerivatives};

use super::penalty_det::{LogDetTerms, PenaltyLogDet};
use super::profile::{MgcvTwoSigmaProfile, Profile};

mod hessian;
mod scale_parts;

/// Closed-form REML / LAML envelope score, generic over the loss `L`,
/// the inner solver `I`, the dispersion profile `P`, and the linear
/// backend `S`. `K` and `V` are erased — the score only needs `Loss`
/// (for `saturated_log_lik`) and the converged inner fit's
/// β / working_weights / deviance. `P` names the σ² convention (see
/// `Profile` trait above).
///
/// This is the trait architecture's keystone: a SINGLE score impl serves
/// every family that fits in the `RemlScoreParts` mould. Plan §3.4 calls
/// this the `ClosedFormEnvelope<F, B>` impl; we name it `EnvelopeScore`.
pub struct EnvelopeScore<
    L: Loss,
    I: InnerSolver<Fit = GaussianInnerFit<S>>,
    P: Profile<L>,
    S: LinearSolver = CholeskySolver,
> {
    pub inner: I,
    pub loss: L,
    pub profile: P,
    /// Per-term penalty list `Vec<S_j>` in current basis coords. Single-
    /// smooth fits use `s_list.len() == 1`; multi-smooth `Additive` fits
    /// use one block per smoothing parameter.
    pub s_list: Vec<Array2<f64>>,
    /// Per-term ranks. The score's `log|λS|+` term is
    /// `Σ_j (rank_j · ρ_j + log_pseudo_det_j)`.
    pub rank_s_list: Vec<usize>,
    pub mp: usize,
    /// Per-term `log|S_j|+` at `λ_j = 1`.
    pub log_pseudo_det_s_list: Vec<f64>,
    pub coords: CoordsKind,
    /// Raw response `y` — needed for `Σ ls(y_i)` in the score formula.
    /// (`inner.y` is also available but we keep our own copy so the score
    /// doesn't have to peek inside the InnerSolver.)
    pub y: Array1<f64>,
    pub _solver: PhantomData<S>,
    /// Cell-based diagnostic counters. Bumped by outer.rs line-search and
    /// by `value_grad_hess`'s inner-fit call. Read after fit via
    /// `score.stats().unwrap().snapshot()`.
    pub stats: crate::stats::FitStats,
    /// Last-accepted (β, b1, λ) for IFT warm-start in subsequent
    /// `value()` / `value_grad_hess()` calls. Mirrors
    /// `ShapeAwareEnvelopeScore::accepted_state`. Populated after every
    /// successful `value_grad_hess`; consumed by `ift_propagated_beta`.
    /// Only meaningful for families that opt in via `Loss::allows_no_refresh`.
    pub accepted_state: std::cell::RefCell<Option<EnvelopeAcceptedState>>,
    /// β of the last `value_grad_hess` inner fit, for every family. The outer
    /// search ends on such an evaluation, so the final fit starts from it.
    pub last_beta: std::cell::RefCell<Option<Array1<f64>>>,
    pub log_det_s: PenaltyLogDet,
    /// Where each `S_j` is nonzero, so traces and `A⁻¹S_j` skip the zeros.
    pub s_blocks: Vec<PenaltyBlock>,
}

/// IFT-propagation state cached by `EnvelopeScore` for the NoRefresh
/// line-search shortcut. Same shape as
/// `super::shape_aware::score::AcceptedState` minus the shape axis.
#[derive(Clone)]
pub struct EnvelopeAcceptedState {
    /// Converged β at the last accepted point.
    pub beta: Array1<f64>,
    /// First-order IFT derivative `b1[:, k] = ∂β/∂ρ_k = -λ_k · A⁻¹ · S_k · β`
    /// at the last accepted point. Shape (p, n_terms).
    pub b1: Array2<f64>,
    /// λ vector at the last accepted point. Length n_terms.
    pub lambda: Vec<f64>,
}

/// Phase-0 / Phase-1 convenience type alias for the Gaussian one-Cholesky
/// inner with the mgcv two-σ² convention. PIRLS-iterative families wire
/// `EnvelopeScore<L, PirlsInner<L, K, V>, P>` directly.
pub type GaussianClosedFormScore = EnvelopeScore<
    Gaussian,
    GaussianClosedFormInner<CholeskySolver>,
    MgcvTwoSigmaProfile,
    CholeskySolver,
>;

impl<L, I, P, S> EnvelopeScore<L, I, P, S>
where
    L: Loss,
    I: InnerSolver<Fit = GaussianInnerFit<S>>,
    P: Profile<L>,
    S: LinearSolver,
{
    /// Generic constructor — accepts any `(Loss, InnerSolver, Profile)`
    /// triple. Used by PIRLS-based fit entry points (`fit_binomial_cr`,
    /// `fit_poisson_cr`, …) for a consistent build pattern across families.
    pub fn with_inner(
        inner: I,
        loss: L,
        profile: P,
        y: Array1<f64>,
        s_list: Vec<Array2<f64>>,
        rank_s_list: Vec<usize>,
        mp: usize,
        log_pseudo_det_s_list: Vec<f64>,
    ) -> Self {
        debug_assert_eq!(s_list.len(), rank_s_list.len());
        debug_assert_eq!(s_list.len(), log_pseudo_det_s_list.len());
        let log_det_s = PenaltyLogDet::new(&s_list, &rank_s_list, &log_pseudo_det_s_list);
        let s_blocks = crate::design::penalty_blocks(&s_list);
        Self {
            inner,
            loss,
            profile,
            s_list,
            rank_s_list,
            mp,
            log_pseudo_det_s_list,
            coords: CoordsKind::Identity,
            y,
            _solver: PhantomData,
            stats: crate::stats::FitStats::new(),
            accepted_state: std::cell::RefCell::new(None),
            last_beta: std::cell::RefCell::new(None),
            log_det_s,
            s_blocks,
        }
    }
}

impl GaussianClosedFormScore {
    /// Phase-0 convenience constructor — wires the closed-form Gaussian
    /// inner with the mgcv two-σ² profile. Equivalent to
    /// `with_inner(GaussianClosedFormInner::new(...), Gaussian, MgcvTwoSigmaProfile, ...)`.
    pub fn new(
        x_design: crate::inner::DesignMatrix,
        y: Array1<f64>,
        s_list: Vec<Array2<f64>>,
        weights: Option<Array1<f64>>,
        rank_s_list: Vec<usize>,
        mp: usize,
        log_pseudo_det_s_list: Vec<f64>,
    ) -> Self {
        let inner = GaussianClosedFormInner::<CholeskySolver>::new(
            x_design,
            y.clone(),
            weights,
            s_list.clone(),
        );
        Self::with_inner(
            inner,
            Gaussian,
            MgcvTwoSigmaProfile,
            y,
            s_list,
            rank_s_list,
            mp,
            log_pseudo_det_s_list,
        )
    }
}

impl<L, I, P, S> ScoreDerivatives for EnvelopeScore<L, I, P, S>
where
    L: Loss,
    I: InnerSolver<Fit = GaussianInnerFit<S>>,
    P: Profile<L>,
    S: LinearSolver,
{
    fn dim(&self) -> usize {
        self.s_list.len()
    }

    fn coords(&self) -> CoordsKind {
        self.coords.clone()
    }

    fn value(&self, theta: &Array1<f64>) -> Result<f64> {
        // Cheap value path: skip the analytic Hessian work, and use IFT
        // warm-start if accepted state cached + family eligible (Wood
        // 2011 Phase 5 / mgcv_rust `fit_pirls_cached:1077-1094`). For
        // Gamma/Poisson/Bernoulli/Binomial this typically shaves 2-5
        // PIRLS iters per trial λ.
        let beta_warm = self.ift_propagated_beta(theta);
        let inner: GaussianInnerFit<S> = match &beta_warm {
            Some(b) => {
                self.stats.bump_no_refresh_attempt();
                let fit = self.inner.fit_warm(theta, Some(b))?;
                self.stats.bump_no_refresh_hit();
                fit
            }
            None => self.inner.fit(theta)?,
        };
        self.stats.record_pirls_call(inner.iterations);
        self.compute_value_from_fit(theta, &inner)
    }

    fn value_and_grad(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let (v, g, _) = self.value_grad_hess(theta)?;
        Ok((v, g))
    }

    /// ρ axis bounds for the outer Newton. λ = exp(ρ); ±30 corresponds to
    /// λ ∈ [≈1e-13, ≈1e13] — the saturating-λ regime mgcv calls
    /// "effectively penalised to zero" / "effectively unpenalised". Without
    /// this clamp the outer Newton can walk a saturating-λ ridge to
    /// numerically-infinite λ (ρ ≈ 700 with the FD Hessian on the ti
    /// 3-margin smoke fixture), then "converge" on the relative-to-score
    /// criterion `|g| < 1e-3·(|v|+1)` purely because `|v|` grew during the
    /// drift. The analytic Hessian takes accurate enough steps that this
    /// accidental criterion no longer fires — so we clamp ρ to a physically
    /// meaningful box, matching mgcv's `optim.scale.bound`.
    fn axis_bounds(&self) -> Option<Vec<(f64, f64)>> {
        let b = crate::outer::RHO_BOX;
        Some(vec![(-b, b); self.s_list.len()])
    }

    fn value_grad_hess(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        // Run the (expensive) inner fit ONCE and reuse it for value/grad and
        // the analytic Hessian — the whole point of the analytic path is to
        // avoid the `1 + 2d` inner fits the FD Hessian needs. IFT warm-start
        // when accepted state is cached + family eligible.
        let beta_warm = self.ift_propagated_beta(theta);
        let inner: GaussianInnerFit<S> = match &beta_warm {
            Some(b) => self.inner.fit_warm(theta, Some(b))?,
            None => self.inner.fit(theta)?,
        };
        self.stats.record_pirls_call(inner.iterations);
        *self.last_beta.borrow_mut() = Some(inner.beta.clone());
        let (v, g, hin) = self.compute_value_grad_from_fit(theta, &inner)?;
        let hess = match self.hess_analytic(&inner, &hin) {
            Some(h) => h,
            None => self.hess_via_fd(theta)?,
        };

        // Stash NoRefresh accepted state for the next line-search trial.
        // b1[:,k] = -λ_k · A⁻¹ · S_k · β reuses `hin.a_inv` (already
        // materialised) — m × O(p²) GEMVs, negligible vs the inner fit.
        // Mirrors `ShapeAwareEnvelopeScore::compute_value_grad_hess_rho_only_with_fit`
        // and mgcv_rust `gam_optimized.rs:1574-1593` (warm_state write).
        if self.loss.allows_no_refresh() && hin.a_inv.nrows() == inner.p {
            let n_terms = self.s_list.len();
            let p_dim = inner.p;
            let mut b1 = Array2::<f64>::zeros((p_dim, n_terms));
            for k in 0..n_terms {
                let s_k_beta: Array1<f64> = self.s_list[k].dot(&inner.beta);
                let ainv_sk_beta: Array1<f64> = hin.a_inv.dot(&s_k_beta);
                let lam_k = hin.lambda_j[k];
                for r in 0..p_dim {
                    b1[[r, k]] = -lam_k * ainv_sk_beta[r];
                }
            }
            *self.accepted_state.borrow_mut() = Some(EnvelopeAcceptedState {
                beta: inner.beta.clone(),
                b1,
                lambda: hin.lambda_j.clone(),
            });
        }

        Ok((v, g, hess))
    }

    fn stats(&self) -> Option<&crate::stats::FitStats> {
        Some(&self.stats)
    }
}

/// Score returned for a probe the profile finds unphysical.
pub(crate) const UNPHYSICAL_SCORE: f64 = 1e12;

struct ValueParts {
    reml: f64,
    sigma2: f64,
    log_det_s: LogDetTerms,
}

/// Cached quantities from the converged inner fit needed to assemble the
/// analytic outer-Newton Hessian — gathered once by
/// [`EnvelopeScore::compute_value_grad_from_fit`] so [`EnvelopeScore::hess_analytic`]
/// never re-derives them (and never re-runs the inner fit).
pub(crate) struct HessInputs {
    /// λ_j = exp(ρ_j) per term.
    lambda_j: Vec<f64>,
    /// β'S_jβ per term.
    bsb_per_term: Vec<f64>,
    /// tr(A⁻¹ S_j) per term (Fisher A).
    tr_hinv_s_per_term: Vec<f64>,
    /// Score-side σ̂² at this θ.
    sigma2: f64,
    /// `∂σ²/∂ρ_i` per term, or `None` when no closed form exists (→ FD).
    dsigma2_drho: Option<Vec<f64>>,
    /// Newton-weight inputs when the gradient differentiated the Newton
    /// `log|H|` (non-canonical link).
    tk: Option<crate::inner::TkKKTInputs>,
    /// Dense `A⁻¹` (p × p), materialised once in
    /// [`EnvelopeScore::compute_value_grad_from_fit`] and forwarded to
    /// [`EnvelopeScore::hess_analytic`] so neither layer re-inverts. Empty
    /// `(0,0)` when the score path didn't need it (Tk·KK' fallback to FD).
    a_inv: Array2<f64>,
    /// `∂²log|λS|₊/∂ρ∂ρ'`; zero unless penalties overlap.
    log_det_s_hess: Array2<f64>,
}

impl<L, I, P, S> EnvelopeScore<L, I, P, S>
where
    L: Loss,
    I: InnerSolver<Fit = GaussianInnerFit<S>>,
    P: Profile<L>,
    S: LinearSolver,
{
    /// Coupled `(value, grad)` — the actual closed-form work. Runs the inner
    /// fit, then delegates the formula to [`Self::compute_value_grad_from_fit`].
    pub(crate) fn compute_value_grad(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let inner: GaussianInnerFit<S> = self.inner.fit(theta)?;
        let (v, g, _) = self.compute_value_grad_from_fit(theta, &inner)?;
        Ok((v, g))
    }

    /// The closed-form value + gradient on an ALREADY-converged inner fit,
    /// plus the cached [`HessInputs`] the analytic Hessian needs. Splitting
    /// the inner-fit call out lets `value_grad_hess` reuse one fit for both
    /// the gradient and the Hessian.
    pub(crate) fn compute_value_grad_from_fit(
        &self,
        theta: &Array1<f64>,
        inner: &GaussianInnerFit<S>,
    ) -> Result<(f64, Array1<f64>, HessInputs)> {
        debug_assert_eq!(
            theta.len(),
            self.s_list.len(),
            "EnvelopeScore: theta length {} must equal s_list length {}",
            theta.len(),
            self.s_list.len()
        );
        let n_terms = self.s_list.len();
        // λ_j = exp(ρ_j) per term.
        let lambda_j: Vec<f64> = theta.iter().map(|&r| r.exp()).collect();

        // Per-term β' S_j β and tr(H⁻¹ S_j). The combined `λ S β` becomes
        // `Σ_j λ_j (S_j β)`; the score uses these per-term to compute the
        // multi-d gradient `∂REML/∂ρ_j = λ_j β'S_j β/(2σ²) + λ_j tr(H⁻¹ S_j)/2
        // - rank_j/2`. v0.x's `reml_gradient_multi_*` follows the same shape.
        //
        // Perf: materialise `A⁻¹` ONCE here and reuse for every per-term
        // trace, instead of letting each `inner.trace_a_inv(s_j)` re-invert
        // (the trait's default path: `let a_inv = Self::invert(fact); ...`).
        // With m=10 smooths this saved 9 redundant O(p³) inversions per
        // outer probe — the 10-D Gaussian fit gap. mgcv_rust does the same
        // (`reml_gradient_mgcv_exact_closed_form_inner` caches `system.a_inv`).
        let a_inv = inner.a_inv();
        let mut bsb_per_term: Vec<f64> = Vec::with_capacity(n_terms);
        let mut tr_hinv_s_per_term: Vec<f64> = Vec::with_capacity(n_terms);
        let mut bsb_total = 0.0_f64; // Σ_j λ_j β'S_jβ — used in dp / σ²-eq
        let mut tr_hinv_s_lambda_total = 0.0_f64; // Σ_j λ_j tr(H⁻¹S_j)
        for j in 0..n_terms {
            let s_j = &self.s_list[j];
            let s_beta = s_j.dot(&inner.beta);
            let bsb_j: f64 = inner
                .beta
                .iter()
                .zip(s_beta.iter())
                .map(|(a, b)| a * b)
                .sum();
            // tr(A⁻¹·S_j) = Σ_{i,k} A⁻¹[i,k] · S_j[k,i]  — v0.x's iteration
            // order from `src/reml/mod.rs:914-918`, identical FP to
            // `LinearSolver::trace_a_inv` but without the per-call invert.
            let tr_hinv_s_j = self.s_blocks[j].trace(a_inv.view(), s_j.view());
            bsb_per_term.push(bsb_j);
            tr_hinv_s_per_term.push(tr_hinv_s_j);
            bsb_total += lambda_j[j] * bsb_j;
            tr_hinv_s_lambda_total += lambda_j[j] * tr_hinv_s_j;
        }
        // Tk·KK' Newton path (non-canonical-link): per-term Newton-A traces
        // when present, otherwise Fisher per-term. Used per-k below.

        // Identity: tr(H⁻¹ X'WX) = p - Σ_j λ_j·tr(H⁻¹ S_j). Fisher
        // version for the σ²-grad denominator (mgcv convention).
        let tr_hinv_xtwx = (inner.p as f64) - tr_hinv_s_lambda_total;

        let lazy_tk_kkt = self.inner.lazy_tk_kkt_inputs(inner, theta, &self.s_blocks);
        let Some(ValueParts {
            reml,
            sigma2: score_sigma2,
            log_det_s,
        }) = self.value_parts(theta, inner, bsb_total, tr_hinv_xtwx, lazy_tk_kkt.as_ref())?
        else {
            // Unphysical probe — sentinel score, zero grad, and a benign
            // HessInputs that makes `hess_analytic` bail to FD.
            let hin = HessInputs {
                lambda_j: lambda_j.clone(),
                bsb_per_term: vec![0.0; n_terms],
                tr_hinv_s_per_term: vec![0.0; n_terms],
                sigma2: 1.0,
                dsigma2_drho: None,
                tk: None,
                a_inv: Array2::<f64>::zeros((0, 0)),
                log_det_s_hess: Array2::<f64>::zeros((0, 0)),
            };
            return Ok((UNPHYSICAL_SCORE, Array1::zeros(n_terms), hin));
        };

        // Per-term gradient: ∂REML/∂ρ_j = λ_j β'S_jβ/(2σ²) + λ_j tr(H⁻¹S_j)/2
        //   - ∂log|λS|₊/∂ρ_j / 2  (rank_j/2 for a penalty overlapping no other).
        let mut g = Array1::<f64>::zeros(n_terms);
        for j in 0..n_terms {
            g[j] = lambda_j[j] * bsb_per_term[j] / (2.0 * score_sigma2)
                + 0.5 * lambda_j[j] * tr_hinv_s_per_term[j]
                - 0.5 * log_det_s.grad[j];
        }

        // Tk·KK' contribution for non-canonical-link families. The W matrix
        // used in `log|H|` depends on β (through μ), so `d(log|H|)/dρ_k`
        // carries the explicit Tk·KK' term `Σᵢ a1[i] · η₁_k[i] · lev_uw[i]`
        // — port of mgcv_rust `reml_gradient_mgcv_exact_ift_newton_at_beta`
        // (`src/reml/mod.rs:2480-2483`). For multi-smooth, η₁_k is per-term
        // (PIRLS supplies `eta1_per_term[k]`). The trace contribution also
        // switches to the per-term Newton-A trace so the gradient stays
        // internally consistent (uses one A everywhere).
        let has_tk_kkt = lazy_tk_kkt.is_some();
        // Fisher-weight families: `W` still depends on β through μ (Poisson:
        // W = μ), so `log|A|` has a β-chain even with a canonical link. The
        // analytic Hessian below stays the envelope one; only the gradient,
        // which decides where the optimiser stops, needs the exact term.
        if !has_tk_kkt {
            if let Some(chain) = self
                .inner
                .fisher_log_det_beta_chain(inner, theta, &self.s_blocks)
            {
                for k in 0..n_terms {
                    g[k] += 0.5 * chain[k];
                }
            }
        }
        if let Some(ref tk) = lazy_tk_kkt {
            debug_assert_eq!(
                tk.eta1_per_term.len(),
                n_terms,
                "EnvelopeScore: eta1_per_term length {} must equal n_terms {}",
                tk.eta1_per_term.len(),
                n_terms
            );
            debug_assert_eq!(
                tk.tr_a_newton_inv_s_per_term.len(),
                n_terms,
                "EnvelopeScore: tr_a_newton_inv_s_per_term length {} must equal n_terms {}",
                tk.tr_a_newton_inv_s_per_term.len(),
                n_terms
            );
            let n = inner.n;
            for k in 0..n_terms {
                let mut tk_kkt = 0.0_f64;
                let eta1_k = &tk.eta1_per_term[k];
                for i in 0..n {
                    tk_kkt += tk.a1[i] * eta1_k[i] * tk.lev_uw[i];
                }
                // Rewrite this term's gradient to use the Newton-A trace +
                // Tk·KK' β-chain contribution (vs the Fisher-only branch
                // computed above) — mirrors mgcv_rust:2482-2483.
                g[k] = lambda_j[k] * bsb_per_term[k] / (2.0 * score_sigma2)
                    + 0.5 * lambda_j[k] * tk.tr_a_newton_inv_s_per_term[k]
                    - 0.5 * log_det_s.grad[k]
                    + 0.5 * tk_kkt;
            }
        }

        // Analytic-Hessian chain term `∂σ²/∂ρ` (closed-form profiles only).
        let dsigma2_drho = self.profile.dispersion_drho(
            &self.loss,
            inner,
            score_sigma2,
            &bsb_per_term,
            &lambda_j,
            self.mp,
            self.inner.prior_weights().map(|w| w.view()),
        );

        let hess_inputs = HessInputs {
            lambda_j,
            bsb_per_term,
            tr_hinv_s_per_term,
            sigma2: score_sigma2,
            dsigma2_drho,
            tk: lazy_tk_kkt,
            a_inv,
            log_det_s_hess: log_det_s.hess,
        };

        Ok((reml, g, hess_inputs))
    }

    /// What a value-only probe needs: `β'S_jβ` per term and `log|A|`, but no
    /// `A⁻¹` and no traces. `tr(A⁻¹X'WX)` enters the value only through the
    /// profile's `n − tr > 0` guard, and it never exceeds `p`, so when
    /// `n > p` its bound `p` decides that guard the same way.
    pub(crate) fn compute_value_from_fit(
        &self,
        theta: &Array1<f64>,
        inner: &GaussianInnerFit<S>,
    ) -> Result<f64> {
        if inner.n <= inner.p {
            return Ok(self.compute_value_grad_from_fit(theta, inner)?.0);
        }
        let mut bsb_total = 0.0_f64;
        for (j, s_j) in self.s_list.iter().enumerate() {
            let s_beta = s_j.dot(&inner.beta);
            let bsb_j: f64 = inner
                .beta
                .iter()
                .zip(s_beta.iter())
                .map(|(a, b)| a * b)
                .sum();
            bsb_total += theta[j].exp() * bsb_j;
        }
        let parts = self.value_parts(theta, inner, bsb_total, inner.p as f64, None)?;
        Ok(parts.map_or(UNPHYSICAL_SCORE, |v| v.reml))
    }

    /// The REML value from `Σ_j λ_j β'S_jβ` and `tr(A⁻¹X'WX)`; `None` when
    /// the profile finds the probe unphysical.
    fn value_parts(
        &self,
        theta: &Array1<f64>,
        inner: &GaussianInnerFit<S>,
        bsb_total: f64,
        tr_hinv_xtwx: f64,
        newton_tk: Option<&crate::inner::TkKKTInputs>,
    ) -> Result<Option<ValueParts>> {
        // `log|H|` — defaults to the backend's `log|A|` off the Fisher
        // factor; lazily compute the Newton-W `Σ log|λ_i|` via the
        // `InnerSolver::lazy_newton_log_det_h` trait method when the loss
        // opts into the Newton path (non-canonical InverseGaussian + log)
        // so we match v0.x `src/reml/mod.rs:436-459`. `tr(H⁻¹S)` continues
        // to use Fisher H per v0.x's `system.tr_a` convention (the
        // score's `(n − tr_a)` denominator expects Fisher).
        //
        // **Lazy computation pattern** (mgcv_rust port): the Newton-A
        // pieces used to be materialised inside `PirlsInner::fit` (eigh
        // per inner fit — O(p³) regression on NegBin bench). Moved out
        // per `src/pirls/mod.rs::fit_pirls_cached` shape — the score
        // body computes them on demand here, once per probe.
        let log_det_h_fisher = inner.log_det_a();
        // A gradient evaluation hands in the A_newton it factored; reuse its log-det.
        let log_det_h = match newton_tk {
            Some(tk) => tk.log_det,
            None => self
                .inner
                .lazy_newton_log_det_h(inner, theta, &self.s_blocks),
        }
        .unwrap_or(log_det_h_fisher);
        let log_det_s = self.log_det_s.eval(theta)?;
        let log_det_lambda_s = log_det_s.value;

        // σ² dispatch via the `Profile` type parameter — type-level choice,
        // not a runtime branch (architecture-assumptions.md §D3).
        //
        // Multi-smooth lift: the Profile signature takes a scalar `lambda`
        // and scalar `bsb`; here we pass `lambda = 1` and the pre-computed
        // `bsb_total = Σ_j λ_j β'S_jβ` so `dp = D + 1·bsb_total` matches
        // the multi-smooth Dp.
        let score_sigma2 = match self.profile.dispersion(
            &self.loss,
            inner,
            1.0,
            bsb_total,
            tr_hinv_xtwx,
            self.mp,
            self.inner.prior_weights().map(|w| w.view()),
        ) {
            Some(phi) => phi,
            None => return Ok(None),
        };

        // `Dp = D + Σ_j λ_j·β'S_jβ`.
        let dp = inner.deviance + bsb_total;

        // Σ ls(y_i; σ²) — saturated log-likelihood sum at the score's σ².
        // Gamma/InverseGaussian's sat_lik depend on σ² via the φ-term that
        // Phase-2b v0.2 port reinstated; other families ignore the scale arg.
        let ls_sum = crate::score::weighted_saturated_log_lik(
            &self.loss,
            &self.y,
            score_sigma2,
            self.inner.prior_weights(),
        );

        // GamFit3 form (mgcv `gam.fit3.r:616-617`, v0.x
        // `src/pirls/mod.rs::ScoreFormula::GamFit3`):
        //
        //   REML = Dp/(2σ²) - Mp/2·log(2πσ²) + log|H|/2 - log|λS|+/2 - Σ ls
        //
        // Phase-2b v0.2 port (2026-05-24): switched from the Gaussian-
        // shortcut `+(n-Mp)/2·log(2πσ²) - Σls=0` form to the general form.
        // The two coincide for σ²-independent sat_lik (Gaussian's
        // `-n/2·log(2πφ)` exactly fills the `+n/2·log(2πφ)` gap between
        // `(n-Mp)/2` and `-Mp/2`); for σ²-DEPENDENT sat_lik (Gamma,
        // InverseGaussian) the general form is the only correct one.
        let two_pi = 2.0 * std::f64::consts::PI;
        let mp_f = self.mp as f64;
        let reml = dp / (2.0 * score_sigma2) - 0.5 * mp_f * (two_pi * score_sigma2).ln()
            + 0.5 * log_det_h
            - 0.5 * log_det_lambda_s
            - ls_sum;

        Ok(Some(ValueParts {
            reml,
            sigma2: score_sigma2,
            log_det_s,
        }))
    }

    /// IFT-propagate β from `accepted_state` to a trial θ via
    /// `β_trial = β_acc + Σ_k b1[:, k] · Δρ_k`. Returns `None` if the
    /// family is on the NoRefresh skip-list, no accepted state cached,
    /// or the propagated β goes non-finite. The result is consumed by
    /// `InnerSolver::fit_warm` so PIRLS starts from a near-converged β
    /// instead of `Loss::initial_mu` — typically saves 2-5 IRLS iters
    /// per trial λ. Port of mgcv_rust `gam_optimized.rs:1434-1472`.
    pub(crate) fn ift_propagated_beta(&self, theta: &Array1<f64>) -> Option<Array1<f64>> {
        if !self.loss.allows_no_refresh() {
            return None;
        }
        let n_terms = self.s_list.len();
        if theta.len() != n_terms {
            return None;
        }
        let state_ref = self.accepted_state.borrow();
        let state = state_ref.as_ref()?;
        if state.lambda.len() != n_terms {
            return None;
        }
        let p_dim = state.beta.len();
        let mut beta_warm = state.beta.clone();
        for k in 0..n_terms {
            let lam_trial = theta[k].exp().max(1e-300);
            let lam_saved = state.lambda[k].max(1e-300);
            let drho = (lam_trial / lam_saved).ln();
            if !drho.is_finite() {
                return None;
            }
            for r in 0..p_dim {
                beta_warm[r] += state.b1[[r, k]] * drho;
            }
        }
        if !beta_warm.iter().all(|x| x.is_finite()) {
            return None;
        }
        Some(beta_warm)
    }
}

// =============================================================================
// FD-match oracle: analytic Hessian (`hess_analytic`) must equal the
// correct-but-slow central-FD Hessian (`hess_via_fd`) on representative
// fixtures spanning Gaussian (closed-form inner) and PIRLS families
// (Poisson, ELF) plus a d>1 multi-smooth fit. The FD Hessian is the
// reference; the analytic one is the optimisation we ship.
// =============================================================================
#[cfg(test)]
mod fd_match_tests;
