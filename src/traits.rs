//! Core trait skeletons (per v2 plan §3).

use ndarray::{Array1, Array2, ArrayView2};

use crate::Result;

mod loss;

pub use loss::{shape_pair_index, Level1ShapeDerivs, Level2ShapeDerivs, Loss};

/// Layer 1 — a basis defines what β means: design matrix, derivatives,
/// and penalty matrices in coefficient space.
///
/// `x` is always `(n_obs, n_input_dims)` so tensor products `te(s(x), s(z))`
/// can be added later without changing the trait shape. Phase 0 univariate
/// bases pass `n_input_dims = 1` and ignore the `axis` parameter on `d1`.
pub trait Basis {
    /// Number of basis functions = length of β when fitted on this basis.
    fn dim(&self) -> usize;

    /// Number of input dimensions the basis consumes. Phase 0 always 1.
    fn input_dim(&self) -> usize;

    /// Design matrix rows for evaluation points. `x.shape() = (n_obs,
    /// input_dim())`. Returns `(n_obs, self.dim())`.
    fn evaluate(&self, x: ArrayView2<f64>) -> Array2<f64>;

    /// `∂design/∂x_axis` evaluated at `x`. Same shape as `evaluate`.
    /// `axis` is the input dimension to differentiate against. For a
    /// univariate basis pass `axis = 0`.
    fn d1(&self, x: ArrayView2<f64>, axis: usize) -> Array2<f64>;

    /// One penalty matrix per smoothing parameter slot. CR spline returns
    /// exactly one; tensor products will return one per marginal.
    fn penalties(&self) -> Vec<Array2<f64>>;
}

/// Layer 1.5 — a linear constraint/rotation on top of an inner basis.
/// Default `Basis` impl is provided via blanket impl downstream.
pub trait BasisTransform {
    type Inner: Basis;
    fn inner(&self) -> &Self::Inner;
    /// Constraint matrix `C` of shape `(k_inner, k_self)`. New basis is
    /// `B_self = B_inner · C`, new penalties are `C' · S · C`.
    fn matrix(&self) -> ArrayView2<'_, f64>;
}

/// Layer 2b — link function `g` with `η = g(μ)`.
pub trait Link {
    fn link(&self, mu: f64) -> f64;
    fn inverse_link(&self, eta: f64) -> f64;
    /// `dμ/dη`. Identity → 1. Logit: `μ(1-μ)`.
    fn d_inverse_link(&self, eta: f64) -> f64;
    /// `dη/dμ = g'(μ)`. Identity → 1. Logit: `1/(μ(1-μ))`. Used in the
    /// PIRLS working response `z = η + (y - μ) · g'(μ)`.
    fn d_link_dmu(&self, mu: f64) -> f64;
    /// `d²η/dμ² = g''(μ)`. Identity → 0. Log: `-1/μ²`.
    /// Logit: `(2μ - 1) / (μ(1-μ))²`. Used by the Newton IRLS path in
    /// `PirlsInner` to compute the curvature correction `α = 1 + (y-μ)·(
    /// V'(μ)/V(μ) + g''(μ)/g'(μ))` for non-canonical links (v0.x
    /// `src/pirls/row_step.rs::compute_irls_wz`, lines 67-82).
    fn d2_link_dmu(&self, mu: f64) -> f64;
    /// `d³η/dμ³ = g'''(μ)`. Log: `2/μ³`. Used by the Tk·KK'
    /// gradient correction in `EnvelopeScore` for non-canonical-link
    /// families, where the score's `log|H|` carries an explicit
    /// β-derivative through the W matrix (mirroring v0.x
    /// `src/reml/mod.rs::reml_gradient_mgcv_exact_ift_inner_at_beta`, the
    /// `a1[i]` computation around line 2089).
    fn d3_link_dmu(&self, mu: f64) -> f64;
    /// `d⁴η/dμ⁴`. The exact outer Hessian of a Newton-weight
    /// `log|H|` needs `∂²W/∂η²`, one order past `d3_link_dmu`.
    fn d4_link_dmu(&self, mu: f64) -> f64;
    /// Whether `inverse_link` holds μ at this value for every η beyond some point,
    /// so that nothing computed from it moves with η there.
    fn is_held(&self, _mu: f64) -> bool {
        false
    }
    /// `True` when the link is the canonical link for the loss it's paired
    /// with — lets InnerSolver collapse Newton to Fisher. Default `false`
    /// (caller must opt in for each (Loss, Link) pair).
    fn is_canonical(&self) -> bool {
        false
    }
}

/// Layer 2c — `V(μ)`. Gaussian constant → 1. Binomial → `μ(1-μ)`.
/// The derivatives have no default: a zero nobody overrode gave Tweedie wrong
/// weights without an error.
pub trait VarianceFn {
    fn variance(&self, mu: f64) -> f64;
    /// `dV/dμ`. Used by the
    /// Newton IRLS path in `PirlsInner` to compute the curvature correction
    /// `α = 1 + (y-μ)·(V'(μ)/V(μ) + g''(μ)/g'(μ))` for non-canonical-link
    /// families (v0.x `src/pirls/row_step.rs::compute_irls_wz`).
    fn d_variance(&self, mu: f64) -> f64;
    /// `d²V/dμ²`. Used by the Tk·KK' gradient
    /// correction for non-canonical-link families — the `xx` term in
    /// v0.x `src/reml/mod.rs:2101` is `V''/V - (V'/V)² + g'''/g' -
    /// (g''/g')²`. For Inverse Gaussian (V=μ³): `V'' = 6μ`.
    fn d2_variance(&self, mu: f64) -> f64;
    /// `d³V/dμ³`. Zero for every variance up to quadratic.
    fn d3_variance(&self, mu: f64) -> f64;
    /// Mirror of `Loss::set_shape_params`. For TDist's `TVariance` the
    /// variance σ² is one of the shape params and needs syncing with the
    /// Loss. Default no-op.
    fn set_shape_params(&mut self, _params: &[f64]) {}
}

/// Layer 3 — given fixed smoothing parameters θ, produce `β̂(θ)` + cached
/// linear-system pieces (Cholesky factor, fitted μ, RSS) for reuse by the
/// `ScoreDerivatives` layer. Concrete impls: `GaussianClosedFormInner`
/// (Phase 0, one Cholesky solve since identity link has no IRLS iteration);
/// later phases add `PirlsInner`, `FastRemlInner`, `ElfPirlsInner`,
/// `JointBetaPhiInner`.
///
/// **Score impls MUST go through this trait, not call concrete inner
/// solves directly.** This is the structural defence against "every new
/// family duplicates score.rs".
pub trait InnerSolver {
    /// What the solver returns. Phase 0 only needs the Gaussian
    /// `InnerFit`, but IRLS-iterative impls will widen this with the
    /// converged μ / η / working weights.
    type Fit;

    /// Solve the penalised inner system at the given log-λ vector.
    /// `rho.len() == 1` in Phase 0 (single smoothing parameter).
    /// Prior weights, when the solver has any.
    fn prior_weights(&self) -> Option<&Array1<f64>> {
        None
    }

    fn fit(&self, rho: &Array1<f64>) -> Result<Self::Fit>;

    /// Solve with an optional warm-start β. The default implementation
    /// ignores the hint and delegates to `fit`. Inner solvers that can
    /// use the hint (PirlsInner via `eta_init = X·beta_warm`) override
    /// this — the NoRefresh line-search shortcut on EnvelopeScore needs
    /// the warm-start to avoid full PIRLS at trial λ.
    fn fit_warm(&self, rho: &Array1<f64>, _beta_warm: Option<&Array1<f64>>) -> Result<Self::Fit> {
        self.fit(rho)
    }

    /// **Single IRLS step** per smoothing-parameter update, as in `bam()`'s
    /// performance iteration. Build the working pair `(W, z)` at `η = X·β_warm`,
    /// solve `(X'WX + λS)·β = X'Wz` once, return the new fit. No PIRLS
    /// convergence loop / step-halving guards.
    ///
    /// Used by [`fellner_schall_minimize`]: each FS outer iter consumes
    /// only one IRLS step instead of full PIRLS (~2-3 iters); on
    /// large-n GLM fixtures this is ~3-4× cheaper without sacrificing
    /// FS-update correctness (the warm-start β tracks λ̂(t) closely).
    ///
    /// Default implementation delegates to `fit_warm` — full convergence.
    /// PirlsInner overrides to actually run one step.
    ///
    /// [`fellner_schall_minimize`]: crate::outer::fellner_schall_minimize
    fn fit_single_irls(
        &self,
        rho: &Array1<f64>,
        beta_warm: Option<&Array1<f64>>,
    ) -> Result<Self::Fit> {
        self.fit_warm(rho, beta_warm)
    }

    /// **Lazy Newton-A log|H|** at the converged β. Returns `None` when the
    /// family is canonical-link / doesn't opt into Newton-IRLS (the
    /// canonical Fisher H's `log|A|` off the fit's `a_factor` is then the
    /// right object). For non-canonical Newton-IRLS families (NegBin,
    /// InverseGaussian + log, …) returns `Some(log|X'·W_newton·X + λS|)`.
    ///
    /// **Why on the trait, not on `Fit`**: building Newton-A requires
    /// access to the inner solver's `x_design` / `y` / `family` (link,
    /// variance, prior weights) — the `GaussianInnerFit` doesn't carry
    /// those. Default returns `None` so the closed-form Gaussian / ocat /
    /// quantile inners short-circuit without paying the O(p³) cost. Port
    /// of mgcv_rust `src/reml/mod.rs:460-483` (the Newton-A log|H| block
    /// in the REML score evaluator, NOT inside `fit_pirls_cached`).
    #[allow(unused_variables)]
    fn lazy_newton_log_det_h(
        &self,
        fit: &Self::Fit,
        rho: &Array1<f64>,
        s_blocks: &[crate::design::PenaltyBlock],
    ) -> Option<f64> {
        None
    }

    /// **Lazy Tk·KK' / IFT inputs** at the converged β. Returns `None`
    /// when not on the Newton-IRLS path (canonical-link Fisher: term
    /// vanishes by envelope). For non-canonical Newton-IRLS families
    /// returns `Some({a1, lev_uw, eta1_per_term, tr_a_newton_inv_s_per_term,
    /// a_newton_inv, ...})` — used by `EnvelopeScore` (IG path) and
    /// `ShapeAwareEnvelopeScore::analytic_shape_grad_via_ift` (NegBin
    /// shape gradient). Port of mgcv_rust
    /// `src/reml/mod.rs::reml_gradient_mgcv_exact_ift_newton_at_beta`
    /// (`src/reml/mod.rs:2347-2487`). Default returns `None`.
    #[allow(unused_variables)]
    fn lazy_tk_kkt_inputs(
        &self,
        fit: &Self::Fit,
        rho: &Array1<f64>,
        s_blocks: &[crate::design::PenaltyBlock],
    ) -> Option<crate::inner::TkKKTInputs> {
        None
    }

    /// `∂²log|A_newton|/∂ρ∂ρ'` at the converged fit from the Newton inputs
    /// `tk`, β̂ and the Newton weights moving with ρ. `None` where the inner
    /// solver cannot supply it.
    #[allow(unused_variables)]
    fn newton_log_det_hessian(
        &self,
        fit: &Self::Fit,
        rho: &Array1<f64>,
        s_blocks: &[crate::design::PenaltyBlock],
        tk: &crate::inner::TkKKTInputs,
    ) -> Option<Array2<f64>> {
        None
    }

    /// Per-term β-chain of `log|A|` for a score whose `A` carries the FISHER
    /// weight: `tr(A⁻¹ X' diag(∂W/∂η · η₁_k) X)`, η₁_k = X·dβ̂/dρ_k from the
    /// observed penalised Hessian. `None` where the inner solver has no such
    /// weight (or already supplies the Newton form via `lazy_tk_kkt_inputs`).
    #[allow(unused_variables)]
    fn fisher_log_det_beta_chain(
        &self,
        fit: &Self::Fit,
        rho: &Array1<f64>,
        s_blocks: &[crate::design::PenaltyBlock],
    ) -> Option<Vec<f64>> {
        None
    }

    /// `∂²log|A|/∂ρ∂ρ'` paired with [`Self::fisher_log_det_beta_chain`]: the
    /// penalties' curvature together with that of the weights, β̂ and `W`
    /// moving with ρ to second order. `None` leaves the score's Hessian with
    /// the first-order weight chain only.
    #[allow(unused_variables)]
    fn log_det_beta_chain_hessian(
        &self,
        fit: &Self::Fit,
        rho: &Array1<f64>,
        s_blocks: &[crate::design::PenaltyBlock],
    ) -> Option<Array2<f64>> {
        None
    }
}

/// Coordinate system the score reports in. Used by downstream consumers
/// (outer optimiser, vcov rebuild) to verify they're not comparing
/// quantities across mismatched bases — the structural defence against the
/// closed-form-vs-FD drift bug class described in plan §1.1 and
/// architecture-assumptions.md §D1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoordsKind {
    /// Raw basis (no rotation applied).
    Identity,
    /// Basis is in rotated coords; the `&str` names the rotation (e.g.
    /// "stable" for `Sl.initial.repara`). Phase 0 doesn't use this.
    Reparametrised(&'static str),
}

/// Layer 4 — coupled `(value, grad, hess)` of the outer criterion at θ.
/// All three come from the same internal state — they CANNOT drift apart.
/// This is the keystone abstraction in the v2 architecture (plan §3.4):
/// the closed-form-vs-FD drift bug class is structurally impossible because
/// no caller can ask for grad and hess independently and get inconsistent
/// answers.
///
/// `coords()` reports the basis state — callers verify it before using
/// score outputs that depend on the basis (e.g., reconstructing vcov).
pub trait ScoreDerivatives {
    fn dim(&self) -> usize;

    /// What basis the score operates in. See `CoordsKind`.
    fn coords(&self) -> CoordsKind;

    fn value(&self, theta: &Array1<f64>) -> Result<f64>;

    /// Coupled `(value, grad)`. Cheaper than `value_grad_hess` when the
    /// caller doesn't need the Hessian (e.g., a gradient-only convergence
    /// check at iteration 0).
    fn value_and_grad(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>)>;

    /// Coupled `(value, grad, hess)`. This is the surface the outer
    /// optimiser uses; callers MUST NOT FD-probe `value_and_grad` to get a
    /// Hessian (that re-creates the very bug class the trait was designed
    /// to prevent). If a `ScoreDerivatives` impl can't produce an analytic
    /// Hessian, it should FD internally — the FD happens with the impl's
    /// own knowledge of which σ²/coords/etc. to hold fixed.
    fn value_grad_hess(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)>;

    /// Per-axis step cap on a single Newton step (mgcv-style — see
    /// `mgcv:smooth.r build_outer_search_vector`). Returns `None` to
    /// signal "use the outer's global `max_step` L∞ cap" (the default).
    /// Shape-aware multi-smooth scores override this to per-axis caps:
    /// ρ axes use 5.0, ocat θ uses 0.5, TweedieTheta=2.0, NegBinTheta=0.5,
    /// TDist log σ²=1.0. Closes the saturated-λ over-leap on multi-smooth
    /// fits — see parity report 2026-05-27.
    fn axis_step_caps(&self) -> Option<Vec<f64>> {
        None
    }
    /// Per-axis lower / upper bounds clamped after each accepted step.
    /// Returns `None` for axes without a bound. Used by mgcv's shape-aware
    /// outer Newton (ocat θ ∈ [-10, 10]; TDist log σ² ∈ [lo, hi]).
    fn axis_bounds(&self) -> Option<Vec<(f64, f64)>> {
        None
    }
    /// The axes the outer may jump straight to a bound once they turn concave
    /// (`outer::step::concave_bound_jump`). `None`, the default, is none of them.
    /// Only a shape axis qualifies: a saturating ν stays concave all the way to
    /// its face, but REML along a ρ axis is S-shaped, so negative curvature
    /// there says nothing about where the minimum is. On a Gaussian
    /// `te(cars, feet)` fit both tensor ρ were concave at the start, jumped from
    /// 0 to 30 past a minimum at ρ ≈ (4.0, 1.6), and stopped on the plateau
    /// there 7.8 REML units above mgcv.
    fn bound_jump_axes(&self) -> Option<Vec<bool>> {
        None
    }

    /// Diagnostic counters. Concrete scores own a `FitStats` field and
    /// return `Some(&self.stats)` so the outer solver, line-search probes,
    /// and inner solves can bump counters. Test-only scores (`QuadScore`)
    /// keep the default `None` — counters are advisory, not load-bearing.
    fn stats(&self) -> Option<&crate::stats::FitStats> {
        None
    }

    /// A search that runs over successive ranges (`BracketedBrent`) calls
    /// this before each one. A score that starts its fits from earlier
    /// evaluations forgets the previous range's here, as qgam's `.brent`
    /// starts each range with an empty store.
    fn begin_range(&self) {}

    /// mgcv's `score.scale` at θ, given the score there: the magnitude its
    /// outer `newton` measures tolerances against (`gam.fit3.r`). `|score|`,
    /// the REML value with a known scale, unless the score knows better.
    #[allow(unused_variables)]
    fn mgcv_score_scale(&self, theta: &Array1<f64>, score: f64) -> f64 {
        score.abs()
    }
}

/// Why an outer search stopped, as mgcv's `outer.info$conv` says it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The gradient met its tolerance and the score stopped changing.
    Converged,
    /// No trial step lowered the score.
    StepFailed,
    /// The iteration budget ran out.
    IterationLimit,
}

impl StopReason {
    /// mgcv's wording.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "full convergence",
            Self::StepFailed => "step failed",
            Self::IterationLimit => "iteration limit reached",
        }
    }
}

/// How the outer search ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OuterStop {
    pub reason: StopReason,
    /// Largest `|∂score/∂θ|` where it stopped; NaN for a search without one.
    pub grad_norm: f64,
}

/// Result of an outer-loop optimisation.
pub struct OuterFit {
    pub theta: Array1<f64>,
    pub value: f64,
    pub grad_norm: f64,
    pub iterations: usize,
    pub converged: bool,
    pub stop: StopReason,
}

impl OuterFit {
    /// The fit where θ is empty, as an all-parametric design leaves it: no
    /// step to take, at the score `value`.
    pub(crate) fn nothing_to_search(theta: Array1<f64>, value: f64) -> Self {
        Self {
            theta,
            value,
            grad_norm: 0.0,
            iterations: 0,
            converged: true,
            stop: StopReason::Converged,
        }
    }

    pub fn outer_stop(&self) -> OuterStop {
        OuterStop {
            reason: self.stop,
            grad_norm: self.grad_norm,
        }
    }
}

/// Layer 5 — outer optimiser. Consumes only `ScoreDerivatives`; knows
/// nothing about Loss/Link/Basis/Family. Concrete impls plug-and-play:
/// `NewtonWithHalving` (Phase 0), `BfgsQuasiNewton`, `Brent1D`,
/// `JointBfgsTrustRegion`.
pub trait OuterSolver {
    fn minimize<S: ScoreDerivatives>(&self, score: &S, theta0: Array1<f64>) -> Result<OuterFit>;
}
