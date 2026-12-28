//! Design strategies — typed fit-time basis preparation + predict-time
//! design rebuilder.
//!
//! Two surfaces:
//! - [`DesignStrategy`] — open trait. Users could implement custom
//!   strategies, but the canonical set ships in this module (`Cr`, `Re`,
//!   `CrStable`, `Additive`). Consumed at fit-time, not stored.
//! - [`Predictor`] — closed `enum`. Carries whatever the strategy needs
//!   to rebuild a design matrix on new x at predict-time. Library-
//!   controlled (users extend Loss/Link/VarianceFn, not bases) so the
//!   match-dispatch surface is closed — **no `Box<dyn>`** per
//!   `feedback_enum_vs_trait_dispatch`.
//!
//! Compose-via-types: `Cr { k }` builds a `Predictor::Cr(CrPredictor)`,
//! `CrStable { k }` builds a `Predictor::CrStable(CrStablePredictor)` that
//! carries the stable-reparam rotation V on top of the CR centring,
//! `Additive { terms }` builds a `Predictor::Additive(AdditivePredictor)`
//! that delegates per-term reconstruction to a `Vec<Predictor>`. The
//! [`FittedGam`](crate::fit::FittedGam) `predict` / `predict_deriv`
//! methods delegate via `match self.predictor`.
//!
//! Multi-smooth (94b) layout: `Additive { terms: Vec<TermSpec> }` builds
//! a design `[1 | X_1 | X_2 | …]` with each term's centred basis stacked
//! horizontally, plus a `Vec<S_j>` of `(p, p)` block-embedded penalties
//! (one per smoothing parameter). The single-smooth path through
//! `Cr / Re / CrStable` produces `s_list.len() == 1`.

use std::ops::Range;

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, Axis};
use ndarray_linalg::Eigh;

use crate::error::{GamrsError, Result};

mod additive;
mod by;
mod cr;
pub(crate) mod identifiability;
mod parametric;
mod re;
mod sc;
mod tensor;
mod tps;
mod tps_saved;

pub use additive::{Additive, AdditivePredictor, MarginKind, TermSpec};
pub use by::ByPredictor;
pub use cr::{Cr, CrPredictor, CrStable, CrStablePredictor};
pub use parametric::ParametricPredictor;
pub use re::{Re, RePredictor};
pub use sc::{ConstraintBlock, ScPredictor, Shape, ShapeConstraints};
pub use tensor::{TensorMultiPredictor, TensorPredictor};
pub use tps::ThinPlatePredictor;
pub use tps_saved::TpsPredictor;

/// How a centred smooth absorbs its sum-to-zero constraint. Both span the
/// same functions; they differ in the coefficients, hence in mgcv's REML
/// constant and starting smoothing parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Centring {
    /// mgcv `gam`: a Householder basis for the constraint's null space.
    #[default]
    Householder,
    /// mgcv `bam`: drop the lowest-variance column, centre the others.
    SweepDrop,
}

// =============================================================================
// Predictor — predict-time design rebuilder. Closed-set `enum`, NOT
// `Box<dyn>`: zero-cost match dispatch. New basis types extend the enum
// (a library-controlled change), not user code.
// =============================================================================

/// Predict-time design rebuilder. Library-controlled closed set —
/// `match` dispatch is zero-cost. See module docs for rationale.
///
/// Serde representation (under the `persistence` feature) uses the
/// default externally-tagged form — wire-format compatible with both
/// bincode (binary) and serde_json (text). Bincode does not support
/// `serde(tag = "...")` because it requires `deserialize_any`, so the
/// internally-tagged form would only work for the JSON path.
#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
pub enum Predictor {
    /// CR spline + sum-to-zero centring + intercept column.
    Cr(CrPredictor),
    /// Random-effect one-hot lookup + intercept column.
    Re(RePredictor),
    /// CR spline + sum-to-zero centring + `StableReparam` rotation V +
    /// intercept column. Predictions are basis-invariant w.r.t. the
    /// unrotated `Cr` path up to FP.
    CrStable(CrStablePredictor),
    /// Additive multi-smooth: `[1 | X_1 | X_2 | …]` with per-term
    /// predictors delegating to `Cr` / `Re` / `CrStable` / `Tensor`.
    Additive(AdditivePredictor),
    /// Tensor product `te(x_{col_a}, x_{col_b})` — anisotropic 2-margin
    /// product of centred CR margins, with the intercept column
    /// prepended. Two penalties per term.
    Tensor(TensorPredictor),
    /// N-margin tensor product `te(...)` or interaction `ti(...)` —
    /// anisotropic product of CR margins (uncentred for `te`, per-margin
    /// sum-to-zero for `ti`), intercept column prepended. D penalties.
    TensorMulti(TensorMultiPredictor),
    /// The thin-plate term of 0.24.1 and earlier, which was not mgcv's. No
    /// fit builds one; it stays so that models saved with it still load.
    Tps(TpsPredictor),
    /// Parametric (unsmoothed linear) term — single raw column, no
    /// penalty. Only used as a sub-Predictor of `Additive`.
    Parametric(ParametricPredictor),
    /// A smooth scaled row-wise by a numeric `by=` variable. Only used as
    /// a sub-Predictor of `Additive`. Last, so the bincode variant indices
    /// of every earlier variant (and models persisted with them) stand.
    By(ByPredictor),
    /// Shape-constrained (monotone) B-spline smooth. Only used as a
    /// sub-Predictor of `Additive`. Appended last for the same reason as
    /// `By`.
    Sc(ScPredictor),
    /// Thin-plate regression spline in any number of dimensions. Appended
    /// last for the same reason as `By`.
    ThinPlate(ThinPlatePredictor),
}

impl Predictor {
    /// Rebuild the design matrix on new x. `x_new` has shape
    /// `(n_new, n_input_dims)`; each variant reads the columns it owns.
    /// Returns shape `(n_new, p)` where `p = 1 + Σ_j smooth_dim_j`
    /// (intercept column always present).
    pub fn design(&self, x_new: ArrayView2<f64>) -> Result<Array2<f64>> {
        match self {
            Self::Cr(p) => p.design(x_new),
            Self::Re(p) => p.design(x_new),
            Self::CrStable(p) => p.design(x_new),
            Self::Additive(p) => p.design(x_new),
            Self::Tensor(p) => p.design(x_new),
            Self::TensorMulti(p) => p.design(x_new),
            Self::Tps(p) => p.design(x_new),
            Self::Parametric(p) => p.design(x_new),
            Self::By(p) => p.design(x_new),
            Self::Sc(p) => p.design(x_new),
            Self::ThinPlate(p) => p.design(x_new),
        }
    }

    /// Rebuild `∂design/∂x_axis` on new x. The intercept column always
    /// contributes a zero column. Caller composes with `β_smooth` to get
    /// `∂μ̂/∂x`.
    pub fn design_deriv(&self, x_new: ArrayView2<f64>, axis: usize) -> Result<Array2<f64>> {
        match self {
            Self::Cr(p) => p.design_deriv(x_new, axis),
            Self::Re(p) => p.design_deriv(x_new, axis),
            Self::CrStable(p) => p.design_deriv(x_new, axis),
            Self::Additive(p) => p.design_deriv(x_new, axis),
            Self::Tensor(p) => p.design_deriv(x_new, axis),
            Self::TensorMulti(p) => p.design_deriv(x_new, axis),
            Self::Tps(p) => p.design_deriv(x_new, axis),
            Self::Parametric(p) => p.design_deriv(x_new, axis),
            Self::By(p) => p.design_deriv(x_new, axis),
            Self::Sc(p) => p.design_deriv(x_new, axis),
            Self::ThinPlate(p) => p.design_deriv(x_new, axis),
        }
    }
}

// =============================================================================
// PreparedDesign — what every DesignStrategy returns at fit-time.
// =============================================================================

/// Fit-time output of a [`DesignStrategy`]. Carries the design matrix,
/// the per-term penalty list, rank diagnostics, and the [`Predictor`]
/// that will rebuild new designs at predict-time.
///
/// Multi-smooth (94b/94c): `s_list` is `Vec<S_j>` of `(p, p)` block-
/// embedded penalty matrices (one per smoothing parameter ρ_j).
/// Single-smooth strategies (`Cr`, `Re`, `CrStable`) produce
/// `s_list.len() == 1`; `Additive { terms }` produces a flat list with
/// 1 penalty per univariate term and 2 penalties per tensor term —
/// `s_list.len() = Σ_j n_smoothing_params(term_j)`.
/// The total penalty seen by the inner solver at smoothing parameter
/// vector ρ is `S_total(ρ) = Σ_j exp(ρ_j) · s_list[j]`.
pub struct PreparedDesign {
    /// `(n, p)` design with intercept column at index 0.
    pub x_design: crate::inner::DesignMatrix,
    /// `Vec<(p, p)>` — one block-embedded penalty per smoothing parameter.
    /// Each matrix has the term's penalty in its column block and zeros
    /// elsewhere (so addition assembles a block-diagonal `S_total`).
    /// Intercept row/column is zero in every block.
    pub s_list: Vec<Array2<f64>>,
    /// Column range `(start, end)` of the term that `s_list[j]` belongs to. It
    /// cannot be read off the penalty: a thin-plate term's is zero on its
    /// polynomials.
    pub s_cols: Vec<(usize, usize)>,
    /// Per-term rank of `s_list[j]` (count of strictly positive
    /// eigenvalues, above a relative tolerance).
    pub rank_s_list: Vec<usize>,
    /// Per-term `log|S_j|+` at `λ_j = 1` (sum of log positive
    /// eigenvalues). Score uses `Σ_j (rank_j · ρ_j + log_pseudo_det_j)`
    /// for the `log|λS|+` term.
    pub log_pseudo_det_s_list: Vec<f64>,
    /// Null-space dimension of the total penalty:
    /// `Mp = p − Σ_j rank_s_list[j]`.
    pub mp: usize,
    /// Predict-time rebuilder. Closed-set `enum`; **no `Box<dyn>`**.
    pub predictor: Predictor,
    /// Linear inequality rows `rows · β ≥ 0` from shape-constrained (`sc`)
    /// terms; `None` for every design without them.
    pub constraints: Option<ShapeConstraints>,
}

impl PreparedDesign {
    /// This design in mgcv's total penalty space, and the basis to take its
    /// coefficients back from. A search starts from the design as given, since
    /// mgcv's `initial.sp` depends on the basis, and runs on this one.
    pub(crate) fn into_penalty_space(mut self) -> Result<(PenaltyBasis, Self)> {
        let (basis, s_list) = penalty_space(&self.s_list, &self.rank_s_list)?;
        self.x_design = basis.design(&self.x_design);
        self.s_list = s_list;
        Ok((basis, self))
    }
}

// =============================================================================
// DesignStrategy — open trait. `Cr` / `Re` / `CrStable` / `Additive` are
// the canonical impls.
// =============================================================================

/// Fit-time design preparation. Open trait (users *could* implement
/// custom strategies), but the canonical [`Predictor`] enum it produces
/// is closed. See module docs.
///
/// `x` has shape `(n_obs, n_input_dims)`. Single-smooth impls (`Cr`,
/// `Re`, `CrStable`) read `x.column(0)`; `Additive` reads each term's
/// configured column index.
pub trait DesignStrategy {
    fn prepare(&self, x: ArrayView2<f64>) -> Result<PreparedDesign>;
}

// =============================================================================
// Small math helpers — local to design/; previously in design.rs.
// =============================================================================

/// Prepend a constant `1.0` intercept column to a `(n, k)` design.
pub(crate) fn prepend_intercept(centred: ArrayView2<f64>) -> Array2<f64> {
    let n = centred.nrows();
    let k = centred.ncols();
    let mut x_design = Array2::<f64>::zeros((n, 1 + k));
    for i in 0..n {
        x_design[[i, 0]] = 1.0;
        for j in 0..k {
            x_design[[i, 1 + j]] = centred[[i, j]];
        }
    }
    x_design
}

/// Prepend a zero column to a derivative `(n, k)` matrix — the
/// intercept's contribution to ∂design/∂x is identically zero.
pub(crate) fn prepend_zero_column(centred_d1: ArrayView2<f64>) -> Array2<f64> {
    let n = centred_d1.nrows();
    let k = centred_d1.ncols();
    let mut d = Array2::<f64>::zeros((n, 1 + k));
    for i in 0..n {
        for j in 0..k {
            d[[i, 1 + j]] = centred_d1[[i, j]];
        }
    }
    d
}

pub(crate) fn matrix_inf_norm(m: ArrayView2<f64>) -> f64 {
    let mut max_row = 0.0_f64;
    for r in m.axis_iter(Axis(0)) {
        let s: f64 = r.iter().map(|v| v.abs()).sum();
        if s > max_row {
            max_row = s;
        }
    }
    max_row
}

/// The smallest square block, on the diagonal of a penalty, that holds all
/// its nonzero entries.
/// A random-effect term's block is diagonal (an identity): its eigenvalues
/// are its diagonal, and `A⁻¹S_j` on it is a column scaling, not a product.
#[derive(Clone, Debug)]
pub struct PenaltyBlock {
    pub range: Range<usize>,
    pub diagonal: bool,
}

impl PenaltyBlock {
    pub fn of(s: ArrayView2<f64>) -> Self {
        let nonzero: Vec<usize> = (0..s.nrows())
            .filter(|&i| s.row(i).iter().chain(s.column(i)).any(|&v| v != 0.0))
            .collect();
        let range = match (nonzero.first(), nonzero.last()) {
            (Some(&a), Some(&b)) => a..b + 1,
            _ => 0..0,
        };
        let block = s.slice(s![range.clone(), range.clone()]);
        let diagonal = block.indexed_iter().all(|((r, c), &v)| r == c || v == 0.0);
        Self { range, diagonal }
    }

    /// `tr(M·S)` for the penalty `S` this block was taken from.
    pub fn trace(&self, m: ArrayView2<f64>, s: ArrayView2<f64>) -> f64 {
        let mut tr = 0.0;
        for i in self.range.clone() {
            for k in self.range.clone() {
                tr += m[[i, k]] * s[[k, i]];
            }
        }
        tr
    }

    /// `S·v` for the penalty `S` this block was taken from.
    pub fn s_dot(&self, s: ArrayView2<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        let r = self.range.clone();
        let mut out = Array1::zeros(v.len());
        out.slice_mut(s![r.clone()])
            .assign(&s.slice(s![r.clone(), r.clone()]).dot(&v.slice(s![r])));
        out
    }

    /// `Y·S[block, block]` for the `block` columns `Y` of some `M`: the
    /// nonzero columns of `M·S`.
    pub fn times_s(&self, y: ArrayView2<f64>, s: ArrayView2<f64>) -> Array2<f64> {
        let s_b = s.slice(s![self.range.clone(), self.range.clone()]);
        if self.diagonal {
            &y * &s_b.diag()
        } else {
            y.dot(&s_b)
        }
    }
}

pub fn penalty_blocks(s_list: &[Array2<f64>]) -> Vec<PenaltyBlock> {
    s_list.iter().map(|s| PenaltyBlock::of(s.view())).collect()
}

/// `A += Σ_j exp(ρ_j)·S_j`, touching only each penalty's block. Equal to
/// adding [`combined_s`] wherever the blocks do not overlap.
pub fn add_penalties(
    a: &mut Array2<f64>,
    s_list: &[Array2<f64>],
    blocks: &[PenaltyBlock],
    rho: &Array1<f64>,
) {
    for ((s, b), &r) in s_list.iter().zip(blocks).zip(rho) {
        let lambda = r.exp();
        for i in b.range.clone() {
            for k in b.range.clone() {
                a[[i, k]] += lambda * s[[i, k]];
            }
        }
    }
}

/// Rank + `log|S|+` of a symmetric PSD penalty matrix. The pseudo-det is
/// the product of strictly positive eigenvalues; the rank counts them
/// against a relative tolerance.
///
/// Returns the mathematically-correct count of positive eigenvalues.
pub(crate) fn rank_and_log_pseudo_det(s: ArrayView2<f64>) -> Result<(usize, f64)> {
    // Outside its block a penalty only adds zero eigenvalues.
    let PenaltyBlock { range, diagonal } = PenaltyBlock::of(s);
    let block = s.slice(s![range.clone(), range]);
    let eigs = if diagonal {
        block.diag().to_owned()
    } else {
        // eigh on a symmetric penalty is robust but can fail on pathological
        // user-supplied designs (LAPACK convergence). Surface it as a typed
        // GamrsError instead of a panic so the Python wheel raises a catchable
        // exception with a clear message rather than a `PanicException`.
        block
            .to_owned()
            .eigh(ndarray_linalg::UPLO::Lower)
            .map_err(|e| GamrsError::Linalg(format!("penalty eigendecomposition failed: {e}")))?
            .0
    };
    let max_eig = eigs.iter().cloned().fold(0.0_f64, f64::max);
    let tol = max_eig.max(1.0) * 1e-10;
    let mut rank = 0usize;
    let mut log_det = 0.0_f64;
    for &e in eigs.iter() {
        if e > tol {
            rank += 1;
            log_det += e.ln();
        }
    }
    Ok((rank, log_det))
}

/// Penalties that share coefficients (the margins of one tensor product),
/// with the coefficients they touch and the rank of their sum. A penalty
/// that shares none is a group of its own and keeps its `rank_s_list` rank.
pub struct PenaltyGroup {
    pub penalties: Vec<usize>,
    pub coefs: Vec<usize>,
    pub rank: usize,
}

pub fn penalty_groups(s_list: &[Array2<f64>], rank_s_list: &[usize]) -> Vec<PenaltyGroup> {
    let mut groups = shared_coef_groups(s_list, rank_s_list);
    for g in groups.iter_mut().filter(|g| g.penalties.len() > 1) {
        let mut total = Array2::<f64>::zeros((g.coefs.len(), g.coefs.len()));
        for &j in &g.penalties {
            let block = s_list[j]
                .select(Axis(0), &g.coefs)
                .select(Axis(1), &g.coefs);
            let norm = block.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            if norm > 0.0 {
                total.scaled_add(1.0 / norm, &block);
            }
        }
        g.rank = rank_and_log_pseudo_det(total.view()).map_or(0, |(r, _)| r);
    }
    groups
}

/// The change of basis to mgcv's total penalty space (`gam.setup`'s `U1`):
/// `β = Tβ̃`, `T` orthogonal, rotating each group's coefficients onto the
/// eigenvectors of its total penalty, range first. Coefficients whose penalty
/// has no null space keep their basis.
#[derive(Clone)]
pub(crate) struct PenaltyBasis {
    /// Coefficients rotated together, and the rotation.
    blocks: Vec<(Vec<usize>, Array2<f64>)>,
}

impl PenaltyBasis {
    /// `XT`.
    pub fn design(&self, x: &crate::inner::DesignMatrix) -> crate::inner::DesignMatrix {
        x.map(|x| self.rotate_columns(x, false))
    }

    /// `T'β`.
    pub fn enter(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.rotate(beta, true)
    }

    /// `Tβ̃`.
    pub fn leave(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.rotate(beta, false)
    }

    /// `TVT'`: the covariance of `Tβ̃` from that of `β̃`.
    pub fn leave_cov(&self, v: &Array2<f64>) -> Array2<f64> {
        let vt = self.rotate_columns(v, true);
        // Row-major, as a loaded model's is: `predict_ci` sums in memory order.
        self.rotate_columns(&vt.t().as_standard_layout().into_owned(), true)
    }

    fn rotate(&self, beta: &Array1<f64>, inverse: bool) -> Array1<f64> {
        let mut out = beta.clone();
        for (coefs, v) in &self.blocks {
            let b = beta.select(Axis(0), coefs);
            let r = if inverse { v.t().dot(&b) } else { v.dot(&b) };
            for (&c, r) in coefs.iter().zip(r) {
                out[c] = r;
            }
        }
        out
    }

    /// `MT`, or `MT'` when `inverse`.
    fn rotate_columns(&self, m: &Array2<f64>, inverse: bool) -> Array2<f64> {
        let mut out = m.clone();
        for (coefs, v) in &self.blocks {
            let b = m.select(Axis(1), coefs);
            let r = if inverse { b.dot(&v.t()) } else { b.dot(v) };
            for (&c, r) in coefs.iter().zip(r.columns()) {
                out.column_mut(c).assign(&r);
            }
        }
        out
    }
}

/// [`PenaltyBasis`] and the penalties `T'S_jT` in it, with their rows and
/// columns on each group's null space set to exactly zero. In the original
/// basis a penalty is zero there only to rounding, which `λS_j` scales into
/// curvature of either sign: from λ ≈ 1e12 the penalty `λβ'Sβ` can come out
/// negative, and later `X'WX + λS` indefinite, where mgcv's REML is flat in λ.
pub(crate) fn penalty_space(
    s_list: &[Array2<f64>],
    rank_s_list: &[usize],
) -> Result<(PenaltyBasis, Vec<Array2<f64>>)> {
    let mut blocks = Vec::new();
    let mut s_tilde = s_list.to_vec();
    for g in penalty_groups(s_list, rank_s_list) {
        let k = g.coefs.len();
        if g.rank == k {
            continue;
        }
        let local = |j: usize| {
            s_list[j]
                .select(Axis(0), &g.coefs)
                .select(Axis(1), &g.coefs)
        };
        let mut total = Array2::<f64>::zeros((k, k));
        for &j in &g.penalties {
            let block = local(j);
            let norm = block.iter().map(|v| v * v).sum::<f64>().sqrt();
            total.scaled_add(1.0 / norm, &block);
        }
        // Ascending eigenpairs: the range is the last `rank` of them.
        let (_, vecs) = crate::score::fast_reml::r_eigen(total)?;
        let v = vecs.slice(s![.., ..;-1]).to_owned();
        for &j in &g.penalties {
            let st = v.t().dot(&local(j)).dot(&v);
            for (r, &row) in g.coefs.iter().enumerate() {
                for (c, &col) in g.coefs.iter().enumerate() {
                    s_tilde[j][[row, col]] = if r.max(c) < g.rank {
                        (st[[r, c]] + st[[c, r]]) * 0.5
                    } else {
                        0.0
                    };
                }
            }
        }
        blocks.push((g.coefs, v));
    }
    Ok((PenaltyBasis { blocks }, s_tilde))
}

/// One entry per penalised term: its penalties' indices and its columns, from
/// [`PreparedDesign::s_cols`].
pub(crate) fn penalised_terms(s_cols: &[(usize, usize)]) -> Vec<(Range<usize>, Range<usize>)> {
    let mut first = 0;
    s_cols
        .chunk_by(|a, b| a == b)
        .map(|penalties| {
            let start = first;
            first += penalties.len();
            let (a, b) = penalties[0];
            (start..first, a..b)
        })
        .collect()
}

/// [`penalty_groups`] without the rank of merged groups (they keep the rank
/// of their first penalty): the grouping alone, with no eigendecomposition.
fn shared_coef_groups(s_list: &[Array2<f64>], rank_s_list: &[usize]) -> Vec<PenaltyGroup> {
    let support = |s: &Array2<f64>| -> Vec<usize> {
        (0..s.nrows())
            .filter(|&r| s.row(r).iter().any(|&v| v != 0.0))
            .collect()
    };
    let mut groups: Vec<PenaltyGroup> = Vec::new();
    for (j, s_j) in s_list.iter().enumerate() {
        let coefs = support(s_j);
        let (mut merged, rest): (Vec<_>, Vec<_>) = groups
            .into_iter()
            .partition(|g| g.coefs.iter().any(|c| coefs.binary_search(c).is_ok()));
        groups = rest;
        let mut group = PenaltyGroup {
            penalties: vec![j],
            coefs,
            rank: rank_s_list[j],
        };
        for g in merged.drain(..) {
            group.penalties.extend(g.penalties);
            group.coefs.extend(g.coefs);
        }
        group.penalties.sort_unstable();
        group.coefs.sort_unstable();
        group.coefs.dedup();
        groups.push(group);
    }
    groups.sort_by_key(|g| g.penalties[0]);
    groups
}

/// A design with mgcv's `select = TRUE` penalties: see [`add_null_space_penalties`].
pub struct Select<D>(pub D);

impl<D: DesignStrategy> DesignStrategy for Select<D> {
    fn prepare(&self, x: ArrayView2<f64>) -> Result<PreparedDesign> {
        let mut prep = self.0.prepare(x)?;
        add_null_space_penalties(&mut prep)?;
        Ok(prep)
    }
}

/// mgcv's `gam(select = TRUE)`: give every penalised term one more penalty,
/// on the directions its own penalties leave free, so REML can shrink the
/// whole term to zero. As mgcv's `smoothCon(null.space.penalty = TRUE)`: the
/// projector `UU'` onto the eigenvectors of `S_1 + Σ_i S_i` below
/// `max eig · ε^0.66`, placed after the term's own penalties.
pub fn add_null_space_penalties(prep: &mut PreparedDesign) -> Result<()> {
    if prep.constraints.is_some() {
        return Err(GamrsError::InvalidParameter(
            "select=True does not support shape-constrained terms".into(),
        ));
    }
    let p = prep.x_design.ncols();
    let tol = f64::EPSILON.powf(0.66);
    let old = std::mem::take(&mut prep.s_list);
    let old_rank = std::mem::take(&mut prep.rank_s_list);
    let old_log_det = std::mem::take(&mut prep.log_pseudo_det_s_list);
    let old_cols = std::mem::take(&mut prep.s_cols);
    for (term, cols) in penalised_terms(&old_cols) {
        for j in term.clone() {
            prep.s_list.push(old[j].clone());
            prep.s_cols.push((cols.start, cols.end));
            prep.rank_s_list.push(old_rank[j]);
            prep.log_pseudo_det_s_list.push(old_log_det[j]);
        }
        let block = |j: usize| old[j].slice(s![cols.clone(), cols.clone()]).to_owned();
        let first = term.start;
        let st = term.fold(block(first), |acc, j| acc + block(j));
        let (vals, vecs) = st.eigh(ndarray_linalg::UPLO::Lower).map_err(|e| {
            GamrsError::Linalg(format!("select: penalty eigendecomposition failed: {e}"))
        })?;
        let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let free: Vec<usize> = (0..vals.len()).filter(|&i| vals[i] < max * tol).collect();
        if free.is_empty() {
            continue;
        }
        let u = vecs.select(Axis(1), &free);
        let mut sf = Array2::<f64>::zeros((p, p));
        sf.slice_mut(s![cols.clone(), cols.clone()])
            .assign(&u.dot(&u.t()));
        let (rank, log_det) = rank_and_log_pseudo_det(sf.view())?;
        prep.s_list.push(sf);
        prep.s_cols.push((cols.start, cols.end));
        prep.rank_s_list.push(rank);
        prep.log_pseudo_det_s_list.push(log_det);
    }
    prep.mp = penalty_null_space_dim(p, &prep.s_list, &prep.rank_s_list);
    Ok(())
}

/// mgcv's `Mp`: the dimension of the null space of the total penalty.
pub(crate) fn penalty_null_space_dim(
    p: usize,
    s_list: &[Array2<f64>],
    rank_s_list: &[usize],
) -> usize {
    let rank: usize = penalty_groups(s_list, rank_s_list)
        .iter()
        .map(|g| g.rank)
        .sum();
    p.saturating_sub(rank)
}

/// Assemble `S_total(ρ) = Σ_j exp(ρ_j) · s_list[j]`. The hot path inside
/// every inner solver — single allocation, sequential add.
///
/// `p` is the design width, and is a parameter rather than `s_list[0].nrows()` because an
/// all-parametric design has NO penalties: the width cannot be read off a penalty that does not
/// exist, and an empty `s_list` must yield a zero penalty of the right shape rather than panic.
/// Callers all hold the design, so they can answer this; the alternative — a
/// `s_list.is_empty()` guard at each of the eleven call sites — is the same fix paid for eleven
/// times. The lasting shape is a `Penalties` type owning both the list and the width; see the
/// design note.
pub fn combined_s(s_list: &[Array2<f64>], rho: &Array1<f64>, p: usize) -> Array2<f64> {
    debug_assert_eq!(
        s_list.len(),
        rho.len(),
        "combined_s: s_list and rho length mismatch"
    );
    let lambdas: Vec<f64> = rho.iter().map(|r| r.exp()).collect();
    let mut s_total = Array2::<f64>::zeros((p, p));
    // Row by row, so each output row stays in cache across the terms; the per-entry
    // summation order over j is unchanged.
    for (r, mut row) in s_total.rows_mut().into_iter().enumerate() {
        for (s_j, &lambda) in s_list.iter().zip(&lambdas) {
            row.scaled_add(lambda, &s_j.row(r));
        }
    }
    s_total
}
