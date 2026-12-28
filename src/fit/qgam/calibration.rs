//! qgam's `calFast` calibration loss for the ELF learning rate σ
//! (Fasiolo et al. 2021, §3.2; qgam `.objFunLearnFast`, `.sandwichLoss`,
//! `.biasedCov`, `.invert_psdef_matrix`; qgam 2.0.0).
//!
//! At a given log σ the ELF REML fit gives the posterior variance of each
//! fitted quantile, `xᵢ'A⁻¹xᵢ`. The loss compares it with a sandwich
//! variance built from the spread of the per-observation scores, and is
//! smallest where the two agree: the learning rate at which the Gibbs
//! posterior is calibrated. It is a value without a usable derivative, for a
//! derivative-free outer solver.

use std::cell::{Cell, RefCell};

use ndarray::{Array1, Array2, Axis};
use ndarray_linalg::{Eigh, InverseC, UPLO};

use crate::design::{combined_s, PreparedDesign};
use crate::error::{GamrsError, Result};
use crate::family::ElfLoss;
use crate::fit::quantile::{elf_reml, ElfReml, ElfSpace, ElfStart};
use crate::fit::{LambdaInit, MgcvInit};
use crate::inner::LinearSolver;
use crate::outer::MgcvNewton;
use crate::traits::{CoordsKind, ScoreDerivatives};

use super::QgamVersion;

/// The calibration loss over `θ = [log σ]`, everything in the units of
/// `y_std = y / y_scale` ([`QgamUnits`](super::QgamUnits)): the fits, the
/// loss (a function of ratios of variances, the same in any units), and σ
/// itself, so that Brent's tolerance `√ε·|log σ| + tol` sees those units too.
pub(crate) struct CalFastLoss<'a> {
    pub prep: &'a PreparedDesign,
    pub space: &'a ElfSpace,
    pub moments: &'a DesignMoments,
    pub y_std: Array1<f64>,
    /// Prior weights: on the ELF fits and the scores, as qgam's `gam()` calls.
    pub prior_weights: Option<Array1<f64>>,
    pub tau: f64,
    /// The ELF loss smoothness `co`.
    pub co: f64,
    /// The starting coefficients of a cold fit; its smoothing parameters are
    /// mgcv's `initial.spg` at that fit's σ.
    pub beta0: Array1<f64>,
    pub version: QgamVersion,
    /// Every evaluation so far: `log σ`, its loss, and where its fit ended.
    pub evaluations: RefCell<Vec<(f64, f64, ElfStart)>>,
    /// Where the current search range's evaluations begin.
    pub range_start: Cell<usize>,
}

/// `E(xx')` and `E(x)E(x)'` over the rows of the design.
pub(crate) struct DesignMoments {
    exxt: Array2<f64>,
    exext: Array2<f64>,
}

impl DesignMoments {
    pub fn new(x: &Array2<f64>) -> Self {
        let x_mean = x.mean_axis(Axis(0)).expect("non-empty design");
        Self {
            exxt: x.t().dot(x) / x.nrows() as f64,
            exext: outer(&x_mean, &x_mean),
        }
    }
}

impl CalFastLoss<'_> {
    pub fn loss(&self, log_sigma: f64) -> ElfLoss {
        ElfLoss {
            tau: self.tau,
            sigma: log_sigma.exp(),
            lambda: self.co,
        }
    }

    fn prior_weight(&self, i: usize) -> f64 {
        self.prior_weights.as_ref().map_or(1.0, |w| w[i])
    }

    /// The end of the current range's evaluation nearest `log_sigma`, if any.
    fn nearest_end(&self, log_sigma: f64) -> Option<ElfStart> {
        let evals = self.evaluations.borrow();
        evals[self.range_start.get()..]
            .iter()
            .min_by(|a, b| (a.0 - log_sigma).abs().total_cmp(&(b.0 - log_sigma).abs()))
            .map(|e| ElfStart {
                rho: e.2.rho.clone(),
                beta: e.2.beta.clone(),
            })
    }

    /// A cold start at `log_sigma`, as `gam()` without `in.out` makes it:
    /// `beta0`, and mgcv's `initial.spg` smoothing parameters, `initial.sp`
    /// on `√w·X` with `w` the ELF working weight `wtᵢ·s(1−s)/(λσ)` at
    /// `mustart`, `wtᵢ` the prior weight.
    /// qgam 2.0.0 passes `mustart = X·beta0`; 1.3.4 passes only the
    /// coefficients, so `mustart` is `elf`'s own, the τ-quantile of `y`.
    pub fn cold_start(&self, log_sigma: f64) -> ElfStart {
        let loss = self.loss(log_sigma);
        let mu = match self.version {
            QgamVersion::V2_0_0 => self.prep.x_design.dot(&self.beta0),
            QgamVersion::V1_3_4 => Array1::from_elem(
                self.y_std.len(),
                super::quantile_type7(self.y_std.clone(), self.tau),
            ),
        };
        let w = Array1::from_shape_fn(mu.len(), |i| {
            let s = 1.0 / (1.0 + (-(self.y_std[i] - mu[i]) / loss.lambda).exp());
            self.prior_weight(i) * s * (1.0 - s) / (loss.lambda * loss.sigma)
        });
        let rho = MgcvInit { weights: Some(w) }.init(
            self.y_std.view(),
            &self.prep.x_design,
            &self.prep.s_list,
        );
        ElfStart {
            rho,
            beta: self.beta0.clone(),
        }
    }

    /// The fit runs mgcv's own outer iteration: on a REML plateau the answer
    /// is where mgcv's convergence test stops, not an optimum. Its tolerances
    /// see the REML of `y_std`, as mgcv's would given that data.
    fn fit_from<S: LinearSolver>(&self, log_sigma: f64, start: ElfStart) -> Result<ElfReml<S>> {
        let outer = MgcvNewton::default();
        let w = self.prior_weights.as_ref().map(|w| w.view());
        elf_reml::<S, _>(
            self.prep,
            self.space,
            self.y_std.view(),
            w,
            self.loss(log_sigma),
            start,
            &outer,
        )
    }

    /// The ELF REML fit at `log_sigma`, started where qgam's `.brent`
    /// starts it: from the end of the current range's nearest evaluation, or
    /// cold for the range's first. The fit depends on its start (on a REML
    /// plateau mgcv's test stops early), so the loss does too, as qgam's.
    pub fn fit<S: LinearSolver>(&self, log_sigma: f64) -> Result<ElfReml<S>> {
        let start = self
            .nearest_end(log_sigma)
            .unwrap_or_else(|| self.cold_start(log_sigma));
        self.fit_from(log_sigma, start)
    }

    /// The fit `qgam()` returns at the chosen `log_sigma`: 2.0.0 refits from
    /// the end of the lowest-loss evaluation; 1.3.4 (and either release
    /// given `lsig`) fits cold.
    pub fn final_fit<S: LinearSolver>(&self, log_sigma: f64) -> Result<ElfReml<S>> {
        let best = match self.version {
            QgamVersion::V2_0_0 => {
                let evals = self.evaluations.borrow();
                evals
                    .iter()
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|e| ElfStart {
                        rho: e.2.rho.clone(),
                        beta: e.2.beta.clone(),
                    })
            }
            QgamVersion::V1_3_4 => None,
        };
        self.fit_from(
            log_sigma,
            best.unwrap_or_else(|| self.cold_start(log_sigma)),
        )
    }
}

impl ScoreDerivatives for CalFastLoss<'_> {
    fn dim(&self) -> usize {
        1
    }

    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }

    fn value(&self, theta: &Array1<f64>) -> Result<f64> {
        let log_sigma = theta[0];
        let reml = self.fit::<crate::inner::CholeskySolver>(log_sigma)?;
        let loss = self.loss(log_sigma);
        let w = self.prior_weights.as_ref().map(|w| w.view());
        let value = sandwich_loss(
            self.prep,
            self.moments,
            self.y_std.view(),
            w,
            &loss,
            &reml,
            self.version,
        )?;
        let end = ElfStart {
            rho: reml.outer.theta.clone(),
            beta: reml.beta(),
        };
        self.evaluations.borrow_mut().push((log_sigma, value, end));
        Ok(value)
    }

    fn begin_range(&self) {
        self.range_start.set(self.evaluations.borrow().len());
    }

    fn value_and_grad(&self, _: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        Err(no_derivatives())
    }

    fn value_grad_hess(&self, _: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        Err(no_derivatives())
    }
}

fn no_derivatives() -> GamrsError {
    GamrsError::InvalidParameter(
        "the qgam calibration loss has no derivatives: minimise it with a derivative-free solver"
            .into(),
    )
}

/// qgam's `.sandwichLoss` with the `.biasedCov` mixture, at one ELF fit.
/// Prior weights enter as qgam's `.llkGrads` takes them, in the scores (and
/// the fit's working weights); every mean and covariance is still over all
/// `n` rows, zero weights included, and the design moments are unweighted.
fn sandwich_loss<S: LinearSolver>(
    prep: &PreparedDesign,
    moments: &DesignMoments,
    y: ndarray::ArrayView1<f64>,
    prior_weights: Option<ndarray::ArrayView1<f64>>,
    loss: &ElfLoss,
    reml: &ElfReml<S>,
    version: QgamVersion,
) -> Result<f64> {
    let x: &Array2<f64> = &prep.x_design;
    let (n, p) = x.dim();
    let nf = n as f64;
    let fit = &reml.fit;
    // Model-matrix rank: aliased columns are fitted as zero with zero variance.
    let rank = p
        - (0..p)
            .filter(|&i| fit.beta[i] == 0.0 && fit.a_inv_ref()[[i, i]] == 0.0)
            .count();

    // Posterior variance of each fitted quantile.
    let var_post = row_quadratic(x, &reml.a_inv());

    // Score of each observation's log-likelihood wrt η (identity link):
    // wtᵢ·(F(y; μ, co) − 1 + τ)/σ with F the logistic CDF.
    let l1: Array1<f64> = Array1::from_shape_fn(n, |i| {
        let s = 1.0 / (1.0 + (-(y[i] - fit.mu[i]) / loss.lambda).exp());
        prior_weights.map_or(1.0, |w| w[i]) * (s - 1.0 + loss.tau) / loss.sigma
    });

    // cov(l1ᵢ·xᵢ) two ways: empirically, and assuming l1 independent of x;
    // mixed by how many effective observations the scores carry.
    let ess =
        l1.iter().map(|v| v.abs()).sum::<f64>().powi(2) / l1.iter().map(|v| v * v).sum::<f64>();
    let alpha = (ess / (p * p) as f64).min(1.0);
    let DesignMoments { exxt, exext } = moments;
    let (l1_mean, l1_sq) = (
        l1.mean().unwrap_or(0.0),
        l1.mapv(|v| v * v).mean().unwrap_or(0.0),
    );
    let v_indep = exxt * l1_sq - exext * (l1_mean * l1_mean);
    let grads = x * &l1.view().insert_axis(Axis(1));
    let g_mean = grads.mean_axis(Axis(0)).expect("non-empty design");
    let centred = &grads - &g_mean.view().insert_axis(Axis(0));
    let v_emp = centred.t().dot(&centred) / (nf - 1.0);
    let v_score = (v_emp * alpha + v_indep * (1.0 - alpha)) * nf;

    // Observed information and penalty, then the sandwich precision.
    let ofi = prep.x_design.split().xtwx(fit.working_weights.view());
    let penalty = combined_s(&prep.s_list, &reml.outer.theta, p);
    let var_sand = match version {
        QgamVersion::V2_0_0 => {
            let i_v = invert_psdef(&v_score, rank)?;
            let i_s = ofi.dot(&i_v).dot(&ofi) + penalty;
            row_quadratic(x, &invert_psdef(&i_s, rank)?)
        }
        // 1.3.4: eigen pseudo-inverse of V at a machine-epsilon cut, without
        // scaling or rank cap, then iS inverted through its Cholesky factor.
        QgamVersion::V1_3_4 => {
            let i_v = pinv_eps(&v_score)?;
            let i_s = ofi.dot(&i_v).dot(&ofi) + penalty;
            let vs = i_s.invc().map_err(|e| {
                GamrsError::InvalidParameter(format!(
                    "qgam 1.3.4 calibration: sandwich precision not positive definite ({e})"
                ))
            })?;
            row_quadratic(x, &vs)
        }
    };

    let (mut total, mut count) = (0.0, 0usize);
    for (&vp, &vs) in var_post.iter().zip(var_sand.iter()) {
        if vp == 0.0 && vs == 0.0 {
            continue;
        }
        total += (vs / vp + (vp / vs).ln()).sqrt();
        count += 1;
    }
    Ok(total / count as f64)
}

/// qgam's `.invert_psdef_matrix`: pseudo-inverse of a PSD matrix of rank at
/// most `rank` after unit-diagonal scaling, dropping eigenvalues below 1e-6
/// of the largest.
fn invert_psdef(s: &Array2<f64>, rank: usize) -> Result<Array2<f64>> {
    let d: Array1<f64> = s.diag().mapv(|v| v.powf(-0.5));
    let scaled = s * &outer(&d, &d);
    let (vals, vecs) = scaled
        .eigh(UPLO::Lower)
        .map_err(|e| GamrsError::Linalg(format!("calibration eigen-decomposition: {e}")))?;
    // eigh sorts ascending; keep the largest.
    let top = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let keep = vals.iter().filter(|&&v| v > top * 1e-6).count().min(rank);
    let p = s.nrows();
    let mut q = Array2::<f64>::zeros((keep, p));
    for (k, j) in (p - keep..p).rev().enumerate() {
        let scale = vals[j].sqrt();
        for c in 0..p {
            q[[k, c]] = vecs[[c, j]] / scale * d[c];
        }
    }
    Ok(q.t().dot(&q))
}

/// qgam 1.3.4's pseudo-inverse of the score covariance: eigenvectors with
/// eigenvalue above `ε·max`, no scaling.
fn pinv_eps(v: &Array2<f64>) -> Result<Array2<f64>> {
    let (vals, vecs) = v
        .eigh(UPLO::Lower)
        .map_err(|e| GamrsError::Linalg(format!("calibration eigen-decomposition: {e}")))?;
    let top = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let p = v.nrows();
    let mut out = Array2::<f64>::zeros((p, p));
    for j in (0..p).filter(|&j| vals[j] > top * f64::EPSILON) {
        let u = vecs.column(j);
        out += &(outer(&u.to_owned(), &u.to_owned()) / vals[j]);
    }
    Ok(out)
}

/// `diag(X M X')`.
fn row_quadratic(x: &Array2<f64>, m: &Array2<f64>) -> Array1<f64> {
    (x.dot(m) * x).sum_axis(Axis(1))
}

fn outer(a: &Array1<f64>, b: &Array1<f64>) -> Array2<f64> {
    Array2::from_shape_fn((a.len(), b.len()), |(i, j)| a[i] * b[j])
}
