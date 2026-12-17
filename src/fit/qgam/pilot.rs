//! qgam's Gaussian pilot: the fit whose residual variance and degrees of
//! freedom set the loss smoothness and the starting coefficients.
//!
//! qgam passes `argGam` to `mgcv::gam`, whose default `method = "GCV.Cp"`
//! chooses the smoothing parameters of a Gaussian fit by GCV. GCV is not a
//! REML/LAML criterion and lives here only because qgam's calibration reads
//! this fit; no other gamrs fit uses it.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use ndarray_linalg::InverseC;

use crate::design::{shared_coef_groups, DesignStrategy, PreparedDesign};
use crate::error::{GamrsError, Result};
use crate::fit::gaussian::fit_gaussian_from_prep_with;
use crate::fit::{LambdaInit, MgcvInit};
use crate::inner::CholeskySolver;
use crate::outer::{Magic, MgcvNewton};
use crate::traits::{CoordsKind, OuterSolver, ScoreDerivatives};

/// How the Gaussian pilot chooses its smoothing parameters (qgam's
/// `argGam = list(method = ...)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QgamPilot {
    /// mgcv's default for a Gaussian fit, `"GCV.Cp"`: GCV, as `qgam()` does
    /// unless told otherwise.
    #[default]
    Gcv,
    /// `"REML"`.
    Reml,
}

impl std::str::FromStr for QgamPilot {
    type Err = GamrsError;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "GCV.Cp" => Ok(Self::Gcv),
            "REML" => Ok(Self::Reml),
            other => Err(GamrsError::InvalidParameter(format!(
                "qgam pilot method must be \"GCV.Cp\" or \"REML\"; got {other:?}"
            ))),
        }
    }
}

/// What the calibration reads off the pilot, in the units of `y`.
pub(crate) struct Pilot {
    /// Coefficients in the prepared design's columns.
    pub beta: Array1<f64>,
    /// mgcv's `sig2`.
    pub scale: f64,
    /// mgcv's per-smooth edf (one entry per group of shared coefficients).
    pub edf_per_term: Array1<f64>,
}

/// The pilot is fitted on `y / y_scale` ([`QgamUnits`](super::QgamUnits)),
/// the units mgcv's absolute and score-relative tolerances see, and with them
/// where a search on a flat criterion stops; its coefficients and scale are
/// then put back in the units of `y`. Prior weights weight it as `gam()`'s.
pub(crate) fn fit_pilot<D: DesignStrategy>(
    method: QgamPilot,
    design: &D,
    prep: &PreparedDesign,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    prior_weights: Option<ArrayView1<f64>>,
    y_scale: f64,
) -> Result<Pilot> {
    let y_std = y.mapv(|v| v / y_scale);
    let std = match method {
        // mgcv's own outer iteration, as for the ELF fits: a smooth heading
        // to λ = ∞ stops where mgcv's test stops it, and its edf sets `err`.
        QgamPilot::Reml => {
            let outer = MgcvNewton::default();
            let f = crate::fit::fit_identifiable(design.prepare(x)?, None, |p| {
                fit_gaussian_from_prep_with::<CholeskySolver, _>(
                    p,
                    x,
                    y_std.view(),
                    prior_weights,
                    Some(&outer),
                )
            })?;
            Pilot {
                beta: f.beta,
                scale: f.scale,
                edf_per_term: f.edf_per_term,
            }
        }
        QgamPilot::Gcv => gcv_pilot(prep, y_std.view(), prior_weights)?,
    };
    Ok(Pilot {
        beta: std.beta * y_scale,
        scale: std.scale * y_scale * y_scale,
        edf_per_term: std.edf_per_term,
    })
}

/// The GCV fit, with mgcv's `magic` search.
fn gcv_pilot<'a>(
    prep: &'a PreparedDesign,
    y: ArrayView1<'a, f64>,
    prior_weights: Option<ArrayView1<f64>>,
) -> Result<Pilot> {
    let score = GaussianGcv::weighted(&prep.x_design, y, prior_weights, &prep.s_list);
    let weights = prior_weights.map(|w| w.to_owned());
    let rho0 = MgcvInit { weights }.init(y, &prep.x_design, &prep.s_list);
    let outer = Magic::default().minimize(&score, rho0)?;
    let at = score.solve(&outer.theta)?;
    let groups = shared_coef_groups(&prep.s_list, &vec![0; prep.s_list.len()]);
    let edf_per_term = groups
        .iter()
        .map(|g| {
            let pen: f64 = g.penalties.iter().map(|&j| at.trace_b_sj(j)).sum();
            g.coefs.len() as f64 - pen
        })
        .collect();
    Ok(Pilot {
        beta: at.beta,
        scale: at.dev / (score.n - at.tau),
        edf_per_term,
    })
}

/// mgcv's GCV score of a Gaussian identity fit, `V(ρ) = n·D/(n − τ)²` with
/// `D = ‖y − Xβ̂‖²`, `τ = tr(A⁻¹X'X)`, `A = X'X + Σⱼ e^{ρⱼ}Sⱼ`
/// (`gam.fit3`'s `GCV`, `GCV1`, `GCV2` with `gamma = 1`). Under prior
/// weights `W`, as `gam.fit`'s call to `magic`: `D = Σ wᵢ(yᵢ − xᵢ'β̂)²`,
/// `X'X` becomes `X'WX`, and `n` counts only the rows of non-zero weight.
pub struct GaussianGcv<'a> {
    x: &'a Array2<f64>,
    y: ArrayView1<'a, f64>,
    w: Option<Array1<f64>>,
    xtx: Array2<f64>,
    xty: Array1<f64>,
    s_list: &'a [Array2<f64>],
    n: f64,
}

/// The fit at one ρ, with what the derivatives reuse.
struct GcvAt {
    beta: Array1<f64>,
    dev: f64,
    tau: f64,
    /// `A⁻¹`.
    b: Array2<f64>,
    /// `λⱼSⱼ`.
    s_lam: Vec<Array2<f64>>,
}

impl GcvAt {
    /// `tr(A⁻¹λⱼSⱼ)`.
    fn trace_b_sj(&self, j: usize) -> f64 {
        (&self.b * &self.s_lam[j]).sum()
    }
}

impl<'a> GaussianGcv<'a> {
    pub fn new(x: &'a Array2<f64>, y: ArrayView1<'a, f64>, s_list: &'a [Array2<f64>]) -> Self {
        Self::weighted(x, y, None, s_list)
    }

    pub fn weighted(
        x: &'a Array2<f64>,
        y: ArrayView1<'a, f64>,
        w: Option<ArrayView1<f64>>,
        s_list: &'a [Array2<f64>],
    ) -> Self {
        let (xtx, xty, n) = match w {
            Some(w) => {
                let wx = x * &w.insert_axis(ndarray::Axis(1));
                (
                    wx.t().dot(x),
                    wx.t().dot(&y),
                    w.iter().filter(|&&v| v != 0.0).count(),
                )
            }
            None => (x.t().dot(x), x.t().dot(&y), y.len()),
        };
        Self {
            x,
            y,
            w: w.map(|w| w.to_owned()),
            xtx,
            xty,
            s_list,
            n: n as f64,
        }
    }

    fn solve(&self, rho: &Array1<f64>) -> Result<GcvAt> {
        let s_lam: Vec<Array2<f64>> = self
            .s_list
            .iter()
            .zip(rho)
            .map(|(s, &r)| s * r.exp())
            .collect();
        let mut a = self.xtx.clone();
        for s in &s_lam {
            a += s;
        }
        let b = a.invc().map_err(|e| {
            GamrsError::SingularSystem(format!("GCV pilot: X'X + S not positive definite ({e})"))
        })?;
        let beta = b.dot(&self.xty);
        let r = &self.y - &self.x.dot(&beta);
        let dev = match &self.w {
            Some(w) => (&r * w).dot(&r),
            None => r.dot(&r),
        };
        let tau = (&b * &self.xtx).sum();
        Ok(GcvAt {
            beta,
            dev,
            tau,
            b,
            s_lam,
        })
    }

    fn eval(&self, rho: &Array1<f64>, order: usize) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let at = self.solve(rho)?;
        let (n, m) = (self.n, rho.len());
        let delta = n - at.tau;
        if delta <= 0.0 {
            return Err(GamrsError::InvalidParameter(format!(
                "GCV pilot: edf {} reaches n = {n}",
                at.tau
            )));
        }
        let value = n * at.dev / (delta * delta);
        let (mut grad, mut hess) = (Array1::zeros(m), Array2::zeros((m, m)));
        if order == 0 {
            return Ok((value, grad, hess));
        }
        // Mⱼ = A⁻¹λⱼSⱼ, bⱼ = Mⱼβ̂ = −∂β̂/∂ρⱼ, G = A⁻¹X'WX; X'W(y − Xβ̂) = Sβ̂.
        let mm: Vec<Array2<f64>> = at.s_lam.iter().map(|s| at.b.dot(s)).collect();
        let bj: Vec<Array1<f64>> = mm.iter().map(|mj| mj.dot(&at.beta)).collect();
        let s_beta = at
            .s_lam
            .iter()
            .fold(Array1::zeros(at.beta.len()), |acc, s| acc + s.dot(&at.beta));
        let g = at.b.dot(&self.xtx);
        let tr = |p: &Array2<f64>, q: &Array2<f64>| (p * &q.t()).sum(); // tr(PQ)
        let mg: Vec<Array2<f64>> = mm.iter().map(|mj| mj.dot(&g)).collect();
        let d1: Array1<f64> = bj.iter().map(|b| 2.0 * s_beta.dot(b)).collect();
        let t1: Array1<f64> = mm.iter().map(|mj| -tr(mj, &g)).collect();
        let (d2, d3) = (delta * delta, delta * delta * delta);
        for j in 0..m {
            grad[j] = n * d1[j] / d2 + 2.0 * n * at.dev * t1[j] / d3;
        }
        if order == 1 {
            return Ok((value, grad, hess));
        }
        for j in 0..m {
            for k in j..m {
                let kron = if j == k { 1.0 } else { 0.0 };
                let dd = 2.0 * bj[k].dot(&self.xtx.dot(&bj[j]))
                    - 2.0 * s_beta.dot(&(mm[k].dot(&bj[j]) + mm[j].dot(&bj[k]) - kron * &bj[j]));
                let tt = tr(&mm[k], &mg[j]) + tr(&mm[j], &mg[k]) + kron * t1[j];
                let h = 2.0 * n * (t1[j] * d1[k] + t1[k] * d1[j]) / d3
                    + 6.0 * n * at.dev * t1[j] * t1[k] / (d2 * d2)
                    + n * dd / d2
                    + 2.0 * n * at.dev * tt / d3;
                hess[[j, k]] = h;
                hess[[k, j]] = h;
            }
        }
        Ok((value, grad, hess))
    }
}

impl ScoreDerivatives for GaussianGcv<'_> {
    fn dim(&self) -> usize {
        self.s_list.len()
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, theta: &Array1<f64>) -> Result<f64> {
        Ok(self.eval(theta, 0)?.0)
    }
    fn value_and_grad(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let (v, g, _) = self.eval(theta, 1)?;
        Ok((v, g))
    }
    fn value_grad_hess(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        self.eval(theta, 2)
    }
}
