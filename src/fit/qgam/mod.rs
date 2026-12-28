//! qgam's quantile GAM (`qgam::qgam` with its defaults): the ELF fit with
//! its learning rate σ chosen by `tuneLearnFast`'s `calFast` calibration
//! (Fasiolo et al. 2021), following qgam 2.0.0.
//!
//! 1. A Gaussian pilot ([`pilot`]; GCV, as `mgcv::gam`'s default) gives the residual variance σ̂² and the
//!    degrees of freedom that set the loss smoothness `err` ([`err`]).
//! 2. `co = err·√(2πσ̂²)/(2 log 2)`; log σ starts at the variance-matched
//!    median-Laplace value `log √(σ̂²/8)`.
//! 3. [`BracketedBrent`] minimises the calibration loss over log σ
//!    ([`calibration`]); if a fit fails, `err` doubles up to 0.2, as qgam.
//!    Each ELF fit starts where qgam's `.brent` starts it (from the nearest
//!    fit of the current bracket, cold for its first) and runs mgcv's own
//!    outer iteration ([`MgcvNewton`](crate::outer::MgcvNewton)); the GCV
//!    pilot runs mgcv's `magic` ([`Magic`](crate::outer::Magic)). On a REML
//!    plateau the fit is where mgcv's test stops it, so the loss, and the σ it
//!    picks, depend on both.
//! 4. The final fit is the ELF REML fit at the chosen σ, warm-started from
//!    the lowest-loss evaluation. A given `log_sigma` skips 1–3.
//!
//! Every fit sees `y / sd(y)` by default ([`QgamUnits::Standardized`]; the
//! prior-weighted sd under weights), so the path is equivariant in `y`;
//! [`QgamUnits::Raw`] lets mgcv's tolerances see `y` as given, as qgam does,
//! and is not.
//!
//! Prior weights ([`fit_quantile_qgam_weighted`]) follow qgam's
//! `argGam = list(weights = w)`, which weights only some of the steps.
//!
//! [`QgamPilot::Reml`] is qgam's `argGam = list(method = "REML")`. Deliberate
//! difference from qgam: the SHASH fit inside `err` is solved to convergence
//! (see [`err`]).
//!
//! [`QgamVersion::V1_3_4`] follows qgam 1.3.4 instead, where it differs: the
//! starting coefficients (the pilot's intercept moved by the empirical
//! τ-quantile of its residuals), `err`'s degrees of freedom (no intercept),
//! the sandwich loss's inverses, and a cold final fit.

mod calibration;
pub(crate) mod err;
pub mod pilot;

pub use pilot::QgamPilot;

use std::cell::{Cell, RefCell};

use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::design::{DesignStrategy, Predictor, PreparedDesign};
use crate::error::{GamrsError, Result};
use crate::fit::quantile::{check_tau, elf_fitted_gam, ElfSpace};
use crate::fit::FittedGam;
use crate::inner::CholeskySolver;
use crate::input::{check_response, check_size};
use crate::outer::BracketedBrent;
use crate::special::qnorm;
use crate::traits::OuterSolver;

use calibration::{CalFastLoss, DesignMoments};

/// What the calibration chose, in the units of `y`.
#[derive(Clone, Debug)]
pub struct QgamCalibration {
    /// The chosen log learning rate (qgam's `lsig`).
    pub log_sigma: f64,
    /// The loss smoothness used (qgam's `err`), after any raise.
    pub err: f64,
    /// The ELF loss scale `co = err·√(2πσ̂²)/(2 log 2)`.
    pub co: f64,
    /// Every loss evaluation: `(log σ, loss)`, in order.
    pub evaluations: Vec<(f64, f64)>,
}

/// Which qgam release to follow where their calibrations differ.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QgamVersion {
    /// qgam 2.0.0 (the default).
    #[default]
    V2_0_0,
    /// qgam 1.3.4.
    V1_3_4,
}

impl std::str::FromStr for QgamVersion {
    type Err = GamrsError;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "2.0.0" => Ok(Self::V2_0_0),
            "1.3.4" => Ok(Self::V1_3_4),
            other => Err(GamrsError::InvalidParameter(format!(
                "qgam version must be \"2.0.0\" or \"1.3.4\"; got {other:?}"
            ))),
        }
    }
}

/// The units of `y` that mgcv's tolerances see. They are not scale-free
/// (`newton`'s are relative to the REML score, which moves by `(n − Mp)·ln c`
/// when `y` is scaled by `c`; `magic`'s are absolute in the GCV score, which
/// scales by `c²`), so on a flat criterion where a search stops, and with it
/// the fit, depends on them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QgamUnits {
    /// `y / sd(y)`, as qgam would see standardised data (the default): the
    /// fit is equivariant in `y`; fitting `c·y` scales the curve by `c` and
    /// shifts log σ by `ln c`.
    #[default]
    Standardized,
    /// `y` as given, as qgam sees it: reproduces qgam's fit on this `y`, and
    /// so its dependence on the units of `y`. NOT scale-invariant.
    Raw,
}

impl QgamUnits {
    /// The scale the fits divide `y` by: the (prior-weighted) sd of `y`.
    fn y_scale(self, y: ArrayView1<f64>, prior_weights: Option<ArrayView1<f64>>) -> f64 {
        match self {
            Self::Standardized => crate::fit::quantile::response_scale(y, prior_weights),
            Self::Raw => 1.0,
        }
    }
}

impl std::str::FromStr for QgamUnits {
    type Err = GamrsError;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "standardized" => Ok(Self::Standardized),
            "raw" => Ok(Self::Raw),
            other => Err(GamrsError::InvalidParameter(format!(
                "qgam units must be \"standardized\" or \"raw\"; got {other:?}"
            ))),
        }
    }
}

/// The choices `qgam()` takes that change the calibration.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QgamOpts {
    pub version: QgamVersion,
    pub pilot: QgamPilot,
    pub units: QgamUnits,
    /// qgam's `lsig`: fit at this log learning rate (in the units of `y`)
    /// instead of calibrating it.
    pub log_sigma: Option<f64>,
}

/// qgam's largest `err`: past it qgam gives up.
const ERR_MAX: f64 = 0.2;

/// A pilot whose residual sd is below this fraction of `y`'s size fits `y`
/// exactly: what is left is rounding error, which has no spread to calibrate
/// to, and every quantile is the pilot's curve. qgam stops with an error.
const EXACT_FIT: f64 = 1e-10;
/// The loss smoothness `err` of an exact fit.
const EXACT_FIT_ERR: f64 = 0.05;

/// Fit the `tau` quantile with σ calibrated as qgam 2.0.0's `tuneLearnFast`
/// does, with `qgam()`'s defaults.
pub fn fit_quantile_qgam<D: DesignStrategy>(
    design: &D,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    tau: f64,
) -> Result<(FittedGam, QgamCalibration)> {
    fit_quantile_qgam_with(design, x, y, tau, QgamOpts::default())
}

/// [`fit_quantile_qgam`] with the given qgam release and pilot.
pub fn fit_quantile_qgam_with<D: DesignStrategy>(
    design: &D,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    tau: f64,
    opts: QgamOpts,
) -> Result<(FittedGam, QgamCalibration)> {
    fit_quantile_qgam_weighted(design, x, y, None, tau, opts)
}

/// [`fit_quantile_qgam_with`] under prior weights, as `qgam()` given
/// `argGam = list(weights = w)`. qgam passes them to every `gam()` call: the
/// Gaussian pilot, the ELF fits (whose deviance each weight multiplies) and
/// so the per-observation scores of the calibration loss. It does not weight
/// the rest, and neither does this: `err`'s SHASH fit to the pilot's
/// standardised residuals, its sample size, the design moments `E(xx')` and
/// `E(x)E(x)'` of the loss, and 1.3.4's empirical residual quantile in the
/// starting coefficients.
pub fn fit_quantile_qgam_weighted<D: DesignStrategy>(
    design: &D,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    prior_weights: Option<ArrayView1<f64>>,
    tau: f64,
    opts: QgamOpts,
) -> Result<(FittedGam, QgamCalibration)> {
    let QgamOpts {
        version,
        pilot,
        units,
        log_sigma: fixed,
    } = opts;
    check_tau(tau)?;
    check_response(x.nrows(), y, prior_weights)?;
    let prep = design.prepare(x)?;
    check_size(x.nrows(), prep.x_design.ncols(), prep.mp)?;
    // The ELF fits below do not impose shape constraints.
    if prep.constraints.is_some() {
        return Err(crate::fit::canonical::shape_constraints_unsupported(
            "ElfLoss",
        ));
    }
    // Every fit, and so every tolerance and Brent's on log σ, sees y / y_scale.
    let y_scale = units.y_scale(y, prior_weights);
    let pilot = pilot::fit_pilot(pilot, design, &prep, x, y, prior_weights, y_scale)?;
    let n = y.len();
    let y_size = y.iter().fold(y_scale, |m, v| m.max(v.abs()));
    let sd_floor = EXACT_FIT * y_size;
    let exact = pilot.scale.sqrt() <= sd_floor;
    let var_hat = pilot.scale.max(sd_floor * sd_floor);
    let mu_pilot = prep.x_design.dot(&pilot.beta);
    let r: Array1<f64> = (&y - &mu_pilot) / var_hat.sqrt();
    // 2.0.0 counts the intercept among the parametric degrees of freedom.
    let intercept = match version {
        QgamVersion::V2_0_0 => 0.0,
        QgamVersion::V1_3_4 => 1.0,
    };
    let d = parametric_df(&prep) - intercept + pilot.edf_per_term.sum();
    let mut err = if exact {
        EXACT_FIT_ERR
    } else {
        err::err_param(r.view(), d, tau)?
    };

    // On y / y_scale log σ is lower by ln y_scale.
    let ln_scale = y_scale.ln();
    // The pilot moved to the τ-quantile: of a Gaussian (2.0.0) or of the
    // pilot's residuals (1.3.4, R's default `quantile`).
    let mut beta0 = &pilot.beta / y_scale;
    beta0[0] += match version {
        _ if exact => 0.0,
        QgamVersion::V2_0_0 => var_hat.sqrt() * qnorm(tau),
        QgamVersion::V1_3_4 => quantile_type7(&y - &mu_pilot, tau),
    } / y_scale;
    let log_sigma0 = (var_hat / 8.0).sqrt().ln();
    let fixed = fixed.or(exact.then_some(log_sigma0));

    let space = ElfSpace::new(&prep)?;
    let moments = DesignMoments::new(&prep.x_design);
    loop {
        let co =
            err * (2.0 * std::f64::consts::PI * var_hat).sqrt() / (2.0 * std::f64::consts::LN_2);
        let score = CalFastLoss {
            prep: &prep,
            space: &space,
            moments: &moments,
            y_std: y.mapv(|v| v / y_scale),
            prior_weights: prior_weights.map(|w| w.to_owned()),
            tau,
            co: co / y_scale,
            beta0: beta0.clone(),
            version,
            evaluations: RefCell::new(Vec::new()),
            range_start: Cell::new(0),
        };
        let chosen = match fixed {
            Some(ls) => Ok(ls - ln_scale),
            None => BracketedBrent::default()
                .minimize(&score, Array1::from_elem(1, log_sigma0 - ln_scale))
                .map(|o| o.theta[0]),
        };
        let found = chosen.and_then(|ls| Ok((ls, score.final_fit::<CholeskySolver>(ls)?)));
        match found {
            Ok((log_sigma_std, reml)) => {
                let sigma = score.loss(log_sigma_std).sigma;
                let evaluations = score
                    .evaluations
                    .into_inner()
                    .into_iter()
                    .map(|e| (e.0 + ln_scale, e.1))
                    .collect();
                // A fixed log σ is returned as given, not round-tripped.
                let log_sigma = fixed.unwrap_or(log_sigma_std + ln_scale);
                let calibration = QgamCalibration {
                    log_sigma,
                    err,
                    co,
                    evaluations,
                };
                return Ok((elf_fitted_gam(prep, n, reml, sigma, y_scale), calibration));
            }
            Err(e) if is_fit_failure(&e) && err < ERR_MAX => err = (2.0 * err).min(ERR_MAX),
            Err(e) => return Err(e),
        }
    }
}

/// A failed ELF fit, after which qgam retries with a smoother loss.
fn is_fit_failure(e: &GamrsError) -> bool {
    matches!(
        e,
        GamrsError::SingularSystem(_) | GamrsError::NotConverged { .. } | GamrsError::Linalg(_)
    )
}

/// mgcv's parametric degrees of freedom: the intercept plus every column of
/// a term no penalty touches (a smooth's unpenalised null space belongs to
/// the smooth, whose edf already counts it).
fn parametric_df(prep: &PreparedDesign) -> f64 {
    let penalised = |c: usize| {
        prep.s_list
            .iter()
            .any(|s| s.row(c).iter().any(|&v| v != 0.0))
    };
    match &prep.predictor {
        Predictor::Additive(ap) => {
            1.0 + ap
                .term_col_ranges
                .iter()
                .filter(|&&(a, b)| !(a..b).any(penalised))
                .map(|&(a, b)| (b - a) as f64)
                .sum::<f64>()
        }
        _ => 1.0,
    }
}

/// R's default (type 7) sample quantile.
fn quantile_type7(mut v: Array1<f64>, p: f64) -> f64 {
    let s = v.as_slice_mut().expect("contiguous");
    s.sort_by(f64::total_cmp);
    let h = (s.len() - 1) as f64 * p;
    let (lo, frac) = (h.floor() as usize, h - h.floor());
    let hi = (lo + 1).min(s.len() - 1);
    s[lo] + frac * (s[hi] - s[lo])
}
