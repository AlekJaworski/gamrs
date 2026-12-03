//! qgam's quantile GAM (`qgam::qgam` with its defaults): the ELF fit with
//! its learning rate σ chosen by `tuneLearnFast`'s `calFast` calibration
//! (Fasiolo et al. 2021), following qgam 2.0.0.
//!
//! 1. A Gaussian pilot (REML) gives the residual variance σ̂² and the
//!    degrees of freedom that set the loss smoothness `err` ([`err`]).
//! 2. `co = err·√(2πσ̂²)/(2 log 2)`; log σ starts at the variance-matched
//!    median-Laplace value `log √(σ̂²/8)`.
//! 3. [`BracketedBrent`] minimises the calibration loss over log σ
//!    ([`calibration`]); if a fit fails, `err` doubles up to 0.2, as qgam.
//! 4. The final fit is the ELF REML fit at the chosen σ.
//!
//! Deliberate differences from qgam: the pilot is REML where qgam uses
//! mgcv's default (GCV.Cp) unless `method = "REML"` is passed; the SHASH
//! fit inside `err` is solved to convergence (see [`err`]).

mod calibration;
pub(crate) mod err;

use std::cell::RefCell;

use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::design::{DesignStrategy, PreparedDesign, Predictor};
use crate::error::{GamrsError, Result};
use crate::family::{gaussian_identity, Gaussian};
use crate::fit::canonical::FamilyFit;
use crate::fit::quantile::{check_tau, elf_fitted_gam, ElfStart};
use crate::fit::FittedGam;
use crate::inner::CholeskySolver;
use crate::outer::BracketedBrent;
use crate::special::qnorm;
use crate::traits::OuterSolver;

use calibration::CalFastLoss;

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

/// qgam's largest `err`: past it qgam gives up.
const ERR_MAX: f64 = 0.2;

/// Fit the `tau` quantile with σ calibrated as qgam's `tuneLearnFast` does.
pub fn fit_quantile_qgam<D: DesignStrategy>(
    design: &D,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    tau: f64,
) -> Result<(FittedGam, QgamCalibration)> {
    check_tau(tau)?;
    let pilot = <Gaussian as FamilyFit<_, _>>::fit_from_prep(
        gaussian_identity(),
        design.prepare(x)?,
        x,
        y,
        None,
    )?;
    let prep = design.prepare(x)?;
    let n = y.len();
    let var_hat = pilot.scale;
    let mu_pilot = prep.x_design.dot(&pilot.beta);
    let r: Array1<f64> = (&y - &mu_pilot) / var_hat.sqrt();
    let d = parametric_df(&prep) + pilot.edf_per_term.sum();
    let mut err = err::err_param(r.view(), d, tau)?;

    // qgam 2.0.0's start: the pilot moved to the Gaussian τ-quantile.
    let y_scale = crate::fit::quantile::response_scale(y);
    let mut beta0 = &pilot.beta / y_scale;
    beta0[0] += var_hat.sqrt() * qnorm(tau) / y_scale;
    let log_sigma0 = (var_hat / 8.0).sqrt().ln();

    loop {
        let co = err * (2.0 * std::f64::consts::PI * var_hat).sqrt() / (2.0 * std::f64::consts::LN_2);
        let score = CalFastLoss {
            prep: &prep,
            y_std: y.mapv(|v| v / y_scale),
            y_scale,
            tau,
            co,
            start: ElfStart {
                rho: Array1::zeros(prep.s_list.len()),
                beta: beta0.clone(),
            },
            evaluations: RefCell::new(Vec::new()),
        };
        let found = BracketedBrent::default()
            .minimize(&score, Array1::from_elem(1, log_sigma0))
            .and_then(|o| Ok((o.theta[0], score.fit::<CholeskySolver>(o.theta[0])?)));
        match found {
            Ok((log_sigma, reml)) => {
                let sigma = score.loss(log_sigma).sigma;
                let evaluations = score.evaluations.into_inner().into_iter().map(|e| (e.0, e.1)).collect();
                let calibration = QgamCalibration { log_sigma, err, co, evaluations };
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
    let penalised = |c: usize| prep.s_list.iter().any(|s| s.row(c).iter().any(|&v| v != 0.0));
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
