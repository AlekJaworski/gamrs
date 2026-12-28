//! mgcv's `newton` outer optimiser (`gam.fit3.r`, mgcv 1.9), step for step.
//!
//! [`NewtonWithHalving`](super::NewtonWithHalving) is gamrs's own outer; this
//! one exists for fits whose answer is read off where mgcv stops rather than
//! off the optimum. On a REML plateau (λ → ∞ with the criterion still falling
//! slowly) every Newton step moves log λ by about one and the stopping point is
//! decided by mgcv's convergence test, so matching mgcv there means running its
//! iteration: qgam's calibration reads such fits.
//!
//! Ported as written, including its quirks: a failed halving search ends the
//! iteration (reported converged only if the gradient test holds there), and
//! when the Hessian is indefinite the steepest-descent point is taken over the
//! Newton one by score alone, even if neither improved.
//! `edge.correct` and the `lsp.max` reparametrisation are off in mgcv by default
//! and are not ported.

use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};

use super::step::mgcv_newton_direction;
use crate::error::Result;
use crate::traits::{OuterFit, OuterSolver, ScoreDerivatives, StopReason};

/// mgcv's `qerror.thresh`.
const QERROR_THRESH: f64 = 0.8;

/// mgcv's `newton(conv.tol = 1e-6, maxNstep = 5, maxSstep = 2, maxHalf = 30)`.
#[derive(Clone, Copy, Debug)]
pub struct MgcvNewton {
    pub conv_tol: f64,
    pub max_n_step: f64,
    pub max_s_step: f64,
    pub max_half: usize,
    pub max_iter: usize,
}

impl Default for MgcvNewton {
    fn default() -> Self {
        Self {
            conv_tol: 1e-6,
            max_n_step: 5.0,
            max_s_step: 2.0,
            max_half: 30,
            max_iter: 200,
        }
    }
}

/// The score and its derivatives at an accepted point.
struct At {
    lsp: Array1<f64>,
    score: f64,
    grad: Array1<f64>,
    hess: Array2<f64>,
}

impl MgcvNewton {
    fn score_scale<S: ScoreDerivatives>(score: &S, at: &At) -> f64 {
        score.mgcv_score_scale(&at.lsp, at.score)
    }

    /// The value at a trial point; a failed fit is an infinite score, which
    /// every acceptance test refuses (mgcv's `!is.finite(score1)`).
    fn value<S: ScoreDerivatives>(score: &S, lsp: &Array1<f64>) -> f64 {
        score
            .value(lsp)
            .ok()
            .filter(|v| v.is_finite())
            .unwrap_or(f64::INFINITY)
    }

    fn full<S: ScoreDerivatives>(score: &S, lsp: Array1<f64>) -> Result<At> {
        let (score, grad, hess) = score.value_grad_hess(&lsp)?;
        Ok(At {
            lsp,
            score,
            grad,
            hess,
        })
    }

    /// `|predicted − realised| / (max(|predicted|, |realised|) + score.scale·conv.tol)`.
    fn qerror(&self, ss: f64, at: &At, step: &Array1<f64>, change: f64) -> f64 {
        let pred = at.grad.dot(step) + 0.5 * step.dot(&at.hess.dot(step));
        (pred - change).abs() / (pred.abs().max(change.abs()) + ss * self.conv_tol)
    }

    /// mgcv's `indef`: an eigenvalue of the active Hessian below
    /// `−|d₁|·√ε` (`d₁` the largest), or for one axis below `−score.scale·√ε`.
    fn indefinite(&self, ss: f64, at: &At, active: &[usize]) -> bool {
        let k = active.len();
        let sub = Array2::from_shape_fn((k, k), |(r, c)| at.hess[[active[r], active[c]]]);
        let Ok((d, _)) = sub.eigh(UPLO::Lower) else {
            return true;
        };
        let tol = f64::EPSILON.sqrt();
        if k == 1 {
            return d[0] < -ss * tol;
        }
        let d1 = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max).abs();
        d.iter().any(|&v| -v > d1 * tol)
    }
}

impl OuterSolver for MgcvNewton {
    fn minimize<S: ScoreDerivatives>(&self, score: &S, theta0: Array1<f64>) -> Result<OuterFit> {
        if theta0.is_empty() {
            let value = score.value(&theta0)?;
            return Ok(OuterFit::nothing_to_search(theta0, value));
        }
        let ct = self.conv_tol;
        let mut at = Self::full(score, theta0)?;
        let mut old_score = at.score;
        let mut ss = Self::score_scale(score, &at);
        let mut uconv: Vec<bool> = at.grad.iter().map(|g| g.abs() > ss * ct).collect();
        if !uconv.iter().any(|&u| u) {
            uconv.iter_mut().for_each(|u| *u = true);
        }
        let mut converged = false;
        let mut step_failed = false;
        let mut iterations = 0;
        for i in 1..=self.max_iter {
            iterations = i;
            if !uconv.iter().any(|&u| u) {
                let imax = (0..at.grad.len())
                    .max_by(|&a, &b| at.grad[a].abs().total_cmp(&at.grad[b].abs()))
                    .unwrap_or(0);
                uconv[imax] = true;
            }
            let active: Vec<usize> = (0..uconv.len()).filter(|&j| uconv[j]).collect();
            let indef = self.indefinite(ss, &at, &active);
            let (mut nstep, pdef) = mgcv_newton_direction(&at.grad, &at.hess, &active);
            let gmax = at.grad.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
            let sstep = at.grad.mapv(|g| -g / gmax);
            let ms = nstep.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
            if ms > self.max_n_step {
                nstep *= self.max_n_step / ms;
            }
            let mut sd_unused = true;

            // The Newton trial; derivatives only if it can be accepted outright.
            let mut lsp1 = &at.lsp + &nstep;
            let trial = if pdef {
                Self::full(score, lsp1.clone()).ok()
            } else {
                None
            };
            let mut score1 = match &trial {
                Some(t) if t.score.is_finite() => t.score,
                Some(_) => f64::INFINITY,
                None if pdef => f64::INFINITY,
                None => Self::value(score, &lsp1),
            };
            let mut qerror = self.qerror(ss, &at, &nstep, score1 - at.score);
            let mut ii = 0;
            let mut score2 = f64::NAN;
            if score1.is_finite() && score1 < at.score && pdef && qerror < QERROR_THRESH {
                old_score = at.score;
                at = trial.expect("a pdef trial carries its derivatives");
            } else if !score1.is_finite() || score1 >= at.score || qerror >= QERROR_THRESH {
                let mut step = nstep.clone();
                while (!score1.is_finite() || score1 >= at.score || qerror >= QERROR_THRESH)
                    && ii < self.max_half
                {
                    if ii == 3 && i < 10 {
                        // Newton is not working: steepest descent at the same length.
                        let s_len = step.dot(&step).sqrt().min(self.max_s_step);
                        step = &sstep * (s_len / sstep.dot(&sstep).sqrt());
                        sd_unused = false;
                    } else {
                        step /= 2.0;
                    }
                    lsp1 = &at.lsp + &step;
                    score1 = Self::value(score, &lsp1);
                    let change = score1 - at.score;
                    qerror = if ii > 4.min(self.max_half / 2) {
                        QERROR_THRESH / 2.0
                    } else {
                        self.qerror(ss, &at, &step, change)
                    };
                    if score1.is_finite() && change < 0.0 && qerror < QERROR_THRESH {
                        if pdef || !sd_unused {
                            old_score = at.score;
                            at = Self::full(score, lsp1.clone())?;
                        } else {
                            score2 = score1; // compared with steepest descent below
                        }
                        score1 = at.score - at.score.abs() - 1.0;
                    }
                    if !score1.is_finite() || score1 >= at.score || qerror >= QERROR_THRESH {
                        ii += 1;
                    }
                }
                if !pdef && sd_unused && ii < self.max_half {
                    score1 = score2;
                }
            }

            // Indefinite Hessian: also search along steepest descent and keep the lower.
            if !pdef && sd_unused {
                let mut step = &sstep * 2.0;
                let mut best: Option<(f64, Array1<f64>)> = None;
                for kk in 1..=40 {
                    step /= 2.0;
                    let lsp3 = &at.lsp + &step;
                    let score3 = Self::value(score, &lsp3);
                    let qe = self.qerror(ss, &at, &step, score3 - at.score);
                    let record = match &best {
                        None => true,
                        Some((s2, _)) => {
                            !s2.is_finite()
                                || (score3.is_finite() && score3 <= *s2 && qe < QERROR_THRESH)
                        }
                    };
                    if record {
                        best = Some((score3, lsp3));
                    }
                    let s2 = best.as_ref().map_or(f64::NAN, |b| b.0);
                    if (s2.is_finite() && score3.is_finite() && s2 < at.score && score3 > s2)
                        || kk == 40
                    {
                        break;
                    }
                }
                if let Some((s2, lsp2)) = best {
                    if s2.is_finite() && s2 < score1 {
                        lsp1 = lsp2;
                    }
                }
                old_score = at.score;
                at = Self::full(score, lsp1)?;
            }

            // mgcv's convergence test.
            let mut conv = !indef;
            ss = Self::score_scale(score, &at);
            uconv = (0..at.grad.len())
                .map(|j| at.grad[j].abs() > ss * ct * 0.1 || at.hess[[j, j]].abs() > ss * ct * 0.1)
                .collect();
            if at.grad.iter().any(|g| g.abs() > ss * ct * 5.0) {
                conv = false;
            }
            if (old_score - at.score).abs() > ss * ct {
                if conv {
                    uconv.iter_mut().for_each(|u| *u = true);
                }
                conv = false;
            }
            if ii == self.max_half {
                step_failed = true;
                conv = true;
            }
            if conv {
                // A failed halving at a point that meets the gradient test is
                // a minimum whose Newton step is ~0: benign, though mgcv warns.
                converged = !step_failed || at.grad.iter().all(|g| g.abs() <= ss * ct * 5.0);
                break;
            }
        }
        let grad_norm = at.grad.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        Ok(OuterFit {
            theta: at.lsp,
            value: at.score,
            grad_norm,
            iterations,
            converged,
            stop: if step_failed {
                StopReason::StepFailed
            } else if converged {
                StopReason::Converged
            } else {
                StopReason::IterationLimit
            },
        })
    }
}
