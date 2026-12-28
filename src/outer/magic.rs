//! mgcv's `magic` GCV/UBRE optimiser (`magic.c`), the outer search `gam()`
//! runs for a Gaussian identity model under `method = "GCV.Cp"`.
//!
//! Like [`MgcvNewton`](super::MgcvNewton), it exists for fits read off where
//! mgcv stops: on a flat GCV the answer is decided by `magic`'s convergence
//! test, which differs from `newton`'s. Ported from the search loop: Newton
//! steps capped at 5 (steepest descent when the Hessian is not positive
//! definite, or after three failed halvings), the convergence test from the
//! fourth iteration on, and the final push of each smoothing parameter
//! towards ±∞ while the score keeps falling. The start is the caller's
//! (`initial.sp`, which `magic`'s own initialisation reproduces); its reset of
//! flat axes to that same default is then a no-op and is not ported.

use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};

use crate::error::{GamrsError, Result};
use crate::traits::{OuterFit, OuterSolver, ScoreDerivatives, StopReason};

/// `magic(control = list(tol = mgcv.tol, step.half = mgcv.half))` with
/// `gam.control()`'s defaults.
#[derive(Clone, Copy, Debug)]
pub struct Magic {
    pub tol: f64,
    pub max_half: usize,
    pub max_iter: usize,
}

impl Default for Magic {
    fn default() -> Self {
        Self {
            tol: 1e-7,
            max_half: 15,
            max_iter: 400,
        }
    }
}

impl OuterSolver for Magic {
    fn minimize<S: ScoreDerivatives>(&self, score: &S, theta0: Array1<f64>) -> Result<OuterFit> {
        if theta0.is_empty() {
            let value = score.value(&theta0)?;
            return Ok(OuterFit::nothing_to_search(theta0, value));
        }
        let mut sp = theta0;
        // Iteration 1 takes no step; it only computes the derivatives.
        let mut min_score = score.value(&sp)?;
        let mut grad = Array1::<f64>::zeros(sp.len());
        let (mut n_step, mut sd_step) = (Array1::zeros(sp.len()), Array1::zeros(sp.len()));
        let mut use_sd = false;
        let mut d_score = 0.0;
        let mut converged = false;
        let mut failed = false;
        let mut iter = 0;
        while !converged {
            iter += 1;
            if iter > self.max_iter {
                return Err(GamrsError::NotConverged {
                    iters: iter,
                    grad_norm: f64::NAN,
                });
            }
            let mut tries = 0;
            if iter > 1 {
                let mut step = if use_sd {
                    sd_step.clone()
                } else {
                    n_step.clone()
                };
                loop {
                    tries += 1;
                    if tries == 4 && !use_sd {
                        use_sd = true;
                        step = sd_step.clone();
                    }
                    let nsp = &sp + &step;
                    let s = score
                        .value(&nsp)
                        .ok()
                        .filter(|v| v.is_finite())
                        .unwrap_or(f64::INFINITY);
                    if s < min_score {
                        d_score = min_score - s;
                        min_score = s;
                        sp = nsp;
                        break;
                    }
                    step /= 2.0;
                    if tries == self.max_half - 1 {
                        step.fill(0.0); // back to the best point before giving up
                    }
                    if tries == self.max_half {
                        break;
                    }
                }
            }
            if iter > 3 {
                // `grad` is from the previous point, as in magic.c.
                let gnorm = grad.dot(&grad).sqrt();
                let grad_small = gnorm <= self.tol.powf(1.0 / 3.0) * (1.0 + min_score.abs());
                converged = d_score <= self.tol * (1.0 + min_score) && grad_small;
                if tries == self.max_half {
                    converged = true;
                    // No halving lowered the score: benign at a point whose
                    // gradient passes the test (the step there is ~0).
                    failed = !grad_small;
                }
            }
            let (_, g, hess) = score.value_grad_hess(&sp)?;
            grad = g;
            let (ev, vecs) = sym_eig(&hess)?;
            use_sd = ev.iter().any(|&e| e < 0.0);
            if !use_sd {
                let ug = vecs.t().dot(&grad) / &ev;
                n_step = -vecs.dot(&ug);
                let m = n_step.iter().fold(0.0_f64, |a, s| a.max(s.abs()));
                if m > 5.0 {
                    n_step *= 5.0 / m;
                }
            }
            let gmax = grad.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
            sd_step = grad.mapv(|g| -g / gmax);
        }

        // Push each smoothing parameter towards ±∞ while the score falls.
        for k in 0..sp.len() {
            let sign = if grad[k] < 0.0 { 1.0 } else { -1.0 };
            for _ in 0..5 {
                sp[k] += 2.0 * sign;
                let s = score
                    .value(&sp)
                    .ok()
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::INFINITY);
                if s < min_score {
                    min_score = s;
                } else {
                    sp[k] -= 2.0 * sign;
                    break;
                }
            }
        }
        let grad_norm = grad.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
        Ok(OuterFit {
            theta: sp,
            value: min_score,
            grad_norm,
            iterations: iter,
            converged: !failed,
            stop: if failed {
                StopReason::StepFailed
            } else {
                StopReason::Converged
            },
        })
    }
}

fn sym_eig(h: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>)> {
    h.eigh(UPLO::Lower).map_err(|e| {
        GamrsError::SingularSystem(format!("magic: Hessian eigen-decomposition ({e})"))
    })
}
