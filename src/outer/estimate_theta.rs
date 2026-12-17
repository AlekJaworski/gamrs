//! mgcv `estimate.theta`'s Newton loop (mgcv 1.9): steps only on the axes whose
//! gradient is above `tol·(|value| + 1)`, eigen-floors an indefinite Hessian
//! at 1e-5 of its largest eigenvalue, caps a step at 4 and halves it at most
//! 25 times.

use ndarray::{Array1, Array2};

use crate::error::Result;
use crate::score::fast_reml::r_eigen;
use crate::traits::{OuterFit, OuterSolver, ScoreDerivatives, StopReason};

pub struct EstimateThetaNewton {
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for EstimateThetaNewton {
    fn default() -> Self {
        Self {
            tol: 1e-7,
            max_iter: 100,
        }
    }
}

impl OuterSolver for EstimateThetaNewton {
    fn minimize<S: ScoreDerivatives>(&self, score: &S, theta0: Array1<f64>) -> Result<OuterFit> {
        let d = theta0.len();
        let mut theta = theta0;
        let (mut value, mut grad, mut hess) = score.value_grad_hess(&theta)?;
        let unconverged = |v: f64, g: &Array1<f64>| -> Vec<usize> {
            (0..d)
                .filter(|&i| g[i].abs() > self.tol * (v.abs() + 1.0))
                .collect()
        };
        let mut active = unconverged(value, &grad);
        let mut stop = StopReason::IterationLimit;
        let mut iterations = 0;
        while !active.is_empty() && iterations < self.max_iter {
            iterations += 1;
            let k = active.len();
            let h = Array2::from_shape_fn((k, k), |(a, b)| hess[[active[a], active[b]]]);
            let g = Array1::from_shape_fn(k, |a| grad[active[a]]);
            let Ok((mut vals, vecs)) = r_eigen(h) else {
                break;
            };
            if vals.iter().any(|&v| v <= 0.0) {
                vals.mapv_inplace(f64::abs);
                let thresh = vals.iter().fold(0.0_f64, |m, v| m.max(*v)) * 1e-5;
                vals.mapv_inplace(|v| v.max(thresh));
            }
            let mut step0 = -vecs.dot(&(vecs.t().dot(&g) / &vals));
            let ms = step0.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            if ms > 4.0 {
                step0.mapv_inplace(|v| v * 4.0 / ms);
            }
            let mut step = Array1::<f64>::zeros(d);
            for (a, &i) in active.iter().enumerate() {
                step[i] = step0[a];
            }
            let mut trial = score.value_grad_hess(&(&theta + &step))?;
            let mut halvings = 0;
            let mut failed = false;
            while trial.0 - value > f64::EPSILON.powf(0.75) * value.abs() {
                step.mapv_inplace(|s| s / 2.0);
                halvings += 1;
                if theta.iter().zip(&step).all(|(t, s)| t + s == *t) || halvings > 25 {
                    failed = true;
                    break;
                }
                trial.0 = score.value(&(&theta + &step))?;
            }
            if failed {
                stop = StopReason::StepFailed;
                break;
            }
            theta = &theta + &step;
            (value, grad, hess) = if halvings > 0 {
                score.value_grad_hess(&theta)?
            } else {
                trial
            };
            active = unconverged(value, &grad);
        }
        Ok(OuterFit {
            grad_norm: grad.iter().fold(0.0_f64, |m, g| m.max(g.abs())),
            converged: active.is_empty(),
            stop: if active.is_empty() {
                StopReason::Converged
            } else {
                stop
            },
            theta,
            value,
            iterations,
        })
    }
}
