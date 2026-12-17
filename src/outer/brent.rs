//! Derivative-free 1-D outer solvers: Brent's local minimiser, and the
//! bracket-expanding search qgam's `tuneLearnFast` runs it in.
//!
//! Both read only `ScoreDerivatives::value`, for criteria with no useful
//! gradient (qgam's calibration loss over log σ). Brent's method follows
//! Brent (1973) `local_min` as qgam's `.brent` transcribes it, including the
//! early exit `aTol` adds: stop once the iterate is within `aTol·(b − a)` of
//! an end of the bracket, so the caller can move the bracket instead of
//! creeping along it.

use ndarray::Array1;

use crate::error::{GamrsError, Result};
use crate::traits::{OuterFit, OuterSolver, ScoreDerivatives, StopReason};

/// Brent's local minimiser on `[a, b]`. Never evaluates closer than
/// `√ε·|x| + tol` to another point.
#[derive(Clone, Debug)]
pub struct Brent {
    pub bracket: (f64, f64),
    pub tol: f64,
    /// Exit once the iterate is within this fraction of the bracket width of
    /// either end; `0` disables it.
    pub a_tol: f64,
}

impl Brent {
    fn run<S: ScoreDerivatives>(&self, score: &S) -> Result<(f64, f64, usize)> {
        let at = |x: f64| score.value(&Array1::from_elem(1, x));
        let (a, b) = if self.bracket.0 <= self.bracket.1 {
            self.bracket
        } else {
            (self.bracket.1, self.bracket.0)
        };
        let eps = f64::EPSILON.sqrt();
        let golden = 0.5 * (3.0 - 5f64.sqrt());
        let (mut sa, mut sb) = (a, b);
        let mut x = sa + golden * (b - a);
        let (mut w, mut v) = (x, x);
        let (mut e, mut d) = (0.0_f64, 0.0_f64);
        let mut fx = at(x)?;
        let (mut fw, mut fv) = (fx, fx);
        let mut evals = 1;
        loop {
            let m = 0.5 * (sa + sb);
            let tol = eps * x.abs() + self.tol;
            let t2 = 2.0 * tol;
            let near_end =
                (x - a).abs() < self.a_tol * (b - a) || (x - b).abs() < self.a_tol * (b - a);
            if (x - m).abs() <= t2 - 0.5 * (sb - sa) || near_end {
                return Ok((x, fx, evals));
            }
            let (mut p, mut q, mut r) = (0.0, 0.0, 0.0);
            if tol < e.abs() {
                r = (x - w) * (fx - fv);
                q = (x - v) * (fx - fw);
                p = (x - v) * q - (x - w) * r;
                q = 2.0 * (q - r);
                if q > 0.0 {
                    p = -p;
                }
                q = q.abs();
                r = e;
                e = d;
            }
            if p.abs() < (0.5 * q * r).abs() && q * (sa - x) < p && p < q * (sb - x) {
                d = p / q;
                let u = x + d;
                if u - sa < t2 || sb - u < t2 {
                    d = if x < m { tol } else { -tol };
                }
            } else {
                e = if x < m { sb - x } else { sa - x };
                d = golden * e;
            }
            let u = if tol <= d.abs() {
                x + d
            } else if d > 0.0 {
                x + tol
            } else {
                x - tol
            };
            let fu = at(u)?;
            evals += 1;
            if fu <= fx {
                if u < x {
                    sb = x;
                } else {
                    sa = x;
                }
                (v, fv, w, fw, x, fx) = (w, fw, x, fx, u, fu);
            } else {
                if u < x {
                    sa = u;
                } else {
                    sb = u;
                }
                if fu <= fw || w == x {
                    (v, fv, w, fw) = (w, fw, u, fu);
                } else if fu <= fv || v == x || v == w {
                    (v, fv) = (u, fu);
                }
            }
        }
    }
}

impl OuterSolver for Brent {
    /// `theta0` is ignored: the bracket is the start.
    fn minimize<S: ScoreDerivatives>(&self, score: &S, _theta0: Array1<f64>) -> Result<OuterFit> {
        let (x, fx, evals) = self.run(score)?;
        Ok(OuterFit {
            theta: Array1::from_elem(1, x),
            value: fx,
            grad_norm: f64::NAN,
            iterations: evals,
            converged: true,
            stop: StopReason::Converged,
        })
    }
}

/// qgam's bracket search around a starting point `θ₀`: Brent on
/// `θ₀ + ef·brac`; while the answer lands within `aTol` of an end, recentre
/// past it and double `ef`. Moving down is deliberately more reluctant than
/// moving up (qgam: better to err on the side of a larger σ).
#[derive(Clone, Debug)]
pub struct BracketedBrent {
    /// Offsets of the first bracket from `θ₀`.
    pub brac: (f64, f64),
    pub tol: f64,
    pub a_tol: f64,
    pub max_expansions: usize,
}

impl Default for BracketedBrent {
    /// qgam's `tuneLearnFast` defaults: `brac = log(c(1/2, 2))`,
    /// `tol = .Machine$double.eps^0.25`, `aTol = 0.05`.
    fn default() -> Self {
        Self {
            brac: (0.5f64.ln(), 2f64.ln()),
            tol: f64::EPSILON.powf(0.25),
            a_tol: 0.05,
            max_expansions: 30,
        }
    }
}

impl OuterSolver for BracketedBrent {
    fn minimize<S: ScoreDerivatives>(&self, score: &S, theta0: Array1<f64>) -> Result<OuterFit> {
        let wd = (self.brac.1 - self.brac.0).abs();
        if self.tol > 0.1 * wd {
            return Err(GamrsError::InvalidParameter(
                "Brent tolerance exceeds a tenth of the bracket width".into(),
            ));
        }
        // The shift past an end must exceed aTol, or the next bracket would
        // start next to the probable solution.
        let b_tol = 4.0 * self.a_tol;
        let (mut centre, mut ef, mut evals) = (theta0[0], 1.0_f64, 0);
        for _ in 0..=self.max_expansions {
            let range = (centre + ef * self.brac.0, centre + ef * self.brac.1);
            let brent = Brent {
                bracket: range,
                tol: self.tol,
                a_tol: self.a_tol,
            };
            score.begin_range();
            let (x, fx, n) = brent.run(score)?;
            evals += n;
            let width = (range.1 - range.0).abs();
            if (x - range.0).abs() > self.a_tol * width && (x - range.1).abs() > self.a_tol * width
            {
                return Ok(OuterFit {
                    theta: Array1::from_elem(1, x),
                    value: fx,
                    grad_norm: f64::NAN,
                    iterations: evals,
                    converged: true,
                    stop: StopReason::Converged,
                });
            }
            centre = if x - range.0 < self.a_tol * wd {
                x + (-wd + b_tol * wd) / 2.0
            } else {
                x + wd - b_tol * wd
            };
            ef *= 2.0;
        }
        Err(GamrsError::NotConverged {
            iters: evals,
            grad_norm: f64::NAN,
        })
    }
}
