//! qgam's `.getErrParam`: the smoothness `err` of the ELF loss, from a
//! plug-in bandwidth on the standardised residuals of a Gaussian pilot
//! (Fasiolo et al. 2021, §3.3).
//!
//! A SHASH density is fitted to the residuals by maximum likelihood, and
//! `err` follows from its log-density and slope at the target quantile. qgam
//! fits the SHASH with R's BFGS, which stops at a relative change of 1.5e-8;
//! here it is solved to its gradient tolerance with Newton on the analytic
//! Hessian. That moves `err` by up to 8e-5 relative from qgam's on real
//! data, and qgam's own curve by at most 3e-5 for such a shift.

use ndarray::{Array1, Array2, ArrayView1};

use crate::error::{GamrsError, Result};
use crate::gamlss::shash::{ShashDensity, L2_INDEX};
use crate::outer::{Brent, NewtonOpts, NewtonWithHalving};
use crate::special::{pnorm, qnorm};
use crate::traits::{CoordsKind, OuterSolver, ScoreDerivatives};

/// qgam's SHASH has no kurtosis penalty.
const DENSITY: ShashDensity = ShashDensity { phi_pen: 0.0 };

/// `err` for quantile `tau` from standardised pilot residuals `r` and the
/// pilot's degrees of freedom `d`, capped at 1 as in qgam.
pub(crate) fn err_param(r: ArrayView1<f64>, d: f64, tau: f64) -> Result<f64> {
    let par = fit_shash(r)?;
    let pmode = shash_cdf(shash_mode(&par)?, &par);
    // Too close to the mode the density's slope vanishes: step 0.05 away.
    let qu = if (tau - pmode).abs() < 0.05 {
        (pmode + (tau - pmode).signum() * 0.05).clamp(0.01, 0.99)
    } else {
        tau
    };
    let qhat = shash_qf(qu, &par);
    let lf0 = DENSITY.l0(qhat, par[0], par[1], par[2], par[3]);
    // d f/dx = −d f/dμ, and |f'| = |d log f/dx|·f.
    let lf1 = DENSITY.l1(qhat, par[0], par[1], par[2], par[3])[0]
        .abs()
        .ln()
        + lf0;
    let n = r.len() as f64;
    let pi4 = std::f64::consts::PI.powi(4);
    let h = (d * 9.0 / (n * pi4)).cbrt() * (lf0 / 3.0 - 2.0 * lf1 / 3.0).exp();
    let err = h * 2.0 * std::f64::consts::LN_2 / (2.0 * std::f64::consts::PI).sqrt();
    if !err.is_finite() {
        return Err(GamrsError::InvalidParameter(format!(
            "qgam err parameter is not finite (SHASH fit {par:?})"
        )));
    }
    Ok(err.min(1.0))
}

/// SHASH maximum likelihood from qgam's start `(mean, log sd, 0, 0)`.
pub(crate) fn fit_shash(r: ArrayView1<f64>) -> Result<[f64; 4]> {
    let n = r.len() as f64;
    let mean = r.sum() / n;
    let sd = (r.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    if !(sd.is_finite() && sd > 0.0) {
        return Err(GamrsError::InvalidParameter(
            "SHASH fit needs residuals with a positive, finite spread".into(),
        ));
    }
    let solver = NewtonWithHalving::new(NewtonOpts {
        grad_tol: 1e-10,
        reml_tol: 0.0,
        ..NewtonOpts::default()
    });
    let fit = solver.minimize(
        &ShashMle { r },
        Array1::from_vec(vec![mean, sd.ln(), 0.0, 0.0]),
    )?;
    let t = fit.theta;
    if t.iter().all(|v| v.is_finite()) {
        Ok([t[0], t[1], t[2], t[3]])
    } else {
        Err(GamrsError::InvalidParameter("SHASH fit diverged".into()))
    }
}

pub(crate) fn shash_qf(p: f64, par: &[f64; 4]) -> f64 {
    let (sig, del) = (par[1].exp(), par[3].exp());
    par[0] + del * sig * ((qnorm(p).asinh() + par[2]) / del).sinh()
}

pub(crate) fn shash_cdf(q: f64, par: &[f64; 4]) -> f64 {
    let (sig, del) = (par[1].exp(), par[3].exp());
    pnorm(((((q - par[0]) / (del * sig)).asinh()) - par[2] / del).sinh() * del)
}

/// The SHASH mode, searched between its 0.1% and 99.9% quantiles.
pub(crate) fn shash_mode(par: &[f64; 4]) -> Result<f64> {
    let brent = Brent {
        bracket: (shash_qf(0.001, par), shash_qf(0.999, par)),
        tol: 1e-10,
        a_tol: 0.0,
    };
    Ok(brent
        .minimize(&NegLogDensity { par: *par }, Array1::zeros(1))?
        .theta[0])
}

/// The SHASH negative log-likelihood of `r` over `(μ, τ, ε, φ)`.
struct ShashMle<'a> {
    r: ArrayView1<'a, f64>,
}

impl ShashMle<'_> {
    fn parts(&self, t: &Array1<f64>, order: usize) -> (f64, Array1<f64>, Array2<f64>) {
        let (mut v, mut g, mut h) = (0.0, Array1::zeros(4), Array2::zeros((4, 4)));
        for &y in self.r.iter() {
            v -= DENSITY.l0(y, t[0], t[1], t[2], t[3]);
            if order == 1 {
                let l1 = DENSITY.l1(y, t[0], t[1], t[2], t[3]);
                for a in 0..4 {
                    g[a] -= l1[a];
                }
            }
            if order > 1 {
                let (l1, l2) = DENSITY.l1_l2(y, t[0], t[1], t[2], t[3]);
                for a in 0..4 {
                    g[a] -= l1[a];
                }
                for (k, &(a, b)) in L2_INDEX.iter().enumerate() {
                    h[[a, b]] -= l2[k];
                    if a != b {
                        h[[b, a]] -= l2[k];
                    }
                }
            }
        }
        (v, g, h)
    }
}

impl ScoreDerivatives for ShashMle<'_> {
    fn dim(&self) -> usize {
        4
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, t: &Array1<f64>) -> Result<f64> {
        Ok(self.parts(t, 0).0)
    }
    fn value_and_grad(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let (v, g, _) = self.parts(t, 1);
        Ok((v, g))
    }
    fn value_grad_hess(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        Ok(self.parts(t, 2))
    }
}

/// `−log f(x)` of a fixed SHASH, over the point `x`, for its mode.
struct NegLogDensity {
    par: [f64; 4],
}

impl ScoreDerivatives for NegLogDensity {
    fn dim(&self) -> usize {
        1
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, t: &Array1<f64>) -> Result<f64> {
        let p = &self.par;
        Ok(-DENSITY.l0(t[0], p[0], p[1], p[2], p[3]))
    }
    fn value_and_grad(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let p = &self.par;
        // ∂/∂x = −∂/∂μ.
        let g = DENSITY.l1(t[0], p[0], p[1], p[2], p[3])[0];
        Ok((self.value(t)?, Array1::from_elem(1, g)))
    }
    fn value_grad_hess(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let p = &self.par;
        let (v, g) = self.value_and_grad(t)?;
        let h = -DENSITY.l2(t[0], p[0], p[1], p[2], p[3])[0];
        Ok((v, g, Array2::from_elem((1, 1), h)))
    }
}
