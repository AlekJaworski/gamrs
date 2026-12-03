//! mgcv `estimate.theta`'s objective (`nlogl`): the extended family's negative
//! log-likelihood in θ at fixed μ, `D/(2φ) − ls`. With the scale estimated
//! (mgcv `scale < 0`) log φ is θ's last coordinate.

use ndarray::{s, Array1, Array2, ArrayView1};

use crate::error::Result;
use crate::family::bam::BamFamily;
use crate::traits::{CoordsKind, ScoreDerivatives};

pub struct ThetaNllScore<'a, F> {
    family: &'a F,
    y: ArrayView1<'a, f64>,
    mu: ArrayView1<'a, f64>,
    w: ArrayView1<'a, f64>,
    /// `None`: log φ is estimated, as θ's last coordinate.
    scale: Option<f64>,
    dim: usize,
}

impl<'a, F: BamFamily> ThetaNllScore<'a, F> {
    pub fn new(
        family: &'a F,
        y: ArrayView1<'a, f64>,
        mu: ArrayView1<'a, f64>,
        w: ArrayView1<'a, f64>,
        n_theta: usize,
        scale: Option<f64>,
    ) -> Self {
        Self {
            family,
            y,
            mu,
            w,
            scale,
            dim: n_theta + usize::from(scale.is_none()),
        }
    }

    fn eval(&self, theta: &Array1<f64>) -> (f64, Array1<f64>, Array2<f64>) {
        let (th, phi) = match self.scale {
            Some(phi) => (theta.as_slice().expect("contiguous"), phi),
            None => (
                &theta.as_slice().expect("contiguous")[..self.dim - 1],
                theta[self.dim - 1].exp(),
            ),
        };
        let d = th.len();
        let l = self.family.theta_lik(self.y, self.mu, self.w, th, phi);
        let dev = l.dev / phi;
        let g1 = &l.dev_th / (2.0 * phi);
        let k = self.dim;
        let mut g = Array1::zeros(k);
        g.slice_mut(s![..d]).assign(&g1);
        let mut h = Array2::zeros((k, k));
        h.slice_mut(s![..d, ..d])
            .assign(&(&l.dev_th2 / (2.0 * phi)));
        if self.scale.is_none() {
            g[d] = -dev / 2.0;
            h.slice_mut(s![..d, d]).assign(&(-&g1));
            h.slice_mut(s![d, ..d]).assign(&(-&g1));
            h[[d, d]] = dev / 2.0;
        }
        g -= &l.ls_th.slice(s![..k]);
        h -= &l.ls_th2.slice(s![..k, ..k]);
        (dev / 2.0 - l.ls, g, h)
    }
}

impl<F: BamFamily> ScoreDerivatives for ThetaNllScore<'_, F> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }

    fn value(&self, theta: &Array1<f64>) -> Result<f64> {
        Ok(self.eval(theta).0)
    }

    fn value_and_grad(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let (v, g, _) = self.eval(theta);
        Ok((v, g))
    }

    fn value_grad_hess(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        Ok(self.eval(theta))
    }
}
