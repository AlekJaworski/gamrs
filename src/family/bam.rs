//! What mgcv's `bam` performance iteration (`bgam.fit`) asks of a family: its
//! `initialize`, link, working weights and pseudo-data, deviance residuals and,
//! for extended families, the θ log-likelihood `estimate.theta` maximises.
//!
//! θ is held in mgcv's own parametrisation (nb: `log θ`; scat:
//! `(log(ν − min.df), log σ)`; tw: the p-transform of `tw(a, b)`), since `estimate.theta`'s Newton steps and
//! stopping rule are not invariant to it.

use ndarray::{s, Array1, Array2, ArrayView1};

use crate::fit::LinkKind;
use crate::special::{digamma, log_gamma, trigamma};
use crate::traits::{Link, Loss, VarianceFn};

use super::tweedie::{
    tweedie_deviance, tweedie_deviance_derivs, tweedie_dp_dtheta12, tweedie_ls_derivs,
    tweedie_p_from_theta,
};
use super::{
    Bernoulli, BinomialVariance, ConstantVariance, Family, Gamma, GammaVariance, Gaussian,
    IdentityLink, InverseLink, LogLink, LogitLink, NegBin, NegBinVariance, Poisson,
    PoissonVariance, TDist, TVariance, Tweedie, TweedieVariance, TDIST_MIN_DF,
};

mod scat;

/// What `estimate.theta`'s objective `D/(2φ) − ls` is built from at θ and φ
/// (mgcv `nlogl`): `Σ dev.resids` with its θ derivatives, and `Σ w·ls` with its
/// derivatives in `(θ, log φ)`, log φ last.
pub struct ThetaLik {
    pub dev: f64,
    pub dev_th: Array1<f64>,
    pub dev_th2: Array2<f64>,
    pub ls: f64,
    pub ls_th: Array1<f64>,
    pub ls_th2: Array2<f64>,
}

impl ThetaLik {
    /// The pieces of a family whose `ls` does not depend on φ.
    fn scale_free(
        dev: f64,
        dev_th: Array1<f64>,
        dev_th2: Array2<f64>,
        ls: f64,
        ls_th: Array1<f64>,
        ls_th2: Array2<f64>,
    ) -> Self {
        let d = ls_th.len();
        let mut g = Array1::zeros(d + 1);
        g.slice_mut(s![..d]).assign(&ls_th);
        let mut h = Array2::zeros((d + 1, d + 1));
        h.slice_mut(s![..d, ..d]).assign(&ls_th2);
        Self {
            dev,
            dev_th,
            dev_th2,
            ls,
            ls_th: g,
            ls_th2: h,
        }
    }
}

pub trait BamFamily {
    fn link_kind(&self) -> LinkKind;
    /// mgcv `bam`'s `am`: gaussian identity skips performance iteration.
    fn is_gaussian_identity(&self) -> bool {
        false
    }
    /// `family$initialize`'s `mustart` for one row.
    fn mustart(&self, y: f64, w: f64) -> f64;
    fn linkfun(&self, mu: f64) -> f64;
    fn linkinv(&self, eta: f64) -> f64;
    /// The known scale, or `None` when bam estimates it (Gamma, Tweedie).
    fn known_scale(&self) -> Option<f64> {
        Some(1.0)
    }
    /// `family$variance(μ)` at θ; read only by a family with θ whose scale is
    /// estimated, where it starts `estimate.theta`'s log φ.
    fn variance(&self, _mu: f64, _theta: &[f64]) -> f64 {
        unreachable!("only a family with θ and an estimated scale")
    }
    /// Starting θ; empty for a family without one.
    fn initial_theta(&self, _y: ArrayView1<f64>) -> Vec<f64> {
        Vec::new()
    }
    /// `dev.resids` for one row, prior weight included.
    fn dev_resid(&self, y: f64, mu: f64, w: f64, theta: &[f64]) -> f64;
    /// `Σ dev_resid` over the rows.
    fn dev_sum(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
    ) -> f64 {
        (0..y.len())
            .map(|i| self.dev_resid(y[i], mu[i], w[i], theta))
            .sum()
    }
    /// Working response and weight `(z, w)` for one row; `w = 0` drops it.
    fn working(&self, y: f64, eta: f64, mu: f64, w: f64, theta: &[f64]) -> (f64, f64);
    /// `working` for every row into `(z, wz)`; returns `Σ dev_resid`.
    #[allow(clippy::too_many_arguments)]
    fn working_rows(
        &self,
        y: ArrayView1<f64>,
        eta: &Array1<f64>,
        mu: &Array1<f64>,
        w: &Array1<f64>,
        theta: &[f64],
        z: &mut Array1<f64>,
        wz: &mut Array1<f64>,
    ) -> f64 {
        for i in 0..y.len() {
            (z[i], wz[i]) = self.working(y[i], eta[i], mu[i], w[i], theta);
        }
        self.dev_sum(y, mu.view(), w.view(), theta)
    }
    fn theta_lik(
        &self,
        _y: ArrayView1<f64>,
        _mu: ArrayView1<f64>,
        _w: ArrayView1<f64>,
        _theta: &[f64],
        _scale: f64,
    ) -> ThetaLik {
        unreachable!("family has no θ")
    }
    /// `family$aic` as `bam` calls it at the end of the fit; `scale` is the
    /// fitted scale (Gamma's dispersion), ignored elsewhere.
    fn aic(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
        scale: f64,
    ) -> f64;
    /// θ, and the fitted scale where it is one, in gamrs's `shape_params`
    /// convention.
    fn shape_params(&self, _theta: &[f64], _scale: f64) -> Vec<f64> {
        Vec::new()
    }
}

/// GLM working quantities (`bgam.fit`'s non-extended branch).
fn glm_working<K: Link, V: VarianceFn>(
    link: &K,
    var: &V,
    y: f64,
    eta: f64,
    mu: f64,
    w: f64,
) -> (f64, f64) {
    let mu_eta = link.d_inverse_link(eta);
    if !(w > 0.0 && mu_eta != 0.0) {
        return (0.0, 0.0);
    }
    (
        eta + (y - mu) / mu_eta,
        w * mu_eta * mu_eta / var.variance(mu),
    )
}

impl BamFamily for Family<Gaussian, IdentityLink, ConstantVariance> {
    fn aic(
        &self,
        _y: ArrayView1<f64>,
        _mu: ArrayView1<f64>,
        _w: ArrayView1<f64>,
        _theta: &[f64],
        _scale: f64,
    ) -> f64 {
        unreachable!("gaussian identity reports fast.REML.fit's own REML")
    }
    fn link_kind(&self) -> LinkKind {
        LinkKind::Identity
    }
    fn is_gaussian_identity(&self) -> bool {
        true
    }
    fn mustart(&self, y: f64, _w: f64) -> f64 {
        y
    }
    fn linkfun(&self, mu: f64) -> f64 {
        mu
    }
    fn linkinv(&self, eta: f64) -> f64 {
        eta
    }
    fn known_scale(&self) -> Option<f64> {
        None
    }
    fn dev_resid(&self, y: f64, mu: f64, w: f64, _theta: &[f64]) -> f64 {
        w * (y - mu).powi(2)
    }
    fn working(&self, y: f64, eta: f64, mu: f64, w: f64, _theta: &[f64]) -> (f64, f64) {
        glm_working(&self.link, &self.variance, y, eta, mu, w)
    }
}

impl BamFamily for Family<Poisson, LogLink, PoissonVariance> {
    fn aic(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        _theta: &[f64],
        _scale: f64,
    ) -> f64 {
        -2.0 * (0..y.len())
            .map(|i| w[i] * (y[i] * mu[i].ln() - mu[i] - log_gamma(y[i] + 1.0)))
            .sum::<f64>()
    }
    fn link_kind(&self) -> LinkKind {
        LinkKind::Log
    }
    fn mustart(&self, y: f64, _w: f64) -> f64 {
        y + 0.1
    }
    fn linkfun(&self, mu: f64) -> f64 {
        mu.ln()
    }
    fn linkinv(&self, eta: f64) -> f64 {
        eta.exp().max(f64::EPSILON)
    }
    fn dev_resid(&self, y: f64, mu: f64, w: f64, _theta: &[f64]) -> f64 {
        w * self.loss.deviance_per_obs(y, mu)
    }
    fn working(&self, y: f64, eta: f64, mu: f64, w: f64, _theta: &[f64]) -> (f64, f64) {
        glm_working(&self.link, &self.variance, y, eta, mu, w)
    }
}

impl BamFamily for Family<Bernoulli, LogitLink, BinomialVariance> {
    fn aic(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        _theta: &[f64],
        _scale: f64,
    ) -> f64 {
        // mgcv passes n = 1, so the binomial sizes are the prior weights.
        -2.0 * (0..y.len())
            .filter(|&i| w[i] > 0.0)
            .map(|i| {
                let m = w[i].round();
                let k = (w[i] * y[i]).round();
                log_gamma(m + 1.0) - log_gamma(k + 1.0) - log_gamma(m - k + 1.0)
                    + k * mu[i].ln()
                    + (m - k) * (1.0 - mu[i]).ln()
            })
            .sum::<f64>()
    }
    fn link_kind(&self) -> LinkKind {
        LinkKind::Logit
    }
    fn mustart(&self, y: f64, w: f64) -> f64 {
        (w * y + 0.5) / (w + 1.0)
    }
    fn linkfun(&self, mu: f64) -> f64 {
        (mu / (1.0 - mu)).ln()
    }
    fn linkinv(&self, eta: f64) -> f64 {
        self.link.inverse_link(eta)
    }
    fn dev_resid(&self, y: f64, mu: f64, w: f64, _theta: &[f64]) -> f64 {
        w * self.loss.deviance_per_obs(y, mu)
    }
    fn working(&self, y: f64, eta: f64, mu: f64, w: f64, _theta: &[f64]) -> (f64, f64) {
        glm_working(&self.link, &self.variance, y, eta, mu, w)
    }
}

macro_rules! gamma_bam {
    ($link:ty, $kind:ident) => {
        impl BamFamily for Family<Gamma, $link, GammaVariance> {
            fn link_kind(&self) -> LinkKind {
                LinkKind::$kind
            }
            fn mustart(&self, y: f64, _w: f64) -> f64 {
                y
            }
            fn linkfun(&self, mu: f64) -> f64 {
                self.link.link(mu)
            }
            fn linkinv(&self, eta: f64) -> f64 {
                self.link.inverse_link(eta)
            }
            fn known_scale(&self) -> Option<f64> {
                None
            }
            fn aic(
                &self,
                y: ArrayView1<f64>,
                mu: ArrayView1<f64>,
                w: ArrayView1<f64>,
                _theta: &[f64],
                scale: f64,
            ) -> f64 {
                // dgamma(y, shape = 1/φ, scale = μφ); mgcv's disp = dev/Σw = φ here.
                let a = 1.0 / scale;
                -2.0 * (0..y.len())
                    .map(|i| {
                        let sc = mu[i] * scale;
                        w[i] * ((a - 1.0) * y[i].ln() - y[i] / sc - log_gamma(a) - a * sc.ln())
                    })
                    .sum::<f64>()
                    + 2.0
            }
            fn dev_resid(&self, y: f64, mu: f64, w: f64, _theta: &[f64]) -> f64 {
                w * self.loss.deviance_per_obs(y, mu)
            }
            fn working(&self, y: f64, eta: f64, mu: f64, w: f64, _theta: &[f64]) -> (f64, f64) {
                glm_working(&self.link, &self.variance, y, eta, mu, w)
            }
        }
    };
}
gamma_bam!(LogLink, Log);
gamma_bam!(InverseLink, Inverse);

/// mgcv `nb()`, log link, θ = `log θ`.
impl BamFamily for Family<NegBin, LogLink, NegBinVariance> {
    fn aic(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
        _scale: f64,
    ) -> f64 {
        let th = theta[0].exp();
        2.0 * (0..y.len())
            .map(|i| {
                let (yi, mi) = (y[i], mu[i]);
                w[i] * ((yi + th) * (mi + th).ln() - yi * mi.ln() + log_gamma(yi + 1.0)
                    - th * th.ln()
                    + log_gamma(th)
                    - log_gamma(th + yi))
            })
            .sum::<f64>()
    }
    fn link_kind(&self) -> LinkKind {
        LinkKind::Log
    }
    fn mustart(&self, y: f64, _w: f64) -> f64 {
        if y == 0.0 {
            y + 1.0 / 6.0
        } else {
            y
        }
    }
    fn linkfun(&self, mu: f64) -> f64 {
        mu.ln()
    }
    fn linkinv(&self, eta: f64) -> f64 {
        eta.exp().max(f64::EPSILON)
    }
    fn initial_theta(&self, _y: ArrayView1<f64>) -> Vec<f64> {
        vec![0.0]
    }
    fn dev_resid(&self, y: f64, mu: f64, w: f64, theta: &[f64]) -> f64 {
        let th = theta[0].exp();
        2.0 * w * (y * (y.max(1.0) / mu).ln() - (y + th) * ((y + th) / (mu + th)).ln())
    }
    fn working(&self, y: f64, eta: f64, mu: f64, w: f64, theta: &[f64]) -> (f64, f64) {
        // dDeta with the log link: dμ/dη = μ (floored at eps, as mgcv's mu.eta).
        let th = theta[0].exp();
        let dmu = 2.0 * w * ((y + th) / (mu + th) - y / mu);
        let edmu2 = 2.0 * w * (1.0 / mu - 1.0 / (mu + th));
        let ig1 = mu.max(f64::EPSILON);
        let z = eta - dmu / (edmu2 * ig1);
        let wt = 0.5 * edmu2 * ig1 * ig1;
        if z.is_finite() && wt.is_finite() {
            (z, wt)
        } else {
            (0.0, 0.0)
        }
    }
    fn theta_lik(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
        _scale: f64,
    ) -> ThetaLik {
        let lt = theta[0];
        let th = lt.exp();
        let (mut dev, mut dth, mut dth2) = (0.0, 0.0, 0.0);
        let (mut ls, mut lsth, mut lsth2) = (0.0, 0.0, 0.0);
        for i in 0..y.len() {
            let (yi, mi, wi) = (y[i], mu[i], w[i]);
            dev += self.dev_resid(yi, mi, wi, theta);
            let yth = yi + th;
            let muth = mi + th;
            let r = yth / muth;
            dth += -2.0 * wi * th * (r.ln() + (1.0 - r));
            dth2 += -2.0
                * wi
                * th
                * (r.ln() + th * yth / muth.powi(2) - r - 2.0 * th / muth + 1.0 + th / yth);
            let ylogy = if yi > 0.0 { yi * yi.ln() } else { yi };
            let term = yth * yth.ln() - ylogy + log_gamma(yi + 1.0) - th * th.ln() + log_gamma(th)
                - log_gamma(yth);
            ls -= term * wi;
            let (p0y, p0t) = (digamma(yth), digamma(th));
            lsth -= wi * th * (yth.ln() - p0y + p0t - lt);
            lsth2 -= wi
                * th
                * (yth.ln() - th * trigamma(yth) - p0y + th / yth + th * trigamma(th) + p0t
                    - lt
                    - 1.0);
        }
        ThetaLik::scale_free(
            dev,
            Array1::from_elem(1, dth),
            Array2::from_elem((1, 1), dth2),
            ls,
            Array1::from_elem(1, lsth),
            Array2::from_elem((1, 1), lsth2),
        )
    }
    fn shape_params(&self, theta: &[f64], _scale: f64) -> Vec<f64> {
        vec![theta[0]]
    }
}

/// mgcv `tw()` (θ = the p-transform, φ estimated) with p profiled, or the GLM
/// `Tweedie(p)` with p fixed (no θ); log link either way.
impl BamFamily for Family<Tweedie, LogLink, TweedieVariance> {
    fn link_kind(&self) -> LinkKind {
        LinkKind::Log
    }
    fn mustart(&self, y: f64, _w: f64) -> f64 {
        if y == 0.0 {
            0.1
        } else {
            y
        }
    }
    fn linkfun(&self, mu: f64) -> f64 {
        mu.ln()
    }
    fn linkinv(&self, eta: f64) -> f64 {
        eta.exp().max(f64::EPSILON)
    }
    fn known_scale(&self) -> Option<f64> {
        None
    }
    fn initial_theta(&self, _y: ArrayView1<f64>) -> Vec<f64> {
        if self.loss.profile_p {
            vec![super::tweedie::tweedie_theta_from_p(self.loss.p)]
        } else {
            Vec::new()
        }
    }
    fn variance(&self, mu: f64, theta: &[f64]) -> f64 {
        mu.powf(tweedie_power(self, theta))
    }
    fn dev_resid(&self, y: f64, mu: f64, w: f64, theta: &[f64]) -> f64 {
        (w * tweedie_deviance(y, mu, tweedie_power(self, theta))).max(0.0)
    }
    fn working(&self, y: f64, eta: f64, mu: f64, w: f64, theta: &[f64]) -> (f64, f64) {
        // dDeta's Fisher pair with the log link: EDmu2 = 2w/μ^p, dμ/dη = μ.
        let p = tweedie_power(self, theta);
        let ig1 = mu.max(f64::EPSILON);
        let mup = mu.powf(p);
        let dmu = 2.0 * w * (mu / mup - y / mup);
        let edmu2 = 2.0 * w / mup;
        let z = eta - dmu / (edmu2 * ig1);
        let wt = 0.5 * edmu2 * ig1 * ig1;
        if z.is_finite() && wt.is_finite() {
            (z, wt)
        } else {
            (0.0, 0.0)
        }
    }
    fn theta_lik(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
        scale: f64,
    ) -> ThetaLik {
        let p = tweedie_p_from_theta(theta[0]);
        let (dp1, dp2) = tweedie_dp_dtheta12(p);
        let (mut dev, mut d1, mut d2) = (0.0, 0.0, 0.0);
        for i in 0..y.len() {
            let d = tweedie_deviance_derivs(y[i], mu[i], p);
            dev += self.dev_resid(y[i], mu[i], w[i], theta);
            d1 += w[i] * d[0][1];
            d2 += w[i] * d[0][2];
        }
        let ls = tweedie_ls_derivs(y, Some(w), scale, p);
        let ls_tr = ls.d_rho_p * dp1;
        ThetaLik {
            dev,
            dev_th: Array1::from_elem(1, d1 * dp1),
            dev_th2: Array2::from_elem((1, 1), d2 * dp1 * dp1 + d1 * dp2),
            ls: ls.ls,
            ls_th: Array1::from_vec(vec![ls.d_p * dp1, ls.d_rho]),
            ls_th2: Array2::from_shape_vec(
                (2, 2),
                vec![ls.d_p2 * dp1 * dp1 + ls.d_p * dp2, ls_tr, ls_tr, ls.d_rho2],
            )
            .expect("2x2"),
        }
    }
    fn aic(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
        scale: f64,
    ) -> f64 {
        // ldTweedie(y, μ) = ls(y) − D(y, μ)/(2φ), at mgcv's φ = dev/Σw = scale.
        let p = tweedie_power(self, theta);
        let dev: f64 = (0..y.len())
            .map(|i| self.dev_resid(y[i], mu[i], w[i], theta))
            .sum();
        dev / scale - 2.0 * tweedie_ls_derivs(y, Some(w), scale, p).ls + 2.0
    }
    fn shape_params(&self, theta: &[f64], scale: f64) -> Vec<f64> {
        // gamrs: [log φ, p-transform], or [log φ] with p fixed.
        std::iter::once(scale.ln())
            .chain(theta.iter().copied())
            .collect()
    }
}

fn tweedie_power(family: &Family<Tweedie, LogLink, TweedieVariance>, theta: &[f64]) -> f64 {
    theta
        .first()
        .map_or(family.loss.p, |&t| tweedie_p_from_theta(t))
}
