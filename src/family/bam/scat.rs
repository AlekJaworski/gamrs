//! `BamFamily` for the scaled t.

use super::*;

/// mgcv `scat()`, identity link, θ = `(log(ν − min.df), log σ)`.
impl BamFamily for Family<TDist, IdentityLink, TVariance> {
    fn aic(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
        _scale: f64,
    ) -> f64 {
        let nu = theta[0].exp() + TDIST_MIN_DF;
        let sig = theta[1].exp();
        let c = -log_gamma((nu + 1.0) / 2.0)
            + log_gamma(nu / 2.0)
            + (sig * (std::f64::consts::PI * nu).sqrt()).ln();
        2.0 * (0..y.len())
            .map(|i| w[i] * (c + (nu + 1.0) * (((y[i] - mu[i]) / sig).powi(2) / nu).ln_1p() / 2.0))
            .sum::<f64>()
    }
    fn link_kind(&self) -> LinkKind {
        LinkKind::Identity
    }
    fn mustart(&self, y: f64, _w: f64) -> f64 {
        if y == 0.0 {
            0.1
        } else {
            y
        }
    }
    fn linkfun(&self, mu: f64) -> f64 {
        mu
    }
    fn linkinv(&self, eta: f64) -> f64 {
        eta
    }
    fn initial_theta(&self, y: ArrayView1<f64>) -> Vec<f64> {
        let n = y.len() as f64;
        let mean = y.sum() / n;
        let sd = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        vec![1.5, (0.8 * sd).ln()]
    }
    fn dev_resid(&self, y: f64, mu: f64, w: f64, theta: &[f64]) -> f64 {
        let nu = theta[0].exp() + TDIST_MIN_DF;
        let sig = theta[1].exp();
        w * (nu + 1.0) * ((((y - mu) / sig).powi(2)) / nu).ln_1p()
    }
    fn dev_sum(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
    ) -> f64 {
        let nu = theta[0].exp() + TDIST_MIN_DF;
        let sig = theta[1].exp();
        (0..y.len())
            .map(|i| w[i] * (nu + 1.0) * (((y[i] - mu[i]) / sig).powi(2) / nu).ln_1p())
            .sum()
    }
    #[allow(clippy::too_many_arguments)]
    fn working_rows(
        &self,
        y: ArrayView1<f64>,
        _eta: &Array1<f64>,
        mu: &Array1<f64>,
        w: &Array1<f64>,
        theta: &[f64],
        z: &mut Array1<f64>,
        wz: &mut Array1<f64>,
    ) -> f64 {
        let nu = theta[0].exp() + TDIST_MIN_DF;
        let sig = theta[1].exp();
        let edmu2 = 2.0 * (nu + 1.0) / (sig * sig) / (nu + 3.0);
        for i in 0..y.len() {
            let ym = y[i] - mu[i];
            let a = 1.0 + (ym / sig).powi(2) / nu;
            let dmu = -2.0 * w[i] * (nu + 1.0) * ym / (nu * sig * sig * a);
            z[i] = mu[i] - dmu / edmu2;
        }
        wz.fill(0.5 * edmu2);
        self.dev_sum(y, mu.view(), w.view(), theta)
    }
    fn working(&self, y: f64, _eta: f64, mu: f64, w: f64, theta: &[f64]) -> (f64, f64) {
        // mgcv's EDmu2 carries no prior weight while Dmu does, so the weight
        // scales the pseudo-data, not the working weight.
        let nu = theta[0].exp() + TDIST_MIN_DF;
        let sig = theta[1].exp();
        let ym = y - mu;
        let a = 1.0 + (ym / sig).powi(2) / nu;
        let dmu = -2.0 * w * (nu + 1.0) * ym / (nu * sig * sig * a);
        let edmu2 = 2.0 * (nu + 1.0) / (sig * sig) / (nu + 3.0);
        (mu - dmu / edmu2, 0.5 * edmu2)
    }
    fn theta_lik(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        w: ArrayView1<f64>,
        theta: &[f64],
        _scale: f64,
    ) -> ThetaLik {
        let nu = theta[0].exp() + TDIST_MIN_DF;
        let sig = theta[1].exp();
        let nu1 = nu + 1.0;
        let nu2 = nu - TDIST_MIN_DF;
        let nu2nu = nu2 / nu;
        let mut dev = 0.0;
        let mut dth = [0.0; 2];
        let mut dth2 = [0.0; 3];
        let mut wsum = 0.0;
        for i in 0..y.len() {
            let wi = w[i];
            let ym = y[i] - mu[i];
            let t = (ym / sig).powi(2) / nu;
            let a = 1.0 + t;
            let ln_a = t.ln_1p();
            let sig2a = sig * sig * a;
            let nusig2a = nu * sig2a;
            let f = nu1 * ym / nusig2a;
            let f1 = ym / nusig2a;
            let fym = f * ym;
            let f1ym = f1 * ym;
            let fymf1 = fym * f1;
            let ymsig2a = ym / sig2a;
            dev += wi * nu1 * ln_a;
            dth[0] += wi * nu2 * (ln_a - fym / nu);
            dth[1] += -2.0 * wi * fym;
            dth2[0] += wi
                * (nu2 * ln_a
                    + nu2nu
                        * ym
                        * ym
                        * (-2.0 * nu2 - nu1 + 2.0 * nu1 * nu2nu - nu1 * nu2nu * f1ym)
                        / nusig2a);
            dth2[1] += 2.0 * wi * (fym - ym * ymsig2a - fymf1 * ym) * nu2nu;
            dth2[2] += 4.0 * wi * fym * (1.0 - f1ym);
            wsum += wi;
        }
        let nu12 = nu1 / 2.0;
        let ls = wsum
            * (log_gamma(nu12)
                - log_gamma(nu / 2.0)
                - (sig * (std::f64::consts::PI * nu).sqrt()).ln());
        let lsth = [
            wsum * (nu2 * digamma(nu12) / 2.0 - nu2 * digamma(nu / 2.0) / 2.0 - 0.5 * nu2nu),
            -wsum,
        ];
        let lsth2_11 = wsum
            * (nu2 * nu2 * trigamma(nu12) / 4.0 + nu2 * digamma(nu12) / 2.0
                - nu2 * nu2 * trigamma(nu / 2.0) / 4.0
                - nu2 * digamma(nu / 2.0) / 2.0
                + 0.5 * nu2nu * nu2nu
                - 0.5 * nu2nu);
        let mut ls_th2 = Array2::zeros((2, 2));
        ls_th2[[0, 0]] = lsth2_11;
        ThetaLik::scale_free(
            dev,
            Array1::from_vec(dth.to_vec()),
            Array2::from_shape_vec((2, 2), vec![dth2[0], dth2[1], dth2[1], dth2[2]]).expect("2x2"),
            ls,
            Array1::from_vec(lsth.to_vec()),
            ls_th2,
        )
    }
    fn shape_params(&self, theta: &[f64], _scale: f64) -> Vec<f64> {
        // gamrs: [log σ², log(ν − min.df)].
        vec![2.0 * theta[1], theta[0]]
    }
}
