//! Ordered categorical (`ocat`), identity link.

use ndarray::{Array1, Array2, ArrayView1};

use super::link::IdentityLink;
use super::Family;
use crate::traits::{shape_pair_index, Level1ShapeDerivs, Level2ShapeDerivs, Loss, VarianceFn};

/// Ordered categorical likelihood with `R ≥ 3` categories: a latent logistic
/// variable centred on μ, cut at
///
/// ```text
///   α_0 = −∞,  α_1 = −1,  α_{j} = −1 + Σ_{i ≤ j − 2} exp(θ_i),  α_R = +∞
///   P(y = c) = F(α_c − μ) − F(α_{c−1} − μ),   F(z) = 1 / (1 + exp(−z))
/// ```
///
/// The `R − 2` log-gaps `θ` are its shape parameters (mgcv's `ocat`).
///
/// The difference of two CDFs is also a product,
///
/// ```text
///   P(y = c) = F(μ − α_{c−1}) · F(α_c − μ) · (1 − exp(−(α_c − α_{c−1})))
/// ```
///
/// and the code works with its log, a sum of three terms. mgcv divides by the
/// difference, which underflows far from the category.
#[derive(Clone)]
pub struct OcatLoss {
    thresholds: Array1<f64>,
    n_cats: usize,
    /// `α_0 … α_R`.
    cut_points: Vec<f64>,
    /// `log(1 − exp(−gap))` of each category.
    log_gap_term: Vec<f64>,
}

impl OcatLoss {
    /// `thresholds` are the log-gaps `θ`, one fewer than the interior cut
    /// points.
    pub fn new(thresholds: Array1<f64>, n_cats: usize) -> Self {
        assert!(n_cats >= 3, "Ocat requires R ≥ 3, got {n_cats}");
        assert_eq!(
            thresholds.len(),
            n_cats - 2,
            "Ocat thresholds length must equal n_cats - 2"
        );
        let mut cut_points = vec![f64::NEG_INFINITY, -1.0];
        for theta in &thresholds {
            cut_points.push(cut_points[cut_points.len() - 1] + theta.exp());
        }
        cut_points.push(f64::INFINITY);
        let log_gap_term = cut_points
            .windows(2)
            .map(|cut| (-(cut[0] - cut[1]).exp_m1()).ln())
            .collect();
        Self {
            thresholds,
            n_cats,
            cut_points,
            log_gap_term,
        }
    }

    pub fn n_cats(&self) -> usize {
        self.n_cats
    }

    /// `α_0 … α_R`, the outermost two infinite.
    pub fn alpha(&self) -> &[f64] {
        &self.cut_points
    }

    fn finite_cuts(&self) -> &[f64] {
        &self.cut_points[1..self.n_cats]
    }

    fn category(&self, y: f64) -> usize {
        (y.round() as i64).clamp(1, self.n_cats as i64) as usize
    }

    /// `log F(μ − α_{c−1})` and `log F(α_c − μ)` differentiated once to four
    /// times in μ. Each holds μ only as its distance from one cut point, so a
    /// derivative in that cut point is minus the one in μ.
    fn log_cdfs_in_mu(&self, y: f64, mu: f64) -> [[f64; 4]; 2] {
        let c = self.category(y);
        let below = log_cdf_derivatives(mu - self.cut_points[c - 1]);
        let [d1, d2, d3, d4] = log_cdf_derivatives(self.cut_points[c] - mu);
        [below, [-d1, d2, -d3, d4]]
    }

    /// `∂α/∂θ_k` for the cut points below and above the category of `y`.
    fn cut_point_slopes(&self, y: f64, k: usize) -> [f64; 2] {
        let gap = self.cut_points[k + 2] - self.cut_points[k + 1];
        let c = self.category(y);
        [c - 1, c].map(|j| {
            if k + 2 <= j && j < self.n_cats {
                gap
            } else {
                0.0
            }
        })
    }

    /// The first two derivatives of `log(1 − exp(−gap))` in `θ_k`, zero unless
    /// `exp(θ_k)` is the width of the category of `y`.
    fn gap_term_derivatives(&self, y: f64, k: usize) -> [f64; 2] {
        if self.category(y) != k + 2 {
            return [0.0; 2];
        }
        let gap = self.thresholds[k].exp();
        let d1 = gap / gap.exp_m1();
        [d1, d1 * (1.0 - gap - d1)]
    }
}

/// `log F(z)`.
fn log_cdf(z: f64) -> f64 {
    z.min(0.0) - (-z.abs()).exp().ln_1p()
}

/// The first four derivatives of `log F` at `z`.
fn log_cdf_derivatives(z: f64) -> [f64; 4] {
    let e = (-z.abs()).exp();
    let e1 = 1.0 + e;
    let density = e / (e1 * e1);
    let sign = if z > 0.0 { 1.0 } else { -1.0 };
    [
        if z > 0.0 { e / e1 } else { 1.0 / e1 },
        -density,
        sign * density * (1.0 - e) / e1,
        -density * (1.0 - 4.0 * e + e * e) / (e1 * e1),
    ]
}

impl Loss for OcatLoss {
    /// The middle of each row's category, as in mgcv's `ocat()$initialize`.
    fn initial_mu(&self, y: ArrayView1<f64>) -> Array1<f64> {
        let last = self.cut_points[self.n_cats - 1] + 1.0;
        y.mapv(|y| {
            let c = self.category(y);
            let below = self.cut_points[c - 1].max(-2.0);
            0.5 * (below + self.cut_points[c].min(last))
        })
    }

    fn deviance_per_obs(&self, y: f64, mu: f64) -> f64 {
        let c = self.category(y);
        let below = log_cdf(mu - self.cut_points[c - 1]);
        let above = log_cdf(self.cut_points[c] - mu);
        -2.0 * (below + above + self.log_gap_term[c - 1])
    }

    fn saturated_log_lik(&self, _y: f64, _scale: f64) -> f64 {
        0.0
    }

    fn d_loss_dmu(&self, y: f64, mu: f64) -> f64 {
        let [below, above] = self.log_cdfs_in_mu(y, mu);
        -2.0 * (below[0] + above[0])
    }

    fn d2_loss_dmu(&self, y: f64, mu: f64) -> f64 {
        let [below, above] = self.log_cdfs_in_mu(y, mu);
        -2.0 * (below[1] + above[1])
    }

    /// Keeps each η where it was between the cut points. Left where they were
    /// on the axis, rows land in other categories once the gaps grow.
    fn start_from(&self, previous: &Self, eta: ArrayView1<f64>) -> Array1<f64> {
        let (from, to) = (previous.finite_cuts(), self.finite_cuts());
        eta.mapv(|eta| {
            let above = from[1..from.len() - 1].partition_point(|&cut| cut < eta);
            let stretch = (to[above + 1] - to[above]) / (from[above + 1] - from[above]);
            to[above] + stretch * (eta - from[above])
        })
    }

    fn fixed_dispersion(&self) -> Option<f64> {
        Some(1.0)
    }

    fn n_shape_params(&self) -> usize {
        self.n_cats - 2
    }

    /// Categories a smooth separates exactly have no REML optimum: the gaps
    /// and the smooth grow together for ever. `exp(7)` is 1,100 logits.
    fn shape_axis_bounds(&self) -> Vec<(f64, f64)> {
        vec![(-10.0, 7.0); self.n_shape_params()]
    }

    fn set_shape_params(&mut self, params: &[f64]) {
        *self = Self::new(Array1::from(params.to_vec()), self.n_cats);
    }

    fn get_shape_params(&self) -> Vec<f64> {
        self.thresholds.to_vec()
    }

    /// `½D″` and `η − D′/D″` (`gam.fit4`). `D` is convex in μ, so the weight is
    /// positive until it underflows; the floor leaves `W(z − η) = −½D′` alone.
    fn irls_observed_pair(
        &self,
        y: ArrayView1<f64>,
        mu: ArrayView1<f64>,
        eta: ArrayView1<f64>,
        prior_w: ArrayView1<f64>,
    ) -> Option<(Array1<f64>, Array1<f64>)> {
        let mut w = Array1::zeros(y.len());
        let mut z = Array1::zeros(y.len());
        for i in 0..y.len() {
            let [below, above] = self.log_cdfs_in_mu(y[i], mu[i]);
            let slope = -2.0 * (below[0] + above[0]);
            let curvature = (-2.0 * (below[1] + above[1])).max(1e-12);
            w[i] = 0.5 * prior_w[i] * curvature;
            z[i] = eta[i] - slope / curvature;
        }
        Some((w, z))
    }

    fn level1_shape_derivatives(
        &self,
        y: ArrayView1<f64>,
        eta: ArrayView1<f64>,
        prior_w: Option<ArrayView1<f64>>,
    ) -> Option<Level1ShapeDerivs> {
        let (n, k) = (y.len(), self.n_shape_params());
        let mut out = Level1ShapeDerivs {
            dmu3: Array1::zeros(n),
            dth: Array2::zeros((n, k)),
            dmuth: Array2::zeros((n, k)),
            dmu2th: Array2::zeros((n, k)),
        };
        for i in 0..n {
            let scale = -2.0 * prior_w.map_or(1.0, |w| w[i]);
            let [below, above] = self.log_cdfs_in_mu(y[i], eta[i]);
            out.dmu3[i] = scale * (below[2] + above[2]);
            for a in 0..k {
                let slope = self.cut_point_slopes(y[i], a);
                let in_theta = |m: usize| -(below[m] * slope[0] + above[m] * slope[1]);
                out.dth[[i, a]] = scale * (in_theta(0) + self.gap_term_derivatives(y[i], a)[0]);
                out.dmuth[[i, a]] = scale * in_theta(1);
                out.dmu2th[[i, a]] = scale * in_theta(2);
            }
        }
        Some(out)
    }

    fn level2_shape_derivatives(
        &self,
        y: ArrayView1<f64>,
        eta: ArrayView1<f64>,
        prior_w: Option<ArrayView1<f64>>,
    ) -> Option<Level2ShapeDerivs> {
        let (n, k) = (y.len(), self.n_shape_params());
        let pairs = k * (k + 1) / 2;
        let mut out = Level2ShapeDerivs {
            dmu4: Array1::zeros(n),
            dmu3_th: Array2::zeros((n, k)),
            dth2: Array2::zeros((n, pairs)),
            dmu_th2: Array2::zeros((n, pairs)),
            dmu2_th2: Array2::zeros((n, pairs)),
        };
        for i in 0..n {
            let scale = -2.0 * prior_w.map_or(1.0, |w| w[i]);
            let [below, above] = self.log_cdfs_in_mu(y[i], eta[i]);
            out.dmu4[i] = scale * (below[3] + above[3]);
            for a in 0..k {
                let sa = self.cut_point_slopes(y[i], a);
                out.dmu3_th[[i, a]] = -scale * (below[3] * sa[0] + above[3] * sa[1]);
                for b in a..k {
                    let sb = self.cut_point_slopes(y[i], b);
                    // `α` is a sum of `exp(θ)`: its second derivative is its
                    // slope again in one θ, and zero across two.
                    let same = if a == b { 1.0 } else { 0.0 };
                    let in_thetas = |m: usize| {
                        below[m + 1] * sa[0] * sb[0] + above[m + 1] * sa[1] * sb[1]
                            - same * (below[m] * sa[0] + above[m] * sa[1])
                    };
                    let gap_term = same * self.gap_term_derivatives(y[i], a)[1];
                    let pair = shape_pair_index(a, b, k);
                    out.dth2[[i, pair]] = scale * (in_thetas(0) + gap_term);
                    out.dmu_th2[[i, pair]] = scale * in_thetas(1);
                    out.dmu2_th2[[i, pair]] = scale * in_thetas(2);
                }
            }
        }
        Some(out)
    }

    /// The saturated log-likelihood is 0 whatever the thresholds.
    fn sum_saturated_log_lik_dtheta(
        &self,
        _y: ArrayView1<f64>,
        _scale: f64,
        _prior_w: Option<ArrayView1<f64>>,
    ) -> Vec<f64> {
        vec![0.0; self.n_shape_params()]
    }

    fn sum_saturated_log_lik_d2theta(
        &self,
        _y: ArrayView1<f64>,
        _scale: f64,
        _prior_w: Option<ArrayView1<f64>>,
    ) -> Vec<f64> {
        let k = self.n_shape_params();
        vec![0.0; k * (k + 1) / 2]
    }
}

/// A placeholder: the working weights come from `irls_observed_pair`.
#[derive(Clone)]
pub struct OcatVariance;

impl VarianceFn for OcatVariance {
    fn variance(&self, _mu: f64) -> f64 {
        1.0
    }
    fn d_variance(&self, _mu: f64) -> f64 {
        0.0
    }
    fn d2_variance(&self, _mu: f64) -> f64 {
        0.0
    }
    fn d3_variance(&self, _mu: f64) -> f64 {
        0.0
    }
}

/// `thresholds` are the `n_cats − 2` log-gaps.
pub fn ocat_identity(
    thresholds: Array1<f64>,
    n_cats: usize,
) -> Family<OcatLoss, IdentityLink, OcatVariance> {
    Family::new(
        OcatLoss::new(thresholds, n_cats),
        IdentityLink,
        OcatVariance,
    )
}

/// Starting log-gaps from the category counts, each raised by one
/// (`ocat()$preinitialize`).
pub fn ocat_init_theta(y: ArrayView1<f64>, n_cats: usize) -> Array1<f64> {
    if n_cats < 3 {
        return Array1::zeros(0);
    }
    let mut counts = vec![1.0; n_cats];
    for y in y {
        if (1.0..=n_cats as f64).contains(&y.round()) {
            counts[y.round() as usize - 1] += 1.0;
        }
    }
    let total: f64 = counts.iter().sum();
    let mut up_to = 0.0;
    let cuts: Vec<f64> = counts[..n_cats - 1]
        .iter()
        .map(|c| {
            up_to += c / total;
            (up_to / (1.0 - up_to)).ln()
        })
        .collect();
    cuts.windows(2)
        .map(|c| (c[1] - c[0]).max(0.01).ln())
        .collect()
}
