//! The Level-2 IFT Hessian's entries, from pieces built once per Hessian.

use ndarray::{Array1, Array2, Axis};

use crate::inner::split::SplitDesign;
use crate::traits::shape_pair_index;

/// What the Level-2 Hessian's entries read, built once per Hessian.
pub(super) struct Level2Parts<'a> {
    pub(super) xs: SplitDesign<'a>,
    pub(super) a_inv: &'a Array2<f64>,
    pub(super) beta: &'a Array1<f64>,
    pub(super) lambda: Vec<f64>,
    pub(super) lv1: crate::traits::Level1ShapeDerivs,
    pub(super) lv2: crate::traits::Level2ShapeDerivs,
    pub(super) dmu_arr: Array1<f64>,
    pub(super) dmu2_arr: Array1<f64>,
    pub(super) b1: Array2<f64>,
    pub(super) eta1: Array2<f64>,
    pub(super) s_beta_total: Array1<f64>,
    pub(super) ai_a1: Vec<Array2<f64>>,
    pub(super) ai_a1_t: Vec<Array2<f64>>,
    pub(super) s_b1: Vec<Array2<f64>>,
    pub(super) s_beta: Vec<Array1<f64>>,
    pub(super) h: Array1<f64>,
    pub(super) tr_ainv_s: Vec<f64>,
    pub(super) ls2_full: Array2<f64>,
    pub(super) phi: f64,
    pub(super) n_terms: usize,
    pub(super) n_shape: usize,
}

impl Level2Parts<'_> {
    /// The Hessian over `[ρ; θ_shape]`, before the `log|λS|` and scale terms.
    ///
    /// With `b2[i,k] = ½·A⁻¹·rhs[i,k]` (∂²β̂) and `η2 = X·b2`, an entry is
    /// `(d2 + p2)/(2φ) − ls2 + ½·ldet2`, mgcv's `gdi2`. Each piece that holds
    /// `b2` is linear in it, so the solve is applied once to the coefficient
    /// of `b2` instead of once per entry: `u·b2 = ½·(A⁻¹u)·rhs`. What is left
    /// over the rows is one weighted `η1'η1`.
    pub(super) fn hessian(&self) -> Array2<f64> {
        let Level2Parts {
            lv1,
            lv2,
            lambda,
            b1,
            eta1,
            s_b1,
            s_beta,
            h,
            ..
        } = self;
        let (n_terms, n_shape) = (self.n_terms, self.n_shape);
        let (n, ntot) = eta1.dim();
        let half_phi = 1.0 / (2.0 * self.phi);

        // u: what b2 is multiplied by in d2 (∂D/∂η), p2 (2·Σλ_jS_jβ) and
        // ldet2 (½·∂W/∂η against the leverages).
        let g_dev = self.xs.t_dot_vec(self.dmu_arr.view());
        let g_det = self.xs.t_dot_vec((&lv1.dmu3 * h).view());
        let u = (g_dev + 2.0 * &self.s_beta_total) * half_phi + 0.25 * g_det;
        let adj = self.a_inv.dot(&u) * 0.5;
        let x_adj = self.xs.dot_vec(adj.view());

        // Every pair: coefficient of η1[i]·η1[k] per row.
        let c = Array1::from_shape_fn(n, |r| {
            self.dmu2_arr[r] * half_phi - lv1.dmu3[r] * x_adj[r] + 0.25 * h[r] * lv2.dmu4[r]
        });
        let base = eta1.t().dot(&(eta1 * &c.insert_axis(Axis(1))));
        // Pairs with a shape axis: coefficient of the other axis's η1.
        let t = Array2::from_shape_fn((n, n_shape), |(r, a)| {
            lv1.dmuth[[r, a]] * half_phi - lv1.dmu2th[[r, a]] * x_adj[r]
                + 0.25 * h[r] * lv2.dmu3_th[[r, a]]
        });
        let cross = eta1.t().dot(&t);

        let mut s_b1_total = Array2::<f64>::zeros(b1.dim());
        for (lam, s_b1_m) in lambda.iter().zip(s_b1) {
            s_b1_total.scaled_add(*lam, s_b1_m);
        }
        let b1_s_b1 = b1.t().dot(&s_b1_total);

        let mut hess = Array2::<f64>::zeros((ntot, ntot));
        for i in 0..ntot {
            for k in i..ntot {
                let mut v = base[[i, k]] + 2.0 * half_phi * b1_s_b1[[i, k]] - self.ls2_full[[i, k]];
                if k >= n_terms {
                    v += cross[[i, k - n_terms]];
                }
                if i >= n_terms {
                    v += cross[[k, i - n_terms]];
                    let pair = shape_pair_index(i - n_terms, k - n_terms, n_shape);
                    v += (0..n)
                        .map(|r| {
                            lv2.dth2[[r, pair]] * half_phi - lv2.dmu_th2[[r, pair]] * x_adj[r]
                                + 0.25 * h[r] * lv2.dmu2_th2[[r, pair]]
                        })
                        .sum::<f64>();
                }
                // λ_j·S_j is itself a function of ρ_j: its part of rhs
                // (−2λ_jS_jb1) and of p2 (2λ_j·b1'S_jβ), once per ρ axis.
                for (j, other) in [(k, i), (i, k)] {
                    if j < n_terms {
                        v += 2.0
                            * lambda[j]
                            * (half_phi * b1.column(other).dot(&s_beta[j])
                                - adj.dot(&s_b1[j].column(other)));
                    }
                }
                if i == k && i < n_terms {
                    v += lambda[i]
                        * (half_phi * self.beta.dot(&s_beta[i]) - 2.0 * adj.dot(&s_beta[i])
                            + 0.5 * self.tr_ainv_s[i]);
                }
                // −½·tr((A⁻¹a1[i])·(A⁻¹a1[k]))
                v -= 0.5
                    * ndarray::Zip::from(&self.ai_a1[i])
                        .and(&self.ai_a1_t[k])
                        .fold(0.0, |acc, a, b| acc + a * b);
                hess[[i, k]] = v;
                hess[[k, i]] = v;
            }
        }
        hess
    }
}
