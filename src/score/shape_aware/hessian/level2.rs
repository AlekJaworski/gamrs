//! One entry of the Level-2 IFT Hessian, from pieces built once per Hessian.

use ndarray::{Array1, Array2};

use crate::inner::split::SplitDesign;
use crate::traits::shape_pair_index;

/// What each entry of the Level-2 Hessian reads, built once per Hessian.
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
    pub(super) p: usize,
}

impl Level2Parts<'_> {
    pub(super) fn entry(&self, i: usize, k: usize) -> f64 {
        let Level2Parts {
            xs,
            a_inv,
            beta,
            lambda,
            lv1,
            lv2,
            dmu_arr,
            dmu2_arr,
            b1,
            eta1,
            s_beta_total,
            ai_a1,
            ai_a1_t,
            s_b1,
            s_beta,
            h,
            tr_ainv_s,
            ls2_full,
            ..
        } = self;
        let (phi, n_terms, n_shape, p) = (self.phi, self.n_terms, self.n_shape, self.p);
        let dmu3 = &lv1.dmu3;
        // ── Build RHS for b2[i,k] solve ──────────────────────
        // mgcv: rhs_w starts as -det3 · η1[i] · η1[k] (n-vector).
        // Then μ-cross-θ corrections: -Dmuth[k]·η1[i] (if k shape)
        // and -Dmuth[i]·η1[k] (if i shape).
        //
        // **Broadcast-expression form** instead of indexed for-loops.
        // ndarray's `&a * &b * &c` compiles to SIMD-friendly
        // element-wise iteration without bounds-check overhead per
        // step. The mgcv_rust port uses this exact pattern at
        // `nn_exploring/src/reml/mod.rs:1443`.
        let eta1_i = eta1.column(i);
        let eta1_k = eta1.column(k);
        // dmu3 is `&Array1<f64>`; -& doesn't apply to a reference,
        // so use `-1.0 * &dmu3` to negate inline.
        let mut rhs_w: Array1<f64> = (-1.0 * dmu3) * eta1_i * eta1_k;
        if k >= n_terms {
            let kk = k - n_terms;
            let dmuth_k = lv1.dmu2th.column(kk);
            rhs_w = rhs_w - &dmuth_k * &eta1_i;
        }
        if i >= n_terms {
            let ii = i - n_terms;
            let dmuth_i = lv1.dmu2th.column(ii);
            rhs_w = rhs_w - &dmuth_i * &eta1_k;
        }
        // rhs (length p) = X' · rhs_w
        let mut rhs: Array1<f64> = xs.t_dot_vec(rhs_w.view());
        // Penalty contributions to RHS:
        //   if k is ρ: -2 λ_k · S_k · b1[i]
        //   if i is ρ: -2 λ_i · S_i · b1[k]
        //   if i == k AND ρ: extra -2 λ_i · S_i · β
        if k < n_terms {
            let s_k_b1_i = s_b1[k].column(i);
            let lam = lambda[k];
            for r in 0..p {
                rhs[r] -= 2.0 * lam * s_k_b1_i[r];
            }
        }
        if i < n_terms {
            let s_i_b1_k = s_b1[i].column(k);
            let lam = lambda[i];
            for r in 0..p {
                rhs[r] -= 2.0 * lam * s_i_b1_k[r];
            }
        }
        if i == k && i < n_terms {
            // mgcv `tdist_gdi2_native:1467-1469`: extra -2λ_i·S_i·β
            // for the diagonal ρ entry (catches the second λ in
            // ρ_i's RHS — `2·λ_i·S_i·β` total counted twice via b1[i]
            // already gives one; the diagonal needs one more).
            let s_i_beta = &s_beta[i];
            let lam = lambda[i];
            for r in 0..p {
                rhs[r] -= 2.0 * lam * s_i_beta[r];
            }
        }
        // Level-2 shape×shape cross term: -X' · Dmu_th2[pair]
        if i >= n_terms && k >= n_terms {
            let ii = i - n_terms;
            let kk = k - n_terms;
            let pair = shape_pair_index(ii.min(kk), ii.max(kk), n_shape);
            let dmu_th2_p: Array1<f64> = lv2.dmu_th2.column(pair).to_owned();
            let xt_v: Array1<f64> = xs.t_dot_vec(dmu_th2_p.view());
            for r in 0..p {
                rhs[r] -= xt_v[r];
            }
        }
        // b2[i,k] = 0.5 · A_inv · rhs
        let b2_ik: Array1<f64> = a_inv.dot(&rhs);
        let b2_ik: Array1<f64> = &b2_ik * 0.5;
        // η2[i,k] = X · b2[i,k]
        let eta2_ik: Array1<f64> = xs.dot_vec(b2_ik.view());

        // ── d2[i,k]: second deriv of D ────────────────────────
        // Broadcast-expr form — see rhs_w build comment above for
        // why this beats indexed for-loops.
        let mut d2_ik = (dmu2_arr * &eta1_i * eta1_k).sum() + (dmu_arr * &eta2_ik).sum();
        if i >= n_terms && k >= n_terms {
            let ii = i - n_terms;
            let kk = k - n_terms;
            let pair = shape_pair_index(ii.min(kk), ii.max(kk), n_shape);
            d2_ik += lv2.dth2.column(pair).sum();
        }
        if i >= n_terms {
            let ii = i - n_terms;
            d2_ik += (&lv1.dmuth.column(ii) * &eta1_k).sum();
        }
        if k >= n_terms {
            let kk = k - n_terms;
            d2_ik += (&lv1.dmuth.column(kk) * &eta1_i).sum();
        }

        // ── p2[i,k]: second deriv of P = β'(Σ λ S)β ──────────
        // p2 = 2·b2'·s_beta_total + 2·b1[i]'·(Σ λ_m S_m · b1[k])
        //      + extra λ terms when i or k is ρ.
        let mut p2_ik = 0.0_f64;
        for r in 0..p {
            p2_ik += 2.0 * b2_ik[r] * s_beta_total[r];
        }
        // 2 · b1[i]' · (Σ λ_m S_m · b1[k])
        let mut s_b1_k = Array1::<f64>::zeros(p);
        for m in 0..n_terms {
            let s_m_b1_k = s_b1[m].column(k);
            for r in 0..p {
                s_b1_k[r] += lambda[m] * s_m_b1_k[r];
            }
        }
        for r in 0..p {
            p2_ik += 2.0 * b1[[r, i]] * s_b1_k[r];
        }
        if k < n_terms {
            let s_k_beta = &s_beta[k];
            let lam = lambda[k];
            let mut acc = 0.0_f64;
            for r in 0..p {
                acc += b1[[r, i]] * s_k_beta[r];
            }
            p2_ik += 2.0 * lam * acc;
        }
        if i < n_terms {
            let s_i_beta = &s_beta[i];
            let lam = lambda[i];
            let mut acc = 0.0_f64;
            for r in 0..p {
                acc += b1[[r, k]] * s_i_beta[r];
            }
            p2_ik += 2.0 * lam * acc;
        }
        if i == k && i < n_terms {
            let s_i_beta = &s_beta[i];
            let lam = lambda[i];
            let mut acc = 0.0_f64;
            for r in 0..p {
                acc += beta[r] * s_i_beta[r];
            }
            p2_ik += lam * acc;
        }

        // ── ldet2[i,k]: ½ ∂² log|A| via trace identity.
        //   ldet2 = tr(A_inv · a2[i,k]) - tr((A_inv·a1[i])·(A_inv·a1[k]))
        // Build w2[r] = ∂²(W's diag)/(∂θ_i ∂θ_k) — broadcast-expr form.
        let mut w2: Array1<f64> = &lv2.dmu4 * &eta1_i * eta1_k + dmu3 * &eta2_ik;
        if i >= n_terms {
            let ii = i - n_terms;
            w2 = w2 + &lv2.dmu3_th.column(ii) * &eta1_k;
        }
        if k >= n_terms {
            let kk = k - n_terms;
            w2 = w2 + &lv2.dmu3_th.column(kk) * &eta1_i;
        }
        if i >= n_terms && k >= n_terms {
            let ii = i - n_terms;
            let kk = k - n_terms;
            let pair = shape_pair_index(ii.min(kk), ii.max(kk), n_shape);
            w2 = w2 + lv2.dmu2_th2.column(pair);
        }
        // a2[i,k] = X' · diag(0.5·w2) · X  (+ λ_i·S_i if diagonal ρ),
        // so tr(A_inv · a2[i,k]) = 0.5·Σ w2·h (+ λ_i·tr(A_inv·S_i)).
        let mut tr_term1: f64 = 0.5 * (&w2 * h).sum();
        if i == k && i < n_terms {
            tr_term1 += lambda[i] * tr_ainv_s[i];
        }
        // tr((A_inv·a1[i])·(A_inv·a1[k])) — symmetric matrix prod.
        let tr_term2: f64 = ndarray::Zip::from(&ai_a1[i])
            .and(&ai_a1_t[k])
            .fold(0.0, |acc, a, b| acc + a * b);
        let ldet2_ik = tr_term1 - tr_term2;

        // ── Assemble Hessian entry ────────────────────────────
        (d2_ik + p2_ik) / (2.0 * phi) - ls2_full[[i, k]] + 0.5 * ldet2_ik
    }
}
