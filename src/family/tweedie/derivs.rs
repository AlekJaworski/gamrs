//! Tweedie's power map, unit deviance and saturated log-likelihood, with their
//! derivatives in μ, `ρ = log φ` and `p`.

/// Bounds of the profiled Tweedie power: mgcv `tw(a = 1.01, b = 1.99)`.
pub(crate) const TWEEDIE_P_MIN: f64 = 1.01;
pub(crate) const TWEEDIE_P_MAX: f64 = 1.99;

/// mgcv `tw()`'s map from the unbounded `p_transform` θ to the power:
/// `p = (a + b·e^θ) / (1 + e^θ)`. Smooth all the way to the bounds, so the
/// score flattens there and its derivative goes to zero with it — no clamp, no
/// region where θ moves and p does not.
pub(crate) fn tweedie_p_from_theta(theta: f64) -> f64 {
    let s = 1.0 / (1.0 + (-theta).exp());
    TWEEDIE_P_MIN + (TWEEDIE_P_MAX - TWEEDIE_P_MIN) * s
}

/// Inverse of [`tweedie_p_from_theta`]; `p` outside `(a, b)` maps to the nearest
/// representable end.
pub(crate) fn tweedie_theta_from_p(p: f64) -> f64 {
    let s = ((p - TWEEDIE_P_MIN) / (TWEEDIE_P_MAX - TWEEDIE_P_MIN)).clamp(1e-12, 1.0 - 1e-12);
    (s / (1.0 - s)).ln()
}

/// Tweedie unit deviance `D(y, μ; p)` for `1 < p < 2`.
pub(crate) fn tweedie_deviance(y: f64, mu: f64, p: f64) -> f64 {
    let mu = mu.max(1e-300);
    let twop = 2.0 - p;
    let onep = 1.0 - p;
    if y > 0.0 {
        2.0 * (y.powf(twop) / (onep * twop) - y * mu.powf(onep) / onep + mu.powf(twop) / twop)
    } else {
        2.0 * mu.powf(twop) / twop
    }
}

/// `Σ wᵢ·lsᵢ` with `ls = y^(2−p)/((1−p)(2−p)φ) − log y + log W` (mgcv
/// `ldTweedie(y, y, …)`), and its derivatives in `ρ = log φ` and `p`.
pub(crate) struct TweedieLs {
    pub ls: f64,
    pub d_rho: f64,
    pub d_p: f64,
    pub d_rho2: f64,
    pub d_rho_p: f64,
    pub d_p2: f64,
}

pub(crate) fn tweedie_ls_derivs(
    y: ndarray::ArrayView1<f64>,
    prior_w: Option<ndarray::ArrayView1<f64>>,
    phi: f64,
    p: f64,
) -> TweedieLs {
    let phi = phi.max(1e-12);
    let ys: Vec<f64> = y.to_vec();
    let ser = crate::special::tweedie_series_d2(&ys, phi, p);
    let (s, q) = (p - 1.0, 2.0 - p);
    let u = [
        1.0 / s + 1.0 / q,
        -1.0 / (s * s) + 1.0 / (q * q),
        2.0 / (s * s * s) + 2.0 / (q * q * q),
    ];
    let mut out = TweedieLs {
        ls: 0.0,
        d_rho: 0.0,
        d_p: 0.0,
        d_rho2: 0.0,
        d_rho_p: 0.0,
        d_p2: 0.0,
    };
    for (i, &yi) in ys.iter().enumerate() {
        if yi <= 0.0 {
            continue;
        }
        let w = prior_w.map_or(1.0, |w| w[i]);
        let (l, yq) = (yi.ln(), yi.powf(q));
        // l_base = T/φ with T = −y^q·u(p); ∂ˡ_p T = t_l.
        let t0 = -yq * u[0];
        let t1 = yq * (l * u[0] - u[1]);
        let t2 = -yq * (l * l * u[0] - 2.0 * l * u[1] + u[2]);
        out.ls += w * (t0 / phi - l + ser.log_w[i]);
        out.d_rho += w * (-t0 / phi + ser.d_rho[i]);
        out.d_p += w * (t1 / phi + ser.d_p[i]);
        out.d_rho2 += w * (t0 / phi + ser.d2_rho2[i]);
        out.d_rho_p += w * (-t1 / phi + ser.d2_rho_p[i]);
        out.d_p2 += w * (t2 / phi + ser.d2_p2[i]);
    }
    out
}

/// `(dp/dθ, d²p/dθ²)` at power `p`.
pub(crate) fn tweedie_dp_dtheta12(p: f64) -> (f64, f64) {
    let d1 = tweedie_dp_dtheta(p);
    (
        d1,
        d1 * (TWEEDIE_P_MIN + TWEEDIE_P_MAX - 2.0 * p) / (TWEEDIE_P_MAX - TWEEDIE_P_MIN),
    )
}

/// `d[k][l] = ∂ᵏ_μ ∂ˡ_p D(y, μ; p)` for `k ≤ 4`, `l ≤ 2`, from
/// `D/2 = T(y; p) − y·H(1−p) + H(2−p)` with `H(c) = μ^c/c`: then
/// `∂ᵏ_μ H = P_k(c)·μ^(c−k)`, `P_0 = 1/c`, `P_k = Π_{i<k}(c − i)`, and
/// `∂_p = −∂_c` on both `H` terms.
pub(crate) fn tweedie_deviance_derivs(y: f64, mu: f64, p: f64) -> [[f64; 3]; 5] {
    let lm = mu.max(1e-300).ln();
    // (P, P', P'') at c for k = 0..=4.
    let polys = |c: f64| -> [[f64; 3]; 5] {
        [
            [1.0 / c, -1.0 / (c * c), 2.0 / (c * c * c)],
            [1.0, 0.0, 0.0],
            [c - 1.0, 1.0, 0.0],
            [c * c - 3.0 * c + 2.0, 2.0 * c - 3.0, 2.0],
            [
                ((c - 6.0) * c + 11.0) * c - 6.0,
                (3.0 * c - 12.0) * c + 11.0,
                6.0 * c - 12.0,
            ],
        ]
    };
    // ∂ˡ_c [P_k(c)·μ^(c−k)], signed for ∂ˡ_p.
    let term = |c: f64, k: usize, l: usize| -> f64 {
        let pk = polys(c)[k];
        let e = ((c - k as f64) * lm).exp();
        let v = match l {
            0 => pk[0],
            1 => -(pk[1] + pk[0] * lm),
            _ => pk[2] + 2.0 * pk[1] * lm + pk[0] * lm * lm,
        };
        v * e
    };
    let mut d = [[0.0; 3]; 5];
    for (k, row) in d.iter_mut().enumerate() {
        for (l, v) in row.iter_mut().enumerate() {
            let mut e = term(2.0 - p, k, l);
            if y > 0.0 {
                e -= y * term(1.0 - p, k, l);
            }
            *v = 2.0 * e;
        }
    }
    if y > 0.0 {
        let (s, q) = (p - 1.0, 2.0 - p);
        let (l, yq) = (y.ln(), y.powf(q));
        let u = [
            1.0 / s + 1.0 / q,
            -1.0 / (s * s) + 1.0 / (q * q),
            2.0 / (s * s * s) + 2.0 / (q * q * q),
        ];
        d[0][0] += 2.0 * (-yq * u[0]);
        d[0][1] += 2.0 * yq * (l * u[0] - u[1]);
        d[0][2] += 2.0 * (-yq * (l * l * u[0] - 2.0 * l * u[1] + u[2]));
    }
    d
}

/// `dp/dθ` at power `p`: `(p − a)(b − p) / (b − a)`.
pub(crate) fn tweedie_dp_dtheta(p: f64) -> f64 {
    (p - TWEEDIE_P_MIN) * (TWEEDIE_P_MAX - p) / (TWEEDIE_P_MAX - TWEEDIE_P_MIN)
}
