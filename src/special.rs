//! Special functions — `log Γ(x)` (Lanczos), `ψ(x)` (digamma), `ψ'(x)` (trigamma).
//!
//! Ported from v0.x `src/pirls/mod.rs:756-963` so gamrs doesn't depend on
//! v0.x and remains WASM-friendly (no native libm needed). Accuracy
//! ~1e-13 across the practical range.

/// `log Γ(x)`. Lanczos approximation with reflection for x < 0.5.
pub fn log_gamma(x: f64) -> f64 {
    if x < 0.5 {
        // Reflection: Γ(x)·Γ(1-x) = π / sin(πx).
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - log_gamma(1.0 - x);
    }
    let g = 7.0;
    let coef = [
        0.999_999_999_999_809_9,
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];
    let x = x - 1.0;
    let mut a = coef[0];
    for (i, &c) in coef.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    let t = x + g + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Digamma `ψ(x) = d/dx ln Γ(x)`. Recurrence to push x ≥ 6, then asymptotic.
pub fn digamma(mut x: f64) -> f64 {
    let mut result = 0.0;
    while x < 6.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let xinv = 1.0 / x;
    let xinv2 = xinv * xinv;
    result += x.ln() - 0.5 * xinv;
    let mut t = xinv2;
    result -= t / 12.0;
    t *= xinv2;
    result += t / 120.0;
    t *= xinv2;
    result -= t / 252.0;
    t *= xinv2;
    result += t / 240.0;
    result
}

/// Trigamma `ψ'(x) = d²/dx² ln Γ(x)`. Recurrence to push x ≥ 6, then
/// asymptotic. Ported verbatim from `src/pirls/mod.rs::trigamma` so gamrs
/// matches v0.x byte-for-byte on the Gamma profile-φ Newton iteration.
pub fn trigamma(mut x: f64) -> f64 {
    let mut result = 0.0;
    while x < 6.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    let xinv = 1.0 / x;
    let xinv2 = xinv * xinv;
    result += xinv + 0.5 * xinv2;
    let mut t = xinv2 * xinv; // 1/x^3
    result += t / 6.0; // B2 = 1/6
    t *= xinv2;
    result -= t / 30.0; // B4 = -1/30
    t *= xinv2;
    result += t / 42.0; // B6 = 1/42
    t *= xinv2;
    result -= t / 30.0; // B8 = -1/30
    result
}

/// Tweedie series: returns `(log_W, ∂log_W/∂ρ, ∂²log_W/∂ρ², ∂log_W/∂p)`
/// per observation, where `ρ = log φ`. Ported verbatim from v0.x
/// `src/pirls/tweedie.rs::tweedie_series` (v0.2 Phase-1 port,
/// 2026-05-24).
///
/// The j-only pieces of the series (`log_gamma`, `digamma`) are cached
/// across observations — load-bearing for performance (~30 special-fn
/// calls vs ~8000 without cache).
///
/// Only `1 < p < 2` is supported (compound-Poisson-Gamma region).
/// Returns zeros for y ≤ 0 (no series needed at the point mass at 0).
pub fn tweedie_series(y: &[f64], phi: f64, p: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let s = tweedie_series_impl(y, phi, p, false);
    (s.log_w, s.d_rho, s.d2_rho2, s.d_p)
}

/// Per-observation `log W` and its derivatives in `ρ = log φ` and `p`.
pub struct TweedieSeries {
    pub log_w: Vec<f64>,
    pub d_rho: Vec<f64>,
    pub d2_rho2: Vec<f64>,
    pub d_p: Vec<f64>,
    /// Empty unless asked for.
    pub d2_rho_p: Vec<f64>,
    /// Empty unless asked for.
    pub d2_p2: Vec<f64>,
}

/// [`tweedie_series`] plus `∂²log W/∂ρ∂p` and `∂²log W/∂p²`.
pub fn tweedie_series_d2(y: &[f64], phi: f64, p: f64) -> TweedieSeries {
    tweedie_series_impl(y, phi, p, true)
}

fn tweedie_series_impl(y: &[f64], phi: f64, p: f64, second: bool) -> TweedieSeries {
    let n = y.len();
    let mut log_w_out = vec![0.0f64; n];
    let mut dlog_w_drho_out = vec![0.0f64; n];
    let mut d2_log_w_drho2_out = vec![0.0f64; n];
    let mut dlog_w_dp_out = vec![0.0f64; n];
    let n2 = if second { n } else { 0 };
    let mut d2_rho_p_out = vec![0.0f64; n2];
    let mut d2_p2_out = vec![0.0f64; n2];

    let onep = 1.0 - p;
    let onep2 = onep * onep; // (1-p)^2
    let inv_onep2 = 1.0 / onep2; // (1/(1-p))² — d²logW/drho² scale factor
    let twop = 2.0 - p;
    let alpha = twop / onep; // (2-p)/(1-p), negative for 1<p<2
    let rho = phi.ln();

    // w_base = j * (alpha*log(p-1) + rho/onep - log(2-p))
    let log_pm1 = (p - 1.0).ln(); // = log(-onep) = log(p-1)
    let w_base = alpha * log_pm1 + rho / onep - twop.ln();
    let wb1_base = -1.0 / onep; // multiply by j to get wb1_j
    let wp_base = (log_pm1 + rho) / onep2 - alpha / onep + 1.0 / twop;
    let onep3 = onep2 * onep;
    let wpp_base =
        1.0 / ((p - 1.0) * onep2) + 2.0 * (log_pm1 + rho) / onep3 - 1.0 / onep3 - alpha / onep2
            + 1.0 / (twop * twop);

    let log_eps = f64::EPSILON * f64::EPSILON; // ~5e-32
    let log_eps_ln = log_eps.ln();

    // Precompute the j-only pieces. Bound the cache to the maximum j any
    // observation will need (mode = y^(2-p)/(phi·(2-p))) plus a buffer
    // for the upsweep convergence tail.
    let mut j_max_obs: i64 = 1;
    for &yi in y.iter() {
        if yi > 0.0 {
            let xj = yi.powf(twop) / (phi * twop);
            let j_max = (xj.floor() as i64).max(1);
            if j_max > j_max_obs {
                j_max_obs = j_max;
            }
        }
    }
    let j_cache_size = (j_max_obs + 64).max(64) as usize;
    let mut wj0 = vec![0.0_f64; j_cache_size + 1];
    let mut wp1_const = vec![0.0_f64; j_cache_size + 1];
    let mut wpp_const = vec![0.0_f64; if second { j_cache_size + 1 } else { 0 }];
    // ∂²log w_j/∂p², less its `−2j·log y/(1−p)³` row part.
    let wpp_at_j = |jf: f64| -> f64 {
        let a = -jf * alpha;
        jf * wpp_base + jf * (-jf * trigamma(a) / (onep2 * onep2) + 2.0 * digamma(a) / onep3)
    };
    for j in 1..=j_cache_size {
        let jf = j as f64;
        let neg_j_alpha = -jf * alpha;
        wj0[j] = jf * w_base - log_gamma(jf + 1.0) - log_gamma(neg_j_alpha);
        wp1_const[j] = jf * wp_base + (jf / onep2) * digamma(neg_j_alpha);
        if second {
            wpp_const[j] = wpp_at_j(jf);
        }
    }
    let wpp_const_at = |j: usize| -> f64 {
        if j <= j_cache_size {
            wpp_const[j]
        } else {
            wpp_at_j(j as f64)
        }
    };

    // Closures: fall back to direct evaluation past the cache.
    let wj0_at = |j: usize| -> f64 {
        if j <= j_cache_size {
            wj0[j]
        } else {
            let jf = j as f64;
            jf * w_base - log_gamma(jf + 1.0) - log_gamma(-jf * alpha)
        }
    };
    let wp1_const_at = |j: usize| -> f64 {
        if j <= j_cache_size {
            wp1_const[j]
        } else {
            let jf = j as f64;
            jf * wp_base + (jf / onep2) * digamma(-jf * alpha)
        }
    };

    for i in 0..n {
        let yi = y[i];
        if yi <= 0.0 {
            log_w_out[i] = 0.0;
            dlog_w_drho_out[i] = 0.0;
            d2_log_w_drho2_out[i] = 0.0;
            dlog_w_dp_out[i] = 0.0;
            continue;
        }

        let logy_i = yi.ln();
        let alogy_i = alpha * logy_i;
        let logy1p2_i = logy_i / onep2;

        let x = yi.powf(twop) / (phi * twop);
        let j_max = (x.floor() as i64).max(1);
        let wmax_j = j_max as usize;
        let wmax_val = wj0_at(wmax_j) - (j_max as f64) * alogy_i;
        let wmin = wmax_val + log_eps_ln;

        let mut wi = 0.0f64;
        let mut w1i = 0.0f64;
        let mut s2i = 0.0f64;
        let mut wdlogwdp = 0.0f64;
        let (mut s_jp, mut s_p2, mut s_pp) = (0.0f64, 0.0f64, 0.0f64);
        let logy3 = 2.0 * logy_i / onep3;

        // Upsweep from j_max upward.
        let mut j = wmax_j;
        loop {
            let jf = j as f64;
            let wj = wj0_at(j) - jf * alogy_i;
            let wj_scaled = (wj - wmax_val).exp();
            wi += wj_scaled;
            w1i += wj_scaled * jf * wb1_base;
            s2i += wj_scaled * jf * jf;
            let wp1 = wp1_const_at(j) - jf * logy1p2_i;
            wdlogwdp += wj_scaled * wp1;
            if second {
                s_jp += wj_scaled * jf * wp1;
                s_p2 += wj_scaled * wp1 * wp1;
                s_pp += wj_scaled * (wpp_const_at(j) - jf * logy3);
            }
            if wj < wmin {
                break;
            }
            j += 1;
            if j > 10_000_000 {
                break;
            }
        }

        // Downsweep from j_max-1 down to 1.
        if wmax_j >= 1 {
            let mut j_ds: i64 = wmax_j as i64 - 1;
            while j_ds >= 1 {
                let jf = j_ds as f64;
                let ju = j_ds as usize;
                let wj = wj0_at(ju) - jf * alogy_i;
                let wj_scaled = (wj - wmax_val).exp();
                wi += wj_scaled;
                w1i += wj_scaled * jf * wb1_base;
                s2i += wj_scaled * jf * jf;
                let wp1 = wp1_const_at(ju) - jf * logy1p2_i;
                wdlogwdp += wj_scaled * wp1;
                if second {
                    s_jp += wj_scaled * jf * wp1;
                    s_p2 += wj_scaled * wp1 * wp1;
                    s_pp += wj_scaled * (wpp_const_at(ju) - jf * logy3);
                }
                if wj < wmin {
                    break;
                }
                j_ds -= 1;
            }
        }

        log_w_out[i] = wmax_val + wi.ln();
        dlog_w_drho_out[i] = -w1i / wi;
        let e_j = -onep * w1i / wi;
        let e_j_sq = s2i / wi;
        d2_log_w_drho2_out[i] = inv_onep2 * (e_j_sq - e_j * e_j);
        dlog_w_dp_out[i] = wdlogwdp / wi;
        if second {
            // E over the series weights: log W'' = E[ℓ''] + Var/Cov of ℓ'.
            let e_jj = -w1i / wi * onep;
            let e_p = wdlogwdp / wi;
            d2_rho_p_out[i] = e_jj / onep2 + (s_jp / wi - e_jj * e_p) / onep;
            d2_p2_out[i] = s_pp / wi + s_p2 / wi - e_p * e_p;
        }
    }

    TweedieSeries {
        log_w: log_w_out,
        d_rho: dlog_w_drho_out,
        d2_rho2: d2_log_w_drho2_out,
        d_p: dlog_w_dp_out,
        d2_rho_p: d2_rho_p_out,
        d2_p2: d2_p2_out,
    }
}

/// Tweedie saturated log-W per observation — `log W(y; φ, p)` summed over
/// the Dunn-Smyth series. Mirrors v0.x `src/pirls/tweedie.rs::tweedie_series`
/// but without the rho/p derivatives (those come from FD over shape
/// params at the `ShapeAwareEnvelopeScore` layer).
///
/// Only `1 < p < 2` is supported (the practical compound-Poisson-Gamma
/// region). Returns 0 for y ≤ 0 (no series needed).
pub fn tweedie_log_w(y: f64, phi: f64, p: f64) -> f64 {
    if y <= 0.0 {
        return 0.0;
    }
    if p <= 1.0 || p >= 2.0 {
        return 0.0; // Out-of-domain — caller's responsibility.
    }
    let onep = 1.0 - p; // negative
    let twop = 2.0 - p;
    let alpha = twop / onep; // negative
    let rho = phi.ln();
    let log_pm1 = (p - 1.0).ln();
    let w_base = alpha * log_pm1 + rho / onep - twop.ln();
    let log_eps_ln = (f64::EPSILON * f64::EPSILON).ln();

    let logy = y.ln();
    let alogy = alpha * logy;

    let x = y.powf(twop) / (phi * twop);
    let j_max = (x.floor() as i64).max(1);
    let wmax_j = j_max as usize;
    let wmax_val = {
        let jf = j_max as f64;
        jf * w_base - log_gamma(jf + 1.0) - log_gamma(-jf * alpha) - (j_max as f64) * alogy
    };
    let wmin = wmax_val + log_eps_ln;

    let mut wi = 0.0_f64;
    // Upsweep — cap at 1000 iterations from the mode upward. For
    // well-conditioned (φ, p, y) this is plenty (typically <20 iters);
    // the cap is a safety bound against pathological probes.
    let j_cap = wmax_j + 1000;
    let mut j = wmax_j;
    loop {
        let jf = j as f64;
        let wj = jf * w_base - log_gamma(jf + 1.0) - log_gamma(-jf * alpha) - jf * alogy;
        wi += (wj - wmax_val).exp();
        if wj < wmin || j > j_cap {
            break;
        }
        j += 1;
    }
    // Downsweep
    if wmax_j >= 2 {
        let mut j_ds: i64 = wmax_j as i64 - 1;
        while j_ds >= 1 {
            let jf = j_ds as f64;
            let wj = jf * w_base - log_gamma(jf + 1.0) - log_gamma(-jf * alpha) - jf * alogy;
            wi += (wj - wmax_val).exp();
            if wj < wmin {
                break;
            }
            j_ds -= 1;
        }
    }
    wmax_val + wi.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_gamma_known_values() {
        // log Γ(1) = log(1) = 0
        // log Γ(2) = log(1!) = 0
        // log Γ(3) = log(2!) = log 2
        // log Γ(5) = log(4!) = log 24
        assert!((log_gamma(1.0) - 0.0).abs() < 1e-12);
        assert!((log_gamma(2.0) - 0.0).abs() < 1e-12);
        assert!((log_gamma(3.0) - 2.0_f64.ln()).abs() < 1e-12);
        assert!((log_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn tweedie_series_log_w_matches_scalar() {
        // The 0th return slot of tweedie_series should match the simpler
        // single-obs `tweedie_log_w` to high precision.
        let ys = [0.0_f64, 0.3, 1.2, 5.0, 12.5];
        for &phi in &[0.5_f64, 1.0, 2.0] {
            for &p in &[1.3_f64, 1.5, 1.7] {
                let (lw, _, _, _) = tweedie_series(&ys, phi, p);
                for (i, &yi) in ys.iter().enumerate() {
                    let want = tweedie_log_w(yi, phi, p);
                    assert!(
                        (lw[i] - want).abs() < 1e-9,
                        "y={yi} phi={phi} p={p}: series={} scalar={}",
                        lw[i],
                        want,
                    );
                }
            }
        }
    }

    #[test]
    fn tweedie_series_dlog_w_drho_matches_fd() {
        // Central FD over ρ = log φ.
        let ys = [0.3_f64, 1.2, 5.0, 12.5];
        for &phi in &[0.5_f64, 1.0, 2.0] {
            for &p in &[1.3_f64, 1.5, 1.7] {
                let rho = phi.ln();
                let h = 1e-5;
                let phi_plus = (rho + h).exp();
                let phi_minus = (rho - h).exp();
                let (lw_p, _, _, _) = tweedie_series(&ys, phi_plus, p);
                let (lw_m, _, _, _) = tweedie_series(&ys, phi_minus, p);
                let (_, dr, _, _) = tweedie_series(&ys, phi, p);
                for i in 0..ys.len() {
                    let fd = (lw_p[i] - lw_m[i]) / (2.0 * h);
                    let rel = (dr[i] - fd).abs() / (fd.abs() + 1.0);
                    assert!(
                        rel < 1e-5,
                        "y={} phi={} p={}: analytic={} fd={}",
                        ys[i],
                        phi,
                        p,
                        dr[i],
                        fd,
                    );
                }
            }
        }
    }

    #[test]
    fn tweedie_series_second_derivatives_match_fd() {
        let ys = [0.3_f64, 1.2, 5.0, 12.5];
        for &phi in &[0.5_f64, 1.0, 2.0] {
            for &p in &[1.1_f64, 1.5, 1.9] {
                // Five-point stencil: a narrow step amplifies the series' ~1e-9 noise.
                let h = 1e-3;
                let c = tweedie_series_d2(&ys, phi, p);
                let at = |k: f64| tweedie_series_d2(&ys, phi, p + k * h);
                let (m2, m1, p1, p2) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
                let fd = |f: &dyn Fn(&TweedieSeries) -> f64| {
                    (f(&m2) - f(&p2) + 8.0 * (f(&p1) - f(&m1))) / (12.0 * h)
                };
                for i in 0..ys.len() {
                    let fd_rp = fd(&|s| s.d_rho[i]);
                    let fd_pp = fd(&|s| s.d_p[i]);
                    for (got, fd) in [(c.d2_rho_p[i], fd_rp), (c.d2_p2[i], fd_pp)] {
                        assert!(
                            (got - fd).abs() / (fd.abs() + 1.0) < 1e-6,
                            "y={} phi={phi} p={p}: analytic={got} fd={fd}",
                            ys[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tweedie_series_dlog_w_dp_matches_fd() {
        let ys = [0.3_f64, 1.2, 5.0, 12.5];
        for &phi in &[0.5_f64, 1.0, 2.0] {
            for &p in &[1.3_f64, 1.5, 1.7] {
                let h = 1e-5;
                let (lw_p, _, _, _) = tweedie_series(&ys, phi, p + h);
                let (lw_m, _, _, _) = tweedie_series(&ys, phi, p - h);
                let (_, _, _, dp) = tweedie_series(&ys, phi, p);
                for i in 0..ys.len() {
                    let fd = (lw_p[i] - lw_m[i]) / (2.0 * h);
                    let rel = (dp[i] - fd).abs() / (fd.abs() + 1.0);
                    assert!(
                        rel < 1e-4,
                        "y={} phi={} p={}: analytic={} fd={}",
                        ys[i],
                        phi,
                        p,
                        dp[i],
                        fd,
                    );
                }
            }
        }
    }

    #[test]
    fn digamma_matches_fd_of_log_gamma() {
        let h = 1e-5;
        for &x in &[0.5, 1.0, 2.5, 5.0, 10.0, 100.0] {
            let analytic = digamma(x);
            let fd = (log_gamma(x + h) - log_gamma(x - h)) / (2.0 * h);
            assert!(
                (analytic - fd).abs() < 1e-7,
                "x={x}: analytic={analytic} fd={fd}"
            );
        }
    }
}

/// Standard normal CDF `P[Z ≤ x]`: W. J. Cody's rational Chebyshev
/// approximations, as R's `pnorm` (`nmath/pnorm.c`, lower tail, not log).
pub fn pnorm(x: f64) -> f64 {
    const A: [f64; 5] = [
        2.2352520354606839287,
        161.02823106855587881,
        1067.6894854603709582,
        18154.981253343561249,
        0.065682337918207449113,
    ];
    const B: [f64; 4] = [
        47.20258190468824187,
        976.09855173777669322,
        10260.932208618978205,
        45507.789335026729956,
    ];
    const C: [f64; 9] = [
        0.39894151208813466764,
        8.8831497943883759412,
        93.506656132177855979,
        597.27027639480026226,
        2494.5375852903726711,
        6848.1904505362823326,
        11602.651437647350124,
        9842.7148383839780218,
        1.0765576773720192317e-8,
    ];
    const D: [f64; 8] = [
        22.266688044328115691,
        235.38790178262499861,
        1519.377599407554805,
        6485.558298266760755,
        18615.571640885098091,
        34900.952721145977266,
        38912.003286093271411,
        19685.429676859990727,
    ];
    const P: [f64; 6] = [
        0.21589853405795699,
        0.1274011611602473639,
        0.022235277870649807,
        0.001421619193227893466,
        2.9112874951168792e-5,
        0.02307344176494017303,
    ];
    const Q: [f64; 5] = [
        1.28426009614491121,
        0.468238212480865118,
        0.0659881378689285515,
        0.00378239633202758244,
        7.29751555083966205e-5,
    ];
    if x.is_nan() {
        return x;
    }
    let y = x.abs();
    // `exp(−x²/2)·temp` with x² split exactly, as R's `do_del`.
    let tail = |v: f64, temp: f64| {
        let xsq = (v * 16.0).trunc() / 16.0;
        let del = (v - xsq) * (v + xsq);
        (-xsq * xsq * 0.5).exp() * (-del * 0.5).exp() * temp
    };
    if y <= 0.67448975 {
        let (mut num, mut den) = (0.0, 0.0);
        if y > f64::EPSILON * 0.5 {
            let xsq = x * x;
            num = A[4] * xsq;
            den = xsq;
            for i in 0..3 {
                num = (num + A[i]) * xsq;
                den = (den + B[i]) * xsq;
            }
        }
        return 0.5 + x * (num + A[3]) / (den + B[3]);
    }
    let lower = if y <= 32f64.sqrt() {
        let (mut num, mut den) = (C[8] * y, y);
        for i in 0..7 {
            num = (num + C[i]) * y;
            den = (den + D[i]) * y;
        }
        tail(y, (num + C[7]) / (den + D[7]))
    } else if -38.4674 < x && x < 8.2924 || (x > 0.0 && x < 38.4674) {
        let xsq = 1.0 / (x * x);
        let (mut num, mut den) = (P[5] * xsq, xsq);
        for i in 0..4 {
            num = (num + P[i]) * xsq;
            den = (den + Q[i]) * xsq;
        }
        let temp = xsq * (num + P[4]) / (den + Q[4]);
        tail(x, (1.0 / (2.0 * std::f64::consts::PI).sqrt() - temp) / y)
    } else {
        0.0
    };
    // `lower` is the upper-tail mass of |x|.
    if x > 0.0 {
        1.0 - lower
    } else {
        lower
    }
}

/// Standard normal quantile: Wichura's AS 241 (`PPND16`, accurate to about
/// 1e-16), as R's `qnorm` (`nmath/qnorm.c`) for `p` in `(0, 1)`.
pub fn qnorm(p: f64) -> f64 {
    if p.is_nan() || p < 0.0 || p > 1.0 {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q
            * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r
                + 67265.770927008700853)
                * r
                + 45921.953931549871457)
                * r
                + 13731.693765509461125)
                * r
                + 1971.5909503065514427)
                * r
                + 133.14166789178437745)
                * r
                + 3.387132872796366608)
            / (((((((r * 5226.495278852854561 + 28729.085735721942674) * r
                + 39307.89580009271061)
                * r
                + 21213.794301586595867)
                * r
                + 5394.1960214247511077)
                * r
                + 687.1870074920579083)
                * r
                + 42.313330701600911252)
                * r
                + 1.0);
    }
    let lp = (if q > 0.0 { 1.0 - p } else { p }).ln();
    let mut r = (-lp).sqrt();
    let val = if r <= 5.0 {
        r -= 1.6;
        (((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r
            + 0.24178072517745061177)
            * r
            + 1.27045825245236838258)
            * r
            + 3.64784832476320460504)
            * r
            + 5.7694972214606914055)
            * r
            + 4.6303378461565452959)
            * r
            + 1.42343711074968357734)
            / (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r
                + 0.0151986665636164571966)
                * r
                + 0.14810397642748007459)
                * r
                + 0.68976733498510000455)
                * r
                + 1.6763848301838038494)
                * r
                + 2.05319162663775882187)
                * r
                + 1.0)
    } else {
        // p underflows below exp(−729) only past r = 27; doubles never get there.
        r -= 5.0;
        (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r
            + 0.0012426609473880784386)
            * r
            + 0.026532189526576123093)
            * r
            + 0.29656057182850489123)
            * r
            + 1.7848265399172913358)
            * r
            + 5.4637849111641143699)
            * r
            + 6.6579046435011037772)
            / (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r
                + 1.8463183175100546818e-5)
                * r
                + 7.868691311456132591e-4)
                * r
                + 0.0148753612908506148525)
                * r
                + 0.13692988092273580531)
                * r
                + 0.59983220655588793769)
                * r
                + 1.0)
    };
    if q < 0.0 {
        -val
    } else {
        val
    }
}
