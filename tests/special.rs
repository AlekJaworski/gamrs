//! `log Γ`, `ψ` and the Tweedie series against known values and central
//! differences.

use gamrs::special::*;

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
            for (i, &yi) in ys.iter().enumerate() {
                let fd_rp = fd(&|s| s.d_rho[i]);
                let fd_pp = fd(&|s| s.d_p[i]);
                for (got, fd) in [(c.d2_rho_p[i], fd_rp), (c.d2_p2[i], fd_pp)] {
                    assert!(
                        (got - fd).abs() / (fd.abs() + 1.0) < 1e-6,
                        "y={yi} phi={phi} p={p}: analytic={got} fd={fd}"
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
