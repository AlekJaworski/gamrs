use super::*;

// (y, μ, τ, ε, φ, mgcv l0) — mgcv shash `ll`$l0 at the param point (phiPen=1e-3,
// logeb b=1e-2), from scripts/r/gen_shash_deriv_fixture.R / fixture.
const MGCV_L0: [(f64, f64, f64, f64, f64, f64); 5] = [
    (1.5, 0.0, -0.5, 0.0, 0.0, -3.4770055902),
    (2.3, 1.0, 0.0, 0.2, 0.0, -1.5650796503),
    (-0.5, 0.5, -1.0, -0.1, 0.3, -4.4213844739),
    (0.7, -0.3, 0.2, 0.0, -0.2, -1.5338829988),
    (3.0, 2.0, 0.3, 0.4, 0.1, -1.4063734522),
];

#[test]
fn l0_matches_mgcv() {
    let d = ShashDensity::default();
    for &(y, mu, tau, eps, phi, l0_ref) in &MGCV_L0 {
        let l0 = d.l0(y, mu, tau, eps, phi);
        assert!(
            (l0 - l0_ref).abs() < 1e-9,
            "l0({y},{mu},{tau},{eps},{phi}) = {l0:.10} vs mgcv {l0_ref:.10}"
        );
    }
}

// A spread of (y, params) for the FD checks — varied skew/kurtosis/scale,
// y both above and below μ.
fn fd_points() -> Vec<(f64, [f64; 4])> {
    vec![
        (1.5, [0.0, -0.5, 0.0, 0.0]),
        (2.3, [1.0, 0.0, 0.2, 0.0]),
        (-0.5, [0.5, -1.0, -0.1, 0.3]),
        (0.7, [-0.3, 0.2, 0.0, -0.2]),
        (3.0, [2.0, 0.3, 0.4, 0.1]),
        (-1.2, [-1.0, -0.7, -0.3, 0.2]),
        (0.4, [0.0, 0.5, 0.15, -0.15]),
    ]
}

fn l0_p(d: &ShashDensity, y: f64, p: [f64; 4]) -> f64 {
    d.l0(y, p[0], p[1], p[2], p[3])
}
fn l1_p(d: &ShashDensity, y: f64, p: [f64; 4]) -> [f64; 4] {
    d.l1(y, p[0], p[1], p[2], p[3])
}

#[test]
fn gradient_matches_finite_difference() {
    let d = ShashDensity::default();
    let h = 1e-6;
    for (y, p) in fd_points() {
        let g = l1_p(&d, y, p);
        for k in 0..4 {
            let (mut pp, mut pm) = (p, p);
            pp[k] += h;
            pm[k] -= h;
            let fd = (l0_p(&d, y, pp) - l0_p(&d, y, pm)) / (2.0 * h);
            assert!(
                (g[k] - fd).abs() < 1e-6,
                "∂ℓ/∂θ{k} at y={y}, p={p:?}: analytic {} vs FD {}",
                g[k],
                fd
            );
        }
    }
}

#[test]
fn hessian_matches_finite_difference_and_is_symmetric() {
    let d = ShashDensity::default();
    let h = 1e-6;
    for (y, p) in fd_points() {
        let packed = d.l2(y, p[0], p[1], p[2], p[3]);
        // Unpack into a dense 4×4.
        let mut hess = [[0.0_f64; 4]; 4];
        for (idx, &(a, b)) in L2_INDEX.iter().enumerate() {
            hess[a][b] = packed[idx];
            hess[b][a] = packed[idx];
        }
        // l2[j][k] = ∂(l1[j])/∂θ_k — central FD of the gradient.
        for k in 0..4 {
            let (mut pp, mut pm) = (p, p);
            pp[k] += h;
            pm[k] -= h;
            let g_p = l1_p(&d, y, pp);
            let g_m = l1_p(&d, y, pm);
            for j in 0..4 {
                let fd = (g_p[j] - g_m[j]) / (2.0 * h);
                assert!(
                    (hess[j][k] - fd).abs() < 1e-5,
                    "∂²ℓ/∂θ{j}∂θ{k} at y={y}, p={p:?}: analytic {} vs FD {}",
                    hess[j][k],
                    fd
                );
            }
        }
    }
}

fn l2_p(d: &ShashDensity, y: f64, p: [f64; 4]) -> [f64; 10] {
    d.l2(y, p[0], p[1], p[2], p[3])
}

#[test]
fn l3_matches_finite_difference() {
    // l3[a,b,c] = ∂(l2[a,b])/∂θ_c. Central FD of each packed l2 component
    // w.r.t. each of the four params, compared to the unpacked symmetric
    // 4×4×4 l3. The FD oracle is the authority for the analytic l3 port.
    let d = ShashDensity::default();
    let h = 1e-5;
    let mut max_err = 0.0_f64;
    for (y, p) in fd_points() {
        let l3_packed = d.l3(y, p[0], p[1], p[2], p[3]);
        // Dense symmetric 4×4×4.
        let mut l3 = [[[0.0_f64; 4]; 4]; 4];
        for (idx, &(a, b, c)) in L3_INDEX.iter().enumerate() {
            let v = l3_packed[idx];
            for &(x, yy, zz) in &perms3(a, b, c) {
                l3[x][yy][zz] = v;
            }
        }
        // FD: differentiate each l2[pair] w.r.t. θ_c.
        for c in 0..4 {
            let (mut pp, mut pm) = (p, p);
            pp[c] += h;
            pm[c] -= h;
            let l2p = l2_p(&d, y, pp);
            let l2m = l2_p(&d, y, pm);
            for (idx, &(a, bb)) in L2_INDEX.iter().enumerate() {
                let fd = (l2p[idx] - l2m[idx]) / (2.0 * h);
                let err = (l3[a][bb][c] - fd).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1e-4,
                    "∂³ℓ/∂θ{a}∂θ{bb}∂θ{c} at y={y}, p={p:?}: analytic {} vs FD {} (err {err:.2e})",
                    l3[a][bb][c],
                    fd
                );
            }
        }
        // Full symmetry of the 4×4×4: all permutations equal.
        for a in 0..4 {
            for bb in 0..4 {
                for c in 0..4 {
                    for &(x, yy, zz) in &perms3(a, bb, c) {
                        assert!(
                            (l3[a][bb][c] - l3[x][yy][zz]).abs() < 1e-12,
                            "l3 asymmetry ({a},{bb},{c}) vs ({x},{yy},{zz})"
                        );
                    }
                }
            }
        }
    }
    eprintln!("l3 (param) vs FD max err {max_err:.2e}");
}

// ---- Phase 2: link chain + η-space derivatives -----------------------

/// mgcv's `logeb` bound `b` for the τ link (its default).
const B_LOGEB: f64 = 1e-2;

#[test]
fn logeb_third_derivative_matches_finite_difference() {
    let h = 1e-6;
    for &eta2 in &[-2.0, -1.0, -0.5, 0.0, 0.2, 0.5, 1.0, 2.0] {
        let d3 = logeb_d3tau(eta2, B_LOGEB);
        let fd = (logeb_d2tau(eta2 + h, B_LOGEB) - logeb_d2tau(eta2 - h, B_LOGEB)) / (2.0 * h);
        assert!(
            (d3 - fd).abs() < 1e-5,
            "d³τ/dη₂³ at η₂={eta2}: analytic {d3} vs FD {fd}"
        );
    }
}

// --- link function tests (analytic logeb derivatives vs finite diff) ---

#[test]
fn logeb_first_derivative_matches_finite_difference() {
    let h = 1e-6;
    for &eta2 in &[-2.0, -1.0, -0.5, 0.0, 0.2, 0.5, 1.0, 2.0] {
        let d = logeb_dtau(eta2, B_LOGEB);
        let fd = (logeb_linkinv(eta2 + h, B_LOGEB) - logeb_linkinv(eta2 - h, B_LOGEB)) / (2.0 * h);
        assert!(
            (d - fd).abs() < 1e-6,
            "dτ/dη₂ at η₂={eta2}: analytic {d} vs FD {fd}"
        );
    }
}

#[test]
fn logeb_second_derivative_matches_finite_difference() {
    let h = 1e-6;
    for &eta2 in &[-2.0, -1.0, -0.5, 0.0, 0.2, 0.5, 1.0, 2.0] {
        let d2 = logeb_d2tau(eta2, B_LOGEB);
        let fd = (logeb_dtau(eta2 + h, B_LOGEB) - logeb_dtau(eta2 - h, B_LOGEB)) / (2.0 * h);
        assert!(
            (d2 - fd).abs() < 1e-5,
            "d²τ/dη₂² at η₂={eta2}: analytic {d2} vs FD {fd}"
        );
    }
}

// (y, η₁, η₂, η₃, η₄, mgcv l0) — mgcv shash `ll`$l0 at the RAW eta point
// (phiPen=1e-3, logeb b=1e-2), from gen_shash_deriv_eta_fixture.R / fixture.
// l0 already includes the logeb link + phiPen, so default().l0 at
// linkinv(eta, b=1e-2) must reproduce it.
const MGCV_L0_ETA: [(f64, f64, f64, f64, f64, f64); 4] = [
    (1.5, 0.0, -0.5, 0.0, 0.0, -3.3949604535092),
    (2.3, 1.0, 0.0, 0.2, 0.0, -1.5633689866257),
    (-0.5, 0.5, -1.0, -0.1, 0.3, -4.1366571933330),
    (0.7, -0.3, 0.2, 0.0, -0.2, -1.5361966478388),
];

#[test]
fn l0_at_eta_matches_mgcv() {
    let d = ShashDensity::default();
    for &(y, e1, e2, e3, e4, l0_ref) in &MGCV_L0_ETA {
        let [mu, tau, eps, phi] = ShashDensity::linkinv([e1, e2, e3, e4], B_LOGEB);
        let l0 = d.l0(y, mu, tau, eps, phi);
        assert!(
            (l0 - l0_ref).abs() < 1e-9,
            "l0@η({y},{e1},{e2},{e3},{e4}) = {l0:.13} vs mgcv {l0_ref:.13}"
        );
    }
}

// Spread of (y, η) for the FD checks — skew/kurtosis ±, scales, y above/below μ.
fn eta_fd_points() -> Vec<(f64, [f64; 4])> {
    vec![
        (1.5, [0.0, -0.5, 0.0, 0.0]),
        (2.3, [1.0, 0.0, 0.2, 0.0]),
        (-0.5, [0.5, -1.0, -0.1, 0.3]),
        (0.7, [-0.3, 0.2, 0.0, -0.2]),
        (3.0, [2.0, 0.3, 0.4, 0.1]),
        (-1.2, [-1.0, -0.7, -0.3, 0.2]),
        (0.4, [0.0, 0.5, 0.15, -0.15]),
        (2.1, [1.5, -0.2, -0.25, 0.05]),
    ]
}

fn l0_eta(d: &ShashDensity, y: f64, eta: [f64; 4]) -> f64 {
    let [mu, tau, eps, phi] = ShashDensity::linkinv(eta, B_LOGEB);
    d.l0(y, mu, tau, eps, phi)
}

#[test]
fn eta_gradient_matches_finite_difference() {
    let d = ShashDensity::default();
    let h = 1e-6;
    for (y, eta) in eta_fd_points() {
        let g = d.l1_eta(y, eta, B_LOGEB);
        for k in 0..4 {
            let (mut ep, mut em) = (eta, eta);
            ep[k] += h;
            em[k] -= h;
            let fd = (l0_eta(&d, y, ep) - l0_eta(&d, y, em)) / (2.0 * h);
            assert!(
                (g[k] - fd).abs() < 1e-6,
                "∂ℓ/∂η{k} at y={y}, η={eta:?}: analytic {} vs FD {}",
                g[k],
                fd
            );
        }
    }
}

#[test]
fn eta_hessian_matches_finite_difference_and_is_symmetric() {
    let d = ShashDensity::default();
    let h = 1e-6;
    for (y, eta) in eta_fd_points() {
        let packed = d.l2_eta(y, eta, B_LOGEB);
        let mut hess = [[0.0_f64; 4]; 4];
        for (idx, &(a, b)) in L2_INDEX.iter().enumerate() {
            hess[a][b] = packed[idx];
            hess[b][a] = packed[idx];
        }
        for k in 0..4 {
            let (mut ep, mut em) = (eta, eta);
            ep[k] += h;
            em[k] -= h;
            let g_p = d.l1_eta(y, ep, B_LOGEB);
            let g_m = d.l1_eta(y, em, B_LOGEB);
            for j in 0..4 {
                let fd = (g_p[j] - g_m[j]) / (2.0 * h);
                assert!(
                    (hess[j][k] - fd).abs() < 1e-5,
                    "∂²ℓ/∂η{j}∂η{k} at y={y}, η={eta:?}: analytic {} vs FD {}",
                    hess[j][k],
                    fd
                );
            }
        }
    }
}

#[test]
fn eta_third_derivative_matches_finite_difference() {
    // l3_eta[a,b,c] = ∂(l2_eta[a,b])/∂η_c. Central FD of each packed
    // l2_eta component w.r.t. each η_c, compared to the unpacked symmetric
    // 4×4×4 l3_eta. This FD test is the authority for the η-space
    // chain-rule + the param-space l3 port together.
    let d = ShashDensity::default();
    let h = 1e-5;
    let mut max_err = 0.0_f64;
    for (y, eta) in eta_fd_points() {
        let l3_packed = d.l3_eta(y, eta, B_LOGEB);
        let mut l3 = [[[0.0_f64; 4]; 4]; 4];
        for (idx, &(a, b, c)) in L3_INDEX.iter().enumerate() {
            let v = l3_packed[idx];
            for &(x, yy, zz) in &perms3(a, b, c) {
                l3[x][yy][zz] = v;
            }
        }
        for c in 0..4 {
            let (mut ep, mut em) = (eta, eta);
            ep[c] += h;
            em[c] -= h;
            let l2p = d.l2_eta(y, ep, B_LOGEB);
            let l2m = d.l2_eta(y, em, B_LOGEB);
            for (idx, &(a, bb)) in L2_INDEX.iter().enumerate() {
                let fd = (l2p[idx] - l2m[idx]) / (2.0 * h);
                let err = (l3[a][bb][c] - fd).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1e-4,
                    "∂³ℓ/∂η{a}∂η{bb}∂η{c} at y={y}, η={eta:?}: analytic {} vs FD {} (err {err:.2e})",
                    l3[a][bb][c],
                    fd
                );
            }
        }
        // Full symmetry.
        for a in 0..4 {
            for bb in 0..4 {
                for c in 0..4 {
                    for &(x, yy, zz) in &perms3(a, bb, c) {
                        assert!(
                            (l3[a][bb][c] - l3[x][yy][zz]).abs() < 1e-12,
                            "l3_eta asymmetry ({a},{bb},{c}) vs ({x},{yy},{zz})"
                        );
                    }
                }
            }
        }
    }
    eprintln!("l3_eta vs FD max err {max_err:.2e}");
}

// --- η-space l1/l2 vs the mgcv-fixture finite-difference values ---------
//
// Embedded straight from tests/fixtures/shash_derivs_eta_mgcv.json. These
// are mgcv's own central-FD of l0-at-η (fd_h=1e-4), so the analytic values
// are compared to FD tolerances: ~1e-4 for l1, ~1e-3 for the second-FD l2.

// (y, η₁..₄, l1[4]) from the fixture.
const MGCV_L1_ETA: [(f64, [f64; 4], [f64; 4]); 4] = [
    (
        1.5,
        [0.0, -0.5, 0.0, 0.0],
        [3.9462255280, 4.8395476772, 5.4749160273, -2.9612197370],
    ),
    (
        2.3,
        [1.0, 0.0, 0.2, 0.0],
        [0.8930466406, 0.1593669700, 0.6804882557, 0.4324443319],
    ),
    (
        -0.5,
        [0.5, -1.0, -0.1, 0.3],
        [-11.2020920588, 9.9321094349, -8.6560445409, -5.4583237201],
    ),
    (
        0.7,
        [-0.3, 0.2, 0.0, -0.2],
        [0.7115936640, -0.2860642369, 0.3740611482, 0.4438304615],
    ),
];

// (y, η₁..₄, l2[10]) from the fixture (lower-tri mm,mt,me,mp,tt,te,tp,ee,ep,pp).
const MGCV_L2_ETA: [(f64, [f64; 4], [f64; 10]); 4] = [
    (
        1.5,
        [0.0, -0.5, 0.0, 0.0],
        [
            -2.63081663,
            -7.76443715,
            -7.82738701,
            8.17982712,
            -11.37925265,
            -11.55064273,
            12.07072816,
            -12.69415399,
            8.84940395,
            -5.90308433,
        ],
    ),
    (
        2.3,
        [1.0, 0.0, 0.2, 0.0],
        [
            -0.60787957,
            -1.66662378,
            -1.47728817,
            0.31162296,
            -2.14358142,
            -1.90146005,
            0.40109889,
            -2.43196816,
            0.68313894,
            -0.51939311,
        ],
    ),
    (
        -0.5,
        [0.5, -1.0, -0.1, 0.3],
        [
            -18.94629031,
            29.35055217,
            -23.01254414,
            -24.55116155,
            -28.31099621,
            22.40355266,
            23.90145328,
            -19.13786756,
            -13.82106343,
            -8.30274107,
        ],
    ),
    (
        0.7,
        [-0.3, 0.2, 0.0, -0.2],
        [
            -0.42720807,
            -1.12955377,
            -0.91944615,
            -0.26398329,
            -1.12270393,
            -0.91197950,
            -0.26183952,
            -1.59469642,
            0.22378650,
            -0.47890767,
        ],
    ),
];

#[test]
fn eta_gradient_matches_mgcv_fixture() {
    let d = ShashDensity::default();
    for &(y, eta, l1_ref) in &MGCV_L1_ETA {
        let g = d.l1_eta(y, eta, B_LOGEB);
        for k in 0..4 {
            assert!(
                (g[k] - l1_ref[k]).abs() < 1e-4,
                "η-l1[{k}] at y={y}, η={eta:?}: analytic {} vs mgcv-FD {}",
                g[k],
                l1_ref[k]
            );
        }
    }
}

#[test]
fn eta_hessian_matches_mgcv_fixture() {
    let d = ShashDensity::default();
    for &(y, eta, l2_ref) in &MGCV_L2_ETA {
        let h = d.l2_eta(y, eta, B_LOGEB);
        for idx in 0..10 {
            assert!(
                (h[idx] - l2_ref[idx]).abs() < 1e-3,
                "η-l2[{idx}] at y={y}, η={eta:?}: analytic {} vs mgcv-FD {}",
                h[idx],
                l2_ref[idx]
            );
        }
    }
}
