//! The shash GAMLSS outer REML criterion: finite, FD-consistent gradient,
//! ascent, and mgcv parity on a two-smooth fixture.

use gamrs::gamlss::shash::ShashDensity;
use gamrs::gamlss::shash_inner::ShashInnerOpts;
use gamrs::gamlss::shash_reml::*;
use ndarray::{arr2, Array1, Array2};

fn frac(v: f64) -> f64 {
    v - v.floor()
}
fn pnormal(u1: f64, u2: f64) -> f64 {
    (-2.0 * u1.max(1e-12).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// A synthetic shash REML problem: μ block = intercept + 2 smooth-ish
/// covariates, τ block = intercept + 1 covariate, ε/φ intercept-only. ONE
/// SPD penalty on the μ and τ blocks (a ridge on the non-intercept
/// directions, with a zero null direction on the intercept ⇒ rank = p−1),
/// none on ε/φ. Returns the problem (response embedded) and a flat β
/// warm-start.
fn make_problem() -> (ShashProblem, Array1<f64>) {
    let n = 80usize;
    let pw = [3usize, 2, 1, 1];
    let mut x: [Array2<f64>; 4] = [
        Array2::zeros((n, pw[0])),
        Array2::zeros((n, pw[1])),
        Array2::zeros((n, pw[2])),
        Array2::zeros((n, pw[3])),
    ];
    for i in 0..n {
        let c1 = frac((i as f64 + 0.5) * 0.6180339887498949);
        let c2 = frac((i as f64 + 0.5) * 0.3819660112501051 + 0.137);
        x[0][[i, 0]] = 1.0;
        x[0][[i, 1]] = c1;
        x[0][[i, 2]] = c2 - 0.5;
        x[1][[i, 0]] = 1.0;
        x[1][[i, 1]] = c1 - 0.5;
        x[2][[i, 0]] = 1.0;
        x[3][[i, 0]] = 1.0;
    }
    // μ penalty: rank-2 diag penalising the two non-intercept directions,
    // null on the intercept (so rank = 2 < p = 3).
    let s0_mu = arr2(&[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    // τ penalty: rank-1 penalising the single non-intercept direction.
    let s0_tau = arr2(&[[0.0, 0.0], [0.0, 1.0]]);
    let penalties = [
        Some(ShashPenalty { s0: s0_mu, rank: 2 }),
        Some(ShashPenalty {
            s0: s0_tau,
            rank: 1,
        }),
        None,
        None,
    ];

    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let c1 = x[0][[i, 1]];
        let mu = 0.4 + 1.1 * c1 + 0.6 * x[0][[i, 2]];
        let sg = (0.1 + 0.3 * x[1][[i, 1]]).exp() * 0.4;
        let u1 = frac((i as f64 + 0.5) * 0.7548776662466927 + 0.31);
        let u2 = frac((i as f64 + 0.5) * 0.5698402909980532 + 0.59);
        y[i] = mu + sg * pnormal(u1, u2);
    }

    let problem = ShashProblem {
        x,
        y,
        penalties,
        b: 1e-2,
    };
    // A reasonable flat warm-start (block widths 3,2,1,1 = 7).
    let beta0 = Array1::from(vec![0.4, 1.0, 0.5, 0.1, 0.2, 0.0, 0.0]);
    (problem, beta0)
}

/// FD gradient of `laml` w.r.t. each ρ at a given point (central diff).
fn fd_laml_grad(
    density: &ShashDensity,
    problem: &ShashProblem,
    rho: &[f64],
    beta0: ndarray::ArrayView1<f64>,
    h: f64,
) -> Vec<f64> {
    let opts = ShashInnerOpts::default();
    let mut g = vec![0.0; rho.len()];
    for i in 0..rho.len() {
        let mut rp = rho.to_vec();
        let mut rm = rho.to_vec();
        rp[i] += h;
        rm[i] -= h;
        let vp = reml_eval(density, problem, &rp, beta0, opts).unwrap().laml;
        let vm = reml_eval(density, problem, &rm, beta0, opts).unwrap().laml;
        g[i] = (vp - vm) / (2.0 * h);
    }
    g
}

#[test]
fn reml_eval_is_finite_and_edf_in_bounds() {
    let (problem, beta0) = make_problem();
    let d = ShashDensity::default();
    let tp = problem.total_p();
    // Mp = total_p − Σ rank = 7 − (2 + 1) = 4.
    let mp = tp - 3;
    for rho in [vec![-1.0, 0.5], vec![1.5, -0.5], vec![0.0, 0.0]] {
        let e = reml_eval(&d, &problem, &rho, beta0.view(), ShashInnerOpts::default())
            .expect("reml_eval");
        assert!(e.laml.is_finite(), "laml not finite at {rho:?}: {}", e.laml);
        assert!(e.edf.is_finite(), "edf not finite at {rho:?}: {}", e.edf);
        assert!(e.inner_converged, "inner did not converge at {rho:?}");
        assert!(
            e.edf > mp as f64 && e.edf < tp as f64 + 1e-6,
            "edf {} not in (Mp={}, total_p={}) at {rho:?}",
            e.edf,
            mp,
            tp
        );
    }
}

#[test]
fn fd_gradient_of_laml_is_finite_and_consistent() {
    let (problem, beta0) = make_problem();
    let d = ShashDensity::default();
    // FD gradient finite at an arbitrary point.
    let g0 = fd_laml_grad(&d, &problem, &[0.3, -0.2], beta0.view(), 1e-3);
    for (i, gi) in g0.iter().enumerate() {
        assert!(gi.is_finite(), "FD grad[{i}] not finite: {gi}");
    }
    // At the fit_reml optimum the FD gradient is ~0.
    let fit = fit_reml(
        &d,
        &problem,
        &[0.0, 0.0],
        beta0.view(),
        ShashRemlOpts::default(),
    )
    .expect("fit_reml");
    let g = fd_laml_grad(
        &d,
        &problem,
        fit.rho.as_slice().unwrap(),
        fit.eval.beta.view(),
        1e-3,
    );
    let gnorm = g.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    assert!(
        gnorm < 1e-3,
        "FD gradient at fit_reml optimum not ~0: {gnorm} (rho={:?})",
        fit.rho
    );
}

#[test]
fn reml_grad_matches_finite_difference() {
    // The core phase-5b correctness gate: analytic ∂V/∂ρ vs central FD of
    // reml_eval(...).laml. FD-of-laml itself carries ~1e-5 error (each laml
    // is a full inner solve), so the tolerance is ~1e-3. β̂ comes from a
    // converged reml_eval; every FD probe is warm-started from it.
    let (problem, beta0) = make_problem();
    let d = ShashDensity::default();
    let inner = ShashInnerOpts {
        grad_tol: 1e-10,
        ..Default::default()
    };
    let h = 1e-4;
    let mut max_err = 0.0_f64;
    for rho in [vec![0.3, -0.2], vec![-0.5, 0.8]] {
        // Converged β̂ at this ρ (the analytic gradient assumes stationarity).
        let centre = reml_eval(&d, &problem, &rho, beta0.view(), inner).expect("centre");
        let beta_hat = centre.beta.clone();
        let g_analytic = reml_grad(&d, &problem, &rho, beta_hat.view()).expect("reml_grad");

        for i in 0..rho.len() {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[i] += h;
            rm[i] -= h;
            let vp = reml_eval(&d, &problem, &rp, beta_hat.view(), inner)
                .expect("vp")
                .laml;
            let vm = reml_eval(&d, &problem, &rm, beta_hat.view(), inner)
                .expect("vm")
                .laml;
            let fd = (vp - vm) / (2.0 * h);
            let err = (g_analytic[i] - fd).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-3,
                "∂V/∂ρ[{i}] at rho={rho:?}: analytic {} vs FD {} (err {err:.2e})",
                g_analytic[i],
                fd
            );
        }
    }
    eprintln!("reml_grad vs FD max err {max_err:.2e}");
}

#[test]
fn fit_reml_increases_laml() {
    let (problem, beta0) = make_problem();
    let d = ShashDensity::default();
    let rho0 = vec![0.0, 0.0];
    let v0 = reml_eval(&d, &problem, &rho0, beta0.view(), ShashInnerOpts::default())
        .unwrap()
        .laml;
    let fit =
        fit_reml(&d, &problem, &rho0, beta0.view(), ShashRemlOpts::default()).expect("fit_reml");
    assert!(
        fit.eval.laml >= v0 - 1e-9,
        "fit_reml did not increase laml: {} < {}",
        fit.eval.laml,
        v0
    );
    assert!(
        fit.converged,
        "fit_reml did not converge (iters={})",
        fit.n_iter
    );
}

// --- the mgcv confrontation (the real TDD oracle for this project) ------
//
// Feeds gamrs mgcv's OWN per-block design + penalty from a fitted 2-smooth
// shash GAMLSS (scripts/r/gen_shash_reml_fixture.R) and confronts the
// REML-selected smoothing params, total EDF and fitted linear predictors.

#[derive(serde::Deserialize)]
struct RemlFixture {
    n: usize,
    b: f64,
    log_sp: Vec<f64>,
    edf_total: f64,
    p: Vec<usize>,
    rank: Vec<usize>,
    #[serde(rename = "X1")]
    x1: Vec<f64>,
    #[serde(rename = "X2")]
    x2: Vec<f64>,
    #[serde(rename = "X3")]
    x3: Vec<f64>,
    #[serde(rename = "X4")]
    x4: Vec<f64>,
    #[serde(rename = "S1")]
    s1: Vec<f64>,
    #[serde(rename = "S2")]
    s2: Vec<f64>,
    eta: Vec<f64>,
    y: Vec<f64>,
}

fn load_reml_fixture() -> RemlFixture {
    let mut p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures/shash_reml_mgcv.json");
    let txt = std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("missing fixture {}: {e}", p.display()));
    serde_json::from_str(&txt).expect("malformed shash_reml fixture")
}

fn mat(flat: &[f64], rows: usize, cols: usize) -> Array2<f64> {
    Array2::from_shape_vec((rows, cols), flat.to_vec()).expect("shape")
}

#[test]
fn fit_reml_matches_mgcv_two_smooth_shash() {
    let fx = load_reml_fixture();
    let n = fx.n;
    let x = [
        mat(&fx.x1, n, fx.p[0]),
        mat(&fx.x2, n, fx.p[1]),
        mat(&fx.x3, n, fx.p[2]),
        mat(&fx.x4, n, fx.p[3]),
    ];
    let penalties = [
        Some(ShashPenalty {
            s0: mat(&fx.s1, fx.p[0], fx.p[0]),
            rank: fx.rank[0],
        }),
        Some(ShashPenalty {
            s0: mat(&fx.s2, fx.p[1], fx.p[1]),
            rank: fx.rank[1],
        }),
        None,
        None,
    ];
    let y = Array1::from(fx.y.clone());
    let problem = ShashProblem {
        x: x.clone(),
        y: y.clone(),
        penalties,
        b: fx.b,
    };
    let d = ShashDensity::default();

    // Warm-start β from the phase-3 initialiser on mgcv's own designs.
    let init = gamrs::gamlss::shash_init::shash_init(
        x[0].view(),
        x[1].view(),
        x[2].view(),
        x[3].view(),
        y.view(),
        0.0,
    )
    .expect("init");
    let mut beta0 = Array1::<f64>::zeros(problem.total_p());
    let off = [0, fx.p[0], fx.p[0] + fx.p[1], fx.p[0] + fx.p[1] + fx.p[2]];
    beta0
        .slice_mut(ndarray::s![off[0]..off[0] + fx.p[0]])
        .assign(&init.beta_mu);
    beta0
        .slice_mut(ndarray::s![off[1]..off[1] + fx.p[1]])
        .assign(&init.beta_tau);

    let fit = fit_reml(
        &d,
        &problem,
        &[0.0, 0.0],
        beta0.view(),
        ShashRemlOpts::default(),
    )
    .expect("fit_reml");
    assert!(
        fit.converged,
        "outer REML did not converge (iters={})",
        fit.n_iter
    );
    assert!(
        fit.eval.inner_converged,
        "inner solve did not converge at ρ̂"
    );

    // 1) Selected log-smoothing-params ≈ mgcv's. gamrs recovers these to
    //    ~1e-5 here (the fixture is bs="cr", matching gamrs); 1e-3 leaves
    //    margin for FD-Newton + cross-platform FP.
    for k in 0..2 {
        assert!(
            (fit.rho[k] - fx.log_sp[k]).abs() < 1e-3,
            "log sp[{k}] = {} vs mgcv {} (sp ratio {:.4}x)",
            fit.rho[k],
            fx.log_sp[k],
            (fit.rho[k] - fx.log_sp[k]).exp()
        );
    }

    // 2) Total EDF ≈ mgcv's sum(edf) (same definition: p − tr(Hp⁻¹S));
    //    matches to ~5 dp in practice.
    assert!(
        (fit.eval.edf - fx.edf_total).abs() < 1e-2,
        "EDF = {} vs mgcv {}",
        fit.eval.edf,
        fx.edf_total
    );

    // 3) Fitted linear predictors ηᵦ = Xᵦ·β̂ᵦ ≈ mgcv's (we fit in mgcv's own
    //    extracted basis, so directly comparable; agrees to ~1e-6).
    let eta_mgcv = mat(&fx.eta, n, 4); // n×4
    let pblk = fx.p.clone();
    for b in 0..4 {
        let beta_b = fit
            .eval
            .beta
            .slice(ndarray::s![off[b]..off[b] + pblk[b]])
            .to_owned();
        let eta_b = x[b].dot(&beta_b);
        let mut max_abs = 0.0_f64;
        for i in 0..n {
            max_abs = max_abs.max((eta_b[i] - eta_mgcv[[i, b]]).abs());
        }
        assert!(
            max_abs < 1e-3,
            "fitted η block {b}: max|gamrs − mgcv| = {max_abs}",
        );
    }
}

#[test]
fn edf_decreases_as_penalty_grows() {
    let (problem, beta0) = make_problem();
    let d = ShashDensity::default();
    let light = reml_eval(
        &d,
        &problem,
        &[-1.0, -1.0],
        beta0.view(),
        ShashInnerOpts::default(),
    )
    .expect("light");
    let heavy = reml_eval(
        &d,
        &problem,
        &[5.0, 5.0],
        beta0.view(),
        ShashInnerOpts::default(),
    )
    .expect("heavy");
    assert!(
        heavy.edf < light.edf,
        "EDF did not decrease as penalty grew: heavy {} vs light {}",
        heavy.edf,
        light.edf
    );
}
