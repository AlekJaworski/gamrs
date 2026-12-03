//! `fit_quantile_qgam` against qgam 2.0.0 (`qgam()` with its defaults, REML
//! pilot) on synthetic fixtures from scripts/r/gen_qgam_calibration_fixtures.R.

use std::path::PathBuf;

use ndarray::{Array1, Array2};
use serde::Deserialize;

use gamrs::design::{Additive, TermSpec};
use gamrs::fit_quantile_qgam;

#[derive(Deserialize)]
struct Fixture {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    k: usize,
    tau: f64,
    err: f64,
    log_sigma: f64,
    fitted: Vec<f64>,
}

fn load(name: &str) -> Fixture {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push(format!("tests/fixtures/{name}.json"));
    let txt = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    serde_json::from_str(&txt).expect("malformed fixture")
}

fn problem(fx: &Fixture) -> (Additive, Array2<f64>, Array1<f64>) {
    let d = fx.x[0].len();
    let x = Array2::from_shape_fn((fx.x.len(), d), |(i, j)| fx.x[i][j]);
    let terms = (0..d)
        .map(|col| TermSpec::Cr {
            col,
            k: fx.k,
            pc: None,
            by: None,
        })
        .collect();
    (Additive { terms }, x, Array1::from_vec(fx.y.clone()))
}

fn check(name: &str) {
    let fx = load(name);
    let (design, x, y) = problem(&fx);
    let (fit, cal) = fit_quantile_qgam(&design, x.view(), y.view(), fx.tau).expect("fit");
    let curve = fit.predict(x.view()).expect("predict");
    let max_rel = curve
        .iter()
        .zip(&fx.fitted)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1e-8))
        .fold(0.0, f64::max);
    let scale = fx.y.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let max_abs = curve.iter().zip(&fx.fitted).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    eprintln!(
        "{name}: err {:.6} (qgam {:.6}), log σ {:.5} (qgam {:.5}), curve max |Δ|/max|y| {:.2e}, max rel {max_rel:.2e}",
        cal.err, fx.err, cal.log_sigma, fx.log_sigma, max_abs / scale
    );
    // err: the SHASH fit is solved to convergence where qgam stops BFGS at
    // a relative change of 1.5e-8.
    assert!((cal.err / fx.err - 1.0).abs() < 1e-4, "err {} vs {}", cal.err, fx.err);
    assert!((cal.log_sigma - fx.log_sigma).abs() < 1e-3, "log σ {} vs {}", cal.log_sigma, fx.log_sigma);
    assert!(max_abs / scale < 1e-5, "curve off by {:.2e} of max|y|", max_abs / scale);
}

#[test]
fn qgam_1d_heavy_tailed_upper_quantile() {
    check("qgam_1d_t3_n400_q0.9");
}

#[test]
fn qgam_2d_skewed_lower_quantile() {
    check("qgam_2d_skew_n500_q0.2");
}

/// The calibration is a function of variance ratios and the pilot is
/// equivariant, so rescaling y rescales the fit and log σ shifts by log c.
#[test]
fn qgam_calibration_is_equivariant_in_y() {
    let fx = load("qgam_2d_skew_n500_q0.2");
    let (design, x, y) = problem(&fx);
    let c = 1000.0;
    let (a, ca) = fit_quantile_qgam(&design, x.view(), y.view(), fx.tau).unwrap();
    let (b, cb) = fit_quantile_qgam(&design, x.view(), (&y * c).view(), fx.tau).unwrap();
    assert!((cb.log_sigma - ca.log_sigma - c.ln()).abs() < 1e-6, "log σ {} vs {}", cb.log_sigma, ca.log_sigma);
    assert!((cb.err - ca.err).abs() < 1e-9);
    let (pa, pb) = (a.predict(x.view()).unwrap(), b.predict(x.view()).unwrap());
    let off = pa.iter().zip(&pb).map(|(u, v)| (v / c - u).abs()).fold(0.0, f64::max);
    assert!(off < 1e-6 * pa.iter().map(|v| v.abs()).fold(0.0, f64::max), "curve off by {off}");
}
