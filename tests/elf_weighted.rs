//! Prior-weighted quantile (ELF) fits at a fixed (σ, co) against mgcv's
//! `gam(..., family = elf(qu, co, theta = log σ), weights = w)` on fixtures
//! from scripts/r/gen_qgam_weighted_fixtures.R (non-uniform weights with a
//! few zeros); all-one weights against the unweighted fit.

use ndarray::{Array1, Array2};
use serde::Deserialize;

use gamrs::family::elf_identity;
use gamrs::{fit_with_design, Additive, FittedGam, TermSpec};

#[derive(Deserialize)]
struct Fixture {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
    k: usize,
    tau: f64,
    sigma: f64,
    co: f64,
    fitted: Vec<f64>,
}

fn load(name: &str) -> Fixture {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&txt).expect("malformed fixture")
}

fn fit(fx: &Fixture, w: Option<&Array1<f64>>) -> (FittedGam, Array2<f64>) {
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
    let y = Array1::from_vec(fx.y.clone());
    let f = fit_with_design(
        elf_identity(fx.tau, fx.sigma, fx.co),
        Additive { terms },
        x.view(),
        y.view(),
        w.map(|w| w.view()),
    )
    .expect("weighted ELF fit");
    (f, x)
}

fn check(name: &str) {
    let fx = load(name);
    let w = Array1::from_vec(fx.weights.clone());
    let (f, x) = fit(&fx, Some(&w));
    assert!(f.converged, "{name}: not converged");
    let curve = f.predict(x.view()).unwrap();
    let rel = curve
        .iter()
        .zip(&fx.fitted)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1e-8))
        .fold(0.0, f64::max);
    let range = fx.fitted.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let abs = curve
        .iter()
        .zip(&fx.fitted)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!(
        "{name}: curve max rel {rel:.2e}, max |Δ|/max|curve| {:.2e}",
        abs / range
    );
    // Relative to the curve's size: pointwise ratios blow up where it crosses 0.
    assert!(
        abs / range < 1e-6,
        "{name}: curve off mgcv by {:.2e} of max|curve|",
        abs / range
    );
}

#[test]
fn weighted_elf_1d_matches_mgcv() {
    check("elf_w_1d_hetero_n400_q0.8");
}

#[test]
fn weighted_elf_2d_matches_mgcv() {
    check("elf_w_2d_skew_n500_q0.2");
}

/// All-one weights are the unweighted fit, bit for bit.
#[test]
fn all_one_weights_reproduce_the_unweighted_elf_fit() {
    let fx = load("elf_w_2d_skew_n500_q0.2");
    let ones = Array1::ones(fx.y.len());
    let (a, _) = fit(&fx, None);
    let (b, _) = fit(&fx, Some(&ones));
    assert_eq!(a.beta, b.beta);
    assert_eq!(a.rho, b.rho);
    assert_eq!(a.reml_value, b.reml_value);
}

#[test]
fn negative_or_all_zero_weights_are_refused() {
    let fx = load("elf_w_1d_hetero_n400_q0.8");
    let mut w = Array1::from_vec(fx.weights.clone());
    w[0] = -1.0;
    let msg = |w: &Array1<f64>| {
        let d = fx.x[0].len();
        let x = Array2::from_shape_fn((fx.x.len(), d), |(i, j)| fx.x[i][j]);
        let terms = vec![TermSpec::Cr {
            col: 0,
            k: fx.k,
            pc: None,
            by: None,
        }];
        let y = Array1::from_vec(fx.y.clone());
        fit_with_design(
            elf_identity(fx.tau, fx.sigma, fx.co),
            Additive { terms },
            x.view(),
            y.view(),
            Some(w.view()),
        )
        .err()
        .expect("refused")
        .to_string()
    };
    assert!(msg(&w).contains("finite and >= 0"), "{}", msg(&w));
    assert!(msg(&Array1::zeros(fx.y.len())).contains("all zero"));
}
