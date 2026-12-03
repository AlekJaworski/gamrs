//! `estimate.theta` for `tw()`: the objective's gradient and Hessian against
//! central differences of its value, and the Newton solve against mgcv's own
//! `estimate.theta` at bam's fitted mean (`scripts/r/gen_bam_tw_fixtures.R`),
//! with φ estimated and with φ fixed.

use std::path::PathBuf;

use ndarray::Array1;
use serde::Deserialize;

use gamrs::family::tweedie_log;
use gamrs::outer::estimate_theta::EstimateThetaNewton;
use gamrs::score::estimate_theta::ThetaNllScore;
use gamrs::traits::{OuterSolver, ScoreDerivatives};

#[derive(Deserialize)]
struct Fixture {
    inputs: Inputs,
    estimate_theta: Reference,
}

#[derive(Deserialize)]
struct Inputs {
    y_train: Vec<f64>,
}

#[derive(Deserialize)]
struct Reference {
    mu: Vec<f64>,
    theta0: f64,
    scale_fixed: f64,
    joint_theta: f64,
    joint_log_scale: f64,
    fixed_theta: f64,
}

fn fixture() -> (Array1<f64>, Reference) {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures/1d_tw_log_bam_freml_n3000_k10_cr.json");
    let fx: Fixture = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    (Array1::from_vec(fx.inputs.y_train), fx.estimate_theta)
}

/// Central differences of the value against the gradient, and of the gradient
/// against the Hessian, at `at`. The Dunn–Smyth series moves its summation
/// window with p, which leaves steps of ~5e-7 in Σ ∂ls/∂p; a 1e-3 step keeps
/// them below the tolerance.
fn assert_fd<S: ScoreDerivatives>(score: &S, at: &Array1<f64>) {
    let (_, g, h) = score.value_grad_hess(at).unwrap();
    let d = at.len();
    let eps = 1e-3;
    for i in 0..d {
        let mut up = at.clone();
        let mut dn = at.clone();
        up[i] += eps;
        dn[i] -= eps;
        let fd = (score.value(&up).unwrap() - score.value(&dn).unwrap()) / (2.0 * eps);
        assert!(
            (fd - g[i]).abs() < 1e-6 * (1.0 + g[i].abs()),
            "grad[{i}] {} vs fd {fd}",
            g[i]
        );
        let (_, gu) = score.value_and_grad(&up).unwrap();
        let (_, gd) = score.value_and_grad(&dn).unwrap();
        for j in 0..d {
            let fd = (gu[j] - gd[j]) / (2.0 * eps);
            assert!(
                (fd - h[[j, i]]).abs() < 1e-5 * (1.0 + h[[j, i]].abs()),
                "hess[{j},{i}] {} vs fd {fd}",
                h[[j, i]]
            );
        }
    }
}

#[test]
fn tw_theta_nll_derivatives_match_finite_differences() {
    let (y, r) = fixture();
    let mu = Array1::from_vec(r.mu);
    let w = Array1::from_elem(y.len(), 0.5) + &(y.mapv(|v| (v * 7.0).sin().abs()));
    let fam = tweedie_log(1.5, 1.0);
    for theta in [-0.8, 0.0, 1.1] {
        let joint = ThetaNllScore::new(&fam, y.view(), mu.view(), w.view(), 1, None);
        assert_fd(&joint, &Array1::from_vec(vec![theta, 0.2]));
        let fixed = ThetaNllScore::new(&fam, y.view(), mu.view(), w.view(), 1, Some(1.3));
        assert_fd(&fixed, &Array1::from_vec(vec![theta]));
    }
}

#[test]
fn tw_estimate_theta_matches_mgcv() {
    let (y, r) = fixture();
    let mu = Array1::from_vec(r.mu);
    let w = Array1::ones(y.len());
    let fam = tweedie_log(1.5, 1.0);
    let n = y.len() as f64;
    let ls0 = (y
        .iter()
        .zip(&mu)
        .map(|(a, b)| (a - b).powi(2) / b.powf(1.5))
        .sum::<f64>()
        / n)
        .ln();

    let joint = ThetaNllScore::new(&fam, y.view(), mu.view(), w.view(), 1, None);
    let fit = EstimateThetaNewton::default()
        .minimize(&joint, Array1::from_vec(vec![r.theta0, ls0]))
        .unwrap();
    assert!(fit.converged);
    assert!(
        (fit.theta[0] - r.joint_theta).abs() < 1e-8,
        "{} vs {}",
        fit.theta[0],
        r.joint_theta
    );
    assert!(
        (fit.theta[1] - r.joint_log_scale).abs() < 1e-8,
        "{} vs {}",
        fit.theta[1],
        r.joint_log_scale
    );

    let fixed = ThetaNllScore::new(&fam, y.view(), mu.view(), w.view(), 1, Some(r.scale_fixed));
    let fit = EstimateThetaNewton::default()
        .minimize(&fixed, Array1::from_vec(vec![r.theta0]))
        .unwrap();
    assert!(fit.converged);
    assert!(
        (fit.theta[0] - r.fixed_theta).abs() < 1e-8,
        "{} vs {}",
        fit.theta[0],
        r.fixed_theta
    );
}
