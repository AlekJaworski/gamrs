//! `NewtonWithHalving` on toy scores, and the Fellner-Schall refusal marker.

use gamrs::outer::{
    clear_algorithm_override, record_outer_path, reject_unsupported_algorithm,
    set_algorithm_override, NewtonOpts, NewtonWithHalving, OuterAlgorithm, FS_UNAVAILABLE_MARKER,
};
use gamrs::traits::{CoordsKind, OuterSolver, ScoreDerivatives, StopReason};
use gamrs::Result;
use ndarray::{array, Array1, Array2};

/// Test-only quadratic score: V(θ) = ½ (θ - θ*)' M (θ - θ*) with known
/// minimum at θ*. Used to verify multi-d Newton lands at the optimum.
struct QuadScore {
    m: Array2<f64>,
    opt: Array1<f64>,
}
impl ScoreDerivatives for QuadScore {
    fn dim(&self) -> usize {
        self.opt.len()
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, theta: &Array1<f64>) -> Result<f64> {
        let d = theta - &self.opt;
        Ok(0.5 * d.dot(&self.m.dot(&d)))
    }
    fn value_and_grad(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let d = theta - &self.opt;
        let g = self.m.dot(&d);
        Ok((0.5 * d.dot(&g), g))
    }
    fn value_grad_hess(&self, theta: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let (v, g) = self.value_and_grad(theta)?;
        Ok((v, g, self.m.clone()))
    }
}

/// `V = x⁴ − 2x² + y²`: a double well in x, minima at x = ±1.
struct DoubleWell;
impl ScoreDerivatives for DoubleWell {
    fn dim(&self) -> usize {
        2
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, t: &Array1<f64>) -> Result<f64> {
        Ok(t[0].powi(4) - 2.0 * t[0].powi(2) + t[1].powi(2))
    }
    fn value_and_grad(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let (v, g, _) = self.value_grad_hess(t)?;
        Ok((v, g))
    }
    fn value_grad_hess(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let g = array![4.0 * t[0].powi(3) - 4.0 * t[0], 2.0 * t[1]];
        let h = array![[12.0 * t[0].powi(2) - 4.0, 0.0], [0.0, 2.0]];
        Ok((self.value(t)?, g, h))
    }
}

fn first_iterate(score: &impl ScoreDerivatives, theta0: Array1<f64>, mgcv: bool) -> Vec<f64> {
    let solver = NewtonWithHalving::new(NewtonOpts {
        mgcv_indefinite: mgcv,
        ..NewtonOpts::default()
    });
    let (fit, path) = record_outer_path(|| solver.minimize(score, theta0).unwrap());
    assert!(fit.converged);
    path[1].clone()
}

/// From x = 0.3, where V'' < 0: the (flipped) Newton step reaches
/// x ≈ 0.674, V ≈ −0.70; mgcv's steepest-descent search, from
/// `Sstep = −g/max|g|` (x-component 1) halved once, reaches x = 0.8,
/// V ≈ −0.87, and wins. Without `mgcv_indefinite` the Newton step stands.
#[test]
fn mgcv_indefinite_takes_the_lower_steepest_descent_point() {
    let theta0 = array![0.3, 0.05];
    let g = DoubleWell.value_grad_hess(&theta0).unwrap().1;
    let with = first_iterate(&DoubleWell, theta0.clone(), true);
    assert!((with[0] - 0.8).abs() < 1e-12, "x after step 1: {}", with[0]);
    assert!((with[1] - (0.05 - 0.5 * g[1] / g[0].abs())).abs() < 1e-12);
    let without = first_iterate(&DoubleWell, theta0, false);
    assert!(
        (without[0] - 0.674).abs() < 1e-3,
        "x after step 1: {}",
        without[0]
    );
}

/// On a positive-definite problem the mgcv mode changes nothing.
#[test]
fn mgcv_indefinite_is_inert_when_the_hessian_is_positive_definite() {
    let score = QuadScore {
        m: array![[2.0, 0.5], [0.5, 1.5]],
        opt: array![1.3, -0.7],
    };
    let run = |mgcv| {
        let solver = NewtonWithHalving::new(NewtonOpts {
            mgcv_indefinite: mgcv,
            ..NewtonOpts::default()
        });
        record_outer_path(|| solver.minimize(&score, array![0.0, 0.0]).unwrap()).1
    };
    let (a, b) = (run(true), run(false));
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert!(
            x.iter().zip(y).all(|(p, q)| (p - q).abs() < 1e-12),
            "{x:?} vs {y:?}"
        );
    }
}

#[test]
fn newton_lands_on_2d_quadratic_optimum() {
    let m = array![[2.0, 0.5], [0.5, 1.5]];
    let opt = array![1.3, -0.7];
    let score = QuadScore {
        m: m.clone(),
        opt: opt.clone(),
    };
    let solver = NewtonWithHalving::default();
    let fit = solver.minimize(&score, array![0.0, 0.0]).unwrap();
    for i in 0..2 {
        assert!(
            (fit.theta[i] - opt[i]).abs() < 1e-8,
            "θ[{i}] = {} vs opt {}",
            fit.theta[i],
            opt[i]
        );
    }
    assert!(fit.converged);
}

#[test]
fn fellner_schall_refusal_carries_the_marker_python_matches_on() {
    // `python/gamrs/_fitter.py::FS_UNAVAILABLE_MARKER` is this same
    // string, and the wrapper turns a message carrying it into a warned
    // REML refit. Reword the message freely; drop the marker and the
    // Python fallback silently stops firing, which is why this asserts it.
    set_algorithm_override(OuterAlgorithm::FellnerSchall);
    let err = reject_unsupported_algorithm("test")
        .unwrap_err()
        .to_string();
    clear_algorithm_override();
    assert!(
        err.contains(FS_UNAVAILABLE_MARKER),
        "refusal lost the marker: {err}"
    );
    assert!(!err.contains("  "), "message has a run of spaces: {err}");
}

/// A REML-sized score (about 7000) with its minimum at θ = 40, and optionally
/// a gradient of the wrong sign.
struct Far {
    wrong_sign: bool,
}
impl ScoreDerivatives for Far {
    fn dim(&self) -> usize {
        1
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, t: &Array1<f64>) -> Result<f64> {
        Ok(7000.0 + 0.05 * (t[0] - 40.0).powi(2))
    }
    fn value_and_grad(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        let sign = if self.wrong_sign { -1.0 } else { 1.0 };
        Ok((self.value(t)?, array![sign * 0.1 * (t[0] - 40.0)]))
    }
    fn value_grad_hess(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let (v, g) = self.value_and_grad(t)?;
        Ok((v, g, array![[0.1]]))
    }
}

#[test]
fn newton_says_why_it_stopped() {
    let run = |wrong_sign, max_iters| {
        let opts = NewtonOpts {
            max_iters,
            ..NewtonOpts::default()
        };
        NewtonWithHalving::new(opts)
            .minimize(&Far { wrong_sign }, array![0.0])
            .unwrap()
    };
    let arrived = run(false, 200);
    assert_eq!(arrived.stop, StopReason::Converged);
    assert!(arrived.converged);
    assert!((arrived.theta[0] - 40.0).abs() < 1e-6);

    // Gradients of 2.5 and 4 on a score of 7000 used to pass as converged.
    let short = run(false, 3);
    assert_eq!(short.stop, StopReason::IterationLimit);
    assert_eq!(short.outer_stop().grad_norm, 2.5);
    assert!(!short.converged);

    let lost = run(true, 200);
    assert_eq!(lost.stop, StopReason::StepFailed);
    assert_eq!(lost.outer_stop().grad_norm, 4.0);
    assert!(!lost.converged);
}
