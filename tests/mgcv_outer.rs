//! The ports of mgcv's outer optimisers, `newton` and `magic`, on scores
//! with known minima: a convex quadratic, which both must reach, and a
//! plateau (one axis's score falling ever more slowly towards +∞), where
//! `newton` must stop on its convergence test with a small gradient and
//! `magic` must push that axis on towards +∞ at the end.

use ndarray::{array, Array1, Array2};

use gamrs::error::Result;
use gamrs::outer::{Magic, MgcvNewton};
use gamrs::traits::{CoordsKind, OuterSolver, ScoreDerivatives};

/// `½(θ − c)'H(θ − c) + 3`.
struct Quadratic {
    h: Array2<f64>,
    c: Array1<f64>,
}

/// `(θ₀ − 1)² + e^{−θ₁}`: the minimum in θ₁ is at +∞.
struct Plateau;

impl ScoreDerivatives for Quadratic {
    fn dim(&self) -> usize {
        self.c.len()
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, t: &Array1<f64>) -> Result<f64> {
        let d = t - &self.c;
        Ok(0.5 * d.dot(&self.h.dot(&d)) + 3.0)
    }
    fn value_and_grad(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        Ok((self.value(t)?, self.h.dot(&(t - &self.c))))
    }
    fn value_grad_hess(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let (v, g) = self.value_and_grad(t)?;
        Ok((v, g, self.h.clone()))
    }
}

impl ScoreDerivatives for Plateau {
    fn dim(&self) -> usize {
        2
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, t: &Array1<f64>) -> Result<f64> {
        Ok((t[0] - 1.0).powi(2) + (-t[1]).exp())
    }
    fn value_and_grad(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        Ok((self.value(t)?, array![2.0 * (t[0] - 1.0), -(-t[1]).exp()]))
    }
    fn value_grad_hess(&self, t: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let (v, g) = self.value_and_grad(t)?;
        Ok((v, g, array![[2.0, 0.0], [0.0, (-t[1]).exp()]]))
    }
}

// On an exact quadratic the step after the minimum is ~0 and no halving can
// lower the score, so mgcv ends that search "step failed" (and warns) rather
// than "full convergence"; the ports report it as `converged = false` too.
// The tests therefore check where the search stops, not that flag.

fn quadratic() -> Quadratic {
    Quadratic { h: array![[4.0, 1.0], [1.0, 2.0]], c: array![1.5, -2.0] }
}

#[test]
fn newton_reaches_a_quadratic_minimum() {
    let q = quadratic();
    let fit = MgcvNewton::default().minimize(&q, array![-3.0, 4.0]).unwrap();
    assert!((&fit.theta - &q.c).iter().all(|d| d.abs() < 1e-8), "{:?}", fit.theta);
}

#[test]
fn magic_reaches_a_quadratic_minimum() {
    let q = quadratic();
    let fit = Magic::default().minimize(&q, array![-3.0, 4.0]).unwrap();
    assert!((&fit.theta - &q.c).iter().all(|d| d.abs() < 1e-6), "{:?}", fit.theta);
}

#[test]
fn newton_stops_on_a_plateau_with_a_small_gradient() {
    let fit = MgcvNewton::default().minimize(&Plateau, array![0.0, 0.0]).unwrap();
    assert!((fit.theta[0] - 1.0).abs() < 1e-6);
    // mgcv's test: every |gradient| ≤ 5·conv.tol·score.scale, with
    // score.scale = |score| here and the score ≈ 0, so the 1 floor is gone:
    // the stop is where e^{−θ₁} itself is ~1e-6 or less.
    assert!(fit.theta[1] > 10.0, "{:?}", fit.theta);
    assert!(fit.grad_norm < 1e-5);
}

#[test]
fn magic_pushes_a_plateau_axis_towards_infinity() {
    let fit = Magic::default().minimize(&Plateau, array![0.0, 0.0]).unwrap();
    assert!((fit.theta[0] - 1.0).abs() < 1e-3);
    assert!(fit.theta[1] > 10.0, "{:?}", fit.theta);
}
