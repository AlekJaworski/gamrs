//! The ports of mgcv's outer optimisers, `newton` and `magic`, on scores
//! with known minima: a convex quadratic, which both must reach, and a
//! plateau (one axis's score falling ever more slowly towards +∞), where
//! `newton` must stop on its convergence test with a small gradient and
//! `magic` must push that axis on towards +∞ at the end. Both report
//! `converged` only where mgcv's gradient test holds.

use ndarray::{array, Array1, Array2};

use gamrs::error::Result;
use gamrs::outer::{Magic, MgcvNewton};
use gamrs::traits::{CoordsKind, OuterSolver, ScoreDerivatives};

/// `½(θ − c)'H(θ − c) + 3`.
struct Quadratic {
    h: Array2<f64>,
    c: Array1<f64>,
}

/// `(θ₀ − 1)² + e^{−θ₁} + level`: the minimum in θ₁ is at +∞.
struct Plateau {
    level: f64,
}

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
        Ok((t[0] - 1.0).powi(2) + (-t[1]).exp() + self.level)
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
// than "full convergence". At a point that already passes the gradient test
// that failure is benign, and the ports report `converged = true`.

fn quadratic() -> Quadratic {
    Quadratic {
        h: array![[4.0, 1.0], [1.0, 2.0]],
        c: array![1.5, -2.0],
    }
}

#[test]
fn newton_reaches_a_quadratic_minimum() {
    let q = quadratic();
    let fit = MgcvNewton::default()
        .minimize(&q, array![-3.0, 4.0])
        .unwrap();
    assert!(
        (&fit.theta - &q.c).iter().all(|d| d.abs() < 1e-8),
        "{:?}",
        fit.theta
    );
    assert!(fit.converged);
}

#[test]
fn magic_reaches_a_quadratic_minimum() {
    let q = quadratic();
    let fit = Magic::default().minimize(&q, array![-3.0, 4.0]).unwrap();
    assert!(
        (&fit.theta - &q.c).iter().all(|d| d.abs() < 1e-6),
        "{:?}",
        fit.theta
    );
    assert!(fit.converged);
}

// mgcv's gradient test is every |gradient| ≤ 5·conv.tol·score.scale, with
// score.scale = |score| for these scores.

#[test]
fn newton_stops_on_a_plateau_with_a_small_gradient() {
    let fit = MgcvNewton::default()
        .minimize(&Plateau { level: 3.0 }, array![0.0, 0.0])
        .unwrap();
    assert!((fit.theta[0] - 1.0).abs() < 1e-6);
    assert!(fit.theta[1] > 10.0, "{:?}", fit.theta);
    assert!(fit.grad_norm <= 5.0 * 1e-6 * fit.value);
    assert!(fit.converged);
}

/// With the score itself heading to 0 the gradient test can never pass: the
/// search walks on until no halving lowers the score, and that step failure
/// is reported as not converged.
#[test]
fn newton_on_a_vanishing_plateau_ends_unconverged() {
    let fit = MgcvNewton::default()
        .minimize(&Plateau { level: 0.0 }, array![0.0, 0.0])
        .unwrap();
    assert!((fit.theta[0] - 1.0).abs() < 1e-6);
    assert!(fit.theta[1] > 10.0, "{:?}", fit.theta);
    assert!(!fit.converged);
}

#[test]
fn magic_pushes_a_plateau_axis_towards_infinity() {
    for level in [0.0, 3.0] {
        let fit = Magic::default()
            .minimize(&Plateau { level }, array![0.0, 0.0])
            .unwrap();
        assert!((fit.theta[0] - 1.0).abs() < 1e-3);
        assert!(fit.theta[1] > 10.0, "{:?}", fit.theta);
        assert!(fit.converged);
    }
}
