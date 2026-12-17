//! The derivative-free 1-D outer solvers, on toy criteria with known minima.

use gamrs::error::Result;
use gamrs::outer::{BracketedBrent, Brent};
use gamrs::traits::{CoordsKind, OuterSolver, ScoreDerivatives};
use ndarray::{Array1, Array2};
use std::cell::Cell;

/// `f(θ) = (θ − m)² + 1`, counting evaluations. Value only: a solver that
/// asks for derivatives fails the test.
struct Parabola {
    m: f64,
    evals: Cell<usize>,
}

impl ScoreDerivatives for Parabola {
    fn dim(&self) -> usize {
        1
    }
    fn coords(&self) -> CoordsKind {
        CoordsKind::Identity
    }
    fn value(&self, t: &Array1<f64>) -> Result<f64> {
        self.evals.set(self.evals.get() + 1);
        Ok((t[0] - self.m).powi(2) + 1.0)
    }
    fn value_and_grad(&self, _: &Array1<f64>) -> Result<(f64, Array1<f64>)> {
        unreachable!("derivative-free solvers read the value only")
    }
    fn value_grad_hess(&self, _: &Array1<f64>) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        unreachable!("derivative-free solvers read the value only")
    }
}

fn parabola(m: f64) -> Parabola {
    Parabola {
        m,
        evals: Cell::new(0),
    }
}

#[test]
fn brent_finds_an_interior_minimum_to_its_tolerance() {
    let f = parabola(1.0 / 3.0);
    let tol = 1e-4;
    let fit = Brent {
        bracket: (0.0, 1.0),
        tol,
        a_tol: 0.0,
    }
    .minimize(&f, Array1::zeros(1))
    .unwrap();
    assert!(
        (fit.theta[0] - 1.0 / 3.0).abs() < 3.0 * tol,
        "{}",
        fit.theta[0]
    );
    assert_eq!(fit.iterations, f.evals.get());
}

#[test]
fn brent_stops_early_at_a_bracket_end_under_a_tol() {
    // Minimum outside [0, 1]: with aTol it exits as soon as it is near the
    // upper end rather than converging onto it.
    let f = parabola(3.0);
    let fit = Brent {
        bracket: (0.0, 1.0),
        tol: 1e-6,
        a_tol: 0.05,
    }
    .minimize(&f, Array1::zeros(1))
    .unwrap();
    assert!(fit.theta[0] > 0.95, "{}", fit.theta[0]);
    let without = parabola(3.0);
    Brent {
        bracket: (0.0, 1.0),
        tol: 1e-6,
        a_tol: 0.0,
    }
    .minimize(&without, Array1::zeros(1))
    .unwrap();
    assert!(f.evals.get() < without.evals.get());
}

#[test]
fn bracketed_brent_expands_toward_a_distant_minimum_both_ways() {
    for m in [6.0, -6.0] {
        let f = parabola(m);
        let fit = BracketedBrent::default()
            .minimize(&f, Array1::zeros(1))
            .unwrap();
        assert!((fit.theta[0] - m).abs() < 1e-3, "m={m}: {}", fit.theta[0]);
        assert_eq!(fit.iterations, f.evals.get());
    }
}
