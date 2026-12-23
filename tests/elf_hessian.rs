//! The quantile (ELF) REML Hessian at qgam's small σ. There the ELF weights
//! move with η and their derivatives enter `∂²log|A|/∂ρ∂ρ'` at full size, so
//! the Hessian needs the exact log|A| term (the inner solver's
//! `log_det_beta_chain_hessian`). The Fisher approximation it replaced was
//! off by up to 2× here. Checked against central differences of the full
//! gradient, unweighted and under prior weights (which scale every row's
//! weight and its η-derivatives).

use std::marker::PhantomData;

use ndarray::{Array1, Array2};

use gamrs::design::{Cr, DesignStrategy};
use gamrs::family::{elf_identity, ElfLoss};
use gamrs::inner::{ArmijoElfInner, ArmijoElfOpts, CholeskySolver};
use gamrs::score::{EnvelopeScore, FixedAtOneProfile};
use gamrs::traits::ScoreDerivatives;

fn load_xy(name: &str) -> (Array2<f64>, Array1<f64>) {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let col = |k: &str| -> Vec<f64> {
        v["inputs"][k]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_f64().unwrap())
            .collect()
    };
    let x = col("x_train");
    (
        Array2::from_shape_vec((x.len(), 1), x).unwrap(),
        Array1::from_vec(col("y_train")),
    )
}

fn check_hessian(prior_weights: Option<Array1<f64>>) {
    let (x, y) = load_xy("quantile_oos_hetero_n800_cr");
    let prep = Cr { k: 10 }.prepare(x.view()).unwrap();
    let (tau, sigma, lambda) = (0.9_f64, 0.05, 0.01);
    let inner = ArmijoElfInner::<CholeskySolver> {
        x_design: prep.x_design.clone(),
        y: y.clone(),
        prior_weights,
        s_list: prep.s_list.clone(),
        family: elf_identity(tau, sigma, lambda),
        opts: ArmijoElfOpts::default(),
        beta_init: None,
        last_beta: Default::default(),
        _solver: PhantomData,
    };
    let score = EnvelopeScore::<ElfLoss, _, _, CholeskySolver>::with_inner(
        inner,
        ElfLoss { tau, sigma, lambda },
        FixedAtOneProfile,
        y.clone(),
        prep.s_list.clone(),
        prep.rank_s_list.clone(),
        prep.mp,
        prep.log_pseudo_det_s_list.clone(),
    );
    let grad = |r: f64| score.value_and_grad(&Array1::from_vec(vec![r])).unwrap().1[0];
    for rho in [-2.0, 1.0, 4.0] {
        let (_, _, h) = score.value_grad_hess(&Array1::from_vec(vec![rho])).unwrap();
        let eps = 1e-5;
        let fd = (grad(rho + eps) - grad(rho - eps)) / (2.0 * eps);
        let rel = (h[[0, 0]] - fd).abs() / fd.abs().max(1e-3);
        assert!(
            rel < 1e-6,
            "ρ = {rho}: analytic {} vs FD {fd} (rel {rel:.1e})",
            h[[0, 0]]
        );
        let value = |r: f64| score.value(&Array1::from_vec(vec![r])).unwrap();
        let fd_g = (value(rho + eps) - value(rho - eps)) / (2.0 * eps);
        let rel_g = (grad(rho) - fd_g).abs() / fd_g.abs().max(1e-3);
        assert!(
            rel_g < 1e-6,
            "ρ = {rho}: gradient {} vs FD {fd_g} (rel {rel_g:.1e})",
            grad(rho)
        );
    }
}

#[test]
fn elf_hessian_matches_finite_differences_at_small_sigma() {
    check_hessian(None);
}

/// Non-uniform weights in (0.2, 3) with every 37th row at zero.
#[test]
fn weighted_elf_hessian_matches_finite_differences_at_small_sigma() {
    let n = load_xy("quantile_oos_hetero_n800_cr").1.len();
    let w = Array1::from_shape_fn(n, |i| {
        if i % 37 == 0 {
            0.0
        } else {
            0.2 + 2.8 * ((i * 7919) % 101) as f64 / 100.0
        }
    });
    check_hessian(Some(w));
}
