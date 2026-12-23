use super::*;

use crate::design::{Additive, Cr, DesignStrategy, MarginKind, PreparedDesign, TermSpec};
use crate::family::{elf_identity, poisson_log, ElfLoss, Poisson};
use crate::inner::{ArmijoElfInner, ArmijoElfOpts, PirlsInner, PirlsOpts};
use crate::outer::{NewtonOpts, NewtonWithHalving};
use crate::traits::OuterSolver;
use ndarray::Array2;
use std::path::PathBuf;

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures");
    p.push(format!("{name}.json"));
    p
}

/// Load `x_train` (n × d) and `y_train` from a fixture. Handles both
/// `x_train: [[..],..]` (multi-col) and `x_train: [scalar,..]`.
fn load_xy(name: &str) -> (Array2<f64>, Array1<f64>) {
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_path(name)).unwrap()).unwrap();
    let xj = &v["inputs"]["x_train"];
    let rows = xj.as_array().unwrap();
    let n = rows.len();
    let ncol = if rows[0].is_array() {
        rows[0].as_array().unwrap().len()
    } else {
        1
    };
    let mut x = Array2::<f64>::zeros((n, ncol));
    for (i, r) in rows.iter().enumerate() {
        if let Some(arr) = r.as_array() {
            for (j, c) in arr.iter().enumerate() {
                x[[i, j]] = c.as_f64().unwrap();
            }
        } else {
            x[[i, 0]] = r.as_f64().unwrap();
        }
    }
    let y: Vec<f64> = v["inputs"]["y_train"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_f64().unwrap())
        .collect();
    (x, Array1::from_vec(y))
}

/// Max relative error between two Hessians (denominator floored at 1).
fn max_rel(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    let mut m = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let denom = y.abs().max(1.0);
        m = m.max((x - y).abs() / denom);
    }
    m
}

/// Assert `hess_analytic == hess_via_fd` at `theta` and at a perturbed
/// `theta`. `bar` is the relative tolerance gate.
fn assert_fd_match<L, I, P, S>(
    label: &str,
    score: &EnvelopeScore<L, I, P, S>,
    theta_hat: &Array1<f64>,
    bar: f64,
) where
    L: Loss,
    I: InnerSolver<Fit = GaussianInnerFit<S>>,
    P: Profile<L>,
    S: LinearSolver,
{
    let d = theta_hat.len();
    let perturb = {
        let mut t = theta_hat.clone();
        for i in 0..d {
            t[i] += 0.37 + 0.11 * (i as f64);
        }
        t
    };
    for (tag, theta) in [("theta_hat", theta_hat), ("perturbed", &perturb)] {
        let inner = score.inner.fit(theta).unwrap();
        let (_, _, hin) = score.compute_value_grad_from_fit(theta, &inner).unwrap();
        let h_anal = score
            .hess_analytic(&inner, &hin)
            .unwrap_or_else(|| panic!("{label}/{tag}: hess_analytic returned None"));
        // Where the inner solver gives the exact `∂²log|A|/∂ρ∂ρ'`, the
        // analytic Hessian is the full one. Otherwise it differentiates the
        // gradient's ENVELOPE part; the Fisher β-chain of log|A| is in the
        // gradient only (an FD Hessian of the full gradient cost 2.3–3.7×
        // the time for the same iterations), so difference the gradient
        // with that term removed.
        let exact = score
            .inner
            .log_det_beta_chain_hessian(&inner, theta, &score.s_blocks)
            .is_some();
        let envelope_grad = |t: &Array1<f64>| -> Array1<f64> {
            let (_, mut g) = score.value_and_grad(t).unwrap();
            let fit = score.inner.fit(t).unwrap();
            if exact {
                return g;
            }
            if let Some(chain) = score
                .inner
                .fisher_log_det_beta_chain(&fit, t, &score.s_blocks)
            {
                for k in 0..chain.len() {
                    g[k] -= 0.5 * chain[k];
                }
            }
            g
        };
        let h = 1e-5;
        let mut h_fd = Array2::<f64>::zeros((d, d));
        for i in 0..d {
            let (mut tp, mut tm) = (theta.clone(), theta.clone());
            tp[i] += h;
            tm[i] -= h;
            let (gp, gm) = (envelope_grad(&tp), envelope_grad(&tm));
            for j in 0..d {
                h_fd[[j, i]] = (gp[j] - gm[j]) / (2.0 * h);
            }
        }
        let h_fd = (&h_fd + &h_fd.t()) * 0.5;
        let rel = max_rel(&h_anal, &h_fd);
        eprintln!("[fd-match] {label}/{tag}: max_rel = {rel:.3e}  (d={d})");
        assert!(
            rel <= bar,
            "{label}/{tag}: analytic-vs-FD Hessian max_rel {rel:.3e} exceeds {bar:.1e}\n\
             analytic = {h_anal:?}\n fd = {h_fd:?}",
        );
    }
}

#[test]
fn fd_match_gaussian_closed_form_1d() {
    let (x, y) = load_xy("1d_gaussian_smooth_n500_k10_cr");
    let prep: PreparedDesign = Cr { k: 10 }.prepare(x.view()).unwrap();
    let score = GaussianClosedFormScore::new(
        prep.x_design.clone(),
        y.clone(),
        prep.s_list.clone(),
        None,
        prep.rank_s_list.clone(),
        prep.mp,
        prep.log_pseudo_det_s_list.clone(),
    );
    let outer = NewtonWithHalving::new(NewtonOpts::default());
    let fit = outer.minimize(&score, Array1::zeros(1)).unwrap();
    // Closed-form inner ⇒ analytic Hessian is near machine-exact
    // (measured ~2e-10). Bar set well inside the 1e-4 gate.
    assert_fd_match("gaussian_1d", &score, &fit.theta, 1e-6);
}

#[test]
fn fd_match_gaussian_additive_2d() {
    let (x, y) = load_xy("2d_gaussian_additive_n500_k10_cr");
    let terms = vec![
        TermSpec::Cr {
            col: 0,
            k: 10,
            pc: None,
            by: None,
        },
        TermSpec::Cr {
            col: 1,
            k: 10,
            pc: None,
            by: None,
        },
    ];
    let prep = Additive { terms }.prepare(x.view()).unwrap();
    assert_eq!(prep.s_list.len(), 2, "expected d=2 multi-smooth");
    let score = GaussianClosedFormScore::new(
        prep.x_design.clone(),
        y.clone(),
        prep.s_list.clone(),
        None,
        prep.rank_s_list.clone(),
        prep.mp,
        prep.log_pseudo_det_s_list.clone(),
    );
    let outer = NewtonWithHalving::new(NewtonOpts::default());
    let fit = outer.minimize(&score, Array1::zeros(2)).unwrap();
    // Multi-smooth (d=2) closed-form inner; measured ~1.5e-9.
    assert_fd_match("gaussian_additive_2d", &score, &fit.theta, 1e-6);
    let _ = MarginKind::Cr; // keep import used if TermSpec layout changes
}

#[test]
#[ignore]
fn diag_ti_hess_grid() {
    // Reproduce the ti 3-margin Gaussian design and compare analytic vs
    // FD Hessian on a grid of θ to locate where they diverge.
    let n = 400;
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut x = Array2::<f64>::zeros((n, 3));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let (x0, x1, x2) = (next(), next(), next());
        x[[i, 0]] = x0;
        x[[i, 1]] = x1;
        x[[i, 2]] = x2;
        let noise = (next() - 0.5) * 0.2;
        y[i] = (2.0 * std::f64::consts::PI * x0).sin()
            + (1.5 * x1 - 0.5).powi(2)
            + 0.8 * x0 * x2
            + 0.5 * x1 * x2
            + noise;
    }
    let terms = vec![TermSpec::Ti {
        cols: vec![0, 1, 2],
        k: vec![4, 4, 4],
        bs: vec![MarginKind::Cr, MarginKind::Cr, MarginKind::Cr],
    }];
    let prep = Additive { terms }.prepare(x.view()).unwrap();
    eprintln!(
        "ti d={} ranks={:?} mp={}",
        prep.s_list.len(),
        prep.rank_s_list,
        prep.mp
    );
    let score = GaussianClosedFormScore::new(
        prep.x_design.clone(),
        y.clone(),
        prep.s_list.clone(),
        None,
        prep.rank_s_list.clone(),
        prep.mp,
        prep.log_pseudo_det_s_list.clone(),
    );
    for probe in [
        [0.0, 0.0, 0.0],
        [2.0, -1.0, 3.0],
        [5.0, 5.0, 5.0],
        [-2.0, 4.0, 1.0],
    ] {
        let theta = Array1::from_vec(probe.to_vec());
        let inner = score.inner.fit(&theta).unwrap();
        let (_, _, hin) = score.compute_value_grad_from_fit(&theta, &inner).unwrap();
        if let Some(ha) = score.hess_analytic(&inner, &hin) {
            let hf = score.hess_via_fd(&theta).unwrap();
            let rel = max_rel(&ha, &hf);
            eprintln!("θ={:?}: max_rel={:.3e}", probe, rel);
        } else {
            eprintln!("θ={:?}: analytic Hess unavailable (FD fallback)", probe);
        }
    }
    // Run the outer Newton and report convergence.
    let outer = NewtonWithHalving::new(NewtonOpts::default());
    match outer.minimize(&score, Array1::zeros(3)) {
        Ok(f) => eprintln!(
            "OUTER: converged={} iters={} grad_norm={:.3e} theta={:?}",
            f.converged, f.iterations, f.grad_norm, f.theta
        ),
        Err(e) => eprintln!("OUTER ERR: {e:?}"),
    }
    for r in [100.0, 200.0, 354.9999, 355.0, 400.0, 709.0] {
        let theta = Array1::from_vec(vec![r, r, r]);
        if let Ok((v, g, _)) = score.value_grad_hess(&theta) {
            eprintln!(
                "  trace θ={r}: v={v:.6e} |g|inf={:.4e}",
                g.iter().fold(0.0f64, |a, &b| a.max(b.abs()))
            );
        } else {
            eprintln!("  trace θ={r}: non-finite");
        }
    }
}

#[test]
fn fd_match_poisson_pirls_1d() {
    let (x, y) = load_xy("1d_poisson_log_n300_k10_cr");
    let prep = Cr { k: 10 }.prepare(x.view()).unwrap();
    let pirls = PirlsInner::<Poisson, _, _, CholeskySolver> {
        x_design: prep.x_design.clone(),
        y: y.clone(),
        prior_weights: None,
        s_list: prep.s_list.clone().into(),
        family: poisson_log(),
        opts: PirlsOpts::default(),
        _solver: PhantomData,
    };
    let score = EnvelopeScore::<Poisson, _, _, CholeskySolver>::with_inner(
        pirls,
        Poisson,
        crate::score::FixedAtOneProfile,
        y.clone(),
        prep.s_list.clone(),
        prep.rank_s_list.clone(),
        prep.mp,
        prep.log_pseudo_det_s_list.clone(),
    );
    let outer = NewtonWithHalving::new(NewtonOpts::default());
    let fit = outer.minimize(&score, Array1::zeros(1)).unwrap();
    // PIRLS inner with the analytic W-chain term ⇒ matches FD to
    // ~1e-10 (the W-derivative is FD'd inside the inner at 1e-6, so
    // the residual is the FD-of-FD noise floor, still far inside 1e-4).
    assert_fd_match("poisson_1d", &score, &fit.theta, 1e-6);
}

#[test]
fn fd_match_gamma_pirls_1d() {
    use crate::family::{gamma_log, Gamma};
    use crate::score::MgcvTwoSigmaProfile;
    let (x, y) = load_xy("1d_gamma_log_n300_k10_cr");
    let prep = Cr { k: 10 }.prepare(x.view()).unwrap();
    let pirls = PirlsInner::<Gamma, _, _, CholeskySolver> {
        x_design: prep.x_design.clone(),
        y: y.clone(),
        prior_weights: None,
        s_list: prep.s_list.clone().into(),
        family: gamma_log(),
        opts: PirlsOpts::default(),
        _solver: PhantomData,
    };
    let score = EnvelopeScore::<Gamma, _, _, CholeskySolver>::with_inner(
        pirls,
        Gamma,
        MgcvTwoSigmaProfile,
        y.clone(),
        prep.s_list.clone(),
        prep.rank_s_list.clone(),
        prep.mp,
        prep.log_pseudo_det_s_list.clone(),
    );
    let outer = NewtonWithHalving::new(NewtonOpts::default());
    let fit = outer.minimize(&score, Array1::zeros(1)).unwrap();
    // PIRLS inner + Newton-on-φ profile + IFT σ²-chain factor
    // (-1/F'(φ̂)). The envelope-form analytic Hessian and the FD Hessian
    // agree to ~1e-3 here (measured 7.75e-4 at θ̂, ~1e-3 at the perturbed
    // probe). The gap is the dW/dη FD noise (PIRLS computes dw_deta via
    // central FD at 1e-6) compounded by the trigamma evaluation in the
    // IFT factor. Newton converges in 6 outer iters (vs 5 for the
    // pre-IFT FD-Hessian fallback), still within the 0.4.3 perf budget.
    assert_fd_match("gamma_1d", &score, &fit.theta, 2e-3);
}

#[test]
fn fd_match_elf_pirls_1d() {
    let (x, y) = load_xy("quantile_oos_hetero_n800_cr");
    let prep = Cr { k: 10 }.prepare(x.view()).unwrap();
    let tau = 0.5_f64;
    let inner = ArmijoElfInner::<CholeskySolver> {
        x_design: prep.x_design.clone(),
        y: y.clone(),
        prior_weights: None,
        s_list: prep.s_list.clone(),
        family: elf_identity(tau, 1.0, 0.01),
        opts: ArmijoElfOpts::default(),
        beta_init: None,
        last_beta: Default::default(),
        _solver: PhantomData,
    };
    let score = EnvelopeScore::<ElfLoss, _, _, CholeskySolver>::with_inner(
        inner,
        ElfLoss {
            tau,
            sigma: 1.0,
            lambda: 0.01,
        },
        crate::score::FixedAtOneProfile,
        y.clone(),
        prep.s_list.clone(),
        prep.rank_s_list.clone(),
        prep.mp,
        prep.log_pseudo_det_s_list.clone(),
    );
    // Tighter tolerances than default (5e-7 / 1e-7 = mgcv parity) so
    // the analytic-vs-FD Hessian comparison sees a near-zero gradient
    // at the optimum. Without this the residual ‖g‖ leaks O(g·h) into
    // the FD Hessian and widens the analytic vs FD gap to ~3e-3.
    let opts = NewtonOpts {
        grad_tol: 1e-9,
        reml_tol: 1e-10,
        ..NewtonOpts::default()
    };
    let outer = NewtonWithHalving::new(opts);
    let fit = outer.minimize(&score, Array1::zeros(1)).unwrap();
    // The ELF inner gives the exact log|A| Hessian, so the analytic
    // Hessian is the full one (measured ~1e-9 against FD).
    assert_fd_match("elf_1d", &score, &fit.theta, 1e-6);
}
