use super::*;

use crate::basis::CrSpline;
use crate::family::tdist_identity;
use crate::inner::{CholeskySolver, LuSolver, PirlsOpts};
use crate::score::profile::FixedAtOneProfile;
use crate::score::shape_aware::builder::PirlsInnerBuilder;
use crate::traits::{Basis, CoordsKind, ScoreDerivatives};
use std::cell::RefCell;

/// Locks the IFT bracket: `∂β/∂ρ` must match a central FD of β̂ itself.
/// Asserted at ρ = 0, where PIRLS stationarity is ~1e-8 so the FD is a
/// trustworthy oracle; the higher probes print for diagnosis but are
/// bounded by the inner solve's own convergence, not by this formula.
/// Solving against `fit.a_factor` instead of the observed Hessian fails
/// this at 2.6e-2 — 2600× the bound.
#[test]
fn ift_dbeta_drho_matches_fd_of_beta_hat() {
    // Same construction as `score_tests::tdist_analytic_rho_grad_matches_fd`,
    // so the ladder is walked on the exact problem that shows the residual.
    let n = 90;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    let mut ys = Vec::with_capacity(n);
    for (i, &xi) in xs.iter().enumerate() {
        let base = (2.0 * std::f64::consts::PI * xi).sin();
        let r = ((i as f64) * 12.9898 + 78.233).sin() * 43758.5453;
        let frac = r - r.floor();
        let noise = if frac > 0.9 {
            6.0 * (frac - 0.5)
        } else {
            0.3 * (frac - 0.5)
        };
        ys.push(base + noise);
    }
    let y = Array1::from_vec(ys);
    let x = Array1::from_vec(xs);
    let cr = CrSpline::with_quantile_knots(x.view(), 8).unwrap();
    let x2d = x.view().insert_axis(ndarray::Axis(1));
    let x_design = cr.evaluate(x2d.view());
    let s = cr.penalties()[0].clone();
    let rank = x_design.ncols() - 2;

    let score = ShapeAwareEnvelopeScore {
        x_design: x_design.into(),
        y,
        prior_weights: None,
        log_det_s: crate::score::penalty_det::PenaltyLogDet::new(
            std::slice::from_ref(&s),
            &[rank],
            &[0.0],
        ),
        s_list: vec![s].into(),
        s_blocks: Default::default(),
        family_base: tdist_identity(5.0, 1.0),
        mp: 2,
        coords: CoordsKind::Identity,
        pirls_opts: PirlsOpts::default(),
        inner_builder: PirlsInnerBuilder,
        profile: FixedAtOneProfile,
        _solver: std::marker::PhantomData::<CholeskySolver>,
        accepted_state: RefCell::new(None),
        last_fit: RefCell::new(None),
        accepted_fit: RefCell::new(None),
        stats: crate::stats::FitStats::new(),
    };

    // Clear the warm-start cells before every fit: `fit_inner_at` seeds
    // PIRLS from the last converged η̂, which would make an FD of β̂
    // path-dependent and quietly contaminate the comparison.
    let cold = |sc: &ShapeAwareEnvelopeScore<_, _, _, _, _, CholeskySolver>, th: &Array1<f64>| {
        *sc.last_fit.borrow_mut() = None;
        *sc.accepted_state.borrow_mut() = None;
        sc.fit_inner_at(th).unwrap().0
    };

    // Central FD of the SCORE (not of β̂) — the oracle for the assembled
    // gradient. Warm-start state is cleared so each probe is path-free.
    let fd_score = |th: &Array1<f64>, i: usize, h: f64| -> f64 {
        let mut tp = th.clone();
        let mut tm = th.clone();
        tp[i] += h;
        tm[i] -= h;
        *score.last_fit.borrow_mut() = None;
        *score.accepted_state.borrow_mut() = None;
        let vp = score.value(&tp).unwrap();
        *score.last_fit.borrow_mut() = None;
        *score.accepted_state.borrow_mut() = None;
        let vm = score.value(&tm).unwrap();
        (vp - vm) / (2.0 * h)
    };

    let ln = |nu: f64| (nu - 2.0_f64).ln();
    for &rho0 in &[0.0_f64, 4.0, 8.0] {
        let theta = Array1::from_vec(vec![rho0, 0.0, ln(5.0)]);
        let (fit, fam) = {
            *score.last_fit.borrow_mut() = None;
            *score.accepted_state.borrow_mut() = None;
            score.fit_inner_at(&theta).unwrap()
        };

        // (b) analytic ∂β/∂ρ — exactly the expression the gradient uses.
        let lambda = rho0.exp();
        let s_beta = score.s_list[0].dot(&fit.beta);
        let rhs = s_beta.mapv(|v| -lambda * v);
        let analytic: Array1<f64> =
            <CholeskySolver as LinearSolver>::solve(&fit.a_factor, rhs.view());

        println!(
            "\n  rho = {rho0:.1}   (converged={}, iters={})",
            fit.converged, fit.iterations
        );
        for &h in &[1e-3_f64, 1e-4, 1e-5] {
            let mut tp = theta.clone();
            let mut tm = theta.clone();
            tp[0] += h;
            tm[0] -= h;
            let fp = cold(&score, &tp);
            let fm = cold(&score, &tm);
            let fd: Array1<f64> = (&fp.beta - &fm.beta).mapv(|v| v / (2.0 * h));
            let num = (&analytic - &fd)
                .mapv(f64::abs)
                .fold(0.0_f64, |a: f64, &b: &f64| a.max(b));
            let den = fd
                .mapv(f64::abs)
                .fold(1e-300_f64, |a: f64, &b: &f64| a.max(b));
            println!(
                "    h={h:.0e}  max|analytic-fd| = {num:.6e}   rel = {:.3e}",
                num / den
            );
        }

        // (b') The hypothesis, tested directly. `A` carries scat's
        // EXPECTED curvature on the outlier rows (`irls_observed_pair`
        // substitutes `w_exp` wherever observed `½·Dmu2 <= 0`), so `A` is
        // not the Hessian of the penalised deviance there. Rebuild the
        // true Hessian with OBSERVED curvature on every row — negative
        // entries and all — and re-solve `dβ/dρ` against that.
        // Read ν and σ² off the family the inner solve actually used.
        // Hardcoding them is a trap: the θ parameterisation is
        // `ν = MIN_DF + exp(θ₁)` with `MIN_DF = 3`, so the probe's
        // `ln(5) = ln(3)` gives ν = 6, not 5.
        let nu = fam.loss.nu;
        let sigma2 = fam.loss.sigma2;
        let q = nu * sigma2;
        let n_rows = score.y.len();
        let mut w_obs = Array1::<f64>::zeros(n_rows);
        let mut n_outlier = 0usize;
        for i in 0..n_rows {
            let r = score.y[i] - fit.mu[i];
            let s = q + r * r;
            let dmu2 = 2.0 * (nu + 1.0) * (q - r * r) / (s * s);
            w_obs[i] = 0.5 * dmu2;
            // Same branch `irls_observed_pair` takes: non-positive or
            // non-finite observed curvature is where it substitutes.
            if w_obs[i] <= 1e-12 || !w_obs[i].is_finite() {
                n_outlier += 1;
            }
        }
        let p_cols = score.x_design.ncols();
        let mut h_true = Array2::<f64>::zeros((p_cols, p_cols));
        for a in 0..p_cols {
            for b in 0..p_cols {
                let mut acc = 0.0;
                for i in 0..n_rows {
                    acc += score.x_design[[i, a]] * w_obs[i] * score.x_design[[i, b]];
                }
                h_true[[a, b]] = acc + lambda * score.s_list[0][[a, b]];
            }
        }
        // Is the observed penalised Hessian POSITIVE DEFINITE? mgcv permits
        // negative w_i but still needs `X'WX + E'E` PD overall (gdi.c:2892
        // returns n < 0 otherwise, and gam.fit4.r retries with Fisher). If
        // it is PD here, `log|H_obs|` is well defined and reproducing
        // mgcv's criterion needs no special machinery.
        let chol = <CholeskySolver as LinearSolver>::factorize(h_true.clone()).ok();
        let log_det_a = fit.log_det_a();
        match chol.as_ref() {
            Some(f) => {
                let ld = <CholeskySolver as LinearSolver>::logdet(f);
                println!(
                    "    H_obs is POSITIVE DEFINITE   log|A| = {log_det_a:.6}   \
                     log|H_obs| = {ld:.6}   diff = {:.3e}",
                    ld - log_det_a
                );
            }
            None => println!(
                "    H_obs is NOT positive definite (mgcv would retry Fisher here)   \
                 log|A| = {log_det_a:.6}"
            ),
        }
        let fac = <LuSolver as LinearSolver>::factorize(h_true).unwrap();
        let obs_analytic: Array1<f64> = <LuSolver as LinearSolver>::solve(&fac, rhs.view());

        let h = 1e-4_f64;
        let mut tp = theta.clone();
        let mut tm = theta.clone();
        tp[0] += h;
        tm[0] -= h;
        let fd: Array1<f64> =
            (&cold(&score, &tp).beta - &cold(&score, &tm).beta).mapv(|v| v / (2.0 * h));
        let den = fd
            .mapv(f64::abs)
            .fold(1e-300_f64, |a: f64, &b: &f64| a.max(b));
        let e_exp = (&analytic - &fd)
            .mapv(f64::abs)
            .fold(0.0_f64, |a: f64, &b: &f64| a.max(b));
        let e_obs = (&obs_analytic - &fd)
            .mapv(f64::abs)
            .fold(0.0_f64, |a: f64, &b: &f64| a.max(b));
        // Is the leftover ~0.7% real, or is the FD reading PIRLS's own
        // convergence slack? Check the stationarity residual the IFT is
        // differentiating: ||X'·(−½Dmu) − λSβ||. If that is ~1e-9 the fit
        // is tight and the residual is a genuine second term.
        let mut u = Array1::<f64>::zeros(n_rows);
        for i in 0..n_rows {
            let r = score.y[i] - fit.mu[i];
            let s = q + r * r;
            let dmu = -2.0 * (nu + 1.0) * r / s;
            u[i] = -0.5 * dmu;
        }
        let stat = score.x_design.t().dot(&u) - score.s_list[0].dot(&fit.beta).mapv(|v| lambda * v);
        let stat_norm = stat
            .mapv(f64::abs)
            .fold(0.0_f64, |a: f64, &b: &f64| a.max(b));
        let beta_scale = fit
            .beta
            .mapv(f64::abs)
            .fold(1e-300_f64, |a: f64, &b: &f64| a.max(b));

        println!(
            "    outlier rows = {n_outlier}/{n_rows}   \
             stationarity |X'u - lam.S.beta|_inf = {stat_norm:.3e} \
             (|beta|_inf = {beta_scale:.3e})\n\
             \x20   dbeta/drho vs FD:  expected-W A  rel = {:.3e}   \
             observed-W H  rel = {:.3e}",
            e_exp / den,
            e_obs / den
        );

        // Oracle validity gate: the FD of β̂ only means something while PIRLS
        // is actually at its fixed point.
        let fd_is_an_oracle = stat_norm < 1.0e-5;
        if fd_is_an_oracle {
            assert!(
                e_obs / den < 1.0e-4,
                "IFT dbeta/drho disagrees with FD of beta-hat by {:.3e} relative at \
                 rho={rho0} (expected-W A gives {:.3e}) — the IFT bracket is not the \
                 observed penalised Hessian",
                e_obs / den,
                e_exp / den
            );
        }

        // AND — the part that actually locks the production code. Everything
        // above compares a LOCAL rebuild of the bracket against FD, so it
        // stays green even if `compute_rho_envelope_gradient` is reverted to
        // solving against `fit.a_factor`; it verifies the formula, not the
        // implementation. Assert on the ASSEMBLED gradient the optimiser is
        // handed, against a Richardson FD of the score itself.
        //
        // The bar has to be tight enough to see the defect it guards: before
        // the fix, ρ=0 read analytic +1.528723e-1 against FD +1.530165e-1,
        // i.e. 9.4e-4 relative. After, 5.6e-6. A 1e-4 relative bar sits
        // between them with an order of margin either side.
        if rho0 == 0.0 {
            let (_v, g_full) = score.value_and_grad(&theta).unwrap();
            let h = 1.0e-4;
            let fd_rich = (4.0 * fd_score(&theta, 0, h) - fd_score(&theta, 0, 2.0 * h)) / 3.0;
            let rel = (g_full[0] - fd_rich).abs() / fd_rich.abs().max(1e-300);
            println!(
                "    ASSEMBLED grad[0] = {:+.6e}  richardson fd = {fd_rich:+.6e}  \
                 rel = {rel:.3e}",
                g_full[0]
            );
            assert!(
                rel < 1.0e-4,
                "the assembled rho-gradient disagrees with a Richardson FD of its \
                 own score by {rel:.3e} relative (analytic {:+.6e} vs fd \
                 {fd_rich:+.6e}). Pre-fix this read 9.4e-4.",
                g_full[0]
            );
        }
    }
}
