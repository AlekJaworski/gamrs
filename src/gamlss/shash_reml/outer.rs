//! The outer smoothing-parameter ascent: damped Newton on ρ with an FD Hessian.

use super::*;

/// Options for the outer (smoothing-parameter) REML ascent.
#[derive(Clone, Copy, Debug)]
pub struct ShashRemlOpts {
    /// Maximum outer (ρ-space) iterations.
    pub max_iter: usize,
    /// Converge when `‖g_fd‖∞ < grad_tol`.
    pub grad_tol: f64,
    /// Central-difference step in ρ for the FD gradient/Hessian.
    pub fd_h: f64,
    /// Also converge when an accepted ρ-step has `‖Δρ‖∞ < step_tol`.
    pub step_tol: f64,
    /// Maximum step-halvings per outer iteration.
    pub max_halvings: usize,
    /// Inner-solve options used at every ρ probe.
    pub inner_opts: ShashInnerOpts,
}

impl Default for ShashRemlOpts {
    fn default() -> Self {
        Self {
            max_iter: 50,
            grad_tol: 1e-4,
            fd_h: 1e-3,
            step_tol: 1e-6,
            max_halvings: 30,
            inner_opts: ShashInnerOpts::default(),
        }
    }
}

/// The result of the outer REML ascent.
#[derive(Clone, Debug)]
pub struct ShashRemlFit {
    /// Selected log-smoothing-parameters ρ̂.
    pub rho: Array1<f64>,
    /// The REML evaluation (β̂, laml, edf, …) at ρ̂.
    pub eval: ShashRemlEval,
    /// Outer iterations taken.
    pub n_iter: usize,
    /// Whether an outer convergence criterion was met (vs hitting `max_iter`).
    pub converged: bool,
}

/// Central finite-difference gradient and Hessian of `laml(ρ)`, plus the β̂ at
/// the centre (warm-started forward to subsequent solves). Returns
/// `(laml_centre, grad, hess, beta_centre, inner_converged_centre)`.
#[allow(clippy::type_complexity)]
fn fd_grad_hess(
    density: &ShashDensity,
    problem: &ShashProblem,
    rho: &[f64],
    beta0: ndarray::ArrayView1<f64>,
    opts: &ShashRemlOpts,
) -> Result<(f64, Array1<f64>, Array2<f64>, Array1<f64>, bool)> {
    let d = rho.len();
    let h = opts.fd_h;

    let centre = reml_eval(density, problem, rho, beta0, opts.inner_opts)?;
    let v0 = centre.laml;
    let beta_centre = centre.beta.clone();
    // Warm-start every probe from the centre β̂ for stability/speed.
    let warm = centre.beta.view();

    // Cache the four diagonal V(ρ ± h e_i) evaluations for the Hessian diagonal.
    let mut v_plus = vec![0.0_f64; d];
    let mut v_minus = vec![0.0_f64; d];
    let mut grad = Array1::<f64>::zeros(d);
    for i in 0..d {
        let mut rp = rho.to_vec();
        let mut rm = rho.to_vec();
        rp[i] += h;
        rm[i] -= h;
        let ep = reml_eval(density, problem, &rp, warm, opts.inner_opts)?;
        let em = reml_eval(density, problem, &rm, warm, opts.inner_opts)?;
        v_plus[i] = ep.laml;
        v_minus[i] = em.laml;
        grad[i] = (ep.laml - em.laml) / (2.0 * h);
    }

    let mut hess = Array2::<f64>::zeros((d, d));
    for i in 0..d {
        // ∂²V/∂ρ_i² ≈ (V₊ − 2V₀ + V₋)/h².
        hess[[i, i]] = (v_plus[i] - 2.0 * v0 + v_minus[i]) / (h * h);
        for j in (i + 1)..d {
            // Mixed: (V(+,+) − V(+,−) − V(−,+) + V(−,−)) / (4h²).
            let mut rpp = rho.to_vec();
            let mut rpm = rho.to_vec();
            let mut rmp = rho.to_vec();
            let mut rmm = rho.to_vec();
            rpp[i] += h;
            rpp[j] += h;
            rpm[i] += h;
            rpm[j] -= h;
            rmp[i] -= h;
            rmp[j] += h;
            rmm[i] -= h;
            rmm[j] -= h;
            let vpp = reml_eval(density, problem, &rpp, warm, opts.inner_opts)?.laml;
            let vpm = reml_eval(density, problem, &rpm, warm, opts.inner_opts)?.laml;
            let vmp = reml_eval(density, problem, &rmp, warm, opts.inner_opts)?.laml;
            let vmm = reml_eval(density, problem, &rmm, warm, opts.inner_opts)?.laml;
            let mixed = (vpp - vpm - vmp + vmm) / (4.0 * h * h);
            hess[[i, j]] = mixed;
            hess[[j, i]] = mixed;
        }
    }

    Ok((v0, grad, hess, beta_centre, centre.inner_converged))
}

#[inline]
fn inf_norm(v: ndarray::ArrayView1<f64>) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
}

/// Solve `(−H_fd + τI) Δρ = g_fd` for the ascent direction, inflating the
/// diagonal by a growing `τ` (Levenberg-style) until the Cholesky succeeds —
/// mirrors [`crate::gamlss::shash_inner`]'s `solve_ascent`, here in ρ-space on
/// the small (≤4×4) FD Hessian. If `−H_fd` is already SPD this is the Newton
/// step; otherwise it blends toward gradient ascent.
fn solve_ascent_rho(hess: &Array2<f64>, grad: ndarray::ArrayView1<f64>, d: usize) -> Array1<f64> {
    let neg_h = hess.mapv(|v| -v);
    let diag_max = (0..d).map(|i| neg_h[[i, i]].abs()).fold(1.0_f64, f64::max);
    let mut tau = 0.0_f64;
    for _ in 0..32 {
        let mut a = neg_h.clone();
        if tau > 0.0 {
            for i in 0..d {
                a[[i, i]] += tau;
            }
        }
        if let Ok(fact) = CholeskySolver::factorize(a) {
            return CholeskySolver::solve(&fact, grad);
        }
        tau = if tau == 0.0 {
            1e-8 * diag_max
        } else {
            tau * 10.0
        };
    }
    // Fallback: pure gradient ascent (scaled). Should be unreachable given the
    // growing τ; we never error out of the outer loop on this.
    grad.to_owned()
}

/// Maximise the REML / LAML criterion `V(ρ)` over the log-smoothing-parameters
/// ρ with a compact damped-Newton ascent. The gradient is ANALYTIC
/// ([`reml_grad`], phase 5b); the Hessian is still the central-difference
/// `fd_grad_hess` Hessian (step `opts.fd_h`) used only to shape the Newton step.
///
/// Each outer step solves `(−H_fd)Δ = g_analytic` (with a growing diagonal bump
/// if `−H_fd` is not SPD, [`solve_ascent_rho`]) and accepts the full/halved step
/// only if `laml` strictly increases — otherwise the step is halved up to
/// `max_halvings`. Converges on `‖g_analytic‖∞ < grad_tol`, a tiny accepted
/// step, or `max_iter`. Inner solves are warm-started from the previous β̂.
pub fn fit_reml(
    density: &ShashDensity,
    problem: &ShashProblem,
    rho0: &[f64],
    beta0: ndarray::ArrayView1<f64>,
    opts: ShashRemlOpts,
) -> Result<ShashRemlFit> {
    let d = problem.n_sp();
    assert_eq!(
        rho0.len(),
        d,
        "rho0 length {} must equal the number of penalised blocks {}",
        rho0.len(),
        d
    );

    let mut rho = rho0.to_vec();
    let mut beta_warm = beta0.to_owned();
    let mut converged = false;
    let mut n_iter = 0usize;

    // Current value cache; recomputed each accepted step.
    let mut v_cur = {
        let e = reml_eval(density, problem, &rho, beta_warm.view(), opts.inner_opts)?;
        beta_warm = e.beta.clone();
        e.laml
    };

    let rho_hi = problem.rho_upper_bounds(30.0);
    while n_iter < opts.max_iter {
        n_iter += 1;
        // FD Hessian (for the Newton step) + the converged centre β̂; the FD
        // gradient it also returns is discarded — we use the ANALYTIC gradient
        // [`reml_grad`] at the centre β̂ instead (phase 5b).
        let (v0, _grad_fd, hess, beta_centre, _conv) =
            fd_grad_hess(density, problem, &rho, beta_warm.view(), &opts)?;
        beta_warm = beta_centre;
        v_cur = v0;

        // Analytic ∂V/∂ρ at the centre (FD-gated to ~1e-8 vs FD-of-laml).
        let grad = reml_grad(density, problem, &rho, beta_warm.view())?;

        let gnorm = inf_norm(grad.view());
        if gnorm < opts.grad_tol {
            converged = true;
            break;
        }

        let delta = solve_ascent_rho(&hess, grad.view(), d);

        // Step-halving line search: accept the first step that increases laml.
        // ρ is CLAMPED to a sane range: beyond `RHO_ABS_MAX` the penalty
        // `exp(ρ)·S0` overflows the penalised Hessian into finite garbage (a huge
        // bogus `laml` the search would wrongly accept — the v0.12.0 over-
        // smoothing-to-linear bug). exp(±30) already spans "no penalty" to
        // "smooth fully collapsed to its null space (EDF→Mp)", so clamping there
        // never excludes a meaningful optimum; mgcv likewise bounds sp. The upper
        // end is tighter still: `rho_hi`, where the factorisation stops being
        // computable (`ShashProblem::rho_upper_bounds`).
        const RHO_ABS_MAX: f64 = 30.0;
        let mut t = 1.0_f64;
        let mut accepted = false;
        for _ in 0..=opts.max_halvings {
            let trial: Vec<f64> = (0..d)
                .map(|i| (rho[i] + delta[i] * t).clamp(-RHO_ABS_MAX, rho_hi[i]))
                .collect();
            let e = reml_eval(density, problem, &trial, beta_warm.view(), opts.inner_opts)?;
            // Reject non-finite criteria (overflow guard, belt-and-braces).
            if e.laml.is_finite() && e.laml > v_cur {
                let step = (0..d).map(|i| (delta[i] * t).abs()).fold(0.0_f64, f64::max);
                rho = trial;
                v_cur = e.laml;
                beta_warm = e.beta.clone();
                accepted = true;
                if step < opts.step_tol {
                    converged = true;
                }
                break;
            }
            t *= 0.5;
        }
        if !accepted {
            // No increase even at the smallest step — a stationary point within
            // the FD resolution.
            converged = true;
            break;
        }
        if converged {
            break;
        }
    }

    let eval = reml_eval(density, problem, &rho, beta_warm.view(), opts.inner_opts)?;
    let _ = v_cur;
    Ok(ShashRemlFit {
        rho: Array1::from(rho),
        eval,
        n_iter,
        converged,
    })
}
