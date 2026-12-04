//! `FamilyFitWithSolver` for ocat (identity link + `OcatVariance`), with mgcv's
//! empirical θ start.

use super::*;

/// Smart θ initialisation for ocat from empirical category frequencies.
/// Port of mgcv R `~/gitlab/mgcv/R/efam.r:464-476` (`ocat.ini`).
///
/// Computes:
/// ```text
///   p_k       = (Σ_{j ≤ k} count_j + 1) / (N + R)   (with Laplace smoothing)
///   η         = −1 − logit(p_1)                     (latent mean s.t. F(α_1 − η) = p_1)
///   α_k       = logit(p_k) + η  for k = 2..R−1      (interior cut points)
///   gap_k     = max(α_{k+1} − α_k, 0.01)            (positive gaps, floor)
///   θ_k       = log(gap_k)                          (log-gap parameterisation)
/// ```
///
/// With this initialiser the joint Newton starts near the optimum
/// instead of `θ = 0`, dramatically reducing the walk through the
/// near-flat (η-scale, θ-magnitude) ridge that otherwise traps it.
fn ocat_smart_init(y: ArrayView1<f64>, n_cats: usize) -> Array1<f64> {
    if n_cats < 3 {
        return Array1::<f64>::zeros(0);
    }
    // Laplace-smoothed empirical counts: add one observation to every
    // category so `p[0] > 0` (mgcv R does `y <- c(1:R, y)` for the same
    // effect — avoids divide-by-zero on the logit).
    let mut counts = vec![1usize; n_cats];
    for &yi in y.iter() {
        if !yi.is_finite() {
            continue;
        }
        let yi_c = yi.round() as i64;
        if (1..=n_cats as i64).contains(&yi_c) {
            counts[yi_c as usize - 1] += 1;
        }
    }
    let total: f64 = counts.iter().sum::<usize>() as f64;
    let mut p: Vec<f64> = Vec::with_capacity(n_cats);
    let mut acc = 0.0;
    for &c in counts.iter() {
        acc += c as f64 / total;
        p.push(acc.clamp(1e-9, 1.0 - 1e-9));
    }
    let logit = |q: f64| (q / (1.0 - q)).ln();
    let eta = -1.0 - logit(p[0]);
    // alpha[0] = -1 (fixed); alpha[k] = logit(p[k]) + eta for k = 1..R-2
    let mut alpha = vec![-1.0_f64; n_cats - 1];
    for k in 1..(n_cats - 1) {
        alpha[k] = logit(p[k]) + eta;
    }
    // gaps + log
    let mut theta = Array1::<f64>::zeros(n_cats - 2);
    for k in 0..(n_cats - 2) {
        let gap = (alpha[k + 1] - alpha[k]).max(0.01);
        theta[k] = gap.ln();
    }
    theta
}

/// The working weights mgcv's `initial.spg` puts on `ocat`'s design: `½·Dmu2`
/// at `ocat()$initialize`'s `mustart`, the mid-point of each row's category.
fn ocat_initial_weights(
    loss: &OcatLoss,
    y: ArrayView1<f64>,
    prior_weights: Option<ArrayView1<f64>>,
) -> Array1<f64> {
    let mu = loss.initial_mu(y);
    Array1::from_shape_fn(y.len(), |i| {
        0.5 * prior_weights.map_or(1.0, |w| w[i]) * loss.d2_loss_dmu(y[i], mu[i])
    })
}

// --- Ocat: identity link + Ocat variance, n_cats + thresholds on family ---
impl<S: LinearSolver> FamilyFitWithSolver<IdentityLink, OcatVariance, S> for OcatLoss {
    fn fit_from_prep_canonical(
        family: Family<Self, IdentityLink, OcatVariance>,
        prep: PreparedDesign,
        x: ArrayView2<f64>,
        y: ArrayView1<f64>,
        prior_weights: Option<ArrayView1<f64>>,
    ) -> Result<FittedGam> {
        let n_cats = family.loss.n_cats;
        let init_thresholds: Array1<f64> = family.loss.thresholds.clone();

        check_lengths(x, y, prior_weights)?;
        if n_cats < 3 {
            return Err(GamrsError::InvalidParameter(format!(
                "Ocat requires n_cats ≥ 3 (≤ 2 levels collapses to Bernoulli — use bernoulli_logit instead); got n_cats={n_cats}"
            )));
        }
        for (i, &yi) in y.iter().enumerate() {
            let r = yi.round() as i64;
            if r < 1 || (r as usize) > n_cats {
                return Err(GamrsError::InvalidParameter(format!(
                    "Ocat requires y to be an integer in 1..={n_cats}; got y={yi} at row {i}"
                )));
            }
        }

        let prior = prior_weights.map(|w| w.to_owned());
        let n = x.nrows();

        // Smart θ init from empirical category frequencies (port of
        // mgcv R `ocat.ini`). Replaces the family's default zero-init.
        // If the caller supplied non-default thresholds via the family
        // constructor, honour them; otherwise compute from data.
        let theta0_shape: Array1<f64> = if init_thresholds.iter().all(|&t| t == 0.0) {
            ocat_smart_init(y, n_cats)
        } else {
            init_thresholds
        };
        if theta0_shape.len() != n_cats - 2 {
            return Err(GamrsError::InvalidParameter(format!(
                "Ocat init_theta length must equal n_cats - 2 = {} (log-gap thresholds between adjacent categories above the first); got {}",
                n_cats - 2,
                theta0_shape.len()
            )));
        }

        // 0.2: multi-smooth — θ = [ρ_1, …, ρ_T, θ₁, …, θ_{R-2}].
        let n_terms = prep.s_list.len();

        let family_base = ocat_identity(theta0_shape.clone(), n_cats);
        let score = ShapeAwareEnvelopeScore::<
            OcatLoss,
            IdentityLink,
            OcatVariance,
            OcatInnerBuilder,
            FixedAtOneProfile,
            S,
        > {
            x_design: prep.x_design.clone(),
            y: y.to_owned(),
            prior_weights: prior.clone(),
            s_list: prep.s_list.clone().into(),
            s_blocks: Default::default(),
            family_base,
            rank_s_list: prep.rank_s_list.clone(),
            mp: prep.mp,
            log_pseudo_det_s_list: prep.log_pseudo_det_s_list.clone(),
            coords: CoordsKind::Identity,
            pirls_opts: PirlsOpts {
                dev_rel_tol: family.loss.pirls_dev_rel_tol(),
                ..Default::default()
            },
            inner_builder: OcatInnerBuilder,
            profile: FixedAtOneProfile,
            _solver: PhantomData,
            accepted_state: std::cell::RefCell::new(None),
            last_eta: std::cell::RefCell::new(None),
            stats: crate::stats::FitStats::new(),
        };

        let rho_init = MgcvInit {
            weights: Some(ocat_initial_weights(
                &score.family_base.loss,
                y,
                prior_weights,
            )),
        }
        .init(y, &prep.x_design, &prep.s_list);
        let mut theta0 = Array1::<f64>::zeros(n_terms + theta0_shape.len());
        for i in 0..n_terms {
            theta0[i] = rho_init[i];
        }
        for (i, &t) in theta0_shape.iter().enumerate() {
            theta0[n_terms + i] = t;
        }
        // Ocat sticks with the joint (ρ, θ) Newton via `NewtonWithHalving`.
        // The R-2 ordered thresholds are tightly coupled (α_1 < α_2 < …),
        // and splitting them across the per-axis 1-D Newton loop in
        // `ProfileShapeNewton` loses critical off-diagonal Hessian
        // information — empirically that turns single-smooth ocat from a
        // 12-iter convergence into a 200-iter non-convergence. NegBin's
        // single bounded log θ is the right shape for the profile pattern;
        // ocat is not.
        //
        // Convergence flag caveat at multi-smooth: the joint Newton walks
        // a near-flat coordinated-shift ridge until step-halving exhausts,
        // so `converged_=False` is common. Probabilities (via predict_proba)
        // are scale-invariant under the ridge, so the model is still
        // usable. See README.
        crate::outer::reject_unsupported_algorithm("ocat")?;
        let outer_solver = NewtonWithHalving::new(
            crate::outer::resolve_tuning(&score.family_base.loss).to_newton_opts(),
        );
        let outer = outer_solver.minimize(&score, theta0)?;

        let rho_hat: Array1<f64> = outer.theta.slice(ndarray::s![..n_terms]).to_owned();
        let theta_hat: Array1<f64> = outer.theta.slice(ndarray::s![n_terms..]).to_owned();
        let family_final: Family<OcatLoss, IdentityLink, OcatVariance> =
            ocat_identity(theta_hat.clone(), n_cats);
        let final_inner = ShapeInnerBuilder::<OcatLoss, IdentityLink, OcatVariance, S>::build(
            &score.inner_builder,
            family_final.clone(),
            score.x_design.clone(),
            y.to_owned(),
            prior,
            score.s_list.clone(),
            // edf and vcov read the Fisher pair, and this is the one fit they
            // read — so ask for it here and nowhere else.
            PirlsOpts {
                want_fisher: true,
                eta_init: score.last_eta.borrow().clone(),
                ..PirlsOpts::default()
            },
        );
        let final_fit: GaussianInnerFit<S> = final_inner.fit(&rho_hat)?;

        let edf = compute_edf(&prep.x_design, &final_fit.a_weights, &final_fit);
        let vcov = compute_vcov(&final_fit, 1.0);
        let lambda_vec: Array1<f64> = rho_hat.iter().map(|&r| r.exp()).collect();
        let edf_per_term = super::super::compute_edf_per_term(
            &prep.s_list,
            &rho_hat,
            prep.x_design.ncols(),
            &final_fit,
        );

        Ok(FittedGam {
            beta: final_fit.beta,
            rho: rho_hat,
            lambda: lambda_vec,
            scale: 1.0,
            edf_total: edf,
            edf_per_term,
            n,
            n_iters: outer.iterations,
            converged: outer.converged && final_fit.converged,
            reml_value: outer.value,
            predictor: prep.predictor,
            vcov,
            link_kind: LinkKind::Identity,
            shape_params: theta_hat,
            stats: score.stats.snapshot(),
        })
    }
}
