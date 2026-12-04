use super::*;
use ndarray::array;

#[test]
fn mgcv_direction_is_plain_newton_on_a_positive_definite_hessian() {
    let g = array![1.0, -2.0];
    let h = array![[4.0, 1.0], [1.0, 3.0]];
    let (step, pdef) = mgcv_newton_direction(&g, &h, &[0, 1]);
    assert!(pdef);
    // −H⁻¹g, with H⁻¹ = [[3, −1], [−1, 4]] / 11.
    let want = array![-(3.0 * 1.0 + 2.0) / 11.0, -(-1.0 - 8.0) / 11.0];
    assert!(
        (&step - &want).iter().all(|d| d.abs() < 1e-14),
        "{step} vs {want}"
    );
}

#[test]
fn mgcv_direction_flips_a_negative_eigenvalue_and_reports_it() {
    // No preconditioning: the −1 becomes +1, so the step on that axis is
    // −g/1, not the preconditioned GMW floor.
    let (step, pdef) =
        mgcv_newton_direction(&array![1.0, 1.0], &array![[-1.0, 0.0], [0.0, 2.0]], &[0, 1]);
    assert!(!pdef);
    assert!(
        (step[0] + 1.0).abs() < 1e-14 && (step[1] + 0.5).abs() < 1e-14,
        "{step}"
    );
}

#[test]
fn mgcv_direction_calls_a_floored_eigenvalue_not_positive_definite() {
    let (step, pdef) = mgcv_newton_direction(
        &array![1.0, 0.0],
        &array![[1.0, 0.0], [0.0, 1e-20]],
        &[0, 1],
    );
    assert!(
        !pdef,
        "an eigenvalue below max·ε^0.7 is floored, as in mgcv"
    );
    assert!((step[0] + 1.0).abs() < 1e-14);
}

#[test]
fn mgcv_direction_leaves_inactive_axes_alone() {
    let (step, _) = mgcv_newton_direction(&array![1.0, 5.0], &array![[2.0, 0.3], [0.3, 1.0]], &[0]);
    assert_eq!(step[1], 0.0);
    assert!((step[0] + 0.5).abs() < 1e-14);
}

/// The reported 0.14.x defect, at unit level: an axis pinned at its bound
/// asking for a huge step must not shrink the axes that can still move.
/// Pre-fix this returned `[0.0413, ...]` for the live axis instead of `0.83`.
#[test]
fn a_pinned_axis_does_not_throttle_the_live_ones() {
    // θ₂ sits exactly on its upper bound and Newton wants +19.4 more.
    let theta = array![8.7, -0.75, 10.0];
    let raw = array![0.83, -1e-5, 19.4];
    let bnds = vec![(-50.0, 50.0), (-50.0, 50.0), (-10.0, 10.0)];
    let caps = vec![5.0, 1.0, 1.0];

    let projected = project_onto_box(&raw, &theta, Some(&bnds));
    assert_eq!(projected[2], 0.0, "outward component at the bound must go");
    let capped = cap_step(&projected, Some(&caps), 5.0);
    assert!(
        (capped[0] - 0.83).abs() < 1e-12,
        "live axis was throttled to {}",
        capped[0]
    );

    // And the defect itself: capping the UNPROJECTED step shrinks everything
    // by 19.4x, which is what burned 200 iterations.
    let throttled = cap_step(&raw, Some(&caps), 5.0);
    assert!(
        throttled[0] < 0.05,
        "expected the old throttle to be ~0.043, got {}",
        throttled[0]
    );
}

#[test]
fn projection_leaves_inward_and_interior_components_alone() {
    let theta = array![0.0, 10.0, 10.0];
    let step = array![3.0, -2.0, 2.0];
    let bnds = vec![(-10.0, 10.0), (-10.0, 10.0), (-10.0, 10.0)];
    let out = project_onto_box(&step, &theta, Some(&bnds));
    assert_eq!(out[0], 3.0, "interior axis untouched");
    assert_eq!(out[1], -2.0, "at the bound but pointing back inside");
    assert_eq!(out[2], 0.0, "at the bound and pointing out");
}

#[test]
fn projection_is_a_no_op_without_bounds() {
    let step = array![3.0, -2.0];
    let out = project_onto_box(&step, &array![0.0, 0.0], None);
    assert_eq!(out, step);
}

#[test]
fn concave_axis_jumps_to_the_bound_its_gradient_points_at() {
    let theta = array![8.7, 8.0];
    // Axis 1: negative curvature, negative gradient ⇒ score falls toward hi.
    let g = array![-1e-5, -1.9e-5];
    let h = array![[0.105, 0.0], [0.0, -9.6e-4]];
    let newton = array![0.83, 0.02];
    let bnds = vec![(-50.0, 50.0), (-10.0, 10.0)];
    let shape = vec![false, true];
    let jump = concave_bound_jump(&theta, &g, &h, &newton, Some(&bnds), Some(&shape), 7e-6)
        .expect("a concave axis 2.0 from its bound with a 0.02 step must jump");
    assert!((jump[1] - 2.0).abs() < 1e-12, "jump to hi, got {}", jump[1]);
    assert_eq!(jump[0], 0.83, "other axes keep their Newton component");

    // Sign flip on the gradient ⇒ the other face.
    let g_lo = array![-1e-5, 1.9e-5];
    let jump_lo =
        concave_bound_jump(&theta, &g_lo, &h, &newton, Some(&bnds), Some(&shape), 7e-6).unwrap();
    assert!((jump_lo[1] - (-18.0)).abs() < 1e-12);
}

#[test]
fn no_jump_for_convex_axes_or_when_newton_is_already_moving() {
    let theta = array![8.7, 8.0];
    let g = array![-1e-5, -1.9e-5];
    let bnds = vec![(-50.0, 50.0), (-10.0, 10.0)];
    let shape = vec![false, true];
    let convex = array![[0.105, 0.0], [0.0, 9.6e-4]];
    assert!(
        concave_bound_jump(
            &theta,
            &g,
            &convex,
            &array![0.83, 0.02],
            Some(&bnds),
            Some(&shape),
            7e-6
        )
        .is_none(),
        "a positive-curvature axis has an interior optimum to find"
    );
    let concave = array![[0.105, 0.0], [0.0, -9.6e-4]];
    assert!(
        concave_bound_jump(
            &theta,
            &g,
            &concave,
            &array![0.83, 1.5],
            Some(&bnds),
            Some(&shape),
            7e-6
        )
        .is_none(),
        "Newton covers 2.0 in ~1.3 steps here; the probe would be waste"
    );
    assert!(
        concave_bound_jump(
            &theta,
            &g,
            &concave,
            &array![0.83, 0.02],
            None,
            Some(&shape),
            7e-6
        )
        .is_none(),
        "no box, no bound to jump to"
    );
}

#[test]
fn a_concave_rho_axis_is_never_jumped() {
    // Both axes concave and heading for hi, as both tensor ρ were at the start
    // of the Gaussian te(cars, feet) fit that jumped 0 -> 30 past its minimum.
    let theta = array![0.0, 0.0];
    let g = array![-2.2, -1.5];
    let h = array![[-0.3, 0.0], [0.0, -0.2]];
    let newton = array![0.4, 0.3];
    let bnds = vec![(-30.0, 30.0), (-30.0, 30.0)];
    assert!(
        concave_bound_jump(
            &theta,
            &g,
            &h,
            &newton,
            Some(&bnds),
            Some(&vec![false, false]),
            7e-6
        )
        .is_none(),
        "a ρ axis can be concave on the way down to an interior minimum"
    );
    assert!(
        concave_bound_jump(&theta, &g, &h, &newton, Some(&bnds), None, 7e-6).is_none(),
        "a score that names no jump axes gets no jump"
    );
}

/// On an exactly-quadratic surface the model IS the function, so the error is
/// zero for any step — the property the gate relies on.
#[test]
fn quadratic_model_error_vanishes_on_a_quadratic() {
    let g = array![2.0, -1.0];
    let h = array![[4.0, 1.0], [1.0, 3.0]];
    let s = array![0.3, -0.7];
    // f(θ+s) - f(θ) for f quadratic with this g and H.
    let lin: f64 = g.iter().zip(s.iter()).map(|(a, b)| a * b).sum();
    let actual = lin + 0.5 * s.dot(&h.dot(&s));
    let qerr = quadratic_model_error(&g, &h, &s, actual, 70.0, MGCV_CONV_TOL);
    assert!(qerr < 1e-12, "expected ~0, got {qerr:.3e}");
}

/// A step whose realised change is nothing like the prediction is exactly what
/// the gate must catch — a two-cycle bouncing at ~1e-8 a step.
#[test]
fn quadratic_model_error_flags_a_mismatched_step() {
    let g = array![2.0];
    let h = array![[4.0]];
    let s = array![0.5];
    // Predicted -0.5; realised a token -1e-8.
    let qerr = quadratic_model_error(&g, &h, &s, -1e-8, 70.0, MGCV_CONV_TOL);
    assert!(qerr > QERROR_THRESH, "expected a refusal, got {qerr:.3e}");
}

#[test]
fn model_cannot_improve_uses_the_interior_minimum() {
    let g = array![-1.0];
    let h = array![[4.0]];
    // Model along s = 1: -t + 2t², minimum -1/8 at t = 1/4.
    let s = array![1.0];
    assert!(!model_cannot_improve(&g, &h, &s, 0.12));
    assert!(model_cannot_improve(&g, &h, &s, 0.13));
    // Uphill direction: nothing to gain at any length.
    assert!(model_cannot_improve(&g, &h, &(-&s), 1e-12));
}

#[test]
fn active_axes_keeps_a_curved_axis_whose_gradient_is_dead() {
    let g = array![1.0, 1e-12];
    let h = array![[1.0, 0.0], [0.0, 5.0]];
    assert_eq!(active_axes(&g, &h, 1e-7), vec![0, 1]);
}

#[test]
fn active_axes_always_yields_the_steepest_axis() {
    let g = array![1e-12, 3e-12];
    let h = array![[1e-12, 0.0], [0.0, 1e-12]];
    assert_eq!(
        active_axes(&g, &h, 1e-7),
        vec![1],
        "everything is under tolerance, so keep the largest gradient"
    );
}

#[test]
fn cap_step_preserves_direction() {
    let step = array![10.0, -5.0];
    let capped = cap_step(&step, None, 2.0);
    assert!((inf_norm(&capped) - 2.0).abs() < 1e-12);
    assert!(
        (capped[0] / capped[1] - step[0] / step[1]).abs() < 1e-12,
        "a global shrink must not rotate the step"
    );
}

/// The step-failure exit must call a blocked bound converged: the gradient is
/// large but points out of the box, so no feasible step can use it.
#[test]
fn step_failure_at_a_blocked_bound_is_convergence() {
    let theta = array![8.7, 10.0];
    let g = array![1e-9, -0.5];
    let h = array![[0.1, 0.0], [0.0, 1e-6]];
    let raw = array![1e-9, 3.0];
    let bnds = vec![(-50.0, 50.0), (-10.0, 10.0)];
    assert!(step_failure_is_convergence(
        &theta,
        &g,
        &h,
        &raw,
        Some(&bnds),
        70.0,
        0.5
    ));
}

#[test]
fn step_failure_with_a_live_interior_gradient_is_not_convergence() {
    let theta = array![0.0, 0.0];
    let g = array![5.0, 0.0];
    let h = array![[1.0, 0.0], [0.0, 1.0]];
    let raw = array![-5.0, 0.0];
    let bnds = vec![(-50.0, 50.0), (-50.0, 50.0)];
    assert!(!step_failure_is_convergence(
        &theta,
        &g,
        &h,
        &raw,
        Some(&bnds),
        70.0,
        5.0
    ));
}

#[test]
fn steepest_descent_dir_is_unit_in_the_max_component() {
    let g = array![-0.5, 2.0, 1.0];
    let s = steepest_descent_dir(&g);
    assert!((inf_norm(&s) - 1.0).abs() < 1e-12);
    assert!(s[1] < 0.0, "must oppose the gradient");
    assert_eq!(steepest_descent_dir(&array![0.0, 0.0]), array![0.0, 0.0]);
}
