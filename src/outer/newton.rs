//! `OuterSolver` for `NewtonWithHalving`: damped Newton on the outer score.

use super::*;
use crate::traits::StopReason;

impl OuterSolver for NewtonWithHalving {
    fn minimize<S: ScoreDerivatives>(&self, score: &S, theta0: Array1<f64>) -> Result<OuterFit> {
        let opts = &self.opts;
        let axis_caps = score.axis_step_caps();
        let axis_bounds = score.axis_bounds();
        let jump_axes = score.bound_jump_axes();
        let mut theta = theta0;
        // Clamp the initial point to any per-axis bounds — defensive
        // against `theta0` coming in from a heuristic outside the box.
        if let Some(ref bnds) = axis_bounds {
            for (i, &(lo, hi)) in bnds.iter().enumerate() {
                if i < theta.len() {
                    theta[i] = theta[i].clamp(lo, hi);
                }
            }
        }
        let (mut v, mut g, mut h) = score.value_grad_hess(&theta)?;
        let mut prev_v = f64::INFINITY;

        // Nothing to optimise. An all-parametric design has no penalties and,
        // for a fixed-dispersion family, no shape parameters either — so θ is
        // empty and there is no step to take. Return before the Newton
        // machinery, whose `active.is_empty()` safeguard would otherwise fall
        // back to `vec![0]` and index an empty gradient.
        //
        // This used to be handled incidentally: the old top-of-loop test
        // returned as soon as `grad_norm < tol`, and `inf_norm` of an empty
        // vector is 0. Adding mgcv's score-change VETO removed that accident,
        // because the veto holds convergence off for the first three iterations
        // regardless — so the empty case walked into the step builder and
        // panicked. Caught by `tests/python/test_smoke.py`'s all-parametric
        // Bernoulli case, which the Rust suite does not cover.
        if theta.is_empty() {
            return Ok(OuterFit {
                theta,
                value: v,
                grad_norm: 0.0,
                iterations: 0,
                converged: true,
                stop: StopReason::Converged,
            });
        }

        for iter in 0..opts.max_iters {
            if let Some(s) = score.stats() {
                s.bump_outer();
            }
            push_outer_path(&theta);
            // Score-relative gradient tolerance, matching mgcv gam.fit3.r:1644.
            let score_scale = v.abs() + 1.0;
            let grad_tol_abs = opts.grad_tol * score_scale;
            let grad_norm = inf_norm(&g);
            let grad_converged = grad_norm < grad_tol_abs;
            // Score-change test — a VETO on convergence, never a trigger for
            // it. mgcv `fast-REML.r:1587-1603` sets `converged <- TRUE`, clears
            // it if any |grad| exceeds tolerance, and then clears it AGAIN if
            // the REML value is still moving (re-enabling every axis so it
            // "can't progress" otherwise). It never concludes convergence FROM
            // a small score change.
            //
            // This code had the test inverted: a small `|ΔREML|` returned
            // `converged: true`, so the loop stopped wherever the steps went
            // quiet — which on a flat λ ridge is far from the argmin. Measured
            // on the synthetic flat-ridge fixture: the criterion's argmin is at
            // ρ ≈ 21.92 and the loop was stopping at ρ ≈ 16.77, leaving 3.6e-4
            // REML units and a systematic edf overshoot on every real adjuster
            // term. The gradient test below is the one that decides.
            //
            // NB: this only helps once the criterion is right. With the
            // shipped `log|A|`, running the optimiser further makes the fit
            // WORSE (garage_spaces $577 → $807) because it converges harder
            // onto the wrong function; with the observed `log|H|` the same
            // change gives $183 → $21.
            let reml_still_moving = if iter >= 3 {
                let denom = v.abs().max(1.0);
                ((v - prev_v) / denom).abs() > opts.reml_tol
            } else {
                true
            };

            if grad_converged && !reml_still_moving {
                return Ok(OuterFit {
                    theta,
                    value: v,
                    grad_norm,
                    iterations: iter,
                    converged: true,
                    stop: StopReason::Converged,
                });
            }

            // One iteration = build the candidate steps, probe them, accept the
            // best improvement. Everything that turns (θ, g, H, box) into a
            // candidate lives in `step.rs` so it can be tested without a score;
            // the ordering (Newton direction → project onto box → cap) is fixed
            // here and each stage documents why it sits where it does.
            let dim_tol = score_scale * opts.dim_tol;
            let active = step::active_axes(&g, &h, dim_tol);
            let (raw_step, pdef) = if opts.mgcv_indefinite {
                step::mgcv_newton_direction(&g, &h, &active)
            } else {
                (
                    step::newton_direction(&g, &h, &active, opts.hess_floor),
                    true,
                )
            };
            let projected = step::project_onto_box(&raw_step, &theta, axis_bounds.as_ref());
            let scaled_step = step::cap_step(&projected, axis_caps.as_ref(), opts.max_step);

            // The trial machinery is mgcv's `newton` (`gam.fit3.r:1426-1600`),
            // whose header lists four enhancements for coping with an indefinite
            // Hessian. gamrs had (i), the PSD perturbation, and (ii)/(iii). It did
            // NOT have the quadratic-model error gate that decides when the Newton
            // step is to be trusted at all, and it did not have (iv), the
            // steepest-descent trial — see the note where (iv) is declined below.
            // Both only matter when the Hessian goes indefinite, which is why 24
            // positive-definite parity fixtures never noticed; for scat / ocat /
            // tweedie an indefinite Hessian is the NORMAL state once a shape
            // parameter saturates.
            //
            // `max_half` is 30 unconditionally (`gam.fit3.r:1230`, default set at
            // `mgcv.r:2212`); the adaptive cap this used to carry — ported from
            // mgcv_rust `smooth.rs:2741-2772`, `stalled → 1 halving` — collapsed
            // the line search to a single probe exactly on the flat ridges where
            // more halving is needed, and silently made `step_min` unreachable.
            let max_half = 30;
            let (accepted, accepted_trial, accepted_v) = {
                let probe = |t: &Array1<f64>| -> Option<f64> {
                    if let Some(s) = score.stats() {
                        s.bump_line_search_trial();
                    }
                    match score.value(t) {
                        Ok(x) if x.is_finite() => Some(x),
                        _ => None,
                    }
                };
                let accept_margin = 1e-14 * v.abs();
                let improves = |vt: f64| vt < v - accept_margin;
                let qerr_of = |s: &Array1<f64>, vt: f64| -> f64 {
                    step::quadratic_model_error(&g, &h, s, vt - v, score_scale, step::MGCV_CONV_TOL)
                };
                let mut best: Option<(Array1<f64>, f64)> = None;

                // (0) The concave-axis bound jump, probed first and exempt from
                // the quadratic-model gate — see `step::concave_bound_jump`.
                if let Some(jump) = step::concave_bound_jump(
                    &theta,
                    &g,
                    &h,
                    &scaled_step,
                    axis_bounds.as_ref(),
                    jump_axes.as_ref(),
                    dim_tol,
                ) {
                    let trial = step::clamp_to_box(&theta + &jump, axis_bounds.as_ref());
                    if let Some(vt) = probe(&trial) {
                        if improves(vt) {
                            best = Some((trial, vt));
                        }
                    }
                }

                // An accepted jump is taken as it stands rather than compared
                // against the plain Newton step: the two differ ONLY on the
                // concave axes, where the jump is at the constrained optimum and
                // Newton is a short step toward it, so the comparison would cost a
                // probe per crawling iteration to confirm what the geometry
                // already says. Measured: probing both cost ~11% wall time across
                // the sweep for the same iteration counts.
                if best.is_none() {
                    // (1) The full (modified) Newton step. mgcv tests the halving
                    // loop's condition BEFORE entering it (`gam.fit3.r:1490`), so a
                    // full step that improved the score and matched the quadratic
                    // model is never halved away.
                    let mut trial_step = scaled_step.clone();
                    let mut trial = step::clamp_to_box(&theta + &trial_step, axis_bounds.as_ref());
                    let first_ok = match probe(&trial) {
                        Some(vt)
                            if improves(vt) && qerr_of(&trial_step, vt) < step::QERROR_THRESH =>
                        {
                            best = Some((trial.clone(), vt));
                            true
                        }
                        _ => false,
                    };

                    let mut sd_used = false;
                    if !first_ok {
                        // (2) mgcv's halving loop (`gam.fit3.r:1490-1552`),
                        // including its mid-loop switch to steepest descent at the
                        // fourth failed halving of an early iteration — "Newton
                        // really not working - switch to SD, but keeping step
                        // length".
                        let mut ii = 0usize;
                        let mut alpha = 1.0_f64;
                        while ii < max_half {
                            if ii == 3 && iter < 10 && !sd_used {
                                // Built here, not per iteration: this branch is the
                                // only reader, and it needs three consecutive
                                // halvings to have already failed.
                                let s_dir = step::steepest_descent_dir(&g);
                                let len = step::l2_norm(&trial_step).min(step::MAX_S_STEP);
                                let sn = step::l2_norm(&s_dir);
                                if sn > 0.0 {
                                    trial_step = &s_dir * (len / sn);
                                    sd_used = true;
                                } else {
                                    trial_step = &trial_step * 0.5;
                                    alpha *= 0.5;
                                }
                            } else {
                                trial_step = &trial_step * 0.5;
                                alpha *= 0.5;
                            }
                            trial = step::clamp_to_box(&theta + &trial_step, axis_bounds.as_ref());
                            if let Some(vt) = probe(&trial) {
                                // mgcv `gam.fit3.r:1515` stops enforcing the gate
                                // once halving has failed more than 4 times —
                                // "don't allow step to fail altogether just
                                // because of qerror".
                                let qerr = if ii > 4 {
                                    0.0
                                } else {
                                    qerr_of(&trial_step, vt)
                                };
                                if improves(vt) && qerr < step::QERROR_THRESH {
                                    best = Some((trial, vt));
                                    break;
                                }
                            }
                            ii += 1;
                            if alpha < opts.step_min {
                                break;
                            }
                            let sd_pending = !sd_used && iter < 10 && ii <= 3;
                            if !sd_pending
                                && step::model_cannot_improve(
                                    &g,
                                    &h,
                                    &(&trial - &theta),
                                    accept_margin,
                                )
                            {
                                break;
                            }
                        }
                    }
                    // (3) With `mgcv_indefinite`, an indefinite Hessian also gets
                    // mgcv's steepest-descent search (`newton`, the
                    // `!pdef && sd.unused` block): from `Sstep = −g/max|g|`,
                    // halving, keep the lowest point that also matches the
                    // quadratic model (the first trial is kept regardless), stop
                    // once a trial is worse than that point and it improves on
                    // `v`, at most 40 trials. The result replaces the halved
                    // Newton step if it is lower. Unlike mgcv, never uphill.
                    if opts.mgcv_indefinite && !pdef && !sd_used {
                        let gmax = inf_norm(&g);
                        if gmax > 0.0 {
                            let sstep = g.mapv(|x| -x / gmax);
                            let mut trial_step = &sstep * 2.0;
                            let mut sd_best: Option<(Array1<f64>, f64)> = None;
                            for _ in 0..40 {
                                trial_step = &trial_step * 0.5;
                                let trial =
                                    step::clamp_to_box(&theta + &trial_step, axis_bounds.as_ref());
                                let Some(vt) = probe(&trial) else { continue };
                                let keep = match &sd_best {
                                    None => true,
                                    Some((_, vb)) => {
                                        vt <= *vb && qerr_of(&trial_step, vt) < step::QERROR_THRESH
                                    }
                                };
                                if keep {
                                    sd_best = Some((trial, vt));
                                }
                                let vb = sd_best.as_ref().map_or(f64::INFINITY, |b| b.1);
                                if vb < v && vt > vb {
                                    break;
                                }
                            }
                            if let Some((t, vt)) = sd_best {
                                let newton_v = best.as_ref().map_or(f64::INFINITY, |b| b.1);
                                if improves(vt) && vt < newton_v {
                                    best = Some((t, vt));
                                }
                            }
                        }
                    }
                }

                // NOT ported: mgcv's enhancement (iv), the steepest-descent trial
                // it runs alongside Newton whenever the Hessian is indefinite
                // (`gam.fit3.r:1561-1602`). Ported, measured, removed. In gamrs's
                // setting it cost 5.2x the inner PIRLS calls — 9463 -> 49079 over
                // the 117-fit `outer_indefinite_axis` sweep — for a 2.7% reduction
                // in outer iterations and not one failure fixed, because
                // `Sstep = -grad/max|grad|` is unscaled: its largest component
                // there is the well-conditioned `log σ²` axis that is ALREADY at
                // its optimum, while the axis actually crawling (ν, `|H_ii| ~
                // 1e-3`) carries the smallest gradient. Steepest descent moves the
                // wrong axis, at up to 40 probes per iteration, on a family whose
                // Hessian is indefinite in nearly every iteration. mgcv can afford
                // it because its own gradient bar is 50x looser, so it takes far
                // fewer indefinite iterations before stopping. The cheap, targeted
                // replacement is `step::concave_bound_jump` above: one probe, and
                // it moves the axis that is actually stuck.
                //
                // The mid-loop SD switch at (2) IS kept — it costs nothing extra,
                // reusing a halving probe rather than adding a trial.
                //
                // DELIBERATE deviation, also from `gam.fit3.r:1598-1602`: mgcv
                // accepts the better of its two directions even when neither
                // improved the score, relying on `ii == maxHalf ⇒ converged` to
                // stop. gamrs keeps the score monotone and routes "nothing
                // improved" to the step-failure exit below, which classifies the
                // standing point instead of moving uphill first.
                match best {
                    Some((t, vt)) => (true, Some(t), vt),
                    None => (false, None, v),
                }
            };
            if let Some(trial) = accepted_trial {
                // One full eval at the accepted point to refresh (g, h).
                // If this fails (extremely rare — the value probe just
                // succeeded), keep the value-only success and let the next
                // iter retry with stale (g, h) — the next halving will
                // self-correct.
                if let Ok((v_full, g_full, h_full)) = score.value_grad_hess(&trial) {
                    prev_v = v;
                    theta = trial;
                    v = v_full;
                    g = g_full;
                    h = h_full;
                } else {
                    prev_v = v;
                    theta = trial;
                    v = accepted_v;
                    // g, h stale — keep last good ones.
                }
            }

            if !accepted {
                // No trial step improved the score. Whether that means "arrived"
                // or "stuck" is `step::step_failure_is_convergence`'s call — the
                // same classifier the iteration-budget exit below uses, so one
                // standing point cannot be called converged by one exit and not
                // by the other.
                let converged = step::step_failure_is_convergence(
                    &theta,
                    &g,
                    &h,
                    &raw_step,
                    axis_bounds.as_ref(),
                    v,
                    grad_norm,
                );
                return Ok(OuterFit {
                    theta,
                    value: v,
                    grad_norm,
                    iterations: iter + 1,
                    converged,
                    // mgcv accepts a zero step at the minimum; here it fails.
                    stop: if grad_converged {
                        StopReason::Converged
                    } else {
                        StopReason::StepFailed
                    },
                });
            }
        }

        // Iteration budget exhausted. mgcv `gam.fit3.r:1653-1658` warns here —
        // `"Iteration limit reached without full convergence - check carefully"` —
        // and RETURNS the estimate; it does not fail. gamrs used to raise
        // `NotConverged` and discard the fit, which made this exit the only one in
        // the file that throws: the step-failure exit above returns `Ok` with a
        // classified flag, and `fellner_schall_minimize` returns
        // `Ok(converged: false)` at its own cap. Same standing point, three
        // different outcomes depending on which exit happened to fire first.
        //
        // What was being discarded, measured on `outer_indefinite_axis` seed 21:
        // at the cap the score has plateaued to 3e-8 per iteration and the fit is
        // edf 2.7660 against 2.7660 for the same fit given 20000 iterations — the
        // remaining descent is 1.3e-8 REML units and $19 on a $550k curve, spent
        // marching ν from 1369 to 21963 on data that identifies neither. Raising
        // the budget is the wrong lever; returning what mgcv would return is the
        // right one. Callers that must distinguish "converged inside the budget"
        // from "hit the cap" compare `iterations` against `max_iters`, and the
        // Python wrapper warns whenever `converged` comes back false.
        Ok(OuterFit {
            theta,
            value: v,
            grad_norm: inf_norm(&g),
            iterations: opts.max_iters,
            converged: step::relaxed_grad_converged(inf_norm(&g), v),
            stop: StopReason::IterationLimit,
        })
    }
}
