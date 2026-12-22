//! `FamilyFitWithSolver` for ocat (identity link + `OcatVariance`), with mgcv's
//! empirical θ start.

use super::*;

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
        let n_cats = family.loss.n_cats();
        for (i, &yi) in y.iter().enumerate() {
            let r = yi.round() as i64;
            if r < 1 || (r as usize) > n_cats {
                return Err(GamrsError::InvalidParameter(format!(
                    "Ocat requires y to be an integer in 1..={n_cats}; got y={yi} at row {i}"
                )));
            }
        }
        // All-zero log-gaps are the placeholder callers pass for "from the data".
        let supplied = Array1::from(family.loss.get_shape_params());
        let gaps = if supplied.iter().all(|&t| t == 0.0) {
            ocat_init_theta(y, n_cats)
        } else {
            supplied
        };

        let start = ocat_identity(gaps.clone(), n_cats);
        let n_terms = prep.s_list.len();
        let rho0 = MgcvInit {
            weights: Some(ocat_initial_weights(&start.loss, y, prior_weights)),
        }
        .init(y, &prep.x_design, &prep.s_list);
        let theta0 = rho0.iter().chain(&gaps).copied().collect();
        fit_shape_aware::<_, _, _, _, _, S, _, _>(
            prep,
            x,
            y,
            prior_weights,
            start,
            theta0,
            PirlsInnerBuilder,
            FixedAtOneProfile,
            move |theta| ocat_identity(theta.slice(ndarray::s![n_terms..]).to_owned(), n_cats),
            |_, _, _| 1.0,
            LinkKind::Identity,
        )
    }
}
