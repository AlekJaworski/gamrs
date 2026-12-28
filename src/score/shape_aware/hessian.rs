//! The Hessian of `ShapeAwareEnvelopeScore`, closed-form from the family's
//! Level-1 and Level-2 derivatives at one PIRLS solve.

use ndarray::{Array1, Array2};

use crate::error::{GamrsError, Result};
use crate::inner::{GaussianInnerFit, LinearSolver};
use crate::traits::{shape_pair_index, Link, Loss, VarianceFn};

use super::super::profile::Profile;
use super::builder::ShapeInnerBuilder;
use super::score::{AtBetaHat, ShapeAwareEnvelopeScore};

mod ift;
mod level2;

impl<L, K, V, B, P, S> ShapeAwareEnvelopeScore<L, K, V, B, P, S>
where
    L: Loss + Clone,
    K: Link + Clone,
    V: VarianceFn + Clone,
    B: ShapeInnerBuilder<L, K, V, S>,
    P: Profile<L>,
    S: LinearSolver,
{
    /// `(value, grad, hess)` from one PIRLS solve at θ: the Hessian is closed-form
    /// in the family's Level-1 and Level-2 derivatives (mgcv `gdi2`).
    pub(super) fn compute_value_grad_hess_analytical(
        &self,
        theta: &Array1<f64>,
    ) -> Result<(f64, Array1<f64>, Array2<f64>)> {
        let _phase_total = crate::profile::scoped("value_grad_hess_total");
        let (fit, family) = {
            let _t = crate::profile::scoped("fit_inner_at");
            self.fit_inner_at(theta)?
        };
        self.accepted_fit.replace(self.last_fit.borrow().clone());
        let n_terms = self.s_list.len();
        let rho_slice: Vec<f64> = theta.slice(ndarray::s![..n_terms]).to_vec();
        let newton_tk = self.newton_tk(&fit, &family, &rho_slice);
        let value = {
            let _t = crate::profile::scoped("score_value");
            self.score_value(&fit, &family, &rho_slice, newton_tk.as_ref())
        };

        // **Tier 1a cache**: compute Level-1 derivatives ONCE here and
        // share between the gradient assembly (`eval_grad_with_fit_cached`)
        // and the Hessian dispatch (both consumers need it at the same
        // θ; this eliminates the second `family.loss.level1_shape_derivatives`
        // call that was costing ~50-100 μs per outer iter on scat).
        let n_shape = family.n_shape_params();
        let level1_cached = if n_shape > 0 {
            let _t = crate::profile::scoped("level1_compute_once");
            family.loss.level1_shape_derivatives(
                self.y.view(),
                fit.eta.view(),
                self.prior_weights.as_ref().map(|w| w.view()),
            )
        } else {
            None
        };

        let (g_center, ctx) = {
            let _t = crate::profile::scoped("eval_grad_with_fit");
            self.eval_grad_with_fit_cached(
                theta,
                &fit,
                &family,
                level1_cached.as_ref(),
                newton_tk.as_ref(),
            )?
        };

        let _t_hess = crate::profile::scoped("hess_dispatch");
        let prior_w = self.prior_weights.as_ref().map(|w| w.view());
        let level2 = family
            .loss
            .level2_shape_derivatives(self.y.view(), fit.eta.view(), prior_w);
        let (Some(lv1), Some(lv2)) = (level1_cached.as_ref(), level2.as_ref()) else {
            return Err(GamrsError::InvalidParameter(
                "a family with shape parameters needs their first and second derivatives".into(),
            ));
        };
        let hess = self.hess_via_ift_level2(
            theta,
            &fit,
            &family,
            lv1,
            lv2,
            n_shape,
            &ctx,
            newton_tk.as_ref(),
        )?;

        Ok((value, g_center, hess))
    }
}
