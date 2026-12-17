//! Thin-plate term, mgcv's `s(..., bs = "tp")`: the basis of
//! [`crate::basis::thin_plate`] with mgcv's penalty scaling and
//! identifiability constraint.

use ndarray::{Array2, ArrayView2, Axis};

use crate::basis::ThinPlateSpline;
use crate::error::{GamrsError, Result};
use crate::transform::{nullspace_householder_pub, r_mean, sweep_drop_column};

use super::{matrix_inf_norm, prepend_intercept, prepend_zero_column, Centring};

#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
pub struct ThinPlatePredictor {
    pub cols: Vec<usize>,
    /// The basis after the constraint: one column fewer than `k`.
    pub spline: ThinPlateSpline,
}

impl ThinPlatePredictor {
    pub(crate) fn design(&self, x_new: ArrayView2<f64>) -> Result<Array2<f64>> {
        let x = self.covariates(x_new)?;
        Ok(prepend_intercept(self.spline.evaluate(x.view()).view()))
    }

    pub(crate) fn design_deriv(&self, x_new: ArrayView2<f64>, axis: usize) -> Result<Array2<f64>> {
        let x = self.covariates(x_new)?;
        let d1 = match self.cols.iter().position(|&c| c == axis) {
            Some(margin) => self.spline.d1(x.view(), margin),
            None => Array2::zeros((x.nrows(), self.spline.map.ncols())),
        };
        Ok(prepend_zero_column(d1.view()))
    }

    fn covariates(&self, x: ArrayView2<f64>) -> Result<Array2<f64>> {
        covariates(x, &self.cols)
    }
}

fn covariates(x: ArrayView2<f64>, cols: &[usize]) -> Result<Array2<f64>> {
    if let Some(c) = cols.iter().find(|&&c| c >= x.ncols()) {
        return Err(GamrsError::InvalidParameter(format!(
            "a thin-plate term reads column {c} but x has only {} columns",
            x.ncols()
        )));
    }
    Ok(x.select(Axis(1), cols))
}

pub(super) struct ThinPlateTermFit {
    pub(super) design: Array2<f64>,
    pub(super) s_smooth: Array2<f64>,
    pub(super) predictor: ThinPlatePredictor,
}

impl ThinPlateTermFit {
    pub(super) fn build(
        x: ArrayView2<f64>,
        cols: &[usize],
        k: usize,
        centring: Centring,
    ) -> Result<Self> {
        if cols.is_empty() {
            return Err(GamrsError::InvalidParameter(
                "a thin-plate term needs at least one column".into(),
            ));
        }
        if (1..cols.len()).any(|i| cols[..i].contains(&cols[i])) {
            return Err(GamrsError::InvalidParameter(format!(
                "a thin-plate term must not repeat a column; got {cols:?}"
            )));
        }
        let fit = ThinPlateSpline::fit(covariates(x, cols)?.view(), k)?;
        let (mut spline, design) = (fit.spline, fit.design);
        let x_inf = matrix_inf_norm(design.view());
        let s_inf = matrix_inf_norm(fit.penalty.view());
        let penalty = fit.penalty * (x_inf * x_inf / s_inf);

        let (design, s_smooth) = match centring {
            Centring::Householder => {
                let c = nullspace_householder_pub(design.sum_axis(Axis(0)).view());
                spline.map = spline.map.dot(&c);
                (design.dot(&c), c.t().dot(&penalty).dot(&c))
            }
            Centring::SweepDrop => {
                let drop = sweep_drop_column(design.view());
                let keep: Vec<usize> = (0..k).filter(|&j| j != drop).collect();
                let mut design = design.select(Axis(1), &keep);
                let means = design.map_axis(Axis(0), r_mean);
                design -= &means;
                spline.map = spline.map.select(Axis(1), &keep);
                // The first polynomial is the constant 1.
                let mut constant = spline.map.row_mut(spline.knots.nrows());
                constant -= &means;
                let penalty = penalty.select(Axis(0), &keep).select(Axis(1), &keep);
                (design, penalty)
            }
        };
        Ok(Self {
            design,
            s_smooth,
            predictor: ThinPlatePredictor {
                cols: cols.to_vec(),
                spline,
            },
        })
    }
}
