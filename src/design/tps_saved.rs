//! The thin-plate term that gamrs fitted up to 0.24.1: radial functions at
//! `k` evenly spaced rows, rotated. [`super::tps`] replaced it with mgcv's;
//! only prediction remains, for models saved with it.

use ndarray::{Array2, ArrayView2};

use crate::error::{GamrsError, Result};

use super::{prepend_intercept, prepend_zero_column};

#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
pub struct TpsPredictor {
    pub cols: Vec<usize>,
    pub knots: Array2<f64>,
    /// Eigenvectors of E_kk used to rotate the raw radial basis into the
    /// eigenbasis. Stored at fit time so predict-time `design` produces
    /// the same orthogonal columns the fit saw.
    pub v_rot: Array2<f64>,
}

impl TpsPredictor {
    pub(crate) fn design(&self, x_new: ArrayView2<f64>) -> Result<Array2<f64>> {
        self.check_cols(x_new)?;
        let raw = self.tps_design(x_new, None);
        let rotated = raw.dot(&self.v_rot);
        Ok(prepend_intercept(rotated.view()))
    }

    pub(crate) fn design_deriv(&self, x_new: ArrayView2<f64>, axis: usize) -> Result<Array2<f64>> {
        self.check_cols(x_new)?;
        let raw_d1 = self.tps_design(x_new, Some(axis));
        let rotated_d1 = raw_d1.dot(&self.v_rot);
        Ok(prepend_zero_column(rotated_d1.view()))
    }

    fn check_cols(&self, x_new: ArrayView2<f64>) -> Result<()> {
        for &c in &self.cols {
            if c >= x_new.ncols() {
                return Err(GamrsError::InvalidParameter(format!(
                    "TpsPredictor: term reads column {c} but x has only {} columns",
                    x_new.ncols()
                )));
            }
        }
        Ok(())
    }

    fn tps_design(&self, x_new: ArrayView2<f64>, deriv_axis: Option<usize>) -> Array2<f64> {
        let d = self.cols.len();
        let k = self.knots.nrows();
        let n = x_new.nrows();
        let mut out = Array2::<f64>::zeros((n, k));
        let deriv_margin: Option<usize> =
            deriv_axis.and_then(|ax| self.cols.iter().position(|&c| c == ax));
        if deriv_axis.is_some() && deriv_margin.is_none() {
            return out;
        }
        for i in 0..n {
            for j in 0..k {
                let mut r2 = 0.0_f64;
                let mut diff_axis = 0.0_f64;
                for m in 0..d {
                    let dxm = x_new[[i, self.cols[m]]] - self.knots[[j, m]];
                    r2 += dxm * dxm;
                    if Some(m) == deriv_margin {
                        diff_axis = dxm;
                    }
                }
                let r = r2.sqrt();
                if deriv_margin.is_some() {
                    out[[i, j]] = tps_eta_deriv(r, d, diff_axis);
                } else {
                    out[[i, j]] = tps_eta(r, d);
                }
            }
        }
        out
    }
}

fn tps_eta(r: f64, d: usize) -> f64 {
    if r < 1e-12 {
        return 0.0;
    }
    match d {
        1 => r.powi(3) / 12.0,
        2 => r.powi(2) * r.ln() / (8.0 * std::f64::consts::PI),
        3 => -r / 8.0,
        _ => {
            let power = 2 * 2 - d as i32;
            if power > 0 {
                if power % 2 == 0 {
                    r.powi(power) * r.ln()
                } else {
                    r.powi(power)
                }
            } else {
                r.ln()
            }
        }
    }
}

fn tps_eta_deriv(r: f64, d: usize, diff: f64) -> f64 {
    if r < 1e-12 {
        return 0.0;
    }
    let eta_prime = match d {
        1 => r.powi(2) / 4.0,
        2 => (2.0 * r * r.ln() + r) / (8.0 * std::f64::consts::PI),
        3 => -1.0 / 8.0,
        _ => {
            let power = 2 * 2 - d as i32;
            if power > 0 {
                if power % 2 == 0 {
                    (power as f64) * r.powi(power - 1) * r.ln() + r.powi(power - 1)
                } else {
                    (power as f64) * r.powi(power - 1)
                }
            } else {
                1.0 / r
            }
        }
    };
    eta_prime * diff / r
}
