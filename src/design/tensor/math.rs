//! Tensor-specific math helpers: Kronecker products and penalty rescaling.

use super::*;

pub(super) fn invert(a: &Array2<f64>) -> Result<Array2<f64>> {
    use ndarray_linalg::Inverse;
    a.inv()
        .map_err(|e| GamrsError::Linalg(format!("sc tensor margin reparameterisation: {e}")))
}

/// Kronecker product `a ⊗ b`.
pub(super) fn kron(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (ar, ac) = a.dim();
    let (br, bc) = b.dim();
    let mut out = Array2::<f64>::zeros((ar * br, ac * bc));
    for i in 0..ar {
        for j in 0..ac {
            out.slice_mut(ndarray::s![i * br..(i + 1) * br, j * bc..(j + 1) * bc])
                .assign(&(b * a[[i, j]]));
        }
    }
    out
}

/// Row-wise Kronecker product: row `i` of the result is
/// `kron(A[i, :], B[i, :])` — matches mgcv `tensor.prod.model.matrix`.
/// Output shape: `(n, k_a * k_b)` with column index `j_a * k_b + j_b`.
pub(super) fn row_kron(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
    let n = a.nrows();
    debug_assert_eq!(b.nrows(), n);
    let k_a = a.ncols();
    let k_b = b.ncols();
    let mut out = Array2::<f64>::zeros((n, k_a * k_b));
    for i in 0..n {
        for j_a in 0..k_a {
            let a_val = a[[i, j_a]];
            let base = j_a * k_b;
            for j_b in 0..k_b {
                out[[i, base + j_b]] = a_val * b[[i, j_b]];
            }
        }
    }
    out
}

/// Rescale `S` by its largest (positive) eigenvalue. Mirrors mgcv
/// smooth.r:825 — needed for tensor product penalty conditioning.
pub(super) fn rescale_by_leading_eig(s: Array2<f64>) -> Result<Array2<f64>> {
    use ndarray_linalg::Eigh;
    let (eigs, _) = s
        .clone()
        .eigh(ndarray_linalg::UPLO::Lower)
        .map_err(|e| GamrsError::Linalg(format!("eigh failed in tensor penalty rescale: {e}")))?;
    let max_eig = eigs.iter().cloned().fold(0.0_f64, f64::max);
    if max_eig <= 0.0 {
        return Ok(s);
    }
    Ok(s / max_eig)
}

/// Kronecker product `S ⊗ I_k`. Produces an `(s_rows*k, s_cols*k)` block
/// matrix where the `(i, j)`-th block is `S[i, j] · I_k`.
pub(super) fn kron_with_identity_right(s: ndarray::ArrayView2<f64>, k: usize) -> Array2<f64> {
    let m = s.nrows();
    let n = s.ncols();
    let mut out = Array2::<f64>::zeros((m * k, n * k));
    for i in 0..m {
        for j in 0..n {
            let v = s[[i, j]];
            if v == 0.0 {
                continue;
            }
            for r in 0..k {
                out[[i * k + r, j * k + r]] = v;
            }
        }
    }
    out
}

/// Kronecker sandwich `I_left ⊗ S ⊗ I_right`. Produces a
/// `(left*m*right, left*n*right)` matrix used to lift a single margin's
/// `(m, n)` penalty into the full n-margin tensor-product coefficient
/// space. Column index in the product space is `((a * m) + i) * right + r`
/// for left-block `a`, S-row/col `i`, right-block `r`.
pub(super) fn kron_identity_sandwich(
    left: usize,
    s: ndarray::ArrayView2<f64>,
    right: usize,
) -> Array2<f64> {
    let m = s.nrows();
    let n = s.ncols();
    let rows = left * m * right;
    let cols = left * n * right;
    let mut out = Array2::<f64>::zeros((rows, cols));
    for a in 0..left {
        for i in 0..m {
            for j in 0..n {
                let v = s[[i, j]];
                if v == 0.0 {
                    continue;
                }
                let row_base = (a * m + i) * right;
                let col_base = (a * n + j) * right;
                for r in 0..right {
                    out[[row_base + r, col_base + r]] = v;
                }
            }
        }
    }
    out
}

/// Kronecker product `I_k ⊗ S`. Produces an `(k*s_rows, k*s_cols)` block
/// matrix where the `(i, i)`-th block is `S` and off-diagonal blocks zero.
pub(super) fn kron_with_identity_left(k: usize, s: ndarray::ArrayView2<f64>) -> Array2<f64> {
    let m = s.nrows();
    let n = s.ncols();
    let mut out = Array2::<f64>::zeros((k * m, k * n));
    for b in 0..k {
        let row_base = b * m;
        let col_base = b * n;
        for i in 0..m {
            for j in 0..n {
                out[[row_base + i, col_base + j]] = s[[i, j]];
            }
        }
    }
    out
}
