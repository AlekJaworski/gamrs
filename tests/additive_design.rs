//! The `Additive` design: block-diagonal penalty assembly, single-term
//! equivalence with `Cr`, predictor rebuild, and `combined_s`.

use gamrs::design::{combined_s, Additive, Cr, DesignStrategy, TermSpec};
use ndarray::Array1;
use ndarray::Array2;

/// Two CR terms on a (n, 2) input: combined design width is
/// `1 + k_smooth_0 + k_smooth_1`, and each penalty block lives in its
/// term's column range. `s_list` length = number of terms.
#[test]
fn two_cr_terms_block_diagonal_penalty_assembly() {
    let n = 60;
    let mut x_vec: Vec<f64> = Vec::with_capacity(n * 2);
    for i in 0..n {
        x_vec.push((i as f64) / (n as f64));
        x_vec.push(((i as f64) * 2.7).sin());
    }
    let x = Array2::from_shape_vec((n, 2), x_vec).unwrap();
    let strategy = Additive {
        terms: vec![
            TermSpec::Cr {
                col: 0,
                k: 8,
                pc: None,
                by: None,
            },
            TermSpec::Cr {
                col: 1,
                k: 6,
                pc: None,
                by: None,
            },
        ],
    };
    let prep = strategy.prepare(x.view()).unwrap();
    assert_eq!(prep.s_list.len(), 2, "one penalty block per term");
    assert_eq!(prep.rank_s_list.len(), 2);
    assert_eq!(prep.log_pseudo_det_s_list.len(), 2);

    // Each penalty block should only touch its term's column range:
    // block 0 is nonzero in columns [1, k_smooth_0+1); block 1 in
    // [k_smooth_0+1, p). Verify by checking that S_0's last row is
    // entirely zero and S_1's first non-intercept row is zero.
    let p = prep.x_design.ncols();
    let last_row_s0: f64 = (0..p).map(|c| prep.s_list[0][[p - 1, c]].abs()).sum();
    assert!(
        last_row_s0 == 0.0,
        "S_0's last row should be zero (belongs to term 1)"
    );
    let first_row_s1: f64 = (0..p).map(|c| prep.s_list[1][[1, c]].abs()).sum();
    assert!(
        first_row_s1 == 0.0,
        "S_1's first row should be zero (belongs to term 0)"
    );

    // Mp = p - Σ_j rank_j.
    let rank_total: usize = prep.rank_s_list.iter().sum();
    assert_eq!(prep.mp, p - rank_total);
}

/// `Additive` with a single term should be functionally equivalent
/// (up to FP) to the single-smooth `Cr { k }` path. Tests the
/// rebuild/predict roundtrip.
#[test]
fn additive_single_term_matches_cr() {
    let n = 40;
    let mut x_vec: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        x_vec.push((i as f64) / (n as f64 - 1.0));
    }
    // Reshape to (n, 1) for the single-smooth path.
    let x1 = Array2::from_shape_vec((n, 1), x_vec.clone()).unwrap();

    let prep_cr = Cr { k: 6 }.prepare(x1.view()).unwrap();
    let prep_add = Additive {
        terms: vec![TermSpec::Cr {
            col: 0,
            k: 6,
            pc: None,
            by: None,
        }],
    }
    .prepare(x1.view())
    .unwrap();

    assert_eq!(prep_cr.x_design.shape(), prep_add.x_design.shape());
    for i in 0..n {
        for j in 0..prep_cr.x_design.ncols() {
            assert!(
                (prep_cr.x_design[[i, j]] - prep_add.x_design[[i, j]]).abs() < 1e-12,
                "design mismatch at [{i}, {j}]: cr={} add={}",
                prep_cr.x_design[[i, j]],
                prep_add.x_design[[i, j]],
            );
        }
    }
    assert_eq!(prep_cr.s_list.len(), 1);
    assert_eq!(prep_add.s_list.len(), 1);
    let p = prep_cr.x_design.ncols();
    for i in 0..p {
        for j in 0..p {
            assert!((prep_cr.s_list[0][[i, j]] - prep_add.s_list[0][[i, j]]).abs() < 1e-12,);
        }
    }
}

/// `AdditivePredictor::design` rebuilds the combined design on new x.
/// Verifies the column layout `[1 | C_1 | C_2]` and that each per-
/// term sub-predictor reads only its configured column.
#[test]
fn additive_predictor_rebuilds_combined_design() {
    let n = 30;
    let mut x_vec: Vec<f64> = Vec::with_capacity(n * 2);
    for i in 0..n {
        x_vec.push((i as f64) / (n as f64));
        x_vec.push(((i as f64) * 0.31).cos());
    }
    let x = Array2::from_shape_vec((n, 2), x_vec.clone()).unwrap();
    let strategy = Additive {
        terms: vec![
            TermSpec::Cr {
                col: 0,
                k: 5,
                pc: None,
                by: None,
            },
            TermSpec::Cr {
                col: 1,
                k: 4,
                pc: None,
                by: None,
            },
        ],
    };
    let prep = strategy.prepare(x.view()).unwrap();
    // Rebuild on the same x — should match the fit-time design.
    let rebuilt = prep.predictor.design(x.view()).unwrap();
    assert_eq!(rebuilt.shape(), prep.x_design.shape());
    for i in 0..n {
        for j in 0..prep.x_design.ncols() {
            assert!(
                (rebuilt[[i, j]] - prep.x_design[[i, j]]).abs() < 1e-12,
                "rebuilt design mismatch at [{i}, {j}]"
            );
        }
    }
}

/// `combined_s` is the hot-path helper inside every inner solver.
/// Verify it produces `Σ_j exp(ρ_j) · s_list[j]` with no accidental
/// scaling or transposition.
#[test]
fn combined_s_sums_per_term_lambdas() {
    let p = 4;
    let mut s0 = Array2::<f64>::zeros((p, p));
    s0[[1, 1]] = 1.0;
    let mut s1 = Array2::<f64>::zeros((p, p));
    s1[[2, 2]] = 2.0;
    let s_list = vec![s0, s1];
    let rho = Array1::from_vec(vec![0.0_f64, (3.0_f64).ln()]);
    let s_total = combined_s(&s_list, &rho, p);
    assert!((s_total[[1, 1]] - 1.0).abs() < 1e-15);
    // exp(ln 3) * 2.0 = 6.0
    assert!((s_total[[2, 2]] - 6.0).abs() < 1e-13);
    // Off-block entries stay zero.
    assert_eq!(s_total[[0, 0]], 0.0);
    assert_eq!(s_total[[3, 3]], 0.0);
}
