//! A Gaussian REML fit with some prior weights at zero, against mgcv's
//! `gam(y ~ s(x0, k = 10, bs = "cr"), weights = w, method = "REML")` on the
//! data of tests/fixtures/qgam_w_1d_hetero_n400_q0.8.json (five zero weights,
//! one on an outlier). mgcv's criterion drops zero-weight rows (they count in
//! neither `n − Mp` nor the saturated likelihood), and its `sig2` is
//! `RSS/(n − edf)` over all rows.

use ndarray::{Array1, Array2};

use gamrs::family::gaussian_identity;
use gamrs::{fit_with_design, Additive, TermSpec};

#[test]
fn zero_weight_rows_drop_out_of_the_gaussian_reml_criterion() {
    let path = format!(
        "{}/tests/fixtures/qgam_w_1d_hetero_n400_q0.8.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let col = |k: &str| -> Vec<f64> {
        v[k].as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_f64().or_else(|| e[0].as_f64()).unwrap())
            .collect()
    };
    let x = Array2::from_shape_vec((400, 1), col("x")).unwrap();
    let (y, w) = (Array1::from_vec(col("y")), Array1::from_vec(col("weights")));
    assert_eq!(w.iter().filter(|&&v| v == 0.0).count(), 5);
    let terms = vec![TermSpec::Cr {
        col: 0,
        k: 10,
        pc: None,
        by: None,
    }];
    let f = fit_with_design(
        gaussian_identity(),
        Additive { terms },
        x.view(),
        y.view(),
        Some(w.view()),
    )
    .unwrap();
    // mgcv 1.9.4: pen.edf 6.61802, log(sp) 3.53648, sig2 0.3963644.
    eprintln!(
        "edf {:?}, log sp {:?}, scale {}",
        f.edf_per_term, f.rho, f.scale
    );
    assert!((f.edf_per_term[0] - 6.61802).abs() < 1e-5);
    assert!((f.rho[0] - 3.53648).abs() < 1e-5);
    assert!((f.scale / 0.3963644 - 1.0).abs() < 1e-6);
}
