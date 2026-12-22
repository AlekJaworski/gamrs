use super::*;

fn points(n: usize, d: usize) -> Array2<f64> {
    let mut rng = RRng::set_seed(7);
    Array2::from_shape_simple_fn((n, d), || rng.unif_rand())
}

#[test]
fn default_k_is_mgcvs() {
    let k: Vec<usize> = (1..=4).map(default_k).collect();
    assert_eq!(k, [10, 30, 110, 115]);
    assert_eq!(polynomial_powers(2), [[0, 0], [1, 0], [0, 1]]);
    assert_eq!(
        polynomial_powers(3)[..5],
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0]]
    );
}

/// Wood (2003) eq. 5: r³/12 in one dimension, r² log(r) / 8π in two, and with
/// the third-order penalty that three dimensions need, r³/96π.
#[test]
fn radial_functions_have_their_textbook_form() {
    use std::f64::consts::PI;
    let r = 0.7_f64;
    let expected = [
        r.powi(3) / 12.0,
        r * r * r.ln() / (8.0 * PI),
        r.powi(3) / (96.0 * PI),
    ];
    for (d, want) in (1..).zip(expected) {
        let got = Radial::new(d).value(r * r);
        assert!((got - want).abs() < 1e-15, "d={d}: {got} vs {want}");
    }
}

#[test]
fn the_design_at_the_fitted_rows_is_the_spline_evaluated_there() {
    for (n, d, k) in [(60, 1, 9), (150, 2, 20), (90, 3, 25), (12, 2, 12)] {
        let x = points(n, d);
        let fit = ThinPlateSpline::fit(x.view(), k).unwrap();
        let again = fit.spline.evaluate(x.view());
        let gap = (&fit.design - &again).fold(0.0_f64, |m, v| m.max(v.abs()));
        // The eigenpairs converge to 1e-11 of the largest, and the columns that
        // belong to the smallest are scaled up.
        assert!(gap < 1e-7, "n={n}, d={d}: {gap}");
    }
}

#[test]
fn the_penalty_leaves_exactly_the_polynomials_free() {
    let fit = ThinPlateSpline::fit(points(120, 2).view(), 15).unwrap();
    let (values, _) = fit.penalty.eigh(UPLO::Lower).unwrap();
    let largest = values[14];
    assert!(values.iter().take(3).all(|v| v.abs() < 1e-12 * largest));
    assert!(values.iter().skip(3).all(|&v| v > 1e-6 * largest));
}

#[test]
fn derivatives_match_finite_differences() {
    let h = 1e-6;
    for d in 1..=4 {
        let fit = ThinPlateSpline::fit(points(130, d).view(), null_space_dim(d) + 6).unwrap();
        let at = points(20, d) * 1.2 - 0.1;
        for axis in 0..d {
            let (mut up, mut down) = (at.clone(), at.clone());
            up.column_mut(axis).mapv_inplace(|v| v + h);
            down.column_mut(axis).mapv_inplace(|v| v - h);
            let numeric =
                (fit.spline.evaluate(up.view()) - fit.spline.evaluate(down.view())) / (2.0 * h);
            let exact = fit.spline.d1(at.view(), axis);
            for (a, b) in exact.iter().zip(&numeric) {
                assert!((a - b).abs() < 1e-6 * (1.0 + a.abs()), "d={d}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn eigenpairs_are_the_largest_in_absolute_value() {
    let x = points(220, 2);
    let e = Radial::new(2).matrix(x.view());
    let (values, vectors) = largest_eigenpairs(e.view(), 24).unwrap();
    let (all, _) = e.eigh(UPLO::Lower).unwrap();
    let mut want: Vec<f64> = all.to_vec();
    want.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
    want.truncate(24);
    want.sort_by(|a, b| b.total_cmp(a));
    for (got, want) in values.iter().zip(&want) {
        assert!(
            (got - want).abs() < 1e-11 * all[219].abs(),
            "{got} vs {want}"
        );
    }
    let residual = e.dot(&vectors) - &vectors * &values;
    assert!(residual.iter().all(|r| r.abs() < 1e-9 * all[219].abs()));
}

/// A matrix with two distinct eigenvalues closes its Krylov space after two
/// steps.
#[test]
fn eigenpairs_survive_repeated_eigenvalues() {
    let a = Array2::<f64>::eye(40) + Array2::from_elem((40, 40), 0.5);
    let (values, vectors) = largest_eigenpairs(a.view(), 5).unwrap();
    assert!((values[0] - 21.0).abs() < 1e-12);
    assert!(values.iter().skip(1).all(|v| (v - 1.0).abs() < 1e-12));
    let gram = vectors.t().dot(&vectors) - Array2::<f64>::eye(5);
    assert!(gram.iter().all(|g| g.abs() < 1e-12));
}

#[test]
fn numbers_are_written_as_r_writes_them() {
    let cases = [
        (0.0, "0"),
        (-0.5, "-0.5"),
        (100000.0, "1e+05"),
        (123456.0, "123456"),
        (0.0001, "1e-04"),
        (0.00012345, "0.00012345"),
        (0.1 + 0.2, "0.3"),
        (-1.0 / 3.0, "-0.333333333333333"),
        (1.0 / 81920.0, "1.220703125e-05"),
    ];
    for (value, text) in cases {
        assert_eq!(r_text(value), text);
    }
}

#[test]
fn unusable_k_is_refused() {
    let message = |x: Array2<f64>, k| ThinPlateSpline::fit(x.view(), k).unwrap_err().to_string();
    assert!(message(points(50, 2), 3).contains("needs k >= 4"));
    let repeated = Array2::from_shape_fn((50, 1), |(i, _)| (i % 6) as f64);
    assert!(message(repeated, 10).contains("only 6 distinct"));
}
