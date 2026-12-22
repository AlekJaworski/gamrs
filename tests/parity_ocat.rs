//! Ordered categories against mgcv's `ocat(R = …)`
//! (`scripts/r/gen_ocat_fixture.R`), and categories a smooth separates
//! exactly, where the likelihood has no maximum and mgcv usually stops with an
//! error.

use std::path::PathBuf;

use gamrs::design::{Additive, TermSpec};
use gamrs::family::{ocat_identity, OcatLoss};
use gamrs::{fit_with_design, FittedGam};
use ndarray::{stack, Array1, Array2, ArrayView2, Axis};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    a: Vec<f64>,
    b: Vec<f64>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    terms: usize,
    r: usize,
    y: Vec<f64>,
    weights: Vec<f64>,
    edf: f64,
    reml: f64,
    cut_points: Vec<f64>,
    eta: Vec<f64>,
}

fn fit(x: ArrayView2<f64>, y: &[f64], weights: Option<&[f64]>, r: usize, k: usize) -> FittedGam {
    let terms = (0..x.ncols())
        .map(|col| {
            let (pc, by) = (None, None);
            TermSpec::Cr { col, k, pc, by }
        })
        .collect();
    let y = Array1::from(y.to_vec());
    let weights = weights.map(|w| Array1::from(w.to_vec()));
    let weights = weights.as_ref().map(|w| w.view());
    let family = ocat_identity(Array1::zeros(r - 2), r);
    fit_with_design(family, Additive { terms }, x, y.view(), weights).unwrap()
}

fn farthest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

#[test]
fn fits_match_mgcv() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("tests/fixtures/ocat.json");
    let text = std::fs::read_to_string(path).unwrap();
    let fixture: Fixture = serde_json::from_str(&text).unwrap();
    let (a, b) = (Array1::from(fixture.a), Array1::from(fixture.b));
    let x = stack![Axis(1), a, b];
    for case in &fixture.cases {
        let name = &case.name;
        let x = x.slice(ndarray::s![.., ..case.terms]);
        let weighted = case.weights.iter().any(|&w| w != 1.0);
        let weights = weighted.then_some(case.weights.as_slice());
        let got = fit(x, &case.y, weights, case.r, 8);
        assert!(got.converged, "{name}");
        // Where b's effect is a straight line REML goes on falling towards
        // lambda = infinity, and mgcv stops a little sooner.
        let stops_early = matches!(name.as_str(), "four_categories" | "five_categories");
        let (eta_tol, edf_tol, reml_tol) = if stops_early {
            (3e-4, 2e-3, 2e-4)
        } else {
            (1e-8, 1e-8, 1e-8)
        };
        let eta = got.predict(x).unwrap();
        let mgcv_eta = Array1::from(case.eta.clone());
        let off = farthest(eta.as_slice().unwrap(), &case.eta) / mgcv_eta.std(0.0);
        assert!(off < eta_tol, "{name}: eta is {off:.1e} sd from mgcv");
        let off = (got.edf_total - case.edf).abs();
        assert!(
            off < edf_tol,
            "{name}: edf {} vs {}",
            got.edf_total,
            case.edf
        );
        let above = got.reml_value - case.reml;
        assert!(
            above < 1e-8 && above > -reml_tol,
            "{name}: REML {above:.1e} above"
        );
        let cuts = OcatLoss::new(got.shape_params.clone(), case.r);
        let off = farthest(&cuts.alpha()[1..case.r], &case.cut_points);
        assert!(off < 1e-5, "{name}: cut points {off:.1e} from mgcv");
    }
}

/// Four categories cut from `sin(x)` with no noise. The gaps and the smooth
/// can grow for ever, so whether the search calls itself converged is not
/// checked; that it ends on a usable fit is.
#[test]
fn separated_categories_give_a_usable_fit() {
    for seed in 0..6 {
        let n = 1200;
        let x = Array1::from_shape_fn(n, |i| {
            let golden = 0.618_033_988_749_894_9;
            10.0 * ((i as f64 + 0.17 * seed as f64) * golden).fract()
        });
        let y: Vec<f64> = x
            .iter()
            .map(|x: &f64| match x.sin() {
                s if s < -0.7 => 1.0,
                s if s < 0.2 => 2.0,
                s if s < 0.8 => 3.0,
                _ => 4.0,
            })
            .collect();
        let x: Array2<f64> = x.insert_axis(Axis(1));
        let got = fit(x.view(), &y, None, 4, 10);
        assert!(
            got.edf_total > 2.0 && got.edf_total <= 10.0,
            "edf {}",
            got.edf_total
        );
        let cuts = OcatLoss::new(got.shape_params.clone(), 4);
        let eta = got.predict(x.view()).unwrap();
        let right = eta.iter().zip(&y).filter(|(&eta, &y)| {
            let category = 1 + cuts.alpha()[1..4].iter().filter(|&&cut| cut < eta).count();
            category as f64 == y
        });
        let share = right.count() as f64 / n as f64;
        assert!(
            share > 0.98,
            "seed {seed}: {share:.3} of the rows in their category"
        );
    }
}

#[test]
fn ocat_fit_rejects_invalid_y() {
    // y must be integer in 1..=n_cats.
    let x = Array2::from_shape_vec((3, 1), vec![0.0, 0.5, 1.0]).unwrap();
    let y_bad = Array1::from_vec(vec![0.0, 2.0, 3.0]); // 0 is invalid
    let n_cats = 4usize;
    let theta0 = Array1::<f64>::zeros(n_cats - 2);
    let res = gamrs::fit(
        ocat_identity(theta0, n_cats),
        x.view(),
        y_bad.view(),
        None,
        4,
    );
    assert!(res.is_err(), "Ocat should reject y = 0");
}

#[test]
#[should_panic(expected = "Ocat requires R ≥ 3")]
fn ocat_family_rejects_low_n_cats_at_construction() {
    // With the typed canonical API, n_cats < 3 is rejected at the
    // `ocat_identity(...)` constructor — not at fit time. (`fit_ocat_cr`
    // used to fold this guard into the wrapper; the canonical entry trusts
    // the family to be well-formed.)
    let _ = ocat_identity(Array1::<f64>::zeros(0), 2);
}
