//! Thin-plate regression splines against mgcv's `s(..., bs = "tp")`
//! (`scripts/r/gen_thin_plate_fixture.R`): fitted values, predictions inside
//! and outside the data, standard errors, edf, λ and REML. Between them the
//! cases take every route through mgcv's basis construction.

use std::path::PathBuf;

use ndarray::{Array1, Array2, ArrayView1, Axis};
use serde::Deserialize;

use gamrs::basis::thin_plate::default_k;
use gamrs::design::{Additive, Select, TermSpec};
use gamrs::family::{gaussian_identity, poisson_log, tdist_identity};
use gamrs::fit::fit_bam;
use gamrs::{fit_with_design, FittedGam};

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x_train: Vec<Vec<f64>>,
    y_train: Vec<f64>,
    x_new: Vec<Vec<f64>>,
    mgcv: Mgcv,
}

#[derive(Deserialize)]
struct Mgcv {
    eta: Vec<f64>,
    eta_new: Vec<f64>,
    se_new: Vec<f64>,
    #[serde(deserialize_with = "one_or_many")]
    sp: Vec<f64>,
    #[serde(deserialize_with = "one_or_many")]
    edf: Vec<f64>,
    reml: f64,
}

/// jsonlite writes a vector of length one as a number.
fn one_or_many<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Either {
        One(f64),
        Many(Vec<f64>),
    }
    Ok(match Either::deserialize(d)? {
        Either::One(v) => vec![v],
        Either::Many(v) => v,
    })
}

fn cases() -> Vec<Case> {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("tests/fixtures/thin_plate.json");
    let text = std::fs::read_to_string(path).unwrap();
    serde_json::from_str::<Fixture>(&text).unwrap().cases
}

fn rows(v: &[Vec<f64>]) -> Array2<f64> {
    Array2::from_shape_vec((v.len(), v[0].len()), v.concat()).unwrap()
}

fn tp(d: usize, k: usize) -> TermSpec {
    let cols = (0..d).collect();
    TermSpec::Tps { cols, k }
}

fn cr(col: usize, k: usize) -> TermSpec {
    let (pc, by) = (None, None);
    TermSpec::Cr { col, k, pc, by }
}

fn fit(case: &Case) -> FittedGam {
    let x = rows(&case.x_train);
    let y = Array1::from_vec(case.y_train.clone());
    let (x, y) = (x.view(), y.view());
    let gaussian = |terms| fit_with_design(gaussian_identity(), Additive { terms }, x, y, None);
    let single = |d, k| Additive {
        terms: vec![tp(d, k)],
    };
    match case.name.as_str() {
        "1d_default_k" => gaussian(vec![tp(1, default_k(1))]),
        "2d" | "2d_plane" | "2d_sampled_knots" => gaussian(vec![tp(2, 30)]),
        "3d" => gaussian(vec![tp(3, 40)]),
        "2d_beside_cr" => gaussian(vec![tp(2, 25), cr(2, 8)]),
        "2d_repeated_locations" => gaussian(vec![tp(2, 20)]),
        "1d_k_equals_locations" => gaussian(vec![tp(1, 10)]),
        "1d_sampled_knots" => gaussian(vec![tp(1, 12)]),
        "2d_poisson" => fit_with_design(poisson_log(), single(2, 25), x, y, None),
        "2d_scat" => fit_with_design(tdist_identity(5.0, 0.1), single(2, 25), x, y, None),
        "2d_select" => {
            let terms = vec![tp(2, 20), cr(2, 8)];
            fit_with_design(gaussian_identity(), Select(Additive { terms }), x, y, None)
        }
        "2d_bam" => {
            let terms = vec![tp(2, 30), cr(2, 8)];
            fit_bam(gaussian_identity(), &Additive { terms }, x, y, None)
        }
        "2d_bam_poisson" => fit_bam(poisson_log(), &single(2, 25), x, y, None),
        other => panic!("no fit for case {other}"),
    }
    .unwrap_or_else(|e| panic!("{}: {e}", case.name))
}

fn largest_gap(a: ArrayView1<f64>, b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let gaps = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    gaps.fold(0.0, f64::max)
}

fn linear_predictor(fit: &FittedGam, x: &Array2<f64>) -> (Array1<f64>, Array1<f64>) {
    let design = fit.predictor.design(x.view()).unwrap();
    let variance = (design.dot(&fit.vcov) * &design).sum_axis(Axis(1));
    (design.dot(&fit.beta), variance.mapv(f64::sqrt))
}

#[test]
fn thin_plate_terms_match_mgcv() {
    let mut failures = Vec::new();
    for case in cases() {
        let f = fit(&case);
        let m = &case.mgcv;
        let spread = Array1::from_vec(m.eta.clone()).std(1.0);
        let (eta, _) = linear_predictor(&f, &rows(&case.x_train));
        let (eta_new, se_new) = linear_predictor(&f, &rows(&case.x_new));
        let relative: Array1<f64> = f.lambda.iter().zip(&m.sp).map(|(a, b)| a / b).collect();
        let gaps = [
            largest_gap(eta.view(), &m.eta) / spread,
            largest_gap(eta_new.view(), &m.eta_new) / spread,
            largest_gap(se_new.view(), &m.se_new) / spread,
            largest_gap(f.edf_per_term.view(), &m.edf),
            largest_gap(relative.view(), &vec![1.0; m.sp.len()]),
        ];
        // Where REML is nearly flat in λ, both programs stop a little short of
        // its minimum, and mgcv's own answer moves by up to 5e-6 sd when its
        // tolerances are tightened.
        let (bar, edf_bar, lambda_bar) = match case.name.as_str() {
            "2d_plane" | "2d_beside_cr" | "2d_poisson" | "2d_scat" | "2d_select" => {
                (1e-5, 2e-4, f64::INFINITY)
            }
            _ => (1e-8, 1e-8, 1e-8),
        };
        let bars = [bar, bar, bar, edf_bar, lambda_bar];
        if !f.converged || gaps.iter().zip(bars).any(|(&g, bar)| g > bar) {
            failures.push(format!(
                "{}: fitted, new, se, edf, λ off by {gaps:?}",
                case.name
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// REML never ends above mgcv's. Poisson's leaves out `Σ log(y!)`.
#[test]
fn the_search_ends_no_higher_than_mgcvs() {
    for case in cases().iter().filter(|c| !c.name.contains("poisson")) {
        let excess = fit(case).reml_value - case.mgcv.reml;
        assert!(excess < 1e-8, "{}: {excess:e} above mgcv", case.name);
    }
}

#[test]
fn a_flat_plane_costs_three_degrees_of_freedom() {
    let cases = cases();
    let plane = cases.iter().find(|c| c.name == "2d_plane").unwrap();
    assert!((fit(plane).edf_total - 3.0).abs() < 1e-3);
}

#[test]
fn the_order_of_the_rows_does_not_matter() {
    for name in ["1d_default_k", "2d", "2d_sampled_knots"] {
        let mut case = cases().into_iter().find(|c| c.name == name).unwrap();
        let x_new = rows(&case.x_new);
        let (before, _) = linear_predictor(&fit(&case), &x_new);
        case.x_train.reverse();
        case.y_train.reverse();
        let (after, _) = linear_predictor(&fit(&case), &x_new);
        let gap = largest_gap(before.view(), after.as_slice().unwrap());
        assert!(gap < 1e-9, "{name}: {gap:e}");
    }
}

#[test]
fn the_derivative_of_a_fit_matches_finite_differences() {
    let case = cases().into_iter().find(|c| c.name == "2d").unwrap();
    let f = fit(&case);
    let (x, h) = (rows(&case.x_new), 1e-6);
    for axis in 0..2 {
        let shifted = |by: f64| {
            let mut x = x.clone();
            x.column_mut(axis).mapv_inplace(|v| v + by);
            linear_predictor(&f, &x).0
        };
        let numeric = (shifted(h) - shifted(-h)) / (2.0 * h);
        let exact = f
            .predictor
            .design_deriv(x.view(), axis)
            .unwrap()
            .dot(&f.beta);
        let gap = largest_gap(exact.view(), numeric.as_slice().unwrap());
        assert!(gap < 1e-6, "axis {axis}: {gap:e}");
    }
}
