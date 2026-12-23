//! `fit_quantile_qgam_with` against qgam 2.0.0 and 1.3.4 (`qgam()` with its
//! default GCV.Cp pilot, and with a REML one) on synthetic fixtures from
//! scripts/r/gen_qgam_calibration_fixtures.R, in both `QgamUnits`, and under
//! prior weights (`argGam = list(weights = w)`) on those from
//! scripts/r/gen_qgam_weighted_fixtures.R, and a quantile with no trend from
//! scripts/r/gen_qgam_flat_trend_fixture.R; the GCV pilot's derivatives
//! against finite differences.

use std::path::PathBuf;

use ndarray::{Array1, Array2};
use serde::Deserialize;

use gamrs::design::{Additive, TermSpec};
use gamrs::fit::qgam::pilot::GaussianGcv;
use gamrs::traits::ScoreDerivatives;
use gamrs::{
    fit_quantile_qgam_weighted, fit_quantile_qgam_with, DesignStrategy, QgamOpts, QgamUnits,
};

#[derive(Deserialize)]
struct Fixture {
    qgam_version: String,
    pilot: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    #[serde(default)]
    weights: Option<Vec<f64>>,
    k: usize,
    tau: f64,
    err: f64,
    #[serde(default)]
    err_converged: Option<f64>,
    log_sigma: f64,
    fitted: Vec<f64>,
}

fn load(name: &str) -> Fixture {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push(format!("tests/fixtures/{name}.json"));
    let txt = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    serde_json::from_str(&txt).expect("malformed fixture")
}

fn problem(fx: &Fixture) -> (Additive, Array2<f64>, Array1<f64>) {
    let d = fx.x[0].len();
    let x = Array2::from_shape_fn((fx.x.len(), d), |(i, j)| fx.x[i][j]);
    let terms = (0..d)
        .map(|col| TermSpec::Cr {
            col,
            k: fx.k,
            pc: None,
            by: None,
        })
        .collect();
    (Additive { terms }, x, Array1::from_vec(fx.y.clone()))
}

/// The fixture's fit in both units: the fixtures' y are of order 1, where
/// qgam's raw-unit stops and the standardised ones agree to these bars.
fn check(name: &str) {
    for units in [QgamUnits::Standardized, QgamUnits::Raw] {
        check_in(name, units);
    }
}

fn check_in(name: &str, units: QgamUnits) {
    let fx = load(name);
    let (design, x, y) = problem(&fx);
    let w = fx.weights.clone().map(Array1::from_vec);
    let opts = QgamOpts {
        version: fx.qgam_version.parse().unwrap(),
        pilot: fx.pilot.parse().unwrap(),
        units,
        ..QgamOpts::default()
    };
    let (fit, cal) = fit_quantile_qgam_weighted(
        &design,
        x.view(),
        y.view(),
        w.as_ref().map(|w| w.view()),
        fx.tau,
        opts,
    )
    .expect("fit");
    let curve = fit.predict(x.view()).expect("predict");
    let max_rel = curve
        .iter()
        .zip(&fx.fitted)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1e-8))
        .fold(0.0, f64::max);
    let scale = fx.y.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let max_abs = curve
        .iter()
        .zip(&fx.fitted)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!(
        "{name} {units:?}: err {:.6} (qgam {:.6}), log σ {:.5} (qgam {:.5}), curve max |Δ|/max|y| {:.2e}, max rel {max_rel:.2e}",
        cal.err, fx.err, cal.log_sigma, fx.log_sigma, max_abs / scale
    );
    // err: the SHASH fit is solved to convergence where qgam stops BFGS at
    // a relative change of 1.5e-8. Where the fixture has qgam's err with that
    // fit converged too, err must match it; qgam's own may then be further off.
    let err_bar = match fx.err_converged {
        Some(ec) => {
            eprintln!(
                "{name} {units:?}: err vs qgam's with its SHASH fit converged: rel {:.1e}",
                cal.err / ec - 1.0
            );
            assert!(
                (cal.err / ec - 1.0).abs() < 1e-5,
                "{units:?}: err {} vs converged {ec}",
                cal.err
            );
            1e-3
        }
        None => 1e-4,
    };
    assert!(
        (cal.err / fx.err - 1.0).abs() < err_bar,
        "{units:?}: err {} vs {}",
        cal.err,
        fx.err
    );
    assert!(
        (cal.log_sigma - fx.log_sigma).abs() < 1e-3,
        "{units:?}: log σ {} vs {}",
        cal.log_sigma,
        fx.log_sigma
    );
    assert!(
        max_abs / scale < 1e-5,
        "{units:?}: curve off by {:.2e} of max|y|",
        max_abs / scale
    );
    assert!(fit.converged, "{name} {units:?}: final fit not converged");
}

macro_rules! fixture_tests {
    ($($test:ident => $name:literal),* $(,)?) => {
        $(#[test] fn $test() { check($name); })*
    };
}

fixture_tests! {
    qgam_1d_heavy_tailed_upper_quantile => "qgam_1d_t3_n400_q0.9",
    qgam_1d_heavy_tailed_upper_quantile_gcv => "qgam_1d_t3_n400_q0.9_gcv",
    qgam_2d_skewed_lower_quantile => "qgam_2d_skew_n500_q0.2",
    qgam_2d_skewed_lower_quantile_gcv => "qgam_2d_skew_n500_q0.2_gcv",
    qgam134_1d_heavy_tailed_upper_quantile => "qgam134_1d_t3_n400_q0.9",
    qgam134_1d_heavy_tailed_upper_quantile_gcv => "qgam134_1d_t3_n400_q0.9_gcv",
    qgam134_2d_skewed_lower_quantile => "qgam134_2d_skew_n500_q0.2",
    qgam134_2d_skewed_lower_quantile_gcv => "qgam134_2d_skew_n500_q0.2_gcv",
    qgam_weighted_1d_upper_quantile => "qgam_w_1d_hetero_n400_q0.8",
    qgam_weighted_1d_upper_quantile_gcv => "qgam_w_1d_hetero_n400_q0.8_gcv",
    qgam_weighted_2d_lower_quantile => "qgam_w_2d_skew_n500_q0.2",
    qgam_weighted_2d_lower_quantile_gcv => "qgam_w_2d_skew_n500_q0.2_gcv",
    qgam134_weighted_1d_upper_quantile => "qgam134_w_1d_hetero_n400_q0.8",
    qgam134_weighted_1d_upper_quantile_gcv => "qgam134_w_1d_hetero_n400_q0.8_gcv",
    qgam134_weighted_2d_lower_quantile => "qgam134_w_2d_skew_n500_q0.2",
    qgam134_weighted_2d_lower_quantile_gcv => "qgam134_w_2d_skew_n500_q0.2_gcv",
}

/// With no trend in x, REML sends the smooth to its linear null space and
/// qgam's warm-started calibration pushes λ past 1e13. Fitted in the
/// design's own basis, rounding in the penalty's null space made the
/// penalised deviance negative there, the ELF fit ran λ off to ~1e19 with
/// every working weight zero, and the sandwich precision was singular.
#[test]
fn qgam134_flat_trend_fits_on_the_penalty_null_space() {
    check("qgam134_1d_flat_trend_n365_q0.1_gcv");
}

/// In the default units every fit and tolerance sees `y / sd(y)` (the
/// weighted sd under prior weights), so rescaling `y` by `c` shifts log σ by
/// exactly `ln c` and scales the curve by `c`, up to rounding, for both
/// pilots and both releases, even where a search stops on a flat criterion.
fn check_equivariance(name: &str) {
    let fx = load(name);
    let (design, x, y) = problem(&fx);
    let w = fx.weights.clone().map(Array1::from_vec);
    let w = w.as_ref().map(|w| w.view());
    for version in ["2.0.0", "1.3.4"] {
        for pilot in ["GCV.Cp", "REML"] {
            let opts = QgamOpts {
                version: version.parse().unwrap(),
                pilot: pilot.parse().unwrap(),
                ..QgamOpts::default()
            };
            let (a, ca) =
                fit_quantile_qgam_weighted(&design, x.view(), y.view(), w, fx.tau, opts).unwrap();
            let pa = a.predict(x.view()).unwrap();
            let range = pa.iter().map(|v| v.abs()).fold(0.0, f64::max);
            for c in [1e3, 1e-3] {
                let (b, cb) =
                    fit_quantile_qgam_weighted(&design, x.view(), (&y * c).view(), w, fx.tau, opts)
                        .unwrap();
                let pb = b.predict(x.view()).unwrap();
                let off = pa
                    .iter()
                    .zip(&pb)
                    .map(|(u, v)| (v / c - u).abs())
                    .fold(0.0, f64::max)
                    / range;
                let shift = cb.log_sigma - ca.log_sigma - c.ln();
                let case = format!("{name} {version} {pilot}, y·{c:e}");
                eprintln!(
                    "{case}: log σ shift − ln c {shift:.1e}, curve off {off:.1e} of max|curve|"
                );
                assert!(
                    (cb.err / ca.err - 1.0).abs() < 1e-9,
                    "{case}: err {} vs {}",
                    cb.err,
                    ca.err
                );
                assert!(
                    shift.abs() < 1e-9,
                    "{case}: log σ {} vs {}",
                    cb.log_sigma,
                    ca.log_sigma
                );
                // Looser than the two above: with the REML pilot the search can stop
                // a rounding step apart. Over 250 values of c the curve moves by up
                // to 1.9e-9, and which c do so depends on the CPU's BLAS kernel.
                assert!(off < 1e-8, "{case}: curve off by {off:.2e} of max|curve|");
            }
        }
    }
}

#[test]
fn qgam_calibration_is_equivariant_in_y() {
    check_equivariance("qgam_2d_skew_n500_q0.2");
}

#[test]
fn weighted_qgam_calibration_is_equivariant_in_y() {
    check_equivariance("qgam_w_2d_skew_n500_q0.2");
}

/// All-one prior weights are the unweighted calibration, for both pilots and
/// releases: the same err, log σ and curve to rounding. The REML pilot's
/// weighted and unweighted solves round apart (σ starts 1e-15 apart), and
/// Brent's parabolic steps carry that to ~1e-12 of the curve, as they carry
/// y·(1 + 1e-14 noise) to 1.4e-12 (2.0.0, REML pilot).
#[test]
fn all_one_weights_reproduce_the_unweighted_qgam_fit() {
    let fx = load("qgam_1d_t3_n400_q0.9");
    let (design, x, y) = problem(&fx);
    let ones = Array1::<f64>::ones(y.len());
    for version in ["2.0.0", "1.3.4"] {
        for pilot in ["GCV.Cp", "REML"] {
            let opts = QgamOpts {
                version: version.parse().unwrap(),
                pilot: pilot.parse().unwrap(),
                ..QgamOpts::default()
            };
            let (a, ca) =
                fit_quantile_qgam_with(&design, x.view(), y.view(), fx.tau, opts).unwrap();
            let (b, cb) = fit_quantile_qgam_weighted(
                &design,
                x.view(),
                y.view(),
                Some(ones.view()),
                fx.tau,
                opts,
            )
            .unwrap();
            let (pa, pb) = (a.predict(x.view()).unwrap(), b.predict(x.view()).unwrap());
            let range = pa.iter().map(|v| v.abs()).fold(0.0, f64::max);
            let off = pa
                .iter()
                .zip(&pb)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0, f64::max)
                / range;
            let case = format!("{version} {pilot}");
            eprintln!("{case}: all-one weights: err Δ {:.1e}, log σ Δ {:.1e}, curve off {off:.1e} of max|curve|",
                cb.err - ca.err, cb.log_sigma - ca.log_sigma);
            assert!(
                (cb.err / ca.err - 1.0).abs() < 1e-12,
                "{case}: err {} vs {}",
                cb.err,
                ca.err
            );
            assert!(
                (cb.log_sigma - ca.log_sigma).abs() < 1e-10,
                "{case}: log σ {} vs {}",
                cb.log_sigma,
                ca.log_sigma
            );
            assert!(off < 1e-10, "{case}: curve off by {off:.2e}");
        }
    }
}

/// Raw units are qgam's: tolerances see `y` as given, so rescaling `y`
/// moves where the searches stop and the fit is only nearly equivariant.
/// On `y / sd(y)` they are the default units, so raw on `y / sd(y)`,
/// rescaled, is the default fit on `y`.
#[test]
fn qgam_raw_units_follow_y_as_given() {
    let fx = load("qgam_2d_skew_n500_q0.2");
    let (design, x, y) = problem(&fx);
    let raw = QgamOpts {
        units: QgamUnits::Raw,
        ..QgamOpts::default()
    };
    let c = 1000.0;
    let (_, ca) = fit_quantile_qgam_with(&design, x.view(), y.view(), fx.tau, raw).unwrap();
    let (_, cb) = fit_quantile_qgam_with(&design, x.view(), (&y * c).view(), fx.tau, raw).unwrap();
    let shift = cb.log_sigma - ca.log_sigma - c.ln();
    eprintln!("raw units, y·{c}: log σ shift − ln c {shift:.1e}");
    assert!(
        shift.abs() > 1e-6 && shift.abs() < 1e-2,
        "log σ shift − ln c {shift:e}"
    );

    let n = y.len() as f64;
    let mean = y.sum() / n;
    let sd = (y.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
    let (a, ca) =
        fit_quantile_qgam_with(&design, x.view(), y.view(), fx.tau, QgamOpts::default()).unwrap();
    let (b, cb) = fit_quantile_qgam_with(&design, x.view(), (&y / sd).view(), fx.tau, raw).unwrap();
    let (pa, pb) = (a.predict(x.view()).unwrap(), b.predict(x.view()).unwrap());
    let range = pa.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let off = pa
        .iter()
        .zip(&pb)
        .map(|(u, v)| (v * sd - u).abs())
        .fold(0.0, f64::max)
        / range;
    let shift = ca.log_sigma - cb.log_sigma - sd.ln();
    assert!(
        shift.abs() < 1e-9 && off < 1e-9,
        "log σ shift {shift:e}, curve off {off:e}"
    );
}

/// The GCV score's gradient and Hessian against central differences of its
/// value and gradient, at a point away from its minimum on two smooths.
#[test]
fn gcv_pilot_derivatives_match_finite_differences() {
    let fx = load("qgam_2d_skew_n500_q0.2");
    let (design, x, y) = problem(&fx);
    let prep = design.prepare(x.view()).unwrap();
    let score = GaussianGcv::new(&prep.x_design, y.view(), &prep.s_list);
    let rho = Array1::from_vec(vec![1.3, -0.7]);
    let (_, g, h) = score.value_grad_hess(&rho).unwrap();
    let eps = 1e-5;
    for j in 0..rho.len() {
        let (mut up, mut dn) = (rho.clone(), rho.clone());
        up[j] += eps;
        dn[j] -= eps;
        let fd_g = (score.value(&up).unwrap() - score.value(&dn).unwrap()) / (2.0 * eps);
        assert!(
            (fd_g - g[j]).abs() < 1e-6 * g[j].abs().max(1e-3),
            "grad[{j}] {} vs FD {fd_g}",
            g[j]
        );
        let (gu, gd) = (
            score.value_and_grad(&up).unwrap().1,
            score.value_and_grad(&dn).unwrap().1,
        );
        for k in 0..rho.len() {
            let fd_h = (gu[k] - gd[k]) / (2.0 * eps);
            assert!(
                (fd_h - h[[j, k]]).abs() < 1e-6 * h[[j, k]].abs().max(1e-3),
                "hess[{j},{k}] {} vs FD {fd_h}",
                h[[j, k]]
            );
        }
    }
}

/// qgam's `lsig`: a fixed log σ skips the calibration and fits there; at the
/// calibrated value it reproduces the calibrated fit. Not bit for bit: the
/// calibrated final fit warm-starts from the search's best fit and the fixed
/// one starts cold, as in qgam, so they stop at slightly different λ.
#[test]
fn qgam_fixed_log_sigma_refits_the_calibrated_fit() {
    let fx = load("qgam_2d_skew_n500_q0.2_gcv");
    let (design, x, y) = problem(&fx);
    let (a, ca) =
        fit_quantile_qgam_with(&design, x.view(), y.view(), fx.tau, QgamOpts::default()).unwrap();
    let fixed = QgamOpts {
        log_sigma: Some(ca.log_sigma),
        ..QgamOpts::default()
    };
    let (b, cb) = fit_quantile_qgam_with(&design, x.view(), y.view(), fx.tau, fixed).unwrap();
    assert!(cb.evaluations.is_empty());
    assert_eq!(cb.log_sigma, ca.log_sigma);
    let (pa, pb) = (a.predict(x.view()).unwrap(), b.predict(x.view()).unwrap());
    let off = pa
        .iter()
        .zip(&pb)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0, f64::max);
    assert!(
        off < 1e-5 * pa.iter().map(|v| v.abs()).fold(0.0, f64::max),
        "curve off by {off}"
    );
}
