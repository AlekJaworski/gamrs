//! The scaled t's derivatives against the formulas `proofs/Gamrs/Scat.lean`
//! proves, evaluated there in exact arithmetic (`proofs/ScatFixture.lean`). The
//! proofs are about a copy of these formulas; this is what ties the copy to the
//! code.

use gamrs::family::tdist_identity;
use gamrs::traits::{shape_pair_index, Loss};
use ndarray::array;

/// Rounding allowed, in units of `f64::EPSILON`, on the value and on
/// `(ν+1)·s^(−k/2)`, the size of the terms that cancel in a `k`-th μ-derivative
/// up to their numeric factors, the largest of which is 96 (in `dmu4`).
const ULPS: f64 = 96.0;

#[test]
fn derivatives_match_the_proved_formulas() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/scat_lean.csv");
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let names: Vec<&str> = lines.next().unwrap().split(',').collect();
    let mut worst = vec![(0.0_f64, String::new()); names.len()];
    let mut rows = 0;
    for line in lines {
        let v: Vec<f64> = line.split(',').map(|x| x.parse().unwrap()).collect();
        let (y, eta, nu, sigma2) = (v[0], v[1], v[2], v[3]);
        let loss = tdist_identity(nu, sigma2).loss;
        let (ya, ea) = (array![y], array![eta]);
        let d = loss
            .level1_shape_derivatives(ya.view(), ea.view(), None)
            .unwrap();
        let dd = loss
            .level2_shape_derivatives(ya.view(), ea.view(), None)
            .unwrap();
        let (r, s) = (y - eta, nu * sigma2 + (y - eta).powi(2));
        let p = |a, b| shape_pair_index(a, b, 2);
        // Each column's value here, and how many μ-derivatives it takes.
        let got = |name: &str| -> (f64, i32) {
            match name {
                "dmu" => (loss.d_loss_dmu(y, eta), 1),
                "dmu2" => (loss.d2_loss_dmu(y, eta), 2),
                "dmu3" => (d.dmu3[0], 3),
                "dth_0" => (d.dth[[0, 0]], 0),
                "dth_1" => (d.dth[[0, 1]], 0),
                "dmuth_0" => (d.dmuth[[0, 0]], 1),
                "dmuth_1" => (d.dmuth[[0, 1]], 1),
                "dmu2th_0" => (d.dmu2th[[0, 0]], 2),
                "dmu2th_1" => (d.dmu2th[[0, 1]], 2),
                "dmu4" => (dd.dmu4[0], 4),
                "dmu3_th_0" => (dd.dmu3_th[[0, 0]], 3),
                "dmu3_th_1" => (dd.dmu3_th[[0, 1]], 3),
                "dth2_00" => (dd.dth2[[0, p(0, 0)]], 0),
                "dth2_01" => (dd.dth2[[0, p(0, 1)]], 0),
                "dth2_11" => (dd.dth2[[0, p(1, 1)]], 0),
                "dmu_th2_00" => (dd.dmu_th2[[0, p(0, 0)]], 1),
                "dmu_th2_01" => (dd.dmu_th2[[0, p(0, 1)]], 1),
                "dmu_th2_11" => (dd.dmu_th2[[0, p(1, 1)]], 1),
                "dmu2_th2_00" => (dd.dmu2_th2[[0, p(0, 0)]], 2),
                "dmu2_th2_01" => (dd.dmu2_th2[[0, p(0, 1)]], 2),
                "dmu2_th2_11" => (dd.dmu2_th2[[0, p(1, 1)]], 2),
                other => panic!("no Rust value for column {other}"),
            }
        };
        for (i, name) in names.iter().enumerate().skip(4) {
            let (got, k) = got(name);
            let size = v[i].abs() + (nu + 1.0) * s.powf(-0.5 * k as f64);
            let miss = (got - v[i]).abs() / (size * f64::EPSILON);
            if miss.is_nan() || miss > worst[i].0 {
                let at = format!("{got} but {} at r={r} nu={nu} sigma2={sigma2}", v[i]);
                worst[i] = (miss, at);
            }
        }
        rows += 1;
    }
    assert_eq!(rows, 500);
    for (name, (miss, at)) in names.iter().zip(&worst).skip(4) {
        println!("{name}: {miss:.1} ulps");
        assert!(*miss < ULPS, "{name}: {miss:.1} ulps, {at}");
    }
}
