//! Every family and link against finite differences of itself, and every
//! density against R's. A new constructor in `gamrs::family` belongs in
//! `for_every_family`.

use gamrs::family::*;
use gamrs::traits::{shape_pair_index, Link, Loss, VarianceFn};
use ndarray::{array, Array1};
use serde_json::Value;

/// Fourth-order central difference.
fn slope(f: impl Fn(f64) -> f64, at: f64) -> f64 {
    let h = 2e-4 * at.abs().max(0.05);
    (8.0 * (f(at + h) - f(at - h)) - (f(at + 2.0 * h) - f(at - 2.0 * h))) / (12.0 * h)
}

#[track_caller]
fn close(what: &str, got: f64, want: f64, tol: f64) {
    let miss = (got - want).abs() / want.abs().max(1.0);
    assert!(miss < tol, "{what}: {got} but expected {want}");
}

const TOL: f64 = 1e-7;

trait Check {
    fn run<L, K, V>(&mut self, name: &str, family: Family<L, K, V>, ys: &[f64], etas: &[f64])
    where
        L: Loss + Clone,
        K: Link + Clone,
        V: VarianceFn + Clone;
}

fn for_every_family(check: &mut impl Check) {
    let any = [-2.0, 0.4, 3.0];
    let positive = [0.2, 1.0, 3.7];
    let counts = [0.0, 1.0, 4.0, 11.0];
    let binary = [0.0, 1.0];
    let with_zero = [0.0, 0.2, 3.7];
    check.run("gaussian", gaussian_identity(), &any, &any);
    check.run("bernoulli", bernoulli_logit(), &binary, &any);
    check.run(
        "quasibinomial",
        quasibinomial_logit(),
        &[0.0, 0.3, 1.0],
        &any,
    );
    check.run("poisson", poisson_log(), &counts, &any);
    check.run("quasipoisson", quasipoisson_log(), &counts, &any);
    check.run("gamma log", gamma_log(), &positive, &any);
    check.run("gamma inverse", gamma_inverse(), &positive, &positive);
    check.run("inverse gaussian", inverse_gaussian_log(), &positive, &any);
    check.run("negbin", negbin_log(2.3), &counts, &any);
    check.run("tweedie", tweedie_log(1.4, 0.7), &with_zero, &any);
    check.run(
        "tweedie fixed p",
        tweedie_log_fixed_p(1.4, 0.7),
        &with_zero,
        &any,
    );
    check.run("tdist", tdist_identity(4.5, 0.7), &any, &[-1.0, 0.1, 2.0]);
    let ocat = ocat_identity(array![0.3, -0.4], 4);
    check.run("ocat", ocat, &[1.0, 2.0, 3.0, 4.0], &any);
    check.run("elf", elf_identity(0.8, 0.6, 0.2), &any, &[-1.0, 0.1, 2.0]);
}

struct LinkAndVariance;

impl Check for LinkAndVariance {
    fn run<L, K, V>(&mut self, name: &str, family: Family<L, K, V>, _ys: &[f64], etas: &[f64])
    where
        L: Loss + Clone,
        K: Link + Clone,
        V: VarianceFn + Clone,
    {
        let (g, v) = (&family.link, &family.variance);
        for &eta in etas {
            let mu = g.inverse_link(eta);
            let at = |what: &str| format!("{name} {what} at eta={eta}");
            close(&at("g(g^-1)"), g.link(mu), eta, 1e-12);
            let fd = slope(|e| g.inverse_link(e), eta);
            close(&at("dmu/deta"), g.d_inverse_link(eta), fd, TOL);
            close(&at("g'"), g.d_link_dmu(mu), slope(|m| g.link(m), mu), TOL);
            let fd = slope(|m| g.d_link_dmu(m), mu);
            close(&at("g''"), g.d2_link_dmu(mu), fd, TOL);
            let fd = slope(|m| g.d2_link_dmu(m), mu);
            close(&at("g'''"), g.d3_link_dmu(mu), fd, TOL);
            let fd = slope(|m| g.d3_link_dmu(m), mu);
            close(&at("g''''"), g.d4_link_dmu(mu), fd, TOL);
            close(
                &at("V'"),
                v.d_variance(mu),
                slope(|m| v.variance(m), mu),
                TOL,
            );
            let fd = slope(|m| v.d_variance(m), mu);
            close(&at("V''"), v.d2_variance(mu), fd, TOL);
            let fd = slope(|m| v.d2_variance(m), mu);
            close(&at("V'''"), v.d3_variance(mu), fd, TOL);
        }
    }
}

#[test]
fn link_and_variance_derivatives() {
    for_every_family(&mut LinkAndVariance);
}

struct Deviance;

impl Check for Deviance {
    fn run<L, K, V>(&mut self, name: &str, family: Family<L, K, V>, ys: &[f64], etas: &[f64])
    where
        L: Loss + Clone,
        K: Link + Clone,
        V: VarianceFn + Clone,
    {
        let loss = &family.loss;
        // These carry their own weights; their V is a placeholder.
        let has_variance = !["tdist", "ocat", "elf"].contains(&name);
        for &eta in etas {
            let mu = family.link.inverse_link(eta);
            for &y in ys {
                let at = |what: &str| format!("{name} {what} at y={y} mu={mu}");
                let d1 = loss.d_loss_dmu(y, mu);
                let fd = slope(|m| loss.deviance_per_obs(y, m), mu);
                close(&at("D'"), d1, fd, TOL);
                let fd = slope(|m| loss.d_loss_dmu(y, m), mu);
                close(&at("D''"), loss.d2_loss_dmu(y, mu), fd, TOL);
                if has_variance {
                    let from_variance = -2.0 * (y - mu) / family.variance.variance(mu);
                    close(&at("D' from V"), d1, from_variance, 1e-12);
                }
            }
        }
    }
}

#[test]
fn deviance_derivatives() {
    for_every_family(&mut Deviance);
}

/// Derivatives in the shape parameters. `eta` is the argument, so `mu`
/// derivatives are taken through the link by `mu_slope`.
struct Shape {
    checked: Vec<String>,
}

impl Check for Shape {
    fn run<L, K, V>(&mut self, name: &str, family: Family<L, K, V>, ys: &[f64], etas: &[f64])
    where
        L: Loss + Clone,
        K: Link + Clone,
        V: VarianceFn + Clone,
    {
        let k = family.n_shape_params();
        if k == 0 {
            return;
        }
        self.checked.push(name.to_string());
        let theta = family.loss.get_shape_params();
        let with = |axis: usize, value: f64| {
            let mut params = theta.clone();
            params[axis] = value;
            let mut moved = family.loss.clone();
            moved.set_shape_params(&params);
            moved
        };
        let one = |v: f64| Array1::from_elem(1, v);
        let mu_slope = |f: &dyn Fn(f64) -> f64, mu: f64| slope(|m| f(family.link.link(m)), mu);
        for &eta in etas {
            let (mu, e) = (family.link.inverse_link(eta), one(eta));
            for &y in ys {
                let y1 = one(y);
                let at = |what: &str| format!("{name} {what} at y={y} mu={mu}");
                let level1 = |l: &L, e: f64| {
                    let d = l.level1_shape_derivatives(y1.view(), one(e).view(), None);
                    d.expect("level 1 shape derivatives")
                };
                let d = level1(&family.loss, eta);
                let fd = slope(|m| family.loss.d2_loss_dmu(y, m), mu);
                close(&at("D'''"), d.dmu3[0], fd, TOL);
                for (a, &at_a) in theta.iter().enumerate() {
                    let moving = |f: &dyn Fn(&L) -> f64| slope(|t| f(&with(a, t)), at_a);
                    // Tweedie's log phi scales the deviance from outside it.
                    let fd = moving(&|l| l.deviance_per_obs(y, mu));
                    close(&at("dD/dtheta"), d.dth[[0, a]], fd, TOL);
                    let fd = moving(&|l| l.d_loss_dmu(y, mu));
                    close(&at("dD'/dtheta"), d.dmuth[[0, a]], fd, TOL);
                    let fd = moving(&|l| l.d2_loss_dmu(y, mu));
                    close(&at("dD''/dtheta"), d.dmu2th[[0, a]], fd, TOL);
                }
                let level2 = family
                    .loss
                    .level2_shape_derivatives(y1.view(), e.view(), None);
                let Some(dd) = level2 else { continue };
                let fd = mu_slope(&|e| level1(&family.loss, e).dmu3[0], mu);
                close(&at("D''''"), dd.dmu4[0], fd, TOL);
                for (b, &at_b) in theta.iter().enumerate() {
                    let moving = |f: &dyn Fn(&L) -> f64| slope(|t| f(&with(b, t)), at_b);
                    let fd = moving(&|l| level1(l, eta).dmu3[0]);
                    close(&at("dD'''/dtheta"), dd.dmu3_th[[0, b]], fd, TOL);
                    for a in 0..=b {
                        let pair = shape_pair_index(a, b, k);
                        let fd = moving(&|l| level1(l, eta).dth[[0, a]]);
                        close(&at("d2D/dtheta2"), dd.dth2[[0, pair]], fd, TOL);
                        let fd = moving(&|l| level1(l, eta).dmuth[[0, a]]);
                        close(&at("d2D'/dtheta2"), dd.dmu_th2[[0, pair]], fd, TOL);
                        let fd = moving(&|l| level1(l, eta).dmu2th[[0, a]]);
                        close(&at("d2D''/dtheta2"), dd.dmu2_th2[[0, pair]], fd, TOL);
                    }
                }
            }
        }

        // The saturated log-likelihood. Tweedie is the one family that also
        // keeps its dispersion there.
        let y = Array1::from(ys.to_vec());
        let scale = |l: &L| {
            if name.starts_with("tweedie") {
                l.get_shape_params()[0].exp()
            } else {
                1.0
            }
        };
        let total = |l: &L| {
            ys.iter()
                .map(|&y| l.saturated_log_lik(y, scale(l)))
                .sum::<f64>()
        };
        let first = |l: &L| l.sum_saturated_log_lik_dtheta(y.view(), scale(l), None);
        let second = |l: &L| l.sum_saturated_log_lik_d2theta(y.view(), scale(l), None);
        for (a, &at_a) in theta.iter().enumerate() {
            let fd = slope(|t| total(&with(a, t)), at_a);
            close(
                &format!("{name} dls/dtheta{a}"),
                first(&family.loss)[a],
                fd,
                TOL,
            );
        }
        let eta = Array1::from_elem(ys.len(), etas[0]);
        let has_second = family
            .loss
            .level2_shape_derivatives(y.view(), eta.view(), None)
            .is_some();
        if has_second {
            for (b, &at_b) in theta.iter().enumerate() {
                for a in 0..=b {
                    let fd = slope(|t| first(&with(b, t))[a], at_b);
                    let got = second(&family.loss)[shape_pair_index(a, b, k)];
                    close(&format!("{name} d2ls/dtheta{a}dtheta{b}"), got, fd, TOL);
                }
            }
        }
    }
}

#[test]
fn shape_derivatives() {
    let mut check = Shape {
        checked: Vec::new(),
    };
    for_every_family(&mut check);
    let expected = ["negbin", "tweedie", "tweedie fixed p", "tdist", "ocat"];
    assert_eq!(check.checked, expected);
}

/// `ls(y) − D(y, μ)/2φ` is the log density.
#[test]
fn densities_match_r() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/family_density.json"
    );
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let numbers = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    for case in cases.as_array().unwrap() {
        let name = case["family"].as_str().unwrap();
        let phi = case["parameters"]["phi"].as_f64().unwrap_or(1.0);
        let (ys, mus) = (numbers(&case["y"]), numbers(&case["mu"]));
        for ((y, mu), want) in ys.iter().zip(&mus).zip(numbers(&case["log_density"])) {
            let (y, mu) = (*y, *mu);
            let ls_and_deviance = |l: &dyn Fn(f64) -> f64, d: f64| l(phi) - d / (2.0 * phi);
            macro_rules! density {
                ($loss:expr) => {{
                    let loss = $loss;
                    let rest = loss.omitted_log_lik(array![y].view(), None);
                    ls_and_deviance(
                        &|s| loss.saturated_log_lik(y, s) + rest,
                        loss.deviance_per_obs(y, mu),
                    )
                }};
            }
            let got = match name {
                "gaussian" => density!(Gaussian),
                "bernoulli" => density!(Bernoulli),
                "poisson" => density!(Poisson),
                "gamma" => density!(Gamma),
                "inverse_gaussian" => density!(InverseGaussian),
                "negbin" => density!(negbin_log(2.3).loss),
                "tweedie" => density!(tweedie_log(1.4, 0.7).loss),
                "tdist" => density!(tdist_identity(4.5, 0.7).loss),
                "ocat" => density!(ocat_identity(array![0.3, -0.4], 4).loss),
                "elf" => density!(elf_identity(0.8, 0.6, 0.2).loss),
                other => panic!("no family for {other}"),
            };
            close(
                &format!("{name} density at y={y} mu={mu}"),
                got,
                want,
                1e-10,
            );
        }
    }
}
