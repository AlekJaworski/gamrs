//! Family options the native fits accept but a given call does not read.
//! Passing one raises `ValueError` through `gamrs._options.reject_no_effect`,
//! which words the message the same way as the Python-side checks.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The family keyword options `family_name` reads; `None` for a name the fit
/// rejects anyway.
fn family_reads(family_name: &str) -> Option<&'static [&'static str]> {
    Some(match family_name {
        "gaussian" | "bernoulli" | "binomial" | "poisson" | "quasipoisson" | "quasibinomial"
        | "Gamma" | "gamma" | "inverse_gaussian" | "inverse.gaussian" => &[],
        "negbin" | "nb" => &["theta"],
        "tdist" | "scat" => &["nu", "sigma2"],
        "tweedie" | "tw" => &["tweedie_p", "tweedie_phi"],
        "ocat" => &["r"],
        "elf" | "quantile" => &["tau", "elf_sigma", "elf_lambda"],
        _ => return None,
    })
}

/// (name, passed) for each family keyword option of `fit` / `fit_additive`.
#[allow(clippy::too_many_arguments)]
pub(super) fn family_kwargs_passed(
    theta: Option<f64>,
    nu: Option<f64>,
    sigma2: Option<f64>,
    tweedie_p: Option<f64>,
    tweedie_phi: Option<f64>,
    r: Option<usize>,
    tau: Option<f64>,
    elf_sigma: Option<f64>,
    elf_lambda: Option<f64>,
) -> [(&'static str, bool); 9] {
    [
        ("theta", theta.is_some()),
        ("nu", nu.is_some()),
        ("sigma2", sigma2.is_some()),
        ("tweedie_p", tweedie_p.is_some()),
        ("tweedie_phi", tweedie_phi.is_some()),
        ("r", r.is_some()),
        ("tau", tau.is_some()),
        ("elf_sigma", elf_sigma.is_some()),
        ("elf_lambda", elf_lambda.is_some()),
    ]
}

/// Refuse each option in `passed` (name, was it passed) that
/// `family_name` does not read.
pub(super) fn reject_unused_family_kwargs(
    py: Python<'_>,
    family_name: &str,
    passed: &[(&'static str, bool)],
) -> PyResult<()> {
    let Some(reads) = family_reads(family_name) else {
        return Ok(());
    };
    let unused: Vec<&str> = passed
        .iter()
        .filter(|(name, given)| *given && !reads.contains(name))
        .map(|(name, _)| *name)
        .collect();
    let pronoun = if unused.len() == 1 { "it" } else { "them" };
    reject_no_effect(
        py,
        &unused,
        &format!("family {family_name:?} does not read {pronoun}"),
    )
}

/// `gamrs._options.reject_no_effect(names, reason)`: `Err(ValueError)` unless `names` is empty.
pub(super) fn reject_no_effect(py: Python<'_>, names: &[&str], reason: &str) -> PyResult<()> {
    if names.is_empty() {
        return Ok(());
    }
    py.import("gamrs._options")?
        .call_method1("reject_no_effect", (names.to_vec(), reason))?;
    Ok(())
}

/// NegBin's fixed θ: 2 unless given, and positive.
pub(super) fn negbin_theta(theta: Option<f64>) -> PyResult<f64> {
    let theta_val = theta.unwrap_or(2.0);
    if theta_val <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "negbin theta must be > 0; got theta={theta_val}"
        )));
    }
    Ok(theta_val)
}

/// A fixed Tweedie power, which must lie in (1, 2).
pub(super) fn tweedie_fixed_p(p_val: f64) -> PyResult<f64> {
    if !(1.0 < p_val && p_val < 2.0) {
        return Err(PyValueError::new_err(format!(
            "tweedie fixed p must be in (1, 2); got tweedie_p={p_val}"
        )));
    }
    Ok(p_val)
}

/// ocat's number of categories: required, at least 3.
pub(super) fn ocat_categories(r: Option<usize>) -> PyResult<usize> {
    let n_cats = r.ok_or_else(|| {
        PyValueError::new_err("family='ocat' requires r=K (number of ordered categories, K >= 3)")
    })?;
    if n_cats < 3 {
        return Err(PyValueError::new_err(format!(
            "ocat requires r >= 3, got r={n_cats}"
        )));
    }
    Ok(n_cats)
}

/// The quantile level: 0.5 unless given, and inside (0, 1).
pub(super) fn elf_tau(tau: Option<f64>) -> PyResult<f64> {
    let tau_val = tau.unwrap_or(0.5);
    if !(0.0 < tau_val && tau_val < 1.0) {
        return Err(PyValueError::new_err(format!(
            "elf/quantile tau must be in (0, 1); got tau={tau_val}"
        )));
    }
    Ok(tau_val)
}
