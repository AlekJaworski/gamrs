"""Parity tier — prior-weighted fits of the Newton-weight families vs mgcv.

Fixtures from ``scripts/r/gen_weighted_fixtures.R``: 2-D additive, log link,
prior weights drawn from U(0.2, 3).
"""

from __future__ import annotations

import numpy as np
import pytest

import gamrs

from conftest import load_fixture, max_rel_err, x_train_2d, y_train

pytestmark = pytest.mark.parity


def _fit(stem, family, **kwargs):
    fx = load_fixture(stem)
    x = x_train_2d(fx)
    w = np.asarray(fx["inputs"]["weights"], dtype=np.float64)
    fitted = gamrs.fit_additive(
        family, x, y_train(fx), [gamrs.CrTerm(0, k=8), gamrs.CrTerm(1, k=8)], weights=w, **kwargs
    )
    mo = fx["mgcv_output"]
    rel = max_rel_err(np.exp(np.asarray(fitted.predict(x))), np.asarray(mo["predictions_train"]))
    drho = np.max(np.abs(np.asarray(fitted.rho) - np.log(mo["sp"])))
    return fx, fitted, rel, drho


@pytest.mark.parametrize(
    "stem,family",
    [
        ("2d_gamma_log_weighted_n400_k8_cr", "gamma"),
        ("2d_invgauss_log_weighted_n400_k8_cr", "inverse_gaussian"),
        ("2d_nb_log_weighted_n400_k8_cr", "nb"),
        ("2d_tw_log_weighted_n400_k8_cr", "tw"),
    ],
)
def test_weighted_parity(stem, family):
    fx, fitted, rel, drho = _fit(stem, family)
    assert rel < 5e-5, f"{stem}: μ rel {rel:.3e}"
    assert drho < 1e-3, f"{stem}: max |Δρ| {drho:.3e}"
    if family == "nb":
        theta = float(np.exp(fitted.shape_params[0]))
        assert abs(theta / fx["inputs"]["nb_theta_hat"] - 1) < 1e-4, theta
    assert abs(fitted.reml_value - fx["mgcv_output"]["reml"]) < 1e-5


@pytest.mark.parametrize("method", ["REML", "efs"])
def test_reml_includes_the_terms_only_the_data_decide(method):
    """``log y!`` and ``log choose(w, wy)``, from
    ``scripts/r/gen_reml_constant_fixture.R``."""
    fx = load_fixture("reml_constants")
    x = np.asarray(fx["x"])[:, None]
    family = {"poisson": "poisson", "binomial": "bernoulli"}
    stopping = {"REML": 1e-5, "efs": 0.05}[method]
    for case in fx["cases"]:
        fitted = gamrs.Gam(
            family=family[case["family"]], terms=[gamrs.CrTerm(0, k=10)], method=method
        ).fit(x, np.asarray(case["y"], float), sample_weight=np.asarray(case["weights"], float))
        assert abs(fitted.reml_value_ - case["reml"]) < stopping, case["name"]


@pytest.mark.parametrize("case", ["few", "many"])
def test_weighted_scat_reml(case):
    """From ``scripts/r/gen_scat_weighted_reml_fixture.R``. ``few`` has 12
    distinct x, so its products run over the distinct rows. edf is left out:
    mgcv's ``scat`` drops the prior weights from ``EDmu2``, gamrs keeps them."""
    fx = load_fixture("scat_weighted_reml")
    c = fx["cases"][case]
    x = np.asarray(c["x"], float)[:, None]
    fitted = gamrs.Gam(family="scat", terms=[gamrs.CrTerm(0, k=9)], method="REML").fit(
        x, np.asarray(c["y"], float), sample_weight=np.asarray(fx["weights"], float)
    )
    mu = np.asarray(c["fitted"])
    gap = np.max(np.abs(fitted.predict(x) - mu)) / np.std(mu)
    assert gap < 1e-5
    assert abs(fitted.reml_value_ - c["reml"]) < 1e-5
