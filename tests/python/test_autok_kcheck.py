"""Parity tier — auto_k's statistic against mgcv's k.check.

Fixtures from ``scripts/r/gen_autok_kcheck_fixtures.R``: 2-D cr k=10 bam fits
with the deviance residuals k.check reads and its k', edf and k-index columns.
"""

from __future__ import annotations

import numpy as np
import pytest

import gamrs
from gamrs import _gamrs_native

from conftest import load_fixture, x_train_2d, y_train

pytestmark = pytest.mark.parity

STEMS = [
    "2d_autok_poisson_n600",
    "2d_autok_poisson_weighted_n600",
    "2d_autok_gamma_log_n600",
    "2d_autok_binomial_n600",
    "2d_autok_nb_n600",
    "2d_autok_tw_n600",
    "2d_autok_scat_n600",
]


def fixture_parts(stem):
    fx = load_fixture(stem)
    w = fx["inputs"].get("weights")
    return fx, x_train_2d(fx), y_train(fx), None if w is None else np.asarray(w, dtype=float)


def gam(family, **kw):
    link = {"link": "log"} if family == "gamma" else {}
    return gamrs.Gam(method="fREML", family=family, **link, **kw)


@pytest.mark.parametrize("stem", STEMS)
def test_deviance_residuals_at_mgcv_fit_match_residuals_gam(stem):
    fx, _, y, w = fixture_parts(stem)
    m, family = fx["mgcv"], fx["inputs"]["family"]
    theta = m.get("theta", [])
    kw = {
        "nb": lambda: {"theta": theta[0]},
        "tw": lambda: {"tweedie_p": theta[0]},
        "scat": lambda: {"shape_params": [2 * np.log(theta[1]), np.log(theta[0] - 3.0)]},
    }.get(family, dict)()
    r = _gamrs_native.deviance_residuals(
        family, y, np.asarray(m["mu"]), weights=w, **kw
    )
    np.testing.assert_allclose(r, m["deviance_residuals"], rtol=0, atol=1e-9)


@pytest.mark.parametrize("stem", STEMS)
def test_k_check_residuals_of_fit_match_mgcv(stem):
    fx, X, y, w = fixture_parts(stem)
    g = gam(fx["inputs"]["family"]).fit(X, y, sample_weight=w)
    r = g.k_check_residuals(X, y)
    np.testing.assert_allclose(r, fx["mgcv"]["deviance_residuals"], rtol=0, atol=1e-5)


@pytest.mark.parametrize("stem", STEMS)
def test_k_index_at_mgcv_fit_matches_k_check(stem):
    fx, X, _, _ = fixture_parts(stem)
    m = fx["mgcv"]
    r = np.asarray(m["deviance_residuals"])
    k_index = [gamrs.Gam._k_index(X[:, j], r) for j in range(X.shape[1])]
    np.testing.assert_allclose(k_index, m["k_index"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("stem", STEMS)
def test_auto_k_trace_reports_k_check_at_gamrs_fit(stem):
    fx, X, y, w = fixture_parts(stem)
    m = fx["mgcv"]
    g = gam(fx["inputs"]["family"], auto_k=True, auto_k_max_iter=1).fit(X, y, sample_weight=w)
    tr = g.auto_k_trace_
    assert list(tr["k_prime"]) == m["k_prime"]
    np.testing.assert_allclose(tr["edf"], m["edf"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(tr["k_index"], m["k_index"], rtol=0, atol=1e-6)


@pytest.mark.smoke
def test_auto_k_leaves_a_low_index_with_low_edf_alone():
    # Poisson deviance residuals hold k.check's index under 0.95 at any k;
    # with edf well under k' mgcv reads that as no sign of a small basis.
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (3000, 2))
    mu = np.exp(0.3 + 0.5 * (np.sin(2 * np.pi * x[:, 0]) + 0.5 * np.cos(3 * x[:, 1])))
    y = rng.poisson(mu).astype(float)
    g = gamrs.Gam(
        family="poisson", terms=[gamrs.CrTerm(0, k=10), gamrs.CrTerm(1, k=10)], auto_k=True
    ).fit(x, y)
    tr = g.auto_k_trace_
    assert (tr["k_index"] < 0.95).all() and (tr["edf"] < 0.8 * tr["k_prime"]).all()
    assert list(g.k_) == [10, 10]
    assert g._auto_k_iterations == 1


@pytest.mark.smoke
def test_auto_k_grows_a_wiggly_smooth_with_edf_near_k_prime():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, 500)
    y = np.sin(6 * np.pi * x) + 0.5 * np.cos(10 * np.pi * x) + rng.normal(0, 0.5, 500)
    g = gamrs.Gam(terms=[gamrs.CrTerm(0, k=10)], auto_k=True).fit(x[:, None], y)
    first = g.auto_k_trace_.iloc[0]
    assert first["k_index"] < 0.95 and first["edf"] > 0.8 * first["k_prime"]
    assert g.k_[0] > 10
