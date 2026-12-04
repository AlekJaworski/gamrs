"""Parity tier — auto_k's residuals and k choices against mgcv's k.check.

Fixtures from ``scripts/r/gen_autok_kcheck_fixtures.R``: 2-D cr k=10 bam fits
with the deviance residuals k.check reads and the k an R GamFitter-style loop
ends on.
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


@pytest.mark.parametrize(
    "stem",
    [
        pytest.param(
            s,
            marks=pytest.mark.xfail(
                strict=True,
                reason="nb deviance residuals hold the k-index near 0.93 at any k; "
                "auto_k's 0.95 threshold has no k.check p-value to discount that",
            ),
        )
        if "nb" in s
        else s
        for s in STEMS
    ],
)
def test_auto_k_ends_on_the_r_loop_k(stem):
    fx, X, y, w = fixture_parts(stem)
    g = gam(fx["inputs"]["family"], auto_k=True).fit(X, y, sample_weight=w)
    assert list(g.k_) == fx["mgcv"]["r_loop_k"]
