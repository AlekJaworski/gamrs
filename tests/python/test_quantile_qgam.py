"""Parity tier — `fit_quantile(sigma="qgam")` reproduces qgam 2.0.0.

Fixtures from `scripts/r/gen_qgam_calibration_fixtures.R`: `qgam()` with its
defaults and a REML pilot on synthetic data, recording the chosen `err`,
`log σ` and fitted curve.
"""

from __future__ import annotations

import numpy as np
import pytest

import gamrs

from conftest import load_fixture

pytestmark = pytest.mark.parity


@pytest.mark.parametrize("name", ["qgam_1d_t3_n400_q0.9", "qgam_2d_skew_n500_q0.2"])
def test_qgam_calibration_matches_qgam(name):
    fx = load_fixture(name)
    x = np.asarray(fx["x"], dtype=np.float64)
    y = np.asarray(fx["y"], dtype=np.float64)
    g = gamrs.fit_quantile(x, y, fx["tau"], k=fx["k"], sigma="qgam")
    cal = g.qgam_calibration_
    assert cal["err"] == pytest.approx(fx["err"], rel=1e-4)
    assert cal["log_sigma"] == pytest.approx(fx["log_sigma"], abs=1e-3)
    assert g.sigma_ == pytest.approx(np.exp(cal["log_sigma"]))
    curve = np.asarray(g.predict(x)).ravel()
    np.testing.assert_allclose(curve, fx["fitted"], atol=1e-5 * np.abs(y).max())


def test_qgam_sigma_rejects_unknown_string():
    with pytest.raises(ValueError, match="'qgam'"):
        gamrs.fit_quantile(np.arange(50.0), np.arange(50.0), 0.5, sigma="cv")
