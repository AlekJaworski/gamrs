"""``fit_quantile(preset="fast_oos")``: σ calibrated as qgam does, then the
coverage shift. σ = co, which it used before, is several times too small and lets
the curve follow the noise."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import gamrs

pytestmark = pytest.mark.smoke


def noise_around_a_flat_level(seed, n=400):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1800.0, (n, 1)), 40_000.0 * rng.standard_t(4, n)


@pytest.mark.parametrize("tau", [0.25, 0.75])
def test_fast_oos_is_the_qgam_calibration_with_the_coverage_shift(tau):
    x, y = noise_around_a_flat_level(0)
    fast = gamrs.fit_quantile(x, y, tau, preset="fast_oos")
    same = gamrs.fit_quantile(x, y, tau, sigma="qgam", coverage_calibrate=True)
    np.testing.assert_array_equal(fast.predict(x), same.predict(x))
    assert (fast.sigma_, fast.co_, fast.coverage_shift_) == (same.sigma_, same.co_, same.coverage_shift_)
    assert fast.sigma_ == pytest.approx(np.exp(fast.qgam_calibration_["log_sigma"]))
    assert fast.tune_info_ is None
    assert np.mean(y <= fast.predict(x)) == pytest.approx(tau, abs=0.01)


def test_noise_is_not_fitted():
    edf = [
        gamrs.fit_quantile(*noise_around_a_flat_level(seed), tau, preset="fast_oos").edf_total_
        for seed in range(8)
        for tau in (0.25, 0.75)
    ]
    # The intercept, a slope and little else; σ = co gives a median above 5.
    assert np.median(edf) < 2.5


def test_fast_oos_is_the_same_without_scipy():
    x, y = noise_around_a_flat_level(1, n=200)
    code = (
        "import sys; sys.modules['scipy'] = None\n"
        "import numpy as np, gamrs\n"
        "rng = np.random.default_rng(1)\n"
        "x = rng.uniform(0.0, 1800.0, (200, 1)); y = 40_000.0 * rng.standard_t(4, 200)\n"
        "print(repr(gamrs.fit_quantile(x, y, 0.25, preset='fast_oos').sigma_))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert float(out.stdout) == gamrs.fit_quantile(x, y, 0.25, preset="fast_oos").sigma_


def test_columns_are_handled_as_in_gam():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(
        {
            "constant": 1.0,
            "days": rng.uniform(0, 1, 300),
            "pool": rng.integers(0, 2, 300).astype(float),
        }
    )
    y = np.sin(6 * X["days"]) + X["pool"] + 0.2 * rng.normal(size=300)
    with pytest.warns(UserWarning):
        g = gamrs.fit_quantile(X, y, 0.5, preset="fast_oos")
    assert list(g.dropped_predictors_) == ["constant"]
    fitted = g.predict(X)
    assert np.mean(y <= fitted) == pytest.approx(0.5, abs=0.01)
    np.testing.assert_array_equal(g.predict(X[["pool", "constant", "days"]]), fitted)


def test_two_valued_x_has_nothing_to_smooth():
    # The column is demoted to a linear term, so the fit has no smoothing parameters.
    rng = np.random.default_rng(3)
    x = (rng.uniform(size=300) > 0.5).astype(float)
    y = 2.0 * x + rng.standard_t(5, 300)
    with pytest.warns(UserWarning, match="auto-promoted"):
        g = gamrs.fit_quantile(x[:, None], y, 0.25, preset="fast_oos")
    low, high = g.predict(np.array([[0.0], [1.0]]))
    assert low == pytest.approx(np.quantile(y[x == 0], 0.25), abs=0.15)
    assert high == pytest.approx(np.quantile(y[x == 1], 0.25), abs=0.15)


@pytest.mark.parametrize("tau", [0.01, 0.5, 0.99])
@pytest.mark.parametrize("y_of", [lambda x: 0 * x + 3.0, lambda x: 1e6 * (2 * x + 1)])
def test_exactly_fitted_y_returns_the_curve(tau, y_of):
    x = np.random.default_rng(4).uniform(size=200)
    y = y_of(x)
    g = gamrs.fit_quantile(x[:, None], y, tau, preset="fast_oos")
    np.testing.assert_allclose(g.predict(x[:, None]), y, rtol=1e-8)
