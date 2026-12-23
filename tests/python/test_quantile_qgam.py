"""Parity tier — `fit_quantile(sigma="qgam")` reproduces qgam 2.0.0 and 1.3.4.

Fixtures from `scripts/r/gen_qgam_calibration_fixtures.R`: `qgam()` on
synthetic data with its default GCV.Cp pilot and with a REML one, recording
the chosen `err`, `log σ` and fitted curve.
"""

from __future__ import annotations

import numpy as np
import pytest

import gamrs

from conftest import load_fixture

pytestmark = pytest.mark.parity


CASES = ["1d_t3_n400_q0.9", "2d_skew_n500_q0.2"]
NAMES = [f"{v}_{c}{p}" for v in ("qgam", "qgam134") for c in CASES for p in ("", "_gcv")]


@pytest.mark.parametrize("units", ["standardized", "raw"])
@pytest.mark.parametrize("name", NAMES)
def test_qgam_calibration_matches_qgam(name, units):
    fx = load_fixture(name)
    x = np.asarray(fx["x"], dtype=np.float64)
    y = np.asarray(fx["y"], dtype=np.float64)
    g = gamrs.fit_quantile(
        x, y, fx["tau"], k=fx["k"], sigma="qgam",
        qgam_version=fx["qgam_version"], qgam_pilot=fx["pilot"], qgam_units=units,
    )
    cal = g.qgam_calibration_
    assert cal["err"] == pytest.approx(fx["err"], rel=1e-4)
    assert cal["log_sigma"] == pytest.approx(fx["log_sigma"], abs=1e-3)
    assert g.sigma_ == pytest.approx(np.exp(cal["log_sigma"]))
    curve = np.asarray(g.predict(x)).ravel()
    np.testing.assert_allclose(curve, fx["fitted"], atol=1e-5 * np.abs(y).max())


def test_qgam_sigma_rejects_unknown_string():
    with pytest.raises(ValueError, match="'qgam'"):
        gamrs.fit_quantile(np.arange(50.0), np.arange(50.0), 0.5, sigma="cv")


@pytest.mark.parametrize(
    "arg", [{"qgam_version": "1.3.4"}, {"qgam_pilot": "REML"}, {"qgam_units": "raw"}]
)
def test_qgam_options_need_qgam_sigma(arg):
    with pytest.raises(ValueError, match="only with sigma='qgam'"):
        gamrs.fit_quantile(np.arange(50.0), np.arange(50.0), 0.5, sigma=1.0, **arg)


def test_qgam_rejects_unknown_pilot():
    x = np.linspace(0, 1, 100)
    with pytest.raises(ValueError, match="GCV.Cp"):
        gamrs.fit_quantile(x, np.sin(6 * x), 0.5, sigma="qgam", qgam_pilot="ML")


def test_qgam_rejects_unknown_units():
    x = np.linspace(0, 1, 100)
    with pytest.raises(ValueError, match="standardized"):
        gamrs.fit_quantile(x, np.sin(6 * x), 0.5, sigma="qgam", qgam_units="natural")


def test_qgam_with_one_extreme_covariate_value():
    """From ``scripts/r/gen_qgam_extreme_covariate_fixture.R``: the inner solve
    used to stop far from the minimum and report convergence."""
    fx = load_fixture("qgam_extreme_covariate")
    x = np.column_stack([fx["x1"], fx["x2"]]).astype(float)
    y = np.asarray(fx["y"], dtype=float)
    terms = [gamrs.CrTerm(i, k=fx["k"]) for i in range(2)]
    for case in fx["cases"]:
        g = gamrs.fit_quantile(x, y, case["tau"], terms=terms, sigma="qgam", qgam_units="raw")
        assert g.qgam_calibration_["log_sigma"] == pytest.approx(case["log_sigma"], abs=1e-4)
        curve = np.asarray(g.predict(x)).ravel()
        np.testing.assert_allclose(curve, case["fitted"], atol=1e-4 * y.std())
