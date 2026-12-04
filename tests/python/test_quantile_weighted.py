"""Prior-weighted quantile (ELF) fits.

Parity: the ELF fit at a fixed (σ, co) against mgcv's
``gam(..., family = elf(qu, co, theta), weights = w)``, and
``fit_quantile(sigma="qgam", weights=w)`` against ``qgam(..., argGam =
list(weights = w))`` 2.0.0 and 1.3.4, on fixtures from
``scripts/r/gen_qgam_weighted_fixtures.R``. Smoke: weights reach every
quantile entry point and the CV σ search, all-one weights are the unweighted
fit, and the combinations that would drop them raise.
"""

from __future__ import annotations

import numpy as np
import pytest

import gamrs
from gamrs import CrTerm

from conftest import load_fixture


def arrays(fx):
    x = np.ascontiguousarray(np.asarray(fx["x"], dtype=np.float64))
    return x, np.asarray(fx["y"], dtype=np.float64), np.asarray(fx["weights"], dtype=np.float64)


def terms_for(x, k):
    return [CrTerm(j, k=k) for j in range(x.shape[1])]


# ------------------------------------------------------------- parity -- #


@pytest.mark.parity
@pytest.mark.parametrize("case", ["1d_hetero_n400_q0.8", "2d_skew_n500_q0.2"])
def test_weighted_elf_fit_matches_mgcv(case):
    fx = load_fixture(f"elf_w_{case}")
    x, y, w = arrays(fx)
    f = gamrs.fit_additive(
        "elf", x, y, terms_for(x, fx["k"]), weights=w,
        tau=fx["tau"], elf_sigma=fx["sigma"], elf_lambda=fx["co"],
    )
    curve = np.asarray(f.predict(x)).ravel()
    np.testing.assert_allclose(curve, fx["fitted"], rtol=0, atol=1e-6 * np.abs(fx["fitted"]).max())


@pytest.mark.parity
def test_fit_quantile_fixed_sigma_weighted_matches_mgcv():
    # This fixture's co equals σ, as fit_quantile(sigma=σ) fits.
    fx = load_fixture("elf_w_2d_skew_n500_q0.2")
    x, y, w = arrays(fx)
    assert fx["co"] == fx["sigma"]
    g = gamrs.fit_quantile(x, y, fx["tau"], terms=terms_for(x, fx["k"]), sigma=fx["sigma"], weights=w)
    np.testing.assert_allclose(
        np.asarray(g.predict(x)).ravel(), fx["fitted"], rtol=0, atol=1e-6 * np.abs(fx["fitted"]).max()
    )


WEIGHTED_QGAM = [
    f"{v}_w_{c}{p}"
    for v in ("qgam", "qgam134")
    for c in ("1d_hetero_n400_q0.8", "2d_skew_n500_q0.2")
    for p in ("", "_gcv")
]


@pytest.mark.parity
@pytest.mark.parametrize("name", WEIGHTED_QGAM)
def test_weighted_qgam_calibration_matches_qgam(name):
    fx = load_fixture(name)
    x, y, w = arrays(fx)
    g = gamrs.fit_quantile(
        x, y, fx["tau"], k=fx["k"], sigma="qgam", weights=w,
        qgam_version=fx["qgam_version"], qgam_pilot=fx["pilot"], qgam_units="raw",
    )
    cal = g.qgam_calibration_
    # qgam stops its SHASH fit (BFGS) early where the likelihood is flat;
    # err matches qgam's own with that fit converged, and qgam's to 1e-3.
    assert cal["err"] == pytest.approx(fx["err_converged"], rel=1e-5)
    assert cal["err"] == pytest.approx(fx["err"], rel=1e-3)
    assert cal["log_sigma"] == pytest.approx(fx["log_sigma"], abs=1e-3)
    curve = np.asarray(g.predict(x)).ravel()
    np.testing.assert_allclose(curve, fx["fitted"], atol=1e-5 * np.abs(y).max())


# -------------------------------------------------------------- smoke -- #


def data(n=300, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 1))
    y = np.sin(2 * np.pi * x[:, 0]) + (0.2 + 0.5 * x[:, 0]) * rng.standard_normal(n)
    w = rng.uniform(0.3, 2.5, n)
    w[:4] = 0.0
    return x, y, w


@pytest.mark.smoke
def test_all_one_weights_reproduce_unweighted_quantile_fits():
    x, y, _ = data()
    ones = np.ones(y.size)
    pred = lambda g: np.asarray(g.predict(x)).ravel()  # noqa: E731
    a = gamrs.Gam(family="quantile", tau=0.8).fit(x, y)
    b = gamrs.Gam(family="quantile", tau=0.8).fit(x, y, sample_weight=ones)
    np.testing.assert_array_equal(pred(a), pred(b))
    a = gamrs.fit_quantile(x, y, 0.8, k=8, sigma="qgam")
    b = gamrs.fit_quantile(x, y, 0.8, k=8, sigma="qgam", weights=ones)
    np.testing.assert_allclose(pred(b), pred(a), rtol=0, atol=1e-12 * np.abs(pred(a)).max())
    assert b.qgam_calibration_["log_sigma"] == pytest.approx(a.qgam_calibration_["log_sigma"], abs=1e-12)
    sa, ia = gamrs.tune_quantile_sigma(x, y, 0.8, k=8)
    sb, ib = gamrs.tune_quantile_sigma(x, y, 0.8, k=8, weights=ones)
    assert sa == sb and ia["cv_loss"] == ib["cv_loss"]


@pytest.mark.smoke
def test_weights_reach_every_quantile_entry_point():
    x, y, w = data()
    unweighted = np.asarray(gamrs.Gam(family="quantile").fit(x, y).predict(x)).ravel()
    fits = [
        gamrs.Gam(family="quantile").fit(x, y, sample_weight=w),
        gamrs.Gam(family="elf", terms=[CrTerm(0, k=8)], select=True).fit(x, y, sample_weight=w),
        gamrs.GAM("elf").fit(x, y, weights=w),
        gamrs.fit_additive("quantile", x, y, [CrTerm(0, k=8)], weights=w),
    ]
    for f in fits:
        curve = np.asarray(f.predict(x)).ravel()
        assert np.all(np.isfinite(curve))
        assert np.abs(curve - unweighted).max() > 1e-6


@pytest.mark.smoke
def test_cv_sigma_search_sees_the_weights():
    x, y, w = data()
    s_w, info = gamrs.tune_quantile_sigma(x, y, 0.8, k=8, weights=w)
    s_u, _ = gamrs.tune_quantile_sigma(x, y, 0.8, k=8)
    assert np.isfinite(info["cv_loss"]) and s_w != s_u
    g = gamrs.fit_quantile(x, y, 0.8, k=8, weights=w)
    assert g.sigma_ == s_w
    ref = gamrs.fit_quantile(x, y, 0.8, k=8, sigma=s_w, weights=w)
    np.testing.assert_array_equal(np.asarray(g.predict(x)), np.asarray(ref.predict(x)))


@pytest.mark.smoke
@pytest.mark.parametrize("kw", [{"coverage_calibrate": True}, {"preset": "fast_oos"}, {"preset": "quality_oos"}])
def test_weights_with_unweighted_post_steps_raise(kw):
    x, y, w = data()
    with pytest.raises(ValueError, match="weights cannot be combined"):
        gamrs.fit_quantile(x, y, 0.8, k=8, sigma=0.1, weights=w, **kw)


@pytest.mark.smoke
@pytest.mark.parametrize("bad", [-1.0, np.nan])
def test_invalid_quantile_weights_raise(bad):
    x, y, w = data()
    w = w.copy()
    w[10] = bad
    with pytest.raises(ValueError, match="finite and >= 0"):
        gamrs.fit_quantile(x, y, 0.8, k=8, sigma=0.1, weights=w)
    with pytest.raises(ValueError, match="finite and >= 0"):
        gamrs.Gam(family="quantile").fit(x, y, sample_weight=w)
