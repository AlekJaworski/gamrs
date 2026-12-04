"""Smoke tier — options that would have no effect in a call are refused.

Each one raises ValueError; a default never does, and neither do the R
GamFitter-style compatibility options. Weighted quantile fits are refused, and
``Gam(family="quantile", tau=)`` fits that τ.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import gamrs
from gamrs import CrTerm, GamPredictor, ReTerm
from gamrs import _gamrs_native as native

pytestmark = pytest.mark.smoke


def data(n=200, d=1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, d))
    y = np.sin(2 * np.pi * x[:, 0]) + 0.3 * rng.standard_normal(n)
    return x, y


def raises_about(*names):
    """A ValueError naming each option."""
    pattern = ".*".join(re.escape(f"{n}=" if n.isidentifier() else n) for n in sorted(names))
    return pytest.raises(ValueError, match=pattern + ".*no effect in this call")


# ------------------------------------------------- group A: contradictory -- #


@pytest.mark.parametrize(
    "kw", [{"tweedie_p": 1.5}, {"sigma2": 2.0}, {"negbin_theta": 3.0}, {"tau": 0.9}]
)
def test_gam_family_knob_for_another_family_raise(kw):
    with raises_about(*kw):
        gamrs.Gam(family="gaussian", **kw)


def test_native_fit_family_kwargs_for_another_family_raise():
    x, y = data()
    with raises_about("theta", "tau"):
        native.fit("gaussian", x, y, theta=2.0, tau=0.5)
    with raises_about("nu"):
        gamrs.GAM("poisson").fit(x, np.round(np.exp(y)), nu=5.0)
    with raises_about("elf_sigma"):
        gamrs.fit_additive("gaussian", x, y, [CrTerm(0, k=8)], elf_sigma=0.1)


def test_k_with_random_effect_design_raise():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 6, 200).astype(float)[:, None]
    y = g[:, 0] + rng.standard_normal(200)
    with raises_about("k"):
        native.fit("gaussian", g, y, k=3, design="re")
    with raises_about("k"):
        gamrs.GAM(k=5, design="re").fit(g, y)
    gamrs.GAM(design="re").fit(g, y)
    gamrs.Gam(terms=[ReTerm(0)]).fit(g, y)


def test_native_fit_refuses_several_columns():
    x, y = data(d=2)
    with pytest.raises(ValueError, match="one predictor column"):
        native.fit("gaussian", x, y)


@pytest.mark.parametrize(
    "kw",
    [
        {"sigma": 0.2, "K_folds": 3, "xatol": 0.1},
        {"sigma": "qgam", "seed": 3},
        {"preset": "fast_oos", "brent_bracket": (-3.0, 1.0)},
    ],
)
def test_fit_quantile_cv_knobs_without_cv_raise(kw):
    x, y = data()
    knobs = [k for k in kw if k not in ("sigma", "preset")]
    with raises_about(*knobs):
        gamrs.fit_quantile(x, y, 0.5, k=8, **kw)


def test_coverage_calibrate_false_overwritten_by_preset_raise():
    x, y = data()
    with raises_about("coverage_calibrate"):
        gamrs.fit_quantile(x, y, 0.5, k=8, sigma=0.2, preset="fast_oos", coverage_calibrate=False)


def test_fit_quantile_k_and_design_with_terms_raise():
    x, y = data()
    with raises_about("k", "design"):
        gamrs.fit_quantile(x, y, 0.5, k=8, design="cr", sigma=0.2, terms=[CrTerm(0, k=8)])
    with raises_about("k"):
        gamrs.tune_quantile_sigma(x, y, 0.5, k=8, K_folds=2, xatol=0.5, terms=[CrTerm(0, k=8)])
    _, info = gamrs.tune_quantile_sigma(x, y, 0.5, K_folds=2, xatol=0.5, terms=[CrTerm(0, k=8)])
    assert info["k"] is None


def test_lss_and_gaulss_k_overridden_by_terms_raise():
    x, y = data()
    with raises_about("k", "design", "k_scale"):
        gamrs.fit_quantile_lss(x, y, terms=[CrTerm(0, k=8)], k=12, design="cr", k_scale=4)
    with raises_about("k_scale"):
        gamrs.fit_quantile_lss(x, y, scale_terms=[CrTerm(0, k=4)], k_scale=4)
    with raises_about("k", "k_scale"):
        gamrs.fit_gaulss(x, y, mu_terms=[CrTerm(0, k=8)], k=12, k_scale=4)
    with raises_about("k_scale"):
        gamrs.fit_gaulss(x, y, sigma_terms=[CrTerm(0, k=4)], k_scale=4)


def test_predict_options_without_effect_raise():
    x, y = data()
    g = gamrs.Gam(k_default=8).fit(x, y)
    with raises_about("scale"):
        g.predict(x, type="terms", scale="response")
    with raises_about("predictor"):
        g.predict_ci(x, predictor="x0")
    with raises_about("n_samples", "seed"):
        g.predict_ci(x, n_samples=10, seed=1)
    with raises_about("seed"):
        g.predict_diff(x[:5], x[5:10], level=0.9, seed=0)
    with raises_about("n_samples"):
        GamPredictor(g).predict_diff(x[:5], x[5:10], n_samples=5)
    g.predict(x, type="terms")
    g.predict(x, type="terms", scale="link")
    g.predict_ci(x)
    g.predict_diff(x[:5], x[5:10], level=0.9)
    p = GamPredictor(g)
    p.predict(x)
    p.predict_ci(x)
    p.predict_diff(x[:5], x[5:10])


def test_subset_view_response_scale_inverts_the_inverse_link():
    rng = np.random.default_rng(2)
    x = rng.uniform(size=(300, 2))
    y = rng.gamma(5.0, 1.0 / (5.0 * (1.0 + x[:, 0] + x[:, 1])))
    g = gamrs.Gam(family="Gamma", k_default=6).fit(x, y)
    view = g[["x0"]]
    eta = view.predict(x, scale="link")
    np.testing.assert_allclose(view.predict(x), 1.0 / eta)


def test_compatibility_keywords_that_do_nothing_raise():
    x, y = data()
    with raises_about("link"):
        gamrs.Gam(family="poisson", link="identity")
    with raises_about("discrete"):
        gamrs.Gam(discrete=True)
    with raises_about("nthreads"):
        gamrs.Gam(nthreads=4)
    with pytest.raises(TypeError, match="unexpected keyword"):
        gamrs.Gam(nu=5.0)
    gamrs.Gam(family="poisson", link="log", discrete=False).fit(x, np.round(np.exp(y)))


# ----------------------------------------------- group B: path-dependent -- #


@pytest.mark.parametrize(
    "kw",
    [
        {"design": "cr"},
        {"k_default": 12},
        {"predictor_basis_map": {"x0": "cr"}},
        {"min_k": 4},
        {"k_cap_offset": 1},
        {"term_k_mapping": {"x0": 5}},
        {"term_pc_mapping": {"x0": 0.5}},
    ],
)
def test_predictors_path_options_with_terms_raise(kw):
    x, y = data()
    with raises_about(*kw):
        gamrs.Gam(terms=[CrTerm(0, k=8)], **kw).fit(x, y)


def test_auto_k_knobs_raise_only_when_auto_k_does_not_run():
    x, y = data()
    with raises_about("max_k_auto", "knots_increase_ratio"):
        gamrs.Gam(max_k_auto=20, knots_increase_ratio=2.0).fit(x, y)
    rng = np.random.default_rng(3)
    g = rng.integers(0, 6, 200).astype(float)[:, None]
    with raises_about("k_index_margin"):
        gamrs.Gam(terms=[ReTerm(0)], auto_k=True, k_index_margin=0.1).fit(g, y)
    gamrs.Gam(auto_k=True, max_k_auto=20, auto_k_max_iter=2, k_index_margin=0.1).fit(x, y)
    gamrs.Gam(terms=[CrTerm(0, k=5)], auto_k=True, min_k=4, auto_k_max_iter=2).fit(x, y)


def test_mapping_keys_that_reach_no_smooth_raise():
    x, y = data(d=2)
    with raises_about("term_k_mapping['typo']"):
        gamrs.Gam(term_k_mapping={"typo": 5, "x0": 6}).fit(x, y)
    with raises_about("predictor_basis_map['nope']"):
        gamrs.Gam(predictor_basis_map={"nope": "cr"}).fit(x, y)
    with raises_about("term_k_mapping['x1']"):
        gamrs.Gam(predictor_basis_map={"x1": "parametric"}, term_k_mapping={"x1": 5}).fit(x, y)
    with raises_about("term_pc_mapping['typo']"):
        gamrs.Gam(term_pc_mapping={"typo": 0.5}).fit(x, y)
    with raises_about("term_pc_mapping['x1']"):
        gamrs.Gam(predictor_basis_map={"x1": "re"}, term_pc_mapping={"x1": 0.5}).fit(x, y)


# --------------------------------------------- defaults and compatibility -- #


def test_defaults_do_not_raise():
    x, y = data()
    x2, y2 = data(d=2)
    gamrs.Gam().fit(x2, y2)
    gamrs.Gam(terms=[CrTerm(0, k=8)]).fit(x, y)
    gamrs.Gam(family="quantile").fit(x, y)
    gamrs.GAM().fit(x, y)
    native.fit("gaussian", x, y)
    native.fit("elf", x, y, tau=0.3, elf_sigma=0.1)
    gamrs.fit_quantile(x, y, 0.5, k=8, K_folds=3, xatol=0.2)
    gamrs.fit_quantile(x, y, 0.5, k=8, sigma=0.2, preset="quality_oos")
    gamrs.fit_quantile_lss(x, y, k=8, k_scale=4)
    gamrs.fit_gaulss(x, y, k=8, k_scale=4)


def test_gamfitter_compatibility_options_do_not_raise():
    x, y = data()
    gamrs.Gam(
        target="price",
        min_points_to_save=50,
        max_points_to_save=500,
        consider_categorical=True,
    ).fit(x, y)


# ------------------------------------------------------ quantile fits -- #


def test_weighted_quantile_fits_are_refused():
    x, y = data()
    w = np.linspace(0.5, 2.0, y.size)
    msg = "weighted quantile .* not supported yet"
    with pytest.raises(ValueError, match=msg):
        gamrs.Gam(family="quantile").fit(x, y, sample_weight=w)
    with pytest.raises(ValueError, match=msg):
        gamrs.Gam(family="elf", terms=[CrTerm(0, k=8)], select=True).fit(x, y, sample_weight=w)
    with pytest.raises(ValueError, match=msg):
        gamrs.GAM("elf").fit(x, y, weights=w)
    with pytest.raises(ValueError, match=msg):
        gamrs.fit_additive("quantile", x, y, [CrTerm(0, k=8)], weights=w)


@pytest.mark.parametrize("tau", [0.1, 0.9])
def test_gam_quantile_fits_the_requested_tau(tau):
    rng = np.random.default_rng(4)
    x = rng.uniform(size=(1000, 1))
    y = np.sin(2 * np.pi * x[:, 0]) + rng.standard_normal(1000)
    g = gamrs.Gam(family="quantile", tau=tau).fit(x, y)
    below = float(np.mean(y < g.predict(x)))
    assert abs(below - tau) < 0.04, below


def test_gam_quantile_tau_out_of_range_raises():
    with pytest.raises(ValueError, match="tau"):
        gamrs.Gam(family="quantile", tau=1.0)


def test_negative_sigma_raises():
    x, y = data()
    with pytest.raises(ValueError, match="sigma must be > 0"):
        gamrs.fit_quantile(x, y, 0.5, k=8, sigma=-0.1)


def test_cv_sigma_search_surfaces_a_bad_design():
    x, y = data()
    with pytest.raises(ValueError, match="design"):
        gamrs.tune_quantile_sigma(x, y, 0.5, design="parametric", K_folds=2)


def test_gamma_log_link_is_honoured(tmp_path):
    # mgcv's Gamma(link="log") is gamrs's log-link Gamma: same fit as family="gamma",
    # not the inverse-link one, and it survives save/load.
    x, y = data()
    yp = np.exp(0.3 + y)
    log_g = gamrs.Gam(family="Gamma", link="log").fit(x, yp)
    alias = gamrs.Gam(family="gamma").fit(x, yp)
    inv = gamrs.Gam(family="Gamma").fit(x, yp)
    np.testing.assert_allclose(log_g.predict(x), alias.predict(x), rtol=1e-12)
    assert np.max(np.abs(log_g.predict(x) - inv.predict(x))) > 1e-6
    path = tmp_path / "g.gam"
    log_g.save(path)
    np.testing.assert_allclose(gamrs.Gam.load(path).predict(x), log_g.predict(x), rtol=1e-12)
    with raises_about("link"):
        gamrs.Gam(family="Gamma", link="identity")
