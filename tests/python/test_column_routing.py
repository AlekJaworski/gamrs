"""Smoke tier — every fit reads the columns its terms name.

The native single-smooth designs read column 0 of x. Three doors used to hand
them a multi-column x and silently fit the wrong predictor; a fourth ignored
shape constraints.
"""

from __future__ import annotations

import numpy as np
import pytest

import gamrs
from gamrs import CrTerm, ScTerm

pytestmark = pytest.mark.smoke


def _two_columns(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 2))
    y = np.sin(2 * np.pi * x[:, 1]) + 0.1 * rng.standard_normal(n)
    return x, y


def test_single_term_on_a_later_column_fits_that_column():
    x, y = _two_columns()
    g = gamrs.Gam(family="gaussian", terms=[CrTerm(1, k=10)]).fit(x, y)
    ref = gamrs.Gam(family="gaussian", terms=[CrTerm(0, k=10)]).fit(x[:, [1]], y)
    np.testing.assert_allclose(
        np.asarray(g.predict(x)).ravel(), np.asarray(ref.predict(x[:, [1]])).ravel(), atol=1e-8
    )


def test_cv_sigma_search_uses_every_column():
    x, y = _two_columns(n=200)
    terms = [CrTerm(0, k=8), CrTerm(1, k=8)]
    s_cols, _ = gamrs.tune_quantile_sigma(x, y, 0.5, k=8, K_folds=3)
    s_terms, _ = gamrs.tune_quantile_sigma(x, y, 0.5, K_folds=3, terms=terms)
    assert s_cols == pytest.approx(s_terms, rel=1e-10)


def test_qgam_sigma_rejects_shape_constrained_terms():
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(200, 1))
    y = x[:, 0] + 0.1 * rng.standard_normal(200)
    with pytest.raises(ValueError, match="shape-constrained"):
        gamrs.fit_quantile(x, y, 0.5, sigma="qgam", terms=[ScTerm(0, shape="increasing")])


def test_low_level_gam_refuses_several_columns():
    x, y = _two_columns(n=50)
    with pytest.raises(ValueError, match="2 columns"):
        gamrs.GAM("gaussian").fit(x, y)
