"""``TpsTerm``, mgcv's ``s(..., bs="tp")``. Parity with mgcv is checked on the
Rust side (``tests/parity_tps.rs``); these cover the Python surface."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

import gamrs
from gamrs import CrTerm, Gam, TpsTerm
from gamrs._gamrs_native import FittedGam

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture
def surface(rng):
    x = rng.uniform(0, 1, size=(250, 3))
    y = np.sin(5 * x[:, 0]) + np.cos(4 * x[:, 1]) + rng.normal(0, 0.2, 250)
    return x, y


@pytest.mark.parametrize("cols, k", [((0,), 10), ((0, 1), 30), ((0, 1, 2), 110)])
def test_default_k_is_mgcvs(surface, cols, k):
    x, y = surface
    default, explicit = (Gam(terms=[TpsTerm(cols, k=value)]).fit(x, y) for value in (None, k))
    assert default.k_.tolist() == [k]
    np.testing.assert_array_equal(default.coef_, explicit.coef_)


def test_one_column_needs_no_tuple(surface):
    x, y = surface
    assert TpsTerm("lat") == TpsTerm(("lat",))
    bare = Gam(terms=[TpsTerm(0)]).fit(x, y)
    np.testing.assert_array_equal(bare.coef_, Gam(terms=[TpsTerm((0,))]).fit(x, y).coef_)
    assert bare.bs_.tolist() == ["tp"]


def test_native_and_wrapper_entry_points_agree(surface):
    x, y = surface
    terms = [TpsTerm((0, 1), k=20), CrTerm(2, k=6)]
    native = gamrs.fit_additive("gaussian", x, y, terms)
    np.testing.assert_array_equal(native.predict(x), Gam(terms=terms).fit(x, y).predict(x))


def test_select_adds_a_penalty_on_the_plane(surface):
    x, y = surface
    noise = np.random.default_rng(3).normal(size=len(y))
    kept = Gam(terms=[TpsTerm((0, 1), k=20)], select=True).fit(x, y)
    dropped = Gam(terms=[TpsTerm((0, 1), k=20)], select=True).fit(x, noise)
    assert kept.lambda_.shape == (2,)
    assert kept.edf_[0] > 5
    assert dropped.edf_total_ < kept.edf_total_


def test_too_few_locations_are_named(surface):
    _, y = surface
    x = np.arange(250.0).reshape(-1, 1) % 6
    with pytest.raises(ValueError, match="k=10 .* only 6 distinct locations"):
        Gam(terms=[TpsTerm(0)]).fit(x, y)


def test_a_model_saved_by_0_24_1_still_predicts_the_same():
    """Its thin-plate basis was not mgcv's and is only kept for loading."""
    saved = json.loads((FIXTURES / "saved_model_thin_plate_0_24_1.json").read_text())
    x = np.array(saved["x_new"])
    for model in (
        FittedGam.deserialize(base64.b64decode(saved["binary"])),
        FittedGam.deserialize_json(saved["json"]),
    ):
        np.testing.assert_allclose(model.predict(x), saved["predict"], rtol=1e-14)
        _, lower, upper = model.predict_ci(x, 0.95)
        np.testing.assert_allclose(lower, saved["lower"], rtol=1e-12)
        np.testing.assert_allclose(upper, saved["upper"], rtol=1e-12)
