"""Weighted quasi families against mgcv, whose scale term is
`-Σ log(φ/wᵢ)/2`. With `Σw` in its place the quasibinomial case stopped on a
failed step at edf 11.54 against mgcv's 10.62."""

import numpy as np
import pytest
from conftest import load_fixture

import gamrs

pytestmark = pytest.mark.parity


@pytest.mark.parametrize("family", ["quasipoisson", "quasibinomial"])
def test_weighted_quasi_matches_mgcv(family):
    data = load_fixture("weighted_quasi")
    case = next(c for c in data["cases"] if c["family"] == family)
    x = np.column_stack([data["x0"], data["x1"]])
    gam = gamrs.Gam(family=family, terms=[gamrs.CrTerm(0, k=10), gamrs.CrTerm(1, k=10)])
    gam.fit(x, np.asarray(data["y"][family], dtype=float), sample_weight=np.asarray(data["w"]))
    eta = np.asarray(case["eta"])
    assert gam.converged_ and gam.stop_reason_ == "full convergence"
    assert np.abs(gam._fitted.predict(x) - eta).max() / eta.std() < 1e-5
    assert gam.scale_ == pytest.approx(case["scale"], rel=1e-6)
    assert gam.edf_total_ == pytest.approx(case["edf"], abs=1e-4)
