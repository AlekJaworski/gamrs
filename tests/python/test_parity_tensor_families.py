"""Tensor smooths against mgcv for every family. ``te``'s margins penalise the
same coefficients, so the rank of their sum is not the sum of their ranks."""

import numpy as np
import pytest
from conftest import load_fixture

import gamrs
from gamrs import CrTerm, TeTerm, TiTerm

pytestmark = pytest.mark.parity

FAMILIES = ["gaussian", "poisson", "bernoulli", "scat", "negbin", "tweedie", "ocat"]


def fit(data, case):
    terms = {
        "te": [TeTerm((0, 1), k=(5, 4))],
        "ti": [CrTerm(0, k=6), CrTerm(1, k=6), TiTerm((0, 1), k=(5, 4))],
    }[case["terms"]]
    family = case["family"]
    gam = gamrs.Gam(
        family=family,
        terms=terms,
        method=case["method"],
        **({"r": 4} if family == "ocat" else {}),
    )
    x = np.column_stack([data["a"], data["b"]])
    gam.fit(x, np.asarray(data["y"][family], dtype=float))
    eta = np.asarray(case["eta"])
    off = np.abs(gam._fitted.predict(x) - eta).max() / eta.std()
    return gam, off


def case_of(data, family, terms, method):
    wanted = (family, terms, method)
    return next(
        c for c in data["cases"] if (c["family"], c["terms"], c["method"]) == wanted
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_te_matches_mgcv(family):
    data = load_fixture("tensor_families")
    case = case_of(data, family, "te", "REML")
    gam, off = fit(data, case)
    assert gam.converged_
    assert gam.edf_total_ == pytest.approx(case["edf"], abs=2e-3)
    assert off < 1e-4


@pytest.mark.parametrize("family", FAMILIES)
def test_ti_matches_mgcv(family):
    data = load_fixture("tensor_families")
    case = case_of(data, family, "ti", "REML")
    gam, off = fit(data, case)
    assert gam.converged_
    assert len(gam._fitted.beta) == case["n_coef"]
    assert gam.edf_total_ == pytest.approx(case["edf"], abs=2e-3)
    assert off < 5e-4


@pytest.mark.parametrize("family", ["poisson", "bernoulli"])
def test_te_under_fellner_schall_reaches_the_reml_fit(family):
    """mgcv's own ``efs`` stops up to 0.4 edf short of its REML optimum."""
    data = load_fixture("tensor_families")
    case = case_of(data, family, "te", "efs")
    gam, off = fit(data, case)
    assert gam.converged_
    assert gam.reml_value_ <= case["reml"] + 1e-3
    assert off < 0.1
