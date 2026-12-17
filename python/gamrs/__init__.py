"""gamrs — generalised additive models in Rust, reimplementing R's mgcv.

- :class:`Gam` is the main entry point, in scikit-learn style: ``fit``,
  ``predict``, ``predict_ci``, ``coef_``, ``vcov_``, ``edf_``, ``lambda_``.
  Smooths are given as typed terms (:class:`CrTerm`, :class:`TeTerm`,
  :class:`ReTerm`, …) or one per column.
- :func:`fit_additive` and :class:`GAM` call the native fit with little more
  than type coercion. They return the native ``FittedGam``.
- :func:`fit_quantile`, :func:`fit_gaulss` and :func:`fit_shash` fit quantile
  and location–scale models.
- :class:`GamPredictor` is a fitted model without its training data.

:class:`GAMFitter` is a deprecated alias of :class:`Gam`. ``Gam.plot``,
``predict_diff`` with a non-identity link, and ``predict_proba`` outside the
binomial and ordered-categorical families raise ``NotImplementedError``.
"""

from ._low_level import (
    GAM,
    CrStableTerm,
    CrTerm,
    ParametricTerm,
    ReTerm,
    ScTerm,
    TeMultiTerm,
    TeScTerm,
    TeTerm,
    Term,
    TiTerm,
    TpsTerm,
    fit_additive,
)
from ._fitter import Gam, GAMFitter
from ._gamrs_native import get_blas_threads, set_blas_threads
from ._predictor import GamPredictor
from ._gaulss import GaulssFit, fit_gaulss
from ._shash_gam import ShashGamFit, fit_shash
from ._quantile import (
    QuantileLSSFit,
    fit_quantile,
    fit_quantile_lss,
    tune_quantile_sigma,
)
from ._stubs import GamSummary, TermContributions

__all__ = [
    "get_blas_threads",
    "set_blas_threads",
    "Gam",
    "GAMFitter",
    "GAM",
    "GamPredictor",
    "GamSummary",
    "TermContributions",
    # Multi-smooth typed terms + helper (94b/94c).
    "CrTerm",
    "CrStableTerm",
    "ReTerm",
    "ParametricTerm",
    "TeTerm",
    "ScTerm",
    "TeScTerm",
    "TeMultiTerm",
    "TiTerm",
    "TpsTerm",
    "Term",
    "fit_additive",
    # qgam-style σ-calibration (task #111).
    "fit_quantile",
    "tune_quantile_sigma",
    # Distributional location-scale quantile (gaulss/shash view).
    "fit_quantile_lss",
    "QuantileLSSFit",
    # GAMLSS: Gaussian location-scale (joint fit).
    "fit_gaulss",
    "GaulssFit",
    # GAMLSS: native sinh-arcsinh (joint fit) — distinct from the two-stage
    # fit_quantile_lss(shape="shash").
    "fit_shash",
    "ShashGamFit",
]
