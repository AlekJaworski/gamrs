"""Sinh-ArcSinh (SHASH) helpers for the location-scale quantile path.

``fit_shash`` calls the Rust port of qgam's ``.fitShash``, the solver
``fit_quantile(sigma="qgam")`` uses. ``shash_qf`` / ``shash_cdf`` mirror R's
``.shashQf`` / ``.shashCDF``.

Parameterisation: ``(mu, tau, eps, phi)`` with ``sigma = exp(tau)`` and
``delta = exp(phi)``. The normal CDF / quantile come from scipy.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

from . import _gamrs_native


def fit_shash(r: np.ndarray) -> np.ndarray:
    """SHASH MLE ``[mu, tau, eps, phi]`` of ``r`` (mirrors R's .fitShash).

    Solved in Rust to convergence by Newton on the analytic Hessian, the same
    solver ``fit_quantile(sigma="qgam")`` uses; qgam's BFGS stops earlier
    (relative change 1.5e-8). Raises on degenerate residuals or divergence.
    """
    return np.asarray(_gamrs_native.shash_mle(np.ascontiguousarray(r, dtype=np.float64)))


def shash_qf(p: float, params: np.ndarray) -> float:
    """SHASH quantile function (inverse CDF).  Mirrors R's .shashQf."""
    mu, tau, eps, phi = params
    sig = np.exp(tau)
    del_ = np.exp(phi)
    return float(
        mu + (del_ * sig) * np.sinh((1.0 / del_) * np.arcsinh(ndtri(p)) + eps / del_)
    )


def shash_cdf(x: float, params: np.ndarray) -> float:
    """SHASH CDF.  Mirrors R's .shashCDF."""
    mu, tau, eps, phi = params
    sig = np.exp(tau)
    del_ = np.exp(phi)
    return float(ndtr(np.sinh((np.arcsinh((x - mu) / (del_ * sig)) - eps / del_) * del_)))
