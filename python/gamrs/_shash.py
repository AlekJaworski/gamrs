"""Sinh-ArcSinh (SHASH) helpers for qgam's ``err`` parameter.

``fit_shash`` and ``compute_err_param`` call the Rust port of qgam's
``.fitShash`` / ``.getErrParam`` (``gamrs::fit_quantile_qgam`` uses the same
code), so there is one SHASH solver. ``shash_qf`` / ``shash_cdf`` mirror R's
``.shashQf`` / ``.shashCDF`` for the location-scale quantile path.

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
    (relative change 1.5e-8). Raises on degenerate residuals or divergence
    so the caller can fall back to the documented ``err = 0.05``.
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


def compute_err_param(r: np.ndarray, d: float, qu_list: list[float]) -> list[float]:
    """Replicate qgam:::.getErrParam (port of mgcv_rust._shash.compute_err_param).

    Args:
        r:       Standardised residuals ``(y - fitted) / sqrt(varHat)``.
        d:       Effective df (parametric df + sum of smooth EDFs).
        qu_list: Quantile levels.

    Returns:
        ``err`` values (= qgam's bandwidth-derived ``co`` scaling) for each
        quantile. Each is clipped to ``[*, 1.0]`` exactly as in qgam.

    Raises:
        Exception: if the SHASH fit fails; the caller is expected to fall
        back to ``err = 0.05``.
    """
    r = np.ascontiguousarray(r, dtype=np.float64)
    return [float(_gamrs_native.qgam_err_param(r, float(d), float(qu))) for qu in qu_list]
