"""qgam-style σ-calibration helpers for the ELF / quantile family.

Why this lives in Python: the inner GAM fit is fast Rust (the ELF family
runs through gamrs's standard PIRLS + REML); only the outer σ search is
cheap Python loops. This module ports v0.x's
:func:`mgcv_rust.fit_quantile` and :func:`mgcv_rust.tune_quantile_sigma`
to gamrs.

Two helpers:

- :func:`tune_quantile_sigma`: K-fold CV with Brent on log σ. Returns σ̂
  and a small info dict (loss curve etc.). Pinball loss is the only
  criterion supported here — the bootstrap-KL ("cal_kl") variant from
  v0.x is deferrable to a follow-up; the location-scale "lss" pipeline
  is also deferrable.

- :func:`fit_quantile`: one-shot helper that auto-calibrates σ then fits
  a :class:`gamrs.Gam` at the chosen σ. Returns the fitted ``Gam`` with
  a ``sigma_`` attribute attached.

Why CV-on-σ and not LAML / REML: Fasiolo et al. 2021 show ELF's
likelihood is a Gibbs posterior, not a true likelihood — the MLE σ is
structurally degenerate (the REML score collapses to σ→0 because
in-sample pinball shrinks faster than complexity penalties grow). CV is
the only in-sample-free criterion that breaks the tie cleanly.

Deferred (TODO follow-up):

- ``fit_quantile_lss`` / ``QuantileLSSFit`` (heteroskedastic location-
  scale port of qgam ≥1.3).
- ``loss="cal_kl"`` bootstrap-KL criterion (qgam's ``tuneLearnFast``
  ``loss="cal"`` path).
"""

from __future__ import annotations

import dataclasses
import statistics
import warnings
from typing import Any, Optional, Sequence, Union

import numpy as np

from ._coerce import to_1d_array, to_2d_with_columns
from ._fitter import Gam, _resolve_term_cols
from ._fitter_terms import check_inputs
from ._low_level import CrStableTerm, CrTerm, TeTerm
from ._options import checks_options, fit_quantile_lss_rule, fit_quantile_rule
from ._quantile_cv import tune_quantile_sigma


def _calibrate_quantile_intercept(
    fitted: Any, x_2d: np.ndarray, y: np.ndarray, tau: float
) -> float:
    """qgam-style coverage calibration (policy; ported from mgcv_rust).

    After the ELF fit, shift the intercept so the empirical training coverage
    matches τ: ``shift = τ-th order statistic of (y − μ̂)`` (floor-index, the
    exact convention of mgcv_rust's native ``calibrate_quantile_intercept``),
    then apply it via the core's generic :meth:`shift_intercept` primitive.
    Cheap (one predict + one quantile) and family-agnostic mechanism — the
    quantile-specific policy lives here, not in the Rust core.

    Returns the applied shift.
    """
    # ELF uses an identity link, so the link-scale prediction IS μ̂.
    mu = np.asarray(fitted.predict(x_2d), dtype=np.float64).ravel()
    resid = np.asarray(y, dtype=np.float64).ravel() - mu
    resid = resid[np.isfinite(resid)]
    if resid.size == 0:
        raise ValueError("cannot calibrate quantile intercept from non-finite residuals")
    resid.sort()
    idx = int(np.clip(np.floor((resid.size - 1) * tau), 0, resid.size - 1))
    shift = float(resid[idx])
    fitted.shift_intercept(shift)
    return shift




@checks_options(fit_quantile_rule)
def fit_quantile(
    X: Any,
    y: Any,
    tau: float,
    k: int = 10,
    K_folds: int = 5,
    brent_bracket: Optional[tuple[float, float]] = None,
    design: str = "cr",
    seed: int = 0,
    xatol: float = 0.05,
    sigma: Optional[Union[float, str]] = None,
    coverage_calibrate: bool = False,
    preset: Optional[str] = None,
    terms: Optional[Sequence[Any]] = None,
    qgam_version: Optional[str] = None,
    qgam_pilot: Optional[str] = None,
    qgam_units: Optional[str] = None,
    weights: Any = None,
) -> Gam:
    """Fit a quantile (ELF) GAM with σ chosen by K-fold pinball CV.

    This is the v0.x ``mgcv_rust.fit_quantile`` convenience wrapper,
    ported to gamrs. The inner ELF fit goes through
    :class:`gamrs.Gam` with ``family='quantile'`` (which dispatches to
    the Rust ELF family — see :data:`gamrs._coerce.FAMILY_TO_GAMRS`); the
    outer σ search is :func:`tune_quantile_sigma`.

    Args:
      X: ``(n, d)`` design (DataFrame / ndarray / 1-D vector accepted).
      y: ``(n,)`` response.
      tau: target quantile in ``(0, 1)``.
      k: basis dim for the single ELF smooth (ignored when ``terms`` is set).
      K_folds: CV folds for σ tuning.
      brent_bracket: ``(log_lo, log_hi)`` bracket on ``log σ``.
      design: basis kind (default ``'cr'``).
      seed: RNG seed for fold construction.
      xatol: Brent tolerance on ``log σ`` (default 0.05).
      sigma: if given, skip CV and fit at this σ directly (escape hatch
        for callers that already have a tuned σ̂; ``0.0`` derives σ from the
        data, a negative σ raises). ``"qgam"`` calibrates σ
        as ``qgam::qgam`` does by default (qgam 2.0.0 ``tuneLearnFast``,
        GCV.Cp pilot), in Rust; ``K_folds`` / ``brent_bracket`` / ``seed`` /
        ``xatol`` do not apply, and the calibration is on
        ``qgam_calibration_``.
      qgam_version: with ``sigma="qgam"``, the qgam release to follow where
        their calibrations differ: ``"2.0.0"`` (default) or ``"1.3.4"``.
      qgam_pilot: with ``sigma="qgam"``, how the Gaussian pilot chooses its
        smoothing parameters (qgam's ``argGam = list(method=...)``):
        ``"GCV.Cp"`` (default, as ``qgam()``) or ``"REML"``.
      qgam_units: with ``sigma="qgam"``, the units of ``y`` that mgcv's
        (not scale-free) tolerances see, which decide where a search on a
        flat criterion stops: ``"standardized"`` (default; ``y / sd(y)``, so
        the fit is equivariant in ``y``) or ``"raw"`` (``y`` as given, as
        qgam sees it: reproduces qgam on this ``y``, and is NOT
        scale-invariant).
      coverage_calibrate: if True, after the fit shift the intercept so the
        empirical training coverage matches τ (qgam-style coverage
        calibration, ported from mgcv_rust). Cheap post-fit step.
      preset: convenience bundles ported from mgcv_rust's OOS quantile paths:

        - ``"fast_oos"``: ``sigma="qgam"`` + coverage calibration, unless
          ``sigma`` is given. No CV.
        - ``"quality_oos"``: CV-tuned σ + coverage calibration.
      terms: optional typed-term list (``CrTerm`` / ``TeTerm`` / …) for a
        multi-smooth additive quantile (``y ~ s(x0) + s(x1) + …``). When
        given, ``k`` / ``design`` are ignored and the Gaussian pilot, every CV
        fold, and the final fit all use this additive design. σ remains a
        single family-level scale (one search across all terms).
      weights: optional ``(n,)`` prior weights, finite and ``>= 0``. Each
        multiplies its row's ELF loss, as mgcv's ``gam(..., family = elf(...),
        weights = w)``; they are not normalised, so scaling them all by ``c``
        is the fit at ``σ / c``. They reach the CV σ search (weighted fold
        fits and held-out loss) and the final fit. With ``sigma="qgam"`` they
        are qgam's ``argGam = list(weights = w)``, which qgam applies only in
        part: the Gaussian pilot, the ELF fits and the calibration's scores
        are weighted, while ``err`` (an unweighted SHASH fit to every pilot
        residual, zero weights included), the calibration's design moments
        and qgam 1.3.4's starting quantile are not. The default
        ``qgam_units="standardized"`` divides ``y`` by its weighted sd.
        Not available with ``coverage_calibrate`` or a ``preset``, whose
        coverage shift is unweighted.

    Returns:
      A fitted :class:`gamrs.Gam` with extra attributes attached:

      - ``sigma_``: the σ used in the final fit (``0.0`` = native heuristic).
      - ``tune_info_``: the :func:`tune_quantile_sigma` info dict
        (``None`` when σ was not CV-tuned).
      - ``coverage_shift_``: the applied coverage-calibration shift, or
        ``None`` when ``coverage_calibrate`` was off.
    """
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must be in (0, 1); got tau={tau}")
    if isinstance(sigma, str) and sigma != "qgam":
        raise ValueError(f"sigma must be a number or 'qgam'; got {sigma!r}")
    if preset == "fast_oos" and sigma is None:
        sigma = "qgam"
    if qgam_version is not None and sigma != "qgam":
        raise ValueError("qgam_version applies only with sigma='qgam'")
    if qgam_pilot is not None and sigma != "qgam":
        raise ValueError("qgam_pilot applies only with sigma='qgam'")
    if qgam_units is not None and sigma != "qgam":
        raise ValueError("qgam_units applies only with sigma='qgam'")
    if weights is not None and (coverage_calibrate or preset is not None):
        raise ValueError(
            "weights cannot be combined with coverage_calibrate or a preset: the "
            "coverage shift is unweighted. Fit with weights alone."
        )

    if preset is not None:
        if preset not in ("fast_oos", "quality_oos"):
            raise ValueError(
                f"unknown quantile preset {preset!r}; expected 'fast_oos' or 'quality_oos'"
            )
        coverage_calibrate = True

    # Coerce once — needed for the CV and the coverage calibration.
    x_2d_full, cols_for_terms = to_2d_with_columns(X, None)
    y_full = to_1d_array(y, name="y")
    x_2d_contig = np.ascontiguousarray(x_2d_full, dtype=np.float64)
    y_contig = np.ascontiguousarray(y_full, dtype=np.float64)
    w_arr = None if weights is None else to_1d_array(weights, name="weights")
    check_inputs(x_2d_contig, y_contig, w_arr, cols_for_terms, terms)

    # Multi-smooth: resolve string-column terms to integer columns up front
    # so the CV folds (which slice X to a bare ndarray, dropping the
    # column-name context) see the same integer-column terms.
    resolved_terms = (
        [_resolve_term_cols(t, list(cols_for_terms)) for t in terms]
        if terms is not None
        else None
    )

    info: Optional[dict[str, Any]] = None
    if sigma is None:
        sigma, info = tune_quantile_sigma(
            X,
            y,
            tau=tau,
            K_folds=K_folds,
            brent_bracket=brent_bracket,
            seed=seed,
            xatol=xatol,
            terms=resolved_terms,
            weights=w_arr,
            # k / design mean nothing next to terms, and would warn.
            **({"k": k, "design": design} if resolved_terms is None else {}),
        )

    # Build + fit the Gam ONCE at the target (τ, σ). We plumb τ/σ through the
    # Gam's ELF config so `g.fit()` lands at the right fit directly — no
    # fit-then-replace double pass (matches mgcv_rust's single fit). The
    # `Gam.fit` path sets `_gamrs_family='elf'` for family='quantile'.
    # Multi-smooth → typed-term Gam; single-smooth → the (k, design) Gam.
    if resolved_terms is not None:
        g = Gam(family="quantile", terms=resolved_terms)
    else:
        g = Gam(family="quantile", k_default=int(k), design=design)
    g._elf_tau = float(tau)  # type: ignore[attr-defined]
    if sigma == "qgam":
        g._elf_qgam = {  # type: ignore[attr-defined]
            "version": qgam_version or "2.0.0",
            "pilot": qgam_pilot or "GCV.Cp",
            "units": qgam_units or "standardized",
        }
    else:
        g._elf_sigma = float(sigma)  # type: ignore[attr-defined]
    g.fit(X, y, sample_weight=w_arr)

    # qgam-style coverage calibration (policy lives in this module; the
    # intercept shift is applied via the core's generic shift_intercept).
    coverage_shift: Optional[float] = None
    if coverage_calibrate:
        coverage_shift = _calibrate_quantile_intercept(g._fitted, g.X, y_contig, tau)

    # v0.x parity: expose σ̂ + the calibration trace on the fitted Gam.
    calibration = getattr(g, "qgam_calibration_", None)
    g.sigma_ = float(  # type: ignore[attr-defined]
        sigma if calibration is None else np.exp(calibration["log_sigma"])
    )
    g.co_ = None if calibration is None else float(calibration["co"])  # type: ignore[attr-defined]
    g.tau_ = float(tau)  # type: ignore[attr-defined]
    g.tune_info_ = info  # type: ignore[attr-defined]
    g.coverage_shift_ = coverage_shift  # type: ignore[attr-defined]
    return g


# ─────────────────────────────────────────────────────────────────────────
# Distributional (location-scale) quantile — the `gaulss`/`shash` view.
# ─────────────────────────────────────────────────────────────────────────

# E[log|Z|] for Z ~ N(0, 1) = -γ/2 - (log 2)/2 ≈ -0.6351. Subtracting it from
# log|y - μ̂| makes that an unbiased estimator of log σ (the residual is σ·Z).
_E_LOG_ABS_NORMAL = -0.6351814227307388


def _halve_term_k(term: Any) -> Any:
    """Return a copy of a smooth term with its basis dim ~halved (floor 3).

    The scale model σ(x) is usually a flatter function than the location, and
    a lower k guards against overfitting `log|residuals|`. CR/CR-stable carry a
    scalar k; tensor terms carry a per-margin tuple; `re`/parametric have no k.
    """
    if isinstance(term, (CrTerm, CrStableTerm)):
        return dataclasses.replace(term, k=max(3, int(term.k) // 2))
    if isinstance(term, TeTerm):
        ka, kb = term.k
        return dataclasses.replace(term, k=(max(3, ka // 2), max(3, kb // 2)))
    k = getattr(term, "k", None)
    if isinstance(k, tuple):
        return dataclasses.replace(term, k=tuple(max(3, ki // 2) for ki in k))
    return term  # ReTerm / ParametricTerm — nothing to halve


class QuantileLSSFit:
    """Distributional location-scale quantile fit — ONE fit, ALL τ.

    Models the conditional distribution of `y | x` by a smooth location μ(x)
    and a smooth scale σ(x), then derives every quantile as

        q_τ(x) = μ(x) + σ(x) · z_τ

    where `z_τ` is the τ-quantile of the standardised residual distribution —
    `Φ⁻¹(τ)` for `shape="gaussian"`, or a fitted SHASH quantile (skew/kurtosis)
    for `shape="shash"`. Because `z_τ` is monotone in τ and σ(x) > 0, the
    quantiles **never cross**, and a single fit yields *every* τ — the mgcv
    `gaulss`/`shash` distributional view, in contrast to the per-τ pinball fit
    of :func:`fit_quantile`.

    Attributes:
      shape: ``"gaussian"`` or ``"shash"``.
      shash_params_: ``[mu, tau, eps, phi]`` SHASH MLE on the standardised
        residuals (``None`` for the Gaussian shape).
    """

    def __init__(self, g_loc: Gam, g_scale: Gam, shape: str, shash_params: Optional[np.ndarray]):
        self._g_loc = g_loc
        self._g_scale = g_scale
        self.shape = shape
        self.shash_params_ = shash_params

    def predict_loc(self, X: Any) -> np.ndarray:
        """Conditional location μ̂(x) (the median for symmetric `z_τ`)."""
        return np.asarray(self._g_loc.predict(X), dtype=float).ravel()

    def predict_sigma(self, X: Any) -> np.ndarray:
        """Conditional scale σ̂(x) = exp(η̂_scale(x)) — always positive."""
        return np.exp(np.asarray(self._g_scale.predict(X), dtype=float).ravel())

    def _z(self, tau: float) -> float:
        if self.shape == "gaussian":
            return statistics.NormalDist().inv_cdf(tau)
        from ._shash import shash_qf

        return shash_qf(tau, self.shash_params_)

    def predict_quantile(self, X: Any, tau: Any) -> np.ndarray:
        """`q_τ(x)` for one τ (returns ``(n,)``) or many (returns ``(n, n_τ)``).

        Monotone in τ by construction, so the returned bands never cross.
        """
        mu = self.predict_loc(X)
        sigma = self.predict_sigma(X)
        scalar = np.ndim(tau) == 0
        taus = np.atleast_1d(np.asarray(tau, dtype=float))
        if np.any((taus <= 0.0) | (taus >= 1.0)):
            raise ValueError("all tau must be in the open interval (0, 1)")
        z = np.array([self._z(float(t)) for t in taus])
        q = mu[:, None] + sigma[:, None] * z[None, :]
        return q[:, 0] if scalar else q

    def predict(self, X: Any, tau: float = 0.5) -> np.ndarray:
        """Alias for :meth:`predict_quantile`; defaults to the median."""
        return self.predict_quantile(X, tau)


@checks_options(fit_quantile_lss_rule)
def fit_quantile_lss(
    X: Any,
    y: Any,
    terms: Optional[Sequence[Any]] = None,
    k: int = 10,
    design: str = "cr",
    k_scale: Optional[int] = None,
    scale_terms: Optional[Sequence[Any]] = None,
    shape: str = "gaussian",
    method: Optional[str] = None,
) -> QuantileLSSFit:
    """Fit a distributional location-scale quantile model — one fit, all τ.

    Unlike :func:`fit_quantile` (a per-τ smoothed-pinball fit), this models the
    *whole* conditional distribution and derives every quantile from it, so the
    bands never cross and a single fit serves all τ. It's the mgcv
    `gaulss`/`shash` view, implemented as a two-stage estimator:

      1. **Location** μ(x): a Gaussian GAM of `y` on `x`.
      2. **Scale** σ(x): a Gaussian GAM of `log|y − μ̂(x)| − E[log|N(0,1)|]`
         on `x` (the Euler–Mascheroni correction makes this an unbiased `log σ`
         estimator), then σ̂(x) = exp(·).
      3. **Shape** (`shape="shash"` only): a SHASH MLE on the standardised
         residuals `(y − μ̂)/σ̂` captures skew/kurtosis; `z_τ` becomes the SHASH
         quantile instead of `Φ⁻¹(τ)`.

    There is no `tau` argument — τ is chosen at predict time
    (:meth:`QuantileLSSFit.predict_quantile`), since one fit yields all τ.

    Args:
      X: ``(n, d)`` design (DataFrame / ndarray / 1-D vector).
      y: ``(n,)`` response.
      terms: optional typed-term list for a multi-smooth location
        (`CrTerm` / `TeTerm` / …). When given, `k` / `design` are ignored.
      k: location basis dim when `terms` is None (default 10).
      design: location basis kind when `terms` is None (default ``"cr"``).
      k_scale: scale basis dim when `terms`/`scale_terms` are None. Defaults to
        ``max(3, k // 2)`` — σ(x) is usually flatter than μ(x).
      scale_terms: optional explicit typed terms for the scale model. When
        None and `terms` is given, the scale reuses the location terms with
        each basis dim ~halved.
      shape: ``"gaussian"`` (default; `z_τ = Φ⁻¹(τ)`, no scipy needed) or
        ``"shash"`` (fit skew/kurtosis; needs the `[quantile]` extra). A SHASH
        fit that diverges falls back to Gaussian with a warning.
      method: ``Gam(method=)`` for the two GAMs (``"REML"`` default, ``"fREML"``
        for mgcv bam, ``"efs"`` for Fellner-Schall).

    Returns:
      A :class:`QuantileLSSFit`. Use `.predict_quantile(X, tau)` for any/all τ,
      `.predict_loc(X)` for μ̂, `.predict_sigma(X)` for σ̂.
    """
    if shape not in ("gaussian", "shash"):
        raise ValueError(f"shape must be 'gaussian' or 'shash'; got {shape!r}")

    y_arr = to_1d_array(y, name="y")
    x_2d, _cols = to_2d_with_columns(X, None)
    if x_2d.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"X has {x_2d.shape[0]} rows but y has {y_arr.shape[0]} elements"
        )

    # ── Stage 1: location μ(x) via a Gaussian GAM. ──
    if terms is not None:
        g_loc = Gam(family="gaussian", terms=list(terms), method=method)
    else:
        g_loc = Gam(family="gaussian", k_default=int(k), design=design, method=method)
    g_loc.fit(X, y)
    mu = np.asarray(g_loc.predict(X), dtype=float).ravel()

    # ── Stage 2: scale σ(x) via a Gaussian GAM on the Euler-corrected
    #            log|residual|. ──
    floor = 1e-3 * (float(np.std(y_arr)) or 1.0)
    log_abs_r = np.log(np.maximum(np.abs(y_arr - mu), floor)) - _E_LOG_ABS_NORMAL
    if scale_terms is not None:
        g_scale = Gam(family="gaussian", terms=list(scale_terms), method=method)
    elif terms is not None:
        g_scale = Gam(family="gaussian", terms=[_halve_term_k(t) for t in terms], method=method)
    else:
        ks = int(k_scale) if k_scale is not None else max(3, int(k) // 2)
        g_scale = Gam(family="gaussian", k_default=ks, design=design, method=method)
    g_scale.fit(X, log_abs_r)
    sigma = np.exp(np.asarray(g_scale.predict(X), dtype=float).ravel())

    # ── Stage 3 (shape="shash"): SHASH MLE on the standardised residuals. ──
    shash_params: Optional[np.ndarray] = None
    if shape == "shash":
        from ._shash import fit_shash

        z_std = (y_arr - mu) / np.maximum(sigma, 1e-12)
        try:
            shash_params = fit_shash(z_std)
        except Exception:
            warnings.warn(
                "SHASH fit on standardised residuals diverged; falling back to "
                "Gaussian z_τ (Φ⁻¹).",
                UserWarning,
                stacklevel=2,
            )
            shape = "gaussian"

    return QuantileLSSFit(g_loc, g_scale, shape, shash_params)
