"""K-fold pinball cross-validation of the ELF learning rate σ: the search
:func:`gamrs.fit_quantile` runs when σ is not given."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from . import _gamrs_native
from ._coerce import to_1d_array, to_2d_with_columns
from ._fitter import Gam, _resolve_term_cols
from ._options import checks_options, tune_quantile_sigma_rule

def prior_weights(weights: Any, n: int) -> np.ndarray:
    """Prior weights of a quantile fit as a float array of length ``n``:
    finite, ``>= 0``, not all zero."""
    w = np.ascontiguousarray(to_1d_array(weights, name="weights"), dtype=np.float64)
    if w.shape[0] != n:
        raise ValueError(f"weights has {w.shape[0]} elements but y has {n}")
    if not (np.all(np.isfinite(w)) and np.all(w >= 0.0)) or not np.sum(w) > 0.0:
        raise ValueError("weights must be finite and >= 0, and not all zero")
    return w


# A fold fit that fails numerically scores +inf at that σ; any other error
# (a bad design, a bad argument) is the caller's and is raised.
NUMERICAL_FAILURES = (RuntimeError, ArithmeticError, np.linalg.LinAlgError)


def _pinball(
    y: np.ndarray, y_pred: np.ndarray, tau: float, weights: Optional[np.ndarray] = None
) -> float:
    """Mean pinball loss at quantile ``tau``, weighted by ``weights`` if given."""
    r = y - y_pred
    loss = np.maximum(tau * r, (tau - 1.0) * r)
    if weights is None:
        return float(loss.mean())
    return float(np.sum(weights * loss) / np.sum(weights))


def _build_folds(
    n: int, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K equal-size folds via a permuted index split.

    Returns a list of ``(test_idx, train_idx)`` pairs.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fold_size = n // n_folds
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_folds):
        test_idx = perm[i * fold_size : (i + 1) * fold_size]
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        folds.append((test_idx, np.where(train_mask)[0]))
    return folds


def _fit_elf_native(
    x_2d: np.ndarray,
    y: np.ndarray,
    tau: float,
    sigma: float,
    k: int,
    design: str,
    terms: Optional[Sequence[Any]] = None,
    weights: Optional[np.ndarray] = None,
) -> Any:
    """Run a single ELF fit at the given (τ, σ), under prior ``weights`` if
    given. Returns the ``FittedGam``.

    The σ argument is plumbed as the native binding's ``elf_sigma`` kwarg
    (gamrs's name for qgam's σ scale parameter). ``sigma=0.0`` defers to
    the Rust-side heuristic, matching v0.x semantics.

    One column and no ``terms``: hits the native ``fit`` directly with
    ``(k, design)``. Several columns and no ``terms``: the
    ``Gam(k_default=k, design=design)`` the final fit uses, one term per column.
    ``terms`` given: ``Gam(family="quantile", terms=...)``; ``k`` / ``design``
    are ignored. ``terms`` must be
    integer-column (resolved upfront by the caller) so it survives the CV
    row-slicing that drops the column-name context.
    """
    if terms is not None or x_2d.shape[1] > 1:
        # The native single-smooth fit reads column 0 only; several columns
        # get one term each, built as the final `Gam(k_default, design)` does.
        g = (
            Gam(family="quantile", terms=list(terms))
            if terms is not None
            else Gam(family="quantile", k_default=int(k), design=design)
        )
        g._elf_tau = float(tau)  # type: ignore[attr-defined]
        g._elf_sigma = float(sigma)  # type: ignore[attr-defined]
        g.fit(x_2d, y, sample_weight=weights)
        return g._fitted
    return _gamrs_native.fit(
        "elf",
        x_2d,
        y,
        weights=weights,
        k=int(k),
        design=design,
        tau=float(tau),
        elf_sigma=float(sigma),
    )


def _cv_loss_at_sigma(
    sigma: float,
    x_2d: np.ndarray,
    y: np.ndarray,
    tau: float,
    k: int,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    design: str,
    terms: Optional[Sequence[Any]] = None,
    weights: Optional[np.ndarray] = None,
) -> float:
    """K-fold mean pinball loss at the given σ. Folds that fail
    numerically or produce NaN predictions contribute ``+inf``. Under prior
    weights each fold is fitted with its rows' weights and scored by their
    weighted mean pinball loss; a fold whose held-out weights are all zero
    has no loss and is skipped.
    """
    losses: list[float] = []
    for test_idx, train_idx in folds:
        w_te = None if weights is None else weights[test_idx]
        if w_te is not None and not np.sum(w_te) > 0.0:
            continue
        try:
            x_tr = np.ascontiguousarray(x_2d[train_idx], dtype=np.float64)
            y_tr = np.ascontiguousarray(y[train_idx], dtype=np.float64)
            x_te = np.ascontiguousarray(x_2d[test_idx], dtype=np.float64)
            w_tr = None if weights is None else np.ascontiguousarray(weights[train_idx])
            f = _fit_elf_native(
                x_tr, y_tr, tau=tau, sigma=sigma, k=k, design=design, terms=terms,
                weights=w_tr,
            )
            y_pred = np.asarray(f.predict(x_te))
            if not np.all(np.isfinite(y_pred)):
                losses.append(np.inf)
                continue
            losses.append(_pinball(y[test_idx], y_pred, tau, w_te))
        except NUMERICAL_FAILURES:
            losses.append(np.inf)
    if not losses:
        return float("inf")
    return float(np.mean(losses))


@checks_options(tune_quantile_sigma_rule)
def tune_quantile_sigma(
    X: Any,
    y: Any,
    tau: float,
    k: int = 10,
    K_folds: int = 5,
    brent_bracket: Optional[tuple[float, float]] = None,
    design: str = "cr",
    seed: int = 0,
    xatol: float = 0.05,
    terms: Optional[Sequence[Any]] = None,
    weights: Any = None,
) -> tuple[float, dict[str, Any]]:
    """Pick σ for the ELF / quantile family via K-fold pinball CV.

    Runs SciPy's bounded Brent on ``log σ`` and minimises mean held-out
    pinball loss across ``K_folds`` folds. Returns ``(σ̂, info)`` where
    ``info`` contains the loss at the optimum, the Brent eval count, and
    the (log) bracket.

    Args:
      X: ``(n, d)`` design matrix (DataFrame / ndarray / 1-D vector
        accepted).
      y: ``(n,)`` response.
      tau: target quantile, in ``(0, 1)``.
      k: basis dimension for the single ELF smooth (matches the inner
        ``Gam(family='elf')`` fit).
      K_folds: number of CV folds (default 5).
      brent_bracket: ``(log_lo, log_hi)`` bracket on ``log σ``. Defaults
        to ``(log(0.05 · sd(y)), log(5 · sd(y)))`` — a 100× span centred
        on the response scale, matching v0.x's default.
      design: spline basis for the smooth (``'cr'`` default).
      seed: RNG seed for fold construction.
      xatol: Brent absolute tolerance in ``log σ`` space (default 0.05 ≈
        5% in σ — empirically enough for stable σ̂ on n ≥ 200).
      terms: optional typed-term list (``CrTerm`` / ``TeTerm`` / …) for a
        multi-smooth additive quantile. When given, ``k`` / ``design`` are
        ignored and every fold fit uses this additive design. σ stays a
        single family-level scale (one CV search), not per-term.
      weights: optional ``(n,)`` prior weights, finite and ``>= 0``. Every
        fold fit takes its training rows' weights, and the held-out loss is
        the weighted mean pinball loss, so σ is chosen for the weighted fit.
    """
    try:
        from scipy.optimize import minimize_scalar
    except ImportError as exc:
        raise ImportError(
            "tune_quantile_sigma requires scipy. Install with `pip install scipy`."
        ) from exc

    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must be in (0, 1); got tau={tau}")

    x_2d, cols_for_terms = to_2d_with_columns(X, None)
    y_arr = to_1d_array(y, name="y")
    if x_2d.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"X has {x_2d.shape[0]} rows but y has {y_arr.shape[0]} elements"
        )
    n = y_arr.shape[0]
    w_arr = None if weights is None else prior_weights(weights, n)

    folds = _build_folds(n, K_folds, seed)

    if brent_bracket is None:
        y_scale = float(np.std(y_arr))
        if y_scale <= 0.0:
            y_scale = 1.0
        brent_bracket = (np.log(0.05 * y_scale), np.log(5.0 * y_scale))
    lo, hi = float(brent_bracket[0]), float(brent_bracket[1])
    if not lo < hi:
        raise ValueError(
            f"brent_bracket must satisfy lo < hi; got ({lo}, {hi})"
        )

    # Resolve any string-column terms to integer columns now — CV slices
    # x_2d to a bare ndarray per fold, losing the column-name context.
    resolved_terms = (
        [_resolve_term_cols(t, list(cols_for_terms)) for t in terms]
        if terms is not None
        else None
    )

    def objective(log_sigma: float) -> float:
        return _cv_loss_at_sigma(
            float(np.exp(log_sigma)), x_2d, y_arr, tau, k, folds, design,
            terms=resolved_terms, weights=w_arr,
        )

    result = minimize_scalar(
        objective,
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": float(xatol)},
    )
    if not np.isfinite(result.fun):
        raise RuntimeError(
            "tune_quantile_sigma: every CV fold fit failed at every σ tried "
            f"(log σ in [{lo:.3g}, {hi:.3g}]); no σ could be chosen."
        )
    sigma_hat = float(np.exp(result.x))
    info: dict[str, Any] = {
        "sigma": sigma_hat,
        "log_sigma": float(result.x),
        "cv_loss": float(result.fun),
        "n_brent_evals": int(result.nfev),
        "n_folds": int(K_folds),
        "bracket_log_sigma": (lo, hi),
        "tau": float(tau),
        "k": None if terms is not None else int(k),
    }
    return sigma_hat, info
