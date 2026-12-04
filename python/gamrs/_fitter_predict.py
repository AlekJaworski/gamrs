"""Prediction methods of :class:`gamrs.Gam`: point predictions, Wald
intervals, differences, posterior draws, class probabilities and subset views."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Iterable, Optional, Sequence, Union

import numpy as np

from ._coerce import to_1d_array, to_2d_with_columns
from ._fitter_terms import ArrayLike
from ._options import checks_options, predict_ci_rule, predict_diff_rule, predict_rule
from ._stubs import TermContributions

if TYPE_CHECKING:
    from ._fitter import Gam


def _normal_quantile(p: float) -> float:
    """Φ⁻¹(p) without a scipy dependency. Beasley-Springer-Moro
    rational approximation (Moro 1995) — accurate to ~7 sig figs in
    (0, 1), good enough for Wald-CI z-scores."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = (-2.0 * np.log(p)) ** 0.5
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if p > phigh:
        q = (-2.0 * np.log(1.0 - p)) ** 0.5
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)


def _ocat_alpha(theta: np.ndarray, r: int) -> np.ndarray:
    """Build the (R+1)-vector of ocat category boundaries from the R-2
    log-gap thresholds. Mirrors :func:`gamrs::family::ocat::OcatLoss::alpha`."""
    alpha = np.empty(r + 1, dtype=float)
    alpha[0] = -np.inf
    alpha[1] = -1.0
    acc = -1.0
    for k in range(r - 2):
        acc += float(np.exp(theta[k]))
        alpha[2 + k] = acc
    alpha[r] = np.inf
    return alpha


def _ocat_fdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cancellation-safe ``F(b) - F(a)`` where ``F`` is the logistic CDF,
    vectorised over arrays. Mirrors
    :func:`gamrs::family::ocat::OcatLoss::fdiff_boundary` row-by-row.

    Both ``a`` and ``b`` must have the same shape; ``a < b`` element-wise."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.empty_like(a)

    # ±∞ short-circuits.
    a_neg_inf = np.isneginf(a)
    b_pos_inf = np.isposinf(b)
    out[a_neg_inf & b_pos_inf] = 1.0

    # F(b) = 1 / (1 + exp(-b)) for finite b — branch by sign of b to
    # avoid exp() overflow at large magnitudes.
    only_a = a_neg_inf & ~b_pos_inf
    bo = b[only_a]
    pos = bo >= 0.0
    sub_pos = bo[pos]
    sub_neg = bo[~pos]
    res_a = np.empty_like(bo)
    res_a[pos] = 1.0 / (1.0 + np.exp(-sub_pos))
    res_a[~pos] = np.exp(sub_neg) / (1.0 + np.exp(sub_neg))
    out[only_a] = res_a

    # 1 - F(a) = 1 / (1 + exp(a)) for finite a — same branching trick.
    only_b = b_pos_inf & ~a_neg_inf
    ao = a[only_b]
    neg = ao <= 0.0
    sub_pos = ao[~neg]
    sub_neg = ao[neg]
    res_b = np.empty_like(ao)
    res_b[neg] = 1.0 / (1.0 + np.exp(sub_neg))
    res_b[~neg] = np.exp(-sub_pos) / (1.0 + np.exp(-sub_pos))
    out[only_b] = res_b

    # Finite-a-and-b branch: cancellation-safe expression.
    finite = ~(a_neg_inf | b_pos_inf)
    if np.any(finite):
        af = a[finite]
        bf = b[finite]
        ha = np.where(af > 0.0, -1.0, 1.0)
        hb = np.where(bf > 0.0, -1.0, 1.0)
        ea = np.exp(af * ha)
        eb = np.exp(bf * hb)
        res = np.where(
            bf < 0.0,
            eb / (1.0 + eb) - ea / (1.0 + ea),
            np.where(
                af > 0.0,
                (ea - eb) / ((ea + 1.0) * (eb + 1.0)),
                (1.0 - ea * eb) / ((eb + 1.0) * (ea + 1.0)),
            ),
        )
        out[finite] = res
    return out


def _ocat_prob(eta: np.ndarray, theta: np.ndarray, r: int) -> np.ndarray:
    """`(n, R)` matrix `P(Y=k | x) = F(α_k - η) - F(α_{k-1} - η)` over
    every row. Mirrors :func:`gamrs::ocat::ocat_prob`."""
    alpha = _ocat_alpha(theta, r)
    n = eta.shape[0]
    prob = np.zeros((n, r), dtype=float)
    for k in range(1, r + 1):
        a = alpha[k - 1] - eta
        b = alpha[k] - eta
        prob[:, k - 1] = _ocat_fdiff(a, b)
    return prob


class GamPrediction:
    """Prediction methods of :class:`gamrs.Gam`."""

    def _coerce_predict_X(self, X: ArrayLike) -> np.ndarray:
        X_arr, _ = to_2d_with_columns(X, self._effective_predictors)
        expected = (
            len(self._effective_predictors) if self._effective_predictors is not None else None
        )
        if expected is not None and X_arr.shape[1] != expected:
            raise ValueError(
                f"predict X has {X_arr.shape[1]} columns; expected {expected} "
                f"(matching fit-time predictors {self._effective_predictors!r})"
            )
        return np.ascontiguousarray(X_arr, dtype=np.float64)

    @checks_options(predict_rule)
    def predict(
        self,
        X: ArrayLike,
        scale: Optional[str] = None,
        type: Optional[str] = None,
    ) -> Union[np.ndarray, TermContributions]:
        """Predict on the requested scale. Drop-in for v0.x.

        ``scale``: ``'response'`` (inv-linked; the default), ``'link'`` (η),
        or ``'deviation'`` (subset views only — η contribution of just the
        selected terms, intercept dropped).

        ``type='terms'`` returns per-term contributions as an
        ``(n_rows, n_terms)`` ndarray (intercept column dropped). Each
        column j is the η contribution of term j on the link scale.
        """
        if scale is None:
            scale = "response"
        f = self._require_fitted()
        if type not in (None, "terms"):
            raise ValueError(f"type must be None or 'terms', got {type!r}")
        if scale not in ("response", "link", "deviation"):
            raise ValueError(
                f"scale must be 'response', 'link', or 'deviation', got {scale!r}"
            )
        x = self._coerce_predict_X(X)
        beta = np.asarray(f.beta)
        ranges = f.term_col_ranges()

        if type == "terms":
            lp = np.asarray(f.evaluate_lpmatrix(x))
            return np.column_stack(
                [lp[:, start:end] @ beta[start:end] for (start, end) in ranges]
            )

        # Subset view: mask un-selected term blocks before β·lp.
        if self._subset_mask is not None:
            lp = np.asarray(f.evaluate_lpmatrix(x))
            masked = self._apply_subset_mask(lp, ranges, scale)
            eta = masked @ beta
        else:
            if scale == "deviation":
                raise ValueError(
                    "scale='deviation' is only meaningful on subset views — "
                    "use gam[[<predictors>]].predict(X, scale='deviation')."
                )
            # Native predict_response computes η itself, so calling
            # f.predict first would evaluate it twice; it also keeps the
            # native inverse-link conventions exact.
            if scale == "response":
                return np.asarray(f.predict_response(x))
            eta = np.asarray(f.predict(x))

        if scale in ("link", "deviation"):
            return eta
        # Subset path: apply the same inverse link manually.
        link = (self.link or "identity").lower()
        if link == "log":
            return np.exp(eta)
        if link == "logit":
            return 1.0 / (1.0 + np.exp(-eta))
        if link == "inverse":
            return 1.0 / eta
        return eta  # identity

    def _apply_subset_mask(
        self,
        lp: np.ndarray,
        ranges: Sequence[tuple[int, int]],
        scale: str,
    ) -> np.ndarray:
        """Zero out columns belonging to terms NOT in ``self._subset_mask``.

        Intercept (column 0) is kept iff ``"__constant__" in self._subset_mask``,
        OR if ``scale != "deviation"`` and no intercept directive was given.
        On ``scale='deviation'`` the intercept is dropped, leaving the pure
        marginal effect of the selected terms.

        Parametric terms get a baseline substitution rather than a hard zero
        on the link scale: the masked column is filled with the training-time
        column mean so that the prediction includes
        ``β_param · mean(x_param_train)``, matching the contribution the
        full-model fit assumed. On ``scale='deviation'`` (pure marginal
        effect mode) we keep the hard zero — deviation explicitly wants to
        strip everything except the selected terms.
        """
        mask = self._subset_mask  # type: ignore[union-attr]
        preds = self.term_names()
        out = lp.copy()
        intercept_selected = self.INTERCEPT in mask
        if scale == "deviation" or not intercept_selected:
            out[:, 0] = 0.0
        param_means = getattr(self, "_parametric_training_means", None) or {}
        for term_idx, (start, end) in enumerate(ranges):
            user_name = preds[term_idx] if term_idx < len(preds) else f"term_{term_idx}"
            if user_name in mask:
                continue
            # Masked-out term. Parametric terms get a training-mean
            # substitution on the link scale; everything else zeros.
            if scale != "deviation" and term_idx in param_means:
                out[:, start:end] = param_means[term_idx]
            else:
                out[:, start:end] = 0.0
        return out

    @checks_options(predict_ci_rule)
    def predict_ci(
        self,
        X: ArrayLike,
        alpha: Optional[float] = None,
        n_samples: int = 1000,
        predictor: Optional[str] = None,
        seed: int = 42,
        *,
        level: float = 0.95,
        scale: str = "response",
    ) -> tuple[np.ndarray, ...]:
        """Pointwise CI for predictions. Drop-in for v0.x.

        Default returns ``(mean, lo, hi)``; legacy ``alpha=`` returns
        ``(lo, hi)`` with a ``DeprecationWarning``. Computed via gamrs's
        cached vcov + Wald formula (closed-form, not posterior sampling
        — passing ``n_samples`` / ``seed`` / ``predictor``, which would
        have no effect, raises ``ValueError``).
        """
        f = self._require_fitted()
        if scale not in ("response", "link", "deviation"):
            raise ValueError(
                f"scale must be 'response', 'link', or 'deviation', got {scale!r}"
            )
        if scale == "deviation" and self._subset_mask is None:
            raise ValueError(
                "scale='deviation' is only meaningful on subset views — "
                "create one with gam[[\"predictor\"]] first, then call "
                "predict_ci(..., scale='deviation') on the view."
            )

        deprecated = alpha is not None
        if deprecated:
            warnings.warn(
                "predict_ci(alpha=...) is deprecated; use predict_ci(level=1-alpha) "
                "and unpack the new (mean, lo, hi) return.",
                DeprecationWarning,
                stacklevel=2,
            )
            effective_level = 1.0 - float(alpha)
        else:
            if not 0.0 < level < 1.0:
                raise ValueError(f"level must be in (0, 1), got {level}")
            effective_level = float(level)

        # Subset views are η-component summaries; response-scale CIs don't
        # have a coherent definition on them. Reject early with guidance.
        if self._subset_mask is not None and scale == "response":
            raise ValueError(
                "predict_ci(scale='response') is only defined for full-model "
                "views. On a subset view (gam[[...]]), the prediction is an "
                "η-component of a single smooth's contribution — use "
                "scale='link' (with intercept) or scale='deviation' (without)."
            )

        x = self._coerce_predict_X(X)

        # Subset view: native predict_ci can't apply the term mask, so
        # compute Wald CI from the masked lpmatrix here (same math as
        # partial_effect's CI branch).
        if self._subset_mask is not None:
            lp = np.asarray(f.evaluate_lpmatrix(x))
            ranges = f.term_col_ranges()
            masked = self._apply_subset_mask(lp, ranges, scale=scale)
            vcov = np.asarray(f.vcov())
            var_eta = np.einsum("ij,jk,ik->i", masked, vcov, masked)
            beta = np.asarray(f.beta)
            mean = masked @ beta
            z = _normal_quantile(0.5 + 0.5 * effective_level)
            sd = np.sqrt(np.maximum(var_eta, 0.0))
            lo, hi = mean - z * sd, mean + z * sd
            if deprecated:
                return np.asarray(lo), np.asarray(hi)
            return np.asarray(mean), np.asarray(lo), np.asarray(hi)

        # Full-model path — let the native CI do the work.
        scale_arg = "link" if scale == "link" else "response"
        mean, lo, hi = f.predict_ci(x, effective_level, scale_arg)
        if deprecated:
            return np.asarray(lo), np.asarray(hi)
        return np.asarray(mean), np.asarray(lo), np.asarray(hi)

    @checks_options(predict_diff_rule)
    def predict_diff(
        self,
        from_X: ArrayLike,
        to_X: ArrayLike,
        level: Optional[float] = None,
        broadcast: str = "none",
        n_samples: int = 1000,
        seed: int = 42,
    ) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Δ = predict(to_X) − predict(from_X) on η scale. Drop-in for v0.x.

        ``level=None`` → bare ndarray; float → (diff, lo, hi) triple.
        ``broadcast`` ∈ {none, from, to}. Non-identity-link raises
        ``NotImplementedError`` (matches v0.x)."""
        f = self._require_fitted()
        if (self.link or "identity").lower() not in ("identity", ""):
            raise NotImplementedError(
                f"predict_diff is only implemented for identity-link models "
                f"(this model uses link={self.link!r}). For non-identity links "
                "sample posteriors at to_X and from_X separately and take the "
                "response-scale difference per draw."
            )
        if broadcast not in ("none", "from", "to"):
            raise ValueError(
                f"broadcast must be 'none', 'from', or 'to', got {broadcast!r}"
            )

        from_arr = self._coerce_predict_X(from_X)
        to_arr = self._coerce_predict_X(to_X)
        if broadcast == "none":
            if from_arr.shape[0] != to_arr.shape[0]:
                raise ValueError(
                    f"broadcast='none' requires equal row counts, got "
                    f"from_X={from_arr.shape[0]} rows and to_X={to_arr.shape[0]} rows"
                )
        elif broadcast == "from":
            if from_arr.shape[0] != 1:
                raise ValueError(
                    f"broadcast='from' requires from_X to have exactly 1 row, "
                    f"got {from_arr.shape[0]}"
                )
        else:  # "to"
            if to_arr.shape[0] != 1:
                raise ValueError(
                    f"broadcast='to' requires to_X to have exactly 1 row, "
                    f"got {to_arr.shape[0]}"
                )

        if level is None:
            # Bare diff — call gamrs's predict and subtract.
            eta_to = np.asarray(f.predict(to_arr))
            eta_from = np.asarray(f.predict(from_arr))
            if eta_to.shape != eta_from.shape:
                # Broadcast manually.
                if eta_from.shape == (1,):
                    return eta_to - eta_from[0]
                return eta_to[0] - eta_from
            return eta_to - eta_from

        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")
        diff, lo, hi = f.predict_diff(to_arr, from_arr, float(level))
        return np.asarray(diff), np.asarray(lo), np.asarray(hi)

    def get_posterior_samples(
        self, X: ArrayLike, n_samples: int = 1000, seed: int = 42
    ) -> np.ndarray:
        """Draw `n_samples` posterior η predictions at X.

        β draws ~ N(β̂, vcov) → η_s = lp · β_s for each draw. Returns shape
        ``(n_samples, n_rows)``. Use for posterior intervals on derived
        quantities, calibrated uncertainty propagation, etc.
        """
        f = self._require_fitted()
        x = self._coerce_predict_X(X)
        lp = np.asarray(f.evaluate_lpmatrix(x))
        beta = np.asarray(f.beta)
        vcov = np.asarray(f.vcov())
        rng = np.random.default_rng(seed)
        beta_samples = rng.multivariate_normal(beta, vcov, size=int(n_samples))
        return beta_samples @ lp.T  # (n_samples, n_rows)

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Return ``(n, 2)`` probability matrix for binomial; ``(n, R)``
        for ocat (one column per ordered category).
        """
        if self.family in ("binomial", "bernoulli"):
            p = self.predict(X, scale="response")
            return np.column_stack([1.0 - p, p])
        if self.family == "ocat":
            # ocat: native predict_response returns η (length n), not the
            # per-category probabilities. Compute the (n, R) probability
            # matrix from η + the converged θ thresholds (`shape_params_`)
            # via mgcv's `P(Y=k) = F(α_k - η) - F(α_{k-1} - η)` mapping.
            f = self._require_fitted()
            x = self._coerce_predict_X(X)
            r = int(self.r)
            eta = np.asarray(f.predict(x), dtype=float)
            theta = np.asarray(f.shape_params, dtype=float)
            if theta.size != r - 2:
                raise RuntimeError(
                    f"ocat shape_params length {theta.size} doesn't match "
                    f"R-2 = {r - 2}; model may not be a fitted ocat."
                )
            return _ocat_prob(eta, theta, r)
        raise NotImplementedError(
            f"predict_proba() is not wired for family={self.family!r}."
        )

    def partial_effect(
        self,
        predictor: str,
        grid_n: int = 100,
        level: Optional[float] = 0.95,
    ) -> Any:
        """Marginal effect of one smooth on a grid.

        Returns a pandas DataFrame with columns ``['x', 'mean']`` (and
        ``['lo', 'hi']`` if ``level`` is given). The grid spans the
        training range of the requested predictor; other predictors are
        held at their training medians. The mean is on the η scale
        (the subset view drops the intercept, matching ``scale='deviation'``).
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "partial_effect() needs pandas; install with `pip install pandas`."
            ) from exc
        self._require_fitted()
        if predictor not in (self._effective_predictors or []):
            raise KeyError(
                f"unknown predictor {predictor!r}; known: {self._effective_predictors!r}"
            )
        if self.X is None:
            raise RuntimeError(
                "partial_effect needs the training X to span the grid + median "
                "other predictors; not retained on this Gam (e.g. after a "
                "deserialize). Refit and retry."
            )

        col_idx = self._effective_predictors.index(predictor)  # type: ignore[union-attr]
        x_col = self.X[:, col_idx]
        x_grid = np.linspace(float(np.min(x_col)), float(np.max(x_col)), int(grid_n))
        # Build a (grid_n, n_features) X with the grid in `col_idx` and the
        # training median in every other column.
        medians = np.median(self.X, axis=0)
        X_grid = np.tile(medians, (int(grid_n), 1))
        X_grid[:, col_idx] = x_grid

        view = self[[predictor]]
        mean = view.predict(X_grid, scale="deviation")

        if level is None:
            return pd.DataFrame({"x": x_grid, "mean": mean})

        if not 0.0 < level < 1.0:
            raise ValueError(f"level must be in (0, 1), got {level}")

        # CI via Wald on the masked lpmatrix: var(η_subset) =
        # (lp_masked · vcov · lp_masked.T).diag()
        f = self._fitted
        lp = np.asarray(f.evaluate_lpmatrix(X_grid))
        ranges = f.term_col_ranges()
        masked = view._apply_subset_mask(lp, ranges, scale="deviation")
        vcov = np.asarray(f.vcov())
        # diagonal of lp_masked · vcov · lp_masked.T, vectorised
        var_eta = np.einsum("ij,jk,ik->i", masked, vcov, masked)
        z = _normal_quantile(0.5 + 0.5 * level)
        sd = np.sqrt(np.maximum(var_eta, 0.0))
        return pd.DataFrame(
            {"x": x_grid, "mean": mean, "lo": mean - z * sd, "hi": mean + z * sd}
        )

    def plot(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "plot() is not yet wired in gamrs. Use mgcv_rust.Gam.plot() or "
            "build a matplotlib figure from partial_effect data."
        )

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Sklearn-style score: R² for regression families, accuracy for
        binomial.
        """
        y_arr = to_1d_array(y, name="y")
        if self.family in ("binomial", "bernoulli"):
            p = self.predict(X, scale="response")
            pred_label = (p > 0.5).astype(float)
            return float(np.mean(pred_label == y_arr))
        # Regression: R² = 1 - SS_res / SS_tot
        yhat = self.predict(X, scale="response")
        ss_res = float(np.sum((y_arr - yhat) ** 2))
        y_mean = float(np.mean(y_arr))
        ss_tot = float(np.sum((y_arr - y_mean) ** 2))
        if ss_tot == 0.0:
            return 0.0
        return 1.0 - ss_res / ss_tot

    def __getitem__(self, predictors: Union[str, Iterable[str]]) -> "Gam":
        """Subset view — `gam[["x0"]]` returns a view that predicts using
        only the named terms. Other terms' contributions are masked to
        zero before β·lp; use ``scale='deviation'`` to also drop the
        intercept and get the pure marginal effect.

        Pass ``gamrs.Gam.INTERCEPT`` (``"__constant__"``) to include the
        intercept explicitly. Single string is shorthand for a one-element
        iterable.
        """
        import copy
        self._require_fitted()
        if isinstance(predictors, str):
            requested = [predictors]
        else:
            requested = list(predictors)
        known = set(self.term_names()) | {self.INTERCEPT}
        for name in requested:
            if name not in known:
                raise KeyError(
                    f"unknown predictor {name!r}; known: {sorted(known)}"
                )
        view = copy.copy(self)
        view._subset_mask = set(requested)
        return view
