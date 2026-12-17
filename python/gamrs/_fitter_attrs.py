"""Fitted-state reporting for :class:`gamrs.Gam`: the sklearn-style
attributes, the v0.x getters, ``summary()`` and the fit-time warnings about
non-convergence and aliased coefficients."""

from __future__ import annotations

import warnings
from typing import Any, Optional, Sequence, Union

import numpy as np

from ._fitter_terms import ArrayLike
from ._low_level import CrStableTerm, ParametricTerm, ReTerm, ScTerm, TeScTerm, TeTerm, Term, TpsTerm
from ._stubs import GamSummary


# mgcv `tw(a = 1.01, b = 1.99)`: p = a + (b − a)·logistic(θ).
TWEEDIE_P_MIN, TWEEDIE_P_MAX = 1.01, 1.99
# (native family, number of shape params or None for any) → mgcv `getTheta(TRUE)` from shape_params_.
# A fixed-p Tweedie has one shape param (log φ) and no θ, as mgcv's Tweedie(p).
THETA_FROM_SHAPE_PARAMS = {
    ("negbin", 1): lambda sp: float(np.exp(sp[0])),
    ("tdist", 2): lambda sp: np.array([3.0 + np.exp(sp[1]), np.exp(sp[0] / 2)]),
    ("tweedie", 2): lambda sp: float(
        TWEEDIE_P_MIN + (TWEEDIE_P_MAX - TWEEDIE_P_MIN) / (1.0 + np.exp(-sp[1]))
    ),
    # Any number of categories: R − 2 log gaps.
    ("ocat", None): lambda sp: np.concatenate([[-1.0], -1.0 + np.cumsum(np.exp(sp))]),
}


class GamAttributes:
    """Fitted attributes and reporting of :class:`gamrs.Gam`."""

    def _warn_if_aliased(self, term_objs: list[Term], x_2d: np.ndarray) -> None:
        """Name the coefficients a rank-deficient design could not identify.

        Two identical tags, or two counts that always sum to a constant (and so
        reproduce the intercept), leave a coefficient the data cannot pin down.
        The native fit zeroes the latest such coefficient, as mgcv does, rather
        than failing in Cholesky; this says which one, and what it duplicates.
        """
        aliased = list(self._fitted.aliased_coefficients)
        self.aliased_ = self._coefficient_labels(term_objs, aliased)
        if not aliased:
            return
        labels = self._coefficient_labels(term_objs, range(len(self._fitted.beta)))
        lp = np.asarray(self._fitted.evaluate_lpmatrix(x_2d))
        if self.sample_weight is not None:
            lp = lp * np.sqrt(np.clip(self.sample_weight, 0.0, None))[:, None]
        kept = [i for i in range(lp.shape[1]) if i not in aliased]
        parts = []
        for i, label in zip(aliased, self.aliased_):
            if not np.any(lp[:, i]):
                parts.append(f"{label} (identically zero)")
                continue
            coef = np.linalg.lstsq(lp[:, kept], lp[:, i], rcond=None)[0]
            share = np.abs(coef) * np.linalg.norm(lp[:, kept], axis=0)
            used = [kept[j] for j in np.flatnonzero(share > 1e-6 * np.linalg.norm(lp[:, i]))]
            partners = list(dict.fromkeys(labels[j].split("[")[0] for j in used))
            parts.append(f"{label} (determined by {', '.join(partners) or 'the rest'})")
        warnings.warn(
            f"the design is rank deficient (rank {self.rank_} of {len(self._fitted.beta)}): "
            f"{'; '.join(parts)} cannot be separated from the rest of the model and is fitted "
            "as exactly 0, as mgcv does. Available on `aliased_`.",
            UserWarning,
            stacklevel=3,
        )

    def _coefficient_labels(self, term_objs: list[Term], idx: Sequence[int]) -> list[str]:
        names = list(self._effective_predictors or [])

        def col_name(c):
            return names[c] if isinstance(c, int) and c < len(names) else str(c)

        labels = ["(Intercept)"]
        for t, (start, end) in zip(term_objs, self._fitted.term_col_ranges()):
            cols = getattr(t, "cols", None) or (getattr(t, "col", None),)
            inner = ",".join(col_name(c) for c in cols)
            by = getattr(t, "by", None)
            if isinstance(t, ParametricTerm):
                labels.append(inner)
            else:
                label = f"s({inner})" + ("" if by is None else f":{col_name(by)}")
                labels.extend(f"{label}[{i}]" for i in range(1, end - start + 1))
        return [labels[i] if i < len(labels) else f"coef[{i}]" for i in idx]

    def _warn_if_not_converged(self) -> None:
        """Say so when the outer optimiser did not reach its gradient
        tolerance, instead of leaving it on an attribute nobody reads.

        The outer Newton used to raise on exhausting its iteration budget,
        which discarded a fit that was usually converged for every practical
        purpose. It now returns the estimate, as mgcv does — `gam.fit3.r:1656`
        warns "Iteration limit reached without full convergence - check
        carefully" and carries on. This is that warning: the same information,
        on the same terms, without throwing away the work.
        """
        fitted = self._fitted
        if fitted is None or getattr(fitted, "converged", True):
            return
        reason = getattr(fitted, "stop_reason", None) or "stopped"
        warnings.warn(
            f"the smoothing-parameter search ended ({reason}) after "
            f"{getattr(fitted, 'n_iters', 'the maximum')} iterations where the REML "
            "could still fall; the fit is returned as it stands (mgcv warns in the "
            "same situation rather than failing). Check `stop_reason_` and "
            "`outer_grad_norm_`, and treat lambda_ / edf on any near-flat term as a "
            "stopping point rather than an estimate.",
            UserWarning,
            stacklevel=3,
        )

    # --------------------- sklearn-style fitted attrs ------------------ #

    @property
    def coef_(self) -> np.ndarray:
        return np.asarray(self._require_fitted().beta)

    @property
    def intercept_(self) -> float:
        return float(self._require_fitted().beta[0])

    @property
    def intercept_response_(self) -> float:
        # Apply the link's inverse to the intercept. Identity = identity.
        eta = float(self._require_fitted().beta[0])
        link = (self.link or "identity").lower()
        if link == "log":
            return float(np.exp(eta))
        if link == "logit":
            return float(1.0 / (1.0 + np.exp(-eta)))
        return eta  # identity (or unknown link → η as fallback)

    @property
    def vcov_(self) -> np.ndarray:
        return np.asarray(self._require_fitted().vcov())

    @property
    def rank_(self) -> int:
        """Number of identifiable coefficients; ``len(coef_)`` unless the
        design is rank deficient (see ``aliased_``)."""
        f = self._require_fitted()
        return len(f.beta) - len(f.aliased_coefficients)

    @property
    def scale_(self) -> float:
        return float(self._require_fitted().scale)

    @property
    def edf_total_(self) -> float:
        return float(self._require_fitted().edf_total)

    @property
    def edf_(self) -> np.ndarray:
        """Per-smooth EDF. Multi-smooth fits return one entry per term;
        single-smooth returns length-1 (matches v0.x's per-smooth shape)."""
        return np.asarray(self._require_fitted().edf_per_term)

    @property
    def lambda_(self) -> np.ndarray:
        # `lambda` is a Python keyword — fetch via getattr to access the
        # native PyO3 getter of the same name.
        return np.asarray(getattr(self._require_fitted(), "lambda"))

    @property
    def rho_(self) -> Union[float, np.ndarray]:
        """Fitted log smoothing parameters. Length-1 for single-smooth
        fits (returned as a float for v0.x compatibility); multi-smooth
        fits return the full ndarray."""
        rho = np.asarray(self._require_fitted().rho)
        if rho.shape == (1,):
            return float(rho[0])
        return rho

    @property
    def converged_(self) -> Optional[bool]:
        return bool(self._require_fitted().converged)

    @property
    def stop_reason_(self) -> Optional[str]:
        """Why the smoothing-parameter search stopped, in mgcv's words:
        ``"full convergence"``, ``"step failed"`` or ``"iteration limit
        reached"``. ``None`` on a loaded model, which does not keep it."""
        return self._require_fitted().stop_reason

    @property
    def outer_grad_norm_(self) -> Optional[float]:
        """Largest |∂REML/∂θ| where the search stopped, on the REML
        score's own scale. ``None`` on a loaded model."""
        return self._require_fitted().outer_grad_norm

    @property
    def n_iters_(self) -> int:
        return int(self._require_fitted().n_iters)

    @property
    def n_outer_iter_(self) -> Optional[int]:
        """v0.x alias for ``n_iters_``."""
        return self.n_iters_

    @property
    def reml_value_(self) -> float:
        return float(self._require_fitted().reml_value)

    @property
    def fit_stats_(self) -> dict:
        """Diagnostic counters captured during the fit.

        Keys: ``outer_iterations``, ``line_search_trials``,
        ``no_refresh_attempts``, ``no_refresh_hits``,
        ``inner_pirls_calls``, ``inner_pirls_iterations_total``,
        ``pirls_iters_per_call``, ``no_refresh_hit_rate``.
        """
        return dict(self._require_fitted().fit_stats)

    @property
    def feature_names_in_(self) -> np.ndarray:
        return np.array(self._effective_predictors or [])

    @property
    def n_features_in_(self) -> int:
        return len(self._effective_predictors or [])

    @property
    def k_(self) -> np.ndarray:
        """Per-smooth k vector. Length = number of terms."""
        if self._k_used is None:
            return np.array([], dtype=int)
        if isinstance(self._k_used, int):
            return np.array([self._k_used], dtype=int)
        return np.array(self._k_used, dtype=int)

    @property
    def bs_(self) -> np.ndarray:
        """Per-smooth basis kind. Length = number of terms."""
        if self.terms is not None:
            return np.array(
                [
                    "te" if isinstance(t, TeTerm) else
                    "te_sc" if isinstance(t, TeScTerm) else
                    "sc" if isinstance(t, ScTerm) else
                    "re" if isinstance(t, ReTerm) else
                    "tp" if isinstance(t, TpsTerm) else
                    "cr_stable" if isinstance(t, CrStableTerm) else "cr"
                    for t in self.terms
                ],
                dtype=object,
            )
        if self._effective_predictors is None:
            return np.array([self.design], dtype=object)
        return np.array(
            [self.predictor_basis_map.get(p, self.design) for p in self.term_names()],
            dtype=object,
        )

    @property
    def auto_k_trace_(self) -> Any:
        """Per-(iteration, predictor) trace of the auto-k loop.

        Returns a pandas DataFrame with columns
        ``['iteration', 'predictor', 'k', 'k_prime', 'edf', 'k_index',
        'grew']`` (one row per term per iteration); ``k_prime``, ``edf`` and
        ``k_index`` are mgcv ``k.check``'s columns. Empty when ``auto_k=False`` or no
        CR smooths were grown. Use to diagnose runaway / no-growth
        regimes when tuning ``k_index_margin`` /
        ``knots_increase_ratio`` / ``max_k_auto``.
        """
        if not self._auto_k_trace:
            return []
        try:
            import pandas as pd
        except ImportError:
            return list(self._auto_k_trace)
        return pd.DataFrame(self._auto_k_trace)

    @property
    def ocat_theta_(self) -> np.ndarray:
        """Converged log-gap thresholds for ocat (mgcv ``getTheta(FALSE)``).
        ``theta_`` gives the cut points themselves."""
        if self.family != "ocat":
            raise AttributeError("ocat_theta_ is only available for family='ocat'")
        return np.asarray(self._require_fitted().shape_params)

    @property
    def theta_(self) -> Union[float, np.ndarray]:
        """What mgcv's ``family$getTheta(TRUE)`` returns for the fitted family:
        nb → θ; ocat → the cut points ``[-1, α₂, …, α_{R-1}]``; scat → ``[ν, σ]``;
        tw → p (only when p is estimated)."""
        sp = np.asarray(self._require_fitted().shape_params)
        to_theta = THETA_FROM_SHAPE_PARAMS.get(
            (self._gamrs_family, len(sp)), THETA_FROM_SHAPE_PARAMS.get((self._gamrs_family, None))
        )
        if to_theta is None:
            raise AttributeError(
                f"theta_ is not defined for family={self.family!r} (mgcv has no estimated "
                "theta for it); its raw shape parameters, if any, are in shape_params_"
            )
        return to_theta(sp)

    @property
    def shape_params_(self) -> np.ndarray:
        """Family-specific fitted shape parameters. Empty for fixed-shape
        families (Gaussian, Bernoulli, Poisson, etc.). Per family: ocat →
        log-gap θ; scat → [log σ², log(ν − 3)], so ν = 3 + exp(θ[1]);
        negbin → [log θ].
        """
        return np.asarray(self._require_fitted().shape_params)

    # ----------------------- Methods that match v0.x ----------------- #

    def get_lambdas(self) -> np.ndarray:
        return self.lambda_

    def get_coefficients(self) -> np.ndarray:
        return self.coef_

    def get_vcov(self) -> np.ndarray:
        return self.vcov_

    def get_design_matrix(self) -> np.ndarray:
        """Lpmatrix for the training X. ``(n_train, p)`` ndarray with
        column 0 = intercept and columns 1..p = per-term blocks.
        See :meth:`get_term_indices` for column ranges per term."""
        f = self._require_fitted()
        if self.X is None:
            raise RuntimeError(
                "Training X wasn't retained on this instance (subset view "
                "or deserialized model). Call evaluate_lpmatrix(X) with "
                "your X instead."
            )
        return np.asarray(f.evaluate_lpmatrix(self.X))

    def evaluate_lpmatrix(self, X: ArrayLike) -> np.ndarray:
        """Build the design matrix at new X. ``(n_new, p)`` ndarray with
        column 0 = intercept and columns 1..p = per-term blocks. Useful
        for custom posterior sampling, partial predictions, or plugging
        into downstream uncertainty pipelines."""
        f = self._require_fitted()
        x = self._coerce_predict_X(X)
        return np.asarray(f.evaluate_lpmatrix(x))

    def get_term_indices(self) -> list[tuple[str, int, int]]:
        """Per-term column ranges into the lpmatrix.

        Returns a list of ``(predictor_name, first, last_inclusive)``
        tuples in predictor order. ``first`` / ``last`` are 0-based
        indices into the ``(n, p)`` lpmatrix returned by
        :meth:`evaluate_lpmatrix`. The intercept (column 0) is NOT
        included — it sits at index 0 of every lpmatrix.
        """
        f = self._require_fitted()
        ranges = f.term_col_ranges()
        names = self.term_names() or [f"term_{i}" for i in range(len(ranges))]
        return [
            (names[i] if i < len(names) else f"term_{i}", start, end - 1)
            for i, (start, end) in enumerate(ranges)
        ]

    def _smooth_terms_for(self, n: int) -> list[tuple[str, int, int]]:
        """(name, k, number of penalties) per smooth term, matching the
        ``n`` entries of ``edf_``. A loaded model does not carry its term
        list, so it falls back to the term names with one penalty each."""
        terms = getattr(self, "_smooth_terms", None)
        if terms is not None and len(terms) == n:
            return terms
        names = self.term_names()
        names = names if len(names) == n else [f"term_{i}" for i in range(n)]
        ks = list(self.k_) if len(self.k_) == n else [0] * n
        return [(name, k, 1) for name, k in zip(names, ks)]

    def _lambda_by_term(self, terms: list[tuple[str, int, int]]) -> list:
        """`lambda_` split by term: a float for a term with one penalty, a
        tuple for a tensor or a ``select`` term."""
        lam = [float(v) for v in self.lambda_]
        if sum(c for _, _, c in terms) != len(lam):
            return [None] * len(terms)
        out, i = [], 0
        for _, _, c in terms:
            out.append(lam[i] if c == 1 else tuple(lam[i:i + c]))
            i += c
        return out

    def get_edf_df(self) -> Any:
        """Per-term EDF as a pandas DataFrame with columns
        ``['predictor', 'edf']``. Sum (plus intercept dof=1) ≈ edf_total."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "get_edf_df() needs pandas; install with `pip install pandas`."
            ) from exc
        edf = self.edf_
        names = [name for name, _, _ in self._smooth_terms_for(len(edf))]
        return pd.DataFrame({"predictor": names, "edf": edf})

    def summary(self) -> GamSummary:
        """Compact mgcv-style fit summary. Returns a :class:`GamSummary`
        with the per-smooth table and top-level fit metadata. ``repr()``
        formats it in a mgcv-style block. Gaussian fits also populate
        ``scale``, ``deviance``, and adjusted ``r_squared``.
        """
        f = self._require_fitted()
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "summary() requires pandas. pip install pandas"
            ) from exc

        edf = self.edf_
        terms = self._smooth_terms_for(len(edf))
        smooths_df = pd.DataFrame(
            {
                "predictor": [name for name, _, _ in terms],
                "k": [k for _, k, _ in terms],
                "edf": list(edf),
                "lambda": self._lambda_by_term(terms),
            }
        )

        # Gaussian-only fit metrics, computed from fitted μ at training X.
        scale = float("nan")
        deviance = float("nan")
        r_sq = float("nan")
        if self.family == "gaussian" and self.X is not None and self.y is not None:
            x_train = np.ascontiguousarray(self.X, dtype=np.float64)
            fitted = np.asarray(f.predict_response(x_train), dtype=float)
            resid = self.y - fitted
            deviance = float(np.sum(resid ** 2))
            total_edf = float(self.edf_.sum()) + 1.0  # +1 for intercept
            dof = max(len(self.y) - total_edf, 1.0)
            scale = deviance / dof
            ss_tot = float(np.sum((self.y - self.y.mean()) ** 2))
            if ss_tot > 0:
                r_sq = 1.0 - (deviance / ss_tot) * ((len(self.y) - 1.0) / dof)

        return GamSummary(
            family=self.family,
            link=self.link,
            n_obs=int(f.n),
            intercept=float(self.intercept_),
            intercept_response=float(self.intercept_response_),
            smooths=smooths_df,
            scale=scale,
            deviance=deviance,
            r_squared=r_sq,
            edf_total=float(f.edf_total),
            converged=bool(f.converged),
            n_iters=int(f.n_iters),
        )
