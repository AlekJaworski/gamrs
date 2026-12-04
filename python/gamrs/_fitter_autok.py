"""The ``auto_k`` loop of :class:`gamrs.Gam`: refit while mgcv ``k.check``
says a CR smooth's basis is too small."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from . import _gamrs_native
from ._fitter_terms import cap_k_at_distinct_values
from ._low_level import CrStableTerm, CrTerm, ParametricTerm, Term


# auto_k grows a smooth only while its edf exceeds this share of k.check's k'
# (the coefficient count): mgcv reads a low k-index as a too-small basis
# "especially if the reported edf is close to k'".
AUTO_K_EDF_FRACTION = 0.8
# ...and stops growing it once a growth step lifts its k-index by less than this.
AUTO_K_MIN_INDEX_GAIN = 0.01


class GamAutoK:
    """The ``auto_k`` refit loop of :class:`gamrs.Gam`."""

    @staticmethod
    def _k_index(x_col: np.ndarray, resid: np.ndarray) -> float:
        """mgcv `k.check`'s k-index of a 1-D smooth: order the residuals by
        `x_col` and form

            k_index = mean((r_(i+1) − r_(i))²) / 2 / mean(r²)

        It is near 1 when the residuals carry no pattern along x, and below 1
        when neighbours along x are more alike than chance: the basis is too
        small. k.check also subsamples 5000 rows at random and reports a
        shuffle-test p-value; gamrs uses every row and computes no p-value,
        so the index is deterministic. Returns 1.0 when the residuals are
        ≈ 0 (perfect fit).
        """
        n = int(resid.size)
        if n < 2:
            return 1.0
        ms_r = float(np.mean(resid ** 2))
        if ms_r < 1e-12:
            return 1.0
        order = np.argsort(x_col, kind="stable")
        return float(np.mean(np.diff(resid[order]) ** 2) / 2.0 / ms_r)

    def k_check_residuals(self, x_2d: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        """The residuals mgcv's `k.check` reads: `residuals.gam`'s default,
        deviance residuals. ocat and elf have no ported `dev.resids` and
        keep the link-scale `y − η`."""
        if self._gamrs_family in ("ocat", "elf"):
            return y_arr - np.asarray(self._fitted.predict(x_2d), dtype=float)
        weights = self.sample_weight
        return np.asarray(_gamrs_native.deviance_residuals(
            self._gamrs_family,
            np.ascontiguousarray(y_arr, dtype=float),
            np.asarray(self._fitted.predict_response(x_2d), dtype=float),
            weights=None if weights is None else np.asarray(weights, dtype=float),
            shape_params=list(self._fitted.shape_params),
            theta=self.negbin_theta,
            tweedie_p=self.tweedie_p,
        ))

    def k_check_bookkeeping(self, term_objs: list[Term]) -> tuple[list, list]:
        """k.check's `k'` (the term's coefficient count) and `edf` (the sum
        of its coefficients' edf) per term; None for a parametric term."""
        f = self._fitted
        ranges = iter(f.term_col_ranges())
        edfs = iter(np.asarray(f.edf_per_term, dtype=float))
        k_prime: list = []
        edf: list = []
        for t in term_objs:
            start, end = next(ranges)
            parametric = isinstance(t, ParametricTerm)
            k_prime.append(None if parametric else int(end - start))
            edf.append(None if parametric else float(next(edfs)))
        return k_prime, edf

    def _auto_fit_k(
        self,
        x_2d: np.ndarray,
        y_arr: np.ndarray,
        term_objs: list[Term],
    ) -> None:
        """Iteratively refit, growing `k` for any CR smooth whose mgcv
        `k.check` index says it is under-fitted.

        Per non-frozen CR term j, each iteration:
        1. Compute k.check's k-index of the deviance residuals (see
           `_k_index`, `k_check_residuals`).
        2. Grow `k_j ← ceil(k_j · knots_increase_ratio)`, capped at
           `min(n_unique(x_j) − k_cap_offset, max_k_auto)`, when
           `k_index < 1 − k_index_margin` AND `edf > AUTO_K_EDF_FRACTION · k'`.
           That is mgcv's reading of k.check (`?k.check`, `?choose.k`): a low
           index points at k "especially if the reported edf is close to k'";
           with edf well under k' a larger basis is "unlikely to be very
           worthwhile". The index alone is not enough: deviance residuals of
           a count fit have a nonzero mean, which holds the index under 0.95
           at any k.
        3. A term whose last growth raised its index by less than
           `AUTO_K_MIN_INDEX_GAIN` grows no further: the bigger basis did not
           take up the pattern.

        Stops when no term grew, every term hit its cap, or
        `auto_k_max_iter` iterations have run.

        ReTerm / TeTerm and any term whose user-name is in
        `term_k_mapping` are treated as frozen — k-index still recorded
        in the trace for diagnostics, never grown.
        """
        preds = self._effective_predictors or []
        names = self.term_names()
        # Per-CR-term cap: the same distinct-value rule as the predictors path,
        # then held under max_k_auto.
        caps: list[int] = []
        for t in term_objs:
            if isinstance(t, (CrTerm, CrStableTerm)):
                col = t.col if isinstance(t.col, int) else preds.index(t.col)
                n_unique = int(np.unique(x_2d[:, col]).size)
                caps.append(min(
                    cap_k_at_distinct_values(n_unique, self.min_k, self.k_cap_offset),
                    self.max_k_auto,
                ))
            else:
                caps.append(0)  # frozen (re / te) — never grown

        threshold = 1.0 - self.k_index_margin
        self._auto_k_trace = []
        current: list[Term] = list(term_objs)
        grown_from: dict[int, float] = {}  # term → its index before its last growth
        stalled: set[int] = set()
        for iteration in range(self.auto_k_max_iter):
            self._single_fit(x_2d, y_arr, current)
            resid = self.k_check_residuals(x_2d, y_arr)
            k_prime, edf = self.k_check_bookkeeping(current)

            grew = False
            all_capped = True
            for j, t in enumerate(current):
                user_name = names[j] if j < len(names) else f"term_{j}"
                frozen = (
                    not isinstance(t, (CrTerm, CrStableTerm))
                    or user_name in self.term_k_mapping
                )
                if not isinstance(t, (CrTerm, CrStableTerm)):
                    continue  # k_index not meaningful for re / te bases
                col = t.col if isinstance(t.col, int) else preds.index(t.col)
                k_idx = self._k_index(x_2d[:, col], resid)
                k_before = t.k
                term_grew = False
                if j in grown_from and k_idx - grown_from.pop(j) < AUTO_K_MIN_INDEX_GAIN:
                    stalled.add(j)
                under_fitted = (
                    k_idx < threshold and edf[j] > AUTO_K_EDF_FRACTION * k_prime[j]
                )
                if not frozen and j not in stalled and under_fitted:
                    new_k = math.ceil(k_before * self.knots_increase_ratio)
                    capped_k = min(new_k, caps[j])
                    if capped_k > k_before:
                        current[j] = dataclasses.replace(t, k=int(capped_k))
                        grown_from[j] = k_idx
                        term_grew = True
                        grew = True
                if not frozen and t.k < caps[j]:
                    all_capped = False
                self._auto_k_trace.append({
                    "iteration": iteration,
                    "predictor": user_name,
                    "k": k_before,
                    "k_prime": k_prime[j],
                    "edf": edf[j],
                    "k_index": k_idx,
                    "grew": term_grew,
                })

            self._auto_k_iterations = iteration + 1
            if not grew or all_capped:
                break
