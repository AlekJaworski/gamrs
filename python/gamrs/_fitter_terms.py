"""Term construction for :class:`gamrs.Gam`: resolving column references,
turning ``predictors=`` / ``predictor_basis_map=`` into typed terms, and the
guards applied to a user's ``terms=`` list."""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, Optional, Sequence

import numpy as np

from . import _gamrs_native
from ._low_level import (
    CrTerm,
    CrStableTerm,
    ParametricTerm,
    ReTerm,
    ScTerm,
    TeMultiTerm,
    TeScTerm,
    TeTerm,
    Term,
    TiTerm,
    TpsTerm,
    _term_to_tuple,
    tps_k,
)


# Basis names for `design=` (every predictors= column) and `predictor_basis_map` (per column).
BASIS_TERMS: dict[str, type] = {
    "cr": CrTerm,
    "cr_stable": CrStableTerm,
    "re": ReTerm,
    "parametric": ParametricTerm,
    "linear": ParametricTerm,
}


def check_basis_name(name: Any, where: str) -> None:
    if name not in BASIS_TERMS:
        raise ValueError(f"{where}={name!r} is not supported; accepted: {', '.join(BASIS_TERMS)}")


ArrayLike = Any  # avoid hard dep on pandas/polars typing


def cap_k_at_distinct_values(n_unique: int, min_k: int, k_cap_offset: int) -> int:
    """Largest CR basis dimension that `n_unique` distinct covariate values support.

    mgcv's own limit is `n_unique` itself — `smooth.construct.cr.smooth.spec`
    reduces k to the number of unique covariate values and warns — and that basis
    is identifiable: the centering constraint leaves k-1 free coefficients against
    n_unique distinct x. gamrs used to be one stricter, which silently cost a basis
    column on low-cardinality predictors (a 5-value `garage_spaces` got k=4 where
    mgcv fits k=5). `k_cap_offset=1` restores the old, more conservative cap.
    """
    return max(n_unique - k_cap_offset, min_k)


def warn_pc_unapplied(name: str, pc: Optional[float], reason: str) -> None:
    """Say so when a point constraint can't be honoured. `pc` REPLACES a
    smooth's centering constraint, so a term that carries no such
    constraint (a parametric/linear or random-effect term) has nothing to
    replace — and a silently dropped pc looks exactly like a working one.
    No-op when `pc` is None."""
    if pc is None:
        return
    warnings.warn(
        f"pc={pc!r} for {name!r} is NOT applied: {reason}. That term's "
        "partial effect will not be zero at pc. Remove the pc entry, or "
        "keep the term a CR smooth (k >= 3 over >= 3 distinct values).",
        UserWarning,
        stacklevel=4,
    )


def _resolve_col(col: Any, col_names: Sequence[str], term_name: str) -> int:
    """Resolve one column reference (int or string) to an int index.

    Strings are looked up in ``col_names`` (the resolved DataFrame /
    ``predictors=`` list). Raises ``ValueError`` with the offending term
    name when a string doesn't match any column.
    """
    if isinstance(col, str):
        try:
            return col_names.index(col)
        except ValueError:
            raise ValueError(
                f"{term_name}: column {col!r} not found in design; "
                f"available columns: {list(col_names)}"
            ) from None
    return int(col)


def _resolve_term_cols(term: Term, col_names: Sequence[str]) -> Term:
    """Rebuild a term with string column references replaced by their int
    indices in ``col_names``. Int-only terms pass through unchanged."""
    if isinstance(term, (CrTerm, CrStableTerm)):
        name = type(term).__name__
        by = None if term.by is None else _resolve_col(term.by, col_names, name)
        return dataclasses.replace(
            term, col=_resolve_col(term.col, col_names, name), by=by
        )
    if isinstance(term, ReTerm):
        return ReTerm(
            col=_resolve_col(term.col, col_names, "ReTerm"),
            by=None if term.by is None else _resolve_col(term.by, col_names, "ReTerm"),
        )
    if isinstance(term, ParametricTerm):
        return ParametricTerm(
            col=_resolve_col(term.col, col_names, "ParametricTerm")
        )
    if isinstance(term, TeTerm):
        return TeTerm(
            cols=(
                _resolve_col(term.cols[0], col_names, "TeTerm"),
                _resolve_col(term.cols[1], col_names, "TeTerm"),
            ),
            k=term.k,
            by=None if term.by is None else _resolve_col(term.by, col_names, "TeTerm"),
        )
    if isinstance(term, TeMultiTerm):
        return TeMultiTerm(
            cols=tuple(_resolve_col(c, col_names, "TeMultiTerm") for c in term.cols),
            k=term.k,
        )
    if isinstance(term, TiTerm):
        return TiTerm(
            cols=tuple(_resolve_col(c, col_names, "TiTerm") for c in term.cols),
            k=term.k,
        )
    if isinstance(term, TpsTerm):
        return TpsTerm(
            cols=tuple(_resolve_col(c, col_names, "TpsTerm") for c in term.cols),
            k=term.k,
        )
    if isinstance(term, ScTerm):
        return dataclasses.replace(term, col=_resolve_col(term.col, col_names, "ScTerm"))
    if isinstance(term, TeScTerm):
        return dataclasses.replace(
            term,
            cols=(
                _resolve_col(term.cols[0], col_names, "TeScTerm"),
                _resolve_col(term.cols[1], col_names, "TeScTerm"),
            ),
        )
    raise TypeError(
        f"unknown term type {type(term).__name__}; expected one of "
        "CrTerm / CrStableTerm / ReTerm / TeTerm / TeMultiTerm / TiTerm / TpsTerm / "
        "ScTerm / TeScTerm"
    )


def check_inputs(
    x: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray],
    cols: Sequence[str],
    terms: Optional[Sequence[Term]],
) -> None:
    """Raise on data the engine would refuse; ``terms=None`` reads every
    column. Asking before the fit lets the message give the column's name, and
    the caller's row even when a fold or a dropped column moves it."""
    if _gamrs_native.check_response(x, y, weights):
        return
    read: list[Term] = (
        [ParametricTerm(i) for i in range(len(cols))] if terms is None
        else [_resolve_term_cols(t, cols) for t in terms]
    )
    _gamrs_native.check_columns(x, [_term_to_tuple(t) for t in read], [str(c) for c in cols])


def _term_ks(term_objs: Sequence[Term]) -> list[int]:
    return [
        t.k if isinstance(t, (CrTerm, CrStableTerm, ScTerm)) else
        tps_k(t) if isinstance(t, TpsTerm) else
        (t.k[0] * t.k[1] if isinstance(t, (TeTerm, TeScTerm)) else 0)
        for t in term_objs
    ]


def _term_label(t: Term, cols: Sequence[str]) -> str:
    """mgcv-style term label: ``x``, ``te(x,z)``, ``ti(x,z)``, ``s(x,z)``,
    with ``:w`` for a ``by=`` variable."""
    def name(c: Any) -> str:
        return cols[c] if isinstance(c, int) and 0 <= c < len(cols) else str(c)

    if isinstance(t, (TeTerm, TeScTerm, TeMultiTerm)):
        label = f"te({','.join(name(c) for c in t.cols)})"
    elif isinstance(t, TiTerm):
        label = f"ti({','.join(name(c) for c in t.cols)})"
    elif isinstance(t, TpsTerm):
        label = f"s({','.join(name(c) for c in t.cols)})"
    else:
        label = name(t.col)
    by = getattr(t, "by", None)
    return f"{label}:{name(by)}" if by is not None else label


def _n_penalties(t: Term, select: bool) -> int:
    """Smoothing parameters a term gets: one per margin, plus ``select``'s
    null-space penalty on terms whose penalty leaves directions free (a
    random effect's is full rank)."""
    n = len(t.cols) if isinstance(t, (TeTerm, TeScTerm, TeMultiTerm, TiTerm)) else 1
    return n + int(select and not isinstance(t, ReTerm))


class GamTerms:
    """Term-list methods of :class:`gamrs.Gam`."""

    def _guard_typed_terms(
        self,
        term_objs: list[Term],
        X_arr: np.ndarray,
        cols: Sequence[str],
    ) -> list[Term]:
        """Apply demotion + sample-size guards to a user-supplied
        ``terms=`` list. Mirrors the predictors= path's safety net:

        * ``CrTerm(k<3)`` → ParametricTerm with a UserWarning (CR splines
          refuse fits below k=3; mgcv R bumps k to 3 silently). The typed
          path used to error with "needs k ≥ 3" — better to demote with
          a warning and let the fit succeed.
        * ``n_unique(x) < 3`` on a CrTerm → ParametricTerm with a
          UserWarning (the column doesn't have enough distinct values
          to support any cubic spline).
        * ``n_obs < k`` on a CrTerm → hard ``ValueError`` — the basis
          has more DoF than data; the design is over-determined.
        * ``n_obs < 2 * k`` → UserWarning (over-parameterised region).

        TeTerm / TeMultiTerm / TiTerm / TpsTerm and ParametricTerm /
        ReTerm pass through unchanged. (Tensor terms have richer k
        semantics — guarding them requires per-margin logic which we'd
        rather grow on demand.)
        """
        out: list[Term] = []
        n_obs = int(X_arr.shape[0])
        for t in term_objs:
            # A constant ParametricTerm is collinear with the intercept; the fit
            # zeroes it and names it in the rank-deficiency warning, as mgcv does.
            if isinstance(t, ParametricTerm):
                out.append(t)
                continue
            if not isinstance(t, CrTerm):
                out.append(t)
                continue
            col_idx = int(t.col)
            col_name = cols[col_idx] if col_idx < len(cols) else f"col_{col_idx}"
            n_unique = int(np.unique(X_arr[:, col_idx]).size)
            if t.by is not None and (n_unique < 3 or t.k < 3):
                raise ValueError(
                    f"CrTerm({col_name!r}, k={t.k}, by=...) needs a CR smooth "
                    f"(k >= 3 over >= 3 distinct values; has {n_unique}), and a "
                    "by-term has no parametric fallback."
                )
            if n_unique < 2:
                raise ValueError(
                    f"CrTerm({col_name!r}): column is constant "
                    f"(n_unique={n_unique}); can't fit any term on it. "
                    "Drop this column or check your data pipeline."
                )
            if n_unique < 3:
                warnings.warn(
                    f"CrTerm({col_name!r}): only {n_unique} unique "
                    "value(s); auto-promoted to ParametricTerm. CR splines "
                    "need ≥ 3 distinct values. Pass "
                    f"ParametricTerm({col_name!r}) explicitly to silence.",
                    UserWarning,
                    stacklevel=3,
                )
                warn_pc_unapplied(
                    col_name, t.pc,
                    f"only {n_unique} distinct value(s), so it is parametric",
                )
                out.append(ParametricTerm(col=col_idx))
                continue
            if t.k < 3:
                warnings.warn(
                    f"CrTerm({col_name!r}, k={t.k}): CR splines need "
                    "k ≥ 3 (mgcv silently bumps and gamrs's engine "
                    "refuses); auto-promoted to ParametricTerm. Pass "
                    f"ParametricTerm({col_name!r}) explicitly to silence "
                    "or raise k to ≥ 3 to keep the smooth.",
                    UserWarning,
                    stacklevel=3,
                )
                warn_pc_unapplied(col_name, t.pc, f"k={t.k} < 3, so it is parametric")
                out.append(ParametricTerm(col=col_idx))
                continue
            if n_obs < t.k:
                raise ValueError(
                    f"CrTerm({col_name!r}, k={t.k}): n_obs={n_obs} < "
                    f"k={t.k}. A CR smooth needs at least k observations "
                    "to support k basis functions. Lower k or drop this "
                    "term."
                )
            if n_obs < 2 * t.k:
                warnings.warn(
                    f"CrTerm({col_name!r}, k={t.k}): n_obs={n_obs} is "
                    "close to k; the basis has nearly as many DoF as "
                    "data points and the smooth will over-fit unless "
                    "λ is large. Consider lowering k.",
                    UserWarning,
                    stacklevel=3,
                )
            out.append(t)
        return out

    def check_by_mapping(self, cols: Sequence[str]) -> None:
        """Refuse a `term_by_mapping` entry that cannot reach a term. A
        silently ignored by-variable fits a different model than the one
        asked for, so unlike `term_pc_mapping` this raises."""
        if not self.term_by_mapping:
            return
        if self.terms is not None:
            raise ValueError(
                f"term_by_mapping={self.term_by_mapping!r} cannot be combined with "
                "terms=: set the by-variable on the term itself, e.g. "
                "CrTerm('x', k=8, by='w')."
            )
        unknown = sorted(
            {name for pair in self.term_by_mapping.items() for name in pair} - set(cols)
        )
        if unknown:
            raise ValueError(
                f"term_by_mapping names {unknown!r}, which match no column of X; "
                f"columns are {list(cols)!r}."
            )
        with_pc = sorted(set(self.term_by_mapping) & set(self.term_pc_mapping))
        if with_pc:
            raise ValueError(
                f"{with_pc!r} appear in both term_by_mapping and term_pc_mapping; "
                "a smooth takes pc or by, not both (mgcv drops pc whenever the "
                "by-variable varies)."
            )

    def by_only_columns(self) -> set[str]:
        """Columns that only feed a by-variable and so carry no term."""
        return (
            set(self.term_by_mapping.values())
            - set(self.term_by_mapping)
            - set(self.predictor_basis_map)
        )

    def term_names(self) -> list[str]:
        """One name per fitted term, in term order."""
        if self.terms is not None:
            cols = list(self._effective_predictors or [])
            return [_term_label(t, cols) for t in self.terms]
        by_only = self.by_only_columns()
        return [p for p in self._effective_predictors or [] if p not in by_only]

    def _build_terms_from_columns(
        self, X_arr: np.ndarray, cols: Sequence[str]
    ) -> list[Term]:
        """Translate the v0.x predictors / predictor_basis_map / term_k_mapping
        signature into a list of typed terms. One term per column.
        """
        out: list[Term] = []
        by_only = self.by_only_columns()
        for col_idx, pname in enumerate(cols):
            if pname in by_only:
                continue
            pc = self.term_pc_mapping.get(pname)
            by_name = self.term_by_mapping.get(pname)
            basis = self.predictor_basis_map.get(pname, self.design)
            term_cls = BASIS_TERMS[basis]
            by = None if by_name is None else list(cols).index(by_name)
            if by_name is not None and term_cls is ParametricTerm:
                raise ValueError(
                    f"term_by_mapping[{pname!r}]={by_name!r} needs a CR smooth or an 're' term, but "
                    f"{pname!r} is a {basis!r} term."
                )
            if term_cls is ParametricTerm:
                out.append(ParametricTerm(col=col_idx))
                continue
            if term_cls is ReTerm:
                out.append(ReTerm(col=col_idx, by=by))
                continue
            requested_k = int(self.term_k_mapping.get(pname, self.k_default))
            n_unique = int(np.unique(X_arr[:, col_idx]).size)
            n_obs = int(X_arr.shape[0])
            # Auto-promote to ParametricTerm when there aren't enough
            # distinct values to support a CR smooth (needs k≥3, which in
            # turn needs n_unique≥3). 0/1 indicators are the canonical
            # case; mgcv R bumps k<3 to 3 silently and would then refuse
            # the fit, mgcv_rust auto-downgrades to parametric to keep the
            # fit moving. We match the mgcv_rust behaviour: a clear warning
            # so the user knows what happened, but the fit succeeds.
            if by_name is not None and n_unique < 3:
                raise ValueError(
                    f"term_by_mapping[{pname!r}]={by_name!r} needs a CR smooth, but "
                    f"{pname!r} has only {n_unique} distinct value(s)."
                )
            if n_unique < 3:
                warnings.warn(
                    f"predictor {pname!r} has only {n_unique} unique "
                    "value(s); auto-promoted to a parametric (linear, "
                    "unpenalised) term — a CR smooth needs ≥ 3 distinct "
                    "values (mgcv smooth.r:1460 'reduce k'). Set "
                    f"predictor_basis_map[{pname!r}]='parametric' to "
                    "silence this warning.",
                    UserWarning,
                    stacklevel=3,
                )
                warn_pc_unapplied(
                    pname, pc,
                    f"only {n_unique} distinct value(s), so it is parametric",
                )
                out.append(ParametricTerm(col=col_idx))
                continue
            cap = cap_k_at_distinct_values(n_unique, self.min_k, self.k_cap_offset)
            k = max(self.min_k, min(requested_k, cap))
            # Warn whenever k was bumped or capped — silent clamping
            # makes "I set k=15 and got back edf=2.something" surprising.
            # Matches mgcv_rust _fitter.py:761-783 warnings.
            if k != requested_k:
                source = (
                    f"term_k_mapping[{pname!r}]={requested_k}"
                    if pname in self.term_k_mapping
                    else f"k_default={requested_k}"
                )
                if k > requested_k:
                    warnings.warn(
                        f"k for predictor {pname!r} bumped from "
                        f"{requested_k} to {k} (min_k floor; {source}). "
                        "Pass min_k=2 (or lower) to keep the requested "
                        "value, though CR splines refuse fits at k<3.",
                        UserWarning,
                        stacklevel=3,
                    )
                else:  # k < requested_k → capped by n_unique
                    warnings.warn(
                        f"k for predictor {pname!r} capped from "
                        f"{requested_k} to {k} (n_unique({pname})="
                        f"{n_unique} minus k_cap_offset="
                        f"{self.k_cap_offset}; {source}).",
                        UserWarning,
                        stacklevel=3,
                    )
            # Belt-and-braces: if the user explicitly requested a tiny k
            # (or set min_k < 3), the CR engine would still refuse the
            # fit. Auto-promote rather than crash.
            if by_name is not None and k < 3:
                raise ValueError(
                    f"term_by_mapping[{pname!r}]={by_name!r} needs a CR smooth, but "
                    f"k for {pname!r} resolved to {k} < 3."
                )
            if k < 3:
                warnings.warn(
                    f"k for predictor {pname!r} resolved to {k} < 3 "
                    f"(min_k={self.min_k}, requested={requested_k}, "
                    f"n_unique={n_unique}); auto-promoted to parametric. "
                    "Raise min_k to 3 to keep the smooth.",
                    UserWarning,
                    stacklevel=3,
                )
                warn_pc_unapplied(
                    pname, pc, f"k resolved to {k} < 3, so it is parametric"
                )
                out.append(ParametricTerm(col=col_idx))
                continue
            # Sample-size sanity: refuse to fit a basis whose DoF (k)
            # exceeds the number of observations — that's a guaranteed
            # over-determined system. Warn when n_obs is uncomfortably
            # close to k (heuristic: <2k) since the model will overfit
            # without much smoothing-parameter pushback.
            if n_obs < k:
                raise ValueError(
                    f"n_obs={n_obs} < k={k} for predictor {pname!r}: a "
                    "CR smooth needs at least k observations to support "
                    "k basis functions. Pass term_k_mapping="
                    f"{{{pname!r}: {n_obs}}} (or smaller) — or drop "
                    "this predictor — to fit on this dataset."
                )
            if n_obs < 2 * k:
                warnings.warn(
                    f"n_obs={n_obs} is close to k={k} for predictor "
                    f"{pname!r}; the basis has nearly as many DoF as "
                    "data points and the smooth will over-fit unless λ "
                    "is large. Consider lowering k via term_k_mapping=.",
                    UserWarning,
                    stacklevel=3,
                )
            out.append(term_cls(col=col_idx, k=k, pc=pc, by=by))
        return out
