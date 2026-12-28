"""Sklearn-style ``Gam`` wrapper — drop-in for ``mgcv_rust.Gam``.

Mirrors the v0.x ``mgcv_rust.Gam`` API surface 1-1 for the basic
single-smooth use case. See :mod:`gamrs` for the full migration story
and the list of features that raise ``NotImplementedError`` (with a
pointer back at v0.x for the ones not yet wired).
"""

from __future__ import annotations

import warnings
from typing import Any, Optional, Sequence

import numpy as np

from . import _gamrs_native
from ._coerce import FAMILY_TO_GAMRS, OTHER_LINKS, gamrs_family_for, to_1d_array, to_2d_with_columns
from ._fitter_attrs import (  # noqa: F401
    THETA_FROM_SHAPE_PARAMS,
    TWEEDIE_P_MAX,
    TWEEDIE_P_MIN,
    GamAttributes,
)
from ._fitter_autok import AUTO_K_EDF_FRACTION, AUTO_K_MIN_INDEX_GAIN, GamAutoK  # noqa: F401
from ._fitter_persist import GamPersistence
from ._fitter_predict import (  # noqa: F401
    GamPrediction,
    _normal_quantile,
    _ocat_alpha,
    _ocat_fdiff,
    _ocat_prob,
)
from ._fitter_terms import (  # noqa: F401
    BASIS_TERMS,
    ArrayLike,
    GamTerms,
    _n_penalties,
    _resolve_col,
    _resolve_term_cols,
    _term_ks,
    check_inputs,
    _term_label,
    cap_k_at_distinct_values,
    check_basis_name,
    warn_pc_unapplied,
)
from ._low_level import (
    CrTerm,
    CrStableTerm,
    ParametricTerm,
    ReTerm,
    Term,
    _term_to_tuple,
)
from ._options import (
    check_gam_config,
    check_gam_family_knobs,
    records_options,
    reject_no_effect,
)
from ._stubs import GamSummary, TermContributions  # noqa: F401

# The prefix every native Fellner-Schall refusal carries. Defined in
# `src/outer.rs::FS_UNAVAILABLE_MARKER`, which has a unit test asserting the
# rendered message still contains it; matching on it here is what turns a
# refusal into the warned REML fallback in `Gam.fit`.
FS_UNAVAILABLE_MARKER = "method='efs' (Fellner-Schall) is not implemented for the"

# Reproduces mgcv `bam(method = "fREML")`; "fREML" is its alias.
BAM = "bam"
FREML = "fREML"
# mgcv `gam(optimizer = "efs")`: Fellner-Schall updates on the REML criterion.
EFS = "efs"
# The prefix of every native refusal of a model bam does not cover.
BAM_UNSUPPORTED_MARKER = "bam does not support"


# =============================================================================
# Gam — sklearn-style wrapper. Mirrors mgcv_rust.Gam.
# =============================================================================


class Gam(GamTerms, GamAutoK, GamPrediction, GamAttributes, GamPersistence):
    """Sklearn-style GAM with smoothing-parameter selection by REML or fREML (bam).

    Fits one of ten families (see ``family=``). Supports single 1-D smooths,
    additive multi-smooth (``y ~ s(x0) + s(x1) + …``), n-margin tensor
    products (``te()`` / ``ti()``), thin-plate splines, and random effects
    via the typed-term API.

    Two common ways to specify the smooth structure:

    .. code-block:: python

        # Implicit: one CR smooth per column of X
        g = Gam(family="gaussian").fit(X, y)

        # Explicit: typed terms with string or int column references
        from gamrs import CrTerm, TeTerm
        g = Gam(terms=[CrTerm("x0", k=10), CrTerm("x1", k=15)]).fit(X, y)
        g = Gam(terms=[TeTerm(cols=("x0", "x1"), k=(8, 8))]).fit(X, y)

    ``method="fREML"`` (alias ``"bam"``) reproduces mgcv's
    ``bam(method="fREML")``: gaussian, poisson, binomial, Gamma, nb, scat and
    Tweedie (``tw()``, or ``Tweedie(p)`` with ``tweedie_p``), one penalty per
    term. bam estimates tw's p by maximum likelihood at its fREML scale between
    working fits, so p differs from ``method="REML"``'s. On a model bam does
    not cover (tensors, inverse Gaussian, fixed θ, quantile) ``"fREML"`` warns
    and fits by REML; ``"bam"`` raises.

    ``method="efs"`` runs Fellner-Schall λ updates, as in mgcv's
    ``gam(optimizer="efs")``, with one inner IRLS step per update: a cheaper
    route to the REML criterion for GLM families at large n (see
    ``docs/perf.md``). It was only ported to the GLM envelope driver, so on
    the gaussian closed-form path, the quantile path or a shape-parameter
    family it warns and fits by REML.

    ``select=True`` is mgcv's ``gam(select=TRUE)``: each smooth gets one more
    penalty, on the directions its own penalty leaves unpenalised, so REML can
    shrink the whole term to zero. ``lambda_`` gains that penalty's λ after
    each term's own. REML only; ``method="bam"`` raises and ``"fREML"`` warns
    and fits by REML. Random effects already have a full-rank penalty and get
    no extra one.

    Compatible with the v0.x ``mgcv_rust.Gam`` API surface; a textual
    substitution of ``from mgcv_rust import Gam`` → ``from gamrs import Gam``
    is the intended migration path.

    ``auto_k=True`` refits, growing each CR smooth's ``k`` by
    ``knots_increase_ratio`` while mgcv ``k.check``'s k-index of its deviance
    residuals is below ``1 - k_index_margin`` and its edf is above 0.8 of
    k.check's ``k'`` (up to ``max_k_auto`` and ``auto_k_max_iter`` passes);
    ``auto_k_trace_`` records k.check's columns. The R GamFitter-style k loop never changes k: it grows a smooth
    when ``edf - 2 > k'``, which cannot hold because a smooth's edf is at
    most its coefficient count ``k'``. ``auto_k=False`` reproduces it.

    ``target``, ``min_points_to_save``, ``max_points_to_save`` and
    ``consider_categorical`` are accepted for R GamFitter-style callers and
    have no effect on the fit (``target`` is kept as a label and saved with
    the model). An option that would do nothing in a given call, such as
    ``tweedie_p`` on a gaussian fit, ``design`` next to ``terms=`` or a
    non-canonical ``link``, raises ``ValueError``.

    ``family="quantile"`` fits the ``tau`` quantile (default 0.5).
    ``sample_weight`` multiplies each row's ELF loss there, as mgcv's
    ``gam(..., family = elf(...), weights = w)``."""

    # ---- Class constants matching v0.x ------------------------------- #
    INTERCEPT = "__constant__"

    # -------------------------- Constructor --------------------------- #

    @records_options
    def __init__(
        self,
        predictors: Optional[Sequence[str]] = None,
        target: Optional[str] = None,
        min_k: int = 3,
        k_default: int = 10,
        k_cap_offset: int = 0,
        k_index_margin: float = 0.05,
        max_k_auto: int = 50,
        auto_k_max_iter: int = 5,
        knots_increase_ratio: float = 1.5,
        min_points_to_save: int = 100,
        max_points_to_save: int = 1000,
        method: Optional[str] = None,
        family: str = "gaussian",
        link: Optional[str] = None,
        df: Optional[float] = None,
        sigma2: Optional[float] = None,
        tweedie_p: Optional[float] = None,
        negbin_theta: Optional[float] = None,
        r: Optional[int] = None,
        term_k_mapping: Optional[dict[str, int]] = None,
        term_pc_mapping: Optional[dict[str, float]] = None,
        term_by_mapping: Optional[dict[str, str]] = None,
        predictor_basis_map: Optional[dict[str, str]] = None,
        consider_categorical: bool = False,
        auto_k: bool = False,
        discrete: bool = False,
        # gamrs-only knobs:
        design: str = "cr",
        terms: Optional[Sequence[Term]] = None,
        select: bool = False,
        **kwargs: Any,
    ) -> None:
        if family not in FAMILY_TO_GAMRS:
            raise ValueError(
                f"family={family!r} is not supported by gamrs; "
                f"supported: {sorted(FAMILY_TO_GAMRS.keys())}"
            )
        self.predictors: Optional[list[str]] = (
            list(predictors) if predictors is not None else None
        )
        self.target: str = target or "y"
        self.min_k = int(min_k)
        self.k_default = int(k_default)
        self.k_cap_offset = int(k_cap_offset)
        self.k_index_margin = float(k_index_margin)
        self.max_k_auto = int(max_k_auto)
        self.auto_k_max_iter = int(auto_k_max_iter)
        self.knots_increase_ratio = knots_increase_ratio
        self.min_points_to_save = min_points_to_save
        self.max_points_to_save = max_points_to_save
        self.df = df
        # scat's σ² INITIAL value, in the response's own units (the native side
        # standardizes internally). Counterpart to `df` (= ν); like `df` it is a
        # start, not a constraint. Exposed because it is load-bearing: on a
        # saturated basis a low σ² start lands the outer loop at a measurably
        # worse REML than `sd(y)²` does, so it has to be settable and testable.
        self.sigma2 = sigma2
        self.tweedie_p = tweedie_p
        self.negbin_theta = negbin_theta
        self.r = int(r) if r is not None else None
        # Quantile (ELF) config: `tau=`, or set by gamrs._quantile.fit_quantile
        # so the single Gam.fit lands at the right (τ, σ). None → native τ=0.5.
        tau = kwargs.pop("tau", None)
        check_gam_family_knobs(
            family,
            {"sigma2": sigma2, "tweedie_p": tweedie_p, "negbin_theta": negbin_theta, "tau": tau},
        )
        self._elf_tau: Optional[float] = None
        if tau is not None and family in ("quantile", "elf"):
            if not 0.0 < float(tau) < 1.0:
                raise ValueError(f"tau must be in (0, 1); got tau={tau}")
            self._elf_tau = float(tau)
        self._elf_sigma: Optional[float] = None
        # The native `fit_quantile_qgam` options where σ is calibrated instead.
        self._elf_qgam: Optional[dict[str, str]] = None
        if family == "ocat" and self.r is None:
            raise ValueError(
                "family='ocat' requires r=K (number of ordered categories, K >= 3)"
            )
        if family == "ocat" and self.r < 3:
            raise ValueError(f"ocat requires r >= 3, got r={self.r}")
        if r is not None and family != "ocat":
            raise ValueError(
                f"r= is only meaningful for family='ocat'; got family={family!r}"
            )

        # Every family defaults to REML. scat/t-dist used to default to
        # "fREML", which was never honoured: the shape-parameter fit path
        # (joint Newton over [rho, log sigma^2, log(nu - min.df)]) has no
        # Fellner-Schall branch, so the declared method and the running
        # optimiser disagreed on every scat fit. `fit` now warns and falls
        # back there, so the default names what actually runs and no scat
        # user is warned about an optimiser they never asked for.
        if method is None:
            method = "REML"
        self.method = method
        self.select = bool(select)
        self.family = family
        gamrs_family = gamrs_family_for(family, link)
        if gamrs_family is None:
            supported = [FAMILY_TO_GAMRS[family][1]] + [l for (f, l) in OTHER_LINKS if f == family]
            reject_no_effect(
                ["link"], f"gamrs fits family={family!r} with link {' or '.join(map(repr, supported))}"
            )
        self._gamrs_family = gamrs_family
        self.link = link if link is not None else FAMILY_TO_GAMRS[family][1]

        # df validation for tdist. mgcv scat() uses min.df=3 and the shape
        # transform θ₁ = log(ν − 3), so df must exceed 3.
        #
        # NOTE — `df` is an INITIAL VALUE, not a constraint, and that differs
        # from mgcv: `mgcv::scat(theta=)` pins ν, while gamrs seeds the outer
        # Newton's `log(ν − 3)` axis and then re-estimates it alongside λ and
        # σ². On a saturated real-data scat term, sweeping df 3.5 → 100 left
        # the fitted shape and λ unchanged to 4 significant figures, which is
        # what "seed, not constraint" looks like. The bounds below are
        # therefore a sanity check on the seed, not the range of achievable ν.
        # Pinning would need a fixed-shape-axis mechanism in the shape-aware
        # outer that no family has today (negbin `theta` and tweedie `p` are
        # seeds too).
        if df is not None and family in ("t-dist", "scat"):
            if df <= 3.0:
                raise ValueError(
                    f"t-dist df must be > 3.0 (mgcv min.df=3), got {df}"
                )
            if df > 100.0:
                raise ValueError(
                    f"t-dist df must be <= 100.0, got {df}. Use df ∈ (3, 100]."
                )
        elif df is not None and family not in ("t-dist", "scat"):
            raise ValueError(
                f"df= is only meaningful for family='t-dist' (or its mgcv alias "
                f"'scat'); got family={family!r}"
            )

        self.term_k_mapping: dict[str, int] = dict(term_k_mapping or {})
        # mgcv's `s(x, pc=v)` per predictor: the smooth passes through zero
        # at x=v and the intercept absorbs the difference. Only reachable on
        # the predictors= path; the terms= path carries `pc` on the term.
        self.term_pc_mapping: dict[str, float] = dict(term_pc_mapping or {})
        # mgcv's numeric `s(x, by=w)`: {smooth column: by column}. The by
        # column is data for the smooth, not a term of its own; naming it in
        # predictor_basis_map (e.g. "parametric") adds it as one too. Only
        # the predictors= path reads this; the terms= path sets CrTerm(by=)
        # or ReTerm(by=).
        self.term_by_mapping: dict[str, str] = dict(term_by_mapping or {})
        self.predictor_basis_map: dict[str, str] = dict(predictor_basis_map or {})
        self.consider_categorical = consider_categorical
        self.auto_k = auto_k
        self.discrete = bool(discrete)
        check_basis_name(design, "design")
        for pname, basis in self.predictor_basis_map.items():
            check_basis_name(basis, f"predictor_basis_map[{pname!r}]")
        self.design = design
        # Typed-term API alternative to predictors=/predictor_basis_map=.
        # When both are passed, terms= wins and the others are ignored.
        self.terms: Optional[list[Term]] = list(terms) if terms is not None else None

        # Silently dropping a keyword is worse than rejecting it: it looks like
        # it worked (`Gam(sigma2=...)` and `Gam(nu=...)` were once swallowed
        # here, and a whole sweep of scat starts measured the same start).
        if self.discrete:
            reject_no_effect(
                ["discrete"], "gamrs has no discrete-binning path; the dense fit is already fast"
            )
        reject_no_effect(
            ["nthreads"] if kwargs.pop("nthreads", None) is not None else [],
            "set OPENBLAS_NUM_THREADS / MKL_NUM_THREADS, or gamrs.set_blas_threads",
        )
        if kwargs:
            raise TypeError(
                f"Gam() got unexpected keyword argument(s) {sorted(kwargs)}. For "
                "scat the shape start is df= (ν) and sigma2= (σ²); for a quantile, tau=."
            )

        # Filled at fit time:
        self._fitted = self.X = self.y = self.sample_weight = None
        self._effective_predictors = self._original_predictors = None
        self.dropped_predictors_ = {}
        self.aliased_ = []
        self._k_used = None
        # Subset-view state. None on a fitted model means "use all terms".
        # Set by __getitem__; consulted by predict() to mask un-selected
        # term blocks of the lpmatrix.
        self._subset_mask: Optional[set] = None
        # Auto-k diagnostics. _auto_k_trace records (iteration, predictor,
        # k, edf, k_index, grew) per inner refit; exposed via auto_k_trace_.
        self._auto_k_iterations: int = 0
        self._auto_k_trace: list[dict[str, Any]] = []

    # ------------------------ helpers --------------------------------- #

    def _require_fitted(self) -> Any:
        if self._fitted is None:
            raise RuntimeError("Model has not been fitted yet — call .fit() first.")
        return self._fitted

    def _family_kwargs_for_native(self) -> dict[str, Any]:
        """Build the gamrs-native ``fit(...)`` family-specific kwargs from
        the v0.x constructor knobs (df, tweedie_p, negbin_theta, r, ...)."""
        out: dict[str, Any] = {}
        if self.family in ("negbin", "negative.binomial", "nb") and self.negbin_theta is not None:
            out["theta"] = float(self.negbin_theta)
        if self.family in ("t-dist", "scat") and self.df is not None:
            # gamrs's tdist takes nu (ν); df is its v0.x alias.
            out["nu"] = float(self.df)
        if self.family in ("t-dist", "scat") and self.sigma2 is not None:
            out["sigma2"] = float(self.sigma2)
        if self.family in ("tweedie", "tw", "Tweedie") and self.tweedie_p is not None:
            out["tweedie_p"] = float(self.tweedie_p)
        if self.family == "ocat":
            out["r"] = int(self.r)
        # Quantile (ELF): emit τ (always — the native default is 0.5) and σ
        # when configured, so the single Gam.fit lands at the right (τ, σ)
        # directly. `gamrs._quantile.fit_quantile` sets these before fit()
        # so it fits ONCE (no fit-then-replace), matching mgcv_rust.
        if self.family in ("quantile", "elf"):
            out["tau"] = float(getattr(self, "_elf_tau", None) or 0.5)
            elf_sigma = getattr(self, "_elf_sigma", None)
            if elf_sigma is not None:
                out["elf_sigma"] = float(elf_sigma)
        return out

    # ------------------------ fit / predict --------------------------- #

    def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: Any = None) -> "Gam":
        """Fit the GAM. Drop-in for ``mgcv_rust.Gam.fit``.

        ``X`` may be a DataFrame / 2-D ndarray / 1-D ndarray. Multi-column
        X dispatches to the additive multi-smooth path (one CR term per
        column by default; ``predictor_basis_map`` lets you switch a
        column to ``"re"``). For the typed-term API, pass ``terms=`` to
        the constructor — that path bypasses predictor-name resolution.

        The ``method`` constructor argument selects the fit:
        ``"REML"`` / ``None`` (default) → damped Newton on the REML score;
        ``"fREML"`` / ``"bam"`` → mgcv's ``bam(method="fREML")`` (gaussian,
        poisson, binomial, gamma, negbin, scat, tweedie; one penalty per term), where
        ``"fREML"`` falls back to REML with a warning on models bam does not
        cover and ``"bam"`` raises; ``"efs"`` → Wood & Fasiolo (2017)
        Fellner-Schall updates, as in mgcv's ``gam(optimizer="efs")``,
        warning and fitting on REML where there is no Fellner-Schall branch.
        """
        # Set/restore the outer-algorithm override for this fit only.
        # Only touches the thread-local when method != "REML" (gamrs's
        # default) — `"REML"` is what an unspecified method becomes via
        # the constructor default and shouldn't clobber any external
        # override (e.g. set by the bench / sweep scripts).
        if self.method == FREML:
            return self._fit_freml(X, y, sample_weight)
        wants_override = self.method not in (None, "REML", BAM)
        if wants_override:
            try:
                _gamrs_native.set_outer_algorithm(self.method)
            except ValueError as e:
                raise ValueError(
                    f"method={self.method!r} not recognised; supported: "
                    f"'REML' (default), {FREML!r}, {BAM!r}, {EFS!r}"
                ) from e
        try:
            try:
                return self._fit_impl(X, y, sample_weight)
            except ValueError as e:
                if not (wants_override and FS_UNAVAILABLE_MARKER in str(e)):
                    raise
                # Fellner-Schall reached only the GLM envelope driver; the
                # native side says so rather than running Newton behind the
                # caller's back. Both optimise the same criterion and damped
                # Newton is the stronger of the two here, so refit on REML.
                _gamrs_native.set_outer_algorithm(None)
                warnings.warn(
                    f"method={self.method!r} is not available for this fit "
                    f"path (family={self.family!r}); fitting on REML instead. "
                    f"Fellner-Schall and REML optimise the same criterion, "
                    f"and damped Newton on the REML score is generally the "
                    f"stronger optimiser here, so the result is not a "
                    f"downgrade. Pass method='REML' to silence this. "
                    f"Native message: {e}",
                    stacklevel=2,
                )
                return self._fit_impl(X, y, sample_weight)
        finally:
            if wants_override:
                _gamrs_native.set_outer_algorithm(None)

    def _fit_freml(self, X: ArrayLike, y: ArrayLike, sample_weight: Any) -> "Gam":
        """``method="fREML"``: bam, or REML with a warning where bam does not
        cover the model (gamrs's long-standing convention for this word)."""
        self.method = BAM
        try:
            return self._fit_impl(X, y, sample_weight)
        except ValueError as e:
            if BAM_UNSUPPORTED_MARKER not in str(e):
                raise
            self.method = "REML"
            warnings.warn(
                f"method='fREML' runs mgcv's bam, which does not support this "
                f"model (family={self.family!r}); fitting by REML instead. "
                f"Pass method='REML' to silence this. Native message: {e}",
                stacklevel=3,
            )
            return self._fit_impl(X, y, sample_weight)
        finally:
            self.method = FREML

    def _fit_impl(self, X: ArrayLike, y: ArrayLike, sample_weight: Any) -> "Gam":
        X_arr, cols = to_2d_with_columns(X, self.predictors)
        y_arr = to_1d_array(y, name="y")
        w_arr = (
            None if sample_weight is None
            else to_1d_array(sample_weight, name="sample_weight")
        )
        check_inputs(X_arr, y_arr, w_arr, cols, self.terms)

        if self.predictors is None:
            self.predictors = cols
        self._original_predictors = list(cols)
        self.dropped_predictors_ = {}
        self.check_by_mapping(cols)

        # Auto-drop columns with n_unique == 1 — they contribute zero signal
        # and would otherwise blow up the CR-basis k≥3 check. Matches
        # mgcv_rust 0.23.0's silent-drop behaviour (which in turn matches
        # mgcv R's QR rank detection at fit time).
        #
        # Only applies on the predictors= / predictor_basis_map= path; when
        # the user passes `terms=` they're being fully explicit about which
        # columns map to which smooths, and silently dropping one of their
        # terms would be more confusing than the original "k≥3" error.
        if self.terms is None:
            # A constant by column stays, since it scales its smooth at
            # predict time; a constant smooth column stays to fail loudly.
            by_cols = set(self.term_by_mapping) | set(self.term_by_mapping.values())
            keep_mask = np.array(
                [
                    int(np.unique(X_arr[:, i]).size) > 1 or cols[i] in by_cols
                    for i in range(X_arr.shape[1])
                ],
                dtype=bool,
            )
            if not keep_mask.all():
                for i, keep in enumerate(keep_mask):
                    if not keep:
                        name = cols[i]
                        const_val = float(X_arr[0, i])
                        self.dropped_predictors_[name] = const_val
                        warnings.warn(
                            f"predictor {name!r} is constant (n_unique=1, "
                            f"value={const_val}); dropping from the design — "
                            "adds no signal and would otherwise fail the "
                            "spline k≥3 check. Available on "
                            "`dropped_predictors_`.",
                            UserWarning,
                            stacklevel=3,
                        )
                X_arr = X_arr[:, keep_mask]
                cols = [c for c, k in zip(cols, keep_mask) if k]
                if X_arr.shape[1] == 0:
                    raise ValueError(
                        "all predictor columns are constant — nothing to fit. "
                        f"Dropped: {list(self.dropped_predictors_)!r}"
                    )

        self._effective_predictors = list(cols)
        self.X = X_arr
        self.y = y_arr
        self.sample_weight = w_arr

        x_2d = np.ascontiguousarray(X_arr, dtype=np.float64)

        # Build the term list — either from self.terms (typed API) or
        # derived from columns + predictor_basis_map (v0.x API).
        if self.terms is not None:
            # Resolve any string col references against the now-known
            # column names. Ints pass through unchanged.
            term_objs = [_resolve_term_cols(t, list(cols)) for t in self.terms]
            # Apply the same demotion / sample-size guards as the
            # predictors= path so a typed CrTerm("x", k=2) doesn't fail
            # with a cryptic "needs k ≥ 3" error and so `n_obs < k` gets
            # caught with an explicit message rather than a native panic.
            term_objs = self._guard_typed_terms(term_objs, X_arr, cols)
        else:
            term_objs = self._build_terms_from_columns(X_arr, cols)
        check_gam_config(self, term_objs, cols)

        # All-parametric designs are fitted, not refused. With no smoothing
        # parameters there is nothing for the outer Newton to search over, so
        # the Gaussian driver skips it and takes the single unpenalised inner
        # fit — which is exactly weighted least squares, since an empty
        # `s_list` contributes no penalty. `lambda_`/`edf_` come back empty,
        # `n_iters` is 0 and `converged` is True because the answer is
        # closed-form rather than iterated.
        #
        # This matters for callers that fit one submodel per feature: a
        # low-cardinality predictor (2-3 distinct values) is demoted to
        # parametric, so refusing the design meant refusing the feature. mgcv
        # fits these without complaint, and a drop-in replacement has to too.
        #
        # Every family now handles an empty penalty list: `combined_s` takes the design width
        # as a parameter, so a design with no smooths assembles a zero penalty of the right
        # shape instead of reading it off a penalty that does not exist. No family guard.
        # Capture per-parametric-term training means for subset-view
        # baseline substitution at predict time. When `gam[["x_smooth"]]`
        # masks the parametric column, naively zeroing it would lose the
        # `β_param · mean(x_param_train)` contribution from the original
        # full-model fit — predictions on the subset would be biased
        # by exactly that amount. We instead substitute the training
        # mean back into the masked parametric column on the link scale
        # (NOT deviation — that mode wants the pure marginal effect).
        # Mirrors mgcv_rust _fitter.py:451 `_parametric_training_means`.
        self._parametric_training_means: dict[int, float] = {}
        for term_idx, t in enumerate(term_objs):
            if isinstance(t, ParametricTerm):
                self._parametric_training_means[term_idx] = float(
                    x_2d[:, t.col].mean()
                )

        if self.auto_k:
            self._auto_fit_k(x_2d, y_arr, term_objs)
        else:
            self._auto_k_iterations = 0
            self._auto_k_trace = []
            self._single_fit(x_2d, y_arr, term_objs)
        self._warn_if_not_converged()
        self._warn_if_aliased(term_objs, x_2d)
        return self

    def _single_fit(
        self, x_2d: np.ndarray, y_arr: np.ndarray, term_objs: list[Term]
    ) -> None:
        """Run one native fit at the given term list. Updates `_fitted`
        and `_k_used`; doesn't mutate `_auto_k_*`."""
        family_kw = self._family_kwargs_for_native()
        names = self.term_names()
        if len(names) != len(term_objs):
            cols = list(self._effective_predictors or [])
            names = [_term_label(t, cols) for t in term_objs]
        self._smooth_terms = [
            (name, k, _n_penalties(t, self.select))
            for name, t, k in zip(names, term_objs, _term_ks(term_objs))
            if not isinstance(t, ParametricTerm)
        ]
        self._k_used = _term_ks(term_objs)
        qgam = getattr(self, "_elf_qgam", None)
        if qgam is not None:
            self._fitted, self.qgam_calibration_ = _gamrs_native.fit_quantile_qgam(
                x_2d,
                y_arr,
                [_term_to_tuple(t) for t in term_objs],
                self._elf_tau,
                weights=self.sample_weight,
                **qgam,
            )
            return
        if self.method == BAM:
            self._fitted = _gamrs_native.fit_additive(
                self._gamrs_family,
                x_2d,
                y_arr,
                [_term_to_tuple(t) for t in term_objs],
                weights=self.sample_weight,
                bam=True,
                select=self.select,
                **family_kw,
            )
            return
        # Single-smooth → fast path (preserves byte-equivalence with
        # pre-multi-smooth fits + the existing parity tests). A point
        # constraint only travels on the additive term tuples, so a pc'd
        # smooth takes the additive door — bit-identical either way
        # (tests/entry_point_equivalence.rs).
        if (
            not self.select
            and len(term_objs) == 1
            and isinstance(term_objs[0], (CrTerm, ReTerm, CrStableTerm))
            and getattr(term_objs[0], "pc", None) is None
            and getattr(term_objs[0], "by", None) is None
            # The single-smooth designs read column 0; any other column goes
            # through the additive door, which takes the term's column.
            and int(term_objs[0].col) == 0
        ):
            t = term_objs[0]
            if isinstance(t, CrTerm):
                design, k_arg = "cr", int(t.k)
            elif isinstance(t, CrStableTerm):
                design, k_arg = "cr_stable", int(t.k)
            else:  # ReTerm: no k
                design, k_arg = "re", None
            self._fitted = _gamrs_native.fit(
                self._gamrs_family,
                np.ascontiguousarray(x_2d[:, :1]),
                y_arr,
                weights=self.sample_weight,
                k=k_arg,
                design=design,
                **family_kw,
            )
            return
        # Multi-smooth → additive dispatch.
        term_tuples = [_term_to_tuple(t) for t in term_objs]
        self._fitted = _gamrs_native.fit_additive(
            self._gamrs_family,
            x_2d,
            y_arr,
            term_tuples,
            weights=self.sample_weight,
            select=self.select,
            **family_kw,
        )

    def __repr__(self) -> str:
        if self._fitted is None:
            return (
                f"Gam(family={self.family!r}, link={self.link!r}, "
                f"predictors={self.predictors!r}) [unfit]"
            )
        return (
            f"Gam(family={self.family!r}, link={self.link!r}, "
            f"predictors={self.predictors!r}, "
            f"k={self._k_used}, scale={self.scale_:.4g}, "
            f"edf_total={self.edf_total_:.4g}, converged={self.converged_})"
        )


# =============================================================================
# Deprecated alias matching v0.x: GAMFitter → Gam with a DeprecationWarning.
# =============================================================================


class GAMFitter(Gam):
    """Deprecated alias of :class:`Gam`. Kept for v0.x drop-in
    compatibility."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        warnings.warn(
            "GAMFitter is a deprecated alias of gamrs.Gam; rename to Gam.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
