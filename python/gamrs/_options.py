"""Options gamrs accepts but that would have no effect in a given call.

Passing one raises a ``ValueError`` that names the option and says why it
does nothing here. Only options the caller actually passed are checked: a
default, ``None`` or an empty mapping never raises, so wrappers that forward
their own defaults are unaffected.

The rules for each public entry point live here, as functions of the set of
passed options and the call's arguments, so the entry points carry a
decorator rather than their own checks. The native module reports through
:func:`reject_no_effect` too.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

# A rule yields (options, reason) pairs; options not passed are dropped.
Rule = Callable[[frozenset, Mapping[str, Any]], Iterator[tuple[Iterable[str], str]]]


def reject_no_effect(names: Iterable[str], reason: str) -> None:
    """Raise if any option was passed in `names`: it has no effect, because `reason`."""
    names = sorted(set(names))
    if not names:
        return
    label = ", ".join(f"{n}=" if n.isidentifier() else n for n in names)
    verb = "has" if len(names) == 1 else "have"
    raise ValueError(f"{label} {verb} no effect in this call: {reason}.")


def is_unset(value: Any) -> bool:
    return value is None or (isinstance(value, (Mapping, list, tuple)) and len(value) == 0)


def passed_options(sig: inspect.Signature, args: Sequence[Any], kwargs: Mapping[str, Any]) -> tuple[frozenset, dict]:
    """The options a call set explicitly (not None / empty), and every
    argument with defaults applied. `**kwargs` entries count as options."""
    bound = sig.bind(*args, **kwargs)
    given = set()
    for name, value in bound.arguments.items():
        if sig.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
            given.update(k for k, v in value.items() if not is_unset(v))
        elif not is_unset(value):
            given.add(name)
    bound.apply_defaults()
    return frozenset(given), dict(bound.arguments)


def checks_options(rule: Rule) -> Callable:
    """Decorator: run `rule` on each call's passed options before the call."""

    def decorate(func: Callable) -> Callable:
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            given, arguments = passed_options(sig, args, kwargs)
            for names, reason in rule(given, arguments):
                reject_no_effect(given & set(names), reason)
            return func(*args, **kwargs)

        return wrapper

    return decorate


def records_options(init: Callable) -> Callable:
    """Decorator for ``__init__``: keep the passed options on
    ``self.given_options`` for checks that need the data (see
    :func:`check_gam_config`)."""
    sig = inspect.signature(init)

    @functools.wraps(init)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> None:
        given, _ = passed_options(sig, (self, *args), kwargs)
        init(self, *args, **kwargs)
        self.given_options = given - {"self"}

    return wrapper


# ---------------------------------------------------------------- rules -- #

CV_KNOBS = ("K_folds", "brent_bracket", "seed", "xatol")
SAMPLING_ARGS = ("n_samples", "seed")


def fit_quantile_rule(given: frozenset, a: Mapping[str, Any]) -> Iterator[tuple[Iterable[str], str]]:
    sigma, preset = a["sigma"], a["preset"]
    if isinstance(sigma, str) and sigma == "qgam":
        yield CV_KNOBS, "sigma='qgam' calibrates σ as qgam does, with no CV search"
    elif sigma is not None:
        yield CV_KNOBS, "sigma= fixes σ, so there is no CV search"
    elif preset == "fast_oos":
        yield CV_KNOBS, "preset='fast_oos' calibrates σ as qgam does, with no CV search"
    if preset is not None and a["coverage_calibrate"] is False:
        yield ("coverage_calibrate",), f"preset={preset!r} turns coverage calibration on"
    if a["terms"] is not None:
        yield ("k", "design"), "terms= sets the basis and k of every smooth"


def tune_quantile_sigma_rule(given: frozenset, a: Mapping[str, Any]) -> Iterator[tuple[Iterable[str], str]]:
    if a["terms"] is not None:
        yield ("k", "design"), "terms= sets the basis and k of every smooth"


def fit_quantile_lss_rule(given: frozenset, a: Mapping[str, Any]) -> Iterator[tuple[Iterable[str], str]]:
    if a["terms"] is not None:
        yield ("k", "design", "k_scale"), "terms= sets the location terms, and the scale terms follow them"
    elif a["scale_terms"] is not None:
        yield ("k_scale",), "scale_terms= sets the scale terms"


def fit_gaulss_rule(given: frozenset, a: Mapping[str, Any]) -> Iterator[tuple[Iterable[str], str]]:
    if a["mu_terms"] is not None:
        yield ("k", "k_scale"), "mu_terms= sets the location terms, and the scale terms follow them"
    elif a["sigma_terms"] is not None:
        yield ("k_scale",), "sigma_terms= sets the scale terms"


def predict_rule(given: frozenset, a: Mapping[str, Any]) -> Iterator[tuple[Iterable[str], str]]:
    if a["type"] == "terms" and a["scale"] != "link":
        yield ("scale",), "type='terms' returns link-scale term contributions"


def predict_ci_rule(given: frozenset, a: Mapping[str, Any]) -> Iterator[tuple[Iterable[str], str]]:
    yield ("predictor",), "the interval is for the whole model; use gam[[predictor]].predict_ci for one term"
    yield SAMPLING_ARGS, "the interval is closed-form (Wald), not sampled"


def predict_diff_rule(given: frozenset, a: Mapping[str, Any]) -> Iterator[tuple[Iterable[str], str]]:
    yield SAMPLING_ARGS, "the interval is closed-form (Wald), not sampled"


# ------------------------------------------------------------- Gam rules -- #

# Gam family knobs → the families that read them (`df` and `r` raise instead).
GAM_FAMILY_KNOBS: dict[str, tuple[str, ...]] = {
    "sigma2": ("t-dist", "scat"),
    "tweedie_p": ("tweedie", "tw", "Tweedie"),
    "negbin_theta": ("negbin", "negative.binomial", "nb"),
    "tau": ("quantile", "elf"),
}

# Read only by the predictors= path, which terms= replaces.
PREDICTORS_PATH_ONLY = ("design", "k_default", "predictor_basis_map", "term_pc_mapping")
# On the terms= path, read only by auto-k (its caps and frozen terms).
AUTO_K_ON_TERMS = ("min_k", "k_cap_offset", "term_k_mapping")
AUTO_K_KNOBS = ("k_index_margin", "max_k_auto", "auto_k_max_iter", "knots_increase_ratio")
SMOOTH_K_BASES = ("cr", "cr_stable")


def check_gam_family_knobs(family: str, values: Mapping[str, Any]) -> None:
    """`Gam(family=..., sigma2=/tweedie_p=/negbin_theta=/tau=)` for a family
    that does not read the knob."""
    for name, families in GAM_FAMILY_KNOBS.items():
        if values.get(name) is not None and family not in families:
            reject_no_effect(
                [name], f"family={family!r} does not use it (it applies to family={families[0]!r})"
            )


def check_gam_config(gam: Any, term_objs: Sequence[Any], cols: Sequence[str]) -> None:
    """Fit-time checks of `Gam` options that depend on the path taken: the
    terms= path, whether auto-k runs, and which columns became which terms."""
    from ._low_level import CrStableTerm, CrTerm

    given = getattr(gam, "given_options", frozenset())
    auto_k_runs = gam.auto_k and any(isinstance(t, (CrTerm, CrStableTerm)) for t in term_objs)
    if gam.terms is not None:
        reject_no_effect(
            given & set(PREDICTORS_PATH_ONLY),
            "terms= replaces the per-column options; set basis, k and pc on the terms, e.g. CrTerm('x', k=8, pc=0.0)",
        )
        if not auto_k_runs:
            reject_no_effect(given & set(AUTO_K_ON_TERMS), "terms= sets every term's k and auto-k does not run")
    if not auto_k_runs:
        reason = "auto_k is off" if not gam.auto_k else "auto_k=True found no CR smooth to grow"
        reject_no_effect(given & set(AUTO_K_KNOBS), reason)
    if gam.terms is None:
        check_mapping_keys(gam, cols)


def check_mapping_keys(gam: Any, cols: Sequence[str]) -> None:
    """`predictor_basis_map` keys that match no column, and `term_k_mapping` /
    `term_pc_mapping` keys that reach no smooth (a pc replaces a smooth's
    centring constraint, which a re or parametric term does not have)."""
    by_only = gam.by_only_columns()

    def missing(name: str) -> str | None:
        if name in gam.dropped_predictors_:
            return "it was dropped as a constant column"
        if name not in cols:
            return f"it matches no column of X (columns are {list(cols)!r})"
        return None

    for name in gam.predictor_basis_map:
        reason = missing(name)
        if reason:
            reject_no_effect([f"predictor_basis_map[{name!r}]"], reason)
    for option, mapping, what in (
        ("term_k_mapping", gam.term_k_mapping, "k"),
        ("term_pc_mapping", gam.term_pc_mapping, "centring constraint for pc to replace"),
    ):
        for name in mapping:
            reason = missing(name)
            if reason is None and name in by_only:
                reason = "that column only feeds a by-variable and has no term"
            basis = gam.predictor_basis_map.get(name, gam.design)
            if reason is None and basis not in SMOOTH_K_BASES:
                reason = f"that column is a {basis!r} term, which has no {what}"
            if reason:
                reject_no_effect([f"{option}[{name!r}]"], reason)
