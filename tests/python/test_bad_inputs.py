"""Every way into a fit refuses inputs it cannot use, and says what is wrong
and where. The checks themselves are tested in ``src/input.rs``."""

import numpy as np
import pytest

import gamrs
from gamrs import GAM, CrTerm, Gam, ReTerm, TeTerm, TpsTerm

N = 60
TERMS = [CrTerm(0, k=6), CrTerm(1, k=6)]
LOCATION = [CrTerm(0, k=6)]


def additive(family, x, y, w=None):
    return gamrs.fit_additive(family, x, y, TERMS, weights=w)


def wrapper(family, x, y, w=None):
    return Gam(family=family, terms=TERMS).fit(x, y, sample_weight=w)


def bam(family, x, y, w=None):
    return Gam(family=family, terms=TERMS, method="fREML").fit(x, y, sample_weight=w)


def single(family, x, y, w=None):
    return GAM(family, k=6).fit(x[:, 0], y, weights=w)


WEIGHTED = [additive, wrapper, bam, single]
QUANTILE = [
    lambda f, x, y, w=None: gamrs.fit_quantile(x, y, 0.5, terms=TERMS, sigma=0.1, weights=w),
    lambda f, x, y, w=None: gamrs.fit_quantile(x, y, 0.5, terms=TERMS, sigma="qgam", weights=w),
    lambda f, x, y, w=None: gamrs.fit_quantile(x, y, 0.5, terms=TERMS, weights=w),
]
UNWEIGHTED = [
    lambda f, x, y: gamrs.fit_gaulss(x, y, LOCATION, [CrTerm(0, k=4)]),
    lambda f, x, y: gamrs.fit_shash(x, y, mu_terms=LOCATION),
]


@pytest.fixture
def data(rng):
    x = rng.uniform(0, 1, (N, 2))
    return x, np.sin(6 * x[:, 0]) + rng.normal(0, 0.2, N)


def put(values, index, value):
    out = np.array(values, dtype=float)
    out[index] = value
    return out


@pytest.mark.parametrize("fit", WEIGHTED + QUANTILE + UNWEIGHTED)
@pytest.mark.parametrize(
    "break_it, message",
    [
        (lambda x, y: (x, put(y, 5, np.nan)), "y is NaN at row 5"),
        (lambda x, y: (x, put(y, [5, 9], -np.inf)), "y is -inf at row 5 and 1 more row"),
        (lambda x, y: (put(x, (5, 0), np.nan), y), "NaN at row 5"),
        (lambda x, y: (put(x, (5, 0), np.inf), y), "is inf at row 5"),
        (lambda x, y: (x, y[:-3]), f"y has {N - 3} values but x has {N} rows"),
        (lambda x, y: (x[:0], y[:0]), "x has no rows"),
    ],
)
def test_response_and_covariates(fit, data, break_it, message):
    with pytest.raises(ValueError, match=message):
        fit("gaussian", *break_it(*data))


@pytest.mark.parametrize("fit", WEIGHTED + QUANTILE)
@pytest.mark.parametrize(
    "weights, message",
    [
        (np.ones(N - 3), f"weights has {N - 3} values but x has {N} rows"),
        (put(np.ones(N), 5, -1), "finite and >= 0; got -1 at row 5"),
        (put(np.ones(N), 5, np.nan), "finite and >= 0; got NaN at row 5"),
        (np.zeros(N), "weights are all zero"),
    ],
)
def test_weights(fit, data, weights, message):
    with pytest.raises(ValueError, match=message):
        fit("gaussian", *data, weights)


@pytest.mark.parametrize("fit", [additive, wrapper])
@pytest.mark.parametrize(
    "family, value, message",
    [
        ("poisson", -3, "y ≥ 0; got y=-3 at row 5"),
        ("negbin", -1, "y ≥ 0; got y=-1 at row 5"),
        ("tweedie", -1, "y ≥ 0; got y=-1 at row 5"),
        ("bernoulli", 2, r"y in \[0, 1\]; got y=2 at row 5"),
        ("gamma", 0, "y > 0; got y=0 at row 5"),
        ("scat", np.nan, "y is NaN at row 5"),
        ("poisson", np.nan, "y is NaN at row 5"),
    ],
)
def test_the_response_must_suit_the_family(fit, data, family, value, message):
    x, y = data
    with pytest.raises(ValueError, match=message):
        fit(family, x, put(np.ones(N), 5, value))


@pytest.mark.parametrize(
    "terms", [[TeTerm((0, 1), k=(4, 4))], [TpsTerm((0, 1), k=10)], [CrTerm(0, k=5, by=1)]]
)
def test_every_column_a_term_reads(data, terms):
    x, y = data
    with pytest.raises(ValueError, match="x column 1 is NaN at row 7"):
        gamrs.fit_additive("gaussian", put(x, (7, 1), np.nan), y, terms)


def test_a_missing_group_is_not_a_group(data):
    x, y = data
    groups = put(np.round(3 * x), (7, 0), np.nan)
    with pytest.raises(ValueError, match="x column 0 is NaN at row 7"):
        gamrs.fit_additive("gaussian", groups, y, [ReTerm(0)])


def test_columns_are_named_and_unread_ones_ignored(data):
    pd = pytest.importorskip("pandas")
    x, y = data
    frame = pd.DataFrame({"flat": 1.0, "lat": x[:, 0], "note": np.nan, "lon": x[:, 1]})
    read = Gam(terms=[CrTerm("lat", k=6), CrTerm("lon", k=6)]).fit(frame, y)
    np.testing.assert_array_equal(read.coef_, additive("gaussian", x, y).beta)
    frame.loc[7, "lon"] = np.nan
    with pytest.raises(ValueError, match='column "lon" is NaN at row 7'):
        Gam().fit(frame.drop(columns="note"), y)


def test_no_rows_left_after_the_unpenalised_coefficients():
    r = np.random.default_rng(1)
    x, y = r.normal(size=(6, 5)), r.normal(size=6)
    with pytest.raises(ValueError, match="6 of them unpenalised, but x has only 6 rows"):
        gamrs.fit_additive("gaussian", x, y, [CrTerm(i, k=4) for i in range(5)])


def test_a_constant_column(data):
    x, y = data
    with pytest.raises(ValueError, match="needs a column that varies; every value here is 1"):
        gamrs.fit_additive("gaussian", put(x, (slice(None), 1), 1), y, TERMS)
