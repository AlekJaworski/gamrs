//! What a fit refuses before it starts. A response, weights or covariates that
//! get past these are usable by every solver; each solver relies on that and
//! checks nothing itself.

use ndarray::{ArrayBase, ArrayView1, ArrayView2, Data, Dimension};

use crate::error::{GamrsError, Result};

/// The response and prior weights of a fit on `rows` rows.
pub(crate) fn check_response(
    rows: usize,
    y: ArrayView1<f64>,
    weights: Option<ArrayView1<f64>>,
) -> Result<()> {
    if rows == 0 {
        return refuse("x has no rows".into());
    }
    for (name, len) in [("y", Some(y.len())), ("weights", weights.map(|w| w.len()))] {
        if let Some(len) = len.filter(|&len| len != rows) {
            return refuse(format!("{name} has {len} values but x has {rows} rows"));
        }
    }
    check_finite("y", y)?;
    let Some(w) = weights else { return Ok(()) };
    // Without an early exit, which would stop the compiler from vectorising it.
    let no_negatives = w.fold(true, |so_far, &v| so_far & (v >= 0.0));
    if !(no_negatives && all_finite(&w)) {
        let usable = |v: f64| v.is_finite() && v >= 0.0;
        let row = w.iter().position(|&v| !usable(v)).unwrap_or(0);
        return refuse(format!(
            "weights must be finite and >= 0; got {} at row {row}",
            w[row]
        ));
    }
    if w.sum() == 0.0 {
        return refuse("weights are all zero".into());
    }
    Ok(())
}

/// The covariates a model reads: `cols` of `x`, called `name(col)`. Other
/// columns may hold anything.
pub(crate) fn check_columns(
    x: ArrayView2<f64>,
    cols: impl IntoIterator<Item = usize>,
    name: impl Fn(usize) -> String,
) -> Result<()> {
    let every_column_finite = all_finite(&x);
    for col in cols {
        if col >= x.ncols() {
            return refuse(format!(
                "a term reads column {col} but x has only {} columns",
                x.ncols()
            ));
        }
        if !every_column_finite {
            check_finite(&name(col), x.column(col))?;
        }
    }
    Ok(())
}

/// More coefficients than rows is a fit, as in mgcv: the penalties make up the
/// difference. Not where the `unpenalised` ones alone use up the rows, which
/// leaves nothing to estimate λ or the scale from.
pub(crate) fn check_size(rows: usize, coefficients: usize, unpenalised: usize) -> Result<()> {
    if coefficients > rows && unpenalised >= rows {
        return refuse(format!(
            "the model has {coefficients} coefficients, {unpenalised} of them unpenalised, \
             but x has only {rows} rows; drop a term"
        ));
    }
    Ok(())
}

/// NaN and infinity carry through a sum, which is several times cheaper than
/// looking at each value. A sum can also overflow, so then each is looked at.
pub(crate) fn all_finite<S, D>(values: &ArrayBase<S, D>) -> bool
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    values.sum().is_finite() || values.iter().all(|v| v.is_finite())
}

fn check_finite(name: &str, values: ArrayView1<f64>) -> Result<()> {
    if all_finite(&values) {
        return Ok(());
    }
    let row = values.iter().position(|v| !v.is_finite()).unwrap_or(0);
    let more = values.iter().filter(|v| !v.is_finite()).count() - 1;
    let more = match more {
        0 => String::new(),
        1 => " and 1 more row".into(),
        _ => format!(" and {more} more rows"),
    };
    refuse(format!(
        "{name} is {} at row {row}{more}; drop or fill missing values before fitting",
        values[row]
    ))
}

fn refuse(message: String) -> Result<()> {
    Err(GamrsError::InvalidParameter(message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array1};

    fn message(result: Result<()>) -> String {
        match result {
            Err(GamrsError::InvalidParameter(m)) => m,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn usable_inputs_pass() {
        let y = array![1.0, -2.0, 0.0];
        let w = array![0.0, 1.0, 2.0];
        check_response(3, y.view(), None).unwrap();
        check_response(3, y.view(), Some(w.view())).unwrap();
        let huge = Array1::from_elem(3, f64::MAX);
        check_response(3, huge.view(), Some(huge.view())).unwrap();
        check_size(3, 3, 3).unwrap();
    }

    #[test]
    fn each_refusal_names_the_problem_and_the_row() {
        let y = array![1.0, 2.0, 3.0];
        let check =
            |y: &Array1<f64>, w: &Array1<f64>| message(check_response(3, y.view(), Some(w.view())));
        let ones = Array1::ones(3);
        let nan = f64::NAN;
        for (got, want) in [
            (message(check_response(0, y.view(), None)), "x has no rows"),
            (
                check(&array![1.0], &ones),
                "y has 1 values but x has 3 rows",
            ),
            (
                check(&y, &array![1.0]),
                "weights has 1 values but x has 3 rows",
            ),
            (
                check(&array![1.0, nan, 2.0], &ones),
                "y is NaN at row 1; drop",
            ),
            (
                check(&array![nan, f64::INFINITY, nan], &ones),
                "y is NaN at row 0 and 2 more rows",
            ),
            (check(&y, &array![1.0, 1.0, -1.0]), ">= 0; got -1 at row 2"),
            (check(&y, &array![1.0, nan, 1.0]), ">= 0; got NaN at row 1"),
            (check(&y, &Array1::zeros(3)), "weights are all zero"),
            (
                message(check_size(5, 19, 5)),
                "19 coefficients, 5 of them unpenalised, but x has only 5 rows",
            ),
        ] {
            assert!(got.contains(want), "{got:?} does not say {want:?}");
        }
    }

    #[test]
    fn penalised_coefficients_may_outnumber_the_rows() {
        check_size(5, 19, 4).unwrap();
        check_size(5, 5, 5).unwrap();
    }

    #[test]
    fn only_the_columns_a_model_reads_must_be_finite() {
        let x = array![[1.0, f64::NAN], [f64::NEG_INFINITY, 2.0]];
        let name = |c: usize| format!("column {c}");
        check_columns(x.view(), [], name).unwrap();
        assert!(message(check_columns(x.view(), [1], name)).starts_with("column 1 is NaN at row 0"));
        assert!(
            message(check_columns(x.view(), [0], name)).starts_with("column 0 is -inf at row 1")
        );
        assert!(message(check_columns(x.view(), [2], name)).contains("only 2 columns"));
    }
}
