//! Thin-plate regression splines, mgcv's `bs = "tp"`: a port of `tprs_setup`
//! and `predict_tprs` (mgcv `src/tprs.c`; Wood 2003, JRSSB 65:95-114).
//!
//! A full thin-plate spline has one radial function per distinct location and
//! `M` polynomials that its penalty leaves free. The regression spline keeps
//! the `k` directions of the radial part with the largest eigenvalues in
//! absolute value, less the `M` combinations that the polynomials already
//! span, and the polynomials themselves.
//!
//! λ and REML depend on the coefficients a basis is written in, not only on
//! the functions it spans, so the order of operations, the Householder vectors
//! and the column scaling follow mgcv's.

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, Axis};
use ndarray_linalg::{Eigh, UPLO};

use crate::error::{GamrsError, Result};
use crate::r_rng::RRng;
use crate::transform::r_mean;

/// mgcv's `xt$max.knots`: with more distinct locations than this, the radial
/// functions sit on a random sample of them, drawn with `xt$seed`.
const MAX_KNOTS: usize = 2000;
const SEED: u32 = 1;

/// Rows of the radial basis held at once when evaluating.
const BLOCK_ROWS: usize = 256;

#[cfg_attr(feature = "persistence", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
pub struct ThinPlateSpline {
    /// Means of the fitted covariates, subtracted before anything else.
    pub(crate) shift: Array1<f64>,
    /// `(locations, d)`: where the radial functions are centred.
    pub(crate) knots: Array2<f64>,
    /// `(locations + M, k)`: mgcv's `UZ`, from the radial functions and then
    /// the polynomials to the regression spline's columns.
    pub(crate) map: Array2<f64>,
}

/// A spline with its design at the fitted rows and its penalty.
#[derive(Debug)]
pub(crate) struct ThinPlateFit {
    pub spline: ThinPlateSpline,
    pub design: Array2<f64>,
    pub penalty: Array2<f64>,
}

/// Order of the penalised derivative: the smallest `m` with `2m > d + 1`.
fn penalty_order(d: usize) -> usize {
    d.div_ceil(2) + 1
}

/// Number of polynomials of degree below `m` in `d` variables, all unpenalised.
pub fn null_space_dim(d: usize) -> usize {
    let m = penalty_order(d);
    (0..d).fold(1, |dim, i| dim * (m + i) / (i + 1))
}

/// mgcv's `k` when `s()` is not given one: 10, 30 and 110 in 1, 2 and 3
/// dimensions.
pub fn default_k(d: usize) -> usize {
    null_space_dim(d) + [8, 27, 100][d.clamp(1, 3) - 1]
}

impl ThinPlateSpline {
    /// Fit the basis to the `(n, d)` covariates `x`.
    pub(crate) fn fit(x: ArrayView2<f64>, k: usize) -> Result<ThinPlateFit> {
        let (n, d) = x.dim();
        let null_dim = null_space_dim(d);
        if k <= null_dim {
            return Err(GamrsError::InvalidParameter(format!(
                "a thin-plate term in {d} dimension(s) needs k >= {}; got k={k}",
                null_dim + 1
            )));
        }
        let shift: Array1<f64> = x.columns().into_iter().map(r_mean).collect();
        let centred = &x - &shift;
        let sampled = sample_locations(centred.view());
        let (knots, row_of) = distinct_rows(sampled.as_ref().unwrap_or(&centred).view());
        let locations = knots.nrows();
        if locations < k {
            return Err(GamrsError::InvalidParameter(format!(
                "a thin-plate term has k={k} but its columns hold only {locations} distinct \
                 locations; lower k"
            )));
        }

        let radial = Radial::new(d);
        let powers = polynomial_powers(d);
        let e = radial.matrix(knots.view());
        // With as many locations as coefficients nothing is truncated, and mgcv
        // works with the radial functions themselves.
        let (u, eu, mut penalty) = if locations == k {
            (Array2::eye(k), e.clone(), e)
        } else {
            let (values, u) = largest_eigenpairs(e.view(), k)?;
            let eu = &u * &values;
            (u, eu, Array2::from_diag(&values))
        };

        // The radial part must not overlap the polynomials: T'Uδ = 0.
        let mut t = Array2::<f64>::zeros((locations, null_dim));
        for (mut row, knot) in t.rows_mut().into_iter().zip(knots.rows()) {
            polynomials(&powers, knot, row.view_mut());
        }
        let reflections = reflect_to_the_right(t.t().dot(&u));
        let free = k - null_dim;

        let mut map = Array2::<f64>::zeros((locations + null_dim, k));
        let mut top = u;
        reflections.apply_right(&mut top);
        map.slice_mut(s![..locations, ..free])
            .assign(&top.slice(s![.., ..free]));
        for i in 0..null_dim {
            map[[locations + i, free + i]] = 1.0;
        }

        reflections.apply_right(&mut penalty);
        penalty = penalty.reversed_axes();
        reflections.apply_right(&mut penalty);
        penalty.slice_mut(s![free.., ..]).fill(0.0);
        penalty.slice_mut(s![.., free..]).fill(0.0);

        let mut spline = Self { shift, knots, map };
        let mut design = if sampled.is_some() {
            spline.evaluate(x)
        } else {
            let mut at_knots = eu;
            reflections.apply_right(&mut at_knots);
            at_knots.slice_mut(s![.., free..]).assign(&t);
            at_knots.select(Axis(0), &row_of)
        };

        // Every column of the design gets root mean square 1.
        let rms = design.map_axis(Axis(0), |c| (c.dot(&c) / n as f64).sqrt());
        design /= &rms;
        spline.map /= &rms;
        penalty /= &rms;
        penalty = penalty.reversed_axes();
        penalty /= &rms;
        let penalty = (&penalty + &penalty.t()) / 2.0;
        Ok(ThinPlateFit {
            spline,
            design,
            penalty,
        })
    }

    /// `(n, k)` design at new rows of the same `d` covariates.
    pub(crate) fn evaluate(&self, x: ArrayView2<f64>) -> Array2<f64> {
        let radial = Radial::new(self.knots.ncols());
        self.evaluate_blocks(x, |r2, _| radial.value(r2), polynomials)
    }

    /// Derivative of [`Self::evaluate`] in covariate `axis`.
    pub(crate) fn d1(&self, x: ArrayView2<f64>, axis: usize) -> Array2<f64> {
        let radial = Radial::new(self.knots.ncols());
        self.evaluate_blocks(
            x,
            |r2, gap| 2.0 * gap[axis] * radial.slope(r2),
            |powers, at, out| polynomials_d1(powers, at, axis, out),
        )
    }

    /// `B · map`, where a row of `B` holds `radial(|x - knot|², x - knot)` for
    /// every knot, then the polynomials at `x`.
    fn evaluate_blocks(
        &self,
        x: ArrayView2<f64>,
        radial: impl Fn(f64, &[f64]) -> f64,
        polynomial: impl Fn(&[Vec<i32>], ArrayView1<f64>, ndarray::ArrayViewMut1<f64>),
    ) -> Array2<f64> {
        let (locations, d) = self.knots.dim();
        let powers = polynomial_powers(d);
        let knots = self.knots.as_standard_layout();
        let knots = knots.as_slice().expect("standard layout");
        let mut out = Array2::<f64>::zeros((x.nrows(), self.map.ncols()));
        let mut full = Array2::<f64>::zeros((BLOCK_ROWS.min(x.nrows()), self.map.nrows()));
        let mut gap = vec![0.0; d];
        for (rows, mut out) in x
            .axis_chunks_iter(Axis(0), BLOCK_ROWS)
            .zip(out.axis_chunks_iter_mut(Axis(0), BLOCK_ROWS))
        {
            let mut full = full.slice_mut(s![..rows.nrows(), ..]);
            for (row, mut full) in rows.rows().into_iter().zip(full.rows_mut()) {
                let at = &row - &self.shift;
                for (knot, f) in knots.chunks_exact(d).zip(full.iter_mut()) {
                    let mut r2 = 0.0;
                    for ((g, &a), &c) in gap.iter_mut().zip(&at).zip(knot) {
                        *g = a - c;
                        r2 += *g * *g;
                    }
                    *f = radial(r2, &gap);
                }
                polynomial(&powers, at.view(), full.slice_mut(s![locations..]));
            }
            out.assign(&full.dot(&self.map));
        }
        out
    }
}

/// The thin-plate radial function `η(r)`, taken at `r²`.
struct Radial {
    constant: f64,
    /// `η = constant · r^(2m-d)`, times `log r` when `d` is even.
    exponent: f64,
    even: bool,
}

impl Radial {
    fn new(d: usize) -> Self {
        use std::f64::consts::PI;
        let m = penalty_order(d);
        let half = d / 2;
        let factorial = |n: usize| (2..=n).map(|i| i as f64).product::<f64>();
        let even = d.is_multiple_of(2);
        let constant = if even {
            let sign = if (m + 1 + half) % 2 == 1 { -1.0 } else { 1.0 };
            sign / (2f64.powi(2 * m as i32 - 1)
                * PI.powi(half as i32)
                * factorial(m - 1)
                * factorial(m - half))
        } else {
            // Γ(d/2 - m) / √π, by the recurrence Γ(z) = Γ(z + 1) / z.
            let gamma = (0..m - (d - 1) / 2).fold(1.0, |g, i| g / (-0.5 - i as f64));
            gamma / (4f64.powi(m as i32) * PI.powi(half as i32) * factorial(m - 1))
        };
        Self {
            constant,
            exponent: m as f64 - d as f64 / 2.0,
            even,
        }
    }

    fn value(&self, r2: f64) -> f64 {
        if r2 <= 0.0 {
            return 0.0;
        }
        let power = self.power(r2, self.exponent);
        if self.even {
            self.constant * 0.5 * r2.ln() * power
        } else {
            self.constant * power
        }
    }

    /// `dη / d(r²)`.
    fn slope(&self, r2: f64) -> f64 {
        if r2 <= 0.0 {
            return 0.0;
        }
        let power = self.power(r2, self.exponent - 1.0);
        if self.even {
            self.constant * 0.5 * power * (1.0 + self.exponent * r2.ln())
        } else {
            self.constant * self.exponent * power
        }
    }

    /// `r2^exponent` for the whole and half exponents that occur.
    fn power(&self, r2: f64, exponent: f64) -> f64 {
        let whole = r2.powi(exponent.floor() as i32);
        if self.even {
            whole
        } else {
            whole * r2.sqrt()
        }
    }

    /// Every pair of knots: mgcv's `E`.
    fn matrix(&self, knots: ArrayView2<f64>) -> Array2<f64> {
        let n = knots.nrows();
        let mut e = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..i {
                let r2 = knots
                    .row(i)
                    .iter()
                    .zip(knots.row(j))
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                let v = self.value(r2);
                e[[i, j]] = v;
                e[[j, i]] = v;
            }
        }
        e
    }
}

/// Powers of each variable in each unpenalised polynomial, in mgcv's order
/// (`gen_tps_poly_powers`): the constant first.
fn polynomial_powers(d: usize) -> Vec<Vec<i32>> {
    let top = penalty_order(d) as i32 - 1;
    let mut powers = vec![0; d];
    (0..null_space_dim(d))
        .map(|_| {
            let current = powers.clone();
            for j in 0..d {
                if powers.iter().sum::<i32>() < top {
                    powers[j] += 1;
                    break;
                }
                powers[j] = 0;
            }
            current
        })
        .collect()
}

fn polynomials(powers: &[Vec<i32>], at: ArrayView1<f64>, mut out: ndarray::ArrayViewMut1<f64>) {
    for (o, powers) in out.iter_mut().zip(powers) {
        *o = powers.iter().zip(at).map(|(&p, a)| a.powi(p)).product();
    }
}

fn polynomials_d1(
    powers: &[Vec<i32>],
    at: ArrayView1<f64>,
    axis: usize,
    mut out: ndarray::ArrayViewMut1<f64>,
) {
    for (o, powers) in out.iter_mut().zip(powers) {
        *o = powers
            .iter()
            .zip(at)
            .enumerate()
            .map(|(j, (&p, a))| match (j == axis, p) {
                (false, _) => a.powi(p),
                (true, 0) => 0.0,
                (true, _) => p as f64 * a.powi(p - 1),
            })
            .product();
    }
}

/// `(I - u u')` factors, applied in order.
struct Reflections(Vec<Array1<f64>>);

impl Reflections {
    /// `a ← a H₁ H₂ …`
    fn apply_right(&self, a: &mut Array2<f64>) {
        for u in &self.0 {
            let au = a.dot(u);
            for (mut row, &au) in a.rows_mut().into_iter().zip(&au) {
                row.scaled_add(-au, u);
            }
        }
    }
}

/// mgcv's `QT`: reflections that take the rows of `a` to `[0, B]` with `B`
/// square, so that the leading columns of their product span `a`'s null space.
fn reflect_to_the_right(mut a: Array2<f64>) -> Reflections {
    let (rows, cols) = a.dim();
    let mut reflections = Vec::with_capacity(rows);
    for i in 0..rows {
        let last = cols - i - 1;
        let mut u = a.row(i).to_owned();
        u.slice_mut(s![last + 1..]).fill(0.0);
        let largest = u.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if largest > 0.0 {
            u /= largest;
        }
        let norm = u.dot(&u).sqrt().copysign(u[last]);
        u[last] += norm;
        let scale = norm * u[last];
        u *= if scale > 0.0 {
            scale.recip().sqrt()
        } else {
            0.0
        };
        let reflection = Reflections(vec![u]);
        reflection.apply_right(&mut a);
        reflections.extend(reflection.0);
    }
    Reflections(reflections)
}

/// The `m` eigenpairs of a symmetric matrix that are largest in absolute
/// value, in descending order: mgcv's `Rlanczos`. Its start vector is kept too,
/// because it decides which vector stands for a repeated eigenvalue, and
/// regularly spaced locations have those.
fn largest_eigenpairs(a: ArrayView2<f64>, m: usize) -> Result<(Array1<f64>, Array2<f64>)> {
    let n = a.nrows();
    let tol = f64::EPSILON.powf(0.7);
    let check_every = (m / 2).max(10).min((n / 10).max(1));
    let mut congruential = 1u64;
    let mut random_unit = || {
        let mut v = Array1::from_shape_simple_fn(n, || {
            congruential = (congruential * 106 + 1283) % 6075;
            congruential as f64 / 6075.0 - 0.5
        });
        v /= v.dot(&v).sqrt();
        v
    };
    let orthogonalise = |z: &mut Array1<f64>, q: ArrayView2<f64>| {
        for _ in 0..2 {
            let overlap = q.dot(&*z);
            z.scaled_add(-1.0, &q.t().dot(&overlap));
        }
    };

    let mut q = Array2::<f64>::zeros((1, n));
    q.row_mut(0).assign(&random_unit());
    let (mut diagonal, mut off) = (Vec::new(), Vec::<f64>::new());
    for j in 0..n {
        let mut z = a.dot(&q.row(j));
        diagonal.push(z.dot(&q.row(j)));
        orthogonalise(&mut z, q.view());
        let norm = z.dot(&z).sqrt();

        if (j >= m && j % check_every == 0) || j == n - 1 {
            let mut tridiagonal = Array2::from_diag(&Array1::from(diagonal.clone()));
            for (i, &b) in off.iter().enumerate() {
                tridiagonal[[i, i + 1]] = b;
                tridiagonal[[i + 1, i]] = b;
            }
            let (values, vectors) = tridiagonal
                .eigh(UPLO::Lower)
                .map_err(|e| GamrsError::Linalg(format!("thin-plate basis: {e}")))?;
            let chosen = largest_in_magnitude(values.view(), m);
            let spread = values[0].abs().max(values[j].abs());
            let converged = chosen
                .iter()
                .all(|&c| (norm * vectors[[j, c]]).abs() <= spread * tol);
            if converged || j == n - 1 {
                let vectors = vectors.select(Axis(1), &chosen);
                return Ok((values.select(Axis(0), &chosen), q.t().dot(&vectors)));
            }
        }

        // The search space is closed under `a`: carry on from a fresh vector.
        let exhausted =
            norm <= f64::EPSILON * n as f64 * diagonal.iter().fold(0.0, |s, d| d.abs().max(s));
        let next = if exhausted {
            let mut fresh = random_unit();
            orthogonalise(&mut fresh, q.view());
            let norm = fresh.dot(&fresh).sqrt();
            fresh / norm
        } else {
            z / norm
        };
        off.push(if exhausted { 0.0 } else { norm });
        q.push_row(next.view())
            .map_err(|e| GamrsError::Linalg(format!("thin-plate basis: {e}")))?;
    }
    unreachable!("the last pass returns")
}

/// Indices of the `m` values largest in absolute value, given ascending
/// values, in descending order.
fn largest_in_magnitude(ascending: ArrayView1<f64>, m: usize) -> Vec<usize> {
    let n = ascending.len();
    let (mut top, mut bottom) = (0, 0);
    while top + bottom < m {
        if ascending[n - 1 - top].abs() >= ascending[bottom].abs() {
            top += 1;
        } else {
            bottom += 1;
        }
    }
    (n - top..n).rev().chain((0..bottom).rev()).collect()
}

/// The distinct rows of `x` in ascending order, and where each row of `x` went.
fn distinct_rows(x: ArrayView2<f64>) -> (Array2<f64>, Vec<usize>) {
    let compare = |&a: &usize, &b: &usize| {
        x.row(a)
            .iter()
            .zip(x.row(b))
            .map(|(a, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    let mut order: Vec<usize> = (0..x.nrows()).collect();
    order.sort_by(compare);
    let mut firsts: Vec<usize> = Vec::new();
    let mut row_of = vec![0; x.nrows()];
    for &i in &order {
        if firsts.last().is_none_or(|last| compare(last, &i).is_ne()) {
            firsts.push(i);
        }
        row_of[i] = firsts.len() - 1;
    }
    (x.select(Axis(0), &firsts), row_of)
}

/// mgcv's knots when there are more than [`MAX_KNOTS`] distinct locations, or
/// `None` when every location is one. `uniquecombs(ordered = TRUE)` sorts rows
/// of two or more columns by their text, and `sample()` picks from that order.
fn sample_locations(x: ArrayView2<f64>) -> Option<Array2<f64>> {
    let (n, d) = x.dim();
    if n <= MAX_KNOTS {
        return None;
    }
    let distinct = if d == 1 {
        distinct_rows(x).0
    } else {
        let mut labelled: Vec<(String, usize)> = x
            .rows()
            .into_iter()
            .map(|row| row.iter().map(|&v| r_text(v)).collect::<Vec<_>>().join("*"))
            .zip(0..)
            .collect();
        labelled.sort();
        labelled.dedup_by(|b, a| a.0 == b.0);
        let rows: Vec<usize> = labelled.into_iter().map(|(_, i)| i).collect();
        x.select(Axis(0), &rows)
    };
    let locations = distinct.nrows();
    (locations > MAX_KNOTS).then(|| {
        let chosen = RRng::set_seed(SEED).sample(locations, MAX_KNOTS);
        distinct.select(Axis(0), &chosen)
    })
}

/// R's `as.character` of a double: 15 significant digits without trailing
/// zeros, in scientific notation where that is shorter.
fn r_text(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let scientific = format!("{v:.14e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent format");
    let exponent: i32 = exponent.parse().expect("exponent format");
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    let digits = mantissa.bytes().filter(u8::is_ascii_digit).count() as i32;
    let decimals = (digits - exponent - 1).max(0);
    let fixed = format!("{v:.*}", decimals as usize);
    let sign = if exponent < 0 { '-' } else { '+' };
    let scientific = format!("{mantissa}e{sign}{:02}", exponent.abs());
    if fixed.len() <= scientific.len() {
        fixed
    } else {
        scientific
    }
}

#[cfg(test)]
mod tests;
