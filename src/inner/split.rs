//! Products with a design matrix whose sparse columns (random-effect
//! indicators, `by`-scaled or not) are kept apart from its dense ones.
//!
//! `X'WX` costs `O(n·p²)` dense; with the sparse columns accumulated row by
//! row it costs `O(n·d²)` for the `d` dense columns, which for a factor with
//! hundreds of levels is the difference between seconds and milliseconds.
//! Results equal the dense products up to summation order.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::design::PenaltyBlock;

/// Below this many sparse columns the dense BLAS products are as fast.
const MIN_SPARSE_COLS: usize = 32;

#[derive(Clone)]
struct ColumnSplit {
    dense: Vec<usize>,
    sparse: Vec<usize>,
    /// `X[:, dense]`, contiguous.
    xd: Array2<f64>,
    /// CSR over the sparse columns: row `r` holds `cols/vals[row_ptr[r]..row_ptr[r+1]]`.
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl ColumnSplit {
    fn of(x: ArrayView2<f64>) -> Option<Self> {
        let (n, p) = x.dim();
        if p < MIN_SPARSE_COLS {
            return None;
        }
        let x_c = x.as_standard_layout();
        let rows = || x_c.as_slice().expect("standard layout").chunks_exact(p);
        let mut nnz = vec![0usize; p];
        for row in rows() {
            for (k, &v) in nnz.iter_mut().zip(row) {
                *k += (v != 0.0) as usize;
            }
        }
        let is_sparse: Vec<bool> = nnz.iter().map(|&k| 8 * k <= n).collect();
        let sparse: Vec<usize> = (0..p).filter(|&c| is_sparse[c]).collect();
        if sparse.len() < MIN_SPARSE_COLS {
            return None;
        }
        let dense: Vec<usize> = (0..p).filter(|&c| !is_sparse[c]).collect();
        let xd = x_c
            .select(Axis(1), &dense)
            .as_standard_layout()
            .into_owned();
        let total: usize = sparse.iter().map(|&c| nnz[c]).sum();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut cols = Vec::with_capacity(total);
        let mut vals = Vec::with_capacity(total);
        row_ptr.push(0);
        for row in rows() {
            for &c in &sparse {
                if row[c] != 0.0 {
                    cols.push(c);
                    vals.push(row[c]);
                }
            }
            row_ptr.push(cols.len());
        }
        Some(Self {
            dense,
            sparse,
            xd,
            row_ptr,
            cols,
            vals,
        })
    }

    fn row(&self, r: usize) -> std::ops::Range<usize> {
        self.row_ptr[r]..self.row_ptr[r + 1]
    }

    fn xd_row(&self, r: usize) -> &[f64] {
        row(&self.xd, r)
    }
}

/// The distinct rows of a design matrix that repeats them, as a smooth of one
/// covariate with few values does. Every product over the rows then takes sums
/// per distinct row first.
#[derive(Clone)]
struct RowGroups {
    /// The distinct rows, in order of first appearance.
    x: Array2<f64>,
    /// The distinct row each row is.
    of: Vec<u32>,
}

impl RowGroups {
    /// `None` unless at least half of the rows are repeats, or if there are too
    /// few rows to repay looking.
    fn of(x: ArrayView2<f64>) -> Option<Self> {
        let (n, p) = x.dim();
        if p == 0 || !(500..=u32::MAX as usize).contains(&n) {
            return None;
        }
        let x_c = x.as_standard_layout();
        let mut seen = HashMap::<Vec<u64>, u32>::new();
        let mut distinct = Vec::new();
        let mut of = Vec::with_capacity(n);
        let mut key = Vec::with_capacity(p);
        for row in x_c.as_slice().expect("standard layout").chunks_exact(p) {
            key.clear();
            key.extend(row.iter().map(|v| v.to_bits()));
            let g = match seen.get(&key) {
                Some(&g) => g,
                None => {
                    let g = seen.len() as u32;
                    if 2 * (g as usize + 1) > n {
                        return None;
                    }
                    seen.insert(key.clone(), g);
                    distinct.extend_from_slice(row);
                    g
                }
            };
            of.push(g);
        }
        let x = Array2::from_shape_vec((seen.len(), p), distinct).expect("whole rows");
        Some(Self { x, of })
    }

    /// `Σ v` over the rows equal to each distinct one.
    fn sums(&self, v: ArrayView1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.x.nrows());
        let o = out.as_slice_mut().expect("standard layout");
        for (&g, v) in self.of.iter().zip(&v) {
            o[g as usize] += v;
        }
        out
    }

    /// One value per distinct row, back to every row.
    fn spread(&self, v: Array1<f64>) -> Array1<f64> {
        self.of.iter().map(|&g| v[g as usize]).collect()
    }
}

/// How a dense design forms its products when not by one BLAS call.
#[derive(Clone, Copy)]
enum FastProducts<'a> {
    /// Row blocks, [`weighted_gram`].
    Blocked,
    Grouped(&'a RowGroups),
}

impl FastProducts<'_> {
    #[cold]
    #[inline(never)]
    fn xtwx(self, x: ArrayView2<f64>, w: ArrayView1<f64>) -> Array2<f64> {
        match self {
            Self::Blocked => weighted_gram(x, w),
            Self::Grouped(g) => weighted_gram(g.x.view(), g.sums(w).view()),
        }
    }

    #[cold]
    #[inline(never)]
    fn dot_vec(self, x: ArrayView2<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        match self {
            Self::Blocked => x.dot(&v),
            Self::Grouped(g) => g.spread(g.x.dot(&v)),
        }
    }

    #[cold]
    #[inline(never)]
    fn t_dot_vec(self, x: ArrayView2<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        match self {
            Self::Blocked => x.t().dot(&v),
            Self::Grouped(g) => g.x.t().dot(&g.sums(v)),
        }
    }

    #[cold]
    #[inline(never)]
    fn leverage(self, x: ArrayView2<f64>, m: ArrayView2<f64>) -> Array1<f64> {
        match self {
            Self::Blocked => dense_leverage(x, m),
            Self::Grouped(g) => g.spread(dense_leverage(g.x.view(), m)),
        }
    }
}

fn dense_leverage(x: ArrayView2<f64>, m: ArrayView2<f64>) -> Array1<f64> {
    let xm = x.dot(&m);
    Array1::from_shape_fn(x.nrows(), |r| xm.row(r).dot(&x.row(r)))
}

/// A design matrix shared by reference count, with its column split built
/// on first use: cloning it, and every [`DesignMatrix::split`], is free.
#[derive(Clone)]
pub struct DesignMatrix(Arc<DesignData>);

struct DesignData {
    x: Array2<f64>,
    split: OnceLock<Option<ColumnSplit>>,
    /// `X'WX` by [`weighted_gram`] and repeated rows grouped, see
    /// [`DesignMatrix::with_fast_products`].
    fast: bool,
    groups: OnceLock<Option<RowGroups>>,
}

impl DesignMatrix {
    pub fn new(x: Array2<f64>) -> Self {
        Self::build(x, false)
    }

    fn build(x: Array2<f64>, fast: bool) -> Self {
        Self(Arc::new(DesignData {
            x,
            split: OnceLock::new(),
            fast,
            groups: OnceLock::new(),
        }))
    }

    /// The same matrix with faster dense products that round differently.
    /// For a family whose search has been checked against mgcv with them: the
    /// last digits of `X'WX` can decide where a search stops.
    pub(crate) fn with_fast_products(&self) -> Self {
        Self::build(self.0.x.clone(), true)
    }

    /// `f` of the matrix, its products formed as this one's.
    pub(crate) fn map(&self, f: impl FnOnce(&Array2<f64>) -> Array2<f64>) -> Self {
        Self::build(f(&self.0.x), self.0.fast)
    }

    pub(crate) fn split(&self) -> SplitDesign<'_> {
        let x = self.0.x.view();
        let split = self.0.split.get_or_init(|| ColumnSplit::of(x));
        let fast = (self.0.fast && split.is_none()).then(|| {
            match self.0.groups.get_or_init(|| RowGroups::of(x)) {
                Some(g) => FastProducts::Grouped(g),
                None => FastProducts::Blocked,
            }
        });
        SplitDesign {
            x,
            split: split.as_ref().map(Cow::Borrowed),
            fast,
        }
    }
}

impl Deref for DesignMatrix {
    type Target = Array2<f64>;

    fn deref(&self) -> &Array2<f64> {
        &self.0.x
    }
}

impl From<Array2<f64>> for DesignMatrix {
    fn from(x: Array2<f64>) -> Self {
        Self::new(x)
    }
}

impl std::fmt::Debug for DesignMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.x.fmt(f)
    }
}

/// `X' diag(w) X`, a block of rows at a time so that the weighted copy stays in
/// cache, and only the blocks on or above the diagonal, then mirrored.
fn weighted_gram(x: ArrayView2<f64>, w: ArrayView1<f64>) -> Array2<f64> {
    /// Elements of the weighted copy: 128 KiB.
    const BLOCK: usize = 16 * 1024;
    const COLS: usize = 24;
    let (n, p) = x.dim();
    let mut out = Array2::<f64>::zeros((p, p));
    if n == 0 || p == 0 {
        return out;
    }
    let x = x.as_standard_layout();
    let rows = (BLOCK / p).clamp(64, 2048).min(n);
    let mut buf = Array2::<f64>::zeros((rows, p));
    for start in (0..n).step_by(rows) {
        let end = (start + rows).min(n);
        let xb = x.slice(s![start..end, ..]);
        let from = xb.as_slice().expect("standard layout").chunks_exact(p);
        let to = buf
            .as_slice_mut()
            .expect("standard layout")
            .chunks_exact_mut(p);
        for ((o, r), &wr) in to.zip(from).zip(w.slice(s![start..end])) {
            for (o, &v) in o.iter_mut().zip(r) {
                *o = v * wr;
            }
        }
        let wx = buf.slice(s![..end - start, ..]);
        for c in (0..p).step_by(COLS) {
            let e = (c + COLS).min(p);
            ndarray::linalg::general_mat_mul(
                1.0,
                &xb.slice(s![.., c..e]).t(),
                &wx.slice(s![.., c..]),
                1.0,
                &mut out.slice_mut(s![c..e, c..]),
            );
        }
    }
    for i in 0..p {
        for j in 0..i {
            out[[i, j]] = out[[j, i]];
        }
    }
    out
}

/// A borrowed design matrix plus, when it pays, its dense/sparse column split.
pub(crate) struct SplitDesign<'a> {
    x: ArrayView2<'a, f64>,
    split: Option<Cow<'a, ColumnSplit>>,
    /// Only ever set without a `split`.
    fast: Option<FastProducts<'a>>,
}

impl<'a> SplitDesign<'a> {
    /// For a bare view; a [`DesignMatrix`] keeps its split across calls instead.
    pub(crate) fn new(x: ArrayView2<'a, f64>) -> Self {
        Self {
            x,
            split: ColumnSplit::of(x).map(Cow::Owned),
            fast: None,
        }
    }

    pub(crate) fn is_split(&self) -> bool {
        self.split.is_some()
    }

    pub(crate) fn x(&self) -> ArrayView2<'a, f64> {
        self.x
    }

    /// `X' diag(w) X` and `X' diag(w) z`.
    pub(crate) fn xtwx_xtwz(
        &self,
        w: ArrayView1<f64>,
        z: ArrayView1<f64>,
    ) -> (Array2<f64>, Array1<f64>) {
        if self.split.is_none() && self.fast.is_none() {
            let xtw = super::weighted_xt_view(self.x, w);
            return (xtw.dot(&self.x), xtw.dot(&z));
        }
        (self.xtwx(w), self.t_dot_vec((&w * &z).view()))
    }

    /// `X' diag(w) X`.
    pub(crate) fn xtwx(&self, w: ArrayView1<f64>) -> Array2<f64> {
        let Some(s) = &self.split else {
            if let Some(fast) = self.fast {
                return fast.xtwx(self.x, w);
            }
            return super::weighted_xt_view(self.x, w).dot(&self.x);
        };
        let p = self.x.ncols();
        let mut out = Array2::<f64>::zeros((p, p));
        let wxd = &s.xd * &w.insert_axis(Axis(1));
        let gd = s.xd.t().dot(&wxd);
        for (a, &ca) in s.dense.iter().enumerate() {
            for (b, &cb) in s.dense.iter().enumerate() {
                out[[ca, cb]] = gd[[a, b]];
            }
        }
        let mut pos = vec![0usize; p];
        for (a, &ca) in s.sparse.iter().enumerate() {
            pos[ca] = a;
        }
        let d = s.dense.len();
        let mut cross = vec![0.0; s.sparse.len() * d];
        for r in 0..self.x.nrows() {
            let range = s.row(r);
            let xr = s.xd_row(r);
            for t in range.clone() {
                let ca = s.cols[t];
                let f = w[r] * s.vals[t];
                for (o, &x) in cross[pos[ca] * d..][..d].iter_mut().zip(xr) {
                    *o += f * x;
                }
                for u in range.clone() {
                    out[[ca, s.cols[u]]] += f * s.vals[u];
                }
            }
        }
        for (a, &ca) in s.sparse.iter().enumerate() {
            for (j, &cj) in s.dense.iter().enumerate() {
                out[[ca, cj]] = cross[a * d + j];
                out[[cj, ca]] = cross[a * d + j];
            }
        }
        out
    }

    /// [`Self::xtwx`], faster on a wide dense design and rounded differently.
    /// For the outer Hessian, which steers the search; the fit and the score
    /// keep `xtwx`, whose last digits can decide where a search stops.
    pub(crate) fn xtwx_blocked(&self, w: ArrayView1<f64>) -> Array2<f64> {
        if self.split.is_some() || self.fast.is_some() {
            return self.xtwx(w);
        }
        weighted_gram(self.x, w)
    }

    /// `X · v`.
    pub(crate) fn dot_vec(&self, v: ArrayView1<f64>) -> Array1<f64> {
        if let Some(fast) = self.fast {
            return fast.dot_vec(self.x, v);
        }
        let Some(s) = &self.split else {
            return self.x.dot(&v);
        };
        let mut out = s.xd.dot(&v.select(Axis(0), &s.dense));
        for (r, o) in out.iter_mut().enumerate() {
            for t in s.row(r) {
                *o += s.vals[t] * v[s.cols[t]];
            }
        }
        out
    }

    /// `X' · v`.
    pub(crate) fn t_dot_vec(&self, v: ArrayView1<f64>) -> Array1<f64> {
        if let Some(fast) = self.fast {
            return fast.t_dot_vec(self.x, v);
        }
        let Some(s) = &self.split else {
            return self.x.t().dot(&v);
        };
        let mut out = Array1::<f64>::zeros(self.x.ncols());
        let d = s.xd.t().dot(&v);
        for (j, &cj) in s.dense.iter().enumerate() {
            out[cj] = d[j];
        }
        for (r, &vr) in v.iter().enumerate() {
            for t in s.row(r) {
                out[s.cols[t]] += s.vals[t] * vr;
            }
        }
        out
    }

    /// `diag(X · A⁻¹S_jA⁻¹ · X')` for each penalty `S_j`.
    pub(crate) fn penalty_leverages(
        &self,
        a_inv: ArrayView2<f64>,
        s_list: &[Array2<f64>],
        blocks: &[PenaltyBlock],
    ) -> Vec<Array1<f64>> {
        if self.split.is_some() {
            return s_list
                .iter()
                .zip(blocks)
                .map(|(s_j, b)| {
                    let cols = a_inv.slice(s![.., b.range.clone()]);
                    let m = b
                        .times_s(cols, s_j.view())
                        .dot(&a_inv.slice(s![b.range.clone(), ..]));
                    self.leverage(m.view())
                })
                .collect();
        }
        let xa = self.x.dot(&a_inv);
        s_list
            .iter()
            .zip(blocks)
            .map(|(s_j, b)| {
                let xa_b = xa.slice(s![.., b.range.clone()]);
                let xa_s = b.times_s(xa_b, s_j.view());
                Array1::from_shape_fn(xa.nrows(), |r| xa_s.row(r).dot(&xa_b.row(r)))
            })
            .collect()
    }

    /// Leverages `diag(X · M · X')` for a `(p, p)` matrix `M`.
    pub(crate) fn leverage(&self, m: ArrayView2<f64>) -> Array1<f64> {
        if let Some(fast) = self.fast {
            return fast.leverage(self.x, m);
        }
        let Some(s) = &self.split else {
            return dense_leverage(self.x, m);
        };
        let m_d = m.select(Axis(0), &s.dense);
        let m_cd = m
            .select(Axis(1), &s.dense)
            .as_standard_layout()
            .into_owned();
        let m_dc = m_d.t().as_standard_layout().into_owned();
        let xm = s.xd.dot(&m_d.select(Axis(1), &s.dense));
        Array1::from_shape_fn(self.x.nrows(), |r| {
            let xr = s.xd_row(r);
            let mut h = dot(xr, row(&xm, r));
            for t in s.row(r) {
                let (c, v) = (s.cols[t], s.vals[t]);
                h += v * (dot(row(&m_cd, c), xr) + dot(row(&m_dc, c), xr));
                for u in s.row(r) {
                    h += v * s.vals[u] * m[[c, s.cols[u]]];
                }
            }
            h
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Row `r` of a standard-layout matrix.
fn row(a: &Array2<f64>, r: usize) -> &[f64] {
    let k = a.ncols();
    &a.as_slice().expect("standard layout")[r * k..][..k]
}

/// `A · B` without the zero products of a `B` that is dense only in a few
/// rows and columns, as `X'WX` is outside its random-effect block.
pub(crate) fn dot_sparse_cols(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
    let (p, q) = b.dim();
    let a_t = a.t().as_standard_layout().into_owned();
    let b_t = b.t().as_standard_layout().into_owned();
    let row_nnz = b
        .rows()
        .into_iter()
        .map(|r| r.iter().filter(|&&v| v != 0.0).count());
    let dense_rows: Vec<usize> = row_nnz
        .enumerate()
        .filter(|&(_, k)| 4 * k > q)
        .map(|(r, _)| r)
        .collect();
    let other_rows: Vec<usize> = (0..p).filter(|r| !dense_rows.contains(r)).collect();
    let mut out_t = b_t
        .select(Axis(1), &dense_rows)
        .dot(&a_t.select(Axis(0), &dense_rows));
    let mut dense_cols = Vec::new();
    for (c, b_col) in b_t.rows().into_iter().enumerate() {
        let nz: Vec<usize> = other_rows
            .iter()
            .copied()
            .filter(|&r| b_col[r] != 0.0)
            .collect();
        if 4 * nz.len() > p {
            dense_cols.push(c);
            continue;
        }
        let mut o = out_t.row_mut(c);
        for r in nz {
            o.scaled_add(b_col[r], &a_t.row(r));
        }
    }
    if !dense_cols.is_empty() {
        let rest = b_t
            .select(Axis(0), &dense_cols)
            .select(Axis(1), &other_rows)
            .dot(&a_t.select(Axis(0), &other_rows));
        for (j, &c) in dense_cols.iter().enumerate() {
            let mut o = out_t.row_mut(c);
            o += &rest.row(j);
        }
    }
    out_t.reversed_axes().as_standard_layout().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        (a - b).iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    #[test]
    fn split_products_match_dense() {
        let (n, levels, q) = (600, 60, 5);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut u = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let p = q + levels;
        let mut x = Array2::<f64>::zeros((n, p));
        for r in 0..n {
            for c in 0..q {
                x[[r, c]] = u() - 0.5;
            }
            // by-scaled indicator; some rows carry none
            if u() > 0.1 {
                x[[r, q + ((u() * levels as f64) as usize).min(levels - 1)]] = 1.0 + u();
            }
        }
        let w = Array1::from_shape_fn(n, |_| u() - 0.2);
        let v = Array1::from_shape_fn(n, |_| u());
        let b = Array1::from_shape_fn(p, |_| u());
        let m = Array2::from_shape_fn((p, p), |_| u());
        let design = DesignMatrix::new(x.clone());
        let xs = design.split();
        assert!(xs.split.is_some());
        assert!(std::ptr::eq(
            &**xs.split.as_ref().unwrap(),
            &*design.split().split.unwrap()
        ));

        let wx = &x * &w.view().insert_axis(Axis(1));
        assert!(max_abs(&xs.xtwx(w.view()), &x.t().dot(&wx)) < 1e-12);
        assert!(max_abs(&weighted_gram(x.view(), w.view()), &x.t().dot(&wx)) < 1e-12);
        assert!((&xs.dot_vec(b.view()) - &x.dot(&b))
            .iter()
            .all(|d| d.abs() < 1e-12));
        assert!((&xs.t_dot_vec(v.view()) - &x.t().dot(&v))
            .iter()
            .all(|d| d.abs() < 1e-12));
        let lev = x.dot(&m).dot(&x.t()).diag().to_owned();
        assert!((&xs.leverage(m.view()) - &lev)
            .iter()
            .all(|d| d.abs() < 1e-11));
        let mut s_re = Array2::<f64>::zeros((p, p));
        let mut s_sm = Array2::<f64>::zeros((p, p));
        for c in q..p {
            s_re[[c, c]] = 1.0;
        }
        for a in 1..q {
            for b in 1..q {
                s_sm[[a, b]] = 1.0 / (1 + a + b) as f64;
            }
        }
        let a_sym = &m + &m.t();
        let s_list = [s_re, s_sm];
        let blocks: Vec<PenaltyBlock> = s_list.iter().map(|s| PenaltyBlock::of(s.view())).collect();
        let dense = SplitDesign {
            x: x.view(),
            split: None,
            fast: None,
        };
        for (lev_s, lev_d) in xs
            .penalty_leverages(a_sym.view(), &s_list, &blocks)
            .iter()
            .zip(dense.penalty_leverages(a_sym.view(), &s_list, &blocks))
        {
            assert!((lev_s - &lev_d)
                .iter()
                .all(|d| d.abs() < 1e-10 * (1.0 + lev_d[0].abs())));
        }
        let g = xs.xtwx(w.view());
        assert!(max_abs(&dot_sparse_cols(m.view(), g.view()), &m.dot(&g)) < 1e-11);
    }

    #[test]
    fn grouped_products_match_dense() {
        let (n, p, levels) = (500, 6, 9);
        let x = Array2::from_shape_fn((n, p), |(r, c)| {
            (((r * 7) % levels + 1) as f64).powi(c as i32 - 2)
        });
        let w = Array1::from_shape_fn(n, |r| ((r * 31 % 17) as f64 - 3.0) / 10.0);
        let b = Array1::from_shape_fn(p, |c| c as f64 - 2.5);
        let m = Array2::from_shape_fn((p, p), |(a, b)| 1.0 / (1 + a + b) as f64);
        let design = DesignMatrix::new(x.clone()).with_fast_products();
        let xs = design.split();
        assert!(matches!(xs.fast, Some(FastProducts::Grouped(g)) if g.x.nrows() == levels));
        let close = |a: &Array1<f64>, b: &Array1<f64>| {
            let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!((a - b).iter().all(|d| d.abs() <= 1e-13 * scale));
        };
        let gram = x.t().dot(&(&x * &w.view().insert_axis(Axis(1))));
        close(
            &xs.xtwx(w.view()).flatten().to_owned(),
            &gram.flatten().to_owned(),
        );
        close(&xs.dot_vec(b.view()), &x.dot(&b));
        close(&xs.t_dot_vec(w.view()), &x.t().dot(&w));
        close(
            &xs.leverage(m.view()),
            &x.dot(&m).dot(&x.t()).diag().to_owned(),
        );

        let distinct = Array2::from_shape_fn((n, p), |(r, c)| (r + c) as f64);
        let design = DesignMatrix::new(distinct).with_fast_products();
        assert!(matches!(design.split().fast, Some(FastProducts::Blocked)));
    }
}
