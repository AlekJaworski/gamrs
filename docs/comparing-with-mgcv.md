# Comparing gamrs with mgcv

A fair comparison fits the same model in both. Most differences people find
come from comparing two different ones.

| gamrs | mgcv |
| --- | --- |
| `Gam(method="REML")` (default) | `gam(method = "REML")` |
| `Gam(method="fREML")` or `"bam"` | `bam(method = "fREML")` |
| `Gam(method="efs")` | `gam(method = "REML", optimizer = "efs")` |

**`gam` and `bam` give different answers in mgcv too.** They choose the
smoothing parameters by different criteria outside the Gaussian family. Compare
`REML` with `gam` and `fREML` with `bam`, never across.

In the R call:

- Give `method = "REML"`. `gam()` uses GCV by default.
- Match the basis. mgcv's `s(x)` is a thin-plate spline, `TpsTerm("x")` here;
  gamrs's default, `CrTerm("x")`, is `s(x, bs = "cr")`.
- Give the same `k` on both sides.
- For `te()` and `ti()`, the margins are `"cr"` in both.

Compare predictions, total edf and the REML score. Two fits can differ in their
smoothing parameters and still agree: when a term is a straight line, every
large λ gives the same curve. For Poisson, `reml_value_` under `REML` and
`efs` leaves out mgcv's constant Σ log(y!).

```r
library(mgcv)
m <- gam(y ~ s(x, bs = "cr", k = 10) + te(u, v, k = c(5, 5)),
         data = df, method = "REML")
predict(m); sum(m$edf); m$gcv.ubre
```

```python
g = Gam(terms=[CrTerm("x", k=10), TeTerm(cols=("u", "v"), k=(5, 5))]).fit(df, y)
g.predict(df); g.edf_total_; g.reml_value_
```
