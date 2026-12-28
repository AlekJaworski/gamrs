# Changelog

All notable changes to **gamrs** are documented here. The format is loosely
based on [Keep a Changelog](https://keepachangelog.com/); this project is in
beta (`0.x`), so minor bumps may carry breaking changes until the 1.0 surface
is locked. Versions correspond to the published PyPI wheels.

## [Unreleased]

## [0.27.0] — 2026-12-28

### Changed

- **`fit_quantile(preset="fast_oos")` calibrates σ as R's qgam does**, the fit
  `sigma="qgam"` gives, then shifts it to the target coverage as before. It used
  the loss smoothness `co` as σ, typically several times too small, so since
  0.15.2 its curves followed noise: on simulated noise around a flat level its
  median fit had 6.6 degrees of freedom, and now has 2.0, a straight line.
  Predictions change. A fit takes about twice
  the CPU instructions, and `co_` no longer equals `sigma_`. Pass `sigma=`
  to choose σ yourself.
- **`preset="fast_oos"` no longer needs scipy**, and no longer switches to another
  σ rule, without saying so, when scipy is missing.
- **`sigma="qgam"` takes every `design`**, and treats columns as `Gam` does: constant
  ones are dropped, two-valued ones become linear.
- **Quantile fits need up to 25% fewer CPU instructions** for the same numbers, bit
  for bit: values that one Newton step already had are no longer computed again.

### Fixed

- **`sigma="qgam"` panicked on a model with no smooth term**, and failed on a `y`
  the model fits exactly.

### Added

- `proofs/`: Lean proofs of the scaled t's derivatives, and a test of the Rust
  against them.

## [0.26.0] — 2026-12-28

### Fixed

- **Binomial, Poisson and negative binomial `REML` searches use the exact
  Hessian.** It left out how the weights and coefficients move with the smoothing
  parameters to second order, and with θ at all, so some fits crawled: on 840
  small simulated datasets two stopped at the 200-iteration limit where mgcv took
  about ten. Fits with one clear minimum give the same answer: over the
  comparison models no prediction moves by more than 0.023% of the largest. CPU
  instructions fall by 5% over all of them, but a binomial or Poisson fit that
  already took few steps costs about 10% more, 23% at worst.
- **`stop_reason_` said "step failed" on fits that had converged**, 58 of 1,344
  simulated ones. It now applies mgcv's own gradient bar.
- **A shape parameter at its bound no longer spoils the last steps of the
  others**, as when scaled-t errors are close to normal.

### Added

- `proofs/`: Lean proofs of the formulas behind that Hessian.

## [0.25.2] — 2026-12-28

### Fixed

- **Models with more coefficients than rows fit again.** 0.25.0 refused them,
  wrongly citing mgcv: mgcv fits them, and so did gamrs up to 0.24.1. A
  model is now refused only where its unpenalised coefficients alone use up the
  rows.
- **Gaussian `REML` fits with a few extreme covariate values could be badly
  wrong.** Where a smooth is flat its λ heads to infinity, and rounding in the
  penalty's null space then outweighed the data: the search ended on
  "step failed", up to 17 sd from mgcv's fit. These fits now run in mgcv's total
  penalty space, as quantile fits already did. On 960 fits of real data against
  mgcv, 5 were off by more than 0.8 sd somewhere; now none is by more than 0.08,
  and there gamrs's REML is the lower. Other fits' predictions move by at most 1e-8 of
  their size. Small Gaussian fits take 10-20% more CPU instructions.
- **Tweedie with `p` estimated could settle on the wrong `p`.** The criterion
  can have two minima in `p`; the search now starts from mgcv's scale and no
  longer jumps to the end of the range. On 36 simulated datasets, 5 had a REML up
  to 9 worse than mgcv's; now none is worse by more than 0.002. Single fits take
  between a quarter fewer and twice as many CPU instructions.
- **Negative binomial reported convergence with θ still moving** when counts are
  nearly Poisson, up to 0.14 REML short of mgcv on 6 of 24 simulated datasets.
  θ and the smoothing parameters are now searched together, and all 24 agree.
- **Gamma fits with most responses near zero failed or came out far too high**,
  with either link. The first step of the inner fit was taken unchecked; it is now
  held against the constant model, as mgcv does.
- **Binomial, Poisson and other log- and logit-link fits hold the fitted mean
  where R does.** A row fitted far into the tail got a growing weight instead of a
  vanishing one, so data that a term separates perfectly could end far from the
  optimum.
- **Every family's `REML` fit runs in mgcv's total penalty space**, and the scaled-t
  and Tweedie smoothing parameters are no longer capped early, which ended some
  fits on "step failed". On 351 comparison fits, predictions move by at most 0.1%
  of the largest value, and by less than 0.001% on all but seven.

## [0.25.1] — 2026-12-23

### Changed

- **Scaled-t fits under `REML` are faster again.** CPU cycles against 0.25.0
  on 6,000 rows: about 20% fewer for an 11-term fit, 35% fewer for
  one-smooth fits. The cross-products run in cache-sized blocks, and over the
  distinct rows when a covariate repeats its values. On 184 scaled-t fits of
  real data the gap to mgcv's own fits is the same as 0.25.0's. `bam` fits do not change.

- **Quantile fits are faster.** Each inner fit starts from the last one, as in
  mgcv, and repeated covariate values are grouped. CPU cycles on 5,000 rows:
  25% fewer for a one-smooth `fast_oos` fit, 40% fewer for a one-smooth
  qgam-calibrated fit with k = 30, 50-75% fewer with four smooths. Rust:
  `ArmijoElfInner` has a new field, `last_beta`.

### Fixed

- **Quantile fits with an extreme covariate value could be badly wrong.** Where
  one row alone informs a coefficient, the inner solve could stop far from the
  minimum and report convergence. Of 180 fits of real data against qgam 2.0.0,
  4 were off by more than twice the response's sd somewhere; now the largest
  gap is 0.4% of it.
- **`reml_value_` of prior-weighted scaled-t fits under `REML`.** It was off
  by `(Σw − n)·log sd(y)`. The fits were right.

## [0.25.0] — 2026-12-22

### Added

- **Fits say why their smoothing-parameter search stopped.** `stop_reason_`
  is mgcv's `outer.info$conv`: `"full convergence"`, `"step failed"` or
  `"iteration limit reached"`; `outer_grad_norm_` is the largest
  `|∂REML/∂θ|` where it stopped. A loaded model has neither (`None`): they
  are not saved, so models saved by earlier versions still load. Rust:
  `FittedGam::stop`, `OuterFit::stop`.

### Changed

- **`converged_` is `False` when the search stopped where the REML could
  still fall.** After a failed step, or at the iteration limit, a fit used to
  count as converged when its gradient was below 1e-3 of the score, a bar
  200 times looser than mgcv's. It now counts when the step it would take
  next, by the quadratic model, lowers the REML by no more than the
  score-change tolerance. On 840 varied fits and the 352 comparison fits,
  three flags change, all to `False`, and every number is unchanged: two
  orderings of one negative binomial fit that stopped 1.4e-4 REML units above
  a lower point, and a weighted quasibinomial fit that stopped 0.15 in log λ
  short of mgcv's.

- **`TpsTerm` is now mgcv's thin-plate regression spline.** It was a different
  basis: its knots were evenly spaced rows, so shuffling the rows moved
  predictions, and its penalty also shrank straight-line trends, so a flat
  plane cost about 25 effective degrees of freedom where mgcv's costs 3.
  Fits with a `TpsTerm` change. Fourteen mgcv 1.9-4 fits (1 to 3 columns,
  repeated locations, more than 2000 locations, Gaussian, Poisson and
  scaled-t, `select`, `gam` and `bam`) agree to 1e-8 of the fitted values'
  standard deviation, or 1e-5 where REML is nearly flat in λ and both
  programs stop short of its minimum.
  - The default `k` is mgcv's: 10, 30 and 110 for 1, 2 and 3 columns, where it
    was `10 * len(cols)`.
  - One column is allowed: `TpsTerm("x")` is mgcv's default `s(x)`.
  - `select=True` adds a thin-plate term's null-space penalty.
  - `k` above the number of distinct locations is an error, as in mgcv.
  - Models saved with the old basis load and predict as before.
- **Fits refuse inputs they cannot use**, with a `ValueError` that names the
  problem and the row. Every entry point runs the same check: `Gam`, `GAM`,
  `fit_additive`, `fit_quantile`, `fit_gaulss`, `fit_shash` and the Rust
  functions.
  - NaN or infinity in `y`, or in a column the model reads, used to give a
    LAPACK error or a fit with `converged_=False`; under Poisson and scaled-t
    that fit's predictions were finite and looked usable. gamrs does not drop
    such rows as mgcv does. A NaN in a random effect's column was fitted as a
    group of its own.
  - Negative and all-zero weights used to fit and report convergence. Weights
    of the wrong length panicked in `fit_additive`.
  - More coefficients than rows is an error, as in mgcv.
  - `fit_gaulss` raises `RuntimeError` for a numerical failure, as the other
    fits do, where it raised `ValueError`.
- **`reml_value_` equals mgcv's for Poisson and grouped binomial fits** under
  `REML` and `efs`. It left out `Σ log y!` and `Σ log choose(w, wy)`, which
  depend only on the data. The fits are the same to the last bit.
- Rust: every derivative of `Link`, `VarianceFn` and `Loss` is a required
  method. The defaults returned 0, so a family that forgot one compiled and
  fitted with the wrong weights. `LogitLink` had no third or fourth derivative;
  no fit used them.

- **Scaled-t fits are faster.** On 6,000 rows, CPU cycles against the previous
  build: one-smooth fits take about 39% fewer under `REML` and 30% fewer under
  `fREML`; an 11-term `REML` fit takes about 26% fewer. The outer Hessian
  solves once where it solved for every pair of smoothing parameters, the
  inner fit computes each deviance once, and the Hessian's cross-products run
  in cache-sized blocks. Of 352 comparison fits the 276 outside scaled t,
  Tweedie and `ocat` are bit-identical; predictions of the others move by at
  most 3e-6 of their largest value.

### Fixed

- **Weighted `quasipoisson` and `quasibinomial` fits are mgcv's.** Their
  scale term counted each row with its prior weight, `Σw·log φ`, where mgcv
  counts rows, `Σ log(φ/wᵢ)`. Unweighted fits were right. Weighted ones
  stopped on a failed step short of mgcv's λ: on 600 rows with weights in
  0.5-2, quasibinomial had 11.54 effective degrees of freedom against mgcv's
  10.62. They now agree to 1e-5 sd of the predictor. With binomial trial
  counts as weights (2,000 rows, 5-30 trials) REML took 112 iterations to
  mgcv's answer and now takes 4, and `efs` agrees with mgcv's `efs` to 8e-8
  instead of 3e-6. The reported REML of every quasi fit still differs from
  mgcv's by `n·log(2π)/2`.
- **Tensor smooths (`te`) for scaled t, negative binomial, Tweedie and
  `ocat`, and for every family under `method="efs"`.** A tensor's margins
  penalise the same coefficients; these paths added the margins' ranks where
  REML needs the rank of the sum, and smoothed too much. On 600 rows with
  `te(a, b, k=5)` the t fit had 18.48 effective degrees of freedom against
  mgcv's 19.64, Tweedie 8.42 against 10.09, and Bernoulli under `efs` 4.00
  against 7.19. They now match mgcv: edf to 1e-3, the predictor to 1e-4 sd.
  Gaussian, Poisson and Bernoulli under REML were right and do not move.
- **`TiTerm` has all its coefficients.** It centred each margin, as mgcv
  does, and then constrained the product once more, which mgcv does not. Every
  `ti` fit had one coefficient too few and was up to 0.7 sd of the predictor
  from mgcv. Saved models still predict what they did.
- **`ocat` fits are mgcv's.** Ordered-categorical models had a solver of their
  own that penalised directions mgcv leaves free, counted each penalty's rank
  one short, and kept the gaps between cut points below 20. With two smooths
  λ could be out by a factor of 30,000. They now run through the solver every
  other family uses, with exact derivatives. Five mgcv fits (3 to 5 categories,
  weights, a rare category) agree to 2e-4 of the predictor's standard
  deviation where a term is a straight line and to 1e-9 elsewhere, and fits
  take up to 90% fewer instructions.
  - Categories that a smooth separates exactly have no best fit, and mgcv
    mostly stops with an error. gamrs returns a usable fit, now often with
    `converged_=False`.
  - Removed: the native `evaluate_reml_at_ocat`, and in Rust the `OcatInner`
    solver, its builder, and `OcatLoss`'s public fields (use `alpha()` and
    `n_cats()`).
- **Steps in the Tweedie series' p-derivative.** `digamma` and `trigamma`
  stopped their asymptotic series too early and were off by up to 1.2e-10
  and 1.9e-10, with a jump each time the argument crossed an integer below 7.
  Through the Tweedie series' `∂log W/∂p` this left steps of 2e-6 in
  `Σ ∂log W/∂p` on a 3000-row fit, at p values shared by every row. Both now
  recur to x ≥ 10 and sum the series through `x⁻¹⁴`/`x⁻¹⁵` (within 1.4e-15 of
  exact); the largest step falls to 9e-10, the size of the sum's rounding.
  The series also starts from mgcv's term (the nearest integer to
  `y^(2−p)/(φ(2−p))`, not its floor). Tweedie `tw()` bam parity against
  mgcv moves at the 1e-9 level (3000-row 1-D fit: fitted 1.3e-12 → 5.2e-10,
  scale 2.5e-11 → 4.2e-9, p 9.2e-11 → 1.2e-11; weighted 2-D fit: every gap
  to ≤ 3e-15). Gamma, negative binomial and scaled-t also use these
  functions; the 1-D Gamma fit's gap to mgcv goes 1.99e-9 → 1.97e-9 and the
  negative binomial's is unchanged.

## [0.24.1] — 2026-12-15

### Fixed

- **qgam calibration failing with "sandwich precision not positive
  definite"** where the quantile has no trend in x. REML then sends the
  smooth to its linear null space, and qgam's warm-started calibration raises
  λ by a factor of about e at every σ it tries. In the design's basis the
  penalty is zero on its null space only to rounding (relative 1.7e-16, of
  either sign), which λ beyond 1e13 turns into curvature: the penalised
  deviance went negative, the REML score fell where mgcv's is flat, the ELF
  fit ran λ out to 1e19 with every working weight zero, and the sandwich
  precision was singular. ELF fits now run in mgcv's total penalty space
  (`gam.setup`'s `U1`): each smooth's coefficients rotated onto the
  eigenvectors of its total penalty, with the null-space rows and columns
  exactly zero. On 74 real one-smooth screens (k = 30, τ = 0.1 and 0.98) where
  0.24.0 failed, all 148 fits now run and match qgam 1.3.4 to 7.1e-5 in the
  fitted quantile (values near 1). On the first 42, log σ is within 2.2e-3,
  the largest gap where the loss is flat in σ and the curves agree to 1.5e-7.
  On 26 that passed, the fits move by at most 1.1e-8 and cost about 2% more
  instructions. On the failing screens, the fits 0.24.0 did finish took
  about three times the instructions they take now.

## [0.24.0] — 2026-12-04

### Added

- **Weighted quantile (ELF) fits.** Prior weights on `Gam.fit(sample_weight=)`,
  `GAM.fit(weights=)`, `fit_additive(weights=)`, the native fits,
  `fit_quantile(weights=)` and `tune_quantile_sigma(weights=)` (and Rust
  callers of the ELF driver and `ArmijoElfInner`) are honoured instead of
  refused. Each weight multiplies its row's ELF loss, as in
  `gam(..., family = elf(qu, co, theta), weights = w)`: deviance, working
  weights, their η-derivatives (including the exact log|A| Hessian) and the
  saturated likelihood. They are not normalised, as in mgcv: scaling every
  weight by `c` is the fit at σ/c. At a fixed (σ, co) the fitted quantile
  matches mgcv to 7e-8 (1-D) and 5e-11 (2-D) of the curve's range, with five
  and three zero weights. The CV σ search fits each fold with its weights and
  scores the weighted held-out pinball loss. Weights must be finite and
  ≥ 0, not all zero. `coverage_calibrate` and the presets, whose coverage
  shift and SHASH σ are unweighted, raise with weights.
- **`fit_quantile(sigma="qgam", weights=)`** and
  `gamrs::fit_quantile_qgam_weighted` reproduce `qgam(..., argGam =
  list(weights = w))`, 2.0.0 and 1.3.4, both pilots. qgam applies the weights
  only in part, and so does gamrs: the Gaussian pilot, the ELF fits and the
  calibration's per-row scores are weighted, while `err` (an unweighted SHASH
  fit to every pilot residual, zero-weight rows included, with that count as
  its sample size), the calibration's design moments `E(xx')`, `E(x)E(x)'` and
  1.3.4's starting residual quantile are not. Against qgam on two synthetic
  cases with zeros among the weights (raw units, 8 fixtures): log σ within
  2e-5, the curve within 3.4e-6 of max|y| (≤ 6e-8 on six of the eight), `err`
  within 2.4e-4 relative — the largest gap, on one GCV case, is qgam's BFGS
  stopping early on a flat SHASH likelihood; against qgam's own `err` with
  that fit converged it is within 4e-6 (2e-8 on the other six). The default
  `qgam_units="standardized"` divides `y` by its weighted sd and stays exactly
  equivariant in `y` (log σ shift within 2e-11 of ln c, curve within 3e-12).
  All-one weights reproduce the unweighted fits (the ELF fit bit for bit; the
  qgam calibration to 3e-13 in log σ).

### Changed

- **`Gam(auto_k=True)` grows k by mgcv's `k.check` index.** Its k-index
  is now k.check's own: the family's deviance residuals (`residuals.gam`'s
  default, prior weights in), ordered by the smooth's covariate,
  `mean(diff(r)²) / 2 / mean(r²)`. For a non-Gaussian family it used to read
  `y − η`, response minus link-scale predictor, and divide by `Var(r)`. On the
  R reference fits the new index equals k.check's to 1e-12 at mgcv's fit and
  to 2e-8 at gamrs's own; `k'` matches exactly and edf to 2e-7. On 40
  non-Gaussian smooths (poisson, Gamma(log), binomial, nb, tw; n 500–3000) at
  k=10 the old index was up to 0.53 away from k.check's (a binomial smooth:
  0.44 against 0.97), and its under-fitted verdict (index < 0.95) agreed with
  k.check's for 19 of them; it now agrees for all 40. gamrs uses every row
  and computes no p-value, where k.check subsamples 5000 rows and runs a
  shuffle test.

  A smooth now grows (by `ceil(knots_increase_ratio·k)`, same caps and
  `auto_k_max_iter`) only when its index is below `1 - k_index_margin` **and**
  its edf is above 0.8 of k.check's `k'`, mgcv's own reading of a low index
  ("especially if the reported edf is close to k'"). A smooth whose last
  growth raised its index by less than 0.01 grows no further. The index alone
  does not do: Poisson deviance residuals have a nonzero mean, which holds it
  under 0.95 at any k, and a 2-smooth Poisson fit at n = 3000 (edf 6.4 and 2.3
  of 9) grew both smooths to 50 in 400 ms; it now stays at k=10 in one pass,
  19 ms. On the 48 benchmark smooths 18 grow, all of them with edf 7.7–9.0 of
  9 at k=10, and each took up the larger basis (edf up by 2.4–4.9). 0.23.0
  grew 27, 9 of them with edf under 0.8·k'. Median auto_k fit time per family
  against 0.23.0: binomial 5 ms (was 135), Gamma 8 (94), poisson 11 (54),
  gaussian 6 (8), tw 54 (62), nb 26 (16; it now grows its wiggly smooths).
  `auto_k_trace_` gains k.check's `k_prime` and `edf` columns. **Fitted
  models change** for non-Gaussian and weighted `auto_k` fits; unweighted
  Gaussian fits are unchanged. ocat and elf keep `y − η`. The native `deviance_residuals` and
  `Gam.k_check_residuals` expose the residuals.

  The R GamFitter-style k loop never changes k: it grows a smooth when
  `edf − 2 > k'`, and a smooth's edf is at most its coefficient count `k'`.
  `auto_k=False` reproduces it; `auto_k=True` is mgcv's k.check verdict.

### Fixed

- **Gaussian REML fits with zero prior weights** counted the zero-weight rows
  in `n − Mp` and in the saturated likelihood, so their smoothing parameters
  differed from mgcv's (log λ 3.524 vs 3.536 on a 400-row case with five
  zeros). The criterion now drops them, as mgcv does, and the reported scale
  is mgcv's `RSS/(n − edf)` over all rows: edf, log λ and scale match mgcv
  1.9.4 to its printed 7 digits. Fits without zero weights are unchanged; a
  weighted Gaussian fit's REML value now includes mgcv's `½Σ log wᵢ`.

## [0.23.0] — 2026-12-04

### Fixed

- **`Gam(family="Gamma", link="log")` fitted the inverse link.** It warned
  and replaced the link with Gamma's default (inverse). It now fits the log
  link, the same as `family="gamma"`, matching mgcv's
  `bam(family = Gamma(link = "log"), method = "fREML")` to 5e-13%; saved
  models reload with it. `family="gamma", link="inverse"` likewise fits the
  inverse link. Other non-default links raise.
- **`Gam(family="quantile", tau=0.9)` fits the 0.9 quantile.** `tau` used to
  land in the unrecognised-keyword bin, with a generic warning, and the fit
  was the median.
- **Weighted quantile fits raise.** `sample_weight` / `weights` on any
  quantile (ELF) fit (`Gam.fit`, `GAM.fit`, `fit_additive`, the native fits,
  and Rust callers of the ELF driver and `ArmijoElfInner`) used to be
  ignored without a word. They are refused with "weighted quantile (ELF)
  fits are not supported yet".
- `fit_quantile(sigma=-0.1)` (and a negative `elf_sigma` / `elf_lambda` on the
  native fits) raises. It used to fall back to the data-derived σ while
  `sigma_` reported the negative value.
- The CV σ search no longer reads every error as a +inf loss. A fold that
  fails numerically still scores +inf, but a bad design or argument is
  raised, and a search where every fit failed raises instead of returning an
  arbitrary σ.
- `predict(scale="response")` on a subset view of a `family="Gamma"` model
  applies the inverse link. It used to return η.
- The native `fit` refuses an `x` with more than one column. It read column 0
  and dropped the rest.

### Changed — breaking

Options that would have no effect in a call now raise instead of being
ignored (unknown keywords to `Gam` raise `TypeError`, the rest `ValueError`
naming the option and why it does nothing there). Only options the caller
passed are checked, so defaults never raise.

- Family options for another family: `Gam(sigma2=, tweedie_p=, negbin_theta=,
  tau=)`, and `theta` / `nu` / `sigma2` / `tweedie_p` / `tweedie_phi` / `r` /
  `tau` / `elf_sigma` / `elf_lambda` on the native `fit` / `fit_additive`
  (and so `GAM.fit` and `gamrs.fit_additive`). `tweedie_phi` under `bam=True`.
- `k` with `design="re"` (native `fit`, `GAM`).
- `fit_quantile`: `K_folds` / `brent_bracket` / `seed` / `xatol` when σ is
  fixed, `"qgam"` or set by `preset="fast_oos"`; `coverage_calibrate=False`
  with a preset; `k` / `design` with `terms=` (also `tune_quantile_sigma`,
  whose `info["k"]` is now None there).
- `fit_quantile_lss` `k` / `design` / `k_scale` and `fit_gaulss` `k` /
  `k_scale` when explicit terms replace them.
- `predict(type="terms", scale=...)` with a scale other than `"link"`;
  `predict_ci(predictor=, n_samples=, seed=)`; `predict_diff(n_samples=,
  seed=)`. `predict`'s `scale` default is now `None` (= `"response"`).
- `Gam` with `terms=`: `design`, `k_default`, `predictor_basis_map`,
  `term_pc_mapping`, and, unless auto-k runs, `min_k`, `k_cap_offset`,
  `term_k_mapping`.
- `k_index_margin`, `max_k_auto`, `auto_k_max_iter`, `knots_increase_ratio`
  when auto-k does not run (`auto_k=False`, or no CR smooth to grow).
- `term_k_mapping` / `term_pc_mapping` / `predictor_basis_map` keys that
  match no column (or a column dropped as constant), and `term_k_mapping` /
  `term_pc_mapping` entries for a `re` or parametric column.
- `Gam(link=)` other than the family's canonical link, `discrete=True`,
  `nthreads=`, and unrecognised keywords: they used to warn and be ignored.

Unchanged: `target`, `min_points_to_save`, `max_points_to_save` and
`consider_categorical` stay accepted, as documented no-ops for R
GamFitter-style callers. `method="efs"` and `method="fREML"` still warn and
fit by REML where their optimiser does not cover the model, and a
`term_pc_mapping` entry on a column the data demote to a parametric term
still warns.

## [0.22.0] — 2026-12-04

### Added

- **`fit_quantile(sigma="qgam")` and `gamrs::fit_quantile_qgam`: the ELF
  learning rate σ chosen as `qgam::qgam()` chooses it by default** (qgam
  2.0.0 `tuneLearnFast` with the `calFast` loss). A Gaussian pilot sets
  the loss smoothness `err` from a SHASH fit to its residuals; Brent, inside
  qgam's bracket expansion, minimises the calibration loss over log σ. The
  Brent searches are `OuterSolver`s (`Brent`, `BracketedBrent`) and the loss
  is a `ScoreDerivatives`, so there is no separate engine. With the 5-fold CV
  σ the curve was 0.5–3.9% from qgam's on five real datasets (n ≈ 2000, qu
  0.1 and 0.98) and 18% on a 4-smooth `k = 5` model; the parity this release
  reaches is in the tables below.
  Differences from qgam, on purpose: the pilot is REML (qgam's default is
  GCV.Cp); the SHASH fit is solved to convergence; each loss evaluation keeps
  the lower-REML of a cold and a warm ELF fit, where qgam's warm start alone
  can stop on a REML plateau and the loss jumps by a few percent.
- `special::pnorm` / `special::qnorm`, R's algorithms.

- **`qgam_version="1.3.4"`** (Rust: `QgamVersion::V1_3_4`) follows qgam
  1.3.4's calibration where it differs from 2.0.0: the starting coefficients
  (the pilot moved by the τ-quantile of its residuals), `err`'s degrees of
  freedom (no intercept), the sandwich loss's inverses, its cold starts and
  a cold final fit. Gaps to qgam 1.3.4 are in the table above; with the
  2.0.0 path they were 0.1–1.5%. Fixtures for both releases and both pilots
  are in `tests/fixtures/qgam*`.
- **A fixed log σ** (Rust: `QgamOpts { log_sigma: Some(..), .. }`; the
  `fit_quantile_qgam` binding's `log_sigma`) is qgam's `lsig`: the
  calibration is skipped and the ELF fit made there.
- **Tweedie under `method="fREML"` runs mgcv's `bam`** instead of warning
  and fitting by REML: `tw()` (`tweedie_p=None`) and `Tweedie(p)`
  (`tweedie_p=p`). bam does not estimate p by REML. Between working fits its
  `estimate.theta` maximises the Tweedie likelihood in p at the current
  mean: for the first three updates jointly with φ (which only starts fREML's
  scale), and after that at fREML's own φ. That fREML φ is Pearson-like, so p
  lands somewhere else than with gam's joint REML over (λ, φ, p). On a
  production-style model bam's p was 1.29692 and gamrs's REML p 1.33835.
  Against `bam(family = tw(), method = "fREML")` (mgcv 1.9.4,
  `scripts/r/gen_bam_tw_fixtures.R`):

  | Data | p, bam | \|Δp\| to bam | max curve gap | p, gam REML |
  |---|---|---|---|---|
  | 1 smooth, n = 3000 | 1.29764 | 9e-11 | 1e-10% | 1.30048 |
  | 3 smooths, n = 4000 | 1.29693 | 1.3e-10 | 6e-7% | 1.29975 |
  | 2 smooths, prior weights, n = 3000 | 1.34823 | 1.3e-10 | 6e-10% | 1.30553 |
  | `Tweedie(p = 1.3)`, 3 smooths, n = 4000 | (fixed) | — | 4e-12% | (fixed) |

  The IRLS and fREML iteration counts match bam's on every fixture, and so
  do φ, λ and the REML score: φ to within 3.8e-8 relative, λ to within 7e-8.
  The 3.8e-8 comes from the x2 term's λ on its flat ridge.
  mgcv 1.9.3 handles tw()'s scale differently in bam and gives a different p
  on the same data (1.29997, 1.29910 and 1.30487 on the three tw()
  fixtures); gamrs follows 1.9.4.
  `estimate.theta` is now an `OuterSolver` (`outer::estimate_theta`) over a
  `ScoreDerivatives` (`score::estimate_theta`). Its gradient and Hessian are
  checked against finite differences, and the solve against mgcv's
  `estimate.theta` (to 1e-8, with φ estimated and with φ fixed). The bam path
  covers non-discrete bam only; `discrete = TRUE` takes a different iteration.

- **`qgam_units="raw"`** (Rust: `QgamOpts { units: QgamUnits::Raw, .. }`;
  the `fit_quantile_qgam` binding's `units="raw"`)
  reproduces qgam on y as given. mgcv's tolerances are not scale-free, so
  where its searches stop on a flat REML or GCV criterion depends on the
  units of y; raw units let them see y unscaled, as qgam does. This mode is
  NOT scale-invariant: fitting `1000·y` moves log σ by `ln 1000` only to
  ~1e-3. The default, `qgam_units="standardized"`, is unchanged and
  equivariant in y. Max curve gap to qgam on y as given, qgam's defaults,
  both pilots, raw units (standardized units in brackets):

  | Data | vs 2.0.0 | vs 1.3.4 |
  |---|---|---|
  | five real datasets, n ≈ 2000, qu 0.1 and 0.98 | ≤ 0.00026% (≤ 0.00041%) | ≤ 0.00012% (≤ 0.018%) |
  | 1-smooth `k = 30`, qu 0.1 | < 0.00005% (≤ 0.0019%) | < 0.00005% (≤ 0.0026%) |
  | 1-smooth `k = 30`, qu 0.98 | ≤ 0.0027% (≤ 0.15%) | < 0.00005% (≤ 0.0045%) |
  | 4-smooth `k = 5`, qu 0.95 | ≤ 0.0004% (≤ 0.045%) | ≤ 0.0004% (≤ 0.050%) |
  | 2-smooth `k = 5`, qu 0.95 | ≤ 0.00015% (≤ 0.0022%) | ≤ 0.00013% (≤ 0.0024%) |

### Changed

- **The qgam pilot is qgam's default**, mgcv's GCV.Cp (the 0.22.0rc1
  pre-release used REML). `qgam_pilot="REML"` (Rust:
  `QgamOpts { pilot: QgamPilot::Reml, .. }`) is qgam's
  `argGam = list(method = "REML")`. The GCV score is a Gaussian
  `ScoreDerivatives` (analytic gradient and Hessian, checked against finite
  differences) used only by this pilot.
- **The qgam calibration runs mgcv's own outer searches and qgam's starts.**
  On a REML plateau (a smooth heading to λ = ∞) the fit is where mgcv's
  convergence test stops, not an optimum, so the calibration loss and the σ
  it picks depend on the search and its start. The ELF fits now run a port
  of mgcv's `newton` (`gamrs::outer::MgcvNewton`), the GCV pilot a port of
  mgcv's `magic` (`gamrs::outer::Magic`), and the REML pilot `newton` too.
  Each ELF fit starts as qgam's `.brent` starts it: from the fit nearest in
  log σ within the current bracket, cold (mgcv's `initial.spg` at the
  starting coefficients' working weights; for 1.3.4 at `elf`'s own
  `mustart`, the τ-quantile of y) for the bracket's first. The final fit
  warm-starts from the lowest-loss evaluation (2.0.0) or fits cold (1.3.4).
  Every search, tolerance and fit on the path (both pilots, the calibration
  and the final fit) sees `y / sd(y)`, as qgam would if handed standardised
  data, so the path is equivariant in y: fitting `c·y` shifts log σ by
  `ln c` and scales the curve by `c` to ~1e-12, for both pilots and both
  releases. qgam itself is not: mgcv's tolerances depend on the units of y,
  and on a REML or GCV plateau qgam fitted on `y / sd(y)` and rescaled
  differs from qgam on y by up to 0.15% of the curve. That is the gap to qgam
  on y as given on these cases. Max curve gap, qgam's defaults, both pilots:

  | Data | vs qgam on y/sd(y), both releases | vs 2.0.0 on y | vs 1.3.4 on y |
  |---|---|---|---|
  | five real datasets, n ≈ 2000, qu 0.1 and 0.98 | ≤ 0.00013% | ≤ 0.00041% | ≤ 0.018% |
  | 1-smooth `k = 30`, qu 0.1 | < 0.00005% | ≤ 0.0019% | ≤ 0.0026% |
  | 1-smooth `k = 30`, qu 0.98 | ≤ 0.0011% | ≤ 0.15% | ≤ 0.0045% |
  | 4-smooth `k = 5`, qu 0.95 | ≤ 0.0004% | ≤ 0.045% | ≤ 0.050% |
  | 2-smooth `k = 5`, qu 0.95 | ≤ 0.00015% | ≤ 0.0022% | ≤ 0.0024% |

  Against qgam on standardised y, log σ agrees to within 3e-4 (mostly
  ~1e-6) and `err` to ≤ 8e-5 relative. gamrs takes
  0.03–0.29 s per fit where qgam takes 0.3–3.7 s. A search that ends
  because no halving lowers the score (mgcv's "step failed") reports
  `converged = true` when the point already passes mgcv's gradient test
  (the step there is ~0) and `converged = false` otherwise; the search
  itself stops where mgcv's does.
- `gamrs::fit_quantile_qgam_with(design, x, y, tau, QgamOpts)` takes the
  qgam release and the pilot; `fit_quantile_qgam` keeps `qgam()`'s defaults.

- `gamrs._shash.fit_shash` / `compute_err_param` (`preset="fast_oos"`) use the
  Rust SHASH solver: one solver for both paths. `err` moves by under 2e-8
  relative away from the SHASH mode, up to 2.3e-4 at τ = 0.5.

### Fixed

- **The REML Hessian of quantile (ELF) fits was wrong at small σ**, by up
  to 2× at the σ qgam picks. It left out the second-order terms of
  `log|A|` (the ELF weights move with η, and their first and second
  derivatives enter); the outer Newton of every quantile fit used it. It is
  now exact: it matches central differences of the gradient to ~1e-9 and
  mgcv's REML Hessian to 8e-8. The CV σ path keeps its own outer search;
  its parity tests pass unchanged.
- **A single term on a column other than the first fitted the first
  column.** `Gam(terms=[CrTerm(1)]).fit(X, y)` with several columns in `X`
  went through the single-smooth path, which reads column 0.
- **The CV σ search of `fit_quantile` / `tune_quantile_sigma` with several
  columns and no `terms` fitted the first column only**, while the final fit
  used every column; the σ it chose could be off by 2× or more.
- `fit_quantile(sigma="qgam")` refuses shape-constrained terms instead of
  fitting them unconstrained.
- The low-level `GAM.fit` refuses an `x` with more than one column; it fits
  one predictor and used to drop the rest.

- **The quantile (ELF) fit reaches its penalised optimum.** The inner solve
  now takes Newton steps on the unridged system and the REML gradient carries
  the dW/dη chain term; before, curves at a given σ were up to 2.9% off qgam's
  own fit. Now within 2.3e-4.
- **Quantile standard errors are A⁻¹ as in mgcv**, not σ·A⁻¹ (they were
  ~0.08× mgcv's), and the covariance scales with y².

## [0.21.0] — 2026-11-26

### Fixed

- **Gaussian REML lands in mgcv's minimum when REML has more than one.**
  The outer search now runs on (log λ, log φ) jointly from mgcv's start
  (`log(null.scale/10)`) and handles an indefinite Hessian the way mgcv's
  `newton()` does. Before, some fits with several smooths near a straight
  line settled in a different local minimum (REML 0.57 higher on the test
  fixture). Costs about 3% more work over the
  test suite, up to 16% on the largest Gaussian benchmark.
- The outer Newton accepts any REML decrease, not only one larger than
  `1e-10·|REML|`.

### Changed

- **scat reports `lambda_` and REML on mgcv's scale.** gamrs fits scat on a
  standardised response; λ is now divided by s² and REML shifted by
  `(n − Mp)·log s`, so both equal `mgcv::gam(family = scat())`. Fitted values
  are unchanged.

## [0.20.0] — 2026-11-23

### Added

- **`Gam(select=True)`, mgcv's `gam(select = TRUE)`.** Each smooth gets one
  more penalty, on the directions its own penalties leave unpenalised (a
  centred CR term's linear part; the 4 directions of an uncentred
  `te(k=c(4, 3), by=w)`), with its own λ, so REML can shrink a whole term to
  zero. Built as mgcv's `smoothCon(null.space.penalty = TRUE)` and placed after
  each term's own penalties, so `lambda_` lines up with mgcv's `sp`. Parity
  against mgcv on CR, `te` and `te(by=)` fits (`tests/select.rs`); a tensor
  with no signal goes from edf ≥ 4 to below 0.01. REML only: `method="bam"`
  raises and `"fREML"` warns and fits by REML. Random effects and thin-plate
  terms keep one penalty: theirs are already full rank. In Rust,
  `design::Select(design)` or `design::add_null_space_penalties`. The default
  `select=False` leaves every fit as it was.

### Changed

- **`edf_` has one entry per smooth term, as mgcv's `summary`; a tensor used
  to get one entry per margin penalty, and those entries were wrong** (each
  counted the term's full width against its own penalty alone, so a tensor
  with true edf 4.05 reported 6 and 10.05). Fits without tensors report the
  same numbers as before. `edf_total_` and the fits themselves never changed.
- `term_names()` on a `terms=` model names the terms mgcv-style (`te(x,z):w`,
  `v`), not the predictor columns.

### Fixed

- `get_edf_df()` and `summary()` no longer fail on models with a tensor or a
  parametric term; `summary()`'s `lambda` column holds a tuple for a term with
  more than one penalty.

## [0.19.0] — 2026-11-20

### Changed

- **Negative binomial `scale_` is now 1, as mgcv's `scale`/`sig2` for `nb()`;
  it used to return the estimated θ.** Standard errors, `vcov_` and
  confidence intervals are unchanged: they already used scale 1, and
  `method="bam"` already reported 1. θ is in the new **`theta_`**, which
  returns what mgcv's `family$getTheta(TRUE)` does for the fitted family: θ
  for nb, the cut points for ocat, `[ν, σ]` for scat and p for `tw` (not for
  a fixed-p Tweedie). Other families raise `AttributeError`. `ocat_theta_`
  still returns the log gaps, as before. Migration: replace `g.scale_` with
  `g.theta_` on negbin fits, or with `np.exp(g.shape_params_[0])` in code
  that must also run on older versions.

- **Negative binomial, Tweedie and ocat `method="REML"` fits start the
  smoothing-parameter search where mgcv's `gam()` does,** at `initial.sp` on
  `√w·X`, as gaussian and the GLM families have since 0.18.0. The weights are
  mgcv's: `prior·μ'(η)²/V(μ)` at the family's `mustart` (`y = 0` taken as 1/6
  for negative binomial, 0.1 for Tweedie), with V at the starting θ or p; for
  ocat, `½·Dmu2` at the middle of each row's category. They used to start from
  one global `‖S_j‖/‖X‖²` ratio per term.
  - A negative binomial fit on a covariate spanning 1e3 to 2.5e8 (lot size,
    2,000 rows, k = 10) used to stop after one outer step, 228 REML units
    above mgcv, its second-largest lot (4e7) fitted at 160,500 against mgcv's
    5,048. It now lands on mgcv's optimum: REML within 0.0002, edf 5.631 and
    1.003 as mgcv's, fitted values within 1.5e-6 relative. On twelve such
    draws the old start was 194 to 237 REML units off; all twelve now match
    within 0.0014.
  - Two five-smooth fits with two REML optima now land on mgcv's: a negative
    binomial one that ended 0.105 above it (a smooth at edf 1.00 against
    mgcv's 2.98), and a Tweedie one that ended 0.30 *below* it, on the optimum
    mgcv does not find (edf 1.67 against 2.56). Both now match REML within
    0.0005 and fitted values within 1.5e-5 relative.
  - Existing parity fixtures move at the optimiser's tolerance: fitted values
    of the additive negative binomial fit 4.3e-6 → 1.5e-6 from mgcv's, profile-p
    Tweedie 1.5e-7 → 2.7e-6, fixed-p Tweedie 2.10e-4 → 2.03e-4.
  - ocat: the start changes nothing on the fits tried. Its REML criterion
    still differs from mgcv's, so ocat edf can differ from mgcv's by up to 2.9
    per smooth.

### Fixed

- **`Gam(design=...)` sets the basis of every `predictors=` column;
  `predictor_basis_map` overrides it per column.** Before, `design` was
  accepted and ignored: every column got a plain CR smooth. Both now accept the
  same names: `"cr"`, `"cr_stable"`, `"re"`, `"parametric"` and `"linear"`.
  - `design="cr_stable"` fits the stable-reparameterised CR basis. Fitted
    values match `"cr"` up to rounding (the basis is a rotation of CR), but the
    coefficients differ.
  - `design="re"` makes every column a random effect, like mgcv's
    `s(g, bs = "re")`.
  - An unknown name in either place raises a `ValueError` that lists the
    accepted names. `predictor_basis_map` used to warn and fall back to CR.

### Performance

- **OpenBLAS runs on one thread by default.** Worker pools running several
  fits at once each started OpenBLAS's own thread pool and oversubscribed the
  cores. `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `GOTO_NUM_THREADS`
  still set it; new `gamrs.set_blas_threads(n)` / `gamrs.get_blas_threads()`
  change and read it at runtime. Gaussian, a random effect plus four smooths,
  n = 20,000, 8-core i7-8565U, release-flavour wheel:
  - one fit at a time, 4 threads is 1.1–1.2× faster than 1 (200 levels:
    0.14 s vs 0.17 s; 1,000 levels: 1.47 s vs 1.65 s), and 8 threads is
    slower than 1 (0.24 s, 2.40 s);
  - four processes fitting at once finish 3.0–3.3× sooner on 1 thread each
    (200 levels: 2.0–2.3 s vs 6.2–6.6 s; 1,000 levels: 16.0 s vs
    49.8–53.3 s for 4 × 5 fits).

## [0.18.0] — 2026-11-20

### Added

- **`method="bam"` reproduces mgcv's `bam(method = "fREML")`** for gaussian,
  poisson, binomial, Gamma, negative binomial (θ estimated, as `nb()`) and
  scat (ν and σ estimated, as `scat()`). It reproduces each part of bam:
  - bam's sweep-and-drop constraint;
  - its starting λ and φ;
  - `fast.REML.fit`'s Newton loop with bam's stopping rule;
  - for the non-gaussian families, `bgam.fit`'s performance iteration: the
    working model is refitted at each IRLS step, with `estimate.theta`
    between steps.

  On synthetic fixtures and a 30-fit sweep (n 500–8000, k 5–15, prior
  weights, a random effect), gamrs agrees with bam to the following worst
  relative differences, with the same Newton and IRLS iteration counts:
  - fitted values 7e-11;
  - λ 6e-9 (including a λ on a flat REML ridge, where `method="REML"` is
    1.9 off in log λ);
  - θ 4e-9;
  - REML 2e-12.

  Above 10,000 rows, bam builds its bases from a sample of 10,000 rows. The
  sample is drawn with R's own random number generator under seed 66, plus
  rows that are always included (each column's extremes and one row per
  factor level). gamrs reproduces that draw exactly, so `method="bam"`
  matches default `bam()` at any n: at n = 12,000 and 25,000, fitted values
  agree to 7e-8 or better (2e-12 for nb) and λ to 5e-7 or better. The
  sampling applies only under `method="bam"`.

  At n = 20,000, one thread, three k=10 smooths, it is 4–12× faster than
  default mgcv `bam()` (gaussian, nb, weighted scat), and 15–25× faster on
  the random-effect benchmarks (a 947-level condo model: 1.6 s against 22 s).

  bam's terms are built with mgcv's own arithmetic, so a tie resolves as it
  does in R: knots by R's `quantile`, the cr basis and penalty as `crspl` and
  `getFS` compute them, the penalty scaled as `smoothCon` scales it, column
  variances summed in extended precision as R's `var` does, and sweep-and-drop
  applied as row and column removal. When two basis columns have exactly equal
  variance (a sale alone on each of the top two knots), gamrs drops the same
  column R drops. A fixture with such a tie matches bam's REML to 5e-15. The
  penalty eigendecomposition uses LAPACK `dsyevr`, as R's `eigen` does.

  One limit remains: a covariate spanning a range of about 1e5× (lot size
  from 1e3 to 2.5e8, say) can leave a fit about 1e-5 sd from R's, because
  gamrs works with X'WX, which squares the design's condition number, where
  bam works with a QR factor.

  Models with no smooth terms fit as bam fits them: a weighted least-squares
  working fit inside the performance iteration, for every family above. They
  match bam to 3e-12 in fitted values, with the same IRLS counts.

  Tensor terms, Tweedie, inverse Gaussian, fixed θ and quantile fits raise an
  error under `method="bam"`. Rust: `gamrs::fit_bam`,
  `family::bam::BamFamily`, `Additive::prepare_with`, `Centring`.

### Changed

- **`method="fREML"` now means mgcv's `bam(method = "fREML")`**, as it does
  in mgcv. It is an alias of `method="bam"`, with identical results. Where bam
  is not available (tensors, Tweedie, inverse Gaussian, fixed θ, quantile and
  location–scale fits), `"fREML"` warns and fits by REML, as it did before for
  paths without Fellner–Schall. **Results under `method="fREML"` change for the
  GLM families** (binomial, poisson, Gamma), which used to run Fellner–Schall.
  For the old behaviour use **`method="efs"`**, mgcv's
  `gam(optimizer = "efs")`. `method="REML"` is unchanged.

- **Gaussian and GLM `method="REML"` fits start the smoothing-parameter
  search where mgcv's `gam()` does,** at `initial.sp` on `√w·X` with mgcv's
  working weights (`prior·μ'(η)²/V(μ)` at the family's `mustart`), instead of
  λ = 1. Covers gaussian, poisson, binomial, Gamma, inverse Gaussian and the
  quasi families; scat already started there, and `method="fREML"`, negative
  binomial, Tweedie, ocat and quantile fits are unchanged. Where the REML
  criterion has more than one local optimum, the fit now lands on the one
  mgcv finds. A 6,000-sale gaussian fit with nine smooths ended with lot size
  at edf 4.03 against mgcv's 1.007, REML 0.33 worse, fitted values up to
  $185,000 apart; it now has edf 1.004, REML 0.001 below mgcv's, fitted
  values within $215. On eight synthetic fits with two optima (n = 1,500 and
  3,000, nine smooths) the old start disagreed with mgcv by 0.3 to 5.1 REML
  units; all eight now land on mgcv's optimum (within 0.006), including one
  where mgcv's optimum is the worse of the two.
- Elsewhere fits move at the optimiser's tolerance: on the Python test
  battery (215 fits) fitted values move by at most 1.1e-4 relative, 37 fits by
  more than 1e-6; against the mgcv parity fixtures 19 move closer and 17
  further, the largest move 2.4e-6 → 5.7e-6 relative on a low-signal fit
  whose λ sits on a near-flat ridge. Outer iterations over the
  battery 1,462 → 1,380. Random effect plus four smooths, one thread: poisson
  with 1,000 levels 4.9 → 4.3 s, inverse Gaussian 13.0 → 11.4 s, gaussian
  with 1,000 levels 1.36 → 1.63 s (one extra Newton step).
- Rust API: new `Loss::mgcv_mustart` (default `μ = y`); new `gamrs::fit_bam`,
  `family::bam::BamFamily`, `Additive::prepare_with` and `Centring`.

## [0.17.5] — 2026-11-19

### Performance

- **Inverse Gaussian and Tweedie fits are 4–7× faster.** The outer Newton's
  Hessian is now computed exactly from the one converged inner fit instead of
  by finite differences, which re-ran the inner fit 2 to 10 times per outer
  step. Outer iteration counts are unchanged.
- **Newton-weight families factor `X'W_newton X + λS` once per evaluation,
  not twice.** The REML value reads `log|H|` off the factor the gradient (and
  now the Hessian) uses, the gradient stops inverting the PIRLS factor for
  traces it does not use, and the Tweedie shape `log|H|` chain reuses
  `A_newton⁻¹` instead of an LU inverse plus one LU solve per shape axis.
- **The combined penalty `Σ exp(ρ_j)·S_j` is built in one cache-friendly pass**
  (4.5 ms instead of 9 ms per inner fit at p = 1,037).

One thread, n = 20,000, a random effect plus four smooths, wall time per fit:

| family | levels | before | after |
|---|---|---|---|
| inverse Gaussian | 50 | 13.0 s | 2.2 s |
| inverse Gaussian | 1,000 | 64.9 s | 13.8 s |
| Tweedie, p estimated | 50 | 13.5 s | 3.5 s |
| Tweedie, p estimated | 1,000 | 51.6 s | 7.8 s |
| Tweedie, p = 1.5 | 50 | 10.9 s | 2.5 s |
| Tweedie, p = 1.5 | 1,000 | 47.9 s | 7.4 s |
| negative binomial | 1,000 | 7.75 s | 7.16 s |
| Gamma | 1,000 | 4.42 s | 4.03 s |

Negative binomial and Gamma results are bit-identical; scat is unchanged in
time. For inverse Gaussian and fixed-p Tweedie the REML score moves by at most
1e-7; for Tweedie with p estimated by at most 3e-5 (log λ 2e-6 on the
informative smooths; only smooths of pure noise, where λ is past e¹⁴ and the
score is flat, move further, by at most 0.011). On the small Tweedie test
fixtures the outer Newton now needs 3 iterations where it took 5.

### Fixed

- **scat's outer Hessian had a wrong cross term.** The second derivative of β̂
  with respect to a shape parameter used ∂²D/∂η∂θ where ∂³D/∂η²∂θ belongs,
  so the Hessian was 2.2e-3 off its own gradient's derivative; it is now
  7e-10 off. Fits stop at the same point (REML within 7e-6, same iteration
  counts).

### Changed

- Rust API: `Loss::analytic_hessian_with_newton_chain` is renamed
  `envelope_hessian_with_newton_chain`; new `Link::d4_link_dmu`,
  `VarianceFn::d3_variance` and `Loss::log_scale_shape_axis`; `TkKKTInputs`
  carries `log_det` and `a2`.

## [0.17.4] — 2026-11-19

### Fixed

- **Weighted Gamma and inverse Gaussian fits now use mgcv's REML score.** With
  `sample_weight`, mgcv evaluates each row's saturated log-likelihood at scale
  φ/wᵢ; gamrs used φ for every row. For Gamma that moved the profiled scale and
  left λ 1.3e-3 off mgcv in log λ; it is now 2e-5 off, and the REML score
  matches mgcv's to 1e-6. For inverse Gaussian only the reported REML score
  moved (by Σ log wᵢ / 2); it now matches mgcv's. Unweighted fits are
  unchanged.

### Changed

- **edf, scale and coefficient covariance now match mgcv for the
  non-canonical link families and the estimated-scale families.** mgcv takes
  edf and `Vp` from the Fisher weights even where the REML score uses Newton
  weights, and reports the Fletcher scale estimate. gamrs took edf and `vcov`
  from the Newton weights and reported the plain Pearson scale. At the same λ,
  against mgcv (unweighted fixtures):
  - Gamma (log): edf 6.7932 → 6.7700 (mgcv 6.7700); `vcov` 1.5% → 5e-16 off.
  - Inverse Gaussian: edf 6.5475 → 6.4375 (mgcv 6.4375); scale 0.11896 →
    0.11743 (mgcv 0.11743); `vcov` 9.5% → 6e-11 off.
  - Negative binomial: edf 6.6633 → 6.6503 (mgcv 6.6503); `vcov` was multiplied
    by θ (3.1× too large) and now matches mgcv to 1e-14. `scale_` still
    reports θ.
  - Tweedie: edf 5.2260 → 5.2330 (mgcv 5.2330); `vcov` 1.1% → 2e-11 off.
  - quasipoisson: scale 0.9474 → 0.9514 (mgcv 0.9514); quasibinomial: scale
    0.9766 → 1.0217 (mgcv 1.0217); `vcov` follows the scale.

  Per-term `edf_` now comes from the same matrix as the total. That also fixes
  scat, whose per-term edf disagreed with its own total: 7.7974 → 7.7850 on the
  unweighted fixture (mgcv 7.7850). Smoothing parameters and fitted values are
  unchanged.
- Rust API: `Loss::profile_score_sigma2`, `Loss::profile_sigma2_drho_factor`,
  `Profile::dispersion` and `Profile::dispersion_drho` take the prior weights;
  new `Loss::weighted_saturated_log_lik` and `InnerSolver::prior_weights`.

## [0.17.3] — 2026-11-18

### Fixed

- **`method="fREML"` for Gamma, inverse Gaussian, quasipoisson and
  quasibinomial.** The Fellner-Schall update held the scale at 1, so the
  smoothing parameters came out wrong by about a factor 1/φ: log λ off by +1.0
  and +3.1 on a Gamma fit with φ ≈ 0.32, −0.9 and −1.5 on a quasipoisson fit
  with φ ≈ 2.1, +1.6 on an inverse Gaussian fit with φ ≈ 0.2. It
  now reads the scale estimate mgcv's own Fellner-Schall optimiser uses
  (`gam(optimizer = "efs")`: Pearson with Fletcher's correction, refreshed at
  every update), and lands on mgcv's smoothing parameters to 2e-4 in log λ.
- **`method="fREML"` now takes flat terms all the way to a straight line.**
  Smoothing parameters were capped at λ = 1e7 and a 1e-10 floor in the update
  stalled them earlier still, so a term with no curvature to fit stopped short
  of linear (Poisson, four smooths, n = 200,000: edf 1.63 and 1.64 on the two
  flat terms against REML's 1.01, REML score 0.69 worse). fREML now searches
  the same λ range as REML and also counts a term as settled when the REML
  score is flat in it, REML's own test: edf 1.002 and 1.000, REML score 0.01
  better than the REML fit's.

### Changed

- Rust API: `fellner_schall_minimize` takes the scale function as
  `phi_fn(fit, edf)` and a new `value_at` argument; `FellnerSchallOpts` gains
  `grad_tol`, and its default λ bounds are e^±30.

### Documentation

- **What `method="fREML"` is.** The docs called it the Fellner-Schall update
  `bam()` uses. It is the update of mgcv's `gam(optimizer = "efs")`;
  `bam(method = "fREML")` runs Newton on the same REML criterion.

## [0.17.2] — 2026-11-18

### Fixed

- **Fits with `sample_weight` for Gamma (log link), inverse Gaussian, negative
  binomial, Tweedie and scat.** The smoothing-parameter search followed a
  gradient that left the prior weights out of parts of the REML score it was
  differentiating, so with non-unit weights it stopped away from the REML
  optimum. For negative binomial, Tweedie and scat the score itself also
  dropped the weights from the saturated log-likelihood (mgcv weights it),
  which moved θ, p and ν. On a 400-row weighted fixture against mgcv: negative
  binomial θ was 1.35 against mgcv's 4.24 and is now 4.2364 against 4.2364;
  fitted values were off by up to 5% (negative binomial), 3% (Tweedie), 0.6%
  (inverse Gaussian) and 0.5% (Gamma), and now by at most 8e-7, 8e-7, 6e-8 and
  4e-5. Unweighted fits are unchanged.
- **`reml_value_` under `method="fREML"`** was always 0.0 for the GLM families
  that run Fellner-Schall (Poisson, Bernoulli, Gamma, …). It is now the REML
  score at the returned smoothing parameters, the same number `method="REML"`
  reports at those parameters.

### Changed

- **Fewer wasted evaluations at the end of the smoothing search.** When the
  last Newton step could not improve the REML score (typical once a term has
  gone flat, λ → ∞), the step-halving loop switched to steepest descent and
  then ran all 30 halvings, each a full inner fit, at a scale where no step
  could be accepted. It now stops as soon as the quadratic model says no
  shorter step can beat the acceptance margin, or the step falls below the
  minimum length. On a random effect plus four smooths (n = 20,000), scat with
  50 levels: 39 → 13 line-search evaluations, 2.0 s → 1.5 s; with 1,000
  levels: 40 → 14, 11.4 s → 8.5 s; Tweedie with 50 levels: 39 → 13,
  14.5 s → 12.7 s. REML and smoothing parameters are unchanged on those fits.

### Changed

- Rust API: `Loss::analytic_shape_score_gradient` takes the prior weights as
  an extra argument.

## [0.17.1] — 2026-11-17

### Fixed

- **The returned fit is the fully converged one.** After the smoothing search, the
  final inner fit at the chosen smoothing parameters started again from zero and
  could stop slightly short (scat with 1,000 random-effect levels: fitted values
  1.3e-4 sd from the fully converged answer). It now starts from the search's last
  converged fit at those parameters and lands 4.5e-8 sd from it, in 2 inner steps
  instead of 6–11. REML and smoothing parameters are unchanged.
- **`shape_params_` docs for scat** now give the real layout,
  `[log σ², log(ν − 3)]` (they said `[log ν, log σ²]`).

## [0.17.0] — 2026-11-17

### Added

- **Monotone smooths, as mgcv's `scasm()` fits them (Gaussian).** Two new
  terms, usable next to any other term in the same model:
  `ScTerm(col, "increasing" | "decreasing", k=10)` is
  `s(x, bs = "sc", xt = "m+" / "m-")`, and
  `TeScTerm((a, b), (shape_a, shape_b), k=(5, 5))` is
  `te(a, b, bs = "sc", xt = list(.., ..))` with a direction (or `None`) per
  margin (Rust: `TermSpec::Sc`, and `TermSpec::Tensor` with
  `MarginKind::Sc`). The basis is mgcv's `bs` B-spline with its derivative
  penalty, centred like a CR term; monotonicity is a set of linear
  inequality constraints on the coefficients, solved by a port of mgcv's
  `pcls`. Smoothing parameters come from the usual REML Newton search,
  on the REML of the model evaluated at the constrained fit (the
  profiled-scale form of the LAML scasm reports). That criterion is smooth in
  λ, unlike the one scasm iterates on (the REML of the model reduced to the
  binding constraints), which jumps where a constraint starts or stops
  binding and on many tensor fits has no stationary point — scasm then
  cycles and stops wherever its 1% tolerance fires. Against mgcv 1.9-4 on
  synthetic fixtures (n = 500 and 3,000; sc alone, te-sc alone, and next to
  cr, re with 50 levels, te(cr) and a `by=` cr term): at scasm's smoothing
  parameters every quantity scasm reports (coefficients, binding
  constraints, edf, scale, LAML, `Vp`, term predictions and standard
  errors) matches to ~1e-12. At the optimum gamrs's criterion is never
  above its value at scasm's λ; on 270 synthetic traffic markets (te-sc +
  cr, n = 150–3,000, several k and shape pairs, one with a 50-level random
  effect) every fit converged, and fitted values differ from scasm's by a
  median 0.002 and at most 0.033 in log price. A 1-D sc curve is monotone
  everywhere. A tensor surface is monotone along each constrained margin at
  the other margin's nodes; between them it can step the wrong way by
  ~1e-4 inside the data range, and beyond the data the slope can reverse —
  both exactly as in scasm. Other families raise an error. Models without
  sc terms are unchanged (recorder battery bit-identical).

### Performance

- **Gamma, negative binomial, Tweedie and inverse Gaussian fits with a large
  random effect are 3.5–7× faster.** These families score with the Newton
  (observed-information) `A`, built apart from the PIRLS factor, and that
  path had missed the 0.16.x speed-ups: it inverted `A` by one hand-written
  triangular solve pair per column, summed every trace over the full p×p
  matrix, added the penalties through a dense p×p sum per call, and the
  negative binomial / Tweedie Hessian formed each `A⁻¹S_j` as a dense p³
  product. It now inverts with LAPACK `dpotri` and works on each penalty's
  nonzero block for `S·v`, `A⁻¹S`, the traces and adding `λS`; the negative
  binomial / Tweedie smoothing-parameter step builds the Newton `A⁻¹` once
  instead of once for the gradient and again for the Hessian. Single thread,
  n=20,000, random effect + four CR smooths, against 0.16.3: with 1,000
  levels Gamma 22.1 → 5.1 s, negative binomial 63.5 → 9.2 s, Tweedie 316 →
  59 s, inverse Gaussian 216 → 60 s; with 50 levels negative binomial 1.64 →
  1.38 s, Tweedie 15.4 → 14.2 s, inverse Gaussian 14.7 → 13.3 s, Gamma
  unchanged at 0.65 s.
- **Poisson and binomial gradients no longer re-factorise `A`.** The
  β-chain of `log|A|` rebuilt `X'WX + λS` and LU-factorised it on every
  gradient. For a canonical link that matrix is the fit's own `A`, whose
  inverse the gradient already holds. Poisson with 1,000 levels 5.6 → 4.9 s,
  with 50 levels 1.18 → 1.02 s.
- **Exactness.** Iteration counts are unchanged on every benchmark fit; REML
  agrees to 5e-11 (relative) and fitted values to 3e-8. Well-determined λ
  agree to 3e-10 on Gamma, negative binomial and Poisson and to 1e-6 on
  inverse Gaussian and Tweedie; the λ of a term already fitted as a straight
  line (λ ≈ 1e5–1e9) moves by up to 1e-3. That is the size of a
  summation-order change on these fits: 0.16.3 itself, given the same data
  with the rows in reverse order, moves the same λ by the same amounts
  (inverse Gaussian with 50 levels: 6e-7 and 5e-4; Tweedie with 1,000
  levels: 8e-8 and 9e-5). Over the Python test battery (195 fits) the
  largest change is such a straight-line λ in a 300-row Poisson fit (ρ
  22.220 → 22.227, edf 1.000007 either way).
- **Rust API:** `InnerSolver::lazy_tk_kkt_inputs`, `lazy_newton_log_det_h`
  and `fisher_log_det_beta_chain` take the penalties' blocks
  (`&[PenaltyBlock]`); `ShapeAwareEnvelopeScore` has an `s_blocks` field
  (`Default::default()`; filled on first use).

## [0.16.3] — 2026-11-13

### Performance

- **Fits with a large random effect are about twice as fast again.** The two
  changes below together, single thread, n=20,000, random effect + four CR
  smooths, against 0.16.2: scat with 1,000 levels 20.0 → 9.2 s, Poisson with
  1,000 levels 11.6 → 5.2 s, Gaussian with 1,000 levels 5.6 → 1.9 s; with 50
  levels scat 2.40 → 1.61 s and Poisson 1.55 → 1.04 s. Poisson and scaled-t
  results are bit-identical; Gaussian ones agree to rounding (details below).
- **The design's sparse/dense column split is built once per fit.** Every
  PIRLS step, score evaluation and Hessian used to rescan the n×p design and
  rebuild the split (a sparse copy of the random-effect columns plus a dense
  copy of the rest), 44–66 times per fit. The design is now held as a shared
  `DesignMatrix` that builds its split on first use. Inner fits, the per-probe
  inner solvers of the shape-parameter families and the final fit share the
  design and the penalty list instead of copying them (166 MB per copy at
  n=20,000 with 1,037 coefficients). Results are bit-identical. Single thread,
  n=20,000, random effect + four CR smooths: scat with 1,000 levels 20.0 →
  12.6 s, Poisson with 1,000 levels 11.6 → 7.8 s, scat with 50 levels 2.40 →
  1.65 s, Poisson with 50 levels 1.55 → 1.03 s; scat at n=5,000 with 200
  levels 0.67 → 0.54 s. Gaussian fits, which never rebuilt the split per
  step, are unchanged.
- **Rust API:** `PreparedDesign::x_design` and the `x_design` fields of
  `PirlsInner`, `OcatInner`, `ArmijoElfInner` and `ShapeAwareEnvelopeScore`
  are now `gamrs::inner::DesignMatrix` (dereferences to `Array2<f64>`; build
  one with `.into()`); `GaussianInnerFit::x_design` is `Option<DesignMatrix>`;
  the `s_list` fields of `PirlsInner`, `OcatInner` and
  `ShapeAwareEnvelopeScore` are `Arc<[Array2<f64>]>`;
  `GaussianClosedFormInner::new` and `GaussianClosedFormScore::new` take a
  `DesignMatrix`, so a Gaussian fit no longer copies its design either.
- **The work around the smoothing-parameter search no longer forms dense
  `X'WX` products.** The rank-deficiency check, the final edf, and the
  Gaussian closed form's cached `X'WX`/`X'Wy` each multiplied the full design
  by itself; they now go through the same sparse column split as the inner
  fit, so a random effect's indicator columns no longer cost `O(n·p²)`.
  On n=20,000 with a 1000-level random effect and four CR smooths, single
  thread: Gaussian 6.8 s → 2.6 s, and about 2 s off each Poisson and
  scaled-t fit (11.0 s → 8.9 s and 16.6 s → 14.6 s). Poisson and scaled-t results are bit-identical on those
  fits. On the Gaussian ones, where the cached product feeds the search,
  REML agrees to 1e-13 and well-determined λ to 1e-12; a λ near 7e7 on a
  term already fitted as a straight line moves by up to 8e-8 (relative),
  which moves edf by at most 2e-10. The rank check drops the same columns.

## [0.16.2] — 2026-11-13

### Performance

- **Fits with many coefficients spent most of their time inverting the
  penalised Hessian.** Every score evaluation formed `A⁻¹` from its Cholesky
  factor by a hand-written forward substitution. It now calls LAPACK
  (`dpotri`) on the same factor. On a Gaussian REML fit with a 947-level
  random effect and seven CR smooths (n=1,191, 1,005 coefficients), single
  thread, the median of three fits drops from 34.6 s to 14.8 s, with the
  same 8 outer iterations and 46 score evaluations. The REML score agrees to
  6e-12 (relative), coefficients to 4e-11 and fitted values to 2e-11. Across
  the Python smoke/parity/slow battery, fitted values move by at most 4e-9
  and REML scores by at most 3e-8 (relative). Smoothing parameters that sit
  on a flat ridge — λ above 1e6, a term already fitted as a straight line
  (edf ≈ 1) — can stop at a slightly different point, up to 5% in λ on a
  pure-linear test case, with no visible effect on the fit.
- **Line-search probes no longer form `A⁻¹`.** A probe only needs the REML
  value, which takes `log|A|` and β, but it went through the gradient code
  and computed `A⁻¹` and every `tr(A⁻¹S_j)` before discarding them. Value-only
  probes now skip that work (Gaussian and the GLM families on the same score;
  a fit with at least as many coefficients as rows keeps the old path). On
  the random-effect fit above, 38 of its 46 evaluations are such probes: 14.8 s
  → 11.2 s. Results are bit-identical, on that fit and on every fit in the
  Python battery.
- **Traces and the analytic Hessian skip each penalty's zeros.** Every
  `tr(A⁻¹S_j)`, `A⁻¹S_j` and `tr(A⁻¹S_i A⁻¹S_j)` ran over the full p × p,
  although each `S_j` is nonzero only on its own term's block. They now run
  over that block, and a diagonal block (a random effect's identity) scales
  columns instead of multiplying. On the random-effect fit above: 11.2 s →
  4.5 s, the same 8 iterations and 46 evaluations; REML score 2e-12
  (relative), coefficients 2e-10 and fitted values 8e-11 from before the
  change. Only the `quality` smoothing parameter (λ ≈ 3e8, edf 1.003, on a
  flat ridge) moves, by 4e-5. Across the Python battery: fitted values 4e-9,
  REML scores 1e-9 from the step before; smoothing parameters below 4e5 within
  2e-8.
- **Setup eigendecomposes each penalty's block, not the embedded p × p.** A
  penalty's rank and `log|S|+` come from its nonzero block, and a diagonal
  block's eigenvalues are its diagonal. On the random-effect fit above:
  4.5 s → 3.1 s. Only the constant `log|S|+` moves (4e-16 relative), so λ,
  coefficients and fitted values are bit-identical there. In the Python
  battery one fit moves: a near-separable ordered-categorical fit, by 1e-7
  in fitted values and REML score (relative), where the rounding of that
  constant tips a line-search comparison.
- **Random-effect fits on the t, Poisson and other PIRLS families no longer
  pay for every factor level in each product with the design.** A
  random-effect column has one nonzero per row, but `X'WX`, `X·A⁻¹` and the
  leverages `diag(X·M·X')` were dense `n × p × p` products, built in every
  PIRLS step and many times per score evaluation: the t family's analytic
  Hessian formed an `X'WX` and a `p × p` product for each entry (28 on the
  fits below).
  These products now keep the sparse design columns apart from the dense
  ones (when at least 32 columns are sparse), the t Hessian's second-order
  trace uses the leverages instead of a product per entry, and `A⁻¹` is formed
  once per inner fit. Synthetic data, single thread, four CR smooths plus one
  random effect: n = 20,000 with 1,000 levels, t 642 s → 22 s and Poisson
  259 s → 14 s (mgcv `bam` 221 s and 113 s); with 50 levels, t 8.0 s → 2.6 s
  and Poisson 3.9 s → 1.8 s; n = 5,000 with 200 levels, t 8.5 s → 0.8 s and
  Poisson 4.3 s → 0.7 s. Same iterations; fitted values agree to 1e-11 and
  REML scores to 3e-13 (relative); only the λ of a term fitted as a straight
  line (λ ≈ 1e9, edf ≈ 1) moves, by up to 2e-5 relative. Designs with fewer
  than 32 sparse columns keep the dense products: across the Python battery
  fitted values move by at most 1.4e-9 and REML scores by 1.1e-9 (relative),
  and only flat-ridge smoothing parameters (ρ ≈ 22, edf ≈ 1) move, by up to
  0.5%.

## [0.16.1] — 2026-11-10

### Fixed

- **A converged fit could come back `converged_ = False`.** After the outer
  search, the fit is solved once more at the chosen smoothing parameters, from
  β = 0. A t fit with many tiny random-effect groups converges slowly in PIRLS:
  on a 2,932-row golf refit with 54 groups of 1–9 rows under `by=`, the
  deviance change shrank only 0.911× per iteration, so that solve needed about
  110 iterations, stopped at the cap of 50, and `converged_` (the search's flag
  and this solve's, together) came back False with a warning, although the
  search had converged (gradient 2.3e-4 against 3.8e-4). A final solve that
  stops at the cap is now redone from where the search left off: 15 more
  iterations, converged, and fitted values $56 from mgcv's against $192 before.
  A final solve that converges from β = 0 is returned exactly as before, so
  every fit that converged on 0.16.0 gives bit-identical results. The redo
  starts from the search's last η for the shape-aware fits (t, Tweedie,
  negative binomial, ocat), and for the GLM and quantile fits from the β the
  search last accepted where the family caches one (Poisson, Gamma, binomial,
  negative binomial), else from where the capped solve stopped. On a synthetic
  stand-in of the same shape (50 groups of 1–3 rows, t(3.7) noise) the fit goes
  from False to True; the test pins mgcv's ν and σ there.

## [0.16.0] — 2026-11-10

### Added

- **Numeric `by=` on tensor products: mgcv's `te(x, z, by=w)`.** The term
  contributes `w_i * f(x_i, z_i)` and is exactly 0 wherever `w = 0`. Use
  `TeTerm(cols=("x", "z"), k=(4, 3), by="w")` on the typed path or
  `TermSpec::Tensor { by: Some(col), .. }` from Rust. `w` may be one of the
  margins: `te(x, z, by=x)` with `x >= 0` is a surface pinned to 0 along
  `x = 0`. The rules are those of the CR `by=` from 0.15.0: a varying `w`
  drops the sum-to-zero constraint, so the term keeps all `k_a * k_b`
  coefficients, and a constant `w` keeps it. An unknown `by` column raises.
  `TeMultiTerm` and `TiTerm` take no `by`.

  Against mgcv 1.9.4, Gaussian REML, n=400, on `te(x, z, k=c(4, 3),
  bs="cr", by=x)` and on `te(x, z, k=c(4, 3), bs="cr", by=w) + s(v, k=8,
  bs="cr")`:

  | quantity                    | by = x  | by = w  |
  |-----------------------------|---------|---------|
  | fitted values               | 5.7e-7  | 1.3e-5  |
  | per-term contributions      | 9.1e-7  | 1.3e-5  |
  | per-term edf                | 1.9e-5  | 2.2e-4  |
  | REML score                  | 3.7e-6  | 5.6e-6  |

  In both fits one margin's smoothing parameter runs along a ridge towards
  infinity (the surface is linear in that margin). mgcv's default
  `conv.tol` stops about 2e-5 above the REML minimum there, so the fixtures
  are converged with `conv.tol = 1e-10`; gamrs stops a few 1e-6 short of
  that, which is the whole of the difference above
  (`tests/te_by_variable.rs`, `scripts/r/gen_te_by_fixtures.R`).

- **Numeric `by=` on random effects: mgcv's `s(g, by=w, bs="re")`.** The
  term contributes `w_i * b_{g_i}` and is exactly 0 wherever `w = 0`. Use
  `ReTerm("g", by="w")` on the typed path, `predictor_basis_map={"g":
  "re"}` with `term_by_mapping={"g": "w"}` on the predictors path, or
  `TermSpec::Re { by: Some(col), .. }` from Rust. With `w` a 0/1 indicator
  this is a random effect on a subset of rows: `golf + s(course, by=golf,
  bs="re")` fits a golf mean plus a shrunk deviation per course, and
  non-golf rows can carry any placeholder course. The identity penalty is
  unchanged, and the derivative in `g` stays 0.

  mgcv keeps a column for every level, including a level seen only where
  `w = 0`, such as the placeholder course. That column is all zero, and the
  identity penalty holds its coefficient at exactly 0 (edf 0) rather than
  leaving it unidentified. gamrs does the same. A random effect has no
  centring constraint, so the CR rule about a varying `w` has nothing to
  drop, and `w` named as a parametric term is not aliased with the term:
  the penalty separates the mean from the deviations.

  Against mgcv 1.9.4, Gaussian REML, n=400, on `golf + s(course, by=golf,
  bs="re") + s(x, k=8, bs="cr")` (8 courses of 60 down to 1 row, 242
  non-golf rows on placeholder course 0) and on the random slope `w + s(g,
  by=w, bs="re") + s(x, k=8, bs="cr")` (`w` a covariate that is 0 on a
  fifth of the rows, one group only ever at `w = 0`):

  | quantity                        | golf    | slope   |
  |---------------------------------|---------|---------|
  | fitted values                   | 5.3e-6  | 8.9e-10 |
  | per-term contributions          | 4.9e-6  | 8.8e-10 |
  | random-effect coefficients      | 4.9e-6  | 3.2e-10 |
  | per-term edf                    | 1.8e-5  | 2.6e-9  |
  | REML score                      | 4.7e-9  | 1.1e-12 |
  | scale (relative)                | 1.2e-6  | 1.1e-9  |
  | sp (relative)                   | 4.2e-5  | 1.1e-7  |

  The fixtures are mgcv converged with `conv.tol = 1e-10`. On the golf fit
  gamrs's outer Newton stops 4.7e-9 above that REML minimum, with the sp
  4e-5 apart; the golf column above is that stopping point
  (`tests/re_by_variable.rs`, `scripts/r/gen_re_by_fixtures.R`).

### Fixed

- **Tensor-product REML is mgcv's.** The score took `log|λS|₊` as a sum of
  per-penalty determinants, `Σ_j (rank_j ρ_j + log|S_j|₊)`, which holds only
  for penalties on disjoint coefficients. A tensor's margin penalties
  overlap, so `te`, `ti` and n-margin `te` fits optimised a different
  criterion from mgcv's, and `Mp` (the penalty null-space dimension) summed
  the margin ranks past the term's width. Overlapping penalties now enter
  as one determinant `log|Σ_j λ_j S_j|₊` with its exact gradient and
  Hessian, and `Mp` uses the rank of their sum. On the existing plain `te`
  parity fixtures (k=(5, 5), n=300 and n=1000) the largest relative
  difference from mgcv's fitted values falls from 1.4e-2 and 3.2e-3 to
  3.7e-7 and 4.8e-8. Fits without overlapping penalties are unchanged. The fix
  is in the score that Gaussian and the PIRLS GLM families share; the
  shape-aware scores (scat, Tweedie, negative binomial, ocat), the shash
  fit and the Fellner-Schall outer loop still sum per-penalty
  ranks, so tensors there keep the old approximation.

- **A smoothing parameter could be thrown to the edge of the box and stay
  there.** The outer Newton's concave bound jump (0.14.2) sends any axis
  whose curvature is negative straight to the face its gradient points at,
  on the reasoning that a concave axis has no interior minimum. That holds
  for a saturating shape axis such as scat's ν. It does not hold for a ρ
  axis: REML along log λ is S-shaped, so a ρ can be concave on its way down
  to an interior minimum. With the tensor REML fix above, both ρ of a
  `te(x, z, k=(4, 3))` term start out concave; on two of twelve real
  Gaussian fits (n = 3,433 and 4,259, ten and eleven smooths) the first
  iteration jumped them from 0 to 30, past mgcv's minimum at about
  (4.0, 1.6), onto a plateau where the gradient is zero, and the fit
  reported convergence 7.8 and 1.05 REML units above mgcv with the tensor
  penalised flat. Only shape axes jump now (`bound_jump_axes` on the score);
  ρ axes always take the Newton step. Both fits now match mgcv's REML to
  0.013 and its tensor to $17 on a surface spanning $48k, and the other ten,
  which never jumped, are unchanged. The same jump had been flattening ρ in
  scat: on the `outer_indefinite_axis` seed-26 draw (a 15,000 quadratic) it
  came back a straight line, edf 2.0000, where mgcv gives 3.048638; it now
  gives 3.0486, and the test pins it. The 117-fit sweep takes 1,512 outer
  iterations against 1,528 before.

## [0.15.2] — 2026-10-23

### Fixed

- **A quantile fit depended on the units of `y`.** `fit_quantile(X, y,
  tau=0.5, k=10)` on 1,170 house sales gave a median at the latest date
  of 180,522 with prices in dollars and 569,855 with prices divided by
  their median (qgam: 550,042). The ELF working weights are `2s(1−s)/(λσ)`,
  which scales as `1/y²`, so the λ that fits the data moves by `1/c²` when
  `y` is multiplied by `c`. The outer Newton always starts at ρ = 0 inside
  a fixed box. On prices in dollars the right λ is ~14 log units below
  the start, and the fit stopped at λ ≈ 1 with EDF 0.01: the smooth had
  shrunk to nothing. The σ the CV picks was already relative to `y`
  (`σ/c` was the same at every `c`), so the CV search was not the cause.

  `fit_quantile_from_prep` now fits `y / sd(y)` and maps the result back
  to the units of `y`: β and σ times `sd(y)`, λ divided by `sd(y)²`, vcov
  multiplied by `sd(y)³` so `A⁻¹·σ` keeps its meaning. `reml_value` is the
  criterion of the standardised fit. The `fast_oos` SHASH pilot also runs
  on `y / sd(y)`, because the Gaussian pilot is not exactly equivariant at
  `y ~ 1e10` (λ 957.4 vs 955.8). Predictions at `c·y`, divided by `c`, now
  agree to `rtol = 1e-6` for `c = 1e-5, 1, 1e5`
  (`tests/python/test_quantile_scale.py`, qgam fixture from
  `scripts/r/gen_quantile_price_scale_fixture.R`).

  Median at the latest date in dollars, before → after (qgam):

  | data | path | before | after | qgam |
  |---|---|---|---|---|
  | 1,170 sales | CV σ (default) | 180,522 | 569,850 | 550,042 |
  | 1,170 sales | `fast_oos` | 548,374 | 493,574 | 550,042 |
  | 39,587 sales | CV σ (default) | 474,410 | 490,286 | 485,501 |
  | 39,587 sales | `fast_oos` | 478,547 | 478,672 | 485,501 |

  Before the fix, `fast_oos` on the small area in dollars was only close
  by accident. In units of the median it gave 493,584, the same as now.
  That gap is not a units bug: `fast_oos` uses σ = co, and the SHASH co
  (9,679) matches qgam's (9,659). However, qgam calibrates σ separately
  (78,955). At σ = co the fit uses EDF 8.7 against qgam's 2.8. Given
  qgam's (σ, co), the native ELF fit returns 550,003 at EDF 2.76.

## [0.15.1] — 2026-10-20

### Performance

- **`Gam.predict` on the response scale evaluated the linear predictor
  twice.** Without a subset view it computed η with `FittedGam.predict`,
  discarded it, and returned `FittedGam.predict_response`, which computes η
  again. It now calls `predict_response` alone. At n=5,000 predict rows and
  six CR terms (fit on 600 rows), the median per call drops from 15.3 to
  7.8 ms for gaussian and from 15.3 to 7.6 ms for Poisson (log link), the
  same as `scale="link"`. Outputs are bit-identical for gaussian, Poisson,
  binomial, Gamma, Tweedie, scat and ocat. Subset views and `type="terms"`
  were already single-evaluation.

## [0.15.0] — 2026-10-15

0.14.6 was not published on its own; its changes (below) ship in 0.15.0.

### Added

- **Numeric `by=` variables: mgcv's `s(x, by=w)`.** The term contributes
  `w_i * f(x_i)`, so a traffic curve scaled by a distance-band multiplier
  (1, 0.6, 0.25, 0) is one smooth, exactly 0 in the last band. Use
  `CrTerm("x", by="w")` (or `CrStableTerm`) on the typed path,
  `term_by_mapping={"x": "w"}` on the predictors path, or
  `TermSpec::Cr { by: Some(col), .. }` from Rust.

  As in mgcv's `smoothCon`, a varying `w` drops the centring constraint, so
  the term keeps all `k` coefficients. A constant `w` keeps it and fits the
  plain smooth. The penalty is still sized on the unscaled basis, as in
  mgcv. Against mgcv 1.9.4 on `y ~ s(x, k=8, bs="cr", by=w) + s(z, k=8,
  bs="cr")`, `method="REML"`, n=400, with `w` a 0/1 indicator and with `w`
  the step above, the largest differences over both fixtures are:

  | quantity                    | max abs diff |
  |-----------------------------|--------------|
  | fitted values               | 3.5e-7       |
  | per-term contributions      | 3.6e-7       |
  | by-term coefficients        | 3.6e-7       |
  | per-term edf                | 6.2e-6       |
  | REML score                  | 5.0e-10      |

  The by-term's coefficients compare directly because an unconstrained CR
  term is in mgcv's own raw parameterisation (`tests/by_variable.rs`,
  `scripts/r/gen_by_variable_fixtures.R`).

  The `w` column feeds its smooth but is not a term of its own. An
  uncentred `s(x, by=w)` already spans `w * constant`, so a separate `w`
  term would be aliased. Name `w` in `predictor_basis_map` to add it anyway;
  it is then fitted as 0 and listed in `aliased_`. A `term_by_mapping`
  entry that cannot apply raises instead of being ignored. That covers an
  unknown column, use with `terms=`, a smooth demoted to parametric, and
  `pc` on the same smooth. Two departures from mgcv: `pc` with `by` is
  refused, where mgcv silently drops `pc` once `w` varies. And a constant
  negative `w` counts as constant, where mgcv's signed test
  (`sd(w) > mean(w) * eps * 1000`) leaves it uncentred and aliased with the
  intercept.

  Models persisted before this release load unchanged. The by-term is a new,
  last `Predictor::By` variant, so no existing struct or variant index
  moved.

## [0.14.6] — 2026-10-02

### Fixed

- **GLM fits stopped short of mgcv's REML optimum, because the gradient was
  not the derivative of the score.** `log|X'WX + S|` depends on ρ through β̂
  as well, since W is a function of μ̂. Those terms were missing or wrong in
  four places, each found by checking the gradient against finite differences
  of the score:
  - Fisher-weight families (Poisson, binomial, quasi, inverse Gaussian):

    the β-chain of `log|A|` was missing entirely. It is now included, with

    dβ̂/dρ from the observed penalised Hessian. Poisson, Bernoulli, Gamma and

    NegBin also gain the `d_variance` they had been missing.
  - Non-canonical links: the Newton β-chain used |α| where the score

    factorises the signed α = 1 + (y−μ)(V′/V + g″/g′).
  - NegBin: the ρ-gradient was Fisher while the score was Newton; the θ

    probes scored a frozen β instead of re-solving it; and a REML change

    could end the profile loop on its own. It is now only a veto on the

    gradient test.
  - Tweedie with profiled p: the p-axis gradient left out `log|H|`'s

    p-derivative (21.75 against a finite-difference 20.35).
  Gamma and Tweedie now use Newton weights in `log|H|`, as mgcv does for
  every family (`gam.fit3.r:118` sets `fisher` only for canonical links).
  The gradient now matches finite differences to 4e-9 (it was 2e-4 to 1.4e-3
  off). The fitted values (max relative error against mgcv on the repository's
  fixtures) are:

  ```text
  family                  0.14.5     now
  Bernoulli n=300         1.09e-3    1.7e-7
  Bernoulli n=1000        4.7e-4     5.6e-8
  Poisson                 7.8e-5     3.4e-6
  quasi-Poisson           1.7e-4     6.3e-8
  quasi-binomial          7.4e-5     1.9e-6
  Gamma                   6.1e-5     1.7e-8
  inverse Gaussian        3.3e-5     1.9e-6
  NegBin                  2.4e-3     2.5e-7
  NegBin, two smooths     1.1e-3     4.3e-6
  Tweedie, profiled p     6.3e-4     2.5e-7
  Tweedie, fixed p        3.3e-4     2.1e-4
  ```

  On harder two-smooth problems the remaining gap is 2e-5 to 3e-4. That is
  where mgcv stops on a flat REML ridge: mgcv's own score is lower at gamrs's
  λ̂. **Fits move**: λ̂ changes for every GLM family, so refits will not
  reproduce 0.14.5 curves to the last digits.

### Changed

- **`method="fREML"` and `method="REML"` no longer agree on GLMs.** That is
  correct. Fellner–Schall holds the working weights fixed, so it lands where
  REML would land without `log|H|`'s β-chain, which is exactly where REML
  used to land. Each now matches its mgcv counterpart. On the smoke-test data,
  REML gives λ = 91.558 (mgcv `gam`) and fREML gives 91.983 (mgcv `bam`).
- Gamma and inverse Gaussian no longer loosen the outer tolerance (it was
  5e-5); they use the default.
- Cost, as single-thread CPU time for three two-smooth fits against 0.14.5:
  Poisson 35 → 60 ms, Gamma (log) 40 → 42 ms, Gamma (inverse) 30 → 73 ms,
  inverse Gaussian 195 → 235 ms. The extra time comes from the β-chain and
  the extra outer iterations needed to reach the actual optimum. Gamma keeps
  the analytic outer Hessian under Newton weights. An FD Hessian took 3× the
  time for the same iterations. Inverse Gaussian stays on FD, where the
  analytic Hessian needed 6–7 iterations instead of 4–5.

## [0.14.5] — 2026-10-02

### Fixed

- **`fit_shash` stopped a smooth's λ where its arithmetic had already run
  out.** The shash outer search clamped every ρ at a fixed ±30. For a μ-smooth
  that is exactly linear, λ runs to the edge, and at e^30 the penalty swamps
  `X'X` so badly that the fit is round-off: scaling y by (1 + 1e-10) moved
  laml by 2.8e-3 and the 0.9-quantile by 4.2e-5, erratically (1e-12 gave
  7.5e-5, 1e-8 gave 1.9e-4). The upper end of the box is now the same bound the
  scat outer has used since 0.14.3, per smooth:
  `ln((grad_tol/eps) · max diag X'X / max diag S0)`, still capped at 30. On
  that fit ρ stops at 25.16 and the same perturbations move the quantile by
  2e-7 or less (2.4e-9 on the regression case). Fits whose smooths sit inside
  the box are unchanged; the shash mgcv parity tests pass as before.

- **Tweedie with profiled p: fits that did not converge, and a p range that
  was not mgcv's.** On Poisson-like counts (where mgcv's `tw()` puts p at its
  1.01 floor) a two-smooth fit ended unconverged on 3 of 8 seeds, 98 outer
  iterations on one, and every fit, converged or not, was 2–6% off mgcv's.
  Four defects, found by checking each derivative against finite differences:
  - p was `1 + sigmoid(θ)` clamped to [1.05, 1.95] inside a θ box of ±10, so

    across most of the box θ moved and p did not. The criterion went flat but

    its gradient (scaled by dp/dθ at the clamped p) did not: 24.9 against a

    finite-difference 0. p now uses mgcv's own map,

    `p = (1.01 + 1.99·e^θ)/(1 + e^θ)`, with no clamp, so the range is mgcv's.
  - Near either end of that map the score is ∝ e^θ, so stopping the p axis at

    θ = −10 left 0.41 REML units on the table; the box now ends at ±30.
  - `TweedieVariance` never implemented `d_variance`, so every observed-

    curvature weight for Tweedie used the trait's zero default.
  - The ρ-gradient left out `log|H|`'s β-chain term, a documented

    "parity floor". It is now included, with dβ̂/dρ from the observed

    penalised Hessian; the Fisher factor gave it 5–9% off.
  On the same eight seeds, profiled p: all converge in 6–20 iterations,
  p = 1.0100000 where mgcv has 1.01000, fitted values within 1e-6–2e-5 of
  mgcv's (were 2–6%). Fixed p against mgcv `Tweedie(p)`: median 2.2e-3 → 2.8e-4
  at p = 1.2 and 1.5e-3 → 9.6e-4 at p = 1.5. What is left there is mgcv
  stopping early on a flat ridge: mgcv's own REML is lower at gamrs's λ̂
  (9.7e-5 on seed 0). The Tweedie criterion itself is unchanged, bit for bit.
  NegBin, ocat and scat take a separate path and are unaffected.

### Changed

- **A typed `ParametricTerm` on a constant column is aliased, not refused.**
  `Gam(terms=[..., ParametricTerm("c")])` with a constant `c` raised
  `ValueError: column is constant … would produce a singular design` before
  the fit. Since 0.14.3 the fit handles exactly this: the coefficient is
  zeroed and the rank-deficiency warning names it (`c (determined by
  (Intercept))`, or `c (identically zero)` for an all-zero column), and
  predictions equal the fit without the term. mgcv fits it the same way.
  `CrTerm` on a constant column still raises: no spline basis exists on one
  value, and mgcv refuses that too.


## [0.14.4] — 2026-10-02

### Fixed

- **scat's outer Newton steered with the wrong curvature, so multi-smooth fits
  took 40–200 iterations where mgcv takes 8–16.** The deviance part of the
  joint (ρ, shape) Hessian read ∂D/∂μ and ∂²D/∂μ² off the family at the ν and
  σ² the fit *started* from, while every other piece used the current θ. Once
  the shape axes moved, every ρ curvature was off. On a 10-smooth, 1,000-sale
  fit the two near-linear terms came out 10× too flat (`fireplace_count`
  1.34e-2 against a finite-difference 1.37e-1); Newton then overshot, the
  gradients on those terms flipped sign every iteration, and the line search
  halved every step, which throttled the axes that were otherwise converging.
  The analytic gradient was right throughout (it matches finite differences
  to 4 digits), so fits still converged to the right place, slowly.

  Found by splitting the Hessian into its components and checking each against
  finite differences: the penalty and log|A| parts matched and the deviance
  part did not (0.051 against 0.303). The fix is two lines; the same stale read
  in the shape-gradient chain is fixed too (it vanishes for scat's identity
  link but would not for a log-link family on that path).

  Measured against 0.14.3, same build:
  - 10-smooth scat fits (six heatmap-shaped seeds): 12–17 outer iterations
    (mgcv 8–16), 0.6–0.9 s; one went from 153 iterations and 210 s to 17 and
    0.9 s. Fitted values move closer to mgcv's (e.g. 2.0e-4 → 5.6e-6 sd).
  - The 1,000-sale start-basin fit: 133 → 26 iterations, 12.8 → 2.1 s, same
    REML (760.848, mgcv's).
  - 20 real single-term scat fits: 120 → 100 iterations, REML unchanged
    (within 3e-8), median curve gap to mgcv 1.1e-5 → 2.1e-6 sd.
  - Gaussian, binomial, Poisson and NegBin fits: unchanged.

  The single-smooth Hessian test could not see this: its bar is an absolute
  0.1 on every entry below 1, and these entries are ~1e-2. A new test checks
  three smooths at shape values away from the starting ones, entry by entry.

## [0.14.3] — 2026-10-01

### Fixed

- **A rank-deficient design is fitted, not refused in Cholesky.** Two land-use
  tags marking the same 3 homes (`water`, `has_docks`) in a 300-sale hedonic
  fit, or two bath counts that sum to 2 on every one of 100 sales (so together
  they reproduce the intercept), raised `RuntimeError: singular system:
  Cholesky failed`. mgcv fits both. Such a design has a direction that neither
  the data nor any penalty pins down, so `X'WX + Σλ_jS_j` is singular at every
  λ and no outer step can help.

  Before the fit, the joint penalty null space (the space the REML score
  already treats as unpenalised) is searched for directions the data also
  misses. Per direction, the latest unpenalised column carrying it is removed,
  with the intercept considered last. A penalised column is removed only when
  nothing else can absorb the direction, e.g. two smooths of one covariate,
  where the later smooth loses a column as in mgcv's `gam.side`. The reduced
  problem is fitted and the coefficient comes back as exactly 0 with zero
  variance. A `UserWarning` names it and what it duplicates (`has_docks
  (determined by water)`, `baths_half (determined by (Intercept),
  baths_full)`). `Gam.aliased_` lists the zeroed coefficients and survives
  save/load, `Gam.rank_` counts the identifiable ones, and on the Rust side
  `FittedGam::aliased_coefficients()` returns them. This covers every family
  and each `fit_shash` block; `fit_gaulss` already fitted these.

  On both real cases the reported rank is mgcv's (51 of 52, 43 of 44), and
  the fit equals gamrs's own fit without the aliased column to 4e-15.
  Against mgcv's fit without that column, fitted values agree to 1.3e-6 and
  1.4e-6. (On 0.14.2's β-solve the gap was 5e-4 for the full-rank design too;
  the uniform-ridge fix below closes it.) Two deliberate differences from mgcv.
  First, gamrs's fit *is* the fit without that column. mgcv's own rank-deficient fit is 1e-4 and
  7e-4 off that on log price, because its REML and scale estimate keep the
  zeroed coefficient in `Mp` (`gam.fit3.r:621, 644`). Second, on the bath
  counts mgcv zeroes the intercept (leaving `baths_full` = 6.30 and
  `baths_half` = 6.43), where gamrs zeroes `baths_half` and keeps the
  intercept meaningful.

  Across 10 alias shapes × 9 families (exact, rescaled and 1e-10-perturbed
  copies, complements, dummy partitions, sums of tags, `s(x)+s(x)`,
  `s(x)+x`), Cholesky failures went from 44 to 0. The unguarded Gaussian
  fit used to *succeed* on three of those shapes, on a factor with pivot²
  ≈ 1e-16, and split the aliased coefficients arbitrarily. A well-posed
  design pays one Cholesky of `X'X + ΣS` for the check, with no measurable
  change in fit time.

- **A `scat` fit whose intercept came back at a fraction of the response
  level.** A 10-term `family="t-dist"` fit on ~1,800 house sales (raw prices,
  identity link) returned `coef[0]` ≈ 56k on a 200k mean — fitted values at
  0.08–0.28× the prices, `converged_ = False` after 9 outer iterations — on
  0.13.2 through 0.14.2, while 0.13.1 returned 199.9k. Gaussian was fine on
  every version.

  The defect is in the inner solve, and it is old: β̂ was solved from a second
  factorisation of `A + 1e-12·max|A_ii|·I`, a uniform ridge kept for v0.x
  byte-parity. Uniform is the problem. The `lot_sqft` term (values 1.1e3 to
  2.5e8, quantile knots leaving one interval ~1e4× longer than the rest) has a
  penalty with `max diag S = 2.5e10`; `SmartInit` pins its λ at the 1e6 cap;
  `A`'s largest diagonal is then 2.5e16 and the "rounding" ridge is 25,000 on
  an intercept diagonal of 2,147. The very first PIRLS solve returns β̂ at
  2147/(2147+25424) = 0.078 of the response level — the measured ratio to
  three digits, and it tracks `2147/(2147 + 0.0254·λ)` across λ = 1e3…1e7 —
  and PIRLS cannot leave it: every Newton step re-solves the same ridged
  system and the penalised-deviance test rejects it, 50 iterations, not
  converged. The outer Newton then optimises a criterion whose inner solution
  is not the penalised-deviance argmin, and its own REML value at where it
  stops (4028) is far above the value at 0.13.1's answer (1319).

  Why 0.13.1 got away with it: its ρ-gradient carried the spurious
  `½·c·λ·S[i*,i*]·tr(A⁻¹)` term 0.13.2 removed — proportional to λ, so on
  this term it read ~1e4 and drove λ from 1e6 to 1e-7 in the first steps,
  out of the regime where the ridge bites. Removing it was right; it exposed
  the ridge. Restoring it on head makes the fit fail at iteration 1.

  The unridged factor already had to succeed before the ridged one was ever
  built, so the ridge never guarded against a singular system. β̂ is now
  solved from the one factor the score reads
  (`linalg.rs::factor_and_solve`). On the reported fit: intercept 56,103 →
  199,853 (0.13.1: 199,869), mean(fitted)/mean(y) 0.280 → 0.999, corr 0.776
  → 0.871, converged in 45 outer iterations; the inner PIRLS at the start
  point goes from 50 iterations unconverged to 4. A synthetic two-term case
  (`tests/tdist_intercept_collapse.rs`: one covariate integer-valued in a
  narrow band with three far-out values, t₅ noise on a 200k level) goes from
  intercept 158,622 to 200,251. Not `scat`-specific — the same solve serves
  every PIRLS family and the Gaussian closed form; it needs one penalty
  block ~1e13× the intercept's diagonal to matter, which is why 24 parity
  fixtures never saw it.

- **The ρ box now ends where the factorisation stops being computable.**
  Removing the ridge above exposed a second, older defect: `A = X'WX +
  Σλ_jS_j` is factorised as is, so once `λ_j·S_j` dwarfs `X'WX` the penalty's
  null-space directions (a smooth's linear part is not axis-aligned) are
  recovered from a cancellation of order `eps·λ_j·max diag S_j / max diag
  X'X`. Past `grad_tol / eps` (≈ 4.5e8) that round-off exceeds the gradient
  tolerance and the REML surface grows a slope of its own. Measured on seed 29
  of `tests/outer_indefinite_axis.rs` at fixed shape: `g_ρ` = −6.8e-6 at
  ρ = 20, −1.1e-2 at 30, −11 at 38.6, where the true gradient decays like
  1/λ; the outer followed it to λ = 5.7e16, edf 2.63 on a curve that is a
  straight line at edf 2.0000, and reported `converged = false`. 0.14.2
  never got there by accident: its ridge began crushing the intercept around
  ρ = 25 (score 62 → 98 → 1,207 → 25,822 along ρ), a wall that stopped the
  outer at ρ = 20.

  `axis_bounds` now caps each ρ_j at `ln((grad_tol/eps)·max diag X'X / max
  diag S_j)` (still at most the old 50); the lower bound stays at −50. mgcv
  avoids the region by reparameterising (Wood 2011 Appendix B); until gamrs
  does, the box ends where the arithmetic does. The 117-fit sweep: non-
  converged 1 → 0, outer iterations 3,866 → 3,390. Seed 29 converges at
  ρ = 22.7 with REML 62.2374 (0.14.2: 62.2384) and edf 2.0000, in 86 outer
  iterations against 0.14.2's 13 — it now walks to the bound and settles ν
  there rather than stopping on the ridge's wall. Draws whose λ̂ used to sit
  above the new bound land on it and are classified converged by the
  boundary KKT test; their fits are unchanged to the printed digits because
  such a term is already at its null-space edf.

- **`scat` now starts its smoothing parameters where mgcv does.** A 10-smooth
  `family="t-dist"` fit on 1,000 house sales ended 15.3 REML units worse than
  mgcv `gam(method="REML")`: `lot_sqft` came back a straight line (edf 1.00)
  where mgcv fits a curve (edf 4.50). Both libraries score the same criterion
  (mgcv at gamrs's point: 776.164; gamrs: 776.149). Along `lot_sqft` it has
  two basins, a minimum at log λ −2.19 and, past a ridge near 6, a shelf as
  λ → ∞. `SmartInit` divides every `‖S_j‖_F` by one global `‖X‖_F²` and
  started that skewed term at 6.48; mgcv's `initial.sp` starts it at −0.11.
  mgcv's own Newton, given gamrs's start, lands on the same shelf. The basin
  boundary is between 5.00 and 5.25. Once the β-solve fix above let the fit
  report `converged_ = True`, the wrong answer was silent.

  `scat` now uses `MgcvInit`, a port of mgcv 1.9-3's `initial.sp` on the
  design `initial.spg` weights for an extended family (`½·Dmu2` at
  `mustart`). It matches mgcv's own `initial.sp` to 1e-9 on mgcv's own `X`
  and `S`, weighted and unweighted (`tests/initial_sp_parity.rs`). On the
  heatmap benchmark's 16 fits (REML minus mgcv):
  - m04 wide goes from +15.31 to +0.00;
  - m01 wide goes from +14.32 to +3.28;
  - m02 wide goes from −8.86 to +1.24, now mgcv's basin rather than a luckier one;
  - the other 13 stay within 0.03.

  NegBin, Tweedie and ocat keep `SmartInit`. Write-up:
  `docs/scat_start_basin_bug.md`.

- **scat's default ν and σ² starts are mgcv's, and small responses are
  standardized too.** Without `df=` or `sigma2=`, a scat fit now starts at
  mgcv's `preinitialize`: ν = 3 + e^1.5 (was 5) and σ = 0.8·sd(y) (was
  sd(y)). `scat_response_scale` dropped its sd ≥ 1 floor. Under the floor, a
  response such as price/1e6 (sd ≈ 0.1) was left unstandardized, so its
  O(1)-tuned σ² start was far off and the outer loop walked it down one capped
  step at a time.

  On the heatmap benchmark:
  - m01 wide now matches mgcv (REML 16.594 vs 16.593); it was 3.3 behind with
    the new λ start alone.
  - Outer iterations fall on 12 of 16 fits (e.g. 200 → 16, 200 → 48).
  - m18 wide now hits the 200 cap.

### Build

- **The Linux wheel's OpenBLAS is now built as configured, not for whichever
  runner built it.** The wheel builds inside maturin-action's manylinux
  container, which forwards `RUSTFLAGS` but not `OPENBLAS_*`, so OpenBLAS never
  saw `DYNAMIC_ARCH=1` or the `TARGET=PRESCOTT` pin and compiled one core for
  the build runner's CPU. An AVX2 runner gave AVX2 kernels (`CORE=ZEN`). An
  AVX-512 runner gave `CORE=COOPERLAKE`, with AVX-512 on the unconditional
  path: such a wheel would SIGILL on AVX2-only CPUs, and the release guard (a
  fit under Intel SDE emulating Haswell) refused to publish four 0.14.3
  builds for exactly that. Forwarded, OpenBLAS builds PRESCOTT common code
  plus per-core kernels chosen at runtime, as the macOS wheel always has.
  Machines with AVX-512 now get OpenBLAS's AVX-512 kernels rather than
  whatever the runner happened to be.

## [0.14.2] — 2026-09-04

### Fixed

- **`scat` fits that a saturating shape parameter used to make unfittable.**
  A single-smooth `family="t-dist"` fit (k=12, n=66) that 0.13.1 fits raised
  `RuntimeError: solver did not converge after 200 iterations (last grad norm
  = 5.646e-2)`. Three separate defects in the shared outer Newton, each only
  reachable once a shape axis saturates — which for scat / ocat / tweedie is
  the normal state on data the shape parameter cannot be identified from, and
  is why 24 positive-definite parity fixtures never caught them.

  1. **A shape axis pinned at its bound throttled every axis that could still
     move.** The per-axis step cap was applied as one global shrink
     `min_i(cap_i/|s_i|)` measured over the unprojected step, so an axis
     sitting on its bound and asking for +19.4 against a cap of 1.0 shrank the
     whole step by 20x — even though that component is clamped away at every
     trial point. ρ crawled up its ridge at 0.042 per iteration instead of
     0.83, and `log σ²` moved 5e-7 while carrying a real (FD-confirmed)
     gradient of 5.6e-2. The step is now projected onto the feasible box
     before the cap is measured. On the reported fit: 200 iterations and an
     error → 29 iterations, converged, at a REML score 5.5e-5 *lower* than
     where the crawl ran out of budget — and 29 is iteration parity with
     0.13.1's 27.
  2. **A concave axis crawled to its bound.** Where curvature is negative the
     score has no interior optimum in that direction, so over the box its
     minimum is a face — a point available in closed form. Newton instead
     proposed `-g/|H|`, measured at 0.02 per iteration against a distance of
     2.0. That point is now probed directly.
  3. **Exhausting the iteration budget discarded the fit.** mgcv warns at its
     own cap (`gam.fit3.r:1656`) and returns the estimate; gamrs raised, which
     made this the only exit in the outer loop that threw — the step-failure
     exit beside it already returned a fit with a classified `converged` flag.
     Both exits now share one classifier, and `Gam.fit` emits a `UserWarning`
     when `converged_` is false so the returned-not-raised case is not silent.
     Raising the budget instead would have been the wrong lever: on the worst
     draw, iterations 89 → 220 bought 1.3e-8 REML units and $19 on a $550k
     curve, chasing ν from 1369 to 21963 on data that identifies neither.

  Measured over 117 fits of the regime (39 draws x 3 signal shapes, scat n=66
  k=12 — `tests/outer_indefinite_axis.rs`): hard failures 6 → 0, outer
  iterations 5471 → 3866 (−29%), fits needing more than 40 iterations 28 → 19.
  Inner PIRLS calls rise 9463 → 11105 on that sweep (+17%, ~9% wall) because
  the bound jump is probed on draws where it does not win.

  **What moves and what does not**, checked against the released 0.14.1
  directly rather than inferred from the test bars:

  - **Bit-identical**: eight fixtures — Gaussian smooth / near-linear /
    wiggly, Poisson, Gamma, Bernoulli, inverse Gaussian, and the well-behaved
    `1d_scat_unweighted_n300_k10` — same outer iteration counts and the same
    edf, REML and predictions to 12 significant digits. (`near_linear` is the
    flat-ridge Gaussian that 0.14.0 moved; it does not move again here.)
  - **Moves, and toward convergence**: any fit whose Hessian goes indefinite,
    which is not only `scat`. It happens wherever a curvature diagonal turns
    negative, so a Gaussian fit can reach it too — measured on the 2-D
    thin-plate smoke fixture, ρ̂ moves 2.1e-7 relative (−11.48289205 →
    −11.48289446) and the fitted values 1.1e-8, at the same 10 outer
    iterations. The new arm lands at the **lower** REML of the two, so the
    movement is toward the criterion's optimum, not away from it. A `scat` or
    `ocat` fit whose shape parameter saturates moves by much more, and that
    is the point of the release.

  Note for anyone reading a λ̂ at the edge of its box: the bound jump can
  propose exactly that (the thin-plate fit above is offered ρ = −30 on its
  first iteration) but it is a probe, accepted only on a score improvement,
  and the optimiser walks back off the clamp — that fit converges at
  ρ̂ = −11.48. A λ̂ pinned to ±30/±50 at convergence still means what it
  always meant: the ridge ran out of the box.

### Performance

`bench_scat_profile`: outer iterations 15.0 → 10.0 per fit (−33%) at unchanged
wall time (11.31 s vs 11.33 s, min of 3). `bench_nb` and `bench_multi_smooth`
neutral to slightly better. mgcv's steepest-descent trial for indefinite
problems (`gam.fit3.r:1561-1602`, enhancement (iv) of its own header) was
ported, measured at **5.2x the inner PIRLS calls** for a 2.7% iteration
reduction and no failures fixed, and declined — `Sstep = -grad/max|grad|` is
unscaled, so its largest component is whichever axis is already at its optimum.
The reasoning is recorded in `src/outer/step.rs` next to the cheap replacement.


## [0.14.1] — 2026-09-03

### Added

- **`pc` — mgcv's point constraint — now does something.** `Gam(...,
  term_pc_mapping={"x": v})` was accepted and dropped on the floor: two fits
  differing only in it returned bit-identical predictions and the same
  `edf_total_`. It now fits `s(x, pc=v)`: the smooth passes through zero at
  `x = v` and the intercept absorbs the level, exactly as
  `mgcv:::smooth.construct3` does it (the constraint row is the uncentred
  basis evaluated at the point, absorbed through the same Householder
  null-space as the centering row).

  Predictions, λ̂ and edf do **not** move — `pc` re-parameterises the same
  model space, and the CR penalty annihilates constants — so if you were
  checking `pc` by diffing predictions, that check could never have worked.
  What moves is the split between the intercept and the smooth, which is
  what a caller reading a *partial* curve (`gam[["__constant__", term]]`)
  reads. Measured against `mgcv::gam(y ~ s(gla, bs="cr", k=6) + s(conc,
  bs="cr", k=3, pc=0))` on 500 rows: the constrained term is zero at the
  point in both (5e-17 vs 4e-17), intercepts agree to 2.0e-6 relative and
  the term's curve to 7.6e-5 — the same band as the unconstrained arm of
  the same fixture (2.2e-12 / 2.3e-6).

  Available on the CR bases: `CrTerm(pc=)`, `CrStableTerm(pc=)`,
  `TermSpec::Cr { pc }`, `TermSpec::CrStable { pc }`, and
  `term_pc_mapping=` on the `predictors=` path. A `pc` that reaches a term
  with no centering constraint to replace — a parametric/linear or
  random-effect term, including a CR term demoted to parametric for having
  too few distinct values — is refused with a `UserWarning` rather than
  dropped quietly, as are `term_pc_mapping` keys that name no fitted
  predictor.

### Performance

No regression on the path that passes no `pc`, bounded at **~1%** — measured on
the new `bench_design_prepare`, which times `Additive::prepare` alone because
that is the only stage the change touches. 10 interleaved samples per arm,
separate target dirs, pinned core:

| n | master min | branch min | ratio |
|---|---|---|---|
| 500 | 0.414 ms | 0.416 ms | 1.005 |
| 2000 | 1.655 ms | 1.640 ms | 0.991 |
| 5000 | 4.093 ms | 4.096 ms | 1.001 |

`pc` itself is not a cost: free through the Python surface (0.28 ms either way
on a single smooth), and **8–9% cheaper** at design assembly for n ≥ 2000,
because the constraint replaces an O(n·k) column sum over the raw design with a
single k-vector basis evaluation.

A note for anyone benchmarking this crate: the noise floor of a whole-fit A/B on
this hardware is **~8% at n=500**, measured by running one binary against a
byte-identical copy of itself. Single-sample comparisons at that scale say
nothing.

### Known, not fixed

`design="cr_stable"` is accepted and ignored in the same way — `self.design` is
never consulted at fit time, so `coef_` comes back bit-identical to `design="cr"`
while `bs_` reports `cr_stable`. The only route to the rotated basis from Python
is `terms=[CrStableTerm(...)]`.

## [0.14.0] — 2026-08-28

**`scat` / `t-dist` numerical results change again, and by more than 0.13.0
moved them.** Six separate defects were found in the REML machinery scat
drives, each traced to a line in mgcv's source and measured against it. λ̂,
edf, fitted curves, **and every standard error** move. They move toward mgcv:
against `mgcv::gam` on a common standardized problem, the worst of ten real
smooth terms goes from a 6.0e-4 relative curve error at 0.13.1 to 3.8e-5.

If you fit `family="scat"` / `"t-dist"`, expect different numbers after
upgrading — including from `predict(se=True)`, `vcov` and any confidence
interval, which 0.13.0 did not touch.

**Other families move slightly too, and it is worth knowing why.** The
curvature, edf and vcov fixes are all behind `Loss` hooks that default to
`None`, so those are scat-only. But three of the six defects were in the
*shared* outer loop — the convergence veto, the halving budget and
`grad_tol` — so every family that reaches a flat λ ridge now walks further
along it instead of stopping where the steps went quiet. Measured across the
non-scat parity fixtures, μ agreement with mgcv gets marginally **worse**
while σ̂² agreement gets **better**:

| fixture | max_rel μ | scale_rel σ̂² | outer iters |
|---|---|---|---|
| `1d_gaussian_near_linear_n500_k10` | 6.50e-7 → 3.92e-6 | 8.97e-7 → 7.96e-7 | 10 → 12 |
| `4d_gaussian_mixed_n1000_k10` | 4.72e-6 → 3.48e-5 | 8.05e-8 → 6.48e-8 | 11 → 16 |
| `8d_neighbourhoods_like_n15000` | 5.90e-6 → 1.50e-5 | 6.10e-7 → **2.19e-7** | 9 → 11 |
| `10d_gaussian_n3000_k8` | 2.19e-6 → 6.53e-6 | 1.18e-7 → **4.13e-8** | 11 → 14 |
| `additive tw profile-p n600 k8` | 4.73e-4 → **3.30e-4** | — | — |

That is the flat-ridge effect, not a regression: on `near_linear` — a term
that is very nearly a straight line, so its ridge runs to λ→∞ — ρ̂ goes
17.770 → 19.766, further up a ridge mgcv also does not finish climbing. Every
one of these stays two or more orders inside its parity bound (the Gaussian
bars are 5e-4), and Tweedie improves. Note the **iteration counts rise
~20–45%**, so non-scat fits get somewhat slower as well.

The full write-up, including what was measured and ruled out, is
`docs/scat_adjuster_parity_2026-08.md`.

### Fixed
- **The REML score used the wrong curvature, so scat was optimising the wrong
  function.** The score's `log|H|` term was evaluated on the working-weight
  matrix `A`, but `irls_observed_pair` substitutes the positive *expected*
  curvature wherever the observed `½·D_μμ ≤ 0` — that substitution is what
  keeps `X'WX + λS` factorisable, and it is correct for the β step, but it
  means `A` is not the Hessian of the penalised deviance on those rows. mgcv
  keeps the observed weight, negatives and all (`gam.fit4.r:367`, `w <-
  dd$Deta2 * .5`), and only zeroes a row if the factorisation comes back
  indefinite.

  **This is proven against mgcv, not argued.** Evaluated on mgcv's own
  `sp_ladder` at pinned shape — a pure λ-slice, so nothing about gamrs's
  optimiser enters — gamrs's score now reproduces mgcv's REML at all 7 rungs
  to **3e-6 absolute** on values of ~7325, i.e. 4e-10 relative. The old
  working-weight `log|A|` misses the same ladder by 2.8e-2. Locked by
  `scat_criterion_matches_mgcv_on_its_own_sp_ladder`, which fails on the old
  criterion.

  One seam decides this: `family_observed_score_weights` in `pirls.rs` sets
  what `fit.a_factor` is, and `log|H|`, `tr(H⁻¹S)`, `a_inv`, the gradient's
  `h_diag` and the Hessian all read that one factor, so they cannot disagree.
  `Loss::has_observed_curvature()` lets families without a weight switch skip
  the work entirely.

- **The implicit-function-theorem bracket was the same wrong matrix.**
  `compute_rho_envelope_gradient` solved for `∂β/∂ρ` against `fit.a_factor`
  when that factor was the working-weight one. At the converged fit the
  stationarity residual is 1.4e-8, so a central FD of β̂ is a trustworthy
  oracle: `∂β/∂ρ` was **2.576e-2** against `A` and **1.988e-8** against the
  observed Hessian, and the resulting score gradient went from 9.5e-4
  relative off its own FD to 5.6e-6. The bracket is indefinite by
  construction, so it needs LU rather than Cholesky. Locked by
  `ift_dbeta_drho_matches_fd_of_beta_hat`.

- **The outer loop concluded convergence from a small score change.** mgcv
  does the opposite: `fast-REML.r:1587-1603` sets `converged <- TRUE`, clears
  it if any gradient exceeds tolerance, then clears it *again* if the REML
  value is still moving — the score-change test is a **veto**, never a reason
  to stop. gamrs returned `converged: true` on a small `|ΔREML|`, so on a flat
  λ ridge the loop stopped wherever the steps went quiet. On the synthetic
  flat-ridge fixture the criterion's argmin is at ρ ≈ 21.92 and the loop
  stopped at ρ ≈ 16.77.

- **The line search collapsed to a single probe on exactly the ridges that
  needed it most.** The step-halving cap carried a `stalled ⇒ 1 halving`
  branch ported from mgcv_rust (`smooth.rs:2741-2772`) that fired when
  `|ΔREML|/|v| < 1e-4` after iteration 3 — that is, on a flat λ ridge, where
  *more* halving is wanted. mgcv uses `maxHalf = 30` unconditionally
  (`gam.fit3.r:1230`, `mgcv.r:2212`). This was the root cause of a σ²-start
  sensitivity that had survived every other hypothesis: the saturated-basis
  fixture landed 9.1e-4 REML short from a `0.1·sd²` start and now lands
  2.5e-8 from it. Locked by `scat_fit_is_insensitive_to_the_sigma2_start`.

- **edf came from the observed pair; mgcv computes it from the Fisher pair.**
  mgcv keeps two factorisations on purpose — `gdi.c:2260-2290` finishes the
  observed-weight work, then overwrites `w <- sqrt(wf)`, re-QRs and rebuilds
  `P`, `K` and `rV` from that, "in order to compute effective degrees of
  freedom safely, and for posterior inference". For scat `wf` is the single
  scalar `(ν+1)/((ν+3)σ²)` (`efam.r:1327-1329`), so mgcv's scat edf is
  algebraically a Gaussian edf at effective smoothing `λ/c`, with no observed
  curvature in it anywhere.

  Verified in R against mgcv 1.9.4 at mgcv's own fit: mgcv reports
  `sum(edf) = 2.3879040656710795`; the Fisher-pair formula gives
  `2.3879040656711243` (**+4.5e-14**), the observed-weight pair gives
  `2.3807272805472910` (**−7.2e-3**). 23 of 620 rows had `w_obs ≤ 0`.
  New `Loss::expected_curvature_weights`, and `GaussianInnerFit` now carries a
  `fisher` pair built in PIRLS where family and penalty are both in hand.

- **`vcov` likewise, and σ² was double-counted in it.** mgcv builds `rV` from
  that same `sqrt(wf)` re-factorisation and reports `Vp = rV·rV'·scale`, so
  coefficient covariance comes from the Fisher factor too. Verified in R on
  mgcv's own design and penalty: the Fisher inverse matches `m$Vp` to
  **7.8e-15**, the observed inverse — what gamrs used — to **2.2e-2**.

  Separately, `compute_vcov` multiplied by `scale = σ²` when the Fisher weight
  `c = (ν+1)/((ν+3)σ²)` already contains `1/σ²`. That is precisely why mgcv
  reports `scale = 1` for scat: the dispersion is carried by `wf`, not by the
  multiplier. The reported vcov sat a further 31.4% off. End-to-end against
  mgcv's `Vp`, max relative difference goes **3.196e-1 → 8.7e-3**, and
  `se(β₀)` reads 1310.00 against mgcv's 1309.99. gamrs still reports
  `scale = σ²` on the `FittedGam` — a deliberate divergence — it just must not
  be applied to the Fisher inverse.

- **`Gam(sigma2=...)` and `Gam(nu=...)` were silently discarded.** Neither was
  a constructor parameter, and a `**kwargs: Any` stashed anything
  unrecognised into `self._unknown_kwargs` without a word — five orders of
  magnitude of `sigma2` gave bit-identical fits. `sigma2` is now a real
  argument forwarded to the native scat init alongside `df` (= ν); it is a
  start, not a constraint, and it is load-bearing. Unknown keywords still do
  not raise (mgcv_rust source compatibility) but now **warn**, naming the
  ignored keys.

### Added
- **`evaluate_reml_at_scat` returns the analytic shape gradient**, from the
  same score type the outer Newton drives, and reports `grad_error` on
  failure rather than omitting the key — a caller defaulting a missing `grad`
  to NaN cannot distinguish "not computed" from "computed as NaN". The scat
  shape axes are a severe cancellation (`½·d(Dp)` and `−d(ls)` at ∓~300
  summing to −8.7e-4), so nothing but the real gradient can be checked
  against an FD here.

### Changed
- **`grad_tol` is 1e-7.** Swept against mgcv 1.9.4 run directly on ten real
  smooth terms: 1e-7 is the knee of the curve *and* slightly better than
  anything tighter on both of the two worst terms (worst-term curve error
  5.9e-4 at mgcv's own 5e-6, 3.8e-5 at 1e-7, unchanged below). The curve is
  not monotone in the tolerance, so a two-point comparison misleads — the
  full sweep is in the doc comment at `outer.rs`.

- **The scat parity bounds were recalibrated to the new criterion.** They had
  been set against the old one and carried 12×–28000× headroom, wide enough
  for a real regression to pass through. They now sit at ~5–10× over the
  measured value — tight enough to bite, loose enough that last-digit drift
  across a refactor is not a false alarm. Two bars were deliberately left
  alone as already in that band. Three stale justifying comments were struck,
  including one citing a "~1e-3 residual in scat's ρ-gradient" that now
  measures 5.6e-8.

### Performance
- **scat fits cost about 39% more** (`bench_scat_profile`, n=2000 k=10:
  41 → 56 ms/fit). This is the price of the correct criterion and is
  inherent — `a_factor` is now an extra O(n·p²) weighted product plus a
  factorisation per inner fit, and mgcv does the same two factorisations.
  Two redundant rebuilds were removed on the way (the IFT no longer re-forms
  and re-factorises a matrix `fit.a_factor` already is; `score_log_det_h` no
  longer rebuilds a matrix whose log-det is `fit.log_det_a()`), and the
  Fisher pair is now opt-in per fit via `PirlsOpts::want_fisher` rather than
  built on every inner iteration and used once.

  Across n it is not uniform: n=500 1.08×, n=2000 1.17×, n=5000 1.36×,
  n=10000 1.08×, and n=2000 k=25 **0.95×** — faster.

- **Other families pay a smaller, indirect cost**: no per-iteration work was
  added for them, but the outer loop no longer stops early, so it runs more
  iterations. On the parity fixtures that is 9 → 11 at n=15000 d=8 and
  11 → 16 on `4d_gaussian_mixed`. This was not separately wall-clocked —
  `bench_gaussian` and `bench_baseline` panic on fixtures absent from the
  repo, which is a pre-existing gap, not one this release introduced.

## [0.13.2] — 2026-08-27

A packaging and correctness release: the sdist is scoped to what actually
builds and tests the extension, and scat's REML ρ-gradient is fixed.

### Fixed
- **The sdist no longer ships `docs/`, `scripts/`, `tools/` or `.github/`.**
  `[tool.maturin]` carried no `include`/`exclude`, so `maturin sdist` packaged
  the entire tracked tree. None of the excluded paths build or test the
  extension — they are documentation and local development harnesses, several
  with absolute paths that only resolve on a developer's own box. `benches/`
  stays, because `Cargo.toml` declares `[[bench]]` paths into it. Verified by
  building an sdist locally: it now contains only `benches/`, `python/`,
  `src/` and `tests/`.

- **The shape-aware REML gradient's ρ (log λ) axis differentiated a ridge that
  is not there.** `compute_rho_envelope_gradient` added
  `½·c·λ_j·S_j[i*,i*]·tr(A⁻¹)` with `c = 1e-5·(1 + √n_pen)` — the adaptive ridge
  `OcatInner` bakes into the factor it returns. `PirlsInner`, which drives
  scat/TDist, NegBin and Tweedie, hands back an **unridged** factor (its 1e-12
  ridge goes on a copy used only for the β̂ solve). For those families the term
  was pure error, and being proportional to λ it grew without bound while the
  true gradient decays like 1/λ: on the scat FD probe it read 1.1e-2 at ρ = 0
  and 9.2e4 at ρ = 16. Harmless on a steep λ ridge, decisive on a shallow one —
  it flipped the gradient's sign, the outer Newton stepped the wrong way,
  step-halving found no decrease and `outer.rs` returned the standing point.
  The Hessian is finite-differenced on this same gradient, so `H_ρρ` came back
  negative where the surface is monotone.

  Inner solvers now declare what they ridge via
  `ShapeInnerBuilder::score_ridge_scale`. Alongside it, the `log|H|` β-chain
  term prefers `Loss::ift_trace_weight_derivs`' `dw_dmu` over `½·Dmu3` where the
  family supplies it — for scat the two differ on the outlier rows, where the
  working weight is the μ-independent expected curvature.

  Measured: `tests/parity_scat_flat_ridge.rs` goes from edf 2.1316 / $291.2
  against mgcv's 2.0102 to edf 2.0015 / $22.3, and its parity assertion is no
  longer `#[ignore]`d; `3d_scat_identity_n800` tightens 4× (2.2e-3 → 5.7e-4);
  Tweedie's ρ axis goes from 2.78e-2 to 2.42e-3 relative. The ρ axis is now
  asserted for scat (`score_tests.rs::tdist_analytic_rho_grad_matches_fd`, no
  longer ignored) and for Tweedie (`tweedie_analytic_shape_grad_matches_fd` now
  probes `i in 0..3`); both previously said "g[0] is verified separately", and
  it was not. `2d_scat_identity_n600` moved the other way (5.7e-4 → 1.08e-3)
  while its ρ̂ and edf moved toward mgcv's; bound retuned to 1.5e-3 with the
  reasoning recorded at the call site. Full analysis in
  `docs/scat_adjuster_parity_2026-08.md`.

### Changed
- **`tests/parity_scat_tf9963.rs` now runs on generated data.** Its fixture is
  `tests/fixtures/1d_scat_saturated_basis_n620_k5_cr.json`, generated by
  `scripts/r/gen_scat_saturated_basis_fixture.R` (seed 165), which restates the
  geometry that made the term a detector — n = 620, k = 5, 5 distinct x with
  counts [6, 161, 432, 19, 2], dollar-scale response, heavy-tailed noise — with
  numbers that are not anyone's. mgcv's reference outputs were regenerated
  against it (all three arms). The fixture still catches the defect it was
  written for: reinstating `TDist::score_rank_adjustment() == -1` moves it to
  edf 3.39 and 1.4e-2 relative, 14× outside the test's 1e-3 bound. A new
  `saturated_basis_fixture_has_an_interior_lambda_optimum` asserts the fixture
  has not drifted into the flat-ridge regime `parity_scat_flat_ridge.rs` covers.

## [0.13.1] — 2026-08-24

Wheels only. No library code changed; `pip install gamrs` returns the same
numbers on every platform that already had a wheel.

### Added
- **macOS Intel (x86_64) wheels.** Every release up to and including 0.13.0
  shipped macOS wheels for arm64 only — `macosx_11_0_arm64`, cp311–cp314 — so
  an Intel Mac matched no wheel, fell through to the sdist, and `pip install
  gamrs` turned into a from-source build needing a Rust toolchain and a
  compile of OpenBLAS. Intel was never dropped; it was never built. The
  release matrix now has a second macOS arm building `macosx_10_13_x86_64`
  for cp39–cp314, the same interpreter range the linux wheels cover.

  It is a per-arch wheel, not a `universal2` fat one: `blas-static` has
  openblas-src compile OpenBLAS from source for the host arch, so there is no
  fat `libopenblas` to `lipo` together, and the two arches need different
  portability pins anyway (`OPENBLAS_TARGET=PRESCOTT` vs `ARMV8`). pip prefers
  an exact-arch wheel over `universal2`, so nothing is lost.

  The Intel wheel gets the same two-knob OpenBLAS portability treatment as the
  linux one — `DYNAMIC_ARCH=1` for runtime kernel dispatch, `TARGET=PRESCOTT`
  to keep the common/driver code at the x86-64 baseline — plus
  `RUSTFLAGS=-C target-cpu=x86-64`, so a newer build host cannot bake an
  instruction into code that has to run on every Mac. The deployment target is
  pinned to 10.13 rather than inherited from the build interpreter, because an
  inherited one tracks the runner's macOS version and would tag the wheel
  `macosx_15_0_x86_64` — excluding the older machines the wheel exists for.

### Fixed
- The Intel job's runner label. `macos-13` was the last Intel image on the
  `macos-N` line and was retired on 2025-12-04. A retired GitHub-hosted label
  does not fail a job, it leaves it unassigned, so the arm queued indefinitely
  instead of building. It now asks for `macos-15-intel`, which GitHub supports
  until August 2027.

## [0.13.0] — 2026-08-24

### Fixed
- **`scat` / `t-dist` numerical results change — every fit, not just edge
  cases.** `TDist::score_rank_adjustment` returned `-1`, subtracting one from
  the penalty null-space rank inside the REML score's `log|λS|₊`. That term
  contributes `−½·rank·ρ`, so dropping the rank tilted the whole REML surface
  by `+ρ/2` per smooth and the outer Newton converged **under-penalised**. The
  override arrived labelled EXPERIMENTAL on an unrelated tensor-dispatch commit
  (`fa3df55`) and sat for three months; `rank_and_log_pseudo_det` was already
  returning the count mgcv uses.

  **If you fit `family="scat"` / `"t-dist"`, expect different smoothing
  parameters, different edf and different fitted values after upgrading.** They
  move toward mgcv, not away: on the real 620-row `garage_spaces` term (5
  distinct x, k=5, saturated basis) mgcv's own fixed-`sp` REML sweep bottoms out
  at edf 2.37, and gamrs went from edf 4.018 — mgcv's own answer at ~30× less
  penalty, 0.54 REML units worse — to edf 2.398. Agreement with mgcv's fitted
  values on that term went 3.32% → 0.034%. Every scat parity fixture tightened
  8–16×, so the test bounds came down with them:

      1d_scat_unweighted_n300   4.1e-3 → 3.8e-4   bound 5e-2  → 1e-3
      scat_raw_scale_via_rust   4.1e-3 → 3.8e-4   bound 5e-2  → 1e-3
      additive_2d_scat_n600     9.1e-3 → 5.7e-4   bound 1.5e-2 → 1e-3
      additive_3d_scat_n800     1.7e-2 → 2.2e-3   bound 3e-2  → 4e-3

  `tests/parity_scat.rs` no longer says "not byte-equivalent to mgcv" — it is a
  measured 1e-3 lock. New `tests/parity_scat_tf9963.rs` locks the saturated-basis
  geometry the defect was found on (5 distinct x against k = 5) against mgcv's
  answer from all three arms it can produce (`gam`+REML, `bam`+REML,
  `bam`+fREML). The three general synthetic fixtures all passed at 5e-2
  throughout the defect's life, so that geometry is the detector. (Its fixture
  was replaced with a generated restatement in 0.13.2 — see that entry.)

### Changed
- **`method="fREML"` now fits on REML — and says so — where Fellner-Schall was
  never ported.** Fellner-Schall is a real solver (shipped in 0.6.0) and is
  still honoured on the GLM envelope driver: bernoulli, poisson, gamma,
  inverse-gaussian, quasipoisson, quasibinomial. It never reached four other
  drivers — the gaussian closed-form path, the quantile path, the profile-shape
  path (negbin), and the joint shape-parameter path (scat / tweedie / ocat) —
  and those ran damped Newton regardless, so on them `method="fREML"` was a
  **silent no-op**: REML and fREML came out bit-identical with nothing telling
  the caller.

  Those paths now emit a `UserWarning` naming the parameter, the family and the
  substitution, and fit on REML. Nothing statistical is lost and in general
  something is gained: gamrs' fREML is Fellner-Schall (Wood & Fasiolo 2017) and
  mgcv's `bam(method="fREML")` is the REML criterion computed the fast way —
  score two `sp` vectors with `sp` pinned and bam's fREML and REML criteria
  return identical numbers — so both are routes to the same criterion, and
  damped Newton on the REML score is the stronger route. Measured the same day:
  on a 620-row 7-smooth production design `bam`+fREML stalls **5.57 REML units**
  short of the converged answer and returns to it when started there, while
  gamrs' REML matches mgcv's REML per-term smoothing parameters to five
  significant figures.

  `method="fREML"` therefore keeps working everywhere it worked before; the
  only new thing a caller sees is the warning. The Rust API is the exception
  and raises `GamrsError::InvalidParameter` on those four drivers — a direct
  Rust caller is not the compatibility surface, and the Python wrapper is built
  on that error.
- **The Python constructor no longer defaults `scat`/`t-dist` to
  `method="fREML"`.** Every family now defaults to `"REML"`. This is a no-op on
  results — the fREML default was one of the silent no-ops above — but it means
  the declared optimiser is the running one, and no scat user is warned about
  an optimiser they never asked for.

### Docs
- `df=` / `nu=` for `scat` is documented as a **seed, not a constraint**, which
  is where it differs from `mgcv::scat(theta=)`: gamrs seeds the outer Newton's
  `log(ν − 3)` axis and then re-estimates it alongside λ and σ². Sweeping
  `df` 3.5 → 100 on the `garage_spaces` term leaves the fitted shape and λ
  unchanged to 4 significant figures. Pinning would need a fixed-shape-axis
  mechanism the shape-aware outer does not have for any family (negbin `theta`
  and tweedie `p` are seeds too), so this release states the behaviour rather
  than half-changing it.
- `docs/perf.md` no longer advises `method="fREML"` for gaussian at large n —
  gaussian is the closed-form path and never ran Fellner-Schall.
- README: scat parity figures updated to the post-fix bounds; the versioning
  note tracks 0.13.x.

## [0.12.3] — 2026-08-21

### Fixed
- **All-parametric designs now fit for every family, not just gaussian.** 0.12.2
  opened this path for gaussian only: the other families reach the penalised
  PIRLS solvers, and those called `combined_s`, which read the design width off
  `s_list[0]` — a penalty that does not exist when there are no smooths. So
  `fit` kept an explicit refusal for them rather than panicking in native code.

  `combined_s` now takes the design width as a parameter. Every caller already
  holds the design, so each can answer it, and an empty `s_list` assembles a
  zero penalty of the right shape instead of indexing into nothing. That turns
  penalised PIRLS into plain unpenalised IRLS, which is what an unpenalised fit
  of a non-gaussian family is — verified against closed form: a bernoulli fit of
  a saturated 2x2 design returns the log-odds to ~1e-15, its fitted values are
  the two group rates, `get_lambdas()` is empty and `edf_total` is the
  coefficient count. The special case added to `src/inner/closed_form.rs` in
  0.12.2 is gone, since the general path now covers it.

  The lasting shape is a `Penalties` type owning the list and the width together,
  so the width travels with the penalties instead of being passed alongside them
  at eleven call sites; that refactor is deliberately deferred.

## [0.12.2] — 2026-08-20

### Fixed
- **An all-parametric design is now fitted instead of refused (gaussian).** A
  predictor with only 2–3 distinct values is demoted to a parametric term, so a
  design made entirely of low-cardinality columns had no smooths at all —
  and `fit` raised *"All terms are parametric; a gamrs fit needs at least one
  smooth or random-effect term"*. That made gamrs unusable as a drop-in for
  mgcv anywhere a caller fits one submodel per feature: mgcv fits such a design
  without complaint, and any binary column (`pool`, a flag) hits it.

  With no smoothing parameters there is nothing for the outer Newton to search
  over, so `src/fit/gaussian.rs` skips it and takes the single unpenalised inner
  fit, and `src/inner/closed_form.rs` assembles a zero penalty of the design's
  own width (`combined_s` cannot infer that width from an empty `s_list`). The
  result is exactly weighted least squares: coefficients and predictions match
  `numpy.linalg.lstsq` to ~3e-7, `edf_total` equals the coefficient count,
  `scale_` is the residual variance on `n − p`, and `get_lambdas()` is empty.
  `n_iters` is 0 and `converged` is True because the answer is closed-form
  rather than iterated.

  **Gaussian only.** Every other family reaches the penalised PIRLS solvers,
  which still assume a non-empty `s_list`, so they keep an explicit refusal
  (now naming the family) rather than reaching a native panic.

## [0.12.1] — 2026-06-11

### Fixed
- **`fit_shash` robustness on near-Gaussian (and skewed / heavy-tailed) data.**
  v0.12.0 errored `SingularSystem: −Hess (Hp) is not SPD` on data with little
  skew/kurtosis (ε≈φ≈0) — common, and exactly where shash should reduce to a
  Gaussian. Two causes, both fixed in the outer REML (`src/gamlss/shash_reml.rs`):
  (1) `reml_eval`/`reml_grad` now perturb the penalised Hessian to SPD (mgcv's
  "ensure negative-definiteness" step) instead of erroring when the weakly-
  identified ε/φ directions carry ~0 curvature; (2) the smoothing-parameter
  search now clamps `ρ` to a sane range and rejects non-finite criteria — at
  absurd `ρ` the penalty `exp(ρ)·S0` overflowed the Hessian into a *finite
  garbage* `laml` the line search wrongly accepted, driving the fit to
  over-smooth μ all the way to linear (EDF→Mp). `fit_shash` now converges and
  recovers mgcv's fit on Gaussian/skewed/heavy-tailed data (e.g. Gaussian:
  μ̂ vs truth corr 0.999, EDF 12.1 vs mgcv 12.05, log-sp 4.90 vs 4.97).
  Regression guard: `fit_shash_converges_on_{gaussian,skewed,heavy_tailed}_data`
  unit tests (the earlier mgcv parity test only exercised shash-distributed
  data, so it never caught this).

### Docs
- README: added the `fit_shash` (sinh-arcsinh GAMLSS) section.

## [0.12.0] — 2026-06-11

### Added
- **GAMLSS: sinh-arcsinh (`shash`) — the first NON-orthogonal multi-linear-
  predictor family.** `gamrs.fit_shash(X, y, mu_terms=…, tau_terms=…,
  eps_terms=…, phi_terms=…)` fits all four sinh-arcsinh parameters — location
  μ(x), log-scale τ(x) (`logeb` link, σ = exp τ ≥ b), skewness ε(x), and
  log-kurtosis φ(x) — as smooths, **jointly**, to the shash likelihood. Unlike
  `gaulss`, shash's Fisher information is *not* block-diagonal, so it cannot
  alternate single-predictor fits: β for all four predictors is solved together
  by a **dense penalised block-Newton** inner solve (Levenberg-perturbed for
  ascent + step-halving), under **outer REML/LAML** smoothing-parameter
  selection driven by an **analytic gradient** (third derivatives `l3` →
  `d log|Hp|/dρ` via the implicit `dβ̂/dρ`). One fit yields every quantile via
  `ShashGamFit.predict_quantile` (the R `.shashQf` inverse-CDF); also
  `predict_eta` and `predict_params` → (μ, σ, ε, δ). Native Rust driver
  (`src/fit/shash.rs`, exported as `gamrs::fit_shash`); engine in
  `src/gamlss/{shash,shash_init,shash_inner,shash_reml}.rs`.

  Built component-by-component, each confronted with mgcv (1.9.4) **and** finite
  differences: density/grad/Hessian + the `logeb` link chain (vs mgcv `l0` and
  FD, ~1e-8); initialisation (bit-exact vs `pen.reg`); the joint inner Newton
  (recovers mgcv's intercept-only shash MLE to <1e-5, cross-checked against an
  independent BFGS optimum); `l3` and the analytic REML gradient (vs FD, ~3e-8);
  and the **outer REML fed mgcv's own designs recovers its smoothing parameters
  to ~1e-5 and EDF exactly**. End-to-end (gamrs building its OWN CR designs vs a
  2-smooth mgcv `shash` fit with `bs="cr"`): fitted η, smoothing parameters,
  total EDF and quantiles all match to **~1e-6**. (NB the reference smooths MUST
  request `bs="cr"`: mgcv's default `s(x, k)` is a *thin-plate* spline — a
  different basis — and comparing gamrs's `Cr` to it is apples-to-oranges; that
  mismatch, not any deficiency, accounted for an early ~1e-2 discrepancy seen
  during development.) Distinct from the two-stage
  `fit_quantile_lss(shape="shash")` (a per-residual MLE with a single global
  shape) — `fit_shash` is the genuine joint GAMLSS.
  Tests: `src/fit/shash.rs::fit_shash_matches_mgcv_two_smooth`,
  `tests/python/test_shash_gam.py`, `src/gamlss/*` unit suites (FD + mgcv).

### Known limitations
- `fit_shash` v1 supports at most one smooth term per predictor (one penalty
  per block); multi-smooth-per-predictor is a follow-up.
- shash, like mgcv's, needs an identifiable scale/shape — near-deterministic
  data can leave the penalised Hessian non-SPD, surfaced as a clear
  `SingularSystem` error rather than a silently bad fit.

## [0.11.9] — 2026-06-10

### Added
- **GAMLSS: Gaussian location-scale (`gaulss`) — the first multi-linear-
  predictor family.** `gamrs.fit_gaulss(X, y, mu_terms=…, sigma_terms=…)` fits
  `y ~ N(μ(x), σ(x)²)` with smooth μ(x) AND σ(x), jointly. Because the Gaussian
  location-scale Fisher information is block-diagonal (μ ⟂ log σ), the joint
  MLE is computed by **orthogonal alternating Fisher scoring** — an alternation
  of two single-predictor penalised weighted-Gaussian REML fits (μ reweighted
  by 1/σ²(x); log σ via the scale IRLS) — reusing the existing single-predictor
  fit stack rather than a dense block-Newton. One fit yields every quantile
  (`GaulssFit.predict_quantile`), monotone in τ so bands never cross. Native
  Rust driver (`src/fit/gaulss.rs`, exported as `gamrs::fit_gaulss`). Confronted
  with mgcv `gaulss`: recovers the same μ̂/σ̂ (RMSE ~3e-4 / ~1e-3) and matches
  OOS pinball to ~0.05%, ~70× faster than R `gaulss` at n=800
  (`tests/python/test_parity_multismooth.py::test_gaulss_joint_parity`,
  `src/fit/gaulss.rs` unit test). This is the seam for the broader GAMLSS class
  (`shash`/`gevlss`); non-orthogonal families will extend the alternation.
- **Distributional location-scale quantiles — `fit_quantile_lss`.** A new
  quantile path that models the whole conditional distribution (location μ(x)
  + scale σ(x), two Gaussian GAMs) and derives every quantile as
  `q_τ(x) = μ(x) + σ(x)·z_τ` from a single fit — the mgcv `gaulss`/`shash`
  view. Quantiles never cross (z_τ ↑ in τ, σ > 0) and τ is a predict-time
  argument (`QuantileLSSFit.predict_quantile(X, tau)`), so one fit serves all
  τ. `shape="gaussian"` (default, `z_τ = Φ⁻¹(τ)`, no scipy needed) or
  `shape="shash"` (fits skew/kurtosis on the standardised residuals via the
  existing SHASH helper; needed for skewed data). Pure Python over existing
  Gaussian fits — no Rust change. Confronted with mgcv `gaulss`: 2-D
  heteroskedastic OOS pinball within ~1% at τ ∈ {0.1, 0.5, 0.9}, zero
  crossings (`scripts/r/gen_quantile_lss_fixture.R`,
  `tests/python/test_parity_multismooth.py::test_additive_quantile_lss_parity`);
  the SHASH shape corrects the Gaussian shape's tail mis-coverage on skewed
  data (`test_quantile_shash.py::test_lss_shash_fixes_skewed_tails`).

## [0.11.8] — 2026-06-10

### Changed
- **Wheels now build with `panic = "unwind"`** (was `abort`). PyO3 wraps every
  binding in `catch_unwind`, so a Rust panic on a degenerate input now
  surfaces as a catchable Python `PanicException` instead of `SIGABRT`-ing the
  host interpreter. Correct failure mode for a library; negligible cost for a
  numerical crate.

### Fixed
- Penalty pseudo-determinant eigendecomposition now returns a typed
  `GamrsError::Linalg` on failure instead of `expect()`-panicking
  (`src/design/mod.rs::rank_and_log_pseudo_det`). Degenerate / rank-deficient
  designs surface as a catchable error rather than a host-interpreter abort.
- **Wheel portability: AVX-512 leak in the Linux build.** The first 0.11.8
  build tripped the SDE Haswell portability guard on an `vbroadcastsd zmm0`
  (AVX-512) instruction — the guard correctly blocked the PyPI publish (no
  broken wheel shipped). Root cause: the manylinux Rust toolchain was not
  emitting baseline x86-64 codegen. Pinned `RUSTFLAGS=-C target-cpu=x86-64`
  in the Linux release job so our Rust is deterministically baseline (and the
  sccache key can't reuse a native-arch object); the rebuilt wheel disassembles
  to zero `zmm` instructions and passes the guard. Also gated `publish-pypi` to
  release events so a candidate can be `workflow_dispatch`-tested through
  build + guard without publishing.

### Added
- **Multi-smooth (additive) Quantile/ELF.** `fit_quantile` gained a `terms=`
  argument (`CrTerm` / `TeTerm` / …) so quantile fits run on additive designs
  (`y ~ s(x0) + s(x1) + …`), not just a single smooth. The SHASH σ pilot, the
  K-fold CV σ search, and the final fit all use the additive design; σ stays a
  single family-level scale. First multi-smooth quantile parity test against
  qgam (the mgcv-family ground truth): 2-D additive OOS pinball within ±0.6%
  of qgam at τ ∈ {0.1, 0.5, 0.9}
  (`scripts/r/gen_quantile_multismooth_fixture.R`,
  `tests/python/test_parity_multismooth.py::test_additive_quantile_oos_parity`,
  `tests/quantile_smoke.rs::quantile_multismooth_additive_monotone_and_converged`).
- **Multi-smooth `scat` (scaled-t) mgcv reference parity.** 2-D and 3-D
  additive fixtures (`tests/parity_additive_scat.rs`,
  `tests/python/test_parity_multismooth.py::test_additive_scat_parity`,
  `scripts/r/gen_scat_multismooth_fixtures.R`): µ rel-err ~9e-3 (2-D) /
  ~1.7e-2 (3-D), σ̂² matching mgcv to ~0.1 %. Closes the README's
  "multi-smooth scat reference parity pending" gap.
- **First mgcv `ocat` multi-smooth parity** (`parity_ocat.rs` was smoke-only):
  `test_additive_ocat_parity` against `ocat(R=4)` on a well-posed noisy-latent
  DGP where both gamrs and mgcv converge cleanly — `predict_proba` agrees to
  ~1.8e-3 mean abs / ~98 % class agreement
  (`scripts/r/gen_ocat_multismooth_fixtures.R`).
- Synthetic, committable regression test for the v0.11.2 `scat`
  robustness-direction fix
  (`tests/parity_scat.rs::scat_downweights_high_outliers_synthetic`) — locks
  the directional contract (scat pulls *below* Gaussian under positive
  outliers) without depending on the proprietary housing fixture.
- Degenerate-input smoke test
  (`test_degenerate_input_never_aborts_the_interpreter`): NaN / inf /
  zero-variance fits raise catchable Python exceptions, never `SIGABRT`.
- `profile`-feature timers on the NegBin/Ocat profile-θ path
  (`rho_only_total`, `fit_inner_pirls`, `frozen_beta_probe`,
  `no_refresh_probe`, `hess_ift_rho`, `fit_inner_build`), matching the
  joint-Newton path's instrumentation. `cargo bench --bench bench_nb
  --features profile` now emits a per-phase breakdown; `bench_nb` gained
  realistic-size synthetic 2-D NegBin cases (n=2K, n=5K).

### Docs
- `docs/scat_parity_bug.md` rewritten as a self-contained **RESOLVED** note
  (was a stale "open" handoff referencing gitignored proprietary data).
- README: multi-smooth families line now lists `scat`; ocat paragraph documents
  the near-separable regime where mgcv itself diverges (θ≈181) or aborts while
  gamrs's θ∈(−3,3) bound stays stable.
- This `CHANGELOG.md` added.

### Internal
- `data/` (real housing sales) and `uv.lock` added to `.gitignore`.

## [0.11.7] — release the GIL during Python fits
- Fits release the GIL (`py.detach`) for the entire solve, so independent
  `Gam.fit` / `fit_quantile` calls run truly concurrently on a
  `ThreadPoolExecutor`. Set `OPENBLAS_NUM_THREADS=1` when fanning fits across a
  thread pool to avoid BLAS oversubscription.

## [0.11.6] — scat/link robustness + coverage
- scat: start `µ` at the response (mgcv `mustart <- y`); standardize the
  response in the fit core for raw-scale robustness (Rust API too).
- Links: floor `Log`/`Inverse` `d2`/`d3` denominators (no ±inf at µ≈0).
- Added additive + tensor multi-smooth extrapolation behaviour tests and
  non-identity-link extrapolation parity vs mgcv.

## [0.11.5] — wheel portability fix
- Pin `OPENBLAS_TARGET` + add an SDE AVX2 guard to fix the 0.11.4 `SIGILL` on
  AVX2-only hosts.

## [0.11.4] — scat raw-scale Rust API
- scat raw-scale standardization relocated into the fit core (Rust API now
  fits large-`y` scat correctly, not just the Python wrapper).
- CI: Node-24 / portability guard; wheel version derived from `Cargo.toml`
  (`pyproject` `dynamic`).

## [0.11.2] — scat mgcv parity (robustness-direction fix)
- **Fixed the `scat` wrong-direction robustness bug**: the IRLS outlier
  fallback paired the expected weight with the Fisher response, pulling
  outliers *toward* `y` (Gaussian-like) instead of down-weighting them. Now
  matches mgcv R to ~0.05 % on the fitted level. `min.df` 2 → 3 to match
  mgcv `scat(min.df = 3)`. See `docs/scat_parity_bug.md`.

## [0.11.1] — scat perf
- scat `0.52× → 0.77×` (vs mgcv_rust) via broadcast-expression conversions and
  batched `h_diag` matmul.

## [0.11.0] — analytic Hessian for scat + warm-start PIRLS
- Analytic Level-2 Hessian + observed-W PIRLS + warm-start for scat
  (`0.07× → ~0.52×`).

## [0.10.0] — full mgcv R outer-Newton stabilisation stack
- Ported smart θ-init from category frequencies, diagonal Hessian
  preconditioning, Gill-Murray-Wright eigen-fix, subset Newton, and the
  rank-deficient KKT convergence check. Single-smooth ocat now converges
  cleanly on every tested seed.

## [0.9.0] — predict_proba + parametric terms
- `predict_proba` for ocat; parametric (unpenalised, linear) terms baseline.

## [0.6.0] — fREML
- Single-step IRLS `fREML` (`bam()`-equivalent) — beats mgcv_rust at every
  tested scale for GLM families at large `n`.

## [0.4.0] — beta
- First beta. Multi-smooth additive, tensor products, and the ten-family
  parity battery.

[Unreleased]: https://github.com/AlekJaworski/gamrs/compare/v0.14.2...HEAD
[0.14.2]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.14.2
[0.14.1]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.14.1
[0.14.0]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.14.0
[0.13.2]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.13.2
[0.13.1]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.13.1
[0.13.0]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.13.0
[0.12.3]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.12.3
[0.12.2]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.12.2
[0.12.1]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.12.1
[0.12.0]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.12.0
[0.11.9]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.9
[0.11.8]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.8
[0.11.7]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.7
[0.11.6]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.6
[0.11.5]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.5
[0.11.4]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.4
[0.11.2]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.2
[0.11.1]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.1
[0.11.0]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.11.0
[0.10.0]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.10.0
[0.9.0]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.9.0
[0.6.0]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.6.0
[0.4.0]: https://github.com/AlekJaworski/gamrs/releases/tag/v0.4.0
