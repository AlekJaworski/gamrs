# Architecture assumptions — gamrs

What the code must keep true. When code and this file disagree, fix one of them on
purpose, in the same commit. `/architecture-audit` checks the code against it.

Status: proposed, for review. It replaces the notes written for the earlier
experimental crate, which no longer describe this code.

## A. What "correct" means

**A1. mgcv's R source is the reference.** Behaviour is ported from mgcv's R
(`gam.fit3.r`, `efam.r`, `smooth.r`, `fast-REML.r`) and checked against fixtures
it produced. The earlier Rust ports are not a reference.

**A2. Compare like with like.** `method="REML"` is mgcv's `gam(method="REML")`;
`method="fREML"` is `bam(method="fREML")`; `method="efs"` is
`gam(optimizer="efs")`. They are different fits. See `docs/comparing-with-mgcv.md`.

**A3. Fixtures come from scripts.** A new mgcv fixture in `tests/fixtures/`
comes with its generator in `scripts/r/`, so it can be rebuilt and its R
version read. About twenty early fixtures (the 1-D `*_cr` sets, `2d_gaussian_te`,
the `*_mixed` sets, the two `neighbourhoods` sets) came from the earlier port's
generator and have none here.

**A4. Correctness, then speed, then convenience.** No change trades a fit's
accuracy for speed. A change that should not move results does not move them.

## B. How a change is checked

**B1. Old against new.** `scripts/compare_builds.py OLD NEW` fits about 350
models with both builds. Every number must be bit-identical except the outputs
named with `--may-change`; solver step counts must be equal; CPU instructions
may rise at most 0.5% per fit (re-measure a single flag with repeats: small fits
show ±0.5% noise); models saved by the old build must load and predict the same.

**B2. Both suites.** `cargo test --release` and `pytest tests/python` after any
change to the inner fit, the score or the outer search. The pre-push hook runs
only the library tests.

**B3. Every derivative is tested.** A family supplies every derivative the
solvers use (no default of zero) and each is checked against finite differences
(`tests/family_derivatives.rs`). Scores are checked the same way, gradient
against value and Hessian against gradient (`tests/exact_hessian_fd.rs`),
on additive and tensor designs.

## C. Layers

```
DesignStrategy::prepare → PreparedDesign (design, penalties, Predictor)
Family<Loss, Link, VarianceFn>
InnerSolver        β̂ at fixed λ: PirlsInner, GaussianClosedFormInner, ArmijoElfInner, ConstrainedInner
ScoreDerivatives   REML value, gradient, Hessian from one inner fit
OuterSolver        λ (and shape parameters) from the score alone
FittedGam + Predictor
```

**C1. One state, three answers.** A score's value, gradient and Hessian come from
the same inner fit and the same quantities. A gradient computed in different
coordinates or with a different σ² than its value is the bug this layer exists
to prevent.

**C2. Families are traits, not a `match`.** Family behaviour lives on `Loss`,
`Link` and `VarianceFn`. The inner, score and outer layers do not branch on
which family they hold.

**C3. Conventions are types.** How φ is profiled is the `Profile` type parameter
(`MgcvTwoSigmaProfile`, `FixedAtOneProfile`, `OwnedByLossProfile`); which inner
solver a shape family uses is `ShapeInnerBuilder`; the linear algebra is
`LinearSolver`. Not runtime flags.

**C4. The outer search knows only the score.** An `OuterSolver` sees
`ScoreDerivatives` and nothing about families or bases. Searches that are not
`OuterSolver`s today: `fellner_schall_minimize` (needs the inner fit),
`FastRemlNewton` (its own `FastRemlScore` trait), `ProfileShapeNewton` (takes
the shape-aware score itself and profiles each shape axis) and shash's outer
Newton.

**C5. One input check.** Every native entry point checks shapes, finite values,
weights and size in `src/input.rs`. Python adds only what needs column names.

## D. Rules learned the hard way

**D1. The penalty determinant is of the sum.** `log|Σ λⱼSⱼ|₊` comes from
`PenaltyLogDet` in every score. Penalties that share coefficients (a tensor's
margins) are decomposed together; their rank is that of the sum. Penalties on
disjoint or orthogonal ranges keep the linear `rankⱼ·ρⱼ` form.

**D2. Weighted rows are rows at scale φ/w.** A family whose saturated
log-likelihood depends on φ counts row `i` at `φ/wᵢ` (Gaussian, Gamma, inverse
Gaussian, quasi). Multiplying the per-row term by `wᵢ` is wrong unless the
weights are frequency weights.

**D3. Penalty scaling before centring.** Penalties are normalised on the raw
basis, then the sum-to-zero constraint is applied. The other order changes the
scale factor and moves fits by about 1e-6.

**D4. Knots as mgcv places them.** Quantiles of the unique values, R's type 7.

**D5. An unconverged inner fit is reported, not hidden.** Its η may warm-start
the next fit, but a fit that ends unconverged falls back to the last accepted
point's fit before it is returned.

**D6. Say why the search stopped.** `stop_reason_` is mgcv's outcome.
`converged_` is true when the search met its tolerances, or when the step it
would take next lowers the REML by no more than the score-change tolerance.

## E. Saved models

**E1. The binary format is bincode, version 2.** It cannot skip unknown fields.
New `Predictor` variants go at the end of the enum; new `FittedGam` fields are
either not saved (`serde(skip)`, as `stop`) or need a format version bump with
a migration. `compare_builds.py` reloads models saved by the old build.

## F. Code organisation

- A production function over 200 lines is a split target; split by moving code,
  one function per commit, bit-identical, with the instruction count checked.
  A split that costs speed is reverted.
- A file over 700 lines is a split target.
- Tests live in `tests/` unless they need private items.
- Comments say why, briefly; no ticket numbers, no local paths.
