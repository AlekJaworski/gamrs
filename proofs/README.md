# Lean proofs

Machine-checked proofs (Lean 4, Mathlib) of the formulas behind the outer
Hessian of `log|X'WX + Σλ_jS_j|`, and of the scaled t's derivatives:

- `Gamrs/Weights.lean`: `a1` and `a2` in `tk_kkt_inputs_from` are the first and
  second derivatives of the row weight in `η`, for any variance function and
  link; with a canonical link the Newton weight is the Fisher weight; the four
  coded derivatives of the logit link.
- `Gamrs/Jacobi.lean`: the derivative of `log|A|` is `tr(A⁻¹A')`, and the second
  derivative is `tr(A⁻¹A_jk) − tr(A⁻¹A_j·A⁻¹A_k)`.
- `Gamrs/LogDet.lean`: the entry `newton_log_det_rho_hessian` computes equals
  that second derivative, and a bound on what leaving out a negligible
  cross-product changes.
- `Gamrs/Scat.lean`: every per-row derivative of the `scat` deviance in `μ`,
  `log σ²` and `log(ν − 3)` that `src/family/tdist.rs` and `tdist/level2.rs`
  return, for all `σ² > 0`, `ν > 3`. The saturated log-likelihood's
  derivatives (digamma, trigamma) are not covered.

They cover the formulas over the real numbers, copied by hand from the Rust. They
do not cover rounding, the floors and clamps near the edge of a link's range, or
the Rust itself. `tests/exact_hessian_fd.rs` compares the Hessian with finite
differences, and `tests/scat_lean.rs` compares the `scat` code with the proved
definitions evaluated in exact arithmetic. If a formula changes in the Rust,
change it here too.

    lake exe cache get && lake build

To rebuild that test's reference values:

    lake env lean --run ScatFixture.lean > ../tests/fixtures/scat_lean.csv
