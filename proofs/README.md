# Lean proofs

Machine-checked proofs (Lean 4, Mathlib) of the formulas behind the outer
Hessian of `log|X'WX + Σλ_jS_j|`:

- `Gamrs/Weights.lean`: `a1` and `a2` in `tk_kkt_inputs_from` are the first and
  second derivatives of the row weight in `η`, for any variance function and
  link; with a canonical link the Newton weight is the Fisher weight; the four
  coded derivatives of the logit link.
- `Gamrs/Jacobi.lean`: the derivative of `log|A|` is `tr(A⁻¹A')`, and the second
  derivative is `tr(A⁻¹A_jk) − tr(A⁻¹A_j·A⁻¹A_k)`.
- `Gamrs/LogDet.lean`: the entry `newton_log_det_rho_hessian` computes equals
  that second derivative, and a bound on what leaving out a negligible
  cross-product changes.

They cover the formulas over the real numbers, copied by hand from the Rust. They
do not cover rounding, the floors and clamps near the edge of a link's range, or
the Rust itself: `tests/exact_hessian_fd.rs` compares that with finite
differences. If a formula changes in the Rust, change it here too.

    lake exe cache get && lake build
