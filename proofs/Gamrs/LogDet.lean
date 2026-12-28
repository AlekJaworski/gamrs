import Mathlib

/-!
`newton_log_det_rho_hessian` (`src/inner/pirls/log_det.rs`).

`A = XᵀWX + Σ λ_j S_j`, `Ai` its inverse, `lev_i = (X·Ai·Xᵀ)_ii`, `d1` and `d2` the
first and second derivatives of the weights in `η` (`a1`, `a2` there), `bj` and `bk`
the derivatives of `β̂` in `ρ_j` and `ρ_k`, `Sj` and `Sk` already multiplied by λ.
-/

set_option linter.unusedSectionVars false

open Matrix

namespace Gamrs.LogDet

variable {n p : Type*} [Fintype n] [Fintype p] [DecidableEq n] [DecidableEq p]
variable (X : Matrix n p ℝ) (A Ai Sj Sk : Matrix p p ℝ)

/-- `diag(X·Ai·Xᵀ)`. -/
def lev (i : n) : ℝ := (X * Ai * Xᵀ) i i

/-- `tr(Ai·Xᵀdiag(v)X) = Σ lev·v`. -/
theorem trace_gram (v : n → ℝ) :
    trace (Ai * (Xᵀ * diagonal v * X)) = ∑ i, lev X Ai i * v i := by
  have : trace (Ai * (Xᵀ * diagonal v * X)) = trace (X * Ai * Xᵀ * diagonal v) := by
    rw [← Matrix.mul_assoc, trace_mul_comm, ← Matrix.mul_assoc, ← Matrix.mul_assoc]
  rw [this]
  simp [trace, lev, mul_diagonal]

/-- `z = Ai·Xᵀ(d1·lev)`. -/
def z (d1 : n → ℝ) : p → ℝ := Ai *ᵥ (Xᵀ *ᵥ (fun i => d1 i * lev X Ai i))

theorem sum_lev_eq_z (hA : Aᵀ = A) (hl : A * Ai = 1) (d1 : n → ℝ) (u : p → ℝ) :
    ∑ i, lev X Ai i * (d1 i * (X *ᵥ u) i) = z X Ai d1 ⬝ᵥ (A *ᵥ u) := by
  have h1 : A *ᵥ z X Ai d1 = Xᵀ *ᵥ (fun i => d1 i * lev X Ai i) := by
    simp [z, mulVec_mulVec, ← Matrix.mul_assoc, hl]
  rw [dotProduct_mulVec, ← mulVec_transpose, hA, h1, mulVec_transpose, ← dotProduct_mulVec]
  simp only [dotProduct]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The entry the Rust computes for `j ≠ k` (`diag = 0`) or `j = k` (`diag = 1`):
`rows − tr_jk − z·(S_k b_j + S_j b_k)`, plus `tr(A⁻¹S_j) + Σ d1·lev·η_j` on the
diagonal. -/
noncomputable def code (d1 d2 : n → ℝ) (bj bk : p → ℝ) (diag : ℝ) : ℝ :=
  let ej := X *ᵥ bj
  let ek := X *ᵥ bk
  let zz := z X Ai d1
  let rowW := fun i => lev X Ai i * d2 i - (X *ᵥ zz) i * d1 i
  let Aj := Xᵀ * diagonal (fun i => d1 i * ej i) * X + Sj
  let Ak := Xᵀ * diagonal (fun i => d1 i * ek i) * X + Sk
  ∑ i, rowW i * ej i * ek i - trace (Ai * Aj * (Ai * Ak))
    - zz ⬝ᵥ (Sk *ᵥ bj + Sj *ᵥ bk)
    + diag * (trace (Ai * Sj) + ∑ i, d1 i * lev X Ai i * ej i)

/-- That entry is `tr(A⁻¹·∂²A/∂ρ_j∂ρ_k) − tr(A⁻¹A_j·A⁻¹A_k)`, the second derivative
of `log|A|`, where `∂²A = Xᵀdiag(d2·η_j·η_k + d1·η_jk)X + δ_jk·S_j`.

`hj` is `A·b_j = −S_jβ`; `hjk` is the same equation differentiated in `ρ_k`. -/
theorem code_eq (hA : Aᵀ = A) (hl : A * Ai = 1) (d1 d2 : n → ℝ) (β bj bk bjk : p → ℝ)
    (diag : ℝ) (hj : A *ᵥ bj = -(Sj *ᵥ β))
    (hjk : A *ᵥ bjk = -((Xᵀ * diagonal (fun i => d1 i * (X *ᵥ bk) i) * X + Sk) *ᵥ bj)
      - diag • (Sj *ᵥ β) - Sj *ᵥ bk) :
    code X Ai Sj Sk d1 d2 bj bk diag =
      trace (Ai * (Xᵀ * diagonal (fun i => d2 i * (X *ᵥ bj) i * (X *ᵥ bk) i
          + d1 i * (X *ᵥ bjk) i) * X + diag • Sj))
      - trace (Ai * (Xᵀ * diagonal (fun i => d1 i * (X *ᵥ bj) i) * X + Sj)
          * (Ai * (Xᵀ * diagonal (fun i => d1 i * (X *ᵥ bk) i) * X + Sk))) := by
  have hz := sum_lev_eq_z X A Ai hA hl d1
  have hdiag : ∑ i, d1 i * lev X Ai i * (X *ᵥ bj) i = -(z X Ai d1 ⬝ᵥ (Sj *ᵥ β)) := by
    have := hz bj
    rw [hj, dotProduct_neg] at this
    rw [← this]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hrow : z X Ai d1 ⬝ᵥ ((Xᵀ * diagonal (fun i => d1 i * (X *ᵥ bk) i) * X) *ᵥ bj)
      = ∑ i, (X *ᵥ z X Ai d1) i * d1 i * (X *ᵥ bj) i * (X *ᵥ bk) i := by
    rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
    simp only [dotProduct, mulVec_diagonal]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hjk' : ∑ i, lev X Ai i * (d1 i * (X *ᵥ bjk) i)
      = -(∑ i, (X *ᵥ z X Ai d1) i * d1 i * (X *ᵥ bj) i * (X *ᵥ bk) i)
        - z X Ai d1 ⬝ᵥ (Sk *ᵥ bj) - diag * (z X Ai d1 ⬝ᵥ (Sj *ᵥ β))
        - z X Ai d1 ⬝ᵥ (Sj *ᵥ bk) := by
    rw [hz bjk, hjk, add_mulVec, dotProduct_sub, dotProduct_sub, dotProduct_neg,
      dotProduct_add, hrow, dotProduct_smul, smul_eq_mul]
    ring
  rw [Matrix.mul_add Ai _ (diag • Sj), trace_add, trace_gram, Matrix.mul_smul, trace_smul,
    smul_eq_mul]
  have split : ∑ i, lev X Ai i * (d2 i * (X *ᵥ bj) i * (X *ᵥ bk) i + d1 i * (X *ᵥ bjk) i)
      = ∑ i, lev X Ai i * d2 i * (X *ᵥ bj) i * (X *ᵥ bk) i
        + ∑ i, lev X Ai i * (d1 i * (X *ᵥ bjk) i) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have rows : ∑ i, (lev X Ai i * d2 i - (X *ᵥ z X Ai d1) i * d1 i) * (X *ᵥ bj) i * (X *ᵥ bk) i
      = ∑ i, lev X Ai i * d2 i * (X *ᵥ bj) i * (X *ᵥ bk) i
        - ∑ i, (X *ᵥ z X Ai d1) i * d1 i * (X *ᵥ bj) i * (X *ᵥ bk) i := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [code]
  rw [split, hjk', rows, hdiag, dotProduct_add]
  ring

/-- What leaving `Xᵀdiag(dw)X` out of `A_j` changes: at most `c·Σ|dw|·lev`, when
`A_k` lies between `−c·A` and `c·A`. The Rust leaves it out when that sum (`reach`)
is below 1e-10. -/
theorem skip_bound (Ak : Matrix p p ℝ) (hAi : Aiᵀ = Ai) (hl : A * Ai = 1) (c : ℝ)
    (hc : ∀ v : p → ℝ, |v ⬝ᵥ (Ak *ᵥ v)| ≤ c * (v ⬝ᵥ (A *ᵥ v))) (dw : n → ℝ) :
    |trace (Ai * (Xᵀ * diagonal dw * X) * (Ai * Ak))| ≤ c * ∑ i, |dw i| * lev X Ai i := by
  have e : trace (Ai * (Xᵀ * diagonal dw * X) * (Ai * Ak))
      = ∑ i, lev X (Ai * Ak * Ai) i * dw i := by
    rw [← trace_gram, trace_mul_comm, Matrix.mul_assoc (Ai * Ak) Ai, ]
  have q : ∀ (M : Matrix p p ℝ) (i : n), lev X (Ai * M * Ai) i
      = (Ai *ᵥ X i) ⬝ᵥ (M *ᵥ (Ai *ᵥ X i)) := by
    intro M i
    have h1 : lev X (Ai * M * Ai) i = X i ⬝ᵥ ((Ai * M * Ai) *ᵥ X i) := by
      simp only [lev, Matrix.mul_apply', dotProduct_mulVec]
      rfl
    rw [h1, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, hAi]
  have qa : ∀ i, lev X Ai i = (Ai *ᵥ X i) ⬝ᵥ (A *ᵥ (Ai *ᵥ X i)) := by
    intro i
    rw [← q A i, Matrix.mul_assoc, hl, Matrix.mul_one]
  rw [e, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [abs_mul, q, qa]
  nlinarith [hc (Ai *ᵥ X i), abs_nonneg (dw i),
    mul_le_mul_of_nonneg_right (hc (Ai *ᵥ X i)) (abs_nonneg (dw i))]

end Gamrs.LogDet
