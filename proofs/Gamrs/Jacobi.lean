import Mathlib

/-!
The first and second derivatives of `log|A(t)|` along a curve of matrices:
`tr(A⁻¹A')`, and `tr(A⁻¹A'') − tr(A⁻¹A_k·A⁻¹A_j)`, which `LogDet.lean` starts from.
-/

open Matrix

namespace Gamrs.Jacobi

variable {p : Type*} [Fintype p] [DecidableEq p]

/-- Jacobi's formula. -/
theorem hasDerivAt_det {A : ℝ → Matrix p p ℝ} {A' : Matrix p p ℝ} {t : ℝ}
    (h : ∀ i j, HasDerivAt (fun s => A s i j) (A' i j) t) :
    HasDerivAt (fun s => (A s).det) (trace ((A t).adjugate * A')) t := by
  have e : trace ((A t).adjugate * A') = ∑ i, ((A t).updateCol i (fun r => A' r i)).det := by
    simp only [trace, diag_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← cramer_apply, cramer_eq_adjugate_mulVec]
    rfl
  have d : HasDerivAt (fun s => ∑ σ : Equiv.Perm p, ((Equiv.Perm.sign σ : ℤ) : ℝ)
      * ∏ i, A s (σ i) i) (∑ σ : Equiv.Perm p, ((Equiv.Perm.sign σ : ℤ) : ℝ)
      * ∑ i, (∏ j ∈ Finset.univ.erase i, A t (σ j) j) * A' (σ i) i) t := by
    refine HasDerivAt.fun_sum fun σ _ => HasDerivAt.const_mul _ ?_
    simpa [smul_eq_mul] using
      HasDerivAt.fun_finsetProd (u := Finset.univ) (fun i _ => h (σ i) i)
  have f : (fun s => (A s).det) = fun s => ∑ σ : Equiv.Perm p, ((Equiv.Perm.sign σ : ℤ) : ℝ)
      * ∏ i, A s (σ i) i := by
    funext s
    rw [det_apply']
  rw [f, e]
  refine d.congr_deriv ?_
  simp only [det_apply', Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun σ _ => ?_
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
  have : ∏ j ∈ Finset.univ.erase i, (A t).updateCol i (fun r => A' r i) (σ j) j
      = ∏ j ∈ Finset.univ.erase i, A t (σ j) j :=
    Finset.prod_congr rfl fun j hj => by rw [updateCol_ne (Finset.ne_of_mem_erase hj)]
  rw [this, updateCol_self]
  ring

/-- `d log|A| / dt = tr(A⁻¹A')`. -/
theorem hasDerivAt_log_det {A : ℝ → Matrix p p ℝ} {A' : Matrix p p ℝ} {t : ℝ}
    (h : ∀ i j, HasDerivAt (fun s => A s i j) (A' i j) t) (h0 : (A t).det ≠ 0) :
    HasDerivAt (fun s => Real.log (A s).det) (trace ((A t)⁻¹ * A')) t := by
  refine ((hasDerivAt_det h).log h0).congr_deriv ?_
  rw [Matrix.inv_def, Matrix.smul_mul, trace_smul, Ring.inverse_eq_inv', smul_eq_mul]
  field_simp

/-- `(A⁻¹)' = −A⁻¹A'A⁻¹`, entry by entry. -/
theorem hasDerivAt_inv {A : ℝ → Matrix p p ℝ} {A' : Matrix p p ℝ} {t : ℝ}
    (h : ∀ i j, HasDerivAt (fun s => A s i j) (A' i j) t) (h0 : (A t).det ≠ 0) (i j : p) :
    HasDerivAt (fun s => (A s)⁻¹ i j) ((-((A t)⁻¹ * A' * (A t)⁻¹)) i j) t := by
  let _ : NormedRing (Matrix p p ℝ) := Matrix.linftyOpNormedRing
  let _ : NormedAlgebra ℝ (Matrix p p ℝ) := Matrix.linftyOpNormedAlgebra
  have hA : HasDerivAt A A' t := hasDerivAt_pi.2 fun a => hasDerivAt_pi.2 fun b => h a b
  have hu : IsUnit (A t) := (Matrix.isUnit_iff_isUnit_det _).2 (isUnit_iff_ne_zero.2 h0)
  obtain ⟨u, hu⟩ := hu
  have hi := hasFDerivAt_ringInverse (𝕜 := ℝ) u
  rw [hu] at hi
  have hc := hi.comp_hasDerivAt t hA
  have := hasDerivAt_pi.1 (hasDerivAt_pi.1 hc i) j
  have hinv : (↑u⁻¹ : Matrix p p ℝ) = (A t)⁻¹ := by rw [← hu, Matrix.coe_units_inv]
  simpa [Function.comp_def, ← Matrix.nonsing_inv_eq_ringInverse, hinv] using this

/-- The second derivative: `tr(A⁻¹B)` with `B' = B₁` moves by
`tr(A⁻¹B₁) − tr(A⁻¹A'·A⁻¹B)`. With `B = ∂A/∂ρ_j` and `t = ρ_k` this is the right-hand
side of `LogDet.code_eq`. -/
theorem hasDerivAt_trace_inv_mul {A B : ℝ → Matrix p p ℝ} {A' B₁ : Matrix p p ℝ} {t : ℝ}
    (h : ∀ i j, HasDerivAt (fun s => A s i j) (A' i j) t)
    (hB : ∀ i j, HasDerivAt (fun s => B s i j) (B₁ i j) t) (h0 : (A t).det ≠ 0) :
    HasDerivAt (fun s => trace ((A s)⁻¹ * B s))
      (trace ((A t)⁻¹ * B₁) - trace ((A t)⁻¹ * B t * ((A t)⁻¹ * A'))) t := by
  have d : HasDerivAt (fun s => ∑ i, ∑ j, (A s)⁻¹ i j * B s j i)
      (∑ i, ∑ j, ((-((A t)⁻¹ * A' * (A t)⁻¹)) i j * B t j i + (A t)⁻¹ i j * B₁ j i)) t :=
    HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ =>
      (hasDerivAt_inv h h0 i j).mul (hB j i)
  have e : trace ((A t)⁻¹ * B₁) - trace ((A t)⁻¹ * B t * ((A t)⁻¹ * A'))
      = trace (-((A t)⁻¹ * A' * (A t)⁻¹) * B t) + trace ((A t)⁻¹ * B₁) := by
    rw [trace_mul_comm ((A t)⁻¹ * B t), Matrix.neg_mul, trace_neg]
    simp only [Matrix.mul_assoc]
    ring
  rw [e]
  simpa [trace, Matrix.mul_apply, Finset.sum_add_distrib] using d

end Gamrs.Jacobi
