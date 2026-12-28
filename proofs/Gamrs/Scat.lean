import Mathlib

/-!
The scaled-t family's derivatives: `src/family/tdist.rs` (level 1) and
`src/family/tdist/level2.rs` (level 2).

`D(y, μ) = (ν+1)·log(1 + (y−μ)²/(νσ²))` is the deviance, and the shape
parameters are `θ₀ = log σ²` and `θ₁ = log(ν − 3)`. The definitions keep the
Rust names, and take any field: the theorems below are about them over `ℝ`, and
`ScatFixture.lean` evaluates the same definitions over `ℚ` for the Rust test.
`r = y − μ`, the prior weight is 1, and `L` stands for `log(1 + r²/(νσ²))`.
-/

namespace Gamrs.Scat

section formulas
variable {K : Type*} [Field K]

/-! ### Level 1 -/

def dmu (r nu sigma2 : K) : K := -2 * (nu + 1) * r / (nu * sigma2 + r * r)

def dmu2 (r nu sigma2 : K) : K :=
  let denom := nu * sigma2 + r * r
  2 * (nu + 1) * (nu * sigma2 - r * r) / (denom * denom)

def dmu3 (r nu sigma2 : K) : K :=
  let q := nu * sigma2
  let s := q + r * r
  4 * r * (nu + 1) * (3 * q - r * r) / (s * s * s)

def dth_0 (r nu sigma2 : K) : K := -(nu + 1) * (r * r) / (nu * sigma2 + r * r)

def dmuth_0 (r nu sigma2 : K) : K :=
  let q := nu * sigma2
  let s := q + r * r
  2 * (nu + 1) * r * q / (s * s)

def dmu2th_0 (r nu sigma2 : K) : K :=
  let q := nu * sigma2
  let s := q + r * r
  2 * (nu + 1) * q * (3 * (r * r) - q) / (s * s * s)

def dth_1 (L r nu sigma2 : K) : K :=
  let s := nu * sigma2 + r * r
  (nu - 3) * (L - (nu + 1) * (r * r) / (nu * s))

def dmuth_1 (r nu sigma2 : K) : K :=
  let s := nu * sigma2 + r * r
  let qs_theta1 := sigma2 * (nu - 3)
  (-2) * r * ((nu - 3) * s - (nu + 1) * qs_theta1) / (s * s)

def dmu2th_1 (r nu sigma2 : K) : K :=
  let q := nu * sigma2
  let s := q + r * r
  let qs_theta1 := sigma2 * (nu - 3)
  2 * ((nu - 3) * (q - r * r) * s + (nu + 1) * qs_theta1 * (3 * (r * r) - q)) / (s * s * s)

/-! ### Level 2 -/

/-- The per-row intermediates of `level2_shape_derivs`. -/
structure Mid (K : Type*) where
  (nu_p1 nu_minus_df nu1nu nu2nu sig2a nusig2a f f1 nu1nusig2a fym ff1 f1ym fymf1 ymsig2a
    fymf1ym f1ymf1 term : K)

def mid (r nu sigma2 : K) : Mid K :=
  let nu_p1 := nu + 1
  let nu_minus_df := nu - 3
  let nu1nu := nu_p1 / nu
  let nu2nu := nu_minus_df / nu
  let q := nu * sigma2
  let r2 := r * r
  let s := q + r2
  let a := 1 + r2 / q
  let sig2a := sigma2 * a
  let nusig2a := s
  let f := nu_p1 * r / nusig2a
  let f1 := r / nusig2a
  let fym := f * r
  let f1ym := f1 * r
  { nu_p1, nu_minus_df, nu1nu, nu2nu, sig2a, nusig2a, f, f1, fym, f1ym
    nu1nusig2a := nu_p1 / nusig2a
    ff1 := f * f1
    fymf1 := fym * f1
    ymsig2a := r / sig2a
    fymf1ym := fym * f1ym
    f1ymf1 := f1ym * f1
    term := 2 * nu2nu - 2 * nu1nu * nu2nu - 1 + nu1nu }

def dmu4 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  12 * (-m.nu1nusig2a / m.nusig2a + 8 * m.ff1 / m.nusig2a - 8 * m.ff1 * m.f1 * m.f1)

def dmu3_th_0 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  (1 / 2) * (48 * m.f * (-1 / m.nusig2a + 3 * m.f1 * m.f1 - 2 * m.f1ymf1 * m.f1))

def dmu3_th_1 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  4 * (-6 * m.f / m.nusig2a + 3 * m.f1 / m.sig2a + 18 * m.ff1 * m.f1 - 4 * m.f1ymf1 / m.sig2a
    - 12 * m.nu_p1 * r * m.f1 ^ 4) * m.nu2nu

def dth2_00 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  (1 / 4) * (4 * m.fym * (1 - m.f1ym))

def dth2_01 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  (1 / 2) * (2 * (m.fym - r * m.ymsig2a - m.fymf1ym) * m.nu2nu)

def dth2_11 (L r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  m.nu_minus_df * L + m.nu2nu * r * r
    * (-2 * m.nu_minus_df - m.nu_p1 + 2 * m.nu_p1 * m.nu2nu - m.nu_p1 * m.nu2nu * m.f1ym)
    / m.nusig2a

def dmu_th2_00 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  (1 / 4) * (8 * m.f * (-1 + 3 * m.f1ym - 2 * m.f1ym * m.f1ym))

def dmu_th2_01 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  (1 / 2) * (4 * (-m.f + m.ymsig2a + 3 * m.fymf1 - m.ymsig2a * m.f1ym - 2 * m.fymf1 * m.f1ym)
    * m.nu2nu)

def dmu_th2_11 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  2 * m.f1 * m.nu_minus_df
    * (m.term - 2 * m.nu2nu * m.f1ym + 4 * m.fym * m.nu2nu / nu - m.fym / nu
      - 2 * m.fymf1ym * m.nu2nu / nu)

def dmu2_th2_00 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  (1 / 4) * (8 * (m.nu1nusig2a - 11 * m.nu_p1 * m.f1 * m.f1 + 22 * m.nu_p1 * m.f1ymf1 * m.f1
    - 12 * m.nu_p1 * m.f1ymf1 * m.f1ymf1))

def dmu2_th2_01 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  (1 / 2) * (4 * (m.nu1nusig2a - 1 / m.sig2a - 11 * m.nu_p1 * m.f1 * m.f1 + 5 * m.f1ym / m.sig2a
    + 22 * m.nu_p1 * m.f1ymf1 * m.f1 - 4 * m.f1ym * m.f1ym / m.sig2a
    - 12 * m.nu_p1 * m.f1ymf1 * m.f1ymf1) * m.nu2nu)

def dmu2_th2_11 (r nu sigma2 : K) : K :=
  let m := mid r nu sigma2
  2 * m.nu_minus_df
    * (-m.term + 10 * m.nu2nu * m.f1ym - 16 * m.fym * m.nu2nu / nu - 2 * m.f1ym
      + 5 * m.nu1nu * m.f1ym - 8 * m.nu2nu * m.f1ym * m.f1ym + 26 * m.fymf1ym * m.nu2nu / nu
      - 4 * m.nu1nu * m.f1ym * m.f1ym - 12 * m.nu1nu * m.nu2nu * m.f1ym * m.f1ym * m.f1ym)
    / m.nusig2a

end formulas

/-! ### The proofs -/

/-- `L`. -/
noncomputable def logTerm (r nu sigma2 : ℝ) : ℝ := Real.log (1 + r * r / (nu * sigma2))

/-- The deviance. -/
noncomputable def D (r nu sigma2 : ℝ) : ℝ := (nu + 1) * logTerm r nu sigma2

/-- Differentiate by the rules, and leave the comparison of the two sides. -/
macro "derive_by_rules" : tactic => `(tactic| (
  refine HasDerivAt.congr_deriv (by
    repeat' first
      | with_reducible exact hasDerivAt_const _ _
      | with_reducible exact hasDerivAt_id' _
      | with_reducible apply HasDerivAt.fun_add
      | with_reducible apply HasDerivAt.fun_sub
      | with_reducible apply HasDerivAt.fun_neg
      | with_reducible apply HasDerivAt.fun_mul
      | with_reducible apply HasDerivAt.fun_div
      | with_reducible apply HasDerivAt.fun_pow
      | with_reducible apply HasDerivAt.log
      | (try simp only [← pow_two]
         positivity)) ?_
  field_simp
  ring))

variable {y μ r nu sigma2 a b : ℝ}

/-- A derivative in `μ` from one in `r = y − μ`. -/
theorem in_mu {F : ℝ → ℝ} {d : ℝ} (h : HasDerivAt F (-d) (y - μ)) :
    HasDerivAt (fun m => F (y - m)) d μ := by
  have hr : HasDerivAt (fun m : ℝ => y - m) (-1) μ := by
    simpa using (hasDerivAt_id μ).const_sub y
  exact (h.comp μ hr).congr_deriv (by ring)

/-- A derivative in `θ₀ = log σ²` from one in `σ²`. -/
theorem in_theta0 {F : ℝ → ℝ} {d : ℝ} (h : HasDerivAt F (d / Real.exp a) (Real.exp a)) :
    HasDerivAt (fun t => F (Real.exp t)) d a :=
  (h.comp a (Real.hasDerivAt_exp a)).congr_deriv (by field_simp)

/-- A derivative in `θ₁ = log(ν − 3)` from one in `ν`. -/
theorem in_theta1 {F : ℝ → ℝ} {d : ℝ}
    (h : HasDerivAt F (d / Real.exp b) (3 + Real.exp b)) :
    HasDerivAt (fun t => F (3 + Real.exp t)) d b :=
  (h.comp b ((Real.hasDerivAt_exp b).const_add 3)).congr_deriv (by field_simp)

/-! In `r`. -/
section
variable (hn : 0 < nu) (hs : 0 < sigma2)
include hn hs

theorem D_r : HasDerivAt (fun r => D r nu sigma2) (-dmu r nu sigma2) r := by
  unfold D logTerm dmu
  derive_by_rules

theorem dmu_r : HasDerivAt (fun r => dmu r nu sigma2) (-dmu2 r nu sigma2) r := by
  unfold dmu dmu2
  derive_by_rules

theorem dmu2_r : HasDerivAt (fun r => dmu2 r nu sigma2) (-dmu3 r nu sigma2) r := by
  unfold dmu2 dmu3
  derive_by_rules

theorem dmu3_r : HasDerivAt (fun r => dmu3 r nu sigma2) (-dmu4 r nu sigma2) r := by
  unfold dmu3 dmu4 mid
  derive_by_rules

/-! In `σ²`: `θ₀`-derivatives over `σ²`. -/

theorem D_sigma2 : HasDerivAt (fun sigma2 => D r nu sigma2) (dth_0 r nu sigma2 / sigma2) sigma2 := by
  unfold D logTerm dth_0
  derive_by_rules

theorem dmu_sigma2 : HasDerivAt (fun sigma2 => dmu r nu sigma2) (dmuth_0 r nu sigma2 / sigma2) sigma2 := by
  unfold dmu dmuth_0
  derive_by_rules

theorem dmu2_sigma2 : HasDerivAt (fun sigma2 => dmu2 r nu sigma2) (dmu2th_0 r nu sigma2 / sigma2) sigma2 := by
  unfold dmu2 dmu2th_0
  derive_by_rules

theorem dmu3_sigma2 : HasDerivAt (fun sigma2 => dmu3 r nu sigma2) (dmu3_th_0 r nu sigma2 / sigma2) sigma2 := by
  unfold dmu3 dmu3_th_0 mid
  derive_by_rules

theorem dth_0_sigma2 : HasDerivAt (fun sigma2 => dth_0 r nu sigma2) (dth2_00 r nu sigma2 / sigma2) sigma2 := by
  unfold dth_0 dth2_00 mid
  derive_by_rules

theorem dmuth_0_sigma2 : HasDerivAt (fun sigma2 => dmuth_0 r nu sigma2) (dmu_th2_00 r nu sigma2 / sigma2) sigma2 := by
  unfold dmuth_0 dmu_th2_00 mid
  derive_by_rules

theorem dmu2th_0_sigma2 : HasDerivAt (fun sigma2 => dmu2th_0 r nu sigma2) (dmu2_th2_00 r nu sigma2 / sigma2) sigma2 := by
  unfold dmu2th_0 dmu2_th2_00 mid
  derive_by_rules

end

/-! In `ν`: `θ₁`-derivatives over `ν − 3`. -/
section
variable (hn : 3 < nu) (hs : 0 < sigma2)
include hn hs

theorem D_nu : HasDerivAt (fun nu => D r nu sigma2) (dth_1 (logTerm r nu sigma2) r nu sigma2 / (nu - 3)) nu := by
  unfold D dth_1 logTerm
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dmu_nu : HasDerivAt (fun nu => dmu r nu sigma2) (dmuth_1 r nu sigma2 / (nu - 3)) nu := by
  unfold dmu dmuth_1
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dmu2_nu : HasDerivAt (fun nu => dmu2 r nu sigma2) (dmu2th_1 r nu sigma2 / (nu - 3)) nu := by
  unfold dmu2 dmu2th_1
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dmu3_nu : HasDerivAt (fun nu => dmu3 r nu sigma2) (dmu3_th_1 r nu sigma2 / (nu - 3)) nu := by
  unfold dmu3 dmu3_th_1 mid
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dth_0_nu : HasDerivAt (fun nu => dth_0 r nu sigma2) (dth2_01 r nu sigma2 / (nu - 3)) nu := by
  unfold dth_0 dth2_01 mid
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dmuth_0_nu : HasDerivAt (fun nu => dmuth_0 r nu sigma2) (dmu_th2_01 r nu sigma2 / (nu - 3)) nu := by
  unfold dmuth_0 dmu_th2_01 mid
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dmu2th_0_nu : HasDerivAt (fun nu => dmu2th_0 r nu sigma2) (dmu2_th2_01 r nu sigma2 / (nu - 3)) nu := by
  unfold dmu2th_0 dmu2_th2_01 mid
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dth_1_nu : HasDerivAt (fun nu => dth_1 (logTerm r nu sigma2) r nu sigma2) (dth2_11 (logTerm r nu sigma2) r nu sigma2 / (nu - 3)) nu := by
  unfold dth_1 dth2_11 logTerm mid
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dmuth_1_nu : HasDerivAt (fun nu => dmuth_1 r nu sigma2) (dmu_th2_11 r nu sigma2 / (nu - 3)) nu := by
  unfold dmuth_1 dmu_th2_11 mid
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

theorem dmu2th_1_nu : HasDerivAt (fun nu => dmu2th_1 r nu sigma2) (dmu2_th2_11 r nu sigma2 / (nu - 3)) nu := by
  unfold dmu2th_1 dmu2_th2_11 mid
  have h0 : 0 < nu := by linarith
  have h3 : nu - 3 ≠ 0 := by linarith
  derive_by_rules

end

/-! `in_mu`, `in_theta0` and `in_theta1` turn each of these into the derivative
the Rust names, for instance: -/

theorem D_mu (hn : 0 < nu) (hs : 0 < sigma2) :
    HasDerivAt (fun m => D (y - m) nu sigma2) (dmu (y - μ) nu sigma2) μ :=
  in_mu (D_r hn hs)

theorem dth_0_theta0 (hn : 0 < nu) :
    HasDerivAt (fun t => dth_0 r nu (Real.exp t)) (dth2_00 r nu (Real.exp a)) a :=
  in_theta0 (dth_0_sigma2 hn (Real.exp_pos a))

theorem dth_1_theta1 (hs : 0 < sigma2) :
    HasDerivAt (fun t => dth_1 (logTerm r (3 + Real.exp t) sigma2) r (3 + Real.exp t) sigma2)
      (dth2_11 (logTerm r (3 + Real.exp b) sigma2) r (3 + Real.exp b) sigma2) b :=
  in_theta1 (F := fun nu => dth_1 (logTerm r nu sigma2) r nu sigma2)
    ((dth_1_nu (by linarith [Real.exp_pos b]) hs).congr_deriv (by rw [add_sub_cancel_left]))

end Gamrs.Scat
