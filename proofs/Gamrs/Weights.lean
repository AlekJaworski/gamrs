import Mathlib

/-!
The row weights of `src/inner/pirls/log_det.rs` (`tk_kkt_inputs_from`).

`V` is the variance function and `g` the link; `V1 … V3` and `g1 … g4` are what
`VarianceFn` and `Link` return as their derivatives. The names in `a1` and `a2`
are the Rust ones. Real numbers, not `f64`: this checks the formulas.
-/

namespace Gamrs.Weights

variable (V V1 V2 V3 g1 g2 g3 g4 : ℝ → ℝ) (y : ℝ)

/-- `alpha = 1 + c_resid·(v1n + g2n)`. -/
noncomputable def alpha (μ : ℝ) : ℝ := 1 + (y - μ) * (V1 μ / V μ + g2 μ / g1 μ)

/-- The Newton weight of a row with prior weight 1, `wf·alpha`. -/
noncomputable def w (μ : ℝ) : ℝ := 1 / (V μ * g1 μ * g1 μ) * alpha V V1 g1 g2 y μ

/-- `a1[i]`. -/
noncomputable def a1 (μ : ℝ) : ℝ :=
  let v1n := V1 μ / V μ
  let v2n := V2 μ / V μ
  let g2n := g2 μ / g1 μ
  let g3n := g3 μ / g1 μ
  let c := y - μ
  let wf := 1 / (V μ * g1 μ * g1 μ)
  let al := 1 + c * (v1n + g2n)
  let xx := v2n - v1n * v1n + g3n - g2n * g2n
  let dalpha := -(v1n + g2n) + c * xx
  wf * (al * (-v1n - 2 * g2n) + dalpha) * (g1 μ)⁻¹

/-- `a2[i]`. -/
noncomputable def a2 (μ : ℝ) : ℝ :=
  let v1n := V1 μ / V μ
  let v2n := V2 μ / V μ
  let v3n := V3 μ / V μ
  let g2n := g2 μ / g1 μ
  let g3n := g3 μ / g1 μ
  let g4n := g4 μ / g1 μ
  let c := y - μ
  let wf := 1 / (V μ * g1 μ * g1 μ)
  let al := 1 + c * (v1n + g2n)
  let xx := v2n - v1n * v1n + g3n - g2n * g2n
  let dalpha := -(v1n + g2n) + c * xx
  let q := -v1n - 2 * g2n
  let dv1n := v2n - v1n * v1n
  let dg2n := g3n - g2n * g2n
  let dq := -dv1n - 2 * dg2n
  let d2v1n := v3n - 3 * v1n * v2n + 2 * v1n * v1n * v1n
  let d2g2n := g4n - 3 * g2n * g3n + 2 * g2n * g2n * g2n
  let d2alpha := -2 * (dv1n + dg2n) + c * (d2v1n + d2g2n)
  let f1 := al * q + dalpha
  let f2 := (q * q + dq) * al + 2 * q * dalpha + d2alpha
  wf * (f2 - f1 * g2n) / (g1 μ * g1 μ)

variable {V V1 V2 V3 g1 g2 g3 g4 y} {μ : ℝ}

/-- `dw/dμ = a1·g'`. -/
theorem hasDerivAt_w (hV : HasDerivAt V (V1 μ) μ) (hV1 : HasDerivAt V1 (V2 μ) μ)
    (hg1 : HasDerivAt g1 (g2 μ) μ) (hg2 : HasDerivAt g2 (g3 μ) μ)
    (v0 : V μ ≠ 0) (g0 : g1 μ ≠ 0) :
    HasDerivAt (w V V1 g1 g2 y) (a1 V V1 V2 g1 g2 g3 y μ * g1 μ) μ := by
  have hd : V μ * g1 μ * g1 μ ≠ 0 := by positivity
  have hc : HasDerivAt (fun m : ℝ => y - m) (-1) μ := by
    simpa using (hasDerivAt_id μ).const_sub y
  have h := (((hasDerivAt_const μ (1 : ℝ)).div ((hV.mul hg1).mul hg1) hd)).mul
    ((hc.mul ((hV1.div hV v0).add (hg2.div hg1 g0))).const_add 1)
  refine HasDerivAt.congr_deriv (f := w V V1 g1 g2 y) h ?_
  simp only [a1, Pi.mul_apply, Pi.add_apply, Pi.div_apply]
  field_simp
  ring

/-- `da1/dμ = a2·g'`. -/
theorem hasDerivAt_a1 (hV : HasDerivAt V (V1 μ) μ) (hV1 : HasDerivAt V1 (V2 μ) μ)
    (hV2 : HasDerivAt V2 (V3 μ) μ)
    (hg1 : HasDerivAt g1 (g2 μ) μ) (hg2 : HasDerivAt g2 (g3 μ) μ)
    (hg3 : HasDerivAt g3 (g4 μ) μ) (v0 : V μ ≠ 0) (g0 : g1 μ ≠ 0) :
    HasDerivAt (a1 V V1 V2 g1 g2 g3 y) (a2 V V1 V2 V3 g1 g2 g3 g4 y μ * g1 μ) μ := by
  have hd : V μ * g1 μ * g1 μ ≠ 0 := by positivity
  have hc : HasDerivAt (fun m : ℝ => y - m) (-1) μ := by
    simpa using (hasDerivAt_id μ).const_sub y
  have hv1n := hV1.div hV v0
  have hv2n := hV2.div hV v0
  have hg2n := hg2.div hg1 g0
  have hg3n := hg3.div hg1 g0
  have hwf := (hasDerivAt_const μ (1 : ℝ)).div ((hV.mul hg1).mul hg1) hd
  have hal := (hc.mul (hv1n.add hg2n)).const_add 1
  have hxx := ((hv2n.sub (hv1n.mul hv1n)).add hg3n).sub (hg2n.mul hg2n)
  have hda := (hv1n.add hg2n).neg.add (hc.mul hxx)
  have hq := hv1n.neg.sub (hg2n.const_mul 2)
  have h := (hwf.mul ((hal.mul hq).add hda)).mul (hg1.inv g0)
  refine HasDerivAt.congr_deriv (f := a1 V V1 V2 g1 g2 g3 y) h ?_
  simp only [a2, Pi.mul_apply, Pi.add_apply, Pi.div_apply, Pi.sub_apply, Pi.neg_apply,
    Pi.inv_apply]
  field_simp
  ring

/-- Along `μ = h(η)` with `dh/dη = 1/g'`, a function with `df/dμ = d·g'` has
`df/dη = d`: `a1 = dw/dη` and `a2 = d²w/dη²`. -/
theorem hasDerivAt_eta {f h : ℝ → ℝ} {d η : ℝ} (g0 : g1 (h η) ≠ 0)
    (hh : HasDerivAt h (1 / g1 (h η)) η) (hf : HasDerivAt f (d * g1 (h η)) (h η)) :
    HasDerivAt (fun e => f (h e)) d η :=
  (hf.comp η hh).congr_deriv (by field_simp)

/-- With a canonical link (`g' = 1/V`) the Newton weight is the Fisher weight. -/
theorem alpha_canonical (hV : HasDerivAt V (V1 μ) μ) (hg1 : HasDerivAt g1 (g2 μ) μ)
    (v0 : V μ ≠ 0) (hcan : ∀ m, g1 m = (V m)⁻¹) : alpha V V1 g1 g2 y μ = 1 := by
  have e : g1 = fun m => (V m)⁻¹ := funext hcan
  have h2 : g2 μ = -V1 μ / V μ ^ 2 := by
    rw [e] at hg1
    exact hg1.unique (hV.inv v0)
  simp only [alpha, h2, hcan]
  field_simp
  ring

/-! ### The links' derivatives (`src/family/link.rs`) -/

section links
variable {m : ℝ}

theorem logit_d1 (h0 : m ≠ 0) (h1 : 1 - m ≠ 0) :
    HasDerivAt (fun x => Real.log (x / (1 - x))) (1 / (m * (1 - m))) m := by
  have hs : HasDerivAt (fun x : ℝ => 1 - x) (-1) m := by
    simpa using (hasDerivAt_id m).const_sub 1
  have h := ((hasDerivAt_id m).div hs h1).log (div_ne_zero h0 h1)
  refine HasDerivAt.congr_deriv (f := fun x => Real.log (x / (1 - x))) h ?_
  simp only [id, Pi.div_apply]
  field_simp
  ring

theorem logit_d2 (h0 : m ≠ 0) (h1 : 1 - m ≠ 0) :
    HasDerivAt (fun x : ℝ => 1 / (x * (1 - x)))
      ((2 * m - 1) / (m * (1 - m) * (m * (1 - m)))) m := by
  have hs : HasDerivAt (fun x : ℝ => 1 - x) (-1) m := by
    simpa using (hasDerivAt_id m).const_sub 1
  have h := (hasDerivAt_const m (1 : ℝ)).div ((hasDerivAt_id m).mul hs) (mul_ne_zero h0 h1)
  refine HasDerivAt.congr_deriv (f := fun x : ℝ => 1 / (x * (1 - x))) h ?_
  simp only [id, Pi.mul_apply]
  field_simp
  ring

theorem logit_d3 (h0 : m ≠ 0) (h1 : 1 - m ≠ 0) :
    HasDerivAt (fun x : ℝ => (2 * x - 1) / (x * (1 - x) * (x * (1 - x))))
      (2 / m ^ 3 + 2 / (1 - m) ^ 3) m := by
  have hs : HasDerivAt (fun x : ℝ => 1 - x) (-1) m := by
    simpa using (hasDerivAt_id m).const_sub 1
  have hp := (hasDerivAt_id m).mul hs
  have h := (((hasDerivAt_id m).const_mul 2).sub_const 1).div (hp.mul hp)
    (mul_ne_zero (mul_ne_zero h0 h1) (mul_ne_zero h0 h1))
  refine HasDerivAt.congr_deriv
    (f := fun x : ℝ => (2 * x - 1) / (x * (1 - x) * (x * (1 - x)))) h ?_
  simp only [id, Pi.mul_apply]
  field_simp
  ring

theorem logit_d4 (h0 : m ≠ 0) (h1 : 1 - m ≠ 0) :
    HasDerivAt (fun x : ℝ => 2 / x ^ 3 + 2 / (1 - x) ^ 3)
      (-6 / m ^ 4 + 6 / (1 - m) ^ 4) m := by
  have hs : HasDerivAt (fun x : ℝ => 1 - x) (-1) m := by
    simpa using (hasDerivAt_id m).const_sub 1
  have h := ((hasDerivAt_const m (2 : ℝ)).div ((hasDerivAt_id m).pow 3) (pow_ne_zero 3 h0)).add
    ((hasDerivAt_const m (2 : ℝ)).div (hs.pow 3) (pow_ne_zero 3 h1))
  refine HasDerivAt.congr_deriv (f := fun x : ℝ => 2 / x ^ 3 + 2 / (1 - x) ^ 3) h ?_
  simp only [id, Pi.pow_apply]
  field_simp
  ring

end links

end Gamrs.Weights
