import Gamrs.Scat

/-!
Evaluates the definitions of `Gamrs/Scat.lean` exactly, over `ℚ`, at random
rows, for `tests/scat_lean.rs` to compare the Rust with:

    lake env lean --run ScatFixture.lean > ../tests/fixtures/scat_lean.csv

Every input is a dyadic an `f64` holds exactly. Outputs are cut at 20 digits.
-/

open Gamrs.Scat

/-- The first 20 significant digits of `x`. -/
def digits (x : ℚ) : String := Id.run do
  if x == 0 then return "0"
  let mut e : Int := (Nat.log 10 x.num.natAbs : Int) - (Nat.log 10 x.den : Int) - 20
  let scaled (e : Int) : Nat :=
    if e ≥ 0 then x.num.natAbs / (x.den * 10 ^ e.toNat)
    else x.num.natAbs * 10 ^ (-e).toNat / x.den
  let sign := if x.num < 0 then "-" else ""
  return s!"{sign}{scaled e}e{e}"

/-- `2^e` for any integer `e`. -/
def two (e : Int) : ℚ := if e ≥ 0 then 2 ^ e.toNat else 1 / 2 ^ (-e).toNat

/-- `2·atanh z` to about `2^-240`, for `0 ≤ z ≤ 1/3`, in units of `2^-256`. -/
def atanh2 (z : ℚ) : Int := Id.run do
  let one : Int := 2 ^ 256
  let z0 : Int := z.num * one / z.den
  let sq := z0 * z0 / one
  let mut p := z0
  let mut sum : Int := 0
  for i in [0:90] do
    sum := sum + p / (2 * i + 1)
    p := p * sq / one
  return 2 * sum

/-- `log x` for `x ≥ 1`. -/
def logQ (x : ℚ) : ℚ := Id.run do
  let mut k : Nat := Nat.log 2 (x.num.natAbs / x.den)
  let m := x / 2 ^ k
  return ((k * atanh2 (1 / 3) + atanh2 ((m - 1) / (m + 1)) : Int) : ℚ) / 2 ^ 256

def next (s : Nat) : Nat := (s * 6364136223846793005 + 1442695040888963407) % 2 ^ 64

def main : IO Unit := do
  IO.println ("y,eta,nu,sigma2,dmu,dmu2,dmu3,dth_0,dth_1,dmuth_0,dmuth_1,dmu2th_0,dmu2th_1," ++
    "dmu4,dmu3_th_0,dmu3_th_1,dth2_00,dth2_01,dth2_11,dmu_th2_00,dmu_th2_01,dmu_th2_11," ++
    "dmu2_th2_00,dmu2_th2_01,dmu2_th2_11")
  let mut s := 20261228
  for _ in [0:500] do
    -- A 20-bit mantissa and an exponent in `lo .. lo + span - 1`.
    let mut draws : Array ℚ := #[]
    for (lo, span) in ([(-8, 24), (-12, 24), (-10, 17), (-3, 6)] : List (Int × Nat)) do
      s := next s
      let e := lo + (s / 2 ^ 40 % span : Nat)
      s := next s
      draws := draws.push ((1 + (s / 2 ^ 40 % 2 ^ 20 : Nat) / 2 ^ 20 : ℚ) * two e)
    let nu := 3 + draws[0]!
    let sigma2 := draws[1]!
    -- `|r|` from about `σ/1000` to `200σ`, rounded to a power of two times 20 bits.
    let half : Int := (Nat.log 2 (sigma2 * 2 ^ 12).floor.toNat : Int) / 2 - 6
    s := next s
    let sign : ℚ := if s / 2 ^ 40 % 2 == 0 then 1 else -1
    let y := sign * draws[2]! * two half + sign * draws[3]! * two half
    let eta := sign * draws[3]! * two half
    let r := y - eta
    let L := logQ (1 + r * r / (nu * sigma2))
    let inputs := [y, eta, nu, sigma2]
    let outputs := [dmu r nu sigma2, dmu2 r nu sigma2, dmu3 r nu sigma2,
      dth_0 r nu sigma2, dth_1 L r nu sigma2, dmuth_0 r nu sigma2, dmuth_1 r nu sigma2,
      dmu2th_0 r nu sigma2, dmu2th_1 r nu sigma2, dmu4 r nu sigma2,
      dmu3_th_0 r nu sigma2, dmu3_th_1 r nu sigma2,
      dth2_00 r nu sigma2, dth2_01 r nu sigma2, dth2_11 L r nu sigma2,
      dmu_th2_00 r nu sigma2, dmu_th2_01 r nu sigma2, dmu_th2_11 r nu sigma2,
      dmu2_th2_00 r nu sigma2, dmu2_th2_01 r nu sigma2, dmu2_th2_11 r nu sigma2]
    IO.println (",".intercalate ((inputs ++ outputs).map digits))
