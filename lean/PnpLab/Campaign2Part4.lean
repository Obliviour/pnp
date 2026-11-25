/-
  PnpLab.Campaign2Part4 — Wave 30 (Arc E — Lean 4.14.0 Formal Verification Sprint #4, GRAND FINALE):
  10 Constructive Lean 4.14.0 Formalizations of Campaign 2 Discoveries (H-313 through H-322)

  Zero-dependency core module built strictly on `PnpLab.Basic`, `PnpLab.Resolution`,
  `PnpLab.ProofCert`, `PnpLab.Algebraic`, `PnpLab.LadermanFastCert`,
  `PnpLab.CampaignTheorems`, `PnpLab.Campaign2Part1`, and `PnpLab.Campaign2Part2`
  (Lean 4.14.0 stdlib `Init` only; ZERO `sorry`, ZERO custom `axiom`, ZERO
  `native_decide`, ZERO `Classical.choice`, `autoImplicit := false`).

  Contents (10 Hypotheses, 20 Exported Constructive Theorems):
  - H-313 (`schonhage_414_191_border17_exact`): Wave 26 (`H-278`) exact unit-`{-1, 0, +1}`
    Schönhage rank-17 Laurent border witness for `<4, 1, 4> ⊕ <1, 9, 1>` (`17 < 25`,
    saving 8 muls, `τ = 2.5480`), proving every `ε⁻²` & `ε⁻¹` pole vanishes identically and
    every `ε⁰` output matches `<4, 1, 4> ⊕ <1, 9, 1>` over `Int`.
  - H-314 (`ut5_fast32_correct`): Wave 26 (`H-273`) newly discovered unit-`{-1, 0, +1}`
    rank-32 `UT5 × UT5` multiplication algorithm (`nnz = 161`, saving 3 muls over schoolbook 35).
  - H-315 (`perm3_waring16_exact`, `mat2_sq_fast5_correct`): Wave 26 (`H-277`) exact 16-cube
    `{±1}` Waring identity `perm3Waring16 X = 96 * perm3Mat X` and exact 5-multiplication `2×2`
    matrix squaring `mat2SqFast5 A = mul2Naive A A` (`5 < 7 < 8`).
  - H-316 (`winograd_c3_rank4_exact`, `winograd_c4_rank5_exact`): Wave 26 (`H-281`) exact
    integer-scaled Winograd CRT cyclic convolutions `C_3` (4 muls vs. 9) and `C_4` (5 muls vs. 16).
  - H-317 (`skew_n_trace_even`): General `∀ n : Nat` inductive proof of Wave 26 (`H-274`)'s
    universal `Skew_n × Skew_n` characteristic-2 trace degeneracy (`Tr(AB) ≡ 0 mod 2`).
  - H-318 (`lll_ops_preserve_unimodular`, `blelloch_carry_assoc`): Wave 24 (`H-256` & `H-262`)
    unimodularity invariance `det = ±1` of arbitrary LLL swap/shear sequences and zero-axiom
    associativity of Blelloch's carry-lookahead prefix operator.
  - H-319 (`blr_linearity_complete`, `bent4_blr_reject_eq_120`): Wave 24 (`H-260`) general
    BLR linearity-test completeness and exact zero-axiom certification that `Bent_4` rejects
    exactly `120 / 256 = 15/32` pairs.
  - H-320 (`qbf2_counterexample_sound`, `qbf2_strategy_sound`, `maxsat_unsat_core_ub`):
    Wave 27 (`H-289` & `H-290`) general constructive soundness of `∀∃` QBF counterexamples and
    finite winning strategies, plus MaxSAT unsatisfiable-core upper bound `countSatClauses a S + 1 ≤ S.length`.
  - H-321 (`bgs_unqueried_witness_exists`, `sumCuts_double_eq`, `exists_cut_ge_half_edges`):
    Wave 28 (`H-295` & `H-299`) constructive Baker-Gill-Solovay unqueried-witness pigeonhole
    and exact `∀ n : Nat` Max-Cut `≥ |E|/2` probabilistic-method averaging theorem.
  - H-322 (`sedenion_zero_divisor`, `tseitin_k4_unsat`, `bit_php2_unsat`): Live Lean 4.14.0
    kernel certifications of Wave 26 (`H-280`)'s 16D Cayley-Dickson Sedenion zero-divisor
    `(e₃ + e₁₀)(e₆ - e₁₅) = 0`, `Tseitin(K_4)` UNSAT (32 steps), and `Bit-PHP(2)` UNSAT (137 steps).
-/

import PnpLab.Basic
import PnpLab.Resolution
import PnpLab.ProofCert
import PnpLab.Algebraic
import PnpLab.LadermanFastCert
import PnpLab.CampaignTheorems
import PnpLab.Campaign2Part1
import PnpLab.Campaign2Part2

namespace PnpLab

/-! ### H-313: Wave 26 (`H-278`) Schönhage `<4,1,4> ⊕ <1,9,1>` Exact Unit-`{-1,0,+1}` Border-17 Witness -/

/-- Exact integer Laurent polynomial `cNeg2·ε⁻² + cNeg1·ε⁻¹ + c0 + c1·ε + c2·ε²` in `Z[ε, ε⁻¹]`.
    Local to `Campaign2Part4` so this module compiles standalone and stays collision-free with
    `Campaign2Part3.Laurent`. -/
structure Laurent4 where
  cNeg2 : Int := 0
  cNeg1 : Int := 0
  c0    : Int := 0
  c1    : Int := 0
  c2    : Int := 0
  deriving DecidableEq

/-- Exact addition in `Z[ε, ε⁻¹]`. -/
def laurent4Add (p q : Laurent4) : Laurent4 :=
  { cNeg2 := p.cNeg2 + q.cNeg2
    cNeg1 := p.cNeg1 + q.cNeg1
    c0    := p.c0 + q.c0
    c1    := p.c1 + q.c1
    c2    := p.c2 + q.c2 }

/-- Exact product `(u0 + u1·ε) * (v0 + v1·ε)` in `Z[ε] ⊂ Z[ε, ε⁻¹]`. -/
def poly1Mul4 (u0 u1 v0 v1 : Int) : Laurent4 :=
  { cNeg2 := 0
    cNeg1 := 0
    c0    := u0 * v0
    c1    := u0 * v1 + u1 * v0
    c2    := u1 * v1 }

/-- Exact shift down by `ε⁻²` on a degree-`{0,1,2}` polynomial in `Z[ε]`. -/
def laurent4ShiftNeg2 (p : Laurent4) : Laurent4 :=
  { cNeg2 := p.c0
    cNeg1 := p.c1
    c0    := p.c2
    c1    := 0
    c2    := 0 }

/-- 4-element integer vector (shared between H-313 Schönhage `<4,1,4>` and H-316 Winograd `C_4`). -/
structure Vec4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  deriving DecidableEq

/-- 9-element integer vector for the `<1, 9, 1>` inner-product summand in H-313. -/
structure Vec9 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  x4 : Int
  x5 : Int
  x6 : Int
  x7 : Int
  x8 : Int
  deriving DecidableEq

/-- 17-entry Laurent output tuple for `<4, 1, 4> ⊕ <1, 9, 1>`:
    16 outer-product entries `c00..c33` plus 1 inner-product entry `d`. -/
structure Schonhage414Out where
  c00 : Laurent4
  c01 : Laurent4
  c02 : Laurent4
  c03 : Laurent4
  c10 : Laurent4
  c11 : Laurent4
  c12 : Laurent4
  c13 : Laurent4
  c20 : Laurent4
  c21 : Laurent4
  c22 : Laurent4
  c23 : Laurent4
  c30 : Laurent4
  c31 : Laurent4
  c32 : Laurent4
  c33 : Laurent4
  d   : Laurent4
  deriving DecidableEq

/-- Exact unit-`{-1, 0, +1}` Schönhage rank-17 Laurent border witness for `<4, 1, 4> ⊕ <1, 9, 1>`
    from Wave 26 (`H-278`), saving 8 multiplications over exact additive rank `16 + 9 = 25`
    (`τ = 2.5480`). -/
def schonhage414Border17 (A B : Vec4) (U V : Vec9) : Schonhage414Out :=
  let m1  := poly1Mul4 A.x0 U.x0 B.x0 V.x0
  let m2  := poly1Mul4 A.x0 U.x1 B.x1 V.x1
  let m3  := poly1Mul4 A.x0 U.x2 B.x2 V.x2
  let m4  := poly1Mul4 A.x0 0 B.x3 (-V.x0 - V.x1 - V.x2)
  let m5  := poly1Mul4 A.x1 U.x3 B.x0 V.x3
  let m6  := poly1Mul4 A.x1 U.x4 B.x1 V.x4
  let m7  := poly1Mul4 A.x1 U.x5 B.x2 V.x5
  let m8  := poly1Mul4 A.x1 0 B.x3 (-V.x3 - V.x4 - V.x5)
  let m9  := poly1Mul4 A.x2 U.x6 B.x0 V.x6
  let m10 := poly1Mul4 A.x2 U.x7 B.x1 V.x7
  let m11 := poly1Mul4 A.x2 U.x8 B.x2 V.x8
  let m12 := poly1Mul4 A.x2 0 B.x3 (-V.x6 - V.x7 - V.x8)
  let m13 := poly1Mul4 A.x3 (-U.x0 - U.x3 - U.x6) B.x0 0
  let m14 := poly1Mul4 A.x3 (-U.x1 - U.x4 - U.x7) B.x1 0
  let m15 := poly1Mul4 A.x3 (-U.x2 - U.x5 - U.x8) B.x2 0
  let m16 := poly1Mul4 A.x3 0 B.x3 0
  let m17 := poly1Mul4 (-A.x0 - A.x1 - A.x2 - A.x3) 0 (B.x0 + B.x1 + B.x2 + B.x3) 0
  let r0 := laurent4Add (laurent4Add (laurent4Add m1 m2) m3) m4
  let r1 := laurent4Add (laurent4Add (laurent4Add m5 m6) m7) m8
  let r2 := laurent4Add (laurent4Add (laurent4Add m9 m10) m11) m12
  let r3 := laurent4Add (laurent4Add (laurent4Add m13 m14) m15) m16
  let sumAll := laurent4Add (laurent4Add (laurent4Add (laurent4Add r0 r1) r2) r3) m17
  { c00 := m1,  c01 := m2,  c02 := m3,  c03 := m4
    c10 := m5,  c11 := m6,  c12 := m7,  c13 := m8
    c20 := m9,  c21 := m10, c22 := m11, c23 := m12
    c30 := m13, c31 := m14, c32 := m15, c33 := m16
    d   := laurent4ShiftNeg2 sumAll }

private theorem schonhage414_d_neg2 (A B : Vec4) (U V : Vec9) :
    (schonhage414Border17 A B U V).d.cNeg2 = 0 := by
  cases A; cases B; cases U; cases V
  simp only [schonhage414Border17, poly1Mul4, laurent4Add, laurent4ShiftNeg2,
    Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem schonhage414_d_neg1 (A B : Vec4) (U V : Vec9) :
    (schonhage414Border17 A B U V).d.cNeg1 = 0 := by
  cases A; cases B; cases U; cases V
  simp only [schonhage414Border17, poly1Mul4, laurent4Add, laurent4ShiftNeg2,
    Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem schonhage414_d_c0 (A B : Vec4) (U V : Vec9) :
    (schonhage414Border17 A B U V).d.c0 =
      U.x0 * V.x0 + U.x1 * V.x1 + U.x2 * V.x2 +
      U.x3 * V.x3 + U.x4 * V.x4 + U.x5 * V.x5 +
      U.x6 * V.x6 + U.x7 * V.x7 + U.x8 * V.x8 := by
  cases A; cases B; cases U; cases V
  simp only [schonhage414Border17, poly1Mul4, laurent4Add, laurent4ShiftNeg2,
    Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

/-- H-313: Constructive universal certification of Wave 26 (`H-278`)'s optimal Schönhage
    rank-17 Laurent border witness for `<4, 1, 4> ⊕ <1, 9, 1>` (`17 < 25`, saving 8 muls,
    `τ = 2.5480`): EVERY `ε⁻²` & `ε⁻¹` pole vanishes identically and EVERY `ε⁰` output matches
    `<4, 1, 4> ⊕ <1, 9, 1>` identically over ALL integer inputs. -/
theorem schonhage_414_191_border17_exact (A B : Vec4) (U V : Vec9) :
    let res := schonhage414Border17 A B U V
    res.c00.cNeg2 = 0 ∧ res.c00.cNeg1 = 0 ∧ res.c00.c0 = A.x0 * B.x0 ∧
    res.c01.cNeg2 = 0 ∧ res.c01.cNeg1 = 0 ∧ res.c01.c0 = A.x0 * B.x1 ∧
    res.c02.cNeg2 = 0 ∧ res.c02.cNeg1 = 0 ∧ res.c02.c0 = A.x0 * B.x2 ∧
    res.c03.cNeg2 = 0 ∧ res.c03.cNeg1 = 0 ∧ res.c03.c0 = A.x0 * B.x3 ∧
    res.c10.cNeg2 = 0 ∧ res.c10.cNeg1 = 0 ∧ res.c10.c0 = A.x1 * B.x0 ∧
    res.c11.cNeg2 = 0 ∧ res.c11.cNeg1 = 0 ∧ res.c11.c0 = A.x1 * B.x1 ∧
    res.c12.cNeg2 = 0 ∧ res.c12.cNeg1 = 0 ∧ res.c12.c0 = A.x1 * B.x2 ∧
    res.c13.cNeg2 = 0 ∧ res.c13.cNeg1 = 0 ∧ res.c13.c0 = A.x1 * B.x3 ∧
    res.c20.cNeg2 = 0 ∧ res.c20.cNeg1 = 0 ∧ res.c20.c0 = A.x2 * B.x0 ∧
    res.c21.cNeg2 = 0 ∧ res.c21.cNeg1 = 0 ∧ res.c21.c0 = A.x2 * B.x1 ∧
    res.c22.cNeg2 = 0 ∧ res.c22.cNeg1 = 0 ∧ res.c22.c0 = A.x2 * B.x2 ∧
    res.c23.cNeg2 = 0 ∧ res.c23.cNeg1 = 0 ∧ res.c23.c0 = A.x2 * B.x3 ∧
    res.c30.cNeg2 = 0 ∧ res.c30.cNeg1 = 0 ∧ res.c30.c0 = A.x3 * B.x0 ∧
    res.c31.cNeg2 = 0 ∧ res.c31.cNeg1 = 0 ∧ res.c31.c0 = A.x3 * B.x1 ∧
    res.c32.cNeg2 = 0 ∧ res.c32.cNeg1 = 0 ∧ res.c32.c0 = A.x3 * B.x2 ∧
    res.c33.cNeg2 = 0 ∧ res.c33.cNeg1 = 0 ∧ res.c33.c0 = A.x3 * B.x3 ∧
    res.d.cNeg2 = 0 ∧ res.d.cNeg1 = 0 ∧
    res.d.c0 = U.x0 * V.x0 + U.x1 * V.x1 + U.x2 * V.x2 +
               U.x3 * V.x3 + U.x4 * V.x4 + U.x5 * V.x5 +
               U.x6 * V.x6 + U.x7 * V.x7 + U.x8 * V.x8 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   schonhage414_d_neg2 A B U V,
   schonhage414_d_neg1 A B U V,
   schonhage414_d_c0 A B U V⟩

/-! ### H-314: Wave 26 (`H-273`) Exact Unit-`{-1, 0, +1}` Rank-32 `UT5 × UT5` Scheme (`nnz = 161`) -/

/-- A 5×5 upper-triangular integer matrix parameterized by its 15 entries in row-major order:
    `(0,0)..(0,4), (1,1)..(1,4), (2,2)..(2,4), (3,3), (3,4), (4,4)`. -/
structure UT5 where
  a00 : Int
  a01 : Int
  a02 : Int
  a03 : Int
  a04 : Int
  a11 : Int
  a12 : Int
  a13 : Int
  a14 : Int
  a22 : Int
  a23 : Int
  a24 : Int
  a33 : Int
  a34 : Int
  a44 : Int
  deriving DecidableEq

/-- Schoolbook `UT5 × UT5` upper-triangular 5×5 matrix multiplication (35 scalar multiplications). -/
def ut5Naive (A B : UT5) : UT5 :=
  { a00 := A.a00 * B.a00
    a01 := A.a00 * B.a01 + A.a01 * B.a11
    a02 := A.a00 * B.a02 + A.a01 * B.a12 + A.a02 * B.a22
    a03 := A.a00 * B.a03 + A.a01 * B.a13 + A.a02 * B.a23 + A.a03 * B.a33
    a04 := A.a00 * B.a04 + A.a01 * B.a14 + A.a02 * B.a24 + A.a03 * B.a34 + A.a04 * B.a44
    a11 := A.a11 * B.a11
    a12 := A.a11 * B.a12 + A.a12 * B.a22
    a13 := A.a11 * B.a13 + A.a12 * B.a23 + A.a13 * B.a33
    a14 := A.a11 * B.a14 + A.a12 * B.a24 + A.a13 * B.a34 + A.a14 * B.a44
    a22 := A.a22 * B.a22
    a23 := A.a22 * B.a23 + A.a23 * B.a33
    a24 := A.a22 * B.a24 + A.a23 * B.a34 + A.a24 * B.a44
    a33 := A.a33 * B.a33
    a34 := A.a33 * B.a34 + A.a34 * B.a44
    a44 := A.a44 * B.a44 }

/-- Exact unit-`{-1, 0, +1}` rank-32 `UT5 × UT5` scheme (`nnz = 161`, saving 3 multiplications
    over schoolbook 35), autonomously discovered in Wave 26 (`H-273`). -/
def ut5Fast32 (A B : UT5) : UT5 :=
  let m1  := A.a00 * B.a00
  let m2  := A.a00 * B.a01
  let m3  := A.a00 * B.a02
  let m4  := A.a00 * B.a03
  let m5  := A.a00 * B.a04
  let m6  := A.a01 * B.a11
  let m7  := A.a04 * B.a44
  let m8  := A.a11 * B.a11
  let m9  := A.a14 * B.a44
  let m10 := A.a24 * B.a44
  let m11 := A.a33 * B.a33
  let m12 := A.a33 * B.a34
  let m13 := A.a34 * B.a44
  let m14 := A.a44 * B.a44
  let m15 := (A.a01 + A.a02 + A.a13 - A.a03 - A.a11 - A.a12) * (B.a33 - B.a34)
  let m16 := (A.a03 - A.a23) * B.a33
  let m17 := (A.a11 + A.a12 - A.a13) * B.a14
  let m18 := A.a13 * (B.a14 + B.a34)
  let m19 := A.a12 * (B.a14 - B.a24)
  let m20 := A.a02 * (B.a22 + B.a23 + B.a33 - B.a24 - B.a34)
  let m21 := A.a23 * (B.a24 + B.a34)
  let m22 := A.a12 * (B.a12 - B.a22)
  let m23 := (A.a01 + A.a13 - A.a11 - A.a12) * (B.a14 + B.a34 - B.a33)
  let m24 := (A.a01 + A.a02 - A.a11 - A.a12) * (B.a23 + B.a33 - B.a24 - B.a34)
  let m25 := (A.a01 - A.a11) * (B.a13 + B.a24 - B.a14 - B.a23)
  let m26 := (A.a22 - A.a23) * B.a24
  let m27 := (A.a11 + A.a12) * B.a12
  let m28 := (A.a01 - A.a11 - A.a12) * (B.a12 + B.a23 + B.a33 - B.a24 - B.a34)
  let m29 := A.a22 * B.a22
  let m30 := (A.a02 - A.a22) * (B.a22 + B.a23)
  let m31 := A.a01 * (B.a12 + B.a13)
  let m32 := (A.a02 - A.a23) * (B.a24 + B.a34 - B.a33)
  { a00 := m1
    a01 := m2 + m6
    a02 := m3 + m20 + m27 + m28 - m24
    a03 := m4 + m16 + m21 + m24 + m31 + m32 - m27 - m28
    a04 := m5 + m7 + m15 + m16 + m17 + m21 + m23 + m32
    a11 := m8
    a12 := m27 - m22
    a13 := m18 + m31 - m19 - m23 - m25 - m27 - m28
    a14 := m9 + m17 + m18 - m19
    a22 := m29
    a23 := m20 + m21 + m32 - m29 - m30
    a24 := m10 + m21 + m26
    a33 := m11
    a34 := m12 + m13
    a44 := m14 }

private theorem ut5_fast32_c02 (A B : UT5) : (ut5Fast32 A B).a02 = (ut5Naive A B).a02 := by
  simp only [ut5Fast32, ut5Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut5_fast32_c03 (A B : UT5) : (ut5Fast32 A B).a03 = (ut5Naive A B).a03 := by
  simp only [ut5Fast32, ut5Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut5_fast32_c04 (A B : UT5) : (ut5Fast32 A B).a04 = (ut5Naive A B).a04 := by
  simp only [ut5Fast32, ut5Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut5_fast32_c12 (A B : UT5) : (ut5Fast32 A B).a12 = (ut5Naive A B).a12 := by
  simp only [ut5Fast32, ut5Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut5_fast32_c13 (A B : UT5) : (ut5Fast32 A B).a13 = (ut5Naive A B).a13 := by
  simp only [ut5Fast32, ut5Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut5_fast32_c14 (A B : UT5) : (ut5Fast32 A B).a14 = (ut5Naive A B).a14 := by
  simp only [ut5Fast32, ut5Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut5_fast32_c23 (A B : UT5) : (ut5Fast32 A B).a23 = (ut5Naive A B).a23 := by
  simp only [ut5Fast32, ut5Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut5_fast32_c24 (A B : UT5) : (ut5Fast32 A B).a24 = (ut5Naive A B).a24 := by
  simp only [ut5Fast32, ut5Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- H-314: Constructive functional correctness of our Wave 26 (`H-273`) unit-`{-1, 0, +1}`
    rank-32 `UT5 × UT5` algorithm (`nnz = 161`, saving 3 muls over schoolbook 35) for ALL
    integer upper-triangular matrices `A, B : UT5`. -/
theorem ut5_fast32_correct (A B : UT5) :
    ut5Fast32 A B = ut5Naive A B := by
  have h02 := ut5_fast32_c02 A B
  have h03 := ut5_fast32_c03 A B
  have h04 := ut5_fast32_c04 A B
  have h12 := ut5_fast32_c12 A B
  have h13 := ut5_fast32_c13 A B
  have h14 := ut5_fast32_c14 A B
  have h23 := ut5_fast32_c23 A B
  have h24 := ut5_fast32_c24 A B
  cases hF : ut5Fast32 A B
  cases hN : ut5Naive A B
  have h00 : (ut5Fast32 A B).a00 = (ut5Naive A B).a00 := rfl
  have h01 : (ut5Fast32 A B).a01 = (ut5Naive A B).a01 := rfl
  have h11 : (ut5Fast32 A B).a11 = (ut5Naive A B).a11 := rfl
  have h22 : (ut5Fast32 A B).a22 = (ut5Naive A B).a22 := rfl
  have h33 : (ut5Fast32 A B).a33 = (ut5Naive A B).a33 := rfl
  have h34 : (ut5Fast32 A B).a34 = (ut5Naive A B).a34 := rfl
  have h44 : (ut5Fast32 A B).a44 = (ut5Naive A B).a44 := rfl
  simp only [hF, hN] at h00 h01 h02 h03 h04 h11 h12 h13 h14 h22 h23 h24 h33 h34 h44
  simp only [UT5.mk.injEq]
  exact ⟨h00, h01, h02, h03, h04, h11, h12, h13, h14, h22, h23, h24, h33, h34, h44⟩

/-! ### H-315: Wave 26 (`H-277`) Exact 16-Cube Waring `Perm_3` & 5-Mul `2×2` Matrix Squaring -/

/-- Exact 3×3 matrix permanent over `Int` (local name avoiding collision with `Campaign2Part3.perm3Naive`). -/
def perm3Mat (X : Mat3) : Int :=
  X.a11 * (X.a22 * X.a33 + X.a23 * X.a32)
  + X.a12 * (X.a21 * X.a33 + X.a23 * X.a31)
  + X.a13 * (X.a21 * X.a32 + X.a22 * X.a31)

/-- Wave 26 (`H-277`) exact 16-cube `{±1}` Waring decomposition computing `96 * Perm_3(X)`.
    Matches `waring_16cube_witness` in `wave_26.json` term-for-term. -/
def perm3Waring16 (X : Mat3) : Int :=
  (X.a11 + X.a12 + X.a13 + X.a21 + X.a22 + X.a23 + X.a31 + X.a32 + X.a33) ^ 3
  - (X.a11 + X.a12 + X.a13 + X.a21 + X.a22 + X.a23 - X.a31 - X.a32 - X.a33) ^ 3
  - (X.a11 + X.a12 + X.a13 - X.a21 - X.a22 - X.a23 + X.a31 + X.a32 + X.a33) ^ 3
  + (X.a11 + X.a12 + X.a13 - X.a21 - X.a22 - X.a23 - X.a31 - X.a32 - X.a33) ^ 3
  - (X.a11 + X.a12 - X.a13 + X.a21 + X.a22 - X.a23 + X.a31 + X.a32 - X.a33) ^ 3
  + (X.a11 + X.a12 - X.a13 + X.a21 + X.a22 - X.a23 - X.a31 - X.a32 + X.a33) ^ 3
  + (X.a11 + X.a12 - X.a13 - X.a21 - X.a22 + X.a23 + X.a31 + X.a32 - X.a33) ^ 3
  - (X.a11 + X.a12 - X.a13 - X.a21 - X.a22 + X.a23 - X.a31 - X.a32 + X.a33) ^ 3
  - (X.a11 - X.a12 + X.a13 + X.a21 - X.a22 + X.a23 + X.a31 - X.a32 + X.a33) ^ 3
  + (X.a11 - X.a12 + X.a13 + X.a21 - X.a22 + X.a23 - X.a31 + X.a32 - X.a33) ^ 3
  + (X.a11 - X.a12 + X.a13 - X.a21 + X.a22 - X.a23 + X.a31 - X.a32 + X.a33) ^ 3
  - (X.a11 - X.a12 + X.a13 - X.a21 + X.a22 - X.a23 - X.a31 + X.a32 - X.a33) ^ 3
  + (X.a11 - X.a12 - X.a13 + X.a21 - X.a22 - X.a23 + X.a31 - X.a32 - X.a33) ^ 3
  - (X.a11 - X.a12 - X.a13 + X.a21 - X.a22 - X.a23 - X.a31 + X.a32 + X.a33) ^ 3
  - (X.a11 - X.a12 - X.a13 - X.a21 + X.a22 + X.a23 + X.a31 - X.a32 - X.a33) ^ 3
  + (X.a11 - X.a12 - X.a13 - X.a21 + X.a22 + X.a23 - X.a31 + X.a32 + X.a33) ^ 3

private theorem fischer_cube4_p4 (x y z : Int) :
    (x + y + z) ^ 3 - (x + y - z) ^ 3 - (x - y + z) ^ 3 + (x - y - z) ^ 3 =
      24 * (x * y * z) := by
  have hCube : ∀ a : Int, a ^ 3 = a * a * a := fun a => by
    simp only [Int.pow_succ, Int.pow_zero, Int.one_mul]
  rw [hCube, hCube, hCube, hCube]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_assoc]
  have hxy : y * x = x * y := Int.mul_comm y x
  have hxz : z * x = x * z := Int.mul_comm z x
  have hyz : z * y = y * z := Int.mul_comm z y
  have hyxz : y * (x * z) = x * (y * z) := by rw [← Int.mul_assoc, Int.mul_comm y x, Int.mul_assoc]
  have hzxy : z * (x * y) = x * (y * z) := by rw [← Int.mul_assoc, Int.mul_comm z x, Int.mul_assoc, Int.mul_comm z y]
  have hzyx : z * (y * x) = x * (y * z) := by rw [hxy, hzxy]
  have hxzy : x * (z * y) = x * (y * z) := by rw [hyz]
  have hyzx : y * (z * x) = x * (y * z) := by rw [hxz, hyxz]
  have hxyx : x * (y * x) = x * (x * y) := by rw [hxy]
  have hyxx : y * (x * x) = x * (x * y) := by rw [← Int.mul_assoc, Int.mul_comm y x, Int.mul_assoc, Int.mul_comm y x]
  have hxzx : x * (z * x) = x * (x * z) := by rw [hxz]
  have hzxx : z * (x * x) = x * (x * z) := by rw [← Int.mul_assoc, Int.mul_comm z x, Int.mul_assoc, Int.mul_comm z x]
  have hyzy : y * (z * y) = y * (y * z) := by rw [hyz]
  have hzyy : z * (y * y) = y * (y * z) := by rw [← Int.mul_assoc, Int.mul_comm z y, Int.mul_assoc, Int.mul_comm z y]
  have hyxy : y * (x * y) = x * (y * y) := by rw [← Int.mul_assoc, Int.mul_comm y x, Int.mul_assoc]
  have hyyx : y * (y * x) = x * (y * y) := by rw [hxy, hyxy]
  have hzxz : z * (x * z) = x * (z * z) := by rw [← Int.mul_assoc, Int.mul_comm z x, Int.mul_assoc]
  have hzzx : z * (z * x) = x * (z * z) := by rw [hxz, hzxz]
  have hzyz : z * (y * z) = y * (z * z) := by rw [← Int.mul_assoc, Int.mul_comm z y, Int.mul_assoc]
  have hzzy : z * (z * y) = y * (z * z) := by rw [hyz, hzyz]
  rw [hyxz, hzxy, hzyx, hxzy, hyzx, hxyx, hyxx, hxzx, hzxx, hyzy, hzyy, hyxy, hyyx, hzxz, hzzx, hzyz, hzzy]
  omega

private theorem glynn_polar4 (u1 v1 w1 u2 v2 w2 u3 v3 w3 : Int) :
    (u1 + v1 + w1) * (u2 + v2 + w2) * (u3 + v3 + w3)
    - (u1 + v1 - w1) * (u2 + v2 - w2) * (u3 + v3 - w3)
    - (u1 - v1 + w1) * (u2 - v2 + w2) * (u3 - v3 + w3)
    + (u1 - v1 - w1) * (u2 - v2 - w2) * (u3 - v3 - w3) =
    4 * (u1 * (v2 * w3 + w2 * v3) + v1 * (u2 * w3 + w2 * u3) + w1 * (u2 * v3 + v2 * u3)) := by
  have hStep : ∀ a1 a2 a3 : Int,
      (a1 + w1) * (a2 + w2) * (a3 + w3) - (a1 - w1) * (a2 - w2) * (a3 - w3) =
        2 * (a1 * a2 * w3 + a1 * w2 * a3 + w1 * a2 * a3 + w1 * w2 * w3) := by
    intro a1 a2 a3
    simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
    omega
  have h1 := hStep (u1 + v1) (u2 + v2) (u3 + v3)
  have h2 := hStep (u1 - v1) (u2 - v2) (u3 - v3)
  have hSub :
      (u1 + v1 + w1) * (u2 + v2 + w2) * (u3 + v3 + w3)
      - (u1 + v1 - w1) * (u2 + v2 - w2) * (u3 + v3 - w3)
      - (u1 - v1 + w1) * (u2 - v2 + w2) * (u3 - v3 + w3)
      + (u1 - v1 - w1) * (u2 - v2 - w2) * (u3 - v3 - w3) =
      ((u1 + v1 + w1) * (u2 + v2 + w2) * (u3 + v3 + w3) - (u1 + v1 - w1) * (u2 + v2 - w2) * (u3 + v3 - w3))
      - ((u1 - v1 + w1) * (u2 - v2 + w2) * (u3 - v3 + w3) - (u1 - v1 - w1) * (u2 - v2 - w2) * (u3 - v3 - w3)) := by
    omega
  rw [hSub, h1, h2]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_assoc]
  omega

/-- H-315 (Part 1): Constructive universal verification of Wave 26 (`H-277`)'s exact 16-cube
    `{±1}` Waring identity `perm3Waring16 X = 96 * perm3Mat X` for ALL integer 3×3 matrices
    `X : Mat3` (composing 4 Fischer 4-cube blocks with Glynn's 4-term depth-3 formula). -/
theorem perm3_waring16_exact (X : Mat3) :
    perm3Waring16 X = 96 * perm3Mat X := by
  cases X with
  | mk a11 a12 a13 a21 a22 a23 a31 a32 a33 =>
    unfold perm3Waring16 perm3Mat
    let p1 := a11 + a12 + a13; let p2 := a21 + a22 + a23; let p3 := a31 + a32 + a33
    let q1 := a11 + a12 - a13; let q2 := a21 + a22 - a23; let q3 := a31 + a32 - a33
    let r1 := a11 - a12 + a13; let r2 := a21 - a22 + a23; let r3 := a31 - a32 + a33
    let s1 := a11 - a12 - a13; let s2 := a21 - a22 - a23; let s3 := a31 - a32 - a33
    have e1  : a11 + a12 + a13 + a21 + a22 + a23 + a31 + a32 + a33 = p1 + p2 + p3 := by omega
    have e2  : a11 + a12 + a13 + a21 + a22 + a23 - a31 - a32 - a33 = p1 + p2 - p3 := by omega
    have e3  : a11 + a12 + a13 - a21 - a22 - a23 + a31 + a32 + a33 = p1 - p2 + p3 := by omega
    have e4  : a11 + a12 + a13 - a21 - a22 - a23 - a31 - a32 - a33 = p1 - p2 - p3 := by omega
    have e5  : a11 + a12 - a13 + a21 + a22 - a23 + a31 + a32 - a33 = q1 + q2 + q3 := by omega
    have e6  : a11 + a12 - a13 + a21 + a22 - a23 - a31 - a32 + a33 = q1 + q2 - q3 := by omega
    have e7  : a11 + a12 - a13 - a21 - a22 + a23 + a31 + a32 - a33 = q1 - q2 + q3 := by omega
    have e8  : a11 + a12 - a13 - a21 - a22 + a23 - a31 - a32 + a33 = q1 - q2 - q3 := by omega
    have e9  : a11 - a12 + a13 + a21 - a22 + a23 + a31 - a32 + a33 = r1 + r2 + r3 := by omega
    have e10 : a11 - a12 + a13 + a21 - a22 + a23 - a31 + a32 - a33 = r1 + r2 - r3 := by omega
    have e11 : a11 - a12 + a13 - a21 + a22 - a23 + a31 - a32 + a33 = r1 - r2 + r3 := by omega
    have e12 : a11 - a12 + a13 - a21 + a22 - a23 - a31 + a32 - a33 = r1 - r2 - r3 := by omega
    have e13 : a11 - a12 - a13 + a21 - a22 - a23 + a31 - a32 - a33 = s1 + s2 + s3 := by omega
    have e14 : a11 - a12 - a13 + a21 - a22 - a23 - a31 + a32 + a33 = s1 + s2 - s3 := by omega
    have e15 : a11 - a12 - a13 - a21 + a22 + a23 + a31 - a32 - a33 = s1 - s2 + s3 := by omega
    have e16 : a11 - a12 - a13 - a21 + a22 + a23 - a31 + a32 + a33 = s1 - s2 - s3 := by omega
    rw [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16]
    have hGrp :
        (p1 + p2 + p3) ^ 3 - (p1 + p2 - p3) ^ 3 - (p1 - p2 + p3) ^ 3 + (p1 - p2 - p3) ^ 3
        - (q1 + q2 + q3) ^ 3 + (q1 + q2 - q3) ^ 3 + (q1 - q2 + q3) ^ 3 - (q1 - q2 - q3) ^ 3
        - (r1 + r2 + r3) ^ 3 + (r1 + r2 - r3) ^ 3 + (r1 - r2 + r3) ^ 3 - (r1 - r2 - r3) ^ 3
        + (s1 + s2 + s3) ^ 3 - (s1 + s2 - s3) ^ 3 - (s1 - s2 + s3) ^ 3 + (s1 - s2 - s3) ^ 3 =
        ((p1 + p2 + p3) ^ 3 - (p1 + p2 - p3) ^ 3 - (p1 - p2 + p3) ^ 3 + (p1 - p2 - p3) ^ 3)
        - ((q1 + q2 + q3) ^ 3 - (q1 + q2 - q3) ^ 3 - (q1 - q2 + q3) ^ 3 + (q1 - q2 - q3) ^ 3)
        - ((r1 + r2 + r3) ^ 3 - (r1 + r2 - r3) ^ 3 - (r1 - r2 + r3) ^ 3 + (r1 - r2 - r3) ^ 3)
        + ((s1 + s2 + s3) ^ 3 - (s1 + s2 - s3) ^ 3 - (s1 - s2 + s3) ^ 3 + (s1 - s2 - s3) ^ 3) := by
      omega
    rw [hGrp, fischer_cube4_p4 p1 p2 p3, fischer_cube4_p4 q1 q2 q3,
        fischer_cube4_p4 r1 r2 r3, fischer_cube4_p4 s1 s2 s3]
    have hFac :
        24 * (p1 * p2 * p3) - 24 * (q1 * q2 * q3) - 24 * (r1 * r2 * r3) + 24 * (s1 * s2 * s3) =
        24 * (p1 * p2 * p3 - q1 * q2 * q3 - r1 * r2 * r3 + s1 * s2 * s3) := by omega
    rw [hFac]
    dsimp only [p1, p2, p3, q1, q2, q3, r1, r2, r3, s1, s2, s3]
    rw [glynn_polar4 a11 a12 a13 a21 a22 a23 a31 a32 a33]
    omega

/-- Exact 5-multiplication unit-`{-1, 0, +1}` `2×2` matrix squaring scheme (`A ↦ A²`) from
    Wave 26 (`H-277`), saving 2 multiplications over Strassen (7) and 3 over schoolbook (8). -/
def mat2SqFast5 (A : Mat2) : Mat2 :=
  let m1 := A.a11 * A.a11
  let m2 := A.a22 * A.a22
  let m3 := A.a12 * A.a21
  let m4 := A.a12 * (A.a11 + A.a22)
  let m5 := A.a21 * (A.a11 + A.a22)
  { a11 := m1 + m3
    a12 := m4
    a21 := m5
    a22 := m2 + m3 }

/-- H-315 (Part 2): Constructive universal verification of exact 5-multiplication `2×2` matrix
    squaring `mat2SqFast5 A = mul2Naive A A` for ALL integer matrices `A : Mat2`. -/
theorem mat2_sq_fast5_correct (A : Mat2) :
    mat2SqFast5 A = mul2Naive A A := by
  cases A with
  | mk a11 a12 a21 a22 =>
    simp only [mat2SqFast5, mul2Naive, Mat2.mk.injEq, Int.mul_add]
    have hc1 : a12 * a11 = a11 * a12 := Int.mul_comm a12 a11
    have hc2 : a21 * a22 = a22 * a21 := Int.mul_comm a21 a22
    have hc3 : a12 * a21 = a21 * a12 := Int.mul_comm a12 a21
    refine ⟨trivial, by rw [hc1], by rw [hc2], by rw [hc3]; omega⟩

/-! ### H-316: Wave 26 (`H-281`) Exact Winograd CRT Cyclic Convolutions `C_3` (4 Muls) & `C_4` (5 Muls) -/

/-- 3-element integer vector for cyclic convolution `C_3`. -/
structure Vec3 where
  x0 : Int
  x1 : Int
  x2 : Int
  deriving DecidableEq

/-- Scalar multiplication on `Vec3`. -/
def scaleVec3 (k : Int) (v : Vec3) : Vec3 :=
  { x0 := k * v.x0, x1 := k * v.x1, x2 := k * v.x2 }

/-- Schoolbook 3-point cyclic convolution `C_3` (9 scalar multiplications). -/
def cyclicConv3 (a b : Vec3) : Vec3 :=
  { x0 := a.x0 * b.x0 + a.x1 * b.x2 + a.x2 * b.x1
    x1 := a.x0 * b.x1 + a.x1 * b.x0 + a.x2 * b.x2
    x2 := a.x0 * b.x2 + a.x1 * b.x1 + a.x2 * b.x0 }

/-- Wave 26 (`H-281`) exact 4-multiplication Winograd CRT cyclic convolution for `C_3`
    scaled by `W_denominator = 3` (`2*3 - d(3) = 4 < 9`). -/
def winogradC3Scaled (a b : Vec3) : Vec3 :=
  let m1 := (a.x0 + a.x1 + a.x2) * (b.x0 + b.x1 + b.x2)
  let m2 := (a.x0 - a.x2) * (b.x0 - b.x2)
  let m3 := (a.x0 + a.x1 - 2 * a.x2) * (b.x0 + b.x1 - 2 * b.x2)
  let m4 := (a.x1 - a.x2) * (b.x1 - b.x2)
  { x0 := m1 + 3 * m2 - m3
    x1 := m1 - 3 * m2 + 2 * m3 - 3 * m4
    x2 := m1 - m3 + 3 * m4 }

private theorem mul_two_right_p4 (x y : Int) : x * (2 * y) = 2 * (x * y) := by
  rw [← Int.mul_assoc, Int.mul_comm x 2, Int.mul_assoc]

/-- H-316 (Part 1): Constructive universal certification of Wave 26 (`H-281`)'s 4-multiplication
    Winograd CRT cyclic convolution `C_3` (`winogradC3Scaled a b = scaleVec3 3 (cyclicConv3 a b)`)
    for ALL `a, b : Vec3`. -/
theorem winograd_c3_rank4_exact (a b : Vec3) :
    winogradC3Scaled a b = scaleVec3 3 (cyclicConv3 a b) := by
  cases a with
  | mk a0 a1 a2 =>
    cases b with
    | mk b0 b1 b2 =>
      simp only [winogradC3Scaled, scaleVec3, cyclicConv3, Vec3.mk.injEq,
        Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
        mul_two_right_p4, Int.mul_assoc]
      refine ⟨by omega, by omega, by omega⟩

/-- Scalar multiplication on `Vec4`. -/
def scaleVec4 (k : Int) (v : Vec4) : Vec4 :=
  { x0 := k * v.x0, x1 := k * v.x1, x2 := k * v.x2, x3 := k * v.x3 }

/-- Schoolbook 4-point cyclic convolution `C_4` (16 scalar multiplications). -/
def cyclicConv4 (a b : Vec4) : Vec4 :=
  { x0 := a.x0 * b.x0 + a.x1 * b.x3 + a.x2 * b.x2 + a.x3 * b.x1
    x1 := a.x0 * b.x1 + a.x1 * b.x0 + a.x2 * b.x3 + a.x3 * b.x2
    x2 := a.x0 * b.x2 + a.x1 * b.x1 + a.x2 * b.x0 + a.x3 * b.x3
    x3 := a.x0 * b.x3 + a.x1 * b.x2 + a.x2 * b.x1 + a.x3 * b.x0 }

/-- Wave 26 (`H-281`) exact 5-multiplication Winograd CRT cyclic convolution for `C_4`
    scaled by `W_denominator = 4` (`2*4 - d(4) = 5 < 16`). -/
def winogradC4Scaled (a b : Vec4) : Vec4 :=
  let m1 := (a.x0 + a.x1 + a.x2 + a.x3) * (b.x0 + b.x1 + b.x2 + b.x3)
  let m2 := (a.x0 - a.x1 + a.x2 - a.x3) * (b.x0 - b.x1 + b.x2 - b.x3)
  let m3 := (a.x0 - a.x2) * (b.x0 - b.x2)
  let m4 := (a.x0 + a.x1 - a.x2 - a.x3) * (b.x0 + b.x1 - b.x2 - b.x3)
  let m5 := (a.x1 - a.x3) * (b.x1 - b.x3)
  { x0 := m1 + m2 + 2 * m3 - 2 * m5
    x1 := m1 - m2 - 2 * m3 + 2 * m4 - 2 * m5
    x2 := m1 + m2 - 2 * m3 + 2 * m5
    x3 := m1 - m2 + 2 * m3 - 2 * m4 + 2 * m5 }

/-- H-316 (Part 2): Constructive universal certification of Wave 26 (`H-281`)'s 5-multiplication
    Winograd CRT cyclic convolution `C_4` (`winogradC4Scaled a b = scaleVec4 4 (cyclicConv4 a b)`)
    for ALL `a, b : Vec4`. -/
theorem winograd_c4_rank5_exact (a b : Vec4) :
    winogradC4Scaled a b = scaleVec4 4 (cyclicConv4 a b) := by
  cases a with
  | mk a0 a1 a2 a3 =>
    cases b with
    | mk b0 b1 b2 b3 =>
      simp only [winogradC4Scaled, scaleVec4, cyclicConv4, Vec4.mk.injEq,
        Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
      refine ⟨by omega, by omega, by omega, by omega⟩

/-! ### H-317: General `∀ n : Nat` Proof of Wave 26 (`H-274`) Universal `Skew_n` Char-2 Trace Degeneracy -/

/-- Exact matrix product trace `Tr(A · B) = ∑_{i < n} ∑_{j < n} A i j * B j i`. -/
def traceProd (A B : Nat → Nat → Int) (n : Nat) : Int :=
  sumInt2 (fun i => sumInt2 (fun j => A i j * B j i) n) n

private theorem sumInt2_add_fn_p4 (f g : Nat → Int) (m : Nat) :
    sumInt2 (fun k => f k + g k) m = sumInt2 f m + sumInt2 g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumInt2, ih]
    omega

private theorem sumInt2_congr_p4 (f g : Nat → Int) (m : Nat)
    (h : ∀ k, k < m → f k = g k) : sumInt2 f m = sumInt2 g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumInt2]
    rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h m (Nat.lt_succ_self m)]

/-- H-317: Universal `∀ n : Nat` constructive proof of Wave 26 (`H-274`)'s `Skew_n × Skew_n`
    characteristic-2 trace degeneracy: for ANY dimension `n` and ANY two skew-symmetric integer
    matrices `A, B` (`A i j = - A j i`, `B i j = - B j i`, zero diagonals), `Tr(A · B)` is
    ALWAYS even (`traceProd A B n % 2 = 0`), forcing `rank_3(Skew_n × Skew_n) ≤ n² - 1` over `GF(2)`. -/
theorem skew_n_trace_even (A B : Nat → Nat → Int)
    (hSkewA : ∀ i j : Nat, A i j = - A j i)
    (hSkewB : ∀ i j : Nat, B i j = - B j i)
    (hDiagA : ∀ i : Nat, A i i = 0)
    (hDiagB : ∀ i : Nat, B i i = 0) :
    ∀ n : Nat, traceProd A B n % 2 = 0 := by
  intro n
  induction n with
  | zero =>
    rfl
  | succ n ih =>
    have hStep : traceProd A B (n + 1) =
        traceProd A B n + 2 * sumInt2 (fun j => A n j * B j n) n := by
      unfold traceProd
      simp only [sumInt2]
      rw [sumInt2_add_fn_p4]
      have hPair :
          sumInt2 (fun i => A i n * B n i) n = sumInt2 (fun j => A n j * B j n) n := by
        apply sumInt2_congr_p4
        intro i _
        rw [hSkewA i n, hSkewB n i, Int.neg_mul_neg]
      have hDiag : A n n * B n n = 0 := by
        rw [hDiagA n, hDiagB n]
        rfl
      rw [hPair, hDiag]
      omega
    rw [hStep]
    omega

/-! ### H-318: Wave 24 (`H-256` & `H-262`) LLL Unimodularity Invariance & Blelloch Carry Associativity -/

/-- Elementary `2×2` LLL unimodular row operations (swap rows or subtract `q` times row 1 from row 2). -/
inductive LllOp where
  | swap : LllOp
  | shear (q : Int) : LllOp
  deriving DecidableEq

/-- Apply a single LLL row operation `op` to a `2×2` integer unimodular matrix `U`. -/
def applyLllOp (op : LllOp) (U : Mat2) : Mat2 :=
  match op with
  | .swap =>
    { a11 := U.a21, a12 := U.a22
      a21 := U.a11, a22 := U.a12 }
  | .shear q =>
    { a11 := U.a11, a12 := U.a12
      a21 := U.a21 - q * U.a11, a22 := U.a22 - q * U.a12 }

/-- Apply an arbitrary sequence of LLL operations `ops` sequentially starting from `U`. -/
def applyLllOps (ops : List LllOp) (U : Mat2) : Mat2 :=
  ops.foldl (fun acc op => applyLllOp op acc) U

private theorem det2_applyLllOp (op : LllOp) (U : Mat2) :
    det2Mat (applyLllOp op U) = det2Mat U ∨ det2Mat (applyLllOp op U) = - det2Mat U := by
  cases op with
  | swap =>
    right
    cases U with
    | mk a11 a12 a21 a22 =>
      simp only [applyLllOp, det2Mat, det2]
      have h1 : a21 * a12 = a12 * a21 := Int.mul_comm a21 a12
      have h2 : a22 * a11 = a11 * a22 := Int.mul_comm a22 a11
      rw [h1, h2]
      omega
  | shear q =>
    left
    cases U with
    | mk a11 a12 a21 a22 =>
      simp only [applyLllOp, det2Mat, det2, Int.mul_sub]
      have hCanc : a11 * (q * a12) = a12 * (q * a11) := by
        rw [← Int.mul_assoc, Int.mul_comm a11 q, Int.mul_assoc,
            Int.mul_comm a11 a12, ← Int.mul_assoc, Int.mul_comm q a12, Int.mul_assoc]
      rw [hCanc]
      omega

private theorem lll_ops_preserve_unimodular_aux (ops : List LllOp) :
    ∀ U : Mat2,
      (det2Mat U = 1 ∨ det2Mat U = -1) →
      (det2Mat (applyLllOps ops U) = 1 ∨ det2Mat (applyLllOps ops U) = -1) := by
  induction ops with
  | nil =>
    intro U hU
    exact hU
  | cons op rest ih =>
    intro U hU
    apply ih (applyLllOp op U)
    rcases det2_applyLllOp op U with hSame | hNeg
    · rw [hSame]; exact hU
    · rw [hNeg]
      rcases hU with h1 | hm1
      · right; omega
      · left; omega

/-- H-318 (Part 1): General list-induction proof that ANY sequence of LLL swap and shear
    operations preserves unimodularity `det2 = ±1` starting from `I₂` (Wave 24 `H-256`). -/
theorem lll_ops_preserve_unimodular (ops : List LllOp) :
    det2Mat (applyLllOps ops mat2Id) = 1 ∨ det2Mat (applyLllOps ops mat2Id) = -1 :=
  lll_ops_preserve_unimodular_aux ops mat2Id (Or.inl rfl)

/-- Blelloch parallel-prefix carry-lookahead operator `(g2, p2) ∘ (g1, p1) = (g2 ∨ (p2 ∧ g1), p2 ∧ p1)`. -/
def carryOp (a b : Bool × Bool) : Bool × Bool :=
  (a.1 || (a.2 && b.1), a.2 && b.2)

/-- H-318 (Part 2): Zero-axiom constructive proof that Blelloch's carry-lookahead operator is
    associative on ALL `(g, p)` pairs (enabling `O(log n)` `NC¹` parallel prefix addition,
    Wave 24 `H-262`). -/
theorem blelloch_carry_assoc (a b c : Bool × Bool) :
    carryOp a (carryOp b c) = carryOp (carryOp a b) c := by
  rcases a with ⟨g1, p1⟩
  rcases b with ⟨g2, p2⟩
  rcases c with ⟨g3, p3⟩
  cases g1 <;> cases p1 <;> cases g2 <;> cases p2 <;> cases g3 <;> cases p3 <;> rfl

/-! ### H-319: Wave 24 (`H-260`) BLR 3-Query Linearity Test Completeness & `Bent_4` Exact `120/256` Rejection -/

/-- BLR 3-query linearity acceptance predicate: `f(x ⊕ y) == f(x) ⊕ f(y)`. -/
def blrAccepts (f : Nat → Bool) (x y : Nat) : Bool :=
  f (x ^^^ y) == xor (f x) (f y)

/-- H-319 (Part 1): General constructive BLR completeness: EVERY linear Boolean function
    `f (x ^^^ y) = xor (f x) (f y)` passes the BLR 3-query test on ALL pairs `(x, y)`. -/
theorem blr_linearity_complete (f : Nat → Bool)
    (hLin : ∀ x y : Nat, f (x ^^^ y) = xor (f x) (f y)) :
    ∀ x y : Nat, blrAccepts f x y = true := by
  intro x y
  unfold blrAccepts
  rw [hLin x y]
  cases xor (f x) (f y) <;> rfl

/-- 4-bit Boolean vector representing an element of `GF(2)^4 ≅ Fin 16`. -/
abbrev Bits4 := Bool × Bool × Bool × Bool

/-- Exact componentwise XOR on `GF(2)^4`. -/
def xorBits4 (x y : Bits4) : Bits4 :=
  (xor x.1 y.1, xor x.2.1 y.2.1, xor x.2.2.1 y.2.2.1, xor x.2.2.2 y.2.2.2)

/-- 4-variable bent function `Bent_4(x) = (x₀ ∧ x₁) ⊕ (x₂ ∧ x₃)` on `GF(2)^4`. -/
def bent4 (x : Bits4) : Bool :=
  xor (x.1 && x.2.1) (x.2.2.1 && x.2.2.2)

/-- Count BLR rejections of `Bent_4` for fixed `x : Bits4` across all `16` values `y ∈ GF(2)^4`. -/
def countBent4Row (x : Bits4) : Nat :=
  let f (y : Bits4) : Nat := if (bent4 (xorBits4 x y) == xor (bent4 x) (bent4 y)) then 0 else 1
  let s1 (b0 b1 b2 : Bool) : Nat := f (b0, b1, b2, false) + f (b0, b1, b2, true)
  let s2 (b0 b1 : Bool) : Nat := s1 b0 b1 false + s1 b0 b1 true
  let s3 (b0 : Bool) : Nat := s2 b0 false + s2 b0 true
  s3 false + s3 true

/-- Count BLR rejections of `Bent_4` across all `16 × 16 = 256` pairs `(x, y) ∈ GF(2)^4 × GF(2)^4`. -/
def countBent4BlrRejects : Nat :=
  let s1 (b0 b1 b2 : Bool) : Nat :=
    countBent4Row (b0, b1, b2, false) + countBent4Row (b0, b1, b2, true)
  let s2 (b0 b1 : Bool) : Nat := s1 b0 b1 false + s1 b0 b1 true
  let s3 (b0 : Bool) : Nat := s2 b0 false + s2 b0 true
  s3 false + s3 true

/-- H-319 (Part 2): Zero-axiom (`[]`) constructive certification that `Bent_4` rejects EXACTLY `120`
    of `256` pairs `(x, y) ∈ Fin 16 × Fin 16` (`120 / 256 = 15 / 32 = 1/2 - 1/32`, Wave 24 `H-260`). -/
theorem bent4_blr_reject_eq_120 :
    countBent4BlrRejects = 120 := by
  decide

/-! ### H-320: Wave 27 (`H-289` & `H-290`) `∀∃` QBF Certificate Soundness & MaxSAT UNSAT-Core Bound -/

/-- H-320 (Part 1): General constructive soundness of a `∀x ∃y` QBF refutation witness:
    if there exists a universal counterexample `x` falsifying `φ x y` for all `y`,
    then `∀ x, ∃ y, φ x y = true` is false (ZERO axioms). -/
theorem qbf2_counterexample_sound {α β : Type} (φ : α → β → Bool)
    (hCe : ∃ x : α, ∀ y : β, φ x y = false) :
    ¬ (∀ x : α, ∃ y : β, φ x y = true) := by
  intro hAll
  rcases hCe with ⟨x, hx⟩
  rcases hAll x with ⟨y, hy⟩
  rw [hx y] at hy
  cases hy

/-- H-320 (Part 2): General constructive soundness of a finite existential Skolem strategy
    list `ys : List β` for `∀x ∃y, φ x y = true` (ZERO axioms). -/
theorem qbf2_strategy_sound {α β : Type} (φ : α → β → Bool)
    (hStrat : ∃ ys : List β, ∀ x : α, ∃ y ∈ ys, φ x y = true) :
    ∀ x : α, ∃ y : β, φ x y = true := by
  rcases hStrat with ⟨ys, hys⟩
  intro x
  rcases hys x with ⟨y, _, hy⟩
  exact ⟨y, hy⟩

/-- Count the number of clauses in `S : CNF n` satisfied by Boolean assignment `a`. -/
def countSatClauses {n : Nat} (a : Assignment n) : CNF n → Nat
  | [] => 0
  | c :: cs => (if evalClause a c then 1 else 0) + countSatClauses a cs

private theorem countSatClauses_le_length {n : Nat} (a : Assignment n) (S : CNF n) :
    countSatClauses a S ≤ S.length := by
  induction S with
  | nil => exact Nat.le_refl 0
  | cons c cs ih =>
    simp only [countSatClauses, List.length_cons]
    cases evalClause a c <;> simp <;> omega

private theorem countSatClauses_lt_of_false_mem {n : Nat} (a : Assignment n) (S : CNF n)
    (c : Clause n) (hcMem : c ∈ S) (hcFalse : evalClause a c = false) :
    countSatClauses a S + 1 ≤ S.length := by
  induction S with
  | nil => cases hcMem
  | cons c0 cs ih =>
    simp only [List.mem_cons] at hcMem
    simp only [countSatClauses, List.length_cons]
    rcases hcMem with rfl | hInTail
    · simp only [hcFalse, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      have hRest := countSatClauses_le_length a cs
      omega
    · have hTail := ih hInTail
      cases evalClause a c0 <;> simp <;> omega

private theorem exists_false_clause_of_evalCNF_false {n : Nat} (a : Assignment n) (core : CNF n)
    (hFalse : evalCNF a core = false) :
    ∃ c ∈ core, evalClause a c = false := by
  induction core with
  | nil =>
    simp [evalCNF, verifySolution] at hFalse
  | cons c cs ih =>
    simp only [evalCNF, verifySolution, List.all_cons] at hFalse
    cases hc : evalClause a c with
    | false =>
      exact ⟨c, List.mem_cons_self c cs, hc⟩
    | true =>
      simp only [hc, Bool.true_and] at hFalse
      rcases ih hFalse with ⟨c', hc'Mem, hc'False⟩
      exact ⟨c', List.mem_cons_of_mem c hc'Mem, hc'False⟩

/-- H-320 (Part 3): General constructive MaxSAT UNSAT-core upper bound (Wave 27 `H-290`):
    for ANY soft clause list `S : CNF n` containing an unsatisfiable core `core`, EVERY
    assignment `a` leaves at least one clause of `S` unsatisfied (`countSatClauses a S + 1 ≤ S.length`). -/
theorem maxsat_unsat_core_ub {n : Nat} (S core : CNF n)
    (hSub : ∀ c ∈ core, c ∈ S)
    (hUnsat : ¬ ∃ a : Assignment n, evalCNF a core = true)
    (a : Assignment n) :
    countSatClauses a S + 1 ≤ S.length := by
  cases hCore : evalCNF a core with
  | true =>
    exact False.elim (hUnsat ⟨a, hCore⟩)
  | false =>
    rcases exists_false_clause_of_evalCNF_false a core hCore with ⟨c, hcCore, hcFalse⟩
    exact countSatClauses_lt_of_false_mem a S c (hSub c hcCore) hcFalse

/-! ### H-321: Wave 28 (`H-295` & `H-299`) BGS Diagonalization Pigeonhole & Max-Cut `≥ |E|/2` Averaging -/

private theorem filter_ne_length_lt (Q : List Nat) (x : Nat) (hx : x ∈ Q) :
    (Q.filter (fun y => y != x)).length < Q.length := by
  induction Q with
  | nil => cases hx
  | cons q qs ih =>
    simp only [List.mem_cons] at hx
    simp only [List.filter_cons, List.length_cons]
    rcases hx with rfl | hTail
    · simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      have hLe : (qs.filter (fun y => y != x)).length ≤ qs.length := List.length_filter_le _ _
      omega
    · have hLt := ih hTail
      cases hNe : (q != x) <;> simp [hNe] <;> omega

/-- H-321 (Part 1): Constructive Baker-Gill-Solovay diagonalization pigeonhole (Wave 28 `H-295`):
    if an oracle machine makes fewer than `N` queries (`Q.length < N`), there always exists an
    unqueried string index `w < N` with `w ∉ Q` (enabling oracle-flipping diagonalization). -/
theorem bgs_unqueried_witness_exists (N : Nat) :
    ∀ Q : List Nat, Q.length < N → ∃ w : Nat, w < N ∧ w ∉ Q := by
  induction N with
  | zero =>
    intro Q hLt
    omega
  | succ N ih =>
    intro Q hLt
    if hMem : N ∈ Q then
      let Q' := Q.filter (fun y => y != N)
      have hLenLt : Q'.length < Q.length := filter_ne_length_lt Q N hMem
      rcases ih Q' (by omega) with ⟨w, hwLt, hwNotIn⟩
      refine ⟨w, Nat.lt_succ_of_lt hwLt, ?_⟩
      intro hwInQ
      apply hwNotIn
      dsimp only [Q']
      rw [List.mem_filter]
      refine ⟨hwInQ, ?_⟩
      exact bne_iff_ne.mpr (by omega)
    else
      exact ⟨N, Nat.lt_succ_self N, hMem⟩

/-- Number of edges in `E` crossing the Boolean cut `a : Nat → Bool`. -/
def cutSize (E : List (Nat × Nat)) (a : Nat → Bool) : Nat :=
  match E with
  | [] => 0
  | e :: es => (if a e.1 != a e.2 then 1 else 0) + cutSize es a

/-- Exact `Nat` prefix sum `∑_{k = 0}^{m - 1} f k`. -/
def sumNat4 (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => sumNat4 f k + f k

/-- Total number of cut edges summed across ALL `2^n` Boolean assignments `0 .. 2^n - 1`. -/
def sumCuts (E : List (Nat × Nat)) (n : Nat) : Nat :=
  sumNat4 (fun x => cutSize E (bitAt2 x)) (2 ^ n)

private theorem sumNat4_add_split (f : Nat → Nat) (a b : Nat) :
    sumNat4 f (a + b) = sumNat4 f a + sumNat4 (fun k => f (a + k)) b := by
  induction b with
  | zero => rfl
  | succ b ih =>
    rw [Nat.add_succ, sumNat4, ih, sumNat4, Nat.add_assoc]

private theorem sumNat4_add_fn (f g : Nat → Nat) (m : Nat) :
    sumNat4 (fun k => f k + g k) m = sumNat4 f m + sumNat4 g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumNat4, ih]
    omega

private theorem sumNat4_const (c m : Nat) :
    sumNat4 (fun _ => c) m = c * m := by
  induction m with
  | zero => simp [sumNat4]
  | succ m ih =>
    simp only [sumNat4, ih, Nat.mul_succ]

private theorem sumNat4_congr (f g : Nat → Nat) (m : Nat)
    (h : ∀ k, k < m → f k = g k) : sumNat4 f m = sumNat4 g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumNat4]
    rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h m (Nat.lt_succ_self m)]

private theorem bitAt2_self_lt (n x : Nat) (hx : x < 2 ^ n) :
    bitAt2 x n = false := by
  unfold bitAt2
  have hDiv : x / 2 ^ n = 0 := Nat.div_eq_of_lt hx
  simp [hDiv]

private theorem bitAt2_self_add (n x : Nat) (hx : x < 2 ^ n) :
    bitAt2 (2 ^ n + x) n = true := by
  unfold bitAt2
  have hPos : 0 < 2 ^ n := Nat.pow_pos (by decide : 0 < 2)
  have hDiv1 : (2 ^ n + x) / 2 ^ n = 1 + x / 2 ^ n := by
    have hComm : 2 ^ n + x = x + 2 ^ n := Nat.add_comm _ _
    rw [hComm, Nat.add_div_right x hPos, Nat.add_comm]
  have hDiv0 : x / 2 ^ n = 0 := Nat.div_eq_of_lt hx
  simp [hDiv1, hDiv0]

private theorem bitAt2_add_low (n i x : Nat) (hi : i < n) :
    bitAt2 (2 ^ n + x) i = bitAt2 x i := by
  unfold bitAt2
  have hPow : 2 ^ n = 2 ^ i * (2 * 2 ^ (n - i - 1)) := by
    have h1 : 2 ^ i * (2 * 2 ^ (n - i - 1)) = 2 ^ (i + (1 + (n - i - 1))) := by
      rw [Nat.pow_add, Nat.pow_add, Nat.pow_one]
    rw [h1]
    congr 1
    omega
  have hPos : 0 < 2 ^ i := Nat.pow_pos (by decide : 0 < 2)
  have hDiv : (2 ^ n + x) / 2 ^ i = 2 * 2 ^ (n - i - 1) + x / 2 ^ i := by
    rw [hPow, Nat.mul_add_div hPos]
  rw [hDiv, Nat.mul_add_mod]

private theorem single_edge_cut_sum (n : Nat) :
    ∀ u v : Nat, u < n → v < n → u ≠ v →
      2 * sumNat4 (fun x => if bitAt2 x u != bitAt2 x v then 1 else 0) (2 ^ n) = 2 ^ n := by
  induction n with
  | zero =>
    intro u _ hu
    omega
  | succ n ih =>
    intro u v hu hv huv
    have hPow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by
      rw [Nat.pow_succ, Nat.mul_two]
    rw [hPow, sumNat4_add_split]
    if huEq : u = n then
      subst huEq
      have hvLt : v < u := by omega
      have hPair :
          sumNat4 (fun x => if bitAt2 x u != bitAt2 x v then 1 else 0) (2 ^ u) +
          sumNat4 (fun x => if bitAt2 (2 ^ u + x) u != bitAt2 (2 ^ u + x) v then 1 else 0) (2 ^ u) =
          sumNat4 (fun _ => 1) (2 ^ u) := by
        rw [← sumNat4_add_fn]
        apply sumNat4_congr
        intro x hx
        rw [bitAt2_self_lt u x hx, bitAt2_self_add u x hx, bitAt2_add_low u v x hvLt]
        cases bitAt2 x v <;> rfl
      rw [hPair, sumNat4_const]
      omega
    else if hvEq : v = n then
      subst hvEq
      have huLt : u < v := by omega
      have hPair :
          sumNat4 (fun x => if bitAt2 x u != bitAt2 x v then 1 else 0) (2 ^ v) +
          sumNat4 (fun x => if bitAt2 (2 ^ v + x) u != bitAt2 (2 ^ v + x) v then 1 else 0) (2 ^ v) =
          sumNat4 (fun _ => 1) (2 ^ v) := by
        rw [← sumNat4_add_fn]
        apply sumNat4_congr
        intro x hx
        rw [bitAt2_self_lt v x hx, bitAt2_self_add v x hx, bitAt2_add_low v u x huLt]
        cases bitAt2 x u <;> rfl
      rw [hPair, sumNat4_const]
      omega
    else
      have huLt : u < n := by omega
      have hvLt : v < n := by omega
      have hUpper :
          sumNat4 (fun x => if bitAt2 (2 ^ n + x) u != bitAt2 (2 ^ n + x) v then 1 else 0) (2 ^ n) =
          sumNat4 (fun x => if bitAt2 x u != bitAt2 x v then 1 else 0) (2 ^ n) := by
        apply sumNat4_congr
        intro x _
        rw [bitAt2_add_low n u x huLt, bitAt2_add_low n v x hvLt]
      rw [hUpper]
      have hIH := ih u v huLt hvLt huv
      omega

/-- H-321 (Part 2a): Exact constructive averaging identity `2 * sumCuts E n = E.length * 2 ^ n`
    for ANY `n : Nat` and ANY loopless edge list `E`. -/
theorem sumCuts_double_eq (n : Nat) (E : List (Nat × Nat))
    (hLoopless : ∀ e ∈ E, e.1 < n ∧ e.2 < n ∧ e.1 ≠ e.2) :
    2 * sumCuts E n = E.length * 2 ^ n := by
  induction E with
  | nil =>
    unfold sumCuts cutSize
    rw [sumNat4_const]
    simp
  | cons e es ih =>
    have he := hLoopless e (List.mem_cons_self e es)
    have hes := ih (fun e' he' => hLoopless e' (List.mem_cons_of_mem e he'))
    have hSplit :
        sumCuts (e :: es) n =
          sumNat4 (fun x => if bitAt2 x e.1 != bitAt2 x e.2 then 1 else 0) (2 ^ n) + sumCuts es n := by
      unfold sumCuts
      simp only [cutSize]
      exact sumNat4_add_fn _ _ (2 ^ n)
    have hEdge := single_edge_cut_sum n e.1 e.2 he.1 he.2.1 he.2.2
    rw [hSplit, List.length_cons, Nat.add_mul, Nat.one_mul, Nat.mul_add, hEdge, hes]
    omega

private theorem exists_ge_of_double_sumNat4_ge (f : Nat → Nat) (k : Nat) :
    ∀ m : Nat, 0 < m → 2 * sumNat4 f m ≥ k * m → ∃ x : Nat, x < m ∧ 2 * f x ≥ k := by
  intro m
  induction m with
  | zero =>
    intro h0
    omega
  | succ m ih =>
    intro _ hSum
    simp only [sumNat4] at hSum
    if hLast : 2 * f m ≥ k then
      exact ⟨m, Nat.lt_succ_self m, hLast⟩
    else
      cases m with
      | zero =>
        simp [sumNat4] at hSum
        omega
      | succ m' =>
        have hSub : 2 * sumNat4 f (m' + 1) ≥ k * (m' + 1) := by
          rw [Nat.mul_succ] at hSum
          omega
        rcases ih (Nat.succ_pos m') hSub with ⟨x, hxLt, hxGe⟩
        exact ⟨x, Nat.lt_succ_of_lt hxLt, hxGe⟩

/-- H-321 (Part 2b): Constructive Max-Cut `≥ |E|/2` probabilistic-method averaging theorem
    (Wave 28 `H-299`): for ANY `n : Nat` and ANY loopless graph `E`, there exists a cut
    `a : Nat → Bool` with `2 * cutSize E a ≥ E.length`. -/
theorem exists_cut_ge_half_edges (n : Nat) (E : List (Nat × Nat))
    (hLoopless : ∀ e ∈ E, e.1 < n ∧ e.2 < n ∧ e.1 ≠ e.2) :
    ∃ a : Nat → Bool, 2 * cutSize E a ≥ E.length := by
  have hAvg := sumCuts_double_eq n E hLoopless
  have hPos : 0 < 2 ^ n := Nat.pow_pos (by decide : 0 < 2)
  rcases exists_ge_of_double_sumNat4_ge (fun x => cutSize E (bitAt2 x)) E.length (2 ^ n) hPos
      (by unfold sumCuts at hAvg; omega) with ⟨x, _, hxGe⟩
  exact ⟨bitAt2 x, hxGe⟩

/-! ### H-322: Live Kernel Certifications — 16D Sedenion Zero-Divisor, `Tseitin(K_4)`, & `Bit-PHP(2)` -/

/-- Complex integer pair `(a, b) = a + b·i` (Cayley-Dickson Level 1). -/
abbrev CD2 := Int × Int
/-- Quaternion pair of `CD2` (Cayley-Dickson Level 2). -/
abbrev CD4 := CD2 × CD2
/-- Octonion pair of `CD4` (Cayley-Dickson Level 3). -/
abbrev CD8 := CD4 × CD4
/-- 16-dimensional Sedenion pair of `CD8` (Cayley-Dickson Level 4). -/
abbrev Sedenion := CD8 × CD8

/-- Level-1 (`C`) Cayley-Dickson operations matching `(p, q) * (r, s) = (pr - conj(s)q, sp + q conj(r))`. -/
def cd2Zero : CD2 := (0, 0)
def cd2Add (x y : CD2) : CD2 := (x.1 + y.1, x.2 + y.2)
def cd2Sub (x y : CD2) : CD2 := (x.1 - y.1, x.2 - y.2)
def cd2Neg (x : CD2) : CD2 := (-x.1, -x.2)
def cd2Conj (x : CD2) : CD2 := (x.1, -x.2)
def cd2Mul (x y : CD2) : CD2 := (x.1 * y.1 - y.2 * x.2, y.2 * x.1 + x.2 * y.1)

/-- Level-2 (`H`) Cayley-Dickson doubling. -/
def cd4Zero : CD4 := (cd2Zero, cd2Zero)
def cd4Add (x y : CD4) : CD4 := (cd2Add x.1 y.1, cd2Add x.2 y.2)
def cd4Sub (x y : CD4) : CD4 := (cd2Sub x.1 y.1, cd2Sub x.2 y.2)
def cd4Neg (x : CD4) : CD4 := (cd2Neg x.1, cd2Neg x.2)
def cd4Conj (x : CD4) : CD4 := (cd2Conj x.1, cd2Neg x.2)
def cd4Mul (x y : CD4) : CD4 :=
  (cd2Sub (cd2Mul x.1 y.1) (cd2Mul (cd2Conj y.2) x.2),
   cd2Add (cd2Mul y.2 x.1) (cd2Mul x.2 (cd2Conj y.1)))

/-- Level-3 (`O`) Cayley-Dickson doubling. -/
def cd8Zero : CD8 := (cd4Zero, cd4Zero)
def cd8Add (x y : CD8) : CD8 := (cd4Add x.1 y.1, cd4Add x.2 y.2)
def cd8Sub (x y : CD8) : CD8 := (cd4Sub x.1 y.1, cd4Sub x.2 y.2)
def cd8Neg (x : CD8) : CD8 := (cd4Neg x.1, cd4Neg x.2)
def cd8Conj (x : CD8) : CD8 := (cd4Conj x.1, cd4Neg x.2)
def cd8Mul (x y : CD8) : CD8 :=
  (cd4Sub (cd4Mul x.1 y.1) (cd4Mul (cd4Conj y.2) x.2),
   cd4Add (cd4Mul y.2 x.1) (cd4Mul x.2 (cd4Conj y.1)))

/-- Level-4 (`S`, 16D Sedenions) Cayley-Dickson doubling (exact match with Wave 26 `H-280`). -/
def sedZero : Sedenion := (cd8Zero, cd8Zero)
def sedAdd (x y : Sedenion) : Sedenion := (cd8Add x.1 y.1, cd8Add x.2 y.2)
def sedSub (x y : Sedenion) : Sedenion := (cd8Sub x.1 y.1, cd8Sub x.2 y.2)
def sedMul (x y : Sedenion) : Sedenion :=
  (cd8Sub (cd8Mul x.1 y.1) (cd8Mul (cd8Conj y.2) x.2),
   cd8Add (cd8Mul y.2 x.1) (cd8Mul x.2 (cd8Conj y.1)))

/-- Canonical basis vector `e_i` (`i ∈ 0..15`) in the 16-dimensional Sedenion algebra `S`. -/
def sedBasis (i : Nat) : Sedenion :=
  let b2 (k : Nat) : CD2 := if k == 0 then (1, 0) else (0, 1)
  let b4 (k : Nat) : CD4 := if k < 2 then (b2 k, cd2Zero) else (cd2Zero, b2 (k - 2))
  let b8 (k : Nat) : CD8 := if k < 4 then (b4 k, cd4Zero) else (cd4Zero, b4 (k - 4))
  if i < 8 then (b8 i, cd8Zero) else (cd8Zero, b8 (i - 8))

/-- Left Sedenion zero-divisor `e₃ + e₁₀` from Wave 26 (`H-280`). -/
def sedA : Sedenion := sedAdd (sedBasis 3) (sedBasis 10)

/-- Right Sedenion zero-divisor `e₆ - e₁₅` from Wave 26 (`H-280`). -/
def sedB : Sedenion := sedSub (sedBasis 6) (sedBasis 15)

/-- H-322 (Part 1): Live zero-axiom kernel certification of Wave 26 (`H-280`)'s explicit
    16-dimensional Cayley-Dickson Sedenion zero-divisor `(e₃ + e₁₀) · (e₆ - e₁₅) = 0`. -/
theorem sedenion_zero_divisor :
    sedMul sedA sedB = sedZero ∧ sedA ≠ sedZero ∧ sedB ≠ sedZero := by
  refine ⟨rfl, ?_, ?_⟩
  · intro h
    have hc : sedA.1.1.2.2 = sedZero.1.1.2.2 := congrArg (fun s : Sedenion => s.1.1.2.2) h
    cases hc
  · intro h
    have hc : sedB.1.2.2.1 = sedZero.1.2.2.1 := congrArg (fun s : Sedenion => s.1.2.2.1) h
    cases hc

/-- `Tseitin(K_4)` unsatisfiable odd-charge parity CNF on `K_4` (6 edge variables, 16 clauses). -/
def tseitinK4CNF : CNF 6 :=
  [ [(0, true), (1, true), (2, true)],
    [(0, true), (1, false), (2, false)],
    [(0, false), (1, true), (2, false)],
    [(0, false), (1, false), (2, true)],
    [(0, true), (3, true), (4, false)],
    [(0, true), (3, false), (4, true)],
    [(0, false), (3, true), (4, true)],
    [(0, false), (3, false), (4, false)],
    [(1, true), (3, true), (5, false)],
    [(1, true), (3, false), (5, true)],
    [(1, false), (3, true), (5, true)],
    [(1, false), (3, false), (5, false)],
    [(2, true), (4, true), (5, false)],
    [(2, true), (4, false), (5, true)],
    [(2, false), (4, true), (5, true)],
    [(2, false), (4, false), (5, false)] ]

/-- Exact 32-step backward-BFS trimmed reverse-indexed Resolution refutation for `Tseitin(K_4)`
    generated by `c_cdcl.c`. -/
def tseitinK4RevTrace : List (RevResStep 6) :=
  [ ⟨(5, false), 4, 1, [(1, false), (2, false), (3, false), (4, true)]⟩,
    ⟨(4, false), 9, 0, [(0, false), (1, false), (2, false), (3, false)]⟩,
    ⟨(5, true), 7, 2, [(1, false), (2, false), (3, true), (4, false)]⟩,
    ⟨(4, true), 12, 0, [(0, false), (1, false), (2, false), (3, true)]⟩,
    ⟨(3, false), 2, 0, [(0, false), (1, false), (2, false)]⟩,
    ⟨(2, true), 17, 0, [(0, false), (1, false)]⟩,
    ⟨(5, false), 13, 8, [(1, true), (2, true), (3, true), (4, false)]⟩,
    ⟨(4, true), 16, 0, [(0, false), (1, true), (2, true), (3, true)]⟩,
    ⟨(5, true), 14, 11, [(1, true), (2, true), (3, false), (4, true)]⟩,
    ⟨(4, false), 17, 0, [(0, false), (1, true), (2, true), (3, false)]⟩,
    ⟨(3, true), 2, 0, [(0, false), (1, true), (2, true)]⟩,
    ⟨(2, false), 24, 0, [(0, false), (1, true)]⟩,
    ⟨(1, false), 6, 0, [(0, false)]⟩,
    ⟨(5, true), 19, 13, [(1, true), (2, false), (3, false), (4, false)]⟩,
    ⟨(2, true), 29, 0, [(0, true), (1, true), (3, false), (4, false)]⟩,
    ⟨(0, false), 2, 0, [(1, true), (3, false), (4, false)]⟩,
    ⟨(5, false), 20, 18, [(1, false), (2, true), (3, false), (4, false)]⟩,
    ⟨(2, false), 31, 0, [(0, true), (1, false), (3, false), (4, false)]⟩,
    ⟨(1, true), 2, 0, [(0, true), (3, false), (4, false)]⟩,
    ⟨(4, true), 29, 0, [(0, true), (3, false)]⟩,
    ⟨(0, false), 7, 0, [(3, false)]⟩,
    ⟨(5, true), 26, 24, [(1, false), (2, true), (3, true), (4, true)]⟩,
    ⟨(2, false), 36, 0, [(0, true), (1, false), (3, true), (4, true)]⟩,
    ⟨(4, false), 34, 0, [(0, true), (1, false), (3, true)]⟩,
    ⟨(3, false), 3, 0, [(0, true), (1, false)]⟩,
    ⟨(0, false), 12, 0, [(1, false)]⟩,
    ⟨(5, false), 33, 27, [(1, true), (2, false), (3, true), (4, true)]⟩,
    ⟨(2, true), 42, 0, [(0, true), (1, true), (3, true), (4, true)]⟩,
    ⟨(1, false), 2, 0, [(0, true), (3, true), (4, true)]⟩,
    ⟨(4, false), 40, 0, [(0, true), (3, true)]⟩,
    ⟨(3, false), 9, 0, [(0, true)]⟩,
    ⟨(0, false), 18, 0, []⟩ ]

/-- H-322 (Part 2): Live Lean 4.14.0 kernel UNSAT certification of `Tseitin(K_4)` (6 vars,
    16 clauses, 32 trimmed `c_cdcl` steps) via `checkRevTrace_sound` + `by decide`. -/
theorem tseitin_k4_unsat : ¬ Satisfiable tseitinK4CNF :=
  checkRevTrace_sound tseitinK4CNF tseitinK4RevTrace (by decide)

/-- `Bit-PHP(2)` binary pigeonhole CNF (5 pigeons into 4 holes = 10 vars, 40 clauses). -/
def bitPhp2CNF : CNF 10 :=
  [ [(0, true), (1, true), (2, true), (3, true)],
    [(0, false), (1, true), (2, false), (3, true)],
    [(0, true), (1, false), (2, true), (3, false)],
    [(0, false), (1, false), (2, false), (3, false)],
    [(0, true), (1, true), (4, true), (5, true)],
    [(0, false), (1, true), (4, false), (5, true)],
    [(0, true), (1, false), (4, true), (5, false)],
    [(0, false), (1, false), (4, false), (5, false)],
    [(0, true), (1, true), (6, true), (7, true)],
    [(0, false), (1, true), (6, false), (7, true)],
    [(0, true), (1, false), (6, true), (7, false)],
    [(0, false), (1, false), (6, false), (7, false)],
    [(0, true), (1, true), (8, true), (9, true)],
    [(0, false), (1, true), (8, false), (9, true)],
    [(0, true), (1, false), (8, true), (9, false)],
    [(0, false), (1, false), (8, false), (9, false)],
    [(2, true), (3, true), (4, true), (5, true)],
    [(2, false), (3, true), (4, false), (5, true)],
    [(2, true), (3, false), (4, true), (5, false)],
    [(2, false), (3, false), (4, false), (5, false)],
    [(2, true), (3, true), (6, true), (7, true)],
    [(2, false), (3, true), (6, false), (7, true)],
    [(2, true), (3, false), (6, true), (7, false)],
    [(2, false), (3, false), (6, false), (7, false)],
    [(2, true), (3, true), (8, true), (9, true)],
    [(2, false), (3, true), (8, false), (9, true)],
    [(2, true), (3, false), (8, true), (9, false)],
    [(2, false), (3, false), (8, false), (9, false)],
    [(4, true), (5, true), (6, true), (7, true)],
    [(4, false), (5, true), (6, false), (7, true)],
    [(4, true), (5, false), (6, true), (7, false)],
    [(4, false), (5, false), (6, false), (7, false)],
    [(4, true), (5, true), (8, true), (9, true)],
    [(4, false), (5, true), (8, false), (9, true)],
    [(4, true), (5, false), (8, true), (9, false)],
    [(4, false), (5, false), (8, false), (9, false)],
    [(6, true), (7, true), (8, true), (9, true)],
    [(6, false), (7, true), (8, false), (9, true)],
    [(6, true), (7, false), (8, true), (9, false)],
    [(6, false), (7, false), (8, false), (9, false)] ]

private def bitPhp2Db0 : CNF 10 := bitPhp2CNF.reverse

private def bitPhp2Tr0 : List (RevResStep 10) :=
  [ ⟨(5, false), 32, 22, [(0, false), (1, false), (2, false), (3, true), (4, false)]⟩,
    ⟨(7, false), 29, 19, [(0, false), (1, false), (2, false), (3, true), (6, false)]⟩,
    ⟨(9, false), 26, 16, [(0, false), (1, false), (2, false), (3, true), (8, false)]⟩,
    ⟨(7, true), 6, 12, [(4, true), (5, false), (6, true), (8, true), (9, true)]⟩,
    ⟨(5, true), 11, 0, [(4, true), (6, true), (8, true), (9, true)]⟩,
    ⟨(7, false), 6, 16, [(4, true), (5, true), (6, true), (8, true), (9, false)]⟩,
    ⟨(5, false), 11, 0, [(4, true), (6, true), (8, true), (9, false)]⟩,
    ⟨(9, true), 2, 0, [(4, true), (6, true), (8, true)]⟩,
    ⟨(8, false), 5, 0, [(0, false), (1, false), (2, false), (3, true), (4, true), (6, true)]⟩,
    ⟨(6, false), 7, 0, [(0, false), (1, false), (2, false), (3, true), (4, true)]⟩,
    ⟨(4, false), 9, 0, [(0, false), (1, false), (2, false), (3, true)]⟩,
    ⟨(3, false), 47, 0, [(0, false), (1, false), (2, false)]⟩,
    ⟨(3, false), 25, 31, [(2, true), (6, true), (7, true), (8, true), (9, false)]⟩,
    ⟨(7, false), 14, 0, [(2, true), (6, true), (8, true), (9, false)]⟩,
    ⟨(3, true), 29, 31, [(2, true), (6, true), (7, false), (8, true), (9, true)]⟩,
    ⟨(7, true), 18, 0, [(2, true), (6, true), (8, true), (9, true)]⟩,
    ⟨(9, false), 2, 0, [(2, true), (6, true), (8, true)]⟩,
    ⟨(5, false), 49, 27, [(0, false), (1, false), (4, false), (6, false), (7, true)]⟩,
    ⟨(5, true), 25, 39, [(2, true), (3, false), (4, true), (8, true), (9, true)]⟩,
    ⟨(3, true), 34, 0, [(2, true), (4, true), (8, true), (9, true)]⟩,
    ⟨(3, false), 33, 43, [(2, true), (4, true), (5, true), (8, true), (9, false)]⟩,
    ⟨(5, false), 26, 0, [(2, true), (4, true), (8, true), (9, false)]⟩,
    ⟨(9, true), 2, 0, [(2, true), (4, true), (8, true)]⟩,
    ⟨(4, false), 5, 0, [(0, false), (1, false), (2, true), (6, false), (7, true), (8, true)]⟩,
    ⟨(7, false), 52, 0, [(0, false), (1, false), (2, true), (6, false), (8, true)]⟩ ]
private def bitPhp2Db1 : CNF 10 :=
  [ [(0, false), (1, false), (2, true), (6, false), (8, true)],
    [(0, false), (1, false), (2, true), (6, false), (7, true), (8, true)],
    [(2, true), (4, true), (8, true)],
    [(2, true), (4, true), (8, true), (9, false)],
    [(2, true), (4, true), (5, true), (8, true), (9, false)],
    [(2, true), (4, true), (8, true), (9, true)],
    [(2, true), (3, false), (4, true), (8, true), (9, true)],
    [(0, false), (1, false), (4, false), (6, false), (7, true)],
    [(2, true), (6, true), (8, true)],
    [(2, true), (6, true), (8, true), (9, true)],
    [(2, true), (6, true), (7, false), (8, true), (9, true)],
    [(2, true), (6, true), (8, true), (9, false)],
    [(2, true), (6, true), (7, true), (8, true), (9, false)],
    [(0, false), (1, false), (2, false)],
    [(0, false), (1, false), (2, false), (3, true)],
    [(0, false), (1, false), (2, false), (3, true), (4, true)],
    [(0, false), (1, false), (2, false), (3, true), (4, true), (6, true)],
    [(4, true), (6, true), (8, true)],
    [(4, true), (6, true), (8, true), (9, false)],
    [(4, true), (5, true), (6, true), (8, true), (9, false)],
    [(4, true), (6, true), (8, true), (9, true)],
    [(4, true), (5, false), (6, true), (8, true), (9, true)],
    [(0, false), (1, false), (2, false), (3, true), (8, false)],
    [(0, false), (1, false), (2, false), (3, true), (6, false)],
    [(0, false), (1, false), (2, false), (3, true), (4, false)] ] ++ bitPhp2Db0
private theorem bitPhp2_step0_ok : checkRevPrefix bitPhp2Db0 bitPhp2Tr0 = true := by decide
private theorem bitPhp2_db1_eq : applyRevPrefix bitPhp2Db0 bitPhp2Tr0 = bitPhp2Db1 := rfl

private def bitPhp2Tr1 : List (RevResStep 10) :=
  [ ⟨(6, true), 8, 0, [(0, false), (1, false), (2, true), (8, true)]⟩,
    ⟨(7, false), 54, 28, [(0, false), (1, false), (6, false), (8, false), (9, true)]⟩,
    ⟨(5, true), 38, 48, [(2, true), (3, false), (4, true), (6, true), (7, true)]⟩,
    ⟨(3, true), 47, 0, [(2, true), (4, true), (6, true), (7, true)]⟩,
    ⟨(3, false), 46, 52, [(2, true), (4, true), (5, true), (6, true), (7, false)]⟩,
    ⟨(5, false), 39, 0, [(2, true), (4, true), (6, true), (7, false)]⟩,
    ⟨(7, true), 2, 0, [(2, true), (4, true), (6, true)]⟩,
    ⟨(5, false), 64, 38, [(0, false), (1, false), (4, false), (8, false), (9, true)]⟩,
    ⟨(4, true), 1, 0, [(0, false), (1, false), (2, true), (6, true), (8, false), (9, true)]⟩,
    ⟨(6, false), 7, 0, [(0, false), (1, false), (2, true), (8, false), (9, true)]⟩,
    ⟨(9, false), 59, 0, [(0, false), (1, false), (2, true), (8, false)]⟩,
    ⟨(8, true), 10, 0, [(0, false), (1, false), (2, true)]⟩,
    ⟨(2, false), 25, 0, [(0, false), (1, false)]⟩,
    ⟨(9, true), 64, 42, [(0, false), (1, true), (4, false), (5, false), (8, false)]⟩,
    ⟨(3, true), 77, 59, [(0, false), (1, true), (2, false), (4, false), (5, false)]⟩,
    ⟨(2, true), 23, 0, [(0, false), (1, true), (4, false), (5, false), (6, true), (8, true)]⟩,
    ⟨(8, false), 2, 0, [(0, false), (1, true), (4, false), (5, false), (6, true)]⟩,
    ⟨(5, true), 76, 0, [(0, false), (1, true), (4, false), (6, true)]⟩,
    ⟨(3, true), 81, 55, [(0, false), (1, true), (2, false), (8, false), (9, false)]⟩,
    ⟨(9, true), 70, 0, [(0, false), (1, true), (2, false), (8, false)]⟩,
    ⟨(2, true), 13, 0, [(0, false), (1, true), (4, true), (6, true), (8, false)]⟩,
    ⟨(8, true), 38, 0, [(0, false), (1, true), (4, true), (6, true)]⟩,
    ⟨(4, false), 4, 0, [(0, false), (1, true), (6, true)]⟩,
    ⟨(9, true), 74, 48, [(0, false), (1, true), (6, false), (7, false), (8, false)]⟩,
    ⟨(3, true), 87, 65, [(0, false), (1, true), (2, false), (6, false), (7, false)]⟩ ]
private def bitPhp2Db2 : CNF 10 :=
  [ [(0, false), (1, true), (2, false), (6, false), (7, false)],
    [(0, false), (1, true), (6, false), (7, false), (8, false)],
    [(0, false), (1, true), (6, true)],
    [(0, false), (1, true), (4, true), (6, true)],
    [(0, false), (1, true), (4, true), (6, true), (8, false)],
    [(0, false), (1, true), (2, false), (8, false)],
    [(0, false), (1, true), (2, false), (8, false), (9, false)],
    [(0, false), (1, true), (4, false), (6, true)],
    [(0, false), (1, true), (4, false), (5, false), (6, true)],
    [(0, false), (1, true), (4, false), (5, false), (6, true), (8, true)],
    [(0, false), (1, true), (2, false), (4, false), (5, false)],
    [(0, false), (1, true), (4, false), (5, false), (8, false)],
    [(0, false), (1, false)],
    [(0, false), (1, false), (2, true)],
    [(0, false), (1, false), (2, true), (8, false)],
    [(0, false), (1, false), (2, true), (8, false), (9, true)],
    [(0, false), (1, false), (2, true), (6, true), (8, false), (9, true)],
    [(0, false), (1, false), (4, false), (8, false), (9, true)],
    [(2, true), (4, true), (6, true)],
    [(2, true), (4, true), (6, true), (7, false)],
    [(2, true), (4, true), (5, true), (6, true), (7, false)],
    [(2, true), (4, true), (6, true), (7, true)],
    [(2, true), (3, false), (4, true), (6, true), (7, true)],
    [(0, false), (1, false), (6, false), (8, false), (9, true)],
    [(0, false), (1, false), (2, true), (8, true)] ] ++ bitPhp2Db1
private theorem bitPhp2_step1_ok : checkRevPrefix bitPhp2Db1 bitPhp2Tr1 = true := by decide
private theorem bitPhp2_db2_eq : applyRevPrefix bitPhp2Db1 bitPhp2Tr1 = bitPhp2Db2 := rfl

private def bitPhp2Tr2 : List (RevResStep 10) :=
  [ ⟨(5, true), 84, 58, [(0, false), (1, true), (4, false), (6, false), (7, false)]⟩,
    ⟨(4, true), 28, 0, [(0, false), (1, true), (2, true), (6, false), (7, false), (8, true)]⟩,
    ⟨(2, false), 2, 0, [(0, false), (1, true), (6, false), (7, false), (8, true)]⟩,
    ⟨(8, false), 4, 0, [(0, false), (1, true), (6, false), (7, false)]⟩,
    ⟨(7, true), 84, 0, [(0, false), (1, true), (6, false)]⟩,
    ⟨(6, true), 7, 0, [(0, false), (1, true)]⟩,
    ⟨(1, false), 18, 0, [(0, false)]⟩,
    ⟨(9, true), 84, 70, [(0, true), (1, true), (2, true), (3, false), (8, true)]⟩,
    ⟨(3, true), 97, 0, [(0, true), (1, true), (2, true), (8, true)]⟩,
    ⟨(0, false), 2, 0, [(1, true), (2, true), (8, true)]⟩,
    ⟨(9, false), 85, 75, [(0, true), (1, false), (2, true), (3, true), (8, true)]⟩,
    ⟨(3, false), 98, 0, [(0, true), (1, false), (2, true), (8, true)]⟩,
    ⟨(1, true), 2, 0, [(0, true), (2, true), (8, true)]⟩,
    ⟨(0, false), 6, 0, [(2, true), (8, true)]⟩,
    ⟨(7, true), 82, 72, [(2, false), (3, true), (4, false), (5, false), (6, false)]⟩,
    ⟨(5, true), 87, 0, [(2, false), (3, true), (4, false), (6, false)]⟩,
    ⟨(7, false), 82, 76, [(2, false), (3, false), (4, false), (5, true), (6, false)]⟩,
    ⟨(5, false), 87, 0, [(2, false), (3, false), (4, false), (6, false)]⟩,
    ⟨(3, true), 2, 0, [(2, false), (4, false), (6, false)]⟩,
    ⟨(7, false), 98, 72, [(0, true), (1, false), (6, true), (8, true), (9, true)]⟩,
    ⟨(0, false), 13, 0, [(1, false), (6, true), (8, true), (9, true)]⟩,
    ⟨(5, false), 104, 78, [(0, true), (1, false), (4, true), (8, true), (9, true)]⟩,
    ⟨(4, false), 3, 0, [(0, true), (1, false), (2, false), (6, false), (8, true), (9, true)]⟩,
    ⟨(6, true), 2, 0, [(0, true), (1, false), (2, false), (8, true), (9, true)]⟩,
    ⟨(9, false), 99, 0, [(0, true), (1, false), (2, false), (8, true)]⟩ ]
private def bitPhp2Db3 : CNF 10 :=
  [ [(0, true), (1, false), (2, false), (8, true)],
    [(0, true), (1, false), (2, false), (8, true), (9, true)],
    [(0, true), (1, false), (2, false), (6, false), (8, true), (9, true)],
    [(0, true), (1, false), (4, true), (8, true), (9, true)],
    [(1, false), (6, true), (8, true), (9, true)],
    [(0, true), (1, false), (6, true), (8, true), (9, true)],
    [(2, false), (4, false), (6, false)],
    [(2, false), (3, false), (4, false), (6, false)],
    [(2, false), (3, false), (4, false), (5, true), (6, false)],
    [(2, false), (3, true), (4, false), (6, false)],
    [(2, false), (3, true), (4, false), (5, false), (6, false)],
    [(2, true), (8, true)],
    [(0, true), (2, true), (8, true)],
    [(0, true), (1, false), (2, true), (8, true)],
    [(0, true), (1, false), (2, true), (3, true), (8, true)],
    [(1, true), (2, true), (8, true)],
    [(0, true), (1, true), (2, true), (8, true)],
    [(0, true), (1, true), (2, true), (3, false), (8, true)],
    [(0, false)],
    [(0, false), (1, true)],
    [(0, false), (1, true), (6, false)],
    [(0, false), (1, true), (6, false), (7, false)],
    [(0, false), (1, true), (6, false), (7, false), (8, true)],
    [(0, false), (1, true), (2, true), (6, false), (7, false), (8, true)],
    [(0, false), (1, true), (4, false), (6, false), (7, false)] ] ++ bitPhp2Db2
private theorem bitPhp2_step2_ok : checkRevPrefix bitPhp2Db2 bitPhp2Tr2 = true := by decide
private theorem bitPhp2_db3_eq : applyRevPrefix bitPhp2Db2 bitPhp2Tr2 = bitPhp2Db3 := rfl

private def bitPhp2Tr3 : List (RevResStep 10) :=
  [ ⟨(0, false), 18, 0, [(1, false), (2, false), (8, true)]⟩,
    ⟨(5, true), 111, 81, [(0, true), (1, true), (4, true), (8, true), (9, false)]⟩,
    ⟨(0, false), 20, 0, [(1, true), (4, true), (8, true), (9, false)]⟩,
    ⟨(7, false), 79, 109, [(0, true), (1, true), (6, true), (8, true), (9, false)]⟩,
    ⟨(6, false), 10, 0, [(0, true), (1, true), (2, false), (4, false), (8, true), (9, false)]⟩,
    ⟨(4, true), 2, 0, [(0, true), (1, true), (2, false), (8, true), (9, false)]⟩,
    ⟨(9, true), 108, 0, [(0, true), (1, true), (2, false), (8, true)]⟩,
    ⟨(1, false), 6, 0, [(0, true), (2, false), (8, true)]⟩,
    ⟨(2, true), 19, 0, [(0, true), (8, true)]⟩,
    ⟨(0, false), 27, 0, [(8, true)]⟩,
    ⟨(3, false), 97, 107, [(2, false), (4, false), (5, true), (8, false), (9, false)]⟩,
    ⟨(5, false), 90, 0, [(2, false), (4, false), (8, false), (9, false)]⟩,
    ⟨(8, true), 2, 0, [(2, false), (4, false), (9, false)]⟩,
    ⟨(5, true), 94, 108, [(2, false), (3, false), (4, false), (8, false), (9, true)]⟩,
    ⟨(3, true), 103, 0, [(2, false), (4, false), (8, false), (9, true)]⟩,
    ⟨(9, false), 2, 0, [(2, false), (4, false), (8, false)]⟩,
    ⟨(8, true), 6, 0, [(2, false), (4, false)]⟩,
    ⟨(5, true), 127, 101, [(0, true), (1, true), (4, true), (6, true), (7, false)]⟩,
    ⟨(7, true), 124, 0, [(0, true), (1, true), (4, true), (6, true)]⟩,
    ⟨(0, false), 37, 0, [(1, true), (4, true), (6, true)]⟩,
    ⟨(7, false), 124, 106, [(0, true), (1, false), (4, true), (5, true), (6, true)]⟩,
    ⟨(5, false), 129, 0, [(0, true), (1, false), (4, true), (6, true)]⟩,
    ⟨(1, true), 2, 0, [(0, true), (4, true), (6, true)]⟩,
    ⟨(0, false), 41, 0, [(4, true), (6, true)]⟩,
    ⟨(7, true), 101, 115, [(2, false), (3, false), (6, false), (8, false), (9, true)]⟩ ]
private def bitPhp2Db4 : CNF 10 :=
  [ [(2, false), (3, false), (6, false), (8, false), (9, true)],
    [(4, true), (6, true)],
    [(0, true), (4, true), (6, true)],
    [(0, true), (1, false), (4, true), (6, true)],
    [(0, true), (1, false), (4, true), (5, true), (6, true)],
    [(1, true), (4, true), (6, true)],
    [(0, true), (1, true), (4, true), (6, true)],
    [(0, true), (1, true), (4, true), (6, true), (7, false)],
    [(2, false), (4, false)],
    [(2, false), (4, false), (8, false)],
    [(2, false), (4, false), (8, false), (9, true)],
    [(2, false), (3, false), (4, false), (8, false), (9, true)],
    [(2, false), (4, false), (9, false)],
    [(2, false), (4, false), (8, false), (9, false)],
    [(2, false), (4, false), (5, true), (8, false), (9, false)],
    [(8, true)],
    [(0, true), (8, true)],
    [(0, true), (2, false), (8, true)],
    [(0, true), (1, true), (2, false), (8, true)],
    [(0, true), (1, true), (2, false), (8, true), (9, false)],
    [(0, true), (1, true), (2, false), (4, false), (8, true), (9, false)],
    [(0, true), (1, true), (6, true), (8, true), (9, false)],
    [(1, true), (4, true), (8, true), (9, false)],
    [(0, true), (1, true), (4, true), (8, true), (9, false)],
    [(1, false), (2, false), (8, true)] ] ++ bitPhp2Db3
private theorem bitPhp2_step3_ok : checkRevPrefix bitPhp2Db3 bitPhp2Tr3 = true := by decide
private theorem bitPhp2_db4_eq : applyRevPrefix bitPhp2Db3 bitPhp2Tr3 = bitPhp2Db4 := rfl

private def bitPhp2Tr4 : List (RevResStep 10) :=
  [ ⟨(3, true), 114, 0, [(2, false), (6, false), (8, false), (9, true)]⟩,
    ⟨(8, true), 16, 0, [(2, false), (6, false), (9, true)]⟩,
    ⟨(3, false), 114, 120, [(2, false), (6, false), (7, true), (8, false), (9, false)]⟩,
    ⟨(7, false), 103, 0, [(2, false), (6, false), (8, false), (9, false)]⟩,
    ⟨(9, true), 2, 0, [(2, false), (6, false), (8, false)]⟩,
    ⟨(6, true), 6, 0, [(2, false), (4, true), (8, false)]⟩,
    ⟨(4, false), 14, 0, [(2, false), (8, false)]⟩,
    ⟨(8, true), 22, 0, [(2, false)]⟩,
    ⟨(3, false), 145, 131, [(0, true), (1, false), (2, true), (4, true), (5, true)]⟩,
    ⟨(5, false), 142, 0, [(0, true), (1, false), (2, true), (4, true)]⟩,
    ⟨(2, false), 2, 0, [(0, true), (1, false), (4, true)]⟩,
    ⟨(0, false), 54, 0, [(1, false), (4, true)]⟩,
    ⟨(3, true), 151, 133, [(0, true), (1, true), (2, true), (4, true), (5, false)]⟩,
    ⟨(5, true), 148, 0, [(0, true), (1, true), (2, true), (4, true)]⟩,
    ⟨(1, false), 2, 0, [(0, true), (2, true), (4, true)]⟩,
    ⟨(2, false), 7, 0, [(0, true), (4, true)]⟩,
    ⟨(0, false), 59, 0, [(4, true)]⟩,
    ⟨(5, false), 121, 127, [(4, false), (6, false), (7, true), (8, false), (9, false)]⟩,
    ⟨(7, false), 118, 0, [(4, false), (6, false), (8, false), (9, false)]⟩,
    ⟨(4, true), 2, 0, [(6, false), (8, false), (9, false)]⟩,
    ⟨(8, true), 35, 0, [(6, false), (9, false)]⟩,
    ⟨(5, true), 127, 129, [(4, false), (6, false), (7, false), (8, false), (9, true)]⟩,
    ⟨(7, true), 124, 0, [(4, false), (6, false), (8, false), (9, true)]⟩,
    ⟨(9, false), 2, 0, [(4, false), (6, false), (8, false)]⟩,
    ⟨(4, true), 7, 0, [(6, false), (8, false)]⟩ ]
private def bitPhp2Db5 : CNF 10 :=
  [ [(6, false), (8, false)],
    [(4, false), (6, false), (8, false)],
    [(4, false), (6, false), (8, false), (9, true)],
    [(4, false), (6, false), (7, false), (8, false), (9, true)],
    [(6, false), (9, false)],
    [(6, false), (8, false), (9, false)],
    [(4, false), (6, false), (8, false), (9, false)],
    [(4, false), (6, false), (7, true), (8, false), (9, false)],
    [(4, true)],
    [(0, true), (4, true)],
    [(0, true), (2, true), (4, true)],
    [(0, true), (1, true), (2, true), (4, true)],
    [(0, true), (1, true), (2, true), (4, true), (5, false)],
    [(1, false), (4, true)],
    [(0, true), (1, false), (4, true)],
    [(0, true), (1, false), (2, true), (4, true)],
    [(0, true), (1, false), (2, true), (4, true), (5, true)],
    [(2, false)],
    [(2, false), (8, false)],
    [(2, false), (4, true), (8, false)],
    [(2, false), (6, false), (8, false)],
    [(2, false), (6, false), (8, false), (9, false)],
    [(2, false), (6, false), (7, true), (8, false), (9, false)],
    [(2, false), (6, false), (9, true)],
    [(2, false), (6, false), (8, false), (9, true)] ] ++ bitPhp2Db4
private theorem bitPhp2_step4_ok : checkRevPrefix bitPhp2Db4 bitPhp2Tr4 = true := by decide
private theorem bitPhp2_db5_eq : applyRevPrefix bitPhp2Db4 bitPhp2Tr4 = bitPhp2Db5 := rfl

private def bitPhp2Tr5 : List (RevResStep 10) :=
  [ ⟨(8, true), 40, 0, [(6, false)]⟩,
    ⟨(7, true), 157, 143, [(0, true), (1, true), (2, true), (3, false), (6, true)]⟩,
    ⟨(3, true), 166, 0, [(0, true), (1, true), (2, true), (6, true)]⟩,
    ⟨(6, false), 2, 0, [(0, true), (1, true), (2, true)]⟩,
    ⟨(2, false), 21, 0, [(0, true), (1, true)]⟩,
    ⟨(0, false), 73, 0, [(1, true)]⟩,
    ⟨(7, false), 160, 150, [(0, true), (1, false), (2, true), (3, true), (6, true)]⟩,
    ⟨(3, false), 169, 0, [(0, true), (1, false), (2, true), (6, true)]⟩,
    ⟨(1, true), 2, 0, [(0, true), (2, true), (6, true)]⟩,
    ⟨(6, false), 8, 0, [(0, true), (2, true)]⟩,
    ⟨(2, false), 27, 0, [(0, true)]⟩,
    ⟨(0, false), 79, 0, []⟩ ]
private theorem bitPhp2_step5_ok : checkRevTraceAux bitPhp2Db5 bitPhp2Tr5 = true := by decide

/-- Exact 137-step backward-BFS trimmed reverse-indexed Resolution refutation for `Bit-PHP(2)`
    generated by `c_cdcl.c` (partitioned into 25-step chunks for fast kernel verification). -/
def bitPhp2RevTrace : List (RevResStep 10) :=
  bitPhp2Tr0 ++ (bitPhp2Tr1 ++ (bitPhp2Tr2 ++ (bitPhp2Tr3 ++ (bitPhp2Tr4 ++ bitPhp2Tr5))))

private theorem bitPhp2_trace_ok : checkRevTrace bitPhp2CNF bitPhp2RevTrace = true := by
  unfold checkRevTrace bitPhp2RevTrace
  change checkRevTraceAux bitPhp2Db0 (bitPhp2Tr0 ++ (bitPhp2Tr1 ++ (bitPhp2Tr2 ++ (bitPhp2Tr3 ++ (bitPhp2Tr4 ++ bitPhp2Tr5))))) = true
  apply checkRevTraceAux_append _ _ _ bitPhp2_step0_ok
  rw [bitPhp2_db1_eq]
  apply checkRevTraceAux_append _ _ _ bitPhp2_step1_ok
  rw [bitPhp2_db2_eq]
  apply checkRevTraceAux_append _ _ _ bitPhp2_step2_ok
  rw [bitPhp2_db3_eq]
  apply checkRevTraceAux_append _ _ _ bitPhp2_step3_ok
  rw [bitPhp2_db4_eq]
  apply checkRevTraceAux_append _ _ _ bitPhp2_step4_ok
  rw [bitPhp2_db5_eq]
  exact bitPhp2_step5_ok

/-- H-322 (Part 3): Live Lean 4.14.0 kernel UNSAT certification of `Bit-PHP(2)` (10 vars,
    40 clauses, 137 trimmed `c_cdcl` steps) via `checkRevTrace_sound` + chunked `by decide`. -/
theorem bit_php2_unsat : ¬ Satisfiable bitPhp2CNF :=
  checkRevTrace_sound bitPhp2CNF bitPhp2RevTrace bitPhp2_trace_ok

end PnpLab
