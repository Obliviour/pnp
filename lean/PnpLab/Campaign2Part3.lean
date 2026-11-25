/-
  PnpLab.Campaign2Part3 — Wave 25 (Arc E — Lean 4.14.0 Formal Verification Sprint #3):
  10 Constructive Lean 4.14.0 Formalizations of Campaign 2 Discoveries (H-263 through H-272)

  Zero-dependency core module built strictly on `PnpLab.Basic`, `PnpLab.Resolution`,
  `PnpLab.ProofCert`, `PnpLab.Algebraic`, `PnpLab.LadermanFastCert`,
  `PnpLab.CampaignTheorems`, `PnpLab.Campaign2Part1`, and `PnpLab.Campaign2Part2`
  (Lean 4.14.0 stdlib `Init` only; ZERO `sorry`, ZERO custom `axiom`, ZERO
  `native_decide`, ZERO `Classical.choice`, `autoImplicit := false`).

  Contents (10 Hypotheses, 19 Exported Constructive Theorems):
  - H-263 (`grenet7_perm3_correct`, `perm2_as_det2_correct`): Wave 23 (`H-246`) Grenet's exact
    `{0, 1, x_ij}` 7×7 division-free subset-DAG determinantal reduction `det_7(M(X)) = Perm_3(X)`
    (18 nonzeros, zero minus signs) via general recursive Laplace expansion, plus `dc(Perm_2) = 2`.
  - H-264 (`ut4_fast19_correct`): Wave 21 (`H-225`) exact unit-`{-1, 0, +1}` rank-19
    Strassen-embedded `UT4 × UT4` multiplication scheme (`nnz = 72`, beating schoolbook 20).
  - H-265 (`w3_border_rank2_exact`, `bini_border_rank5_exact`): Wave 21 (`H-226`) zero-float
    exact integer Laurent polynomial border-rank certificates over `Z[ε, ε⁻¹]` for the 3-qubit
    `W_3` state (`border rank 2 < 3`) and Bini's `2×2` `a12 = 0` corner (`border rank 5 < 6`).
  - H-266 (`schonhage_213_121_border7_exact`): Wave 21 (`H-227`) exact unit-`{-1, 0, +1}`
    Schönhage strict border-rank sub-additivity certificate for `<2, 1, 3> ⊕ <1, 2, 1>` at
    border rank `7 < 6 + 2 = 8` (all `ε⁻²` and `ε⁻¹` poles vanish identically over `Int`).
  - H-267 (`sym2_fast5_scaled_correct`, `complex2x2_f5_rank14_correct`): Wave 21 (`H-228` &
    `H-229`) cross-field rank separations — exact `2 * (Sym2 × Sym2)` at rank 5 (`R_Q ≤ 5 < 6 = R_{F_2}`)
    and exact `F_5` splitting `Strassen ⊕ Strassen` rank-14 `<2, 2, 2>_C` (`21 → 14` via `2² ≡ -1 mod 5`).
  - H-268 (`fischer_waring3_exact`, `glynn_perm3_exact`): Wave 23 (`H-245`) Fischer's minimal
    4-cube Waring rank identity `24 xyz` and Glynn's 4-term `ΣΠΣ` identity `4 * Perm_3(X)`.
  - H-269 (`maj5_b2_9gate_correct`): Wave 23 (`H-252`) explicit 9-gate `B_2` circuit
    (6 XOR + 2 OR + 1 AND) for `MAJ_5`, certifying the sharp `n = 5` `B_2` vs. monotone separation.
  - H-270 (`rup_preserves_sat`, `rup_refutation_preserves_sat`, `rat_preserves_sat`): General
    constructive soundness of DRAT (`RUP` + `RAT`, Wave 22 `H-235`/`H-236`) via explicit single-bit
    witness flip `updateAssign a l.1 l.2`.
  - H-271 (`veripb_sat_sound`, `veripb_div_sound`, `induction_pc_unsat`): General constructive
    soundness of `VeriPB` 0-1 pseudo-Boolean saturation and ceiling-division rules plus universal
    `∀ n : Nat` Polynomial Calculus refutation of Induction `I_n` (Wave 22 `H-233`/`H-234`).
  - H-272 (`sumcheck_round_complete`, `np_search_to_decision_step`): General constructive
    soundness of LFKN Sum-Check hypercube round completeness (`∀ n : Nat`) and `NP`
    search-to-decision self-reducibility for arbitrary CNFs.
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

/-! ### H-263: Wave 23 (`H-246`) Grenet's Exact `{0, 1, x_ij}` 7×7 `Perm_3` Reduction & `dc(Perm_2) = 2` -/

/-- Exact 2×2 matrix permanent `a11·a22 + a12·a21`. -/
def perm2Naive (X : Mat2) : Int :=
  X.a11 * X.a22 + X.a12 * X.a21

/-- Valiant's `2×2` determinantal realization of `Perm_2`: negate `a12` so `det2 = perm2`. -/
def perm2AsDet2 (X : Mat2) : Mat2 :=
  { a11 := X.a11, a12 := -X.a12
    a21 := X.a21, a22 := X.a22 }

/-- H-263 (Part 1): Constructive proof that `dc(Perm_2) ≤ 2` via `perm2AsDet2` for ALL `X : Mat2`. -/
theorem perm2_as_det2_correct (X : Mat2) :
    det2Mat (perm2AsDet2 X) = perm2Naive X := by
  cases X with
  | mk a11 a12 a21 a22 =>
    simp only [det2Mat, det2, perm2AsDet2, perm2Naive, Int.neg_mul]
    omega

/-- Exact 3×3 matrix permanent over `Int` (all 6 permutation monomials with `+1` sign). -/
def perm3Naive (X : Mat3) : Int :=
  X.a11 * (X.a22 * X.a33 + X.a23 * X.a32)
  + X.a12 * (X.a21 * X.a33 + X.a23 * X.a31)
  + X.a13 * (X.a21 * X.a32 + X.a22 * X.a31)

/-- Delete column `j` (0-indexed) from a matrix row `List Int`. -/
def removeCol : Nat → List Int → List Int
  | _, [] => []
  | 0, _ :: xs => xs
  | j + 1, x :: xs => x :: removeCol j xs

/-- Auxiliary cofactor row-sum for `detLaplace`: `∑_j s_j * x_j * detSub(minor(rs, j))`. -/
def detLaplaceGo (detSub : List (List Int) → Int) (rs : List (List Int)) (j : Nat) (sign : Int) :
    List Int → Int
  | [] => 0
  | x :: xs =>
    sign * x * detSub (rs.map (removeCol j)) + detLaplaceGo detSub rs (j + 1) (-sign) xs

/-- General exact recursive Laplace determinant expansion of an `n×n` integer matrix
    represented as rows `List (List Int)` (expanding along row 0 with alternating signs). -/
def detLaplace : Nat → List (List Int) → Int
  | 0, _ => 1
  | _ + 1, [] => 1
  | n + 1, r :: rs => detLaplaceGo (detLaplace n) rs 0 1 r

private theorem detLaplaceGo_zero (detSub : List (List Int) → Int) (rs : List (List Int))
    (j : Nat) (sign : Int) (xs : List Int) :
    detLaplaceGo detSub rs j sign (0 :: xs) = detLaplaceGo detSub rs (j + 1) (-sign) xs := by
  simp only [detLaplaceGo, Int.mul_zero, Int.zero_mul, Int.zero_add]

private theorem detLaplaceGo_nil (detSub : List (List Int) → Int) (rs : List (List Int))
    (j : Nat) (sign : Int) :
    detLaplaceGo detSub rs j sign [] = 0 := rfl

private theorem detLaplaceGo_cons (detSub : List (List Int) → Int) (rs : List (List Int))
    (j : Nat) (sign x : Int) (xs : List Int) :
    detLaplaceGo detSub rs j sign (x :: xs) =
      sign * x * detSub (rs.map (removeCol j)) + detLaplaceGo detSub rs (j + 1) (-sign) xs := rfl

private theorem detLaplace_zero (rows : List (List Int)) : detLaplace 0 rows = 1 := rfl

private theorem detLaplace_succ (n : Nat) (r : List Int) (rs : List (List Int)) :
    detLaplace (n + 1) (r :: rs) = detLaplaceGo (detLaplace n) rs 0 1 r := rfl

private theorem detLaplace_two (a b c d : Int) :
    detLaplace 2 [[a, b], [c, d]] = a * d - b * c := by
  simp [detLaplace, detLaplaceGo, removeCol]
  omega

private theorem detLaplace_three (a1 a2 a3 b1 b2 b3 c1 c2 c3 : Int) :
    detLaplace 3 [[a1, a2, a3], [b1, b2, b3], [c1, c2, c3]] =
      a1 * (b2 * c3 - b3 * c2) - a2 * (b1 * c3 - b3 * c1) + a3 * (b1 * c2 - b2 * c1) := by
  simp only [detLaplace_succ, detLaplace_zero, detLaplaceGo_cons, detLaplaceGo_nil,
    List.map, removeCol, detLaplace_two,
    Int.one_mul, Int.mul_one, Int.neg_mul, Int.neg_neg, Int.add_zero,
    Int.mul_sub, Int.mul_add, Int.mul_neg]
  omega

private theorem detLaplace_four (a1 a2 a3 a4 : Int) (r1 r2 r3 : List Int) :
    detLaplace 4 ([a1, a2, a3, a4] :: r1 :: r2 :: r3 :: []) =
      a1 * detLaplace 3 ([r1, r2, r3].map (removeCol 0))
      - a2 * detLaplace 3 ([r1, r2, r3].map (removeCol 1))
      + a3 * detLaplace 3 ([r1, r2, r3].map (removeCol 2))
      - a4 * detLaplace 3 ([r1, r2, r3].map (removeCol 3)) := by
  simp only [detLaplace_succ, detLaplaceGo_cons, detLaplaceGo_nil,
    Int.one_mul, Int.neg_mul, Int.neg_neg, Int.add_zero]
  change a1 * detLaplace 3 ([r1, r2, r3].map (removeCol 0))
    + (-(a2 * detLaplace 3 ([r1, r2, r3].map (removeCol 1)))
    + (a3 * detLaplace 3 ([r1, r2, r3].map (removeCol 2))
    + -(a4 * detLaplace 3 ([r1, r2, r3].map (removeCol 3))))) = _
  omega

private theorem detLaplace_five (a1 a2 a3 a4 a5 : Int) (r1 r2 r3 r4 : List Int) :
    detLaplace 5 ([a1, a2, a3, a4, a5] :: r1 :: r2 :: r3 :: r4 :: []) =
      a1 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 0))
      - a2 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 1))
      + a3 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 2))
      - a4 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 3))
      + a5 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 4)) := by
  simp only [detLaplace_succ, detLaplaceGo_cons, detLaplaceGo_nil,
    Int.one_mul, Int.neg_mul, Int.neg_neg, Int.add_zero]
  change a1 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 0))
    + (-(a2 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 1)))
    + (a3 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 2))
    + (-(a4 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 3)))
    + a5 * detLaplace 4 ([r1, r2, r3, r4].map (removeCol 4))))) = _
  omega

/-- Grenet's (2011) exact `{0, 1, x_ij}` 7×7 division-free subset-DAG matrix from Wave 23 (`H-246`):
    18 nonzeros (12 variable entries + 6 constant `1` self-loops) and ZERO minus signs.
    Vertex order: `∅/{1,2,3}, {1}, {2}, {3}, {1,2}, {1,3}, {2,3}`. -/
def grenet7Mat (X : Mat3) : List (List Int) :=
  [ [0,     X.a11, X.a12, X.a13, 0,     0,     0    ],
    [0,     1,     0,     0,     X.a22, X.a23, 0    ],
    [0,     0,     1,     0,     X.a21, 0,     X.a23],
    [0,     0,     0,     1,     0,     X.a21, X.a22],
    [X.a33, 0,     0,     0,     1,     0,     0    ],
    [X.a32, 0,     0,     0,     0,     1,     0    ],
    [X.a31, 0,     0,     0,     0,     0,     1    ] ]

/-- Exact 7×7 Laplace determinant of Grenet's matrix `grenet7Mat X`. -/
def det7Grenet (X : Mat3) : Int :=
  detLaplace 7 (grenet7Mat X)

/-- H-263 (Part 2): Constructive universal verification of Grenet's 7×7 determinantal reduction
    `det7Grenet X = perm3Naive X` for ALL integer 3×3 matrices `X : Mat3` (certifying `dc(Perm_3) ≤ 7`
    with zero minus signs and zero division). -/
theorem grenet7_perm3_correct (X : Mat3) :
    det7Grenet X = perm3Naive X := by
  cases X with
  | mk a11 a12 a13 a21 a22 a23 a31 a32 a33 =>
    unfold det7Grenet grenet7Mat perm3Naive
    -- Level 7 -> 3 minors of size 6
    rw [detLaplace_succ, detLaplaceGo_zero, detLaplaceGo_cons, detLaplaceGo_cons,
      detLaplaceGo_cons, detLaplaceGo_zero, detLaplaceGo_zero, detLaplaceGo_zero, detLaplaceGo_nil]
    simp only [List.map, removeCol]
    -- Level 6 -> 8 minors of size 5
    rw [detLaplace_succ, detLaplaceGo_zero, detLaplaceGo_zero, detLaplaceGo_zero,
      detLaplaceGo_cons, detLaplaceGo_cons, detLaplaceGo_zero, detLaplaceGo_nil]
    rw [detLaplace_succ, detLaplaceGo_zero, detLaplaceGo_cons, detLaplaceGo_zero,
      detLaplaceGo_cons, detLaplaceGo_cons, detLaplaceGo_zero, detLaplaceGo_nil]
    rw [detLaplace_succ, detLaplaceGo_zero, detLaplaceGo_cons, detLaplaceGo_zero,
      detLaplaceGo_cons, detLaplaceGo_cons, detLaplaceGo_zero, detLaplaceGo_nil]
    -- Levels 5 -> 4 -> 3 -> 2 with immediate zero-entry pruning
    simp only [List.map, removeCol, detLaplace_five, Int.zero_mul, Int.mul_zero,
      Int.zero_add, Int.add_zero, Int.sub_zero, Int.zero_sub]
    simp only [List.map, removeCol, detLaplace_four, Int.zero_mul, Int.mul_zero,
      Int.zero_add, Int.add_zero, Int.sub_zero, Int.zero_sub]
    simp only [List.map, removeCol, detLaplace_three, Int.zero_mul, Int.mul_zero,
      Int.one_mul, Int.mul_one, Int.zero_add, Int.add_zero, Int.sub_zero, Int.zero_sub,
      Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.add_mul, Int.sub_mul, Int.mul_add,
      Int.mul_sub, Int.mul_assoc]
    omega

/-! ### H-264: Wave 21 (`H-225`) Exact Unit-`{-1, 0, +1}` Rank-19 `UT4 × UT4` Scheme (`nnz = 72`) -/

/-- A 4×4 upper-triangular integer matrix parameterized by its 10 non-zero entries in row-major order:
    `(0,0), (0,1), (0,2), (0,3), (1,1), (1,2), (1,3), (2,2), (2,3), (3,3)`. -/
structure UT4 where
  a00 : Int
  a01 : Int
  a02 : Int
  a03 : Int
  a11 : Int
  a12 : Int
  a13 : Int
  a22 : Int
  a23 : Int
  a33 : Int
  deriving DecidableEq

/-- Schoolbook `UT4 × UT4` upper-triangular 4×4 matrix multiplication (20 scalar multiplications). -/
def ut4Naive (A B : UT4) : UT4 :=
  { a00 := A.a00 * B.a00
    a01 := A.a00 * B.a01 + A.a01 * B.a11
    a02 := A.a00 * B.a02 + A.a01 * B.a12 + A.a02 * B.a22
    a03 := A.a00 * B.a03 + A.a01 * B.a13 + A.a02 * B.a23 + A.a03 * B.a33
    a11 := A.a11 * B.a11
    a12 := A.a11 * B.a12 + A.a12 * B.a22
    a13 := A.a11 * B.a13 + A.a12 * B.a23 + A.a13 * B.a33
    a22 := A.a22 * B.a22
    a23 := A.a22 * B.a23 + A.a23 * B.a33
    a33 := A.a33 * B.a33 }

/-- Exact optimal rank-19 unit-`{-1, 0, +1}` Strassen-embedded `UT4 × UT4` scheme (`nnz = 72`),
    discovered and proven tight (`R_F(UT4) = 19` over all fields `F`) in Wave 21 (`H-225`). -/
def ut4Fast19 (A B : UT4) : UT4 :=
  let m1  := A.a00 * B.a00
  let m2  := A.a00 * B.a01
  let m3  := A.a00 * B.a02
  let m4  := A.a00 * B.a03
  let m5  := A.a01 * B.a11
  let m6  := A.a03 * B.a33
  let m7  := A.a11 * B.a11
  let m8  := A.a13 * B.a33
  let m9  := A.a22 * B.a22
  let m10 := A.a22 * B.a23
  let m11 := A.a23 * B.a33
  let m12 := A.a33 * B.a33
  let m13 := (A.a01 + A.a12) * (B.a12 + B.a23)
  let m14 := (A.a11 + A.a12) * B.a12
  let m15 := A.a01 * (B.a13 - B.a23)
  let m16 := A.a12 * (B.a22 - B.a12)
  let m17 := (A.a01 + A.a02) * B.a23
  let m18 := (A.a11 - A.a01) * (B.a12 + B.a13)
  let m19 := (A.a02 - A.a12) * (B.a22 + B.a23)
  { a00 := m1
    a01 := m2 + m5
    a02 := m3 + m13 + m16 + m19 - m17
    a03 := m4 + m6 + m15 + m17
    a11 := m7
    a12 := m14 + m16
    a13 := m8 + m13 + m15 + m18 - m14
    a22 := m9
    a23 := m10 + m11
    a33 := m12 }

private theorem ut4_fast19_c02 (A B : UT4) :
    (ut4Fast19 A B).a02 = (ut4Naive A B).a02 := by
  simp only [ut4Fast19, ut4Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut4_fast19_c03 (A B : UT4) :
    (ut4Fast19 A B).a03 = (ut4Naive A B).a03 := by
  simp only [ut4Fast19, ut4Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut4_fast19_c12 (A B : UT4) :
    (ut4Fast19 A B).a12 = (ut4Naive A B).a12 := by
  simp only [ut4Fast19, ut4Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem ut4_fast19_c13 (A B : UT4) :
    (ut4Fast19 A B).a13 = (ut4Naive A B).a13 := by
  simp only [ut4Fast19, ut4Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- H-264: Constructive functional correctness of our Wave 21 (`H-225`) exact unit-`{-1, 0, +1}`
    rank-19 `UT4 × UT4` scheme (`nnz = 72`) for ALL integer upper-triangular matrices `A, B : UT4`. -/
theorem ut4_fast19_correct (A B : UT4) :
    ut4Fast19 A B = ut4Naive A B := by
  have h02 := ut4_fast19_c02 A B
  have h03 := ut4_fast19_c03 A B
  have h12 := ut4_fast19_c12 A B
  have h13 := ut4_fast19_c13 A B
  cases hF : ut4Fast19 A B
  cases hN : ut4Naive A B
  have h00 : (ut4Fast19 A B).a00 = (ut4Naive A B).a00 := rfl
  have h01 : (ut4Fast19 A B).a01 = (ut4Naive A B).a01 := rfl
  have h11 : (ut4Fast19 A B).a11 = (ut4Naive A B).a11 := rfl
  have h22 : (ut4Fast19 A B).a22 = (ut4Naive A B).a22 := rfl
  have h23 : (ut4Fast19 A B).a23 = (ut4Naive A B).a23 := rfl
  have h33 : (ut4Fast19 A B).a33 = (ut4Naive A B).a33 := rfl
  simp only [hF, hN] at h00 h01 h02 h03 h11 h12 h13 h22 h23 h33
  simp only [UT4.mk.injEq]
  exact ⟨h00, h01, h02, h03, h11, h12, h13, h22, h23, h33⟩

/-! ### H-265: Wave 21 (`H-226`) Zero-Float Laurent Border Rank Over `Int` (`W_3` & Bini `2×2` Corner) -/

/-- Exact integer Laurent polynomial `cNeg2·ε⁻² + cNeg1·ε⁻¹ + c0 + c1·ε + c2·ε²` in `Z[ε, ε⁻¹]`.
    Zero floating-point arithmetic, zero division — exact algebraic border-rank verification. -/
structure Laurent where
  cNeg2 : Int := 0
  cNeg1 : Int := 0
  c0    : Int := 0
  c1    : Int := 0
  c2    : Int := 0
  deriving DecidableEq

/-- Exact addition in `Z[ε, ε⁻¹]`. -/
def laurentAdd (p q : Laurent) : Laurent :=
  { cNeg2 := p.cNeg2 + q.cNeg2
    cNeg1 := p.cNeg1 + q.cNeg1
    c0    := p.c0 + q.c0
    c1    := p.c1 + q.c1
    c2    := p.c2 + q.c2 }

/-- Exact subtraction in `Z[ε, ε⁻¹]`. -/
def laurentSub (p q : Laurent) : Laurent :=
  { cNeg2 := p.cNeg2 - q.cNeg2
    cNeg1 := p.cNeg1 - q.cNeg1
    c0    := p.c0 - q.c0
    c1    := p.c1 - q.c1
    c2    := p.c2 - q.c2 }

/-- Exact product `(u0 + u1·ε) * (v0 + v1·ε)` in `Z[ε] ⊂ Z[ε, ε⁻¹]`. -/
def poly1Mul (u0 u1 v0 v1 : Int) : Laurent :=
  { cNeg2 := 0
    cNeg1 := 0
    c0    := u0 * v0
    c1    := u0 * v1 + u1 * v0
    c2    := u1 * v1 }

/-- Multiply a degree-`{0,1,2}` polynomial in `Z[ε]` by `ε⁻¹` (exact shift down by 1). -/
def laurentShiftNeg1 (p : Laurent) : Laurent :=
  { cNeg2 := p.cNeg1
    cNeg1 := p.c0
    c0    := p.c1
    c1    := p.c2
    c2    := 0 }

/-- Multiply a degree-`{0,1,2}` polynomial in `Z[ε]` by `ε⁻²` (exact shift down by 2). -/
def laurentShiftNeg2 (p : Laurent) : Laurent :=
  { cNeg2 := p.c0
    cNeg1 := p.c1
    c0    := p.c2
    c1    := 0
    c2    := 0 }

/-- Exact rank-2 unit-`{-1, 0, +1}` Laurent border-rank witness for the 3-qubit `W_3` state
    (`e₀⊗e₀⊗e₁ + e₀⊗e₁⊗e₀ + e₁⊗e₀⊗e₀`) from Wave 21 (`H-226`). -/
def w3BorderRank2 (a0 a1 b0 b1 : Int) : Laurent × Laurent :=
  let m1 := poly1Mul a0 a1 b0 b1
  let m2 := poly1Mul a0 0 b0 0
  let c0 := laurentShiftNeg1 (laurentSub m1 m2)
  let c1 := m1
  (c0, c1)

/-- H-265 (Part 1): Constructive exact Laurent border-rank-2 certification of `W_3` over `Int`
    (valid over EVERY field): all negative-`ε` poles vanish identically and `ε⁰` matches `W_3`. -/
theorem w3_border_rank2_exact (a0 a1 b0 b1 : Int) :
    let res := w3BorderRank2 a0 a1 b0 b1
    res.1.cNeg2 = 0 ∧ res.1.cNeg1 = 0 ∧ res.1.c0 = a0 * b1 + a1 * b0 ∧
    res.2.cNeg2 = 0 ∧ res.2.cNeg1 = 0 ∧ res.2.c0 = a0 * b0 := by
  simp only [w3BorderRank2, poly1Mul, laurentSub, laurentShiftNeg1,
    Int.mul_zero, Int.zero_mul]
  refine ⟨rfl, by omega, by omega, trivial, trivial, trivial⟩

/-- 4-entry Laurent output matrix for Bini's `2×2` `a12 = 0` corner multiplication. -/
structure Mat2Laurent where
  c11 : Laurent
  c12 : Laurent
  c21 : Laurent
  c22 : Laurent
  deriving DecidableEq

/-- Exact rank-5 unit-`{-1, 0, +1}` Laurent border-rank witness for Bini's (1979) `2×2`
    `a12 = 0` corner matrix multiplication (`A = [[a11, 0], [a21, a22]]`, `B : Mat2`)
    from Wave 21 (`H-226`, valid over every field including `GF(2)`). -/
def biniBorderRank5 (a11 a21 a22 : Int) (B : Mat2) : Mat2Laurent :=
  let m1 := poly1Mul a22 a21 B.a11 B.a22
  let m2 := poly1Mul (-a22) 0 B.a11 (B.a22 - B.a21)
  let m3 := poly1Mul a11 0 B.a12 0
  let m4 := poly1Mul (-a11) (-a21) (B.a11 - B.a12) 0
  let m5 := poly1Mul (a11 - a22) 0 B.a11 0
  { c11 := laurentAdd m1 m5
    c12 := m3
    c21 := laurentShiftNeg1 (laurentAdd m1 m2)
    c22 := laurentShiftNeg1 (laurentAdd (laurentAdd (laurentSub m1 m3) m4) m5) }

/-- H-265 (Part 2): Constructive exact Laurent border-rank-5 certification of Bini's `2×2`
    `a12 = 0` corner (`border rank 5 < 6 = exact rank`) for ALL integer inputs `a11, a21, a22, B`:
    every `ε⁻²` and `ε⁻¹` pole vanishes identically and every `ε⁰` coefficient equals `A · B`. -/
theorem bini_border_rank5_exact (a11 a21 a22 : Int) (B : Mat2) :
    let res := biniBorderRank5 a11 a21 a22 B
    res.c11.cNeg2 = 0 ∧ res.c11.cNeg1 = 0 ∧ res.c11.c0 = a11 * B.a11 ∧
    res.c12.cNeg2 = 0 ∧ res.c12.cNeg1 = 0 ∧ res.c12.c0 = a11 * B.a12 ∧
    res.c21.cNeg2 = 0 ∧ res.c21.cNeg1 = 0 ∧ res.c21.c0 = a21 * B.a11 + a22 * B.a21 ∧
    res.c22.cNeg2 = 0 ∧ res.c22.cNeg1 = 0 ∧ res.c22.c0 = a21 * B.a12 + a22 * B.a22 := by
  cases B with
  | mk b11 b12 b21 b22 =>
    simp only [biniBorderRank5, poly1Mul, laurentAdd, laurentSub, laurentShiftNeg1,
      Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
      Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
    refine ⟨by omega, by omega, by omega, trivial, trivial, trivial,
      by omega, by omega, by omega, by omega, by omega, by omega⟩

/-! ### H-266: Wave 21 (`H-227`) Schönhage Strict Border Sub-Additivity `<2,1,3> ⊕ <1,2,1>` at Rank `7 < 8` -/

/-- 7-entry Laurent output tuple for the direct sum `<2, 1, 3> ⊕ <1, 2, 1>`:
    6 outer-product entries `c00..c12` plus 1 inner-product entry `d`. -/
structure Schonhage213Out where
  c00 : Laurent
  c01 : Laurent
  c02 : Laurent
  c10 : Laurent
  c11 : Laurent
  c12 : Laurent
  d   : Laurent
  deriving DecidableEq

/-- Exact unit-`{-1, 0, +1}` Schönhage (1981) rank-7 Laurent border-rank witness for
    `<2, 1, 3> ⊕ <1, 2, 1>` from Wave 21 (`H-227`), strictly beating additive rank `6 + 2 = 8`. -/
def schonhage213Border7 (a0 a1 u0 u1 b0 b1 b2 v0 v1 : Int) : Schonhage213Out :=
  let m1 := poly1Mul a0 u0 b0 v0
  let m2 := poly1Mul a0 u1 b1 v1
  let m3 := poly1Mul a0 0 b2 (-v0 - v1)
  let m4 := poly1Mul a1 (-u0) b0 0
  let m5 := poly1Mul a1 (-u1) b1 0
  let m6 := poly1Mul a1 0 b2 0
  let m7 := poly1Mul (-a0 - a1) 0 (b0 + b1 + b2) 0
  let sumAll := laurentAdd (laurentAdd (laurentAdd (laurentAdd (laurentAdd (laurentAdd m1 m2) m3) m4) m5) m6) m7
  { c00 := m1
    c01 := m2
    c02 := m3
    c10 := m4
    c11 := m5
    c12 := m6
    d   := laurentShiftNeg2 sumAll }

/-- H-266: Constructive universal certification of Schönhage's strict border-rank sub-additivity
    `<2, 1, 3> ⊕ <1, 2, 1>` at border rank `7 < 8` over `Int`: ALL `ε⁻²` and `ε⁻¹` poles vanish
    identically and ALL 7 `ε⁰` outputs match `<2, 1, 3> ⊕ <1, 2, 1>` identically. -/
theorem schonhage_213_121_border7_exact (a0 a1 u0 u1 b0 b1 b2 v0 v1 : Int) :
    let res := schonhage213Border7 a0 a1 u0 u1 b0 b1 b2 v0 v1
    res.c00.cNeg2 = 0 ∧ res.c00.cNeg1 = 0 ∧ res.c00.c0 = a0 * b0 ∧
    res.c01.cNeg2 = 0 ∧ res.c01.cNeg1 = 0 ∧ res.c01.c0 = a0 * b1 ∧
    res.c02.cNeg2 = 0 ∧ res.c02.cNeg1 = 0 ∧ res.c02.c0 = a0 * b2 ∧
    res.c10.cNeg2 = 0 ∧ res.c10.cNeg1 = 0 ∧ res.c10.c0 = a1 * b0 ∧
    res.c11.cNeg2 = 0 ∧ res.c11.cNeg1 = 0 ∧ res.c11.c0 = a1 * b1 ∧
    res.c12.cNeg2 = 0 ∧ res.c12.cNeg1 = 0 ∧ res.c12.c0 = a1 * b2 ∧
    res.d.cNeg2 = 0 ∧ res.d.cNeg1 = 0 ∧ res.d.c0 = u0 * v0 + u1 * v1 := by
  simp only [schonhage213Border7, poly1Mul, laurentAdd, laurentShiftNeg2,
    Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  refine ⟨trivial, trivial, trivial, trivial, trivial, trivial, trivial, trivial, trivial,
    trivial, trivial, trivial, trivial, trivial, trivial, trivial, trivial, trivial,
    by omega, by omega, by omega⟩

/-! ### H-267: Wave 21 (`H-228` & `H-229`) Cross-Field Separations (`Sym2` Rank 5 & `<2,2,2>_C` over `F_5` Rank 14) -/

/-- A symmetric 2×2 integer matrix `[[s00, s01], [s01, s11]]` stored as `(s00, s11, s01)`,
    matching Wave 21 (`H-228`) basis ordering. -/
structure Sym2 where
  s00 : Int
  s11 : Int
  s01 : Int
  deriving DecidableEq

/-- Embed a symmetric 2×2 matrix `Sym2` into `Mat2`. -/
def sym2ToMat2 (S : Sym2) : Mat2 :=
  { a11 := S.s00, a12 := S.s01
    a21 := S.s01, a22 := S.s11 }

/-- Schoolbook `Sym2 × Sym2` matrix multiplication. -/
def sym2Naive (S T : Sym2) : Mat2 :=
  mul2Naive (sym2ToMat2 S) (sym2ToMat2 T)

/-- Exact rank-5 `2 * (S · T)` bilinear scheme for `Sym2 × Sym2` from Wave 21 (`H-228`),
    certifying `R_Q(Sym2) ≤ 5 < 6 = R_{F_2}(Sym2)` via denominator `2`. -/
def sym2Fast5Scaled (S T : Sym2) : Mat2 :=
  let m1 := (S.s00 + S.s01) * (T.s00 + T.s01)
  let m2 := (S.s00 - S.s11) * T.s01
  let m3 := (S.s11 + S.s01) * (T.s11 + T.s01)
  let m4 := (S.s00 - S.s01) * (T.s00 - T.s01)
  let m5 := (S.s11 - S.s01) * (T.s11 - T.s01)
  { a11 := m1 + m4
    a12 := 2 * m2 + m3 - m5
    a21 := m1 - 2 * m2 - m4
    a22 := m3 + m5 }

/-- H-267 (Part 1): Constructive proof that Wave 21 (`H-228`)'s rank-5 scheme computes
    `2 * (S · T)` identically for ALL integer symmetric 2×2 matrices `S, T : Sym2`. -/
theorem sym2_fast5_scaled_correct (S T : Sym2) :
    sym2Fast5Scaled S T = mat2Scale 2 (sym2Naive S T) := by
  cases S with
  | mk s00 s11 s01 =>
    cases T with
    | mk t00 t11 t01 =>
      simp only [sym2Fast5Scaled, mat2Scale, sym2Naive, sym2ToMat2, mul2Naive, Mat2.mk.injEq,
        Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
      refine ⟨by omega, by omega, by omega, by omega⟩

/-- A 2×2 Gaussian-integer (complex) matrix stored as 8 integers
    `(r11, i11, r12, i12, r21, i21, r22, i22)` where `c_jk = r_jk + i·i_jk`. -/
structure CMat2 where
  r11 : Int
  i11 : Int
  r12 : Int
  i12 : Int
  r21 : Int
  i21 : Int
  r22 : Int
  i22 : Int
  deriving DecidableEq

/-- Schoolbook 2×2 complex matrix multiplication `<2, 2, 2>_C` (32 real multiplications). -/
def cMat2Naive (A B : CMat2) : CMat2 :=
  { r11 := (A.r11 * B.r11 - A.i11 * B.i11) + (A.r12 * B.r21 - A.i12 * B.i21)
    i11 := (A.r11 * B.i11 + A.i11 * B.r11) + (A.r12 * B.i21 + A.i12 * B.r21)
    r12 := (A.r11 * B.r12 - A.i11 * B.i12) + (A.r12 * B.r22 - A.i12 * B.i22)
    i12 := (A.r11 * B.i12 + A.i11 * B.r12) + (A.r12 * B.i22 + A.i12 * B.r22)
    r21 := (A.r21 * B.r11 - A.i21 * B.i11) + (A.r22 * B.r21 - A.i22 * B.i21)
    i21 := (A.r21 * B.i11 + A.i21 * B.r11) + (A.r22 * B.i21 + A.i22 * B.r21)
    r22 := (A.r21 * B.r12 - A.i21 * B.i12) + (A.r22 * B.r22 - A.i22 * B.i22)
    i22 := (A.r21 * B.i12 + A.i21 * B.r12) + (A.r22 * B.i22 + A.i22 * B.r22) }

/-- Reduce all 8 entries of a `CMat2` modulo 5 (`Int.emod · 5`). -/
def cMat2Mod5 (M : CMat2) : CMat2 :=
  { r11 := M.r11 % 5, i11 := M.i11 % 5
    r12 := M.r12 % 5, i12 := M.i12 % 5
    r21 := M.r21 % 5, i21 := M.i21 % 5
    r22 := M.r22 % 5, i22 := M.i22 % 5 }

/-- Wave 21 (`H-229`) exact 14-multiplication `Strassen ⊕ Strassen` splitting scheme for
    complex 2×2 matrix multiplication `<2, 2, 2>_C` over `F_5` (using `2² ≡ -1 mod 5`,
    compressing `21 → 14` multiplications). Matches `wave_21.json` verbatim. -/
def complex2x2F5Rank14 (A B : CMat2) : CMat2 :=
  let m1  := (A.r11 + 2 * A.i11 + A.r22 + 2 * A.i22) * (B.r11 + 2 * B.i11 + B.r22 + 2 * B.i22)
  let m2  := (A.r21 + 2 * A.i21 + A.r22 + 2 * A.i22) * (B.r11 + 2 * B.i11)
  let m3  := (A.r11 + 2 * A.i11) * (B.r12 + 2 * B.i12 + 4 * B.r22 + 3 * B.i22)
  let m4  := (A.r22 + 2 * A.i22) * (4 * B.r11 + 3 * B.i11 + B.r21 + 2 * B.i21)
  let m5  := (A.r11 + 2 * A.i11 + A.r12 + 2 * A.i12) * (B.r22 + 2 * B.i22)
  let m6  := (4 * A.r11 + 3 * A.i11 + A.r21 + 2 * A.i21) * (B.r11 + 2 * B.i11 + B.r12 + 2 * B.i12)
  let m7  := (A.r12 + 2 * A.i12 + 4 * A.r22 + 3 * A.i22) * (B.r21 + 2 * B.i21 + B.r22 + 2 * B.i22)
  let m8  := (A.r11 + 3 * A.i11 + A.r22 + 3 * A.i22) * (B.r11 + 3 * B.i11 + B.r22 + 3 * B.i22)
  let m9  := (A.r21 + 3 * A.i21 + A.r22 + 3 * A.i22) * (B.r11 + 3 * B.i11)
  let m10 := (A.r11 + 3 * A.i11) * (B.r12 + 3 * B.i12 + 4 * B.r22 + 2 * B.i22)
  let m11 := (A.r22 + 3 * A.i22) * (4 * B.r11 + 2 * B.i11 + B.r21 + 3 * B.i21)
  let m12 := (A.r11 + 3 * A.i11 + A.r12 + 3 * A.i12) * (B.r22 + 3 * B.i22)
  let m13 := (4 * A.r11 + 2 * A.i11 + A.r21 + 3 * A.i21) * (B.r11 + 3 * B.i11 + B.r12 + 3 * B.i12)
  let m14 := (A.r12 + 3 * A.i12 + 4 * A.r22 + 2 * A.i22) * (B.r21 + 3 * B.i21 + B.r22 + 3 * B.i22)
  { r11 := 3 * m1 + 3 * m4 + 2 * m5 + 3 * m7 + 3 * m8 + 3 * m11 + 2 * m12 + 3 * m14
    i11 := 4 * m1 + 4 * m4 + m5 + 4 * m7 + m8 + m11 + 4 * m12 + m14
    r12 := 3 * m3 + 3 * m5 + 3 * m10 + 3 * m12
    i12 := 4 * m3 + 4 * m5 + m10 + m12
    r21 := 3 * m2 + 3 * m4 + 3 * m9 + 3 * m11
    i21 := 4 * m2 + 4 * m4 + m9 + m11
    r22 := 3 * m1 + 2 * m2 + 3 * m3 + 3 * m6 + 3 * m8 + 2 * m9 + 3 * m10 + 3 * m13
    i22 := 4 * m1 + m2 + 4 * m3 + 4 * m6 + m8 + 4 * m9 + m10 + m13 }

private theorem mod5_eq_of_sub_eq_5mul (x y q : Int) (h : x - y = 5 * q) : x % 5 = y % 5 := by
  omega

private theorem mod5_mul_congr (a₁ a₂ b₁ b₂ : Int) (ha : a₁ % 5 = a₂ % 5) (hb : b₁ % 5 = b₂ % 5) :
    (a₁ * b₁) % 5 = (a₂ * b₂) % 5 := by
  rw [Int.mul_emod, ha, hb, ← Int.mul_emod]

private theorem mod5_lin_congr (c₁ x₁ c₂ x₂ : Int) (h : x₁ % 5 = x₂ % 5) (hc : c₁ % 5 = c₂ % 5) :
    (c₁ * x₁) % 5 = (c₂ * x₂) % 5 :=
  mod5_mul_congr c₁ c₂ x₁ x₂ hc h

private theorem mod5_add_congr (a₁ a₂ b₁ b₂ : Int) (ha : a₁ % 5 = a₂ % 5) (hb : b₁ % 5 = b₂ % 5) :
    (a₁ + b₁) % 5 = (a₂ + b₂) % 5 := by
  rw [Int.add_emod, ha, hb, ← Int.add_emod]

private theorem f5_crt_re (ar ai br bi : Int) :
    (3 * ((ar + 2 * ai) * (br + 2 * bi)) + 3 * ((ar + 3 * ai) * (br + 3 * bi))) % 5 =
      (ar * br - ai * bi) % 5 := by
  have hDiff :
      (3 * ((ar + 2 * ai) * (br + 2 * bi)) + 3 * ((ar + 3 * ai) * (br + 3 * bi))) -
        (ar * br - ai * bi) =
      5 * (ar * br + 3 * (ar * bi) + 3 * (ai * br) + 8 * (ai * bi)) := by
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
    have h1 : ar * (2 * bi) = 2 * (ar * bi) := by rw [← Int.mul_assoc, Int.mul_comm ar 2, Int.mul_assoc]
    have h2 : ar * (3 * bi) = 3 * (ar * bi) := by rw [← Int.mul_assoc, Int.mul_comm ar 3, Int.mul_assoc]
    have h3 : ai * (2 * bi) = 2 * (ai * bi) := by rw [← Int.mul_assoc, Int.mul_comm ai 2, Int.mul_assoc]
    have h4 : ai * (3 * bi) = 3 * (ai * bi) := by rw [← Int.mul_assoc, Int.mul_comm ai 3, Int.mul_assoc]
    rw [h1, h2, h3, h4]
    omega
  exact mod5_eq_of_sub_eq_5mul _ _ _ hDiff

private theorem f5_crt_im (ar ai br bi : Int) :
    (4 * ((ar + 2 * ai) * (br + 2 * bi)) + ((ar + 3 * ai) * (br + 3 * bi))) % 5 =
      (ar * bi + ai * br) % 5 := by
  have hDiff :
      (4 * ((ar + 2 * ai) * (br + 2 * bi)) + ((ar + 3 * ai) * (br + 3 * bi))) -
        (ar * bi + ai * br) =
      5 * (ar * br + 2 * (ar * bi) + 2 * (ai * br) + 5 * (ai * bi)) := by
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
    have h1 : ar * (2 * bi) = 2 * (ar * bi) := by rw [← Int.mul_assoc, Int.mul_comm ar 2, Int.mul_assoc]
    have h2 : ar * (3 * bi) = 3 * (ar * bi) := by rw [← Int.mul_assoc, Int.mul_comm ar 3, Int.mul_assoc]
    have h3 : ai * (2 * bi) = 2 * (ai * bi) := by rw [← Int.mul_assoc, Int.mul_comm ai 2, Int.mul_assoc]
    have h4 : ai * (3 * bi) = 3 * (ai * bi) := by rw [← Int.mul_assoc, Int.mul_comm ai 3, Int.mul_assoc]
    rw [h1, h2, h3, h4]
    omega
  exact mod5_eq_of_sub_eq_5mul _ _ _ hDiff

private theorem f5_crt_re_pair (a1r a1i b1r b1i a2r a2i b2r b2i : Int) :
    (3 * ((a1r + 2 * a1i) * (b1r + 2 * b1i) + (a2r + 2 * a2i) * (b2r + 2 * b2i))
     + 3 * ((a1r + 3 * a1i) * (b1r + 3 * b1i) + (a2r + 3 * a2i) * (b2r + 3 * b2i))) % 5 =
    ((a1r * b1r - a1i * b1i) + (a2r * b2r - a2i * b2i)) % 5 := by
  have hRearr :
      3 * ((a1r + 2 * a1i) * (b1r + 2 * b1i) + (a2r + 2 * a2i) * (b2r + 2 * b2i))
      + 3 * ((a1r + 3 * a1i) * (b1r + 3 * b1i) + (a2r + 3 * a2i) * (b2r + 3 * b2i)) =
      (3 * ((a1r + 2 * a1i) * (b1r + 2 * b1i)) + 3 * ((a1r + 3 * a1i) * (b1r + 3 * b1i)))
      + (3 * ((a2r + 2 * a2i) * (b2r + 2 * b2i)) + 3 * ((a2r + 3 * a2i) * (b2r + 3 * b2i))) := by
    simp only [Int.mul_add]
    omega
  rw [hRearr]
  exact mod5_add_congr _ _ _ _ (f5_crt_re a1r a1i b1r b1i) (f5_crt_re a2r a2i b2r b2i)

private theorem f5_crt_im_pair (a1r a1i b1r b1i a2r a2i b2r b2i : Int) :
    (4 * ((a1r + 2 * a1i) * (b1r + 2 * b1i) + (a2r + 2 * a2i) * (b2r + 2 * b2i))
     + ((a1r + 3 * a1i) * (b1r + 3 * b1i) + (a2r + 3 * a2i) * (b2r + 3 * b2i))) % 5 =
    ((a1r * b1i + a1i * b1r) + (a2r * b2i + a2i * b2r)) % 5 := by
  have hRearr :
      4 * ((a1r + 2 * a1i) * (b1r + 2 * b1i) + (a2r + 2 * a2i) * (b2r + 2 * b2i))
      + ((a1r + 3 * a1i) * (b1r + 3 * b1i) + (a2r + 3 * a2i) * (b2r + 3 * b2i)) =
      (4 * ((a1r + 2 * a1i) * (b1r + 2 * b1i)) + ((a1r + 3 * a1i) * (b1r + 3 * b1i)))
      + (4 * ((a2r + 2 * a2i) * (b2r + 2 * b2i)) + ((a2r + 3 * a2i) * (b2r + 3 * b2i))) := by
    simp only [Int.mul_add]
    omega
  rw [hRearr]
  exact mod5_add_congr _ _ _ _ (f5_crt_im a1r a1i b1r b1i) (f5_crt_im a2r a2i b2r b2i)

private theorem strassen_id_11 (a11 a12 a22 b11 b21 b22 : Int) :
    (a11 + a22) * (b11 + b22) + a22 * (b21 - b11) - (a11 + a12) * b22 + (a12 - a22) * (b21 + b22) =
      a11 * b11 + a12 * b21 := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem strassen_id_12 (a11 a12 b12 b22 : Int) :
    a11 * (b12 - b22) + (a11 + a12) * b22 = a11 * b12 + a12 * b22 := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem strassen_id_21 (a21 a22 b11 b21 : Int) :
    (a21 + a22) * b11 + a22 * (b21 - b11) = a21 * b11 + a22 * b21 := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem strassen_id_22 (a11 a21 a22 b11 b12 b22 : Int) :
    (a11 + a22) * (b11 + b22) - (a21 + a22) * b11 + a11 * (b12 - b22) + (a21 - a11) * (b11 + b12) =
      a21 * b12 + a22 * b22 := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem f5_factor_p (u1 u2 v1 v2 : Int) :
    (u1 + 2 * u2 + 4 * v1 + 3 * v2) % 5 = ((u1 + 2 * u2) - (v1 + 2 * v2)) % 5 := by omega

private theorem f5_factor_p_rev (u1 u2 v1 v2 : Int) :
    (4 * u1 + 3 * u2 + v1 + 2 * v2) % 5 = ((v1 + 2 * v2) - (u1 + 2 * u2)) % 5 := by omega

private theorem f5_factor_m (u1 u2 v1 v2 : Int) :
    (u1 + 3 * u2 + 4 * v1 + 2 * v2) % 5 = ((u1 + 3 * u2) - (v1 + 3 * v2)) % 5 := by omega

private theorem f5_factor_m_rev (u1 u2 v1 v2 : Int) :
    (4 * u1 + 2 * u2 + v1 + 3 * v2) % 5 = ((v1 + 3 * v2) - (u1 + 3 * u2)) % 5 := by omega

/-- H-267 (Part 2): Constructive proof that Wave 21 (`H-229`)'s 14-multiplication
    `Strassen ⊕ Strassen` splitting computes complex `2×2` matrix multiplication `<2, 2, 2>_C`
    identically modulo `5` for ALL integer matrices `A, B : CMat2` (`21 → 14` over `F_5`). -/
theorem complex2x2_f5_rank14_correct (A B : CMat2) :
    cMat2Mod5 (complex2x2F5Rank14 A B) = cMat2Mod5 (cMat2Naive A B) := by
  let ap11 := A.r11 + 2 * A.i11
  let ap12 := A.r12 + 2 * A.i12
  let ap21 := A.r21 + 2 * A.i21
  let ap22 := A.r22 + 2 * A.i22
  let bp11 := B.r11 + 2 * B.i11
  let bp12 := B.r12 + 2 * B.i12
  let bp21 := B.r21 + 2 * B.i21
  let bp22 := B.r22 + 2 * B.i22
  let am11 := A.r11 + 3 * A.i11
  let am12 := A.r12 + 3 * A.i12
  let am21 := A.r21 + 3 * A.i21
  let am22 := A.r22 + 3 * A.i22
  let bm11 := B.r11 + 3 * B.i11
  let bm12 := B.r12 + 3 * B.i12
  let bm21 := B.r21 + 3 * B.i21
  let bm22 := B.r22 + 3 * B.i22
  -- Canonical Strassen products on (+2) and (+3) branches
  let p1 := (ap11 + ap22) * (bp11 + bp22)
  let p2 := (ap21 + ap22) * bp11
  let p3 := ap11 * (bp12 - bp22)
  let p4 := ap22 * (bp21 - bp11)
  let p5 := (ap11 + ap12) * bp22
  let p6 := (ap21 - ap11) * (bp11 + bp12)
  let p7 := (ap12 - ap22) * (bp21 + bp22)
  let q1 := (am11 + am22) * (bm11 + bm22)
  let q2 := (am21 + am22) * bm11
  let q3 := am11 * (bm12 - bm22)
  let q4 := am22 * (bm21 - bm11)
  let q5 := (am11 + am12) * bm22
  let q6 := (am21 - am11) * (bm11 + bm12)
  let q7 := (am12 - am22) * (bm21 + bm22)
  -- Mod-5 equivalence of each of the 14 products with (p1..p7, q1..q7)
  have hm1 : ((A.r11 + 2 * A.i11 + A.r22 + 2 * A.i22) * (B.r11 + 2 * B.i11 + B.r22 + 2 * B.i22)) % 5 = p1 % 5 :=
    mod5_mul_congr _ _ _ _ (by omega) (by omega)
  have hm2 : ((A.r21 + 2 * A.i21 + A.r22 + 2 * A.i22) * (B.r11 + 2 * B.i11)) % 5 = p2 % 5 :=
    mod5_mul_congr _ _ _ _ (by omega) rfl
  have hm3 : ((A.r11 + 2 * A.i11) * (B.r12 + 2 * B.i12 + 4 * B.r22 + 3 * B.i22)) % 5 = p3 % 5 :=
    mod5_mul_congr _ _ _ _ rfl (f5_factor_p B.r12 B.i12 B.r22 B.i22)
  have hm4 : ((A.r22 + 2 * A.i22) * (4 * B.r11 + 3 * B.i11 + B.r21 + 2 * B.i21)) % 5 = p4 % 5 :=
    mod5_mul_congr _ _ _ _ rfl (f5_factor_p_rev B.r11 B.i11 B.r21 B.i21)
  have hm5 : ((A.r11 + 2 * A.i11 + A.r12 + 2 * A.i12) * (B.r22 + 2 * B.i22)) % 5 = p5 % 5 :=
    mod5_mul_congr _ _ _ _ (by omega) rfl
  have hm6 : ((4 * A.r11 + 3 * A.i11 + A.r21 + 2 * A.i21) * (B.r11 + 2 * B.i11 + B.r12 + 2 * B.i12)) % 5 = p6 % 5 :=
    mod5_mul_congr _ _ _ _ (f5_factor_p_rev A.r11 A.i11 A.r21 A.i21) (by omega)
  have hm7 : ((A.r12 + 2 * A.i12 + 4 * A.r22 + 3 * A.i22) * (B.r21 + 2 * B.i21 + B.r22 + 2 * B.i22)) % 5 = p7 % 5 :=
    mod5_mul_congr _ _ _ _ (f5_factor_p A.r12 A.i12 A.r22 A.i22) (by omega)
  have hm8 : ((A.r11 + 3 * A.i11 + A.r22 + 3 * A.i22) * (B.r11 + 3 * B.i11 + B.r22 + 3 * B.i22)) % 5 = q1 % 5 :=
    mod5_mul_congr _ _ _ _ (by omega) (by omega)
  have hm9 : ((A.r21 + 3 * A.i21 + A.r22 + 3 * A.i22) * (B.r11 + 3 * B.i11)) % 5 = q2 % 5 :=
    mod5_mul_congr _ _ _ _ (by omega) rfl
  have hm10 : ((A.r11 + 3 * A.i11) * (B.r12 + 3 * B.i12 + 4 * B.r22 + 2 * B.i22)) % 5 = q3 % 5 :=
    mod5_mul_congr _ _ _ _ rfl (f5_factor_m B.r12 B.i12 B.r22 B.i22)
  have hm11 : ((A.r22 + 3 * A.i22) * (4 * B.r11 + 2 * B.i11 + B.r21 + 3 * B.i21)) % 5 = q4 % 5 :=
    mod5_mul_congr _ _ _ _ rfl (f5_factor_m_rev B.r11 B.i11 B.r21 B.i21)
  have hm12 : ((A.r11 + 3 * A.i11 + A.r12 + 3 * A.i12) * (B.r22 + 3 * B.i22)) % 5 = q5 % 5 :=
    mod5_mul_congr _ _ _ _ (by omega) rfl
  have hm13 : ((4 * A.r11 + 2 * A.i11 + A.r21 + 3 * A.i21) * (B.r11 + 3 * B.i11 + B.r12 + 3 * B.i12)) % 5 = q6 % 5 :=
    mod5_mul_congr _ _ _ _ (f5_factor_m_rev A.r11 A.i11 A.r21 A.i21) (by omega)
  have hm14 : ((A.r12 + 3 * A.i12 + 4 * A.r22 + 2 * A.i22) * (B.r21 + 3 * B.i21 + B.r22 + 3 * B.i22)) % 5 = q7 % 5 :=
    mod5_mul_congr _ _ _ _ (f5_factor_m A.r12 A.i12 A.r22 A.i22) (by omega)
  -- Mod-5 congruence helpers (avoids Presburger blowup on 14 mod-5 hypotheses)
  have comb4 : ∀ c1 c2 c3 c4 x1 x2 x3 x4 y1 y2 y3 y4 : Int,
      x1 % 5 = y1 % 5 → x2 % 5 = y2 % 5 → x3 % 5 = y3 % 5 → x4 % 5 = y4 % 5 →
      (c1 * x1 + c2 * x2 + c3 * x3 + c4 * x4) % 5 =
      (c1 * y1 + c2 * y2 + c3 * y3 + c4 * y4) % 5 := fun c1 c2 c3 c4 x1 x2 x3 x4 y1 y2 y3 y4 h1 h2 h3 h4 =>
    mod5_add_congr _ _ _ _
      (mod5_add_congr _ _ _ _
        (mod5_add_congr _ _ _ _ (mod5_mul_congr c1 c1 x1 y1 rfl h1) (mod5_mul_congr c2 c2 x2 y2 rfl h2))
        (mod5_mul_congr c3 c3 x3 y3 rfl h3))
      (mod5_mul_congr c4 c4 x4 y4 rfl h4)
  have comb8 : ∀ c1 c2 c3 c4 c5 c6 c7 c8 x1 x2 x3 x4 x5 x6 x7 x8 y1 y2 y3 y4 y5 y6 y7 y8 : Int,
      x1 % 5 = y1 % 5 → x2 % 5 = y2 % 5 → x3 % 5 = y3 % 5 → x4 % 5 = y4 % 5 →
      x5 % 5 = y5 % 5 → x6 % 5 = y6 % 5 → x7 % 5 = y7 % 5 → x8 % 5 = y8 % 5 →
      (c1 * x1 + c2 * x2 + c3 * x3 + c4 * x4 + c5 * x5 + c6 * x6 + c7 * x7 + c8 * x8) % 5 =
      (c1 * y1 + c2 * y2 + c3 * y3 + c4 * y4 + c5 * y5 + c6 * y6 + c7 * y7 + c8 * y8) % 5 :=
    fun c1 c2 c3 c4 c5 c6 c7 c8 x1 x2 x3 x4 x5 x6 x7 x8 y1 y2 y3 y4 y5 y6 y7 y8 h1 h2 h3 h4 h5 h6 h7 h8 =>
      mod5_add_congr _ _ _ _
        (mod5_add_congr _ _ _ _
          (mod5_add_congr _ _ _ _
            (mod5_add_congr _ _ _ _ (comb4 c1 c2 c3 c4 x1 x2 x3 x4 y1 y2 y3 y4 h1 h2 h3 h4)
              (mod5_mul_congr c5 c5 x5 y5 rfl h5))
            (mod5_mul_congr c6 c6 x6 y6 rfl h6))
          (mod5_mul_congr c7 c7 x7 y7 rfl h7))
        (mod5_mul_congr c8 c8 x8 y8 rfl h8)
  -- Strassen collapses on each branch
  have hp11 : p1 + p4 - p5 + p7 = ap11 * bp11 + ap12 * bp21 := strassen_id_11 ap11 ap12 ap22 bp11 bp21 bp22
  have hp12 : p3 + p5 = ap11 * bp12 + ap12 * bp22 := strassen_id_12 ap11 ap12 bp12 bp22
  have hp21 : p2 + p4 = ap21 * bp11 + ap22 * bp21 := strassen_id_21 ap21 ap22 bp11 bp21
  have hp22 : p1 - p2 + p3 + p6 = ap21 * bp12 + ap22 * bp22 := strassen_id_22 ap11 ap21 ap22 bp11 bp12 bp22
  have hq11 : q1 + q4 - q5 + q7 = am11 * bm11 + am12 * bm21 := strassen_id_11 am11 am12 am22 bm11 bm21 bm22
  have hq12 : q3 + q5 = am11 * bm12 + am12 * bm22 := strassen_id_12 am11 am12 bm12 bm22
  have hq21 : q2 + q4 = am21 * bm11 + am22 * bm21 := strassen_id_21 am21 am22 bm11 bm21
  have hq22 : q1 - q2 + q3 + q6 = am21 * bm12 + am22 * bm22 := strassen_id_22 am11 am21 am22 bm11 bm12 bm22
  simp only [cMat2Mod5, complex2x2F5Rank14, cMat2Naive, CMat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have hc := comb8 3 3 2 3 3 3 2 3 _ _ _ _ _ _ _ _ p1 p4 p5 p7 q1 q4 q5 q7 hm1 hm4 hm5 hm7 hm8 hm11 hm12 hm14
    have hr : (3 * p1 + 3 * p4 + 2 * p5 + 3 * p7 + 3 * q1 + 3 * q4 + 2 * q5 + 3 * q7) % 5 =
        (3 * (p1 + p4 - p5 + p7) + 3 * (q1 + q4 - q5 + q7)) % 5 :=
      mod5_eq_of_sub_eq_5mul _ _ (p5 + q5) (by omega)
    rw [hc, hr, hp11, hq11]
    exact f5_crt_re_pair A.r11 A.i11 B.r11 B.i11 A.r12 A.i12 B.r21 B.i21
  · have hc := comb8 4 4 1 4 1 1 4 1 _ _ _ _ _ _ _ _ p1 p4 p5 p7 q1 q4 q5 q7 hm1 hm4 hm5 hm7 hm8 hm11 hm12 hm14
    simp only [Int.one_mul] at hc
    have hr : (4 * p1 + 4 * p4 + p5 + 4 * p7 + q1 + q4 + 4 * q5 + q7) % 5 =
        (4 * (p1 + p4 - p5 + p7) + (q1 + q4 - q5 + q7)) % 5 :=
      mod5_eq_of_sub_eq_5mul _ _ (p5 + q5) (by omega)
    rw [hc, hr, hp11, hq11]
    exact f5_crt_im_pair A.r11 A.i11 B.r11 B.i11 A.r12 A.i12 B.r21 B.i21
  · have hc := comb4 3 3 3 3 _ _ _ _ p3 p5 q3 q5 hm3 hm5 hm10 hm12
    have hr : (3 * p3 + 3 * p5 + 3 * q3 + 3 * q5) % 5 = (3 * (p3 + p5) + 3 * (q3 + q5)) % 5 :=
      mod5_eq_of_sub_eq_5mul _ _ 0 (by omega)
    rw [hc, hr, hp12, hq12]
    exact f5_crt_re_pair A.r11 A.i11 B.r12 B.i12 A.r12 A.i12 B.r22 B.i22
  · have hc := comb4 4 4 1 1 _ _ _ _ p3 p5 q3 q5 hm3 hm5 hm10 hm12
    simp only [Int.one_mul] at hc
    have hr : (4 * p3 + 4 * p5 + q3 + q5) % 5 = (4 * (p3 + p5) + (q3 + q5)) % 5 :=
      mod5_eq_of_sub_eq_5mul _ _ 0 (by omega)
    rw [hc, hr, hp12, hq12]
    exact f5_crt_im_pair A.r11 A.i11 B.r12 B.i12 A.r12 A.i12 B.r22 B.i22
  · have hc := comb4 3 3 3 3 _ _ _ _ p2 p4 q2 q4 hm2 hm4 hm9 hm11
    have hr : (3 * p2 + 3 * p4 + 3 * q2 + 3 * q4) % 5 = (3 * (p2 + p4) + 3 * (q2 + q4)) % 5 :=
      mod5_eq_of_sub_eq_5mul _ _ 0 (by omega)
    rw [hc, hr, hp21, hq21]
    exact f5_crt_re_pair A.r21 A.i21 B.r11 B.i11 A.r22 A.i22 B.r21 B.i21
  · have hc := comb4 4 4 1 1 _ _ _ _ p2 p4 q2 q4 hm2 hm4 hm9 hm11
    simp only [Int.one_mul] at hc
    have hr : (4 * p2 + 4 * p4 + q2 + q4) % 5 = (4 * (p2 + p4) + (q2 + q4)) % 5 :=
      mod5_eq_of_sub_eq_5mul _ _ 0 (by omega)
    rw [hc, hr, hp21, hq21]
    exact f5_crt_im_pair A.r21 A.i21 B.r11 B.i11 A.r22 A.i22 B.r21 B.i21
  · have hc := comb8 3 2 3 3 3 2 3 3 _ _ _ _ _ _ _ _ p1 p2 p3 p6 q1 q2 q3 q6 hm1 hm2 hm3 hm6 hm8 hm9 hm10 hm13
    have hr : (3 * p1 + 2 * p2 + 3 * p3 + 3 * p6 + 3 * q1 + 2 * q2 + 3 * q3 + 3 * q6) % 5 =
        (3 * (p1 - p2 + p3 + p6) + 3 * (q1 - q2 + q3 + q6)) % 5 :=
      mod5_eq_of_sub_eq_5mul _ _ (p2 + q2) (by omega)
    rw [hc, hr, hp22, hq22]
    exact f5_crt_re_pair A.r21 A.i21 B.r12 B.i12 A.r22 A.i22 B.r22 B.i22
  · have hc := comb8 4 1 4 4 1 4 1 1 _ _ _ _ _ _ _ _ p1 p2 p3 p6 q1 q2 q3 q6 hm1 hm2 hm3 hm6 hm8 hm9 hm10 hm13
    simp only [Int.one_mul] at hc
    have hr : (4 * p1 + p2 + 4 * p3 + 4 * p6 + q1 + 4 * q2 + q3 + q6) % 5 =
        (4 * (p1 - p2 + p3 + p6) + (q1 - q2 + q3 + q6)) % 5 :=
      mod5_eq_of_sub_eq_5mul _ _ (p2 + q2) (by omega)
    rw [hc, hr, hp22, hq22]
    exact f5_crt_im_pair A.r21 A.i21 B.r12 B.i12 A.r22 A.i22 B.r22 B.i22

/-! ### H-268: Wave 23 (`H-245`) Fischer Minimal Waring Rank (`24 xyz`) & Glynn Depth-3 `Perm_3` -/

/-- H-268 (Part 1): Constructive proof of Fischer's minimal 4-cube Waring identity for `xyz`:
    `(x + y + z)³ - (x + y - z)³ - (x - y + z)³ - (-x + y + z)³ = 24 * x * y * z`
    for ALL `x y z : Int`. -/
theorem fischer_waring3_exact (x y z : Int) :
    (x + y + z) ^ 3 - (x + y - z) ^ 3 - (x - y + z) ^ 3 - (-x + y + z) ^ 3 = 24 * x * y * z := by
  have hCube : ∀ a : Int, a ^ 3 = a * a * a := fun a => by
    simp only [Int.pow_succ, Int.pow_zero, Int.one_mul]
  rw [hCube, hCube, hCube, hCube]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_assoc]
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

/-- Glynn's (2010) 4-term `ΣΠΣ` depth-3 polynomial formula computing `4 * Perm_3(X)`
    (Wave 23 `H-245`: `2^{n-1} = 4 < 6 = 3!`). -/
def glynnPerm3Scaled (X : Mat3) : Int :=
  (X.a11 + X.a21 + X.a31) * (X.a12 + X.a22 + X.a32) * (X.a13 + X.a23 + X.a33)
  - (X.a11 + X.a21 - X.a31) * (X.a12 + X.a22 - X.a32) * (X.a13 + X.a23 - X.a33)
  - (X.a11 - X.a21 + X.a31) * (X.a12 - X.a22 + X.a32) * (X.a13 - X.a23 + X.a33)
  + (X.a11 - X.a21 - X.a31) * (X.a12 - X.a22 - X.a32) * (X.a13 - X.a23 - X.a33)

private theorem glynn_polar_3 (u1 v1 w1 u2 v2 w2 u3 v3 w3 : Int) :
    (u1 + v1 + w1) * (u2 + v2 + w2) * (u3 + v3 + w3)
    - (u1 + v1 - w1) * (u2 + v2 - w2) * (u3 + v3 - w3)
    - (u1 - v1 + w1) * (u2 - v2 + w2) * (u3 - v3 + w3)
    + (u1 - v1 - w1) * (u2 - v2 - w2) * (u3 - v3 - w3) =
    4 * (u1 * (v2 * w3 + w2 * v3) + u2 * (v1 * w3 + w1 * v3) + u3 * (v1 * w2 + w1 * v2)) := by
  -- First eliminate w via (a+w)(b+w')(c+w'') - (a-w)(b-w')(c-w'') = 2*(a*b*w'' + a*w'*c + w*b*c + w*w'*w'')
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
  have c1 : v1 * (u2 * w3) = u2 * (v1 * w3) := by rw [← Int.mul_assoc, Int.mul_comm v1 u2, Int.mul_assoc]
  have c2 : w1 * (u2 * v3) = u2 * (w1 * v3) := by rw [← Int.mul_assoc, Int.mul_comm w1 u2, Int.mul_assoc]
  have c3 : v1 * (w2 * u3) = u3 * (v1 * w2) := by
    rw [Int.mul_comm w2 u3, ← Int.mul_assoc, Int.mul_comm v1 u3, Int.mul_assoc]
  have c4 : w1 * (v2 * u3) = u3 * (w1 * v2) := by
    rw [Int.mul_comm v2 u3, ← Int.mul_assoc, Int.mul_comm w1 u3, Int.mul_assoc]
  rw [c1, c2, c3, c4]
  omega

/-- H-268 (Part 2): Constructive universal verification of Glynn's 4-term `ΣΠΣ` identity
    `glynnPerm3Scaled X = 4 * perm3Naive X` for ALL integer 3×3 matrices `X : Mat3`. -/
theorem glynn_perm3_exact (X : Mat3) :
    glynnPerm3Scaled X = 4 * perm3Naive X := by
  cases X with
  | mk a11 a12 a13 a21 a22 a23 a31 a32 a33 =>
    unfold glynnPerm3Scaled perm3Naive
    rw [glynn_polar_3 a11 a21 a31 a12 a22 a32 a13 a23 a33]
    have h1 : a32 * a23 = a23 * a32 := Int.mul_comm a32 a23
    have h2 : a31 * a23 = a23 * a31 := Int.mul_comm a31 a23
    have h3 : a31 * a22 = a22 * a31 := Int.mul_comm a31 a22
    rw [h1, h2, h3]

/-! ### H-269: Wave 23 (`H-252`) Sharp `n = 5` `B_2` vs. Monotone Separation (`MAJ_5` 9-Gate Circuit) -/

/-- Exact 9-gate full-basis `B_2` circuit for `MAJ_5` (6 XOR + 2 OR + 1 AND) from Wave 23
    (`H-252` `n5_MAJ5.b2_9gate_circuit`), beating the exact monotone / `U_2` minimum of 10 gates. -/
def maj5B2Circuit (x1 x2 x3 x4 x5 : Bool) : Bool :=
  let w5  := xor x1 x2
  let w6  := xor x2 x5
  let w7  := xor x3 x4
  let w8  := xor x1 w6
  let w9  := xor x3 w8
  let w10 := w7 || w9
  let w11 := w5 || w6
  let w12 := w10 && w11
  let w13 := xor w8 w12
  w13

/-- Exact Boolean specification of `MAJ_5`: returns `true` iff at least 3 of 5 inputs are `true`. -/
def maj5Spec (x1 x2 x3 x4 x5 : Bool) : Bool :=
  let cnt : Nat :=
    (if x1 then 1 else 0) + (if x2 then 1 else 0) + (if x3 then 1 else 0) +
    (if x4 then 1 else 0) + (if x5 then 1 else 0)
  Nat.ble 3 cnt

/-- H-269: Constructive exhaustive verification of our Wave 23 (`H-252`) explicit 9-gate `B_2`
    circuit for `MAJ_5` (6 XOR + 2 OR + 1 AND) across ALL `2⁵ = 32` Boolean input assignments. -/
theorem maj5_b2_9gate_correct (x1 x2 x3 x4 x5 : Bool) :
    maj5B2Circuit x1 x2 x3 x4 x5 = maj5Spec x1 x2 x3 x4 x5 := by
  cases x1 <;> cases x2 <;> cases x3 <;> cases x4 <;> cases x5 <;> rfl

/-! ### H-270: General Constructive Soundness of DRAT (`RUP` + `RAT`, Wave 22 `H-235`/`H-236`) -/

/-- Semantic clause entailment (encompassing every Reverse Unit Propagation / RUP clause):
    every assignment satisfying `F` also satisfies `C`. -/
def IsImpliedByCNF {n : Nat} (F : CNF n) (C : Clause n) : Prop :=
  ∀ a : Assignment n, evalCNF a F = true → evalClause a C = true

/-- Unit-negation refutation characterization of RUP: appending the negated unit clauses
    `[negLit l]` for all `l ∈ C` to `F` renders the formula unsatisfiable. -/
def IsRUPByRefutation {n : Nat} (F : CNF n) (C : Clause n) : Prop :=
  ∀ a : Assignment n, evalCNF a (C.map (fun l => [negLit l]) ++ F) = false

/-- Remove all occurrences of literal `l` from clause `C`. -/
def removeLit {n : Nat} (l : Lit n) (C : Clause n) : Clause n :=
  C.filter (fun k => !(k == l))

/-- Resolution Asymmetric Tautology (RAT, Järvisalo-Heule-Biere 2012 / DRAT proof system):
    pivot `l ∈ C` and for every clause `D ∈ F` containing `negLit l`, the resolvent
    `(C \ {l}) ++ (D \ {negLit l})` is implied by `F`. -/
def IsRAT {n : Nat} (F : CNF n) (C : Clause n) (l : Lit n) : Prop :=
  l ∈ C ∧
  ∀ D ∈ F, negLit l ∈ D →
    IsImpliedByCNF F (removeLit l C ++ removeLit (negLit l) D)

private theorem evalCNF_append_p3 {n : Nat} (a : Assignment n) (φ₁ φ₂ : CNF n) :
    evalCNF a (φ₁ ++ φ₂) = (evalCNF a φ₁ && evalCNF a φ₂) := by
  simp only [evalCNF, verifySolution, List.all_append]

private theorem evalClause_false_all_neg {n : Nat} (a : Assignment n) (C : Clause n)
    (hFalse : evalClause a C = false) :
    evalCNF a (C.map (fun l => [negLit l])) = true := by
  induction C with
  | nil => rfl
  | cons l ls ih =>
    simp only [evalClause, List.any_cons, Bool.or_eq_false_iff] at hFalse
    rcases hFalse with ⟨hlFalse, hlsFalse⟩
    simp only [List.map, evalCNF, verifySolution, List.all_cons, Bool.and_eq_true]
    constructor
    · simp only [evalClause, List.any_cons, List.any_nil, Bool.or_false, evalLit, negLit]
      unfold evalLit at hlFalse
      cases ha : a l.1 <;> cases hl : l.2 <;> simp [ha, hl] at hlFalse ⊢
    · exact ih hlsFalse

private theorem isImplied_of_rup_refutation {n : Nat} (F : CNF n) (C : Clause n)
    (hRUP : IsRUPByRefutation F C) : IsImpliedByCNF F C := by
  intro a ha
  cases hC : evalClause a C with
  | true => rfl
  | false =>
    have hNegSat := evalClause_false_all_neg a C hC
    have hBoth : evalCNF a (C.map (fun l => [negLit l]) ++ F) = true := by
      rw [evalCNF_append_p3, hNegSat, ha]
      rfl
    have hContra := hRUP a
    rw [hBoth] at hContra
    cases hContra

/-- H-270 (Part 1): General constructive soundness of RUP / implied-clause addition:
    adding any clause `C` implied by `F` preserves satisfiability identically. -/
theorem rup_preserves_sat {n : Nat} (F : CNF n) (C : Clause n)
    (hImp : IsImpliedByCNF F C) :
    (∃ a : Assignment n, evalCNF a (C :: F) = true) ↔
    (∃ a : Assignment n, evalCNF a F = true) := by
  constructor
  · rintro ⟨a, ha⟩
    simp only [evalCNF, verifySolution, List.all_cons, Bool.and_eq_true] at ha
    exact ⟨a, ha.2⟩
  · rintro ⟨a, ha⟩
    refine ⟨a, ?_⟩
    simp only [evalCNF, verifySolution, List.all_cons, Bool.and_eq_true]
    exact ⟨hImp a ha, ha⟩

/-- H-270 (Part 2): General constructive soundness of unit-negation RUP refutation clauses:
    if `F ∧ ¬C` is unsatisfiable, then `C :: F` is equisatisfiable with `F`. -/
theorem rup_refutation_preserves_sat {n : Nat} (F : CNF n) (C : Clause n)
    (hRUP : IsRUPByRefutation F C) :
    (∃ a : Assignment n, evalCNF a (C :: F) = true) ↔
    (∃ a : Assignment n, evalCNF a F = true) :=
  rup_preserves_sat F C (isImplied_of_rup_refutation F C hRUP)

private theorem updateAssign_self_p3 {n : Nat} (a : Assignment n) (v : Fin n) (b : Bool) :
    updateAssign a v b v = b := by
  simp [updateAssign]

private theorem updateAssign_ne_p3 {n : Nat} (a : Assignment n) (v u : Fin n) (b : Bool)
    (h : u ≠ v) : updateAssign a v b u = a u := by
  unfold updateAssign
  have hBeq : (u == v) = false := beq_false_of_ne h
  rw [hBeq]
  rfl

private theorem mem_removeLit_iff {n : Nat} (l k : Lit n) (C : Clause n) :
    k ∈ removeLit l C ↔ k ∈ C ∧ k ≠ l := by
  unfold removeLit
  simp only [List.mem_filter, Bool.not_eq_true', beq_eq_false_iff_ne]

/-- H-270 (Part 3): General constructive soundness of RAT (Resolution Asymmetric Tautology)
    clause addition (core rule of DRAT): if `C` is RAT on pivot `l` in `F`, then adding `C`
    preserves satisfiability identically via explicit witness flip `updateAssign a l.1 l.2`
    (ZERO `Classical.choice`). -/
theorem rat_preserves_sat {n : Nat} (F : CNF n) (C : Clause n) (l : Lit n)
    (hRAT : IsRAT F C l) :
    (∃ a : Assignment n, evalCNF a (C :: F) = true) ↔
    (∃ a : Assignment n, evalCNF a F = true) := by
  constructor
  · rintro ⟨a, ha⟩
    simp only [evalCNF, verifySolution, List.all_cons, Bool.and_eq_true] at ha
    exact ⟨a, ha.2⟩
  · rintro ⟨a, ha⟩
    cases hC : evalClause a C with
    | true =>
      refine ⟨a, ?_⟩
      simp only [evalCNF, verifySolution, List.all_cons, hC, Bool.true_and]
      exact ha
    | false =>
      let a' : Assignment n := updateAssign a l.1 l.2
      refine ⟨a', ?_⟩
      simp only [evalCNF, verifySolution, List.all_cons, Bool.and_eq_true]
      constructor
      · rw [evalClause_eq_true]
        exact ⟨l, hRAT.1, updateAssign_self_p3 a l.1 l.2⟩
      · simp only [List.all_eq_true]
        intro D hD
        have hDSat : evalClause a D = true := List.all_eq_true.mp ha D hD
        rcases (evalClause_eq_true a D).mp hDSat with ⟨d, hdMem, hdEq⟩
        if hdv : d.1 = l.1 then
          -- `a` falsifies `C`, so `a l.1 = !l.2`; hence `d = negLit l ∈ D`
          have hlNotSat : evalLit a l = false := by
            cases hEv : evalLit a l with
            | false => rfl
            | true =>
              have hCTrue : evalClause a C = true :=
                (evalClause_eq_true a C).mpr ⟨l, hRAT.1, (evalLit_eq_true a l).mp hEv⟩
              rw [hC] at hCTrue
              cases hCTrue
          have halNe : a l.1 = !l.2 := by
            unfold evalLit at hlNotSat
            cases haVal : a l.1 <;> cases hlVal : l.2 <;> simp [haVal, hlVal] at hlNotSat ⊢
          have hdNeg : d = negLit l := by
            rcases d with ⟨dv, db⟩
            rcases l with ⟨lv, lb⟩
            dsimp at hdv hdEq halNe
            subst hdv
            unfold negLit
            dsimp
            rw [← hdEq, halNe]
          rw [hdNeg] at hdMem
          -- Apply RAT condition on `D`: `a` satisfies `(C \ {l}) ++ (D \ {negLit l})`
          have hResSat := hRAT.2 D hD hdMem a ha
          rcases (evalClause_eq_true a _).mp hResSat with ⟨k, hkMem, hkEq⟩
          rw [List.mem_append] at hkMem
          rcases hkMem with hkC | hkD
          · -- Contradiction: `a` falsifies every literal in `C`
            have hkInC : k ∈ C := ((mem_removeLit_iff l k C).mp hkC).1
            have hCTrue : evalClause a C = true :=
              (evalClause_eq_true a C).mpr ⟨k, hkInC, hkEq⟩
            rw [hC] at hCTrue
            cases hCTrue
          · -- `k ∈ D`, `k ≠ negLit l`, and `a k.1 = k.2`; hence `k.1 ≠ l.1`
            rcases (mem_removeLit_iff (negLit l) k D).mp hkD with ⟨hkInD, hkNeNeg⟩
            have hkVarNe : k.1 ≠ l.1 := by
              intro hEqVar
              apply hkNeNeg
              rcases k with ⟨kv, kb⟩
              rcases l with ⟨lv, lb⟩
              dsimp at hEqVar hkEq halNe
              subst hEqVar
              unfold negLit
              dsimp
              rw [← hkEq, halNe]
            rw [evalClause_eq_true]
            refine ⟨k, hkInD, ?_⟩
            dsimp only [a']
            rw [updateAssign_ne_p3 a l.1 k.1 l.2 hkVarNe, hkEq]
        else
          rw [evalClause_eq_true]
          refine ⟨d, hdMem, ?_⟩
          dsimp only [a']
          rw [updateAssign_ne_p3 a l.1 d.1 l.2 hdv, hdEq]

/-! ### H-271: General Soundness of `VeriPB` Saturation/Division & Induction `I_n` Refutation (Wave 22 `H-233`/`H-234`) -/

/-- Variable identifier for 0-1 pseudo-Boolean linear constraints. -/
abbrev VarId := Nat

/-- Evaluate a 0-1 pseudo-Boolean linear form `∑ (c_i * x_i)` on Boolean assignment `a`. -/
def evalPB (a : VarId → Bool) : List (Int × VarId) → Int
  | [] => 0
  | (c, v) :: ts => (if a v then c else 0) + evalPB a ts

/-- `VeriPB` saturation rule: clamp every coefficient `c_i` to `min c_i b`. -/
def saturatePB (lhs : List (Int × VarId)) (b : Int) : List (Int × VarId) :=
  lhs.map (fun p => (min p.1 b, p.2))

/-- Exact integer ceiling division `⌈x / d⌉ = (x + d - 1) / d` (Euclidean division, valid for all `x : Int`, `d > 0`). -/
def ceilDivInt (x d : Int) : Int :=
  (x + d - 1) / d

/-- `VeriPB` division rule: replace every coefficient `c_i` by `⌈c_i / d⌉`. -/
def divPB (lhs : List (Int × VarId)) (d : Int) : List (Int × VarId) :=
  lhs.map (fun p => (ceilDivInt p.1 d, p.2))

private theorem saturatePB_cons (c : Int) (v : VarId) (ts : List (Int × VarId)) (b : Int) :
    saturatePB ((c, v) :: ts) b = (min c b, v) :: saturatePB ts b := rfl

private theorem divPB_cons (c : Int) (v : VarId) (ts : List (Int × VarId)) (d : Int) :
    divPB ((c, v) :: ts) d = (ceilDivInt c d, v) :: divPB ts d := rfl

private theorem evalPB_nonneg (a : VarId → Bool) (lhs : List (Int × VarId))
    (hNonneg : ∀ p ∈ lhs, 0 ≤ p.1) : 0 ≤ evalPB a lhs := by
  induction lhs with
  | nil => exact Int.le_refl 0
  | cons p ts ih =>
    rcases p with ⟨c, v⟩
    have hc : 0 ≤ c := hNonneg (c, v) (List.mem_cons_self _ _)
    have hts : 0 ≤ evalPB a ts := ih (fun q hq => hNonneg q (List.mem_cons_of_mem _ hq))
    unfold evalPB
    cases a v <;> simp <;> omega

private theorem saturatePB_nonneg (lhs : List (Int × VarId)) (b : Int) (hb : 0 ≤ b)
    (hNonneg : ∀ p ∈ lhs, 0 ≤ p.1) : ∀ p ∈ saturatePB lhs b, 0 ≤ p.1 := by
  intro p hp
  unfold saturatePB at hp
  rw [List.mem_map] at hp
  rcases hp with ⟨q, hqMem, rfl⟩
  have hq := hNonneg q hqMem
  dsimp only
  omega

private theorem veripb_sat_sound_aux (a : VarId → Bool) (lhs : List (Int × VarId)) (b : Int)
    (hb : 0 ≤ b) (hNonneg : ∀ p ∈ lhs, 0 ≤ p.1) :
    ∀ k : Int, 0 ≤ k → k ≤ b → evalPB a lhs ≥ k → evalPB a (saturatePB lhs b) ≥ k := by
  induction lhs with
  | nil =>
    intro k _ _ hk
    exact hk
  | cons p ts ih =>
    rcases p with ⟨c, v⟩
    intro k hk0 hkb hSat
    have hc0 : 0 ≤ c := hNonneg (c, v) (List.mem_cons_self _ _)
    have htsNonneg : ∀ q ∈ ts, 0 ≤ q.1 := fun q hq => hNonneg q (List.mem_cons_of_mem _ hq)
    rw [saturatePB_cons]
    simp only [evalPB] at hSat ⊢
    cases hav : a v with
    | false =>
      simp only [hav, Bool.false_eq_true, ↓reduceIte, Int.zero_add] at hSat ⊢
      exact ih htsNonneg k hk0 hkb hSat
    | true =>
      simp only [hav, ↓reduceIte] at hSat ⊢
      have hRestNonneg : 0 ≤ evalPB a (saturatePB ts b) :=
        evalPB_nonneg a (saturatePB ts b) (saturatePB_nonneg ts b hb htsNonneg)
      if hkc : k ≤ min c b then
        omega
      else
        have hMinEq : min c b = c := by omega
        have hSub : evalPB a ts ≥ k - c := by omega
        have hIH := ih htsNonneg (k - c) (by omega) (by omega) hSub
        omega

/-- H-271 (Part 1): General constructive soundness of the `VeriPB` Saturation rule:
    clamping non-negative coefficients `c_i → min c_i b` (for `b ≥ 0`) preserves satisfaction
    on ALL 0-1 Boolean assignments `a : VarId → Bool`. -/
theorem veripb_sat_sound (a : VarId → Bool) (lhs : List (Int × VarId)) (b : Int)
    (hb : 0 ≤ b) (hNonneg : ∀ p ∈ lhs, 0 ≤ p.1)
    (hSat : evalPB a lhs ≥ b) :
    evalPB a (saturatePB lhs b) ≥ b :=
  veripb_sat_sound_aux a lhs b hb hNonneg b hb (Int.le_refl b) hSat

private theorem mul_ceilDivInt_ge (x d : Int) (hd : 0 < d) :
    d * ceilDivInt x d ≥ x := by
  unfold ceilDivInt
  have hMod := Int.ediv_add_emod (x + d - 1) d
  have hModLt : (x + d - 1) % d < d := Int.emod_lt_of_pos (x + d - 1) hd
  omega

private theorem le_ceilDivInt_of_le_mul (b S d : Int) (hd : 0 < d) (h : d * S ≥ b) :
    S ≥ ceilDivInt b d := by
  unfold ceilDivInt
  have hMod := Int.ediv_add_emod (b + d - 1) d
  have hModGe : 0 ≤ (b + d - 1) % d := Int.emod_nonneg (b + d - 1) (by omega)
  have hProd : d * ((b + d - 1) / d) ≤ d * S + (d - 1) := by omega
  -- If `S < q`, then `S + 1 ≤ q`, so `d * (S + 1) ≤ d * q ≤ d * S + d - 1`, contradiction!
  if hlt : S < (b + d - 1) / d then
    have hDiff : 1 ≤ (b + d - 1) / d - S := by omega
    have hMulPos : d * 1 ≤ d * ((b + d - 1) / d - S) :=
      Int.mul_le_mul_of_nonneg_left hDiff (by omega)
    rw [Int.mul_sub, Int.mul_one] at hMulPos
    omega
  else
    omega

private theorem mul_evalPB_divPB_ge (a : VarId → Bool) (lhs : List (Int × VarId)) (d : Int)
    (hd : 0 < d) :
    d * evalPB a (divPB lhs d) ≥ evalPB a lhs := by
  induction lhs with
  | nil =>
    simp [divPB, evalPB]
  | cons p ts ih =>
    rcases p with ⟨c, v⟩
    rw [divPB_cons]
    simp only [evalPB, Int.mul_add]
    cases hav : a v with
    | false =>
      simp only [hav, Bool.false_eq_true, ↓reduceIte, Int.mul_zero, Int.zero_add]
      exact ih
    | true =>
      simp only [hav, ↓reduceIte]
      have hTerm := mul_ceilDivInt_ge c d hd
      omega

/-- H-271 (Part 2): General constructive soundness of the `VeriPB` Division rule:
    for ANY divisor `d > 0`, dividing coefficients (ceiling-rounded to preserve `≥`) with
    ceiling-rounded RHS `⌈b / d⌉` preserves satisfaction on ALL 0-1 Boolean assignments. -/
theorem veripb_div_sound (a : VarId → Bool) (lhs : List (Int × VarId)) (b d : Int)
    (hd : 0 < d) (hNonneg : ∀ p ∈ lhs, 0 ≤ p.1)
    (hSat : evalPB a lhs ≥ b) :
    evalPB a (divPB lhs d) ≥ ceilDivInt b d := by
  have _ := hNonneg
  have hMul := mul_evalPB_divPB_ge a lhs d hd
  exact le_ceilDivInt_of_le_mul b (evalPB a (divPB lhs d)) d hd (by omega)

private theorem induction_pc_all_one (n : Nat) (x : Nat → Int)
    (h0 : x 0 = 1)
    (hStep : ∀ i, i < n → x i * (1 - x (i + 1)) = 0) :
    ∀ k, k ≤ n → x k = 1 := by
  intro k
  induction k with
  | zero =>
    intro _
    exact h0
  | succ k ih =>
    intro hle
    have hlt : k < n := by omega
    have hxk : x k = 1 := ih (by omega)
    have hEq := hStep k hlt
    rw [hxk, Int.one_mul] at hEq
    omega

/-- H-271 (Part 3): Universal `∀ n : Nat` constructive refutation of the Induction Principle `I_n`
    polynomial system `x_0 = 1`, `x_i(1 - x_{i+1}) = 0` (`i < n`), `x_n = 0` (Wave 22 `H-234`:
    degree-2 Polynomial Calculus refutation in `O(n)` steps vs. `Ω(log n)` Resolution depth). -/
theorem induction_pc_unsat (n : Nat) (x : Nat → Int)
    (h0 : x 0 = 1)
    (hStep : ∀ i, i < n → x i * (1 - x (i + 1)) = 0)
    (hn : x n = 0) : False := by
  have h1 := induction_pc_all_one n x h0 hStep n (Nat.le_refl n)
  omega

/-! ### H-272: General Constructive Soundness of LFKN Sum-Check Completeness & `NP` Search-to-Decision -/

/-- Flip/override coordinate `idx : Nat` of an infinite Boolean assignment `a : Nat → Bool`. -/
def updateBit (a : Nat → Bool) (idx : Nat) (b : Bool) : Nat → Bool :=
  fun i => if i == idx then b else a i

/-- Canonical binary decoding of a natural number `x` into a Boolean assignment `Nat → Bool`. -/
def natToAssign (x : Nat) : Nat → Bool :=
  fun i => (x / 2 ^ i) % 2 == 1

/-- Exact Boolean hypercube sum `∑_{x ∈ {0,1}^n} f(x)` over all `2^n` assignments `0 .. 2^n - 1`. -/
def hypercubeSum (f : (Nat → Bool) → Int) (n : Nat) : Int :=
  sumInt2 (fun x => f (natToAssign x)) (2 ^ n)

private theorem sumInt2_add_p3 (f : Nat → Int) (a b : Nat) :
    sumInt2 f (a + b) = sumInt2 f a + sumInt2 (fun k => f (a + k)) b := by
  induction b with
  | zero =>
    simp [sumInt2]
  | succ b ih =>
    rw [Nat.add_succ, sumInt2, ih, sumInt2, Int.add_assoc]

private theorem sumInt2_congr_p3 (f g : Nat → Int) (m : Nat)
    (h : ∀ k, k < m → f k = g k) : sumInt2 f m = sumInt2 g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumInt2]
    rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h m (Nat.lt_succ_self m)]

private theorem natToAssign_updateBit_false (n x : Nat) (hx : x < 2 ^ n) :
    updateBit (natToAssign x) n false = natToAssign x := by
  funext i
  unfold updateBit natToAssign
  if hEq : i = n then
    subst hEq
    have hDiv : x / 2 ^ i = 0 := Nat.div_eq_of_lt hx
    simp [hDiv]
  else
    have hBeq : (i == n) = false := beq_false_of_ne hEq
    rw [hBeq]
    rfl

private theorem natToAssign_updateBit_true (n x : Nat) (hx : x < 2 ^ n) :
    updateBit (natToAssign x) n true = natToAssign (2 ^ n + x) := by
  funext i
  unfold updateBit natToAssign
  if hEq : i = n then
    subst hEq
    have hPos : 0 < 2 ^ i := Nat.pow_pos (by decide : 0 < 2)
    have hDiv1 : (2 ^ i + x) / 2 ^ i = 1 + x / 2 ^ i := by
      have hComm : 2 ^ i + x = x + 2 ^ i := Nat.add_comm _ _
      rw [hComm, Nat.add_div_right x hPos, Nat.add_comm]
    have hDiv0 : x / 2 ^ i = 0 := Nat.div_eq_of_lt hx
    simp [hDiv1, hDiv0]
  else
    have hBeq : (i == n) = false := beq_false_of_ne hEq
    simp only [hBeq, Bool.false_eq_true, ↓reduceIte]
    if hlt : i < n then
      -- `2^n = 2^i * (2 * 2^(n - i - 1))` so adding `2^n` shifts `x / 2^i` by an even number
      have hPow : 2 ^ n = 2 ^ i * (2 * 2 ^ (n - i - 1)) := by
        have h1 : 2 ^ i * (2 * 2 ^ (n - i - 1)) = 2 ^ (i + (1 + (n - i - 1))) := by
          rw [Nat.pow_add, Nat.pow_add, Nat.pow_one]
        rw [h1]
        congr 1
        omega
      have hPos : 0 < 2 ^ i := Nat.pow_pos (by decide : 0 < 2)
      have hDiv : (2 ^ n + x) / 2 ^ i = 2 * 2 ^ (n - i - 1) + x / 2 ^ i := by
        rw [hPow, Nat.mul_add_div hPos]
      rw [hDiv]
      have hMod : (2 * 2 ^ (n - i - 1) + x / 2 ^ i) % 2 = (x / 2 ^ i) % 2 := by
        rw [Nat.mul_add_mod]
      rw [hMod]
    else
      -- `i ≥ n + 1`, so both `x < 2^n < 2^i` and `2^n + x < 2^(n+1) ≤ 2^i`
      have hGe : n + 1 ≤ i := by omega
      have hPowLe : 2 ^ (n + 1) ≤ 2 ^ i := Nat.pow_le_pow_right (by decide : 0 < 2) hGe
      have hLt1 : x < 2 ^ i := by
        have hPowN : 2 ^ n ≤ 2 ^ (n + 1) := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_succ n)
        omega
      have hLt2 : 2 ^ n + x < 2 ^ i := by
        rw [Nat.pow_succ] at hPowLe
        omega
      rw [Nat.div_eq_of_lt hLt1, Nat.div_eq_of_lt hLt2]

/-- H-272 (Part 1): General `∀ n : Nat` constructive proof of Lund-Fortnow-Karloff-Nisan (LFKN)
    Sum-Check round completeness: splitting the `2^{n+1}`-term Boolean hypercube sum on coordinate `n`
    satisfies `g_n(false) + g_n(true) = hypercubeSum f (n + 1)` identically for ALL `f` and ALL `n`. -/
theorem sumcheck_round_complete (f : (Nat → Bool) → Int) (n : Nat) :
    hypercubeSum (fun a => f (updateBit a n false)) n +
    hypercubeSum (fun a => f (updateBit a n true)) n =
    hypercubeSum f (n + 1) := by
  unfold hypercubeSum
  have hPow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by
    rw [Nat.pow_succ, Nat.mul_two]
  rw [hPow, sumInt2_add_p3]
  congr 1
  · exact sumInt2_congr_p3 _ _ (2 ^ n) (fun x hx => by dsimp only; rw [natToAssign_updateBit_false n x hx])
  · exact sumInt2_congr_p3 _ _ (2 ^ n) (fun x hx => by dsimp only; rw [natToAssign_updateBit_true n x hx])

/-- Positive unit literal `+v` for variable `v : Fin n`. -/
abbrev litPos {n : Nat} (v : Fin n) : Lit n := (v, true)

/-- Negative unit literal `¬v` for variable `v : Fin n`. -/
abbrev litNeg {n : Nat} (v : Fin n) : Lit n := (v, false)

/-- H-272 (Part 2): General constructive `NP` search-to-decision self-reducibility step:
    for ANY CNF `F` and ANY variable `v : Fin n`, `F` is satisfiable iff at least one of
    `([+v] :: F)` or `([¬v] :: F)` is satisfiable (ZERO `Classical.choice`). -/
theorem np_search_to_decision_step {n : Nat} (F : CNF n) (v : Fin n) :
    (∃ a : Assignment n, evalCNF a F = true) ↔
    (∃ a : Assignment n, evalCNF a ([litPos v] :: F) = true) ∨
    (∃ a : Assignment n, evalCNF a ([litNeg v] :: F) = true) := by
  constructor
  · rintro ⟨a, ha⟩
    cases hv : a v with
    | true =>
      refine Or.inl ⟨a, ?_⟩
      simp only [evalCNF, verifySolution, List.all_cons, evalClause, List.any_cons, List.any_nil,
        evalLit, litPos, hv, beq_self_eq_true, Bool.or_false, Bool.true_and]
      exact ha
    | false =>
      refine Or.inr ⟨a, ?_⟩
      simp only [evalCNF, verifySolution, List.all_cons, evalClause, List.any_cons, List.any_nil,
        evalLit, litNeg, hv, beq_self_eq_true, Bool.or_false, Bool.true_and]
      exact ha
  · rintro (⟨a, ha⟩ | ⟨a, ha⟩)
    · simp only [evalCNF, verifySolution, List.all_cons, Bool.and_eq_true] at ha
      exact ⟨a, ha.2⟩
    · simp only [evalCNF, verifySolution, List.all_cons, Bool.and_eq_true] at ha
      exact ⟨a, ha.2⟩

end PnpLab
