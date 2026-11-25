/-
  PnpLab.Campaign2Part1 — Wave 15 (Arc E — Lean 4.14.0 Formal Verification Sprint #1):
  10 Constructive Lean 4.14.0 Formalizations of Campaign 2 Discoveries (H-163 through H-172)

  Zero-dependency core module built strictly on `PnpLab.Basic`, `PnpLab.Resolution`,
  `PnpLab.ProofCert`, `PnpLab.Algebraic`, `PnpLab.LadermanFastCert`, and
  `PnpLab.CampaignTheorems` (Lean 4.14.0 stdlib `Init` only; ZERO `sorry`, ZERO custom
  `axiom`, ZERO `native_decide`, ZERO `Classical.choice`, `autoImplicit := false`).

  Contents (10 Hypotheses, 21 Exported Constructive Theorems):
  - H-163 (`quat_fast8_unit_correct`): Constructive verification of Wave 11 (`H-132`)
    exact unit-integer `{-1, 0, +1}` rank-8 Hamilton Quaternion algorithm (`denom = 1, nnz = 54`),
    strictly improving `quat_fast9_correct` from rank 9 to exact optimal rank 8.
  - H-164 (`connected147_3x3_correct`): Constructive verification of Wave 11 (`H-123`)
    Laderman-beating `nnz = 147, deg_Z = 5` connected rank-23 3×3 matrix multiplication scheme.
  - H-165 (`sym3_fast15_correct`): Constructive verification of Wave 11 (`H-131`)
    exact `{-1, 0, +1}` rank-15 `Sym3 × Sym3` symmetric 3×3 matrix product (`nnz = 108`).
  - H-166 (`comm3_fast20_correct`): Constructive verification of Wave 11 (`H-129`)
    exact `{-1, 0, +1}` rank-20 `3×3` matrix commutator (`sl_3`, `nnz = 187`).
  - H-167 (`huangEntry_symm`, `huangEntry_sq_eq_n_id`): General `∀ n : Nat` inductive proof
    of Huang's (2019) signed hypercube matrix symmetry and identity `A_n² = n · I` (Wave 13 `H-146`).
  - H-168 (`fooling_set_rect_at_most_one`, `fooling_set_cover_lower_bound`): General
    communication complexity fooling-set monochromatic-rectangle cover lower bound (Wave 13 `H-143`).
  - H-169 (`sperner1d_parity`, `sperner1d_exists`): General `∀ n : Nat` constructive 1D
    Sperner / `PPAD` bichromatic edge parity and existence theorems (Wave 14 `H-153`).
  - H-170 (`clause3_distinct_sat_count_eq_7`, `exists_ge_of_sum_ge`, `clause3_sat_count_eq_7`,
    `exists_assignment_seven_eighths`): General `∀ n : Nat` constructive proof of the exact
    `7/8` 3-SAT probabilistic method theorem (Wave 14 `H-156`).
  - H-171 (`mod3_e2_resonance_layers`, `mod3_e2_agree_n8_eq_219`, `mod3_n6_nonsym_beats_sym`):
    Formalization of Wave 13 `H-148`'s period-3/period-4 binomial resonance (`219/256` at `n = 8`)
    and `n = 6` non-symmetric (`54/64`) vs. symmetric (`≤ 50/64`) GF(2) quadratic separation.
  - H-172 (`ramsey_k6_unsat`, `vdw_3_3_9_unsat`, `mutilated4_unsat`, `gt5_unsat`):
    Live Lean 4.14.0 kernel UNSAT certification via `checkRevTrace_sound` + `by decide` of
    Ramsey `K_6` (`R(3,3) = 6`, 71 steps), Van der Waerden `W(2; 3, 3) = 9` (52 steps),
    Mutilated `4×4` Chessboard (34 steps), and Stålmarck `GT_5` (40 steps).
-/

import PnpLab.Basic
import PnpLab.Resolution
import PnpLab.ProofCert
import PnpLab.Algebraic
import PnpLab.LadermanFastCert
import PnpLab.CampaignTheorems

namespace PnpLab

/-! ### H-163: Wave 11 (`H-132`) Exact Unit-Integer Rank-8 Hamilton Quaternion Product (`nnz = 54`) -/

/-- Alias for schoolbook Hamilton quaternion multiplication `mulQuatNaive` from
    `PnpLab.CampaignTheorems`. -/
abbrev quatNaive : Quat → Quat → Quat := mulQuatNaive

/-- Exact optimal rank-8 `{-1, 0, +1}` integer Hamilton quaternion product (`denom = 1, nnz = 54`)
    autonomously discovered in Wave 11 (`H-132`), strictly improving `mulQuatFast9` (rank 9) to
    exact rank 8 over `{-1, 0, +1}`. -/
def quatFast8Unit (p q : Quat) : Quat :=
  let m1 := (p.w + p.x + p.y - p.z) * (q.w - q.y)
  let m2 := p.z * (q.w + q.x + q.y - q.z)
  let m3 := p.x * (q.w + q.x + q.z - q.y)
  let m4 := (p.y - p.z) * (q.w - q.z)
  let m5 := (p.x - p.y) * q.z
  let m6 := (p.w - p.z) * q.y
  let m7 := (p.w - p.x) * (q.x - q.y)
  let m8 := (p.w + p.y + p.z - p.x) * (q.x - q.z)
  { w := m1 + m5 + m6 - m3 - m4
    x := m3 + m6 + m7 - m5
    y := m2 + m4 + m6 - m5
    z := m2 + m5 + m6 + m7 - m8 }

private theorem quat_fast8_unit_w (p q : Quat) :
    (quatFast8Unit p q).w = (quatNaive p q).w := by
  simp only [quatFast8Unit, quatNaive, mulQuatNaive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem quat_fast8_unit_x (p q : Quat) :
    (quatFast8Unit p q).x = (quatNaive p q).x := by
  simp only [quatFast8Unit, quatNaive, mulQuatNaive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem quat_fast8_unit_y (p q : Quat) :
    (quatFast8Unit p q).y = (quatNaive p q).y := by
  simp only [quatFast8Unit, quatNaive, mulQuatNaive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem quat_fast8_unit_z (p q : Quat) :
    (quatFast8Unit p q).z = (quatNaive p q).z := by
  simp only [quatFast8Unit, quatNaive, mulQuatNaive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- H-163: Constructive functional correctness of our Wave 11 (`H-132`) exact unit-integer
    `{-1, 0, +1}` rank-8 Hamilton quaternion product (`denom = 1, nnz = 54`) for ALL `p, q : Quat`. -/
theorem quat_fast8_unit_correct (p q : Quat) :
    quatFast8Unit p q = quatNaive p q := by
  have hw := quat_fast8_unit_w p q
  have hx := quat_fast8_unit_x p q
  have hy := quat_fast8_unit_y p q
  have hz := quat_fast8_unit_z p q
  cases hF : quatFast8Unit p q
  cases hN : quatNaive p q
  simp only [hF, hN] at hw hx hy hz
  simp only [Quat.mk.injEq]
  exact ⟨hw, hx, hy, hz⟩

/-! ### H-164: Wave 11 (`H-123`) `nnz = 147, deg_Z = 5` Connected Rank-23 3×3 Scheme -/

/-- Exact rank-23 `{-1, 0, +1}` integer 3×3 matrix multiplication scheme with
    `nnz = 147` (strictly beating Laderman's `153` and Wave 8's `150`) and flip-graph
    collinear degree `deg_Z = 5`, discovered in Wave 11 (`H-123`). -/
def connected147Mul3 (A B : Mat3) : Mat3 :=
  let m1  := (A.a31 + A.a33) * B.a12
  let m2  := (A.a21 - A.a22 - A.a31) * (B.a11 - B.a31)
  let m3  := (A.a13 - A.a23) * (B.a31 - B.a33)
  let m4  := (A.a31 - A.a32) * (B.a12 + B.a13)
  let m5  := (A.a12 - A.a22) * (B.a21 - B.a23)
  let m6  := (A.a13 - A.a23) * (B.a31 + B.a32)
  let m7  := (A.a13 - A.a32) * (B.a12 + B.a22 + B.a33)
  let m8  := (A.a11 - A.a12) * B.a23
  let m9  := A.a32 * (B.a13 + B.a23 - B.a33)
  let m10 := (A.a21 + A.a23 - A.a31 - A.a33) * B.a31
  let m11 := (A.a11 + A.a13) * (B.a12 + B.a22)
  let m12 := A.a32 * B.a21
  let m13 := (A.a21 - A.a22 - A.a31 - A.a33) * (B.a12 + B.a31)
  let m14 := (A.a11 + A.a32) * (B.a12 + B.a13 + B.a22 + B.a23)
  let m15 := (A.a11 - A.a12) * B.a22
  let m16 := (A.a11 - A.a22) * (B.a11 + B.a12 + B.a22 + B.a23)
  let m17 := (A.a11 - A.a21) * (B.a11 - B.a13)
  let m18 := (A.a21 - A.a22) * (B.a11 + B.a12)
  let m19 := (A.a13 + A.a22) * (B.a12 + B.a22 + B.a31)
  let m20 := (A.a32 + A.a33) * (B.a12 + B.a33)
  let m21 := A.a13 * (B.a12 + B.a22 - B.a32)
  let m22 := (A.a13 + A.a33) * (B.a32 + B.a33)
  let m23 := A.a22 * (B.a11 + B.a21 - B.a31)
  { a11 := m5 + m16 + m19 + m23 - m8 - m11
    a12 := m11 - m15 - m21
    a13 := m7 + m14 - m8 - m9 - m11
    a21 := m10 + m18 + m23 - m1 - m13
    a22 := m1 + m13 + m19 - m6 - m10 - m21
    a23 := m3 + m7 + m10 + m14 + m17 + m18 - m1 - m9 - m13 - m16 - m19
    a31 := m12 + m18 - m1 - m2 - m13
    a32 := m1 + m21 + m22 - m7 - m20
    a33 := m4 + m9 + m20 - m1 }

private theorem connected147_c11 (A B : Mat3) :
    (connected147Mul3 A B).a11 = (mul3Naive A B).a11 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected147_c12 (A B : Mat3) :
    (connected147Mul3 A B).a12 = (mul3Naive A B).a12 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected147_c13 (A B : Mat3) :
    (connected147Mul3 A B).a13 = (mul3Naive A B).a13 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected147_c21 (A B : Mat3) :
    (connected147Mul3 A B).a21 = (mul3Naive A B).a21 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected147_c22 (A B : Mat3) :
    (connected147Mul3 A B).a22 = (mul3Naive A B).a22 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected147_c23 (A B : Mat3) :
    (connected147Mul3 A B).a23 = (mul3Naive A B).a23 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected147_c31 (A B : Mat3) :
    (connected147Mul3 A B).a31 = (mul3Naive A B).a31 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected147_c32 (A B : Mat3) :
    (connected147Mul3 A B).a32 = (mul3Naive A B).a32 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected147_c33 (A B : Mat3) :
    (connected147Mul3 A B).a33 = (mul3Naive A B).a33 := by
  simp only [connected147Mul3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- H-164: Constructive functional correctness of our Wave 11 (`H-123`) Laderman-beating
    `nnz = 147, deg_Z = 5` connected rank-23 3×3 scheme for ALL integer 3×3 matrices. -/
theorem connected147_3x3_correct (A B : Mat3) :
    connected147Mul3 A B = mul3Naive A B := by
  have h11 := connected147_c11 A B
  have h12 := connected147_c12 A B
  have h13 := connected147_c13 A B
  have h21 := connected147_c21 A B
  have h22 := connected147_c22 A B
  have h23 := connected147_c23 A B
  have h31 := connected147_c31 A B
  have h32 := connected147_c32 A B
  have h33 := connected147_c33 A B
  cases hC : connected147Mul3 A B
  cases hN : mul3Naive A B
  simp only [hC, hN] at h11 h12 h13 h21 h22 h23 h31 h32 h33
  simp only [Mat3.mk.injEq]
  exact ⟨h11, h12, h13, h21, h22, h23, h31, h32, h33⟩

/-! ### H-165: Wave 11 (`H-131`) Exact Rank-15 `Sym3 × Sym3` Symmetric 3×3 Product (`nnz = 108`) -/

/-- A symmetric 3×3 integer matrix parameterized by its 6 upper-triangular entries. -/
structure Sym3 where
  s11 : Int
  s12 : Int
  s13 : Int
  s22 : Int
  s23 : Int
  s33 : Int
  deriving DecidableEq

/-- Embed a symmetric 3×3 matrix `Sym3` into a full `Mat3`. -/
def sym3ToMat3 (S : Sym3) : Mat3 :=
  { a11 := S.s11, a12 := S.s12, a13 := S.s13
    a21 := S.s12, a22 := S.s22, a23 := S.s23
    a31 := S.s13, a32 := S.s23, a33 := S.s33 }

/-- Exact rank-15 `{-1, 0, +1}` integer `Sym3 × Sym3` matrix multiplication scheme (`nnz = 108`),
    autonomously discovered in Wave 11 (`H-131`), saving 8 multiplications over Laderman's 23. -/
def sym3Fast15 (S T : Sym3) : Mat3 :=
  let m1  := (S.s12 - S.s11) * (T.s13 - T.s11)
  let m2  := (S.s23 - S.s33) * (T.s13 - T.s33)
  let m3  := S.s12 * (T.s11 - T.s22 - T.s13 - T.s23)
  let m4  := (S.s11 + S.s13) * (-T.s11 - T.s12)
  let m5  := (-S.s33 - S.s13) * (-T.s33 - T.s23)
  let m6  := S.s13 * (T.s33 + T.s23 - T.s11 - T.s12)
  let m7  := (-S.s23) * (T.s33 - T.s22 - T.s12 - T.s13)
  let m8  := (S.s23 - S.s22) * (T.s22 + T.s12)
  let m9  := (S.s22 - S.s12) * (T.s22 + T.s23)
  let m10 := (S.s22 - S.s12 - S.s23) * (-T.s22 - T.s12 - T.s23)
  let m11 := (S.s23 - S.s13) * (T.s12 + T.s13 - T.s33 - T.s23)
  let m12 := (S.s11 + S.s13 - S.s12) * (T.s13 - T.s11 - T.s12)
  let m13 := (S.s23 - S.s33 - S.s13) * (T.s33 + T.s23 - T.s13)
  let m14 := (S.s12 + S.s23) * (T.s22 + T.s12 + T.s13 + T.s23)
  let m15 := (S.s13 - S.s12) * (T.s13 + T.s23 - T.s11 - T.s12)
  { a11 := m1 + m12 - m4
    a12 := m15 - m1 - m3 - m12
    a13 := m6 + m12 - m4 - m15
    a21 := m3 + m14 - m9 - m10
    a22 := m9 + m10 - m8
    a23 := m8 + m14 - m7 - m10
    a31 := m5 + m11 + m13 - m6
    a32 := m7 - m2 - m11 - m13
    a33 := m2 + m5 + m13 }

private theorem sym3_fast15_c11 (S T : Sym3) :
    (sym3Fast15 S T).a11 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a11 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_fast15_c12 (S T : Sym3) :
    (sym3Fast15 S T).a12 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a12 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_fast15_c13 (S T : Sym3) :
    (sym3Fast15 S T).a13 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a13 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_fast15_c21 (S T : Sym3) :
    (sym3Fast15 S T).a21 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a21 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_fast15_c22 (S T : Sym3) :
    (sym3Fast15 S T).a22 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a22 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_fast15_c23 (S T : Sym3) :
    (sym3Fast15 S T).a23 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a23 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_fast15_c31 (S T : Sym3) :
    (sym3Fast15 S T).a31 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a31 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_fast15_c32 (S T : Sym3) :
    (sym3Fast15 S T).a32 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a32 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_fast15_c33 (S T : Sym3) :
    (sym3Fast15 S T).a33 = (mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)).a33 := by
  simp only [sym3Fast15, mul3Naive, sym3ToMat3, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

/-- H-165: Constructive functional correctness of our Wave 11 (`H-131`) exact `{-1, 0, +1}`
    rank-15 `Sym3 × Sym3` product (`nnz = 108`) for ALL symmetric 3×3 integer matrices `S, T`. -/
theorem sym3_fast15_correct (S T : Sym3) :
    sym3Fast15 S T = mul3Naive (sym3ToMat3 S) (sym3ToMat3 T) := by
  have h11 := sym3_fast15_c11 S T
  have h12 := sym3_fast15_c12 S T
  have h13 := sym3_fast15_c13 S T
  have h21 := sym3_fast15_c21 S T
  have h22 := sym3_fast15_c22 S T
  have h23 := sym3_fast15_c23 S T
  have h31 := sym3_fast15_c31 S T
  have h32 := sym3_fast15_c32 S T
  have h33 := sym3_fast15_c33 S T
  cases hF : sym3Fast15 S T
  cases hN : mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)
  simp only [hF, hN] at h11 h12 h13 h21 h22 h23 h31 h32 h33
  simp only [Mat3.mk.injEq]
  exact ⟨h11, h12, h13, h21, h22, h23, h31, h32, h33⟩

/-! ### H-166: Wave 11 (`H-129`) Exact Rank-20 3×3 Matrix Commutator `[A, B] = AB - BA` (`sl_3`) -/

/-- Entrywise subtraction of 3×3 integer matrices. -/
def sub3 (X Y : Mat3) : Mat3 :=
  { a11 := X.a11 - Y.a11, a12 := X.a12 - Y.a12, a13 := X.a13 - Y.a13
    a21 := X.a21 - Y.a21, a22 := X.a22 - Y.a22, a23 := X.a23 - Y.a23
    a31 := X.a31 - Y.a31, a32 := X.a32 - Y.a32, a33 := X.a33 - Y.a33 }

/-- Schoolbook 3×3 matrix commutator `[A, B] = AB - BA` (`sl_3`, 54 scalar products). -/
def comm3Naive (A B : Mat3) : Mat3 :=
  sub3 (mul3Naive A B) (mul3Naive B A)

/-- Exact rank-20 `{-1, 0, +1}` integer 3×3 matrix commutator scheme (`nnz = 187`, `Tr = 0`),
    verified in Wave 11 (`H-129`), computing all 9 entries of `AB - BA` via 20 products. -/
def comm3Fast20 (A B : Mat3) : Mat3 :=
  let m1  := A.a21 * (B.a11 - B.a12 - B.a13 - B.a21 - B.a22 - B.a23)
  let m2  := (A.a11 - A.a12 - A.a13 - A.a31 - A.a32 - A.a33) * (B.a11 - B.a12 - B.a32 - B.a33)
  let m3  := (A.a13 + A.a21 + A.a23 - A.a31) * (B.a12 + B.a13 + B.a23 + B.a32)
  let m4  := (A.a11 - A.a12 - A.a31 - A.a32 - A.a33) * (B.a11 - B.a12 - B.a13 - B.a32 - B.a33)
  let m5  := (A.a21 + A.a33 - A.a22 - A.a23 - A.a31 - A.a32) * B.a23
  let m6  := (A.a21 - A.a31) * (B.a12 + B.a32)
  let m7  := A.a12 * (B.a11 - B.a13 - B.a22 - B.a23)
  let m8  := (A.a12 + A.a13 + A.a23 + A.a32) * (B.a13 + B.a21 + B.a23 - B.a31)
  let m9  := A.a23 * (B.a21 + B.a33 - B.a22 - B.a23 - B.a31 - B.a32)
  let m10 := (A.a11 - A.a12 - A.a32 - A.a33) * (B.a11 - B.a12 - B.a13 - B.a31 - B.a32 - B.a33)
  let m11 := (A.a11 - A.a12 - A.a13 - A.a21 - A.a22 - A.a23) * B.a21
  let m12 := (A.a12 + A.a32) * (B.a21 - B.a31)
  let m13 := A.a13 * B.a31
  let m14 := (A.a11 - A.a13 - A.a21 - A.a22 - A.a23) * (B.a12 + B.a21)
  let m15 := A.a32 * (B.a21 + B.a33 - B.a22 - B.a31)
  let m16 := (A.a21 + A.a33 - A.a22 - A.a23 - A.a31) * (B.a23 + B.a32)
  let m17 := (A.a21 + A.a33 - A.a22 - A.a31) * B.a32
  let m18 := (A.a11 - A.a13 - A.a22 - A.a23) * B.a12
  let m19 := (A.a12 + A.a13 + A.a21 + A.a23 + A.a32 - A.a31) * (B.a13 + B.a23)
  let m20 := A.a31 * B.a13
  let c11 := m13 + m14 - m11 - m18 - m20
  let c12 := m3 + m16 + m18 - m5 - m6 - m7 - m17 - m19
  let c13 := m2 + m5 + m6 + m17 + m19 + m20 - m3 - m4 - m16
  let c21 := m1 + m12 + m18 + m19 + m20 - m8 - m13 - m14
  let c22 := m5 + m11 + m17 + m18 - m14 - m16
  let c23 := m9 + m12 + m17 + m19 + m20 - m8 - m13 - m16
  let c31 := m10 + m11 + m12 + m18 + m20 - m4 - m6 - m14
  let c32 := m11 + m12 + m17 + m18 - m6 - m14 - m15
  { a11 := c11
    a12 := c12
    a13 := c13
    a21 := c21
    a22 := c22
    a23 := c23
    a31 := c31
    a32 := c32
    a33 := -(c11 + c22) }

private theorem comm3_fast20_c11 (A B : Mat3) :
    (comm3Fast20 A B).a11 = (comm3Naive A B).a11 := by
  simp only [comm3Fast20, comm3Naive, sub3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm B.a11 A.a11, Int.mul_comm B.a12 A.a21, Int.mul_comm B.a13 A.a31]
  omega

private theorem comm3_fast20_c12 (A B : Mat3) :
    (comm3Fast20 A B).a12 = (comm3Naive A B).a12 := by
  simp only [comm3Fast20, comm3Naive, sub3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm B.a11 A.a12, Int.mul_comm B.a12 A.a22, Int.mul_comm B.a13 A.a32]
  omega

private theorem comm3_fast20_c13 (A B : Mat3) :
    (comm3Fast20 A B).a13 = (comm3Naive A B).a13 := by
  simp only [comm3Fast20, comm3Naive, sub3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm B.a11 A.a13, Int.mul_comm B.a12 A.a23, Int.mul_comm B.a13 A.a33]
  omega

private theorem comm3_fast20_c21 (A B : Mat3) :
    (comm3Fast20 A B).a21 = (comm3Naive A B).a21 := by
  simp only [comm3Fast20, comm3Naive, sub3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm B.a21 A.a11, Int.mul_comm B.a22 A.a21, Int.mul_comm B.a23 A.a31]
  omega

private theorem comm3_fast20_c22 (A B : Mat3) :
    (comm3Fast20 A B).a22 = (comm3Naive A B).a22 := by
  simp only [comm3Fast20, comm3Naive, sub3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm B.a21 A.a12, Int.mul_comm B.a22 A.a22, Int.mul_comm B.a23 A.a32]
  omega

private theorem comm3_fast20_c23 (A B : Mat3) :
    (comm3Fast20 A B).a23 = (comm3Naive A B).a23 := by
  simp only [comm3Fast20, comm3Naive, sub3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm B.a21 A.a13, Int.mul_comm B.a22 A.a23, Int.mul_comm B.a23 A.a33]
  omega

private theorem comm3_fast20_c31 (A B : Mat3) :
    (comm3Fast20 A B).a31 = (comm3Naive A B).a31 := by
  simp only [comm3Fast20, comm3Naive, sub3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm B.a31 A.a11, Int.mul_comm B.a32 A.a21, Int.mul_comm B.a33 A.a31]
  omega

private theorem comm3_fast20_c32 (A B : Mat3) :
    (comm3Fast20 A B).a32 = (comm3Naive A B).a32 := by
  simp only [comm3Fast20, comm3Naive, sub3, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm B.a31 A.a12, Int.mul_comm B.a32 A.a22, Int.mul_comm B.a33 A.a32]
  omega

private theorem comm3_trace_zero (A B : Mat3) :
    (comm3Naive A B).a11 + (comm3Naive A B).a22 + (comm3Naive A B).a33 = 0 := by
  simp only [comm3Naive, sub3, mul3Naive]
  rw [Int.mul_comm B.a11 A.a11, Int.mul_comm B.a12 A.a21, Int.mul_comm B.a13 A.a31,
      Int.mul_comm B.a21 A.a12, Int.mul_comm B.a22 A.a22, Int.mul_comm B.a23 A.a32,
      Int.mul_comm B.a31 A.a13, Int.mul_comm B.a32 A.a23, Int.mul_comm B.a33 A.a33]
  omega

private theorem comm3_fast20_c33 (A B : Mat3) :
    (comm3Fast20 A B).a33 = (comm3Naive A B).a33 := by
  have h11 := comm3_fast20_c11 A B
  have h22 := comm3_fast20_c22 A B
  have hTr := comm3_trace_zero A B
  have hDef : (comm3Fast20 A B).a33 = -((comm3Fast20 A B).a11 + (comm3Fast20 A B).a22) := rfl
  rw [hDef, h11, h22]
  omega

/-- H-166: Constructive functional correctness of our Wave 11 (`H-129`) exact `{-1, 0, +1}`
    rank-20 3×3 matrix commutator (`sl_3`) for ALL integer 3×3 matrices `A, B : Mat3`. -/
theorem comm3_fast20_correct (A B : Mat3) :
    comm3Fast20 A B = comm3Naive A B := by
  have h11 := comm3_fast20_c11 A B
  have h12 := comm3_fast20_c12 A B
  have h13 := comm3_fast20_c13 A B
  have h21 := comm3_fast20_c21 A B
  have h22 := comm3_fast20_c22 A B
  have h23 := comm3_fast20_c23 A B
  have h31 := comm3_fast20_c31 A B
  have h32 := comm3_fast20_c32 A B
  have h33 := comm3_fast20_c33 A B
  cases hF : comm3Fast20 A B
  cases hN : comm3Naive A B
  simp only [hF, hN] at h11 h12 h13 h21 h22 h23 h31 h32 h33
  simp only [Mat3.mk.injEq]
  exact ⟨h11, h12, h13, h21, h22, h23, h31, h32, h33⟩

/-! ### H-167: General `∀ n : Nat` Proof of Huang's (2019) Signed Hypercube Identity `A_n² = n · I` -/

/-- Recursive entry `A_n[u, v]` of Huang's (2019) signed `2^n × 2^n` hypercube adjacency matrix:
    `A_0 = [0]` and `A_{n+1} = [[A_n, I], [I, -A_n]]`. -/
def huangEntry : Nat → Nat → Nat → Int
  | 0, _, _ => 0
  | n + 1, u, v =>
    let h := 2 ^ n
    if u < h then
      if v < h then huangEntry n u v
      else if u + h = v then 1 else 0
    else
      if v < h then (if v + h = u then 1 else 0)
      else -huangEntry n (u - h) (v - h)

/-- Finite integer sum `∑_{k = 0}^{m - 1} f k`. -/
def sumInt (f : Nat → Int) : Nat → Int
  | 0 => 0
  | m + 1 => sumInt f m + f m

/-- Entry `(A_n²)[u, v] = ∑_{k < 2^n} A_n[u, k] · A_n[k, v]`. -/
def huangSqEntry (n u v : Nat) : Int :=
  sumInt (fun k => huangEntry n u k * huangEntry n k v) (2 ^ n)

/-- H-167 (Part 1): Huang's signed hypercube matrix `A_n` is symmetric for ALL `n, u, v : Nat`. -/
theorem huangEntry_symm : ∀ (n u v : Nat), huangEntry n u v = huangEntry n v u
  | 0, _, _ => rfl
  | n + 1, u, v => by
    unfold huangEntry
    by_cases hu : u < 2 ^ n <;> by_cases hv : v < 2 ^ n
    · simp only [hu, hv, ↓reduceIte]
      exact huangEntry_symm n u v
    · simp only [hu, hv, ↓reduceIte]
    · simp only [hu, hv, ↓reduceIte]
    · simp only [hu, hv, ↓reduceIte]
      rw [huangEntry_symm n (u - 2 ^ n) (v - 2 ^ n)]

private theorem sumInt_add (f : Nat → Int) (a b : Nat) :
    sumInt f (a + b) = sumInt f a + sumInt (fun k => f (a + k)) b := by
  induction b with
  | zero => simp [sumInt]
  | succ b ih =>
    rw [Nat.add_succ, sumInt, sumInt, ih]
    omega

private theorem sumInt_congr {f g : Nat → Int} {m : Nat} (h : ∀ k, k < m → f k = g k) :
    sumInt f m = sumInt g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumInt]
    rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h m (Nat.lt_succ_self m)]

private theorem sumInt_delta_of_ge (m idx : Nat) (c : Int) (h : m ≤ idx) :
    sumInt (fun k => if k = idx then c else 0) m = 0 := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumInt]
    have hne : m ≠ idx := by omega
    rw [if_neg hne, ih (by omega)]
    omega

private theorem sumInt_delta_eq (m idx : Nat) (c : Int) (h : idx < m) :
    sumInt (fun k => if k = idx then c else 0) m = c := by
  induction m with
  | zero => omega
  | succ m ih =>
    simp only [sumInt]
    by_cases hEq : m = idx
    · subst hEq
      rw [if_pos rfl, sumInt_delta_of_ge m m c (Nat.le_refl m)]
      omega
    · rw [if_neg hEq, ih (by omega)]
      omega

/-- H-167 (Part 2): Universal inductive proof of Huang's (2019) core matrix identity
    `A_n² = n · I_{2^n}` for ALL `n : Nat` and ALL indices `u, v < 2^n`. -/
theorem huangEntry_sq_eq_n_id :
    ∀ (n u v : Nat), u < 2 ^ n → v < 2 ^ n →
      huangSqEntry n u v = if u = v then (n : Int) else 0
  | 0, u, v, hu, hv => by
    have hu0 : u = 0 := by simp at hu; omega
    have hv0 : v = 0 := by simp at hv; omega
    subst hu0; subst hv0
    rfl
  | n + 1, u, v, hu, hv => by
    have hPow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by
      rw [Nat.pow_succ, Nat.mul_two]
    unfold huangSqEntry
    rw [hPow, sumInt_add]
    by_cases huL : u < 2 ^ n <;> by_cases hvL : v < 2 ^ n
    · have h1 : sumInt (fun k => huangEntry (n + 1) u k * huangEntry (n + 1) k v) (2 ^ n)
          = huangSqEntry n u v := by
        unfold huangSqEntry
        apply sumInt_congr
        intro k hk
        simp only [huangEntry, huL, hvL, hk, ↓reduceIte]
      have h2 : sumInt (fun k => huangEntry (n + 1) u (2 ^ n + k) * huangEntry (n + 1) (2 ^ n + k) v) (2 ^ n)
          = if u = v then 1 else 0 := by
        have hEqSum :
            sumInt (fun k => huangEntry (n + 1) u (2 ^ n + k) * huangEntry (n + 1) (2 ^ n + k) v) (2 ^ n)
            = sumInt (fun k => if k = u then (if u = v then (1 : Int) else 0) else 0) (2 ^ n) := by
          apply sumInt_congr
          intro k _
          have hkGe : ¬ (2 ^ n + k < 2 ^ n) := by omega
          simp only [huangEntry, huL, hvL, hkGe, ↓reduceIte]
          by_cases hku : k = u
          · subst hku
            have h1' : k + 2 ^ n = 2 ^ n + k := by omega
            rw [if_pos h1', if_pos rfl]
            by_cases hkv : k = v
            · subst hkv; rw [if_pos h1', if_pos rfl]; rfl
            · have h2' : ¬ (v + 2 ^ n = 2 ^ n + k) := by omega
              rw [if_neg h2', if_neg hkv]; rfl
          · have h1' : ¬ (u + 2 ^ n = 2 ^ n + k) := by omega
            rw [if_neg h1', if_neg hku]
            simp
        rw [hEqSum, sumInt_delta_eq (2 ^ n) u _ huL]
      rw [h1, h2, huangEntry_sq_eq_n_id n u v huL hvL]
      by_cases huv : u = v <;> simp [huv] <;> omega
    · have hvSub : v - 2 ^ n < 2 ^ n := by omega
      have h1 : sumInt (fun k => huangEntry (n + 1) u k * huangEntry (n + 1) k v) (2 ^ n)
          = huangEntry n u (v - 2 ^ n) := by
        have hEqSum :
            sumInt (fun k => huangEntry (n + 1) u k * huangEntry (n + 1) k v) (2 ^ n)
            = sumInt (fun k => if k = v - 2 ^ n then huangEntry n u (v - 2 ^ n) else 0) (2 ^ n) := by
          apply sumInt_congr
          intro k hk
          simp only [huangEntry, huL, hvL, hk, ↓reduceIte]
          by_cases hkv : k = v - 2 ^ n
          · subst hkv
            have heq : v - 2 ^ n + 2 ^ n = v := by omega
            rw [if_pos heq, if_pos rfl, Int.mul_one]
          · have hne : ¬ (k + 2 ^ n = v) := by omega
            rw [if_neg hne, if_neg hkv, Int.mul_zero]
        rw [hEqSum, sumInt_delta_eq (2 ^ n) (v - 2 ^ n) _ hvSub]
      have h2 : sumInt (fun k => huangEntry (n + 1) u (2 ^ n + k) * huangEntry (n + 1) (2 ^ n + k) v) (2 ^ n)
          = -huangEntry n u (v - 2 ^ n) := by
        have hEqSum :
            sumInt (fun k => huangEntry (n + 1) u (2 ^ n + k) * huangEntry (n + 1) (2 ^ n + k) v) (2 ^ n)
            = sumInt (fun k => if k = u then -huangEntry n u (v - 2 ^ n) else 0) (2 ^ n) := by
          apply sumInt_congr
          intro k _
          have hkGe : ¬ (2 ^ n + k < 2 ^ n) := by omega
          simp only [huangEntry, huL, hvL, hkGe, ↓reduceIte]
          by_cases hku : k = u
          · subst hku
            have h1' : k + 2 ^ n = 2 ^ n + k := by omega
            have hsub : 2 ^ n + k - 2 ^ n = k := by omega
            rw [if_pos h1', if_pos rfl, hsub, Int.one_mul]
          · have h1' : ¬ (u + 2 ^ n = 2 ^ n + k) := by omega
            rw [if_neg h1', if_neg hku, Int.zero_mul]
        rw [hEqSum, sumInt_delta_eq (2 ^ n) u _ huL]
      have huv : u ≠ v := by omega
      rw [h1, h2, if_neg huv]
      omega
    · have huSub : u - 2 ^ n < 2 ^ n := by omega
      have h1 : sumInt (fun k => huangEntry (n + 1) u k * huangEntry (n + 1) k v) (2 ^ n)
          = huangEntry n (u - 2 ^ n) v := by
        have hEqSum :
            sumInt (fun k => huangEntry (n + 1) u k * huangEntry (n + 1) k v) (2 ^ n)
            = sumInt (fun k => if k = u - 2 ^ n then huangEntry n (u - 2 ^ n) v else 0) (2 ^ n) := by
          apply sumInt_congr
          intro k hk
          simp only [huangEntry, huL, hvL, hk, ↓reduceIte]
          by_cases hku : k = u - 2 ^ n
          · subst hku
            have heq : u - 2 ^ n + 2 ^ n = u := by omega
            rw [if_pos heq, if_pos rfl, Int.one_mul]
          · have hne : ¬ (k + 2 ^ n = u) := by omega
            rw [if_neg hne, if_neg hku, Int.zero_mul]
        rw [hEqSum, sumInt_delta_eq (2 ^ n) (u - 2 ^ n) _ huSub]
      have h2 : sumInt (fun k => huangEntry (n + 1) u (2 ^ n + k) * huangEntry (n + 1) (2 ^ n + k) v) (2 ^ n)
          = -huangEntry n (u - 2 ^ n) v := by
        have hEqSum :
            sumInt (fun k => huangEntry (n + 1) u (2 ^ n + k) * huangEntry (n + 1) (2 ^ n + k) v) (2 ^ n)
            = sumInt (fun k => if k = v then -huangEntry n (u - 2 ^ n) v else 0) (2 ^ n) := by
          apply sumInt_congr
          intro k _
          have hkGe : ¬ (2 ^ n + k < 2 ^ n) := by omega
          simp only [huangEntry, huL, hvL, hkGe, ↓reduceIte]
          by_cases hkv : k = v
          · subst hkv
            have h1' : k + 2 ^ n = 2 ^ n + k := by omega
            have hsub : 2 ^ n + k - 2 ^ n = k := by omega
            rw [if_pos h1', if_pos rfl, hsub, Int.mul_one]
          · have h1' : ¬ (v + 2 ^ n = 2 ^ n + k) := by omega
            rw [if_neg h1', if_neg hkv, Int.mul_zero]
        rw [hEqSum, sumInt_delta_eq (2 ^ n) v _ hvL]
      have huv : u ≠ v := by omega
      rw [h1, h2, if_neg huv]
      omega
    · have huSub : u - 2 ^ n < 2 ^ n := by omega
      have hvSub : v - 2 ^ n < 2 ^ n := by omega
      have h1 : sumInt (fun k => huangEntry (n + 1) u k * huangEntry (n + 1) k v) (2 ^ n)
          = if u = v then 1 else 0 := by
        have hEqSum :
            sumInt (fun k => huangEntry (n + 1) u k * huangEntry (n + 1) k v) (2 ^ n)
            = sumInt (fun k => if k = u - 2 ^ n then (if u = v then (1 : Int) else 0) else 0) (2 ^ n) := by
          apply sumInt_congr
          intro k hk
          simp only [huangEntry, huL, hvL, hk, ↓reduceIte]
          by_cases hku : k = u - 2 ^ n
          · subst hku
            have h1' : u - 2 ^ n + 2 ^ n = u := by omega
            rw [if_pos h1', if_pos rfl]
            by_cases huv : u = v
            · subst huv; rw [if_pos h1', if_pos rfl]; rfl
            · have h2' : ¬ (u - 2 ^ n + 2 ^ n = v) := by omega
              rw [if_neg h2', if_neg huv]; rfl
          · have h1' : ¬ (k + 2 ^ n = u) := by omega
            rw [if_neg h1', if_neg hku]
            simp
        rw [hEqSum, sumInt_delta_eq (2 ^ n) (u - 2 ^ n) _ huSub]
      have h2 : sumInt (fun k => huangEntry (n + 1) u (2 ^ n + k) * huangEntry (n + 1) (2 ^ n + k) v) (2 ^ n)
          = huangSqEntry n (u - 2 ^ n) (v - 2 ^ n) := by
        unfold huangSqEntry
        apply sumInt_congr
        intro k _
        have hkGe : ¬ (2 ^ n + k < 2 ^ n) := by omega
        have hsub : 2 ^ n + k - 2 ^ n = k := by omega
        simp only [huangEntry, huL, hvL, hkGe, ↓reduceIte, hsub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      rw [h1, h2, huangEntry_sq_eq_n_id n (u - 2 ^ n) (v - 2 ^ n) huSub hvSub]
      by_cases huv : u = v
      · subst huv; simp; omega
      · have huvSub : u - 2 ^ n ≠ v - 2 ^ n := by omega
        simp [huv, huvSub]

/-! ### H-168: General Communication Complexity Fooling-Set Lower Bound (Wave 13 `H-143`) -/

/-- A combinatorial rectangle `A × B` over input spaces `α` and `β`. -/
structure MonoRect (α β : Type) where
  A : α → Prop
  B : β → Prop

/-- Membership of a pair `(x, y)` in rectangle `r = r.A × r.B`. -/
def InRect {α β : Type} (r : MonoRect α β) (p : α × β) : Prop :=
  r.A p.1 ∧ r.B p.2

/-- `r` is a `b`-monochromatic rectangle for `f : α → β → Bool`. -/
def IsMonoRect {α β : Type} (f : α → β → Bool) (r : MonoRect α β) (b : Bool) : Prop :=
  ∀ x y, r.A x → r.B y → f x y = b

/-- `S` is a `b`-fooling set for `f`: every pair evaluates to `b`, and for any two distinct
    indices `i ≠ j`, at least one cross-pair `(x_i, y_j)` or `(x_j, y_i)` evaluates to `≠ b`. -/
def IsFoolingSet {α β : Type} (f : α → β → Bool) (S : List (α × β)) (b : Bool) : Prop :=
  (∀ p ∈ S, f p.1 p.2 = b) ∧
  (∀ (i j : Nat) (hi : i < S.length) (hj : j < S.length),
    i ≠ j → f S[i].1 S[j].2 ≠ b ∨ f S[j].1 S[i].2 ≠ b)

/-- H-168 (Part 1): No `b`-monochromatic rectangle can contain two distinct elements of a
    `b`-fooling set `S`. -/
theorem fooling_set_rect_at_most_one {α β : Type} {f : α → β → Bool} {S : List (α × β)}
    {b : Bool} {r : MonoRect α β}
    (hFool : IsFoolingSet f S b) (hMono : IsMonoRect f r b)
    {i j : Nat} (hi : i < S.length) (hj : j < S.length)
    (hInI : InRect r S[i]) (hInJ : InRect r S[j]) : i = j := by
  by_cases hEq : i = j
  · exact hEq
  · rcases hFool.2 i j hi hj hEq with hNe | hNe
    · exact False.elim (hNe (hMono S[i].1 S[j].2 hInI.1 hInJ.2))
    · exact False.elim (hNe (hMono S[j].1 S[i].2 hInJ.1 hInI.2))

private theorem list_mem_split {γ : Type} {x : γ} {xs : List γ} (h : x ∈ xs) :
    ∃ pre post : List γ, xs = pre ++ x :: post := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    cases h with
    | head => exact ⟨[], ys, rfl⟩
    | tail _ hTail =>
      rcases ih hTail with ⟨pre, post, hEq⟩
      exact ⟨y :: pre, post, by rw [hEq]; rfl⟩

private theorem mem_iff_getElem {γ : Type} {x : γ} {xs : List γ} (h : x ∈ xs) :
    ∃ (i : Nat) (hi : i < xs.length), xs[i] = x := by
  induction xs with
  | nil => cases h
  | cons y ys ih =>
    cases h with
    | head => exact ⟨0, Nat.zero_lt_succ _, rfl⟩
    | tail _ hTail =>
      rcases ih hTail with ⟨i, hi, hEq⟩
      exact ⟨i + 1, Nat.succ_lt_succ hi, hEq⟩

private theorem isFoolingSet_tail {α β : Type} {f : α → β → Bool} {p : α × β}
    {S : List (α × β)} {b : Bool} (hFool : IsFoolingSet f (p :: S) b) :
    IsFoolingSet f S b := by
  refine ⟨fun q hq => hFool.1 q (List.mem_cons_of_mem p hq), ?_⟩
  intro i j hi hj hne
  exact hFool.2 (i + 1) (j + 1) (Nat.succ_lt_succ hi) (Nat.succ_lt_succ hj) (fun h => hne (Nat.succ.inj h))

/-- H-168 (Part 2): Universal Communication Complexity Fooling-Set Lower Bound:
    if a list `R` of `b`-monochromatic rectangles covers every pair in a `b`-fooling set `S`,
    then `S.length ≤ R.length` (implying `D(f) ≥ ⌈log₂ |S|⌉`). -/
theorem fooling_set_cover_lower_bound {α β : Type} {f : α → β → Bool}
    (S : List (α × β)) (R : List (MonoRect α β)) (b : Bool)
    (hFool : IsFoolingSet f S b)
    (hMono : ∀ r ∈ R, IsMonoRect f r b)
    (hCover : ∀ p ∈ S, ∃ r ∈ R, InRect r p) :
    S.length ≤ R.length := by
  induction S generalizing R with
  | nil => exact Nat.zero_le _
  | cons p ps ih =>
    rcases hCover p (List.mem_cons_self p ps) with ⟨r, hrInR, hInP⟩
    rcases list_mem_split hrInR with ⟨R₁, R₂, hRSplit⟩
    have hrMono : IsMonoRect f r b := hMono r hrInR
    have hMono' : ∀ r' ∈ R₁ ++ R₂, IsMonoRect f r' b := by
      intro r' hr'
      apply hMono r'
      rw [hRSplit]
      rcases List.mem_append.mp hr' with h1 | h2
      · exact List.mem_append_left _ h1
      · exact List.mem_append_right _ (List.mem_cons_of_mem r h2)
    have hCover' : ∀ q ∈ ps, ∃ r' ∈ R₁ ++ R₂, InRect r' q := by
      intro q hq
      rcases hCover q (List.mem_cons_of_mem p hq) with ⟨r', hr'InR, hInQ⟩
      rw [hRSplit] at hr'InR
      rcases List.mem_append.mp hr'InR with h1 | h2
      · exact ⟨r', List.mem_append_left R₂ h1, hInQ⟩
      · cases h2 with
        | head =>
          rcases mem_iff_getElem hq with ⟨j, hj, hGet⟩
          have h0 : (0 : Nat) < (p :: ps).length := Nat.zero_lt_succ _
          have hj1 : j + 1 < (p :: ps).length := Nat.succ_lt_succ hj
          have hInQ' : InRect r (p :: ps)[j + 1] := by
            change InRect r ps[j]
            rw [hGet]
            exact hInQ
          have hEq := fooling_set_rect_at_most_one hFool hrMono h0 hj1 hInP hInQ'
          cases hEq
        | tail _ hInR2 =>
          exact ⟨r', List.mem_append_right R₁ hInR2, hInQ⟩
    have hSub : ps.length ≤ (R₁ ++ R₂).length :=
      ih (R₁ ++ R₂) (isFoolingSet_tail hFool) hMono' hCover'
    rw [hRSplit, List.length_append, List.length_cons]
    rw [List.length_append] at hSub
    exact Nat.succ_le_succ hSub

/-! ### H-169: General `∀ n : Nat` 1D Sperner / `PPAD` Parity & Existence Theorems (Wave 14 `H-153`) -/

/-- Count the number of bichromatic edges `i < n` with `f i ≠ f (i + 1)` along `0 .. n`. -/
def countBichrom (f : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => countBichrom f n + (if f n != f (n + 1) then 1 else 0)

/-- H-169 (Part 1): Universal 1D Sperner Parity Theorem: for ANY coloring `f : Nat → Bool` and
    ANY `n : Nat`, the number of bichromatic edges has the same parity as `f 0 != f n`. -/
theorem sperner1d_parity (f : Nat → Bool) (n : Nat) :
    countBichrom f n % 2 = if f 0 != f n then 1 else 0 := by
  induction n with
  | zero =>
    unfold countBichrom
    cases f 0 <;> rfl
  | succ n ih =>
    unfold countBichrom
    cases h0 : f 0 <;> cases hn : f n <;> cases hn1 : f (n + 1) <;>
      simp [h0, hn, hn1] at ih ⊢ <;> omega

/-- H-169 (Part 2): Constructive 1D Sperner / `PPAD` Existence Theorem: whenever `f 0 = false`
    and `f n = true`, there exists a directed bichromatic step `i < n` with `f i = false` and
    `f (i + 1) = true`. -/
theorem sperner1d_exists (f : Nat → Bool) (n : Nat)
    (h0 : f 0 = false) (hn : f n = true) :
    ∃ i : Nat, i < n ∧ f i = false ∧ f (i + 1) = true := by
  induction n with
  | zero =>
    rw [h0] at hn
    cases hn
  | succ n ih =>
    cases hfn : f n with
    | false =>
      exact ⟨n, Nat.lt_succ_self n, hfn, hn⟩
    | true =>
      rcases ih hfn with ⟨i, hi, hfi, hfi1⟩
      exact ⟨i, Nat.lt_succ_of_lt hi, hfi, hfi1⟩

/-! ### H-170: Exact `7/8` 3-SAT Probabilistic Method Theorem (Wave 14 `H-156`) -/

/-- A 3-literal clause on `n` Boolean variables. -/
structure Clause3 (n : Nat) where
  l₁ : Lit n
  l₂ : Lit n
  l₃ : Lit n
  deriving DecidableEq

/-- Structural well-formedness: all 3 literals reference pairwise distinct variables. -/
def Clause3.IsDistinct {n : Nat} (c : Clause3 n) : Prop :=
  c.l₁.1 ≠ c.l₂.1 ∧ c.l₁.1 ≠ c.l₃.1 ∧ c.l₂.1 ≠ c.l₃.1

/-- Decidable evaluation of a 3-literal clause under Boolean assignment `a`. -/
def evalClause3 {n : Nat} (a : Assignment n) (c : Clause3 n) : Bool :=
  evalLit a c.l₁ || evalLit a c.l₂ || evalLit a c.l₃

/-- Count how many 3-clauses in `cnf` are satisfied by assignment `a`. -/
def countSat3 {n : Nat} (cnf : List (Clause3 n)) (a : Assignment n) : Nat :=
  match cnf with
  | [] => 0
  | c :: rest => (if evalClause3 a c then 1 else 0) + countSat3 rest a

/-- All 8 Boolean triples `(b₁, b₂, b₃) ∈ Bool × Bool × Bool`. -/
def allBoolTriples : List (Bool × Bool × Bool) :=
  [ (false, false, false), (false, false, true),
    (false, true, false),  (false, true, true),
    (true, false, false),  (true, false, true),
    (true, true, false),   (true, true, true) ]

/-- H-170 (Part 1): Every 3-literal clause with polarities `(p₁, p₂, p₃)` on 3 distinct variables
    is satisfied by EXACTLY 7 of the 8 local truth assignments. -/
theorem clause3_distinct_sat_count_eq_7 (p₁ p₂ p₃ : Bool) :
    (allBoolTriples.filter (fun t => (t.1 == p₁) || (t.2.1 == p₂) || (t.2.2 == p₃))).length = 7 := by
  cases p₁ <;> cases p₂ <;> cases p₃ <;> rfl

/-- Sum of `g x` across all elements `x` in a list `L`. -/
def sumListNat {α : Type} (L : List α) (g : α → Nat) : Nat :=
  match L with
  | [] => 0
  | x :: xs => g x + sumListNat xs g

/-- H-170 (Part 2): General finite averaging / pigeonhole lemma: if `L` is nonempty and
    `k * L.length ≤ d * ∑_{x ∈ L} g x`, then there exists `x ∈ L` with `k ≤ d * g x`. -/
theorem exists_ge_of_sum_ge {α : Type} (L : List α) (g : α → Nat) (k d : Nat)
    (hNe : L ≠ []) (hSum : k * L.length ≤ d * sumListNat L g) :
    ∃ x ∈ L, k ≤ d * g x := by
  induction L with
  | nil => exact False.elim (hNe rfl)
  | cons x xs ih =>
    cases xs with
    | nil =>
      simp only [List.length_singleton, sumListNat, Nat.mul_one, Nat.add_zero] at hSum
      exact ⟨x, List.mem_cons_self x [], hSum⟩
    | cons y ys =>
      by_cases hx : k ≤ d * g x
      · exact ⟨x, List.mem_cons_self x (y :: ys), hx⟩
      · have hRest : k * (y :: ys).length ≤ d * sumListNat (y :: ys) g := by
          have hL : (x :: y :: ys).length = (y :: ys).length + 1 := rfl
          have hS : sumListNat (x :: y :: ys) g = g x + sumListNat (y :: ys) g := rfl
          rw [hL, hS, Nat.mul_add, Nat.mul_one, Nat.mul_add] at hSum
          omega
        rcases ih (by intro h; cases h) hRest with ⟨z, hzMem, hzGe⟩
        exact ⟨z, List.mem_cons_of_mem x hzMem, hzGe⟩

/-- Prepend Boolean bit `b` as variable `0` onto an `n`-variable assignment `a`. -/
def consAssign {n : Nat} (b : Bool) (a : Assignment n) : Assignment (n + 1) :=
  fun i => if h : i.val = 0 then b else a ⟨i.val - 1, by omega⟩

/-- Exhaustive list of all `2^n` Boolean assignments on `Fin n`. -/
def allAssigns : (n : Nat) → List (Assignment n)
  | 0 => [fun i => Fin.elim0 i]
  | n + 1 =>
    let prev := allAssigns n
    prev.map (consAssign false) ++ prev.map (consAssign true)

private theorem allAssigns_length (n : Nat) : (allAssigns n).length = 2 ^ n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [allAssigns, List.length_append, List.length_map, ih, Nat.pow_succ, Nat.mul_two]

private theorem sumListNat_append {α : Type} (xs ys : List α) (g : α → Nat) :
    sumListNat (xs ++ ys) g = sumListNat xs g + sumListNat ys g := by
  induction xs with
  | nil => simp [sumListNat]
  | cons x xs ih =>
    change g x + sumListNat (xs ++ ys) g = (g x + sumListNat xs g) + sumListNat ys g
    rw [ih]
    omega

private theorem sumListNat_map {α β : Type} (xs : List α) (f : α → β) (g : β → Nat) :
    sumListNat (xs.map f) g = sumListNat xs (fun x => g (f x)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [List.map_cons, sumListNat, ih]

private theorem sumListNat_congr {α : Type} {xs : List α} {f g : α → Nat}
    (h : ∀ x ∈ xs, f x = g x) : sumListNat xs f = sumListNat xs g := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumListNat]
    rw [h x (List.mem_cons_self x xs), ih (fun y hy => h y (List.mem_cons_of_mem x hy))]

private theorem sumListNat_add {α : Type} (xs : List α) (f g : α → Nat) :
    sumListNat xs (fun x => f x + g x) = sumListNat xs f + sumListNat xs g := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumListNat, ih]
    omega

private theorem sumListNat_const {α : Type} (xs : List α) (c : Nat) :
    sumListNat xs (fun _ => c) = c * xs.length := by
  induction xs with
  | nil => simp [sumListNat]
  | cons x xs ih =>
    simp only [sumListNat, List.length_cons, ih]
    rw [Nat.mul_add, Nat.mul_one]
    omega

private def matchesAll {n : Nat} (a : Assignment n) (cs : List (Lit n)) : Bool :=
  cs.all (fun l => a l.1 == l.2)

private def shiftConstraints {n : Nat} : List (Lit (n + 1)) → List (Lit n)
  | [] => []
  | (v, b) :: rest =>
    if h : v.val = 0 then shiftConstraints rest
    else (⟨v.val - 1, by omega⟩, b) :: shiftConstraints rest

private theorem shiftConstraints_nodup {n : Nat} (cs : List (Lit (n + 1)))
    (hNodup : (cs.map Prod.fst).Nodup) :
    ((shiftConstraints cs).map Prod.fst).Nodup := by
  induction cs with
  | nil => exact List.Pairwise.nil
  | cons p rest ih =>
    rcases p with ⟨v, b⟩
    simp only [List.map_cons, List.nodup_cons] at hNodup
    rcases hNodup with ⟨hvNotIn, hRestNodup⟩
    unfold shiftConstraints
    split
    · exact ih hRestNodup
    · rename_i hNe0
      simp only [List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hRestNodup⟩
      intro hMem
      have hBack : ∀ (ls : List (Lit (n + 1))),
          (⟨v.val - 1, by omega⟩ : Fin n) ∈ (shiftConstraints ls).map Prod.fst →
          v ∈ ls.map Prod.fst := by
        intro ls
        induction ls with
        | nil => intro h; cases h
        | cons q qs ihq =>
          rcases q with ⟨w, bw⟩
          unfold shiftConstraints
          split
          · intro h
            exact List.mem_cons_of_mem w (ihq h)
          · rename_i hwNe0
            simp only [List.map_cons, List.mem_cons]
            rintro (hEq | hTail)
            · have hvEqw : v = w := by
                apply Fin.ext
                have hVal := congrArg Fin.val hEq
                dsimp at hVal
                omega
              exact Or.inl hvEqw
            · exact Or.inr (ihq hTail)
      exact hvNotIn (hBack rest hMem)

private theorem shiftConstraints_len_of_zero_not_mem {n : Nat} (cs : List (Lit (n + 1)))
    (hNoZero : (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) ∉ cs.map Prod.fst) :
    (shiftConstraints cs).length = cs.length := by
  induction cs with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨v, b⟩
    simp only [List.map_cons, List.mem_cons, not_or] at hNoZero
    rcases hNoZero with ⟨hvNe0, hRestNoZero⟩
    have hvValNe0 : v.val ≠ 0 := by
      intro h0
      exact hvNe0 (Fin.ext (by simp [h0]))
    unfold shiftConstraints
    rw [dif_neg hvValNe0]
    simp only [List.length_cons, ih hRestNoZero]

private theorem matchesAll_consAssign_of_zero_not_mem {n : Nat}
    (b : Bool) (a : Assignment n) (cs : List (Lit (n + 1)))
    (hNoZero : (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) ∉ cs.map Prod.fst) :
    matchesAll (consAssign b a) cs = matchesAll a (shiftConstraints cs) := by
  induction cs with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨v, bv⟩
    simp only [List.map_cons, List.mem_cons, not_or] at hNoZero
    rcases hNoZero with ⟨hvNe0, hRestNoZero⟩
    have hvValNe0 : v.val ≠ 0 := by
      intro h0
      exact hvNe0 (Fin.ext (by simp [h0]))
    have hL : matchesAll (consAssign b a) ((v, bv) :: rest) =
        ((a ⟨v.val - 1, by omega⟩ == bv) && matchesAll (consAssign b a) rest) := by
      simp [matchesAll, consAssign, dif_neg hvValNe0]
    have hS : shiftConstraints ((v, bv) :: rest) =
        (⟨v.val - 1, by omega⟩, bv) :: shiftConstraints rest := by
      simp only [shiftConstraints, dif_neg hvValNe0]
    rw [hL, hS]
    change (a ⟨v.val - 1, by omega⟩ == bv && matchesAll (consAssign b a) rest) =
      (a ⟨v.val - 1, by omega⟩ == bv && matchesAll a (shiftConstraints rest))
    rw [ih hRestNoZero]

private theorem shiftConstraints_len_of_zero_mem {n : Nat} (cs : List (Lit (n + 1)))
    (hNodup : (cs.map Prod.fst).Nodup)
    (b0 : Bool) (hZeroMem : ((⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)), b0) ∈ cs) :
    (shiftConstraints cs).length + 1 = cs.length := by
  induction cs with
  | nil => cases hZeroMem
  | cons p rest ih =>
    rcases p with ⟨v, bv⟩
    simp only [List.map_cons, List.nodup_cons] at hNodup
    rcases hNodup with ⟨hvNotIn, hRestNodup⟩
    cases hZeroMem with
    | head =>
      have hS : shiftConstraints ((⟨0, Nat.zero_lt_succ n⟩, b0) :: rest) = shiftConstraints rest := by
        simp [shiftConstraints]
      rw [hS, shiftConstraints_len_of_zero_not_mem rest hvNotIn]
      rfl
    | tail _ hTail =>
      have hvNe0 : v.val ≠ 0 := by
        intro h0
        have hvZero : v = ⟨0, Nat.zero_lt_succ n⟩ := Fin.ext h0
        subst hvZero
        exact hvNotIn (List.mem_map_of_mem Prod.fst hTail)
      have hS : shiftConstraints ((v, bv) :: rest) =
          (⟨v.val - 1, by omega⟩, bv) :: shiftConstraints rest := by
        simp only [shiftConstraints, dif_neg hvNe0]
      rw [hS]
      simp only [List.length_cons]
      have hSub := ih hRestNodup hTail
      omega

private theorem matchesAll_consAssign_of_zero_mem {n : Nat}
    (b b0 : Bool) (a : Assignment n) (cs : List (Lit (n + 1)))
    (hNodup : (cs.map Prod.fst).Nodup)
    (hZeroMem : ((⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)), b0) ∈ cs) :
    matchesAll (consAssign b a) cs = ((b == b0) && matchesAll a (shiftConstraints cs)) := by
  induction cs with
  | nil => cases hZeroMem
  | cons p rest ih =>
    rcases p with ⟨v, bv⟩
    simp only [List.map_cons, List.nodup_cons] at hNodup
    rcases hNodup with ⟨hvNotIn, hRestNodup⟩
    cases hZeroMem with
    | head =>
      have hL : matchesAll (consAssign b a) ((⟨0, Nat.zero_lt_succ n⟩, b0) :: rest) =
          ((b == b0) && matchesAll (consAssign b a) rest) := by
        simp [matchesAll, consAssign]
      have hS : shiftConstraints ((⟨0, Nat.zero_lt_succ n⟩, b0) :: rest) = shiftConstraints rest := by
        simp [shiftConstraints]
      rw [hL, hS, matchesAll_consAssign_of_zero_not_mem b a rest hvNotIn]
    | tail _ hTail =>
      have hvNe0 : v.val ≠ 0 := by
        intro h0
        have hvZero : v = ⟨0, Nat.zero_lt_succ n⟩ := Fin.ext h0
        subst hvZero
        exact hvNotIn (List.mem_map_of_mem Prod.fst hTail)
      have hL : matchesAll (consAssign b a) ((v, bv) :: rest) =
          ((a ⟨v.val - 1, by omega⟩ == bv) && matchesAll (consAssign b a) rest) := by
        simp [matchesAll, consAssign, dif_neg hvNe0]
      have hS : shiftConstraints ((v, bv) :: rest) =
          (⟨v.val - 1, by omega⟩, bv) :: shiftConstraints rest := by
        simp only [shiftConstraints, dif_neg hvNe0]
      rw [hL, hS]
      change (a ⟨v.val - 1, by omega⟩ == bv && matchesAll (consAssign b a) rest) =
        (b == b0 && (a ⟨v.val - 1, by omega⟩ == bv && matchesAll a (shiftConstraints rest)))
      rw [ih hRestNodup hTail]
      cases (a ⟨v.val - 1, by omega⟩ == bv) <;> cases (b == b0) <;>
        cases matchesAll a (shiftConstraints rest) <;> rfl

private theorem find_zero_constraint {n : Nat} (cs : List (Lit (n + 1))) :
    (∃ b0 : Bool, ((⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)), b0) ∈ cs) ∨
    (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) ∉ cs.map Prod.fst := by
  induction cs with
  | nil => exact Or.inr (by simp)
  | cons p rest ih =>
    rcases p with ⟨v, bv⟩
    by_cases hv : v = ⟨0, Nat.zero_lt_succ n⟩
    · subst hv
      exact Or.inl ⟨bv, List.mem_cons_self _ _⟩
    · rcases ih with ⟨b0, hb0⟩ | hNo
      · exact Or.inl ⟨b0, List.mem_cons_of_mem _ hb0⟩
      · right
        simp only [List.map_cons, List.mem_cons, not_or]
        exact ⟨Ne.symm hv, hNo⟩

private theorem count_matchesAll_exact :
    ∀ (n : Nat) (cs : List (Lit n)),
      (cs.map Prod.fst).Nodup →
      2 ^ cs.length * sumListNat (allAssigns n) (fun a => if matchesAll a cs then 1 else 0) = 2 ^ n
  | 0, cs, _ => by
    cases cs with
    | nil => rfl
    | cons p _ => exact Fin.elim0 p.1
  | n + 1, cs, hNodup => by
    simp only [allAssigns, sumListNat_append, sumListNat_map]
    rcases find_zero_constraint cs with ⟨b0, hZeroMem⟩ | hNoZero
    · have hLen := shiftConstraints_len_of_zero_mem cs hNodup b0 hZeroMem
      have hShiftNodup := shiftConstraints_nodup cs hNodup
      have hIH := count_matchesAll_exact n (shiftConstraints cs) hShiftNodup
      have hF : sumListNat (allAssigns n) (fun a => if matchesAll (consAssign false a) cs then 1 else 0) =
          if b0 = false then sumListNat (allAssigns n) (fun a => if matchesAll a (shiftConstraints cs) then 1 else 0) else 0 := by
        cases b0
        · simp only [↓reduceIte]
          apply sumListNat_congr
          intro a _
          rw [matchesAll_consAssign_of_zero_mem false false a cs hNodup hZeroMem]
          simp
        · simp only [Bool.true_eq_false, ↓reduceIte]
          have hZ : sumListNat (allAssigns n) (fun a => if matchesAll (consAssign false a) cs then 1 else 0)
              = sumListNat (allAssigns n) (fun _ => 0) := by
            apply sumListNat_congr
            intro a _
            rw [matchesAll_consAssign_of_zero_mem false true a cs hNodup hZeroMem]
            simp
          rw [hZ, sumListNat_const]
          simp
      have hT : sumListNat (allAssigns n) (fun a => if matchesAll (consAssign true a) cs then 1 else 0) =
          if b0 = true then sumListNat (allAssigns n) (fun a => if matchesAll a (shiftConstraints cs) then 1 else 0) else 0 := by
        cases b0
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have hZ : sumListNat (allAssigns n) (fun a => if matchesAll (consAssign true a) cs then 1 else 0)
              = sumListNat (allAssigns n) (fun _ => 0) := by
            apply sumListNat_congr
            intro a _
            rw [matchesAll_consAssign_of_zero_mem true false a cs hNodup hZeroMem]
            simp
          rw [hZ, sumListNat_const]
          simp
        · simp only [↓reduceIte]
          apply sumListNat_congr
          intro a _
          rw [matchesAll_consAssign_of_zero_mem true true a cs hNodup hZeroMem]
          simp
      rw [hF, hT, ← hLen, Nat.pow_succ, Nat.pow_succ]
      cases b0 <;> simp only [↓reduceIte, Bool.false_eq_true, Bool.true_eq_false, Nat.add_zero, Nat.zero_add]
      · rw [Nat.mul_comm (2 ^ (shiftConstraints cs).length) 2, Nat.mul_assoc, hIH, Nat.mul_comm]
      · rw [Nat.mul_comm (2 ^ (shiftConstraints cs).length) 2, Nat.mul_assoc, hIH, Nat.mul_comm]
    · have hLen := shiftConstraints_len_of_zero_not_mem cs hNoZero
      have hShiftNodup := shiftConstraints_nodup cs hNodup
      have hIH := count_matchesAll_exact n (shiftConstraints cs) hShiftNodup
      have hF : sumListNat (allAssigns n) (fun a => if matchesAll (consAssign false a) cs then 1 else 0) =
          sumListNat (allAssigns n) (fun a => if matchesAll a (shiftConstraints cs) then 1 else 0) := by
        apply sumListNat_congr
        intro a _
        rw [matchesAll_consAssign_of_zero_not_mem false a cs hNoZero]
      have hT : sumListNat (allAssigns n) (fun a => if matchesAll (consAssign true a) cs then 1 else 0) =
          sumListNat (allAssigns n) (fun a => if matchesAll a (shiftConstraints cs) then 1 else 0) := by
        apply sumListNat_congr
        intro a _
        rw [matchesAll_consAssign_of_zero_not_mem true a cs hNoZero]
      rw [hF, hT, ← hLen, Nat.pow_succ, ← Nat.mul_two, ← Nat.mul_assoc, hIH]

/-- Number of assignments among all `2^n` assignments in `allAssigns n` satisfying `c`. -/
def countSatClause3 (n : Nat) (c : Clause3 n) : Nat :=
  sumListNat (allAssigns n) (fun a => if evalClause3 a c then 1 else 0)

/-- H-170 (Part 3): Exact `7/8` hypercube satisfaction count for ANY `n : Nat` and ANY
    distinct-variable 3-clause `c : Clause3 n`: `8 * countSatClause3 n c = 7 * 2^n`. -/
theorem clause3_sat_count_eq_7 {n : Nat} (c : Clause3 n) (hDist : c.IsDistinct) :
    8 * countSatClause3 n c = 7 * 2 ^ n := by
  let cs : List (Lit n) := [(c.l₁.1, !c.l₁.2), (c.l₂.1, !c.l₂.2), (c.l₃.1, !c.l₃.2)]
  have hNodup : (cs.map Prod.fst).Nodup := by
    simp [cs, hDist.1, hDist.2.1, hDist.2.2]
  have hFalse : 8 * sumListNat (allAssigns n) (fun a => if matchesAll a cs then 1 else 0) = 2 ^ n :=
    count_matchesAll_exact n cs hNodup
  have hComp : countSatClause3 n c +
      sumListNat (allAssigns n) (fun a => if matchesAll a cs then 1 else 0) = 2 ^ n := by
    unfold countSatClause3
    rw [← sumListNat_add]
    have hOne : sumListNat (allAssigns n)
        (fun a => (if evalClause3 a c then 1 else 0) + (if matchesAll a cs then 1 else 0))
        = sumListNat (allAssigns n) (fun _ => 1) := by
      apply sumListNat_congr
      intro a _
      unfold evalClause3 evalLit matchesAll
      simp only [cs, List.all_cons, List.all_nil, Bool.and_true]
      cases a c.l₁.1 <;> cases c.l₁.2 <;>
        cases a c.l₂.1 <;> cases c.l₂.2 <;>
        cases a c.l₃.1 <;> cases c.l₃.2 <;> rfl
    rw [hOne, sumListNat_const, Nat.one_mul, allAssigns_length]
  omega

/-- H-170 (Part 4): Universal constructive Erdős/Johnson `7/8` Max-3SAT Probabilistic Method:
    for ANY `n : Nat` and ANY list `cnf` of distinct-variable 3-clauses, there EXISTS a Boolean
    assignment `a : Assignment n` satisfying at least `7/8` of the clauses
    (`8 * countSat3 cnf a ≥ 7 * cnf.length`). -/
theorem exists_assignment_seven_eighths {n : Nat} (cnf : List (Clause3 n))
    (hDist : ∀ c ∈ cnf, c.IsDistinct) :
    ∃ a : Assignment n, 8 * countSat3 cnf a ≥ 7 * cnf.length := by
  have hSum : 8 * sumListNat (allAssigns n) (countSat3 cnf) = 7 * cnf.length * 2 ^ n := by
    induction cnf with
    | nil =>
      have hZ : sumListNat (allAssigns n) (countSat3 []) = sumListNat (allAssigns n) (fun _ => 0) :=
        sumListNat_congr (fun _ _ => rfl)
      rw [hZ, sumListNat_const]
      simp
    | cons c rest ih =>
      have hc : 8 * countSatClause3 n c = 7 * 2 ^ n :=
        clause3_sat_count_eq_7 c (hDist c (List.mem_cons_self c rest))
      have hRest := ih (fun c' hc' => hDist c' (List.mem_cons_of_mem c hc'))
      have hSplit : sumListNat (allAssigns n) (countSat3 (c :: rest)) =
          countSatClause3 n c + sumListNat (allAssigns n) (countSat3 rest) := by
        unfold countSatClause3
        rw [← sumListNat_add]
        rfl
      rw [hSplit, Nat.mul_add, hc, hRest]
      simp only [List.length_cons]
      rw [Nat.mul_add, Nat.mul_one, Nat.add_mul]
      omega
  have hNe : allAssigns n ≠ [] := by
    intro hEmpty
    have hLen := allAssigns_length n
    rw [hEmpty] at hLen
    have hPos : 0 < 2 ^ n := Nat.two_pow_pos n
    simp at hLen
    omega
  have hBound : (7 * cnf.length) * (allAssigns n).length ≤ 8 * sumListNat (allAssigns n) (countSat3 cnf) := by
    rw [allAssigns_length, hSum]
    exact Nat.le_refl _
  rcases exists_ge_of_sum_ge (allAssigns n) (countSat3 cnf) (7 * cnf.length) 8 hNe hBound with ⟨a, _, ha⟩
  exact ⟨a, ha⟩

/-! ### H-171: Wave 13 (`H-148`) `MOD_3` vs. `e_2` Resonance & `n = 6` Non-Symmetric Separation -/

/-- Extract bit `i` of natural number `x`. -/
def bitAt (x i : Nat) : Bool :=
  (x / 2 ^ i) % 2 == 1

/-- Hamming weight of the low `n` bits of `x`. -/
def popcount : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, x => popcount n x + (if bitAt x n then 1 else 0)

/-- `MOD_3(x) := (popcount n x % 3 == 0)`, matching Wave 13 (`H-148`). -/
def mod3Bit (n x : Nat) : Bool :=
  popcount n x % 3 == 0

/-- Elementary symmetric degree-1 GF(2) polynomial `e_1(x) = ⊕_{i < n} x_i`. -/
def e1Linear : Nat → Nat → Bool
  | 0, _ => false
  | n + 1, x => xor (e1Linear n x) (bitAt x n)

/-- Inner XOR `⊕_{i < k} (x_i ∧ x_j)` for degree-2 GF(2) quadratic `e_2`. -/
def e2PairWith (x j : Nat) : Nat → Bool
  | 0 => false
  | i + 1 => xor (e2PairWith x j i) (bitAt x i && bitAt x j)

/-- Elementary symmetric degree-2 GF(2) quadratic `e_2(x) = ⊕_{0 ≤ i < j < n} (x_i ∧ x_j)`. -/
def e2Pairwise : Nat → Nat → Bool
  | 0, _ => false
  | n + 1, x => xor (e2Pairwise n x) (e2PairWith x n n)

/-- Depth-`k` binary-tree counter of agreements between `f` and `g` on `[base, base + 2^k)`. -/
def countAgreeTree (f g : Nat → Bool) : Nat → Nat → Nat
  | 0, base => if f base == g base then 1 else 0
  | k + 1, base => countAgreeTree f g k base + countAgreeTree f g k (base + 2 ^ k)

/-- Exact count of inputs `x ∈ [0, 2^n)` where `f x = g x`. -/
def countAgree (n : Nat) (f g : Nat → Bool) : Nat :=
  countAgreeTree f g n 0

/-- Explicit Wave 13 (`H-148`) non-symmetric degree-2 GF(2) quadratic on `n = 6`:
    `p(x) = 1 ⊕ (x₀ ⊕ x₁ ⊕ x₂ ⊕ x₃ ⊕ x₄ ⊕ x₅) ⊕ e_2(x₀, x₁, x₂, x₃, x₄)`. -/
def nonsymQuadN6 (x : Nat) : Bool :=
  xor true (xor (e1Linear 6 x) (e2Pairwise 5 x))

/-- General symmetric degree-`≤ 2` GF(2) polynomial on `n = 6`:
    `c_0 ⊕ c_1 · e_1(x) ⊕ c_2 · e_2(x)`. -/
def symQuadN6 (c0 c1 c2 : Bool) (x : Nat) : Bool :=
  xor c0 (xor (c1 && e1Linear 6 x) (c2 && e2Pairwise 6 x))

/-- H-171 (Part 1): Period-3 / Period-4 binomial layer resonance across all four central
    Hamming weights `w ∈ {3, 4, 5, 6}`: `C(w, 2) mod 2 = 1 ↔ w ≡ 0 (mod 3)`. -/
theorem mod3_e2_resonance_layers (w : Nat) (hLo : 3 ≤ w) (hHi : w ≤ 6) :
    ((w * (w - 1) / 2) % 2 == 1) = (w % 3 == 0) := by
  have hCases : w = 3 ∨ w = 4 ∨ w = 5 ∨ w = 6 := by omega
  rcases hCases with rfl | rfl | rfl | rfl <;> rfl

/-- H-171 (Part 2): Exact `n = 8` hypercube verification (`256` inputs): the degree-2 GF(2)
    quadratic `e_2(x)` agrees with `MOD_3(x)` on EXACTLY `219` of `256` inputs (`85.55%`). -/
theorem mod3_e2_agree_n8_eq_219 :
    countAgree 8 (e2Pairwise 8) (mod3Bit 8) = 219 := by
  decide

/-- H-171 (Part 3): Exact `n = 6` separation (`64` inputs): our explicit non-symmetric degree-2
    GF(2) quadratic `nonsymQuadN6` agrees with `MOD_3(x)` on `54/64` (`84.38%`), strictly beating
    EVERY symmetric `n = 6` degree-`≤ 2` GF(2) polynomial (`≤ 50/64 = 78.12%`). -/
theorem mod3_n6_nonsym_beats_sym :
    countAgree 6 nonsymQuadN6 (mod3Bit 6) = 54 ∧
    ∀ c0 c1 c2 : Bool, countAgree 6 (symQuadN6 c0 c1 c2) (mod3Bit 6) ≤ 50 := by
  decide

/-! ### H-172: Live Lean 4.14.0 Kernel UNSAT Certification of Ramsey `K_6`, `W(2;3,3) = 9`,
    Mutilated `4×4` Chessboard, and Stålmarck `GT_5` via `checkRevTrace_sound` -/

/-- Ramsey `K_6` (`R(3, 3) = 6`) baseline CNF (15 edge variables, 40 monochromatic-triangle clauses). -/
def ramseyK6CNF : CNF 15 :=
  [ [(0, true), (1, true), (5, true)],
    [(0, false), (1, false), (5, false)],
    [(0, true), (2, true), (6, true)],
    [(0, false), (2, false), (6, false)],
    [(0, true), (3, true), (7, true)],
    [(0, false), (3, false), (7, false)],
    [(0, true), (4, true), (8, true)],
    [(0, false), (4, false), (8, false)],
    [(1, true), (2, true), (9, true)],
    [(1, false), (2, false), (9, false)],
    [(1, true), (3, true), (10, true)],
    [(1, false), (3, false), (10, false)],
    [(1, true), (4, true), (11, true)],
    [(1, false), (4, false), (11, false)],
    [(2, true), (3, true), (12, true)],
    [(2, false), (3, false), (12, false)],
    [(2, true), (4, true), (13, true)],
    [(2, false), (4, false), (13, false)],
    [(3, true), (4, true), (14, true)],
    [(3, false), (4, false), (14, false)],
    [(5, true), (6, true), (9, true)],
    [(5, false), (6, false), (9, false)],
    [(5, true), (7, true), (10, true)],
    [(5, false), (7, false), (10, false)],
    [(5, true), (8, true), (11, true)],
    [(5, false), (8, false), (11, false)],
    [(6, true), (7, true), (12, true)],
    [(6, false), (7, false), (12, false)],
    [(6, true), (8, true), (13, true)],
    [(6, false), (8, false), (13, false)],
    [(7, true), (8, true), (14, true)],
    [(7, false), (8, false), (14, false)],
    [(9, true), (10, true), (12, true)],
    [(9, false), (10, false), (12, false)],
    [(9, true), (11, true), (13, true)],
    [(9, false), (11, false), (13, false)],
    [(10, true), (11, true), (14, true)],
    [(10, false), (11, false), (14, false)],
    [(12, true), (13, true), (14, true)],
    [(12, false), (13, false), (14, false)] ]

/-- Exact 71-step reverse-indexed Resolution refutation for Ramsey `K_6`. -/
def ramseyK6RevTrace : List (RevResStep 15) :=
  [ ⟨(9, false), 30, 19, [(1, false), (2, false), (5, true), (6, true)]⟩,
    ⟨(6, false), 37, 0, [(0, false), (1, false), (2, false), (5, true)]⟩,
    ⟨(10, false), 30, 19, [(1, false), (3, false), (5, true), (7, true)]⟩,
    ⟨(7, false), 37, 0, [(0, false), (1, false), (3, false), (5, true)]⟩,
    ⟨(11, false), 30, 19, [(1, false), (4, false), (5, true), (8, true)]⟩,
    ⟨(8, false), 37, 0, [(0, false), (1, false), (4, false), (5, true)]⟩,
    ⟨(14, true), 27, 6, [(3, true), (4, true), (12, false), (13, false)]⟩,
    ⟨(13, true), 30, 0, [(2, true), (3, true), (4, true), (12, false)]⟩,
    ⟨(4, true), 0, 2, [(0, false), (1, false), (2, true), (3, true), (5, true), (12, false)]⟩,
    ⟨(12, true), 34, 0, [(0, false), (1, false), (2, true), (3, true), (5, true)]⟩,
    ⟨(3, true), 0, 6, [(0, false), (1, false), (2, true), (5, true)]⟩,
    ⟨(2, true), 0, 9, [(0, false), (1, false), (5, true)]⟩,
    ⟨(5, false), 50, 0, [(0, false), (1, false)]⟩,
    ⟨(12, false), 37, 26, [(2, false), (3, false), (6, true), (7, true)]⟩,
    ⟨(7, false), 48, 0, [(0, false), (2, false), (3, false), (6, true)]⟩,
    ⟨(13, false), 37, 26, [(2, false), (4, false), (6, true), (8, true)]⟩,
    ⟨(8, false), 48, 0, [(0, false), (2, false), (4, false), (6, true)]⟩,
    ⟨(14, true), 38, 19, [(3, true), (4, true), (10, false), (11, false)]⟩,
    ⟨(11, true), 45, 0, [(1, true), (3, true), (4, true), (10, false)]⟩,
    ⟨(4, true), 0, 2, [(0, false), (1, true), (2, false), (3, true), (6, true), (10, false)]⟩,
    ⟨(10, true), 49, 0, [(0, false), (1, true), (2, false), (3, true), (6, true)]⟩,
    ⟨(3, true), 0, 6, [(0, false), (1, true), (2, false), (6, true)]⟩,
    ⟨(6, false), 58, 0, [(0, false), (1, true), (2, false)]⟩,
    ⟨(14, false), 43, 32, [(3, false), (4, false), (7, true), (8, true)]⟩,
    ⟨(8, false), 56, 0, [(0, false), (3, false), (4, false), (7, true)]⟩,
    ⟨(13, true), 48, 29, [(2, true), (4, true), (9, false), (11, false)]⟩,
    ⟨(11, true), 53, 0, [(1, true), (2, true), (4, true), (9, false)]⟩,
    ⟨(4, true), 0, 2, [(0, false), (1, true), (2, true), (3, false), (7, true), (9, false)]⟩,
    ⟨(7, false), 62, 0, [(0, false), (1, true), (2, true), (3, false), (9, false)]⟩,
    ⟨(12, true), 54, 35, [(2, true), (3, true), (9, false), (10, false)]⟩,
    ⟨(10, true), 59, 0, [(1, true), (2, true), (3, true), (9, false)]⟩,
    ⟨(3, true), 0, 2, [(0, false), (1, true), (2, true), (9, false)]⟩,
    ⟨(9, true), 63, 0, [(0, false), (1, true), (2, true)]⟩,
    ⟨(2, true), 0, 10, [(0, false), (1, true)]⟩,
    ⟨(1, true), 0, 21, [(0, false)]⟩,
    ⟨(12, false), 59, 42, [(2, false), (3, false), (9, true), (10, true)]⟩,
    ⟨(10, false), 64, 0, [(1, false), (2, false), (3, false), (9, true)]⟩,
    ⟨(13, false), 59, 42, [(2, false), (4, false), (9, true), (11, true)]⟩,
    ⟨(11, false), 64, 0, [(1, false), (2, false), (4, false), (9, true)]⟩,
    ⟨(14, true), 60, 47, [(3, true), (4, true), (7, false), (8, false)]⟩,
    ⟨(8, true), 73, 0, [(0, true), (3, true), (4, true), (7, false)]⟩,
    ⟨(4, true), 0, 2, [(0, true), (1, false), (2, false), (3, true), (7, false), (9, true)]⟩,
    ⟨(7, true), 77, 0, [(0, true), (1, false), (2, false), (3, true), (9, true)]⟩,
    ⟨(3, true), 0, 6, [(0, true), (1, false), (2, false), (9, true)]⟩,
    ⟨(9, false), 74, 0, [(0, true), (1, false), (2, false)]⟩,
    ⟨(14, false), 65, 48, [(3, false), (4, false), (10, true), (11, true)]⟩,
    ⟨(11, false), 72, 0, [(1, false), (3, false), (4, false), (10, true)]⟩,
    ⟨(13, true), 70, 57, [(2, true), (4, true), (6, false), (8, false)]⟩,
    ⟨(8, true), 81, 0, [(0, true), (2, true), (4, true), (6, false)]⟩,
    ⟨(4, true), 0, 2, [(0, true), (1, false), (2, true), (3, false), (6, false), (10, true)]⟩,
    ⟨(10, false), 78, 0, [(0, true), (1, false), (2, true), (3, false), (6, false)]⟩,
    ⟨(12, true), 76, 63, [(2, true), (3, true), (6, false), (7, false)]⟩,
    ⟨(7, true), 87, 0, [(0, true), (2, true), (3, true), (6, false)]⟩,
    ⟨(3, true), 0, 2, [(0, true), (1, false), (2, true), (6, false)]⟩,
    ⟨(6, true), 91, 0, [(0, true), (1, false), (2, true)]⟩,
    ⟨(2, true), 0, 10, [(0, true), (1, false)]⟩,
    ⟨(14, false), 76, 57, [(3, false), (4, false), (12, true), (13, true)]⟩,
    ⟨(13, false), 79, 0, [(2, false), (3, false), (4, false), (12, true)]⟩,
    ⟨(11, true), 85, 72, [(1, true), (4, true), (5, false), (8, false)]⟩,
    ⟨(8, true), 92, 0, [(0, true), (1, true), (4, true), (5, false)]⟩,
    ⟨(4, true), 0, 2, [(0, true), (1, true), (2, false), (3, false), (5, false), (12, true)]⟩,
    ⟨(12, false), 85, 0, [(0, true), (1, true), (2, false), (3, false), (5, false)]⟩,
    ⟨(10, true), 91, 78, [(1, true), (3, true), (5, false), (7, false)]⟩,
    ⟨(7, true), 98, 0, [(0, true), (1, true), (3, true), (5, false)]⟩,
    ⟨(3, true), 0, 2, [(0, true), (1, true), (2, false), (5, false)]⟩,
    ⟨(9, true), 96, 83, [(1, true), (2, true), (5, false), (6, false)]⟩,
    ⟨(6, true), 103, 0, [(0, true), (1, true), (2, true), (5, false)]⟩,
    ⟨(2, true), 0, 2, [(0, true), (1, true), (5, false)]⟩,
    ⟨(5, true), 107, 0, [(0, true), (1, true)]⟩,
    ⟨(1, true), 0, 13, [(0, true)]⟩,
    ⟨(0, true), 0, 35, []⟩ ]

/-- H-172 (Part 1): Live Lean 4.14.0 kernel-checked UNSAT certification of Ramsey `R(3, 3) = 6`
    (`K_6`, 15 vars, 40 clauses, 71 steps) via `checkRevTrace_sound` + `by decide`. -/
theorem ramsey_k6_unsat : ¬ Satisfiable ramseyK6CNF :=
  checkRevTrace_sound ramseyK6CNF ramseyK6RevTrace (by decide)

/-- Van der Waerden `W(2; 3, 3) = 9` CNF (9 color variables, 32 monochromatic 3-AP clauses). -/
def vdw339CNF : CNF 9 :=
  [ [(0, true), (1, true), (2, true)],
    [(1, true), (2, true), (3, true)],
    [(2, true), (3, true), (4, true)],
    [(3, true), (4, true), (5, true)],
    [(4, true), (5, true), (6, true)],
    [(5, true), (6, true), (7, true)],
    [(6, true), (7, true), (8, true)],
    [(0, true), (2, true), (4, true)],
    [(1, true), (3, true), (5, true)],
    [(2, true), (4, true), (6, true)],
    [(3, true), (5, true), (7, true)],
    [(4, true), (6, true), (8, true)],
    [(0, true), (3, true), (6, true)],
    [(1, true), (4, true), (7, true)],
    [(2, true), (5, true), (8, true)],
    [(0, true), (4, true), (8, true)],
    [(0, false), (1, false), (2, false)],
    [(1, false), (2, false), (3, false)],
    [(2, false), (3, false), (4, false)],
    [(3, false), (4, false), (5, false)],
    [(4, false), (5, false), (6, false)],
    [(5, false), (6, false), (7, false)],
    [(6, false), (7, false), (8, false)],
    [(0, false), (2, false), (4, false)],
    [(1, false), (3, false), (5, false)],
    [(2, false), (4, false), (6, false)],
    [(3, false), (5, false), (7, false)],
    [(4, false), (6, false), (8, false)],
    [(0, false), (3, false), (6, false)],
    [(1, false), (4, false), (7, false)],
    [(2, false), (5, false), (8, false)],
    [(0, false), (4, false), (8, false)] ]

/-- Exact 52-step reverse-indexed Resolution refutation for `W(2; 3, 3) = 9`. -/
def vdw339RevTrace : List (RevResStep 9) :=
  [ ⟨(4, true), 27, 0, [(0, false), (5, true), (6, true), (8, false)]⟩,
    ⟨(6, false), 4, 0, [(0, false), (3, false), (5, true), (8, false)]⟩,
    ⟨(8, true), 19, 0, [(0, false), (2, true), (3, false), (5, true)]⟩,
    ⟨(5, false), 10, 0, [(0, false), (1, false), (2, true), (3, false)]⟩,
    ⟨(8, true), 29, 4, [(0, false), (4, false), (6, true), (7, true)]⟩,
    ⟨(6, false), 16, 0, [(0, false), (4, false), (5, false), (7, true)]⟩,
    ⟨(5, true), 27, 0, [(0, false), (3, true), (4, false), (7, true)]⟩,
    ⟨(7, false), 9, 0, [(0, false), (1, false), (3, true), (4, false)]⟩,
    ⟨(4, true), 37, 0, [(0, false), (1, false), (2, true), (3, true)]⟩,
    ⟨(3, true), 0, 5, [(0, false), (1, false), (2, true)]⟩,
    ⟨(2, false), 25, 0, [(0, false), (1, false)]⟩,
    ⟨(6, true), 38, 14, [(0, false), (3, false), (4, true), (5, true)]⟩,
    ⟨(5, false), 17, 0, [(0, false), (3, false), (4, true), (7, false)]⟩,
    ⟨(8, true), 33, 14, [(2, false), (4, true), (5, false), (6, true)]⟩,
    ⟨(6, false), 24, 0, [(2, false), (4, true), (5, false), (7, false)]⟩,
    ⟨(5, true), 43, 0, [(2, false), (3, true), (4, true), (7, false)]⟩,
    ⟨(3, true), 0, 3, [(0, false), (2, false), (4, true), (7, false)]⟩,
    ⟨(7, true), 35, 0, [(0, false), (1, true), (2, false), (4, true)]⟩,
    ⟨(4, false), 26, 0, [(0, false), (1, true), (2, false)]⟩,
    ⟨(8, true), 36, 19, [(0, false), (2, true), (4, false), (5, true)]⟩,
    ⟨(5, false), 32, 0, [(0, false), (2, true), (3, false), (4, false)]⟩,
    ⟨(4, true), 43, 0, [(0, false), (2, true), (3, false), (6, true)]⟩,
    ⟨(6, false), 25, 0, [(0, false), (2, true), (3, false)]⟩,
    ⟨(3, true), 53, 0, [(0, false), (1, true), (2, true)]⟩,
    ⟨(2, true), 0, 5, [(0, false), (1, true)]⟩,
    ⟨(1, true), 0, 14, [(0, false)]⟩,
    ⟨(8, true), 42, 27, [(0, true), (2, false), (4, true), (5, false)]⟩,
    ⟨(5, true), 55, 0, [(0, true), (2, false), (3, true), (4, true)]⟩,
    ⟨(4, false), 34, 0, [(0, true), (2, false), (3, true), (6, false)]⟩,
    ⟨(6, true), 48, 0, [(0, true), (2, false), (3, true)]⟩,
    ⟨(3, false), 44, 0, [(0, true), (1, false), (2, false)]⟩,
    ⟨(6, true), 50, 42, [(0, true), (3, true), (4, false), (5, false)]⟩,
    ⟨(3, false), 44, 0, [(0, true), (4, false), (5, false)]⟩,
    ⟨(8, true), 50, 37, [(2, true), (4, false), (5, true), (6, false)]⟩,
    ⟨(6, true), 60, 0, [(2, true), (4, false), (5, true), (7, true)]⟩,
    ⟨(5, true), 0, 2, [(0, true), (2, true), (4, false), (7, true)]⟩,
    ⟨(7, false), 38, 0, [(0, true), (1, false), (2, true), (4, false)]⟩,
    ⟨(4, true), 61, 0, [(0, true), (1, false), (2, true)]⟩,
    ⟨(2, true), 0, 7, [(0, true), (1, false)]⟩,
    ⟨(5, true), 66, 44, [(3, false), (4, true), (6, true), (7, false)]⟩,
    ⟨(6, false), 49, 0, [(3, false), (4, true), (7, false), (8, false)]⟩,
    ⟨(8, true), 57, 0, [(0, true), (3, false), (4, true), (7, false)]⟩,
    ⟨(7, true), 60, 0, [(0, true), (1, true), (3, false), (4, true)]⟩,
    ⟨(4, false), 56, 0, [(0, true), (1, true), (2, false), (3, false)]⟩,
    ⟨(7, true), 62, 54, [(1, true), (4, true), (5, false), (6, false)]⟩,
    ⟨(4, false), 56, 0, [(1, true), (5, false), (6, false)]⟩,
    ⟨(6, true), 65, 0, [(0, true), (1, true), (3, true), (5, false)]⟩,
    ⟨(5, true), 70, 0, [(0, true), (1, true), (3, true)]⟩,
    ⟨(3, true), 0, 4, [(0, true), (1, true), (2, false)]⟩,
    ⟨(2, true), 80, 0, [(0, true), (1, true)]⟩,
    ⟨(1, true), 0, 11, [(0, true)]⟩,
    ⟨(0, true), 0, 25, []⟩ ]

/-- H-172 (Part 2): Live Lean 4.14.0 kernel-checked UNSAT certification of Van der Waerden
    `W(2; 3, 3) = 9` (9 vars, 32 clauses, 52 steps) via `checkRevTrace_sound` + `by decide`. -/
theorem vdw_3_3_9_unsat : ¬ Satisfiable vdw339CNF :=
  checkRevTrace_sound vdw339CNF vdw339RevTrace (by decide)

/-- Mutilated `4×4` Chessboard domino-tiling CNF (20 domino variables, 56 cover/AMO clauses). -/
def mutilated4CNF : CNF 20 :=
  [ [(0, true), (1, true)],
    [(0, false), (1, false)],
    [(0, true), (2, true), (3, true)],
    [(0, false), (2, false)],
    [(0, false), (3, false)],
    [(2, false), (3, false)],
    [(2, true), (4, true)],
    [(2, false), (4, false)],
    [(5, true), (6, true)],
    [(5, false), (6, false)],
    [(1, true), (5, true), (7, true), (8, true)],
    [(1, false), (5, false)],
    [(1, false), (7, false)],
    [(1, false), (8, false)],
    [(5, false), (7, false)],
    [(5, false), (8, false)],
    [(7, false), (8, false)],
    [(3, true), (7, true), (9, true), (10, true)],
    [(3, false), (7, false)],
    [(3, false), (9, false)],
    [(3, false), (10, false)],
    [(7, false), (9, false)],
    [(7, false), (10, false)],
    [(9, false), (10, false)],
    [(4, true), (9, true), (11, true)],
    [(4, false), (9, false)],
    [(4, false), (11, false)],
    [(9, false), (11, false)],
    [(6, true), (12, true), (13, true)],
    [(6, false), (12, false)],
    [(6, false), (13, false)],
    [(12, false), (13, false)],
    [(8, true), (12, true), (14, true), (15, true)],
    [(8, false), (12, false)],
    [(8, false), (14, false)],
    [(8, false), (15, false)],
    [(12, false), (14, false)],
    [(12, false), (15, false)],
    [(14, false), (15, false)],
    [(10, true), (14, true), (16, true), (17, true)],
    [(10, false), (14, false)],
    [(10, false), (16, false)],
    [(10, false), (17, false)],
    [(14, false), (16, false)],
    [(14, false), (17, false)],
    [(16, false), (17, false)],
    [(11, true), (16, true)],
    [(11, false), (16, false)],
    [(13, true), (18, true)],
    [(13, false), (18, false)],
    [(15, true), (18, true), (19, true)],
    [(15, false), (18, false)],
    [(15, false), (19, false)],
    [(18, false), (19, false)],
    [(17, true), (19, true)],
    [(17, false), (19, false)] ]

/-- Exact 34-step reverse-indexed Resolution refutation for Mutilated `4×4`. -/
def mutilated4RevTrace : List (RevResStep 20) :=
  [ ⟨(18, true), 7, 4, [(13, true), (15, false)]⟩,
    ⟨(15, true), 24, 0, [(8, true), (12, true), (13, true), (14, true)]⟩,
    ⟨(14, false), 14, 0, [(8, true), (12, true), (13, true), (16, false)]⟩,
    ⟨(13, false), 28, 0, [(6, false), (8, true), (12, true), (16, false)]⟩,
    ⟨(12, false), 30, 0, [(6, false), (8, true), (16, false)]⟩,
    ⟨(8, false), 44, 0, [(6, false), (7, false), (16, false)]⟩,
    ⟨(6, true), 53, 0, [(5, true), (7, false), (16, false)]⟩,
    ⟨(5, false), 48, 0, [(7, false), (16, false)]⟩,
    ⟨(7, true), 46, 0, [(3, true), (9, true), (10, true), (16, false)]⟩,
    ⟨(10, false), 23, 0, [(3, true), (9, true), (16, false)]⟩,
    ⟨(16, true), 19, 0, [(3, true), (9, true), (11, true)]⟩,
    ⟨(11, false), 40, 0, [(3, true), (4, false), (9, true)]⟩,
    ⟨(9, false), 42, 0, [(3, true), (4, false)]⟩,
    ⟨(4, true), 62, 0, [(2, true), (3, true)]⟩,
    ⟨(3, false), 65, 0, [(0, false), (2, true)]⟩,
    ⟨(2, false), 67, 0, [(0, false)]⟩,
    ⟨(9, true), 54, 44, [(3, true), (7, true), (10, true), (11, false)]⟩,
    ⟨(3, false), 67, 0, [(2, false), (7, true), (10, true), (11, false)]⟩,
    ⟨(2, true), 67, 0, [(4, true), (7, true), (10, true), (11, false)]⟩,
    ⟨(4, false), 48, 0, [(7, true), (10, true), (11, false)]⟩,
    ⟨(11, true), 29, 0, [(7, true), (10, true), (16, true)]⟩,
    ⟨(16, false), 33, 0, [(7, true), (10, true), (14, false)]⟩,
    ⟨(10, false), 37, 0, [(7, true), (14, false)]⟩,
    ⟨(14, true), 46, 0, [(7, true), (8, true), (12, true), (15, true)]⟩,
    ⟨(15, false), 28, 0, [(7, true), (8, true), (12, true), (18, false)]⟩,
    ⟨(18, true), 32, 0, [(7, true), (8, true), (12, true), (13, true)]⟩,
    ⟨(13, false), 51, 0, [(6, false), (7, true), (8, true), (12, true)]⟩,
    ⟨(12, false), 53, 0, [(6, false), (7, true), (8, true)]⟩,
    ⟨(8, false), 70, 0, [(1, false), (6, false), (7, true)]⟩,
    ⟨(7, false), 72, 0, [(1, false), (6, false)]⟩,
    ⟨(6, true), 77, 0, [(1, false), (5, true)]⟩,
    ⟨(5, false), 75, 0, [(1, false)]⟩,
    ⟨(1, true), 87, 0, [(0, true)]⟩,
    ⟨(0, true), 0, 17, []⟩ ]

/-- H-172 (Part 3, Bonus): Live Lean 4.14.0 kernel-checked UNSAT certification of Mutilated `4×4`
    Chessboard (20 vars, 56 clauses, 34 steps) via `checkRevTrace_sound` + `by decide`. -/
theorem mutilated4_unsat : ¬ Satisfiable mutilated4CNF :=
  checkRevTrace_sound mutilated4CNF mutilated4RevTrace (by decide)

/-- Stålmarck Ordering Principle `GT_5` CNF (20 variables, 85 clauses). -/
def gt5CNF : CNF 20 :=
  [ [(0, false), (4, false)],
    [(0, true), (4, true)],
    [(1, false), (8, false)],
    [(1, true), (8, true)],
    [(2, false), (12, false)],
    [(2, true), (12, true)],
    [(3, false), (16, false)],
    [(3, true), (16, true)],
    [(5, false), (9, false)],
    [(5, true), (9, true)],
    [(6, false), (13, false)],
    [(6, true), (13, true)],
    [(7, false), (17, false)],
    [(7, true), (17, true)],
    [(10, false), (14, false)],
    [(10, true), (14, true)],
    [(11, false), (18, false)],
    [(11, true), (18, true)],
    [(15, false), (19, false)],
    [(15, true), (19, true)],
    [(0, false), (5, false), (1, true)],
    [(0, false), (6, false), (2, true)],
    [(0, false), (7, false), (3, true)],
    [(1, false), (9, false), (0, true)],
    [(1, false), (10, false), (2, true)],
    [(1, false), (11, false), (3, true)],
    [(2, false), (13, false), (0, true)],
    [(2, false), (14, false), (1, true)],
    [(2, false), (15, false), (3, true)],
    [(3, false), (17, false), (0, true)],
    [(3, false), (18, false), (1, true)],
    [(3, false), (19, false), (2, true)],
    [(4, false), (1, false), (5, true)],
    [(4, false), (2, false), (6, true)],
    [(4, false), (3, false), (7, true)],
    [(5, false), (8, false), (4, true)],
    [(5, false), (10, false), (6, true)],
    [(5, false), (11, false), (7, true)],
    [(6, false), (12, false), (4, true)],
    [(6, false), (14, false), (5, true)],
    [(6, false), (15, false), (7, true)],
    [(7, false), (16, false), (4, true)],
    [(7, false), (18, false), (5, true)],
    [(7, false), (19, false), (6, true)],
    [(8, false), (0, false), (9, true)],
    [(8, false), (2, false), (10, true)],
    [(8, false), (3, false), (11, true)],
    [(9, false), (4, false), (8, true)],
    [(9, false), (6, false), (10, true)],
    [(9, false), (7, false), (11, true)],
    [(10, false), (12, false), (8, true)],
    [(10, false), (13, false), (9, true)],
    [(10, false), (15, false), (11, true)],
    [(11, false), (16, false), (8, true)],
    [(11, false), (17, false), (9, true)],
    [(11, false), (19, false), (10, true)],
    [(12, false), (0, false), (13, true)],
    [(12, false), (1, false), (14, true)],
    [(12, false), (3, false), (15, true)],
    [(13, false), (4, false), (12, true)],
    [(13, false), (5, false), (14, true)],
    [(13, false), (7, false), (15, true)],
    [(14, false), (8, false), (12, true)],
    [(14, false), (9, false), (13, true)],
    [(14, false), (11, false), (15, true)],
    [(15, false), (16, false), (12, true)],
    [(15, false), (17, false), (13, true)],
    [(15, false), (18, false), (14, true)],
    [(16, false), (0, false), (17, true)],
    [(16, false), (1, false), (18, true)],
    [(16, false), (2, false), (19, true)],
    [(17, false), (4, false), (16, true)],
    [(17, false), (5, false), (18, true)],
    [(17, false), (6, false), (19, true)],
    [(18, false), (8, false), (16, true)],
    [(18, false), (9, false), (17, true)],
    [(18, false), (10, false), (19, true)],
    [(19, false), (12, false), (16, true)],
    [(19, false), (13, false), (17, true)],
    [(19, false), (14, false), (18, true)],
    [(4, true), (8, true), (12, true), (16, true)],
    [(0, true), (9, true), (13, true), (17, true)],
    [(1, true), (5, true), (14, true), (18, true)],
    [(2, true), (6, true), (10, true), (19, true)],
    [(3, true), (7, true), (11, true), (15, true)] ]

/-- Exact 40-step (`(5³ - 5) / 3 = 40`) reverse-indexed Resolution refutation for `GT_5`. -/
def gt5RevTrace : List (RevResStep 20) :=
  [ ⟨(3, true), 0, 78, [(7, true), (11, true), (15, true), (16, false)]⟩,
    ⟨(7, true), 0, 44, [(4, true), (11, true), (15, true), (16, false)]⟩,
    ⟨(11, true), 0, 33, [(4, true), (8, true), (15, true), (16, false)]⟩,
    ⟨(15, true), 0, 22, [(4, true), (8, true), (12, true), (16, false)]⟩,
    ⟨(16, true), 8, 0, [(4, true), (8, true), (12, true)]⟩,
    ⟨(7, true), 5, 77, [(3, true), (11, true), (15, true), (17, false)]⟩,
    ⟨(3, true), 0, 61, [(0, true), (11, true), (15, true), (17, false)]⟩,
    ⟨(11, true), 0, 37, [(0, true), (9, true), (15, true), (17, false)]⟩,
    ⟨(15, true), 0, 26, [(0, true), (9, true), (13, true), (17, false)]⟩,
    ⟨(17, true), 12, 0, [(0, true), (9, true), (13, true)]⟩,
    ⟨(11, true), 10, 78, [(3, true), (7, true), (15, true), (18, false)]⟩,
    ⟨(3, true), 0, 65, [(1, true), (7, true), (15, true), (18, false)]⟩,
    ⟨(7, true), 0, 54, [(1, true), (5, true), (15, true), (18, false)]⟩,
    ⟨(15, true), 0, 30, [(1, true), (5, true), (14, true), (18, false)]⟩,
    ⟨(18, true), 16, 0, [(1, true), (5, true), (14, true)]⟩,
    ⟨(15, true), 15, 81, [(3, true), (7, true), (11, true), (19, false)]⟩,
    ⟨(3, true), 0, 69, [(2, true), (7, true), (11, true), (19, false)]⟩,
    ⟨(7, true), 0, 58, [(2, true), (6, true), (11, true), (19, false)]⟩,
    ⟨(11, true), 0, 47, [(2, true), (6, true), (10, true), (19, false)]⟩,
    ⟨(19, true), 20, 0, [(2, true), (6, true), (10, true)]⟩,
    ⟨(2, true), 0, 100, [(6, true), (10, true), (12, false)]⟩,
    ⟨(6, true), 0, 67, [(4, true), (10, true), (12, false)]⟩,
    ⟨(10, true), 0, 56, [(4, true), (8, true), (12, false)]⟩,
    ⟨(12, true), 18, 0, [(4, true), (8, true)]⟩,
    ⟨(6, true), 4, 98, [(2, true), (10, true), (13, false)]⟩,
    ⟨(2, true), 0, 83, [(0, true), (10, true), (13, false)]⟩,
    ⟨(10, true), 0, 59, [(0, true), (9, true), (13, false)]⟩,
    ⟨(13, true), 17, 0, [(0, true), (9, true)]⟩,
    ⟨(10, true), 8, 98, [(2, true), (6, true), (14, false)]⟩,
    ⟨(2, true), 0, 86, [(1, true), (6, true), (14, false)]⟩,
    ⟨(6, true), 0, 75, [(1, true), (5, true), (14, false)]⟩,
    ⟨(14, true), 16, 0, [(1, true), (5, true)]⟩,
    ⟨(1, true), 0, 114, [(5, true), (8, false)]⟩,
    ⟨(5, true), 0, 82, [(4, true), (8, false)]⟩,
    ⟨(8, true), 10, 0, [(4, true)]⟩,
    ⟨(5, true), 3, 111, [(1, true), (9, false)]⟩,
    ⟨(1, true), 0, 97, [(0, true), (9, false)]⟩,
    ⟨(9, true), 9, 0, [(0, true)]⟩,
    ⟨(0, true), 0, 122, [(4, false)]⟩,
    ⟨(4, true), 4, 0, []⟩ ]

/-- H-172 (Part 4, Bonus): Live Lean 4.14.0 kernel-checked UNSAT certification of Stålmarck `GT_5`
    (20 vars, 85 clauses, 40 steps) via `checkRevTrace_sound` + `by decide`. -/
theorem gt5_unsat : ¬ Satisfiable gt5CNF :=
  checkRevTrace_sound gt5CNF gt5RevTrace (by decide)

end PnpLab
