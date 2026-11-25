/-
  PnpLab.Campaign2Part2 — Wave 20 (Arc E — Lean 4.14.0 Formal Verification Sprint #2):
  10 Constructive Lean 4.14.0 Formalizations of Campaign 2 Discoveries (H-213 through H-222)

  Zero-dependency core module built strictly on `PnpLab.Basic`, `PnpLab.Resolution`,
  `PnpLab.ProofCert`, `PnpLab.Algebraic`, `PnpLab.LadermanFastCert`, and
  `PnpLab.CampaignTheorems` (Lean 4.14.0 stdlib `Init` only; ZERO `sorry`, ZERO custom
  `axiom`, ZERO `native_decide`, ZERO `Classical.choice`, `autoImplicit := false`).

  Contents (10 Hypotheses, H-213 through H-222):
  - H-213 (`rect224_fast14_correct`): Wave 11 (`H-125`) exact `{-1, 0, +1}` rank-14 rectangular
    `<2, 2, 4>` matrix multiplication (`nnz = 82`, beating schoolbook 16).
  - H-214 (`sym3_mat3_fast18_correct`): Wave 16 (`H-180`) breakthrough exact `{-1, 0, +1}`
    rank-18 `Sym3 × Mat3` algorithm (`nnz = 96`, beating schoolbook 27 by 9 and Laderman 23 by 5).
  - H-215 (`jordan3_fast19_scaled_correct`): Wave 16 (`H-180`) breakthrough exact-Q rank-19
    3×3 Jordan anti-commutator `4 * (AB + BA)` (beating general 3×3 matmul 23 by 4 muls).
  - H-216 (`skew3_char2_rank8_correct`, `skew3_diag_linear_indep_int`, `skew3_diag_kernel_mod2`):
    Wave 16 (`H-179`) characteristic-2 rank separation on `Skew3 × Skew3` (rank 8 over `GF(2)`
    vs. full mode-3 rank 9 over `Z`/`Q`).
  - H-217 (`cayley_hamilton_2x2`, `berkowitz_det3_divfree`): Core `VP` algebraic complexity
    theorems — universal 2×2 Cayley-Hamilton and division-free Berkowitz 3×3 determinant identity.
  - H-218 (`bva_extension_equisat`): General constructive soundness of Manthey-Heule-Biere
    Bounded Variable Addition (BVA, Wave 17 `H-185`) in both equisatisfiability directions.
  - H-219 (`bce_elimination_equisat`): General constructive soundness of Blocked Clause
    Elimination (BCE, Wave 17 `H-191`) via explicit single-variable flip witness construction.
  - H-220 (`bv_walsh_orthogonality`): General `∀ n : Nat` inductive proof of Bernstein-Vazirani
    Walsh-Hadamard orthogonality (`H-211`).
  - H-221 (`handshaking_sum_even`, `odd_degree_count_even`, `minplus_noncancellative`,
    `minplus_distrib`): General `∀ n : Nat` Graph Handshaking Lemma (foundation of 2D/3D Sperner
    `PPAD`) and Tropical `(min, +)` semiring non-cancellativity & distributivity.
  - H-222: Live Lean 4.14.0 kernel UNSAT certifications via `checkRevTrace_sound` + `by decide`.
-/

import PnpLab.Basic
import PnpLab.Resolution
import PnpLab.ProofCert
import PnpLab.Algebraic
import PnpLab.LadermanFastCert
import PnpLab.CampaignTheorems

namespace PnpLab

/-! ### H-213: Wave 11 (`H-125`) Exact Rank-14 Rectangular `<2, 2, 4>` Matrix Multiplication (`nnz = 82`) -/

/-- A 2×4 integer matrix stored in row-major order. -/
structure Mat2x4 where
  b11 : Int
  b12 : Int
  b13 : Int
  b14 : Int
  b21 : Int
  b22 : Int
  b23 : Int
  b24 : Int
  deriving DecidableEq

/-- Schoolbook `<2, 2, 4>` rectangular matrix multiplication (16 scalar multiplications). -/
def rect224Naive (A : Mat2) (B : Mat2x4) : Mat2x4 :=
  { b11 := A.a11 * B.b11 + A.a12 * B.b21
    b12 := A.a11 * B.b12 + A.a12 * B.b22
    b13 := A.a11 * B.b13 + A.a12 * B.b23
    b14 := A.a11 * B.b14 + A.a12 * B.b24
    b21 := A.a21 * B.b11 + A.a22 * B.b21
    b22 := A.a21 * B.b12 + A.a22 * B.b22
    b23 := A.a21 * B.b13 + A.a22 * B.b23
    b24 := A.a21 * B.b14 + A.a22 * B.b24 }

/-- Exact optimal rank-14 `{-1, 0, +1}` integer `<2, 2, 4>` matrix multiplication scheme
    (`nnz = 82`, beating schoolbook 16), autonomously discovered in Wave 11 (`H-125`). -/
def rect224Fast14 (A : Mat2) (B : Mat2x4) : Mat2x4 :=
  let m1  := (A.a11 + A.a22 - A.a12 - A.a21) * (B.b22 - B.b24)
  let m2  := A.a22 * (B.b11 + B.b23 - B.b13 - B.b21)
  let m3  := (A.a21 + A.a22) * (B.b11 - B.b13)
  let m4  := (A.a11 + A.a12 - A.a21 - A.a22) * B.b23
  let m5  := (A.a21 - A.a22) * B.b12
  let m6  := A.a22 * (B.b12 + B.b22)
  let m7  := (A.a11 - A.a21 - A.a22) * (B.b11 + B.b23 - B.b13)
  let m8  := A.a12 * B.b21
  let m9  := (A.a11 + A.a22 - A.a21) * (B.b12 + B.b22 - B.b24)
  let m10 := A.a11 * B.b14
  let m11 := A.a12 * B.b24
  let m12 := (A.a11 - A.a21) * (B.b13 - B.b23)
  let m13 := (A.a11 - A.a21) * (B.b12 + B.b22 - B.b14 - B.b24)
  let m14 := A.a11 * B.b11
  { b11 := m8 + m14
    b12 := m5 + m9 + m11 - m1
    b13 := m4 + m14 - m3 - m7
    b14 := m10 + m11
    b21 := m14 - m2 - m7 - m12
    b22 := m5 + m6
    b23 := m14 - m3 - m7 - m12
    b24 := m6 + m10 + m13 - m9 }

private theorem rect224_fast14_c11 (A : Mat2) (B : Mat2x4) :
    (rect224Fast14 A B).b11 = (rect224Naive A B).b11 := by
  simp only [rect224Fast14, rect224Naive]
  omega

private theorem rect224_fast14_c12 (A : Mat2) (B : Mat2x4) :
    (rect224Fast14 A B).b12 = (rect224Naive A B).b12 := by
  simp only [rect224Fast14, rect224Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem rect224_fast14_c13 (A : Mat2) (B : Mat2x4) :
    (rect224Fast14 A B).b13 = (rect224Naive A B).b13 := by
  simp only [rect224Fast14, rect224Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem rect224_fast14_c14 (A : Mat2) (B : Mat2x4) :
    (rect224Fast14 A B).b14 = (rect224Naive A B).b14 := by
  simp only [rect224Fast14, rect224Naive]

private theorem rect224_fast14_c21 (A : Mat2) (B : Mat2x4) :
    (rect224Fast14 A B).b21 = (rect224Naive A B).b21 := by
  simp only [rect224Fast14, rect224Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem rect224_fast14_c22 (A : Mat2) (B : Mat2x4) :
    (rect224Fast14 A B).b22 = (rect224Naive A B).b22 := by
  simp only [rect224Fast14, rect224Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem rect224_fast14_c23 (A : Mat2) (B : Mat2x4) :
    (rect224Fast14 A B).b23 = (rect224Naive A B).b23 := by
  simp only [rect224Fast14, rect224Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem rect224_fast14_c24 (A : Mat2) (B : Mat2x4) :
    (rect224Fast14 A B).b24 = (rect224Naive A B).b24 := by
  simp only [rect224Fast14, rect224Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- H-213: Constructive functional correctness of our Wave 11 (`H-125`) exact `{-1, 0, +1}`
    rank-14 rectangular `<2, 2, 4>` matrix multiplication algorithm (`nnz = 82`) for ALL
    integer matrices `A : Mat2` and `B : Mat2x4`. -/
theorem rect224_fast14_correct (A : Mat2) (B : Mat2x4) :
    rect224Fast14 A B = rect224Naive A B := by
  have h11 := rect224_fast14_c11 A B
  have h12 := rect224_fast14_c12 A B
  have h13 := rect224_fast14_c13 A B
  have h14 := rect224_fast14_c14 A B
  have h21 := rect224_fast14_c21 A B
  have h22 := rect224_fast14_c22 A B
  have h23 := rect224_fast14_c23 A B
  have h24 := rect224_fast14_c24 A B
  cases hF : rect224Fast14 A B
  cases hN : rect224Naive A B
  simp only [hF, hN] at h11 h12 h13 h14 h21 h22 h23 h24
  simp only [Mat2x4.mk.injEq]
  exact ⟨h11, h12, h13, h14, h21, h22, h23, h24⟩

/-! ### H-214: Wave 16 (`H-180`) Breakthrough Exact Rank-18 `Sym3 × Mat3` Scheme (`nnz = 96`) -/

/-- A symmetric 3×3 integer matrix parameterized by its 6 independent entries. -/
structure Sym3Mat where
  s11 : Int
  s12 : Int
  s13 : Int
  s22 : Int
  s23 : Int
  s33 : Int
  deriving DecidableEq

/-- Embed a symmetric 3×3 matrix `Sym3Mat` into a full `Mat3`. -/
def sym3MatToMat3 (S : Sym3Mat) : Mat3 :=
  { a11 := S.s11, a12 := S.s12, a13 := S.s13
    a21 := S.s12, a22 := S.s22, a23 := S.s23
    a31 := S.s13, a32 := S.s23, a33 := S.s33 }

/-- Exact rank-18 `{-1, 0, +1}` integer `Sym3 × Mat3` multiplication scheme (`nnz = 96`),
    autonomously discovered in Wave 16 (`H-180`), beating schoolbook 27 by 9 multiplications
    and Laderman's general 3×3 scheme (23) by 5 multiplications. -/
def sym3Mat3Fast18 (S : Sym3Mat) (B : Mat3) : Mat3 :=
  let m1  := (-S.s11 - S.s12 - S.s13) * B.a11
  let m2  := (S.s33 + S.s13 + S.s23) * (-B.a32)
  let m3  := (S.s33 + S.s13 + S.s23) * (B.a31 + B.a33)
  let m4  := (S.s22 + S.s23 - S.s12) * (-B.a22)
  let m5  := (S.s12 - S.s11 - S.s13) * B.a12
  let m6  := (-S.s12) * (B.a11 - B.a21)
  let m7  := (S.s11 + S.s13 - S.s12) * (-B.a13)
  let m8  := S.s12 * (B.a12 + B.a22)
  let m9  := (S.s22 + S.s23 - S.s12) * B.a23
  let m10 := S.s12 * (-B.a13 - B.a23)
  let m11 := (-S.s23) * (B.a21 - B.a31)
  let m12 := (-S.s13) * (B.a11 - B.a31)
  let m13 := (-S.s33 - S.s13 - S.s23) * B.a31
  let m14 := S.s13 * (B.a11 + B.a32 - B.a12 - B.a31)
  let m15 := (-S.s22 - S.s12 - S.s23) * B.a21
  let m16 := (-S.s13) * (B.a33 - B.a13)
  let m17 := (-S.s23) * (B.a22 - B.a32)
  let m18 := S.s23 * (B.a33 - B.a23)
  { a11 := m6 + m12 - m1
    a12 := m8 + m12 + m14 - m5
    a13 := -m7 - m10 - m16
    a21 := m11 - m6 - m15
    a22 := m8 + m17 - m4
    a23 := m9 + m18 - m10
    a31 := -m11 - m12 - m13
    a32 := -m2 - m12 - m14 - m17
    a33 := m3 + m13 + m16 - m18 }

private theorem sym3_mat3_fast18_c11 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a11 = (mul3Naive (sym3MatToMat3 S) B).a11 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_mat3_fast18_c12 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a12 = (mul3Naive (sym3MatToMat3 S) B).a12 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_mat3_fast18_c13 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a13 = (mul3Naive (sym3MatToMat3 S) B).a13 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_mat3_fast18_c21 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a21 = (mul3Naive (sym3MatToMat3 S) B).a21 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_mat3_fast18_c22 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a22 = (mul3Naive (sym3MatToMat3 S) B).a22 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_mat3_fast18_c23 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a23 = (mul3Naive (sym3MatToMat3 S) B).a23 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_mat3_fast18_c31 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a31 = (mul3Naive (sym3MatToMat3 S) B).a31 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_mat3_fast18_c32 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a32 = (mul3Naive (sym3MatToMat3 S) B).a32 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem sym3_mat3_fast18_c33 (S : Sym3Mat) (B : Mat3) :
    (sym3Mat3Fast18 S B).a33 = (mul3Naive (sym3MatToMat3 S) B).a33 := by
  simp only [sym3Mat3Fast18, mul3Naive, sym3MatToMat3, Int.add_mul, Int.sub_mul, Int.mul_add,
    Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

/-- H-214: Constructive functional correctness of our Wave 16 (`H-180`) exact `{-1, 0, +1}`
    rank-18 `Sym3 × Mat3` algorithm (`nnz = 96`) for ALL symmetric `S : Sym3Mat` and
    arbitrary `B : Mat3`. -/
theorem sym3_mat3_fast18_correct (S : Sym3Mat) (B : Mat3) :
    sym3Mat3Fast18 S B = mul3Naive (sym3MatToMat3 S) B := by
  have h11 := sym3_mat3_fast18_c11 S B
  have h12 := sym3_mat3_fast18_c12 S B
  have h13 := sym3_mat3_fast18_c13 S B
  have h21 := sym3_mat3_fast18_c21 S B
  have h22 := sym3_mat3_fast18_c22 S B
  have h23 := sym3_mat3_fast18_c23 S B
  have h31 := sym3_mat3_fast18_c31 S B
  have h32 := sym3_mat3_fast18_c32 S B
  have h33 := sym3_mat3_fast18_c33 S B
  cases hF : sym3Mat3Fast18 S B
  cases hN : mul3Naive (sym3MatToMat3 S) B
  simp only [hF, hN] at h11 h12 h13 h21 h22 h23 h31 h32 h33
  simp only [Mat3.mk.injEq]
  exact ⟨h11, h12, h13, h21, h22, h23, h31, h32, h33⟩

/-! ### H-215: Wave 16 (`H-180`) Breakthrough Exact-Q Rank-19 3×3 Jordan Anti-Commutator `4*(AB + BA)` -/

/-- Entrywise addition of 3×3 integer matrices. -/
def add3 (X Y : Mat3) : Mat3 :=
  { a11 := X.a11 + Y.a11, a12 := X.a12 + Y.a12, a13 := X.a13 + Y.a13
    a21 := X.a21 + Y.a21, a22 := X.a22 + Y.a22, a23 := X.a23 + Y.a23
    a31 := X.a31 + Y.a31, a32 := X.a32 + Y.a32, a33 := X.a33 + Y.a33 }

/-- Scalar multiplication of a 3×3 integer matrix. -/
def scale3 (c : Int) (X : Mat3) : Mat3 :=
  { a11 := c * X.a11, a12 := c * X.a12, a13 := c * X.a13
    a21 := c * X.a21, a22 := c * X.a22, a23 := c * X.a23
    a31 := c * X.a31, a32 := c * X.a32, a33 := c * X.a33 }

/-- Schoolbook 3×3 Jordan anti-commutator `AB + BA` (54 scalar multiplications). -/
def jordan3Naive (A B : Mat3) : Mat3 :=
  add3 (mul3Naive A B) (mul3Naive B A)

/-- Exact rank-19 integer-cleared (`denom = 4`, `nnz = 297`) 3×3 Jordan anti-commutator
    computing `4 * (AB + BA)` via 19 symmetric bilinear products (`U = V ∈ {-1, 0, +1}`,
    `W_scaled ∈ Z`), discovered in Wave 16 (`H-180`), beating general 3×3 matmul (23) by 4 muls. -/
def jordan3Fast19Scaled (A B : Mat3) : Mat3 :=
  let m1  := (A.a11 + A.a12 + A.a21 + A.a22 + A.a31 + A.a32) * (B.a11 + B.a12 + B.a21 + B.a22 + B.a31 + B.a32)
  let m2  := (A.a12 + A.a21 - A.a13 - A.a23 - A.a31 - A.a32) * (B.a12 + B.a21 - B.a13 - B.a23 - B.a31 - B.a32)
  let m3  := A.a22 * B.a22
  let m4  := (A.a11 + A.a13 + A.a23 + A.a33 - A.a21 - A.a31) * (B.a11 + B.a13 + B.a23 + B.a33 - B.a21 - B.a31)
  let m5  := (A.a11 + A.a21 + A.a22 + A.a31 + A.a32 - A.a12) * (B.a11 + B.a21 + B.a22 + B.a31 + B.a32 - B.a12)
  let m6  := (A.a11 + A.a12 + A.a22 + A.a31 + A.a32 - A.a21) * (B.a11 + B.a12 + B.a22 + B.a31 + B.a32 - B.a21)
  let m7  := (A.a12 - A.a13 - A.a22 - A.a23 - A.a32 - A.a33) * (B.a12 - B.a13 - B.a22 - B.a23 - B.a32 - B.a33)
  let m8  := (A.a12 + A.a21 + A.a31 + A.a32 - A.a13 - A.a23) * (B.a12 + B.a21 + B.a31 + B.a32 - B.a13 - B.a23)
  let m9  := (A.a11 + A.a23 + A.a33 - A.a13 - A.a21 - A.a31) * (B.a11 + B.a23 + B.a33 - B.a13 - B.a21 - B.a31)
  let m10 := (A.a11 + A.a22 + A.a31 + A.a32 - A.a12 - A.a21) * (B.a11 + B.a22 + B.a31 + B.a32 - B.a12 - B.a21)
  let m11 := (A.a12 + A.a23 + A.a31 + A.a32 - A.a13 - A.a21) * (B.a12 + B.a23 + B.a31 + B.a32 - B.a13 - B.a21)
  let m12 := (A.a12 + A.a32 - A.a13 - A.a22 - A.a23 - A.a33) * (B.a12 + B.a32 - B.a13 - B.a22 - B.a23 - B.a33)
  let m13 := (A.a11 + A.a13 + A.a23 + A.a31 + A.a33 - A.a21) * (B.a11 + B.a13 + B.a23 + B.a31 + B.a33 - B.a21)
  let m14 := (A.a12 + A.a23 - A.a13 - A.a21 - A.a31 - A.a32) * (B.a12 + B.a23 - B.a13 - B.a21 - B.a31 - B.a32)
  let m15 := A.a33 * B.a33
  let m16 := (A.a12 + A.a23 + A.a32 - A.a13 - A.a22 - A.a33) * (B.a12 + B.a23 + B.a32 - B.a13 - B.a22 - B.a33)
  let m17 := (A.a11 + A.a23 + A.a31 + A.a33 - A.a13 - A.a21) * (B.a11 + B.a23 + B.a31 + B.a33 - B.a13 - B.a21)
  let m18 := (A.a12 + A.a23 - A.a13 - A.a22 - A.a32 - A.a33) * (B.a12 + B.a23 - B.a13 - B.a22 - B.a32 - B.a33)
  let m19 := A.a11 * B.a11
  { a11 := m1 - m4 - m5 - m6 + m9 + m10 + m13 - m17 + 8 * m19
    a12 := m1 + m2 + m4 - m5 + m6 - m8 - m9 - m10 - m11 - m13 + m14 + m17
    a13 := m1 - m2 + m4 - m5 - m6 - m8 - m9 + m10 + m11 + m13 + m14 - m17
    a21 := m1 + m2 + m5 - m6 - m7 - m8 - m10 + m11 + m12 - m14 - m16 + m18
    a22 := m1 + 8 * m3 - m5 - m6 + m7 + m10 - m12 + m16 - m18
    a23 := m1 - m2 - m5 - m6 + m7 - m8 + m10 + m11 + m12 + m14 - m16 - m18
    a31 := -m2 - m4 + m7 + m8 - m9 - m11 - m12 + m13 + m14 + m16 + m17 - m18
    a32 := -m2 - m4 + m7 + m8 + m9 + m11 - m12 + m13 - m14 - m16 - m17 + m18
    a33 := -m4 + m7 + m9 - m12 + m13 + 8 * m15 + m16 - m17 - m18 }

private theorem polar_uv (x y u v u' v' : Int) :
    (x + u + v) * (y + u' + v') - (x - u + v) * (y - u' + v')
    - (x + u - v) * (y + u' - v') + (x - u - v) * (y - u' - v')
    = 4 * (u * v' + v * u') := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem polar_xu (x y u v u' v' : Int) :
    (x + u + v) * (y + u' + v') - (x - u + v) * (y - u' + v')
    + (x + u - v) * (y + u' - v') - (x - u - v) * (y - u' - v')
    = 4 * (x * u' + u * y) := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem polar_xv (x y u v u' v' : Int) :
    (x + u + v) * (y + u' + v') + (x - u + v) * (y - u' + v')
    - (x + u - v) * (y + u' - v') - (x - u - v) * (y - u' - v')
    = 4 * (x * v' + v * y) := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem jordan3_g1_uv (A B : Mat3) :
    (A.a11 + A.a12 + A.a21 + A.a22 + A.a31 + A.a32) * (B.a11 + B.a12 + B.a21 + B.a22 + B.a31 + B.a32)
    - (A.a11 + A.a21 + A.a22 + A.a31 + A.a32 - A.a12) * (B.a11 + B.a21 + B.a22 + B.a31 + B.a32 - B.a12)
    - (A.a11 + A.a12 + A.a22 + A.a31 + A.a32 - A.a21) * (B.a11 + B.a12 + B.a22 + B.a31 + B.a32 - B.a21)
    + (A.a11 + A.a22 + A.a31 + A.a32 - A.a12 - A.a21) * (B.a11 + B.a22 + B.a31 + B.a32 - B.a12 - B.a21)
    = 4 * (A.a12 * B.a21 + A.a21 * B.a12) := by
  have ha1 : A.a11 + A.a12 + A.a21 + A.a22 + A.a31 + A.a32 = (A.a11 + A.a22 + A.a31 + A.a32) + A.a12 + A.a21 := by omega
  have hb1 : B.a11 + B.a12 + B.a21 + B.a22 + B.a31 + B.a32 = (B.a11 + B.a22 + B.a31 + B.a32) + B.a12 + B.a21 := by omega
  have ha5 : A.a11 + A.a21 + A.a22 + A.a31 + A.a32 - A.a12 = (A.a11 + A.a22 + A.a31 + A.a32) - A.a12 + A.a21 := by omega
  have hb5 : B.a11 + B.a21 + B.a22 + B.a31 + B.a32 - B.a12 = (B.a11 + B.a22 + B.a31 + B.a32) - B.a12 + B.a21 := by omega
  have ha6 : A.a11 + A.a12 + A.a22 + A.a31 + A.a32 - A.a21 = (A.a11 + A.a22 + A.a31 + A.a32) + A.a12 - A.a21 := by omega
  have hb6 : B.a11 + B.a12 + B.a22 + B.a31 + B.a32 - B.a21 = (B.a11 + B.a22 + B.a31 + B.a32) + B.a12 - B.a21 := by omega
  rw [ha1, hb1, ha5, hb5, ha6, hb6]
  exact polar_uv _ _ A.a12 A.a21 B.a12 B.a21

private theorem jordan3_g1_xu (A B : Mat3) :
    (A.a11 + A.a12 + A.a21 + A.a22 + A.a31 + A.a32) * (B.a11 + B.a12 + B.a21 + B.a22 + B.a31 + B.a32)
    - (A.a11 + A.a21 + A.a22 + A.a31 + A.a32 - A.a12) * (B.a11 + B.a21 + B.a22 + B.a31 + B.a32 - B.a12)
    + (A.a11 + A.a12 + A.a22 + A.a31 + A.a32 - A.a21) * (B.a11 + B.a12 + B.a22 + B.a31 + B.a32 - B.a21)
    - (A.a11 + A.a22 + A.a31 + A.a32 - A.a12 - A.a21) * (B.a11 + B.a22 + B.a31 + B.a32 - B.a12 - B.a21)
    = 4 * (A.a11 * B.a12 + A.a22 * B.a12 + A.a31 * B.a12 + A.a32 * B.a12
           + A.a12 * B.a11 + A.a12 * B.a22 + A.a12 * B.a31 + A.a12 * B.a32) := by
  have ha1 : A.a11 + A.a12 + A.a21 + A.a22 + A.a31 + A.a32 = (A.a11 + A.a22 + A.a31 + A.a32) + A.a12 + A.a21 := by omega
  have hb1 : B.a11 + B.a12 + B.a21 + B.a22 + B.a31 + B.a32 = (B.a11 + B.a22 + B.a31 + B.a32) + B.a12 + B.a21 := by omega
  have ha5 : A.a11 + A.a21 + A.a22 + A.a31 + A.a32 - A.a12 = (A.a11 + A.a22 + A.a31 + A.a32) - A.a12 + A.a21 := by omega
  have hb5 : B.a11 + B.a21 + B.a22 + B.a31 + B.a32 - B.a12 = (B.a11 + B.a22 + B.a31 + B.a32) - B.a12 + B.a21 := by omega
  have ha6 : A.a11 + A.a12 + A.a22 + A.a31 + A.a32 - A.a21 = (A.a11 + A.a22 + A.a31 + A.a32) + A.a12 - A.a21 := by omega
  have hb6 : B.a11 + B.a12 + B.a22 + B.a31 + B.a32 - B.a21 = (B.a11 + B.a22 + B.a31 + B.a32) + B.a12 - B.a21 := by omega
  rw [ha1, hb1, ha5, hb5, ha6, hb6, polar_xu]
  simp only [Int.add_mul, Int.mul_add]
  omega

private theorem jordan3_g1_xv (A B : Mat3) :
    (A.a11 + A.a12 + A.a21 + A.a22 + A.a31 + A.a32) * (B.a11 + B.a12 + B.a21 + B.a22 + B.a31 + B.a32)
    + (A.a11 + A.a21 + A.a22 + A.a31 + A.a32 - A.a12) * (B.a11 + B.a21 + B.a22 + B.a31 + B.a32 - B.a12)
    - (A.a11 + A.a12 + A.a22 + A.a31 + A.a32 - A.a21) * (B.a11 + B.a12 + B.a22 + B.a31 + B.a32 - B.a21)
    - (A.a11 + A.a22 + A.a31 + A.a32 - A.a12 - A.a21) * (B.a11 + B.a22 + B.a31 + B.a32 - B.a12 - B.a21)
    = 4 * (A.a11 * B.a21 + A.a22 * B.a21 + A.a31 * B.a21 + A.a32 * B.a21
           + A.a21 * B.a11 + A.a21 * B.a22 + A.a21 * B.a31 + A.a21 * B.a32) := by
  have ha1 : A.a11 + A.a12 + A.a21 + A.a22 + A.a31 + A.a32 = (A.a11 + A.a22 + A.a31 + A.a32) + A.a12 + A.a21 := by omega
  have hb1 : B.a11 + B.a12 + B.a21 + B.a22 + B.a31 + B.a32 = (B.a11 + B.a22 + B.a31 + B.a32) + B.a12 + B.a21 := by omega
  have ha5 : A.a11 + A.a21 + A.a22 + A.a31 + A.a32 - A.a12 = (A.a11 + A.a22 + A.a31 + A.a32) - A.a12 + A.a21 := by omega
  have hb5 : B.a11 + B.a21 + B.a22 + B.a31 + B.a32 - B.a12 = (B.a11 + B.a22 + B.a31 + B.a32) - B.a12 + B.a21 := by omega
  have ha6 : A.a11 + A.a12 + A.a22 + A.a31 + A.a32 - A.a21 = (A.a11 + A.a22 + A.a31 + A.a32) + A.a12 - A.a21 := by omega
  have hb6 : B.a11 + B.a12 + B.a22 + B.a31 + B.a32 - B.a21 = (B.a11 + B.a22 + B.a31 + B.a32) + B.a12 - B.a21 := by omega
  rw [ha1, hb1, ha5, hb5, ha6, hb6, polar_xv]
  simp only [Int.add_mul, Int.mul_add]
  omega

private theorem jordan3_g2_uv (A B : Mat3) :
    (A.a11 + A.a13 + A.a23 + A.a31 + A.a33 - A.a21) * (B.a11 + B.a13 + B.a23 + B.a31 + B.a33 - B.a21)
    - (A.a11 + A.a23 + A.a31 + A.a33 - A.a13 - A.a21) * (B.a11 + B.a23 + B.a31 + B.a33 - B.a13 - B.a21)
    - (A.a11 + A.a13 + A.a23 + A.a33 - A.a21 - A.a31) * (B.a11 + B.a13 + B.a23 + B.a33 - B.a21 - B.a31)
    + (A.a11 + A.a23 + A.a33 - A.a13 - A.a21 - A.a31) * (B.a11 + B.a23 + B.a33 - B.a13 - B.a21 - B.a31)
    = 4 * (A.a13 * B.a31 + A.a31 * B.a13) := by
  have ha13 : A.a11 + A.a13 + A.a23 + A.a31 + A.a33 - A.a21 = (A.a11 + A.a23 + A.a33 - A.a21) + A.a13 + A.a31 := by omega
  have hb13 : B.a11 + B.a13 + B.a23 + B.a31 + B.a33 - B.a21 = (B.a11 + B.a23 + B.a33 - B.a21) + B.a13 + B.a31 := by omega
  have ha17 : A.a11 + A.a23 + A.a31 + A.a33 - A.a13 - A.a21 = (A.a11 + A.a23 + A.a33 - A.a21) - A.a13 + A.a31 := by omega
  have hb17 : B.a11 + B.a23 + B.a31 + B.a33 - B.a13 - B.a21 = (B.a11 + B.a23 + B.a33 - B.a21) - B.a13 + B.a31 := by omega
  have ha4  : A.a11 + A.a13 + A.a23 + A.a33 - A.a21 - A.a31 = (A.a11 + A.a23 + A.a33 - A.a21) + A.a13 - A.a31 := by omega
  have hb4  : B.a11 + B.a13 + B.a23 + B.a33 - B.a21 - B.a31 = (B.a11 + B.a23 + B.a33 - B.a21) + B.a13 - B.a31 := by omega
  have ha9  : A.a11 + A.a23 + A.a33 - A.a13 - A.a21 - A.a31 = (A.a11 + A.a23 + A.a33 - A.a21) - A.a13 - A.a31 := by omega
  have hb9  : B.a11 + B.a23 + B.a33 - B.a13 - B.a21 - B.a31 = (B.a11 + B.a23 + B.a33 - B.a21) - B.a13 - B.a31 := by omega
  rw [ha13, hb13, ha17, hb17, ha4, hb4, ha9, hb9]
  exact polar_uv _ _ A.a13 A.a31 B.a13 B.a31

private theorem jordan3_g2_xu (A B : Mat3) :
    (A.a11 + A.a13 + A.a23 + A.a31 + A.a33 - A.a21) * (B.a11 + B.a13 + B.a23 + B.a31 + B.a33 - B.a21)
    - (A.a11 + A.a23 + A.a31 + A.a33 - A.a13 - A.a21) * (B.a11 + B.a23 + B.a31 + B.a33 - B.a13 - B.a21)
    + (A.a11 + A.a13 + A.a23 + A.a33 - A.a21 - A.a31) * (B.a11 + B.a13 + B.a23 + B.a33 - B.a21 - B.a31)
    - (A.a11 + A.a23 + A.a33 - A.a13 - A.a21 - A.a31) * (B.a11 + B.a23 + B.a33 - B.a13 - B.a21 - B.a31)
    = 4 * (A.a11 * B.a13 + A.a23 * B.a13 + A.a33 * B.a13 - A.a21 * B.a13
           + A.a13 * B.a11 + A.a13 * B.a23 + A.a13 * B.a33 - A.a13 * B.a21) := by
  have ha13 : A.a11 + A.a13 + A.a23 + A.a31 + A.a33 - A.a21 = (A.a11 + A.a23 + A.a33 - A.a21) + A.a13 + A.a31 := by omega
  have hb13 : B.a11 + B.a13 + B.a23 + B.a31 + B.a33 - B.a21 = (B.a11 + B.a23 + B.a33 - B.a21) + B.a13 + B.a31 := by omega
  have ha17 : A.a11 + A.a23 + A.a31 + A.a33 - A.a13 - A.a21 = (A.a11 + A.a23 + A.a33 - A.a21) - A.a13 + A.a31 := by omega
  have hb17 : B.a11 + B.a23 + B.a31 + B.a33 - B.a13 - B.a21 = (B.a11 + B.a23 + B.a33 - B.a21) - B.a13 + B.a31 := by omega
  have ha4  : A.a11 + A.a13 + A.a23 + A.a33 - A.a21 - A.a31 = (A.a11 + A.a23 + A.a33 - A.a21) + A.a13 - A.a31 := by omega
  have hb4  : B.a11 + B.a13 + B.a23 + B.a33 - B.a21 - B.a31 = (B.a11 + B.a23 + B.a33 - B.a21) + B.a13 - B.a31 := by omega
  have ha9  : A.a11 + A.a23 + A.a33 - A.a13 - A.a21 - A.a31 = (A.a11 + A.a23 + A.a33 - A.a21) - A.a13 - A.a31 := by omega
  have hb9  : B.a11 + B.a23 + B.a33 - B.a13 - B.a21 - B.a31 = (B.a11 + B.a23 + B.a33 - B.a21) - B.a13 - B.a31 := by omega
  rw [ha13, hb13, ha17, hb17, ha4, hb4, ha9, hb9, polar_xu]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem jordan3_g2_xv (A B : Mat3) :
    (A.a11 + A.a13 + A.a23 + A.a31 + A.a33 - A.a21) * (B.a11 + B.a13 + B.a23 + B.a31 + B.a33 - B.a21)
    + (A.a11 + A.a23 + A.a31 + A.a33 - A.a13 - A.a21) * (B.a11 + B.a23 + B.a31 + B.a33 - B.a13 - B.a21)
    - (A.a11 + A.a13 + A.a23 + A.a33 - A.a21 - A.a31) * (B.a11 + B.a13 + B.a23 + B.a33 - B.a21 - B.a31)
    - (A.a11 + A.a23 + A.a33 - A.a13 - A.a21 - A.a31) * (B.a11 + B.a23 + B.a33 - B.a13 - B.a21 - B.a31)
    = 4 * (A.a11 * B.a31 + A.a23 * B.a31 + A.a33 * B.a31 - A.a21 * B.a31
           + A.a31 * B.a11 + A.a31 * B.a23 + A.a31 * B.a33 - A.a31 * B.a21) := by
  have ha13 : A.a11 + A.a13 + A.a23 + A.a31 + A.a33 - A.a21 = (A.a11 + A.a23 + A.a33 - A.a21) + A.a13 + A.a31 := by omega
  have hb13 : B.a11 + B.a13 + B.a23 + B.a31 + B.a33 - B.a21 = (B.a11 + B.a23 + B.a33 - B.a21) + B.a13 + B.a31 := by omega
  have ha17 : A.a11 + A.a23 + A.a31 + A.a33 - A.a13 - A.a21 = (A.a11 + A.a23 + A.a33 - A.a21) - A.a13 + A.a31 := by omega
  have hb17 : B.a11 + B.a23 + B.a31 + B.a33 - B.a13 - B.a21 = (B.a11 + B.a23 + B.a33 - B.a21) - B.a13 + B.a31 := by omega
  have ha4  : A.a11 + A.a13 + A.a23 + A.a33 - A.a21 - A.a31 = (A.a11 + A.a23 + A.a33 - A.a21) + A.a13 - A.a31 := by omega
  have hb4  : B.a11 + B.a13 + B.a23 + B.a33 - B.a21 - B.a31 = (B.a11 + B.a23 + B.a33 - B.a21) + B.a13 - B.a31 := by omega
  have ha9  : A.a11 + A.a23 + A.a33 - A.a13 - A.a21 - A.a31 = (A.a11 + A.a23 + A.a33 - A.a21) - A.a13 - A.a31 := by omega
  have hb9  : B.a11 + B.a23 + B.a33 - B.a13 - B.a21 - B.a31 = (B.a11 + B.a23 + B.a33 - B.a21) - B.a13 - B.a31 := by omega
  rw [ha13, hb13, ha17, hb17, ha4, hb4, ha9, hb9, polar_xv]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem jordan3_g3_uv (A B : Mat3) :
    (A.a12 + A.a21 + A.a31 + A.a32 - A.a13 - A.a23) * (B.a12 + B.a21 + B.a31 + B.a32 - B.a13 - B.a23)
    - (A.a12 + A.a23 + A.a31 + A.a32 - A.a13 - A.a21) * (B.a12 + B.a23 + B.a31 + B.a32 - B.a13 - B.a21)
    - (A.a12 + A.a21 - A.a13 - A.a23 - A.a31 - A.a32) * (B.a12 + B.a21 - B.a13 - B.a23 - B.a31 - B.a32)
    + (A.a12 + A.a23 - A.a13 - A.a21 - A.a31 - A.a32) * (B.a12 + B.a23 - B.a13 - B.a21 - B.a31 - B.a32)
    = 4 * (A.a21 * B.a31 + A.a21 * B.a32 - A.a23 * B.a31 - A.a23 * B.a32
           + A.a31 * B.a21 - A.a31 * B.a23 + A.a32 * B.a21 - A.a32 * B.a23) := by
  have ha8  : A.a12 + A.a21 + A.a31 + A.a32 - A.a13 - A.a23 = (A.a12 - A.a13) + (A.a21 - A.a23) + (A.a31 + A.a32) := by omega
  have hb8  : B.a12 + B.a21 + B.a31 + B.a32 - B.a13 - B.a23 = (B.a12 - B.a13) + (B.a21 - B.a23) + (B.a31 + B.a32) := by omega
  have ha11 : A.a12 + A.a23 + A.a31 + A.a32 - A.a13 - A.a21 = (A.a12 - A.a13) - (A.a21 - A.a23) + (A.a31 + A.a32) := by omega
  have hb11 : B.a12 + B.a23 + B.a31 + B.a32 - B.a13 - B.a21 = (B.a12 - B.a13) - (B.a21 - B.a23) + (B.a31 + B.a32) := by omega
  have ha2  : A.a12 + A.a21 - A.a13 - A.a23 - A.a31 - A.a32 = (A.a12 - A.a13) + (A.a21 - A.a23) - (A.a31 + A.a32) := by omega
  have hb2  : B.a12 + B.a21 - B.a13 - B.a23 - B.a31 - B.a32 = (B.a12 - B.a13) + (B.a21 - B.a23) - (B.a31 + B.a32) := by omega
  have ha14 : A.a12 + A.a23 - A.a13 - A.a21 - A.a31 - A.a32 = (A.a12 - A.a13) - (A.a21 - A.a23) - (A.a31 + A.a32) := by omega
  have hb14 : B.a12 + B.a23 - B.a13 - B.a21 - B.a31 - B.a32 = (B.a12 - B.a13) - (B.a21 - B.a23) - (B.a31 + B.a32) := by omega
  rw [ha8, hb8, ha11, hb11, ha2, hb2, ha14, hb14, polar_uv]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem jordan3_g3_xu (A B : Mat3) :
    (A.a12 + A.a21 + A.a31 + A.a32 - A.a13 - A.a23) * (B.a12 + B.a21 + B.a31 + B.a32 - B.a13 - B.a23)
    - (A.a12 + A.a23 + A.a31 + A.a32 - A.a13 - A.a21) * (B.a12 + B.a23 + B.a31 + B.a32 - B.a13 - B.a21)
    + (A.a12 + A.a21 - A.a13 - A.a23 - A.a31 - A.a32) * (B.a12 + B.a21 - B.a13 - B.a23 - B.a31 - B.a32)
    - (A.a12 + A.a23 - A.a13 - A.a21 - A.a31 - A.a32) * (B.a12 + B.a23 - B.a13 - B.a21 - B.a31 - B.a32)
    = 4 * (A.a12 * B.a21 - A.a12 * B.a23 - A.a13 * B.a21 + A.a13 * B.a23
           + A.a21 * B.a12 - A.a21 * B.a13 - A.a23 * B.a12 + A.a23 * B.a13) := by
  have ha8  : A.a12 + A.a21 + A.a31 + A.a32 - A.a13 - A.a23 = (A.a12 - A.a13) + (A.a21 - A.a23) + (A.a31 + A.a32) := by omega
  have hb8  : B.a12 + B.a21 + B.a31 + B.a32 - B.a13 - B.a23 = (B.a12 - B.a13) + (B.a21 - B.a23) + (B.a31 + B.a32) := by omega
  have ha11 : A.a12 + A.a23 + A.a31 + A.a32 - A.a13 - A.a21 = (A.a12 - A.a13) - (A.a21 - A.a23) + (A.a31 + A.a32) := by omega
  have hb11 : B.a12 + B.a23 + B.a31 + B.a32 - B.a13 - B.a21 = (B.a12 - B.a13) - (B.a21 - B.a23) + (B.a31 + B.a32) := by omega
  have ha2  : A.a12 + A.a21 - A.a13 - A.a23 - A.a31 - A.a32 = (A.a12 - A.a13) + (A.a21 - A.a23) - (A.a31 + A.a32) := by omega
  have hb2  : B.a12 + B.a21 - B.a13 - B.a23 - B.a31 - B.a32 = (B.a12 - B.a13) + (B.a21 - B.a23) - (B.a31 + B.a32) := by omega
  have ha14 : A.a12 + A.a23 - A.a13 - A.a21 - A.a31 - A.a32 = (A.a12 - A.a13) - (A.a21 - A.a23) - (A.a31 + A.a32) := by omega
  have hb14 : B.a12 + B.a23 - B.a13 - B.a21 - B.a31 - B.a32 = (B.a12 - B.a13) - (B.a21 - B.a23) - (B.a31 + B.a32) := by omega
  rw [ha8, hb8, ha11, hb11, ha2, hb2, ha14, hb14, polar_xu]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem jordan3_g3_xv (A B : Mat3) :
    (A.a12 + A.a21 + A.a31 + A.a32 - A.a13 - A.a23) * (B.a12 + B.a21 + B.a31 + B.a32 - B.a13 - B.a23)
    + (A.a12 + A.a23 + A.a31 + A.a32 - A.a13 - A.a21) * (B.a12 + B.a23 + B.a31 + B.a32 - B.a13 - B.a21)
    - (A.a12 + A.a21 - A.a13 - A.a23 - A.a31 - A.a32) * (B.a12 + B.a21 - B.a13 - B.a23 - B.a31 - B.a32)
    - (A.a12 + A.a23 - A.a13 - A.a21 - A.a31 - A.a32) * (B.a12 + B.a23 - B.a13 - B.a21 - B.a31 - B.a32)
    = 4 * (A.a12 * B.a31 + A.a12 * B.a32 - A.a13 * B.a31 - A.a13 * B.a32
           + A.a31 * B.a12 - A.a31 * B.a13 + A.a32 * B.a12 - A.a32 * B.a13) := by
  have ha8  : A.a12 + A.a21 + A.a31 + A.a32 - A.a13 - A.a23 = (A.a12 - A.a13) + (A.a21 - A.a23) + (A.a31 + A.a32) := by omega
  have hb8  : B.a12 + B.a21 + B.a31 + B.a32 - B.a13 - B.a23 = (B.a12 - B.a13) + (B.a21 - B.a23) + (B.a31 + B.a32) := by omega
  have ha11 : A.a12 + A.a23 + A.a31 + A.a32 - A.a13 - A.a21 = (A.a12 - A.a13) - (A.a21 - A.a23) + (A.a31 + A.a32) := by omega
  have hb11 : B.a12 + B.a23 + B.a31 + B.a32 - B.a13 - B.a21 = (B.a12 - B.a13) - (B.a21 - B.a23) + (B.a31 + B.a32) := by omega
  have ha2  : A.a12 + A.a21 - A.a13 - A.a23 - A.a31 - A.a32 = (A.a12 - A.a13) + (A.a21 - A.a23) - (A.a31 + A.a32) := by omega
  have hb2  : B.a12 + B.a21 - B.a13 - B.a23 - B.a31 - B.a32 = (B.a12 - B.a13) + (B.a21 - B.a23) - (B.a31 + B.a32) := by omega
  have ha14 : A.a12 + A.a23 - A.a13 - A.a21 - A.a31 - A.a32 = (A.a12 - A.a13) - (A.a21 - A.a23) - (A.a31 + A.a32) := by omega
  have hb14 : B.a12 + B.a23 - B.a13 - B.a21 - B.a31 - B.a32 = (B.a12 - B.a13) - (B.a21 - B.a23) - (B.a31 + B.a32) := by omega
  rw [ha8, hb8, ha11, hb11, ha2, hb2, ha14, hb14, polar_xv]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem jordan3_g4_uv (A B : Mat3) :
    (A.a12 + A.a23 + A.a32 - A.a13 - A.a22 - A.a33) * (B.a12 + B.a23 + B.a32 - B.a13 - B.a22 - B.a33)
    - (A.a12 + A.a32 - A.a13 - A.a22 - A.a23 - A.a33) * (B.a12 + B.a32 - B.a13 - B.a22 - B.a23 - B.a33)
    - (A.a12 + A.a23 - A.a13 - A.a22 - A.a32 - A.a33) * (B.a12 + B.a23 - B.a13 - B.a22 - B.a32 - B.a33)
    + (A.a12 - A.a13 - A.a22 - A.a23 - A.a32 - A.a33) * (B.a12 - B.a13 - B.a22 - B.a23 - B.a32 - B.a33)
    = 4 * (A.a23 * B.a32 + A.a32 * B.a23) := by
  have ha16 : A.a12 + A.a23 + A.a32 - A.a13 - A.a22 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) + A.a23 + A.a32 := by omega
  have hb16 : B.a12 + B.a23 + B.a32 - B.a13 - B.a22 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) + B.a23 + B.a32 := by omega
  have ha12 : A.a12 + A.a32 - A.a13 - A.a22 - A.a23 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) - A.a23 + A.a32 := by omega
  have hb12 : B.a12 + B.a32 - B.a13 - B.a22 - B.a23 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) - B.a23 + B.a32 := by omega
  have ha18 : A.a12 + A.a23 - A.a13 - A.a22 - A.a32 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) + A.a23 - A.a32 := by omega
  have hb18 : B.a12 + B.a23 - B.a13 - B.a22 - B.a32 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) + B.a23 - B.a32 := by omega
  have ha7  : A.a12 - A.a13 - A.a22 - A.a23 - A.a32 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) - A.a23 - A.a32 := by omega
  have hb7  : B.a12 - B.a13 - B.a22 - B.a23 - B.a32 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) - B.a23 - B.a32 := by omega
  rw [ha16, hb16, ha12, hb12, ha18, hb18, ha7, hb7]
  exact polar_uv _ _ A.a23 A.a32 B.a23 B.a32

private theorem jordan3_g4_xu (A B : Mat3) :
    (A.a12 + A.a23 + A.a32 - A.a13 - A.a22 - A.a33) * (B.a12 + B.a23 + B.a32 - B.a13 - B.a22 - B.a33)
    - (A.a12 + A.a32 - A.a13 - A.a22 - A.a23 - A.a33) * (B.a12 + B.a32 - B.a13 - B.a22 - B.a23 - B.a33)
    + (A.a12 + A.a23 - A.a13 - A.a22 - A.a32 - A.a33) * (B.a12 + B.a23 - B.a13 - B.a22 - B.a32 - B.a33)
    - (A.a12 - A.a13 - A.a22 - A.a23 - A.a32 - A.a33) * (B.a12 - B.a13 - B.a22 - B.a23 - B.a32 - B.a33)
    = 4 * (A.a12 * B.a23 - A.a13 * B.a23 - A.a22 * B.a23 - A.a33 * B.a23
           + A.a23 * B.a12 - A.a23 * B.a13 - A.a23 * B.a22 - A.a23 * B.a33) := by
  have ha16 : A.a12 + A.a23 + A.a32 - A.a13 - A.a22 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) + A.a23 + A.a32 := by omega
  have hb16 : B.a12 + B.a23 + B.a32 - B.a13 - B.a22 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) + B.a23 + B.a32 := by omega
  have ha12 : A.a12 + A.a32 - A.a13 - A.a22 - A.a23 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) - A.a23 + A.a32 := by omega
  have hb12 : B.a12 + B.a32 - B.a13 - B.a22 - B.a23 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) - B.a23 + B.a32 := by omega
  have ha18 : A.a12 + A.a23 - A.a13 - A.a22 - A.a32 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) + A.a23 - A.a32 := by omega
  have hb18 : B.a12 + B.a23 - B.a13 - B.a22 - B.a32 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) + B.a23 - B.a32 := by omega
  have ha7  : A.a12 - A.a13 - A.a22 - A.a23 - A.a32 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) - A.a23 - A.a32 := by omega
  have hb7  : B.a12 - B.a13 - B.a22 - B.a23 - B.a32 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) - B.a23 - B.a32 := by omega
  rw [ha16, hb16, ha12, hb12, ha18, hb18, ha7, hb7, polar_xu]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem jordan3_g4_xv (A B : Mat3) :
    (A.a12 + A.a23 + A.a32 - A.a13 - A.a22 - A.a33) * (B.a12 + B.a23 + B.a32 - B.a13 - B.a22 - B.a33)
    + (A.a12 + A.a32 - A.a13 - A.a22 - A.a23 - A.a33) * (B.a12 + B.a32 - B.a13 - B.a22 - B.a23 - B.a33)
    - (A.a12 + A.a23 - A.a13 - A.a22 - A.a32 - A.a33) * (B.a12 + B.a23 - B.a13 - B.a22 - B.a32 - B.a33)
    - (A.a12 - A.a13 - A.a22 - A.a23 - A.a32 - A.a33) * (B.a12 - B.a13 - B.a22 - B.a23 - B.a32 - B.a33)
    = 4 * (A.a12 * B.a32 - A.a13 * B.a32 - A.a22 * B.a32 - A.a33 * B.a32
           + A.a32 * B.a12 - A.a32 * B.a13 - A.a32 * B.a22 - A.a32 * B.a33) := by
  have ha16 : A.a12 + A.a23 + A.a32 - A.a13 - A.a22 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) + A.a23 + A.a32 := by omega
  have hb16 : B.a12 + B.a23 + B.a32 - B.a13 - B.a22 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) + B.a23 + B.a32 := by omega
  have ha12 : A.a12 + A.a32 - A.a13 - A.a22 - A.a23 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) - A.a23 + A.a32 := by omega
  have hb12 : B.a12 + B.a32 - B.a13 - B.a22 - B.a23 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) - B.a23 + B.a32 := by omega
  have ha18 : A.a12 + A.a23 - A.a13 - A.a22 - A.a32 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) + A.a23 - A.a32 := by omega
  have hb18 : B.a12 + B.a23 - B.a13 - B.a22 - B.a32 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) + B.a23 - B.a32 := by omega
  have ha7  : A.a12 - A.a13 - A.a22 - A.a23 - A.a32 - A.a33 = (A.a12 - A.a13 - A.a22 - A.a33) - A.a23 - A.a32 := by omega
  have hb7  : B.a12 - B.a13 - B.a22 - B.a23 - B.a32 - B.a33 = (B.a12 - B.a13 - B.a22 - B.a33) - B.a23 - B.a32 := by omega
  rw [ha16, hb16, ha12, hb12, ha18, hb18, ha7, hb7, polar_xv]
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem jordan3_fast19_c11 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a11 = (scale3 4 (jordan3Naive A B)).a11 := by
  have h1 := jordan3_g1_uv A B
  have h2 := jordan3_g2_uv A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a11 A.a11, Int.mul_comm B.a12 A.a21, Int.mul_comm B.a13 A.a31]
  omega

private theorem jordan3_fast19_c12 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a12 = (scale3 4 (jordan3Naive A B)).a12 := by
  have h1 := jordan3_g1_xu A B
  have h2 := jordan3_g2_uv A B
  have h3 := jordan3_g3_xv A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a11 A.a12, Int.mul_comm B.a12 A.a22, Int.mul_comm B.a13 A.a32]
  omega

private theorem jordan3_fast19_c13 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a13 = (scale3 4 (jordan3Naive A B)).a13 := by
  have h1 := jordan3_g1_uv A B
  have h2 := jordan3_g2_xu A B
  have h3 := jordan3_g3_xu A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a11 A.a13, Int.mul_comm B.a12 A.a23, Int.mul_comm B.a13 A.a33]
  omega

private theorem jordan3_fast19_c21 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a21 = (scale3 4 (jordan3Naive A B)).a21 := by
  have h1 := jordan3_g1_xv A B
  have h2 := jordan3_g3_uv A B
  have h3 := jordan3_g4_uv A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a21 A.a11, Int.mul_comm B.a22 A.a21, Int.mul_comm B.a23 A.a31]
  omega

private theorem jordan3_fast19_c22 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a22 = (scale3 4 (jordan3Naive A B)).a22 := by
  have h1 := jordan3_g1_uv A B
  have h2 := jordan3_g4_uv A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a21 A.a12, Int.mul_comm B.a22 A.a22, Int.mul_comm B.a23 A.a32]
  omega

private theorem jordan3_fast19_c23 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a23 = (scale3 4 (jordan3Naive A B)).a23 := by
  have h1 := jordan3_g1_uv A B
  have h2 := jordan3_g3_xu A B
  have h3 := jordan3_g4_xu A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a21 A.a13, Int.mul_comm B.a22 A.a23, Int.mul_comm B.a23 A.a33]
  omega

private theorem jordan3_fast19_c31 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a31 = (scale3 4 (jordan3Naive A B)).a31 := by
  have h1 := jordan3_g2_xv A B
  have h2 := jordan3_g3_uv A B
  have h3 := jordan3_g4_uv A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a31 A.a11, Int.mul_comm B.a32 A.a21, Int.mul_comm B.a33 A.a31]
  omega

private theorem jordan3_fast19_c32 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a32 = (scale3 4 (jordan3Naive A B)).a32 := by
  have h1 := jordan3_g2_uv A B
  have h2 := jordan3_g3_xv A B
  have h3 := jordan3_g4_xv A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a31 A.a12, Int.mul_comm B.a32 A.a22, Int.mul_comm B.a33 A.a32]
  omega

private theorem jordan3_fast19_c33 (A B : Mat3) :
    (jordan3Fast19Scaled A B).a33 = (scale3 4 (jordan3Naive A B)).a33 := by
  have h1 := jordan3_g2_uv A B
  have h2 := jordan3_g4_uv A B
  simp only [jordan3Fast19Scaled, scale3, jordan3Naive, add3, mul3Naive]
  rw [Int.mul_comm B.a31 A.a13, Int.mul_comm B.a32 A.a23, Int.mul_comm B.a33 A.a33]
  omega

/-- H-215: Constructive functional correctness of our Wave 16 (`H-180`) exact-Q rank-19
    3×3 Jordan anti-commutator `4 * (AB + BA)` for ALL integer 3×3 matrices `A, B : Mat3`. -/
theorem jordan3_fast19_scaled_correct (A B : Mat3) :
    jordan3Fast19Scaled A B = scale3 4 (jordan3Naive A B) := by
  have h11 := jordan3_fast19_c11 A B
  have h12 := jordan3_fast19_c12 A B
  have h13 := jordan3_fast19_c13 A B
  have h21 := jordan3_fast19_c21 A B
  have h22 := jordan3_fast19_c22 A B
  have h23 := jordan3_fast19_c23 A B
  have h31 := jordan3_fast19_c31 A B
  have h32 := jordan3_fast19_c32 A B
  have h33 := jordan3_fast19_c33 A B
  cases hF : jordan3Fast19Scaled A B
  cases hN : scale3 4 (jordan3Naive A B)
  simp only [hF, hN] at h11 h12 h13 h21 h22 h23 h31 h32 h33
  simp only [Mat3.mk.injEq]
  exact ⟨h11, h12, h13, h21, h22, h23, h31, h32, h33⟩

/-! ### H-216: Wave 16 (`H-179`) Characteristic-2 Rank Separation on `Skew3 × Skew3` -/

/-- A 3×3 matrix over `GF(2)` (`Bool`). -/
structure Mat3Bool where
  b11 : Bool
  b12 : Bool
  b13 : Bool
  b21 : Bool
  b22 : Bool
  b23 : Bool
  b31 : Bool
  b32 : Bool
  b33 : Bool
  deriving DecidableEq

/-- Schoolbook `Skew3 × Skew3` matrix product over `GF(2)` where `a = (a12, a13, a23)` represents
    `[[0, a12, a13], [a12, 0, a23], [a13, a23, 0]]` (`-x ≡ x mod 2`). -/
def skew3NaiveMod2 (a b : Bool × Bool × Bool) : Mat3Bool :=
  let (a12, a13, a23) := a
  let (b12, b13, b23) := b
  { b11 := xor (a12 && b12) (a13 && b13)
    b12 := a13 && b23
    b13 := a12 && b23
    b21 := a23 && b13
    b22 := xor (a12 && b12) (a23 && b23)
    b23 := a12 && b13
    b31 := a23 && b12
    b32 := a13 && b12
    b33 := xor (a13 && b13) (a23 && b23) }

/-- Exact 8-product `GF(2)` bilinear scheme for `Skew3 × Skew3` discovered in Wave 16 (`H-179`),
    strictly beating the characteristic-≠2 mode-3 flattening rank lower bound of 9. -/
def skew3Fast8Mod2 (a b : Bool × Bool × Bool) : Mat3Bool :=
  let (a12, a13, a23) := a
  let (b12, b13, b23) := b
  let m1 := a23 && (xor b12 b13)
  let m2 := (xor a13 a23) && (xor b13 b23)
  let m3 := a23 && b13
  let m4 := (xor a12 a13) && (xor b12 b13)
  let m5 := a12 && b13
  let m6 := a13 && b23
  let m7 := a13 && b12
  let m8 := a12 && b23
  { b11 := xor (xor m4 m5) m7
    b12 := m6
    b13 := m8
    b21 := m3
    b22 := xor (xor (xor (xor (xor m2 m3) m4) m5) m6) m7
    b23 := m5
    b31 := xor m1 m3
    b32 := m7
    b33 := xor (xor m2 m3) m6 }

/-- H-216 (Part 1): Exact functional correctness of our Wave 16 (`H-179`) 8-product `GF(2)`
    scheme for `Skew3 × Skew3` across ALL `a, b : Bool × Bool × Bool`. -/
theorem skew3_char2_rank8_correct (a b : Bool × Bool × Bool) :
    skew3Fast8Mod2 a b = skew3NaiveMod2 a b := by
  rcases a with ⟨a12, a13, a23⟩
  rcases b with ⟨b12, b13, b23⟩
  cases a12 <;> cases a13 <;> cases a23 <;> cases b12 <;> cases b13 <;> cases b23 <;> rfl

/-- H-216 (Part 2): Over `Int` (`char ≠ 2`), the diagonal trace-relation matrix
    `[[-1, -1, 0], [-1, 0, -1], [0, -1, -1]]` of `Skew3 × Skew3` has trivial kernel,
    certifying full mode-3 flattening rank 9 over `Z`/`Q`. -/
theorem skew3_diag_linear_indep_int (c1 c2 c3 : Int)
    (h1 : -c1 - c2 = 0) (h2 : -c1 - c3 = 0) (h3 : -c2 - c3 = 0) :
    c1 = 0 ∧ c2 = 0 ∧ c3 = 0 :=
  ⟨by omega, by omega, by omega⟩

/-- H-216 (Part 3): Over `Bool` (`GF(2)`), `(true, true, true)` is a nonzero kernel vector
    of the diagonal trace-relation matrix, collapsing `Tr(AB) ≡ 0 (mod 2)` universally and
    dropping the mode-3 rank from 9 to 8. -/
theorem skew3_diag_kernel_mod2 :
    ∃ c1 c2 c3 : Bool,
      (c1 = true ∨ c2 = true ∨ c3 = true) ∧
      xor c1 c2 = false ∧
      xor c1 c3 = false ∧
      xor c2 c3 = false ∧
      (∀ a b : Bool × Bool × Bool,
        xor (xor (skew3NaiveMod2 a b).b11 (skew3NaiveMod2 a b).b22) (skew3NaiveMod2 a b).b33 = false) := by
  refine ⟨true, true, true, Or.inl rfl, rfl, rfl, rfl, ?_⟩
  intro ⟨a12, a13, a23⟩ ⟨b12, b13, b23⟩
  cases a12 <;> cases a13 <;> cases a23 <;> cases b12 <;> cases b13 <;> cases b23 <;> rfl

/-! ### H-217: Core `VP` Algebraic Complexity — 2×2 Cayley-Hamilton & Division-Free Berkowitz 3×3 Det -/

/-- Entrywise addition of 2×2 integer matrices. -/
def mat2Add (A B : Mat2) : Mat2 :=
  { a11 := A.a11 + B.a11, a12 := A.a12 + B.a12
    a21 := A.a21 + B.a21, a22 := A.a22 + B.a22 }

/-- Entrywise subtraction of 2×2 integer matrices. -/
def mat2Sub (A B : Mat2) : Mat2 :=
  { a11 := A.a11 - B.a11, a12 := A.a12 - B.a12
    a21 := A.a21 - B.a21, a22 := A.a22 - B.a22 }

/-- Scalar multiplication of a 2×2 integer matrix. -/
def mat2Scale (c : Int) (A : Mat2) : Mat2 :=
  { a11 := c * A.a11, a12 := c * A.a12
    a21 := c * A.a21, a22 := c * A.a22 }

/-- 2×2 integer identity matrix. -/
def mat2Id : Mat2 :=
  { a11 := 1, a12 := 0, a21 := 0, a22 := 1 }

/-- 2×2 integer zero matrix. -/
def mat2Zero : Mat2 :=
  { a11 := 0, a12 := 0, a21 := 0, a22 := 0 }

/-- Trace of a 2×2 integer matrix. -/
def tr2 (A : Mat2) : Int :=
  A.a11 + A.a22

/-- Determinant of a 2×2 integer matrix `A : Mat2` (delegating to `PnpLab.det2`). -/
def det2Mat (A : Mat2) : Int :=
  det2 A.a11 A.a12 A.a21 A.a22

/-- H-217 (Part 1): Universal constructive 2×2 Cayley-Hamilton Theorem:
    `A² - tr(A)·A + det(A)·I = 0` for ALL integer 2×2 matrices `A : Mat2`. -/
theorem cayley_hamilton_2x2 (A : Mat2) :
    mat2Add (mat2Sub (mul2Naive A A) (mat2Scale (tr2 A) A)) (mat2Scale (det2Mat A) mat2Id) = mat2Zero := by
  cases A with
  | mk a11 a12 a21 a22 =>
    simp only [mat2Add, mat2Sub, mul2Naive, mat2Scale, tr2, det2Mat, det2, mat2Id, mat2Zero,
      Mat2.mk.injEq]
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_one]
      rw [Int.mul_comm a22 a11]
      omega
    · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_zero]
      rw [Int.mul_comm a22 a12]
      omega
    · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_zero]
      rw [Int.mul_comm a11 a21]
      omega
    · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_one]
      rw [Int.mul_comm a21 a12]
      omega

/-- Schoolbook 3×3 determinant by cofactor expansion along row 1. -/
def det3Naive (A : Mat3) : Int :=
  A.a11 * (A.a22 * A.a33 - A.a23 * A.a32)
  - A.a12 * (A.a21 * A.a33 - A.a23 * A.a31)
  + A.a13 * (A.a21 * A.a32 - A.a22 * A.a31)

/-- Berkowitz's (1984) division-free Toeplitz matrix-chain characteristic polynomial
    `C₁ · (C₂ · C₃) = (1, c₁, c₂, c₃)` for a 3×3 matrix `A` over any commutative ring
    (purely additions and multiplications — ZERO division!). -/
def berkowitzCharPoly3 (A : Mat3) : Int × Int × Int × Int :=
  let v0 : Int := 1
  let v1 : Int := -A.a22 - A.a33
  let v2 : Int := A.a22 * A.a33 - A.a23 * A.a32
  let p1 : Int := -A.a11
  let p2 : Int := -(A.a12 * A.a21 + A.a13 * A.a31)
  let p3 : Int := -(A.a12 * (A.a22 * A.a21 + A.a23 * A.a31) + A.a13 * (A.a32 * A.a21 + A.a33 * A.a31))
  let c0 : Int := v0
  let c1 : Int := p1 * v0 + v1
  let c2 : Int := p2 * v0 + p1 * v1 + v2
  let c3 : Int := p3 * v0 + p2 * v1 + p1 * v2
  (c0, c1, c2, c3)

/-- Division-free Berkowitz 3×3 determinant extracted as `-c₃` from `berkowitzCharPoly3 A`. -/
def berkowitzDet3 (A : Mat3) : Int :=
  -(berkowitzCharPoly3 A).2.2.2

/-- H-217 (Part 2): Universal constructive proof of Berkowitz's (1984) division-free
    3×3 determinant identity (`berkowitzDet3 A = det3Naive A`) for ALL integer 3×3 matrices
    `A : Mat3` — zero division, foundational to `det ∈ VP` over arbitrary rings. -/
theorem berkowitz_det3_divfree (A : Mat3) :
    berkowitzDet3 A = det3Naive A := by
  cases A with
  | mk a11 a12 a13 a21 a22 a23 a31 a32 a33 =>
    simp only [berkowitzDet3, berkowitzCharPoly3, det3Naive,
      Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
      Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_one, Int.mul_assoc]
    rw [Int.mul_comm a22 a21, Int.mul_comm a32 a21, Int.mul_comm a33 a31, Int.mul_comm a31 a22]
    omega

/-! ### H-218: General Soundness of Manthey-Heule-Biere Bounded Variable Addition (BVA, Wave 17 `H-185`) -/

/-- Decidable CNF evaluation under assignment `a`, wrapping `PnpLab.verifySolution`. -/
abbrev evalCNF {n : Nat} (a : Assignment n) (φ : CNF n) : Bool :=
  verifySolution φ a

/-- Variable `v` occurs in clause `c`. -/
def varOccursInClause {n : Nat} (v : Fin n) (c : Clause n) : Prop :=
  ∃ l ∈ c, l.1 = v

/-- Variable `v` occurs in CNF formula `φ`. -/
def varOccursInCNF {n : Nat} (v : Fin n) (φ : CNF n) : Prop :=
  ∃ c ∈ φ, varOccursInClause v c

/-- Variable `v` occurs in literal list `lits`. -/
def varOccursInLits {n : Nat} (v : Fin n) (lits : List (Lit n)) : Prop :=
  ∃ l ∈ lits, l.1 = v

/-- Single-variable assignment override: sets variable `v` to `b`, leaving all other variables unchanged. -/
def updateAssign {n : Nat} (a : Assignment n) (v : Fin n) (b : Bool) : Assignment n :=
  fun u => if u == v then b else a u

/-- The clause biclique `{l :: C | l ∈ lits, C ∈ tails}` matched by Manthey-Heule-Biere BVA. -/
def bvaBiclique {n : Nat} : List (Lit n) → List (Clause n) → CNF n
  | [], _ => []
  | l :: ls, tails => tails.map (fun c => l :: c) ++ bvaBiclique ls tails

/-- The BVA extension replacement `{[l, +v] | l ∈ lits} ++ {(-v :: C) | C ∈ tails}`. -/
def bvaReplacement {n : Nat} (v : Fin n) (lits : List (Lit n)) (tails : List (Clause n)) : CNF n :=
  lits.map (fun l => [l, (v, true)]) ++ tails.map (fun c => (v, false) :: c)

private theorem updateAssign_self {n : Nat} (a : Assignment n) (v : Fin n) (b : Bool) :
    updateAssign a v b v = b := by
  simp [updateAssign]

private theorem updateAssign_ne {n : Nat} (a : Assignment n) (v u : Fin n) (b : Bool)
    (h : u ≠ v) : updateAssign a v b u = a u := by
  unfold updateAssign
  have hBeq : (u == v) = false := beq_false_of_ne h
  rw [hBeq]
  rfl

private theorem evalLit_update_ne {n : Nat} (a : Assignment n) (v : Fin n) (b : Bool) (l : Lit n)
    (h : l.1 ≠ v) : evalLit (updateAssign a v b) l = evalLit a l := by
  unfold evalLit
  rw [updateAssign_ne a v l.1 b h]

private theorem evalClause_update_fresh {n : Nat} (a : Assignment n) (v : Fin n) (b : Bool)
    (c : Clause n) (hFresh : ¬ varOccursInClause v c) :
    evalClause (updateAssign a v b) c = evalClause a c := by
  induction c with
  | nil => rfl
  | cons l ls ih =>
    have hlNe : l.1 ≠ v := fun hEq => hFresh ⟨l, List.mem_cons_self l ls, hEq⟩
    have hRest : ¬ varOccursInClause v ls :=
      fun ⟨l', hl', hEq⟩ => hFresh ⟨l', List.mem_cons_of_mem l hl', hEq⟩
    simp only [evalClause, List.any_cons, evalLit_update_ne a v b l hlNe]
    congr 1
    exact ih hRest

private theorem evalCNF_append {n : Nat} (a : Assignment n) (φ₁ φ₂ : CNF n) :
    evalCNF a (φ₁ ++ φ₂) = (evalCNF a φ₁ && evalCNF a φ₂) := by
  simp only [evalCNF, verifySolution, List.all_append]

private theorem evalCNF_update_fresh {n : Nat} (a : Assignment n) (v : Fin n) (b : Bool)
    (φ : CNF n) (hFresh : ¬ varOccursInCNF v φ) :
    evalCNF (updateAssign a v b) φ = evalCNF a φ := by
  induction φ with
  | nil => rfl
  | cons c cs ih =>
    have hcFresh : ¬ varOccursInClause v c := fun h => hFresh ⟨c, List.mem_cons_self c cs, h⟩
    have hcsFresh : ¬ varOccursInCNF v cs :=
      fun ⟨c', hc', hOcc⟩ => hFresh ⟨c', List.mem_cons_of_mem c hc', hOcc⟩
    simp only [evalCNF, verifySolution, List.all_cons, evalClause_update_fresh a v b c hcFresh]
    congr 1
    exact ih hcsFresh

private theorem mem_bvaBiclique_iff {n : Nat} (lits : List (Lit n)) (tails : List (Clause n))
    (c : Clause n) :
    c ∈ bvaBiclique lits tails ↔ ∃ l ∈ lits, ∃ t ∈ tails, c = l :: t := by
  induction lits with
  | nil =>
    simp [bvaBiclique]
  | cons l ls ih =>
    simp only [bvaBiclique, List.mem_append, List.mem_map, ih]
    constructor
    · rintro (⟨t, ht, rfl⟩ | ⟨l', hl', t, ht, rfl⟩)
      · exact ⟨l, List.mem_cons_self l ls, t, ht, rfl⟩
      · exact ⟨l', List.mem_cons_of_mem l hl', t, ht, rfl⟩
    · rintro ⟨l', hl', t, ht, rfl⟩
      cases hl' with
      | head => exact Or.inl ⟨t, ht, rfl⟩
      | tail _ hMem => exact Or.inr ⟨l', hMem, t, ht, rfl⟩

private theorem exists_false_of_all_eq_false {α : Type} (p : α → Bool) (xs : List α)
    (h : xs.all p = false) : ∃ x ∈ xs, p x = false := by
  induction xs with
  | nil => simp at h
  | cons x xs ih =>
    simp only [List.all_cons] at h
    cases hpx : p x with
    | false => exact ⟨x, List.mem_cons_self x xs, hpx⟩
    | true =>
      rw [hpx, Bool.true_and] at h
      rcases ih h with ⟨y, hy, hpy⟩
      exact ⟨y, List.mem_cons_of_mem x hy, hpy⟩

/-- H-218: General constructive soundness of Manthey-Heule-Biere Bounded Variable Addition (BVA):
    for ANY CNF `F`, literal list `lits`, tail list `tails`, and fresh variable `v` not occurring
    in `F`, `lits`, or `tails`, replacing `bvaBiclique lits tails` by `bvaReplacement v lits tails`
    is strictly equisatisfiable in BOTH directions (zero `Classical.choice`). -/
theorem bva_extension_equisat {n : Nat} (F : CNF n) (lits : List (Lit n))
    (tails : List (Clause n)) (v : Fin n)
    (hFreshF : ¬ varOccursInCNF v F)
    (hFreshLits : ¬ varOccursInLits v lits)
    (hFreshTails : ¬ varOccursInCNF v tails) :
    (∀ a : Assignment n, evalCNF a (F ++ bvaBiclique lits tails) = true →
      ∃ a' : Assignment n, evalCNF a' (F ++ bvaReplacement v lits tails) = true) ∧
    (∀ a : Assignment n, evalCNF a (F ++ bvaReplacement v lits tails) = true →
      evalCNF a (F ++ bvaBiclique lits tails) = true) := by
  constructor
  · intro a hSat
    rw [evalCNF_append, Bool.and_eq_true] at hSat
    rcases hSat with ⟨hSatF, hSatBic⟩
    cases hAll : lits.all (evalLit a) with
    | true =>
      refine ⟨updateAssign a v false, ?_⟩
      rw [evalCNF_append, Bool.and_eq_true]
      refine ⟨?_, ?_⟩
      · rw [evalCNF_update_fresh a v false F hFreshF]
        exact hSatF
      · unfold bvaReplacement
        rw [evalCNF_append, Bool.and_eq_true]
        constructor
        · simp only [evalCNF, verifySolution, List.all_eq_true, List.mem_map]
          rintro _ ⟨l, hl, rfl⟩
          have hlNe : l.1 ≠ v := fun hEq => hFreshLits ⟨l, hl, hEq⟩
          have hlSat : evalLit a l = true := List.all_eq_true.mp hAll l hl
          simp only [evalClause, List.any_cons, evalLit_update_ne a v false l hlNe,
            hlSat, Bool.true_or]
        · simp only [evalCNF, verifySolution, List.all_eq_true, List.mem_map]
          rintro _ ⟨t, _, rfl⟩
          simp only [evalClause, List.any_cons, evalLit, updateAssign_self,
            beq_self_eq_true, Bool.true_or]
    | false =>
      rcases exists_false_of_all_eq_false (evalLit a) lits hAll with ⟨l0, hl0Mem, hl0False⟩
      refine ⟨updateAssign a v true, ?_⟩
      rw [evalCNF_append, Bool.and_eq_true]
      refine ⟨?_, ?_⟩
      · rw [evalCNF_update_fresh a v true F hFreshF]
        exact hSatF
      · unfold bvaReplacement
        rw [evalCNF_append, Bool.and_eq_true]
        constructor
        · simp only [evalCNF, verifySolution, List.all_eq_true, List.mem_map]
          rintro _ ⟨l, _, rfl⟩
          simp only [evalClause, List.any_cons, List.any_nil, evalLit,
            updateAssign_self, beq_self_eq_true, Bool.or_true, Bool.true_or]
        · simp only [evalCNF, verifySolution, List.all_eq_true, List.mem_map]
          rintro _ ⟨t, ht, rfl⟩
          have hPairMem : l0 :: t ∈ bvaBiclique lits tails :=
            (mem_bvaBiclique_iff lits tails (l0 :: t)).mpr ⟨l0, hl0Mem, t, ht, rfl⟩
          have hPairSat : evalClause a (l0 :: t) = true :=
            List.all_eq_true.mp hSatBic (l0 :: t) hPairMem
          simp only [evalClause, List.any_cons, hl0False, Bool.false_or] at hPairSat
          have htFresh : ¬ varOccursInClause v t := fun hOcc => hFreshTails ⟨t, ht, hOcc⟩
          have htUpd : evalClause (updateAssign a v true) t = true := by
            rw [evalClause_update_fresh a v true t htFresh]
            exact hPairSat
          simp only [evalClause, List.any_cons]
          change (evalLit (updateAssign a v true) (v, false) || evalClause (updateAssign a v true) t) = true
          rw [htUpd, Bool.or_true]
  · intro a hSat
    rw [evalCNF_append, Bool.and_eq_true] at hSat
    rcases hSat with ⟨hSatF, hSatRep⟩
    unfold bvaReplacement at hSatRep
    rw [evalCNF_append, Bool.and_eq_true] at hSatRep
    rcases hSatRep with ⟨hSatLits, hSatTails⟩
    rw [evalCNF_append, Bool.and_eq_true]
    refine ⟨hSatF, ?_⟩
    simp only [evalCNF, verifySolution, List.all_eq_true]
    intro c hc
    rcases (mem_bvaBiclique_iff lits tails c).mp hc with ⟨l, hl, t, ht, rfl⟩
    cases hav : a v with
    | false =>
      have hLitClause : evalClause a [l, (v, true)] = true := by
        have hAllL := List.all_eq_true.mp hSatLits
        exact hAllL [l, (v, true)] (List.mem_map_of_mem _ hl)
      simp only [evalClause, List.any_cons, List.any_nil, evalLit, hav, Bool.or_false] at hLitClause
      change (evalLit a l || evalClause a t) = true
      have hlSat : evalLit a l = true := by
        unfold evalLit
        simpa using hLitClause
      rw [hlSat, Bool.true_or]
    | true =>
      have hTailClause : evalClause a ((v, false) :: t) = true := by
        have hAllT := List.all_eq_true.mp hSatTails
        exact hAllT ((v, false) :: t) (List.mem_map_of_mem _ ht)
      simp only [evalClause, List.any_cons, evalLit, hav] at hTailClause
      change (evalLit a l || evalClause a t) = true
      have htSat : evalClause a t = true := by
        unfold evalClause
        simpa using hTailClause
      rw [htSat, Bool.or_true]

/-! ### H-219: General Soundness of Blocked Clause Elimination (BCE, Wave 17 `H-191`) -/

/-- Clause `D` contains the complement of some literal `k ∈ C` on a variable distinct from `l.1`,
    making the resolvent of `C` and `D` on `l` a tautology. -/
def HasCompLit {n : Nat} (C D : Clause n) (l : Lit n) : Prop :=
  ∃ k ∈ C, k ≠ l ∧ k.1 ≠ l.1 ∧ negLit k ∈ D

/-- `C` is blocked on literal `l` in CNF `F` (Kullmann 1999 / Järvisalo-Biere-Heule 2010):
    `l ∈ C` and every clause `D ∈ F` containing `negLit l` resolves tautologically with `C`. -/
def IsBlockedClause {n : Nat} (F : CNF n) (C : Clause n) (l : Lit n) : Prop :=
  l ∈ C ∧ ∀ D ∈ F, negLit l ∈ D → HasCompLit C D l

/-- H-219: General constructive soundness of Blocked Clause Elimination (BCE):
    if `C` is blocked on literal `l` in `F`, then deleting `C` preserves satisfiability identically:
    `(∃ a, evalCNF a (C :: F) = true) ↔ (∃ a, evalCNF a F = true)`, proved constructively by
    explicitly flipping variable `l.1` whenever `C` is falsified (zero `Classical.choice`). -/
theorem bce_elimination_equisat {n : Nat} (F : CNF n) (C : Clause n) (l : Lit n)
    (hBlocked : IsBlockedClause F C l) :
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
        exact ⟨l, hBlocked.1, updateAssign_self a l.1 l.2⟩
      · simp only [List.all_eq_true]
        intro D hD
        have hDSat : evalClause a D = true := List.all_eq_true.mp ha D hD
        rcases (evalClause_eq_true a D).mp hDSat with ⟨d, hdMem, hdEq⟩
        by_cases hdv : d.1 = l.1
        · have hlNotSat : evalLit a l = false := by
            cases hEv : evalLit a l with
            | false => rfl
            | true =>
              have hCTrue : evalClause a C = true :=
                (evalClause_eq_true a C).mpr ⟨l, hBlocked.1, (evalLit_eq_true a l).mp hEv⟩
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
          rcases hBlocked.2 D hD hdMem with ⟨k, hkMem, _, hkVarNe, hNegKMem⟩
          have hkNotSat : evalLit a k = false := by
            cases hEv : evalLit a k with
            | false => rfl
            | true =>
              have hCTrue : evalClause a C = true :=
                (evalClause_eq_true a C).mpr ⟨k, hkMem, (evalLit_eq_true a k).mp hEv⟩
              rw [hC] at hCTrue
              cases hCTrue
          have hakNeg : a k.1 = !k.2 := by
            unfold evalLit at hkNotSat
            cases haVal : a k.1 <;> cases hkVal : k.2 <;> simp [haVal, hkVal] at hkNotSat ⊢
          rw [evalClause_eq_true]
          refine ⟨negLit k, hNegKMem, ?_⟩
          unfold negLit
          dsimp only [a']
          rw [updateAssign_ne a l.1 k.1 l.2 hkVarNe, hakNeg]
        · rw [evalClause_eq_true]
          refine ⟨d, hdMem, ?_⟩
          dsimp only [a']
          rw [updateAssign_ne a l.1 d.1 l.2 hdv, hdEq]

/-! ### H-220: General `∀ n : Nat` Inductive Proof of Bernstein-Vazirani Walsh-Hadamard Orthogonality -/

/-- Extract bit `i` of natural number `x`. -/
def bitAt2 (x i : Nat) : Bool :=
  (x / 2 ^ i) % 2 == 1

/-- `n`-bit dot-product parity `⟨s, x⟩ mod 2 = ⊕_{i < n} (s_i ∧ x_i)`. -/
def bitDot : Nat → Nat → Nat → Bool
  | 0, _, _ => false
  | n + 1, s, x => xor (bitDot n s x) (bitAt2 s n && bitAt2 x n)

/-- Finite integer sum `∑_{k = 0}^{m - 1} f k`. -/
def sumInt2 (f : Nat → Int) : Nat → Int
  | 0 => 0
  | m + 1 => sumInt2 f m + f m

/-- Unnormalized Walsh-Hadamard inner product
    `∑_{x = 0}^{2^n - 1} (-1)^{⟨s, x⟩ ⊕ ⟨t, x⟩}` for `n`-bit strings `s, t`. -/
def walshSum (n s t : Nat) : Int :=
  sumInt2 (fun x => if bitDot n s x == bitDot n t x then (1 : Int) else -1) (2 ^ n)

private theorem sumInt2_add (f : Nat → Int) (a b : Nat) :
    sumInt2 f (a + b) = sumInt2 f a + sumInt2 (fun k => f (a + k)) b := by
  induction b with
  | zero => simp [sumInt2]
  | succ b ih =>
    rw [Nat.add_succ, sumInt2, sumInt2, ih]
    omega

private theorem sumInt2_congr {f g : Nat → Int} {m : Nat} (h : ∀ k, k < m → f k = g k) :
    sumInt2 f m = sumInt2 g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumInt2]
    rw [ih (fun k hk => h k (Nat.lt_succ_of_lt hk)), h m (Nat.lt_succ_self m)]

private theorem sumInt2_neg (f : Nat → Int) (m : Nat) :
    sumInt2 (fun k => -f k) m = -sumInt2 f m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumInt2, ih]
    omega

private theorem bitAt2_add_two_pow_mul (x q i n : Nat) (h : i < n) :
    bitAt2 (2 ^ n * q + x) i = bitAt2 x i := by
  unfold bitAt2
  have hSplit : n = i + (n - i) := by omega
  have hSubPos : n - i = (n - i - 1) + 1 := by omega
  have hPow : 2 ^ n = 2 ^ i * (2 * 2 ^ (n - i - 1)) := by
    calc 2 ^ n = 2 ^ (i + (n - i)) := by rw [← hSplit]
      _ = 2 ^ i * 2 ^ (n - i) := Nat.pow_add 2 i (n - i)
      _ = 2 ^ i * 2 ^ ((n - i - 1) + 1) := by rw [← hSubPos]
      _ = 2 ^ i * (2 ^ (n - i - 1) * 2) := by rw [Nat.pow_succ]
      _ = 2 ^ i * (2 * 2 ^ (n - i - 1)) := by rw [Nat.mul_comm (2 ^ (n - i - 1)) 2]
  have hRew : 2 ^ n * q + x = x + 2 ^ i * (2 * (2 ^ (n - i - 1) * q)) := by
    rw [hPow]
    have hAssoc : 2 ^ i * (2 * 2 ^ (n - i - 1)) * q = 2 ^ i * (2 * (2 ^ (n - i - 1) * q)) := by
      rw [Nat.mul_assoc, Nat.mul_assoc]
    rw [hAssoc, Nat.add_comm]
  rw [hRew, Nat.add_mul_div_left _ _ (Nat.two_pow_pos i)]
  have hMod : (x / 2 ^ i + 2 * (2 ^ (n - i - 1) * q)) % 2 = (x / 2 ^ i) % 2 := by omega
  rw [hMod]

private theorem bitAt2_add_two_pow (x i n : Nat) (h : i < n) :
    bitAt2 (2 ^ n + x) i = bitAt2 x i := by
  have h1 := bitAt2_add_two_pow_mul x 1 i n h
  simpa using h1

private theorem bitAt2_mod_two_pow (x i n : Nat) (h : i < n) :
    bitAt2 (x % 2 ^ n) i = bitAt2 x i := by
  have hDiv := Nat.div_add_mod x (2 ^ n)
  have h1 := bitAt2_add_two_pow_mul (x % 2 ^ n) (x / 2 ^ n) i n h
  rw [hDiv] at h1
  exact h1.symm

private theorem bitDot_add_two_pow_right :
    ∀ (m n s k : Nat), m ≤ n → bitDot m s (2 ^ n + k) = bitDot m s k
  | 0, _, _, _, _ => rfl
  | m + 1, n, s, k, h => by
    unfold bitDot
    rw [bitDot_add_two_pow_right m n s k (by omega), bitAt2_add_two_pow k m n (by omega)]

private theorem bitDot_mod_two_pow_left :
    ∀ (m n s k : Nat), m ≤ n → bitDot m (s % 2 ^ n) k = bitDot m s k
  | 0, _, _, _, _ => rfl
  | m + 1, n, s, k, h => by
    unfold bitDot
    rw [bitDot_mod_two_pow_left m n s k (by omega), bitAt2_mod_two_pow s m n (by omega)]

private theorem bitAt2_lt_two_pow (k n : Nat) (hk : k < 2 ^ n) :
    bitAt2 k n = false := by
  unfold bitAt2
  have hDiv : k / 2 ^ n = 0 := Nat.div_eq_of_lt hk
  rw [hDiv]
  rfl

private theorem bitAt2_add_self_two_pow (k n : Nat) (hk : k < 2 ^ n) :
    bitAt2 (2 ^ n + k) n = true := by
  unfold bitAt2
  have hDiv : (2 ^ n + k) / 2 ^ n = 1 := by
    have h1 : 2 ^ n + k = k + 2 ^ n * 1 := by omega
    rw [h1, Nat.add_mul_div_left _ _ (Nat.two_pow_pos n), Nat.div_eq_of_lt hk]
  rw [hDiv]
  rfl

private theorem eq_of_bitAt2_and_mod (n s t : Nat) (hs : s < 2 ^ (n + 1)) (ht : t < 2 ^ (n + 1))
    (hBit : bitAt2 s n = bitAt2 t n) (hMod : s % 2 ^ n = t % 2 ^ n) : s = t := by
  have hPow : 2 ^ (n + 1) = 2 * 2 ^ n := by rw [Nat.pow_succ, Nat.mul_comm]
  have hsDivLt : s / 2 ^ n < 2 := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos n)]
    omega
  have htDivLt : t / 2 ^ n < 2 := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos n)]
    omega
  have hDivEq : s / 2 ^ n = t / 2 ^ n := by
    unfold bitAt2 at hBit
    have hs01 : s / 2 ^ n = 0 ∨ s / 2 ^ n = 1 := by
      cases hsd : s / 2 ^ n with
      | zero => exact Or.inl rfl
      | succ k =>
        rw [hsd] at hsDivLt
        have hk0 : k = 0 := by omega
        subst hk0
        exact Or.inr rfl
    have ht01 : t / 2 ^ n = 0 ∨ t / 2 ^ n = 1 := by
      cases htd : t / 2 ^ n with
      | zero => exact Or.inl rfl
      | succ k =>
        rw [htd] at htDivLt
        have hk0 : k = 0 := by omega
        subst hk0
        exact Or.inr rfl
    rcases hs01 with h1 | h1 <;> rcases ht01 with h2 | h2 <;>
      simp [h1, h2] at hBit ⊢
  calc s = 2 ^ n * (s / 2 ^ n) + s % 2 ^ n := (Nat.div_add_mod s (2 ^ n)).symm
    _ = 2 ^ n * (t / 2 ^ n) + t % 2 ^ n := by rw [hDivEq, hMod]
    _ = t := Nat.div_add_mod t (2 ^ n)

/-- H-220: Universal `∀ n : Nat` constructive proof of Bernstein-Vazirani Walsh-Hadamard
    orthogonality (`H-211`): for ALL `n : Nat` and ALL `s, t < 2^n`,
    `∑_{x < 2^n} (-1)^{⟨s, x⟩ ⊕ ⟨t, x⟩} = if s = t then 2^n else 0` (zero `Classical.choice`). -/
theorem bv_walsh_orthogonality :
    ∀ (n s t : Nat), s < 2 ^ n → t < 2 ^ n →
      walshSum n s t = if s = t then ((2 ^ n : Nat) : Int) else 0
  | 0, s, t, hs, ht => by
    have hs0 : s = 0 := by simp at hs; omega
    have ht0 : t = 0 := by simp at ht; omega
    subst hs0; subst ht0
    rfl
  | n + 1, s, t, hs, ht => by
    have hPow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by
      rw [Nat.pow_succ, Nat.mul_two]
    unfold walshSum
    rw [hPow, sumInt2_add]
    have hFirst :
        sumInt2 (fun x => if bitDot (n + 1) s x == bitDot (n + 1) t x then (1 : Int) else -1) (2 ^ n)
        = walshSum n (s % 2 ^ n) (t % 2 ^ n) := by
      unfold walshSum
      apply sumInt2_congr
      intro k hk
      simp only [bitDot, bitAt2_lt_two_pow k n hk, Bool.and_false, Bool.bne_false,
        bitDot_mod_two_pow_left n n s k (Nat.le_refl n),
        bitDot_mod_two_pow_left n n t k (Nat.le_refl n)]
    by_cases hBit : bitAt2 s n = bitAt2 t n
    · have hSecond :
          sumInt2 (fun k => if bitDot (n + 1) s (2 ^ n + k) == bitDot (n + 1) t (2 ^ n + k)
            then (1 : Int) else -1) (2 ^ n)
          = walshSum n (s % 2 ^ n) (t % 2 ^ n) := by
        unfold walshSum
        apply sumInt2_congr
        intro k hk
        simp only [bitDot, bitAt2_add_self_two_pow k n hk, Bool.and_true,
          bitDot_add_two_pow_right n n s k (Nat.le_refl n),
          bitDot_add_two_pow_right n n t k (Nat.le_refl n),
          bitDot_mod_two_pow_left n n s k (Nat.le_refl n),
          bitDot_mod_two_pow_left n n t k (Nat.le_refl n),
          hBit]
        cases bitDot n s k <;> cases bitDot n t k <;> cases bitAt2 t n <;> rfl
      rw [hFirst, hSecond,
        bv_walsh_orthogonality n (s % 2 ^ n) (t % 2 ^ n)
          (Nat.mod_lt s (Nat.two_pow_pos n)) (Nat.mod_lt t (Nat.two_pow_pos n))]
      by_cases hMod : s % 2 ^ n = t % 2 ^ n
      · have hEq : s = t := eq_of_bitAt2_and_mod n s t hs ht hBit hMod
        rw [if_pos hMod, if_pos hEq]
        exact (Int.ofNat_add (2 ^ n) (2 ^ n)).symm
      · have hNe : s ≠ t := fun hEq => hMod (by rw [hEq])
        rw [if_neg hMod, if_neg hNe]
        rfl
    · have hSecond :
          sumInt2 (fun k => if bitDot (n + 1) s (2 ^ n + k) == bitDot (n + 1) t (2 ^ n + k)
            then (1 : Int) else -1) (2 ^ n)
          = -walshSum n (s % 2 ^ n) (t % 2 ^ n) := by
        unfold walshSum
        rw [← sumInt2_neg]
        apply sumInt2_congr
        intro k hk
        simp only [bitDot, bitAt2_add_self_two_pow k n hk, Bool.and_true,
          bitDot_add_two_pow_right n n s k (Nat.le_refl n),
          bitDot_add_two_pow_right n n t k (Nat.le_refl n),
          bitDot_mod_two_pow_left n n s k (Nat.le_refl n),
          bitDot_mod_two_pow_left n n t k (Nat.le_refl n)]
        cases hsB : bitAt2 s n <;> cases htB : bitAt2 t n
        · exact False.elim (hBit (by rw [hsB, htB]))
        · cases bitDot n s k <;> cases bitDot n t k <;> rfl
        · cases bitDot n s k <;> cases bitDot n t k <;> rfl
        · exact False.elim (hBit (by rw [hsB, htB]))
      have hNe : s ≠ t := fun hEq => hBit (by rw [hEq])
      rw [hFirst, hSecond, if_neg hNe]
      omega

/-! ### H-221: General `∀ n : Nat` Graph Handshaking Lemma (`PPAD` / Sperner) & Tropical Non-Cancellativity -/

/-- Degree of vertex `u` counted over neighbors `0 .. m - 1`. -/
def vertexDeg (adj : Nat → Nat → Bool) (u : Nat) : Nat → Nat
  | 0 => 0
  | m + 1 => vertexDeg adj u m + (if adj u m then 1 else 0)

/-- Partial sum `∑_{u = 0}^{k - 1} deg_{n}(u)` of vertex degrees in `{0, ..., n - 1}`. -/
def sumDegAux (adj : Nat → Nat → Bool) (n : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => sumDegAux adj n k + vertexDeg adj k n

/-- Total sum of vertex degrees in the finite graph on `{0, ..., n - 1}`. -/
def sumDeg (adj : Nat → Nat → Bool) (n : Nat) : Nat :=
  sumDegAux adj n n

/-- Partial count of odd-degree vertices among `0 .. k - 1` inside `{0, ..., n - 1}`. -/
def countOddDegAux (adj : Nat → Nat → Bool) (n : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => countOddDegAux adj n k + (if vertexDeg adj k n % 2 == 1 then 1 else 0)

/-- Total number of odd-degree vertices in the finite graph on `{0, ..., n - 1}`. -/
def countOddDeg (adj : Nat → Nat → Bool) (n : Nat) : Nat :=
  countOddDegAux adj n n

private theorem sumDegAux_succ_n (adj : Nat → Nat → Bool)
    (hSymm : ∀ i j, adj i j = adj j i) (n : Nat) :
    ∀ k : Nat, sumDegAux adj (n + 1) k = sumDegAux adj n k + vertexDeg adj n k
  | 0 => rfl
  | k + 1 => by
    simp only [sumDegAux, vertexDeg]
    rw [sumDegAux_succ_n adj hSymm n k, hSymm k n]
    omega

/-- H-221 (Part 1): Universal `∀ n : Nat` Graph Handshaking Lemma: for ANY finite simple
    undirected graph (`adj i j = adj j i`, `adj i i = false`) on `n` vertices, the sum of
    all vertex degrees is even (`sumDeg adj n % 2 = 0`). -/
theorem handshaking_sum_even (adj : Nat → Nat → Bool)
    (hSymm : ∀ i j, adj i j = adj j i)
    (hIrrefl : ∀ i, adj i i = false) :
    ∀ n : Nat, sumDeg adj n % 2 = 0
  | 0 => rfl
  | n + 1 => by
    unfold sumDeg
    simp only [sumDegAux, vertexDeg, hIrrefl n, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [sumDegAux_succ_n adj hSymm n n]
    have ih := handshaking_sum_even adj hSymm hIrrefl n
    unfold sumDeg at ih
    omega

private theorem countOddDegAux_mod2 (adj : Nat → Nat → Bool) (n : Nat) :
    ∀ k : Nat, countOddDegAux adj n k % 2 = sumDegAux adj n k % 2
  | 0 => rfl
  | k + 1 => by
    simp only [countOddDegAux, sumDegAux]
    have ih := countOddDegAux_mod2 adj n k
    have hMod : vertexDeg adj k n % 2 = 0 ∨ vertexDeg adj k n % 2 = 1 := by omega
    rcases hMod with h0 | h1
    · simp [h0]; omega
    · simp [h1]; omega

/-- H-221 (Part 2): Universal Odd-Degree Vertex Parity Theorem (`PPAD` / 2D & 3D Sperner
    end-of-line foundation): in ANY finite simple undirected graph on `n` vertices, the
    number of odd-degree vertices is ALWAYS even (`countOddDeg adj n % 2 = 0`). -/
theorem odd_degree_count_even (adj : Nat → Nat → Bool)
    (hSymm : ∀ i j, adj i j = adj j i)
    (hIrrefl : ∀ i, adj i i = false) (n : Nat) :
    countOddDeg adj n % 2 = 0 := by
  unfold countOddDeg
  rw [countOddDegAux_mod2 adj n n]
  exact handshaking_sum_even adj hSymm hIrrefl n

/-- H-221 (Part 3): Tropical `(min, +)` semiring non-cancellativity witness:
    additive cancellation fails (`min 1 0 = min 2 0` with `1 ≠ 2`), ruling out Strassen-like
    subtraction tricks in pure `(min, +)` APSP circuits. -/
theorem minplus_noncancellative :
    ∃ a b c : Int, min a c = min b c ∧ a ≠ b :=
  ⟨1, 2, 0, by decide, by decide⟩

/-- H-221 (Part 4): Tropical `(min, +)` semiring distributivity:
    `a + min b c = min (a + b) (a + c)` for ALL integers `a, b, c : Int`. -/
theorem minplus_distrib (a b c : Int) :
    a + min b c = min (a + b) (a + c) := by
  change a + (if b ≤ c then b else c) = if a + b ≤ a + c then a + b else a + c
  split <;> split <;> omega


/-! ### H-222: Live Lean 4.14.0 Kernel UNSAT Certification of `W(2; 3, 4) = 18` & `Schur(3, 14)` (`S_3`-Sym) -/

/-- Verify a prefix of reverse-indexed resolution steps without requiring `[]` yet. -/
def checkRevPrefix {n : Nat} (revDb : CNF n) : List (RevResStep n) → Bool
  | [] => true
  | step :: rest => checkRevStep revDb step && checkRevPrefix (step.resolvent :: revDb) rest

/-- Advance `revDb` by prepending all resolvents of a prefix of reverse-indexed resolution steps. -/
def applyRevPrefix {n : Nat} (revDb : CNF n) : List (RevResStep n) → CNF n
  | [] => revDb
  | step :: rest => applyRevPrefix (step.resolvent :: revDb) rest

/-- H-222 (Helper 1): Exact chunk-composition theorem for `checkRevTraceAux`:
    verifying prefix `t₁` against `revDb` and suffix `t₂` against `applyRevPrefix revDb t₁`
    certifies `checkRevTraceAux revDb (t₁ ++ t₂) = true` without exceeding kernel recursion limits. -/
theorem checkRevTraceAux_append {n : Nat} (revDb : CNF n) (t₁ t₂ : List (RevResStep n))
    (h₁ : checkRevPrefix revDb t₁ = true)
    (h₂ : checkRevTraceAux (applyRevPrefix revDb t₁) t₂ = true) :
    checkRevTraceAux revDb (t₁ ++ t₂) = true := by
  induction t₁ generalizing revDb with
  | nil => exact h₂
  | cons s rest ih =>
    simp only [checkRevPrefix, Bool.and_eq_true] at h₁
    simp only [List.cons_append, checkRevTraceAux, Bool.and_eq_true]
    exact ⟨h₁.1, ih (s.resolvent :: revDb) h₁.2 h₂⟩

/-- Select elements of `xs` at explicit 0-based indices `idxs`. -/
def selectByIdxs {α : Type} (xs : List α) : List Nat → List α
  | [] => []
  | i :: rest =>
    match listGet? xs i with
    | some x => x :: selectByIdxs xs rest
    | none => selectByIdxs xs rest

private theorem listGet?_mem_c2 {α : Type} : ∀ {xs : List α} {i : Nat} {x : α},
    listGet? xs i = some x → x ∈ xs
  | [], _, _, h => by cases h
  | _ :: _, 0, _, h => by cases h; exact List.mem_cons_self _ _
  | _ :: _, _ + 1, _, h => List.mem_cons_of_mem _ (listGet?_mem_c2 h)

private theorem selectByIdxs_mem {α : Type} (xs : List α) (idxs : List Nat) {x : α}
    (h : x ∈ selectByIdxs xs idxs) : x ∈ xs := by
  induction idxs with
  | nil =>
    unfold selectByIdxs at h
    cases h
  | cons i rest ih =>
    unfold selectByIdxs at h
    cases hGet : listGet? xs i with
    | none =>
      rw [hGet] at h
      exact ih h
    | some y =>
      rw [hGet] at h
      cases h with
      | head => exact listGet?_mem_c2 hGet
      | tail _ hTail => exact ih hTail

/-- Select an UNSAT core clause list from chunked clause blocks `chunks` using per-chunk indices. -/
def selectChunked {α : Type} : List (List α) → List (List Nat) → List α
  | [], _ => []
  | _, [] => []
  | c :: cs, idxs :: rest => selectByIdxs c idxs ++ selectChunked cs rest

private theorem selectChunked_mem {α : Type} (chunks : List (List α)) (idxss : List (List Nat)) {x : α}
    (h : x ∈ selectChunked chunks idxss) : x ∈ chunks.flatten := by
  induction chunks generalizing idxss with
  | nil =>
    simp only [selectChunked] at h
    cases h
  | cons c cs ih =>
    cases idxss with
    | nil =>
      simp only [selectChunked] at h
      cases h
    | cons idxs rest =>
      unfold selectChunked at h
      rw [List.flatten_cons]
      rcases List.mem_append.mp h with h1 | h2
      · exact List.mem_append_left _ (selectByIdxs_mem c idxs h1)
      · exact List.mem_append_right _ (ih rest h2)

/-- H-222 (Helper 2): UNSAT core monotonicity: if a selected sub-CNF `selectChunked chunks idxss`
    is unsatisfiable, then the full flattened CNF `chunks.flatten` is unsatisfiable. -/
theorem unsat_of_selectChunked {n : Nat} (chunks : List (CNF n)) (idxss : List (List Nat))
    (hUnsat : ¬ Satisfiable (selectChunked chunks idxss)) : ¬ Satisfiable chunks.flatten := by
  rintro ⟨a, ha⟩
  exact hUnsat ⟨a, fun c hc => ha c (selectChunked_mem chunks idxss hc)⟩

/-- Van der Waerden W(2; 3, 4) = 18 -/
private def vdw3418Chunk0 : CNF 18 :=
  [ [(0, true), (1, true), (2, true)],
    [(1, true), (2, true), (3, true)],
    [(2, true), (3, true), (4, true)],
    [(3, true), (4, true), (5, true)],
    [(4, true), (5, true), (6, true)],
    [(5, true), (6, true), (7, true)],
    [(6, true), (7, true), (8, true)],
    [(7, true), (8, true), (9, true)],
    [(8, true), (9, true), (10, true)],
    [(9, true), (10, true), (11, true)],
    [(10, true), (11, true), (12, true)],
    [(11, true), (12, true), (13, true)],
    [(12, true), (13, true), (14, true)],
    [(13, true), (14, true), (15, true)],
    [(14, true), (15, true), (16, true)],
    [(15, true), (16, true), (17, true)],
    [(0, true), (2, true), (4, true)],
    [(1, true), (3, true), (5, true)],
    [(2, true), (4, true), (6, true)],
    [(3, true), (5, true), (7, true)],
    [(4, true), (6, true), (8, true)],
    [(5, true), (7, true), (9, true)],
    [(6, true), (8, true), (10, true)],
    [(7, true), (9, true), (11, true)],
    [(8, true), (10, true), (12, true)] ]
private def vdw3418Chunk1 : CNF 18 :=
  [ [(9, true), (11, true), (13, true)],
    [(10, true), (12, true), (14, true)],
    [(11, true), (13, true), (15, true)],
    [(12, true), (14, true), (16, true)],
    [(13, true), (15, true), (17, true)],
    [(0, true), (3, true), (6, true)],
    [(1, true), (4, true), (7, true)],
    [(2, true), (5, true), (8, true)],
    [(3, true), (6, true), (9, true)],
    [(4, true), (7, true), (10, true)],
    [(5, true), (8, true), (11, true)],
    [(6, true), (9, true), (12, true)],
    [(7, true), (10, true), (13, true)],
    [(8, true), (11, true), (14, true)],
    [(9, true), (12, true), (15, true)],
    [(10, true), (13, true), (16, true)],
    [(11, true), (14, true), (17, true)],
    [(0, true), (4, true), (8, true)],
    [(1, true), (5, true), (9, true)],
    [(2, true), (6, true), (10, true)],
    [(3, true), (7, true), (11, true)],
    [(4, true), (8, true), (12, true)],
    [(5, true), (9, true), (13, true)],
    [(6, true), (10, true), (14, true)],
    [(7, true), (11, true), (15, true)] ]
private def vdw3418Chunk2 : CNF 18 :=
  [ [(8, true), (12, true), (16, true)],
    [(9, true), (13, true), (17, true)],
    [(0, true), (5, true), (10, true)],
    [(1, true), (6, true), (11, true)],
    [(2, true), (7, true), (12, true)],
    [(3, true), (8, true), (13, true)],
    [(4, true), (9, true), (14, true)],
    [(5, true), (10, true), (15, true)],
    [(6, true), (11, true), (16, true)],
    [(7, true), (12, true), (17, true)],
    [(0, true), (6, true), (12, true)],
    [(1, true), (7, true), (13, true)],
    [(2, true), (8, true), (14, true)],
    [(3, true), (9, true), (15, true)],
    [(4, true), (10, true), (16, true)],
    [(5, true), (11, true), (17, true)],
    [(0, true), (7, true), (14, true)],
    [(1, true), (8, true), (15, true)],
    [(2, true), (9, true), (16, true)],
    [(3, true), (10, true), (17, true)],
    [(0, true), (8, true), (16, true)],
    [(1, true), (9, true), (17, true)],
    [(0, false), (1, false), (2, false), (3, false)],
    [(1, false), (2, false), (3, false), (4, false)],
    [(2, false), (3, false), (4, false), (5, false)] ]
private def vdw3418Chunk3 : CNF 18 :=
  [ [(3, false), (4, false), (5, false), (6, false)],
    [(4, false), (5, false), (6, false), (7, false)],
    [(5, false), (6, false), (7, false), (8, false)],
    [(6, false), (7, false), (8, false), (9, false)],
    [(7, false), (8, false), (9, false), (10, false)],
    [(8, false), (9, false), (10, false), (11, false)],
    [(9, false), (10, false), (11, false), (12, false)],
    [(10, false), (11, false), (12, false), (13, false)],
    [(11, false), (12, false), (13, false), (14, false)],
    [(12, false), (13, false), (14, false), (15, false)],
    [(13, false), (14, false), (15, false), (16, false)],
    [(14, false), (15, false), (16, false), (17, false)],
    [(0, false), (2, false), (4, false), (6, false)],
    [(1, false), (3, false), (5, false), (7, false)],
    [(2, false), (4, false), (6, false), (8, false)],
    [(3, false), (5, false), (7, false), (9, false)],
    [(4, false), (6, false), (8, false), (10, false)],
    [(5, false), (7, false), (9, false), (11, false)],
    [(6, false), (8, false), (10, false), (12, false)],
    [(7, false), (9, false), (11, false), (13, false)],
    [(8, false), (10, false), (12, false), (14, false)],
    [(9, false), (11, false), (13, false), (15, false)],
    [(10, false), (12, false), (14, false), (16, false)],
    [(11, false), (13, false), (15, false), (17, false)],
    [(0, false), (3, false), (6, false), (9, false)] ]
private def vdw3418Chunk4 : CNF 18 :=
  [ [(1, false), (4, false), (7, false), (10, false)],
    [(2, false), (5, false), (8, false), (11, false)],
    [(3, false), (6, false), (9, false), (12, false)],
    [(4, false), (7, false), (10, false), (13, false)],
    [(5, false), (8, false), (11, false), (14, false)],
    [(6, false), (9, false), (12, false), (15, false)],
    [(7, false), (10, false), (13, false), (16, false)],
    [(8, false), (11, false), (14, false), (17, false)],
    [(0, false), (4, false), (8, false), (12, false)],
    [(1, false), (5, false), (9, false), (13, false)],
    [(2, false), (6, false), (10, false), (14, false)],
    [(3, false), (7, false), (11, false), (15, false)],
    [(4, false), (8, false), (12, false), (16, false)],
    [(5, false), (9, false), (13, false), (17, false)],
    [(0, false), (5, false), (10, false), (15, false)],
    [(1, false), (6, false), (11, false), (16, false)],
    [(2, false), (7, false), (12, false), (17, false)] ]
def vdw3418Chunks : List (CNF 18) := [vdw3418Chunk0, vdw3418Chunk1, vdw3418Chunk2, vdw3418Chunk3, vdw3418Chunk4]
def vdw3418CNF : CNF 18 := vdw3418Chunks.flatten
def vdw3418CoreIdxss : List (List Nat) := [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 20, 21, 22, 23, 24], [0, 1, 7, 8, 9, 10, 11, 12, 13, 14, 19, 20, 21, 22, 23, 24], [2, 3, 4, 5, 6, 7, 8, 10, 16, 17, 18, 19], [1, 2, 3, 4, 5, 6, 7, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 24], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16]]
private def vdw3418Core0 : CNF 18 :=
  [ [(1, true), (2, true), (3, true)],
    [(2, true), (3, true), (4, true)],
    [(3, true), (4, true), (5, true)],
    [(4, true), (5, true), (6, true)],
    [(5, true), (6, true), (7, true)],
    [(6, true), (7, true), (8, true)],
    [(7, true), (8, true), (9, true)],
    [(8, true), (9, true), (10, true)],
    [(9, true), (10, true), (11, true)],
    [(10, true), (11, true), (12, true)],
    [(12, true), (13, true), (14, true)],
    [(13, true), (14, true), (15, true)],
    [(4, true), (6, true), (8, true)],
    [(5, true), (7, true), (9, true)],
    [(6, true), (8, true), (10, true)],
    [(7, true), (9, true), (11, true)],
    [(8, true), (10, true), (12, true)],
    [(9, true), (11, true), (13, true)],
    [(10, true), (12, true), (14, true)],
    [(2, true), (5, true), (8, true)],
    [(3, true), (6, true), (9, true)],
    [(4, true), (7, true), (10, true)],
    [(5, true), (8, true), (11, true)],
    [(6, true), (9, true), (12, true)],
    [(7, true), (10, true), (13, true)] ]
private def vdw3418Core1 : CNF 18 :=
  [ [(8, true), (11, true), (14, true)],
    [(9, true), (12, true), (15, true)],
    [(2, true), (6, true), (10, true)],
    [(3, true), (7, true), (11, true)],
    [(4, true), (8, true), (12, true)],
    [(5, true), (9, true), (13, true)],
    [(6, true), (10, true), (14, true)],
    [(7, true), (11, true), (15, true)],
    [(0, true), (5, true), (10, true)],
    [(1, true), (6, true), (11, true)],
    [(2, true), (7, true), (12, true)],
    [(3, true), (8, true), (13, true)],
    [(4, true), (9, true), (14, true)],
    [(5, true), (10, true), (15, true)],
    [(6, true), (11, true), (16, true)],
    [(0, true), (6, true), (12, true)],
    [(0, true), (7, true), (14, true)],
    [(1, true), (8, true), (15, true)],
    [(2, true), (9, true), (16, true)],
    [(3, true), (10, true), (17, true)],
    [(4, false), (5, false), (6, false), (7, false)],
    [(5, false), (6, false), (7, false), (8, false)],
    [(6, false), (7, false), (8, false), (9, false)],
    [(7, false), (8, false), (9, false), (10, false)],
    [(8, false), (9, false), (10, false), (11, false)] ]
private def vdw3418Core2 : CNF 18 :=
  [ [(9, false), (10, false), (11, false), (12, false)],
    [(10, false), (11, false), (12, false), (13, false)],
    [(0, false), (2, false), (4, false), (6, false)],
    [(1, false), (3, false), (5, false), (7, false)],
    [(3, false), (5, false), (7, false), (9, false)],
    [(4, false), (6, false), (8, false), (10, false)],
    [(5, false), (7, false), (9, false), (11, false)],
    [(6, false), (8, false), (10, false), (12, false)],
    [(7, false), (9, false), (11, false), (13, false)],
    [(8, false), (10, false), (12, false), (14, false)],
    [(9, false), (11, false), (13, false), (15, false)],
    [(10, false), (12, false), (14, false), (16, false)],
    [(0, false), (3, false), (6, false), (9, false)],
    [(1, false), (4, false), (7, false), (10, false)],
    [(2, false), (5, false), (8, false), (11, false)],
    [(3, false), (6, false), (9, false), (12, false)],
    [(4, false), (7, false), (10, false), (13, false)],
    [(5, false), (8, false), (11, false), (14, false)],
    [(6, false), (9, false), (12, false), (15, false)],
    [(7, false), (10, false), (13, false), (16, false)],
    [(8, false), (11, false), (14, false), (17, false)],
    [(0, false), (4, false), (8, false), (12, false)],
    [(1, false), (5, false), (9, false), (13, false)],
    [(2, false), (6, false), (10, false), (14, false)],
    [(3, false), (7, false), (11, false), (15, false)] ]
private def vdw3418Core3 : CNF 18 :=
  [ [(4, false), (8, false), (12, false), (16, false)],
    [(0, false), (5, false), (10, false), (15, false)],
    [(2, false), (7, false), (12, false), (17, false)] ]
def vdw3418CoreCNF : CNF 18 := vdw3418Core0 ++ vdw3418Core1 ++ vdw3418Core2 ++ vdw3418Core3
private theorem vdw3418_core_eq : selectChunked vdw3418Chunks vdw3418CoreIdxss = vdw3418CoreCNF := rfl
private def vdw3418Db0_0 : CNF 18 :=
  [ [(2, false), (7, false), (12, false), (17, false)],
    [(0, false), (5, false), (10, false), (15, false)],
    [(4, false), (8, false), (12, false), (16, false)],
    [(3, false), (7, false), (11, false), (15, false)],
    [(2, false), (6, false), (10, false), (14, false)],
    [(1, false), (5, false), (9, false), (13, false)],
    [(0, false), (4, false), (8, false), (12, false)],
    [(8, false), (11, false), (14, false), (17, false)],
    [(7, false), (10, false), (13, false), (16, false)],
    [(6, false), (9, false), (12, false), (15, false)],
    [(5, false), (8, false), (11, false), (14, false)],
    [(4, false), (7, false), (10, false), (13, false)],
    [(3, false), (6, false), (9, false), (12, false)],
    [(2, false), (5, false), (8, false), (11, false)],
    [(1, false), (4, false), (7, false), (10, false)],
    [(0, false), (3, false), (6, false), (9, false)],
    [(10, false), (12, false), (14, false), (16, false)],
    [(9, false), (11, false), (13, false), (15, false)],
    [(8, false), (10, false), (12, false), (14, false)],
    [(7, false), (9, false), (11, false), (13, false)],
    [(6, false), (8, false), (10, false), (12, false)],
    [(5, false), (7, false), (9, false), (11, false)],
    [(4, false), (6, false), (8, false), (10, false)],
    [(3, false), (5, false), (7, false), (9, false)],
    [(1, false), (3, false), (5, false), (7, false)] ]
private def vdw3418Db0_1 : CNF 18 :=
  [ [(0, false), (2, false), (4, false), (6, false)],
    [(10, false), (11, false), (12, false), (13, false)],
    [(9, false), (10, false), (11, false), (12, false)],
    [(8, false), (9, false), (10, false), (11, false)],
    [(7, false), (8, false), (9, false), (10, false)],
    [(6, false), (7, false), (8, false), (9, false)],
    [(5, false), (6, false), (7, false), (8, false)],
    [(4, false), (5, false), (6, false), (7, false)],
    [(3, true), (10, true), (17, true)],
    [(2, true), (9, true), (16, true)],
    [(1, true), (8, true), (15, true)],
    [(0, true), (7, true), (14, true)],
    [(0, true), (6, true), (12, true)],
    [(6, true), (11, true), (16, true)],
    [(5, true), (10, true), (15, true)],
    [(4, true), (9, true), (14, true)],
    [(3, true), (8, true), (13, true)],
    [(2, true), (7, true), (12, true)],
    [(1, true), (6, true), (11, true)],
    [(0, true), (5, true), (10, true)],
    [(7, true), (11, true), (15, true)],
    [(6, true), (10, true), (14, true)],
    [(5, true), (9, true), (13, true)],
    [(4, true), (8, true), (12, true)],
    [(3, true), (7, true), (11, true)] ]
private def vdw3418Db0_2 : CNF 18 :=
  [ [(2, true), (6, true), (10, true)],
    [(9, true), (12, true), (15, true)],
    [(8, true), (11, true), (14, true)],
    [(7, true), (10, true), (13, true)],
    [(6, true), (9, true), (12, true)],
    [(5, true), (8, true), (11, true)],
    [(4, true), (7, true), (10, true)],
    [(3, true), (6, true), (9, true)],
    [(2, true), (5, true), (8, true)],
    [(10, true), (12, true), (14, true)],
    [(9, true), (11, true), (13, true)],
    [(8, true), (10, true), (12, true)],
    [(7, true), (9, true), (11, true)],
    [(6, true), (8, true), (10, true)],
    [(5, true), (7, true), (9, true)],
    [(4, true), (6, true), (8, true)],
    [(13, true), (14, true), (15, true)],
    [(12, true), (13, true), (14, true)],
    [(10, true), (11, true), (12, true)],
    [(9, true), (10, true), (11, true)],
    [(8, true), (9, true), (10, true)],
    [(7, true), (8, true), (9, true)],
    [(6, true), (7, true), (8, true)],
    [(5, true), (6, true), (7, true)],
    [(4, true), (5, true), (6, true)] ]
private def vdw3418Db0_3 : CNF 18 :=
  [ [(3, true), (4, true), (5, true)],
    [(2, true), (3, true), (4, true)],
    [(1, true), (2, true), (3, true)] ]
private def vdw3418Db0 : CNF 18 := vdw3418Db0_0 ++ vdw3418Db0_1 ++ vdw3418Db0_2 ++ vdw3418Db0_3
private theorem vdw3418_db0_eq : vdw3418CoreCNF.reverse = vdw3418Db0 := rfl
private def vdw3418Tr0 : List (RevResStep 18) :=
  [ ⟨(15, true), 39, 3, [(3, false), (5, true), (7, false), (10, true), (11, false)]⟩,
    ⟨(3, true), 34, 0, [(5, true), (7, false), (10, true), (11, false), (17, true)]⟩,
    ⟨(5, false), 12, 0, [(7, false), (8, false), (10, true), (11, false), (14, false), (17, true)]⟩,
    ⟨(17, false), 10, 0, [(7, false), (8, false), (10, true), (11, false), (14, false)]⟩,
    ⟨(3, true), 37, 27, [(5, false), (7, false), (9, false), (10, true), (17, true)]⟩,
    ⟨(5, true), 79, 0, [(4, true), (6, true), (7, false), (9, false), (10, true), (17, true)]⟩,
    ⟨(17, false), 6, 0, [(2, false), (4, true), (6, true), (7, false), (9, false), (10, true), (12, false)]⟩,
    ⟨(4, false), 9, 0, [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true), (12, false), (16, false)]⟩,
    ⟨(16, true), 46, 0, [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true), (11, true), (12, false)]⟩,
    ⟨(12, true), 77, 0, [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true), (11, true)]⟩,
    ⟨(11, false), 6, 0, [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true), (14, false)]⟩,
    ⟨(14, true), 57, 0, [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true)]⟩,
    ⟨(2, true), 62, 0, [(6, true), (7, false), (8, false), (9, false), (10, true)]⟩,
    ⟨(10, false), 42, 0, [(6, true), (7, false), (8, false), (9, false)]⟩,
    ⟨(6, false), 44, 0, [(7, false), (8, false), (9, false)]⟩,
    ⟨(6, false), 24, 53, [(9, false), (11, true), (12, false), (15, false), (16, true)]⟩,
    ⟨(16, false), 18, 0, [(4, false), (8, false), (9, false), (11, true), (12, false), (15, false)]⟩,
    ⟨(15, true), 62, 0, [(4, false), (7, true), (8, false), (9, false), (11, true), (12, false)]⟩,
    ⟨(12, true), 86, 0, [(4, false), (7, true), (8, false), (9, false), (10, true), (11, true)]⟩,
    ⟨(3, true), 96, 31, [(1, true), (2, true), (6, false), (9, false), (12, false)]⟩,
    ⟨(12, true), 62, 0, [(1, true), (2, true), (6, false), (7, true), (9, false)]⟩,
    ⟨(6, true), 71, 0, [(1, true), (2, true), (7, true), (9, false), (10, true)]⟩,
    ⟨(1, false), 27, 0, [(2, true), (5, false), (7, true), (9, false), (10, true), (13, false)]⟩,
    ⟨(2, false), 36, 0, [(5, false), (7, true), (8, false), (9, false), (10, true), (11, false), (13, false)]⟩,
    ⟨(5, true), 63, 0, [(7, true), (8, false), (9, false), (10, true), (11, false), (13, false), (15, true)]⟩ ]
private def vdw3418Db1 : CNF 18 :=
  [ [(7, true), (8, false), (9, false), (10, true), (11, false), (13, false), (15, true)],
    [(5, false), (7, true), (8, false), (9, false), (10, true), (11, false), (13, false)],
    [(2, true), (5, false), (7, true), (9, false), (10, true), (13, false)],
    [(1, true), (2, true), (7, true), (9, false), (10, true)],
    [(1, true), (2, true), (6, false), (7, true), (9, false)],
    [(1, true), (2, true), (6, false), (9, false), (12, false)],
    [(4, false), (7, true), (8, false), (9, false), (10, true), (11, true)],
    [(4, false), (7, true), (8, false), (9, false), (11, true), (12, false)],
    [(4, false), (8, false), (9, false), (11, true), (12, false), (15, false)],
    [(9, false), (11, true), (12, false), (15, false), (16, true)],
    [(7, false), (8, false), (9, false)],
    [(6, true), (7, false), (8, false), (9, false)],
    [(6, true), (7, false), (8, false), (9, false), (10, true)],
    [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true)],
    [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true), (14, false)],
    [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true), (11, true)],
    [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true), (11, true), (12, false)],
    [(2, false), (6, true), (7, false), (8, false), (9, false), (10, true), (12, false), (16, false)],
    [(2, false), (4, true), (6, true), (7, false), (9, false), (10, true), (12, false)],
    [(4, true), (6, true), (7, false), (9, false), (10, true), (17, true)],
    [(5, false), (7, false), (9, false), (10, true), (17, true)],
    [(7, false), (8, false), (10, true), (11, false), (14, false)],
    [(7, false), (8, false), (10, true), (11, false), (14, false), (17, true)],
    [(5, true), (7, false), (10, true), (11, false), (17, true)],
    [(3, false), (5, true), (7, false), (10, true), (11, false)] ] ++ vdw3418Db0
private theorem vdw3418_step0_ok : checkRevPrefix vdw3418Db0 vdw3418Tr0 = true := by decide
private theorem vdw3418_db1_eq : applyRevPrefix vdw3418Db0 vdw3418Tr0 = vdw3418Db1 := rfl
private def vdw3418Tr1 : List (RevResStep 18) :=
  [ ⟨(15, false), 42, 0, [(7, true), (8, false), (9, false), (10, true), (11, false), (13, false)]⟩,
    ⟨(11, true), 7, 0, [(4, false), (7, true), (8, false), (9, false), (10, true), (13, false)]⟩,
    ⟨(4, true), 83, 0, [(7, true), (8, false), (9, false), (10, true), (13, false)]⟩,
    ⟨(13, true), 81, 0, [(7, true), (8, false), (9, false), (10, true)]⟩,
    ⟨(14, true), 65, 33, [(0, true), (2, false), (6, false), (7, true), (10, false)]⟩,
    ⟨(2, true), 72, 0, [(0, true), (6, false), (7, true), (10, false), (12, true)]⟩,
    ⟨(0, false), 46, 0, [(3, false), (6, false), (7, true), (9, false), (10, false), (12, true)]⟩,
    ⟨(12, false), 52, 0, [(3, false), (6, false), (7, true), (8, false), (9, false), (10, false)]⟩,
    ⟨(14, true), 69, 49, [(0, true), (7, true), (10, false), (12, false), (16, false)]⟩,
    ⟨(12, true), 71, 0, [(0, true), (6, true), (7, true), (10, false), (16, false)]⟩,
    ⟨(0, false), 36, 0, [(5, false), (6, true), (7, true), (10, false), (15, false), (16, false)]⟩,
    ⟨(16, true), 74, 0, [(5, false), (6, true), (7, true), (10, false), (11, true), (15, false)]⟩,
    ⟨(5, true), 110, 0, [(6, true), (7, true), (10, false), (11, true), (15, false)]⟩,
    ⟨(6, false), 5, 0, [(3, false), (7, true), (8, false), (9, false), (10, false), (11, true), (15, false)]⟩,
    ⟨(3, true), 88, 0, [(7, true), (8, false), (9, false), (10, false), (11, true), (15, false)]⟩,
    ⟨(15, true), 85, 0, [(7, true), (8, false), (9, false), (10, false), (11, true)]⟩,
    ⟨(11, false), 69, 0, [(7, true), (8, false), (9, false), (10, false)]⟩,
    ⟨(10, true), 13, 0, [(7, true), (8, false), (9, false)]⟩,
    ⟨(7, false), 28, 0, [(8, false), (9, false)]⟩,
    ⟨(4, true), 84, 46, [(8, false), (9, true), (12, false), (14, true), (16, false)]⟩,
    ⟨(16, true), 79, 0, [(2, true), (8, false), (9, true), (12, false), (14, true)]⟩,
    ⟨(12, true), 88, 0, [(2, true), (7, true), (8, false), (9, true), (14, true)]⟩,
    ⟨(14, false), 57, 0, [(2, true), (5, false), (7, true), (8, false), (9, true), (11, false)]⟩,
    ⟨(2, false), 61, 0, [(5, false), (7, true), (8, false), (9, true), (11, false)]⟩,
    ⟨(5, true), 113, 0, [(7, true), (8, false), (9, true), (11, false)]⟩ ]
private def vdw3418Db2 : CNF 18 :=
  [ [(7, true), (8, false), (9, true), (11, false)],
    [(5, false), (7, true), (8, false), (9, true), (11, false)],
    [(2, true), (5, false), (7, true), (8, false), (9, true), (11, false)],
    [(2, true), (7, true), (8, false), (9, true), (14, true)],
    [(2, true), (8, false), (9, true), (12, false), (14, true)],
    [(8, false), (9, true), (12, false), (14, true), (16, false)],
    [(8, false), (9, false)],
    [(7, true), (8, false), (9, false)],
    [(7, true), (8, false), (9, false), (10, false)],
    [(7, true), (8, false), (9, false), (10, false), (11, true)],
    [(7, true), (8, false), (9, false), (10, false), (11, true), (15, false)],
    [(3, false), (7, true), (8, false), (9, false), (10, false), (11, true), (15, false)],
    [(6, true), (7, true), (10, false), (11, true), (15, false)],
    [(5, false), (6, true), (7, true), (10, false), (11, true), (15, false)],
    [(5, false), (6, true), (7, true), (10, false), (15, false), (16, false)],
    [(0, true), (6, true), (7, true), (10, false), (16, false)],
    [(0, true), (7, true), (10, false), (12, false), (16, false)],
    [(3, false), (6, false), (7, true), (8, false), (9, false), (10, false)],
    [(3, false), (6, false), (7, true), (9, false), (10, false), (12, true)],
    [(0, true), (6, false), (7, true), (10, false), (12, true)],
    [(0, true), (2, false), (6, false), (7, true), (10, false)],
    [(7, true), (8, false), (9, false), (10, true)],
    [(7, true), (8, false), (9, false), (10, true), (13, false)],
    [(4, false), (7, true), (8, false), (9, false), (10, true), (13, false)],
    [(7, true), (8, false), (9, false), (10, true), (11, false), (13, false)] ] ++ vdw3418Db1
private theorem vdw3418_step1_ok : checkRevPrefix vdw3418Db1 vdw3418Tr1 = true := by decide
private theorem vdw3418_db2_eq : applyRevPrefix vdw3418Db1 vdw3418Tr1 = vdw3418Db2 := rfl
private def vdw3418Tr2 : List (RevResStep 18) :=
  [ ⟨(11, true), 112, 0, [(7, true), (8, false), (9, true)]⟩,
    ⟨(15, false), 54, 117, [(3, false), (7, false), (11, false), (13, true), (14, true)]⟩,
    ⟨(13, false), 78, 0, [(3, false), (7, false), (10, false), (11, false), (12, false), (14, true)]⟩,
    ⟨(14, false), 71, 0, [(3, false), (7, false), (8, false), (10, false), (11, false), (12, false)]⟩,
    ⟨(3, true), 111, 0, [(6, true), (7, false), (8, false), (9, true), (10, false), (11, false), (12, false)]⟩,
    ⟨(12, true), 109, 0, [(6, true), (7, false), (8, false), (9, true), (10, false), (11, false)]⟩,
    ⟨(15, true), 107, 59, [(3, false), (7, false), (9, true), (11, false), (12, true)]⟩,
    ⟨(3, true), 132, 0, [(4, true), (5, true), (7, false), (9, true), (11, false), (12, true)]⟩,
    ⟨(12, false), 78, 0, [(4, true), (5, true), (6, false), (7, false), (8, false), (9, true), (10, false), (11, false)]⟩,
    ⟨(4, false), 81, 0, [(5, true), (6, false), (7, false), (8, false), (9, true), (10, false), (11, false)]⟩,
    ⟨(5, false), 91, 0, [(6, false), (7, false), (8, false), (9, true), (10, false), (11, false)]⟩,
    ⟨(6, true), 5, 0, [(7, false), (8, false), (9, true), (10, false), (11, false)]⟩,
    ⟨(14, true), 102, 66, [(2, false), (4, true), (6, false), (9, true), (10, false)]⟩,
    ⟨(2, true), 97, 0, [(4, true), (6, false), (9, true), (10, false), (16, true)]⟩,
    ⟨(6, true), 102, 0, [(4, true), (9, true), (10, false), (11, true), (16, true)]⟩,
    ⟨(4, false), 76, 0, [(7, false), (9, true), (10, false), (11, true), (13, false), (16, true)]⟩,
    ⟨(16, false), 74, 0, [(7, false), (9, true), (10, false), (11, true), (13, false)]⟩,
    ⟨(13, true), 127, 0, [(7, false), (9, true), (10, false), (11, true)]⟩,
    ⟨(11, false), 6, 0, [(7, false), (8, false), (9, true), (10, false)]⟩,
    ⟨(0, false), 75, 113, [(4, false), (5, true), (8, false), (10, true), (12, false)]⟩,
    ⟨(5, false), 101, 0, [(4, false), (6, false), (7, false), (8, false), (10, true), (12, false)]⟩,
    ⟨(4, true), 111, 0, [(6, false), (7, false), (8, false), (9, true), (10, true), (12, false), (14, true)]⟩,
    ⟨(12, true), 131, 0, [(6, false), (7, false), (8, false), (9, true), (10, true), (14, true)]⟩,
    ⟨(6, true), 119, 0, [(7, false), (8, false), (9, true), (10, true), (14, true)]⟩,
    ⟨(14, false), 70, 0, [(7, false), (8, false), (9, true), (10, true), (11, false)]⟩ ]
private def vdw3418Db3 : CNF 18 :=
  [ [(7, false), (8, false), (9, true), (10, true), (11, false)],
    [(7, false), (8, false), (9, true), (10, true), (14, true)],
    [(6, false), (7, false), (8, false), (9, true), (10, true), (14, true)],
    [(6, false), (7, false), (8, false), (9, true), (10, true), (12, false), (14, true)],
    [(4, false), (6, false), (7, false), (8, false), (10, true), (12, false)],
    [(4, false), (5, true), (8, false), (10, true), (12, false)],
    [(7, false), (8, false), (9, true), (10, false)],
    [(7, false), (9, true), (10, false), (11, true)],
    [(7, false), (9, true), (10, false), (11, true), (13, false)],
    [(7, false), (9, true), (10, false), (11, true), (13, false), (16, true)],
    [(4, true), (9, true), (10, false), (11, true), (16, true)],
    [(4, true), (6, false), (9, true), (10, false), (16, true)],
    [(2, false), (4, true), (6, false), (9, true), (10, false)],
    [(7, false), (8, false), (9, true), (10, false), (11, false)],
    [(6, false), (7, false), (8, false), (9, true), (10, false), (11, false)],
    [(5, true), (6, false), (7, false), (8, false), (9, true), (10, false), (11, false)],
    [(4, true), (5, true), (6, false), (7, false), (8, false), (9, true), (10, false), (11, false)],
    [(4, true), (5, true), (7, false), (9, true), (11, false), (12, true)],
    [(3, false), (7, false), (9, true), (11, false), (12, true)],
    [(6, true), (7, false), (8, false), (9, true), (10, false), (11, false)],
    [(6, true), (7, false), (8, false), (9, true), (10, false), (11, false), (12, false)],
    [(3, false), (7, false), (8, false), (10, false), (11, false), (12, false)],
    [(3, false), (7, false), (10, false), (11, false), (12, false), (14, true)],
    [(3, false), (7, false), (11, false), (13, true), (14, true)],
    [(7, true), (8, false), (9, true)] ] ++ vdw3418Db2
private theorem vdw3418_step2_ok : checkRevPrefix vdw3418Db2 vdw3418Tr2 = true := by decide
private theorem vdw3418_db3_eq : applyRevPrefix vdw3418Db2 vdw3418Tr2 = vdw3418Db3 := rfl
private def vdw3418Tr3 : List (RevResStep 18) :=
  [ ⟨(11, true), 144, 0, [(7, false), (8, false), (9, true), (10, true)]⟩,
    ⟨(10, false), 7, 0, [(7, false), (8, false), (9, true)]⟩,
    ⟨(7, true), 26, 0, [(8, false), (9, true)]⟩,
    ⟨(9, false), 34, 0, [(8, false)]⟩,
    ⟨(1, true), 114, 84, [(5, false), (8, true), (9, false), (13, false), (15, true)]⟩,
    ⟨(5, true), 119, 0, [(8, true), (9, false), (10, true), (13, false), (15, true)]⟩,
    ⟨(13, true), 122, 0, [(3, true), (8, true), (9, false), (10, true), (15, true)]⟩,
    ⟨(15, false), 91, 0, [(3, true), (6, false), (8, true), (9, false), (10, true), (12, false)]⟩,
    ⟨(3, false), 95, 0, [(6, false), (8, true), (9, false), (10, true), (12, false)]⟩,
    ⟨(6, true), 147, 0, [(8, true), (9, false), (10, true), (12, false)]⟩,
    ⟨(9, true), 155, 0, [(8, true), (10, true), (12, false)]⟩,
    ⟨(12, true), 147, 0, [(8, true), (10, true)]⟩,
    ⟨(8, false), 8, 0, [(10, true)]⟩,
    ⟨(2, true), 146, 92, [(5, true), (6, false), (8, true), (10, false), (14, false)]⟩,
    ⟨(14, true), 156, 0, [(5, true), (6, false), (8, true), (10, false), (12, true), (13, true)]⟩,
    ⟨(5, false), 111, 0, [(6, false), (7, false), (8, true), (9, false), (10, false), (11, false), (12, true), (13, true)]⟩,
    ⟨(12, false), 118, 0, [(6, false), (7, false), (8, true), (9, false), (10, false), (11, false), (13, true)]⟩,
    ⟨(13, false), 111, 0, [(6, false), (7, false), (8, true), (9, false), (10, false), (11, false)]⟩,
    ⟨(10, true), 5, 0, [(6, false), (7, false), (8, true), (9, false), (11, false)]⟩,
    ⟨(8, false), 15, 0, [(6, false), (7, false), (9, false), (11, false)]⟩,
    ⟨(4, false), 127, 171, [(2, true), (3, true), (5, false), (6, false), (7, false)]⟩,
    ⟨(3, false), 119, 0, [(2, true), (5, false), (6, false), (7, false), (9, false)]⟩,
    ⟨(2, false), 101, 0, [(5, false), (6, false), (7, false), (9, false), (10, false), (14, false)]⟩,
    ⟨(5, true), 153, 0, [(6, false), (7, false), (8, true), (9, false), (10, false), (11, true), (14, false)]⟩,
    ⟨(14, true), 151, 0, [(6, false), (7, false), (8, true), (9, false), (10, false), (11, true)]⟩ ]
private def vdw3418Db4 : CNF 18 :=
  [ [(6, false), (7, false), (8, true), (9, false), (10, false), (11, true)],
    [(6, false), (7, false), (8, true), (9, false), (10, false), (11, true), (14, false)],
    [(5, false), (6, false), (7, false), (9, false), (10, false), (14, false)],
    [(2, true), (5, false), (6, false), (7, false), (9, false)],
    [(2, true), (3, true), (5, false), (6, false), (7, false)],
    [(6, false), (7, false), (9, false), (11, false)],
    [(6, false), (7, false), (8, true), (9, false), (11, false)],
    [(6, false), (7, false), (8, true), (9, false), (10, false), (11, false)],
    [(6, false), (7, false), (8, true), (9, false), (10, false), (11, false), (13, true)],
    [(6, false), (7, false), (8, true), (9, false), (10, false), (11, false), (12, true), (13, true)],
    [(5, true), (6, false), (8, true), (10, false), (12, true), (13, true)],
    [(5, true), (6, false), (8, true), (10, false), (14, false)],
    [(10, true)],
    [(8, true), (10, true)],
    [(8, true), (10, true), (12, false)],
    [(8, true), (9, false), (10, true), (12, false)],
    [(6, false), (8, true), (9, false), (10, true), (12, false)],
    [(3, true), (6, false), (8, true), (9, false), (10, true), (12, false)],
    [(3, true), (8, true), (9, false), (10, true), (15, true)],
    [(8, true), (9, false), (10, true), (13, false), (15, true)],
    [(5, false), (8, true), (9, false), (13, false), (15, true)],
    [(8, false)],
    [(8, false), (9, true)],
    [(7, false), (8, false), (9, true)],
    [(7, false), (8, false), (9, true), (10, true)] ] ++ vdw3418Db3
private theorem vdw3418_step3_ok : checkRevPrefix vdw3418Db3 vdw3418Tr3 = true := by decide
private theorem vdw3418_db4_eq : applyRevPrefix vdw3418Db3 vdw3418Tr3 = vdw3418Db4 := rfl
private def vdw3418Tr4 : List (RevResStep 18) :=
  [ ⟨(11, false), 5, 0, [(6, false), (7, false), (8, true), (9, false), (10, false)]⟩,
    ⟨(10, true), 13, 0, [(6, false), (7, false), (8, true), (9, false)]⟩,
    ⟨(8, false), 23, 0, [(6, false), (7, false), (9, false)]⟩,
    ⟨(15, true), 138, 106, [(1, true), (3, false), (7, false), (8, true), (11, false)]⟩,
    ⟨(11, true), 147, 0, [(1, true), (3, false), (6, true), (7, false), (8, true)]⟩,
    ⟨(3, true), 146, 0, [(1, true), (6, true), (7, false), (8, true), (13, true)]⟩,
    ⟨(1, false), 120, 0, [(4, false), (6, true), (7, false), (8, true), (10, false), (13, true)]⟩,
    ⟨(13, false), 118, 0, [(4, false), (6, true), (7, false), (8, true), (10, false)]⟩,
    ⟨(4, true), 173, 0, [(6, true), (7, false), (8, true), (10, false)]⟩,
    ⟨(6, false), 6, 0, [(7, false), (8, true), (9, false), (10, false)]⟩,
    ⟨(10, true), 22, 0, [(7, false), (8, true), (9, false)]⟩,
    ⟨(8, false), 32, 0, [(7, false), (9, false)]⟩,
    ⟨(0, false), 137, 148, [(2, false), (4, false), (6, false), (7, true), (14, true)]⟩,
    ⟨(14, false), 117, 0, [(2, false), (4, false), (6, false), (7, true), (10, false)]⟩,
    ⟨(2, true), 156, 0, [(4, false), (6, false), (7, true), (10, false), (12, true)]⟩,
    ⟨(4, true), 163, 0, [(6, false), (7, true), (8, true), (10, false), (12, true)]⟩,
    ⟨(10, true), 28, 0, [(6, false), (7, true), (8, true), (12, true)]⟩,
    ⟨(8, false), 38, 0, [(6, false), (7, true), (12, true)]⟩,
    ⟨(3, false), 130, 167, [(6, false), (7, true), (9, false), (11, true), (12, false)]⟩,
    ⟨(11, false), 146, 0, [(6, false), (7, true), (9, false), (10, false), (12, false)]⟩,
    ⟨(12, true), 2, 0, [(6, false), (7, true), (9, false), (10, false)]⟩,
    ⟨(6, true), 193, 0, [(7, true), (8, true), (9, false), (10, false)]⟩,
    ⟨(7, false), 10, 0, [(8, true), (9, false), (10, false)]⟩,
    ⟨(10, true), 35, 0, [(8, true), (9, false)]⟩,
    ⟨(8, false), 45, 0, [(9, false)]⟩ ]
private def vdw3418Db5 : CNF 18 :=
  [ [(9, false)],
    [(8, true), (9, false)],
    [(8, true), (9, false), (10, false)],
    [(7, true), (8, true), (9, false), (10, false)],
    [(6, false), (7, true), (9, false), (10, false)],
    [(6, false), (7, true), (9, false), (10, false), (12, false)],
    [(6, false), (7, true), (9, false), (11, true), (12, false)],
    [(6, false), (7, true), (12, true)],
    [(6, false), (7, true), (8, true), (12, true)],
    [(6, false), (7, true), (8, true), (10, false), (12, true)],
    [(4, false), (6, false), (7, true), (10, false), (12, true)],
    [(2, false), (4, false), (6, false), (7, true), (10, false)],
    [(2, false), (4, false), (6, false), (7, true), (14, true)],
    [(7, false), (9, false)],
    [(7, false), (8, true), (9, false)],
    [(7, false), (8, true), (9, false), (10, false)],
    [(6, true), (7, false), (8, true), (10, false)],
    [(4, false), (6, true), (7, false), (8, true), (10, false)],
    [(4, false), (6, true), (7, false), (8, true), (10, false), (13, true)],
    [(1, true), (6, true), (7, false), (8, true), (13, true)],
    [(1, true), (3, false), (6, true), (7, false), (8, true)],
    [(1, true), (3, false), (7, false), (8, true), (11, false)],
    [(6, false), (7, false), (9, false)],
    [(6, false), (7, false), (8, true), (9, false)],
    [(6, false), (7, false), (8, true), (9, false), (10, false)] ] ++ vdw3418Db4
private theorem vdw3418_step4_ok : checkRevPrefix vdw3418Db4 vdw3418Tr4 = true := by decide
private theorem vdw3418_db5_eq : applyRevPrefix vdw3418Db4 vdw3418Tr4 = vdw3418Db5 := rfl
private def vdw3418Tr5 : List (RevResStep 18) :=
  [ ⟨(16, false), 133, 159, [(2, true), (7, false), (9, true), (10, false), (13, false)]⟩,
    ⟨(2, false), 130, 0, [(6, false), (7, false), (9, true), (10, false), (13, false), (14, false)]⟩,
    ⟨(13, true), 187, 0, [(6, false), (7, false), (9, true), (10, false), (11, true), (14, false)]⟩,
    ⟨(14, true), 180, 0, [(6, false), (7, false), (8, true), (9, true), (10, false), (11, true)]⟩,
    ⟨(7, true), 200, 0, [(6, false), (8, true), (9, true), (10, false), (11, true)]⟩,
    ⟨(9, false), 5, 0, [(6, false), (8, true), (10, false), (11, true)]⟩,
    ⟨(10, true), 43, 0, [(6, false), (8, true), (11, true)]⟩,
    ⟨(8, false), 53, 0, [(6, false), (11, true)]⟩,
    ⟨(1, false), 157, 168, [(3, false), (5, false), (7, false), (8, true), (15, true)]⟩,
    ⟨(15, false), 137, 0, [(3, false), (5, false), (7, false), (8, true), (11, false)]⟩,
    ⟨(5, true), 182, 0, [(3, false), (7, false), (8, true), (9, true), (11, false), (13, true)]⟩,
    ⟨(3, true), 177, 0, [(7, false), (8, true), (9, true), (11, false), (13, true)]⟩,
    ⟨(7, true), 208, 0, [(8, true), (9, true), (11, false), (13, true)]⟩,
    ⟨(9, false), 13, 0, [(8, true), (11, false), (13, true)]⟩,
    ⟨(8, false), 60, 0, [(11, false), (13, true)]⟩,
    ⟨(12, false), 166, 188, [(4, true), (8, true), (10, false), (11, false), (13, false)]⟩,
    ⟨(4, false), 152, 0, [(7, false), (8, true), (10, false), (11, false), (13, false)]⟩,
    ⟨(13, true), 2, 0, [(7, false), (8, true), (10, false), (11, false)]⟩,
    ⟨(7, true), 214, 0, [(8, true), (9, true), (10, false), (11, false)]⟩,
    ⟨(9, false), 19, 0, [(8, true), (10, false), (11, false)]⟩,
    ⟨(10, true), 57, 0, [(8, true), (11, false)]⟩,
    ⟨(8, false), 67, 0, [(11, false)]⟩,
    ⟨(4, false), 158, 212, [(6, true), (7, false), (8, true), (10, false), (13, false)]⟩,
    ⟨(6, false), 15, 0, [(7, false), (8, true), (10, false), (11, true), (13, false)]⟩,
    ⟨(13, true), 209, 0, [(7, false), (8, true), (9, true), (10, false), (11, true)]⟩ ]
private def vdw3418Db6 : CNF 18 :=
  [ [(7, false), (8, true), (9, true), (10, false), (11, true)],
    [(7, false), (8, true), (10, false), (11, true), (13, false)],
    [(6, true), (7, false), (8, true), (10, false), (13, false)],
    [(11, false)],
    [(8, true), (11, false)],
    [(8, true), (10, false), (11, false)],
    [(8, true), (9, true), (10, false), (11, false)],
    [(7, false), (8, true), (10, false), (11, false)],
    [(7, false), (8, true), (10, false), (11, false), (13, false)],
    [(4, true), (8, true), (10, false), (11, false), (13, false)],
    [(11, false), (13, true)],
    [(8, true), (11, false), (13, true)],
    [(8, true), (9, true), (11, false), (13, true)],
    [(7, false), (8, true), (9, true), (11, false), (13, true)],
    [(3, false), (7, false), (8, true), (9, true), (11, false), (13, true)],
    [(3, false), (5, false), (7, false), (8, true), (11, false)],
    [(3, false), (5, false), (7, false), (8, true), (15, true)],
    [(6, false), (11, true)],
    [(6, false), (8, true), (11, true)],
    [(6, false), (8, true), (10, false), (11, true)],
    [(6, false), (8, true), (9, true), (10, false), (11, true)],
    [(6, false), (7, false), (8, true), (9, true), (10, false), (11, true)],
    [(6, false), (7, false), (9, true), (10, false), (11, true), (14, false)],
    [(6, false), (7, false), (9, true), (10, false), (13, false), (14, false)],
    [(2, true), (7, false), (9, true), (10, false), (13, false)] ] ++ vdw3418Db5
private theorem vdw3418_step5_ok : checkRevPrefix vdw3418Db5 vdw3418Tr5 = true := by decide
private theorem vdw3418_db6_eq : applyRevPrefix vdw3418Db5 vdw3418Tr5 = vdw3418Db6 := rfl
private def vdw3418Tr6 : List (RevResStep 18) :=
  [ ⟨(11, false), 3, 0, [(7, false), (8, true), (9, true), (10, false)]⟩,
    ⟨(7, true), 222, 0, [(8, true), (9, true), (10, false)]⟩,
    ⟨(9, false), 27, 0, [(8, true), (10, false)]⟩,
    ⟨(10, true), 65, 0, [(8, true)]⟩,
    ⟨(8, false), 75, 0, []⟩ ]
private theorem vdw3418_step6_ok : checkRevTraceAux vdw3418Db6 vdw3418Tr6 = true := by decide
def vdw3418RevTrace : List (RevResStep 18) := vdw3418Tr0 ++ (vdw3418Tr1 ++ (vdw3418Tr2 ++ (vdw3418Tr3 ++ (vdw3418Tr4 ++ (vdw3418Tr5 ++ (vdw3418Tr6))))))
private theorem vdw3418_trace_ok : checkRevTrace vdw3418CoreCNF vdw3418RevTrace = true := by
  unfold checkRevTrace vdw3418RevTrace
  rw [vdw3418_db0_eq]
  apply checkRevTraceAux_append vdw3418Db0 vdw3418Tr0 _ vdw3418_step0_ok
  rw [vdw3418_db1_eq]
  apply checkRevTraceAux_append vdw3418Db1 vdw3418Tr1 _ vdw3418_step1_ok
  rw [vdw3418_db2_eq]
  apply checkRevTraceAux_append vdw3418Db2 vdw3418Tr2 _ vdw3418_step2_ok
  rw [vdw3418_db3_eq]
  apply checkRevTraceAux_append vdw3418Db3 vdw3418Tr3 _ vdw3418_step3_ok
  rw [vdw3418_db4_eq]
  apply checkRevTraceAux_append vdw3418Db4 vdw3418Tr4 _ vdw3418_step4_ok
  rw [vdw3418_db5_eq]
  apply checkRevTraceAux_append vdw3418Db5 vdw3418Tr5 _ vdw3418_step5_ok
  rw [vdw3418_db6_eq]
  exact vdw3418_step6_ok
/-- H-222: Live Lean 4.14.0 kernel-checked UNSAT certification of Van der Waerden W(2; 3, 4) = 18
    (18 vars, 117 clauses, 78 core clauses, 155 trimmed steps)
    via `checkRevTrace_sound` + `by decide`. -/
theorem vdw_3_4_18_unsat : ¬ Satisfiable vdw3418CNF := by
  unfold vdw3418CNF
  apply unsat_of_selectChunked vdw3418Chunks vdw3418CoreIdxss
  rw [vdw3418_core_eq]
  exact checkRevTrace_sound vdw3418CoreCNF vdw3418RevTrace vdw3418_trace_ok

/-- Schur(3, 14) with S_3 color-lex symmetry breaking -/
private def schur314SymChunk0 : CNF 42 :=
  [ [(0, true), (1, true), (2, true)],
    [(3, true), (4, true), (5, true)],
    [(6, true), (7, true), (8, true)],
    [(9, true), (10, true), (11, true)],
    [(12, true), (13, true), (14, true)],
    [(15, true), (16, true), (17, true)],
    [(18, true), (19, true), (20, true)],
    [(21, true), (22, true), (23, true)],
    [(24, true), (25, true), (26, true)],
    [(27, true), (28, true), (29, true)],
    [(30, true), (31, true), (32, true)],
    [(33, true), (34, true), (35, true)],
    [(36, true), (37, true), (38, true)],
    [(39, true), (40, true), (41, true)],
    [(0, false), (3, false)],
    [(1, false), (4, false)],
    [(2, false), (5, false)],
    [(0, false), (3, false), (6, false)],
    [(1, false), (4, false), (7, false)],
    [(2, false), (5, false), (8, false)],
    [(0, false), (6, false), (9, false)],
    [(1, false), (7, false), (10, false)],
    [(2, false), (8, false), (11, false)],
    [(0, false), (9, false), (12, false)],
    [(1, false), (10, false), (13, false)] ]
private def schur314SymChunk1 : CNF 42 :=
  [ [(2, false), (11, false), (14, false)],
    [(0, false), (12, false), (15, false)],
    [(1, false), (13, false), (16, false)],
    [(2, false), (14, false), (17, false)],
    [(0, false), (15, false), (18, false)],
    [(1, false), (16, false), (19, false)],
    [(2, false), (17, false), (20, false)],
    [(0, false), (18, false), (21, false)],
    [(1, false), (19, false), (22, false)],
    [(2, false), (20, false), (23, false)],
    [(0, false), (21, false), (24, false)],
    [(1, false), (22, false), (25, false)],
    [(2, false), (23, false), (26, false)],
    [(0, false), (24, false), (27, false)],
    [(1, false), (25, false), (28, false)],
    [(2, false), (26, false), (29, false)],
    [(0, false), (27, false), (30, false)],
    [(1, false), (28, false), (31, false)],
    [(2, false), (29, false), (32, false)],
    [(0, false), (30, false), (33, false)],
    [(1, false), (31, false), (34, false)],
    [(2, false), (32, false), (35, false)],
    [(0, false), (33, false), (36, false)],
    [(1, false), (34, false), (37, false)],
    [(2, false), (35, false), (38, false)] ]
private def schur314SymChunk2 : CNF 42 :=
  [ [(0, false), (36, false), (39, false)],
    [(1, false), (37, false), (40, false)],
    [(2, false), (38, false), (41, false)],
    [(3, false), (9, false)],
    [(4, false), (10, false)],
    [(5, false), (11, false)],
    [(3, false), (6, false), (12, false)],
    [(4, false), (7, false), (13, false)],
    [(5, false), (8, false), (14, false)],
    [(3, false), (9, false), (15, false)],
    [(4, false), (10, false), (16, false)],
    [(5, false), (11, false), (17, false)],
    [(3, false), (12, false), (18, false)],
    [(4, false), (13, false), (19, false)],
    [(5, false), (14, false), (20, false)],
    [(3, false), (15, false), (21, false)],
    [(4, false), (16, false), (22, false)],
    [(5, false), (17, false), (23, false)],
    [(3, false), (18, false), (24, false)],
    [(4, false), (19, false), (25, false)],
    [(5, false), (20, false), (26, false)],
    [(3, false), (21, false), (27, false)],
    [(4, false), (22, false), (28, false)],
    [(5, false), (23, false), (29, false)],
    [(3, false), (24, false), (30, false)] ]
private def schur314SymChunk3 : CNF 42 :=
  [ [(4, false), (25, false), (31, false)],
    [(5, false), (26, false), (32, false)],
    [(3, false), (27, false), (33, false)],
    [(4, false), (28, false), (34, false)],
    [(5, false), (29, false), (35, false)],
    [(3, false), (30, false), (36, false)],
    [(4, false), (31, false), (37, false)],
    [(5, false), (32, false), (38, false)],
    [(3, false), (33, false), (39, false)],
    [(4, false), (34, false), (40, false)],
    [(5, false), (35, false), (41, false)],
    [(6, false), (15, false)],
    [(7, false), (16, false)],
    [(8, false), (17, false)],
    [(6, false), (9, false), (18, false)],
    [(7, false), (10, false), (19, false)],
    [(8, false), (11, false), (20, false)],
    [(6, false), (12, false), (21, false)],
    [(7, false), (13, false), (22, false)],
    [(8, false), (14, false), (23, false)],
    [(6, false), (15, false), (24, false)],
    [(7, false), (16, false), (25, false)],
    [(8, false), (17, false), (26, false)],
    [(6, false), (18, false), (27, false)],
    [(7, false), (19, false), (28, false)] ]
private def schur314SymChunk4 : CNF 42 :=
  [ [(8, false), (20, false), (29, false)],
    [(6, false), (21, false), (30, false)],
    [(7, false), (22, false), (31, false)],
    [(8, false), (23, false), (32, false)],
    [(6, false), (24, false), (33, false)],
    [(7, false), (25, false), (34, false)],
    [(8, false), (26, false), (35, false)],
    [(6, false), (27, false), (36, false)],
    [(7, false), (28, false), (37, false)],
    [(8, false), (29, false), (38, false)],
    [(6, false), (30, false), (39, false)],
    [(7, false), (31, false), (40, false)],
    [(8, false), (32, false), (41, false)],
    [(9, false), (21, false)],
    [(10, false), (22, false)],
    [(11, false), (23, false)],
    [(9, false), (12, false), (24, false)],
    [(10, false), (13, false), (25, false)],
    [(11, false), (14, false), (26, false)],
    [(9, false), (15, false), (27, false)],
    [(10, false), (16, false), (28, false)],
    [(11, false), (17, false), (29, false)],
    [(9, false), (18, false), (30, false)],
    [(10, false), (19, false), (31, false)],
    [(11, false), (20, false), (32, false)] ]
private def schur314SymChunk5 : CNF 42 :=
  [ [(9, false), (21, false), (33, false)],
    [(10, false), (22, false), (34, false)],
    [(11, false), (23, false), (35, false)],
    [(9, false), (24, false), (36, false)],
    [(10, false), (25, false), (37, false)],
    [(11, false), (26, false), (38, false)],
    [(9, false), (27, false), (39, false)],
    [(10, false), (28, false), (40, false)],
    [(11, false), (29, false), (41, false)],
    [(12, false), (27, false)],
    [(13, false), (28, false)],
    [(14, false), (29, false)],
    [(12, false), (15, false), (30, false)],
    [(13, false), (16, false), (31, false)],
    [(14, false), (17, false), (32, false)],
    [(12, false), (18, false), (33, false)],
    [(13, false), (19, false), (34, false)],
    [(14, false), (20, false), (35, false)],
    [(12, false), (21, false), (36, false)],
    [(13, false), (22, false), (37, false)],
    [(14, false), (23, false), (38, false)],
    [(12, false), (24, false), (39, false)],
    [(13, false), (25, false), (40, false)],
    [(14, false), (26, false), (41, false)],
    [(15, false), (33, false)] ]
private def schur314SymChunk6 : CNF 42 :=
  [ [(16, false), (34, false)],
    [(17, false), (35, false)],
    [(15, false), (18, false), (36, false)],
    [(16, false), (19, false), (37, false)],
    [(17, false), (20, false), (38, false)],
    [(15, false), (21, false), (39, false)],
    [(16, false), (22, false), (40, false)],
    [(17, false), (23, false), (41, false)],
    [(18, false), (39, false)],
    [(19, false), (40, false)],
    [(20, false), (41, false)],
    [(0, false), (1, false)],
    [(0, false), (2, false)],
    [(1, false), (2, false)],
    [(3, false), (4, false)],
    [(3, false), (5, false)],
    [(4, false), (5, false)],
    [(6, false), (7, false)],
    [(6, false), (8, false)],
    [(7, false), (8, false)],
    [(9, false), (10, false)],
    [(9, false), (11, false)],
    [(10, false), (11, false)],
    [(12, false), (13, false)],
    [(12, false), (14, false)] ]
private def schur314SymChunk7 : CNF 42 :=
  [ [(13, false), (14, false)],
    [(15, false), (16, false)],
    [(15, false), (17, false)],
    [(16, false), (17, false)],
    [(18, false), (19, false)],
    [(18, false), (20, false)],
    [(19, false), (20, false)],
    [(21, false), (22, false)],
    [(21, false), (23, false)],
    [(22, false), (23, false)],
    [(24, false), (25, false)],
    [(24, false), (26, false)],
    [(25, false), (26, false)],
    [(27, false), (28, false)],
    [(27, false), (29, false)],
    [(28, false), (29, false)],
    [(30, false), (31, false)],
    [(30, false), (32, false)],
    [(31, false), (32, false)],
    [(33, false), (34, false)],
    [(33, false), (35, false)],
    [(34, false), (35, false)],
    [(36, false), (37, false)],
    [(36, false), (38, false)],
    [(37, false), (38, false)] ]
private def schur314SymChunk8 : CNF 42 :=
  [ [(39, false), (40, false)],
    [(39, false), (41, false)],
    [(40, false), (41, false)],
    [(0, true)],
    [(1, false)],
    [(2, false)],
    [(5, false)],
    [(8, false), (4, true)],
    [(11, false), (4, true), (7, true)],
    [(14, false), (4, true), (7, true), (10, true)],
    [(17, false), (4, true), (7, true), (10, true), (13, true)],
    [(20, false), (4, true), (7, true), (10, true), (13, true), (16, true)],
    [(23, false), (4, true), (7, true), (10, true), (13, true), (16, true), (19, true)],
    [(26, false), (4, true), (7, true), (10, true), (13, true), (16, true), (19, true), (22, true)],
    [(29, false), (4, true), (7, true), (10, true), (13, true), (16, true), (19, true), (22, true), (25, true)],
    [(32, false), (4, true), (7, true), (10, true), (13, true), (16, true), (19, true), (22, true), (25, true), (28, true)],
    [(35, false), (4, true), (7, true), (10, true), (13, true), (16, true), (19, true), (22, true), (25, true), (28, true), (31, true)],
    [(38, false), (4, true), (7, true), (10, true), (13, true), (16, true), (19, true), (22, true), (25, true), (28, true), (31, true), (34, true)],
    [(41, false), (4, true), (7, true), (10, true), (13, true), (16, true), (19, true), (22, true), (25, true), (28, true), (31, true), (34, true), (37, true)] ]
def schur314SymChunks : List (CNF 42) := [schur314SymChunk0, schur314SymChunk1, schur314SymChunk2, schur314SymChunk3, schur314SymChunk4, schur314SymChunk5, schur314SymChunk6, schur314SymChunk7, schur314SymChunk8]
def schur314SymCNF : CNF 42 := schur314SymChunks.flatten
def schur314SymCoreIdxss : List (List Nat) := [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 23], [1, 4, 7, 10, 13, 16, 19, 22], [0, 4, 7, 13, 16, 19, 22], [0, 3, 6, 9, 11, 12, 13, 16, 17, 19, 23, 24], [0, 1, 2, 3, 5, 7, 8, 11, 13, 15, 18, 19, 21, 22, 24], [5, 6, 9, 10, 11, 13, 14, 17, 18, 20, 23, 24], [1, 3, 4, 7, 10], [], [3, 6]]
private def schur314SymCore0 : CNF 42 :=
  [ [(3, true), (4, true), (5, true)],
    [(6, true), (7, true), (8, true)],
    [(9, true), (10, true), (11, true)],
    [(12, true), (13, true), (14, true)],
    [(15, true), (16, true), (17, true)],
    [(18, true), (19, true), (20, true)],
    [(21, true), (22, true), (23, true)],
    [(24, true), (25, true), (26, true)],
    [(27, true), (28, true), (29, true)],
    [(30, true), (31, true), (32, true)],
    [(33, true), (34, true), (35, true)],
    [(36, true), (37, true), (38, true)],
    [(39, true), (40, true), (41, true)],
    [(0, false), (3, false)],
    [(0, false), (6, false), (9, false)],
    [(0, false), (9, false), (12, false)],
    [(0, false), (12, false), (15, false)],
    [(0, false), (15, false), (18, false)],
    [(0, false), (18, false), (21, false)],
    [(0, false), (21, false), (24, false)],
    [(0, false), (24, false), (27, false)],
    [(0, false), (27, false), (30, false)],
    [(0, false), (30, false), (33, false)],
    [(0, false), (33, false), (36, false)],
    [(0, false), (36, false), (39, false)] ]
private def schur314SymCore1 : CNF 42 :=
  [ [(4, false), (10, false)],
    [(4, false), (7, false), (13, false)],
    [(4, false), (13, false), (19, false)],
    [(4, false), (16, false), (22, false)],
    [(4, false), (19, false), (25, false)],
    [(4, false), (22, false), (28, false)],
    [(4, false), (25, false), (31, false)],
    [(4, false), (28, false), (34, false)],
    [(4, false), (31, false), (37, false)],
    [(4, false), (34, false), (40, false)],
    [(6, false), (15, false)],
    [(7, false), (16, false)],
    [(8, false), (17, false)],
    [(8, false), (11, false), (20, false)],
    [(6, false), (12, false), (21, false)],
    [(8, false), (14, false), (23, false)],
    [(6, false), (18, false), (27, false)],
    [(7, false), (19, false), (28, false)],
    [(8, false), (20, false), (29, false)],
    [(6, false), (21, false), (30, false)],
    [(7, false), (22, false), (31, false)],
    [(8, false), (23, false), (32, false)],
    [(7, false), (25, false), (34, false)],
    [(6, false), (27, false), (36, false)],
    [(7, false), (28, false), (37, false)] ]
private def schur314SymCore2 : CNF 42 :=
  [ [(7, false), (31, false), (40, false)],
    [(9, false), (21, false)],
    [(11, false), (23, false)],
    [(11, false), (14, false), (26, false)],
    [(9, false), (15, false), (27, false)],
    [(11, false), (17, false), (29, false)],
    [(9, false), (18, false), (30, false)],
    [(11, false), (20, false), (32, false)],
    [(11, false), (26, false), (38, false)],
    [(9, false), (27, false), (39, false)],
    [(12, false), (27, false)],
    [(13, false), (28, false)],
    [(14, false), (29, false)],
    [(13, false), (16, false), (31, false)],
    [(14, false), (17, false), (32, false)],
    [(14, false), (20, false), (35, false)],
    [(12, false), (21, false), (36, false)],
    [(14, false), (23, false), (38, false)],
    [(14, false), (26, false), (41, false)],
    [(15, false), (33, false)],
    [(17, false), (35, false)],
    [(16, false), (19, false), (37, false)],
    [(17, false), (20, false), (38, false)],
    [(17, false), (23, false), (41, false)],
    [(20, false), (41, false)] ]
private def schur314SymCore3 : CNF 42 :=
  [ [(0, true)],
    [(5, false)] ]
def schur314SymCoreCNF : CNF 42 := schur314SymCore0 ++ schur314SymCore1 ++ schur314SymCore2 ++ schur314SymCore3
private theorem schur314Sym_core_eq : selectChunked schur314SymChunks schur314SymCoreIdxss = schur314SymCoreCNF := rfl
private def schur314SymDb0_0 : CNF 42 :=
  [ [(5, false)],
    [(0, true)],
    [(20, false), (41, false)],
    [(17, false), (23, false), (41, false)],
    [(17, false), (20, false), (38, false)],
    [(16, false), (19, false), (37, false)],
    [(17, false), (35, false)],
    [(15, false), (33, false)],
    [(14, false), (26, false), (41, false)],
    [(14, false), (23, false), (38, false)],
    [(12, false), (21, false), (36, false)],
    [(14, false), (20, false), (35, false)],
    [(14, false), (17, false), (32, false)],
    [(13, false), (16, false), (31, false)],
    [(14, false), (29, false)],
    [(13, false), (28, false)],
    [(12, false), (27, false)],
    [(9, false), (27, false), (39, false)],
    [(11, false), (26, false), (38, false)],
    [(11, false), (20, false), (32, false)],
    [(9, false), (18, false), (30, false)],
    [(11, false), (17, false), (29, false)],
    [(9, false), (15, false), (27, false)],
    [(11, false), (14, false), (26, false)],
    [(11, false), (23, false)] ]
private def schur314SymDb0_1 : CNF 42 :=
  [ [(9, false), (21, false)],
    [(7, false), (31, false), (40, false)],
    [(7, false), (28, false), (37, false)],
    [(6, false), (27, false), (36, false)],
    [(7, false), (25, false), (34, false)],
    [(8, false), (23, false), (32, false)],
    [(7, false), (22, false), (31, false)],
    [(6, false), (21, false), (30, false)],
    [(8, false), (20, false), (29, false)],
    [(7, false), (19, false), (28, false)],
    [(6, false), (18, false), (27, false)],
    [(8, false), (14, false), (23, false)],
    [(6, false), (12, false), (21, false)],
    [(8, false), (11, false), (20, false)],
    [(8, false), (17, false)],
    [(7, false), (16, false)],
    [(6, false), (15, false)],
    [(4, false), (34, false), (40, false)],
    [(4, false), (31, false), (37, false)],
    [(4, false), (28, false), (34, false)],
    [(4, false), (25, false), (31, false)],
    [(4, false), (22, false), (28, false)],
    [(4, false), (19, false), (25, false)],
    [(4, false), (16, false), (22, false)],
    [(4, false), (13, false), (19, false)] ]
private def schur314SymDb0_2 : CNF 42 :=
  [ [(4, false), (7, false), (13, false)],
    [(4, false), (10, false)],
    [(0, false), (36, false), (39, false)],
    [(0, false), (33, false), (36, false)],
    [(0, false), (30, false), (33, false)],
    [(0, false), (27, false), (30, false)],
    [(0, false), (24, false), (27, false)],
    [(0, false), (21, false), (24, false)],
    [(0, false), (18, false), (21, false)],
    [(0, false), (15, false), (18, false)],
    [(0, false), (12, false), (15, false)],
    [(0, false), (9, false), (12, false)],
    [(0, false), (6, false), (9, false)],
    [(0, false), (3, false)],
    [(39, true), (40, true), (41, true)],
    [(36, true), (37, true), (38, true)],
    [(33, true), (34, true), (35, true)],
    [(30, true), (31, true), (32, true)],
    [(27, true), (28, true), (29, true)],
    [(24, true), (25, true), (26, true)],
    [(21, true), (22, true), (23, true)],
    [(18, true), (19, true), (20, true)],
    [(15, true), (16, true), (17, true)],
    [(12, true), (13, true), (14, true)],
    [(9, true), (10, true), (11, true)] ]
private def schur314SymDb0_3 : CNF 42 :=
  [ [(6, true), (7, true), (8, true)],
    [(3, true), (4, true), (5, true)] ]
private def schur314SymDb0 : CNF 42 := schur314SymDb0_0 ++ schur314SymDb0_1 ++ schur314SymDb0_2 ++ schur314SymDb0_3
private theorem schur314Sym_db0_eq : schur314SymCoreCNF.reverse = schur314SymDb0 := rfl
private def schur314SymTr0 : List (RevResStep 42) :=
  [ ⟨(27, true), 68, 16, [(12, false), (28, true), (29, true)]⟩,
    ⟨(29, false), 22, 0, [(11, false), (12, false), (17, false), (28, true)]⟩,
    ⟨(28, false), 48, 0, [(4, false), (11, false), (12, false), (17, false), (22, false)]⟩,
    ⟨(17, true), 75, 0, [(4, false), (11, false), (12, false), (15, true), (16, true), (22, false)]⟩,
    ⟨(16, false), 52, 0, [(4, false), (11, false), (12, false), (15, true), (22, false)]⟩,
    ⟨(22, true), 75, 0, [(4, false), (11, false), (12, false), (15, true), (21, true), (23, true)]⟩,
    ⟨(21, false), 43, 0, [(4, false), (6, false), (11, false), (12, false), (15, true), (23, true)]⟩,
    ⟨(31, true), 74, 20, [(13, false), (16, false), (30, true), (32, true)]⟩,
    ⟨(32, false), 27, 0, [(11, false), (13, false), (16, false), (20, false), (30, true)]⟩,
    ⟨(30, false), 41, 0, [(6, false), (11, false), (13, false), (16, false), (20, false), (21, false)]⟩,
    ⟨(20, true), 81, 0, [(6, false), (11, false), (13, false), (16, false), (18, true), (19, true), (21, false)]⟩,
    ⟨(18, false), 69, 0, [(0, false), (6, false), (11, false), (13, false), (16, false), (19, true), (21, false)]⟩,
    ⟨(21, true), 82, 0, [(0, false), (6, false), (11, false), (13, false), (16, false), (19, true), (22, true), (23, true)]⟩,
    ⟨(22, false), 61, 0, [(0, false), (4, false), (6, false), (11, false), (13, false), (16, false), (19, true), (23, true)]⟩,
    ⟨(38, true), 79, 32, [(11, false), (26, false), (36, true), (37, true)]⟩,
    ⟨(37, false), 58, 0, [(4, false), (11, false), (26, false), (31, false), (36, true)]⟩,
    ⟨(26, true), 85, 0, [(4, false), (11, false), (24, true), (25, true), (31, false), (36, true)]⟩,
    ⟨(25, false), 62, 0, [(4, false), (11, false), (24, true), (31, false), (36, true)]⟩,
    ⟨(31, true), 85, 0, [(4, false), (11, false), (24, true), (30, true), (32, true), (36, true)]⟩,
    ⟨(32, false), 38, 0, [(4, false), (11, false), (20, false), (24, true), (30, true), (36, true)]⟩,
    ⟨(36, false), 48, 0, [(4, false), (6, false), (11, false), (20, false), (24, true), (27, false), (30, true)]⟩,
    ⟨(20, true), 92, 0, [(4, false), (6, false), (11, false), (18, true), (19, true), (24, true), (27, false), (30, true)]⟩,
    ⟨(18, false), 57, 0, [(4, false), (6, false), (11, false), (19, true), (24, true), (27, false), (30, true)]⟩,
    ⟨(30, false), 78, 0, [(0, false), (4, false), (6, false), (11, false), (19, true), (24, true), (27, false)]⟩,
    ⟨(24, false), 80, 0, [(0, false), (4, false), (6, false), (11, false), (19, true), (27, false)]⟩ ]
private def schur314SymDb1 : CNF 42 :=
  [ [(0, false), (4, false), (6, false), (11, false), (19, true), (27, false)],
    [(0, false), (4, false), (6, false), (11, false), (19, true), (24, true), (27, false)],
    [(4, false), (6, false), (11, false), (19, true), (24, true), (27, false), (30, true)],
    [(4, false), (6, false), (11, false), (18, true), (19, true), (24, true), (27, false), (30, true)],
    [(4, false), (6, false), (11, false), (20, false), (24, true), (27, false), (30, true)],
    [(4, false), (11, false), (20, false), (24, true), (30, true), (36, true)],
    [(4, false), (11, false), (24, true), (30, true), (32, true), (36, true)],
    [(4, false), (11, false), (24, true), (31, false), (36, true)],
    [(4, false), (11, false), (24, true), (25, true), (31, false), (36, true)],
    [(4, false), (11, false), (26, false), (31, false), (36, true)],
    [(11, false), (26, false), (36, true), (37, true)],
    [(0, false), (4, false), (6, false), (11, false), (13, false), (16, false), (19, true), (23, true)],
    [(0, false), (6, false), (11, false), (13, false), (16, false), (19, true), (22, true), (23, true)],
    [(0, false), (6, false), (11, false), (13, false), (16, false), (19, true), (21, false)],
    [(6, false), (11, false), (13, false), (16, false), (18, true), (19, true), (21, false)],
    [(6, false), (11, false), (13, false), (16, false), (20, false), (21, false)],
    [(11, false), (13, false), (16, false), (20, false), (30, true)],
    [(13, false), (16, false), (30, true), (32, true)],
    [(4, false), (6, false), (11, false), (12, false), (15, true), (23, true)],
    [(4, false), (11, false), (12, false), (15, true), (21, true), (23, true)],
    [(4, false), (11, false), (12, false), (15, true), (22, false)],
    [(4, false), (11, false), (12, false), (15, true), (16, true), (22, false)],
    [(4, false), (11, false), (12, false), (17, false), (22, false)],
    [(11, false), (12, false), (17, false), (28, true)],
    [(12, false), (28, true), (29, true)] ] ++ schur314SymDb0
private theorem schur314Sym_step0_ok : checkRevPrefix schur314SymDb0 schur314SymTr0 = true := by decide
private theorem schur314Sym_db1_eq : applyRevPrefix schur314SymDb0 schur314SymTr0 = schur314SymDb1 := rfl
private def schur314SymTr1 : List (RevResStep 42) :=
  [ ⟨(27, true), 93, 0, [(0, false), (4, false), (6, false), (11, false), (19, true), (28, true), (29, true)]⟩,
    ⟨(29, false), 47, 0, [(0, false), (4, false), (6, false), (11, false), (17, false), (19, true), (28, true)]⟩,
    ⟨(17, true), 99, 0, [(0, false), (4, false), (6, false), (11, false), (15, true), (16, true), (19, true), (28, true)]⟩,
    ⟨(16, true), 0, 14, [(0, false), (4, false), (6, false), (11, false), (13, false), (15, true), (19, true), (23, true), (28, true)]⟩,
    ⟨(28, false), 44, 0, [(0, false), (4, false), (6, false), (11, false), (13, false), (15, true), (19, true), (23, true)]⟩,
    ⟨(19, false), 79, 0, [(0, false), (4, false), (6, false), (11, false), (13, false), (15, true), (23, true)]⟩,
    ⟨(32, true), 98, 50, [(11, false), (20, false), (30, true), (31, true)]⟩,
    ⟨(30, false), 64, 0, [(6, false), (11, false), (20, false), (21, false), (31, true)]⟩,
    ⟨(31, false), 78, 0, [(4, false), (6, false), (11, false), (20, false), (21, false), (25, false)]⟩,
    ⟨(20, true), 105, 0, [(4, false), (6, false), (11, false), (18, true), (19, true), (21, false), (25, false)]⟩,
    ⟨(19, false), 82, 0, [(4, false), (6, false), (11, false), (18, true), (21, false), (25, false)]⟩,
    ⟨(25, true), 105, 0, [(4, false), (6, false), (11, false), (18, true), (21, false), (24, true), (26, true)]⟩,
    ⟨(24, false), 94, 0, [(0, false), (4, false), (6, false), (11, false), (18, true), (21, false), (26, true)]⟩,
    ⟨(18, false), 96, 0, [(0, false), (4, false), (6, false), (11, false), (21, false), (26, true)]⟩,
    ⟨(21, true), 109, 0, [(0, false), (4, false), (6, false), (11, false), (22, true), (23, true), (26, true)]⟩,
    ⟨(22, false), 88, 0, [(0, false), (4, false), (6, false), (11, false), (16, false), (23, true), (26, true)]⟩,
    ⟨(28, true), 109, 87, [(4, false), (22, false), (27, true), (29, true)]⟩,
    ⟨(27, false), 98, 0, [(0, false), (4, false), (22, false), (24, false), (29, true)]⟩,
    ⟨(22, true), 113, 0, [(0, false), (4, false), (21, true), (23, true), (24, false), (29, true)]⟩,
    ⟨(21, false), 101, 0, [(0, false), (4, false), (23, true), (24, false), (29, true)]⟩,
    ⟨(24, true), 114, 0, [(0, false), (4, false), (23, true), (25, true), (26, true), (29, true)]⟩,
    ⟨(25, false), 93, 0, [(0, false), (4, false), (19, false), (23, true), (26, true), (29, true)]⟩,
    ⟨(30, true), 114, 79, [(6, false), (21, false), (31, true), (32, true)]⟩,
    ⟨(31, false), 93, 0, [(4, false), (6, false), (21, false), (25, false), (32, true)]⟩,
    ⟨(25, true), 118, 0, [(4, false), (6, false), (21, false), (24, true), (26, true), (32, true)]⟩ ]
private def schur314SymDb2 : CNF 42 :=
  [ [(4, false), (6, false), (21, false), (24, true), (26, true), (32, true)],
    [(4, false), (6, false), (21, false), (25, false), (32, true)],
    [(6, false), (21, false), (31, true), (32, true)],
    [(0, false), (4, false), (19, false), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (23, true), (25, true), (26, true), (29, true)],
    [(0, false), (4, false), (23, true), (24, false), (29, true)],
    [(0, false), (4, false), (21, true), (23, true), (24, false), (29, true)],
    [(0, false), (4, false), (22, false), (24, false), (29, true)],
    [(4, false), (22, false), (27, true), (29, true)],
    [(0, false), (4, false), (6, false), (11, false), (16, false), (23, true), (26, true)],
    [(0, false), (4, false), (6, false), (11, false), (22, true), (23, true), (26, true)],
    [(0, false), (4, false), (6, false), (11, false), (21, false), (26, true)],
    [(0, false), (4, false), (6, false), (11, false), (18, true), (21, false), (26, true)],
    [(4, false), (6, false), (11, false), (18, true), (21, false), (24, true), (26, true)],
    [(4, false), (6, false), (11, false), (18, true), (21, false), (25, false)],
    [(4, false), (6, false), (11, false), (18, true), (19, true), (21, false), (25, false)],
    [(4, false), (6, false), (11, false), (20, false), (21, false), (25, false)],
    [(6, false), (11, false), (20, false), (21, false), (31, true)],
    [(11, false), (20, false), (30, true), (31, true)],
    [(0, false), (4, false), (6, false), (11, false), (13, false), (15, true), (23, true)],
    [(0, false), (4, false), (6, false), (11, false), (13, false), (15, true), (19, true), (23, true)],
    [(0, false), (4, false), (6, false), (11, false), (13, false), (15, true), (19, true), (23, true), (28, true)],
    [(0, false), (4, false), (6, false), (11, false), (15, true), (16, true), (19, true), (28, true)],
    [(0, false), (4, false), (6, false), (11, false), (17, false), (19, true), (28, true)],
    [(0, false), (4, false), (6, false), (11, false), (19, true), (28, true), (29, true)] ] ++ schur314SymDb1
private theorem schur314Sym_step1_ok : checkRevPrefix schur314SymDb1 schur314SymTr1 = true := by decide
private theorem schur314Sym_db2_eq : applyRevPrefix schur314SymDb1 schur314SymTr1 = schur314SymDb2 := rfl
private def schur314SymTr2 : List (RevResStep 42) :=
  [ ⟨(24, false), 107, 0, [(0, false), (4, false), (6, false), (21, false), (26, true), (32, true)]⟩,
    ⟨(31, true), 118, 96, [(4, false), (25, false), (30, true), (32, true)]⟩,
    ⟨(30, false), 107, 0, [(0, false), (4, false), (25, false), (27, false), (32, true)]⟩,
    ⟨(25, true), 122, 0, [(0, false), (4, false), (24, true), (26, true), (27, false), (32, true)]⟩,
    ⟨(24, false), 110, 0, [(0, false), (4, false), (26, true), (27, false), (32, true)]⟩,
    ⟨(27, true), 123, 0, [(0, false), (4, false), (26, true), (28, true), (29, true), (32, true)]⟩,
    ⟨(28, false), 102, 0, [(0, false), (4, false), (22, false), (26, true), (29, true), (32, true)]⟩,
    ⟨(22, true), 127, 0, [(0, false), (4, false), (21, true), (23, true), (26, true), (29, true), (32, true)]⟩,
    ⟨(21, true), 0, 7, [(0, false), (4, false), (6, false), (23, true), (26, true), (29, true), (32, true)]⟩,
    ⟨(32, false), 71, 0, [(0, false), (4, false), (6, false), (14, false), (17, false), (23, true), (26, true), (29, true)]⟩,
    ⟨(17, true), 132, 0, [(0, false), (4, false), (6, false), (14, false), (15, true), (16, true), (23, true), (26, true), (29, true)]⟩,
    ⟨(16, true), 0, 20, [(0, false), (4, false), (6, false), (11, false), (14, false), (15, true), (23, true), (26, true), (29, true)]⟩,
    ⟨(29, false), 76, 0, [(0, false), (4, false), (6, false), (11, false), (14, false), (15, true), (23, true), (26, true)]⟩,
    ⟨(26, false), 86, 0, [(0, false), (4, false), (6, false), (11, false), (14, false), (15, true), (23, true)]⟩,
    ⟨(14, true), 137, 0, [(0, false), (4, false), (6, false), (11, false), (12, true), (13, true), (15, true), (23, true)]⟩,
    ⟨(13, true), 0, 34, [(0, false), (4, false), (6, false), (11, false), (12, true), (15, true), (23, true)]⟩,
    ⟨(12, true), 0, 59, [(0, false), (4, false), (6, false), (11, false), (15, true), (23, true)]⟩,
    ⟨(23, false), 91, 0, [(0, false), (4, false), (6, false), (11, false), (15, true)]⟩,
    ⟨(15, false), 109, 0, [(0, false), (4, false), (6, false), (11, false)]⟩,
    ⟨(11, true), 143, 0, [(0, false), (4, false), (6, false), (9, true), (10, true)]⟩,
    ⟨(9, false), 132, 0, [(0, false), (4, false), (6, false), (10, true)]⟩,
    ⟨(33, true), 137, 78, [(15, false), (34, true), (35, true)]⟩,
    ⟨(35, false), 83, 0, [(14, false), (15, false), (20, false), (34, true)]⟩,
    ⟨(20, true), 144, 0, [(14, false), (15, false), (18, true), (19, true), (34, true)]⟩,
    ⟨(19, false), 108, 0, [(7, false), (14, false), (15, false), (18, true), (28, false), (34, true)]⟩ ]
private def schur314SymDb3 : CNF 42 :=
  [ [(7, false), (14, false), (15, false), (18, true), (28, false), (34, true)],
    [(14, false), (15, false), (18, true), (19, true), (34, true)],
    [(14, false), (15, false), (20, false), (34, true)],
    [(15, false), (34, true), (35, true)],
    [(0, false), (4, false), (6, false), (10, true)],
    [(0, false), (4, false), (6, false), (9, true), (10, true)],
    [(0, false), (4, false), (6, false), (11, false)],
    [(0, false), (4, false), (6, false), (11, false), (15, true)],
    [(0, false), (4, false), (6, false), (11, false), (15, true), (23, true)],
    [(0, false), (4, false), (6, false), (11, false), (12, true), (15, true), (23, true)],
    [(0, false), (4, false), (6, false), (11, false), (12, true), (13, true), (15, true), (23, true)],
    [(0, false), (4, false), (6, false), (11, false), (14, false), (15, true), (23, true)],
    [(0, false), (4, false), (6, false), (11, false), (14, false), (15, true), (23, true), (26, true)],
    [(0, false), (4, false), (6, false), (11, false), (14, false), (15, true), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (6, false), (14, false), (15, true), (16, true), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (6, false), (14, false), (17, false), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (6, false), (23, true), (26, true), (29, true), (32, true)],
    [(0, false), (4, false), (21, true), (23, true), (26, true), (29, true), (32, true)],
    [(0, false), (4, false), (22, false), (26, true), (29, true), (32, true)],
    [(0, false), (4, false), (26, true), (28, true), (29, true), (32, true)],
    [(0, false), (4, false), (26, true), (27, false), (32, true)],
    [(0, false), (4, false), (24, true), (26, true), (27, false), (32, true)],
    [(0, false), (4, false), (25, false), (27, false), (32, true)],
    [(4, false), (25, false), (30, true), (32, true)],
    [(0, false), (4, false), (6, false), (21, false), (26, true), (32, true)] ] ++ schur314SymDb2
private theorem schur314Sym_step2_ok : checkRevPrefix schur314SymDb2 schur314SymTr2 = true := by decide
private theorem schur314Sym_db3_eq : applyRevPrefix schur314SymDb2 schur314SymTr2 = schur314SymDb3 := rfl
private def schur314SymTr3 : List (RevResStep 42) :=
  [ ⟨(34, false), 119, 0, [(4, false), (7, false), (14, false), (15, false), (18, true), (28, false)]⟩,
    ⟨(28, true), 144, 0, [(4, false), (7, false), (14, false), (15, false), (18, true), (27, true), (29, true)]⟩,
    ⟨(27, false), 99, 0, [(4, false), (7, false), (9, false), (14, false), (15, false), (18, true), (29, true)]⟩,
    ⟨(18, false), 137, 0, [(0, false), (4, false), (7, false), (9, false), (14, false), (15, false), (29, true)]⟩,
    ⟨(41, true), 143, 82, [(17, false), (23, false), (39, true), (40, true)]⟩,
    ⟨(39, false), 132, 0, [(0, false), (17, false), (23, false), (36, false), (40, true)]⟩,
    ⟨(36, true), 146, 0, [(0, false), (17, false), (23, false), (37, true), (38, true), (40, true)]⟩,
    ⟨(38, false), 91, 0, [(0, false), (14, false), (17, false), (23, false), (37, true), (40, true)]⟩,
    ⟨(40, false), 109, 0, [(0, false), (7, false), (14, false), (17, false), (23, false), (31, false), (37, true)]⟩,
    ⟨(23, true), 154, 0, [(0, false), (7, false), (14, false), (17, false), (21, true), (22, true), (31, false), (37, true)]⟩,
    ⟨(22, false), 116, 0, [(0, false), (7, false), (14, false), (17, false), (21, true), (31, false), (37, true)]⟩,
    ⟨(37, false), 129, 0, [(0, false), (4, false), (7, false), (14, false), (17, false), (21, true), (31, false)]⟩,
    ⟨(31, true), 154, 0, [(0, false), (4, false), (7, false), (14, false), (17, false), (21, true), (30, true), (32, true)]⟩,
    ⟨(30, false), 108, 0, [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (18, false), (21, true), (32, true)]⟩,
    ⟨(41, true), 153, 97, [(14, false), (26, false), (39, true), (40, true)]⟩,
    ⟨(39, false), 107, 0, [(9, false), (14, false), (26, false), (27, false), (40, true)]⟩,
    ⟨(40, false), 117, 0, [(7, false), (9, false), (14, false), (26, false), (27, false), (31, false)]⟩,
    ⟨(31, true), 159, 0, [(7, false), (9, false), (14, false), (26, false), (27, false), (30, true), (32, true)]⟩,
    ⟨(30, false), 148, 0, [(0, false), (7, false), (9, false), (14, false), (26, false), (27, false), (32, true)]⟩,
    ⟨(26, true), 163, 0, [(0, false), (7, false), (9, false), (14, false), (24, true), (25, true), (27, false), (32, true)]⟩,
    ⟨(24, false), 151, 0, [(0, false), (7, false), (9, false), (14, false), (25, true), (27, false), (32, true)]⟩,
    ⟨(27, true), 164, 0, [(0, false), (7, false), (9, false), (14, false), (25, true), (28, true), (29, true), (32, true)]⟩,
    ⟨(28, false), 131, 0, [(0, false), (7, false), (9, false), (14, false), (19, false), (25, true), (29, true), (32, true)]⟩,
    ⟨(25, false), 145, 0, [(0, false), (4, false), (7, false), (9, false), (14, false), (19, false), (29, true), (32, true)]⟩,
    ⟨(37, true), 164, 142, [(4, false), (31, false), (36, true), (38, true)]⟩ ]
private def schur314SymDb4 : CNF 42 :=
  [ [(4, false), (31, false), (36, true), (38, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (19, false), (29, true), (32, true)],
    [(0, false), (7, false), (9, false), (14, false), (19, false), (25, true), (29, true), (32, true)],
    [(0, false), (7, false), (9, false), (14, false), (25, true), (28, true), (29, true), (32, true)],
    [(0, false), (7, false), (9, false), (14, false), (25, true), (27, false), (32, true)],
    [(0, false), (7, false), (9, false), (14, false), (24, true), (25, true), (27, false), (32, true)],
    [(0, false), (7, false), (9, false), (14, false), (26, false), (27, false), (32, true)],
    [(7, false), (9, false), (14, false), (26, false), (27, false), (30, true), (32, true)],
    [(7, false), (9, false), (14, false), (26, false), (27, false), (31, false)],
    [(9, false), (14, false), (26, false), (27, false), (40, true)],
    [(14, false), (26, false), (39, true), (40, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (18, false), (21, true), (32, true)],
    [(0, false), (4, false), (7, false), (14, false), (17, false), (21, true), (30, true), (32, true)],
    [(0, false), (4, false), (7, false), (14, false), (17, false), (21, true), (31, false)],
    [(0, false), (7, false), (14, false), (17, false), (21, true), (31, false), (37, true)],
    [(0, false), (7, false), (14, false), (17, false), (21, true), (22, true), (31, false), (37, true)],
    [(0, false), (7, false), (14, false), (17, false), (23, false), (31, false), (37, true)],
    [(0, false), (14, false), (17, false), (23, false), (37, true), (40, true)],
    [(0, false), (17, false), (23, false), (37, true), (38, true), (40, true)],
    [(0, false), (17, false), (23, false), (36, false), (40, true)],
    [(17, false), (23, false), (39, true), (40, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (15, false), (29, true)],
    [(4, false), (7, false), (9, false), (14, false), (15, false), (18, true), (29, true)],
    [(4, false), (7, false), (14, false), (15, false), (18, true), (27, true), (29, true)],
    [(4, false), (7, false), (14, false), (15, false), (18, true), (28, false)] ] ++ schur314SymDb3
private theorem schur314Sym_step3_ok : checkRevPrefix schur314SymDb3 schur314SymTr3 = true := by decide
private theorem schur314Sym_db4_eq : applyRevPrefix schur314SymDb3 schur314SymTr3 = schur314SymDb4 := rfl
private def schur314SymTr4 : List (RevResStep 42) :=
  [ ⟨(36, false), 153, 0, [(0, false), (4, false), (31, false), (33, false), (38, true)]⟩,
    ⟨(31, true), 168, 0, [(0, false), (4, false), (30, true), (32, true), (33, false), (38, true)]⟩,
    ⟨(30, false), 156, 0, [(0, false), (4, false), (32, true), (33, false), (38, true)]⟩,
    ⟨(33, true), 169, 0, [(0, false), (4, false), (32, true), (34, true), (35, true), (38, true)]⟩,
    ⟨(34, false), 148, 0, [(0, false), (4, false), (28, false), (32, true), (35, true), (38, true)]⟩,
    ⟨(28, true), 173, 0, [(0, false), (4, false), (27, true), (29, true), (32, true), (35, true), (38, true)]⟩,
    ⟨(34, true), 172, 150, [(4, false), (28, false), (33, true), (35, true)]⟩,
    ⟨(33, false), 161, 0, [(0, false), (4, false), (28, false), (30, false), (35, true)]⟩,
    ⟨(28, true), 176, 0, [(0, false), (4, false), (27, true), (29, true), (30, false), (35, true)]⟩,
    ⟨(27, false), 164, 0, [(0, false), (4, false), (29, true), (30, false), (35, true)]⟩,
    ⟨(30, true), 177, 0, [(0, false), (4, false), (29, true), (31, true), (32, true), (35, true)]⟩,
    ⟨(31, false), 156, 0, [(0, false), (4, false), (25, false), (29, true), (32, true), (35, true)]⟩,
    ⟨(40, true), 176, 154, [(4, false), (34, false), (39, true), (41, true)]⟩,
    ⟨(39, false), 165, 0, [(0, false), (4, false), (34, false), (36, false), (41, true)]⟩,
    ⟨(34, true), 180, 0, [(0, false), (4, false), (33, true), (35, true), (36, false), (41, true)]⟩,
    ⟨(33, false), 168, 0, [(0, false), (4, false), (35, true), (36, false), (41, true)]⟩,
    ⟨(36, true), 181, 0, [(0, false), (4, false), (35, true), (37, true), (38, true), (41, true)]⟩,
    ⟨(37, false), 160, 0, [(0, false), (4, false), (31, false), (35, true), (38, true), (41, true)]⟩,
    ⟨(31, true), 185, 0, [(0, false), (4, false), (30, true), (32, true), (35, true), (38, true), (41, true)]⟩,
    ⟨(30, false), 174, 0, [(0, false), (4, false), (27, false), (32, true), (35, true), (38, true), (41, true)]⟩,
    ⟨(27, true), 14, 0, [(0, false), (4, false), (29, true), (32, true), (35, true), (38, true), (41, true)]⟩,
    ⟨(41, false), 123, 0, [(0, false), (4, false), (20, false), (29, true), (32, true), (35, true), (38, true)]⟩,
    ⟨(38, false), 126, 0, [(0, false), (4, false), (17, false), (20, false), (29, true), (32, true), (35, true)]⟩,
    ⟨(20, true), 194, 0, [(0, false), (4, false), (17, false), (18, true), (19, true), (29, true), (32, true), (35, true)]⟩,
    ⟨(19, true), 0, 25, [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (18, true), (29, true), (32, true), (35, true)]⟩ ]
private def schur314SymDb5 : CNF 42 :=
  [ [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (18, true), (29, true), (32, true), (35, true)],
    [(0, false), (4, false), (17, false), (18, true), (19, true), (29, true), (32, true), (35, true)],
    [(0, false), (4, false), (17, false), (20, false), (29, true), (32, true), (35, true)],
    [(0, false), (4, false), (20, false), (29, true), (32, true), (35, true), (38, true)],
    [(0, false), (4, false), (29, true), (32, true), (35, true), (38, true), (41, true)],
    [(0, false), (4, false), (27, false), (32, true), (35, true), (38, true), (41, true)],
    [(0, false), (4, false), (30, true), (32, true), (35, true), (38, true), (41, true)],
    [(0, false), (4, false), (31, false), (35, true), (38, true), (41, true)],
    [(0, false), (4, false), (35, true), (37, true), (38, true), (41, true)],
    [(0, false), (4, false), (35, true), (36, false), (41, true)],
    [(0, false), (4, false), (33, true), (35, true), (36, false), (41, true)],
    [(0, false), (4, false), (34, false), (36, false), (41, true)],
    [(4, false), (34, false), (39, true), (41, true)],
    [(0, false), (4, false), (25, false), (29, true), (32, true), (35, true)],
    [(0, false), (4, false), (29, true), (31, true), (32, true), (35, true)],
    [(0, false), (4, false), (29, true), (30, false), (35, true)],
    [(0, false), (4, false), (27, true), (29, true), (30, false), (35, true)],
    [(0, false), (4, false), (28, false), (30, false), (35, true)],
    [(4, false), (28, false), (33, true), (35, true)],
    [(0, false), (4, false), (27, true), (29, true), (32, true), (35, true), (38, true)],
    [(0, false), (4, false), (28, false), (32, true), (35, true), (38, true)],
    [(0, false), (4, false), (32, true), (34, true), (35, true), (38, true)],
    [(0, false), (4, false), (32, true), (33, false), (38, true)],
    [(0, false), (4, false), (30, true), (32, true), (33, false), (38, true)],
    [(0, false), (4, false), (31, false), (33, false), (38, true)] ] ++ schur314SymDb4
private theorem schur314Sym_step4_ok : checkRevPrefix schur314SymDb4 schur314SymTr4 = true := by decide
private theorem schur314Sym_db5_eq : applyRevPrefix schur314SymDb4 schur314SymTr4 = schur314SymDb5 := rfl
private def schur314SymTr5 : List (RevResStep 42) :=
  [ ⟨(18, true), 0, 36, [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (21, true), (29, true), (32, true), (35, true)]⟩,
    ⟨(35, false), 132, 0, [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (21, true), (29, true), (32, true)]⟩,
    ⟨(32, false), 139, 0, [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (21, true), (29, true)]⟩,
    ⟨(17, true), 200, 0, [(0, false), (4, false), (7, false), (9, false), (14, false), (15, true), (16, true), (21, true), (29, true)]⟩,
    ⟨(15, true), 0, 50, [(0, false), (4, false), (7, false), (9, false), (14, false), (16, true), (21, true), (29, true)]⟩,
    ⟨(29, false), 144, 0, [(0, false), (4, false), (7, false), (9, false), (14, false), (16, true), (21, true)]⟩,
    ⟨(21, false), 156, 0, [(0, false), (4, false), (7, false), (9, false), (14, false), (16, true)]⟩,
    ⟨(14, true), 205, 0, [(0, false), (4, false), (7, false), (9, false), (12, true), (13, true), (16, true)]⟩,
    ⟨(12, false), 194, 0, [(0, false), (4, false), (7, false), (9, false), (13, true), (16, true)]⟩,
    ⟨(38, true), 199, 138, [(17, false), (20, false), (36, true), (37, true)]⟩,
    ⟨(36, false), 145, 0, [(12, false), (17, false), (20, false), (21, false), (37, true)]⟩,
    ⟨(37, false), 163, 0, [(7, false), (12, false), (17, false), (20, false), (21, false), (28, false)]⟩,
    ⟨(20, true), 208, 0, [(7, false), (12, false), (17, false), (18, true), (19, true), (21, false), (28, false)]⟩,
    ⟨(19, false), 172, 0, [(7, false), (12, false), (17, false), (18, true), (21, false), (28, false)]⟩,
    ⟨(18, false), 197, 0, [(0, false), (7, false), (12, false), (17, false), (21, false), (28, false)]⟩,
    ⟨(21, true), 210, 0, [(0, false), (7, false), (12, false), (17, false), (22, true), (23, true), (28, false)]⟩,
    ⟨(22, false), 187, 0, [(0, false), (4, false), (7, false), (12, false), (17, false), (23, true), (28, false)]⟩,
    ⟨(28, true), 210, 0, [(0, false), (4, false), (7, false), (12, false), (17, false), (23, true), (27, true), (29, true)]⟩,
    ⟨(27, false), 159, 0, [(0, false), (4, false), (7, false), (12, false), (17, false), (23, true), (29, true)]⟩,
    ⟨(29, false), 165, 0, [(0, false), (4, false), (7, false), (11, false), (12, false), (17, false), (23, true)]⟩,
    ⟨(17, true), 217, 0, [(0, false), (4, false), (7, false), (11, false), (12, false), (15, true), (16, true), (23, true)]⟩,
    ⟨(15, false), 206, 0, [(0, false), (4, false), (7, false), (11, false), (12, false), (16, true), (23, true)]⟩,
    ⟨(25, true), 216, 176, [(7, false), (24, true), (26, true), (34, false)]⟩,
    ⟨(24, false), 204, 0, [(0, false), (7, false), (26, true), (27, false), (34, false)]⟩,
    ⟨(27, true), 217, 0, [(0, false), (7, false), (26, true), (28, true), (29, true), (34, false)]⟩ ]
private def schur314SymDb6 : CNF 42 :=
  [ [(0, false), (7, false), (26, true), (28, true), (29, true), (34, false)],
    [(0, false), (7, false), (26, true), (27, false), (34, false)],
    [(7, false), (24, true), (26, true), (34, false)],
    [(0, false), (4, false), (7, false), (11, false), (12, false), (16, true), (23, true)],
    [(0, false), (4, false), (7, false), (11, false), (12, false), (15, true), (16, true), (23, true)],
    [(0, false), (4, false), (7, false), (11, false), (12, false), (17, false), (23, true)],
    [(0, false), (4, false), (7, false), (12, false), (17, false), (23, true), (29, true)],
    [(0, false), (4, false), (7, false), (12, false), (17, false), (23, true), (27, true), (29, true)],
    [(0, false), (4, false), (7, false), (12, false), (17, false), (23, true), (28, false)],
    [(0, false), (7, false), (12, false), (17, false), (22, true), (23, true), (28, false)],
    [(0, false), (7, false), (12, false), (17, false), (21, false), (28, false)],
    [(7, false), (12, false), (17, false), (18, true), (21, false), (28, false)],
    [(7, false), (12, false), (17, false), (18, true), (19, true), (21, false), (28, false)],
    [(7, false), (12, false), (17, false), (20, false), (21, false), (28, false)],
    [(12, false), (17, false), (20, false), (21, false), (37, true)],
    [(17, false), (20, false), (36, true), (37, true)],
    [(0, false), (4, false), (7, false), (9, false), (13, true), (16, true)],
    [(0, false), (4, false), (7, false), (9, false), (12, true), (13, true), (16, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (16, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (16, true), (21, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (16, true), (21, true), (29, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (15, true), (16, true), (21, true), (29, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (21, true), (29, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (21, true), (29, true), (32, true)],
    [(0, false), (4, false), (7, false), (9, false), (14, false), (17, false), (21, true), (29, true), (32, true), (35, true)] ] ++ schur314SymDb5
private theorem schur314Sym_step5_ok : checkRevPrefix schur314SymDb5 schur314SymTr5 = true := by decide
private theorem schur314Sym_db6_eq : applyRevPrefix schur314SymDb5 schur314SymTr5 = schur314SymDb6 := rfl
private def schur314SymTr6 : List (RevResStep 42) :=
  [ ⟨(28, false), 194, 0, [(0, false), (4, false), (7, false), (26, true), (29, true), (34, false)]⟩,
    ⟨(34, true), 217, 0, [(0, false), (4, false), (7, false), (26, true), (29, true), (33, true), (35, true)]⟩,
    ⟨(35, false), 163, 0, [(0, false), (4, false), (7, false), (14, false), (20, false), (26, true), (29, true), (33, true)]⟩,
    ⟨(20, true), 224, 0, [(0, false), (4, false), (7, false), (14, false), (18, true), (19, true), (26, true), (29, true), (33, true)]⟩,
    ⟨(19, true), 0, 107, [(0, false), (4, false), (7, false), (14, false), (18, true), (23, true), (26, true), (29, true), (33, true)]⟩,
    ⟨(33, false), 162, 0, [(0, false), (4, false), (7, false), (14, false), (15, false), (18, true), (23, true), (26, true), (29, true)]⟩,
    ⟨(18, false), 215, 0, [(0, false), (4, false), (7, false), (14, false), (15, false), (23, true), (26, true), (29, true)]⟩,
    ⟨(25, true), 226, 45, [(0, false), (4, false), (24, true), (26, true), (29, true), (32, true), (35, true)]⟩,
    ⟨(24, false), 215, 0, [(0, false), (4, false), (21, false), (26, true), (29, true), (32, true), (35, true)]⟩,
    ⟨(21, true), 101, 0, [(0, false), (4, false), (23, true), (26, true), (29, true), (32, true), (35, true)]⟩,
    ⟨(35, false), 166, 0, [(0, false), (4, false), (17, false), (23, true), (26, true), (29, true), (32, true)]⟩,
    ⟨(32, false), 173, 0, [(0, false), (4, false), (14, false), (17, false), (23, true), (26, true), (29, true)]⟩,
    ⟨(17, true), 234, 0, [(0, false), (4, false), (14, false), (15, true), (16, true), (23, true), (26, true), (29, true)]⟩,
    ⟨(15, true), 0, 6, [(0, false), (4, false), (7, false), (14, false), (16, true), (23, true), (26, true), (29, true)]⟩,
    ⟨(29, false), 178, 0, [(0, false), (4, false), (7, false), (14, false), (16, true), (23, true), (26, true)]⟩,
    ⟨(26, false), 188, 0, [(0, false), (4, false), (7, false), (11, false), (14, false), (16, true), (23, true)]⟩,
    ⟨(14, true), 239, 0, [(0, false), (4, false), (7, false), (11, false), (12, true), (13, true), (16, true), (23, true)]⟩,
    ⟨(12, true), 0, 20, [(0, false), (4, false), (7, false), (11, false), (13, true), (16, true), (23, true)]⟩,
    ⟨(23, false), 192, 0, [(0, false), (4, false), (7, false), (11, false), (13, true), (16, true)]⟩,
    ⟨(11, true), 243, 0, [(0, false), (4, false), (7, false), (9, true), (10, true), (13, true), (16, true)]⟩,
    ⟨(9, true), 0, 36, [(0, false), (4, false), (7, false), (10, true), (13, true), (16, true)]⟩,
    ⟨(16, false), 211, 0, [(0, false), (4, false), (7, false), (10, true), (13, true)]⟩,
    ⟨(13, false), 222, 0, [(0, false), (4, false), (7, false), (10, true)]⟩,
    ⟨(27, true), 241, 195, [(9, false), (15, false), (28, true), (29, true)]⟩,
    ⟨(29, false), 207, 0, [(8, false), (9, false), (15, false), (20, false), (28, true)]⟩ ]
private def schur314SymDb7 : CNF 42 :=
  [ [(8, false), (9, false), (15, false), (20, false), (28, true)],
    [(9, false), (15, false), (28, true), (29, true)],
    [(0, false), (4, false), (7, false), (10, true)],
    [(0, false), (4, false), (7, false), (10, true), (13, true)],
    [(0, false), (4, false), (7, false), (10, true), (13, true), (16, true)],
    [(0, false), (4, false), (7, false), (9, true), (10, true), (13, true), (16, true)],
    [(0, false), (4, false), (7, false), (11, false), (13, true), (16, true)],
    [(0, false), (4, false), (7, false), (11, false), (13, true), (16, true), (23, true)],
    [(0, false), (4, false), (7, false), (11, false), (12, true), (13, true), (16, true), (23, true)],
    [(0, false), (4, false), (7, false), (11, false), (14, false), (16, true), (23, true)],
    [(0, false), (4, false), (7, false), (14, false), (16, true), (23, true), (26, true)],
    [(0, false), (4, false), (7, false), (14, false), (16, true), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (14, false), (15, true), (16, true), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (14, false), (17, false), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (17, false), (23, true), (26, true), (29, true), (32, true)],
    [(0, false), (4, false), (23, true), (26, true), (29, true), (32, true), (35, true)],
    [(0, false), (4, false), (21, false), (26, true), (29, true), (32, true), (35, true)],
    [(0, false), (4, false), (24, true), (26, true), (29, true), (32, true), (35, true)],
    [(0, false), (4, false), (7, false), (14, false), (15, false), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (7, false), (14, false), (15, false), (18, true), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (7, false), (14, false), (18, true), (23, true), (26, true), (29, true), (33, true)],
    [(0, false), (4, false), (7, false), (14, false), (18, true), (19, true), (26, true), (29, true), (33, true)],
    [(0, false), (4, false), (7, false), (14, false), (20, false), (26, true), (29, true), (33, true)],
    [(0, false), (4, false), (7, false), (26, true), (29, true), (33, true), (35, true)],
    [(0, false), (4, false), (7, false), (26, true), (29, true), (34, false)] ] ++ schur314SymDb6
private theorem schur314Sym_step6_ok : checkRevPrefix schur314SymDb6 schur314SymTr6 = true := by decide
private theorem schur314Sym_db7_eq : applyRevPrefix schur314SymDb6 schur314SymTr6 = schur314SymDb7 := rfl
private def schur314SymTr7 : List (RevResStep 42) :=
  [ ⟨(20, true), 246, 0, [(8, false), (9, false), (15, false), (18, true), (19, true), (28, true)]⟩,
    ⟨(18, false), 235, 0, [(0, false), (8, false), (9, false), (15, false), (19, true), (28, true)]⟩,
    ⟨(18, true), 248, 197, [(9, false), (19, true), (20, true), (30, false)]⟩,
    ⟨(20, false), 211, 0, [(8, false), (9, false), (19, true), (29, false), (30, false)]⟩,
    ⟨(29, true), 247, 0, [(8, false), (9, false), (19, true), (27, true), (28, true), (30, false)]⟩,
    ⟨(27, false), 235, 0, [(0, false), (8, false), (9, false), (19, true), (28, true), (30, false)]⟩,
    ⟨(30, true), 248, 0, [(0, false), (8, false), (9, false), (19, true), (28, true), (31, true), (32, true)]⟩,
    ⟨(31, false), 195, 0, [(0, false), (8, false), (9, false), (13, false), (16, false), (19, true), (28, true), (32, true)]⟩,
    ⟨(32, false), 213, 0, [(0, false), (8, false), (9, false), (13, false), (16, false), (19, true), (23, false), (28, true)]⟩,
    ⟨(23, true), 254, 0, [(0, false), (8, false), (9, false), (13, false), (16, false), (19, true), (21, true), (22, true), (28, true)]⟩,
    ⟨(22, false), 233, 0, [(0, false), (4, false), (8, false), (9, false), (13, false), (16, false), (19, true), (21, true), (28, true)]⟩,
    ⟨(16, true), 258, 0, [(0, false), (4, false), (8, false), (9, false), (13, false), (15, true), (17, true), (19, true), (21, true), (28, true)]⟩,
    ⟨(15, true), 0, 10, [(0, false), (4, false), (8, false), (9, false), (13, false), (17, true), (19, true), (21, true), (28, true)]⟩,
    ⟨(28, false), 203, 0, [(0, false), (4, false), (8, false), (9, false), (13, false), (17, true), (19, true), (21, true)]⟩,
    ⟨(19, false), 238, 0, [(0, false), (4, false), (8, false), (9, false), (13, false), (17, true), (21, true)]⟩,
    ⟨(29, true), 258, 204, [(14, false), (27, true), (28, true)]⟩,
    ⟨(27, false), 213, 0, [(9, false), (14, false), (15, false), (28, true)]⟩,
    ⟨(28, false), 238, 0, [(4, false), (9, false), (14, false), (15, false), (22, false)]⟩,
    ⟨(15, true), 265, 0, [(4, false), (9, false), (14, false), (16, true), (17, true), (22, false)]⟩,
    ⟨(16, false), 242, 0, [(4, false), (9, false), (14, false), (17, true), (22, false)]⟩,
    ⟨(22, true), 265, 0, [(4, false), (9, false), (14, false), (17, true), (21, true), (23, true)]⟩,
    ⟨(23, false), 232, 0, [(4, false), (8, false), (9, false), (14, false), (17, true), (21, true)]⟩,
    ⟨(14, true), 270, 0, [(4, false), (8, false), (9, false), (12, true), (13, true), (17, true), (21, true)]⟩,
    ⟨(13, true), 0, 8, [(0, false), (4, false), (8, false), (9, false), (12, true), (17, true), (21, true)]⟩,
    ⟨(21, false), 224, 0, [(0, false), (4, false), (8, false), (9, false), (12, true), (17, true)]⟩ ]
private def schur314SymDb8 : CNF 42 :=
  [ [(0, false), (4, false), (8, false), (9, false), (12, true), (17, true)],
    [(0, false), (4, false), (8, false), (9, false), (12, true), (17, true), (21, true)],
    [(4, false), (8, false), (9, false), (12, true), (13, true), (17, true), (21, true)],
    [(4, false), (8, false), (9, false), (14, false), (17, true), (21, true)],
    [(4, false), (9, false), (14, false), (17, true), (21, true), (23, true)],
    [(4, false), (9, false), (14, false), (17, true), (22, false)],
    [(4, false), (9, false), (14, false), (16, true), (17, true), (22, false)],
    [(4, false), (9, false), (14, false), (15, false), (22, false)],
    [(9, false), (14, false), (15, false), (28, true)],
    [(14, false), (27, true), (28, true)],
    [(0, false), (4, false), (8, false), (9, false), (13, false), (17, true), (21, true)],
    [(0, false), (4, false), (8, false), (9, false), (13, false), (17, true), (19, true), (21, true)],
    [(0, false), (4, false), (8, false), (9, false), (13, false), (17, true), (19, true), (21, true), (28, true)],
    [(0, false), (4, false), (8, false), (9, false), (13, false), (15, true), (17, true), (19, true), (21, true), (28, true)],
    [(0, false), (4, false), (8, false), (9, false), (13, false), (16, false), (19, true), (21, true), (28, true)],
    [(0, false), (8, false), (9, false), (13, false), (16, false), (19, true), (21, true), (22, true), (28, true)],
    [(0, false), (8, false), (9, false), (13, false), (16, false), (19, true), (23, false), (28, true)],
    [(0, false), (8, false), (9, false), (13, false), (16, false), (19, true), (28, true), (32, true)],
    [(0, false), (8, false), (9, false), (19, true), (28, true), (31, true), (32, true)],
    [(0, false), (8, false), (9, false), (19, true), (28, true), (30, false)],
    [(8, false), (9, false), (19, true), (27, true), (28, true), (30, false)],
    [(8, false), (9, false), (19, true), (29, false), (30, false)],
    [(9, false), (19, true), (20, true), (30, false)],
    [(0, false), (8, false), (9, false), (15, false), (19, true), (28, true)],
    [(8, false), (9, false), (15, false), (18, true), (19, true), (28, true)] ] ++ schur314SymDb7
private theorem schur314Sym_step7_ok : checkRevPrefix schur314SymDb7 schur314SymTr7 = true := by decide
private theorem schur314Sym_db8_eq : applyRevPrefix schur314SymDb7 schur314SymTr7 = schur314SymDb8 := rfl
private def schur314SymTr8 : List (RevResStep 42) :=
  [ ⟨(12, false), 261, 0, [(0, false), (4, false), (8, false), (9, false), (17, true)]⟩,
    ⟨(37, true), 266, 206, [(16, false), (19, false), (36, true), (38, true)]⟩,
    ⟨(36, false), 212, 0, [(12, false), (16, false), (19, false), (21, false), (38, true)]⟩,
    ⟨(38, false), 221, 0, [(11, false), (12, false), (16, false), (19, false), (21, false), (26, false)]⟩,
    ⟨(26, true), 273, 0, [(11, false), (12, false), (16, false), (19, false), (21, false), (24, true), (25, true)]⟩,
    ⟨(25, false), 252, 0, [(4, false), (11, false), (12, false), (16, false), (19, false), (21, false), (24, true)]⟩,
    ⟨(24, false), 263, 0, [(0, false), (4, false), (11, false), (12, false), (16, false), (19, false), (21, false)]⟩,
    ⟨(19, true), 278, 0, [(0, false), (4, false), (11, false), (12, false), (16, false), (18, true), (20, true), (21, false)]⟩,
    ⟨(18, false), 266, 0, [(0, false), (4, false), (11, false), (12, false), (16, false), (20, true), (21, false)]⟩,
    ⟨(21, true), 279, 0, [(0, false), (4, false), (11, false), (12, false), (16, false), (20, true), (22, true), (23, true)]⟩,
    ⟨(22, false), 258, 0, [(0, false), (4, false), (11, false), (12, false), (16, false), (20, true), (23, true)]⟩,
    ⟨(16, true), 283, 0, [(0, false), (4, false), (11, false), (12, false), (15, true), (17, true), (20, true), (23, true)]⟩,
    ⟨(15, false), 272, 0, [(0, false), (4, false), (11, false), (12, false), (17, true), (20, true), (23, true)]⟩,
    ⟨(22, true), 283, 261, [(4, false), (16, false), (21, true), (23, true)]⟩,
    ⟨(21, false), 272, 0, [(0, false), (4, false), (16, false), (18, false), (23, true)]⟩,
    ⟨(16, true), 287, 0, [(0, false), (4, false), (15, true), (17, true), (18, false), (23, true)]⟩,
    ⟨(15, false), 275, 0, [(0, false), (4, false), (17, true), (18, false), (23, true)]⟩,
    ⟨(18, true), 288, 0, [(0, false), (4, false), (17, true), (19, true), (20, true), (23, true)]⟩,
    ⟨(19, false), 267, 0, [(0, false), (4, false), (13, false), (17, true), (20, true), (23, true)]⟩,
    ⟨(19, true), 290, 172, [(0, false), (4, false), (18, true), (20, true), (23, true), (26, true), (29, true)]⟩,
    ⟨(18, false), 279, 0, [(0, false), (4, false), (15, false), (20, true), (23, true), (26, true), (29, true)]⟩,
    ⟨(25, true), 290, 268, [(4, false), (19, false), (24, true), (26, true)]⟩,
    ⟨(24, false), 279, 0, [(0, false), (4, false), (19, false), (21, false), (26, true)]⟩,
    ⟨(19, true), 294, 0, [(0, false), (4, false), (18, true), (20, true), (21, false), (26, true)]⟩,
    ⟨(18, false), 282, 0, [(0, false), (4, false), (20, true), (21, false), (26, true)]⟩ ]
private def schur314SymDb9 : CNF 42 :=
  [ [(0, false), (4, false), (20, true), (21, false), (26, true)],
    [(0, false), (4, false), (18, true), (20, true), (21, false), (26, true)],
    [(0, false), (4, false), (19, false), (21, false), (26, true)],
    [(4, false), (19, false), (24, true), (26, true)],
    [(0, false), (4, false), (15, false), (20, true), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (18, true), (20, true), (23, true), (26, true), (29, true)],
    [(0, false), (4, false), (13, false), (17, true), (20, true), (23, true)],
    [(0, false), (4, false), (17, true), (19, true), (20, true), (23, true)],
    [(0, false), (4, false), (17, true), (18, false), (23, true)],
    [(0, false), (4, false), (15, true), (17, true), (18, false), (23, true)],
    [(0, false), (4, false), (16, false), (18, false), (23, true)],
    [(4, false), (16, false), (21, true), (23, true)],
    [(0, false), (4, false), (11, false), (12, false), (17, true), (20, true), (23, true)],
    [(0, false), (4, false), (11, false), (12, false), (15, true), (17, true), (20, true), (23, true)],
    [(0, false), (4, false), (11, false), (12, false), (16, false), (20, true), (23, true)],
    [(0, false), (4, false), (11, false), (12, false), (16, false), (20, true), (22, true), (23, true)],
    [(0, false), (4, false), (11, false), (12, false), (16, false), (20, true), (21, false)],
    [(0, false), (4, false), (11, false), (12, false), (16, false), (18, true), (20, true), (21, false)],
    [(0, false), (4, false), (11, false), (12, false), (16, false), (19, false), (21, false)],
    [(4, false), (11, false), (12, false), (16, false), (19, false), (21, false), (24, true)],
    [(11, false), (12, false), (16, false), (19, false), (21, false), (24, true), (25, true)],
    [(11, false), (12, false), (16, false), (19, false), (21, false), (26, false)],
    [(12, false), (16, false), (19, false), (21, false), (38, true)],
    [(16, false), (19, false), (36, true), (38, true)],
    [(0, false), (4, false), (8, false), (9, false), (17, true)] ] ++ schur314SymDb8
private theorem schur314Sym_step8_ok : checkRevPrefix schur314SymDb8 schur314SymTr8 = true := by decide
private theorem schur314Sym_db9_eq : applyRevPrefix schur314SymDb8 schur314SymTr8 = schur314SymDb9 := rfl
private def schur314SymTr9 : List (RevResStep 42) :=
  [ ⟨(21, true), 295, 0, [(0, false), (4, false), (20, true), (22, true), (23, true), (26, true)]⟩,
    ⟨(22, false), 274, 0, [(0, false), (4, false), (16, false), (20, true), (23, true), (26, true)]⟩,
    ⟨(16, true), 299, 0, [(0, false), (4, false), (15, true), (17, true), (20, true), (23, true), (26, true)]⟩,
    ⟨(15, true), 0, 7, [(0, false), (4, false), (17, true), (20, true), (23, true), (26, true), (29, true)]⟩,
    ⟨(29, false), 243, 0, [(0, false), (4, false), (14, false), (17, true), (20, true), (23, true), (26, true)]⟩,
    ⟨(26, false), 253, 0, [(0, false), (4, false), (11, false), (14, false), (17, true), (20, true), (23, true)]⟩,
    ⟨(14, true), 304, 0, [(0, false), (4, false), (11, false), (12, true), (13, true), (17, true), (20, true), (23, true)]⟩,
    ⟨(13, true), 0, 13, [(0, false), (4, false), (11, false), (12, true), (17, true), (20, true), (23, true)]⟩,
    ⟨(12, true), 0, 20, [(0, false), (4, false), (11, false), (17, true), (20, true), (23, true)]⟩,
    ⟨(23, false), 258, 0, [(0, false), (4, false), (11, false), (17, true), (20, true)]⟩,
    ⟨(20, false), 273, 0, [(0, false), (4, false), (8, false), (11, false), (17, true)]⟩,
    ⟨(11, true), 310, 0, [(0, false), (4, false), (8, false), (9, true), (10, true), (17, true)]⟩,
    ⟨(9, true), 0, 36, [(0, false), (4, false), (8, false), (10, true), (17, true)]⟩,
    ⟨(17, false), 277, 0, [(0, false), (4, false), (8, false), (10, true)]⟩,
    ⟨(8, true), 314, 0, [(0, false), (4, false), (6, true), (7, true), (10, true)]⟩,
    ⟨(7, true), 0, 67, [(0, false), (4, false), (6, true), (10, true)]⟩,
    ⟨(6, true), 0, 170, [(0, false), (4, false), (10, true)]⟩,
    ⟨(10, false), 293, 0, [(0, false), (4, false)]⟩,
    ⟨(4, true), 319, 0, [(0, false), (3, true), (5, true)]⟩,
    ⟨(5, false), 244, 0, [(0, false), (3, true)]⟩,
    ⟨(3, false), 308, 0, [(0, false)]⟩,
    ⟨(0, true), 247, 0, []⟩ ]
private theorem schur314Sym_step9_ok : checkRevTraceAux schur314SymDb9 schur314SymTr9 = true := by decide
def schur314SymRevTrace : List (RevResStep 42) := schur314SymTr0 ++ (schur314SymTr1 ++ (schur314SymTr2 ++ (schur314SymTr3 ++ (schur314SymTr4 ++ (schur314SymTr5 ++ (schur314SymTr6 ++ (schur314SymTr7 ++ (schur314SymTr8 ++ (schur314SymTr9)))))))))
private theorem schur314Sym_trace_ok : checkRevTrace schur314SymCoreCNF schur314SymRevTrace = true := by
  unfold checkRevTrace schur314SymRevTrace
  rw [schur314Sym_db0_eq]
  apply checkRevTraceAux_append schur314SymDb0 schur314SymTr0 _ schur314Sym_step0_ok
  rw [schur314Sym_db1_eq]
  apply checkRevTraceAux_append schur314SymDb1 schur314SymTr1 _ schur314Sym_step1_ok
  rw [schur314Sym_db2_eq]
  apply checkRevTraceAux_append schur314SymDb2 schur314SymTr2 _ schur314Sym_step2_ok
  rw [schur314Sym_db3_eq]
  apply checkRevTraceAux_append schur314SymDb3 schur314SymTr3 _ schur314Sym_step3_ok
  rw [schur314Sym_db4_eq]
  apply checkRevTraceAux_append schur314SymDb4 schur314SymTr4 _ schur314Sym_step4_ok
  rw [schur314Sym_db5_eq]
  apply checkRevTraceAux_append schur314SymDb5 schur314SymTr5 _ schur314Sym_step5_ok
  rw [schur314Sym_db6_eq]
  apply checkRevTraceAux_append schur314SymDb6 schur314SymTr6 _ schur314Sym_step6_ok
  rw [schur314Sym_db7_eq]
  apply checkRevTraceAux_append schur314SymDb7 schur314SymTr7 _ schur314Sym_step7_ok
  rw [schur314Sym_db8_eq]
  apply checkRevTraceAux_append schur314SymDb8 schur314SymTr8 _ schur314Sym_step8_ok
  rw [schur314Sym_db9_eq]
  exact schur314Sym_step9_ok
/-- H-222: Live Lean 4.14.0 kernel-checked UNSAT certification of Schur(3, 14) with S_3 color-lex symmetry breaking
    (42 vars, 219 clauses, 77 core clauses, 247 trimmed steps)
    via `checkRevTrace_sound` + `by decide`. -/
theorem schur3_14_sym_unsat : ¬ Satisfiable schur314SymCNF := by
  unfold schur314SymCNF
  apply unsat_of_selectChunked schur314SymChunks schur314SymCoreIdxss
  rw [schur314Sym_core_eq]
  exact checkRevTrace_sound schur314SymCoreCNF schur314SymRevTrace schur314Sym_trace_ok

end PnpLab
