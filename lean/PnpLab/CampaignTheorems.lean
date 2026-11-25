/-
  PnpLab.CampaignTheorems — Wave 10 Grand Finale: 10 Constructive Lean 4.14.0
  Formalizations of Our Core Campaign Discoveries (H-113 through H-122)

  Zero-dependency core module built strictly on `PnpLab.Basic`, `PnpLab.Resolution`,
  `PnpLab.ProofCert`, `PnpLab.Algebraic`, and `PnpLab.LadermanFastCert`
  (Lean 4.14.0 stdlib `Init` only; ZERO `sorry`, ZERO custom `axiom`, ZERO
  `native_decide`, ZERO `Classical.choice`, `autoImplicit := false`).

  Contents (10 Hypotheses, 20 Exported Constructive Theorems):
  - H-113 (`comm2_fast5_correct`): Constructive verification of Wave 6 (`H-082`)
    5-multiplication `{-1, 0, +1}` 2×2 matrix commutator `[A, B] = AB - BA`.
  - H-114 (`quat_fast9_correct`): Constructive verification of Wave 8 (`H-101`)
    newly discovered 9-multiplication `{-1, 0, +1}` integer Hamilton quaternion product.
  - H-115 (`connected150_3x3_correct`): Constructive verification of Wave 8 (`H-098`)
    newly discovered `nnz = 150, deg_Z = 8` Laderman-beating connected rank-23 3×3 scheme.
  - H-116 (`xorAddEq_sound`, `xorDeriv_sound`, `unsat_of_xorDeriv_contradiction`):
    Constructive general soundness of `Res(⊕)` / GF(2) linear-combination refutations
    (Wave 3 `H-048` & Wave 5 `H-063`).
  - H-117 (`impPath_sound`, `unsat_of_dual_imp_cycle`):
    Constructive general soundness of 2-SAT implication graphs & contradictory SCC cycles
    (CS-02 & Wave 4 `H-055`).
  - H-118 (`williams_split_ov_iff_sat`):
    Constructive general soundness of Williams's (2005) `k-SAT → Orthogonal Vectors (OV)`
    split-and-list reduction (Wave 8 `H-093`).
  - H-119 (`frobenius_mod2_vanishes`, `frobenius_mod3_vanishes`, `frobenius2_nonzero_mod3`,
    `frobenius_mod2_mod3_and_sep`):
    Constructive universal proof of characteristic-2 & characteristic-3 Frobenius
    polynomial collapse plus characteristic-3 separation witness (Wave 6 `H-078`).
  - H-120 (`addLinIneq_sound`, `scaleLinIneq_sound`, `linDeriv_sound`,
    `unsat_of_linIneq_contradiction`):
    Constructive general soundness of zero-float integer linear-combination Cutting Planes
    (Wave 3 `H-043` & Wave 5 `H-072`).
  - H-121 (`gt4_unsat`, `schur2_5_unsat`):
    Live Lean 4.14.0 kernel certification of Stålmarck `GT_4` (20 steps) and
    `Schur(2, 5)` (18 steps) via `checkRevTrace_sound` + `by decide`.
  - H-122 (`php3_rev_unsat`):
    Live Lean 4.14.0 kernel certification of `PHP_3` (12 vars, 22 clauses, 40 steps)
    via `checkRevTrace_sound` + `by decide`.
-/

import PnpLab.Basic
import PnpLab.Resolution
import PnpLab.ProofCert
import PnpLab.Algebraic
import PnpLab.LadermanFastCert

namespace PnpLab

/-! ### H-113: Wave 6 (`H-082`) 5-Multiplication 2×2 Matrix Commutator `[A, B] = AB - BA` -/

/-- Schoolbook 2×2 matrix commutator `[A, B] = AB - BA` (16 scalar multiplications). -/
def comm2Naive (A B : Mat2) : Mat2 :=
  let ab := mul2Naive A B
  let ba := mul2Naive B A
  { a11 := ab.a11 - ba.a11
    a12 := ab.a12 - ba.a12
    a21 := ab.a21 - ba.a21
    a22 := ab.a22 - ba.a22 }

/-- Exact minimal 5-multiplication `{-1, 0, +1}` integer scheme for the 2×2 commutator
    `[A, B] = AB - BA` autonomously discovered in Wave 6 (`H-082`, `nnz = 32`). -/
def comm2Fast5 (A B : Mat2) : Mat2 :=
  let m1 := (A.a12 + A.a21) * (B.a11 + B.a21 - B.a12 - B.a22)
  let m2 := (A.a11 + A.a21 - A.a22) * B.a21
  let m3 := (A.a11 - A.a12 - A.a22) * B.a12
  let m4 := A.a12 * (B.a11 - B.a12 - B.a22)
  let m5 := A.a21 * (B.a11 + B.a21 - B.a22)
  { a11 := m1 - m4 - m5
    a12 := m3 - m4
    a21 := m5 - m2
    a22 := m4 + m5 - m1 }

/-- H-113: Constructive functional correctness of our Wave 6 (`H-082`) 5-product 2×2
    commutator scheme for ALL integer 2×2 matrices `A, B : Mat2`. -/
theorem comm2_fast5_correct (A B : Mat2) :
    comm2Fast5 A B = comm2Naive A B := by
  cases A with
  | mk a11 a12 a21 a22 =>
    cases B with
    | mk b11 b12 b21 b22 =>
      simp only [comm2Fast5, comm2Naive, mul2Naive, Mat2.mk.injEq]
      refine ⟨?_, ?_, ?_, ?_⟩
      · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
        rw [Int.mul_comm b11 a11, Int.mul_comm b12 a21]
        omega
      · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
        rw [Int.mul_comm b11 a12, Int.mul_comm b12 a22]
        omega
      · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
        rw [Int.mul_comm b21 a11, Int.mul_comm b22 a21]
        omega
      · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
        rw [Int.mul_comm b21 a12, Int.mul_comm b22 a22]
        omega

/-! ### H-114: Wave 8 (`H-101`) 9-Multiplication `{-1, 0, +1}` Integer Hamilton Quaternions -/

/-- An integer Hamilton quaternion `w + x·i + y·j + z·k`. -/
structure Quat where
  w : Int
  x : Int
  y : Int
  z : Int
  deriving DecidableEq

/-- Schoolbook Hamilton quaternion multiplication (16 scalar multiplications). -/
def mulQuatNaive (p q : Quat) : Quat :=
  { w := p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z
    x := p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y
    y := p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x
    z := p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w }

/-- Exact rank-9 `{-1, 0, +1}` integer Hamilton quaternion product (`nnz = 58`)
    autonomously discovered in Wave 8 (`H-101`, lifting 1 of 80 distinct rank-9 `F_2`
    schemes via mod-4 Gaussian lifting directly to exact `Z`). -/
def mulQuatFast9 (p q : Quat) : Quat :=
  let m1 := p.w * q.y
  let m2 := (p.x - p.y - p.z) * (q.w - q.x - q.z)
  let m3 := (p.x - p.z) * q.z
  let m4 := (p.w + p.x + p.z) * (q.x - q.y - q.z)
  let m5 := p.z * (q.x - q.z)
  let m6 := (p.w + p.x + p.z - p.y) * q.x
  let m7 := (p.w - p.y) * (q.w + q.x + q.y)
  let m8 := p.z * (q.w - q.x - q.y - q.z)
  let m9 := p.y * q.w
  { w := m5 + m7 + m9 - m1 - m6
    x := m2 + m3 + m6 + m8 + m9 - m5
    y := m1 + m5 + m9 - m3
    z := m5 + m6 + m8 - m1 - m3 - m4 }

private theorem quat_fast9_w (p q : Quat) :
    (mulQuatFast9 p q).w = (mulQuatNaive p q).w := by
  simp only [mulQuatFast9, mulQuatNaive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem quat_fast9_x (p q : Quat) :
    (mulQuatFast9 p q).x = (mulQuatNaive p q).x := by
  simp only [mulQuatFast9, mulQuatNaive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem quat_fast9_y (p q : Quat) :
    (mulQuatFast9 p q).y = (mulQuatNaive p q).y := by
  simp only [mulQuatFast9, mulQuatNaive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem quat_fast9_z (p q : Quat) :
    (mulQuatFast9 p q).z = (mulQuatNaive p q).z := by
  simp only [mulQuatFast9, mulQuatNaive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- H-114: Constructive functional correctness of our Wave 8 (`H-101`) newly discovered
    9-multiplication `{-1, 0, +1}` integer Hamilton quaternion product for ALL `p, q : Quat`. -/
theorem quat_fast9_correct (p q : Quat) :
    mulQuatFast9 p q = mulQuatNaive p q := by
  have hw := quat_fast9_w p q
  have hx := quat_fast9_x p q
  have hy := quat_fast9_y p q
  have hz := quat_fast9_z p q
  cases hF : mulQuatFast9 p q
  cases hN : mulQuatNaive p q
  simp only [hF, hN] at hw hx hy hz
  simp only [Quat.mk.injEq]
  exact ⟨hw, hx, hy, hz⟩

/-! ### H-115: Wave 8 (`H-098`) `nnz = 150, deg_Z = 8` Connected Rank-23 3×3 Scheme -/

/-- Exact rank-23 `{-1, 0, +1}` integer 3×3 matrix multiplication scheme with
    `nnz = 150` (strictly beating Laderman's `nnz = 153`) and flip-graph degree
    `deg_Z = 8`, discovered in Wave 8 (`H-098`). -/
def mul3Connected150 (A B : Mat3) : Mat3 :=
  let m1  := (A.a13 + A.a33 - A.a32) * (B.a22 + B.a31 + B.a32)
  let m2  := (-A.a23) * (-B.a32)
  let m3  := A.a22 * B.a22
  let m4  := (A.a11 + A.a33 - A.a32) * (B.a12 + B.a23 - B.a13)
  let m5  := (A.a31 + A.a32) * B.a11
  let m6  := (A.a13 + A.a33) * (B.a22 + B.a32)
  let m7  := A.a21 * (B.a11 - B.a13)
  let m8  := A.a22 * (B.a21 + B.a31 - B.a23 - B.a33)
  let m9  := (A.a13 + A.a22 - A.a23) * (B.a23 + B.a33 - B.a31)
  let m10 := (A.a32 - A.a33) * (B.a12 + B.a23 + B.a31 + B.a32 - B.a13)
  let m11 := (A.a13 + A.a31 + A.a32 - A.a21 - A.a23) * (B.a23 + B.a33)
  let m12 := A.a21 * B.a12
  let m13 := A.a11 * (B.a13 - B.a23)
  let m14 := A.a13 * B.a31
  let m15 := A.a12 * B.a21
  let m16 := (A.a22 - A.a23) * (B.a31 - B.a33)
  let m17 := A.a32 * (B.a11 - B.a21 - B.a22 - B.a31 - B.a32)
  let m18 := (A.a21 - A.a31 - A.a32) * (B.a11 - B.a23 - B.a33)
  let m19 := (A.a12 + A.a32 - A.a13 - A.a33) * B.a22
  let m20 := (A.a21 + A.a33 - A.a31 - A.a32) * (B.a12 + B.a23 + B.a33 - B.a13)
  let m21 := (A.a11 + A.a12 + A.a23 - A.a13 - A.a22) * B.a23
  let m22 := (-A.a11) * (-B.a11)
  let m23 := (A.a11 + A.a31) * B.a12
  { a11 := m14 + m15 + m22
    a12 := m1 + m4 + m10 + m13 + m19 - m14
    a13 := m9 + m13 + m14 + m16 + m21
    a21 := m5 + m8 + m9 + m14 + m18 - m11
    a22 := m2 + m3 + m12
    a23 := m5 + m9 + m14 + m16 + m18 - m7 - m11
    a31 := m1 + m5 - m6 - m14 - m17
    a32 := m6 + m14 + m23 - m1 - m4 - m10 - m13
    a33 := m5 + m18 + m20 + m23 - m4 - m7 - m12 - m13 }

private theorem connected150_c11 (A B : Mat3) :
    (mul3Connected150 A B).a11 = (mul3Naive A B).a11 := by
  simp only [mul3Connected150, mul3Naive, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem connected150_c12 (A B : Mat3) :
    (mul3Connected150 A B).a12 = (mul3Naive A B).a12 := by
  simp only [mul3Connected150, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected150_c13 (A B : Mat3) :
    (mul3Connected150 A B).a13 = (mul3Naive A B).a13 := by
  simp only [mul3Connected150, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected150_c21 (A B : Mat3) :
    (mul3Connected150 A B).a21 = (mul3Naive A B).a21 := by
  simp only [mul3Connected150, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected150_c22 (A B : Mat3) :
    (mul3Connected150 A B).a22 = (mul3Naive A B).a22 := by
  simp only [mul3Connected150, mul3Naive, Int.neg_mul, Int.mul_neg, Int.neg_neg]
  omega

private theorem connected150_c23 (A B : Mat3) :
    (mul3Connected150 A B).a23 = (mul3Naive A B).a23 := by
  simp only [mul3Connected150, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected150_c31 (A B : Mat3) :
    (mul3Connected150 A B).a31 = (mul3Naive A B).a31 := by
  simp only [mul3Connected150, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected150_c32 (A B : Mat3) :
    (mul3Connected150 A B).a32 = (mul3Naive A B).a32 := by
  simp only [mul3Connected150, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem connected150_c33 (A B : Mat3) :
    (mul3Connected150 A B).a33 = (mul3Naive A B).a33 := by
  simp only [mul3Connected150, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- H-115: Constructive functional correctness of our Wave 8 (`H-098`) Laderman-beating
    `nnz = 150, deg_Z = 8` connected rank-23 3×3 scheme for ALL integer 3×3 matrices. -/
theorem connected150_3x3_correct (A B : Mat3) :
    mul3Connected150 A B = mul3Naive A B := by
  have h11 := connected150_c11 A B
  have h12 := connected150_c12 A B
  have h13 := connected150_c13 A B
  have h21 := connected150_c21 A B
  have h22 := connected150_c22 A B
  have h23 := connected150_c23 A B
  have h31 := connected150_c31 A B
  have h32 := connected150_c32 A B
  have h33 := connected150_c33 A B
  cases hC : mul3Connected150 A B
  cases hN : mul3Naive A B
  simp only [hC, hN] at h11 h12 h13 h21 h22 h23 h31 h32 h33
  simp only [Mat3.mk.injEq]
  exact ⟨h11, h12, h13, h21, h22, h23, h31, h32, h33⟩

/-! ### H-116: `Res(⊕)` / GF(2) Linear-Combination Refutation Soundness (Wave 3 `H-048`, Wave 5 `H-063`) -/

/-- A GF(2) linear parity equation `⊕_{v ∈ vars} x_v = rhs`. -/
structure XorEq (n : Nat) where
  vars : List (Fin n)
  rhs  : Bool
  deriving DecidableEq

/-- Evaluate the XOR parity of a list of variables under Boolean assignment `a`. -/
def evalXorVars {n : Nat} (a : Assignment n) : List (Fin n) → Bool
  | [] => false
  | v :: vs => xor (a v) (evalXorVars a vs)

/-- Decidable satisfaction of a single GF(2) parity equation `e` under `a`. -/
def evalXorEq {n : Nat} (a : Assignment n) (e : XorEq n) : Bool :=
  evalXorVars a e.vars == e.rhs

/-- Propositional satisfaction of a system of GF(2) parity equations under `a`. -/
def SatXorSys {n : Nat} (a : Assignment n) (sys : List (XorEq n)) : Prop :=
  ∀ e ∈ sys, evalXorEq a e = true

/-- Add two GF(2) linear equations by concatenating variable lists and XORing right-hand sides. -/
def xorAddEq {n : Nat} (e₁ e₂ : XorEq n) : XorEq n :=
  ⟨e₁.vars ++ e₂.vars, xor e₁.rhs e₂.rhs⟩

/-- Inductive GF(2) linear-combination derivation calculus (`init`, `add`, and `cancel`
    for GF(2) self-cancellation `x ⊕ x = 0`). -/
inductive XorDeriv {n : Nat} (sys : List (XorEq n)) : XorEq n → Prop
  | init {e : XorEq n} (hMem : e ∈ sys) : XorDeriv sys e
  | add {e₁ e₂ : XorEq n} (h₁ : XorDeriv sys e₁) (h₂ : XorDeriv sys e₂) :
      XorDeriv sys (xorAddEq e₁ e₂)
  | cancel {pre mid post : List (Fin n)} {v : Fin n} {rhs : Bool}
      (h : XorDeriv sys ⟨pre ++ v :: mid ++ v :: post, rhs⟩) :
      XorDeriv sys ⟨pre ++ mid ++ post, rhs⟩

private theorem bool_xor_assoc (x y z : Bool) : xor (xor x y) z = xor x (xor y z) := by
  cases x <;> cases y <;> cases z <;> rfl

private theorem bool_xor_false_left (x : Bool) : xor false x = x := by
  cases x <;> rfl

private theorem evalXorVars_append {n : Nat} (a : Assignment n) (xs ys : List (Fin n)) :
    evalXorVars a (xs ++ ys) = xor (evalXorVars a xs) (evalXorVars a ys) := by
  induction xs with
  | nil =>
    simp only [List.nil_append, evalXorVars, bool_xor_false_left]
  | cons v vs ih =>
    change xor (a v) (evalXorVars a (vs ++ ys)) = xor (xor (a v) (evalXorVars a vs)) (evalXorVars a ys)
    rw [ih, bool_xor_assoc]

private theorem evalXorVars_cancel {n : Nat} (a : Assignment n)
    (pre mid post : List (Fin n)) (v : Fin n) :
    evalXorVars a (pre ++ v :: mid ++ v :: post) = evalXorVars a (pre ++ mid ++ post) := by
  rw [evalXorVars_append]
  simp only [evalXorVars, evalXorVars_append]
  cases evalXorVars a pre <;> cases a v <;> cases evalXorVars a mid <;>
    cases evalXorVars a post <;> rfl

/-- H-116 (Part 1): Soundness of adding two GF(2) linear parity equations. -/
theorem xorAddEq_sound {n : Nat} (a : Assignment n) (e₁ e₂ : XorEq n)
    (h₁ : evalXorEq a e₁ = true) (h₂ : evalXorEq a e₂ = true) :
    evalXorEq a (xorAddEq e₁ e₂) = true := by
  unfold evalXorEq at h₁ h₂ ⊢
  simp only [beq_iff_eq] at h₁ h₂ ⊢
  unfold xorAddEq
  simp only [evalXorVars_append, h₁, h₂]

/-- H-116 (Part 2): Inductive soundness of arbitrary `XorDeriv` GF(2) derivations. -/
theorem xorDeriv_sound {n : Nat} {sys : List (XorEq n)} {e : XorEq n}
    (hDeriv : XorDeriv sys e) (a : Assignment n) (hSat : SatXorSys a sys) :
    evalXorEq a e = true := by
  induction hDeriv with
  | init hMem =>
    exact hSat _ hMem
  | add _ _ ih₁ ih₂ =>
    exact xorAddEq_sound a _ _ ih₁ ih₂
  | cancel _ ih =>
    unfold evalXorEq at ih ⊢
    simp only [beq_iff_eq] at ih ⊢
    rw [← evalXorVars_cancel a _ _ _ _]
    exact ih

/-- H-116 (Part 3): Universal UNSAT certificate theorem for GF(2) / `Res(⊕)`:
    deriving the empty contradiction `0 = 1` (`⟨[], true⟩`) certifies that NO Boolean
    assignment satisfies `sys`, universally for ALL `n` and ALL `sys`. -/
theorem unsat_of_xorDeriv_contradiction {n : Nat} {sys : List (XorEq n)}
    (hContra : XorDeriv sys ⟨[], true⟩) :
    ¬ ∃ a : Assignment n, SatXorSys a sys := by
  rintro ⟨a, ha⟩
  have hEval := xorDeriv_sound hContra a ha
  unfold evalXorEq evalXorVars at hEval
  cases hEval

/-! ### H-117: 2-SAT Implication Graph & Contradictory SCC Cycle Soundness (CS-02, Wave 4 `H-055`) -/

/-- A directed implication edge `u → v` encoded by a 2-SAT binary clause `(¬u ∨ v)` or `(v ∨ ¬u)`. -/
def ImpEdge {n : Nat} (φ : CNF n) (u v : Lit n) : Prop :=
  [negLit u, v] ∈ φ ∨ [v, negLit u] ∈ φ

/-- Directed reachability `u →* v` in the 2-SAT implication graph of `φ`. -/
inductive ImpPath {n : Nat} (φ : CNF n) : Lit n → Lit n → Prop
  | refl (u : Lit n) : ImpPath φ u u
  | step {u v w : Lit n} (hEdge : ImpEdge φ u v) (hRest : ImpPath φ v w) : ImpPath φ u w

private theorem impEdge_sound {n : Nat} {φ : CNF n} {a : Assignment n} {u v : Lit n}
    (hSat : Satisfies a φ) (hEdge : ImpEdge φ u v) (hu : a u.1 = u.2) :
    a v.1 = v.2 := by
  rcases hEdge with hMem | hMem
  · rcases hSat [negLit u, v] hMem with ⟨l, hl, hEq⟩
    cases hl with
    | head =>
      exact False.elim (negLit_conflict a u hu hEq)
    | tail _ hl' =>
      cases hl' with
      | head => exact hEq
      | tail _ hNil => cases hNil
  · rcases hSat [v, negLit u] hMem with ⟨l, hl, hEq⟩
    cases hl with
    | head => exact hEq
    | tail _ hl' =>
      cases hl' with
      | head => exact False.elim (negLit_conflict a u hu hEq)
      | tail _ hNil => cases hNil

/-- H-117 (Part 1): Soundness of implication paths in a 2-SAT implication graph:
    if `a` satisfies `φ`, `u →* v`, and `a` satisfies `u`, then `a` MUST satisfy `v`. -/
theorem impPath_sound {n : Nat} {φ : CNF n} {a : Assignment n} {u v : Lit n}
    (hSat : Satisfies a φ) (hPath : ImpPath φ u v) (hu : a u.1 = u.2) :
    a v.1 = v.2 := by
  induction hPath with
  | refl _ => exact hu
  | step hEdge _ ih =>
    exact ih (impEdge_sound hSat hEdge hu)

/-- H-117 (Part 2): Universal soundness of Tarjan/Aspvall-Plass-Tarjan 2-SAT SCC refutation:
    if a literal `l` and its negation `negLit l` lie in the same strongly connected component
    (`l →* ¬l` and `¬l →* l`), then `φ` is UNSAT (`¬ Satisfiable φ`). -/
theorem unsat_of_dual_imp_cycle {n : Nat} {φ : CNF n} {l : Lit n}
    (hFwd : ImpPath φ l (negLit l)) (hBwd : ImpPath φ (negLit l) l) :
    ¬ Satisfiable φ := by
  rintro ⟨a, ha⟩
  cases hVal : a l.1 <;> cases hPol : l.2
  · have hPos : a l.1 = l.2 := by rw [hVal, hPol]
    have hNeg := impPath_sound ha hFwd hPos
    exact negLit_conflict a l hPos hNeg
  · have hNeg : a (negLit l).1 = (negLit l).2 := by
      unfold negLit; simp [hVal, hPol]
    have hPos := impPath_sound ha hBwd hNeg
    exact negLit_conflict a l hPos hNeg
  · have hNeg : a (negLit l).1 = (negLit l).2 := by
      unfold negLit; simp [hVal, hPol]
    have hPos := impPath_sound ha hBwd hNeg
    exact negLit_conflict a l hPos hNeg
  · have hPos : a l.1 = l.2 := by rw [hVal, hPol]
    have hNeg := impPath_sound ha hFwd hPos
    exact negLit_conflict a l hPos hNeg

/-! ### H-118: Williams's (2005) `k-SAT → Orthogonal Vectors (OV)` Split-and-List Soundness (Wave 8 `H-093`) -/

/-- Combine a left-half assignment `aL` (`n₁` vars) and right-half assignment `aR` (`n₂` vars)
    into a full assignment on `n₁ + n₂` variables. -/
def combineAssign {n₁ n₂ : Nat} (aL : Assignment n₁) (aR : Assignment n₂) :
    Assignment (n₁ + n₂) :=
  fun i =>
    if h : i.val < n₁ then
      aL ⟨i.val, h⟩
    else
      aR ⟨i.val - n₁, by omega⟩

/-- True iff literal `l` belongs to the left half (`< n₁`) and is satisfied by `aL`. -/
def litSatisfiedLeft {n₁ n₂ : Nat} (aL : Assignment n₁) (l : Lit (n₁ + n₂)) : Bool :=
  if h : l.1.val < n₁ then
    aL ⟨l.1.val, h⟩ == l.2
  else
    false

/-- True iff literal `l` belongs to the right half (`≥ n₁`) and is satisfied by `aR`. -/
def litSatisfiedRight {n₁ n₂ : Nat} (aR : Assignment n₂) (l : Lit (n₁ + n₂)) : Bool :=
  if _ : l.1.val < n₁ then
    false
  else
    aR ⟨l.1.val - n₁, by omega⟩ == l.2

/-- Williams OV left-half indicator coordinate for clause `c`:
    `true` (`1`) iff NO left-half literal in `c` is satisfied by `aL`. -/
def clauseLeftFails {n₁ n₂ : Nat} (aL : Assignment n₁) (c : Clause (n₁ + n₂)) : Bool :=
  !(c.any (litSatisfiedLeft aL))

/-- Williams OV right-half indicator coordinate for clause `c`:
    `true` (`1`) iff NO right-half literal in `c` is satisfied by `aR`. -/
def clauseRightFails {n₁ n₂ : Nat} (aR : Assignment n₂) (c : Clause (n₁ + n₂)) : Bool :=
  !(c.any (litSatisfiedRight aR))

private theorem evalLit_combineAssign {n₁ n₂ : Nat}
    (aL : Assignment n₁) (aR : Assignment n₂) (l : Lit (n₁ + n₂)) :
    evalLit (combineAssign aL aR) l = (litSatisfiedLeft aL l || litSatisfiedRight aR l) := by
  unfold evalLit combineAssign litSatisfiedLeft litSatisfiedRight
  split
  · simp
  · simp

private theorem evalClause_combineAssign {n₁ n₂ : Nat}
    (aL : Assignment n₁) (aR : Assignment n₂) (c : Clause (n₁ + n₂)) :
    evalClause (combineAssign aL aR) c =
      (c.any (litSatisfiedLeft aL) || c.any (litSatisfiedRight aR)) := by
  unfold evalClause
  induction c with
  | nil => rfl
  | cons l ls ih =>
    simp only [List.any_cons, evalLit_combineAssign, ih]
    cases litSatisfiedLeft aL l <;> cases litSatisfiedRight aR l <;>
      cases ls.any (litSatisfiedLeft aL) <;> cases ls.any (litSatisfiedRight aR) <;> rfl

/-- H-118: Constructive universal soundness of Williams's (2005) `k-SAT → OV`
    split-and-list reduction: the combined assignment `combineAssign aL aR` satisfies
    every clause in `φ` if and only if the binary failure vectors `u(aL)` and `v(aR)`
    are orthogonal on every clause coordinate (`(clauseLeftFails aL c && clauseRightFails aR c) = false`). -/
theorem williams_split_ov_iff_sat {n₁ n₂ : Nat}
    (φ : CNF (n₁ + n₂)) (aL : Assignment n₁) (aR : Assignment n₂) :
    Satisfies (combineAssign aL aR) φ ↔
      ∀ c ∈ φ, (clauseLeftFails aL c && clauseRightFails aR c) = false := by
  constructor
  · intro hSat c hc
    have hEval : evalClause (combineAssign aL aR) c = true :=
      (evalClause_eq_true (combineAssign aL aR) c).mpr (hSat c hc)
    rw [evalClause_combineAssign] at hEval
    unfold clauseLeftFails clauseRightFails
    cases hL : c.any (litSatisfiedLeft aL) <;> cases hR : c.any (litSatisfiedRight aR)
    · simp [hL, hR] at hEval
    · rfl
    · rfl
    · rfl
  · intro hOrth c hc
    have hCoord := hOrth c hc
    unfold clauseLeftFails clauseRightFails at hCoord
    apply (evalClause_eq_true (combineAssign aL aR) c).mp
    rw [evalClause_combineAssign]
    cases hL : c.any (litSatisfiedLeft aL) <;> cases hR : c.any (litSatisfiedRight aR)
    · simp [hL, hR] at hCoord
    · rfl
    · rfl
    · rfl

/-! ### H-119: Frobenius Characteristic-2 & Characteristic-3 Collapse + Char-3 Separation (Wave 6 `H-078`) -/

/-- H-119 (Part 1): Over `F_2`, the nonzero degree-2 polynomial `x² - x` vanishes identically
    on every integer `x`, collapsing polynomial identity testing (PIT) over `GF(2)`. -/
theorem frobenius_mod2_vanishes (x : Int) :
    (x * x - x) % 2 = 0 := by
  have hx : x % 2 = 0 ∨ x % 2 = 1 := by omega
  have hSub : (x * x - x) % 2 = ((x * x) % 2 - x % 2) % 2 := Int.sub_emod (x * x) x 2
  have hMul : (x * x) % 2 = (x % 2 * (x % 2)) % 2 := Int.mul_emod x x 2
  rcases hx with hx | hx <;> simp [hSub, hMul, hx]

/-- H-119 (Part 2): Over `F_3`, the degree-3 Frobenius polynomial `x³ - x` vanishes identically
    on every integer `x`. -/
theorem frobenius_mod3_vanishes (x : Int) :
    (x * x * x - x) % 3 = 0 := by
  have hx : x % 3 = 0 ∨ x % 3 = 1 ∨ x % 3 = 2 := by omega
  have hSub : (x * x * x - x) % 3 = ((x * x * x) % 3 - x % 3) % 3 :=
    Int.sub_emod (x * x * x) x 3
  have hMul₂ : (x * x * x) % 3 = ((x * x) % 3 * (x % 3)) % 3 :=
    Int.mul_emod (x * x) x 3
  have hMul₁ : (x * x) % 3 = (x % 3 * (x % 3)) % 3 := Int.mul_emod x x 3
  rcases hx with hx | hx | hx <;> simp [hSub, hMul₂, hMul₁, hx]

/-- H-119 (Part 3): Separation witness over `F_3`: `x = 2` gives `2² - 2 = 2 ≢ 0 (mod 3)`,
    escaping the characteristic-2 Frobenius collapse. -/
theorem frobenius2_nonzero_mod3 :
    ∃ x : Int, (x * x - x) % 3 ≠ 0 :=
  ⟨2, by decide⟩

/-- H-119 (Combined): Universal characteristic-2 & characteristic-3 Frobenius collapse
    paired with the characteristic-3 separation witness. -/
theorem frobenius_mod2_mod3_and_sep :
    (∀ x : Int, (x * x - x) % 2 = 0) ∧
    (∀ x : Int, (x * x * x - x) % 3 = 0) ∧
    (∃ x : Int, (x * x - x) % 3 ≠ 0) :=
  ⟨frobenius_mod2_vanishes, frobenius_mod3_vanishes, frobenius2_nonzero_mod3⟩

/-! ### H-120: Zero-Float Integer Linear-Combination Cutting Planes Soundness (Wave 3 `H-043`, Wave 5 `H-072`) -/

/-- A linear pseudo-Boolean inequality `∑ (c_i · x_i) ≥ rhs` over `0/1` variables `x_i`. -/
structure LinIneq (n : Nat) where
  terms : List (Int × Fin n)
  rhs   : Int
  deriving DecidableEq

/-- Embed Boolean switch values into exact integers `{0, 1}`. -/
def boolToInt (b : Bool) : Int :=
  if b then 1 else 0

/-- Evaluate the integer linear form `∑ c_i · x_i` under Boolean assignment `a`. -/
def evalLinTerms {n : Nat} (a : Assignment n) : List (Int × Fin n) → Int
  | [] => 0
  | (c, i) :: rest => c * boolToInt (a i) + evalLinTerms a rest

/-- Evaluate the left-hand side of `ineq` under Boolean assignment `a`. -/
def evalLin {n : Nat} (a : Assignment n) (ineq : LinIneq n) : Int :=
  evalLinTerms a ineq.terms

/-- Satisfaction of a single linear inequality under Boolean assignment `a`. -/
def SatLin {n : Nat} (a : Assignment n) (ineq : LinIneq n) : Prop :=
  evalLin a ineq ≥ ineq.rhs

/-- Satisfaction of a system of linear inequalities under Boolean assignment `a`. -/
def SatLinSys {n : Nat} (a : Assignment n) (sys : List (LinIneq n)) : Prop :=
  ∀ ineq ∈ sys, SatLin a ineq

/-- Add two integer linear inequalities (`e₁ + e₂`). -/
def addLinIneq {n : Nat} (e₁ e₂ : LinIneq n) : LinIneq n :=
  ⟨e₁.terms ++ e₂.terms, e₁.rhs + e₂.rhs⟩

/-- Multiply an integer linear inequality by a non-negative integer scalar `k : Nat`. -/
def scaleLinIneq {n : Nat} (k : Nat) (e : LinIneq n) : LinIneq n :=
  ⟨e.terms.map (fun t => ((k : Int) * t.1, t.2)), (k : Int) * e.rhs⟩

/-- Inductive zero-float integer linear-combination Cutting Planes calculus
    (`init`, `add`, non-negative `scale`, and opposite-coefficient `cancel`). -/
inductive LinDeriv {n : Nat} (sys : List (LinIneq n)) : LinIneq n → Prop
  | init {e : LinIneq n} (hMem : e ∈ sys) : LinDeriv sys e
  | add {e₁ e₂ : LinIneq n} (h₁ : LinDeriv sys e₁) (h₂ : LinDeriv sys e₂) :
      LinDeriv sys (addLinIneq e₁ e₂)
  | scale (k : Nat) {e : LinIneq n} (h : LinDeriv sys e) :
      LinDeriv sys (scaleLinIneq k e)
  | cancel {pre mid post : List (Int × Fin n)} {c₁ c₂ : Int} {v : Fin n} {rhs : Int}
      (hZero : c₁ + c₂ = 0)
      (h : LinDeriv sys ⟨pre ++ (c₁, v) :: mid ++ (c₂, v) :: post, rhs⟩) :
      LinDeriv sys ⟨pre ++ mid ++ post, rhs⟩

private theorem evalLinTerms_append {n : Nat} (a : Assignment n)
    (xs ys : List (Int × Fin n)) :
    evalLinTerms a (xs ++ ys) = evalLinTerms a xs + evalLinTerms a ys := by
  induction xs with
  | nil =>
    simp only [List.nil_append, evalLinTerms]
    omega
  | cons t ts ih =>
    rcases t with ⟨c, i⟩
    change c * boolToInt (a i) + evalLinTerms a (ts ++ ys) =
      (c * boolToInt (a i) + evalLinTerms a ts) + evalLinTerms a ys
    rw [ih]
    omega

private theorem evalLinTerms_scale {n : Nat} (a : Assignment n)
    (k : Int) (xs : List (Int × Fin n)) :
    evalLinTerms a (xs.map (fun t => (k * t.1, t.2))) = k * evalLinTerms a xs := by
  induction xs with
  | nil =>
    simp only [List.map_nil, evalLinTerms, Int.mul_zero]
  | cons t ts ih =>
    rcases t with ⟨c, i⟩
    simp only [List.map_cons, evalLinTerms, ih, Int.mul_add, Int.mul_assoc]

private theorem int_nat_mul_ge (k : Nat) (x y : Int) (h : x ≥ y) :
    (k : Int) * x ≥ (k : Int) * y := by
  induction k with
  | zero =>
    simp
  | succ k ih =>
    have hCast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hCast, Int.add_mul, Int.add_mul, Int.one_mul, Int.one_mul]
    omega

private theorem evalLinTerms_cancel {n : Nat} (a : Assignment n)
    (pre mid post : List (Int × Fin n)) (c₁ c₂ : Int) (v : Fin n)
    (hZero : c₁ + c₂ = 0) :
    evalLinTerms a (pre ++ (c₁, v) :: mid ++ (c₂, v) :: post) =
      evalLinTerms a (pre ++ mid ++ post) := by
  rw [evalLinTerms_append]
  simp only [evalLinTerms, evalLinTerms_append]
  have hPair : c₁ * boolToInt (a v) + c₂ * boolToInt (a v) = 0 := by
    rw [← Int.add_mul, hZero, Int.zero_mul]
  omega

/-- H-120 (Part 1): Soundness of adding two linear pseudo-Boolean inequalities. -/
theorem addLinIneq_sound {n : Nat} (a : Assignment n) (e₁ e₂ : LinIneq n)
    (h₁ : SatLin a e₁) (h₂ : SatLin a e₂) :
    SatLin a (addLinIneq e₁ e₂) := by
  unfold SatLin evalLin at h₁ h₂ ⊢
  unfold addLinIneq
  simp only [evalLinTerms_append]
  omega

/-- H-120 (Part 2): Soundness of scaling a linear inequality by any non-negative integer `k : Nat`. -/
theorem scaleLinIneq_sound {n : Nat} (a : Assignment n) (k : Nat) (e : LinIneq n)
    (h : SatLin a e) :
    SatLin a (scaleLinIneq k e) := by
  unfold SatLin evalLin at h ⊢
  unfold scaleLinIneq
  simp only [evalLinTerms_scale]
  exact int_nat_mul_ge k (evalLinTerms a e.terms) e.rhs h

/-- H-120 (Part 3): Inductive soundness of arbitrary zero-float `LinDeriv` derivations. -/
theorem linDeriv_sound {n : Nat} {sys : List (LinIneq n)} {e : LinIneq n}
    (hDeriv : LinDeriv sys e) (a : Assignment n) (hSat : SatLinSys a sys) :
    SatLin a e := by
  induction hDeriv with
  | init hMem =>
    exact hSat _ hMem
  | add _ _ ih₁ ih₂ =>
    exact addLinIneq_sound a _ _ ih₁ ih₂
  | scale k _ ih =>
    exact scaleLinIneq_sound a k _ ih
  | cancel hZero _ ih =>
    unfold SatLin evalLin at ih ⊢
    rw [← evalLinTerms_cancel a _ _ _ _ _ _ hZero]
    exact ih

/-- H-120 (Part 4): Universal Cutting Planes UNSAT certificate theorem:
    deriving `0 ≥ rhs` (`⟨[], rhs⟩`) with `rhs > 0` certifies that NO Boolean assignment
    satisfies `sys`, universally for ALL `n` and ALL `sys`. -/
theorem unsat_of_linIneq_contradiction {n : Nat} {sys : List (LinIneq n)} {rhs : Int}
    (hDeriv : LinDeriv sys ⟨[], rhs⟩) (hPos : rhs > 0) :
    ¬ ∃ a : Assignment n, SatLinSys a sys := by
  rintro ⟨a, ha⟩
  have hSat := linDeriv_sound hDeriv a ha
  simp only [SatLin, evalLin, evalLinTerms] at hSat
  omega

/-! ### H-121: Live Kernel UNSAT Certification of Stålmarck `GT_4` (20 Steps) & `Schur(2, 5)` (18 Steps) -/

/-- Stålmarck Ordering Principle `GT_4` CNF (12 variables, 40 clauses; Wave 5 `H-064`). -/
def gt4CNF : CNF 12 :=
  [ [(0, false), (3, false)],
    [(0, true), (3, true)],
    [(1, false), (6, false)],
    [(1, true), (6, true)],
    [(2, false), (9, false)],
    [(2, true), (9, true)],
    [(4, false), (7, false)],
    [(4, true), (7, true)],
    [(5, false), (10, false)],
    [(5, true), (10, true)],
    [(8, false), (11, false)],
    [(8, true), (11, true)],
    [(0, false), (4, false), (1, true)],
    [(0, false), (5, false), (2, true)],
    [(1, false), (7, false), (0, true)],
    [(1, false), (8, false), (2, true)],
    [(2, false), (10, false), (0, true)],
    [(2, false), (11, false), (1, true)],
    [(3, false), (1, false), (4, true)],
    [(3, false), (2, false), (5, true)],
    [(4, false), (6, false), (3, true)],
    [(4, false), (8, false), (5, true)],
    [(5, false), (9, false), (3, true)],
    [(5, false), (11, false), (4, true)],
    [(6, false), (0, false), (7, true)],
    [(6, false), (2, false), (8, true)],
    [(7, false), (3, false), (6, true)],
    [(7, false), (5, false), (8, true)],
    [(8, false), (9, false), (6, true)],
    [(8, false), (10, false), (7, true)],
    [(9, false), (0, false), (10, true)],
    [(9, false), (1, false), (11, true)],
    [(10, false), (3, false), (9, true)],
    [(10, false), (4, false), (11, true)],
    [(11, false), (6, false), (9, true)],
    [(11, false), (7, false), (10, true)],
    [(3, true), (6, true), (9, true)],
    [(0, true), (7, true), (10, true)],
    [(1, true), (4, true), (11, true)],
    [(2, true), (5, true), (8, true)] ]

/-- Exact 20-step (`(4³ - 4) / 3 = 20`) reverse-indexed Stålmarck Resolution refutation for `GT_4`. -/
def gt4RevTrace : List (RevResStep 12) :=
  [ ⟨(2, true), 0, 35, [(5, true), (8, true), (9, false)]⟩,
    ⟨(5, true), 0, 18, [(3, true), (8, true), (9, false)]⟩,
    ⟨(8, true), 0, 13, [(3, true), (6, true), (9, false)]⟩,
    ⟨(9, true), 6, 0, [(3, true), (6, true)]⟩,
    ⟨(5, true), 4, 35, [(2, true), (8, true), (10, false)]⟩,
    ⟨(2, true), 0, 28, [(0, true), (8, true), (10, false)]⟩,
    ⟨(8, true), 0, 16, [(0, true), (7, true), (10, false)]⟩,
    ⟨(10, true), 9, 0, [(0, true), (7, true)]⟩,
    ⟨(8, true), 8, 37, [(2, true), (5, true), (11, false)]⟩,
    ⟨(2, true), 0, 31, [(1, true), (5, true), (11, false)]⟩,
    ⟨(5, true), 0, 26, [(1, true), (4, true), (11, false)]⟩,
    ⟨(11, true), 12, 0, [(1, true), (4, true)]⟩,
    ⟨(1, true), 0, 49, [(4, true), (6, false)]⟩,
    ⟨(4, true), 0, 32, [(3, true), (6, false)]⟩,
    ⟨(6, true), 10, 0, [(3, true)]⟩,
    ⟨(4, true), 3, 48, [(1, true), (7, false)]⟩,
    ⟨(1, true), 0, 41, [(0, true), (7, false)]⟩,
    ⟨(7, true), 9, 0, [(0, true)]⟩,
    ⟨(0, true), 0, 57, [(3, false)]⟩,
    ⟨(3, true), 4, 0, []⟩ ]

/-- H-121 (Part 1): Live Lean 4.14.0 kernel-checked UNSAT certification of Stålmarck `GT_4`
    via `checkRevTrace_sound` and `by decide` (20 reverse-indexed steps). -/
theorem gt4_unsat : ¬ Satisfiable gt4CNF :=
  checkRevTrace_sound gt4CNF gt4RevTrace (by decide)

/-- Ramsey / Schur number `Schur(2, 5)` baseline CNF (10 variables, 17 clauses; Path-1).
    Proves that `{1, 2, 3, 4, 5}` cannot be 2-colored without a monochromatic `x + y = z`. -/
def schur25CNF : CNF 10 :=
  [ [(0, true), (1, true)],
    [(2, true), (3, true)],
    [(4, true), (5, true)],
    [(6, true), (7, true)],
    [(8, true), (9, true)],
    [(0, false), (2, false)],
    [(1, false), (3, false)],
    [(0, false), (2, false), (4, false)],
    [(1, false), (3, false), (5, false)],
    [(0, false), (4, false), (6, false)],
    [(1, false), (5, false), (7, false)],
    [(0, false), (6, false), (8, false)],
    [(1, false), (7, false), (9, false)],
    [(2, false), (6, false)],
    [(3, false), (7, false)],
    [(2, false), (4, false), (8, false)],
    [(3, false), (5, false), (9, false)] ]

/-- Exact 18-step reverse-indexed Resolution refutation for `Schur(2, 5)`. -/
def schur25RevTrace : List (RevResStep 10) :=
  [ ⟨(9, true), 12, 0, [(3, false), (5, false), (8, true)]⟩,
    ⟨(8, false), 6, 0, [(0, false), (3, false), (5, false), (6, false)]⟩,
    ⟨(5, true), 16, 0, [(0, false), (3, false), (4, true), (6, false)]⟩,
    ⟨(4, false), 10, 0, [(0, false), (3, false), (6, false)]⟩,
    ⟨(6, true), 17, 0, [(0, false), (3, false), (7, true)]⟩,
    ⟨(7, false), 7, 0, [(0, false), (3, false)]⟩,
    ⟨(3, true), 21, 0, [(0, false), (2, true)]⟩,
    ⟨(2, false), 18, 0, [(0, false)]⟩,
    ⟨(8, true), 20, 9, [(2, false), (4, false), (9, true)]⟩,
    ⟨(9, false), 13, 0, [(1, false), (2, false), (4, false), (7, false)]⟩,
    ⟨(4, true), 24, 0, [(1, false), (2, false), (5, true), (7, false)]⟩,
    ⟨(5, false), 17, 0, [(1, false), (2, false), (7, false)]⟩,
    ⟨(7, true), 25, 0, [(1, false), (2, false), (6, true)]⟩,
    ⟨(6, false), 16, 0, [(1, false), (2, false)]⟩,
    ⟨(2, true), 29, 0, [(1, false), (3, true)]⟩,
    ⟨(3, false), 25, 0, [(1, false)]⟩,
    ⟨(1, true), 32, 0, [(0, true)]⟩,
    ⟨(0, true), 0, 9, []⟩ ]

/-- H-121 (Part 2): Live Lean 4.14.0 kernel-checked UNSAT certification of `Schur(2, 5)`
    via `checkRevTrace_sound` and `by decide` (18 reverse-indexed steps). -/
theorem schur2_5_unsat : ¬ Satisfiable schur25CNF :=
  checkRevTrace_sound schur25CNF schur25RevTrace (by decide)

/-! ### H-122: Live Kernel UNSAT Certification of `PHP_3` (12 Vars, 22 Clauses, 40 Steps) -/

/-- Pigeonhole Principle `PHP_3` CNF (4 pigeons into 3 holes: 12 variables, 22 clauses). -/
def php3CNF : CNF 12 :=
  [ [(0, true), (1, true), (2, true)],
    [(3, true), (4, true), (5, true)],
    [(6, true), (7, true), (8, true)],
    [(9, true), (10, true), (11, true)],
    [(0, false), (3, false)],
    [(0, false), (6, false)],
    [(0, false), (9, false)],
    [(3, false), (6, false)],
    [(3, false), (9, false)],
    [(6, false), (9, false)],
    [(1, false), (4, false)],
    [(1, false), (7, false)],
    [(1, false), (10, false)],
    [(4, false), (7, false)],
    [(4, false), (10, false)],
    [(7, false), (10, false)],
    [(2, false), (5, false)],
    [(2, false), (8, false)],
    [(2, false), (11, false)],
    [(5, false), (8, false)],
    [(5, false), (11, false)],
    [(8, false), (11, false)] ]

/-- Exact 40-step reverse-indexed Resolution refutation for `PHP_3` (`proof_bridge.py`). -/
def php3RevTrace : List (RevResStep 12) :=
  [ ⟨(11, true), 18, 0, [(8, false), (9, true), (10, true)]⟩,
    ⟨(10, false), 8, 0, [(4, false), (8, false), (9, true)]⟩,
    ⟨(8, true), 21, 0, [(4, false), (6, true), (7, true), (9, true)]⟩,
    ⟨(7, false), 11, 0, [(4, false), (6, true), (9, true)]⟩,
    ⟨(11, true), 22, 5, [(5, false), (9, true), (10, true)]⟩,
    ⟨(10, false), 11, 0, [(5, false), (7, false), (9, true)]⟩,
    ⟨(7, true), 25, 0, [(5, false), (6, true), (8, true), (9, true)]⟩,
    ⟨(8, false), 9, 0, [(5, false), (6, true), (9, true)]⟩,
    ⟨(5, true), 28, 0, [(3, true), (4, true), (6, true), (9, true)]⟩,
    ⟨(4, true), 0, 5, [(3, true), (6, true), (9, true)]⟩,
    ⟨(9, false), 25, 0, [(0, false), (3, true), (6, true)]⟩,
    ⟨(6, false), 27, 0, [(0, false), (3, true)]⟩,
    ⟨(3, false), 29, 0, [(0, false)]⟩,
    ⟨(9, false), 26, 12, [(3, false), (8, false), (10, true)]⟩,
    ⟨(8, true), 33, 0, [(3, false), (6, true), (7, true), (10, true)]⟩,
    ⟨(6, false), 29, 0, [(3, false), (7, true), (10, true)]⟩,
    ⟨(9, false), 28, 11, [(5, false), (6, false), (10, true)]⟩,
    ⟨(6, true), 36, 0, [(5, false), (7, true), (8, true), (10, true)]⟩,
    ⟨(8, false), 20, 0, [(5, false), (7, true), (10, true)]⟩,
    ⟨(5, true), 39, 0, [(3, true), (4, true), (7, true), (10, true)]⟩,
    ⟨(3, true), 0, 4, [(4, true), (7, true), (10, true)]⟩,
    ⟨(10, false), 30, 0, [(1, false), (4, true), (7, true)]⟩,
    ⟨(7, false), 32, 0, [(1, false), (4, true)]⟩,
    ⟨(4, false), 34, 0, [(1, false)]⟩,
    ⟨(10, true), 42, 30, [(7, false), (9, true), (11, true)]⟩,
    ⟨(9, false), 38, 0, [(3, false), (7, false), (11, true)]⟩,
    ⟨(7, true), 45, 0, [(3, false), (6, true), (8, true), (11, true)]⟩,
    ⟨(6, false), 41, 0, [(3, false), (8, true), (11, true)]⟩,
    ⟨(10, true), 46, 35, [(4, false), (9, true), (11, true)]⟩,
    ⟨(9, false), 41, 0, [(4, false), (6, false), (11, true)]⟩,
    ⟨(6, true), 49, 0, [(4, false), (7, true), (8, true), (11, true)]⟩,
    ⟨(7, false), 39, 0, [(4, false), (8, true), (11, true)]⟩,
    ⟨(4, true), 52, 0, [(3, true), (5, true), (8, true), (11, true)]⟩,
    ⟨(3, true), 0, 5, [(5, true), (8, true), (11, true)]⟩,
    ⟨(11, false), 37, 0, [(2, false), (5, true), (8, true)]⟩,
    ⟨(8, false), 39, 0, [(2, false), (5, true)]⟩,
    ⟨(5, false), 41, 0, [(2, false)]⟩,
    ⟨(2, true), 58, 0, [(0, true), (1, true)]⟩,
    ⟨(1, true), 0, 14, [(0, true)]⟩,
    ⟨(0, true), 0, 26, []⟩ ]

/-- H-122: Live Lean 4.14.0 kernel-checked UNSAT certification of `PHP_3`
    via `checkRevTrace_sound` and `by decide` (40 reverse-indexed steps). -/
theorem php3_rev_unsat : ¬ Satisfiable php3CNF :=
  checkRevTrace_sound php3CNF php3RevTrace (by decide)

end PnpLab
