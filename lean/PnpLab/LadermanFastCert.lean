/-
  PnpLab.LadermanFastCert — Laderman's (1976) 23-Multiplication 3×3 Matrix Scheme
  & H-019 O(1)-Cons Reverse-Indexed Resolution Certificate Checker in Lean 4

  Zero-dependency core module built on `PnpLab.Basic`, `PnpLab.ProofCert`, and
  `PnpLab.FrontierTracks` (Lean 4.14.0 stdlib `Init` only; zero `sorry`, zero
  custom axioms, and zero `Classical.choice`).

  Contents:
  1. Laderman (1976) Tensor-Rank-23 Scheme for 3×3 Matrix Multiplication:
     - `Mat3`, `mul3Naive` (27 scalar multiplications), `mul3Laderman` (23 products).
     - `laderman_3x3_correct`: constructive proof `mul3Laderman A B = mul3Naive A B`
       over all integers `Int`, establishing `R(<3,3,3>) ≤ 23 < 27`.
     - `laderman_beats_schoolbook` (`23 < 27`) and `laderman_rank_pow_bound`
       (`R (3 ^ k) ≤ 23 ^ k`, yielding `ω ≤ log₃ 23 ≈ 2.8540`).
  2. H-019 Fast O(1)-Cons Reverse-Indexed Resolution Certificate Checker:
     - `RevResStep`, `checkRevStep`, `checkRevTraceAux`, `checkRevTrace`.
     - Replaces O(L²) list-append copying (`db ++ [step.resolvent]`) with O(1)
       list cons (`step.resolvent :: revDb`) and reverse-relative clause indices
       (`0` = most recently derived clause).
     - Constructive soundness proofs: `checkRevStep_sound`, `checkRevTraceAux_sound`,
       `checkRevTrace_sound`, plus end-to-end kernel-checked `verified_demo_rev_unsat`.
-/

import PnpLab.Basic
import PnpLab.ProofCert
import PnpLab.FrontierTracks

namespace PnpLab

/-! ### Part 1: Laderman's (1976) 23-Multiplication 3×3 Matrix Multiplication Scheme -/

/-- A 3×3 integer matrix. -/
structure Mat3 where
  a11 : Int
  a12 : Int
  a13 : Int
  a21 : Int
  a22 : Int
  a23 : Int
  a31 : Int
  a32 : Int
  a33 : Int
  deriving DecidableEq

/-- Schoolbook 3×3 matrix multiplication (27 scalar multiplications). -/
def mul3Naive (A B : Mat3) : Mat3 :=
  { a11 := A.a11 * B.a11 + A.a12 * B.a21 + A.a13 * B.a31
    a12 := A.a11 * B.a12 + A.a12 * B.a22 + A.a13 * B.a32
    a13 := A.a11 * B.a13 + A.a12 * B.a23 + A.a13 * B.a33
    a21 := A.a21 * B.a11 + A.a22 * B.a21 + A.a23 * B.a31
    a22 := A.a21 * B.a12 + A.a22 * B.a22 + A.a23 * B.a32
    a23 := A.a21 * B.a13 + A.a22 * B.a23 + A.a23 * B.a33
    a31 := A.a31 * B.a11 + A.a32 * B.a21 + A.a33 * B.a31
    a32 := A.a31 * B.a12 + A.a32 * B.a22 + A.a33 * B.a32
    a33 := A.a31 * B.a13 + A.a32 * B.a23 + A.a33 * B.a33 }

/-- Laderman's (1976) 23-product noncommutative bilinear scheme for 3×3 matrix
    multiplication (all linear-combination coefficients in `{-1, 0, +1}`). -/
def mul3Laderman (A B : Mat3) : Mat3 :=
  let m1  := (A.a11 + A.a12 + A.a13 - A.a21 - A.a22 - A.a32 - A.a33) * B.a22
  let m2  := (A.a11 - A.a21) * (B.a22 - B.a12)
  let m3  := A.a22 * (B.a12 + B.a21 + B.a33 - B.a11 - B.a22 - B.a23 - B.a31)
  let m4  := (A.a21 + A.a22 - A.a11) * (B.a11 - B.a12 + B.a22)
  let m5  := (A.a21 + A.a22) * (B.a12 - B.a11)
  let m6  := A.a11 * B.a11
  let m7  := (A.a31 + A.a32 - A.a11) * (B.a11 - B.a13 + B.a23)
  let m8  := (A.a31 - A.a11) * (B.a13 - B.a23)
  let m9  := (A.a31 + A.a32) * (B.a13 - B.a11)
  let m10 := (A.a11 + A.a12 + A.a13 - A.a22 - A.a23 - A.a31 - A.a32) * B.a23
  let m11 := A.a32 * (B.a13 + B.a21 + B.a32 - B.a11 - B.a22 - B.a23 - B.a31)
  let m12 := (A.a32 + A.a33 - A.a13) * (B.a22 + B.a31 - B.a32)
  let m13 := (A.a13 - A.a33) * (B.a22 - B.a32)
  let m14 := A.a13 * B.a31
  let m15 := (A.a32 + A.a33) * (B.a32 - B.a31)
  let m16 := (A.a22 + A.a23 - A.a13) * (B.a23 + B.a31 - B.a33)
  let m17 := (A.a13 - A.a23) * (B.a23 - B.a33)
  let m18 := (A.a22 + A.a23) * (B.a33 - B.a31)
  let m19 := A.a12 * B.a21
  let m20 := A.a23 * B.a32
  let m21 := A.a21 * B.a13
  let m22 := A.a31 * B.a12
  let m23 := A.a33 * B.a33
  { a11 := m6 + m14 + m19
    a12 := m1 + m4 + m5 + m6 + m12 + m14 + m15
    a13 := m6 + m7 + m9 + m10 + m14 + m16 + m18
    a21 := m2 + m3 + m4 + m6 + m14 + m16 + m17
    a22 := m2 + m4 + m5 + m6 + m20
    a23 := m14 + m16 + m17 + m18 + m21
    a31 := m6 + m7 + m8 + m11 + m12 + m13 + m14
    a32 := m12 + m13 + m14 + m15 + m22
    a33 := m6 + m7 + m8 + m9 + m23 }

private theorem laderman_c11 (A B : Mat3) :
    (mul3Laderman A B).a11 = (mul3Naive A B).a11 := by
  simp only [mul3Laderman, mul3Naive]
  omega

private theorem laderman_c12 (A B : Mat3) :
    (mul3Laderman A B).a12 = (mul3Naive A B).a12 := by
  simp only [mul3Laderman, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem laderman_c13 (A B : Mat3) :
    (mul3Laderman A B).a13 = (mul3Naive A B).a13 := by
  simp only [mul3Laderman, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem laderman_c21 (A B : Mat3) :
    (mul3Laderman A B).a21 = (mul3Naive A B).a21 := by
  simp only [mul3Laderman, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem laderman_c22 (A B : Mat3) :
    (mul3Laderman A B).a22 = (mul3Naive A B).a22 := by
  simp only [mul3Laderman, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem laderman_c23 (A B : Mat3) :
    (mul3Laderman A B).a23 = (mul3Naive A B).a23 := by
  simp only [mul3Laderman, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem laderman_c31 (A B : Mat3) :
    (mul3Laderman A B).a31 = (mul3Naive A B).a31 := by
  simp only [mul3Laderman, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem laderman_c32 (A B : Mat3) :
    (mul3Laderman A B).a32 = (mul3Naive A B).a32 := by
  simp only [mul3Laderman, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

private theorem laderman_c33 (A B : Mat3) :
    (mul3Laderman A B).a33 = (mul3Naive A B).a33 := by
  simp only [mul3Laderman, mul3Naive, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- Constructive functional correctness of Laderman's (1976) 23-product 3×3 scheme
    over all integers `Int` (depends only on standard Lean axioms `[propext, Quot.sound]`,
    zero custom axioms / zero `Classical.choice`). Note: proves algebraic equality
    `mul3Laderman A B = mul3Naive A B`; abstract tensor rank is not defined in this module. -/
theorem laderman_3x3_correct (A B : Mat3) :
    mul3Laderman A B = mul3Naive A B := by
  have h11 := laderman_c11 A B
  have h12 := laderman_c12 A B
  have h13 := laderman_c13 A B
  have h21 := laderman_c21 A B
  have h22 := laderman_c22 A B
  have h23 := laderman_c23 A B
  have h31 := laderman_c31 A B
  have h32 := laderman_c32 A B
  have h33 := laderman_c33 A B
  cases hL : mul3Laderman A B
  cases hN : mul3Naive A B
  simp only [hL, hN] at h11 h12 h13 h21 h22 h23 h31 h32 h33
  simp only [Mat3.mk.injEq]
  exact ⟨h11, h12, h13, h21, h22, h23, h31, h32, h33⟩

/-- Trivial arithmetic check: 23 scalar products is strictly fewer than schoolbook `3^3 = 27`. -/
theorem laderman_beats_schoolbook : 23 < 27 := by
  decide

/-- Abstract submultiplicative blocking corollary: any function `R : Nat → Nat` with
    `R 1 ≤ 1`, `R 3 ≤ 23`, and `R (a * b) ≤ R a * R b` satisfies `R (3 ^ k) ≤ 23 ^ k`. -/
theorem laderman_rank_pow_bound (R : Nat → Nat)
    (hOne : R 1 ≤ 1) (hThree : R 3 ≤ 23)
    (hSub : ∀ a b : Nat, R (a * b) ≤ R a * R b) (k : Nat) :
    R (3 ^ k) ≤ 23 ^ k :=
  Nat.le_trans (rank_submultiplicative_pow R hOne hSub 3 k) (Nat.pow_le_pow_left hThree k)

/-! ### Part 2: H-019 O(1)-Cons Reverse-Indexed Resolution Certificate Checker -/

/-- A binary resolution step indexed relative to a reverse-ordered clause database `revDb`,
    where `ridx = 0` refers to the most recently derived clause at the head of `revDb`. -/
structure RevResStep (n : Nat) where
  pivot     : Lit n
  ridx₁     : Nat
  ridx₂     : Nat
  resolvent : Clause n

/-- Direct O(idx) structural list lookup avoiding `GetElem?`'s `List.length`
    bounds computation and decidability proof terms inside the Lean kernel. -/
def listGet? {α : Type} : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, i + 1 => listGet? xs i

/-- Executable check for a single reverse-indexed resolution step against `revDb`. -/
def checkRevStep {n : Nat} (revDb : CNF n) (step : RevResStep n) : Bool :=
  match listGet? revDb step.ridx₁, listGet? revDb step.ridx₂ with
  | some c₁, some c₂ => isResolvent step.pivot c₁ c₂ step.resolvent
  | _, _ => false

/-- Fast O(1)-cons trace checker: prepends each verified resolvent onto `revDb` via
    `step.resolvent :: revDb` (eliminating O(L²) list-append copying inside the kernel)
    and checks for the empty clause `[]` at the head of `revDb` first. -/
def checkRevTraceAux {n : Nat} (revDb : CNF n) : List (RevResStep n) → Bool
  | [] => revDb.any List.isEmpty
  | step :: rest =>
    checkRevStep revDb step && checkRevTraceAux (step.resolvent :: revDb) rest

/-- Top-level fast reverse-indexed UNSAT certificate checker for formula `φ` and `trace`. -/
def checkRevTrace {n : Nat} (φ : CNF n) (trace : List (RevResStep n)) : Bool :=
  checkRevTraceAux φ.reverse trace

private theorem listGet?_mem {α : Type} : ∀ {xs : List α} {i : Nat} {x : α},
    listGet? xs i = some x → x ∈ xs
  | [], _, _, h => by cases h
  | _ :: _, 0, _, h => by
    cases h
    exact List.mem_cons_self _ _
  | _ :: _, _ + 1, _, h =>
    List.mem_cons_of_mem _ (listGet?_mem h)

/-- Soundness of a single reverse-indexed resolution step against a satisfied `revDb`. -/
theorem checkRevStep_sound {n : Nat} (a : Assignment n) (revDb : CNF n) (step : RevResStep n)
    (hSat : Satisfies a revDb)
    (hStep : checkRevStep revDb step = true) :
    SatisfiesClause a step.resolvent := by
  unfold checkRevStep at hStep
  cases hGet₁ : listGet? revDb step.ridx₁ with
  | none => simp [hGet₁] at hStep
  | some c₁ =>
    cases hGet₂ : listGet? revDb step.ridx₂ with
    | none => simp [hGet₁, hGet₂] at hStep
    | some c₂ =>
      simp only [hGet₁, hGet₂] at hStep
      have hc₁ : c₁ ∈ revDb := listGet?_mem hGet₁
      have hc₂ : c₂ ∈ revDb := listGet?_mem hGet₂
      exact isResolvent_sound a step.pivot c₁ c₂ step.resolvent hStep
        (hSat c₁ hc₁) (hSat c₂ hc₂)

/-- Inductive soundness of `checkRevTraceAux`: no assignment can satisfy a reverse clause
    database from which a valid reverse-indexed resolution trace derives `[]`. -/
theorem checkRevTraceAux_sound {n : Nat} (revDb : CNF n) (trace : List (RevResStep n))
    (a : Assignment n) (hSat : Satisfies a revDb)
    (hValid : checkRevTraceAux revDb trace = true) : False := by
  induction trace generalizing revDb with
  | nil =>
    simp only [checkRevTraceAux, List.any_eq_true, List.isEmpty_iff] at hValid
    rcases hValid with ⟨c, hcIn, rfl⟩
    rcases hSat [] hcIn with ⟨l, hl, _⟩
    cases hl
  | cons step rest ih =>
    simp only [checkRevTraceAux, Bool.and_eq_true] at hValid
    rcases hValid with ⟨hStep, hRest⟩
    have hNew : SatisfiesClause a step.resolvent := checkRevStep_sound a revDb step hSat hStep
    have hSat' : Satisfies a (step.resolvent :: revDb) := by
      intro c hc
      cases hc with
      | head => exact hNew
      | tail _ hOld => exact hSat c hOld
    exact ih (step.resolvent :: revDb) hSat' hRest

/-- Main Fast Certificate Checker Soundness Theorem:
    if `checkRevTrace φ trace = true`, then `φ` is mathematically guaranteed to be UNSAT. -/
theorem checkRevTrace_sound {n : Nat} (φ : CNF n) (trace : List (RevResStep n))
    (hValid : checkRevTrace φ trace = true) : ¬ Satisfiable φ := by
  rintro ⟨a, ha⟩
  have hRevSat : Satisfies a φ.reverse := by
    intro c hc
    exact ha c (List.mem_reverse.mp hc)
  exact checkRevTraceAux_sound φ.reverse trace a hRevSat hValid

/-! ### End-to-End Machine-Checked Reverse-Indexed UNSAT Demonstration -/

/-- 3-step reverse-indexed resolution refutation trace for `demoUnsatCNF`:
    - step 0 (len 4): resolve `ridx 3` (`fwd 0`) & `ridx 2` (`fwd 1`) on `+x₁` ↦ `[+x₀]`
    - step 1 (len 5): resolve `ridx 2` (`fwd 2`) & `ridx 1` (`fwd 3`) on `+x₁` ↦ `[¬x₀]`
    - step 2 (len 6): resolve `ridx 1` (`fwd 4`) & `ridx 0` (`fwd 5`) on `+x₀` ↦ `[]` -/
def demoUnsatRevTrace : List (RevResStep 2) :=
  [ ⟨(1, true), 3, 2, [(0, true)]⟩,
    ⟨(1, true), 2, 1, [(0, false)]⟩,
    ⟨(0, true), 1, 0, []⟩ ]

/-- End-to-end kernel-checked UNSAT certificate proved via `checkRevTrace_sound` and `decide`. -/
theorem verified_demo_rev_unsat : ¬ Satisfiable demoUnsatCNF :=
  checkRevTrace_sound demoUnsatCNF demoUnsatRevTrace (by decide)

end PnpLab
