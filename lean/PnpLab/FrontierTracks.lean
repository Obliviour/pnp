/-
  PnpLab.FrontierTracks — Constructive Lean 4 Formalization of Frontier Tracks 1, 2, and 5

  Zero-dependency core module (imports only `PnpLab.Basic` and Lean 4 stdlib `Init`;
  zero `sorry`, zero custom axioms, zero `Classical.choice`).

  Contents:
  1. Track 1 (Asymptotic Spectrum & Algebraic Complexity):
     - Exact integer-cleared tripod identity (`tripod_nine_fourths_exact`) and
       metric triangle-perimeter non-negativity (`triangle_perimeter_nonneg`).
     - Submultiplicative tensor-rank power scaling (`rank_submultiplicative_pow`)
       and Strassen depth-k corollary (`strassen_rank_pow_bound`).
  2. Track 2 (Sunflowers, Monotone Circuits & the NOT-Gate Barrier):
     - 3-petal sunflower predicate (`IsSunflower3`) with concrete witness (`sunflower3_witness`).
     - Monotone Boolean circuits (`MonoCircuit`, `evalMono`) and full monotonicity proof
       (`evalMono_monotone`).
     - General Boolean circuits with `not` (`BoolCircuit`, `evalBool`) and formal proof that
       a single `NOT` gate breaks monotonicity (`not_gate_breaks_monotonicity`,
       `not_circuit_no_mono_equiv`).
  3. Track 5 (LP Fractional Relaxation vs. 0/1 ILP Integrality Cliff):
     - Half-scaled LP relaxation (`IsHalfBounded`, `litHalfVal`, `clauseLPSat`, `halfAssign`)
       using pure `Nat` arithmetic (representing `{0, 1/2, 1}` via scaling by `2`).
     - Soundness of LP relaxation (`lp_relaxation_sound`): every 0/1 SAT solution is LP-feasible.
     - Universal midpoint satisfaction (`half_assign_satisfies_every_3clause`) and the
       complete 8-clause 3-SAT integrality cliff (`all8_3sat_unsat_but_lp_feasible`).
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Track 1: Asymptotic Spectrum Tripod & Submultiplicative Tensor Rank -/

/-- Integer-cleared arithmetic sanity check for the ratio `6 / (8/3) = 9/4`
    (cleared to integers as `4 * (3 * 6) = 9 * 8`). Note: this verifies the rational
    arithmetic identity only, NOT OpenAI's non-Euclidean CAT(0) tripod theorem. -/
theorem tripod_nine_fourths_exact :
    let armLen : Nat := 1
    let tipDist : Nat := armLen + armLen
    let perimeter : Nat := tipDist + tipDist + tipDist
    perimeter = 6 ∧ 4 * (3 * perimeter) = 9 * 8 := by
  decide

private theorem int_nonneg_of_double_nonneg : ∀ x : Int, 0 ≤ x + x → 0 ≤ x
  | .ofNat n, _ => Int.ofNat_nonneg n
  | .negSucc _, h => by cases h

private theorem int_nonneg_of_tri (x y z : Int)
    (h₁ : x ≤ y + z) (h₂ : y ≤ z + x) : 0 ≤ z := by
  have hsum : x + y ≤ (y + z) + (z + x) := Int.add_le_add h₁ h₂
  have hrearr : (y + z) + (z + x) = (x + y) + (z + z) := by
    rw [Int.add_comm z x, Int.add_assoc, Int.add_left_comm z x z, ← Int.add_assoc, Int.add_comm y x]
  rw [hrearr] at hsum
  have h0 : (x + y) + 0 ≤ (x + y) + (z + z) := by
    rw [Int.add_zero]
    exact hsum
  exact int_nonneg_of_double_nonneg z (Int.le_of_add_le_add_left h0)

/-- Metric triangle-perimeter non-negativity over `Int`: any three integer edge lengths
    satisfying the triangle inequalities are individually non-negative and have
    non-negative perimeter `a + b + c ≥ 0`. -/
theorem triangle_perimeter_nonneg (a b c : Int)
    (hab : c ≤ a + b) (hbc : a ≤ b + c) (hca : b ≤ c + a) :
    0 ≤ a ∧ 0 ≤ b ∧ 0 ≤ c ∧ 0 ≤ a + b + c := by
  have ha : 0 ≤ a := int_nonneg_of_tri b c a hca hab
  have hb : 0 ≤ b := int_nonneg_of_tri c a b hab hbc
  have hc : 0 ≤ c := int_nonneg_of_tri a b c hbc hca
  exact ⟨ha, hb, hc, Int.add_nonneg (Int.add_nonneg ha hb) hc⟩

/-- Submultiplicative power scaling (the algebraic engine behind Strassen's exponent
    `ω = inf log_n R(<n,n,n>)`): if `R 1 ≤ 1` and `R (a * b) ≤ R a * R b` for all `a, b`,
    then `R (n ^ k) ≤ (R n) ^ k` for every `k : Nat`. -/
theorem rank_submultiplicative_pow (R : Nat → Nat)
    (hOne : R 1 ≤ 1)
    (hSub : ∀ a b : Nat, R (a * b) ≤ R a * R b)
    (n : Nat) : ∀ k : Nat, R (n ^ k) ≤ (R n) ^ k
  | 0 => by
    simpa only [Nat.pow_zero] using hOne
  | k + 1 => by
    have ih := rank_submultiplicative_pow R hOne hSub n k
    calc
      R (n ^ (k + 1)) = R (n ^ k * n) := by rw [Nat.pow_succ]
      _ ≤ R (n ^ k) * R n := hSub (n ^ k) n
      _ ≤ (R n) ^ k * R n := Nat.mul_le_mul_right (R n) ih
      _ = (R n) ^ (k + 1) := by rw [Nat.pow_succ]

/-- Strassen recursion corollary: any submultiplicative rank function with `R 1 ≤ 1`
    and `R 2 ≤ 7` scales as `R (2 ^ k) ≤ 7 ^ k` at every recursive blocking depth `k`. -/
theorem strassen_rank_pow_bound (R : Nat → Nat)
    (hOne : R 1 ≤ 1) (hTwo : R 2 ≤ 7)
    (hSub : ∀ a b : Nat, R (a * b) ≤ R a * R b) (k : Nat) :
    R (2 ^ k) ≤ 7 ^ k :=
  Nat.le_trans (rank_submultiplicative_pow R hOne hSub 2 k) (Nat.pow_le_pow_left hTwo k)

/-! ### Track 2: Sunflowers & Monotone Formula Trees vs. NOT-Gate Escape -/

/-- A 3-petal sunflower `(A, B, C)` with common kernel `core`:
    1. The three sets `A`, `B`, `C` are pairwise distinct as sets (each pair differs on at
       least one element, ruling out degenerate duplicate lists like `[0], [0], [0]`).
    2. Every element of `core` lies in all three sets `A`, `B`, `C`.
    3. Every element lying in any pairwise intersection (`A ∩ B`, `A ∩ C`, `B ∩ C`)
       belongs to `core` (so petals outside `core` are pairwise disjoint). -/
def IsSunflower3 (A B C core : List Nat) : Prop :=
  ((∃ x ∈ A, x ∉ B) ∨ (∃ x ∈ B, x ∉ A)) ∧
  ((∃ x ∈ A, x ∉ C) ∨ (∃ x ∈ C, x ∉ A)) ∧
  ((∃ x ∈ B, x ∉ C) ∨ (∃ x ∈ C, x ∉ B)) ∧
  (∀ x ∈ core, x ∈ A ∧ x ∈ B ∧ x ∈ C) ∧
  (∀ x ∈ A, x ∈ B → x ∈ core) ∧
  (∀ x ∈ A, x ∈ C → x ∈ core) ∧
  (∀ x ∈ B, x ∈ C → x ∈ core)

/-- Concrete 3-petal sunflower witness: `[0, 1]`, `[0, 2]`, `[0, 3]` are pairwise distinct
    sets sharing the unique kernel `[0]` with pairwise disjoint petals `[1]`, `[2]`, `[3]`. -/
theorem sunflower3_witness : IsSunflower3 [0, 1] [0, 2] [0, 3] [0] := by
  unfold IsSunflower3
  decide

/-- Monotone Boolean formula tree (fan-out-1; `const`, `var`, `and`, `or`; NO `not` gate).
    Note: this models fan-out-1 monotone formulas (not arbitrary fan-out monotone DAG circuits),
    which compute the exact same class of monotone Boolean functions. -/
inductive MonoCircuit (n : Nat) : Type
  | const (b : Bool) : MonoCircuit n
  | var (i : Fin n) : MonoCircuit n
  | and (c₁ c₂ : MonoCircuit n) : MonoCircuit n
  | or (c₁ c₂ : MonoCircuit n) : MonoCircuit n

/-- Evaluate a monotone Boolean formula tree on a truth assignment `a : Assignment n`. -/
def evalMono {n : Nat} (a : Assignment n) : MonoCircuit n → Bool
  | .const b => b
  | .var i => a i
  | .and c₁ c₂ => evalMono a c₁ && evalMono a c₂
  | .or c₁ c₂ => evalMono a c₁ || evalMono a c₂

/-- Pointwise Boolean ordering `a ≤ b`: every input switch set `true` in `a`
    is also `true` in `b`. -/
def LeAssign {n : Nat} (a b : Fin n → Bool) : Prop :=
  ∀ i : Fin n, a i = true → b i = true

/-- Monotonicity theorem: for every monotone formula `c` and all assignments `a ≤ b`,
    turning more input switches ON can never turn the output OFF. -/
theorem evalMono_monotone {n : Nat} (c : MonoCircuit n)
    {a b : Fin n → Bool} (hle : LeAssign a b) :
    evalMono a c = true → evalMono b c = true := by
  induction c with
  | const _ =>
    intro h
    exact h
  | var i =>
    intro h
    exact hle i h
  | and _ _ ih₁ ih₂ =>
    intro h
    simp only [evalMono, Bool.and_eq_true] at h ⊢
    exact ⟨ih₁ h.1, ih₂ h.2⟩
  | or _ _ ih₁ ih₂ =>
    intro h
    simp only [evalMono, Bool.or_eq_true] at h ⊢
    cases h with
    | inl h₁ => exact Or.inl (ih₁ h₁)
    | inr h₂ => exact Or.inr (ih₂ h₂)

/-- General Boolean formula tree extending `MonoCircuit` with a `not` gate. -/
inductive BoolCircuit (n : Nat) : Type
  | const (b : Bool) : BoolCircuit n
  | var (i : Fin n) : BoolCircuit n
  | not (c : BoolCircuit n) : BoolCircuit n
  | and (c₁ c₂ : BoolCircuit n) : BoolCircuit n
  | or (c₁ c₂ : BoolCircuit n) : BoolCircuit n

/-- Evaluate a general Boolean formula tree on a truth assignment `a : Assignment n`. -/
def evalBool {n : Nat} (a : Assignment n) : BoolCircuit n → Bool
  | .const b => b
  | .var i => a i
  | .not c => !(evalBool a c)
  | .and c₁ c₂ => evalBool a c₁ && evalBool a c₂
  | .or c₁ c₂ => evalBool a c₁ || evalBool a c₂

/-- A single `NOT` gate breaks monotonicity: `a = (false) ≤ b = (true)` yet
    `!(a 0) = true` while `!(b 0) = false`. Illustrates why non-monotone formulas compute
    functions outside the monotone class (note: the deeper barrier separating Razborov's
    1985 monotone CLIQUE bound from general `P ≠ NP` is non-monotone cancellation / PRFs,
    formalized by Razborov–Rudich 1997, not merely non-monotonicity of `¬x`). -/
theorem not_gate_breaks_monotonicity :
    ∃ a b : Fin 1 → Bool, LeAssign a b ∧ ((!(a 0)) = true) ∧ ((!(b 0)) = false) := by
  refine ⟨fun _ => false, fun _ => true, ?_, rfl, rfl⟩
  intro _ h
  cases h

/-- Corollary: no `MonoCircuit 1` can compute the single-gate circuit `BoolCircuit.not (.var 0)`. -/
theorem not_circuit_no_mono_equiv :
    ¬ ∃ m : MonoCircuit 1, ∀ a : Fin 1 → Bool,
      evalMono a m = evalBool a (.not (.var 0)) := by
  rintro ⟨m, hm⟩
  rcases not_gate_breaks_monotonicity with ⟨a, b, hle, ha, hb⟩
  have hma : evalMono a m = true := by
    rw [hm a]
    exact ha
  have hmb : evalMono b m = true := evalMono_monotone m hle hma
  rw [hm b] at hmb
  simp only [evalBool] at hmb
  rw [hb] at hmb
  cases hmb

/-! ### Track 5: LP Fractional Relaxation vs. 0/1 ILP Integrality Gap -/

/-- Bounds predicate for integer-scaled fractional assignments `x : Fin n → Nat`,
    where `x i ∈ {0, 1, 2}` represents the rational coordinate `x i / 2 ∈ {0, 1/2, 1}`. -/
def IsHalfBounded {n : Nat} (x : Fin n → Nat) : Prop :=
  ∀ i : Fin n, x i ≤ 2

/-- Scaled literal value `2 · val(l)` under a half-scaled LP assignment `x`:
    positive literal `(i, true)` evaluates to `x i`; negated literal `(i, false)` evaluates to `2 - x i`. -/
def litHalfVal {n : Nat} (x : Fin n → Nat) (l : Lit n) : Nat :=
  if l.2 then x l.1 else 2 - x l.1

/-- Linear-programming clause relaxation (scaled by `2`):
    `(c.map (litHalfVal x)).sum ≥ 2` encodes the LP constraint `∑_{l ∈ c} val(l) ≥ 1`. -/
def clauseLPSat {n : Nat} (x : Fin n → Nat) (c : Clause n) : Prop :=
  (c.map (litHalfVal x)).sum ≥ 2

/-- The uniform fractional midpoint `x_i = 1/2` for all `i : Fin n` (scaled by `2` as `1`). -/
def halfAssign {n : Nat} : Fin n → Nat :=
  fun _ => 1

/-- The midpoint `halfAssign` satisfies the `[0, 1]` box bounds (`0 ≤ 1 ≤ 2`). -/
theorem halfAssign_isHalfBounded {n : Nat} : IsHalfBounded (halfAssign : Fin n → Nat) := by
  intro _
  unfold halfAssign
  decide

/-- Under `halfAssign`, every literal evaluates to `1` (`1/2` before scaling) regardless of sign. -/
theorem litHalfVal_halfAssign {n : Nat} (l : Lit n) :
    litHalfVal (halfAssign : Fin n → Nat) l = 1 := by
  unfold litHalfVal halfAssign
  cases l.2 <;> rfl

/-- Every 3-literal clause is satisfied by the LP midpoint `halfAssign` (`1 + 1 + 1 = 3 ≥ 2`). -/
theorem half_assign_satisfies_every_3clause {n : Nat} (l₁ l₂ l₃ : Lit n) :
    clauseLPSat halfAssign [l₁, l₂, l₃] := by
  unfold clauseLPSat
  simp [litHalfVal_halfAssign]

/-- Embed a 0/1 Boolean assignment into the half-scaled LP box `{0, 2}` (`{0, 1}` unscaled). -/
def boolToHalf {n : Nat} (a : Assignment n) : Fin n → Nat :=
  fun i => if a i then 2 else 0

theorem boolToHalf_isHalfBounded {n : Nat} (a : Assignment n) :
    IsHalfBounded (boolToHalf a) := by
  intro i
  unfold boolToHalf
  cases a i <;> decide

private theorem litHalfVal_boolToHalf_eq_two {n : Nat} (a : Assignment n) (l : Lit n)
    (h : a l.1 = l.2) : litHalfVal (boolToHalf a) l = 2 := by
  unfold litHalfVal boolToHalf
  cases hl : l.2 <;> simp [h, hl]

private theorem le_sum_of_mem {α : Type} (f : α → Nat) :
    ∀ {xs : List α} {y : α}, y ∈ xs → f y ≤ (xs.map f).sum
  | [], _, h => by cases h
  | x :: xs, y, h => by
    simp only [List.map_cons, List.sum_cons]
    cases h with
    | head => exact Nat.le_add_right _ _
    | tail _ htail =>
      exact Nat.le_trans (le_sum_of_mem f htail) (Nat.le_add_left _ _)

/-- Soundness of the LP relaxation: every 0/1 satisfiable CNF formula admits a bounded
    LP-feasible point (via `boolToHalf`), confirming that `clauseLPSat` genuinely relaxes SAT. -/
theorem lp_relaxation_sound {n : Nat} {φ : CNF n} (hSat : Satisfiable φ) :
    ∃ x : Fin n → Nat, IsHalfBounded x ∧ ∀ c ∈ φ, clauseLPSat x c := by
  rcases hSat with ⟨a, ha⟩
  refine ⟨boolToHalf a, boolToHalf_isHalfBounded a, ?_⟩
  intro c hc
  rcases ha c hc with ⟨l, hl, hsat⟩
  unfold clauseLPSat
  have hval : litHalfVal (boolToHalf a) l = 2 := litHalfVal_boolToHalf_eq_two a l hsat
  have hle : litHalfVal (boolToHalf a) l ≤ (c.map (litHalfVal (boolToHalf a))).sum :=
    le_sum_of_mem (litHalfVal (boolToHalf a)) hl
  rw [hval] at hle
  exact hle

/-- Complete 3-variable 8-clause 3-SAT formula covering all `2^3 = 8` sign combinations
    of `(x₀, x₁, x₂)`: every 0/1 truth assignment falsifies its complementary clause. -/
def all8CNF : CNF 3 :=
  [ [(0, false), (1, false), (2, false)],
    [(0, false), (1, false), (2, true)],
    [(0, false), (1, true),  (2, false)],
    [(0, false), (1, true),  (2, true)],
    [(0, true),  (1, false), (2, false)],
    [(0, true),  (1, false), (2, true)],
    [(0, true),  (1, true),  (2, false)],
    [(0, true),  (1, true),  (2, true)] ]

/-- `all8CNF` is a valid duplicate-free 3-CNF formula. -/
theorem all8CNF_is_3cnf : IsKCNF 3 all8CNF := by
  unfold IsKCNF all8CNF
  decide

private theorem sign_clause_mem_all8 (b₀ b₁ b₂ : Bool) :
    [(0, b₀), (1, b₁), (2, b₂)] ∈ all8CNF := by
  cases b₀ <;> cases b₁ <;> cases b₂ <;> decide

private theorem all8CNF_unsat : ¬ Satisfiable all8CNF := by
  rintro ⟨a, ha⟩
  have hmem : [(0, !(a 0)), (1, !(a 1)), (2, !(a 2))] ∈ all8CNF :=
    sign_clause_mem_all8 (!(a 0)) (!(a 1)) (!(a 2))
  rcases ha _ hmem with ⟨l, hl, hsat⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl | rfl | rfl
  · cases h : a 0 <;> simp [h] at hsat
  · cases h : a 1 <;> simp [h] at hsat
  · cases h : a 2 <;> simp [h] at hsat

/-- The P (LP) vs. NP-Complete (0/1 ILP / 3-SAT) integrality cliff:
    `all8CNF` has NO 0/1 satisfying assignment (`¬ Satisfiable all8CNF`), YET
    the fractional midpoint `halfAssign` (`x_i = 1/2`) satisfies every LP clause inequality. -/
theorem all8_3sat_unsat_but_lp_feasible :
    ¬ Satisfiable all8CNF ∧
    IsHalfBounded (halfAssign : Fin 3 → Nat) ∧
    ∀ c ∈ all8CNF, clauseLPSat halfAssign c := by
  refine ⟨all8CNF_unsat, halfAssign_isHalfBounded, ?_⟩
  intro c hc
  simp only [all8CNF, List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    exact half_assign_satisfies_every_3clause _ _ _

end PnpLab
