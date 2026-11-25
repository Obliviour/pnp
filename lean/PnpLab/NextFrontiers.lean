/-
  PnpLab.NextFrontiers — Constructive Lean 4 Formalization of Next Frontiers #2, #3, and #5

  Zero-dependency core module (imports only `PnpLab.Basic`, `PnpLab.Resolution`,
  `PnpLab.ProofCert`, `PnpLab.FrontierTracks`, and Lean 4 stdlib `Init`;
  zero `sorry`, zero custom axioms, zero `Classical.choice`).

  Contents:
  1. Frontier #2 (Extended Resolution — Tseitin Extension Rule Soundness):
     - Formula lifting (`liftLit`, `liftClause`, `liftCNF`) and assignment extension (`extendAssign`).
     - Tseitin AND-extension (`extAndClauses`) and OR-extension (`extOrClauses`) for fresh
       variable `z = Fin.last n`.
     - Satisfiability preservation (`extAnd_preserves_sat`, `extOr_preserves_sat`) and
       contrapositive UNSAT soundness (`unsat_of_extAnd_unsat`, `unsat_of_extOr_unsat`,
       plus `ProofCert` trace bridges `unsat_of_extAnd_trace`, `unsat_of_extOr_trace`).
  2. Frontier #3 (Mean-Payoff Games — `NP ∩ coNP` Potential Certificate Soundness):
     - Weighted directed edges (`WEdge`), walk weights (`walkWeight`), directed walks
       (`IsWalkFromTo`), and primal/dual potential predicates (`ValidPotential`, `ValidDualPotential`).
     - Telescoping walk bounds (`walk_potential_telescope`, `walk_dual_potential_telescope`).
     - Closed-cycle optimality certificates (`cycle_weight_nonneg_of_potential`,
       `cycle_weight_nonpos_of_dual_potential`).
  3. Frontier #5 (Cutting Planes — Chvátal-Gomory Cut & Tilted-Angle Energy Soundness):
     - General ceiling- and floor-division Chvátal-Gomory cut soundness
       (`cp_ceil_div_sound`, `cp_floor_div_sound`).
     - Two-cut Cutting Planes refutation of `K3` 2-Coloring (`k3_cutting_planes_refutation`).
     - Integer-scaled nonlinear tilted-angle violation energy (`litGapHalf`, `tiltedClauseEnergy3`),
       0/1 vanishing on satisfied clauses (`tiltedClauseEnergy3_boolToHalf_zero_of_sat`),
       midpoint positivity (`tilted_midpoint_energy_pos`), and direct contrast with Track 5's
       LP relaxation (`tilted_midpoint_breaks_lp_illusion`).
-/

import PnpLab.Basic
import PnpLab.Resolution
import PnpLab.ProofCert
import PnpLab.FrontierTracks

namespace PnpLab

/-! ### Frontier #2: Extended Resolution (Tseitin Extension Rule) Soundness -/

/-- Lift a literal from `n` variables into `n + 1` variables, leaving `Fin.last n` fresh. -/
def liftLit {n : Nat} (l : Lit n) : Lit (n + 1) :=
  (⟨l.1.val, Nat.lt_succ_of_lt l.1.isLt⟩, l.2)

/-- Lift every literal in a clause from `n` variables into `n + 1` variables. -/
def liftClause {n : Nat} (c : Clause n) : Clause (n + 1) :=
  c.map liftLit

/-- Lift every clause in a CNF formula from `n` variables into `n + 1` variables. -/
def liftCNF {n : Nat} (φ : CNF n) : CNF (n + 1) :=
  φ.map liftClause

/-- Extend an `n`-variable assignment `a` to `n + 1` variables by assigning `val` to the
    fresh variable `Fin.last n`. -/
def extendAssign {n : Nat} (a : Assignment n) (val : Bool) : Assignment (n + 1) :=
  fun i =>
    if h : i.val < n then
      a ⟨i.val, h⟩
    else
      val

/-- `extendAssign` agrees with `a` on all original variables `i : Fin n`. -/
theorem extendAssign_lt {n : Nat} (a : Assignment n) (val : Bool) (i : Fin n) :
    extendAssign a val ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = a i := by
  unfold extendAssign
  simp [i.isLt]

/-- `extendAssign` assigns `val` to the fresh variable `Fin.last n`. -/
theorem extendAssign_last {n : Nat} (a : Assignment n) (val : Bool) :
    extendAssign a val (Fin.last n) = val := by
  unfold extendAssign Fin.last
  simp [Nat.lt_irrefl]

/-- Tseitin AND-extension clauses defining fresh variable `z = Fin.last n` as `z ↔ a ∧ b`:
    `(¬z ∨ a) ∧ (¬z ∨ b) ∧ (z ∨ ¬a ∨ ¬b)`. -/
def extAndClauses {n : Nat} (a b : Lit n) : CNF (n + 1) :=
  let z : Fin (n + 1) := Fin.last n
  [ [(z, false), liftLit a],
    [(z, false), liftLit b],
    [(z, true), negLit (liftLit a), negLit (liftLit b)] ]

/-- Tseitin OR-extension clauses defining fresh variable `z = Fin.last n` as `z ↔ a ∨ b`:
    `(z ∨ ¬a) ∧ (z ∨ ¬b) ∧ (¬z ∨ a ∨ b)`. -/
def extOrClauses {n : Nat} (a b : Lit n) : CNF (n + 1) :=
  let z : Fin (n + 1) := Fin.last n
  [ [(z, true), negLit (liftLit a)],
    [(z, true), negLit (liftLit b)],
    [(z, false), liftLit a, liftLit b] ]

private theorem evalLit_eq_false_iff {n : Nat} (a : Assignment n) (l : Lit n)
    (h : evalLit a l = false) : a l.1 = !l.2 := by
  unfold evalLit at h
  cases h1 : a l.1 <;> cases h2 : l.2 <;> simp [h1, h2] at h ⊢

private theorem satisfies_liftCNF {n : Nat} {φ : CNF n} {a : Assignment n}
    (ha : Satisfies a φ) (val : Bool) :
    Satisfies (extendAssign a val) (liftCNF φ) := by
  intro c hc
  unfold liftCNF at hc
  rcases List.mem_map.mp hc with ⟨c₀, hc₀, rfl⟩
  rcases ha c₀ hc₀ with ⟨l₀, hl₀, hSat⟩
  refine ⟨liftLit l₀, List.mem_map_of_mem liftLit hl₀, ?_⟩
  unfold liftLit
  simp only
  rw [extendAssign_lt]
  exact hSat

/-- Soundness of the Tseitin AND-extension rule (`z ↔ a ∧ b`):
    every satisfying assignment of `φ` extends to a satisfying assignment of
    `liftCNF φ ++ extAndClauses a b` by setting `z := evalLit a' a && evalLit a' b`. -/
theorem extAnd_preserves_sat {n : Nat} (φ : CNF n) (a b : Lit n)
    (hSat : Satisfiable φ) :
    Satisfiable (liftCNF φ ++ extAndClauses a b) := by
  rcases hSat with ⟨a', ha'⟩
  let val : Bool := evalLit a' a && evalLit a' b
  refine ⟨extendAssign a' val, ?_⟩
  intro c hc
  rcases List.mem_append.mp hc with hOld | hExt
  · exact satisfies_liftCNF ha' val c hOld
  · unfold extAndClauses at hExt
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hExt
    cases haLit : evalLit a' a with
    | false =>
      have hVal : val = false := by simp [val, haLit]
      have hNegA : a' a.1 = !a.2 := evalLit_eq_false_iff a' a haLit
      rcases hExt with rfl | rfl | rfl
      · refine ⟨(Fin.last n, false), by simp, ?_⟩
        simp [extendAssign_last, hVal]
      · refine ⟨(Fin.last n, false), by simp, ?_⟩
        simp [extendAssign_last, hVal]
      · refine ⟨negLit (liftLit a), by simp, ?_⟩
        simp only [negLit, liftLit, extendAssign_lt, hNegA]
    | true =>
      have hPosA : a' a.1 = a.2 := (evalLit_eq_true a' a).mp haLit
      cases hbLit : evalLit a' b with
      | false =>
        have hVal : val = false := by simp [val, haLit, hbLit]
        have hNegB : a' b.1 = !b.2 := evalLit_eq_false_iff a' b hbLit
        rcases hExt with rfl | rfl | rfl
        · refine ⟨(Fin.last n, false), by simp, ?_⟩
          simp [extendAssign_last, hVal]
        · refine ⟨(Fin.last n, false), by simp, ?_⟩
          simp [extendAssign_last, hVal]
        · refine ⟨negLit (liftLit b), by simp, ?_⟩
          simp only [negLit, liftLit, extendAssign_lt, hNegB]
      | true =>
        have hVal : val = true := by simp [val, haLit, hbLit]
        have hPosB : a' b.1 = b.2 := (evalLit_eq_true a' b).mp hbLit
        rcases hExt with rfl | rfl | rfl
        · refine ⟨liftLit a, by simp, ?_⟩
          simp only [liftLit, extendAssign_lt, hPosA]
        · refine ⟨liftLit b, by simp, ?_⟩
          simp only [liftLit, extendAssign_lt, hPosB]
        · refine ⟨(Fin.last n, true), by simp, ?_⟩
          simp [extendAssign_last, hVal]

/-- Soundness of the Tseitin OR-extension rule (`z ↔ a ∨ b`):
    every satisfying assignment of `φ` extends to a satisfying assignment of
    `liftCNF φ ++ extOrClauses a b` by setting `z := evalLit a' a || evalLit a' b`. -/
theorem extOr_preserves_sat {n : Nat} (φ : CNF n) (a b : Lit n)
    (hSat : Satisfiable φ) :
    Satisfiable (liftCNF φ ++ extOrClauses a b) := by
  rcases hSat with ⟨a', ha'⟩
  let val : Bool := evalLit a' a || evalLit a' b
  refine ⟨extendAssign a' val, ?_⟩
  intro c hc
  rcases List.mem_append.mp hc with hOld | hExt
  · exact satisfies_liftCNF ha' val c hOld
  · unfold extOrClauses at hExt
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hExt
    cases haLit : evalLit a' a with
    | true =>
      have hVal : val = true := by simp [val, haLit]
      have hPosA : a' a.1 = a.2 := (evalLit_eq_true a' a).mp haLit
      rcases hExt with rfl | rfl | rfl
      · refine ⟨(Fin.last n, true), by simp, ?_⟩
        simp [extendAssign_last, hVal]
      · refine ⟨(Fin.last n, true), by simp, ?_⟩
        simp [extendAssign_last, hVal]
      · refine ⟨liftLit a, by simp, ?_⟩
        simp only [liftLit, extendAssign_lt, hPosA]
    | false =>
      have hNegA : a' a.1 = !a.2 := evalLit_eq_false_iff a' a haLit
      cases hbLit : evalLit a' b with
      | true =>
        have hVal : val = true := by simp [val, haLit, hbLit]
        have hPosB : a' b.1 = b.2 := (evalLit_eq_true a' b).mp hbLit
        rcases hExt with rfl | rfl | rfl
        · refine ⟨(Fin.last n, true), by simp, ?_⟩
          simp [extendAssign_last, hVal]
        · refine ⟨(Fin.last n, true), by simp, ?_⟩
          simp [extendAssign_last, hVal]
        · refine ⟨liftLit b, by simp, ?_⟩
          simp only [liftLit, extendAssign_lt, hPosB]
      | false =>
        have hVal : val = false := by simp [val, haLit, hbLit]
        have hNegB : a' b.1 = !b.2 := evalLit_eq_false_iff a' b hbLit
        rcases hExt with rfl | rfl | rfl
        · refine ⟨negLit (liftLit a), by simp, ?_⟩
          simp only [negLit, liftLit, extendAssign_lt, hNegA]
        · refine ⟨negLit (liftLit b), by simp, ?_⟩
          simp only [negLit, liftLit, extendAssign_lt, hNegB]
        · refine ⟨(Fin.last n, false), by simp, ?_⟩
          simp [extendAssign_last, hVal]

/-- Contrapositive Extended Resolution soundness (AND-extension):
    if adding Tseitin AND-extension definitions produces an UNSAT formula,
    then the original formula `φ` is guaranteed to be UNSAT. -/
theorem unsat_of_extAnd_unsat {n : Nat} (φ : CNF n) (a b : Lit n)
    (hUnsat : ¬ Satisfiable (liftCNF φ ++ extAndClauses a b)) :
    ¬ Satisfiable φ :=
  fun hSat => hUnsat (extAnd_preserves_sat φ a b hSat)

/-- Contrapositive Extended Resolution soundness (OR-extension):
    if adding Tseitin OR-extension definitions produces an UNSAT formula,
    then the original formula `φ` is guaranteed to be UNSAT. -/
theorem unsat_of_extOr_unsat {n : Nat} (φ : CNF n) (a b : Lit n)
    (hUnsat : ¬ Satisfiable (liftCNF φ ++ extOrClauses a b)) :
    ¬ Satisfiable φ :=
  fun hSat => hUnsat (extOr_preserves_sat φ a b hSat)

/-- Executable Extended Resolution bridge (AND-extension):
    a verified resolution trace deriving `[]` after a Tseitin AND-extension certifies `¬ Satisfiable φ`. -/
theorem unsat_of_extAnd_trace {n : Nat} (φ : CNF n) (a b : Lit n)
    (trace : List (ResStep (n + 1)))
    (hValid : checkTrace (liftCNF φ ++ extAndClauses a b) trace = true) :
    ¬ Satisfiable φ :=
  unsat_of_extAnd_unsat φ a b (checkTrace_sound _ trace hValid)

/-- Executable Extended Resolution bridge (OR-extension):
    a verified resolution trace deriving `[]` after a Tseitin OR-extension certifies `¬ Satisfiable φ`. -/
theorem unsat_of_extOr_trace {n : Nat} (φ : CNF n) (a b : Lit n)
    (trace : List (ResStep (n + 1)))
    (hValid : checkTrace (liftCNF φ ++ extOrClauses a b) trace = true) :
    ¬ Satisfiable φ :=
  unsat_of_extOr_unsat φ a b (checkTrace_sound _ trace hValid)

/-! ### Frontier #3: Mean-Payoff Games (`NP ∩ coNP`) Potential Certificate Soundness -/

/-- A directed integer-weighted edge in an `n`-vertex game arena. -/
structure WEdge (n : Nat) where
  src    : Fin n
  dst    : Fin n
  weight : Int

/-- Total accumulated weight along a list of edges. -/
def walkWeight {n : Nat} : List (WEdge n) → Int
  | [] => 0
  | e :: es => e.weight + walkWeight es

/-- Directed walk predicate from vertex `u` to vertex `v`:
    `[]` is a walk from `u` to `u`, and `e :: rest` is a walk from `u` to `v`
    when `e.src = u` and `rest` is a walk from `e.dst` to `v`. -/
def IsWalkFromTo {n : Nat} : Fin n → Fin n → List (WEdge n) → Prop
  | u, v, [] => u = v
  | u, v, e :: rest => e.src = u ∧ IsWalkFromTo e.dst v rest

/-- Primal (`NP`) potential witness for Max-player optimality:
    every allowed opponent edge satisfies `pot(dst) - pot(src) ≤ weight`. -/
def ValidPotential {n : Nat} (pot : Fin n → Int) (edges : List (WEdge n)) : Prop :=
  ∀ e ∈ edges, pot e.dst - pot e.src ≤ e.weight

/-- Dual (`coNP`) potential witness for Min-player optimality:
    every allowed player edge satisfies `weight ≤ pot(dst) - pot(src)`. -/
def ValidDualPotential {n : Nat} (pot : Fin n → Int) (edges : List (WEdge n)) : Prop :=
  ∀ e ∈ edges, e.weight ≤ pot e.dst - pot e.src

private theorem int_sub_add_sub (a b c : Int) : (b - a) + (c - b) = c - a := by
  rw [Int.add_comm (b - a) (c - b)]
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg]
  rw [Int.add_assoc, ← Int.add_assoc (-b) b (-a), Int.add_left_neg, Int.zero_add]

/-- Primal potential telescoping theorem:
    along any valid directed walk `w` from `u` to `v` using edges in `edges`,
    the potential difference `pot v - pot u` lower-bounds `walkWeight w`. -/
theorem walk_potential_telescope {n : Nat}
    (pot : Fin n → Int) (edges : List (WEdge n))
    (hPot : ValidPotential pot edges) :
    ∀ {u v : Fin n} (w : List (WEdge n)),
      IsWalkFromTo u v w → (∀ e ∈ w, e ∈ edges) →
      pot v - pot u ≤ walkWeight w
  | u, v, [], hWalk, _ => by
    unfold IsWalkFromTo at hWalk
    subst hWalk
    unfold walkWeight
    rw [Int.sub_self]
    exact Int.le_refl 0
  | u, v, e :: rest, hWalk, hSub => by
    unfold IsWalkFromTo at hWalk
    rcases hWalk with ⟨hSrc, hRest⟩
    have heIn : e ∈ edges := hSub e (List.mem_cons_self _ _)
    have hStep : pot e.dst - pot u ≤ e.weight := by
      have h := hPot e heIn
      rw [hSrc] at h
      exact h
    have hTail : pot v - pot e.dst ≤ walkWeight rest :=
      walk_potential_telescope pot edges hPot rest hRest
        (fun e' h' => hSub e' (List.mem_cons_of_mem _ h'))
    unfold walkWeight
    have hAdd : (pot e.dst - pot u) + (pot v - pot e.dst) ≤ e.weight + walkWeight rest :=
      Int.add_le_add hStep hTail
    rw [int_sub_add_sub] at hAdd
    exact hAdd

/-- `NP` Mean-Payoff certificate soundness:
    a valid primal potential guarantees that EVERY closed cycle (`u = v`) has
    non-negative total weight (`0 ≤ walkWeight w`), hence non-negative mean payoff. -/
theorem cycle_weight_nonneg_of_potential {n : Nat}
    (pot : Fin n → Int) (edges : List (WEdge n))
    (hPot : ValidPotential pot edges)
    {u : Fin n} (w : List (WEdge n))
    (hCycle : IsWalkFromTo u u w)
    (hSub : ∀ e ∈ w, e ∈ edges) :
    0 ≤ walkWeight w := by
  have h := walk_potential_telescope pot edges hPot w hCycle hSub
  rw [Int.sub_self] at h
  exact h

/-- Dual potential telescoping theorem:
    along any valid directed walk `w` from `u` to `v` using edges in `edges`,
    the total weight `walkWeight w` is upper-bounded by `pot v - pot u`. -/
theorem walk_dual_potential_telescope {n : Nat}
    (pot : Fin n → Int) (edges : List (WEdge n))
    (hDual : ValidDualPotential pot edges) :
    ∀ {u v : Fin n} (w : List (WEdge n)),
      IsWalkFromTo u v w → (∀ e ∈ w, e ∈ edges) →
      walkWeight w ≤ pot v - pot u
  | u, v, [], hWalk, _ => by
    unfold IsWalkFromTo at hWalk
    subst hWalk
    unfold walkWeight
    rw [Int.sub_self]
    exact Int.le_refl 0
  | u, v, e :: rest, hWalk, hSub => by
    unfold IsWalkFromTo at hWalk
    rcases hWalk with ⟨hSrc, hRest⟩
    have heIn : e ∈ edges := hSub e (List.mem_cons_self _ _)
    have hStep : e.weight ≤ pot e.dst - pot u := by
      have h := hDual e heIn
      rw [hSrc] at h
      exact h
    have hTail : walkWeight rest ≤ pot v - pot e.dst :=
      walk_dual_potential_telescope pot edges hDual rest hRest
        (fun e' h' => hSub e' (List.mem_cons_of_mem _ h'))
    unfold walkWeight
    have hAdd : e.weight + walkWeight rest ≤ (pot e.dst - pot u) + (pot v - pot e.dst) :=
      Int.add_le_add hStep hTail
    rw [int_sub_add_sub] at hAdd
    exact hAdd

/-- `coNP` Mean-Payoff certificate soundness:
    a valid dual potential guarantees that EVERY closed cycle (`u = v`) has
    non-positive total weight (`walkWeight w ≤ 0`), hence non-positive mean payoff. -/
theorem cycle_weight_nonpos_of_dual_potential {n : Nat}
    (pot : Fin n → Int) (edges : List (WEdge n))
    (hDual : ValidDualPotential pot edges)
    {u : Fin n} (w : List (WEdge n))
    (hCycle : IsWalkFromTo u u w)
    (hSub : ∀ e ∈ w, e ∈ edges) :
    walkWeight w ≤ 0 := by
  have h := walk_dual_potential_telescope pot edges hDual w hCycle hSub
  rw [Int.sub_self] at h
  exact h

/-! ### Frontier #5: Cutting Planes (Chvátal-Gomory Cut) & Tilted-Angle Energy Soundness -/

/-- General Chvátal-Gomory ceiling-division cut soundness over `Nat`:
    for any integer sum `s`, divisor `c > 0`, and lower bound `b`,
    if `c * s ≥ b` then `s ≥ ⌈b / c⌉ = (b + c - 1) / c`. -/
theorem cp_ceil_div_sound (c s b : Nat) (hc : 0 < c) (hle : b ≤ c * s) :
    (b + c - 1) / c ≤ s := by
  have hSubAdd : b + c - 1 = b + (c - 1) := Nat.add_sub_assoc hc b
  rw [hSubAdd]
  have hStep : b + (c - 1) ≤ c * s + (c - 1) := Nat.add_le_add_right hle (c - 1)
  have hRemLt : c - 1 < c := Nat.sub_lt hc Nat.zero_lt_one
  have hLt : b + (c - 1) < (s + 1) * c := by
    calc
      b + (c - 1) ≤ c * s + (c - 1) := hStep
      _ < c * s + c := Nat.add_lt_add_left hRemLt (c * s)
      _ = c * (s + 1) := by rw [Nat.mul_succ]
      _ = (s + 1) * c := Nat.mul_comm c (s + 1)
  have hDivLt : (b + (c - 1)) / c < s + 1 := (Nat.div_lt_iff_lt_mul hc).mpr hLt
  exact Nat.le_of_lt_succ hDivLt

/-- General Chvátal-Gomory floor-division cut soundness over `Nat`:
    for any integer sum `s`, divisor `c > 0`, and upper bound `b`,
    if `c * s ≤ b` then `s ≤ ⌊b / c⌋ = b / c`. -/
theorem cp_floor_div_sound (c s b : Nat) (hc : 0 < c) (hle : c * s ≤ b) :
    s ≤ b / c := by
  rw [Nat.le_div_iff_mul_le hc, Nat.mul_comm]
  exact hle

private theorem double_sum_three (x₁ x₂ x₃ : Nat) :
    (x₁ + x₂) + (x₂ + x₃) + (x₃ + x₁) = 2 * (x₁ + x₂ + x₃) := by
  rw [Nat.two_mul]
  ac_rfl

/-- Cutting Planes refutation of `K3` 2-Coloring in exactly 2 Chvátal-Gomory cuts:
    for ANY `x₁ x₂ x₃ : Nat` satisfying the 6 triangle edge-inequality constraints
    (`1 ≤ x_i + x_j ≤ 1` for each edge of `K3`), summing and dividing by `2` derives:
    - Cut 1 (ceiling): `x₁ + x₂ + x₃ ≥ ⌈3/2⌉ = 2`
    - Cut 2 (floor):   `x₁ + x₂ + x₃ ≤ ⌊3/2⌋ = 1`
    yielding an immediate contradiction (`2 ≤ 1`), whereas the linear LP relaxation is
    satisfied by the fractional midpoint `x₁ = x₂ = x₃ = 1/2`. -/
theorem k3_cutting_planes_refutation (x₁ x₂ x₃ : Nat)
    (hLo₁₂ : 1 ≤ x₁ + x₂) (hLo₂₃ : 1 ≤ x₂ + x₃) (hLo₃₁ : 1 ≤ x₃ + x₁)
    (hHi₁₂ : x₁ + x₂ ≤ 1) (hHi₂₃ : x₂ + x₃ ≤ 1) (hHi₃₁ : x₃ + x₁ ≤ 1) :
    False := by
  have hSumLo : 3 ≤ 2 * (x₁ + x₂ + x₃) := by
    rw [← double_sum_three]
    exact Nat.add_le_add (Nat.add_le_add hLo₁₂ hLo₂₃) hLo₃₁
  have hCutLo : 2 ≤ x₁ + x₂ + x₃ :=
    cp_ceil_div_sound 2 (x₁ + x₂ + x₃) 3 (by decide) hSumLo
  have hSumHi : 2 * (x₁ + x₂ + x₃) ≤ 3 := by
    rw [← double_sum_three]
    exact Nat.add_le_add (Nat.add_le_add hHi₁₂ hHi₂₃) hHi₃₁
  have hCutHi : x₁ + x₂ + x₃ ≤ 1 :=
    cp_floor_div_sound 2 (x₁ + x₂ + x₃) 3 (by decide) hSumHi
  have hBad : 2 ≤ 1 := Nat.le_trans hCutLo hCutHi
  exact (by decide : ¬ (2 ≤ 1)) hBad

/-- Integer-scaled dissatisfaction gap `2 · (1 - val(l))` for a literal under a half-scaled
    assignment `x : Fin n → Nat` (where `x i ∈ {0, 1, 2}` represents `{0, 1/2, 1}`). -/
def litGapHalf {n : Nat} (x : Fin n → Nat) (l : Lit n) : Nat :=
  if l.2 then 2 - x l.1 else x l.1

/-- Integer-scaled (by `2^3 = 8`) nonlinear tilted-angle / cubic violation energy for a
    3-literal clause `[l₁, l₂, l₃]`:
    `E(l₁, l₂, l₃; x) = (2 - 2·val(l₁)) · (2 - 2·val(l₂)) · (2 - 2·val(l₃))`. -/
def tiltedClauseEnergy3 {n : Nat} (x : Fin n → Nat) (l₁ l₂ l₃ : Lit n) : Nat :=
  litGapHalf x l₁ * litGapHalf x l₂ * litGapHalf x l₃

private theorem litGapHalf_halfAssign {n : Nat} (l : Lit n) :
    litGapHalf (halfAssign : Fin n → Nat) l = 1 := by
  unfold litGapHalf halfAssign
  cases l.2 <;> rfl

private theorem litGapHalf_boolToHalf_zero {n : Nat} (a : Assignment n) (l : Lit n)
    (h : a l.1 = l.2) : litGapHalf (boolToHalf a) l = 0 := by
  unfold litGapHalf boolToHalf
  cases hl : l.2 <;> simp [h, hl]

/-- Calibration on 0/1 solutions: every Boolean assignment satisfying `[l₁, l₂, l₃]`
    achieves exact zero tilted-angle violation energy (`E = 0`). -/
theorem tiltedClauseEnergy3_boolToHalf_zero_of_sat {n : Nat} (a : Assignment n)
    (l₁ l₂ l₃ : Lit n) (hSat : SatisfiesClause a [l₁, l₂, l₃]) :
    tiltedClauseEnergy3 (boolToHalf a) l₁ l₂ l₃ = 0 := by
  rcases hSat with ⟨l, hl, hEq⟩
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  unfold tiltedClauseEnergy3
  rcases hl with rfl | rfl | rfl
  · rw [litGapHalf_boolToHalf_zero a l hEq, Nat.zero_mul, Nat.zero_mul]
  · rw [litGapHalf_boolToHalf_zero a l hEq, Nat.mul_zero, Nat.zero_mul]
  · rw [litGapHalf_boolToHalf_zero a l hEq, Nat.mul_zero]

/-- Tilted-angle midpoint energy positivity:
    under the uniform fractional midpoint `halfAssign` (`x_i = 1/2`), every 3-clause incurs
    strictly positive integer-scaled violation energy `(1 : Nat) * 1 * 1 = 1 > 0`
    (representing `(1/2)^3 = 1/8 > 0`). -/
theorem tilted_midpoint_energy_pos {n : Nat} (l₁ l₂ l₃ : Lit n) :
    tiltedClauseEnergy3 halfAssign l₁ l₂ l₃ = (1 : Nat) * 1 * 1 ∧
    0 < tiltedClauseEnergy3 halfAssign l₁ l₂ l₃ := by
  unfold tiltedClauseEnergy3
  rw [litGapHalf_halfAssign, litGapHalf_halfAssign, litGapHalf_halfAssign]
  exact ⟨rfl, by decide⟩

/-- Direct formal contrast against Track 5's `half_assign_satisfies_every_3clause`:
    the fractional midpoint `halfAssign` fools the linear LP relaxation (`clauseLPSat`),
    yet is strictly penalized (`E > 0`) by nonlinear tilted-angle energy. -/
theorem tilted_midpoint_breaks_lp_illusion {n : Nat} (l₁ l₂ l₃ : Lit n) :
    clauseLPSat halfAssign [l₁, l₂, l₃] ∧
    0 < tiltedClauseEnergy3 halfAssign l₁ l₂ l₃ :=
  ⟨half_assign_satisfies_every_3clause l₁ l₂ l₃,
   (tilted_midpoint_energy_pos l₁ l₂ l₃).2⟩

end PnpLab
