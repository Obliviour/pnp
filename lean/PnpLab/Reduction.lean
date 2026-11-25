/-
  PnpLab.Reduction — Formal Karp Reduction (2-Coloring ≤_p 2-SAT) & 2- vs 3-Coloring Cliff

  Zero-dependency module built on `PnpLab.Basic` (Lean 4 stdlib Init only).
  Formalizes finite undirected graphs, `Is2Colorable`, `Is3Colorable`, the polynomial-time
  Karp reduction `encode2Col` into 2-SAT, its full equisatisfiability proof, and the
  kernel-checked `K₃` triangle witness separating 2-Coloring (P) from 3-Coloring (NP-Complete).
-/

import PnpLab.Basic

namespace PnpLab

/-- A finite undirected graph on vertex set `Fin V`, represented by its edge list. -/
abbrev SimpleGraph (V : Nat) : Type := List (Fin V × Fin V)

/-- A graph is 2-colorable iff vertices can be assigned Booleans with no monochromatic edge. -/
def Is2Colorable {V : Nat} (edges : SimpleGraph V) : Prop :=
  ∃ col : Fin V → Bool, ∀ e ∈ edges, col e.1 ≠ col e.2

/-- A graph is 3-colorable iff vertices can be assigned colors in `Fin 3` with no monochromatic edge. -/
def Is3Colorable {V : Nat} (edges : SimpleGraph V) : Prop :=
  ∃ col : Fin V → Fin 3, ∀ e ∈ edges, col e.1 ≠ col e.2

/-- Karp reduction `2-Coloring ≤_p 2-SAT`:
    each edge `(u, v)` becomes two 2-SAT clauses `(x_u ∨ x_v) ∧ (¬x_u ∨ ¬x_v)`,
    which hold simultaneously iff `x_u ≠ x_v`. -/
def encode2Col {V : Nat} : SimpleGraph V → CNF V
  | [] => []
  | (u, v) :: rest =>
    [(u, true), (v, true)] :: [(u, false), (v, false)] :: encode2Col rest

/-! ### Reduction Size, 2-CNF Structure & Equisatisfiability -/

/-- Linear reduction blowup: `|encode2Col edges| = 2 · |edges|`. -/
theorem encode2Col_length {V : Nat} (edges : SimpleGraph V) :
    (encode2Col edges).length = 2 * edges.length := by
  induction edges with
  | nil => rfl
  | cons e rest ih =>
    rcases e with ⟨u, v⟩
    simp only [encode2Col, List.length_cons, ih]
    omega

/-- Every clause produced by `encode2Col` is strictly a 2-SAT clause (length 2). -/
theorem encode2Col_clause_length {V : Nat} (edges : SimpleGraph V) :
    ∀ c ∈ encode2Col edges, c.length = 2 := by
  induction edges with
  | nil =>
    intro c hc
    cases hc
  | cons e rest ih =>
    rcases e with ⟨u, v⟩
    intro c hc
    simp only [encode2Col, List.mem_cons] at hc
    rcases hc with rfl | rfl | hRest
    · rfl
    · rfl
    · exact ih c hRest

/-- Single-edge gadget equivalence: `(a u = true ∨ a v = true) ∧ (a u = false ∨ a v = false)`
    holds iff `a u ≠ a v`. -/
private theorem edge_gadget_iff (b₁ b₂ : Bool) :
    ((b₁ = true ∨ b₂ = true) ∧ (b₁ = false ∨ b₂ = false)) ↔ b₁ ≠ b₂ := by
  cases b₁ <;> cases b₂ <;> decide

/-- Assignment-level correspondence between `encode2Col edges` and valid 2-colorings. -/
theorem satisfies_encode2Col_iff {V : Nat} (a : Assignment V) (edges : SimpleGraph V) :
    (∀ c ∈ encode2Col edges, ∃ l ∈ c, a l.1 = l.2) ↔ (∀ e ∈ edges, a e.1 ≠ a e.2) := by
  induction edges with
  | nil =>
    constructor <;> (intro _ x hx; cases hx)
  | cons e rest ih =>
    rcases e with ⟨u, v⟩
    constructor
    · intro hSat e' he'
      simp only [List.mem_cons] at he'
      rcases he' with rfl | hRest
      · have hPos : a u = true ∨ a v = true := by
          rcases hSat [(u, true), (v, true)] (by simp [encode2Col]) with ⟨l, hl, hEq⟩
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
          rcases hl with rfl | rfl
          · exact Or.inl hEq
          · exact Or.inr hEq
        have hNeg : a u = false ∨ a v = false := by
          rcases hSat [(u, false), (v, false)] (by simp [encode2Col]) with ⟨l, hl, hEq⟩
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
          rcases hl with rfl | rfl
          · exact Or.inl hEq
          · exact Or.inr hEq
        exact (edge_gadget_iff (a u) (a v)).mp ⟨hPos, hNeg⟩
      · have hSatRest : ∀ c ∈ encode2Col rest, ∃ l ∈ c, a l.1 = l.2 :=
          fun c hc => hSat c (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hc))
        exact ih.mp hSatRest e' hRest
    · intro hCol c hc
      simp only [encode2Col, List.mem_cons] at hc
      have huv : a u ≠ a v := hCol (u, v) (List.mem_cons_self _ _)
      rcases (edge_gadget_iff (a u) (a v)).mpr huv with ⟨hPos, hNeg⟩
      rcases hc with rfl | rfl | hRest
      · rcases hPos with hu | hv
        · exact ⟨(u, true), by simp, hu⟩
        · exact ⟨(v, true), by simp, hv⟩
      · rcases hNeg with hu | hv
        · exact ⟨(u, false), by simp, hu⟩
        · exact ⟨(v, false), by simp, hv⟩
      · have hColRest : ∀ e' ∈ rest, a e'.1 ≠ a e'.2 :=
          fun e' he' => hCol e' (List.mem_cons_of_mem _ he')
        exact ih.mpr hColRest c hRest

/-- Main Karp Reduction Equisatisfiability Theorem:
    `encode2Col edges` is satisfiable as a 2-SAT formula iff `edges` is 2-colorable. -/
theorem encode2Col_iff_is2Colorable {V : Nat} (edges : SimpleGraph V) :
    Satisfiable (encode2Col edges) ↔ Is2Colorable edges := by
  constructor
  · rintro ⟨a, ha⟩
    exact ⟨a, (satisfies_encode2Col_iff a edges).mp ha⟩
  · rintro ⟨col, hcol⟩
    exact ⟨col, (satisfies_encode2Col_iff col edges).mpr hcol⟩

/-! ### The 2-Coloring (P) vs. 3-Coloring (NP-Complete) Cliff: `K₃` Witness -/

/-- Complete graph `K₃` (triangle) on 3 vertices. -/
def triangleGraph : SimpleGraph 3 :=
  [(0, 1), (1, 2), (0, 2)]

/-- `K₃` is NOT 2-colorable (kernel-checked pigeonhole proof). -/
theorem triangle_not_2colorable : ¬ Is2Colorable triangleGraph := by
  rintro ⟨col, hcol⟩
  have h01 : col 0 ≠ col 1 := hcol (0, 1) (by simp [triangleGraph])
  have h12 : col 1 ≠ col 2 := hcol (1, 2) (by simp [triangleGraph])
  have h02 : col 0 ≠ col 2 := hcol (0, 2) (by simp [triangleGraph])
  cases h0 : col 0 <;> cases h1 : col 1 <;> cases h2 : col 2 <;> simp_all

/-- `K₃` IS 3-colorable (witnessed by the identity coloring `v ↦ v`). -/
theorem triangle_is_3colorable : Is3Colorable triangleGraph := by
  refine ⟨id, ?_⟩
  intro e he
  simp only [triangleGraph, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl | rfl <;> decide

/-- Immediate corollary of `encode2Col_iff_is2Colorable`: the 2-SAT encoding of `K₃` is UNSAT. -/
theorem encode2Col_triangle_unsat : ¬ Satisfiable (encode2Col triangleGraph) := by
  intro hSat
  exact triangle_not_2colorable ((encode2Col_iff_is2Colorable triangleGraph).mp hSat)

end PnpLab
