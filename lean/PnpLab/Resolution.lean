/-
  PnpLab.Resolution — Lean 4 Phase 2: Abstract Formal Soundness of Unit Propagation,
  Head-Literal Binary Resolution, Learned-Clause Invariance, and UNSAT Derivations.

  Zero external dependencies (Lean 4 core Init only) and zero `sorry` / custom axioms.
  Note on scope: this module proves soundness of an abstract head-literal Resolution
  calculus (`ResDeriv`); arbitrary-position executable trace checking lives in
  `PnpLab.ProofCert` and `PnpLab.LadermanFastCert`. This does NOT formally verify the
  Python implementation in `cdcl.py` itself — rather, Python traces can be checked by
  the kernel-verified checkers (`checkTrace_sound`, `checkRevTrace_sound`).
-/

import PnpLab.Basic

namespace PnpLab

/-- Negate a literal: `+x_i` becomes `¬x_i` and vice versa. -/
def negLit {n : Nat} (l : Lit n) : Lit n :=
  (l.1, !l.2)

/-- Propositional satisfaction of a single clause under assignment `a`. -/
def SatisfiesClause {n : Nat} (a : Assignment n) (c : Clause n) : Prop :=
  ∃ l ∈ c, a l.1 = l.2

/-- Propositional satisfaction of a CNF formula under assignment `a`. -/
def Satisfies {n : Nat} (a : Assignment n) (φ : CNF n) : Prop :=
  ∀ c ∈ φ, SatisfiesClause a c

/-- Unit Propagation Soundness: if a unit clause `[l]` belongs to `φ`,
    every satisfying assignment `a` is forced to satisfy `l`. -/
theorem unit_forced {n : Nat} {φ : CNF n} {a : Assignment n} {l : Lit n}
    (hSat : Satisfies a φ) (hUnit : ([l] : Clause n) ∈ φ) :
    a l.1 = l.2 := by
  rcases hSat [l] hUnit with ⟨l', hl', hEq⟩
  simp only [List.mem_singleton] at hl'
  subst hl'
  exact hEq

/-- Opposite literals cannot both be satisfied by the same assignment. -/
theorem negLit_conflict {n : Nat} (a : Assignment n) (l : Lit n)
    (hPos : a l.1 = l.2) (hNeg : a (negLit l).1 = (negLit l).2) : False := by
  unfold negLit at hNeg
  simp only at hNeg
  rw [hPos] at hNeg
  cases hVal : l.2 <;> rw [hVal] at hNeg <;> cases hNeg

/-- Binary Resolution Soundness:
    If assignment `a` satisfies `(l :: c₁)` and `(negLit l :: c₂)`,
    then `a` MUST satisfy their resolvent `(c₁ ++ c₂)`. -/
theorem resolution_sound {n : Nat} (a : Assignment n) (l : Lit n)
    (c₁ c₂ : Clause n)
    (h₁ : SatisfiesClause a (l :: c₁))
    (h₂ : SatisfiesClause a (negLit l :: c₂)) :
    SatisfiesClause a (c₁ ++ c₂) := by
  rcases h₁ with ⟨l₁, hl₁, hEq₁⟩
  rcases h₂ with ⟨l₂, hl₂, hEq₂⟩
  cases hl₁ with
  | head =>
    cases hl₂ with
    | head =>
      exact False.elim (negLit_conflict a l hEq₁ hEq₂)
    | tail _ hMem₂ =>
      exact ⟨l₂, List.mem_append_right c₁ hMem₂, hEq₂⟩
  | tail _ hMem₁ =>
    exact ⟨l₁, List.mem_append_left c₂ hMem₁, hEq₁⟩

/-- CDCL Learned Clause Invariant:
    If clause `c` is a logical consequence of `φ`, adding `c` to `φ`
    preserves satisfiability identically (`Satisfiable (c :: φ) ↔ Satisfiable φ`). -/
theorem learned_clause_preserves_sat {n : Nat} {φ : CNF n} {c : Clause n}
    (hEntails : ∀ a : Assignment n, Satisfies a φ → SatisfiesClause a c) :
    Satisfiable (c :: φ) ↔ Satisfiable φ := by
  constructor
  · exact satisfiable_tail
  · rintro ⟨a, ha⟩
    refine ⟨a, ?_⟩
    intro c' hc'
    cases hc' with
    | head => exact hEntails a ha
    | tail _ hIn => exact ha c' hIn

/-- Resolution Derivation Chain (`ResDeriv φ c`):
    Inductive proof certificate showing that clause `c` is derivable from `φ`
    using only clauses in `φ` and valid binary Resolution steps (foundation of RUP/DRAT). -/
inductive ResDeriv {n : Nat} (φ : CNF n) : Clause n → Prop
  | init {c : Clause n} (hMem : c ∈ φ) : ResDeriv φ c
  | resolve {l : Lit n} {c₁ c₂ : Clause n}
      (h₁ : ResDeriv φ (l :: c₁))
      (h₂ : ResDeriv φ (negLit l :: c₂)) :
      ResDeriv φ (c₁ ++ c₂)

/-- Soundness of arbitrary-length Resolution derivations:
    Every derivable clause is satisfied by every satisfying assignment of `φ`. -/
theorem resDeriv_sound {n : Nat} {φ : CNF n} {c : Clause n}
    (hDeriv : ResDeriv φ c) :
    ∀ a : Assignment n, Satisfies a φ → SatisfiesClause a c := by
  induction hDeriv with
  | init hMem =>
    intro a ha
    exact ha _ hMem
  | resolve _ _ ih₁ ih₂ =>
    intro a ha
    exact resolution_sound a _ _ _ (ih₁ a ha) (ih₂ a ha)

/-- UNSAT Certificate Theorem:
    If a Resolution / CDCL proof derives the empty clause `[]` from `φ`,
    then `φ` is mathematically guaranteed to be UNSAT (`¬ Satisfiable φ`). -/
theorem unsat_of_resDeriv_empty {n : Nat} {φ : CNF n}
    (hEmpty : ResDeriv φ []) : ¬ Satisfiable φ := by
  rintro ⟨a, ha⟩
  rcases resDeriv_sound hEmpty a ha with ⟨l, hl, _⟩
  cases hl

/-- Concrete verified UNSAT demo: `[(+x₀), (¬x₀)]` has a 1-step Resolution refutation. -/
theorem demo_contradiction_unsat :
    ¬ Satisfiable ([[(⟨0, by decide⟩, true)], [(⟨0, by decide⟩, false)]] : CNF 1) := by
  apply unsat_of_resDeriv_empty
  have h1 : ResDeriv ([[(⟨0, by decide⟩, true)], [(⟨0, by decide⟩, false)]] : CNF 1)
      ([(⟨0, by decide⟩, true)]) :=
    ResDeriv.init (by simp)
  have h2 : ResDeriv ([[(⟨0, by decide⟩, true)], [(⟨0, by decide⟩, false)]] : CNF 1)
      ([negLit (⟨0, by decide⟩, true)]) :=
    ResDeriv.init (by simp [negLit])
  exact ResDeriv.resolve h1 h2

end PnpLab
