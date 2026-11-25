/-
  PnpLab.Basic — Core Formal Specification & Verifier Functional Soundness in Lean 4
  Zero-dependency core kernel (imports only Lean stdlib Init) so it audits cleanly
  with zero external axioms beyond Lean's standard kernel axioms (`propext`, `Quot.sound`).

  Models the same CNF semantics as `src/pnp_lab/case_studies/sat3/verifier.py` (without
  formalizing an `O(m)` runtime bound or machine-checked extraction to Python) and aligns
  its formula representation (`Lit`, `Clause`, `CNF`, `IsKCNF`, `Satisfiable`) with
  Anthropic's `MainResults.lean` (Oct 2026) for specification auditing.
-/

namespace PnpLab

/-- A literal on variables `0 .. n-1`: `(i, true)` is `+x_i`, `(i, false)` is `¬x_i`. -/
abbrev Lit (n : Nat) : Type := Fin n × Bool

/-- A clause is a disjunction (OR) of literals. -/
abbrev Clause (n : Nat) : Type := List (Lit n)

/-- A CNF formula is a conjunction (AND) of clauses. -/
abbrev CNF (n : Nat) : Type := List (Clause n)

/-- An assignment maps each variable index in `Fin n` to a Boolean switch setting. -/
abbrev Assignment (n : Nat) : Type := Fin n → Bool

/-- Decidable literal evaluation: switch `a` activates literal `l`. -/
def evalLit {n : Nat} (a : Assignment n) (l : Lit n) : Bool :=
  a l.1 == l.2

/-- Decidable clause evaluation (a padlock opens if at least one literal is true). -/
def evalClause {n : Nat} (a : Assignment n) (c : Clause n) : Bool :=
  c.any (evalLit a)

/-- Decidable CNF verifier modeling the same functional semantics as `verifier.py::verify_solution`. -/
def verifySolution {n : Nat} (φ : CNF n) (a : Assignment n) : Bool :=
  φ.all (evalClause a)

/-- Propositional satisfiability predicate matching textbook & `MainResults.lean`. -/
def Satisfiable {n : Nat} (φ : CNF n) : Prop :=
  ∃ a : Assignment n, ∀ c ∈ φ, ∃ l ∈ c, a l.1 = l.2

/-- k-CNF structural predicate: every clause has at most k literals and no duplicate clauses. -/
def IsKCNF (k : Nat) {n : Nat} (φ : CNF n) : Prop :=
  (∀ c ∈ φ, c.length ≤ k) ∧ φ.Nodup

/-! ### Core Soundness & Completeness Theorems (Zero `sorry`) -/

/-- Executable `evalLit` agrees with propositional equality `a l.1 = l.2`. -/
theorem evalLit_eq_true {n : Nat} (a : Assignment n) (l : Lit n) :
    evalLit a l = true ↔ a l.1 = l.2 := by
  unfold evalLit
  exact beq_iff_eq

/-- Executable `evalClause` agrees with existential literal satisfaction. -/
theorem evalClause_eq_true {n : Nat} (a : Assignment n) (c : Clause n) :
    evalClause a c = true ↔ ∃ l ∈ c, a l.1 = l.2 := by
  unfold evalClause
  simp only [List.any_eq_true, evalLit_eq_true]

/-- Main Verifier Fidelity Theorem: `verifySolution` returns `true` iff `a` satisfies `φ`. -/
theorem verifySolution_eq_true {n : Nat} (φ : CNF n) (a : Assignment n) :
    verifySolution φ a = true ↔ ∀ c ∈ φ, ∃ l ∈ c, a l.1 = l.2 := by
  unfold verifySolution
  simp only [List.all_eq_true, evalClause_eq_true]

/-- Soundness: Any assignment passing `verifySolution` proves `Satisfiable φ`. -/
theorem satisfiable_of_verify {n : Nat} {φ : CNF n} {a : Assignment n}
    (h : verifySolution φ a = true) : Satisfiable φ :=
  ⟨a, (verifySolution_eq_true φ a).mp h⟩

/-- Empty formula (0 padlocks) is always satisfiable. -/
theorem sat_empty_cnf (n : Nat) : Satisfiable ([] : CNF n) := by
  refine ⟨fun _ => false, ?_⟩
  intro c hc
  cases hc

/-- Any formula containing an empty clause (a padlock with 0 contacts) is UNSAT. -/
theorem unsat_of_empty_clause {n : Nat} {φ : CNF n} (hEmpty : ([] : Clause n) ∈ φ) :
    ¬ Satisfiable φ := by
  rintro ⟨a, ha⟩
  rcases ha [] hEmpty with ⟨l, hl, _⟩
  cases hl

/-- Monotonicity: Adding clauses can never turn an UNSAT formula into a SAT formula. -/
theorem satisfiable_tail {n : Nat} {c : Clause n} {φ : CNF n}
    (h : Satisfiable (c :: φ)) : Satisfiable φ := by
  rcases h with ⟨a, ha⟩
  refine ⟨a, fun c' hc' => ha c' (List.mem_cons_of_mem c hc')⟩

end PnpLab
