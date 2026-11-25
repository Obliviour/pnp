/-
  PnpLab.ProofCert — Executable Verified UNSAT Resolution Certificate Checker in Lean 4

  Zero-dependency module built on `PnpLab.Basic` and `PnpLab.Resolution` (stdlib Init only).
  Defines a concrete decidable resolution trace checker (`isResolvent`, `checkStep`,
  `checkTrace`), proves its mathematical soundness (`checkTrace_sound`), and demonstrates
  end-to-end machine-checked UNSAT certification via `by decide`.
-/

import PnpLab.Basic
import PnpLab.Resolution

namespace PnpLab

/-- A single binary resolution step in a proof trace:
    resolves clauses at indices `idx₁` and `idx₂` in the clause database on `pivot`
    to derive `resolvent`. -/
structure ResStep (n : Nat) where
  pivot     : Lit n
  idx₁      : Nat
  idx₂      : Nat
  resolvent : Clause n

/-- Executable check that `r` is a valid binary resolvent of `c₁` and `c₂` on `pivot`:
    - `pivot` appears in `c₁` and `negLit pivot` appears in `c₂`,
    - every non-pivot literal of `c₁` appears in `r`,
    - every non-pivot literal of `c₂` appears in `r`.
    (Allows arbitrary literal ordering and deduplication of repeated literals.) -/
def isResolvent {n : Nat} (pivot : Lit n) (c₁ c₂ r : Clause n) : Bool :=
  c₁.elem pivot &&
  c₂.elem (negLit pivot) &&
  c₁.all (fun x => (x == pivot) || r.elem x) &&
  c₂.all (fun x => (x == negLit pivot) || r.elem x)

/-- Executable check for a single indexed step against the current clause database `db`. -/
def checkStep {n : Nat} (db : CNF n) (step : ResStep n) : Bool :=
  match db[step.idx₁]?, db[step.idx₂]? with
  | some c₁, some c₂ => isResolvent step.pivot c₁ c₂ step.resolvent
  | _, _ => false

/-- Check a resolution trace sequentially, appending each verified resolvent to `db`
    (preserving stable clause indices as in DRAT/LRAT logs) and requiring that `[]`
    is derived by the end. -/
def checkTraceAux {n : Nat} (db : CNF n) : List (ResStep n) → Bool
  | [] => db.any List.isEmpty
  | step :: rest =>
    checkStep db step && checkTraceAux (db ++ [step.resolvent]) rest

/-- Top-level executable UNSAT certificate checker for CNF formula `φ` and `trace`. -/
def checkTrace {n : Nat} (φ : CNF n) (trace : List (ResStep n)) : Bool :=
  checkTraceAux φ trace

/-! ### Soundness Proofs -/

/-- Soundness of the executable resolvent checker `isResolvent`:
    if assignment `a` satisfies both parent clauses `c₁` and `c₂`, it must satisfy `r`. -/
theorem isResolvent_sound {n : Nat} (a : Assignment n) (pivot : Lit n)
    (c₁ c₂ r : Clause n)
    (hRes : isResolvent pivot c₁ c₂ r = true)
    (h₁ : SatisfiesClause a c₁)
    (h₂ : SatisfiesClause a c₂) :
    SatisfiesClause a r := by
  unfold isResolvent at hRes
  simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, beq_iff_eq,
    List.elem_iff] at hRes
  rcases hRes with ⟨⟨⟨_, _⟩, hSub₁⟩, hSub₂⟩
  rcases h₁ with ⟨l₁, hl₁, hSat₁⟩
  rcases h₂ with ⟨l₂, hl₂, hSat₂⟩
  rcases hSub₁ l₁ hl₁ with rfl | hl₁InR
  · rcases hSub₂ l₂ hl₂ with rfl | hl₂InR
    · exact False.elim (negLit_conflict a l₁ hSat₁ hSat₂)
    · exact ⟨l₂, hl₂InR, hSat₂⟩
  · exact ⟨l₁, hl₁InR, hSat₁⟩

private theorem getElem?_mem {α : Type} : ∀ {xs : List α} {i : Nat} {x : α},
    xs[i]? = some x → x ∈ xs
  | [], _, _, h => by simp at h
  | y :: _, 0, _, h => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h
    subst h
    exact List.mem_cons_self _ _
  | _ :: ys, i + 1, x, h => by
    simp only [List.getElem?_cons_succ] at h
    exact List.mem_cons_of_mem _ (getElem?_mem h)

/-- Soundness of an indexed resolution step against a satisfied clause database `db`. -/
theorem checkStep_sound {n : Nat} (a : Assignment n) (db : CNF n) (step : ResStep n)
    (hSat : Satisfies a db)
    (hStep : checkStep db step = true) :
    SatisfiesClause a step.resolvent := by
  unfold checkStep at hStep
  cases hGet₁ : db[step.idx₁]? with
  | none => simp [hGet₁] at hStep
  | some c₁ =>
    cases hGet₂ : db[step.idx₂]? with
    | none => simp [hGet₁, hGet₂] at hStep
    | some c₂ =>
      simp only [hGet₁, hGet₂] at hStep
      have hc₁ : c₁ ∈ db := getElem?_mem hGet₁
      have hc₂ : c₂ ∈ db := getElem?_mem hGet₂
      exact isResolvent_sound a step.pivot c₁ c₂ step.resolvent hStep
        (hSat c₁ hc₁) (hSat c₂ hc₂)

/-- Inductive soundness of `checkTraceAux`: no assignment can satisfy a database
    from which a valid resolution trace derives the empty clause. -/
theorem checkTraceAux_sound {n : Nat} (db : CNF n) (trace : List (ResStep n))
    (a : Assignment n) (hSat : Satisfies a db)
    (hValid : checkTraceAux db trace = true) : False := by
  induction trace generalizing db with
  | nil =>
    simp only [checkTraceAux, List.any_eq_true, List.isEmpty_iff] at hValid
    rcases hValid with ⟨c, hcIn, rfl⟩
    rcases hSat [] hcIn with ⟨l, hl, _⟩
    cases hl
  | cons step rest ih =>
    simp only [checkTraceAux, Bool.and_eq_true] at hValid
    rcases hValid with ⟨hStep, hRest⟩
    have hNew : SatisfiesClause a step.resolvent := checkStep_sound a db step hSat hStep
    have hSat' : Satisfies a (db ++ [step.resolvent]) := by
      intro c hc
      simp only [List.mem_append, List.mem_singleton] at hc
      rcases hc with hOld | rfl
      · exact hSat c hOld
      · exact hNew
    exact ih (db ++ [step.resolvent]) hSat' hRest

/-- Main Certificate Checker Soundness Theorem:
    if `checkTrace φ trace = true`, then `φ` is mathematically guaranteed to be UNSAT. -/
theorem checkTrace_sound {n : Nat} (φ : CNF n) (trace : List (ResStep n))
    (hValid : checkTrace φ trace = true) : ¬ Satisfiable φ := by
  rintro ⟨a, ha⟩
  exact checkTraceAux_sound φ trace a ha hValid

/-! ### End-to-End Machine-Checked UNSAT Demonstration -/

/-- Complete unsatisfiable 2-variable 2-CNF:
    `(x₀ ∨ x₁) ∧ (x₀ ∨ ¬x₁) ∧ (¬x₀ ∨ x₁) ∧ (¬x₀ ∨ ¬x₁)`. -/
def demoUnsatCNF : CNF 2 :=
  [ [(0, true),  (1, true)],
    [(0, true),  (1, false)],
    [(0, false), (1, true)],
    [(0, false), (1, false)] ]

/-- 3-step resolution refutation trace deriving `[]` from `demoUnsatCNF`:
    - idx 4: resolve 0 & 1 on `+x₁` ↦ `[+x₀]`
    - idx 5: resolve 2 & 3 on `+x₁` ↦ `[¬x₀]`
    - idx 6: resolve 4 & 5 on `+x₀` ↦ `[]` -/
def demoUnsatTrace : List (ResStep 2) :=
  [ ⟨(1, true), 0, 1, [(0, true)]⟩,
    ⟨(1, true), 2, 3, [(0, false)]⟩,
    ⟨(0, true), 4, 5, []⟩ ]

/-- End-to-end kernel-checked UNSAT certificate proved via `checkTrace_sound` and `decide`. -/
theorem verified_unsat_by_checker : ¬ Satisfiable demoUnsatCNF :=
  checkTrace_sound demoUnsatCNF demoUnsatTrace (by decide)

end PnpLab
