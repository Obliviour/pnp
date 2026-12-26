/-
  PnpLab.BilevelCdcl — Campaign 7, Wave 50 (`F5-bilevel-sat-mechanism-evolution`, H-533..H-542)
  Constructive Lean 4.14.0 formal soundness of CDCL mechanisms, proof-system escalation,
  and bilevel held-out selection / Elo tournament invariants.
  Imports ONLY `PnpLab.Basic`; all declarations prefixed `c7bl_` / `C7BL`.
-/
import PnpLab.Basic

namespace PnpLab

/-! ### Core Definitions & Data Structures -/

/-- Negate a literal `(var, pol)` to `(var, !pol)`. -/
def c7bl_negLit {n : Nat} (l : Lit n) : Lit n :=
  (l.1, !l.2)

/-- Decidable literal equality using `Fin` value and Boolean polarity. -/
def c7bl_litEq {n : Nat} (l₁ l₂ : Lit n) : Bool :=
  (l₁.1.val == l₂.1.val) && (l₁.2 == l₂.2)

/-- Semantic entailment of a single clause by a CNF formula. -/
def c7bl_entailsClause {n : Nat} (φ : CNF n) (c : Clause n) : Prop :=
  ∀ a : Assignment n, verifySolution φ a = true → evalClause a c = true

/-- Semantic entailment of an entire learned-clause database by a base CNF formula. -/
def c7bl_entailsCNF {n : Nat} (φ learned : CNF n) : Prop :=
  ∀ c ∈ learned, c7bl_entailsClause φ c

/-- A CDCL trail assignment entry recording literal and decision level. -/
structure C7BLTrailEntry (n : Nat) where
  lit : Lit n
  level : Nat

/-- Simplified CDCL solver state pairing base clauses, learned database, and partial trail. -/
structure C7BLCdclState (n : Nat) where
  base : CNF n
  learned : CNF n
  trail : List (C7BLTrailEntry n)

/-- An assignment extends a partial trail iff every trail literal evaluates to `true`. -/
def c7bl_extendsTrail {n : Nat} (a : Assignment n) (trail : List (C7BLTrailEntry n)) : Prop :=
  ∀ e ∈ trail, evalLit a e.lit = true

/-- Restarting drops all decision levels > 0 and retains only level-0 unit propagations. -/
def c7bl_restartTrail {n : Nat} (trail : List (C7BLTrailEntry n)) : List (C7BLTrailEntry n) :=
  trail.filter (fun e => Nat.beq e.level 0)

/-- Restart transition on a CDCL state: preserve clauses, reset trail to level-0 entries. -/
def c7bl_restartState {n : Nat} (st : C7BLCdclState n) : C7BLCdclState n :=
  { base := st.base, learned := st.learned, trail := c7bl_restartTrail st.trail }

/-- Satisfiability of a CDCL solver state (clause database + current partial trail). -/
def c7bl_stateSat {n : Nat} (st : C7BLCdclState n) : Prop :=
  ∃ a : Assignment n, verifySolution (st.base ++ st.learned) a = true ∧ c7bl_extendsTrail a st.trail

/-- Boolean membership test for literal `l` in clause `c`. -/
def c7bl_clauseContains {n : Nat} (l : Lit n) (c : Clause n) : Bool :=
  c.any (c7bl_litEq l)

/-- Remove all occurrences of literal `l` from clause `c`. -/
def c7bl_removeLit {n : Nat} (l : Lit n) (c : Clause n) : Clause n :=
  c.filter (fun l' => !(c7bl_litEq l l'))

/-- Unit-propagation simplification of `φ` under forced literal `l`. -/
def c7bl_unitSimplify {n : Nat} (l : Lit n) : CNF n → CNF n
  | [] => []
  | c :: cs =>
    if c7bl_clauseContains l c then
      c7bl_unitSimplify l cs
    else
      c7bl_removeLit (c7bl_negLit l) c :: c7bl_unitSimplify l cs

/-- Clause subsumption: every literal in `c₁` appears in `c₂`. -/
def c7bl_subsumes {n : Nat} (c₁ c₂ : Clause n) : Prop :=
  ∀ l ∈ c₁, l ∈ c₂

/-- Clause tautology: contains both `l` and its negation `c7bl_negLit l`. -/
def c7bl_isTautology {n : Nat} (c : Clause n) : Prop :=
  ∃ l ∈ c, c7bl_negLit l ∈ c

/-- Binary resolution resolvent of `c₁` and `c₂` on pivot literal `p`. -/
def c7bl_resolvent {n : Nat} (p : Lit n) (c₁ c₂ : Clause n) : Clause n :=
  c7bl_removeLit p c₁ ++ c7bl_removeLit (c7bl_negLit p) c₂

/-- Multi-step 1-UIP resolution chain folding binary resolvents over `(pivot, antecedent)` steps. -/
def c7bl_resolveChain {n : Nat} : Clause n → List (Lit n × Clause n) → Clause n
  | c, [] => c
  | c, (p, ant) :: rest => c7bl_resolveChain (c7bl_resolvent p c ant) rest

/-- Constructive variable bijection on `Fin n`. -/
structure C7BLVarBij (n : Nat) where
  toFun : Fin n → Fin n
  invFun : Fin n → Fin n
  left_inv : ∀ i : Fin n, invFun (toFun i) = i
  right_inv : ∀ i : Fin n, toFun (invFun i) = i

/-- Permute a literal by a variable bijection. -/
def c7bl_permLit {n : Nat} (π : C7BLVarBij n) (l : Lit n) : Lit n :=
  (π.toFun l.1, l.2)

/-- Permute a clause by a variable bijection. -/
def c7bl_permClause {n : Nat} (π : C7BLVarBij n) (c : Clause n) : Clause n :=
  c.map (c7bl_permLit π)

/-- Permute a CNF formula by a variable bijection. -/
def c7bl_permCNF {n : Nat} (π : C7BLVarBij n) (φ : CNF n) : CNF n :=
  φ.map (c7bl_permClause π)

/-- Push forward an assignment through a variable bijection. -/
def c7bl_permAssign {n : Nat} (π : C7BLVarBij n) (a : Assignment n) : Assignment n :=
  fun i => a (π.invFun i)

/-- Parity (XOR fold) of a list of Booleans over GF(2). -/
def c7bl_xorList : List Bool → Bool
  | [] => false
  | b :: bs => xor b (c7bl_xorList bs)

/-- Candidate mechanism scored on both training and held-out oracles (scaled integers). -/
structure C7BLScoredCand where
  trainScore : Int
  heldOutScore : Int

/-- Held-out-gated Keep-or-Revert update rule. -/
def c7bl_keepOrRevert (best cand : C7BLScoredCand) : C7BLScoredCand :=
  if best.heldOutScore < cand.heldOutScore then cand else best

/-- Iterated bilevel evolution trace using Keep-or-Revert. -/
def c7bl_evolveTrace : C7BLScoredCand → List C7BLScoredCand → C7BLScoredCand
  | best, [] => best
  | best, c :: cs => c7bl_evolveTrace (c7bl_keepOrRevert best c) cs

/-- Unconstrained argmax selection maximizing training score alone. -/
def c7bl_selectMaxTrain : C7BLScoredCand → List C7BLScoredCand → C7BLScoredCand
  | best, [] => best
  | best, c :: cs =>
    c7bl_selectMaxTrain (if best.trainScore < c.trainScore then c else best) cs

/-- Zero-sum Elo rating update after a decisive match with integer step `delta`. -/
def c7bl_eloWinUpdate (rWin rLose delta : Int) : Int × Int :=
  (rWin + delta, rLose - delta)

/-- Deterministic tournament argmax over an arbitrary candidate pool. -/
def c7bl_tournamentWinner {α : Type} (rating : α → Int) : α → List α → α
  | best, [] => best
  | best, x :: xs =>
    c7bl_tournamentWinner rating (if rating best < rating x then x else best) xs

/-! ### Private Constructive Helper Lemmas -/

private theorem c7bl_verify_append {n : Nat} (φ ψ : CNF n) (a : Assignment n) :
    verifySolution (φ ++ ψ) a = (verifySolution φ a && verifySolution ψ a) := by
  unfold verifySolution
  simp only [List.all_append]

private theorem c7bl_satisfiable_iff_verify {n : Nat} (φ : CNF n) :
    Satisfiable φ ↔ ∃ a : Assignment n, verifySolution φ a = true := by
  constructor
  · rintro ⟨a, ha⟩
    exact ⟨a, (verifySolution_eq_true φ a).mpr ha⟩
  · rintro ⟨a, ha⟩
    exact satisfiable_of_verify ha

private theorem c7bl_litEq_eq_true {n : Nat} (l₁ l₂ : Lit n) :
    c7bl_litEq l₁ l₂ = true ↔ l₁ = l₂ := by
  unfold c7bl_litEq
  cases l₁ with
  | mk v₁ b₁ =>
    cases l₂ with
    | mk v₂ b₂ =>
      constructor
      · intro h
        rw [Bool.and_eq_true] at h
        have hv : v₁ = v₂ := Fin.ext (beq_iff_eq.mp h.1)
        have hb : b₁ = b₂ := beq_iff_eq.mp h.2
        subst hv
        subst hb
        rfl
      · intro h
        cases h
        simp only [beq_self_eq_true, Bool.and_self]

private theorem c7bl_evalLit_neg {n : Nat} (a : Assignment n) (l : Lit n) :
    evalLit a (c7bl_negLit l) = !(evalLit a l) := by
  unfold evalLit c7bl_negLit
  cases a l.1 <;> cases l.2 <;> rfl

private theorem c7bl_evalClause_removeLit_of_false {n : Nat} (a : Assignment n)
    (l : Lit n) (c : Clause n) (hFalse : evalLit a l = false) :
    evalClause a (c7bl_removeLit l c) = evalClause a c := by
  induction c with
  | nil => rfl
  | cons hd tl ih =>
    unfold evalClause c7bl_removeLit at ih ⊢
    cases hEq : c7bl_litEq l hd
    · simp only [List.filter_cons, hEq, Bool.not_false, ↓reduceIte, List.any_cons]
      rw [ih]
    · have hSame : l = hd := (c7bl_litEq_eq_true l hd).mp hEq
      subst hSame
      simp only [List.filter_cons, hEq, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
        List.any_cons, hFalse, Bool.false_or]
      exact ih

private theorem c7bl_evalClause_of_contains {n : Nat} (a : Assignment n)
    (l : Lit n) (c : Clause n)
    (hMem : c7bl_clauseContains l c = true) (hL : evalLit a l = true) :
    evalClause a c = true := by
  unfold c7bl_clauseContains at hMem
  rcases List.any_eq_true.mp hMem with ⟨l', hl'Mem, hl'Eq⟩
  have hSame : l = l' := (c7bl_litEq_eq_true l l').mp hl'Eq
  subst hSame
  unfold evalClause
  exact List.any_eq_true.mpr ⟨l, hl'Mem, hL⟩

private theorem c7bl_evalClause_subsumes {n : Nat} (a : Assignment n)
    (c₁ c₂ : Clause n) (hSub : c7bl_subsumes c₁ c₂) (h1 : evalClause a c₁ = true) :
    evalClause a c₂ = true := by
  rcases (evalClause_eq_true a c₁).mp h1 with ⟨l, hlMem, hlVal⟩
  exact (evalClause_eq_true a c₂).mpr ⟨l, hSub l hlMem, hlVal⟩

private theorem c7bl_filter_idem {α : Type} (p : α → Bool) (xs : List α) :
    (xs.filter p).filter p = xs.filter p := by
  induction xs with
  | nil => rfl
  | cons hd tl ih =>
    cases hp : p hd
    · simp only [List.filter_cons, hp, Bool.false_eq_true, ↓reduceIte, ih]
    · simp only [List.filter_cons, hp, ↓reduceIte, ih]

private theorem c7bl_perm_evalLit_fwd {n : Nat} (π : C7BLVarBij n)
    (a : Assignment n) (l : Lit n) :
    evalLit (c7bl_permAssign π a) (c7bl_permLit π l) = evalLit a l := by
  unfold evalLit c7bl_permAssign c7bl_permLit
  rw [π.left_inv l.1]

private theorem c7bl_perm_evalClause_fwd {n : Nat} (π : C7BLVarBij n)
    (a : Assignment n) (c : Clause n) :
    evalClause (c7bl_permAssign π a) (c7bl_permClause π c) = evalClause a c := by
  induction c with
  | nil => rfl
  | cons hd tl ih =>
    unfold evalClause c7bl_permClause at ih ⊢
    simp only [List.map_cons, List.any_cons, c7bl_perm_evalLit_fwd, ih]

private theorem c7bl_perm_evalLit_bwd {n : Nat} (π : C7BLVarBij n)
    (a : Assignment n) (l : Lit n) :
    evalLit (fun i => a (π.toFun i)) l = evalLit a (c7bl_permLit π l) := by
  rfl

private theorem c7bl_perm_evalClause_bwd {n : Nat} (π : C7BLVarBij n)
    (a : Assignment n) (c : Clause n) :
    evalClause (fun i => a (π.toFun i)) c = evalClause a (c7bl_permClause π c) := by
  induction c with
  | nil => rfl
  | cons hd tl ih =>
    unfold evalClause c7bl_permClause at ih ⊢
    simp only [List.map_cons, List.any_cons, c7bl_perm_evalLit_bwd, ih]

private theorem c7bl_perm_verify_bwd {n : Nat} (π : C7BLVarBij n)
    (a : Assignment n) (φ : CNF n) :
    verifySolution φ (fun i => a (π.toFun i)) = verifySolution (c7bl_permCNF π φ) a := by
  induction φ with
  | nil => rfl
  | cons hd tl ih =>
    unfold verifySolution c7bl_permCNF at ih ⊢
    simp only [List.map_cons, List.all_cons, c7bl_perm_evalClause_bwd, ih]

private theorem c7bl_xor_assoc (a b c : Bool) :
    xor (xor a b) c = xor a (xor b c) := by
  cases a <;> cases b <;> cases c <;> rfl

private theorem c7bl_keepOrRevert_ge_best (best cand : C7BLScoredCand) :
    best.heldOutScore ≤ (c7bl_keepOrRevert best cand).heldOutScore := by
  unfold c7bl_keepOrRevert
  split
  · omega
  · omega

private theorem c7bl_keepOrRevert_ge_cand (best cand : C7BLScoredCand) :
    cand.heldOutScore ≤ (c7bl_keepOrRevert best cand).heldOutScore := by
  unfold c7bl_keepOrRevert
  split
  · omega
  · omega

private theorem c7bl_selectMaxTrain_mem (best : C7BLScoredCand) (cs : List C7BLScoredCand) :
    c7bl_selectMaxTrain best cs ∈ best :: cs := by
  induction cs generalizing best with
  | nil =>
    exact List.Mem.head []
  | cons c rest ih =>
    unfold c7bl_selectMaxTrain
    split
    · have hMem := ih c
      exact List.Mem.tail best hMem
    · have hMem := ih best
      rcases List.mem_cons.mp hMem with hEq | hRest
      · rw [hEq]
        exact List.Mem.head (c :: rest)
      · exact List.Mem.tail best (List.Mem.tail c hRest)

private theorem c7bl_selectMaxTrain_ge_best (best : C7BLScoredCand) (cs : List C7BLScoredCand) :
    best.trainScore ≤ (c7bl_selectMaxTrain best cs).trainScore := by
  induction cs generalizing best with
  | nil =>
    unfold c7bl_selectMaxTrain
    omega
  | cons c rest ih =>
    unfold c7bl_selectMaxTrain
    split
    · have h1 := ih c
      omega
    · exact ih best

private theorem c7bl_selectMaxTrain_ge_mem (best : C7BLScoredCand) (cs : List C7BLScoredCand) :
    ∀ x ∈ cs, x.trainScore ≤ (c7bl_selectMaxTrain best cs).trainScore := by
  induction cs generalizing best with
  | nil =>
    intro x hx
    cases hx
  | cons c rest ih =>
    intro x hx
    unfold c7bl_selectMaxTrain
    cases hx with
    | head =>
      split
      · exact c7bl_selectMaxTrain_ge_best c rest
      · have h1 := c7bl_selectMaxTrain_ge_best best rest
        omega
    | tail _ hRest =>
      split
      · exact ih c x hRest
      · exact ih best x hRest

private theorem c7bl_tournamentWinner_mem {α : Type} (rating : α → Int)
    (best : α) (xs : List α) :
    c7bl_tournamentWinner rating best xs ∈ best :: xs := by
  induction xs generalizing best with
  | nil =>
    exact List.Mem.head []
  | cons x rest ih =>
    unfold c7bl_tournamentWinner
    split
    · exact List.Mem.tail best (ih x)
    · have hMem := ih best
      rcases List.mem_cons.mp hMem with hEq | hRest
      · rw [hEq]
        exact List.Mem.head (x :: rest)
      · exact List.Mem.tail best (List.Mem.tail x hRest)

private theorem c7bl_tournamentWinner_ge_best {α : Type} (rating : α → Int)
    (best : α) (xs : List α) :
    rating best ≤ rating (c7bl_tournamentWinner rating best xs) := by
  induction xs generalizing best with
  | nil =>
    unfold c7bl_tournamentWinner
    omega
  | cons x rest ih =>
    unfold c7bl_tournamentWinner
    split
    · have h1 := ih x
      omega
    · exact ih best

private theorem c7bl_tournamentWinner_ge_mem {α : Type} (rating : α → Int)
    (best : α) (xs : List α) :
    ∀ y ∈ xs, rating y ≤ rating (c7bl_tournamentWinner rating best xs) := by
  induction xs generalizing best with
  | nil =>
    intro y hy
    cases hy
  | cons x rest ih =>
    intro y hy
    unfold c7bl_tournamentWinner
    cases hy with
    | head =>
      split
      · exact c7bl_tournamentWinner_ge_best rating x rest
      · have h1 := c7bl_tournamentWinner_ge_best rating best rest
        omega
    | tail _ hRest =>
      split
      · exact ih x y hRest
      · exact ih best y hRest

/-! ### Part 1: Clause-Deletion Soundness (Theorems 1–4) -/

/-- Theorem 1: Appending an entailed learned-clause database never changes `verifySolution`. -/
theorem c7bl_learned_db_preserves_verify {n : Nat} (φ learned : CNF n) (a : Assignment n)
    (hEnt : c7bl_entailsCNF φ learned) :
    verifySolution (φ ++ learned) a = verifySolution φ a := by
  rw [c7bl_verify_append]
  cases hφ : verifySolution φ a
  · rfl
  · have hL : verifySolution learned a = true := by
      unfold verifySolution
      exact List.all_eq_true.mpr (fun c hc => hEnt c hc a hφ)
    rw [hL]
    rfl

/-- Theorem 2: Deleting any subset of learned clauses from an entailed database preserves `verifySolution`. -/
theorem c7bl_clause_deletion_preserves_verify {n : Nat} (φ learned learned' : CNF n)
    (a : Assignment n)
    (hEnt : c7bl_entailsCNF φ learned)
    (hSub : ∀ c ∈ learned', c ∈ learned) :
    verifySolution (φ ++ learned') a = verifySolution (φ ++ learned) a := by
  have hEnt' : c7bl_entailsCNF φ learned' := fun c hc => hEnt c (hSub c hc)
  rw [c7bl_learned_db_preserves_verify φ learned' a hEnt']
  rw [c7bl_learned_db_preserves_verify φ learned a hEnt]

/-- Theorem 3: Deleting any subset of learned clauses preserves exact equisatisfiability. -/
theorem c7bl_clause_deletion_equisatisfiable {n : Nat} (φ learned learned' : CNF n)
    (hEnt : c7bl_entailsCNF φ learned)
    (hSub : ∀ c ∈ learned', c ∈ learned) :
    (Satisfiable (φ ++ learned') ↔ Satisfiable φ) ∧
    (Satisfiable (φ ++ learned') ↔ Satisfiable (φ ++ learned)) := by
  have hEnt' : c7bl_entailsCNF φ learned' := fun c hc => hEnt c (hSub c hc)
  constructor
  · rw [c7bl_satisfiable_iff_verify, c7bl_satisfiable_iff_verify]
    constructor
    · rintro ⟨a, ha⟩
      rw [c7bl_learned_db_preserves_verify φ learned' a hEnt'] at ha
      exact ⟨a, ha⟩
    · rintro ⟨a, ha⟩
      refine ⟨a, ?_⟩
      rw [c7bl_learned_db_preserves_verify φ learned' a hEnt']
      exact ha
  · rw [c7bl_satisfiable_iff_verify, c7bl_satisfiable_iff_verify]
    constructor
    · rintro ⟨a, ha⟩
      rw [c7bl_clause_deletion_preserves_verify φ learned learned' a hEnt hSub] at ha
      exact ⟨a, ha⟩
    · rintro ⟨a, ha⟩
      refine ⟨a, ?_⟩
      rw [c7bl_clause_deletion_preserves_verify φ learned learned' a hEnt hSub]
      exact ha

/-- Theorem 4: Any computable learned-clause filter policy (`None`/`Size`/`LBD`/`Activity`/`Hybrid`) is equisatisfiable. -/
theorem c7bl_filter_deletion_equisatisfiable {n : Nat} (φ learned : CNF n)
    (keep : Clause n → Bool)
    (hEnt : c7bl_entailsCNF φ learned) :
    Satisfiable (φ ++ learned.filter keep) ↔ Satisfiable (φ ++ learned) := by
  have hSub : ∀ c ∈ learned.filter keep, c ∈ learned :=
    fun c hc => (List.mem_filter.mp hc).1
  exact (c7bl_clause_deletion_equisatisfiable φ learned (learned.filter keep) hEnt hSub).2

/-! ### Part 2: CDCL Restart Soundness (Theorems 5–6) -/

/-- Theorem 5: Restarting to level-0 forced literals preserves equisatisfiability with both base and learned DB. -/
theorem c7bl_restart_preserves_equisatisfiability {n : Nat} (st : C7BLCdclState n)
    (hEnt : c7bl_entailsCNF st.base st.learned)
    (hLvl0 : ∀ e ∈ st.trail, e.level = 0 →
      ∀ a : Assignment n, verifySolution st.base a = true → evalLit a e.lit = true) :
    (c7bl_stateSat (c7bl_restartState st) ↔ Satisfiable st.base) ∧
    (c7bl_stateSat (c7bl_restartState st) ↔ Satisfiable (st.base ++ st.learned)) := by
  have hBase : c7bl_stateSat (c7bl_restartState st) ↔ Satisfiable st.base := by
    rw [c7bl_satisfiable_iff_verify]
    constructor
    · rintro ⟨a, hVer, _⟩
      change verifySolution (st.base ++ st.learned) a = true at hVer
      rw [c7bl_learned_db_preserves_verify st.base st.learned a hEnt] at hVer
      exact ⟨a, hVer⟩
    · rintro ⟨a, hVer⟩
      refine ⟨a, ?_, ?_⟩
      · change verifySolution (st.base ++ st.learned) a = true
        rw [c7bl_learned_db_preserves_verify st.base st.learned a hEnt]
        exact hVer
      · intro e he
        have hFilt := List.mem_filter.mp he
        have hEq0 : e.level = 0 := Nat.eq_of_beq_eq_true hFilt.2
        exact hLvl0 e hFilt.1 hEq0 a hVer
  constructor
  · exact hBase
  · have hEq := (c7bl_clause_deletion_equisatisfiable st.base st.learned st.learned hEnt
      (fun _ hc => hc)).1
    exact Iff.trans hBase hEq.symm

/-- Theorem 6: Restarting is idempotent on solver states and monotone on state satisfiability. -/
theorem c7bl_restart_idempotent_and_monotone {n : Nat} (st : C7BLCdclState n) :
    c7bl_restartState (c7bl_restartState st) = c7bl_restartState st ∧
    (c7bl_stateSat st → c7bl_stateSat (c7bl_restartState st)) := by
  constructor
  · unfold c7bl_restartState c7bl_restartTrail
    simp only [c7bl_filter_idem]
  · rintro ⟨a, hVer, hExt⟩
    refine ⟨a, hVer, ?_⟩
    intro e he
    have hMem : e ∈ st.trail := (List.mem_filter.mp he).1
    exact hExt e hMem

/-! ### Part 3: Unit-Propagation Soundness (Theorems 7–9) -/

/-- Theorem 7: Every unit clause `[l]` in a satisfied formula forces `evalLit a l = true` and `a l.1 = l.2`. -/
theorem c7bl_unit_clause_forces_lit {n : Nat} {φ : CNF n} {a : Assignment n} {l : Lit n}
    (hVer : verifySolution φ a = true)
    (hUnit : ([l] : Clause n) ∈ φ) :
    evalLit a l = true ∧ a l.1 = l.2 := by
  have hAll := (verifySolution_eq_true φ a).mp hVer [l] hUnit
  rcases hAll with ⟨l', hl'Mem, hl'Val⟩
  have hSame : l' = l := List.mem_singleton.mp hl'Mem
  subst hSame
  exact ⟨(evalLit_eq_true a l').mpr hl'Val, hl'Val⟩

/-- Theorem 8: Unit simplification under a true literal `l` preserves `verifySolution` exactly. -/
theorem c7bl_unit_simplify_preserves_verify {n : Nat} (φ : CNF n) (l : Lit n) (a : Assignment n)
    (hL : evalLit a l = true) :
    verifySolution (c7bl_unitSimplify l φ) a = verifySolution φ a := by
  induction φ with
  | nil => rfl
  | cons c cs ih =>
    unfold c7bl_unitSimplify
    cases hc : c7bl_clauseContains l c
    · simp only [Bool.false_eq_true, ↓reduceIte]
      unfold verifySolution at ih ⊢
      simp only [List.all_cons]
      have hNegFalse : evalLit a (c7bl_negLit l) = false := by
        rw [c7bl_evalLit_neg, hL]
        rfl
      rw [c7bl_evalClause_removeLit_of_false a (c7bl_negLit l) c hNegFalse, ih]
    · simp only [↓reduceIte]
      have hSatC : evalClause a c = true := c7bl_evalClause_of_contains a l c hc hL
      unfold verifySolution at ih ⊢
      simp only [List.all_cons, hSatC, Bool.true_and, ih]

/-- Theorem 9: Unit propagation of `[l] ∈ φ` yields an equisatisfiable formula `[l] :: c7bl_unitSimplify l φ`. -/
theorem c7bl_unit_propagation_equisatisfiable {n : Nat} (φ : CNF n) (l : Lit n)
    (hUnit : ([l] : Clause n) ∈ φ) :
    Satisfiable φ ↔ Satisfiable ([l] :: c7bl_unitSimplify l φ) := by
  rw [c7bl_satisfiable_iff_verify, c7bl_satisfiable_iff_verify]
  constructor
  · rintro ⟨a, hVer⟩
    have hL : evalLit a l = true := (c7bl_unit_clause_forces_lit hVer hUnit).1
    refine ⟨a, ?_⟩
    unfold verifySolution
    simp only [List.all_cons]
    have hUnitEval : evalClause a [l] = true := by
      unfold evalClause
      simp only [List.any_cons, List.any_nil, hL, Bool.or_false]
    rw [hUnitEval, Bool.true_and]
    change verifySolution (c7bl_unitSimplify l φ) a = true
    rw [c7bl_unit_simplify_preserves_verify φ l a hL]
    exact hVer
  · rintro ⟨a, hVer⟩
    have hL : evalLit a l = true := (c7bl_unit_clause_forces_lit hVer (List.Mem.head _)).1
    unfold verifySolution at hVer
    simp only [List.all_cons, Bool.and_eq_true] at hVer
    have hSimp : verifySolution (c7bl_unitSimplify l φ) a = true := hVer.2
    rw [c7bl_unit_simplify_preserves_verify φ l a hL] at hSimp
    exact ⟨a, hSimp⟩

/-! ### Part 4: Subsumption, Tautology-Elimination & Vivification Soundness (Theorems 10–12) -/

/-- Theorem 10: Eliminating a clause `c₂` subsumed by `c₁ ∈ φ` preserves both `verifySolution` and `Satisfiable`. -/
theorem c7bl_subsumption_elimination_sound {n : Nat} (φ : CNF n) (c₁ c₂ : Clause n)
    (hMem : c₁ ∈ φ) (hSub : c7bl_subsumes c₁ c₂) :
    (∀ a : Assignment n, verifySolution (c₂ :: φ) a = verifySolution φ a) ∧
    (Satisfiable (c₂ :: φ) ↔ Satisfiable φ) := by
  have hVer : ∀ a : Assignment n, verifySolution (c₂ :: φ) a = verifySolution φ a := by
    intro a
    unfold verifySolution
    simp only [List.all_cons]
    cases hφ : φ.all (evalClause a)
    · simp only [Bool.and_false]
    · have hC1 : evalClause a c₁ = true := List.all_eq_true.mp hφ c₁ hMem
      have hC2 : evalClause a c₂ = true := c7bl_evalClause_subsumes a c₁ c₂ hSub hC1
      rw [hC2]
      rfl
  constructor
  · exact hVer
  · rw [c7bl_satisfiable_iff_verify, c7bl_satisfiable_iff_verify]
    constructor
    · rintro ⟨a, ha⟩
      rw [hVer a] at ha
      exact ⟨a, ha⟩
    · rintro ⟨a, ha⟩
      refine ⟨a, ?_⟩
      rw [hVer a]
      exact ha

/-- Theorem 11: Eliminating a tautological clause preserves evaluation, `verifySolution`, and `Satisfiable`. -/
theorem c7bl_tautology_elimination_sound {n : Nat} (φ : CNF n) (c : Clause n)
    (hTaut : c7bl_isTautology c) :
    (∀ a : Assignment n, evalClause a c = true) ∧
    (∀ a : Assignment n, verifySolution (c :: φ) a = verifySolution φ a) ∧
    (Satisfiable (c :: φ) ↔ Satisfiable φ) := by
  have hEval : ∀ a : Assignment n, evalClause a c = true := by
    intro a
    rcases hTaut with ⟨l, hlMem, hNegMem⟩
    cases ha : a l.1 <;> cases hb : l.2
    · exact (evalClause_eq_true a c).mpr ⟨l, hlMem, by rw [ha, hb]⟩
    · exact (evalClause_eq_true a c).mpr ⟨c7bl_negLit l, hNegMem, by
        unfold c7bl_negLit
        simp only [ha, hb, Bool.not_true]⟩
    · exact (evalClause_eq_true a c).mpr ⟨c7bl_negLit l, hNegMem, by
        unfold c7bl_negLit
        simp only [ha, hb, Bool.not_false]⟩
    · exact (evalClause_eq_true a c).mpr ⟨l, hlMem, by rw [ha, hb]⟩
  have hVer : ∀ a : Assignment n, verifySolution (c :: φ) a = verifySolution φ a := by
    intro a
    unfold verifySolution
    simp only [List.all_cons, hEval a, Bool.true_and]
  refine ⟨hEval, hVer, ?_⟩
  rw [c7bl_satisfiable_iff_verify, c7bl_satisfiable_iff_verify]
  constructor
  · rintro ⟨a, ha⟩
    rw [hVer a] at ha
    exact ⟨a, ha⟩
  · rintro ⟨a, ha⟩
    refine ⟨a, ?_⟩
    rw [hVer a]
    exact ha

/-- Theorem 12: Vivification strengthening (replacing `c` with entailed subclause `c'`) is equisatisfiable. -/
theorem c7bl_vivification_strengthen_sound {n : Nat} (φ : CNF n) (c c' : Clause n)
    (hSub : c7bl_subsumes c' c)
    (hEnt : c7bl_entailsClause (c :: φ) c') :
    (∀ a : Assignment n, verifySolution (c' :: φ) a = verifySolution (c :: φ) a) ∧
    (Satisfiable (c' :: φ) ↔ Satisfiable (c :: φ)) := by
  have hVer : ∀ a : Assignment n, verifySolution (c' :: φ) a = verifySolution (c :: φ) a := by
    intro a
    unfold verifySolution
    simp only [List.all_cons]
    cases hc' : evalClause a c' <;> cases hc : evalClause a c <;> cases hφ : φ.all (evalClause a)
    · rfl
    · rfl
    · rfl
    · have hSat : verifySolution (c :: φ) a = true := by
        unfold verifySolution
        simp only [List.all_cons, hc, hφ, Bool.and_self]
      have hMust := hEnt a hSat
      rw [hc'] at hMust
      cases hMust
    · rfl
    · have hMust := c7bl_evalClause_subsumes a c' c hSub hc'
      rw [hc] at hMust
      cases hMust
    · rfl
    · rfl
  constructor
  · exact hVer
  · rw [c7bl_satisfiable_iff_verify, c7bl_satisfiable_iff_verify]
    constructor
    · rintro ⟨a, ha⟩
      rw [hVer a] at ha
      exact ⟨a, ha⟩
    · rintro ⟨a, ha⟩
      refine ⟨a, ?_⟩
      rw [hVer a]
      exact ha

/-! ### Part 5: Binary Resolution & 1-UIP Conflict-Analysis Soundness (Theorems 13–14) -/

/-- Theorem 13: Binary resolution rule is constructively sound for every assignment. -/
theorem c7bl_resolution_resolvent_sound {n : Nat} (a : Assignment n) (p : Lit n)
    (c₁ c₂ : Clause n)
    (h₁ : evalClause a c₁ = true)
    (h₂ : evalClause a c₂ = true) :
    evalClause a (c7bl_resolvent p c₁ c₂) = true := by
  unfold c7bl_resolvent evalClause
  rw [List.any_append]
  cases hp : evalLit a p
  · have hLeft : evalClause a (c7bl_removeLit p c₁) = true := by
      rw [c7bl_evalClause_removeLit_of_false a p c₁ hp]
      exact h₁
    unfold evalClause at hLeft
    rw [hLeft]
    rfl
  · have hNegFalse : evalLit a (c7bl_negLit p) = false := by
      rw [c7bl_evalLit_neg, hp]
      rfl
    have hRight : evalClause a (c7bl_removeLit (c7bl_negLit p) c₂) = true := by
      rw [c7bl_evalClause_removeLit_of_false a (c7bl_negLit p) c₂ hNegFalse]
      exact h₂
    unfold evalClause at hRight
    rw [hRight, Bool.or_true]

/-- Theorem 14: Any 1-UIP conflict resolution chain starting from entailed clauses yields an entailed clause. -/
theorem c7bl_uip_chain_entailed {n : Nat} (φ : CNF n) (c0 : Clause n)
    (steps : List (Lit n × Clause n))
    (h0 : c7bl_entailsClause φ c0)
    (hSteps : ∀ step ∈ steps, c7bl_entailsClause φ step.2) :
    c7bl_entailsClause φ (c7bl_resolveChain c0 steps) ∧
    (Satisfiable (c7bl_resolveChain c0 steps :: φ) ↔ Satisfiable φ) := by
  have hChain : ∀ (cur : Clause n) (st : List (Lit n × Clause n)),
      c7bl_entailsClause φ cur →
      (∀ s ∈ st, c7bl_entailsClause φ s.2) →
      c7bl_entailsClause φ (c7bl_resolveChain cur st) := by
    intro cur st
    induction st generalizing cur with
    | nil =>
      intro hCur _
      exact hCur
    | cons hd tl ih =>
      intro hCur hAll
      cases hd with
      | mk p ant =>
        have hAnt : c7bl_entailsClause φ ant := hAll (p, ant) (List.Mem.head tl)
        have hNext : c7bl_entailsClause φ (c7bl_resolvent p cur ant) := by
          intro a hVer
          exact c7bl_resolution_resolvent_sound a p cur ant (hCur a hVer) (hAnt a hVer)
        exact ih (c7bl_resolvent p cur ant) hNext (fun s hs => hAll s (List.Mem.tail _ hs))
  have hFinal := hChain c0 steps h0 hSteps
  constructor
  · exact hFinal
  · rw [c7bl_satisfiable_iff_verify, c7bl_satisfiable_iff_verify]
    constructor
    · rintro ⟨a, ha⟩
      unfold verifySolution at ha
      simp only [List.all_cons, Bool.and_eq_true] at ha
      exact ⟨a, ha.2⟩
    · rintro ⟨a, ha⟩
      refine ⟨a, ?_⟩
      unfold verifySolution
      simp only [List.all_cons, Bool.and_eq_true]
      exact ⟨hFinal a ha, ha⟩

/-! ### Part 6: Symmetry-Breaking & XOR-Parity Escalation Soundness (Theorems 15–17) -/

/-- Theorem 15: Any variable bijection preserves `verifySolution` and `Satisfiable` on permuted CNFs. -/
theorem c7bl_symmetry_preserves_satisfiable {n : Nat} (π : C7BLVarBij n) (φ : CNF n) :
    (∀ a : Assignment n, verifySolution (c7bl_permCNF π φ) (c7bl_permAssign π a) = verifySolution φ a) ∧
    (Satisfiable (c7bl_permCNF π φ) ↔ Satisfiable φ) := by
  have hFwd : ∀ a : Assignment n,
      verifySolution (c7bl_permCNF π φ) (c7bl_permAssign π a) = verifySolution φ a := by
    intro a
    induction φ with
    | nil => rfl
    | cons hd tl ih =>
      unfold verifySolution c7bl_permCNF at ih ⊢
      simp only [List.map_cons, List.all_cons, c7bl_perm_evalClause_fwd, ih]
  constructor
  · exact hFwd
  · rw [c7bl_satisfiable_iff_verify, c7bl_satisfiable_iff_verify]
    constructor
    · rintro ⟨a, ha⟩
      refine ⟨fun i => a (π.toFun i), ?_⟩
      rw [c7bl_perm_verify_bwd π a φ]
      exact ha
    · rintro ⟨a, ha⟩
      refine ⟨c7bl_permAssign π a, ?_⟩
      rw [hFwd a]
      exact ha

/-- Theorem 16: GF(2) parity fold distributes over list append and cancels doubled edge lists to `false`. -/
theorem c7bl_xor_list_append_and_double_zero (xs ys : List Bool) :
    c7bl_xorList (xs ++ ys) = xor (c7bl_xorList xs) (c7bl_xorList ys) ∧
    c7bl_xorList (xs ++ xs) = false := by
  have hApp : ∀ as bs : List Bool,
      c7bl_xorList (as ++ bs) = xor (c7bl_xorList as) (c7bl_xorList bs) := by
    intro as bs
    induction as with
    | nil =>
      simp only [List.nil_append, c7bl_xorList, Bool.false_xor]
    | cons hd tl ih =>
      rw [List.cons_append]
      change xor hd (c7bl_xorList (tl ++ bs)) = xor (xor hd (c7bl_xorList tl)) (c7bl_xorList bs)
      rw [ih, c7bl_xor_assoc]
  constructor
  · exact hApp xs ys
  · rw [hApp xs xs]
    cases c7bl_xorList xs <;> rfl

/-- Theorem 17: Eliminating a shared pivot variable `b` between two GF(2) XOR equations is sound. -/
theorem c7bl_xor_gaussian_pivot_sound (b x y r₁ r₂ : Bool)
    (h₁ : xor b x = r₁) (h₂ : xor b y = r₂) :
    xor x y = xor r₁ r₂ := by
  subst h₁
  subst h₂
  cases b <;> cases x <;> cases y <;> rfl

/-! ### Part 7: Bilevel Keep-or-Revert, Optimism-Gap & Elo Tournament Bounds (Theorems 18–20) -/

/-- Theorem 18: Held-out-gated Keep-or-Revert evolution monotonically improves or preserves the best held-out score. -/
theorem c7bl_bilevel_keep_or_revert_monotone (init : C7BLScoredCand)
    (trace : List C7BLScoredCand) :
    init.heldOutScore ≤ (c7bl_evolveTrace init trace).heldOutScore ∧
    (∀ c ∈ trace, c.heldOutScore ≤ (c7bl_evolveTrace init trace).heldOutScore) := by
  have hInit : ∀ (b : C7BLScoredCand) (tr : List C7BLScoredCand),
      b.heldOutScore ≤ (c7bl_evolveTrace b tr).heldOutScore := by
    intro b tr
    induction tr generalizing b with
    | nil =>
      unfold c7bl_evolveTrace
      omega
    | cons hd tl ih =>
      unfold c7bl_evolveTrace
      have hStep := c7bl_keepOrRevert_ge_best b hd
      have hRest := ih (c7bl_keepOrRevert b hd)
      omega
  have hMem : ∀ (b : C7BLScoredCand) (tr : List C7BLScoredCand),
      ∀ c ∈ tr, c.heldOutScore ≤ (c7bl_evolveTrace b tr).heldOutScore := by
    intro b tr
    induction tr generalizing b with
    | nil =>
      intro c hc
      cases hc
    | cons hd tl ih =>
      intro c hc
      unfold c7bl_evolveTrace
      cases hc with
      | head =>
        have hStep := c7bl_keepOrRevert_ge_cand b hd
        have hRest := hInit (c7bl_keepOrRevert b hd) tl
        omega
      | tail _ hTail =>
        exact ih (c7bl_keepOrRevert b hd) c hTail
  exact ⟨hInit init trace, hMem init trace⟩

/-- Theorem 19: Winner's-Curse optimism gap lower bound and `2ε` held-out regret bound under train argmax. -/
theorem c7bl_selection_optimism_gap_and_regret (c0 : C7BLScoredCand)
    (cs : List C7BLScoredCand) (trueCap delta eps : Int) :
    ((∀ c ∈ c0 :: cs, c.heldOutScore ≤ trueCap) →
     (∃ c ∈ c0 :: cs, trueCap + delta ≤ c.trainScore) →
     delta ≤ (c7bl_selectMaxTrain c0 cs).trainScore - (c7bl_selectMaxTrain c0 cs).heldOutScore) ∧
    ((∀ c ∈ c0 :: cs, c.heldOutScore - eps ≤ c.trainScore ∧ c.trainScore ≤ c.heldOutScore + eps) →
     ∀ c ∈ c0 :: cs, c.heldOutScore ≤ (c7bl_selectMaxTrain c0 cs).heldOutScore + 2 * eps) := by
  have hSelMem : c7bl_selectMaxTrain c0 cs ∈ c0 :: cs := c7bl_selectMaxTrain_mem c0 cs
  have hSelGe : ∀ c ∈ c0 :: cs, c.trainScore ≤ (c7bl_selectMaxTrain c0 cs).trainScore := by
    intro c hc
    cases hc with
    | head => exact c7bl_selectMaxTrain_ge_best c0 cs
    | tail _ hTail => exact c7bl_selectMaxTrain_ge_mem c0 cs c hTail
  constructor
  · intro hCap hOver
    rcases hOver with ⟨cStar, hcStarMem, hcStarTrain⟩
    have hSelCap : (c7bl_selectMaxTrain c0 cs).heldOutScore ≤ trueCap :=
      hCap (c7bl_selectMaxTrain c0 cs) hSelMem
    have hSelDominates : cStar.trainScore ≤ (c7bl_selectMaxTrain c0 cs).trainScore :=
      hSelGe cStar hcStarMem
    omega
  · intro hEps c hc
    have hSelBound := hEps (c7bl_selectMaxTrain c0 cs) hSelMem
    have hCBound := hEps c hc
    have hSelDominates : c.trainScore ≤ (c7bl_selectMaxTrain c0 cs).trainScore :=
      hSelGe c hc
    have hC1 : c.heldOutScore - eps ≤ c.trainScore := hCBound.1
    have hS2 : (c7bl_selectMaxTrain c0 cs).trainScore ≤ (c7bl_selectMaxTrain c0 cs).heldOutScore + eps :=
      hSelBound.2
    omega

/-- Theorem 20: Elo rating transitivity, zero-sum conservation, spread expansion, and tournament dominance. -/
theorem c7bl_elo_tournament_dominance_and_conservation {α : Type}
    (rating : α → Int) (init : α) (pool : List α)
    (a b c : α) (rW rL delta : Int) :
    (rating c < rating b → rating b < rating a → rating c < rating a) ∧
    ((c7bl_eloWinUpdate rW rL delta).1 + (c7bl_eloWinUpdate rW rL delta).2 = rW + rL) ∧
    (rL ≤ rW → 0 ≤ delta →
      (c7bl_eloWinUpdate rW rL delta).2 ≤ (c7bl_eloWinUpdate rW rL delta).1 ∧
      (c7bl_eloWinUpdate rW rL delta).1 - (c7bl_eloWinUpdate rW rL delta).2 = (rW - rL) + 2 * delta) ∧
    (c7bl_tournamentWinner rating init pool ∈ init :: pool ∧
     ∀ x ∈ init :: pool, rating x ≤ rating (c7bl_tournamentWinner rating init pool)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hcb hba
    omega
  · unfold c7bl_eloWinUpdate
    omega
  · intro hOrder hDelta
    unfold c7bl_eloWinUpdate
    constructor
    · omega
    · omega
  · constructor
    · exact c7bl_tournamentWinner_mem rating init pool
    · intro x hx
      cases hx with
      | head => exact c7bl_tournamentWinner_ge_best rating init pool
      | tail _ hTail => exact c7bl_tournamentWinner_ge_mem rating init pool x hTail

end PnpLab
