/-
  PnpLab.LRATCert — Constructive Lean 4.14.0 Verified LRAT Kernel Proof Checker
  & Live Kernel UNSAT Certifications (Wave 32, Campaign 3 Option 3: H-334 & H-335)

  Zero-dependency constructive module built strictly on `PnpLab.Basic` and
  `PnpLab.Resolution` (Lean 4.14.0 stdlib `Init` only; ZERO `sorry`, ZERO custom
  `axiom`, ZERO `native_decide`, ZERO `Classical.choice`, `autoImplicit := false`).

  Contents:
  1. `ClauseMap`: structurally recursive, constructor-forced binary radix trie
     (`O(log N)` lookup, insertion, and deletion inside the pure Lean 4 kernel
     reducer with zero thunk accumulation and zero `WellFounded.fix`).
  2. `checkRUPHints` & `checkRUPHints_sound`: strict hint-only RUP verification
     over `CNF n`, constructively proved sound (`evalClause a c = true`).
  3. `LRATStep` (`add` & `del`), `checkLRAT`, & `checkLRAT_sound`: full LRAT
     checker supporting sound clause deletions (`d`) and deriving `¬ Satisfiable φ`.
  4. `ProofTree`, `NatLRATStep`, `checkNatLRATTree`, & `checkNatLRATTree_sound`:
     balanced-tree `O(log L)`-stack pure-`Nat` accelerated LRAT kernel engine
     constructively bridged to `PnpLab.Basic.Satisfiable φ.toList`.
  5. Live Lean 4.14.0 kernel UNSAT certifications piped directly from our fused
     C99 super-solver `c_cdcl_super.c`:
     - `php3_lrat_unsat` (`PHP_3`: 12 vars, 22 clauses, 9 adds + 6 dels, direct `checkLRAT_sound`)
     - `php4_lrat_unsat` (`PHP_4`: 20 vars, 45 clauses, 30 adds + 17 dels)
     - `vdw_4_4_35_lrat_unsat` (`W(2; 4, 4) = 35` mirror+color-broken: 35 vars, 376 clauses, 107 adds + 93 dels)
     - `php5_lrat_unsat` (`PHP_5`: 30 vars, 81 clauses, 155 adds + 80 dels)
-/

import PnpLab.Basic
import PnpLab.Resolution

namespace PnpLab

/-! ### Part 1: Constructor-Forced Structurally Recursive Binary Radix Trie `ClauseMap` -/

/-- Binary radix trie mapping clause/variable `Nat` keys to `Option α`.
    Structurally recursive via a constant bit-budget (`trieFuel = 12`),
    giving `O(log k)` pure kernel reduction with zero `WellFounded.fix`. -/
inductive ClauseMap (α : Type) where
  | empty : ClauseMap α
  | node  : Option α → ClauseMap α → ClauseMap α → ClauseMap α

/-- Zero-typeclass structurally recursive radix-2 lookup. -/
def ClauseMap.getAux {α : Type} : Nat → ClauseMap α → Nat → Option α
  | _, .empty, _ => none
  | 0, .node v _ _, _ => v
  | fuel + 1, .node v l r, k =>
    match Nat.beq k 0 with
    | true => v
    | false =>
      match Nat.beq (Nat.mod k 2) 1 with
      | true => ClauseMap.getAux fuel l (Nat.div k 2)
      | false => ClauseMap.getAux fuel r (Nat.div k 2)

/-- Zero-typeclass constructor-forced radix-2 update (`some x` inserts, `none` deletes).
    Matching on child constructors eliminates lazy thunk stacking in the Lean 4 kernel. -/
def ClauseMap.setAux {α : Type} : Nat → ClauseMap α → Nat → Option α → ClauseMap α
  | 0, .empty, _, x => .node x .empty .empty
  | 0, .node _ l r, _, x => .node x l r
  | fuel + 1, .empty, k, x =>
    match Nat.beq k 0 with
    | true => .node x .empty .empty
    | false =>
      match Nat.beq (Nat.mod k 2) 1 with
      | true =>
        match ClauseMap.setAux fuel .empty (Nat.div k 2) x with
        | .empty => .node none .empty .empty
        | .node v' l' r' => .node none (.node v' l' r') .empty
      | false =>
        match ClauseMap.setAux fuel .empty (Nat.div k 2) x with
        | .empty => .node none .empty .empty
        | .node v' l' r' => .node none .empty (.node v' l' r')
  | fuel + 1, .node v l r, k, x =>
    match Nat.beq k 0 with
    | true => .node x l r
    | false =>
      match Nat.beq (Nat.mod k 2) 1 with
      | true =>
        match ClauseMap.setAux fuel l (Nat.div k 2) x with
        | .empty => .node v .empty r
        | .node v' l' r' => .node v (.node v' l' r') r
      | false =>
        match ClauseMap.setAux fuel r (Nat.div k 2) x with
        | .empty => .node v l .empty
        | .node v' l' r' => .node v l (.node v' l' r')

/-- Default bit-budget for `ClauseMap` (collision-free up to 1,023 keys;
    sound unconditionally for all `Nat` keys). -/
abbrev trieFuel : Nat := 10

/-- Lookup key `k` in `ClauseMap`. -/
def ClauseMap.get {α : Type} (m : ClauseMap α) (k : Nat) : Option α :=
  ClauseMap.getAux trieFuel m k

/-- Insert (`some x`) or delete (`none`) key `k` in `ClauseMap`. -/
def ClauseMap.set {α : Type} (m : ClauseMap α) (k : Nat) (x : Option α) : ClauseMap α :=
  ClauseMap.setAux trieFuel m k x

private theorem ClauseMap.getAux_empty {α : Type} (fuel k : Nat) :
    ClauseMap.getAux fuel (.empty : ClauseMap α) k = none := by
  cases fuel <;> rfl

private theorem ClauseMap.setAux_id_match {α : Type} (t : ClauseMap α) :
    (match t with | .empty => .empty | .node v l r => .node v l r) = t := by
  cases t <;> rfl

/-- Core constructive soundness invariant for `ClauseMap`: any value read back after
    `setAux` is either the newly written value `x` or was already stored at `j`. -/
theorem ClauseMap.getAux_setAux_cases {α : Type} :
    ∀ (fuel : Nat) (m : ClauseMap α) (k j : Nat) (x : Option α) (c : α),
      ClauseMap.getAux fuel (ClauseMap.setAux fuel m k x) j = some c →
      x = some c ∨ ClauseMap.getAux fuel m j = some c
  | 0, .empty, _, _, _, _, h => Or.inl h
  | 0, .node _ _ _, _, _, _, _, h => Or.inl h
  | fuel + 1, .empty, k, j, x, c, h => by
    cases hk0 : Nat.beq k 0 with
    | true =>
      simp only [ClauseMap.setAux, hk0, ClauseMap.getAux] at h
      cases hj0 : Nat.beq j 0 with
      | true => simp only [hj0] at h; exact Or.inl h
      | false =>
        simp only [hj0] at h
        cases hj1 : Nat.beq (Nat.mod j 2) 1 <;>
          simp only [hj1, ClauseMap.getAux_empty] at h <;> cases h
    | false =>
      cases hk1 : Nat.beq (Nat.mod k 2) 1 with
      | true =>
        simp only [ClauseMap.setAux, hk0, hk1] at h
        cases hSub : ClauseMap.setAux fuel .empty (Nat.div k 2) x with
        | empty =>
          rw [hSub] at h
          simp only [ClauseMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; cases h
          | false =>
            simp only [hj0] at h
            cases hj1 : Nat.beq (Nat.mod j 2) 1 <;>
              simp only [hj1, ClauseMap.getAux_empty] at h <;> cases h
        | node v' l' r' =>
          rw [hSub] at h
          simp only [ClauseMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; cases h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1] at h
              rw [← hSub] at h
              rcases ClauseMap.getAux_setAux_cases fuel .empty (Nat.div k 2) (Nat.div j 2) x c h with hx | hOld
              · exact Or.inl hx
              · rw [ClauseMap.getAux_empty] at hOld; cases hOld
            | false =>
              simp only [hj0, hj1, ClauseMap.getAux_empty] at h; cases h
      | false =>
        simp only [ClauseMap.setAux, hk0, hk1] at h
        cases hSub : ClauseMap.setAux fuel .empty (Nat.div k 2) x with
        | empty =>
          rw [hSub] at h
          simp only [ClauseMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; cases h
          | false =>
            simp only [hj0] at h
            cases hj1 : Nat.beq (Nat.mod j 2) 1 <;>
              simp only [hj1, ClauseMap.getAux_empty] at h <;> cases h
        | node v' l' r' =>
          rw [hSub] at h
          simp only [ClauseMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; cases h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1, ClauseMap.getAux_empty] at h; cases h
            | false =>
              simp only [hj0, hj1] at h
              rw [← hSub] at h
              rcases ClauseMap.getAux_setAux_cases fuel .empty (Nat.div k 2) (Nat.div j 2) x c h with hx | hOld
              · exact Or.inl hx
              · rw [ClauseMap.getAux_empty] at hOld; cases hOld
  | fuel + 1, .node v l r, k, j, x, c, h => by
    cases hk0 : Nat.beq k 0 with
    | true =>
      simp only [ClauseMap.setAux, hk0, ClauseMap.getAux] at h
      cases hj0 : Nat.beq j 0 with
      | true => simp only [hj0] at h; exact Or.inl h
      | false =>
        simp only [hj0] at h
        right
        simp only [ClauseMap.getAux, hj0]
        exact h
    | false =>
      cases hk1 : Nat.beq (Nat.mod k 2) 1 with
      | true =>
        simp only [ClauseMap.setAux, hk0, hk1] at h
        cases hSub : ClauseMap.setAux fuel l (Nat.div k 2) x with
        | empty =>
          rw [hSub] at h
          simp only [ClauseMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true =>
            simp only [hj0] at h
            right; simp only [ClauseMap.getAux, hj0]; exact h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1, ClauseMap.getAux_empty] at h; cases h
            | false =>
              simp only [hj0, hj1] at h
              right; simp only [ClauseMap.getAux, hj0, hj1]; exact h
        | node v' l' r' =>
          rw [hSub] at h
          simp only [ClauseMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true =>
            simp only [hj0] at h
            right; simp only [ClauseMap.getAux, hj0]; exact h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1] at h
              rw [← hSub] at h
              rcases ClauseMap.getAux_setAux_cases fuel l (Nat.div k 2) (Nat.div j 2) x c h with hx | hOld
              · exact Or.inl hx
              · right; simp only [ClauseMap.getAux, hj0, hj1]; exact hOld
            | false =>
              simp only [hj0, hj1] at h
              right; simp only [ClauseMap.getAux, hj0, hj1]; exact h
      | false =>
        simp only [ClauseMap.setAux, hk0, hk1] at h
        cases hSub : ClauseMap.setAux fuel r (Nat.div k 2) x with
        | empty =>
          rw [hSub] at h
          simp only [ClauseMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true =>
            simp only [hj0] at h
            right; simp only [ClauseMap.getAux, hj0]; exact h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1] at h
              right; simp only [ClauseMap.getAux, hj0, hj1]; exact h
            | false =>
              simp only [hj0, hj1, ClauseMap.getAux_empty] at h; cases h
        | node v' l' r' =>
          rw [hSub] at h
          simp only [ClauseMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true =>
            simp only [hj0] at h
            right; simp only [ClauseMap.getAux, hj0]; exact h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1] at h
              right; simp only [ClauseMap.getAux, hj0, hj1]; exact h
            | false =>
              simp only [hj0, hj1] at h
              rw [← hSub] at h
              rcases ClauseMap.getAux_setAux_cases fuel r (Nat.div k 2) (Nat.div j 2) x c h with hx | hOld
              · exact Or.inl hx
              · right; simp only [ClauseMap.getAux, hj0, hj1]; exact hOld

theorem ClauseMap.get_set_cases {α : Type} (m : ClauseMap α) (k j : Nat)
    (x : Option α) (c : α)
    (h : (m.set k x).get j = some c) :
    x = some c ∨ m.get j = some c :=
  ClauseMap.getAux_setAux_cases trieFuel m k j x c h

/-! ### Part 2: Direct `CNF n` LRAT Proof Checker (`checkRUPHints_sound`, `checkLRAT_sound`) -/

/-- Every active clause currently stored in `db` is satisfied by assignment `a`. -/
def MapSat {n : Nat} (a : Assignment n) (db : ClauseMap (Clause n)) : Prop :=
  ∀ (k : Nat) (c : Clause n), db.get k = some c → SatisfiesClause a c

/-- Every literal in the RUP partial assignment list holds under `a`. -/
def AsgnListConsistent {n : Nat} (a : Assignment n) (asgn : List (Lit n)) : Prop :=
  ∀ l ∈ asgn, a l.1 = l.2

/-- Result of scanning a hinted clause under a partial assignment. -/
inductive ScanRes (α : Type) where
  | sat   : ScanRes α
  | confl : ScanRes α
  | unit  : α → ScanRes α
  | multi : ScanRes α

private def boolEq : Bool → Bool → Bool
  | true, true => true
  | false, false => true
  | _, _ => false

private def findLitVal {n : Nat} (v : Nat) : List (Lit n) → Option Bool
  | [] => none
  | l :: rest =>
    match Nat.beq l.1.val v with
    | true => some l.2
    | false => findLitVal v rest

private def litEq {n : Nat} (a b : Lit n) : Bool :=
  match Nat.beq a.1.val b.1.val with
  | true => boolEq a.2 b.2
  | false => false

/-- Scan a hinted clause `hc` under `asgn : List (Lit n)`. -/
def scanClause {n : Nat} (asgn : List (Lit n)) :
    Clause n → Option (Lit n) → ScanRes (Lit n)
  | [], none => .confl
  | [], some u => .unit u
  | l :: rest, acc =>
    match findLitVal l.1.val asgn with
    | some b =>
      match boolEq b l.2 with
      | true => .sat
      | false => scanClause asgn rest acc
    | none =>
      match acc with
      | none => scanClause asgn rest (some l)
      | some w =>
        match litEq w l with
        | true => scanClause asgn rest (some w)
        | false => .multi

/-- Assume the negation of every literal in `c`; returns `none` iff `c` is a tautology. -/
def assumeNegClause {n : Nat} (asgn : List (Lit n)) :
    Clause n → Option (List (Lit n))
  | [] => some asgn
  | l :: rest =>
    match findLitVal l.1.val asgn with
    | some b =>
      match boolEq b (!l.2) with
      | true => assumeNegClause asgn rest
      | false => none
    | none => assumeNegClause ((l.1, !l.2) :: asgn) rest

/-- Walk the explicit hint list in forward unit-propagation order. -/
def checkRUPHintsAux {n : Nat} (db : ClauseMap (Clause n))
    (asgn : List (Lit n)) : List Nat → Bool
  | [] => false
  | hid :: rest =>
    match db.get hid with
    | none => false
    | some hc =>
      match scanClause asgn hc none with
      | .confl => rest.isEmpty
      | .unit u => checkRUPHintsAux db (u :: asgn) rest
      | _ => false

/-- Top-level strict hint-only RUP check for clause `c` using `hints`. -/
def checkRUPHints {n : Nat} (db : ClauseMap (Clause n))
    (c : Clause n) (hints : List Nat) : Bool :=
  match assumeNegClause [] c with
  | none => true
  | some asgn => checkRUPHintsAux db asgn hints

/-- A single LRAT proof step: antecedent-hinted RUP addition or clause deletion. -/
inductive LRATStep (n : Nat) where
  | add (cid : Nat) (clause : Clause n) (hints : List Nat) : LRATStep n
  | del (cids : List Nat) : LRATStep n

/-- Delete a list of clause IDs from `db`. -/
def deleteCids {n : Nat} (db : ClauseMap (Clause n)) : List Nat → ClauseMap (Clause n)
  | [] => db
  | cid :: rest =>
    match db.set cid none with
    | .empty => deleteCids .empty rest
    | .node v l r => deleteCids (.node v l r) rest

/-- Load a CNF formula into `ClauseMap` at sequential 0-indexed IDs. -/
def initClauseMapAux {n : Nat} (idx : Nat) (db : ClauseMap (Clause n)) :
    CNF n → ClauseMap (Clause n)
  | [] => db
  | c :: rest =>
    match db.set idx (some c) with
    | .empty => initClauseMapAux (idx + 1) .empty rest
    | .node v l r => initClauseMapAux (idx + 1) (.node v l r) rest

/-- Initialize the active LRAT clause map from `φ`. -/
def initClauseMap {n : Nat} (φ : CNF n) : ClauseMap (Clause n) :=
  initClauseMapAux 0 .empty φ

/-- Execute an LRAT proof (`add` and `del`), returning `true` iff every `add` passes
    strict hint-only RUP verification and the empty clause `[]` is derived. -/
def checkLRATAux {n : Nat} (db : ClauseMap (Clause n)) (derivedEmpty : Bool) :
    List (LRATStep n) → Bool
  | [] => derivedEmpty
  | .del cids :: rest =>
    match deleteCids db cids with
    | .empty => checkLRATAux .empty derivedEmpty rest
    | .node v l r => checkLRATAux (.node v l r) derivedEmpty rest
  | .add cid c hints :: rest =>
    match checkRUPHints db c hints with
    | false => false
    | true =>
      match db.set cid (some c) with
      | .empty => checkLRATAux .empty (derivedEmpty || c.isEmpty) rest
      | .node v l r => checkLRATAux (.node v l r) (derivedEmpty || c.isEmpty) rest

/-- Top-level executable LRAT UNSAT certificate checker for formula `φ` and proof `pf`. -/
def checkLRAT {n : Nat} (φ : CNF n) (pf : List (LRATStep n)) : Bool :=
  checkLRATAux (initClauseMap φ) (φ.any List.isEmpty) pf

private theorem boolEq_eq_true (a b : Bool) : boolEq a b = true ↔ a = b := by
  cases a <;> cases b <;> simp [boolEq]

private theorem litEq_eq_true {n : Nat} (a b : Lit n) : litEq a b = true → a = b := by
  intro h
  unfold litEq at h
  cases hv : Nat.beq a.1.val b.1.val with
  | false => rw [hv] at h; cases h
  | true =>
    rw [hv] at h
    have h1 : a.1 = b.1 := Fin.ext (Nat.eq_of_beq_eq_true hv)
    have h2 : a.2 = b.2 := (boolEq_eq_true a.2 b.2).mp h
    cases a; cases b
    simp only [Prod.mk.injEq]
    exact ⟨h1, h2⟩

private theorem findLitVal_sound {n : Nat} (a : Assignment n) :
    ∀ (asgn : List (Lit n)) (v : Fin n) (b : Bool),
      AsgnListConsistent a asgn →
      findLitVal v.val asgn = some b →
      a v = b
  | [], _, _, _, h => by cases h
  | l :: rest, v, b, hCons, h => by
    unfold findLitVal at h
    cases hv : Nat.beq l.1.val v.val with
    | true =>
      rw [hv] at h
      cases h
      have hEq : l.1 = v := Fin.ext (Nat.eq_of_beq_eq_true hv)
      rw [← hEq]
      exact hCons l (List.mem_cons_self l rest)
    | false =>
      rw [hv] at h
      exact findLitVal_sound a rest v b (fun u hu => hCons u (List.mem_cons_of_mem l hu)) h

private theorem scanClause_sound_aux {n : Nat} (a : Assignment n)
    (asgn : List (Lit n)) (hCons : AsgnListConsistent a asgn) :
    ∀ (hc : Clause n) (acc : Option (Lit n)),
      ((∃ l ∈ hc, a l.1 = l.2) ∨ (∃ w, acc = some w ∧ a w.1 = w.2)) →
      (scanClause asgn hc acc ≠ .confl) ∧
      (∀ u, scanClause asgn hc acc = .unit u → a u.1 = u.2)
  | [], none, hH => by
    rcases hH with ⟨l, hl, _⟩ | ⟨w, hNone, _⟩
    · cases hl
    · cases hNone
  | [], some w, hH => by
    rcases hH with ⟨l, hl, _⟩ | ⟨w', hEq, hSat⟩
    · cases hl
    · cases hEq
      refine ⟨(fun h => by cases h), ?_⟩
      intro u hu; cases hu; exact hSat
  | l :: rest, acc, hH => by
    simp only [scanClause]
    cases hFind : findLitVal l.1.val asgn with
    | some b =>
      cases hb : boolEq b l.2 with
      | true =>
        simp only [hb]
        exact ⟨(fun h => by cases h), (fun _ h => by cases h)⟩
      | false =>
        simp only [hb]
        have haL : a l.1 = b := findLitVal_sound a asgn l.1 b hCons hFind
        have haLNe : a l.1 ≠ l.2 := by
          intro hEq
          rw [hEq] at haL
          have hT := (boolEq_eq_true b l.2).mpr haL.symm
          rw [hb] at hT; cases hT
        have hNext : (∃ l' ∈ rest, a l'.1 = l'.2) ∨ (∃ w, acc = some w ∧ a w.1 = w.2) := by
          rcases hH with ⟨l', hl', hSat⟩ | hAcc
          · cases hl' with
            | head => exact False.elim (haLNe hSat)
            | tail _ hIn => exact Or.inl ⟨l', hIn, hSat⟩
          · exact Or.inr hAcc
        exact scanClause_sound_aux a asgn hCons rest acc hNext
    | none =>
      cases acc with
      | none =>
        have hNext : (∃ l' ∈ rest, a l'.1 = l'.2) ∨ (∃ w, some l = some w ∧ a w.1 = w.2) := by
          rcases hH with ⟨l', hl', hSat⟩ | ⟨w, hNone, _⟩
          · cases hl' with
            | head => exact Or.inr ⟨l, rfl, hSat⟩
            | tail _ hIn => exact Or.inl ⟨l', hIn, hSat⟩
          · cases hNone
        exact scanClause_sound_aux a asgn hCons rest (some l) hNext
      | some w =>
        cases hwl : litEq w l with
        | true =>
          simp only [hwl]
          have hEqWL : w = l := litEq_eq_true w l hwl
          have hNext : (∃ l' ∈ rest, a l'.1 = l'.2) ∨ (∃ w', some w = some w' ∧ a w'.1 = w'.2) := by
            rcases hH with ⟨l', hl', hSat⟩ | ⟨w', hEq, hSat⟩
            · cases hl' with
              | head => rw [← hEqWL] at hSat; exact Or.inr ⟨w, rfl, hSat⟩
              | tail _ hIn => exact Or.inl ⟨l', hIn, hSat⟩
            · exact Or.inr ⟨w', hEq, hSat⟩
          exact scanClause_sound_aux a asgn hCons rest (some w) hNext
        | false =>
          simp only [hwl]
          exact ⟨(fun h => by cases h), (fun _ h => by cases h)⟩

private theorem assumeNegClause_sound {n : Nat} (a : Assignment n) :
    ∀ (c : Clause n) (asgn : List (Lit n)),
      AsgnListConsistent a asgn →
      evalClause a c = false →
      ∃ asgn', assumeNegClause asgn c = some asgn' ∧ AsgnListConsistent a asgn'
  | [], asgn, hCons, _ => ⟨asgn, rfl, hCons⟩
  | l :: rest, asgn, hCons, hFalse => by
    unfold evalClause at hFalse
    simp only [List.any_cons, Bool.or_eq_false_iff] at hFalse
    rcases hFalse with ⟨hLFalse, hRestFalse⟩
    have haL : a l.1 = !l.2 := by
      unfold evalLit at hLFalse
      cases hA : a l.1 <;> cases hB : l.2 <;> simp [hA, hB] at hLFalse ⊢
    simp only [assumeNegClause]
    cases hFind : findLitVal l.1.val asgn with
    | none =>
      have hCons' : AsgnListConsistent a ((l.1, !l.2) :: asgn) := by
        intro u hu
        cases hu with
        | head => exact haL
        | tail _ hIn => exact hCons u hIn
      exact assumeNegClause_sound a rest _ hCons' hRestFalse
    | some b =>
      have haB : a l.1 = b := findLitVal_sound a asgn l.1 b hCons hFind
      rw [haL] at haB
      have hb : boolEq b (!l.2) = true := (boolEq_eq_true b (!l.2)).mpr haB.symm
      simp only [hb]
      exact assumeNegClause_sound a rest asgn hCons hRestFalse

private theorem checkRUPHintsAux_sound {n : Nat} (a : Assignment n)
    (db : ClauseMap (Clause n)) (hMap : MapSat a db) :
    ∀ (hints : List Nat) (asgn : List (Lit n)),
      AsgnListConsistent a asgn →
      checkRUPHintsAux db asgn hints = true →
      False
  | [], _, _, h => by cases h
  | hid :: rest, asgn, hCons, h => by
    unfold checkRUPHintsAux at h
    cases hGet : db.get hid with
    | none => simp [hGet] at h
    | some hc =>
      simp only [hGet] at h
      have hSatC : SatisfiesClause a hc := hMap hid hc hGet
      have hScan := scanClause_sound_aux a asgn hCons hc none (Or.inl hSatC)
      cases hRes : scanClause asgn hc none with
      | sat => simp [hRes] at h
      | multi => simp [hRes] at h
      | confl => exact hScan.1 hRes
      | unit u =>
        simp only [hRes] at h
        have haU : a u.1 = u.2 := hScan.2 u hRes
        have hCons' : AsgnListConsistent a (u :: asgn) := by
          intro w hw
          cases hw with
          | head => exact haU
          | tail _ hIn => exact hCons w hIn
        exact checkRUPHintsAux_sound a db hMap rest (u :: asgn) hCons' h

/-- Constructive Soundness of Strict Hint-Indexed RUP Verification (`checkRUPHints_sound`):
    if every active clause in `db` holds under assignment `a` and `checkRUPHints db c hints = true`,
    then `evalClause a c = true` (zero `Classical.choice`, zero `sorry`). -/
theorem checkRUPHints_sound {n : Nat} (a : Assignment n) (db : ClauseMap (Clause n))
    (c : Clause n) (hints : List Nat)
    (hMap : MapSat a db)
    (hRup : checkRUPHints db c hints = true) :
    evalClause a c = true := by
  cases hEval : evalClause a c with
  | true => rfl
  | false =>
    have hEmptyCons : AsgnListConsistent a ([] : List (Lit n)) := by
      intro l hl; cases hl
    rcases assumeNegClause_sound a c [] hEmptyCons hEval with ⟨asgn, hAssume, hCons⟩
    unfold checkRUPHints at hRup
    rw [hAssume] at hRup
    exact False.elim (checkRUPHintsAux_sound a db hMap hints asgn hCons hRup)

private theorem mapSat_set_some {n : Nat} {a : Assignment n} {db : ClauseMap (Clause n)}
    {cid : Nat} {c : Clause n}
    (hMap : MapSat a db) (hC : SatisfiesClause a c) :
    MapSat a (db.set cid (some c)) := by
  intro j c' hGet
  rcases ClauseMap.get_set_cases db cid j (some c) c' hGet with hEq | hOld
  · cases hEq; exact hC
  · exact hMap j c' hOld

private theorem mapSat_set_none {n : Nat} {a : Assignment n} {db : ClauseMap (Clause n)}
    {cid : Nat} (hMap : MapSat a db) :
    MapSat a (db.set cid none) := by
  intro j c' hGet
  rcases ClauseMap.get_set_cases db cid j none c' hGet with hNone | hOld
  · cases hNone
  · exact hMap j c' hOld

private theorem mapSat_deleteCids {n : Nat} {a : Assignment n} :
    ∀ (cids : List Nat) (db : ClauseMap (Clause n)),
      MapSat a db → MapSat a (deleteCids db cids)
  | [], _, hMap => hMap
  | cid :: rest, db, hMap => by
    unfold deleteCids
    have hDel : MapSat a (db.set cid none) := mapSat_set_none hMap
    cases hEq : db.set cid none with
    | empty =>
      rw [hEq] at hDel
      exact mapSat_deleteCids rest .empty hDel
    | node v l r =>
      rw [hEq] at hDel
      exact mapSat_deleteCids rest (.node v l r) hDel

private theorem mapSat_initClauseMapAux {n : Nat} {a : Assignment n} :
    ∀ (φ : CNF n) (idx : Nat) (db : ClauseMap (Clause n)),
      MapSat a db → Satisfies a φ → MapSat a (initClauseMapAux idx db φ)
  | [], _, _, hMap, _ => hMap
  | c :: rest, idx, db, hMap, hSat => by
    unfold initClauseMapAux
    have hC : SatisfiesClause a c := hSat c (List.mem_cons_self c rest)
    have hRest : Satisfies a rest := fun c' hc' => hSat c' (List.mem_cons_of_mem c hc')
    have hNext : MapSat a (db.set idx (some c)) := mapSat_set_some hMap hC
    cases hEq : db.set idx (some c) with
    | empty =>
      rw [hEq] at hNext
      exact mapSat_initClauseMapAux rest (idx + 1) .empty hNext hRest
    | node v l r =>
      rw [hEq] at hNext
      exact mapSat_initClauseMapAux rest (idx + 1) (.node v l r) hNext hRest

private theorem checkLRATAux_sound {n : Nat} (a : Assignment n) :
    ∀ (pf : List (LRATStep n)) (db : ClauseMap (Clause n)),
      MapSat a db →
      checkLRATAux db false pf = true →
      False
  | [], _, _, h => by cases h
  | .del cids :: rest, db, hMap, h => by
    unfold checkLRATAux at h
    have hDel : MapSat a (deleteCids db cids) := mapSat_deleteCids cids db hMap
    cases hEq : deleteCids db cids with
    | empty =>
      rw [hEq] at h hDel
      exact checkLRATAux_sound a rest .empty hDel h
    | node v l r =>
      rw [hEq] at h hDel
      exact checkLRATAux_sound a rest (.node v l r) hDel h
  | .add cid c hints :: rest, db, hMap, h => by
    unfold checkLRATAux at h
    cases hRup : checkRUPHints db c hints with
    | false => rw [hRup] at h; cases h
    | true =>
      rw [hRup] at h
      have hEval : evalClause a c = true := checkRUPHints_sound a db c hints hMap hRup
      cases hEmp : c.isEmpty with
      | true =>
        have hcNil : c = [] := List.isEmpty_iff.mp hEmp
        subst hcNil
        cases hEval
      | false =>
        simp only [hEmp, Bool.false_or] at h
        have hSatC : SatisfiesClause a c := (evalClause_eq_true a c).mp hEval
        have hNext : MapSat a (db.set cid (some c)) := mapSat_set_some hMap hSatC
        cases hEq : db.set cid (some c) with
        | empty =>
          rw [hEq] at h hNext
          exact checkLRATAux_sound a rest .empty hNext h
        | node v l r =>
          rw [hEq] at h hNext
          exact checkLRATAux_sound a rest (.node v l r) hNext h

/-- Main Constructive LRAT Kernel Checker Soundness Theorem (`checkLRAT_sound`):
    if `checkLRAT φ pf = true`, then `φ` is mathematically guaranteed to be UNSAT.
    Zero `sorry`, zero custom axioms, zero `Classical.choice`. -/
theorem checkLRAT_sound {n : Nat} (φ : CNF n) (pf : List (LRATStep n))
    (hValid : checkLRAT φ pf = true) : ¬ Satisfiable φ := by
  rintro ⟨a, ha⟩
  unfold checkLRAT at hValid
  cases hAny : φ.any List.isEmpty with
  | true =>
    simp only [List.any_eq_true, List.isEmpty_iff] at hAny
    rcases hAny with ⟨c, hcIn, rfl⟩
    rcases ha [] hcIn with ⟨l, hl, _⟩
    cases hl
  | false =>
    rw [hAny] at hValid
    have hEmptyMap : MapSat a (.empty : ClauseMap (Clause n)) := by
      intro k c h; cases h
    have hInitMap : MapSat a (initClauseMap φ) :=
      mapSat_initClauseMapAux φ 0 .empty hEmptyMap ha
    exact checkLRATAux_sound a pf (initClauseMap φ) hInitMap hValid

/-! ### Part 3: Balanced-Tree Pure-`Nat` Accelerated LRAT Kernel Engine (`checkNatLRATTree_sound`) -/

/-- Encode a `Lit n` as a single `Nat`: `(v, true) ↦ 2 * v`, `(v, false) ↦ 2 * v + 1`. -/
def encodeLit {n : Nat} (l : Lit n) : Nat :=
  match l.2 with
  | true => 2 * l.1.val
  | false => 2 * l.1.val + 1

/-- Complement of a `Nat`-encoded literal (`2v ↔ 2v + 1`). -/
def flipNat (l : Nat) : Nat :=
  match Nat.beq (Nat.mod l 2) 0 with
  | true => l + 1
  | false => l - 1

/-- Balanced binary sequence tree eliminating `O(L)` recursion depth in the Lean 4 kernel. -/
inductive ProofTree (α : Type) where
  | leaf (xs : List α) : ProofTree α
  | seq  (l r : ProofTree α) : ProofTree α

/-- Flatten a `ProofTree` back to its exact underlying list. -/
def ProofTree.toList {α : Type} : ProofTree α → List α
  | .leaf xs => xs
  | .seq l r => l.toList ++ r.toList

/-- Pure-`Nat` encoded LRAT proof step (`add` or `del`). -/
inductive NatLRATStep where
  | add (cid : Nat) (clause : List Nat) (hints : List Nat) : NatLRATStep
  | del (cids : List Nat) : NatLRATStep

private def memNat (x : Nat) : List Nat → Bool
  | [] => false
  | y :: ys =>
    match Nat.beq x y with
    | true => true
    | false => memNat x ys

/-- Scan a `Nat`-encoded hinted clause under `asgn : List Nat` of forced-true literals. -/
def scanNatClause (asgn : List Nat) : List Nat → Option Nat → ScanRes Nat
  | [], none => .confl
  | [], some u => .unit u
  | l :: rest, acc =>
    match memNat l asgn with
    | true => .sat
    | false =>
      match memNat (flipNat l) asgn with
      | true => scanNatClause asgn rest acc
      | false =>
        match acc with
        | none => scanNatClause asgn rest (some l)
        | some w =>
          match Nat.beq w l with
          | true => scanNatClause asgn rest (some w)
          | false => .multi

/-- Assume the negation (`flipNat l`) of every literal in `c`. -/
def assumeNegNat (asgn : List Nat) : List Nat → Option (List Nat)
  | [] => some asgn
  | l :: rest =>
    match memNat l asgn with
    | true => none
    | false => assumeNegNat (flipNat l :: asgn) rest

/-- Strict hint-only RUP loop on `Nat`-encoded clauses. -/
def checkNatRUPAux (db : ClauseMap (List Nat)) (asgn : List Nat) : List Nat → Bool
  | [] => false
  | h :: rest =>
    match db.get h with
    | none => false
    | some hc =>
      match scanNatClause asgn hc none with
      | .confl => rest.isEmpty
      | .unit u => checkNatRUPAux db (u :: asgn) rest
      | _ => false

/-- Check a single `Nat`-encoded RUP clause against `db` using `hints`. -/
def checkNatRUP (db : ClauseMap (List Nat)) (c : List Nat) (hints : List Nat) : Bool :=
  match assumeNegNat [] c with
  | none => true
  | some asgn => checkNatRUPAux db asgn hints

private def delNatCids (db : ClauseMap (List Nat)) : List Nat → ClauseMap (List Nat)
  | [] => db
  | h :: rest =>
    match db.set h none with
    | .empty => delNatCids .empty rest
    | .node v l r => delNatCids (.node v l r) rest

private def initNatList {n : Nat} (i : Nat) (db : ClauseMap (List Nat)) :
    CNF n → Nat × ClauseMap (List Nat)
  | [] => (i, db)
  | c :: rest =>
    match db.set i (some (c.map encodeLit)) with
    | .empty => initNatList (i + 1) .empty rest
    | .node v l r => initNatList (i + 1) (.node v l r) rest

private def initNatTree {n : Nat} (i : Nat) (db : ClauseMap (List Nat)) :
    ProofTree (Clause n) → Nat × ClauseMap (List Nat)
  | .leaf cs => initNatList i db cs
  | .seq t1 t2 =>
    match initNatTree i db t1 with
    | (i1, db1) => initNatTree i1 db1 t2

private def runNatList (db : ClauseMap (List Nat)) (emp : Bool) :
    List NatLRATStep → Option (ClauseMap (List Nat) × Bool)
  | [] => some (db, emp)
  | .del ds :: rest =>
    match delNatCids db ds with
    | .empty => runNatList .empty emp rest
    | .node v l r => runNatList (.node v l r) emp rest
  | .add cid c hs :: rest =>
    match checkNatRUP db c hs with
    | false => none
    | true =>
      match db.set cid (some c) with
      | .empty => runNatList .empty (emp || c.isEmpty) rest
      | .node v l r => runNatList (.node v l r) (emp || c.isEmpty) rest

private def runNatTree (db : ClauseMap (List Nat)) (emp : Bool) :
    ProofTree NatLRATStep → Option (ClauseMap (List Nat) × Bool)
  | .leaf ss => runNatList db emp ss
  | .seq t1 t2 =>
    match runNatTree db emp t1 with
    | none => none
    | some (db1, emp1) => runNatTree db1 emp1 t2

/-- Balanced-tree accelerated LRAT kernel checker operating directly on a `ProofTree (Clause n)`. -/
def checkNatLRATTree {n : Nat} (φ : ProofTree (Clause n)) (pf : ProofTree NatLRATStep) : Bool :=
  match initNatTree 0 .empty φ with
  | (_, db0) =>
    match runNatTree db0 false pf with
    | some (_, true) => true
    | _ => false

private theorem memNat_sound (x : Nat) : ∀ (xs : List Nat), memNat x xs = true → x ∈ xs
  | [], h => by cases h
  | y :: ys, h => by
    unfold memNat at h
    cases hEq : Nat.beq x y with
    | true =>
      have hxy : x = y := Nat.eq_of_beq_eq_true hEq
      subst hxy
      exact List.mem_cons_self x ys
    | false =>
      rw [hEq] at h
      exact List.mem_cons_of_mem y (memNat_sound x ys h)

/-- Totalized extension of `a : Assignment n` to all `Nat` variable indices. -/
def extendAsgn {n : Nat} (a : Assignment n) (k : Nat) : Bool :=
  if h : k < n then a ⟨k, h⟩ else false

/-- Satisfaction of a `Nat`-encoded literal under the totalized assignment `extendAsgn a`. -/
def ExtLitSat {n : Nat} (a : Assignment n) (l : Nat) : Prop :=
  extendAsgn a (l / 2) = (l % 2 == 0)

/-- Satisfaction of a `Nat`-encoded clause under `extendAsgn a`. -/
def ExtClauseSat {n : Nat} (a : Assignment n) (c : List Nat) : Prop :=
  ∃ l ∈ c, ExtLitSat a l

/-- Every active clause in `db` holds under `extendAsgn a`. -/
def ExtMapSat {n : Nat} (a : Assignment n) (db : ClauseMap (List Nat)) : Prop :=
  ∀ (k : Nat) (c : List Nat), db.get k = some c → ExtClauseSat a c

/-- Every forced literal in `asgn` holds under `extendAsgn a`. -/
def ExtAsgnSat {n : Nat} (a : Assignment n) (asgn : List Nat) : Prop :=
  ∀ l ∈ asgn, ExtLitSat a l

private theorem flipNat_div_mod (l : Nat) :
    flipNat l / 2 = l / 2 ∧ (flipNat l % 2 == 0) = !(l % 2 == 0) := by
  unfold flipNat
  have hModEq : Nat.mod l 2 = l % 2 := rfl
  rw [hModEq]
  cases hm : Nat.beq (l % 2) 0 with
  | true =>
    have h0 : l % 2 = 0 := Nat.eq_of_beq_eq_true hm
    have hDiv : (l + 1) / 2 = l / 2 := by omega
    have hM1 : (l + 1) % 2 = 1 := by omega
    simp [hDiv, h0, hM1]
  | false =>
    have h1 : l % 2 = 1 := by
      have hNe : l % 2 ≠ 0 := by
        intro h0; have : Nat.beq (l % 2) 0 = true := by simp [h0]
        rw [hm] at this; cases this
      omega
    have hDiv : (l - 1) / 2 = l / 2 := by omega
    have hM0 : (l - 1) % 2 = 0 := by omega
    simp [hDiv, h1, hM0]

private theorem extLitSat_flip_conflict {n : Nat} (a : Assignment n) (l : Nat)
    (h1 : ExtLitSat a l) (h2 : ExtLitSat a (flipNat l)) : False := by
  unfold ExtLitSat at h1 h2
  rcases flipNat_div_mod l with ⟨hDiv, hMod⟩
  rw [hDiv, hMod, h1] at h2
  cases hM : (l % 2 == 0) <;> rw [hM] at h2 <;> cases h2

private theorem extLitSat_em {n : Nat} (a : Assignment n) (l : Nat) :
    ExtLitSat a l ∨ ExtLitSat a (flipNat l) := by
  unfold ExtLitSat
  rcases flipNat_div_mod l with ⟨hDiv, hMod⟩
  rw [hDiv, hMod]
  cases hV : extendAsgn a (l / 2) <;> cases hM : (l % 2 == 0)
  · exact Or.inl rfl
  · exact Or.inr rfl
  · exact Or.inr rfl
  · exact Or.inl rfl

private theorem extClauseSat_of_sat {n : Nat} (a : Assignment n) (c : Clause n)
    (h : SatisfiesClause a c) : ExtClauseSat a (c.map encodeLit) := by
  rcases h with ⟨l, hl, ha⟩
  refine ⟨encodeLit l, List.mem_map_of_mem encodeLit hl, ?_⟩
  unfold ExtLitSat encodeLit extendAsgn
  cases hb : l.2 with
  | true =>
    rw [hb] at ha
    have hDiv : (2 * l.1.val) / 2 = l.1.val := by omega
    have hMod : (2 * l.1.val) % 2 = 0 := by omega
    rw [hDiv, hMod]
    simp [l.1.isLt, ha]
  | false =>
    rw [hb] at ha
    have hDiv : (2 * l.1.val + 1) / 2 = l.1.val := by omega
    have hMod : (2 * l.1.val + 1) % 2 = 1 := by omega
    rw [hDiv, hMod]
    simp [l.1.isLt, ha]

private theorem scanNatClause_ext_sound {n : Nat} (a : Assignment n)
    (asgn : List Nat) (hCons : ExtAsgnSat a asgn) :
    ∀ (hc : List Nat) (acc : Option Nat),
      ((∃ l ∈ hc, ExtLitSat a l) ∨ (∃ w, acc = some w ∧ ExtLitSat a w)) →
      (scanNatClause asgn hc acc ≠ .confl) ∧
      (∀ u, scanNatClause asgn hc acc = .unit u → ExtLitSat a u)
  | [], none, hH => by
    rcases hH with ⟨l, hl, _⟩ | ⟨w, hNone, _⟩
    · cases hl
    · cases hNone
  | [], some w, hH => by
    rcases hH with ⟨l, hl, _⟩ | ⟨w', hEq, hSat⟩
    · cases hl
    · cases hEq
      refine ⟨(fun h => by cases h), ?_⟩
      intro u hu; cases hu; exact hSat
  | l :: rest, acc, hH => by
    simp only [scanNatClause]
    cases hm1 : memNat l asgn with
    | true => exact ⟨(fun h => by cases h), (fun _ h => by cases h)⟩
    | false =>
      cases hm2 : memNat (flipNat l) asgn with
      | true =>
        have hFlipSat : ExtLitSat a (flipNat l) := hCons (flipNat l) (memNat_sound _ _ hm2)
        have hNext : (∃ l' ∈ rest, ExtLitSat a l') ∨ (∃ w, acc = some w ∧ ExtLitSat a w) := by
          rcases hH with ⟨l', hl', hSat⟩ | hAcc
          · cases hl' with
            | head => exact False.elim (extLitSat_flip_conflict a l hSat hFlipSat)
            | tail _ hIn => exact Or.inl ⟨l', hIn, hSat⟩
          · exact Or.inr hAcc
        exact scanNatClause_ext_sound a asgn hCons rest acc hNext
      | false =>
        cases acc with
        | none =>
          have hNext : (∃ l' ∈ rest, ExtLitSat a l') ∨ (∃ w, some l = some w ∧ ExtLitSat a w) := by
            rcases hH with ⟨l', hl', hSat⟩ | ⟨w, hNone, _⟩
            · cases hl' with
              | head => exact Or.inr ⟨l, rfl, hSat⟩
              | tail _ hIn => exact Or.inl ⟨l', hIn, hSat⟩
            · cases hNone
          exact scanNatClause_ext_sound a asgn hCons rest (some l) hNext
        | some w =>
          cases hwl : Nat.beq w l with
          | true =>
            simp only [hm1, hm2, hwl]
            have hEqWL : w = l := Nat.eq_of_beq_eq_true hwl
            have hNext : (∃ l' ∈ rest, ExtLitSat a l') ∨ (∃ w', some w = some w' ∧ ExtLitSat a w') := by
              rcases hH with ⟨l', hl', hSat⟩ | ⟨w', hEq, hSat⟩
              · cases hl' with
                | head => rw [← hEqWL] at hSat; exact Or.inr ⟨w, rfl, hSat⟩
                | tail _ hIn => exact Or.inl ⟨l', hIn, hSat⟩
              · exact Or.inr ⟨w', hEq, hSat⟩
            exact scanNatClause_ext_sound a asgn hCons rest (some w) hNext
          | false =>
            simp only [hm1, hm2, hwl]
            exact ⟨(fun h => by cases h), (fun _ h => by cases h)⟩

private theorem assumeNegNat_ext_sound {n : Nat} (a : Assignment n) :
    ∀ (c : List Nat) (asgn : List Nat),
      ExtAsgnSat a asgn →
      ExtClauseSat a c ∨ ∃ asgn', assumeNegNat asgn c = some asgn' ∧ ExtAsgnSat a asgn'
  | [], asgn, hCons => Or.inr ⟨asgn, rfl, hCons⟩
  | l :: rest, asgn, hCons => by
    rcases extLitSat_em a l with hSatL | hSatFlip
    · exact Or.inl ⟨l, List.mem_cons_self l rest, hSatL⟩
    · simp only [assumeNegNat]
      cases hm : memNat l asgn with
      | true =>
        have hLIn : ExtLitSat a l := hCons l (memNat_sound l asgn hm)
        exact False.elim (extLitSat_flip_conflict a l hLIn hSatFlip)
      | false =>
        have hCons' : ExtAsgnSat a (flipNat l :: asgn) := by
          intro w hw
          cases hw with
          | head => exact hSatFlip
          | tail _ hIn => exact hCons w hIn
        rcases assumeNegNat_ext_sound a rest (flipNat l :: asgn) hCons' with hRestSat | hSome
        · rcases hRestSat with ⟨l', hl', hSat'⟩
          exact Or.inl ⟨l', List.mem_cons_of_mem l hl', hSat'⟩
        · exact Or.inr hSome

private theorem checkNatRUPAux_ext_sound {n : Nat} (a : Assignment n)
    (db : ClauseMap (List Nat)) (hMap : ExtMapSat a db) :
    ∀ (hints : List Nat) (asgn : List Nat),
      ExtAsgnSat a asgn →
      checkNatRUPAux db asgn hints = true →
      False
  | [], _, _, h => by cases h
  | hid :: rest, asgn, hCons, h => by
    unfold checkNatRUPAux at h
    cases hGet : db.get hid with
    | none => simp [hGet] at h
    | some hc =>
      simp only [hGet] at h
      have hSatC : ExtClauseSat a hc := hMap hid hc hGet
      have hScan := scanNatClause_ext_sound a asgn hCons hc none (Or.inl hSatC)
      cases hRes : scanNatClause asgn hc none with
      | sat => simp [hRes] at h
      | multi => simp [hRes] at h
      | confl => exact hScan.1 hRes
      | unit u =>
        simp only [hRes] at h
        have haU : ExtLitSat a u := hScan.2 u hRes
        have hCons' : ExtAsgnSat a (u :: asgn) := by
          intro w hw
          cases hw with
          | head => exact haU
          | tail _ hIn => exact hCons w hIn
        exact checkNatRUPAux_ext_sound a db hMap rest (u :: asgn) hCons' h

theorem checkNatRUP_sound {n : Nat} (a : Assignment n) (db : ClauseMap (List Nat))
    (c : List Nat) (hints : List Nat)
    (hMap : ExtMapSat a db)
    (hRup : checkNatRUP db c hints = true) :
    ExtClauseSat a c := by
  have hEmpty : ExtAsgnSat a [] := fun _ hl => by cases hl
  rcases assumeNegNat_ext_sound a c [] hEmpty with hSat | ⟨asgn, hAssume, hCons⟩
  · exact hSat
  · unfold checkNatRUP at hRup
    rw [hAssume] at hRup
    exact False.elim (checkNatRUPAux_ext_sound a db hMap hints asgn hCons hRup)

private theorem extMapSat_set_some {n : Nat} {a : Assignment n} {db : ClauseMap (List Nat)}
    {cid : Nat} {c : List Nat}
    (hMap : ExtMapSat a db) (hC : ExtClauseSat a c) :
    ExtMapSat a (db.set cid (some c)) := by
  intro j c' hGet
  rcases ClauseMap.get_set_cases db cid j (some c) c' hGet with hEq | hOld
  · cases hEq; exact hC
  · exact hMap j c' hOld

private theorem extMapSat_set_none {n : Nat} {a : Assignment n} {db : ClauseMap (List Nat)}
    {cid : Nat} (hMap : ExtMapSat a db) :
    ExtMapSat a (db.set cid none) := by
  intro j c' hGet
  rcases ClauseMap.get_set_cases db cid j none c' hGet with hNone | hOld
  · cases hNone
  · exact hMap j c' hOld

private theorem extMapSat_delNatCids {n : Nat} {a : Assignment n} :
    ∀ (cids : List Nat) (db : ClauseMap (List Nat)),
      ExtMapSat a db → ExtMapSat a (delNatCids db cids)
  | [], _, hMap => hMap
  | cid :: rest, db, hMap => by
    unfold delNatCids
    have hDel : ExtMapSat a (db.set cid none) := extMapSat_set_none hMap
    cases hEq : db.set cid none with
    | empty => rw [hEq] at hDel; exact extMapSat_delNatCids rest .empty hDel
    | node v l r => rw [hEq] at hDel; exact extMapSat_delNatCids rest (.node v l r) hDel

private theorem extMapSat_initNatList {n : Nat} {a : Assignment n} :
    ∀ (cs : CNF n) (i : Nat) (db : ClauseMap (List Nat)),
      ExtMapSat a db → Satisfies a cs → ExtMapSat a (initNatList i db cs).2
  | [], _, _, hMap, _ => hMap
  | c :: rest, i, db, hMap, hSat => by
    unfold initNatList
    have hC : ExtClauseSat a (c.map encodeLit) :=
      extClauseSat_of_sat a c (hSat c (List.mem_cons_self c rest))
    have hRest : Satisfies a rest := fun c' hc' => hSat c' (List.mem_cons_of_mem c hc')
    have hNext : ExtMapSat a (db.set i (some (c.map encodeLit))) := extMapSat_set_some hMap hC
    cases hEq : db.set i (some (c.map encodeLit)) with
    | empty => rw [hEq] at hNext; exact extMapSat_initNatList rest (i + 1) .empty hNext hRest
    | node v l r => rw [hEq] at hNext; exact extMapSat_initNatList rest (i + 1) (.node v l r) hNext hRest

private theorem extMapSat_initNatTree {n : Nat} {a : Assignment n} :
    ∀ (t : ProofTree (Clause n)) (i : Nat) (db : ClauseMap (List Nat)),
      ExtMapSat a db → Satisfies a t.toList → ExtMapSat a (initNatTree i db t).2
  | .leaf cs, i, db, hMap, hSat => extMapSat_initNatList cs i db hMap hSat
  | .seq t1 t2, i, db, hMap, hSat => by
    unfold initNatTree
    have hS1 : Satisfies a t1.toList := fun c hc =>
      hSat c (List.mem_append_left t2.toList hc)
    have hS2 : Satisfies a t2.toList := fun c hc =>
      hSat c (List.mem_append_right t1.toList hc)
    have hM1 : ExtMapSat a (initNatTree i db t1).2 := extMapSat_initNatTree t1 i db hMap hS1
    cases hEq : initNatTree i db t1 with
    | mk i1 db1 =>
      rw [hEq] at hM1
      exact extMapSat_initNatTree t2 i1 db1 hM1 hS2

private theorem runNatList_sound {n : Nat} (a : Assignment n) :
    ∀ (ss : List NatLRATStep) (db db' : ClauseMap (List Nat)) (emp' : Bool),
      ExtMapSat a db →
      runNatList db false ss = some (db', emp') →
      emp' = false ∧ ExtMapSat a db'
  | [], _, _, _, hMap, h => by cases h; exact ⟨rfl, hMap⟩
  | .del ds :: rest, db, db', emp', hMap, h => by
    unfold runNatList at h
    have hDel : ExtMapSat a (delNatCids db ds) := extMapSat_delNatCids ds db hMap
    cases hEq : delNatCids db ds with
    | empty => rw [hEq] at h hDel; exact runNatList_sound a rest .empty db' emp' hDel h
    | node v l r => rw [hEq] at h hDel; exact runNatList_sound a rest (.node v l r) db' emp' hDel h
  | .add cid c hs :: rest, db, db', emp', hMap, h => by
    unfold runNatList at h
    cases hRup : checkNatRUP db c hs with
    | false => rw [hRup] at h; cases h
    | true =>
      rw [hRup] at h
      have hC : ExtClauseSat a c := checkNatRUP_sound a db c hs hMap hRup
      cases hEmp : c.isEmpty with
      | true =>
        have hcNil : c = [] := List.isEmpty_iff.mp hEmp
        subst hcNil
        rcases hC with ⟨l, hl, _⟩
        cases hl
      | false =>
        simp only [hEmp, Bool.false_or] at h
        have hNext : ExtMapSat a (db.set cid (some c)) := extMapSat_set_some hMap hC
        cases hEq : db.set cid (some c) with
        | empty => rw [hEq] at h hNext; exact runNatList_sound a rest .empty db' emp' hNext h
        | node v l r => rw [hEq] at h hNext; exact runNatList_sound a rest (.node v l r) db' emp' hNext h

private theorem runNatTree_sound {n : Nat} (a : Assignment n) :
    ∀ (t : ProofTree NatLRATStep) (db db' : ClauseMap (List Nat)) (emp' : Bool),
      ExtMapSat a db →
      runNatTree db false t = some (db', emp') →
      emp' = false ∧ ExtMapSat a db'
  | .leaf ss, db, db', emp', hMap, h => runNatList_sound a ss db db' emp' hMap h
  | .seq t1 t2, db, db', emp', hMap, h => by
    unfold runNatTree at h
    cases h1 : runNatTree db false t1 with
    | none => rw [h1] at h; cases h
    | some p =>
      cases p with
      | mk db1 emp1 =>
        rw [h1] at h
        rcases runNatTree_sound a t1 db db1 emp1 hMap h1 with ⟨rfl, hM1⟩
        exact runNatTree_sound a t2 db1 db' emp' hM1 h

/-- Constructive Soundness of Balanced-Tree Accelerated LRAT Checker (`checkNatLRATTree_sound`):
    if `checkNatLRATTree φ pf = true`, then `φ.toList` is mathematically guaranteed to be UNSAT.
    Zero `sorry`, zero custom axioms, zero `Classical.choice`. -/
theorem checkNatLRATTree_sound {n : Nat} (φ : ProofTree (Clause n)) (pf : ProofTree NatLRATStep)
    (hValid : checkNatLRATTree φ pf = true) : ¬ Satisfiable φ.toList := by
  rintro ⟨a, ha⟩
  unfold checkNatLRATTree at hValid
  have hEmpty : ExtMapSat a (.empty : ClauseMap (List Nat)) := fun _ _ h => by cases h
  have hInit : ExtMapSat a (initNatTree 0 .empty φ).2 := extMapSat_initNatTree φ 0 .empty hEmpty ha
  cases hT : initNatTree 0 .empty φ with
  | mk i0 db0 =>
    simp only [hT] at hValid hInit
    cases hRun : runNatTree db0 false pf with
    | none => simp only [hRun] at hValid; cases hValid
    | some p =>
      cases p with
      | mk db' emp' =>
        simp only [hRun] at hValid
        cases emp' with
        | false => cases hValid
        | true =>
          have hRes := runNatTree_sound a pf db0 db' true hInit hRun
          cases hRes.1

/-! ### Part 4: Live Lean 4.14.0 Kernel UNSAT Certifications (H-335) -/


/-- `PHP_3` (4 pigeons, 3 holes: 12 variables, 22 clauses). -/
def php3LRATCNF : CNF 12 := [
  [(0, true), (1, true), (2, true)],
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
  [(8, false), (11, false)]
]

/-- Trimmed LRAT refutation of `PHP_3` with deletions (9 adds, 6 dels). -/
def php3LRATProof : List (LRATStep 12) := [
  .add 22 [(1, false), (6, true), (3, true)] [10, 11, 1, 2, 19],
  .add 23 [(5, false), (9, true), (6, true)] [19, 20, 2, 3, 15],
  .add 24 [(0, false)] [4, 5, 6, 23, 1, 13, 14, 2, 3, 21],
  .del [4, 5, 6, 23],
  .add 25 [(8, false), (6, true)] [24, 17, 21, 0, 12, 22, 3, 8],
  .del [22],
  .add 26 [(7, false), (5, true)] [24, 11, 13, 15, 0, 1, 18, 8, 3],
  .del [8, 13, 15],
  .add 27 [(11, false), (5, true), (7, true)] [24, 18, 21, 0, 2, 10, 7, 1],
  .del [18, 21],
  .add 28 [(4, false), (7, true), (11, true)] [24, 10, 14, 0, 3, 17, 9, 2],
  .del [10, 14, 17],
  .add 29 [(5, true)] [26, 27, 28, 1, 7, 25, 2],
  .del [1, 7, 25, 26, 27, 28],
  .add 30 [] [24, 29, 16, 19, 20, 0, 11, 12, 2, 3, 9]
]

/-- Live Lean 4.14.0 kernel UNSAT certification of `PHP_3` directly via `checkLRAT_sound`
    (exercising both `.add` and `.del` steps). -/
theorem php3_lrat_unsat : ¬ Satisfiable php3LRATCNF :=
  checkLRAT_sound php3LRATCNF php3LRATProof rfl


/-! #### `PHP_4` (20 vars, 45 clauses, 30 LRAT adds + 17 dels) -/

private def php4LRATTree_l0 : ProofTree (Clause 20) := .leaf [
  [(0, true), (1, true), (2, true), (3, true)],
  [(4, true), (5, true), (6, true), (7, true)],
  [(8, true), (9, true), (10, true), (11, true)],
  [(12, true), (13, true), (14, true), (15, true)],
  [(16, true), (17, true), (18, true), (19, true)],
  [(0, false), (4, false)],
  [(0, false), (8, false)],
  [(0, false), (12, false)],
  [(0, false), (16, false)],
  [(4, false), (8, false)],
  [(4, false), (12, false)],
  [(4, false), (16, false)],
  [(8, false), (12, false)],
  [(8, false), (16, false)],
  [(12, false), (16, false)]
]
private def php4LRATTree_l1 : ProofTree (Clause 20) := .leaf [
  [(1, false), (5, false)],
  [(1, false), (9, false)],
  [(1, false), (13, false)],
  [(1, false), (17, false)],
  [(5, false), (9, false)],
  [(5, false), (13, false)],
  [(5, false), (17, false)],
  [(9, false), (13, false)],
  [(9, false), (17, false)],
  [(13, false), (17, false)],
  [(2, false), (6, false)],
  [(2, false), (10, false)],
  [(2, false), (14, false)],
  [(2, false), (18, false)],
  [(6, false), (10, false)]
]
private def php4LRATTree_l2 : ProofTree (Clause 20) := .leaf [
  [(6, false), (14, false)],
  [(6, false), (18, false)],
  [(10, false), (14, false)],
  [(10, false), (18, false)],
  [(14, false), (18, false)],
  [(3, false), (7, false)],
  [(3, false), (11, false)],
  [(3, false), (15, false)],
  [(3, false), (19, false)],
  [(7, false), (11, false)],
  [(7, false), (15, false)],
  [(7, false), (19, false)],
  [(11, false), (15, false)],
  [(11, false), (19, false)],
  [(15, false), (19, false)]
]
def php4LRATTree : ProofTree (Clause 20) := (.seq php4LRATTree_l0 (.seq php4LRATTree_l1 php4LRATTree_l2))

def php4LRATCNF : CNF 20 := php4LRATTree.toList

private def php4LRATProofTree_l0 : ProofTree (NatLRATStep) := .leaf [
  .add 45 [15, 26, 24, 16, 18] [39, 40, 2, 3, 32],
  .add 46 [3, 24, 16, 8] [15, 16, 17, 45, 1, 29, 30, 2, 3, 42],
  .add 47 [29, 38, 32, 8, 14] [30, 34, 1, 4, 21],
  .add 48 [23, 14, 8, 32, 24] [42, 43, 47, 3, 20, 24, 1, 4, 31],
  .add 49 [13, 28, 24, 32, 16, 22] [29, 31, 2, 22, 23, 3, 4, 44],
  .add 50 [28, 22, 24, 16, 32, 8, 14] [49, 1, 19, 20, 21, 2, 3, 33, 44, 4],
  .del [49],
  .add 51 [14, 16, 8, 24, 32] [48, 50, 30, 32, 1, 2, 19],
  .del [48, 50],
  .add 52 [29, 32, 38, 16, 22] [32, 34, 2, 4, 23],
  .add 53 [1] [5, 6, 7, 8, 51, 39, 40, 41, 52, 3, 22, 24, 2, 4, 33],
  .del [5, 6, 7, 8, 51, 52],
  .add 54 [15, 36, 18, 16, 4] [53, 35, 41, 0, 17, 18, 45, 4, 14],
  .del [45],
  .add 55 [33, 4, 28, 16, 14, 12] [53, 11, 14, 1, 46, 20, 0, 3, 37]
]
private def php4LRATProofTree_l1 : ProofTree (NatLRATStep) := .leaf [
  .add 56 [31, 36, 32, 4] [53, 37, 44, 0, 4, 18],
  .add 57 [27, 36, 32, 4] [53, 17, 24, 0, 4, 38],
  .add 58 [18, 16, 28, 22] [53, 2, 26, 29, 33, 54, 55, 56, 57, 3, 10, 1, 15, 21, 0, 4, 38],
  .del [26, 29, 33, 54, 55],
  .add 59 [39, 10, 28, 26, 2] [53, 38, 41, 44, 0, 3, 25, 10, 1],
  .add 60 [37, 26, 28, 10, 2] [53, 28, 31, 0, 35, 37, 1, 3, 10],
  .add 61 [19, 28] [53, 16, 19, 22, 23, 59, 60, 4, 11, 14, 3, 37, 40, 0, 1, 25],
  .del [22, 59, 60],
  .add 62 [36, 8, 14, 31, 32, 38] [4, 56, 21, 25, 1],
  .del [56],
  .add 63 [31, 14, 28, 18] [53, 37, 42, 44, 58, 9, 13, 62, 28, 31, 0, 1, 15],
  .del [37, 42, 44, 62],
  .add 64 [11, 4, 18, 30, 28] [53, 15, 20, 0, 3, 36, 12, 58],
  .add 65 [37, 30, 28, 18, 14] [53, 28, 31, 64, 1, 9, 10, 58, 3, 36, 17, 0],
  .del [31, 64]
]
private def php4LRATProofTree_l2 : ProofTree (NatLRATStep) := .leaf [
  .add 66 [27, 4, 18, 28, 36] [53, 17, 57, 0, 13, 36, 58],
  .del [57],
  .add 67 [4, 36, 28, 18, 30] [53, 66, 3, 12, 14, 58, 36, 43, 0, 4, 18],
  .del [66],
  .add 68 [25, 36, 28, 18, 14, 12] [10, 12, 14, 1, 58, 21, 43, 4],
  .del [10, 21],
  .add 69 [14, 28, 18] [63, 65, 67, 25, 68, 3, 20, 24, 1, 9, 11, 58, 4, 43],
  .del [20, 25, 63, 65, 67, 68],
  .add 70 [28] [53, 61, 69, 35, 39, 40, 41, 58, 12, 13, 3, 17, 24, 0, 4, 28],
  .del [3, 12, 17, 24, 28, 39, 40, 58, 61, 69],
  .add 71 [15, 32] [53, 70, 27, 34, 35, 41, 0, 4, 18],
  .del [41],
  .add 72 [38, 32, 14] [53, 70, 27, 32, 34, 4, 47, 18, 23, 9, 0, 2, 36],
  .del [4, 18, 23, 34, 47],
  .add 73 [32] [53, 70, 27, 30, 32, 71, 72, 38, 43, 0, 15, 16, 1, 2, 9]
]
private def php4LRATProofTree_l3 : ProofTree (NatLRATStep) := .leaf [
  .del [9, 15, 16, 38, 43, 71, 72],
  .add 74 [] [53, 70, 27, 30, 32, 73, 11, 13, 14, 46, 0, 35, 36, 1, 2, 19]
]
def php4LRATProofTree : ProofTree (NatLRATStep) := (.seq (.seq php4LRATProofTree_l0 php4LRATProofTree_l1) (.seq php4LRATProofTree_l2 php4LRATProofTree_l3))

/-- First-ever live Lean 4.14.0 kernel UNSAT certification of `PHP_4` (5 pigeons, 4 holes)
    via `checkNatLRATTree_sound` (with sound LRAT clause deletions). -/
theorem php4_lrat_unsat : ¬ Satisfiable php4LRATCNF :=
  checkNatLRATTree_sound php4LRATTree php4LRATProofTree rfl


/-! #### `W(2; 4, 4) = 35` mirror+color-broken (35 vars, 376 clauses, 107 LRAT adds + 93 dels) -/

private def vdw4435LRATTree_l0 : ProofTree (Clause 35) := .leaf [
  [(0, true), (1, true), (2, true), (3, true)],
  [(1, true), (2, true), (3, true), (4, true)],
  [(2, true), (3, true), (4, true), (5, true)],
  [(3, true), (4, true), (5, true), (6, true)],
  [(4, true), (5, true), (6, true), (7, true)],
  [(5, true), (6, true), (7, true), (8, true)],
  [(6, true), (7, true), (8, true), (9, true)],
  [(7, true), (8, true), (9, true), (10, true)],
  [(8, true), (9, true), (10, true), (11, true)],
  [(9, true), (10, true), (11, true), (12, true)],
  [(10, true), (11, true), (12, true), (13, true)],
  [(11, true), (12, true), (13, true), (14, true)],
  [(12, true), (13, true), (14, true), (15, true)],
  [(13, true), (14, true), (15, true), (16, true)],
  [(14, true), (15, true), (16, true), (17, true)],
  [(15, true), (16, true), (17, true), (18, true)],
  [(16, true), (17, true), (18, true), (19, true)],
  [(17, true), (18, true), (19, true), (20, true)],
  [(18, true), (19, true), (20, true), (21, true)],
  [(19, true), (20, true), (21, true), (22, true)]
]
private def vdw4435LRATTree_l1 : ProofTree (Clause 35) := .leaf [
  [(20, true), (21, true), (22, true), (23, true)],
  [(21, true), (22, true), (23, true), (24, true)],
  [(22, true), (23, true), (24, true), (25, true)],
  [(23, true), (24, true), (25, true), (26, true)],
  [(24, true), (25, true), (26, true), (27, true)],
  [(25, true), (26, true), (27, true), (28, true)],
  [(26, true), (27, true), (28, true), (29, true)],
  [(27, true), (28, true), (29, true), (30, true)],
  [(28, true), (29, true), (30, true), (31, true)],
  [(29, true), (30, true), (31, true), (32, true)],
  [(30, true), (31, true), (32, true), (33, true)],
  [(31, true), (32, true), (33, true), (34, true)],
  [(0, true), (2, true), (4, true), (6, true)],
  [(1, true), (3, true), (5, true), (7, true)],
  [(2, true), (4, true), (6, true), (8, true)],
  [(3, true), (5, true), (7, true), (9, true)],
  [(4, true), (6, true), (8, true), (10, true)],
  [(5, true), (7, true), (9, true), (11, true)],
  [(6, true), (8, true), (10, true), (12, true)],
  [(7, true), (9, true), (11, true), (13, true)]
]
private def vdw4435LRATTree_l2 : ProofTree (Clause 35) := .leaf [
  [(8, true), (10, true), (12, true), (14, true)],
  [(9, true), (11, true), (13, true), (15, true)],
  [(10, true), (12, true), (14, true), (16, true)],
  [(11, true), (13, true), (15, true), (17, true)],
  [(12, true), (14, true), (16, true), (18, true)],
  [(13, true), (15, true), (17, true), (19, true)],
  [(14, true), (16, true), (18, true), (20, true)],
  [(15, true), (17, true), (19, true), (21, true)],
  [(16, true), (18, true), (20, true), (22, true)],
  [(17, true), (19, true), (21, true), (23, true)],
  [(18, true), (20, true), (22, true), (24, true)],
  [(19, true), (21, true), (23, true), (25, true)],
  [(20, true), (22, true), (24, true), (26, true)],
  [(21, true), (23, true), (25, true), (27, true)],
  [(22, true), (24, true), (26, true), (28, true)],
  [(23, true), (25, true), (27, true), (29, true)],
  [(24, true), (26, true), (28, true), (30, true)],
  [(25, true), (27, true), (29, true), (31, true)],
  [(26, true), (28, true), (30, true), (32, true)],
  [(27, true), (29, true), (31, true), (33, true)]
]
private def vdw4435LRATTree_l3 : ProofTree (Clause 35) := .leaf [
  [(28, true), (30, true), (32, true), (34, true)],
  [(0, true), (3, true), (6, true), (9, true)],
  [(1, true), (4, true), (7, true), (10, true)],
  [(2, true), (5, true), (8, true), (11, true)],
  [(3, true), (6, true), (9, true), (12, true)],
  [(4, true), (7, true), (10, true), (13, true)],
  [(5, true), (8, true), (11, true), (14, true)],
  [(6, true), (9, true), (12, true), (15, true)],
  [(7, true), (10, true), (13, true), (16, true)],
  [(8, true), (11, true), (14, true), (17, true)],
  [(9, true), (12, true), (15, true), (18, true)],
  [(10, true), (13, true), (16, true), (19, true)],
  [(11, true), (14, true), (17, true), (20, true)],
  [(12, true), (15, true), (18, true), (21, true)],
  [(13, true), (16, true), (19, true), (22, true)],
  [(14, true), (17, true), (20, true), (23, true)],
  [(15, true), (18, true), (21, true), (24, true)],
  [(16, true), (19, true), (22, true), (25, true)],
  [(17, true), (20, true), (23, true), (26, true)],
  [(18, true), (21, true), (24, true), (27, true)]
]
private def vdw4435LRATTree_l4 : ProofTree (Clause 35) := .leaf [
  [(19, true), (22, true), (25, true), (28, true)],
  [(20, true), (23, true), (26, true), (29, true)],
  [(21, true), (24, true), (27, true), (30, true)],
  [(22, true), (25, true), (28, true), (31, true)],
  [(23, true), (26, true), (29, true), (32, true)],
  [(24, true), (27, true), (30, true), (33, true)],
  [(25, true), (28, true), (31, true), (34, true)],
  [(0, true), (4, true), (8, true), (12, true)],
  [(1, true), (5, true), (9, true), (13, true)],
  [(2, true), (6, true), (10, true), (14, true)],
  [(3, true), (7, true), (11, true), (15, true)],
  [(4, true), (8, true), (12, true), (16, true)],
  [(5, true), (9, true), (13, true), (17, true)],
  [(6, true), (10, true), (14, true), (18, true)],
  [(7, true), (11, true), (15, true), (19, true)],
  [(8, true), (12, true), (16, true), (20, true)],
  [(9, true), (13, true), (17, true), (21, true)],
  [(10, true), (14, true), (18, true), (22, true)],
  [(11, true), (15, true), (19, true), (23, true)],
  [(12, true), (16, true), (20, true), (24, true)]
]
private def vdw4435LRATTree_l5 : ProofTree (Clause 35) := .leaf [
  [(13, true), (17, true), (21, true), (25, true)],
  [(14, true), (18, true), (22, true), (26, true)],
  [(15, true), (19, true), (23, true), (27, true)],
  [(16, true), (20, true), (24, true), (28, true)],
  [(17, true), (21, true), (25, true), (29, true)],
  [(18, true), (22, true), (26, true), (30, true)],
  [(19, true), (23, true), (27, true), (31, true)],
  [(20, true), (24, true), (28, true), (32, true)],
  [(21, true), (25, true), (29, true), (33, true)],
  [(22, true), (26, true), (30, true), (34, true)],
  [(0, true), (5, true), (10, true), (15, true)],
  [(1, true), (6, true), (11, true), (16, true)],
  [(2, true), (7, true), (12, true), (17, true)],
  [(3, true), (8, true), (13, true), (18, true)],
  [(4, true), (9, true), (14, true), (19, true)],
  [(5, true), (10, true), (15, true), (20, true)],
  [(6, true), (11, true), (16, true), (21, true)],
  [(7, true), (12, true), (17, true), (22, true)],
  [(8, true), (13, true), (18, true), (23, true)],
  [(9, true), (14, true), (19, true), (24, true)]
]
private def vdw4435LRATTree_l6 : ProofTree (Clause 35) := .leaf [
  [(10, true), (15, true), (20, true), (25, true)],
  [(11, true), (16, true), (21, true), (26, true)],
  [(12, true), (17, true), (22, true), (27, true)],
  [(13, true), (18, true), (23, true), (28, true)],
  [(14, true), (19, true), (24, true), (29, true)],
  [(15, true), (20, true), (25, true), (30, true)],
  [(16, true), (21, true), (26, true), (31, true)],
  [(17, true), (22, true), (27, true), (32, true)],
  [(18, true), (23, true), (28, true), (33, true)],
  [(19, true), (24, true), (29, true), (34, true)],
  [(0, true), (6, true), (12, true), (18, true)],
  [(1, true), (7, true), (13, true), (19, true)],
  [(2, true), (8, true), (14, true), (20, true)],
  [(3, true), (9, true), (15, true), (21, true)],
  [(4, true), (10, true), (16, true), (22, true)],
  [(5, true), (11, true), (17, true), (23, true)],
  [(6, true), (12, true), (18, true), (24, true)],
  [(7, true), (13, true), (19, true), (25, true)],
  [(8, true), (14, true), (20, true), (26, true)],
  [(9, true), (15, true), (21, true), (27, true)]
]
private def vdw4435LRATTree_l7 : ProofTree (Clause 35) := .leaf [
  [(10, true), (16, true), (22, true), (28, true)],
  [(11, true), (17, true), (23, true), (29, true)],
  [(12, true), (18, true), (24, true), (30, true)],
  [(13, true), (19, true), (25, true), (31, true)],
  [(14, true), (20, true), (26, true), (32, true)],
  [(15, true), (21, true), (27, true), (33, true)],
  [(16, true), (22, true), (28, true), (34, true)],
  [(0, true), (7, true), (14, true), (21, true)],
  [(1, true), (8, true), (15, true), (22, true)],
  [(2, true), (9, true), (16, true), (23, true)],
  [(3, true), (10, true), (17, true), (24, true)],
  [(4, true), (11, true), (18, true), (25, true)],
  [(5, true), (12, true), (19, true), (26, true)],
  [(6, true), (13, true), (20, true), (27, true)],
  [(7, true), (14, true), (21, true), (28, true)],
  [(8, true), (15, true), (22, true), (29, true)],
  [(9, true), (16, true), (23, true), (30, true)],
  [(10, true), (17, true), (24, true), (31, true)],
  [(11, true), (18, true), (25, true), (32, true)],
  [(12, true), (19, true), (26, true), (33, true)]
]
private def vdw4435LRATTree_l8 : ProofTree (Clause 35) := .leaf [
  [(13, true), (20, true), (27, true), (34, true)],
  [(0, true), (8, true), (16, true), (24, true)],
  [(1, true), (9, true), (17, true), (25, true)],
  [(2, true), (10, true), (18, true), (26, true)],
  [(3, true), (11, true), (19, true), (27, true)],
  [(4, true), (12, true), (20, true), (28, true)],
  [(5, true), (13, true), (21, true), (29, true)],
  [(6, true), (14, true), (22, true), (30, true)],
  [(7, true), (15, true), (23, true), (31, true)],
  [(8, true), (16, true), (24, true), (32, true)],
  [(9, true), (17, true), (25, true), (33, true)],
  [(10, true), (18, true), (26, true), (34, true)],
  [(0, true), (9, true), (18, true), (27, true)],
  [(1, true), (10, true), (19, true), (28, true)],
  [(2, true), (11, true), (20, true), (29, true)],
  [(3, true), (12, true), (21, true), (30, true)],
  [(4, true), (13, true), (22, true), (31, true)],
  [(5, true), (14, true), (23, true), (32, true)],
  [(6, true), (15, true), (24, true), (33, true)],
  [(7, true), (16, true), (25, true), (34, true)]
]
private def vdw4435LRATTree_l9 : ProofTree (Clause 35) := .leaf [
  [(0, true), (10, true), (20, true), (30, true)],
  [(1, true), (11, true), (21, true), (31, true)],
  [(2, true), (12, true), (22, true), (32, true)],
  [(3, true), (13, true), (23, true), (33, true)],
  [(4, true), (14, true), (24, true), (34, true)],
  [(0, true), (11, true), (22, true), (33, true)],
  [(1, true), (12, true), (23, true), (34, true)],
  [(0, false), (1, false), (2, false), (3, false)],
  [(1, false), (2, false), (3, false), (4, false)],
  [(2, false), (3, false), (4, false), (5, false)],
  [(3, false), (4, false), (5, false), (6, false)],
  [(4, false), (5, false), (6, false), (7, false)],
  [(5, false), (6, false), (7, false), (8, false)],
  [(6, false), (7, false), (8, false), (9, false)],
  [(7, false), (8, false), (9, false), (10, false)],
  [(8, false), (9, false), (10, false), (11, false)],
  [(9, false), (10, false), (11, false), (12, false)],
  [(10, false), (11, false), (12, false), (13, false)],
  [(11, false), (12, false), (13, false), (14, false)],
  [(12, false), (13, false), (14, false), (15, false)]
]
private def vdw4435LRATTree_l10 : ProofTree (Clause 35) := .leaf [
  [(13, false), (14, false), (15, false), (16, false)],
  [(14, false), (15, false), (16, false), (17, false)],
  [(15, false), (16, false), (17, false), (18, false)],
  [(16, false), (17, false), (18, false), (19, false)],
  [(17, false), (18, false), (19, false), (20, false)],
  [(18, false), (19, false), (20, false), (21, false)],
  [(19, false), (20, false), (21, false), (22, false)],
  [(20, false), (21, false), (22, false), (23, false)],
  [(21, false), (22, false), (23, false), (24, false)],
  [(22, false), (23, false), (24, false), (25, false)],
  [(23, false), (24, false), (25, false), (26, false)],
  [(24, false), (25, false), (26, false), (27, false)],
  [(25, false), (26, false), (27, false), (28, false)],
  [(26, false), (27, false), (28, false), (29, false)],
  [(27, false), (28, false), (29, false), (30, false)],
  [(28, false), (29, false), (30, false), (31, false)],
  [(29, false), (30, false), (31, false), (32, false)],
  [(30, false), (31, false), (32, false), (33, false)],
  [(31, false), (32, false), (33, false), (34, false)],
  [(0, false), (2, false), (4, false), (6, false)]
]
private def vdw4435LRATTree_l11 : ProofTree (Clause 35) := .leaf [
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
  [(12, false), (14, false), (16, false), (18, false)],
  [(13, false), (15, false), (17, false), (19, false)],
  [(14, false), (16, false), (18, false), (20, false)],
  [(15, false), (17, false), (19, false), (21, false)],
  [(16, false), (18, false), (20, false), (22, false)],
  [(17, false), (19, false), (21, false), (23, false)],
  [(18, false), (20, false), (22, false), (24, false)],
  [(19, false), (21, false), (23, false), (25, false)],
  [(20, false), (22, false), (24, false), (26, false)]
]
private def vdw4435LRATTree_l12 : ProofTree (Clause 35) := .leaf [
  [(21, false), (23, false), (25, false), (27, false)],
  [(22, false), (24, false), (26, false), (28, false)],
  [(23, false), (25, false), (27, false), (29, false)],
  [(24, false), (26, false), (28, false), (30, false)],
  [(25, false), (27, false), (29, false), (31, false)],
  [(26, false), (28, false), (30, false), (32, false)],
  [(27, false), (29, false), (31, false), (33, false)],
  [(28, false), (30, false), (32, false), (34, false)],
  [(0, false), (3, false), (6, false), (9, false)],
  [(1, false), (4, false), (7, false), (10, false)],
  [(2, false), (5, false), (8, false), (11, false)],
  [(3, false), (6, false), (9, false), (12, false)],
  [(4, false), (7, false), (10, false), (13, false)],
  [(5, false), (8, false), (11, false), (14, false)],
  [(6, false), (9, false), (12, false), (15, false)],
  [(7, false), (10, false), (13, false), (16, false)],
  [(8, false), (11, false), (14, false), (17, false)],
  [(9, false), (12, false), (15, false), (18, false)],
  [(10, false), (13, false), (16, false), (19, false)],
  [(11, false), (14, false), (17, false), (20, false)]
]
private def vdw4435LRATTree_l13 : ProofTree (Clause 35) := .leaf [
  [(12, false), (15, false), (18, false), (21, false)],
  [(13, false), (16, false), (19, false), (22, false)],
  [(14, false), (17, false), (20, false), (23, false)],
  [(15, false), (18, false), (21, false), (24, false)],
  [(16, false), (19, false), (22, false), (25, false)],
  [(17, false), (20, false), (23, false), (26, false)],
  [(18, false), (21, false), (24, false), (27, false)],
  [(19, false), (22, false), (25, false), (28, false)],
  [(20, false), (23, false), (26, false), (29, false)],
  [(21, false), (24, false), (27, false), (30, false)],
  [(22, false), (25, false), (28, false), (31, false)],
  [(23, false), (26, false), (29, false), (32, false)],
  [(24, false), (27, false), (30, false), (33, false)],
  [(25, false), (28, false), (31, false), (34, false)],
  [(0, false), (4, false), (8, false), (12, false)],
  [(1, false), (5, false), (9, false), (13, false)],
  [(2, false), (6, false), (10, false), (14, false)],
  [(3, false), (7, false), (11, false), (15, false)],
  [(4, false), (8, false), (12, false), (16, false)],
  [(5, false), (9, false), (13, false), (17, false)]
]
private def vdw4435LRATTree_l14 : ProofTree (Clause 35) := .leaf [
  [(6, false), (10, false), (14, false), (18, false)],
  [(7, false), (11, false), (15, false), (19, false)],
  [(8, false), (12, false), (16, false), (20, false)],
  [(9, false), (13, false), (17, false), (21, false)],
  [(10, false), (14, false), (18, false), (22, false)],
  [(11, false), (15, false), (19, false), (23, false)],
  [(12, false), (16, false), (20, false), (24, false)],
  [(13, false), (17, false), (21, false), (25, false)],
  [(14, false), (18, false), (22, false), (26, false)],
  [(15, false), (19, false), (23, false), (27, false)],
  [(16, false), (20, false), (24, false), (28, false)],
  [(17, false), (21, false), (25, false), (29, false)],
  [(18, false), (22, false), (26, false), (30, false)],
  [(19, false), (23, false), (27, false), (31, false)],
  [(20, false), (24, false), (28, false), (32, false)],
  [(21, false), (25, false), (29, false), (33, false)],
  [(22, false), (26, false), (30, false), (34, false)],
  [(0, false), (5, false), (10, false), (15, false)],
  [(1, false), (6, false), (11, false), (16, false)],
  [(2, false), (7, false), (12, false), (17, false)]
]
private def vdw4435LRATTree_l15 : ProofTree (Clause 35) := .leaf [
  [(3, false), (8, false), (13, false), (18, false)],
  [(4, false), (9, false), (14, false), (19, false)],
  [(5, false), (10, false), (15, false), (20, false)],
  [(6, false), (11, false), (16, false), (21, false)],
  [(7, false), (12, false), (17, false), (22, false)],
  [(8, false), (13, false), (18, false), (23, false)],
  [(9, false), (14, false), (19, false), (24, false)],
  [(10, false), (15, false), (20, false), (25, false)],
  [(11, false), (16, false), (21, false), (26, false)],
  [(12, false), (17, false), (22, false), (27, false)],
  [(13, false), (18, false), (23, false), (28, false)],
  [(14, false), (19, false), (24, false), (29, false)],
  [(15, false), (20, false), (25, false), (30, false)],
  [(16, false), (21, false), (26, false), (31, false)],
  [(17, false), (22, false), (27, false), (32, false)],
  [(18, false), (23, false), (28, false), (33, false)],
  [(19, false), (24, false), (29, false), (34, false)],
  [(0, false), (6, false), (12, false), (18, false)],
  [(1, false), (7, false), (13, false), (19, false)],
  [(2, false), (8, false), (14, false), (20, false)]
]
private def vdw4435LRATTree_l16 : ProofTree (Clause 35) := .leaf [
  [(3, false), (9, false), (15, false), (21, false)],
  [(4, false), (10, false), (16, false), (22, false)],
  [(5, false), (11, false), (17, false), (23, false)],
  [(6, false), (12, false), (18, false), (24, false)],
  [(7, false), (13, false), (19, false), (25, false)],
  [(8, false), (14, false), (20, false), (26, false)],
  [(9, false), (15, false), (21, false), (27, false)],
  [(10, false), (16, false), (22, false), (28, false)],
  [(11, false), (17, false), (23, false), (29, false)],
  [(12, false), (18, false), (24, false), (30, false)],
  [(13, false), (19, false), (25, false), (31, false)],
  [(14, false), (20, false), (26, false), (32, false)],
  [(15, false), (21, false), (27, false), (33, false)],
  [(16, false), (22, false), (28, false), (34, false)],
  [(0, false), (7, false), (14, false), (21, false)],
  [(1, false), (8, false), (15, false), (22, false)],
  [(2, false), (9, false), (16, false), (23, false)],
  [(3, false), (10, false), (17, false), (24, false)],
  [(4, false), (11, false), (18, false), (25, false)],
  [(5, false), (12, false), (19, false), (26, false)]
]
private def vdw4435LRATTree_l17 : ProofTree (Clause 35) := .leaf [
  [(6, false), (13, false), (20, false), (27, false)],
  [(7, false), (14, false), (21, false), (28, false)],
  [(8, false), (15, false), (22, false), (29, false)],
  [(9, false), (16, false), (23, false), (30, false)],
  [(10, false), (17, false), (24, false), (31, false)],
  [(11, false), (18, false), (25, false), (32, false)],
  [(12, false), (19, false), (26, false), (33, false)],
  [(13, false), (20, false), (27, false), (34, false)],
  [(0, false), (8, false), (16, false), (24, false)],
  [(1, false), (9, false), (17, false), (25, false)],
  [(2, false), (10, false), (18, false), (26, false)],
  [(3, false), (11, false), (19, false), (27, false)],
  [(4, false), (12, false), (20, false), (28, false)],
  [(5, false), (13, false), (21, false), (29, false)],
  [(6, false), (14, false), (22, false), (30, false)],
  [(7, false), (15, false), (23, false), (31, false)],
  [(8, false), (16, false), (24, false), (32, false)],
  [(9, false), (17, false), (25, false), (33, false)],
  [(10, false), (18, false), (26, false), (34, false)],
  [(0, false), (9, false), (18, false), (27, false)]
]
private def vdw4435LRATTree_l18 : ProofTree (Clause 35) := .leaf [
  [(1, false), (10, false), (19, false), (28, false)],
  [(2, false), (11, false), (20, false), (29, false)],
  [(3, false), (12, false), (21, false), (30, false)],
  [(4, false), (13, false), (22, false), (31, false)],
  [(5, false), (14, false), (23, false), (32, false)],
  [(6, false), (15, false), (24, false), (33, false)],
  [(7, false), (16, false), (25, false), (34, false)],
  [(0, false), (10, false), (20, false), (30, false)],
  [(1, false), (11, false), (21, false), (31, false)],
  [(2, false), (12, false), (22, false), (32, false)],
  [(3, false), (13, false), (23, false), (33, false)],
  [(4, false), (14, false), (24, false), (34, false)],
  [(0, false), (11, false), (22, false), (33, false)],
  [(1, false), (12, false), (23, false), (34, false)],
  [(0, false), (34, true)],
  [(17, true)]
]
def vdw4435LRATTree : ProofTree (Clause 35) := (.seq (.seq (.seq (.seq vdw4435LRATTree_l0 vdw4435LRATTree_l1) (.seq vdw4435LRATTree_l2 vdw4435LRATTree_l3)) (.seq (.seq vdw4435LRATTree_l4 vdw4435LRATTree_l5) (.seq vdw4435LRATTree_l6 (.seq vdw4435LRATTree_l7 vdw4435LRATTree_l8)))) (.seq (.seq (.seq vdw4435LRATTree_l9 vdw4435LRATTree_l10) (.seq vdw4435LRATTree_l11 (.seq vdw4435LRATTree_l12 vdw4435LRATTree_l13))) (.seq (.seq vdw4435LRATTree_l14 vdw4435LRATTree_l15) (.seq vdw4435LRATTree_l16 (.seq vdw4435LRATTree_l17 vdw4435LRATTree_l18)))))

def vdw4435LRATCNF : CNF 35 := vdw4435LRATTree.toList

private def vdw4435LRATProofTree_l0 : ProofTree (NatLRATStep) := .leaf [
  .del [0, 1, 2, 3, 4, 5, 7, 14, 15, 16, 17, 23, 26, 27, 29, 30, 31, 32, 33, 34],
  .del [35, 36, 38, 43, 45, 47, 49, 54, 56, 57, 58, 59, 60, 62, 63, 64, 65, 66, 69, 72],
  .del [75, 78, 83, 84, 85, 86, 88, 89, 91, 92, 96, 100, 103, 104, 107, 108, 109, 111, 112, 117],
  .del [122, 127, 129, 135, 141, 150, 157, 162, 167, 169, 170, 171, 173, 174, 180, 187, 188, 189, 193, 200],
  .del [205, 209, 211, 212, 214, 216, 217, 218, 219, 220, 221, 222, 223, 224, 228, 238, 240, 241, 242, 243],
  .del [244, 245, 246, 249, 250, 251, 253, 254, 267, 268, 272, 274, 275, 276, 277, 293, 294, 295, 298, 320],
  .del [324, 326, 330, 331, 334, 336, 341, 345, 350, 351, 353, 359, 361, 366, 368, 369, 371],
  .add 376 [45, 28, 38, 33, 25, 30, 37] [375, 309, 304, 235, 102, 94, 322, 115, 196, 321, 114],
  .del [196],
  .add 377 [52, 40, 44, 33, 28] [144, 138, 52, 356],
  .del [144],
  .add 378 [40, 44, 37, 25, 33, 28, 38, 30] [375, 19, 377, 313, 308, 94, 98, 299, 132, 278, 305, 176],
  .del [132, 377],
  .add 379 [37, 33, 25] [375, 203, 202, 231, 376, 378, 286, 282, 119, 148, 349, 80, 22, 352, 373, 184],
  .del [184, 231, 376, 378],
  .add 380 [41, 53, 36, 44, 25, 33] [375, 286, 282, 265, 118, 22, 21, 287],
  .add 381 [38, 30, 53, 49, 21, 33, 62, 36, 40] [18, 308, 94, 98, 255, 210, 143],
  .del [210],
  .add 382 [26, 62, 33, 44, 25, 36, 6] [113, 176, 278],
  .del [278]
]
private def vdw4435LRATProofTree_l1 : ProofTree (NatLRATStep) := .leaf [
  .add 383 [28, 44, 33, 36, 25] [375, 101, 97, 380, 50, 344, 337, 382, 258, 197, 255, 18, 381, 164, 283, 332, 37, 185, 297],
  .del [258, 380, 381, 382],
  .add 384 [27, 49, 33, 44, 20, 30, 40, 11, 51, 25, 29] [375, 198, 287, 279, 20, 133, 8, 370, 348, 185],
  .del [8, 370],
  .add 385 [42, 26, 30, 29, 49, 11, 40, 44] [375, 20, 19, 322, 306, 41],
  .add 386 [40, 44, 30, 33, 29, 20, 25, 36] [375, 50, 120, 115, 384, 385, 291, 155, 256, 348, 41, 185, 357],
  .del [291, 384],
  .add 387 [44, 36, 25, 33] [375, 383, 201, 229, 386, 262, 286, 282, 21, 22, 118, 287],
  .del [229, 383, 386],
  .add 388 [41, 36, 45, 54, 25, 33] [375, 286, 282, 79, 207, 206, 118, 106, 102, 287, 363, 230, 151],
  .del [282, 286],
  .add 389 [27, 36, 54, 33, 45, 40] [375, 261, 18, 287, 283, 172, 374, 333, 25, 296, 313, 308, 28, 106, 158, 271],
  .del [28, 172, 271],
  .add 390 [33, 25] [375, 379, 387, 309, 304, 388, 389, 160, 333, 123, 373, 131, 264, 236, 25, 154, 296, 201, 125],
  .del [25, 296, 379, 387, 388, 389],
  .add 391 [26, 36, 54, 14, 25, 29, 32, 40] [375, 160, 68, 227, 118, 113, 373, 337, 131, 79, 236],
  .add 392 [43, 30, 40, 25, 7, 27] [375, 287, 362, 125],
  .del [362],
  .add 393 [36, 40, 54, 25, 14, 32] [46, 391, 198, 199, 94, 90, 392, 79, 139, 306],
  .del [46, 198, 391]
]
private def vdw4435LRATProofTree_l2 : ProofTree (NatLRATStep) := .leaf [
  .add 394 [30, 42, 37, 27, 45, 40, 54, 32, 14] [375, 139, 145, 279, 357, 115, 179, 53, 284, 358, 305, 138],
  .add 395 [42, 27, 14, 54, 25, 32, 37, 45, 40] [375, 394, 232, 257, 230, 199, 164, 37, 116, 114, 190],
  .del [114, 190, 394],
  .add 396 [27, 40, 25, 14, 37, 54, 32, 45] [375, 395, 287, 260, 120, 392, 197, 90],
  .del [90, 392, 395],
  .add 397 [40, 45, 25, 32, 14, 54] [393, 396, 160, 153, 68, 358, 225, 284, 138],
  .del [138, 225, 393, 396],
  .add 398 [37, 21, 41, 32, 26, 14, 45] [375, 204, 284, 137, 13, 307],
  .del [137],
  .add 399 [43, 26, 14, 45, 54, 36, 41] [207, 206, 118, 102, 131, 335],
  .add 400 [26, 45, 32, 41, 54, 14] [375, 68, 398, 399, 79, 239, 344, 126],
  .del [398, 399],
  .add 401 [42, 36, 54, 14, 27, 41, 32, 45] [375, 79, 239, 121, 259, 230, 147, 145, 372],
  .add 402 [36, 27, 45, 54, 41, 14, 32] [375, 401, 207, 206, 287, 106, 102, 363, 230, 151],
  .del [401],
  .add 403 [43, 54, 38, 25, 37, 45, 41] [207, 260, 102],
  .del [207],
  .add 404 [45, 32, 25] [375, 309, 304, 397, 400, 402, 237, 204, 403, 82, 292, 126, 121, 24, 259, 270, 154],
  .del [24, 270, 304, 309, 397, 400, 402, 403],
  .add 405 [54, 30, 51, 42] [375, 139, 145, 357]
]
private def vdw4435LRATProofTree_l3 : ProofTree (NatLRATStep) := .leaf [
  .del [145],
  .add 406 [55, 27, 44, 25, 32, 41, 42] [347, 340, 146, 116, 352, 197, 134],
  .del [197, 352],
  .add 407 [37, 41, 32, 44, 25] [375, 204, 77, 74, 287, 406, 405, 257, 230, 199, 119, 116, 323],
  .add 408 [31, 27, 44, 36, 32, 25, 41] [375, 232, 199, 77, 97, 307],
  .del [199],
  .add 409 [27, 42, 36, 41, 32, 44, 25] [375, 406, 79, 408, 405, 139, 53, 77, 306, 265, 101],
  .del [406, 408],
  .add 410 [30, 26, 41, 39, 36, 42, 32] [375, 13, 76, 306, 259, 41],
  .del [76],
  .add 411 [29, 42, 32, 41, 36, 26] [375, 262, 259, 118, 121, 325],
  .add 412 [42, 36, 41, 25, 44, 32] [375, 409, 74, 410, 411, 101, 97, 339, 346, 265, 307, 166, 128, 53, 213],
  .del [53, 128, 213, 409, 410],
  .add 413 [26, 36, 25, 41, 32, 43, 44] [375, 74, 236, 234, 118, 13, 319, 325, 227, 163],
  .del [163],
  .add 414 [41, 32, 25, 44] [375, 407, 412, 413, 287, 283, 77, 236, 22, 156, 149, 269, 299, 55, 179, 316],
  .del [149, 156, 179, 269, 299, 407, 412, 413],
  .add 415 [43, 27, 25, 37, 32, 40, 44] [375, 260, 287, 125, 77, 329, 236, 22],
  .del [329],
  .add 416 [27, 25, 44, 32, 37, 40] [375, 415, 19, 20, 232, 310, 305, 146, 148, 373]
]
private def vdw4435LRATProofTree_l4 : ProofTree (NatLRATStep) := .leaf [
  .del [146, 148, 310, 415],
  .add 417 [21, 30, 32, 42, 47, 44, 37, 29, 25] [375, 227, 280, 155, 116, 328],
  .del [155, 227, 328],
  .add 418 [30, 42, 26, 40, 44, 37, 47, 32, 25] [13, 417, 140, 68, 134, 115, 315, 191, 385, 178],
  .del [68, 134, 140, 191, 315, 385, 417],
  .add 419 [42, 25, 40, 26, 39, 37, 44, 32] [20, 418, 257, 289, 285, 39, 160, 355, 373, 181],
  .del [181, 257, 355, 373, 418],
  .add 420 [13, 25, 39, 30, 44, 40, 37, 29] [323, 317, 280, 52, 110, 339],
  .del [110, 317, 323, 339],
  .add 421 [25] [390, 404, 414, 48, 416, 74, 419, 260, 13, 420, 153, 266, 52, 178, 346],
  .del [260, 346, 390, 404, 414, 416, 419, 420],
  .add 422 [26, 54, 17, 49, 40, 37, 32, 44, 30] [375, 421, 12, 74, 153, 306, 256, 280, 9],
  .add 423 [43, 49, 40, 37, 17, 32, 44] [375, 421, 263, 266, 422, 305, 287, 102, 120, 55, 344, 316, 168, 186, 318],
  .del [422],
  .add 424 [30, 26, 17, 49, 39] [375, 421, 12, 306, 256, 41],
  .del [41],
  .add 425 [32, 44, 40, 37] [421, 99, 95, 423, 19, 20, 305, 424, 289, 285, 160, 121, 10, 358],
  .del [20, 160, 289, 423],
  .add 426 [13, 26, 33, 43, 37, 29] [421, 280, 303, 10],
  .del [280]
]
private def vdw4435LRATProofTree_l5 : ProofTree (NatLRATStep) := .leaf [
  .add 427 [26, 38, 33, 43, 30, 44, 40, 37] [375, 421, 12, 426, 67, 153, 266, 52, 178, 313, 357, 143],
  .del [52, 143, 153, 178, 313, 426],
  .add 428 [44, 40, 37] [375, 421, 425, 203, 202, 19, 427, 287, 283, 120, 67, 255, 303, 94],
  .del [427],
  .add 429 [43, 30, 38, 33, 27, 40] [375, 421, 287, 283, 120, 67, 255, 303, 94],
  .add 430 [21, 28, 42, 45, 33, 27] [255, 327, 154],
  .del [327],
  .add 431 [28, 42, 30, 27, 37, 40, 45, 33] [375, 421, 430, 40, 115, 300, 279, 133],
  .del [40, 133],
  .add 432 [33, 27, 37, 45, 40] [375, 421, 203, 202, 429, 431, 284, 288, 120, 115, 159, 279, 9, 256, 338, 372, 87],
  .del [115, 429, 431],
  .add 433 [42, 27, 45, 40, 46, 32, 37, 6] [421, 175, 292, 126, 81, 363, 215, 165],
  .del [81, 126, 165, 215],
  .add 434 [27, 40, 37, 45] [375, 421, 432, 99, 95, 305, 300, 433, 263, 287, 266, 120, 55, 102, 344, 316, 168, 186, 318],
  .del [55, 168, 300, 305, 316, 318, 344, 432, 433],
  .add 435 [43, 17, 26, 49, 45, 37] [263, 266, 208, 424, 102],
  .del [102, 263, 266],
  .add 436 [30, 32, 26, 37, 45, 17, 49] [421, 12, 424, 284, 71],
  .add 437 [38, 17, 11, 31, 49, 26, 2, 32] [375, 71, 131, 337, 297, 194, 192, 61],
  .del [61, 131]
]
private def vdw4435LRATProofTree_l6 : ProofTree (NatLRATStep) := .leaf [
  .add 438 [21, 31, 39, 42, 26, 11, 37, 45] [421, 284, 297, 11, 147, 281],
  .add 439 [32, 26, 37, 45, 40] [375, 421, 99, 95, 435, 436, 342, 335, 166, 437, 438, 42, 10, 256],
  .del [335, 435, 436, 437, 438],
  .add 440 [33, 37, 26] [375, 421, 203, 202, 12, 233, 428, 284, 288, 10, 120, 159, 256, 338, 372, 87],
  .del [87, 120, 203, 233, 288, 338],
  .add 441 [45, 29, 26, 37, 32] [375, 439, 284, 204, 71],
  .add 442 [44, 37, 26, 32] [375, 425, 74, 204],
  .del [425],
  .add 443 [37, 26] [375, 421, 440, 442, 439, 441, 204, 237, 13, 42, 11, 119, 302, 195, 152, 161, 358, 374],
  .del [13, 42, 161, 195, 358, 439, 440, 441, 442],
  .add 444 [41, 31, 38, 26, 36, 21, 29] [375, 421, 262, 302, 118, 152, 325],
  .del [302, 325],
  .add 445 [31, 38, 26, 45, 29, 21, 36, 32] [375, 421, 444, 99, 95, 18, 337, 256, 208, 164, 183, 332],
  .del [164, 183, 332, 444],
  .add 446 [40, 38, 30, 29, 45, 43, 32] [375, 421, 99, 95, 208, 256, 98],
  .del [208],
  .add 447 [38, 45, 29, 32, 36, 26] [375, 421, 71, 445, 73, 446, 262, 259, 98],
  .del [71, 445, 446],
  .add 448 [30, 39, 29, 32, 45, 36] [421, 73, 70, 206, 306, 99],
  .add 449 [45, 32, 26, 29, 36] [375, 421, 447, 448, 234, 411, 99, 95, 311, 306, 256, 166, 39, 116, 192]
]
private def vdw4435LRATProofTree_l7 : ProofTree (NatLRATStep) := .leaf [
  .del [39, 95, 99, 166, 192, 311, 447],
  .add 450 [32, 36, 26] [375, 421, 44, 449, 74, 48, 411, 262, 259, 234, 118, 123, 10, 424, 319, 360, 142, 182, 186, 247],
  .del [74, 182, 247, 319, 360, 411, 424, 449],
  .add 451 [30, 39, 26, 36, 44] [375, 421, 73, 12, 70, 236, 306, 301, 123, 22, 176, 349, 273, 186],
  .del [22, 176, 186, 236, 273, 301, 349],
  .add 452 [39, 44, 33, 26, 36] [375, 421, 451, 201, 234, 11, 281, 285, 147, 118, 21, 348],
  .del [285, 348, 451],
  .add 453 [31, 38, 44, 33, 36, 26] [375, 421, 201, 11, 97, 101, 308, 19, 307, 265, 51],
  .del [51, 101],
  .add 454 [41, 38, 30, 29] [375, 262, 259, 98],
  .del [259],
  .add 455 [22, 19, 36, 26, 49, 38, 30] [375, 421, 10, 94, 337, 194, 113],
  .del [10, 94, 113, 194, 337],
  .add 456 [44, 33, 26, 36] [375, 421, 452, 453, 73, 12, 70, 454, 50, 455, 308, 256, 105, 118, 343],
  .del [50, 105, 256, 452, 453],
  .add 457 [23, 43, 36, 38, 33, 45] [421, 308, 303, 159, 130, 372],
  .del [130, 159, 303, 308, 372],
  .add 458 [30, 38, 33, 26, 36, 45] [421, 73, 70, 457, 98, 455, 343, 142],
  .del [455],
  .add 459 [48, 31, 36, 45, 26, 33, 28, 38] [421, 119, 142, 124, 343, 342, 118]
]
private def vdw4435LRATProofTree_l8 : ProofTree (NatLRATStep) := .leaf [
  .del [118, 124, 342, 343],
  .add 460 [38, 26, 36, 45, 33] [375, 421, 458, 201, 11, 457, 18, 459, 290, 239, 123, 152, 322],
  .del [123, 322, 457, 458, 459],
  .add 461 [31, 45, 33, 39, 26] [375, 421, 201, 234, 11, 281, 154, 147, 333, 374],
  .del [11, 234, 281, 333],
  .add 462 [26] [421, 443, 450, 456, 460, 264, 461, 73, 12, 70, 206, 306, 125, 136, 354],
  .del [12, 125, 136, 206, 264, 306, 443, 450, 456, 460, 461],
  .add 463 [36, 45, 30, 39, 32] [421, 44, 448],
  .del [448],
  .add 464 [45, 39, 30] [375, 462, 261, 463, 204, 434],
  .del [261, 463],
  .add 465 [37, 44, 39] [375, 204, 428],
  .del [204],
  .add 466 [39] [375, 421, 462, 232, 464, 465, 73, 70, 283],
  .del [232, 464, 465],
  .add 467 [30, 36] [375, 421, 462, 73, 70, 283],
  .del [70, 73],
  .add 468 [32, 22, 44, 31, 36] [375, 421, 462, 466, 77, 48, 44, 287, 307, 312, 262, 116, 21, 9, 175, 365, 248, 185],
  .del [48, 262],
  .add 469 [42, 36, 21, 33, 14, 28, 44] [421, 466, 19, 154, 147, 290, 367, 142]
]
private def vdw4435LRATProofTree_l9 : ProofTree (NatLRATStep) := .leaf [
  .del [19, 367],
  .add 470 [36, 44] [375, 462, 466, 467, 230, 468, 201, 97, 255, 469, 287, 283, 158, 119, 37, 356, 297, 6, 185, 365],
  .del [6, 97, 255, 297, 356, 365, 468, 469],
  .add 471 [31, 44, 41, 37] [375, 421, 462, 466, 202, 230, 77, 287, 307, 312, 175, 116, 9, 357, 248, 185],
  .del [175, 185, 202, 248, 307, 312, 357],
  .add 472 [32, 28, 30, 41, 44] [375, 421, 462, 466, 77, 287, 405, 340, 347, 67, 116, 374, 226, 147],
  .del [77, 147, 347, 374, 405],
  .add 473 [19, 23, 42, 41, 33, 28, 44] [375, 421, 462, 466, 279, 226, 152, 154, 265, 290, 21],
  .del [21, 154, 226],
  .add 474 [18, 42, 30, 41] [421, 462, 67, 139, 340],
  .del [67, 139],
  .add 475 [42, 41, 30, 33, 28, 44] [375, 421, 462, 466, 474, 279, 473, 152, 98, 265],
  .del [98, 473, 474],
  .add 476 [44] [375, 462, 466, 470, 428, 471, 454, 472, 475, 287, 283, 80, 119, 290],
  .del [80, 290, 428, 470, 471, 472, 475],
  .add 477 [30] [375, 421, 462, 466, 476, 467, 434, 237, 454, 119, 283, 279, 152, 292, 265, 82, 177, 314],
  .del [177, 265, 454, 467],
  .add 478 [37, 42] [375, 462, 476, 477, 230, 434, 235, 237, 121, 116, 292, 340, 82],
  .del [82, 235, 292],
  .add 479 [32, 36, 41, 42] [375, 421, 462, 476, 477, 230, 121, 116, 44, 239, 354, 142]
]
private def vdw4435LRATProofTree_l10 : ProofTree (NatLRATStep) := .leaf [
  .del [116, 121, 142, 354],
  .add 480 [42] [375, 421, 462, 466, 476, 477, 230, 478, 18, 479, 201, 430, 9, 93, 279, 340, 152, 79, 239],
  .del [18, 79, 93, 152, 201, 239, 279, 340, 430, 478, 479],
  .add 481 [36] [375, 421, 462, 466, 476, 477, 230, 480, 287, 283, 9, 151, 158, 321, 363, 252, 314, 44, 106, 37, 364],
  .del [37, 44, 106, 151, 158, 252, 287, 314, 321, 363, 364],
  .add 482 [] [375, 421, 462, 466, 476, 477, 230, 480, 283, 9, 481, 434, 237, 284, 119]
]
def vdw4435LRATProofTree : ProofTree (NatLRATStep) := (.seq (.seq (.seq vdw4435LRATProofTree_l0 vdw4435LRATProofTree_l1) (.seq vdw4435LRATProofTree_l2 (.seq vdw4435LRATProofTree_l3 vdw4435LRATProofTree_l4))) (.seq (.seq vdw4435LRATProofTree_l5 (.seq vdw4435LRATProofTree_l6 vdw4435LRATProofTree_l7)) (.seq vdw4435LRATProofTree_l8 (.seq vdw4435LRATProofTree_l9 vdw4435LRATProofTree_l10))))

/-- Live Lean 4.14.0 kernel UNSAT certification of Van der Waerden `W(2; 4, 4) = 35`
    (reflection-broken `x_1 ≤ x_35` & color-broken `x_18 = true` on fixed point `18`;
    35 variables, 376 clauses, 107 LRAT adds + 93 deletions). -/
theorem vdw_4_4_35_lrat_unsat : ¬ Satisfiable vdw4435LRATCNF :=
  checkNatLRATTree_sound vdw4435LRATTree vdw4435LRATProofTree rfl


/-! #### `PHP_5` (30 vars, 81 clauses, 155 LRAT adds + 80 dels) -/

private def php5LRATTree_l0 : ProofTree (Clause 30) := .leaf [
  [(0, true), (1, true), (2, true), (3, true), (4, true)],
  [(5, true), (6, true), (7, true), (8, true), (9, true)],
  [(10, true), (11, true), (12, true), (13, true), (14, true)],
  [(15, true), (16, true), (17, true), (18, true), (19, true)],
  [(20, true), (21, true), (22, true), (23, true), (24, true)],
  [(25, true), (26, true), (27, true), (28, true), (29, true)],
  [(0, false), (5, false)],
  [(0, false), (10, false)],
  [(0, false), (15, false)],
  [(0, false), (20, false)],
  [(0, false), (25, false)],
  [(5, false), (10, false)],
  [(5, false), (15, false)],
  [(5, false), (20, false)],
  [(5, false), (25, false)],
  [(10, false), (15, false)],
  [(10, false), (20, false)],
  [(10, false), (25, false)],
  [(15, false), (20, false)],
  [(15, false), (25, false)]
]
private def php5LRATTree_l1 : ProofTree (Clause 30) := .leaf [
  [(20, false), (25, false)],
  [(1, false), (6, false)],
  [(1, false), (11, false)],
  [(1, false), (16, false)],
  [(1, false), (21, false)],
  [(1, false), (26, false)],
  [(6, false), (11, false)],
  [(6, false), (16, false)],
  [(6, false), (21, false)],
  [(6, false), (26, false)],
  [(11, false), (16, false)],
  [(11, false), (21, false)],
  [(11, false), (26, false)],
  [(16, false), (21, false)],
  [(16, false), (26, false)],
  [(21, false), (26, false)],
  [(2, false), (7, false)],
  [(2, false), (12, false)],
  [(2, false), (17, false)],
  [(2, false), (22, false)]
]
private def php5LRATTree_l2 : ProofTree (Clause 30) := .leaf [
  [(2, false), (27, false)],
  [(7, false), (12, false)],
  [(7, false), (17, false)],
  [(7, false), (22, false)],
  [(7, false), (27, false)],
  [(12, false), (17, false)],
  [(12, false), (22, false)],
  [(12, false), (27, false)],
  [(17, false), (22, false)],
  [(17, false), (27, false)],
  [(22, false), (27, false)],
  [(3, false), (8, false)],
  [(3, false), (13, false)],
  [(3, false), (18, false)],
  [(3, false), (23, false)],
  [(3, false), (28, false)],
  [(8, false), (13, false)],
  [(8, false), (18, false)],
  [(8, false), (23, false)],
  [(8, false), (28, false)]
]
private def php5LRATTree_l3 : ProofTree (Clause 30) := .leaf [
  [(13, false), (18, false)],
  [(13, false), (23, false)],
  [(13, false), (28, false)],
  [(18, false), (23, false)],
  [(18, false), (28, false)],
  [(23, false), (28, false)],
  [(4, false), (9, false)],
  [(4, false), (14, false)],
  [(4, false), (19, false)],
  [(4, false), (24, false)],
  [(4, false), (29, false)],
  [(9, false), (14, false)],
  [(9, false), (19, false)],
  [(9, false), (24, false)],
  [(9, false), (29, false)],
  [(14, false), (19, false)],
  [(14, false), (24, false)],
  [(14, false), (29, false)],
  [(19, false), (24, false)],
  [(19, false), (29, false)]
]
private def php5LRATTree_l4 : ProofTree (Clause 30) := .leaf [
  [(24, false), (29, false)]
]
def php5LRATTree : ProofTree (Clause 30) := (.seq (.seq php5LRATTree_l0 php5LRATTree_l1) (.seq php5LRATTree_l2 (.seq php5LRATTree_l3 php5LRATTree_l4)))

def php5LRATCNF : CNF 30 := php5LRATTree.toList

private def php5LRATProofTree_l0 : ProofTree (NatLRATStep) := .leaf [
  .add 81 [7, 24, 22, 20, 10, 12, 14] [51, 52, 1, 2, 71],
  .add 82 [19, 34, 32, 30, 20, 22, 24] [71, 72, 2, 3, 60],
  .add 83 [5, 32, 30, 20, 22, 10, 12] [36, 37, 38, 82, 1, 56, 57, 2, 3, 75],
  .add 84 [37, 48, 42, 40, 10, 12, 18] [57, 63, 1, 4, 43],
  .add 85 [29, 18, 42, 10, 12, 40, 30, 32] [75, 76, 84, 3, 42, 48, 1, 4, 58],
  .add 86 [17, 36, 42, 30, 32, 40, 20, 22, 28] [56, 58, 2, 45, 46, 3, 4, 78],
  .add 87 [36, 28, 42, 30, 32, 20, 22, 40, 10, 12, 18] [86, 1, 41, 42, 43, 2, 3, 61, 78, 4],
  .del [86],
  .add 88 [18, 22, 20, 10, 12, 42, 30, 32, 40] [85, 87, 57, 60, 1, 2, 41],
  .del [85],
  .add 89 [37, 42, 40, 48, 20, 22, 28] [60, 63, 2, 4, 46],
  .add 90 [3, 40, 20, 30, 10] [21, 22, 23, 24, 88, 71, 72, 73, 89, 3, 45, 48, 2, 4, 61],
  .add 91 [45, 58, 56, 50, 24, 30, 20, 22, 19] [48, 50, 82, 5, 34],
  .add 92 [19, 56, 50, 30, 36, 40, 46, 24, 20, 22] [72, 73, 74, 91, 4, 33, 35, 3, 5, 49],
  .del [91],
  .add 93 [43, 32, 56, 30, 36, 50, 10, 18, 16] [28, 35, 1, 42, 44, 3, 5, 79],
  .add 94 [39, 52, 56, 50, 40, 46, 42] [78, 79, 4, 5, 50],
  .add 95 [32, 56, 50, 40, 46, 30, 36, 18, 20, 22, 10, 28, 16] [93, 87, 29, 94, 3, 48, 49, 4, 5, 80],
  .del [87],
  .add 96 [24, 22, 40, 10, 30, 36, 20, 50, 28] [2, 56, 61, 62, 92, 95, 27, 33, 34, 1, 43, 44, 4, 5, 80]
]
private def php5LRATProofTree_l1 : ProofTree (NatLRATStep) := .leaf [
  .del [92, 95],
  .add 97 [33, 42, 54, 40, 44, 50, 10, 14, 18] [27, 34, 1, 58, 59, 4, 5, 80],
  .add 98 [42, 18, 54, 40, 44, 30, 36, 34, 20, 10, 22, 50, 14] [97, 88, 3, 29, 78, 79, 4, 5, 65],
  .del [97],
  .add 99 [18, 54, 50, 30, 36, 34, 10, 14, 40, 44, 20, 22] [98, 28, 33, 35, 1, 3, 59, 79, 5],
  .del [98],
  .add 100 [22, 28, 40, 30, 36, 10, 20, 50] [96, 41, 45, 46, 47, 99, 72, 73, 74, 3, 33, 34, 4, 5, 65],
  .del [96, 99],
  .add 101 [19, 52, 50, 40, 42, 30, 36, 32] [72, 73, 74, 3, 48, 49, 4, 5, 65],
  .add 102 [47, 52, 50, 30, 36, 32, 10, 18, 12] [58, 65, 1, 42, 44, 3, 5, 79],
  .add 103 [49, 52, 50, 10, 18, 12, 30, 36, 32] [78, 80, 3, 42, 49, 1, 5, 59],
  .add 104 [23, 36, 40, 30, 50, 10] [26, 30, 31, 32, 101, 102, 103, 4, 43, 48, 1, 3, 59, 94],
  .del [102],
  .add 105 [42, 54, 58, 50, 40, 48, 44, 20, 10, 22, 18, 30, 32] [88, 4, 29, 65, 5],
  .add 106 [32, 58, 50, 10, 18, 40, 48, 20, 22, 30, 36, 38] [3, 42, 48, 49, 105, 28, 35, 1, 5, 59],
  .del [105],
  .add 107 [47, 58, 50, 52, 10, 18, 12] [58, 65, 1, 5, 44],
  .add 108 [36, 50, 10, 40, 20, 30] [104, 100, 71, 75, 76, 77, 106, 27, 33, 34, 107, 4, 43, 50, 1, 5, 59],
  .del [100, 104, 106],
  .add 109 [33, 18, 26, 37, 40, 10, 20, 16] [27, 30, 33, 1, 84, 41, 76, 2]
]
private def php5LRATProofTree_l2 : ProofTree (NatLRATStep) := .leaf [
  .add 110 [12, 42, 56, 37, 40, 10, 18, 50, 20, 32, 30, 16] [1, 88, 84, 44, 32, 80, 5],
  .add 111 [49, 52, 56, 50, 20, 26, 22] [76, 80, 2, 5, 47],
  .add 112 [42, 18, 56, 40, 46, 37, 20, 26, 10, 50, 32, 30, 16] [110, 26, 29, 111, 89, 4, 77, 50, 5],
  .del [110],
  .add 113 [18, 50, 56, 20, 26, 10, 16, 40, 46, 37, 30] [109, 112, 28, 31, 35, 1, 41, 44, 2, 5, 77],
  .del [109, 112],
  .add 114 [55, 40, 46, 48, 20, 26, 28] [47, 50, 2, 4, 31],
  .add 115 [1] [6, 7, 8, 9, 10, 108, 57, 60, 63, 64, 113, 71, 73, 74, 114, 5, 32, 35, 89],
  .del [6, 7, 8, 9, 10, 108, 113],
  .add 116 [37, 2, 40, 48, 42, 8] [115, 53, 63, 0, 4, 39],
  .add 117 [35, 2, 40, 48, 42, 8] [115, 38, 48, 0, 4, 54],
  .add 118 [47, 20, 22, 28, 2, 8] [115, 54, 61, 0, 2, 37],
  .add 119 [53, 10, 22, 8, 42, 40, 48, 28, 38] [115, 25, 29, 34, 116, 117, 3, 15, 118, 4, 39, 43, 46, 0, 81],
  .add 120 [20, 4, 10, 54, 52, 58, 40, 8, 22, 24, 28] [115, 2, 52, 62, 0, 5, 90, 19],
  .add 121 [45, 52, 40, 19, 42, 8, 54, 58, 10, 22, 28] [115, 39, 46, 120, 15, 17, 5, 55, 64, 0, 101, 23],
  .add 122 [10, 40, 22, 28, 8, 54, 58, 42, 48, 19, 38] [119, 121, 4, 65, 5, 17, 19, 118, 90],
  .del [119, 121],
  .add 123 [52, 20, 22, 28, 8, 54, 50, 58, 42, 40, 19, 30, 36] [115, 101, 5, 23, 55, 62, 0, 2, 37],
  .del [101],
  .add 124 [40, 22, 48, 42, 8, 38, 28, 54, 58, 19] [122, 11, 12, 14, 89, 123, 25, 34, 117, 3]
]
private def php5LRATProofTree_l3 : ProofTree (NatLRATStep) := .leaf [
  .del [122, 123],
  .add 125 [53, 30, 38, 22, 20, 28, 8, 10] [115, 25, 29, 34, 83, 0, 52, 53, 2, 3, 45],
  .add 126 [22, 54, 8, 28, 38, 58, 48, 42, 19] [115, 124, 13, 16, 18, 20, 125, 5, 55, 62, 64, 2, 37, 45, 0, 3, 23],
  .del [124, 125],
  .add 127 [41, 32, 38, 2, 8, 54, 52, 58] [115, 18, 20, 5, 55, 64, 0, 3, 38],
  .add 128 [54, 42, 48, 8, 58, 38, 28, 19] [115, 126, 22, 30, 32, 127, 116, 117, 3, 19, 5, 55, 65, 0, 4, 39],
  .del [126],
  .add 129 [47, 34, 38, 24, 28, 4, 8] [115, 54, 61, 63, 0, 22, 23, 2, 3, 15],
  .add 130 [22, 4, 8, 19, 34, 24, 20, 30, 28] [115, 2, 82, 52, 23, 0],
  .del [82],
  .add 131 [42, 38, 8, 19, 28, 48, 58] [115, 128, 40, 47, 49, 50, 129, 4, 16, 18, 130, 22, 30, 0, 3, 53],
  .del [128, 130],
  .add 132 [37, 20, 22, 28, 2, 8] [115, 53, 60, 0, 2, 37],
  .add 133 [20, 30, 28, 2, 8, 32, 22, 38] [115, 132, 3, 38, 45, 0, 2, 52],
  .del [132],
  .add 134 [35, 50, 52, 58, 2, 8] [115, 38, 49, 0, 5, 55],
  .add 135 [30, 52, 58, 2, 8, 32, 38, 28, 22] [115, 133, 17, 134, 3, 53, 64, 0, 5, 40],
  .add 136 [55, 22, 10, 20, 12, 2, 8] [115, 40, 44, 47, 0, 81],
  .del [81],
  .add 137 [19] [115, 66, 71, 72, 73, 74, 131, 24, 28, 31, 33, 35, 135, 12, 15, 19, 136, 5, 55, 62, 0, 2, 37]
]
private def php5LRATProofTree_l4 : ProofTree (NatLRATStep) := .leaf [
  .del [66, 71, 72, 73, 74, 131, 135],
  .add 138 [5, 54, 50, 40, 46, 10, 22, 20, 28] [137, 36, 37, 39, 2, 56, 62, 1, 28, 29, 4, 5, 80],
  .add 139 [7, 46, 20, 22, 40, 50, 10, 28] [137, 51, 52, 55, 2, 41, 46, 1, 28, 29, 4, 111],
  .add 140 [28, 8, 40, 10, 22, 20, 2, 50] [115, 118, 139, 0, 40, 138],
  .del [138, 139],
  .add 141 [57, 44, 48, 40, 10, 14] [137, 59, 65, 1, 4, 28],
  .add 142 [5, 54, 48, 10, 50, 58, 40] [137, 36, 39, 141, 5, 29, 35, 1, 4, 58],
  .add 143 [54, 48, 40, 10, 50, 58, 2, 8] [115, 137, 142, 0, 51, 54, 55, 5, 29, 35, 1, 4, 43],
  .add 144 [10, 12, 20, 24, 14, 22, 55, 2] [137, 136, 1, 67, 56, 2],
  .del [136],
  .add 145 [27, 32, 34, 30, 4, 2] [115, 52, 60, 0, 3, 68],
  .add 146 [53, 40, 34, 22, 20, 24, 4, 14, 55] [25, 29, 34, 35, 144, 12, 145, 2, 67, 75, 76, 3, 116],
  .add 147 [7, 2, 20, 24, 14, 22, 55, 34, 44, 40] [52, 53, 54, 2, 75, 76, 4, 28, 33, 144, 3, 12],
  .add 148 [2, 40, 4, 20, 24, 14, 22, 55, 44, 34] [115, 147, 0, 67, 69, 2, 61, 4, 28, 33, 144, 145, 12],
  .del [147],
  .add 149 [27, 50, 42, 40, 52, 34, 32, 30] [60, 61, 62, 3, 94],
  .add 150 [11, 40, 44, 42, 34, 32, 22, 20, 24, 52] [12, 14, 149, 2, 75, 76, 3, 4, 63],
  .add 151 [40, 44, 22, 20, 14, 34, 24, 4, 55] [137, 146, 148, 21, 23, 24, 150, 1, 88, 56, 58, 59, 19, 4, 111],
  .del [88, 146, 148, 150],
  .add 152 [3, 34, 30, 22, 20, 24, 14, 10] [137, 21, 23, 1, 56, 57, 2, 3, 75]
]
private def php5LRATProofTree_l5 : ProofTree (NatLRATStep) := .leaf [
  .add 153 [55, 20, 22] [115, 40, 44, 47, 49, 50, 151, 13, 18, 152, 144, 27, 145, 2, 67, 75, 0, 3, 53],
  .del [47, 144, 151, 152],
  .add 154 [29, 32, 30, 10, 2, 22, 20, 54, 41] [115, 137, 67, 75, 77, 127, 29, 83, 0, 51, 53, 1, 3, 42],
  .del [127],
  .add 155 [35, 28, 50, 10, 2, 22, 20, 54] [115, 137, 38, 42, 45, 2, 52, 56, 62, 0, 1, 70, 29, 5],
  .add 156 [9, 52, 50, 54, 34, 30, 32] [68, 70, 3, 5, 64],
  .add 157 [52, 4, 50, 54, 2, 20, 30, 32, 22, 28, 34] [115, 156, 133, 0, 79, 55, 5],
  .add 158 [4, 34, 30, 32, 2, 10, 50, 54, 20, 22, 28] [115, 137, 145, 2, 41, 157, 29, 1, 51, 57, 0, 3, 68],
  .add 159 [32, 50, 54, 30, 22, 20, 10, 2, 41] [154, 155, 158, 37, 83, 2, 29, 60, 62, 5, 3, 79],
  .del [154, 155, 158],
  .add 160 [5, 28, 20, 22, 12, 10] [137, 36, 37, 1, 2, 56],
  .add 161 [27, 4, 50, 52, 54, 2] [115, 52, 62, 0, 5, 70],
  .del [52],
  .add 162 [28, 50, 54, 52, 2, 12, 10, 22, 20] [115, 137, 160, 161, 2, 41, 1, 51, 59, 0, 5, 70],
  .add 163 [41, 30, 2, 54, 22, 20, 10] [115, 137, 20, 159, 27, 34, 162, 67, 77, 5, 55, 59, 0, 1, 36],
  .del [159],
  .add 164 [33, 48, 44, 40, 14, 10] [137, 27, 33, 1, 4, 58],
  .add 165 [29, 34, 40, 2, 30, 22, 5, 10, 20, 44, 14] [67, 75, 76, 164, 83, 3, 28, 116],
  .del [83],
  .add 166 [5, 40, 30, 22, 20, 10, 2] [36, 37, 38, 39, 165, 160, 2, 27, 28, 60, 61, 3, 4, 78]
]
private def php5LRATProofTree_l6 : ProofTree (NatLRATStep) := .leaf [
  .del [165],
  .add 167 [8, 52, 20, 10, 40, 4, 54, 22, 28, 42, 30, 2, 32] [118, 133, 78, 79, 4, 120, 46],
  .add 168 [13, 32, 22, 20, 28, 30, 40, 10, 4, 54, 2] [28, 29, 167, 68, 69, 89, 3, 45, 48, 2, 4, 61],
  .del [167],
  .add 169 [27, 12, 10, 4, 2, 32, 30] [137, 56, 145, 1, 42],
  .add 170 [32, 28, 4, 2, 10, 22, 20, 30, 40, 54] [115, 137, 168, 169, 2, 41, 45, 1, 51, 57, 0, 3, 68],
  .del [168, 169],
  .add 171 [25, 48, 40, 33, 10] [41, 46, 164],
  .add 172 [48, 42, 40, 12, 10, 22, 20, 28, 33] [137, 171, 2, 56, 61, 1, 4, 43],
  .add 173 [28, 40, 54, 20, 10, 4, 22, 2, 30] [115, 137, 170, 27, 33, 34, 172, 69, 80, 0, 120, 51, 41, 1],
  .del [170, 172],
  .add 174 [33, 40, 48, 46, 16, 10] [137, 27, 33, 1, 4, 43],
  .add 175 [30, 2, 10, 54, 20, 22] [115, 137, 163, 166, 173, 67, 75, 76, 0, 51, 53, 54, 174, 3, 42, 117, 1, 28],
  .del [163, 166, 173],
  .add 176 [29, 40, 10, 54, 50, 2] [67, 76, 77, 143],
  .add 177 [13, 40, 48, 22, 20, 28, 50, 4, 54, 2, 58] [28, 29, 5, 161, 65, 2, 4, 46],
  .add 178 [17, 40, 48, 42, 22, 20, 28] [56, 58, 2, 4, 46],
  .add 179 [2, 10, 20, 22, 54] [137, 175, 18, 19, 176, 140, 69, 70, 142, 177, 162, 35, 178, 1, 41, 43, 2, 4, 61],
  .del [140, 142, 162, 175, 177],
  .add 180 [48, 28, 42, 22, 20, 40, 12, 10] [137, 178, 1, 41, 43, 2, 4, 61]
]
private def php5LRATProofTree_l7 : ProofTree (NatLRATStep) := .leaf [
  .del [178],
  .add 181 [28, 40, 10, 54, 20, 12, 22, 52, 50, 42] [137, 160, 180, 69, 80, 5, 120, 59, 41, 1],
  .del [120, 160, 180],
  .add 182 [40, 12, 10, 42, 52, 54, 20, 22, 3] [137, 90, 19, 181, 76, 77, 5, 107, 59, 4, 1, 43],
  .del [90, 181],
  .add 183 [29, 32, 30, 12, 10, 54, 52, 50] [137, 75, 77, 5, 59, 64, 1, 3, 42],
  .add 184 [15, 52, 54, 50, 32, 30, 22, 20, 28] [41, 42, 2, 60, 62, 3, 5, 79],
  .add 185 [10, 54, 22, 20] [137, 179, 21, 23, 24, 25, 182, 18, 20, 183, 184, 1, 56, 57, 59, 2, 5, 45, 79, 3],
  .del [56, 179, 182, 183, 184],
  .add 186 [48, 52, 54, 50, 34, 30, 32, 40, 22, 20, 42, 28, 44] [4, 89, 65, 3, 5, 79],
  .add 187 [3, 32, 30, 34, 50, 20, 22, 54, 40, 28, 44] [24, 25, 149, 186, 78, 111, 3, 64],
  .del [186],
  .add 188 [49, 32, 28, 30, 20, 22, 2] [69, 78, 133],
  .del [133],
  .add 189 [32, 34, 30, 22, 20, 28, 40, 44, 50, 54, 4] [187, 157, 35, 188, 4, 89, 118, 3, 68],
  .del [89, 157, 187],
  .add 190 [47, 52, 54, 50, 22, 20, 2, 28] [65, 118, 5, 70],
  .del [118],
  .add 191 [25, 28, 20, 22, 40, 54, 50, 30] [115, 37, 45, 46, 189, 23, 33, 34, 161, 190, 4, 69, 111, 0, 55],
  .del [37, 45, 46, 111, 189, 190]
]
private def php5LRATProofTree_l8 : ProofTree (NatLRATStep) := .leaf [
  .add 192 [33, 46, 40, 54, 56, 50, 27] [23, 33, 34, 161, 5, 39, 80, 4],
  .add 193 [52, 2, 30, 36, 54, 56, 50, 27, 32] [161, 5, 38, 79, 3],
  .del [161],
  .add 194 [2, 27, 30, 32, 40, 46, 36, 54, 56, 50, 28, 20, 22] [188, 193, 35, 4, 39, 48, 145],
  .del [188, 193],
  .add 195 [28, 40, 30, 50, 54, 20, 22] [191, 2, 60, 61, 62, 192, 194, 24, 25, 5, 149, 80, 48, 4],
  .del [2, 60, 61, 62, 149, 191, 192, 194],
  .add 196 [3, 32, 48, 38, 30, 40, 54, 58, 50] [24, 25, 5, 64, 65, 3, 4, 48],
  .add 197 [52, 32, 30, 38, 50, 8, 2, 58, 54] [5, 134, 64, 3],
  .del [134],
  .add 198 [32, 38, 30, 48, 40, 8, 50, 58, 54] [196, 197, 35, 117, 116, 3],
  .del [196],
  .add 199 [20, 22] [115, 153, 185, 12, 13, 14, 195, 67, 75, 76, 77, 198, 23, 33, 34, 5, 55, 65, 0, 4, 39],
  .del [75, 76, 77, 185, 195, 198],
  .add 200 [57, 48, 10, 40, 33] [59, 65, 174],
  .add 201 [46, 8, 2, 40, 10, 48, 33, 42] [115, 4, 174, 39, 51, 0],
  .del [174],
  .add 202 [48, 12, 10, 28, 2, 40, 33, 42, 54, 52, 50] [137, 171, 200, 5, 70, 79, 117, 201, 58, 129, 1, 36],
  .del [171, 200, 201],
  .add 203 [33, 54, 10, 50, 40] [115, 137, 23, 27, 33, 34, 176, 202, 69, 80, 5, 55, 59, 0, 1, 36]
]
private def php5LRATProofTree_l9 : ProofTree (NatLRATStep) := .leaf [
  .del [33, 34, 202],
  .add 204 [57, 12, 10, 2, 8] [115, 137, 55, 59, 0, 1, 36],
  .add 205 [5, 38, 30, 32, 10, 12] [137, 36, 38, 1, 3, 57],
  .del [38],
  .add 206 [49, 2, 30, 10, 32, 50, 54] [115, 137, 69, 78, 80, 197, 29, 205, 0, 51, 53, 1, 3, 42],
  .add 207 [35, 42, 40, 48, 10, 12] [137, 42, 48, 1, 4, 58],
  .add 208 [53, 40, 54, 48, 2, 32] [137, 29, 32, 35, 199, 11, 15, 17, 84, 207, 3, 68, 79, 143],
  .del [35],
  .add 209 [34, 30, 32, 48, 54, 40, 50, 2, 10, 42, 52] [156, 116, 143, 3, 79],
  .add 210 [35, 50, 52, 54, 48, 40, 10, 42, 2] [42, 48, 117, 141, 70, 5],
  .add 211 [58, 12, 10, 48, 40, 42, 52, 50, 54] [137, 5, 107, 59, 4, 1, 43],
  .add 212 [15, 28, 40, 42, 48, 34, 38, 8] [36, 41, 43, 129, 4],
  .del [41, 129],
  .add 213 [50, 42, 40, 48, 2, 10, 52, 54, 32] [115, 137, 176, 210, 209, 15, 199, 26, 211, 70, 79, 212, 1, 51, 58, 0, 4, 39],
  .del [176, 209, 210, 212],
  .add 214 [17, 42, 40, 48, 2, 8] [115, 51, 58, 0, 4, 39],
  .add 215 [42, 10, 40, 2, 48, 32, 52, 54] [115, 137, 213, 17, 19, 199, 26, 207, 84, 3, 68, 214, 1, 36, 43, 0, 4, 54],
  .del [36, 43, 213, 214],
  .add 216 [8, 43, 30, 10, 50, 32, 2, 12, 48, 54, 40] [115, 137, 204, 143, 79, 205, 0, 51, 53, 93],
  .del [93, 143]
]
private def php5LRATProofTree_l10 : ProofTree (NatLRATStep) := .leaf [
  .add 217 [10, 40, 48, 54, 52, 32, 2] [215, 28, 31, 199, 15, 17, 216, 70, 156, 5, 42, 48, 141],
  .del [141, 215, 216],
  .add 218 [9, 40, 48, 42, 54, 52, 50, 32, 30] [70, 156, 5, 48, 65, 4],
  .del [48],
  .add 219 [40, 48, 2, 54, 32] [115, 208, 217, 11, 12, 14, 199, 31, 218, 117, 116, 3, 79, 5, 55, 65, 0, 4, 39],
  .del [39, 65, 116, 117, 208, 217, 218],
  .add 220 [8, 30, 32, 10, 12, 2, 54, 52, 50] [115, 137, 204, 5, 79, 205, 0, 51, 53, 1, 3, 42],
  .add 221 [41, 54, 32, 2] [137, 13, 16, 18, 20, 199, 26, 32, 220, 70, 156, 5, 42, 59, 1],
  .del [20, 156, 220],
  .add 222 [52, 50, 2, 54, 58, 8, 32, 38] [197, 5, 12, 15, 204, 199, 26],
  .del [197, 204],
  .add 223 [50, 49, 2, 32, 54, 58, 8, 38] [222, 32, 199, 11, 15, 206],
  .del [206, 222],
  .add 224 [54, 2, 32] [115, 137, 221, 219, 69, 78, 80, 223, 14, 17, 19, 199, 26, 205, 0, 51, 53, 1, 3, 42],
  .del [42, 205, 219, 221, 223],
  .add 225 [51, 34, 32, 2, 4, 14, 55] [115, 137, 14, 17, 19, 153, 26, 1, 51, 57, 0, 3, 68],
  .del [14, 19],
  .add 226 [37, 10, 48, 14, 44] [137, 57, 63, 1, 26, 28, 199, 4, 16],
  .add 227 [10, 58, 50, 44, 48, 55, 32, 34, 38, 14] [137, 226, 3, 15, 18, 153, 26, 31, 32, 4, 107],
  .del [18, 32, 107, 226]
]
private def php5LRATProofTree_l11 : ProofTree (NatLRATStep) := .leaf [
  .add 228 [9, 55, 32, 34, 4, 2, 50, 44, 14] [67, 68, 69, 70, 227, 11, 12, 13, 145, 3, 114, 63],
  .del [63, 67, 68, 70, 114, 145, 227],
  .add 229 [11, 44, 46, 32, 34, 36, 55] [11, 12, 13, 153, 3, 31, 78, 4],
  .del [4, 12, 13, 31, 78, 153],
  .add 230 [2, 32] [115, 137, 224, 40, 44, 49, 50, 225, 228, 0, 51, 53, 54, 55, 229, 1, 26, 28, 29, 199, 15, 16, 3, 94],
  .del [26, 28, 29, 53, 54, 55, 224, 225, 228, 229],
  .add 231 [55, 50, 40, 42, 52, 32, 30, 12, 10] [137, 44, 49, 1, 57, 58, 59, 3, 94],
  .del [49, 57, 58, 59, 94],
  .add 232 [48, 34, 30, 32, 10, 40, 12, 42, 52, 54, 50] [137, 211, 84, 79, 3],
  .del [3, 79, 84, 211],
  .add 233 [49, 50, 54, 52, 12, 32, 10, 30] [137, 80, 103, 5, 64],
  .del [5, 64, 80, 103],
  .add 234 [32] [230, 21, 22, 24, 25, 199, 11, 15, 16, 17, 231, 233, 207, 232],
  .del [15, 21, 22, 24, 25, 207, 230, 231, 232, 233],
  .add 235 [] [115, 137, 234, 23, 27, 30, 199, 11, 16, 17, 203, 40, 44, 50, 1, 164, 51, 69, 0]
]
def php5LRATProofTree : ProofTree (NatLRATStep) := (.seq (.seq (.seq php5LRATProofTree_l0 (.seq php5LRATProofTree_l1 php5LRATProofTree_l2)) (.seq php5LRATProofTree_l3 (.seq php5LRATProofTree_l4 php5LRATProofTree_l5))) (.seq (.seq php5LRATProofTree_l6 (.seq php5LRATProofTree_l7 php5LRATProofTree_l8)) (.seq php5LRATProofTree_l9 (.seq php5LRATProofTree_l10 php5LRATProofTree_l11))))

/-- First-ever live Lean 4.14.0 kernel UNSAT certification of `PHP_5` (6 pigeons, 5 holes:
    30 variables, 81 clauses, 155 LRAT adds + 80 deletions) via `checkNatLRATTree_sound`. -/
theorem php5_lrat_unsat : ¬ Satisfiable php5LRATCNF :=
  checkNatLRATTree_sound php5LRATTree php5LRATProofTree rfl

end PnpLab
