/-
  PnpLab.VeriPBCert — Pure-Kernel Constructive VeriPB Cutting Planes Checker,
  Live PHP_6 / PHP_10 / PHP_20 & Mutilated Chessboard 6×6 / 8×8 Certifications,
  LP-Relaxation Incompleteness Proof, and Ramsey R(3, 4) = 9 LRAT Certification
  (Wave 37, Campaign 4 Deep Strike: H-383 .. H-392)

  Strict TCB Hygiene:
  - Lean 4.14.0 stdlib (`Init`) + `PnpLab.Basic`, `PnpLab.Resolution`, `PnpLab.LRATCert` only
  - ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom `axiom`,
    ZERO `unsafe`, ZERO `@[implemented_by]`, ZERO `@[extern]`, ZERO `Classical.choice`
  - `autoImplicit := false`, `relaxedAutoImplicit := false`
  - All local helpers prefixed with `Vpb` / `vpb` to guarantee zero symbol collisions.
-/

import PnpLab.Basic
import PnpLab.Resolution
import PnpLab.LRATCert

namespace PnpLab

/-! ### Part 1: Constructor-Forced Structurally Recursive Binary Radix Trie `VpbMap` -/

/-- Binary radix trie mapping `Nat` constraint IDs to `Option α`.
    Structurally recursive via constant bit-budget `vpbTrieFuel = 14`
    (collision-free up to 16,383 IDs; sound unconditionally for all `Nat` keys). -/
inductive VpbMap (α : Type) where
  | empty : VpbMap α
  | node  : Option α → VpbMap α → VpbMap α → VpbMap α

/-- Zero-typeclass structurally recursive radix-2 lookup. -/
def VpbMap.getAux {α : Type} : Nat → VpbMap α → Nat → Option α
  | _, .empty, _ => none
  | 0, .node v _ _, _ => v
  | fuel + 1, .node v l r, k =>
    match Nat.beq k 0 with
    | true => v
    | false =>
      match Nat.beq (Nat.mod k 2) 1 with
      | true => VpbMap.getAux fuel l (Nat.div k 2)
      | false => VpbMap.getAux fuel r (Nat.div k 2)

/-- Zero-typeclass constructor-forced radix-2 update (`some x` inserts, `none` deletes). -/
def VpbMap.setAux {α : Type} : Nat → VpbMap α → Nat → Option α → VpbMap α
  | 0, .empty, _, x => .node x .empty .empty
  | 0, .node _ l r, _, x => .node x l r
  | fuel + 1, .empty, k, x =>
    match Nat.beq k 0 with
    | true => .node x .empty .empty
    | false =>
      match Nat.beq (Nat.mod k 2) 1 with
      | true =>
        match VpbMap.setAux fuel .empty (Nat.div k 2) x with
        | .empty => .node none .empty .empty
        | .node v' l' r' => .node none (.node v' l' r') .empty
      | false =>
        match VpbMap.setAux fuel .empty (Nat.div k 2) x with
        | .empty => .node none .empty .empty
        | .node v' l' r' => .node none .empty (.node v' l' r')
  | fuel + 1, .node v l r, k, x =>
    match Nat.beq k 0 with
    | true => .node x l r
    | false =>
      match Nat.beq (Nat.mod k 2) 1 with
      | true =>
        match VpbMap.setAux fuel l (Nat.div k 2) x with
        | .empty => .node v .empty r
        | .node v' l' r' => .node v (.node v' l' r') r
      | false =>
        match VpbMap.setAux fuel r (Nat.div k 2) x with
        | .empty => .node v l .empty
        | .node v' l' r' => .node v l (.node v' l' r')

/-- Default bit-budget for `VpbMap` (collision-free up to `2^14 - 1 = 16,383` IDs). -/
abbrev vpbTrieFuel : Nat := 14

/-- Lookup constraint ID `k` in `VpbMap`. -/
def VpbMap.get {α : Type} (m : VpbMap α) (k : Nat) : Option α :=
  VpbMap.getAux vpbTrieFuel m k

/-- Insert (`some x`) or delete (`none`) constraint ID `k` in `VpbMap`. -/
def VpbMap.set {α : Type} (m : VpbMap α) (k : Nat) (x : Option α) : VpbMap α :=
  VpbMap.setAux vpbTrieFuel m k x

private theorem VpbMap.getAux_empty {α : Type} (fuel k : Nat) :
    VpbMap.getAux fuel (.empty : VpbMap α) k = none := by
  cases fuel <;> rfl

/-- Core constructive soundness invariant for `VpbMap`: any value read back after
    `setAux` is either the newly written value `x` or was already stored at `j`. -/
theorem VpbMap.getAux_setAux_cases {α : Type} :
    ∀ (fuel : Nat) (m : VpbMap α) (k j : Nat) (x : Option α) (c : α),
      VpbMap.getAux fuel (VpbMap.setAux fuel m k x) j = some c →
      x = some c ∨ VpbMap.getAux fuel m j = some c
  | 0, .empty, _, _, _, _, h => Or.inl h
  | 0, .node _ _ _, _, _, _, _, h => Or.inl h
  | fuel + 1, .empty, k, j, x, c, h => by
    cases hk0 : Nat.beq k 0 with
    | true =>
      simp only [VpbMap.setAux, hk0, VpbMap.getAux] at h
      cases hj0 : Nat.beq j 0 with
      | true => simp only [hj0] at h; exact Or.inl h
      | false =>
        simp only [hj0] at h
        cases hj1 : Nat.beq (Nat.mod j 2) 1 <;>
          simp only [hj1, VpbMap.getAux_empty] at h <;> cases h
    | false =>
      cases hk1 : Nat.beq (Nat.mod k 2) 1 with
      | true =>
        simp only [VpbMap.setAux, hk0, hk1] at h
        cases hSub : VpbMap.setAux fuel .empty (Nat.div k 2) x with
        | empty =>
          rw [hSub] at h; simp only [VpbMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; cases h
          | false =>
            simp only [hj0] at h
            cases hj1 : Nat.beq (Nat.mod j 2) 1 <;>
              simp only [hj1, VpbMap.getAux_empty] at h <;> cases h
        | node v' l' r' =>
          rw [hSub] at h; simp only [VpbMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; cases h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1] at h
              rw [← hSub] at h
              rcases VpbMap.getAux_setAux_cases fuel .empty (Nat.div k 2) (Nat.div j 2) x c h with hx | hOld
              · exact Or.inl hx
              · rw [VpbMap.getAux_empty] at hOld; cases hOld
            | false =>
              simp only [hj0, hj1, VpbMap.getAux_empty] at h; cases h
      | false =>
        simp only [VpbMap.setAux, hk0, hk1] at h
        cases hSub : VpbMap.setAux fuel .empty (Nat.div k 2) x with
        | empty =>
          rw [hSub] at h; simp only [VpbMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; cases h
          | false =>
            simp only [hj0] at h
            cases hj1 : Nat.beq (Nat.mod j 2) 1 <;>
              simp only [hj1, VpbMap.getAux_empty] at h <;> cases h
        | node v' l' r' =>
          rw [hSub] at h; simp only [VpbMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; cases h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1, VpbMap.getAux_empty] at h; cases h
            | false =>
              simp only [hj0, hj1] at h
              rw [← hSub] at h
              rcases VpbMap.getAux_setAux_cases fuel .empty (Nat.div k 2) (Nat.div j 2) x c h with hx | hOld
              · exact Or.inl hx
              · rw [VpbMap.getAux_empty] at hOld; cases hOld
  | fuel + 1, .node v l r, k, j, x, c, h => by
    cases hk0 : Nat.beq k 0 with
    | true =>
      simp only [VpbMap.setAux, hk0, VpbMap.getAux] at h
      cases hj0 : Nat.beq j 0 with
      | true => simp only [hj0] at h; exact Or.inl h
      | false =>
        simp only [hj0] at h
        right; simp only [VpbMap.getAux, hj0]; exact h
    | false =>
      cases hk1 : Nat.beq (Nat.mod k 2) 1 with
      | true =>
        simp only [VpbMap.setAux, hk0, hk1] at h
        cases hSub : VpbMap.setAux fuel l (Nat.div k 2) x with
        | empty =>
          rw [hSub] at h; simp only [VpbMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; right; simp only [VpbMap.getAux, hj0]; exact h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true => simp only [hj0, hj1, VpbMap.getAux_empty] at h; cases h
            | false => simp only [hj0, hj1] at h; right; simp only [VpbMap.getAux, hj0, hj1]; exact h
        | node v' l' r' =>
          rw [hSub] at h; simp only [VpbMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; right; simp only [VpbMap.getAux, hj0]; exact h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true =>
              simp only [hj0, hj1] at h; rw [← hSub] at h
              rcases VpbMap.getAux_setAux_cases fuel l (Nat.div k 2) (Nat.div j 2) x c h with hx | hOld
              · exact Or.inl hx
              · right; simp only [VpbMap.getAux, hj0, hj1]; exact hOld
            | false =>
              simp only [hj0, hj1] at h; right; simp only [VpbMap.getAux, hj0, hj1]; exact h
      | false =>
        simp only [VpbMap.setAux, hk0, hk1] at h
        cases hSub : VpbMap.setAux fuel r (Nat.div k 2) x with
        | empty =>
          rw [hSub] at h; simp only [VpbMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; right; simp only [VpbMap.getAux, hj0]; exact h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true => simp only [hj0, hj1] at h; right; simp only [VpbMap.getAux, hj0, hj1]; exact h
            | false => simp only [hj0, hj1, VpbMap.getAux_empty] at h; cases h
        | node v' l' r' =>
          rw [hSub] at h; simp only [VpbMap.getAux] at h
          cases hj0 : Nat.beq j 0 with
          | true => simp only [hj0] at h; right; simp only [VpbMap.getAux, hj0]; exact h
          | false =>
            cases hj1 : Nat.beq (Nat.mod j 2) 1 with
            | true => simp only [hj0, hj1] at h; right; simp only [VpbMap.getAux, hj0, hj1]; exact h
            | false =>
              simp only [hj0, hj1] at h; rw [← hSub] at h
              rcases VpbMap.getAux_setAux_cases fuel r (Nat.div k 2) (Nat.div j 2) x c h with hx | hOld
              · exact Or.inl hx
              · right; simp only [VpbMap.getAux, hj0, hj1]; exact hOld

theorem VpbMap.get_set_cases {α : Type} (m : VpbMap α) (k j : Nat) (x : Option α) (c : α)
    (h : (m.set k x).get j = some c) :
    x = some c ∨ m.get j = some c :=
  VpbMap.getAux_setAux_cases vpbTrieFuel m k j x c h

/-! ### Part 2: Normalized VeriPB Cutting Planes Engine & Constructive Soundness (H-383) -/

/-- A normalized pseudo-Boolean term `coeff * ℓ`, where `pos = true` denotes `x_var`
    and `pos = false` denotes `¬x_var = 1 - x_var`. Always `coeff : Nat` (non-negative). -/
structure VpbTerm where
  var   : Nat
  pos   : Bool
  coeff : Nat
deriving Repr

/-- Normalized VeriPB pseudo-Boolean linear inequality `∑ c_i · ℓ_i ≥ deg` over `0-1` variables. -/
structure VpbConstraint where
  terms : List VpbTerm
  deg   : Nat
deriving Repr

/-- Totalized extension of `a : Assignment n` to all `Nat` variable indices. -/
def vpbExtendAsgn {n : Nat} (a : Assignment n) (k : Nat) : Bool :=
  if h : k < n then a ⟨k, h⟩ else false

/-- `0-1` evaluation of a Boolean literal `(v, pos)` under `a : Nat → Bool`. -/
def vpbEvalLit (a : Nat → Bool) (v : Nat) (pos : Bool) : Nat :=
  match a v == pos with
  | true => 1
  | false => 0

/-- Exact `Nat` evaluation of the LHS `∑ c_i · ℓ_i` of a normalized PB constraint. -/
def vpbEvalTerms (a : Nat → Bool) : List VpbTerm → Nat
  | [] => 0
  | t :: rest => t.coeff * vpbEvalLit a t.var t.pos + vpbEvalTerms a rest

/-- Semantic satisfaction of a normalized VeriPB constraint under `a : Nat → Bool`. -/
def vpbHolds (a : Nat → Bool) (c : VpbConstraint) : Prop :=
  c.deg ≤ vpbEvalTerms a c.terms

/-- Every active constraint stored in `db` holds under `a`. -/
def vpbMapHolds (a : Nat → Bool) (db : VpbMap VpbConstraint) : Prop :=
  ∀ (k : Nat) (c : VpbConstraint), db.get k = some c → vpbHolds a c

private theorem vpbEvalLit_le_one (a : Nat → Bool) (v : Nat) (pos : Bool) :
    vpbEvalLit a v pos ≤ 1 := by
  unfold vpbEvalLit
  cases (a v == pos) <;> decide

private theorem vpbEvalLit_compl_sum (a : Nat → Bool) (v : Nat) (p1 p2 : Bool)
    (hNe : (p1 == p2) = false) :
    vpbEvalLit a v p1 + vpbEvalLit a v p2 = 1 := by
  unfold vpbEvalLit
  cases hA : a v <;> cases p1 <;> cases p2 <;> simp_all

/-- O(1) pure-kernel `a ≤ b` via GMP primitives `Nat.sub` + `Nat.beq` (avoids unary `Nat.brecOn`). -/
def vpbFastLe (a b : Nat) : Bool :=
  Nat.beq (Nat.sub a b) 0

/-- O(1) pure-kernel `a < b` via `vpbFastLe (a + 1) b`. -/
def vpbFastLt (a b : Nat) : Bool :=
  vpbFastLe (a + 1) b

private theorem vpbFastLe_eq_true_iff (a b : Nat) :
    vpbFastLe a b = true ↔ a ≤ b := by
  unfold vpbFastLe
  constructor
  · intro h
    have h0 : a - b = 0 := Nat.eq_of_beq_eq_true h
    omega
  · intro h
    have h0 : a - b = 0 := by omega
    rw [show Nat.sub a b = a - b from rfl, h0]
    rfl

private theorem vpbFastLe_eq_false_iff (a b : Nat) :
    vpbFastLe a b = false ↔ b < a := by
  cases h : vpbFastLe a b with
  | true =>
    have hLe := (vpbFastLe_eq_true_iff a b).mp h
    constructor
    · intro hc; cases hc
    · intro hLt; omega
  | false =>
    constructor
    · intro _
      have hNot : ¬ (a ≤ b) := fun hLe => by
        have ht := (vpbFastLe_eq_true_iff a b).mpr hLe
        rw [ht] at h; cases h
      omega
    · intro _; rfl

/-- Zero-typeclass Boolean equality for fast pure-kernel reduction. -/
def vpbBoolEq : Bool → Bool → Bool
  | true, true => true
  | false, false => true
  | _, _ => false

private theorem vpbBoolEq_eq_true (a b : Bool) : vpbBoolEq a b = true ↔ a = b := by
  cases a <;> cases b <;> decide

private theorem vpbBoolEq_eq_false (a b : Bool) : vpbBoolEq a b = false ↔ (a == b) = false := by
  cases a <;> cases b <;> decide

/-- Tail-recursive list reversal for `O(1)` stack depth in Lean 4 kernel WHNF. -/
private def vpbRevAcc {α : Type} : List α → List α → List α
  | [], acc => acc
  | x :: xs, acc => vpbRevAcc xs (x :: acc)

/-- Tail-recursive pure structurally recursive merge-addition of two term lists with exact
    `x + (1 - x) = 1` cancellation (zero `let rec`, zero `WellFounded.fix`, zero typeclasses,
    `O(1)` kernel WHNF stack depth). Sound unconditionally for every `fuel : Nat`. -/
def vpbAddTermsLoop :
    Nat → List VpbTerm → List VpbTerm → List VpbTerm → Nat → List VpbTerm × Nat
  | 0, xs, ys, acc, cancel => (vpbRevAcc acc (xs ++ ys), cancel)
  | _ + 1, [], ys, acc, cancel => (vpbRevAcc acc ys, cancel)
  | _ + 1, xs, [], acc, cancel => (vpbRevAcc acc xs, cancel)
  | fuel + 1, x :: xs, y :: ys, acc, cancel =>
    match vpbFastLe x.var y.var with
    | true =>
      match Nat.beq x.var y.var with
      | true =>
        match vpbBoolEq x.pos y.pos with
        | true =>
          vpbAddTermsLoop fuel xs ys (⟨x.var, x.pos, Nat.add x.coeff y.coeff⟩ :: acc) cancel
        | false =>
          match vpbFastLe x.coeff y.coeff with
          | true =>
            match Nat.beq x.coeff y.coeff with
            | true => vpbAddTermsLoop fuel xs ys acc (Nat.add x.coeff cancel)
            | false =>
              vpbAddTermsLoop fuel xs ys
                (⟨y.var, y.pos, Nat.sub y.coeff x.coeff⟩ :: acc) (Nat.add x.coeff cancel)
          | false =>
            vpbAddTermsLoop fuel xs ys
              (⟨x.var, x.pos, Nat.sub x.coeff y.coeff⟩ :: acc) (Nat.add y.coeff cancel)
      | false =>
        vpbAddTermsLoop fuel xs (y :: ys) (x :: acc) cancel
    | false =>
      vpbAddTermsLoop fuel (x :: xs) ys (y :: acc) cancel

/-- Merge-addition of two normalized term lists with full cancellation. -/
def vpbAddTerms (xs ys : List VpbTerm) : List VpbTerm × Nat :=
  vpbAddTermsLoop (Nat.add xs.length ys.length) xs ys [] 0

/-- VeriPB Addition rule (`add`): sums two constraints with automatic literal cancellation. -/
def vpbAdd (c1 c2 : VpbConstraint) : VpbConstraint :=
  match vpbAddTerms c1.terms c2.terms with
  | (ts, cancel) => ⟨ts, Nat.sub (Nat.add c1.deg c2.deg) cancel⟩

/-- Scale every term coefficient by `k : Nat`. -/
def vpbScaleTerms (k : Nat) : List VpbTerm → List VpbTerm
  | [] => []
  | t :: rest => ⟨t.var, t.pos, Nat.mul k t.coeff⟩ :: vpbScaleTerms k rest

/-- VeriPB Scalar Multiplication rule (`scale`): multiplies a constraint by `k : Nat`. -/
def vpbScale (k : Nat) (c : VpbConstraint) : VpbConstraint :=
  match Nat.beq k 0 with
  | true => ⟨[], 0⟩
  | false =>
    match Nat.beq k 1 with
    | true => c
    | false => ⟨vpbScaleTerms k c.terms, Nat.mul k c.deg⟩

/-- Exact `Nat` ceiling division `⌈x / d⌉` for `d > 0` (zero typeclasses). -/
def vpbCeilDiv (x d : Nat) : Nat :=
  Nat.div (Nat.sub (Nat.add x d) 1) d

/-- Divide every term coefficient by `d > 0` with ceiling rounding. -/
def vpbDivTerms (d : Nat) : List VpbTerm → List VpbTerm
  | [] => []
  | t :: rest => ⟨t.var, t.pos, vpbCeilDiv t.coeff d⟩ :: vpbDivTerms d rest

/-- VeriPB Chvátal–Gomory Division-Rounding rule (`div`):
    divides all coefficients and RHS by `d > 0` with ceiling rounding `⌈· / d⌉`. -/
def vpbDiv (d : Nat) (c : VpbConstraint) : VpbConstraint :=
  match Nat.beq d 0 with
  | true => ⟨[], 0⟩
  | false => ⟨vpbDivTerms d c.terms, vpbCeilDiv c.deg d⟩

/-- Zero-typeclass `min` on `Nat` via `vpbFastLe`. -/
def vpbNatMin (a b : Nat) : Nat :=
  match vpbFastLe a b with
  | true => a
  | false => b

/-- Saturate every term coefficient to `min(c_i, b)`. -/
def vpbSatTerms (b : Nat) : List VpbTerm → List VpbTerm
  | [] => []
  | t :: rest => ⟨t.var, t.pos, vpbNatMin t.coeff b⟩ :: vpbSatTerms b rest

/-- VeriPB Saturation rule (`sat`): replaces each `c_i` with `min(c_i, deg)`. -/
def vpbSat (c : VpbConstraint) : VpbConstraint :=
  ⟨vpbSatTerms c.deg c.terms, c.deg⟩

/-- Eliminate all terms on variable `v` and sum their dropped coefficients. -/
def vpbWeakenTerms (v : Nat) : List VpbTerm → List VpbTerm × Nat
  | [] => ([], 0)
  | t :: rest =>
    match vpbWeakenTerms v rest with
    | (ts', dropped) =>
      match Nat.beq t.var v with
      | true => (ts', Nat.add t.coeff dropped)
      | false => (t :: ts', dropped)

/-- VeriPB Weakening rule (`weaken`): drops variable `v` and reduces RHS by its coefficients. -/
def vpbWeaken (v : Nat) (c : VpbConstraint) : VpbConstraint :=
  match vpbWeakenTerms v c.terms with
  | (ts', dropped) => ⟨ts', Nat.sub c.deg dropped⟩

/-- Check whether a `Clause n` has strictly increasing variable indices (fast-path normal form). -/
def vpbClauseAscAux {n : Nat} (prev : Nat) : Clause n → Bool
  | [] => true
  | l :: rest =>
    match vpbFastLt prev l.1.val with
    | true => vpbClauseAscAux l.1.val rest
    | false => false

def vpbClauseIsAsc {n : Nat} : Clause n → Bool
  | [] => true
  | l :: rest => vpbClauseAscAux l.1.val rest

/-- Direct unit-term mapping of a clause `c` to `[1·ℓ_1, ..., 1·ℓ_k]`. -/
def vpbClauseToUnitTerms {n : Nat} : Clause n → List VpbTerm
  | [] => []
  | l :: rest => ⟨l.1.val, l.2, 1⟩ :: vpbClauseToUnitTerms rest

/-- General clause-to-normalized-PB conversion (handles unsorted, duplicate, or tautological clauses). -/
def vpbOfClauseAux {n : Nat} : Clause n → List VpbTerm × Nat
  | [] => ([], 0)
  | l :: rest =>
    match vpbOfClauseAux rest with
    | (ts, cancel) =>
      match vpbAddTerms [⟨l.1.val, l.2, 1⟩] ts with
      | (ts', c') => (ts', Nat.add cancel c')

/-- Bridge from `Clause n` (`⋁ ℓ_i`) to normalized PB constraint `∑ 1 · ℓ_i ≥ 1` (with `O(k)` fast
    path when literals are already strictly increasing in variable index). -/
def vpbOfClause {n : Nat} (c : Clause n) : VpbConstraint :=
  match vpbClauseIsAsc c with
  | true => ⟨vpbClauseToUnitTerms c, 1⟩
  | false =>
    match vpbOfClauseAux c with
    | (ts, cancel) => ⟨ts, Nat.sub 1 cancel⟩

/-- Check whether a PB constraint is a literal contradiction `0 ≥ d` with `d ≥ 1`. -/
def vpbIsContradiction (c : VpbConstraint) : Bool :=
  match c.terms with
  | [] => vpbFastLe 1 c.deg
  | _ :: _ => false

/-! #### Algebraic Soundness Theorems for Every VeriPB Cutting Planes Rule -/

private theorem vpbEvalTerms_append (a : Nat → Bool) :
    ∀ (xs ys : List VpbTerm),
      vpbEvalTerms a (xs ++ ys) = vpbEvalTerms a xs + vpbEvalTerms a ys
  | [], ys => by simp [vpbEvalTerms]
  | x :: xs, ys => by
    rw [List.cons_append]
    simp only [vpbEvalTerms]
    rw [vpbEvalTerms_append a xs ys]
    omega

private theorem vpbEvalTerms_revAcc (a : Nat → Bool) :
    ∀ (xs acc : List VpbTerm),
      vpbEvalTerms a (vpbRevAcc xs acc) = vpbEvalTerms a xs + vpbEvalTerms a acc
  | [], acc => by simp [vpbRevAcc, vpbEvalTerms]
  | x :: xs, acc => by
    unfold vpbRevAcc
    rw [vpbEvalTerms_revAcc a xs (x :: acc)]
    simp only [vpbEvalTerms]
    omega

private theorem vpbEvalTerms_addLoop (a : Nat → Bool) :
    ∀ (fuel : Nat) (xs ys acc : List VpbTerm) (cancel : Nat),
      vpbEvalTerms a (vpbAddTermsLoop fuel xs ys acc cancel).1 +
      (vpbAddTermsLoop fuel xs ys acc cancel).2 =
      vpbEvalTerms a xs + vpbEvalTerms a ys + vpbEvalTerms a acc + cancel
  | 0, xs, ys, acc, cancel => by
    unfold vpbAddTermsLoop
    simp only [vpbEvalTerms_revAcc, vpbEvalTerms_append]
    omega
  | _ + 1, [], ys, acc, cancel => by
    unfold vpbAddTermsLoop
    simp only [vpbEvalTerms_revAcc, vpbEvalTerms]
    omega
  | _ + 1, x :: xs, [], acc, cancel => by
    unfold vpbAddTermsLoop
    simp only [vpbEvalTerms_revAcc, vpbEvalTerms]
    omega
  | fuel + 1, x :: xs, y :: ys, acc, cancel => by
    unfold vpbAddTermsLoop
    cases hBle : vpbFastLe x.var y.var with
    | false =>
      rw [vpbEvalTerms_addLoop a fuel (x :: xs) ys (y :: acc) cancel]
      simp only [vpbEvalTerms]
      omega
    | true =>
      cases hBeq : Nat.beq x.var y.var with
      | false =>
        rw [vpbEvalTerms_addLoop a fuel xs (y :: ys) (x :: acc) cancel]
        simp only [vpbEvalTerms]
        omega
      | true =>
        have hVarEq : x.var = y.var := Nat.eq_of_beq_eq_true hBeq
        cases hPos : vpbBoolEq x.pos y.pos with
        | true =>
          have hPosEq : x.pos = y.pos := (vpbBoolEq_eq_true x.pos y.pos).mp hPos
          rw [vpbEvalTerms_addLoop a fuel xs ys (⟨x.var, x.pos, Nat.add x.coeff y.coeff⟩ :: acc) cancel]
          simp only [vpbEvalTerms]
          rw [hVarEq, hPosEq]
          have hAddN : Nat.add x.coeff y.coeff = x.coeff + y.coeff := rfl
          rw [hAddN]
          have hDist : (x.coeff + y.coeff) * vpbEvalLit a y.var y.pos =
              x.coeff * vpbEvalLit a y.var y.pos + y.coeff * vpbEvalLit a y.var y.pos :=
            Nat.add_mul x.coeff y.coeff (vpbEvalLit a y.var y.pos)
          omega
        | false =>
          have hCompl : vpbEvalLit a y.var x.pos + vpbEvalLit a y.var y.pos = 1 :=
            vpbEvalLit_compl_sum a y.var x.pos y.pos ((vpbBoolEq_eq_false x.pos y.pos).mp hPos)
          cases hCLe : vpbFastLe x.coeff y.coeff with
          | true =>
            have hxLeY : x.coeff ≤ y.coeff := (vpbFastLe_eq_true_iff x.coeff y.coeff).mp hCLe
            cases hCEq : Nat.beq x.coeff y.coeff with
            | true =>
              have hxEqY : x.coeff = y.coeff := Nat.eq_of_beq_eq_true hCEq
              rw [vpbEvalTerms_addLoop a fuel xs ys acc (Nat.add x.coeff cancel)]
              simp only [vpbEvalTerms]
              rw [hVarEq, hxEqY]
              have hPair : y.coeff * vpbEvalLit a y.var x.pos + y.coeff * vpbEvalLit a y.var y.pos = y.coeff := by
                rw [← Nat.mul_add, hCompl, Nat.mul_one]
              have hAddN : Nat.add y.coeff cancel = y.coeff + cancel := rfl
              rw [hAddN]; omega
            | false =>
              rw [vpbEvalTerms_addLoop a fuel xs ys (⟨y.var, y.pos, Nat.sub y.coeff x.coeff⟩ :: acc) (Nat.add x.coeff cancel)]
              simp only [vpbEvalTerms]
              rw [hVarEq]
              have hSubN : Nat.sub y.coeff x.coeff = y.coeff - x.coeff := rfl
              have hAddN : Nat.add x.coeff cancel = x.coeff + cancel := rfl
              rw [hSubN, hAddN]
              have hSplit : y.coeff * vpbEvalLit a y.var y.pos =
                  (y.coeff - x.coeff) * vpbEvalLit a y.var y.pos +
                  x.coeff * vpbEvalLit a y.var y.pos := by
                rw [← Nat.add_mul, Nat.sub_add_cancel hxLeY]
              have hPair : x.coeff * vpbEvalLit a y.var x.pos + x.coeff * vpbEvalLit a y.var y.pos = x.coeff := by
                rw [← Nat.mul_add, hCompl, Nat.mul_one]
              omega
          | false =>
            have hyLtX : y.coeff < x.coeff := (vpbFastLe_eq_false_iff x.coeff y.coeff).mp hCLe
            have hyLeX : y.coeff ≤ x.coeff := Nat.le_of_lt hyLtX
            rw [vpbEvalTerms_addLoop a fuel xs ys (⟨x.var, x.pos, Nat.sub x.coeff y.coeff⟩ :: acc) (Nat.add y.coeff cancel)]
            simp only [vpbEvalTerms]
            rw [hVarEq]
            have hSubN : Nat.sub x.coeff y.coeff = x.coeff - y.coeff := rfl
            have hAddN : Nat.add y.coeff cancel = y.coeff + cancel := rfl
            rw [hSubN, hAddN]
            have hSplit : x.coeff * vpbEvalLit a y.var x.pos =
                (x.coeff - y.coeff) * vpbEvalLit a y.var x.pos +
                y.coeff * vpbEvalLit a y.var x.pos := by
              rw [← Nat.add_mul, Nat.sub_add_cancel hyLeX]
            have hPair : y.coeff * vpbEvalLit a y.var x.pos + y.coeff * vpbEvalLit a y.var y.pos = y.coeff := by
              rw [← Nat.mul_add, hCompl, Nat.mul_one]
            omega

/-- Exact algebraic conservation invariant for `vpbAddTerms` with cancellation. -/
theorem vpbEvalTerms_add (a : Nat → Bool) (xs ys : List VpbTerm) :
    vpbEvalTerms a (vpbAddTerms xs ys).1 + (vpbAddTerms xs ys).2 =
    vpbEvalTerms a xs + vpbEvalTerms a ys := by
  unfold vpbAddTerms
  rw [vpbEvalTerms_addLoop]
  simp [vpbEvalTerms]

/-- Soundness of VeriPB Addition (`add`) with `x + (1 - x) = 1` cancellation. -/
theorem vpbAdd_sound (a : Nat → Bool) (c1 c2 : VpbConstraint)
    (h1 : vpbHolds a c1) (h2 : vpbHolds a c2) :
    vpbHolds a (vpbAdd c1 c2) := by
  unfold vpbHolds at h1 h2 ⊢
  unfold vpbAdd
  have hEq := vpbEvalTerms_add a c1.terms c2.terms
  cases hAdd : vpbAddTerms c1.terms c2.terms with
  | mk ts cancel =>
    rw [hAdd] at hEq
    simp only [] at hEq ⊢
    have hSubN : Nat.sub (Nat.add c1.deg c2.deg) cancel = (c1.deg + c2.deg) - cancel := rfl
    rw [hSubN]; omega

private theorem vpbEvalTerms_scale (a : Nat → Bool) (k : Nat) :
    ∀ (ts : List VpbTerm), vpbEvalTerms a (vpbScaleTerms k ts) = k * vpbEvalTerms a ts
  | [] => by simp [vpbScaleTerms, vpbEvalTerms]
  | t :: rest => by
    simp only [vpbScaleTerms, vpbEvalTerms, vpbEvalTerms_scale a k rest]
    change (k * t.coeff) * vpbEvalLit a t.var t.pos + k * vpbEvalTerms a rest =
      k * (t.coeff * vpbEvalLit a t.var t.pos + vpbEvalTerms a rest)
    rw [Nat.mul_add, Nat.mul_assoc]

/-- Soundness of VeriPB Scalar Multiplication (`scale`). -/
theorem vpbScale_sound (a : Nat → Bool) (k : Nat) (c : VpbConstraint)
    (h : vpbHolds a c) :
    vpbHolds a (vpbScale k c) := by
  unfold vpbScale
  cases hk0 : Nat.beq k 0 with
  | true => unfold vpbHolds; exact Nat.zero_le _
  | false =>
    cases hk1 : Nat.beq k 1 with
    | true => exact h
    | false =>
      unfold vpbHolds at h ⊢
      change k * c.deg ≤ vpbEvalTerms a (vpbScaleTerms k c.terms)
      rw [vpbEvalTerms_scale]
      exact Nat.mul_le_mul_left k h

private theorem vpbCeilDiv_mul_ge (x d : Nat) (hd : 0 < d) :
    x ≤ d * vpbCeilDiv x d := by
  change x ≤ d * ((x + d - 1) / d)
  have hModLt : (x + d - 1) % d < d := Nat.mod_lt (x + d - 1) hd
  have hModLe : (x + d - 1) % d ≤ d - 1 := Nat.le_sub_one_of_lt hModLt
  have hDiv : d * ((x + d - 1) / d) + (x + d - 1) % d = x + d - 1 := Nat.div_add_mod (x + d - 1) d
  have hAssoc : x + (d - 1) = x + d - 1 := (Nat.add_sub_assoc hd x).symm
  have hSum : x + (x + d - 1) % d ≤ d * ((x + d - 1) / d) + (x + d - 1) % d := by
    calc x + (x + d - 1) % d
        ≤ x + (d - 1) := Nat.add_le_add_left hModLe x
      _ = x + d - 1 := hAssoc
      _ = d * ((x + d - 1) / d) + (x + d - 1) % d := hDiv.symm
  exact Nat.le_of_add_le_add_right hSum

private theorem vpbCeilDiv_le_of_le_mul (b d s : Nat) (hd : 0 < d) (h : b ≤ d * s) :
    vpbCeilDiv b d ≤ s := by
  change (b + d - 1) / d ≤ s
  have hGe : d * ((b + d - 1) / d) ≤ b + d - 1 := by
    have hDiv := Nat.div_add_mod (b + d - 1) d
    calc d * ((b + d - 1) / d)
        ≤ d * ((b + d - 1) / d) + (b + d - 1) % d := Nat.le_add_right _ _
      _ = b + d - 1 := hDiv
  have hPos : 0 < b + d := Nat.lt_of_lt_of_le hd (Nat.le_add_left d b)
  have hSubLt : b + d - 1 < b + d := Nat.sub_lt hPos Nat.zero_lt_one
  have hAddLe : b + d ≤ d * (s + 1) := by
    rw [Nat.mul_succ]
    exact Nat.add_le_add_right h d
  have hMulLt : d * ((b + d - 1) / d) < d * (s + 1) :=
    Nat.lt_of_le_of_lt hGe (Nat.lt_of_lt_of_le hSubLt hAddLe)
  rcases Decidable.em ((b + d - 1) / d ≤ s) with hOk | hNot
  · exact hOk
  · have hGt : s + 1 ≤ (b + d - 1) / d := Nat.succ_le_of_lt (Nat.lt_of_not_le hNot)
    exact False.elim (Nat.not_lt_of_ge (Nat.mul_le_mul_left d hGt) hMulLt)

private theorem vpbEvalTerms_div_le (a : Nat → Bool) (d : Nat) (hd : 0 < d) :
    ∀ (ts : List VpbTerm), vpbEvalTerms a ts ≤ d * vpbEvalTerms a (vpbDivTerms d ts)
  | [] => by simp [vpbDivTerms, vpbEvalTerms]
  | t :: rest => by
    simp only [vpbDivTerms, vpbEvalTerms]
    rw [Nat.mul_add]
    have hHead : t.coeff * vpbEvalLit a t.var t.pos ≤
        d * (vpbCeilDiv t.coeff d * vpbEvalLit a t.var t.pos) := by
      rw [← Nat.mul_assoc]
      exact Nat.mul_le_mul_right _ (vpbCeilDiv_mul_ge t.coeff d hd)
    exact Nat.add_le_add hHead (vpbEvalTerms_div_le a d hd rest)

/-- Soundness of VeriPB Chvátal–Gomory Division-Rounding (`div`). -/
theorem vpbDiv_sound (a : Nat → Bool) (d : Nat) (c : VpbConstraint)
    (h : vpbHolds a c) :
    vpbHolds a (vpbDiv d c) := by
  unfold vpbDiv
  cases hd0 : Nat.beq d 0 with
  | true => unfold vpbHolds; exact Nat.zero_le _
  | false =>
    have hdPos : 0 < d := by
      cases d with
      | zero => cases hd0
      | succ _ => exact Nat.zero_lt_succ _
    unfold vpbHolds at h ⊢
    have hChain : c.deg ≤ d * vpbEvalTerms a (vpbDivTerms d c.terms) :=
      Nat.le_trans h (vpbEvalTerms_div_le a d hdPos c.terms)
    exact vpbCeilDiv_le_of_le_mul c.deg d _ hdPos hChain

private theorem vpbNatMin_eq_left {a b : Nat} (h : a ≤ b) : vpbNatMin a b = a := by
  unfold vpbNatMin
  rw [(vpbFastLe_eq_true_iff a b).mpr h]

private theorem vpbNatMin_eq_right {a b : Nat} (h : b ≤ a) : vpbNatMin a b = b := by
  unfold vpbNatMin
  cases hLe : vpbFastLe a b with
  | true =>
    have hab := (vpbFastLe_eq_true_iff a b).mp hLe
    dsimp only; omega
  | false => rfl

private theorem vpbSatTerms_aux (a : Nat → Bool) (b : Nat) :
    ∀ (ts : List VpbTerm),
      b ≤ vpbEvalTerms a (vpbSatTerms b ts) ∨
      vpbEvalTerms a ts ≤ vpbEvalTerms a (vpbSatTerms b ts)
  | [] => Or.inr (Nat.le_refl 0)
  | t :: rest => by
    simp only [vpbSatTerms, vpbEvalTerms]
    unfold vpbEvalLit
    cases (a t.var == t.pos) with
    | false =>
      simp only [Nat.mul_zero, Nat.zero_add]
      exact vpbSatTerms_aux a b rest
    | true =>
      simp only [Nat.mul_one]
      rcases Nat.le_total b t.coeff with hGe | hLe
      · left
        rw [vpbNatMin_eq_right hGe]
        exact Nat.le_add_right b _
      · rw [vpbNatMin_eq_left hLe]
        rcases vpbSatTerms_aux a b rest with hSat | hGeR
        · left; exact Nat.le_trans hSat (Nat.le_add_left _ _)
        · right; exact Nat.add_le_add_left hGeR t.coeff

/-- Soundness of VeriPB Saturation (`sat`: `c_i ↦ min(c_i, deg)`). -/
theorem vpbSat_sound (a : Nat → Bool) (c : VpbConstraint)
    (h : vpbHolds a c) :
    vpbHolds a (vpbSat c) := by
  unfold vpbHolds at h ⊢
  unfold vpbSat
  simp only []
  rcases vpbSatTerms_aux a c.deg c.terms with hSat | hGe
  · exact hSat
  · exact Nat.le_trans h hGe

private theorem vpbEvalTerms_weaken (a : Nat → Bool) (v : Nat) :
    ∀ (ts : List VpbTerm),
      vpbEvalTerms a ts ≤ vpbEvalTerms a (vpbWeakenTerms v ts).1 + (vpbWeakenTerms v ts).2
  | [] => by simp [vpbWeakenTerms, vpbEvalTerms]
  | t :: rest => by
    have ih := vpbEvalTerms_weaken a v rest
    unfold vpbWeakenTerms
    cases hW : vpbWeakenTerms v rest with
    | mk ts' dropped =>
      rw [hW] at ih
      cases hEq : Nat.beq t.var v with
      | true =>
        simp only [vpbEvalTerms] at ih ⊢
        have hAddN : Nat.add t.coeff dropped = t.coeff + dropped := rfl
        rw [hAddN]
        have hLit : t.coeff * vpbEvalLit a t.var t.pos ≤ t.coeff := by
          have := vpbEvalLit_le_one a t.var t.pos
          have := Nat.mul_le_mul_left t.coeff this
          omega
        omega
      | false =>
        simp only [vpbEvalTerms] at ih ⊢
        omega

/-- Soundness of VeriPB Weakening (`weaken`). -/
theorem vpbWeaken_sound (a : Nat → Bool) (v : Nat) (c : VpbConstraint)
    (h : vpbHolds a c) :
    vpbHolds a (vpbWeaken v c) := by
  unfold vpbHolds at h ⊢
  unfold vpbWeaken
  have hW := vpbEvalTerms_weaken a v c.terms
  cases hRes : vpbWeakenTerms v c.terms with
  | mk ts' dropped =>
    rw [hRes] at hW
    simp only [] at hW ⊢
    have hSubN : Nat.sub c.deg dropped = c.deg - dropped := rfl
    rw [hSubN]; omega

private theorem vpbClauseToUnitTerms_ge {n : Nat} (a : Assignment n) :
    ∀ (c : Clause n),
      SatisfiesClause a c →
      1 ≤ vpbEvalTerms (vpbExtendAsgn a) (vpbClauseToUnitTerms c)
  | [], h => by rcases h with ⟨l, hl, _⟩; cases hl
  | l :: rest, h => by
    simp only [vpbClauseToUnitTerms, vpbEvalTerms, Nat.one_mul]
    rcases h with ⟨l', hl', ha⟩
    cases hl' with
    | head =>
      have hLit1 : vpbEvalLit (vpbExtendAsgn a) l.1.val l.2 = 1 := by
        unfold vpbEvalLit vpbExtendAsgn
        simp [l.1.isLt, ha]
      omega
    | tail _ hIn =>
      have ih := vpbClauseToUnitTerms_ge a rest ⟨l', hIn, ha⟩
      omega

private theorem vpbOfClauseAux_ge {n : Nat} (a : Assignment n) :
    ∀ (c : Clause n),
      SatisfiesClause a c →
      1 ≤ vpbEvalTerms (vpbExtendAsgn a) (vpbOfClauseAux c).1 + (vpbOfClauseAux c).2
  | [], h => by rcases h with ⟨l, hl, _⟩; cases hl
  | l :: rest, h => by
    simp only [vpbOfClauseAux]
    cases hSub : vpbOfClauseAux rest with
    | mk ts cancel =>
      have hAddEq := vpbEvalTerms_add (vpbExtendAsgn a) [⟨l.1.val, l.2, 1⟩] ts
      cases hAdd : vpbAddTerms [⟨l.1.val, l.2, 1⟩] ts with
      | mk ts' c' =>
        rw [hAdd] at hAddEq
        simp only [vpbEvalTerms, Nat.one_mul, Nat.add_zero] at hAddEq ⊢
        have hAddN : Nat.add cancel c' = cancel + c' := rfl
        rw [hAddN]
        rcases h with ⟨l', hl', ha⟩
        cases hl' with
        | head =>
          have hLit1 : vpbEvalLit (vpbExtendAsgn a) l.1.val l.2 = 1 := by
            unfold vpbEvalLit vpbExtendAsgn
            simp [l.1.isLt, ha]
          omega
        | tail _ hIn =>
          have ih := vpbOfClauseAux_ge a rest ⟨l', hIn, ha⟩
          rw [hSub] at ih
          simp only [] at ih
          omega

/-- Soundness of the CNF-to-VeriPB bridge (`vpbOfClause`). -/
theorem vpbOfClause_sound {n : Nat} (a : Assignment n) (c : Clause n)
    (h : SatisfiesClause a c) :
    vpbHolds (vpbExtendAsgn a) (vpbOfClause c) := by
  unfold vpbHolds vpbOfClause
  cases hAsc : vpbClauseIsAsc c with
  | true => exact vpbClauseToUnitTerms_ge a c h
  | false =>
    have hGe := vpbOfClauseAux_ge a c h
    cases hSub : vpbOfClauseAux c with
    | mk ts cancel =>
      rw [hSub] at hGe
      simp only [] at hGe ⊢
      have hSubN : Nat.sub 1 cancel = 1 - cancel := rfl
      rw [hSubN]; omega

/-! #### VeriPB Proof Steps, Balanced Proof Tree, and Sound Kernel Checker -/

/-- VeriPB Cutting Planes proof instructions. -/
inductive VpbStep where
  | add     (cid id1 id2 : Nat) : VpbStep
  | linComb (cid : Nat) (refs : List (Nat × Nat)) : VpbStep
  | scale   (cid id k : Nat) : VpbStep
  | div     (cid id d : Nat) : VpbStep
  | sat     (cid id : Nat) : VpbStep
  | weaken  (cid id v : Nat) : VpbStep
  | del     (cids : List Nat) : VpbStep

/-- Balanced binary tree of `VpbStep` chunks (eliminating `O(L)` recursion depth). -/
inductive VpbProofTree where
  | leaf (steps : List VpbStep) : VpbProofTree
  | seq  (l r : VpbProofTree) : VpbProofTree

/-- Evaluate a weighted linear combination `∑ w_i · C_{id_i}` with constructor forcing. -/
def vpbEvalLinComb (db : VpbMap VpbConstraint) (acc : VpbConstraint) :
    List (Nat × Nat) → Option VpbConstraint
  | [] => some acc
  | (id, w) :: rest =>
    match db.get id with
    | none => none
    | some c =>
      match vpbAdd acc (vpbScale w c) with
      | ⟨ts, d⟩ => vpbEvalLinComb db ⟨ts, d⟩ rest

private def vpbDelCids (db : VpbMap VpbConstraint) : List Nat → VpbMap VpbConstraint
  | [] => db
  | h :: rest =>
    match db.set h none with
    | .empty => vpbDelCids .empty rest
    | .node v l r => vpbDelCids (.node v l r) rest

private def vpbInitMapAux {n : Nat} (idx : Nat) (db : VpbMap VpbConstraint) :
    CNF n → Nat × VpbMap VpbConstraint
  | [] => (idx, db)
  | c :: rest =>
    match db.set idx (some (vpbOfClause c)) with
    | .empty => vpbInitMapAux (idx + 1) .empty rest
    | .node v l r => vpbInitMapAux (idx + 1) (.node v l r) rest

private def vpbInitTree {n : Nat} (idx : Nat) (db : VpbMap VpbConstraint) :
    ProofTree (Clause n) → Nat × VpbMap VpbConstraint
  | .leaf cs => vpbInitMapAux idx db cs
  | .seq t1 t2 =>
    match vpbInitTree idx db t1 with
    | (idx1, db1) => vpbInitTree idx1 db1 t2

private def vpbStoreStep (db : VpbMap VpbConstraint) (confl : Bool)
    (cid : Nat) (c : VpbConstraint) : VpbMap VpbConstraint × Bool :=
  match db.set cid (some c) with
  | .empty => (.empty, confl || vpbIsContradiction c)
  | .node v l r => (.node v l r, confl || vpbIsContradiction c)

/-- Execute a single `VpbStep` against `(db, confl)`. -/
def vpbRunStep (db : VpbMap VpbConstraint) (confl : Bool) :
    VpbStep → Option (VpbMap VpbConstraint × Bool)
  | .del cids =>
    match vpbDelCids db cids with
    | .empty => some (.empty, confl)
    | .node v l r => some (.node v l r, confl)
  | .add cid id1 id2 =>
    match db.get id1, db.get id2 with
    | some c1, some c2 => some (vpbStoreStep db confl cid (vpbAdd c1 c2))
    | _, _ => none
  | .linComb cid refs =>
    match vpbEvalLinComb db ⟨[], 0⟩ refs with
    | none => none
    | some c => some (vpbStoreStep db confl cid c)
  | .scale cid id k =>
    match db.get id with
    | none => none
    | some c => some (vpbStoreStep db confl cid (vpbScale k c))
  | .div cid id d =>
    match db.get id with
    | none => none
    | some c => some (vpbStoreStep db confl cid (vpbDiv d c))
  | .sat cid id =>
    match db.get id with
    | none => none
    | some c => some (vpbStoreStep db confl cid (vpbSat c))
  | .weaken cid id v =>
    match db.get id with
    | none => none
    | some c => some (vpbStoreStep db confl cid (vpbWeaken v c))

private def vpbRunList (db : VpbMap VpbConstraint) (confl : Bool) :
    List VpbStep → Option (VpbMap VpbConstraint × Bool)
  | [] => some (db, confl)
  | st :: rest =>
    match vpbRunStep db confl st with
    | none => none
    | some (db', confl') => vpbRunList db' confl' rest

private def vpbRunTree (db : VpbMap VpbConstraint) (confl : Bool) :
    VpbProofTree → Option (VpbMap VpbConstraint × Bool)
  | .leaf ss => vpbRunList db confl ss
  | .seq l r =>
    match vpbRunTree db confl l with
    | none => none
    | some (db1, confl1) => vpbRunTree db1 confl1 r

/-- Executable pure-kernel VeriPB Cutting Planes proof checker over `CNF n`. -/
def checkVpbProof {n : Nat} (φ : CNF n) (pf : VpbProofTree) : Bool :=
  match vpbInitMapAux 0 .empty φ with
  | (_, db0) =>
    match vpbRunTree db0 false pf with
    | some (_, true) => true
    | _ => false

/-- Balanced-tree accelerated VeriPB Cutting Planes kernel checker (`O(log L)` stack depth). -/
def checkVpbTree {n : Nat} (φ : ProofTree (Clause n)) (pf : VpbProofTree) : Bool :=
  match vpbInitTree 0 .empty φ with
  | (_, db0) =>
    match vpbRunTree db0 false pf with
    | some (_, true) => true
    | _ => false

private theorem vpbMapHolds_set_some (a : Nat → Bool) (db : VpbMap VpbConstraint)
    (cid : Nat) (c : VpbConstraint)
    (hMap : vpbMapHolds a db) (hC : vpbHolds a c) :
    vpbMapHolds a (db.set cid (some c)) := by
  intro j c' hGet
  rcases VpbMap.get_set_cases db cid j (some c) c' hGet with hEq | hOld
  · cases hEq; exact hC
  · exact hMap j c' hOld

private theorem vpbMapHolds_set_none (a : Nat → Bool) (db : VpbMap VpbConstraint)
    (cid : Nat) (hMap : vpbMapHolds a db) :
    vpbMapHolds a (db.set cid none) := by
  intro j c' hGet
  rcases VpbMap.get_set_cases db cid j none c' hGet with hNone | hOld
  · cases hNone
  · exact hMap j c' hOld

private theorem vpbMapHolds_delCids (a : Nat → Bool) :
    ∀ (cids : List Nat) (db : VpbMap VpbConstraint),
      vpbMapHolds a db → vpbMapHolds a (vpbDelCids db cids)
  | [], _, hMap => hMap
  | cid :: rest, db, hMap => by
    unfold vpbDelCids
    have hDel := vpbMapHolds_set_none a db cid hMap
    cases hEq : db.set cid none with
    | empty => rw [hEq] at hDel; exact vpbMapHolds_delCids a rest .empty hDel
    | node v l r => rw [hEq] at hDel; exact vpbMapHolds_delCids a rest (.node v l r) hDel

private theorem vpbMapHolds_initAux {n : Nat} (a : Assignment n) :
    ∀ (φ : CNF n) (idx : Nat) (db : VpbMap VpbConstraint),
      vpbMapHolds (vpbExtendAsgn a) db →
      Satisfies a φ →
      vpbMapHolds (vpbExtendAsgn a) (vpbInitMapAux idx db φ).2
  | [], _, _, hMap, _ => hMap
  | c :: rest, idx, db, hMap, hSat => by
    unfold vpbInitMapAux
    have hC : vpbHolds (vpbExtendAsgn a) (vpbOfClause c) :=
      vpbOfClause_sound a c (hSat c (List.mem_cons_self c rest))
    have hRest : Satisfies a rest := fun c' hc' => hSat c' (List.mem_cons_of_mem c hc')
    have hNext := vpbMapHolds_set_some (vpbExtendAsgn a) db idx (vpbOfClause c) hMap hC
    cases hEq : db.set idx (some (vpbOfClause c)) with
    | empty => rw [hEq] at hNext; exact vpbMapHolds_initAux a rest (idx + 1) .empty hNext hRest
    | node v l r => rw [hEq] at hNext; exact vpbMapHolds_initAux a rest (idx + 1) (.node v l r) hNext hRest

private theorem vpbMapHolds_initTree {n : Nat} (a : Assignment n) :
    ∀ (φ : ProofTree (Clause n)) (idx : Nat) (db : VpbMap VpbConstraint),
      vpbMapHolds (vpbExtendAsgn a) db →
      Satisfies a φ.toList →
      vpbMapHolds (vpbExtendAsgn a) (vpbInitTree idx db φ).2
  | .leaf cs, idx, db, hMap, hSat => vpbMapHolds_initAux a cs idx db hMap hSat
  | .seq t1 t2, idx, db, hMap, hSat => by
    have hSat1 : Satisfies a t1.toList :=
      fun c hc => hSat c (List.mem_append_left t2.toList hc)
    have hSat2 : Satisfies a t2.toList :=
      fun c hc => hSat c (List.mem_append_right t1.toList hc)
    have h1 := vpbMapHolds_initTree a t1 idx db hMap hSat1
    unfold vpbInitTree
    cases hEq : vpbInitTree idx db t1 with
    | mk idx1 db1 =>
      rw [hEq] at h1
      exact vpbMapHolds_initTree a t2 idx1 db1 h1 hSat2

private theorem vpbEvalLinComb_sound (a : Nat → Bool) (db : VpbMap VpbConstraint)
    (hMap : vpbMapHolds a db) :
    ∀ (refs : List (Nat × Nat)) (acc res : VpbConstraint),
      vpbHolds a acc →
      vpbEvalLinComb db acc refs = some res →
      vpbHolds a res
  | [], _, _, hAcc, hEq => by cases hEq; exact hAcc
  | (id, w) :: rest, acc, res, hAcc, hEq => by
    unfold vpbEvalLinComb at hEq
    cases hGet : db.get id with
    | none => simp [hGet] at hEq
    | some c =>
      simp only [hGet] at hEq
      have hC : vpbHolds a c := hMap id c hGet
      have hComb : vpbHolds a (vpbAdd acc (vpbScale w c)) :=
        vpbAdd_sound a acc (vpbScale w c) hAcc (vpbScale_sound a w c hC)
      cases hAdd : vpbAdd acc (vpbScale w c) with
      | mk ts d =>
        rw [hAdd] at hEq hComb
        exact vpbEvalLinComb_sound a db hMap rest ⟨ts, d⟩ res hComb hEq

private theorem vpbContradiction_absurd (a : Nat → Bool) (c : VpbConstraint)
    (hHolds : vpbHolds a c) (hConfl : vpbIsContradiction c = true) : False := by
  unfold vpbIsContradiction at hConfl
  cases hT : c.terms with
  | cons _ _ => rw [hT] at hConfl; cases hConfl
  | nil =>
    rw [hT] at hConfl
    unfold vpbHolds at hHolds
    rw [hT] at hHolds
    simp only [vpbEvalTerms] at hHolds
    have hGe : 1 ≤ c.deg := (vpbFastLe_eq_true_iff 1 c.deg).mp hConfl
    omega

private theorem vpbStoreStep_sound (a : Nat → Bool) (db : VpbMap VpbConstraint)
    (cid : Nat) (c : VpbConstraint)
    (hMap : vpbMapHolds a db) (hC : vpbHolds a c) :
    vpbMapHolds a (vpbStoreStep db false cid c).1 ∧
    (vpbStoreStep db false cid c).2 = false := by
  unfold vpbStoreStep
  have hNext := vpbMapHolds_set_some a db cid c hMap hC
  have hNoConfl : vpbIsContradiction c = false := by
    cases hConfl : vpbIsContradiction c with
    | false => rfl
    | true => exact False.elim (vpbContradiction_absurd a c hC hConfl)
  cases hSet : db.set cid (some c) with
  | empty => rw [hSet] at hNext; exact ⟨hNext, by simp [hNoConfl]⟩
  | node v l r => rw [hSet] at hNext; exact ⟨hNext, by simp [hNoConfl]⟩

private theorem vpbRunStep_sound (a : Nat → Bool) (db db' : VpbMap VpbConstraint)
    (confl' : Bool) (st : VpbStep)
    (hMap : vpbMapHolds a db)
    (hRun : vpbRunStep db false st = some (db', confl')) :
    vpbMapHolds a db' ∧ confl' = false := by
  cases st with
  | del cids =>
    simp only [vpbRunStep] at hRun
    have hDel := vpbMapHolds_delCids a cids db hMap
    cases hD : vpbDelCids db cids with
    | empty => rw [hD] at hRun hDel; cases hRun; exact ⟨hDel, rfl⟩
    | node v l r => rw [hD] at hRun hDel; cases hRun; exact ⟨hDel, rfl⟩
  | add cid id1 id2 =>
    simp only [vpbRunStep] at hRun
    cases h1 : db.get id1 with
    | none => simp [h1] at hRun
    | some c1 =>
      cases h2 : db.get id2 with
      | none => simp [h1, h2] at hRun
      | some c2 =>
        simp only [h1, h2] at hRun
        have hC := vpbAdd_sound a c1 c2 (hMap id1 c1 h1) (hMap id2 c2 h2)
        have hS := vpbStoreStep_sound a db cid (vpbAdd c1 c2) hMap hC
        have hEq := Option.some.inj hRun
        rw [hEq] at hS; exact hS
  | linComb cid refs =>
    simp only [vpbRunStep] at hRun
    cases hLC : vpbEvalLinComb db ⟨[], 0⟩ refs with
    | none => simp [hLC] at hRun
    | some c =>
      simp only [hLC] at hRun
      have hZero : vpbHolds a ⟨[], 0⟩ := Nat.zero_le 0
      have hC := vpbEvalLinComb_sound a db hMap refs ⟨[], 0⟩ c hZero hLC
      have hS := vpbStoreStep_sound a db cid c hMap hC
      have hEq := Option.some.inj hRun
      rw [hEq] at hS; exact hS
  | scale cid id k =>
    simp only [vpbRunStep] at hRun
    cases hG : db.get id with
    | none => simp [hG] at hRun
    | some c =>
      simp only [hG] at hRun
      have hC := vpbScale_sound a k c (hMap id c hG)
      have hS := vpbStoreStep_sound a db cid (vpbScale k c) hMap hC
      have hEq := Option.some.inj hRun
      rw [hEq] at hS; exact hS
  | div cid id d =>
    simp only [vpbRunStep] at hRun
    cases hG : db.get id with
    | none => simp [hG] at hRun
    | some c =>
      simp only [hG] at hRun
      have hC := vpbDiv_sound a d c (hMap id c hG)
      have hS := vpbStoreStep_sound a db cid (vpbDiv d c) hMap hC
      have hEq := Option.some.inj hRun
      rw [hEq] at hS; exact hS
  | sat cid id =>
    simp only [vpbRunStep] at hRun
    cases hG : db.get id with
    | none => simp [hG] at hRun
    | some c =>
      simp only [hG] at hRun
      have hC := vpbSat_sound a c (hMap id c hG)
      have hS := vpbStoreStep_sound a db cid (vpbSat c) hMap hC
      have hEq := Option.some.inj hRun
      rw [hEq] at hS; exact hS
  | weaken cid id v =>
    simp only [vpbRunStep] at hRun
    cases hG : db.get id with
    | none => simp [hG] at hRun
    | some c =>
      simp only [hG] at hRun
      have hC := vpbWeaken_sound a v c (hMap id c hG)
      have hS := vpbStoreStep_sound a db cid (vpbWeaken v c) hMap hC
      have hEq := Option.some.inj hRun
      rw [hEq] at hS; exact hS

private theorem vpbRunList_sound (a : Nat → Bool) :
    ∀ (ss : List VpbStep) (db db' : VpbMap VpbConstraint) (confl' : Bool),
      vpbMapHolds a db →
      vpbRunList db false ss = some (db', confl') →
      vpbMapHolds a db' ∧ confl' = false
  | [], _, _, _, hMap, hRun => by cases hRun; exact ⟨hMap, rfl⟩
  | st :: rest, db, db', confl', hMap, hRun => by
    unfold vpbRunList at hRun
    cases hStep : vpbRunStep db false st with
    | none => simp [hStep] at hRun
    | some p =>
      cases p with
      | mk db1 confl1 =>
        simp only [hStep] at hRun
        rcases vpbRunStep_sound a db db1 confl1 st hMap hStep with ⟨hMap1, rfl⟩
        exact vpbRunList_sound a rest db1 db' confl' hMap1 hRun

private theorem vpbRunTree_sound (a : Nat → Bool) :
    ∀ (pf : VpbProofTree) (db db' : VpbMap VpbConstraint) (confl' : Bool),
      vpbMapHolds a db →
      vpbRunTree db false pf = some (db', confl') →
      vpbMapHolds a db' ∧ confl' = false
  | .leaf ss, db, db', confl', hMap, hRun => vpbRunList_sound a ss db db' confl' hMap hRun
  | .seq l r, db, db', confl', hMap, hRun => by
    unfold vpbRunTree at hRun
    cases hL : vpbRunTree db false l with
    | none => simp [hL] at hRun
    | some p =>
      cases p with
      | mk db1 confl1 =>
        simp only [hL] at hRun
        rcases vpbRunTree_sound a l db db1 confl1 hMap hL with ⟨hMap1, rfl⟩
        exact vpbRunTree_sound a r db1 db' confl' hMap1 hRun

/-- Core Constructive Soundness Theorem for `checkVpbProof` (H-383):
    if `a` satisfies every constraint in `db` and `vpbRunTree db false pf` derives
    contradiction (`some (_, true)`), then `False`. Zero `Classical.choice`, zero `sorry`. -/
theorem vpb_check_sound (a : Nat → Bool) (db : VpbMap VpbConstraint) (pf : VpbProofTree)
    (hMap : vpbMapHolds a db)
    (hRun : ∃ db', vpbRunTree db false pf = some (db', true)) :
    False := by
  rcases hRun with ⟨db', hEq⟩
  rcases vpbRunTree_sound a pf db db' true hMap hEq with ⟨_, hFalse⟩
  cases hFalse

/-- Main CNF-to-VeriPB UNSAT Certification Theorem (`vpb_cnf_unsat_of_proof`, H-383):
    if `checkVpbProof φ pf = true`, then `φ : CNF n` is mathematically UNSAT. -/
theorem vpb_cnf_unsat_of_proof {n : Nat} (φ : CNF n) (pf : VpbProofTree)
    (hValid : checkVpbProof φ pf = true) :
    ¬ Satisfiable φ := by
  rintro ⟨a, ha⟩
  unfold checkVpbProof at hValid
  have hEmpty : vpbMapHolds (vpbExtendAsgn a) (.empty : VpbMap VpbConstraint) := by
    intro k c h; cases h
  have hInit := vpbMapHolds_initAux a φ 0 .empty hEmpty ha
  cases hInitEq : vpbInitMapAux 0 .empty φ with
  | mk idx db0 =>
    rw [hInitEq] at hValid hInit
    simp only [] at hValid hInit
    cases hRun : vpbRunTree db0 false pf with
    | none => simp [hRun] at hValid
    | some p =>
      cases p with
      | mk db' b =>
        rw [hRun] at hValid
        cases b with
        | false => cases hValid
        | true => exact vpb_check_sound (vpbExtendAsgn a) db0 pf hInit ⟨db', hRun⟩

/-- Balanced-tree VeriPB UNSAT Certification Theorem (`vpb_tree_unsat_of_proof`, H-383):
    if `checkVpbTree φ pf = true`, then `φ.toList : CNF n` is mathematically UNSAT. -/
theorem vpb_tree_unsat_of_proof {n : Nat} (φ : ProofTree (Clause n)) (pf : VpbProofTree)
    (hValid : checkVpbTree φ pf = true) :
    ¬ Satisfiable φ.toList := by
  rintro ⟨a, ha⟩
  unfold checkVpbTree at hValid
  have hEmpty : vpbMapHolds (vpbExtendAsgn a) (.empty : VpbMap VpbConstraint) := by
    intro k c h; cases h
  have hInit := vpbMapHolds_initTree a φ 0 .empty hEmpty ha
  cases hInitEq : vpbInitTree 0 .empty φ with
  | mk idx db0 =>
    rw [hInitEq] at hValid hInit
    simp only [] at hValid hInit
    cases hRun : vpbRunTree db0 false pf with
    | none => simp [hRun] at hValid
    | some p =>
      cases p with
      | mk db' b =>
        rw [hRun] at hValid
        cases b with
        | false => cases hValid
        | true => exact vpb_check_sound (vpbExtendAsgn a) db0 pf hInit ⟨db', hRun⟩

/-! ### Part 2B: Fast Streaming Cutting Planes Stack Checker (`checkVpbStream`)

    Eliminates `O(M log M)` initial map insertion for large formulas like `PHP_20` (4,221 clauses)
    by streaming clause leaves directly from a `ProofTree (Clause n)` onto a verified PB stack
    with strict `vpbBindNat` evaluation (preventing lazy `Nat` thunk accumulation in kernel WHNF). -/

/-- Strict `Nat` binder forcing WHNF evaluation before continuing (prevents thunk buildup). -/
def vpbBindNat {α : Type} (n : Nat) (k : Nat → α) : α :=
  match n with
  | 0 => k 0
  | m + 1 => k (m + 1)

private theorem vpbBindNat_eq {α : Type} (n : Nat) (k : Nat → α) :
    vpbBindNat n k = k n := by
  cases n <;> rfl

/-- Strict-evaluated merge-addition loop identical in value to `vpbAddTermsLoop`. -/
def vpbStreamAddLoop :
    Nat → List VpbTerm → List VpbTerm → List VpbTerm → Nat → List VpbTerm × Nat
  | 0, xs, ys, acc, cancel => (vpbRevAcc acc (xs ++ ys), cancel)
  | _ + 1, [], ys, acc, cancel => (vpbRevAcc acc ys, cancel)
  | _ + 1, xs, [], acc, cancel => (vpbRevAcc acc xs, cancel)
  | fuel + 1, x :: xs, y :: ys, acc, cancel =>
    match vpbFastLe x.var y.var with
    | true =>
      match Nat.beq x.var y.var with
      | true =>
        match vpbBoolEq x.pos y.pos with
        | true =>
          vpbBindNat (Nat.add x.coeff y.coeff) fun nc =>
          vpbStreamAddLoop fuel xs ys (⟨x.var, x.pos, nc⟩ :: acc) cancel
        | false =>
          match vpbFastLe x.coeff y.coeff with
          | true =>
            match Nat.beq x.coeff y.coeff with
            | true =>
              vpbBindNat (Nat.add x.coeff cancel) fun nk =>
              vpbStreamAddLoop fuel xs ys acc nk
            | false =>
              vpbBindNat (Nat.sub y.coeff x.coeff) fun nc =>
              vpbBindNat (Nat.add x.coeff cancel) fun nk =>
              vpbStreamAddLoop fuel xs ys (⟨y.var, y.pos, nc⟩ :: acc) nk
          | false =>
            vpbBindNat (Nat.sub x.coeff y.coeff) fun nc =>
            vpbBindNat (Nat.add y.coeff cancel) fun nk =>
            vpbStreamAddLoop fuel xs ys (⟨x.var, x.pos, nc⟩ :: acc) nk
      | false => vpbStreamAddLoop fuel xs (y :: ys) (x :: acc) cancel
    | false => vpbStreamAddLoop fuel (x :: xs) ys (y :: acc) cancel

private theorem vpbStreamAddLoop_eq :
    ∀ (fuel : Nat) (xs ys acc : List VpbTerm) (cancel : Nat),
      vpbStreamAddLoop fuel xs ys acc cancel = vpbAddTermsLoop fuel xs ys acc cancel
  | 0, _, _, _, _ => rfl
  | _ + 1, [], ys, _, _ => by cases ys <;> rfl
  | _ + 1, _ :: _, [], _, _ => rfl
  | fuel + 1, x :: xs, y :: ys, acc, cancel => by
    unfold vpbStreamAddLoop vpbAddTermsLoop
    cases vpbFastLe x.var y.var with
    | false => exact vpbStreamAddLoop_eq fuel (x :: xs) ys (y :: acc) cancel
    | true =>
      cases Nat.beq x.var y.var with
      | false => exact vpbStreamAddLoop_eq fuel xs (y :: ys) (x :: acc) cancel
      | true =>
        cases vpbBoolEq x.pos y.pos with
        | true =>
          simp only []
          rw [vpbBindNat_eq]
          exact vpbStreamAddLoop_eq fuel xs ys (⟨x.var, x.pos, Nat.add x.coeff y.coeff⟩ :: acc) cancel
        | false =>
          cases vpbFastLe x.coeff y.coeff with
          | true =>
            cases Nat.beq x.coeff y.coeff with
            | true =>
              simp only []
              rw [vpbBindNat_eq]
              exact vpbStreamAddLoop_eq fuel xs ys acc (Nat.add x.coeff cancel)
            | false =>
              simp only []
              rw [vpbBindNat_eq, vpbBindNat_eq]
              exact vpbStreamAddLoop_eq fuel xs ys
                (⟨y.var, y.pos, Nat.sub y.coeff x.coeff⟩ :: acc) (Nat.add x.coeff cancel)
          | false =>
            simp only []
            rw [vpbBindNat_eq, vpbBindNat_eq]
            exact vpbStreamAddLoop_eq fuel xs ys
              (⟨x.var, x.pos, Nat.sub x.coeff y.coeff⟩ :: acc) (Nat.add y.coeff cancel)

/-- Strict-evaluated PB addition (unconditionally sound via `vpbEvalTerms_addLoop`). -/
def vpbStreamAdd (c1 c2 : VpbConstraint) : VpbConstraint :=
  match vpbStreamAddLoop 1024 c1.terms c2.terms [] 0 with
  | (ts, cancel) =>
    vpbBindNat (Nat.sub (Nat.add c1.deg c2.deg) cancel) fun nd =>
    ⟨ts, nd⟩

private theorem vpbStreamAdd_sound (a : Nat → Bool) (c1 c2 : VpbConstraint)
    (h1 : vpbHolds a c1) (h2 : vpbHolds a c2) :
    vpbHolds a (vpbStreamAdd c1 c2) := by
  unfold vpbHolds at h1 h2 ⊢
  unfold vpbStreamAdd
  rw [vpbStreamAddLoop_eq]
  have hEq := vpbEvalTerms_addLoop a 1024 c1.terms c2.terms [] 0
  cases hAdd : vpbAddTermsLoop 1024 c1.terms c2.terms [] 0 with
  | mk ts cancel =>
    rw [hAdd] at hEq
    simp only []
    rw [vpbBindNat_eq]
    simp only [vpbEvalTerms, Nat.add_zero] at hEq ⊢
    have hSubN : Nat.sub (Nat.add c1.deg c2.deg) cancel = (c1.deg + c2.deg) - cancel := rfl
    rw [hSubN]; omega

private def vpbStreamScaleTerms (k : Nat) : List VpbTerm → List VpbTerm → List VpbTerm
  | [], acc => vpbRevAcc acc []
  | t :: rest, acc =>
    vpbBindNat (Nat.mul k t.coeff) fun nc =>
    vpbStreamScaleTerms k rest (⟨t.var, t.pos, nc⟩ :: acc)

private theorem vpbEvalTerms_streamScale (a : Nat → Bool) (k : Nat) :
    ∀ (ts acc : List VpbTerm),
      vpbEvalTerms a (vpbStreamScaleTerms k ts acc) =
      k * vpbEvalTerms a ts + vpbEvalTerms a acc
  | [], acc => by
    unfold vpbStreamScaleTerms
    rw [vpbEvalTerms_revAcc]
    simp [vpbEvalTerms]
  | t :: rest, acc => by
    unfold vpbStreamScaleTerms
    rw [vpbBindNat_eq, vpbEvalTerms_streamScale a k rest]
    simp only [vpbEvalTerms]
    have hMulN : Nat.mul k t.coeff = k * t.coeff := rfl
    rw [hMulN, Nat.mul_add, Nat.mul_assoc]
    omega

/-- Strict-evaluated PB scalar multiplication. -/
def vpbStreamScale (k : Nat) (c : VpbConstraint) : VpbConstraint :=
  match Nat.beq k 0 with
  | true => ⟨[], 0⟩
  | false =>
    match Nat.beq k 1 with
    | true => c
    | false =>
      vpbBindNat (Nat.mul k c.deg) fun nd =>
      ⟨vpbStreamScaleTerms k c.terms [], nd⟩

private theorem vpbStreamScale_sound (a : Nat → Bool) (k : Nat) (c : VpbConstraint)
    (h : vpbHolds a c) :
    vpbHolds a (vpbStreamScale k c) := by
  unfold vpbStreamScale
  cases Nat.beq k 0 with
  | true => unfold vpbHolds; simp
  | false =>
    cases Nat.beq k 1 with
    | true => exact h
    | false =>
      rw [vpbBindNat_eq]
      unfold vpbHolds at h ⊢
      rw [vpbEvalTerms_streamScale]
      simp only [vpbEvalTerms, Nat.add_zero]
      exact Nat.mul_le_mul_left k h

private def vpbStreamDivTerms (d : Nat) : List VpbTerm → List VpbTerm → List VpbTerm
  | [], acc => vpbRevAcc acc []
  | t :: rest, acc =>
    vpbBindNat (vpbCeilDiv t.coeff d) fun nc =>
    vpbStreamDivTerms d rest (⟨t.var, t.pos, nc⟩ :: acc)

private theorem vpbEvalTerms_streamDiv (a : Nat → Bool) (d : Nat) (hd : 0 < d) :
    ∀ (ts acc : List VpbTerm),
      vpbEvalTerms a ts + d * vpbEvalTerms a acc ≤
      d * vpbEvalTerms a (vpbStreamDivTerms d ts acc)
  | [], acc => by
    unfold vpbStreamDivTerms
    rw [vpbEvalTerms_revAcc]
    simp [vpbEvalTerms]
  | t :: rest, acc => by
    unfold vpbStreamDivTerms
    rw [vpbBindNat_eq]
    have ih := vpbEvalTerms_streamDiv a d hd rest (⟨t.var, t.pos, vpbCeilDiv t.coeff d⟩ :: acc)
    simp only [vpbEvalTerms] at ih ⊢
    have hCeil : t.coeff ≤ d * vpbCeilDiv t.coeff d := vpbCeilDiv_mul_ge t.coeff d hd
    have hTerm : t.coeff * vpbEvalLit a t.var t.pos ≤
        d * (vpbCeilDiv t.coeff d * vpbEvalLit a t.var t.pos) := by
      calc t.coeff * vpbEvalLit a t.var t.pos
          ≤ (d * vpbCeilDiv t.coeff d) * vpbEvalLit a t.var t.pos :=
            Nat.mul_le_mul_right _ hCeil
        _ = d * (vpbCeilDiv t.coeff d * vpbEvalLit a t.var t.pos) := Nat.mul_assoc _ _ _
    have hMulAdd := Nat.mul_add d (vpbCeilDiv t.coeff d * vpbEvalLit a t.var t.pos) (vpbEvalTerms a acc)
    omega

/-- Strict-evaluated PB Chvátal–Gomory ceiling division. -/
def vpbStreamDiv (d : Nat) (c : VpbConstraint) : VpbConstraint :=
  match Nat.beq d 0 with
  | true => ⟨[], 0⟩
  | false =>
    vpbBindNat (vpbCeilDiv c.deg d) fun nd =>
    ⟨vpbStreamDivTerms d c.terms [], nd⟩

private theorem vpbStreamDiv_sound (a : Nat → Bool) (d : Nat) (c : VpbConstraint)
    (h : vpbHolds a c) :
    vpbHolds a (vpbStreamDiv d c) := by
  unfold vpbStreamDiv
  cases hd0 : Nat.beq d 0 with
  | true => unfold vpbHolds; simp
  | false =>
    have hdPos : 0 < d := by
      cases d with
      | zero => simp at hd0
      | succ _ => exact Nat.succ_pos _
    rw [vpbBindNat_eq]
    unfold vpbHolds at h ⊢
    have hDiv := vpbEvalTerms_streamDiv a d hdPos c.terms []
    simp only [vpbEvalTerms, Nat.mul_zero, Nat.add_zero] at hDiv
    exact vpbCeilDiv_le_of_le_mul c.deg d (vpbEvalTerms a (vpbStreamDivTerms d c.terms []))
      hdPos (Nat.le_trans h hDiv)

private def vpbStreamClauseToConAux {n : Nat} : Clause n → List VpbTerm → VpbConstraint
  | [], acc => ⟨vpbRevAcc acc [], 1⟩
  | l :: rest, acc =>
    vpbBindNat l.1.val fun v =>
    vpbStreamClauseToConAux rest (⟨v, l.2, 1⟩ :: acc)

private theorem vpbStreamClauseToConAux_ge {n : Nat} (a : Assignment n) :
    ∀ (c : Clause n) (acc : List VpbTerm),
      SatisfiesClause a c →
      1 ≤ vpbEvalTerms (vpbExtendAsgn a) (vpbStreamClauseToConAux c acc).terms
  | [], _, h => by rcases h with ⟨l, hl, _⟩; cases hl
  | l :: rest, acc, h => by
    unfold vpbStreamClauseToConAux
    rw [vpbBindNat_eq]
    rcases h with ⟨l', hl', ha⟩
    cases hl' with
    | head =>
      have hLit1 : vpbEvalLit (vpbExtendAsgn a) l.1.val l.2 = 1 := by
        unfold vpbEvalLit vpbExtendAsgn; simp [l.1.isLt, ha]
      have hBase : ∀ (cs : Clause n) (ac : List VpbTerm),
          vpbEvalTerms (vpbExtendAsgn a) ac ≤
          vpbEvalTerms (vpbExtendAsgn a) (vpbStreamClauseToConAux cs ac).terms := by
        intro cs
        induction cs with
        | nil =>
          intro ac; unfold vpbStreamClauseToConAux; simp only []
          rw [vpbEvalTerms_revAcc]; simp [vpbEvalTerms]
        | cons x xs ih =>
          intro ac; unfold vpbStreamClauseToConAux; rw [vpbBindNat_eq]
          have hStep := ih (⟨x.1.val, x.2, 1⟩ :: ac)
          simp only [vpbEvalTerms] at hStep; omega
      have hGe := hBase rest (⟨l.1.val, l.2, 1⟩ :: acc)
      simp only [vpbEvalTerms, hLit1] at hGe
      omega
    | tail _ hIn =>
      exact vpbStreamClauseToConAux_ge a rest (⟨l.1.val, l.2, 1⟩ :: acc) ⟨l', hIn, ha⟩

private def vpbStreamMapClauses {n : Nat} : List (Clause n) → List VpbConstraint → List VpbConstraint
  | [], acc => vpbRevAcc acc []
  | c :: rest, acc =>
    match vpbStreamClauseToConAux c [] with
    | ⟨ts, d⟩ => vpbStreamMapClauses rest (⟨ts, d⟩ :: acc)

private theorem vpbStreamMapClauses_sound {n : Nat} (a : Assignment n) :
    ∀ (cs : List (Clause n)) (acc : List VpbConstraint),
      Satisfies a cs →
      (∀ x ∈ acc, vpbHolds (vpbExtendAsgn a) x) →
      ∀ x ∈ vpbStreamMapClauses cs acc, vpbHolds (vpbExtendAsgn a) x
  | [], acc, _, hAcc => by
    unfold vpbStreamMapClauses
    have hRev : ∀ (xs ys : List VpbConstraint),
        (∀ z ∈ xs, vpbHolds (vpbExtendAsgn a) z) →
        (∀ z ∈ ys, vpbHolds (vpbExtendAsgn a) z) →
        ∀ z ∈ vpbRevAcc xs ys, vpbHolds (vpbExtendAsgn a) z := by
      intro xs
      induction xs with
      | nil => intro ys _ hY; exact hY
      | cons y ys ih =>
        intro ac hX hA
        unfold vpbRevAcc
        apply ih (y :: ac)
        · intro z hz; exact hX z (List.mem_cons_of_mem _ hz)
        · intro z hz; cases hz with
          | head => exact hX y (List.mem_cons_self _ _)
          | tail _ hIn => exact hA z hIn
    exact hRev acc [] hAcc (fun _ h => by cases h)
  | c :: rest, acc, hSat, hAcc => by
    unfold vpbStreamMapClauses
    have hC : vpbHolds (vpbExtendAsgn a) (vpbStreamClauseToConAux c []) := by
      unfold vpbHolds
      have h1 := vpbStreamClauseToConAux_ge a c [] (hSat c (List.mem_cons_self _ _))
      have hDeg : (vpbStreamClauseToConAux c []).deg = 1 := by
        have aux : ∀ (cl : Clause n) (ac : List VpbTerm), (vpbStreamClauseToConAux cl ac).deg = 1 := by
          intro cl; induction cl with
          | nil => intro _; rfl
          | cons _ xs ih => intro ac; unfold vpbStreamClauseToConAux; rw [vpbBindNat_eq]; exact ih _
        exact aux c []
      rw [hDeg]; exact h1
    cases hEq : vpbStreamClauseToConAux c [] with
    | mk ts d =>
      rw [hEq] at hC
      apply vpbStreamMapClauses_sound a rest (⟨ts, d⟩ :: acc)
      · intro cl hcl; exact hSat cl (List.mem_cons_of_mem _ hcl)
      · intro z hz; cases hz with
        | head => exact hC
        | tail _ hIn => exact hAcc z hIn

private def vpbStreamAddPairs : List VpbConstraint → List VpbConstraint
  | [] => []
  | [c] => [c]
  | c1 :: c2 :: rest =>
    match vpbStreamAdd c1 c2 with
    | ⟨ts, d⟩ => ⟨ts, d⟩ :: vpbStreamAddPairs rest

private theorem vpbStreamAddPairs_sound (a : Nat → Bool) :
    ∀ (cs : List VpbConstraint),
      (∀ c ∈ cs, vpbHolds a c) →
      ∀ c ∈ vpbStreamAddPairs cs, vpbHolds a c
  | [], _ => fun _ h => by cases h
  | [c], hAll => hAll
  | c1 :: c2 :: rest, hAll => by
    unfold vpbStreamAddPairs
    have h12 := vpbStreamAdd_sound a c1 c2 (hAll c1 (List.mem_cons_self _ _))
      (hAll c2 (List.mem_cons_of_mem _ (List.mem_cons_self _ _)))
    have hRest : ∀ c ∈ vpbStreamAddPairs rest, vpbHolds a c :=
      vpbStreamAddPairs_sound a rest (fun c hc => hAll c (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hc)))
    cases hEq : vpbStreamAdd c1 c2 with
    | mk ts d =>
      rw [hEq] at h12
      intro c hc; cases hc with
      | head => exact h12
      | tail _ hIn => exact hRest c hIn

private def vpbStreamSumBal : Nat → List VpbConstraint → VpbConstraint
  | _, [] => ⟨[], 0⟩
  | _, [c] => c
  | 0, c :: rest => rest.foldl vpbStreamAdd c
  | fuel + 1, cs => vpbStreamSumBal fuel (vpbStreamAddPairs cs)

private theorem vpbStreamSumBal_sound (a : Nat → Bool) :
    ∀ (fuel : Nat) (cs : List VpbConstraint),
      (∀ c ∈ cs, vpbHolds a c) →
      vpbHolds a (vpbStreamSumBal fuel cs)
  | _, [], _ => by unfold vpbStreamSumBal vpbHolds; simp
  | 0, [c], hAll => hAll c (List.mem_cons_self _ _)
  | _ + 1, [c], hAll => hAll c (List.mem_cons_self _ _)
  | 0, c1 :: c2 :: rest, hAll => by
    unfold vpbStreamSumBal
    have hFold : ∀ (xs : List VpbConstraint) (acc : VpbConstraint),
        vpbHolds a acc → (∀ x ∈ xs, vpbHolds a x) → vpbHolds a (xs.foldl vpbStreamAdd acc) := by
      intro xs
      induction xs with
      | nil => intro acc hAcc _; exact hAcc
      | cons x xs ih =>
        intro acc hAcc hXs
        exact ih (vpbStreamAdd acc x) (vpbStreamAdd_sound a acc x hAcc (hXs x (List.mem_cons_self _ _)))
          (fun z hz => hXs z (List.mem_cons_of_mem _ hz))
    exact hFold (c2 :: rest) c1 (hAll c1 (List.mem_cons_self _ _))
      (fun z hz => hAll z (List.mem_cons_of_mem _ hz))
  | fuel + 1, c1 :: c2 :: rest, hAll => by
    unfold vpbStreamSumBal
    exact vpbStreamSumBal_sound a fuel (vpbStreamAddPairs (c1 :: c2 :: rest))
      (vpbStreamAddPairs_sound a _ hAll)

/-- Pop the next non-empty leaf chunk directly from a `ProofTree` worklist. -/
private def vpbNextLeaf {n : Nat} :
    Nat → List (ProofTree (Clause n)) → Option (List (Clause n) × List (ProofTree (Clause n)))
  | 0, _ => none
  | _, [] => none
  | fuel + 1, .leaf [] :: rest => vpbNextLeaf fuel rest
  | _ + 1, .leaf cs :: rest => some (cs, rest)
  | fuel + 1, .seq l r :: rest => vpbNextLeaf fuel (l :: r :: rest)

private theorem vpbNextLeaf_sound {n : Nat} (a : Assignment n) :
    ∀ (fuel : Nat) (ts : List (ProofTree (Clause n))) (leafCs : List (Clause n))
      (ts' : List (ProofTree (Clause n))),
      (∀ t ∈ ts, Satisfies a t.toList) →
      vpbNextLeaf fuel ts = some (leafCs, ts') →
      Satisfies a leafCs ∧ (∀ t ∈ ts', Satisfies a t.toList)
  | 0, ts, _, _, _, h => by cases ts <;> simp [vpbNextLeaf] at h
  | _ + 1, [], _, _, _, h => by simp [vpbNextLeaf] at h
  | fuel + 1, .leaf [] :: rest, leafCs, ts', hAll, h =>
    vpbNextLeaf_sound a fuel rest leafCs ts' (fun t ht => hAll t (List.mem_cons_of_mem _ ht)) h
  | _ + 1, .leaf (c :: cs) :: rest, leafCs, ts', hAll, h => by
    simp only [vpbNextLeaf, Option.some.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hAll (.leaf (c :: cs)) (List.mem_cons_self _ _), fun t ht => hAll t (List.mem_cons_of_mem _ ht)⟩
  | fuel + 1, .seq l r :: rest, leafCs, ts', hAll, h => by
    apply vpbNextLeaf_sound a fuel (l :: r :: rest) leafCs ts' _ h
    have hSeq := hAll (.seq l r) (List.mem_cons_self _ _)
    intro t ht
    cases ht with
    | head => intro cl hcl; exact hSeq cl (List.mem_append_left r.toList hcl)
    | tail _ ht2 =>
      cases ht2 with
      | head => intro cl hcl; exact hSeq cl (List.mem_append_right l.toList hcl)
      | tail _ hIn => exact hAll t (List.mem_cons_of_mem _ hIn)

/-- Stack-based streaming VeriPB Cutting Planes instructions (zero map insertion overhead). -/
inductive VpbStreamStep where
  | pushZero   : VpbStreamStep
  | popLeafAdd : VpbStreamStep
  | scaleTop   (k : Nat) : VpbStreamStep
  | divTop     (d : Nat) : VpbStreamStep
  | satTop     : VpbStreamStep
  | addTop2    : VpbStreamStep

/-- Balanced binary tree of `VpbStreamStep` instructions. -/
inductive VpbStreamTree where
  | leaf (steps : List VpbStreamStep) : VpbStreamTree
  | seq  (l r : VpbStreamTree) : VpbStreamTree

def vpbRunStreamSteps {n : Nat} :
    List VpbStreamStep → List (ProofTree (Clause n)) → List VpbConstraint →
    Option (List (ProofTree (Clause n)) × List VpbConstraint)
  | [], cs, stk => some (cs, stk)
  | .pushZero :: ss, cs, stk => vpbRunStreamSteps ss cs (⟨[], 0⟩ :: stk)
  | .popLeafAdd :: ss, cs, top :: stk =>
    match vpbNextLeaf 32 cs with
    | none => none
    | some (leafCs, cs') =>
      match vpbStreamAdd top (vpbStreamSumBal 6 (vpbStreamMapClauses leafCs [])) with
      | ⟨ts, d⟩ => vpbRunStreamSteps ss cs' (⟨ts, d⟩ :: stk)
  | .scaleTop k :: ss, cs, top :: stk =>
    match vpbStreamScale k top with
    | ⟨ts, d⟩ => vpbRunStreamSteps ss cs (⟨ts, d⟩ :: stk)
  | .divTop d :: ss, cs, top :: stk =>
    match vpbStreamDiv d top with
    | ⟨ts, d'⟩ => vpbRunStreamSteps ss cs (⟨ts, d'⟩ :: stk)
  | .satTop :: ss, cs, top :: stk =>
    match vpbSat top with
    | ⟨ts, d⟩ => vpbRunStreamSteps ss cs (⟨ts, d⟩ :: stk)
  | .addTop2 :: ss, cs, c1 :: c2 :: stk =>
    match vpbStreamAdd c1 c2 with
    | ⟨ts, d⟩ => vpbRunStreamSteps ss cs (⟨ts, d⟩ :: stk)
  | _, _, _ => none

def vpbRunStreamTree {n : Nat} :
    VpbStreamTree → List (ProofTree (Clause n)) → List VpbConstraint →
    Option (List (ProofTree (Clause n)) × List VpbConstraint)
  | .leaf ss, cs, stk => vpbRunStreamSteps ss cs stk
  | .seq l r, cs, stk =>
    match vpbRunStreamTree l cs stk with
    | none => none
    | some (cs', stk') => vpbRunStreamTree r cs' stk'

/-- Pure-kernel streaming VeriPB Cutting Planes proof checker (`O(1)` stack memory, zero map overhead). -/
def checkVpbStream {n : Nat} (φ : ProofTree (Clause n)) (pf : VpbStreamTree) : Bool :=
  match vpbRunStreamTree pf [φ] [] with
  | some (_, ⟨[], d⟩ :: _) => vpbFastLe 1 d
  | _ => false

private theorem vpbRunStreamSteps_sound {n : Nat} (a : Assignment n) :
    ∀ (ss : List VpbStreamStep)
      (cs cs' : List (ProofTree (Clause n)))
      (stk stk' : List VpbConstraint),
      (∀ t ∈ cs, Satisfies a t.toList) →
      (∀ c ∈ stk, vpbHolds (vpbExtendAsgn a) c) →
      vpbRunStreamSteps ss cs stk = some (cs', stk') →
      (∀ t ∈ cs', Satisfies a t.toList) ∧ (∀ c ∈ stk', vpbHolds (vpbExtendAsgn a) c)
  | [], _, _, _, _, hCs, hStk, hRun => by cases hRun; exact ⟨hCs, hStk⟩
  | .pushZero :: ss, cs, cs', stk, stk', hCs, hStk, hRun => by
    apply vpbRunStreamSteps_sound a ss cs cs' (⟨[], 0⟩ :: stk) stk' hCs _ hRun
    intro c hc; cases hc with
    | head => unfold vpbHolds; simp
    | tail _ hIn => exact hStk c hIn
  | .popLeafAdd :: ss, cs, cs', [], stk', _, _, hRun => by cases hRun
  | .popLeafAdd :: ss, cs, cs', top :: stk, stk', hCs, hStk, hRun => by
    unfold vpbRunStreamSteps at hRun
    cases hNext : vpbNextLeaf 32 cs with
    | none => simp [hNext] at hRun
    | some p =>
      cases p with
      | mk leafCs cs1 =>
        simp only [hNext] at hRun
        rcases vpbNextLeaf_sound a 32 cs leafCs cs1 hCs hNext with ⟨hLeaf, hCs1⟩
        have hSum := vpbStreamSumBal_sound (vpbExtendAsgn a) 6
          (vpbStreamMapClauses leafCs [])
          (vpbStreamMapClauses_sound a leafCs [] hLeaf (fun _ h => by cases h))
        have hTop := vpbStreamAdd_sound (vpbExtendAsgn a) top _ (hStk top (List.mem_cons_self _ _)) hSum
        cases hAdd : vpbStreamAdd top (vpbStreamSumBal 6 (vpbStreamMapClauses leafCs [])) with
        | mk ts d =>
          rw [hAdd] at hRun hTop
          apply vpbRunStreamSteps_sound a ss cs1 cs' (⟨ts, d⟩ :: stk) stk' hCs1 _ hRun
          intro c hc; cases hc with
          | head => exact hTop
          | tail _ hIn => exact hStk c (List.mem_cons_of_mem _ hIn)
  | .scaleTop _ :: ss, cs, cs', [], stk', _, _, hRun => by cases hRun
  | .scaleTop k :: ss, cs, cs', top :: stk, stk', hCs, hStk, hRun => by
    unfold vpbRunStreamSteps at hRun
    have hTop := vpbStreamScale_sound (vpbExtendAsgn a) k top (hStk top (List.mem_cons_self _ _))
    cases hSc : vpbStreamScale k top with
    | mk ts d =>
      rw [hSc] at hRun hTop
      apply vpbRunStreamSteps_sound a ss cs cs' (⟨ts, d⟩ :: stk) stk' hCs _ hRun
      intro c hc; cases hc with
      | head => exact hTop
      | tail _ hIn => exact hStk c (List.mem_cons_of_mem _ hIn)
  | .divTop _ :: ss, cs, cs', [], stk', _, _, hRun => by cases hRun
  | .divTop d :: ss, cs, cs', top :: stk, stk', hCs, hStk, hRun => by
    unfold vpbRunStreamSteps at hRun
    have hTop := vpbStreamDiv_sound (vpbExtendAsgn a) d top (hStk top (List.mem_cons_self _ _))
    cases hDv : vpbStreamDiv d top with
    | mk ts d' =>
      rw [hDv] at hRun hTop
      apply vpbRunStreamSteps_sound a ss cs cs' (⟨ts, d'⟩ :: stk) stk' hCs _ hRun
      intro c hc; cases hc with
      | head => exact hTop
      | tail _ hIn => exact hStk c (List.mem_cons_of_mem _ hIn)
  | .satTop :: ss, cs, cs', [], stk', _, _, hRun => by cases hRun
  | .satTop :: ss, cs, cs', top :: stk, stk', hCs, hStk, hRun => by
    unfold vpbRunStreamSteps at hRun
    have hTop := vpbSat_sound (vpbExtendAsgn a) top (hStk top (List.mem_cons_self _ _))
    cases hSt : vpbSat top with
    | mk ts d =>
      rw [hSt] at hRun hTop
      apply vpbRunStreamSteps_sound a ss cs cs' (⟨ts, d⟩ :: stk) stk' hCs _ hRun
      intro c hc; cases hc with
      | head => exact hTop
      | tail _ hIn => exact hStk c (List.mem_cons_of_mem _ hIn)
  | .addTop2 :: ss, cs, cs', [], stk', _, _, hRun => by cases hRun
  | .addTop2 :: ss, cs, cs', [_], stk', _, _, hRun => by cases hRun
  | .addTop2 :: ss, cs, cs', c1 :: c2 :: stk, stk', hCs, hStk, hRun => by
    unfold vpbRunStreamSteps at hRun
    have hTop := vpbStreamAdd_sound (vpbExtendAsgn a) c1 c2
      (hStk c1 (List.mem_cons_self _ _))
      (hStk c2 (List.mem_cons_of_mem _ (List.mem_cons_self _ _)))
    cases hAd : vpbStreamAdd c1 c2 with
    | mk ts d =>
      rw [hAd] at hRun hTop
      apply vpbRunStreamSteps_sound a ss cs cs' (⟨ts, d⟩ :: stk) stk' hCs _ hRun
      intro c hc; cases hc with
      | head => exact hTop
      | tail _ hIn => exact hStk c (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hIn))

private theorem vpbRunStreamTree_sound {n : Nat} (a : Assignment n) :
    ∀ (pf : VpbStreamTree)
      (cs cs' : List (ProofTree (Clause n)))
      (stk stk' : List VpbConstraint),
      (∀ t ∈ cs, Satisfies a t.toList) →
      (∀ c ∈ stk, vpbHolds (vpbExtendAsgn a) c) →
      vpbRunStreamTree pf cs stk = some (cs', stk') →
      (∀ t ∈ cs', Satisfies a t.toList) ∧ (∀ c ∈ stk', vpbHolds (vpbExtendAsgn a) c)
  | .leaf ss, cs, cs', stk, stk', hCs, hStk, hRun =>
    vpbRunStreamSteps_sound a ss cs cs' stk stk' hCs hStk hRun
  | .seq l r, cs, cs', stk, stk', hCs, hStk, hRun => by
    unfold vpbRunStreamTree at hRun
    cases hL : vpbRunStreamTree l cs stk with
    | none => simp [hL] at hRun
    | some p =>
      cases p with
      | mk cs1 stk1 =>
        simp only [hL] at hRun
        rcases vpbRunStreamTree_sound a l cs cs1 stk stk1 hCs hStk hL with ⟨hCs1, hStk1⟩
        exact vpbRunStreamTree_sound a r cs1 cs' stk1 stk' hCs1 hStk1 hRun

/-- Streaming VeriPB Cutting Planes UNSAT Certification Theorem (`vpb_stream_unsat_of_proof`, H-383/H-387):
    if `checkVpbStream φ pf = true`, then `φ.toList : CNF n` is mathematically UNSAT.
    Zero `Classical.choice`, zero `native_decide`, zero `sorry`. -/
theorem vpb_stream_unsat_of_proof {n : Nat} (φ : ProofTree (Clause n)) (pf : VpbStreamTree)
    (hValid : checkVpbStream φ pf = true) :
    ¬ Satisfiable φ.toList := by
  rintro ⟨a, ha⟩
  unfold checkVpbStream at hValid
  cases hRun : vpbRunStreamTree pf [φ] [] with
  | none => simp [hRun] at hValid
  | some p =>
    cases p with
    | mk cs' stk' =>
      rw [hRun] at hValid
      cases stk' with
      | nil => cases hValid
      | cons top rest =>
        cases top with
        | mk ts d =>
          cases ts with
          | cons _ _ => cases hValid
          | nil =>
            have hInv := vpbRunStreamTree_sound a pf [φ] cs' [] (⟨[], d⟩ :: rest)
              (fun t ht => by simp only [List.mem_singleton] at ht; subst ht; exact ha)
              (fun _ h => by cases h)
              hRun
            have hHolds : vpbHolds (vpbExtendAsgn a) ⟨[], d⟩ := hInv.2 ⟨[], d⟩ (List.mem_cons_self _ _)
            unfold vpbHolds at hHolds
            simp only [vpbEvalTerms] at hHolds
            have hGe : 1 ≤ d := (vpbFastLe_eq_true_iff 1 d).mp hValid
            omega

/-! ### Part 3: Pigeonhole Principle `PHP_n` Cutting Planes Certifications (H-385, H-386, H-387) -/

private theorem vpbPhpIdxLt (n i j : Nat) (hi : i < n + 1) (hj : j < n) :
    i * n + j < (n + 1) * n := by
  have h1 : i * n + n ≤ (n + 1) * n := by
    calc i * n + n = (i + 1) * n := by rw [Nat.succ_mul]
      _ ≤ (n + 1) * n := Nat.mul_le_mul_right n hi
  omega

/-- Pure structurally recursive pairwise merge for balanced `ProofTree` construction. -/
private def vpbPairMerge {α : Type} : List (ProofTree α) → List (ProofTree α)
  | [] => []
  | [t] => [t]
  | t1 :: t2 :: rest => .seq t1 t2 :: vpbPairMerge rest

private def vpbBalTreeAux {α : Type} : Nat → List (ProofTree α) → ProofTree α
  | _, [] => .leaf []
  | _, [t] => t
  | 0, t :: rest => rest.foldl ProofTree.seq t
  | fuel + 1, ts => vpbBalTreeAux fuel (vpbPairMerge ts)

private def vpbBalTree {α : Type} (ts : List (ProofTree α)) : ProofTree α :=
  vpbBalTreeAux ts.length ts

private def vpbPairMergeStep : List VpbProofTree → List VpbProofTree
  | [] => []
  | [t] => [t]
  | t1 :: t2 :: rest => .seq t1 t2 :: vpbPairMergeStep rest

private def vpbBalVpbAux : Nat → List VpbProofTree → VpbProofTree
  | _, [] => .leaf []
  | _, [t] => t
  | 0, t :: rest => rest.foldl VpbProofTree.seq t
  | fuel + 1, ts => vpbBalVpbAux fuel (vpbPairMergeStep ts)

private def vpbBalVpb (ts : List VpbProofTree) : VpbProofTree :=
  vpbBalVpbAux ts.length ts

private def vpbPhpPigeonClauseAux (n i : Nat) (hi : i < n + 1) :
    (j : Nat) → j ≤ n → Clause ((n + 1) * n)
  | 0, _ => []
  | k + 1, hk =>
    let j := n - (k + 1)
    have hj : j < n := by omega
    (⟨i * n + j, vpbPhpIdxLt n i j hi hj⟩, true) :: vpbPhpPigeonClauseAux n i hi k (by omega)

private def vpbPhpPigeonClausesAux (n : Nat) :
    (rem : Nat) → rem ≤ n + 1 → CNF ((n + 1) * n)
  | 0, _ => []
  | rem + 1, hrem =>
    let i := (n + 1) - (rem + 1)
    have hi : i < n + 1 := by omega
    vpbPhpPigeonClauseAux n i hi n (Nat.le_refl n) :: vpbPhpPigeonClausesAux n rem (by omega)

private def vpbPhpRowPairsAux (n j i1 : Nat) (hj : j < n) (hi1 : i1 < n + 1) :
    (rem : Nat) → i1 + rem ≤ n → CNF ((n + 1) * n)
  | 0, _ => []
  | rem + 1, hrem =>
    let i2 := n - rem
    have hi2 : i2 < n + 1 := by omega
    [(⟨i1 * n + j, vpbPhpIdxLt n i1 j hi1 hj⟩, false),
     (⟨i2 * n + j, vpbPhpIdxLt n i2 j hi2 hj⟩, false)] ::
    vpbPhpRowPairsAux n j i1 hj hi1 rem (by omega)

private def vpbPhpHoleTreeAux (n j : Nat) (hj : j < n) :
    (rem : Nat) → rem ≤ n + 1 → List (ProofTree (Clause ((n + 1) * n)))
  | 0, _ => []
  | rem + 1, hrem =>
    let i1 := (n + 1) - (rem + 1)
    have hi1 : i1 < n + 1 := by omega
    .leaf (vpbPhpRowPairsAux n j i1 hj hi1 (n - i1) (by omega)) ::
    vpbPhpHoleTreeAux n j hj rem (by omega)

private def vpbPhpAllHolesTreeAux (n : Nat) :
    (rem : Nat) → rem ≤ n → List (ProofTree (Clause ((n + 1) * n)))
  | 0, _ => []
  | rem + 1, hrem =>
    let j := n - (rem + 1)
    have hj : j < n := by omega
    vpbBalTree (vpbPhpHoleTreeAux n j hj (n + 1) (Nat.le_refl (n + 1))) ::
    vpbPhpAllHolesTreeAux n rem (by omega)

/-- Balanced `ProofTree` for `PHP_n` (`O(log n)` depth, leaves of size `≤ n + 1`),
    flattening to the exact clause order of `hard_instances.generate_php`. -/
def vpbPhpTree (n : Nat) : ProofTree (Clause ((n + 1) * n)) :=
  .seq
    (.leaf (vpbPhpPigeonClausesAux n (n + 1) (Nat.le_refl (n + 1))))
    (vpbBalTree (vpbPhpAllHolesTreeAux n n (Nat.le_refl n)))

/-- Exact `PHP_n` CNF formula (`(n + 1) * n` variables, `(n + 1) + n * C(n + 1, 2)` clauses). -/
def vpbPhpCNF (n : Nat) : CNF ((n + 1) * n) :=
  (vpbPhpTree n).toList

/-- Exact 0-indexed clause ID of binary pair `(i1, i2)` (`i1 < i2`) in hole `j` of `vpbPhpCNF n`. -/
def vpbPhpPairCid (n j i1 i2 : Nat) : Nat :=
  let holeBlock := ((n + 1) * n) / 2
  (n + 1) + j * holeBlock + (i1 * (2 * n + 1 - i1)) / 2 + (i2 - i1 - 1)

private def vpbPhpHoleStepsAux (n j : Nat) :
    Nat → Nat → Nat → Nat → List VpbStep → List VpbStep × Nat × Nat
  | 0, _, curCid, nextCid, acc => (acc.reverse, curCid, nextCid)
  | rem + 1, k, curCid, nextCid, acc =>
    let pairRefs := (List.range k).map fun i => (vpbPhpPairCid n j i k, 1)
    let sumCid := nextCid
    let divCid := nextCid + 1
    let stComb := VpbStep.linComb sumCid ((curCid, k - 1) :: pairRefs)
    let stDiv := VpbStep.div divCid sumCid k
    let stDel := VpbStep.del [sumCid]
    vpbPhpHoleStepsAux n j rem (k + 1) divCid (nextCid + 2) (stDel :: stDiv :: stComb :: acc)

private def vpbPhpAllHoles (n : Nat) :
    Nat → Nat → Nat → List VpbProofTree → List Nat → List VpbProofTree × List Nat × Nat
  | 0, _, nextCid, trees, holeCids => (trees.reverse, holeCids.reverse, nextCid)
  | rem + 1, j, nextCid, trees, holeCids =>
    let baseCid := vpbPhpPairCid n j 0 1
    match vpbPhpHoleStepsAux n j (n - 1) 2 baseCid nextCid [] with
    | (ss, finalCid, nextCid') =>
      vpbPhpAllHoles n rem (j + 1) nextCid' (.leaf ss :: trees) (finalCid :: holeCids)

/-- Constructive `O(n^2)`-step balanced VeriPB Cutting Planes refutation for `PHP_n` (`n ≥ 1`). -/
def vpbPhpProof (n : Nat) : VpbProofTree :=
  let holeBlock := ((n + 1) * n) / 2
  let startCid := (n + 1) + n * holeBlock
  match vpbPhpAllHoles n n 0 startCid [] [] with
  | (holeTrees, holeCids, nextCid) =>
    let pigRefs := (List.range (n + 1)).map fun i => (i, 1)
    let holeRefs := holeCids.map fun cid => (cid, 1)
    let pigCid := nextCid
    let holCid := nextCid + 1
    let conflCid := nextCid + 2
    let finalLeaf : VpbProofTree := .leaf [
      .linComb pigCid pigRefs,
      .linComb holCid holeRefs,
      .add conflCid pigCid holCid
    ]
    .seq (vpbBalVpb holeTrees) finalLeaf

/-- Streaming-grouped `ProofTree` for `PHP_n` (exact same clause set as `vpbPhpCNF n`,
    grouped by `(j, i2)` so each induction step pops one leaf chunk directly). -/
private def vpbPhpStreamHoleI2 (n j i2 : Nat) (hj : j < n) (hi2 : i2 < n + 1) :
    (rem : Nat) → rem ≤ i2 → CNF ((n + 1) * n)
  | 0, _ => []
  | rem + 1, hrem =>
    let i1 := i2 - (rem + 1)
    [(⟨i1 * n + j, vpbPhpIdxLt n i1 j (by omega) hj⟩, false),
     (⟨i2 * n + j, vpbPhpIdxLt n i2 j hi2 hj⟩, false)] ::
    vpbPhpStreamHoleI2 n j i2 hj hi2 rem (by omega)

private def vpbPhpStreamHoleTree (n j : Nat) (hj : j < n) :
    (rem : Nat) → rem ≤ n → ProofTree (Clause ((n + 1) * n))
  | 0, _ => .leaf []
  | rem + 1, hrem =>
    let i2 := (n + 1) - (rem + 1)
    .seq (.leaf (vpbPhpStreamHoleI2 n j i2 hj (by omega) i2 (Nat.le_refl i2)))
         (vpbPhpStreamHoleTree n j hj rem (by omega))

private def vpbPhpStreamHolesTree (n : Nat) :
    (rem : Nat) → rem ≤ n → ProofTree (Clause ((n + 1) * n))
  | 0, _ => .leaf []
  | rem + 1, hrem =>
    let j := n - (rem + 1)
    .seq (vpbPhpStreamHoleTree n j (by omega) n (Nat.le_refl n))
         (vpbPhpStreamHolesTree n rem (by omega))

def vpbPhpStreamTree (n : Nat) : ProofTree (Clause ((n + 1) * n)) :=
  .seq (.leaf (vpbPhpPigeonClausesAux n (n + 1) (Nat.le_refl (n + 1))))
       (vpbPhpStreamHolesTree n n (Nat.le_refl n))

private def vpbPhpStreamHoleSteps (n : Nat) : Nat → List VpbStreamStep
  | 0 => []
  | rem + 1 =>
    let k := Nat.sub n rem
    match Nat.beq k 1 with
    | true => .pushZero :: .popLeafAdd :: vpbPhpStreamHoleSteps n rem
    | false => .scaleTop (Nat.sub k 1) :: .popLeafAdd :: .divTop k :: vpbPhpStreamHoleSteps n rem

/-- Balanced binary-tree reduction over all `n` holes: `O(n^2 log n)` total term merges! -/
private def vpbPhpStreamHolesBalAux (n : Nat) : Nat → Nat → VpbStreamTree
  | _, 0 => .leaf [.pushZero]
  | _, 1 => .leaf (vpbPhpStreamHoleSteps n n)
  | 0, _ => .leaf [.pushZero]
  | fuel + 1, cnt =>
    let half := Nat.div cnt 2
    .seq (vpbPhpStreamHolesBalAux n fuel half)
         (.seq (vpbPhpStreamHolesBalAux n fuel (Nat.sub cnt half)) (.leaf [.addTop2]))

/-- Balanced streaming VeriPB Cutting Planes refutation for `PHP_n` (`n ≥ 1`). -/
def vpbPhpStreamProof (n : Nat) : VpbStreamTree :=
  .seq (.leaf [.pushZero, .popLeafAdd])
       (.seq (vpbPhpStreamHolesBalAux n 8 n) (.leaf [.addTop2]))

/-! #### Universal Constructive Pigeonhole Theorem for All `n : Nat` (Bonus for H-387) -/

private theorem vpbPairMerge_mem {α : Type} (c : α) :
    ∀ (ts : List (ProofTree α)),
      (∃ t ∈ ts, c ∈ t.toList) → (∃ t ∈ vpbPairMerge ts, c ∈ t.toList)
  | [], ⟨_, h, _⟩ => by cases h
  | [t], h => h
  | t1 :: t2 :: rest, ⟨t, ht, hc⟩ => by
    simp only [vpbPairMerge]
    cases ht with
    | head =>
      refine ⟨.seq t1 t2, List.mem_cons_self _ _, ?_⟩
      exact List.mem_append_left t2.toList hc
    | tail _ ht' =>
      cases ht' with
      | head =>
        refine ⟨.seq t1 t2, List.mem_cons_self _ _, ?_⟩
        exact List.mem_append_right t1.toList hc
      | tail _ hIn =>
        rcases vpbPairMerge_mem c rest ⟨t, hIn, hc⟩ with ⟨t', ht', hc'⟩
        exact ⟨t', List.mem_cons_of_mem _ ht', hc'⟩

private theorem vpbFoldl_seq_mem {α : Type} (c : α) :
    ∀ (ts : List (ProofTree α)) (acc : ProofTree α),
      (c ∈ acc.toList ∨ ∃ t ∈ ts, c ∈ t.toList) →
      c ∈ (ts.foldl ProofTree.seq acc).toList
  | [], acc, h => by
    rcases h with hAcc | ⟨_, hNil, _⟩
    · exact hAcc
    · cases hNil
  | t :: rest, acc, h => by
    apply vpbFoldl_seq_mem c rest (.seq acc t)
    rcases h with hAcc | ⟨t', ht', hc'⟩
    · exact Or.inl (List.mem_append_left t.toList hAcc)
    · cases ht' with
      | head => exact Or.inl (List.mem_append_right acc.toList hc')
      | tail _ hIn => exact Or.inr ⟨t', hIn, hc'⟩

private theorem vpbBalTreeAux_mem {α : Type} (c : α) :
    ∀ (fuel : Nat) (ts : List (ProofTree α)),
      (∃ t ∈ ts, c ∈ t.toList) → c ∈ (vpbBalTreeAux fuel ts).toList
  | _, [], ⟨_, h, _⟩ => by cases h
  | 0, [t], ⟨t', ht', hc'⟩ => by
    simp only [List.mem_singleton] at ht'
    subst ht'; exact hc'
  | _ + 1, [t], ⟨t', ht', hc'⟩ => by
    simp only [List.mem_singleton] at ht'
    subst ht'; exact hc'
  | 0, t :: t2 :: rest, ⟨t', ht', hc'⟩ => by
    unfold vpbBalTreeAux
    apply vpbFoldl_seq_mem c (t2 :: rest) t
    cases ht' with
    | head => exact Or.inl hc'
    | tail _ hIn => exact Or.inr ⟨t', hIn, hc'⟩
  | fuel + 1, t1 :: t2 :: rest, h => by
    unfold vpbBalTreeAux
    exact vpbBalTreeAux_mem c fuel (vpbPairMerge (t1 :: t2 :: rest)) (vpbPairMerge_mem c _ h)

private theorem vpbPairMerge_mem_rev {α : Type} (c : α) :
    ∀ (ts : List (ProofTree α)),
      (∃ t ∈ vpbPairMerge ts, c ∈ t.toList) → (∃ t ∈ ts, c ∈ t.toList)
  | [], ⟨_, h, _⟩ => by cases h
  | [t], h => h
  | t1 :: t2 :: rest, ⟨t, ht, hc⟩ => by
    simp only [vpbPairMerge] at ht
    cases ht with
    | head =>
      rcases List.mem_append.mp hc with h1 | h2
      · exact ⟨t1, List.mem_cons_self _ _, h1⟩
      · exact ⟨t2, List.mem_cons_of_mem _ (List.mem_cons_self _ _), h2⟩
    | tail _ hIn =>
      rcases vpbPairMerge_mem_rev c rest ⟨t, hIn, hc⟩ with ⟨t', ht', hc'⟩
      exact ⟨t', List.mem_cons_of_mem _ (List.mem_cons_of_mem _ ht'), hc'⟩

private theorem vpbFoldl_seq_mem_rev {α : Type} (c : α) :
    ∀ (ts : List (ProofTree α)) (acc : ProofTree α),
      c ∈ (ts.foldl ProofTree.seq acc).toList →
      (c ∈ acc.toList ∨ ∃ t ∈ ts, c ∈ t.toList)
  | [], acc, h => Or.inl h
  | t :: rest, acc, h => by
    rcases vpbFoldl_seq_mem_rev c rest (.seq acc t) h with hSeq | ⟨t', ht', hc'⟩
    · rcases List.mem_append.mp hSeq with hA | hT
      · exact Or.inl hA
      · exact Or.inr ⟨t, List.mem_cons_self _ _, hT⟩
    · exact Or.inr ⟨t', List.mem_cons_of_mem _ ht', hc'⟩

private theorem vpbBalTreeAux_mem_rev {α : Type} (c : α) :
    ∀ (fuel : Nat) (ts : List (ProofTree α)),
      c ∈ (vpbBalTreeAux fuel ts).toList → (∃ t ∈ ts, c ∈ t.toList)
  | 0, [], h => by cases h
  | _ + 1, [], h => by cases h
  | 0, [t], h => ⟨t, List.mem_singleton.mpr rfl, h⟩
  | _ + 1, [t], h => ⟨t, List.mem_singleton.mpr rfl, h⟩
  | 0, t :: t2 :: rest, h => by
    unfold vpbBalTreeAux at h
    rcases vpbFoldl_seq_mem_rev c (t2 :: rest) t h with hT | ⟨t', ht', hc'⟩
    · exact ⟨t, List.mem_cons_self _ _, hT⟩
    · exact ⟨t', List.mem_cons_of_mem _ ht', hc'⟩
  | fuel + 1, t1 :: t2 :: rest, h => by
    unfold vpbBalTreeAux at h
    exact vpbPairMerge_mem_rev c _ (vpbBalTreeAux_mem_rev c fuel _ h)

private theorem vpb_no_inj_succ :
    ∀ (n : Nat) (f : Fin (n + 1) → Fin n),
      (∀ x y : Fin (n + 1), f x = f y → x = y) → False
  | 0, f, _ => Nat.not_lt_zero (f ⟨0, Nat.zero_lt_succ 0⟩).val (f ⟨0, Nat.zero_lt_succ 0⟩).isLt
  | n + 1, f, hInj => by
    let last : Fin (n + 2) := ⟨n + 1, Nat.lt_succ_self (n + 1)⟩
    let lastImg : Fin (n + 1) := f last
    let g : Fin (n + 1) → Fin n := fun x =>
      let fx := f ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩
      if hLt : fx.val < n then
        ⟨fx.val, hLt⟩
      else
        have hNe : fx ≠ lastImg := fun hEq => by
          have hXL := hInj ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩ last hEq
          have hVal : x.val = n + 1 := congrArg (fun z : Fin (n + 2) => z.val) hXL
          omega
        have hLastLt : lastImg.val < n := by
          have hFxEq : fx.val = n := by omega
          have hNeVal : fx.val ≠ lastImg.val := fun hv => hNe (Fin.ext hv)
          omega
        ⟨lastImg.val, hLastLt⟩
    have hgInj : ∀ x y : Fin (n + 1), g x = g y → x = y := by
      intro x y hEq
      dsimp only [g] at hEq
      rcases Decidable.em ((f ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩).val < n) with hx | hx <;>
      rcases Decidable.em ((f ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val < n) with hy | hy
      · simp only [dif_pos hx, dif_pos hy] at hEq
        have hFVal : (f ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩).val =
            (f ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val := congrArg (fun z : Fin n => z.val) hEq
        have hXY := hInj ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩ ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ (Fin.ext hFVal)
        exact Fin.ext (congrArg (fun z : Fin (n + 2) => z.val) hXY)
      · simp only [dif_pos hx, dif_neg hy] at hEq
        have hFVal : (f ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩).val = lastImg.val :=
          congrArg (fun z : Fin n => z.val) hEq
        have hXL := hInj ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩ last (Fin.ext hFVal)
        have hVal : x.val = n + 1 := congrArg (fun z : Fin (n + 2) => z.val) hXL
        exact False.elim (by omega)
      · simp only [dif_neg hx, dif_pos hy] at hEq
        have hFVal : lastImg.val = (f ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val :=
          congrArg (fun z : Fin n => z.val) hEq
        have hLY := hInj last ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ (Fin.ext hFVal)
        have hVal : n + 1 = y.val := congrArg (fun z : Fin (n + 2) => z.val) hLY
        exact False.elim (by omega)
      · have hFxN : (f ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩).val = n := by omega
        have hFyN : (f ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val = n := by omega
        have hXY := hInj ⟨x.val, Nat.lt_succ_of_lt x.isLt⟩ ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩
          (Fin.ext (by omega))
        exact Fin.ext (congrArg (fun z : Fin (n + 2) => z.val) hXY)
    exact vpb_no_inj_succ n g hgInj

private def vpbFindHoleAux (n : Nat) (a : Assignment ((n + 1) * n)) (i : Fin (n + 1)) :
    (k : Nat) → k ≤ n → Option (Fin n)
  | 0, _ => none
  | k + 1, hk =>
    match a ⟨i.val * n + k, vpbPhpIdxLt n i.val k i.isLt hk⟩ with
    | true => some ⟨k, hk⟩
    | false => vpbFindHoleAux n a i k (Nat.le_of_succ_le hk)

private theorem vpbFindHoleAux_some (n : Nat) (a : Assignment ((n + 1) * n)) (i : Fin (n + 1)) :
    ∀ (k : Nat) (hk : k ≤ n) (j : Fin n),
      vpbFindHoleAux n a i k hk = some j →
      a ⟨i.val * n + j.val, vpbPhpIdxLt n i.val j.val i.isLt j.isLt⟩ = true
  | 0, _, _, h => by cases h
  | k + 1, hk, j, h => by
    unfold vpbFindHoleAux at h
    cases hA : a ⟨i.val * n + k, vpbPhpIdxLt n i.val k i.isLt hk⟩ with
    | true =>
      simp only [hA] at h
      cases h
      exact hA
    | false =>
      simp only [hA] at h
      exact vpbFindHoleAux_some n a i k (Nat.le_of_succ_le hk) j h

private theorem vpbFindHoleAux_none_false (n : Nat) (a : Assignment ((n + 1) * n)) (i : Fin (n + 1)) :
    ∀ (k : Nat) (hk : k ≤ n),
      vpbFindHoleAux n a i k hk = none →
      ∀ (j : Nat) (hj : j < k),
        a ⟨i.val * n + j, vpbPhpIdxLt n i.val j i.isLt (Nat.lt_of_lt_of_le hj hk)⟩ = false
  | 0, _, _, _, hj => False.elim (Nat.not_lt_zero _ hj)
  | k + 1, hk, hNone, j, hj => by
    unfold vpbFindHoleAux at hNone
    cases hA : a ⟨i.val * n + k, vpbPhpIdxLt n i.val k i.isLt hk⟩ with
    | true => simp [hA] at hNone
    | false =>
      simp only [hA] at hNone
      rcases Decidable.em (j = k) with hEq | hEq
      · subst hEq; exact hA
      · exact vpbFindHoleAux_none_false n a i k (Nat.le_of_succ_le hk) hNone j (by omega)

private theorem vpbPhpPigeonClausesAux_mem (n : Nat) :
    ∀ (rem : Nat) (hrem : rem ≤ n + 1) (i : Fin (n + 1)),
      (n + 1) - rem ≤ i.val →
      vpbPhpPigeonClauseAux n i.val i.isLt n (Nat.le_refl n) ∈ vpbPhpPigeonClausesAux n rem hrem
  | 0, _, i, hGe => False.elim (by omega)
  | rem + 1, hrem, i, hGe => by
    unfold vpbPhpPigeonClausesAux
    rcases Decidable.em (i.val = (n + 1) - (rem + 1)) with hEq | hEq
    · have : vpbPhpPigeonClauseAux n i.val i.isLt n (Nat.le_refl n) =
          vpbPhpPigeonClauseAux n ((n + 1) - (rem + 1)) (by omega) n (Nat.le_refl n) := by
        congr 1
      rw [this]; exact List.mem_cons_self _ _
    · exact List.mem_cons_of_mem _ (vpbPhpPigeonClausesAux_mem n rem (by omega) i (by omega))

private theorem vpbPhpPigeonClauseAux_lit_mem (n i : Nat) (hi : i < n + 1) :
    ∀ (k : Nat) (hk : k ≤ n) (l : Lit ((n + 1) * n)),
      l ∈ vpbPhpPigeonClauseAux n i hi k hk →
      ∃ (j : Nat) (hj : j < n), l = (⟨i * n + j, vpbPhpIdxLt n i j hi hj⟩, true)
  | 0, _, _, h => by cases h
  | k + 1, hk, l, h => by
    unfold vpbPhpPigeonClauseAux at h
    cases h with
    | head => exact ⟨n - (k + 1), by omega, rfl⟩
    | tail _ hIn => exact vpbPhpPigeonClauseAux_lit_mem n i hi k (by omega) l hIn

private theorem vpbPhpRowPairsAux_mem (n j i1 : Nat) (hj : j < n) (hi1 : i1 < n + 1) :
    ∀ (rem : Nat) (hrem : i1 + rem ≤ n) (i2 : Fin (n + 1)),
      n - rem < i2.val →
      [(⟨i1 * n + j, vpbPhpIdxLt n i1 j hi1 hj⟩, false),
       (⟨i2.val * n + j, vpbPhpIdxLt n i2.val j i2.isLt hj⟩, false)] ∈
      vpbPhpRowPairsAux n j i1 hj hi1 rem hrem
  | 0, _, i2, hGt => False.elim (by omega)
  | rem + 1, hrem, i2, hGt => by
    unfold vpbPhpRowPairsAux
    rcases Decidable.em (i2.val = n - rem) with hEq | hEq
    · simp only [hEq]; exact List.mem_cons_self _ _
    · exact List.mem_cons_of_mem _ (vpbPhpRowPairsAux_mem n j i1 hj hi1 rem (by omega) i2 (by omega))

private theorem vpbPhpHoleTreeAux_mem (n j : Nat) (hj : j < n) :
    ∀ (rem : Nat) (hrem : rem ≤ n + 1) (i1 : Fin (n + 1)),
      (n + 1) - rem ≤ i1.val →
      .leaf (vpbPhpRowPairsAux n j i1.val hj i1.isLt (n - i1.val) (by omega)) ∈
      vpbPhpHoleTreeAux n j hj rem hrem
  | 0, _, i1, hGe => False.elim (by omega)
  | rem + 1, hrem, i1, hGe => by
    unfold vpbPhpHoleTreeAux
    rcases Decidable.em (i1.val = (n + 1) - (rem + 1)) with hEq | hEq
    · have : ProofTree.leaf (vpbPhpRowPairsAux n j i1.val hj i1.isLt (n - i1.val) (by omega)) =
          ProofTree.leaf (vpbPhpRowPairsAux n j ((n + 1) - (rem + 1)) hj (by omega)
            (n - ((n + 1) - (rem + 1))) (by omega)) := by
        congr 1
        simp only [hEq]
      rw [this]; exact List.mem_cons_self _ _
    · exact List.mem_cons_of_mem _ (vpbPhpHoleTreeAux_mem n j hj rem (by omega) i1 (by omega))

private theorem vpbPhpAllHolesTreeAux_mem (n : Nat) :
    ∀ (rem : Nat) (hrem : rem ≤ n) (j : Fin n),
      n - rem ≤ j.val →
      vpbBalTree (vpbPhpHoleTreeAux n j.val j.isLt (n + 1) (Nat.le_refl (n + 1))) ∈
      vpbPhpAllHolesTreeAux n rem hrem
  | 0, _, j, hGe => False.elim (by omega)
  | rem + 1, hrem, j, hGe => by
    unfold vpbPhpAllHolesTreeAux
    rcases Decidable.em (j.val = n - (rem + 1)) with hEq | hEq
    · have : vpbBalTree (vpbPhpHoleTreeAux n j.val j.isLt (n + 1) (Nat.le_refl (n + 1))) =
          vpbBalTree (vpbPhpHoleTreeAux n (n - (rem + 1)) (by omega) (n + 1) (Nat.le_refl (n + 1))) := by
        congr 1
        simp only [hEq]
      rw [this]; exact List.mem_cons_self _ _
    · exact List.mem_cons_of_mem _ (vpbPhpAllHolesTreeAux_mem n rem (by omega) j (by omega))

private theorem vpbPhp_pair_mem (n : Nat) (j : Fin n) (i1 i2 : Fin (n + 1)) (hLt : i1.val < i2.val) :
    [(⟨i1.val * n + j.val, vpbPhpIdxLt n i1.val j.val i1.isLt j.isLt⟩, false),
     (⟨i2.val * n + j.val, vpbPhpIdxLt n i2.val j.val i2.isLt j.isLt⟩, false)] ∈ vpbPhpCNF n := by
  unfold vpbPhpCNF vpbPhpTree ProofTree.toList
  apply List.mem_append_right
  apply vpbBalTreeAux_mem
  refine ⟨vpbBalTree (vpbPhpHoleTreeAux n j.val j.isLt (n + 1) (Nat.le_refl (n + 1))),
    vpbPhpAllHolesTreeAux_mem n n (Nat.le_refl n) j (by omega), ?_⟩
  apply vpbBalTreeAux_mem
  refine ⟨.leaf (vpbPhpRowPairsAux n j.val i1.val j.isLt i1.isLt (n - i1.val) (by omega)),
    vpbPhpHoleTreeAux_mem n j.val j.isLt (n + 1) (Nat.le_refl (n + 1)) i1 (by omega), ?_⟩
  exact vpbPhpRowPairsAux_mem n j.val i1.val j.isLt i1.isLt (n - i1.val) (by omega) i2 (by omega)

private theorem vpbPhpStreamHoleI2_subset (n j i2 : Nat) (hj : j < n) (hi2 : i2 < n + 1) :
    ∀ (rem : Nat) (hrem : rem ≤ i2) (c : Clause ((n + 1) * n)),
      c ∈ vpbPhpStreamHoleI2 n j i2 hj hi2 rem hrem → c ∈ vpbPhpCNF n
  | 0, _, _, h => by cases h
  | rem + 1, hrem, c, h => by
    unfold vpbPhpStreamHoleI2 at h
    cases h with
    | head =>
      exact vpbPhp_pair_mem n ⟨j, hj⟩ ⟨i2 - (rem + 1), by omega⟩ ⟨i2, hi2⟩ (by dsimp only; omega)
    | tail _ hIn => exact vpbPhpStreamHoleI2_subset n j i2 hj hi2 rem (by omega) c hIn

private theorem vpbPhpStreamHoleTree_subset (n j : Nat) (hj : j < n) :
    ∀ (rem : Nat) (hrem : rem ≤ n) (c : Clause ((n + 1) * n)),
      c ∈ (vpbPhpStreamHoleTree n j hj rem hrem).toList → c ∈ vpbPhpCNF n
  | 0, _, _, h => by cases h
  | rem + 1, hrem, c, h => by
    unfold vpbPhpStreamHoleTree ProofTree.toList at h
    rcases List.mem_append.mp h with hLeaf | hRest
    · exact vpbPhpStreamHoleI2_subset n j _ hj _ _ _ c hLeaf
    · exact vpbPhpStreamHoleTree_subset n j hj rem (by omega) c hRest

private theorem vpbPhpStreamHolesTree_subset (n : Nat) :
    ∀ (rem : Nat) (hrem : rem ≤ n) (c : Clause ((n + 1) * n)),
      c ∈ (vpbPhpStreamHolesTree n rem hrem).toList → c ∈ vpbPhpCNF n
  | 0, _, _, h => by cases h
  | rem + 1, hrem, c, h => by
    unfold vpbPhpStreamHolesTree ProofTree.toList at h
    rcases List.mem_append.mp h with hHole | hRest
    · exact vpbPhpStreamHoleTree_subset n _ _ n (Nat.le_refl n) c hHole
    · exact vpbPhpStreamHolesTree_subset n rem (by omega) c hRest

private theorem vpbPhpStream_subset_phpCNF (n : Nat) (c : Clause ((n + 1) * n))
    (hc : c ∈ (vpbPhpStreamTree n).toList) : c ∈ vpbPhpCNF n := by
  unfold vpbPhpStreamTree ProofTree.toList at hc
  rcases List.mem_append.mp hc with hPig | hHoles
  · unfold vpbPhpCNF vpbPhpTree ProofTree.toList
    exact List.mem_append_left _ hPig
  · exact vpbPhpStreamHolesTree_subset n n (Nat.le_refl n) c hHoles

private theorem vpbPhpStream_unsat (n : Nat)
    (hValid : checkVpbStream (vpbPhpStreamTree n) (vpbPhpStreamProof n) = true) :
    ¬ Satisfiable (vpbPhpCNF n) := by
  rintro ⟨a, ha⟩
  exact vpb_stream_unsat_of_proof (vpbPhpStreamTree n) (vpbPhpStreamProof n) hValid
    ⟨a, fun c hc => ha c (vpbPhpStream_subset_phpCNF n c hc)⟩

/-- H-385: Live Lean 4.14.0 pure-kernel VeriPB Cutting Planes UNSAT certification of `PHP_6`
    (42 vars, 133 clauses) — breaking past Wave 32's `PHP_5` LRAT ceiling! -/
theorem php6_veripb_unsat : ¬ Satisfiable (vpbPhpCNF 6) :=
  vpbPhpStream_unsat 6 rfl

/-- H-386: Live Lean 4.14.0 pure-kernel VeriPB Cutting Planes UNSAT certification of `PHP_10`
    (110 vars, 561 clauses). -/
theorem php10_veripb_unsat : ¬ Satisfiable (vpbPhpCNF 10) :=
  vpbPhpStream_unsat 10 rfl

set_option maxRecDepth 4096 in
/-- H-387: Live Lean 4.14.0 pure-kernel VeriPB Cutting Planes UNSAT certification of `PHP_20`
    (420 vars, 4,221 clauses) via `checkVpbStream` (`rfl`, ZERO `native_decide`)! -/
theorem php20_veripb_unsat : ¬ Satisfiable (vpbPhpCNF 20) :=
  vpbPhpStream_unsat 20 rfl

/-- Universal Constructive Pigeonhole Theorem: `vpbPhpCNF n` is UNSAT for EVERY `n : Nat`
    (zero `Classical.choice`, zero `sorry`, zero `native_decide`). -/
theorem php_all_unsat (n : Nat) : ¬ Satisfiable (vpbPhpCNF n) := by
  rintro ⟨a, ha⟩
  have hFound : ∀ i : Fin (n + 1), ∃ j : Fin n, vpbFindHoleAux n a i n (Nat.le_refl n) = some j := by
    intro i
    cases hF : vpbFindHoleAux n a i n (Nat.le_refl n) with
    | some j => exact ⟨j, rfl⟩
    | none =>
      have hPigMem : vpbPhpPigeonClauseAux n i.val i.isLt n (Nat.le_refl n) ∈ vpbPhpCNF n := by
        unfold vpbPhpCNF vpbPhpTree ProofTree.toList
        apply List.mem_append_left
        exact vpbPhpPigeonClausesAux_mem n (n + 1) (Nat.le_refl (n + 1)) i (by omega)
      rcases ha _ hPigMem with ⟨l, hl, hSat⟩
      rcases vpbPhpPigeonClauseAux_lit_mem n i.val i.isLt n (Nat.le_refl n) l hl with ⟨j, hj, rfl⟩
      have hFalse := vpbFindHoleAux_none_false n a i n (Nat.le_refl n) hF j hj
      rw [hFalse] at hSat
      cases hSat
  let f : Fin (n + 1) → Fin n := fun i =>
    match hF : vpbFindHoleAux n a i n (Nat.le_refl n) with
    | some j => j
    | none => False.elim (by rcases hFound i with ⟨j, hj⟩; rw [hF] at hj; cases hj)
  have hfSat : ∀ i : Fin (n + 1),
      a ⟨i.val * n + (f i).val, vpbPhpIdxLt n i.val (f i).val i.isLt (f i).isLt⟩ = true := by
    intro i
    dsimp only [f]
    split
    · next j hF => exact vpbFindHoleAux_some n a i n (Nat.le_refl n) j hF
    · next hF => exact False.elim (by rcases hFound i with ⟨j, hj⟩; rw [hF] at hj; cases hj)
  have hfInj : ∀ x y : Fin (n + 1), f x = f y → x = y := by
    intro x y hEq
    rcases Decidable.em (x.val = y.val) with hXY | hXY
    · exact Fin.ext hXY
    · rcases Nat.lt_or_gt_of_ne hXY with hLt | hGt
      · rcases ha _ (vpbPhp_pair_mem n (f x) x y hLt) with ⟨l, hl, hSat⟩
        have hxT := hfSat x
        have hyT : a ⟨y.val * n + (f x).val, vpbPhpIdxLt n y.val (f x).val y.isLt (f x).isLt⟩ = true := by
          have := hfSat y
          have hFinEq : (⟨y.val * n + (f y).val, vpbPhpIdxLt n y.val (f y).val y.isLt (f y).isLt⟩ : Fin ((n + 1) * n)) =
              ⟨y.val * n + (f x).val, vpbPhpIdxLt n y.val (f x).val y.isLt (f x).isLt⟩ := by
            apply Fin.ext; simp [hEq]
          rw [← hFinEq]; exact this
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
        rcases hl with rfl | rfl
        · rw [hxT] at hSat; cases hSat
        · rw [hyT] at hSat; cases hSat
      · rcases ha _ (vpbPhp_pair_mem n (f y) y x hGt) with ⟨l, hl, hSat⟩
        have hyT := hfSat y
        have hxT : a ⟨x.val * n + (f y).val, vpbPhpIdxLt n x.val (f y).val x.isLt (f y).isLt⟩ = true := by
          have := hfSat x
          have hFinEq : (⟨x.val * n + (f x).val, vpbPhpIdxLt n x.val (f x).val x.isLt (f x).isLt⟩ : Fin ((n + 1) * n)) =
              ⟨x.val * n + (f y).val, vpbPhpIdxLt n x.val (f y).val x.isLt (f y).isLt⟩ := by
            apply Fin.ext; simp [hEq]
          rw [← hFinEq]; exact this
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
        rcases hl with rfl | rfl
        · rw [hyT] at hSat; cases hSat
        · rw [hxT] at hSat; cases hSat
  exact vpb_no_inj_succ n f hfInj

/-! ### Part 4: Mutilated Chessboard `6×6` & `8×8` Cutting Planes Certifications (H-389) -/

/-- Valid square predicate on an `m × m` chessboard missing corners `(0, 0)` and `(m-1, m-1)`. -/
def vpbMutSquareOk (m r c : Nat) : Bool :=
  vpbFastLt r m && vpbFastLt c m &&
  !(Nat.beq r 0 && Nat.beq c 0) &&
  !(Nat.beq r (m - 1) && Nat.beq c (m - 1))

/-- Ordered list of all domino edges `((r1, c1), (r2, c2))` on the mutilated `m × m` board. -/
def vpbMutEdges (m : Nat) : List ((Nat × Nat) × (Nat × Nat)) :=
  (List.range m).flatMap fun r =>
    (List.range m).flatMap fun c =>
      if vpbMutSquareOk m r c then
        (if vpbMutSquareOk m r (c + 1) then [((r, c), (r, c + 1))] else []) ++
        (if vpbMutSquareOk m (r + 1) c then [((r, c), (r + 1, c))] else [])
      else []

private def vpbMutIncidentAux (r c : Nat) :
    Nat → List ((Nat × Nat) × (Nat × Nat)) → List Nat
  | _, [] => []
  | idx, ((r1, c1), (r2, c2)) :: rest =>
    if (Nat.beq r1 r && Nat.beq c1 c) || (Nat.beq r2 r && Nat.beq c2 c) then
      idx :: vpbMutIncidentAux r c (idx + 1) rest
    else
      vpbMutIncidentAux r c (idx + 1) rest

/-- Incident domino edge indices for square `(r, c)` on the mutilated `m × m` board. -/
def vpbMutIncident (m r c : Nat) : List Nat :=
  vpbMutIncidentAux r c 0 (vpbMutEdges m)

private def vpbMutPairs {n : Nat} : List (Fin n) → CNF n
  | [] => []
  | e :: rest => (rest.map fun e2 => [(e, false), (e2, false)]) ++ vpbMutPairs rest

private def vpbMutToFin (n : Nat) : List Nat → List (Fin n)
  | [] => []
  | k :: rest =>
    if h : k < n then ⟨k, h⟩ :: vpbMutToFin n rest else vpbMutToFin n rest

/-- Balanced `ProofTree` for Mutilated `m × m` Chessboard (`O(log m)` depth, per-square leaves). -/
def vpbMutilatedTree (m : Nat) : ProofTree (Clause (vpbMutEdges m).length) :=
  let edges := vpbMutEdges m
  let nVars := edges.length
  let rowTrees : List (ProofTree (Clause nVars)) :=
    (List.range m).map fun r =>
      vpbBalTree <| (List.range m).map fun c =>
        if vpbMutSquareOk m r c then
          let es := vpbMutToFin nVars (vpbMutIncidentAux r c 0 edges)
          .leaf ((es.map fun e => (e, true)) :: vpbMutPairs es)
        else .leaf []
  vpbBalTree rowTrees

/-- Exact CNF encoding of the Mutilated `m × m` Chessboard (`vpbMutEdges m` domino variables):
    every surviving square must be covered by at least one and at most one domino. -/
def vpbMutilatedCNF (m : Nat) : CNF (vpbMutEdges m).length :=
  (vpbMutilatedTree m).toList

private def vpbMutSquares (m : Nat) : List (Nat × Nat) :=
  (List.range m).flatMap fun r =>
    (List.range m).flatMap fun c =>
      if vpbMutSquareOk m r c then [(r, c)] else []

private def vpbMutBuildSteps (m : Nat) (edges : List ((Nat × Nat) × (Nat × Nat))) :
    List (Nat × Nat) → Nat → Nat → List Nat → List Nat → List VpbProofTree →
    List VpbProofTree × List Nat × List Nat × Nat
  | [], _, nextCid, blacks, whites, acc => (acc.reverse, blacks.reverse, whites.reverse, nextCid)
  | (r, c) :: rest, cid, nextCid, blacks, whites, acc =>
    let deg := (vpbMutIncidentAux r c 0 edges).length
    let nPairs := (deg * (deg - 1)) / 2
    let nextClauseCid := cid + 1 + nPairs
    if Nat.beq (Nat.mod (r + c) 2) 1 then
      vpbMutBuildSteps m edges rest nextClauseCid nextCid (cid :: blacks) whites acc
    else
      match deg with
      | 2 =>
        vpbMutBuildSteps m edges rest nextClauseCid nextCid blacks ((cid + 1) :: whites) acc
      | 3 =>
        let s1 := nextCid
        let d1 := nextCid + 1
        let st1 := VpbStep.linComb s1 [(cid + 1, 1), (cid + 2, 1), (cid + 3, 1)]
        let st2 := VpbStep.div d1 s1 2
        vpbMutBuildSteps m edges rest nextClauseCid (nextCid + 2) blacks (d1 :: whites)
          (.leaf [st1, st2] :: acc)
      | 4 =>
        let s1 := nextCid
        let d1 := nextCid + 1
        let s2 := nextCid + 2
        let d2 := nextCid + 3
        let st1 := VpbStep.linComb s1 [(cid + 1, 1), (cid + 2, 1), (cid + 4, 1)]
        let st2 := VpbStep.div d1 s1 2
        let st3 := VpbStep.linComb s2 [(d1, 2), (cid + 3, 1), (cid + 5, 1), (cid + 6, 1)]
        let st4 := VpbStep.div d2 s2 3
        vpbMutBuildSteps m edges rest nextClauseCid (nextCid + 4) blacks (d2 :: whites)
          (.leaf [st1, st2, st3, st4] :: acc)
      | _ =>
        vpbMutBuildSteps m edges rest nextClauseCid nextCid blacks whites acc

private def vpbMutClauseCount (m : Nat) (edges : List ((Nat × Nat) × (Nat × Nat))) : Nat :=
  (vpbMutSquares m).foldl (fun acc (r, c) =>
    let deg := (vpbMutIncidentAux r c 0 edges).length
    acc + 1 + (deg * (deg - 1)) / 2) 0

/-- Linear-size `O(N)` VeriPB Cutting Planes refutation (`0 ≥ 2`) for Mutilated `m × m` board. -/
def vpbMutilatedProof (m : Nat) : VpbProofTree :=
  let edges := vpbMutEdges m
  let initClauses := vpbMutClauseCount m edges
  match vpbMutBuildSteps m edges (vpbMutSquares m) 0 initClauses [] [] [] with
  | (amoTrees, blackCids, whiteCids, nextCid) =>
    let bSum := nextCid
    let wSum := nextCid + 1
    let confl := nextCid + 2
    let finalSteps : List VpbStep := [
      .linComb bSum (blackCids.map fun c => (c, 1)),
      .linComb wSum (whiteCids.map fun c => (c, 1)),
      .add confl bSum wSum
    ]
    .seq (vpbBalVpb amoTrees) (.leaf finalSteps)

/-- H-389 (Part 1): Live Lean 4.14.0 pure-kernel VeriPB Cutting Planes UNSAT certification of
    Mutilated `6×6` Chessboard (34 squares, 56 domino edges, 172 clauses -> `0 ≥ 2`). -/
theorem mutilated6_veripb_unsat : ¬ Satisfiable (vpbMutilatedCNF 6) :=
  vpb_tree_unsat_of_proof (vpbMutilatedTree 6) (vpbMutilatedProof 6) rfl

/-- H-389 (Part 2): Live Lean 4.14.0 pure-kernel VeriPB Cutting Planes UNSAT certification of
    Mutilated `8×8` Chessboard (62 squares, 108 domino edges, 344 clauses -> `0 ≥ 2`). -/
theorem mutilated8_veripb_unsat : ¬ Satisfiable (vpbMutilatedCNF 8) :=
  vpb_tree_unsat_of_proof (vpbMutilatedTree 8) (vpbMutilatedProof 8) rfl

/-! ### Part 5: LP-Relaxation Incompleteness & Division/Saturation Ablation (H-391) -/

/-- Scaled fractional literal evaluation with integer denominator `D > 0`:
    `x_v ↦ y v ∈ [0, D]` and `¬x_v ↦ D - y v`. -/
def vpbEvalLitScaled (D : Nat) (y : Nat → Nat) (v : Nat) (pos : Bool) : Nat :=
  match pos with
  | true => y v
  | false => D - y v

/-- Scaled fractional LHS evaluation `D * ∑ c_i · ℓ_i(y/D)` in exact `Nat` arithmetic. -/
def vpbEvalTermsScaled (D : Nat) (y : Nat → Nat) : List VpbTerm → Nat
  | [] => 0
  | t :: rest => t.coeff * vpbEvalLitScaled D y t.var t.pos + vpbEvalTermsScaled D y rest

/-- Scaled fractional satisfaction of a VeriPB constraint at point `y / D ∈ [0, 1]^N`. -/
def vpbHoldsScaled (D : Nat) (y : Nat → Nat) (c : VpbConstraint) : Prop :=
  D * c.deg ≤ vpbEvalTermsScaled D y c.terms

/-- Every active constraint in `db` holds at the fractional point `y / D`. -/
def vpbMapHoldsScaled (D : Nat) (y : Nat → Nat) (db : VpbMap VpbConstraint) : Prop :=
  ∀ (k : Nat) (c : VpbConstraint), db.get k = some c → vpbHoldsScaled D y c

/-- Predicate identifying LP-only VeriPB steps (no Chvátal–Gomory `div`, no `sat`). -/
def vpbStepLPOnly : VpbStep → Bool
  | .div _ _ _ => false
  | .sat _ _ => false
  | _ => true

/-- Predicate identifying LP-only VeriPB proof trees (disabling both `div` and `sat`). -/
def vpbTreeLPOnly : VpbProofTree → Bool
  | .leaf ss => ss.all vpbStepLPOnly
  | .seq l r => vpbTreeLPOnly l && vpbTreeLPOnly r

private theorem vpbEvalLitScaled_le (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D)
    (v : Nat) (pos : Bool) :
    vpbEvalLitScaled D y v pos ≤ D := by
  unfold vpbEvalLitScaled
  cases pos with
  | true => exact hB v
  | false => exact Nat.sub_le D (y v)

private theorem vpbEvalLitScaled_compl (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D)
    (v : Nat) (p1 p2 : Bool) (hNe : (p1 == p2) = false) :
    vpbEvalLitScaled D y v p1 + vpbEvalLitScaled D y v p2 = D := by
  unfold vpbEvalLitScaled
  have hV := hB v
  cases p1 <;> cases p2 <;> simp_all <;> omega

private theorem vpbEvalTermsScaled_append (D : Nat) (y : Nat → Nat) :
    ∀ (xs ys : List VpbTerm),
      vpbEvalTermsScaled D y (xs ++ ys) = vpbEvalTermsScaled D y xs + vpbEvalTermsScaled D y ys
  | [], ys => by simp [vpbEvalTermsScaled]
  | x :: xs, ys => by
    rw [List.cons_append]
    simp only [vpbEvalTermsScaled]
    rw [vpbEvalTermsScaled_append D y xs ys]
    omega

private theorem vpbEvalTermsScaled_revAcc (D : Nat) (y : Nat → Nat) :
    ∀ (xs acc : List VpbTerm),
      vpbEvalTermsScaled D y (vpbRevAcc xs acc) = vpbEvalTermsScaled D y xs + vpbEvalTermsScaled D y acc
  | [], acc => by simp [vpbRevAcc, vpbEvalTermsScaled]
  | x :: xs, acc => by
    unfold vpbRevAcc
    rw [vpbEvalTermsScaled_revAcc D y xs (x :: acc)]
    simp only [vpbEvalTermsScaled]
    omega

private theorem vpbEvalTermsScaled_addLoop (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D) :
    ∀ (fuel : Nat) (xs ys acc : List VpbTerm) (cancel : Nat),
      vpbEvalTermsScaled D y (vpbAddTermsLoop fuel xs ys acc cancel).1 +
      D * (vpbAddTermsLoop fuel xs ys acc cancel).2 =
      vpbEvalTermsScaled D y xs + vpbEvalTermsScaled D y ys + vpbEvalTermsScaled D y acc + D * cancel
  | 0, xs, ys, acc, cancel => by
    unfold vpbAddTermsLoop
    simp only [vpbEvalTermsScaled_revAcc, vpbEvalTermsScaled_append]
    omega
  | _ + 1, [], ys, acc, cancel => by
    unfold vpbAddTermsLoop
    simp only [vpbEvalTermsScaled_revAcc, vpbEvalTermsScaled]
    omega
  | _ + 1, x :: xs, [], acc, cancel => by
    unfold vpbAddTermsLoop
    simp only [vpbEvalTermsScaled_revAcc, vpbEvalTermsScaled]
    omega
  | fuel + 1, x :: xs, w :: ys, acc, cancel => by
    unfold vpbAddTermsLoop
    cases hBle : vpbFastLe x.var w.var with
    | false =>
      rw [vpbEvalTermsScaled_addLoop D y hB fuel (x :: xs) ys (w :: acc) cancel]
      simp only [vpbEvalTermsScaled]
      omega
    | true =>
      cases hBeq : Nat.beq x.var w.var with
      | false =>
        rw [vpbEvalTermsScaled_addLoop D y hB fuel xs (w :: ys) (x :: acc) cancel]
        simp only [vpbEvalTermsScaled]
        omega
      | true =>
        have hVarEq : x.var = w.var := Nat.eq_of_beq_eq_true hBeq
        cases hPos : vpbBoolEq x.pos w.pos with
        | true =>
          have hPosEq : x.pos = w.pos := (vpbBoolEq_eq_true x.pos w.pos).mp hPos
          rw [vpbEvalTermsScaled_addLoop D y hB fuel xs ys (⟨x.var, x.pos, Nat.add x.coeff w.coeff⟩ :: acc) cancel]
          simp only [vpbEvalTermsScaled]
          rw [hVarEq, hPosEq]
          have hAddN : Nat.add x.coeff w.coeff = x.coeff + w.coeff := rfl
          rw [hAddN]
          have hDist := Nat.add_mul x.coeff w.coeff (vpbEvalLitScaled D y w.var w.pos)
          omega
        | false =>
          have hCompl := vpbEvalLitScaled_compl D y hB w.var x.pos w.pos ((vpbBoolEq_eq_false x.pos w.pos).mp hPos)
          cases hCLe : vpbFastLe x.coeff w.coeff with
          | true =>
            have hxLeW : x.coeff ≤ w.coeff := (vpbFastLe_eq_true_iff x.coeff w.coeff).mp hCLe
            cases hCEq : Nat.beq x.coeff w.coeff with
            | true =>
              have hxEqW : x.coeff = w.coeff := Nat.eq_of_beq_eq_true hCEq
              rw [vpbEvalTermsScaled_addLoop D y hB fuel xs ys acc (Nat.add x.coeff cancel)]
              simp only [vpbEvalTermsScaled]
              rw [hVarEq, hxEqW]
              have hAddN : Nat.add w.coeff cancel = w.coeff + cancel := rfl
              rw [hAddN]
              have hPair : w.coeff * vpbEvalLitScaled D y w.var x.pos +
                  w.coeff * vpbEvalLitScaled D y w.var w.pos = D * w.coeff := by
                rw [← Nat.mul_add, hCompl, Nat.mul_comm]
              have hMulAdd := Nat.mul_add D w.coeff cancel
              omega
            | false =>
              rw [vpbEvalTermsScaled_addLoop D y hB fuel xs ys (⟨w.var, w.pos, Nat.sub w.coeff x.coeff⟩ :: acc) (Nat.add x.coeff cancel)]
              simp only [vpbEvalTermsScaled]
              rw [hVarEq]
              have hSubN : Nat.sub w.coeff x.coeff = w.coeff - x.coeff := rfl
              have hAddN : Nat.add x.coeff cancel = x.coeff + cancel := rfl
              rw [hSubN, hAddN]
              have hSplit : w.coeff * vpbEvalLitScaled D y w.var w.pos =
                  (w.coeff - x.coeff) * vpbEvalLitScaled D y w.var w.pos +
                  x.coeff * vpbEvalLitScaled D y w.var w.pos := by
                rw [← Nat.add_mul, Nat.sub_add_cancel hxLeW]
              have hPair : x.coeff * vpbEvalLitScaled D y w.var x.pos +
                  x.coeff * vpbEvalLitScaled D y w.var w.pos = D * x.coeff := by
                rw [← Nat.mul_add, hCompl, Nat.mul_comm]
              have hMulAdd := Nat.mul_add D x.coeff cancel
              omega
          | false =>
            have hwLtX : w.coeff < x.coeff := (vpbFastLe_eq_false_iff x.coeff w.coeff).mp hCLe
            have hwLeX : w.coeff ≤ x.coeff := Nat.le_of_lt hwLtX
            rw [vpbEvalTermsScaled_addLoop D y hB fuel xs ys (⟨x.var, x.pos, Nat.sub x.coeff w.coeff⟩ :: acc) (Nat.add w.coeff cancel)]
            simp only [vpbEvalTermsScaled]
            rw [hVarEq]
            have hSubN : Nat.sub x.coeff w.coeff = x.coeff - w.coeff := rfl
            have hAddN : Nat.add w.coeff cancel = w.coeff + cancel := rfl
            rw [hSubN, hAddN]
            have hSplit : x.coeff * vpbEvalLitScaled D y w.var x.pos =
                (x.coeff - w.coeff) * vpbEvalLitScaled D y w.var x.pos +
                w.coeff * vpbEvalLitScaled D y w.var x.pos := by
              rw [← Nat.add_mul, Nat.sub_add_cancel hwLeX]
            have hPair : w.coeff * vpbEvalLitScaled D y w.var x.pos +
                w.coeff * vpbEvalLitScaled D y w.var w.pos = D * w.coeff := by
              rw [← Nat.mul_add, hCompl, Nat.mul_comm]
            have hMulAdd := Nat.mul_add D w.coeff cancel
            omega

private theorem vpbEvalTermsScaled_add (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D)
    (xs ys : List VpbTerm) :
    vpbEvalTermsScaled D y (vpbAddTerms xs ys).1 + D * (vpbAddTerms xs ys).2 =
    vpbEvalTermsScaled D y xs + vpbEvalTermsScaled D y ys := by
  unfold vpbAddTerms
  rw [vpbEvalTermsScaled_addLoop D y hB]
  simp [vpbEvalTermsScaled]

private theorem vpbAdd_scaled_sound (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D)
    (c1 c2 : VpbConstraint)
    (h1 : vpbHoldsScaled D y c1) (h2 : vpbHoldsScaled D y c2) :
    vpbHoldsScaled D y (vpbAdd c1 c2) := by
  unfold vpbHoldsScaled at h1 h2 ⊢
  unfold vpbAdd
  have hEq := vpbEvalTermsScaled_add D y hB c1.terms c2.terms
  cases hAdd : vpbAddTerms c1.terms c2.terms with
  | mk ts cancel =>
    rw [hAdd] at hEq
    simp only [] at hEq ⊢
    have hSubN : Nat.sub (Nat.add c1.deg c2.deg) cancel = (c1.deg + c2.deg) - cancel := rfl
    rw [hSubN]
    have hMulSub := Nat.mul_sub_left_distrib D (c1.deg + c2.deg) cancel
    have hMulAdd := Nat.mul_add D c1.deg c2.deg
    omega

private theorem vpbEvalTermsScaled_scale (D : Nat) (y : Nat → Nat) (k : Nat) :
    ∀ (ts : List VpbTerm),
      vpbEvalTermsScaled D y (vpbScaleTerms k ts) = k * vpbEvalTermsScaled D y ts
  | [] => by simp [vpbScaleTerms, vpbEvalTermsScaled]
  | t :: rest => by
    simp only [vpbScaleTerms, vpbEvalTermsScaled, vpbEvalTermsScaled_scale D y k rest]
    change (k * t.coeff) * vpbEvalLitScaled D y t.var t.pos + k * vpbEvalTermsScaled D y rest =
      k * (t.coeff * vpbEvalLitScaled D y t.var t.pos + vpbEvalTermsScaled D y rest)
    rw [Nat.mul_add, Nat.mul_assoc]

private theorem vpbScale_scaled_sound (D : Nat) (y : Nat → Nat) (k : Nat) (c : VpbConstraint)
    (h : vpbHoldsScaled D y c) :
    vpbHoldsScaled D y (vpbScale k c) := by
  unfold vpbScale
  cases hk0 : Nat.beq k 0 with
  | true => unfold vpbHoldsScaled; simp
  | false =>
    cases hk1 : Nat.beq k 1 with
    | true => exact h
    | false =>
      unfold vpbHoldsScaled at h ⊢
      change D * (k * c.deg) ≤ vpbEvalTermsScaled D y (vpbScaleTerms k c.terms)
      rw [vpbEvalTermsScaled_scale]
      have hComm : D * (k * c.deg) = k * (D * c.deg) := by
        rw [← Nat.mul_assoc, Nat.mul_comm D k, Nat.mul_assoc]
      rw [hComm]
      exact Nat.mul_le_mul_left k h

private theorem vpbEvalTermsScaled_weaken (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D) (v : Nat) :
    ∀ (ts : List VpbTerm),
      vpbEvalTermsScaled D y ts ≤
      vpbEvalTermsScaled D y (vpbWeakenTerms v ts).1 + D * (vpbWeakenTerms v ts).2
  | [] => by simp [vpbWeakenTerms, vpbEvalTermsScaled]
  | t :: rest => by
    have ih := vpbEvalTermsScaled_weaken D y hB v rest
    unfold vpbWeakenTerms
    cases hW : vpbWeakenTerms v rest with
    | mk ts' dropped =>
      rw [hW] at ih
      cases hEq : Nat.beq t.var v with
      | true =>
        simp only [vpbEvalTermsScaled] at ih ⊢
        have hAddN : Nat.add t.coeff dropped = t.coeff + dropped := rfl
        rw [hAddN]
        have hLit : t.coeff * vpbEvalLitScaled D y t.var t.pos ≤ D * t.coeff := by
          calc t.coeff * vpbEvalLitScaled D y t.var t.pos
              ≤ t.coeff * D := Nat.mul_le_mul_left t.coeff (vpbEvalLitScaled_le D y hB t.var t.pos)
            _ = D * t.coeff := Nat.mul_comm t.coeff D
        have hMulAdd := Nat.mul_add D t.coeff dropped
        omega
      | false =>
        simp only [vpbEvalTermsScaled] at ih ⊢
        omega

private theorem vpbWeaken_scaled_sound (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D)
    (v : Nat) (c : VpbConstraint) (h : vpbHoldsScaled D y c) :
    vpbHoldsScaled D y (vpbWeaken v c) := by
  unfold vpbHoldsScaled at h ⊢
  unfold vpbWeaken
  have hW := vpbEvalTermsScaled_weaken D y hB v c.terms
  cases hRes : vpbWeakenTerms v c.terms with
  | mk ts' dropped =>
    rw [hRes] at hW
    simp only [] at hW ⊢
    have hSubN : Nat.sub c.deg dropped = c.deg - dropped := rfl
    rw [hSubN]
    have hMulSub := Nat.mul_sub_left_distrib D c.deg dropped
    omega

private theorem vpbMapHoldsScaled_set_some (D : Nat) (y : Nat → Nat)
    (db : VpbMap VpbConstraint) (cid : Nat) (c : VpbConstraint)
    (hMap : vpbMapHoldsScaled D y db) (hC : vpbHoldsScaled D y c) :
    vpbMapHoldsScaled D y (db.set cid (some c)) := by
  intro j c' hGet
  rcases VpbMap.get_set_cases db cid j (some c) c' hGet with hEq | hOld
  · cases hEq; exact hC
  · exact hMap j c' hOld

private theorem vpbMapHoldsScaled_set_none (D : Nat) (y : Nat → Nat)
    (db : VpbMap VpbConstraint) (cid : Nat) (hMap : vpbMapHoldsScaled D y db) :
    vpbMapHoldsScaled D y (db.set cid none) := by
  intro j c' hGet
  rcases VpbMap.get_set_cases db cid j none c' hGet with hNone | hOld
  · cases hNone
  · exact hMap j c' hOld

private theorem vpbMapHoldsScaled_delCids (D : Nat) (y : Nat → Nat) :
    ∀ (cids : List Nat) (db : VpbMap VpbConstraint),
      vpbMapHoldsScaled D y db → vpbMapHoldsScaled D y (vpbDelCids db cids)
  | [], _, hMap => hMap
  | cid :: rest, db, hMap => by
    unfold vpbDelCids
    have hDel := vpbMapHoldsScaled_set_none D y db cid hMap
    cases hEq : db.set cid none with
    | empty => rw [hEq] at hDel; exact vpbMapHoldsScaled_delCids D y rest .empty hDel
    | node v l r => rw [hEq] at hDel; exact vpbMapHoldsScaled_delCids D y rest (.node v l r) hDel

private theorem vpbEvalLinComb_scaled_sound (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D)
    (db : VpbMap VpbConstraint) (hMap : vpbMapHoldsScaled D y db) :
    ∀ (refs : List (Nat × Nat)) (acc res : VpbConstraint),
      vpbHoldsScaled D y acc →
      vpbEvalLinComb db acc refs = some res →
      vpbHoldsScaled D y res
  | [], _, _, hAcc, hEq => by cases hEq; exact hAcc
  | (id, w) :: rest, acc, res, hAcc, hEq => by
    unfold vpbEvalLinComb at hEq
    cases hGet : db.get id with
    | none => simp [hGet] at hEq
    | some c =>
      simp only [hGet] at hEq
      have hC := hMap id c hGet
      have hComb := vpbAdd_scaled_sound D y hB acc (vpbScale w c) hAcc (vpbScale_scaled_sound D y w c hC)
      cases hAdd : vpbAdd acc (vpbScale w c) with
      | mk ts d =>
        rw [hAdd] at hEq hComb
        exact vpbEvalLinComb_scaled_sound D y hB db hMap rest ⟨ts, d⟩ res hComb hEq

private theorem vpbContradiction_scaled_absurd (D : Nat) (hD : 0 < D) (y : Nat → Nat)
    (c : VpbConstraint) (hHolds : vpbHoldsScaled D y c) (hConfl : vpbIsContradiction c = true) :
    False := by
  unfold vpbIsContradiction at hConfl
  cases hT : c.terms with
  | cons _ _ => rw [hT] at hConfl; cases hConfl
  | nil =>
    rw [hT] at hConfl
    unfold vpbHoldsScaled at hHolds
    rw [hT] at hHolds
    simp only [vpbEvalTermsScaled] at hHolds
    have hGe : 1 ≤ c.deg := (vpbFastLe_eq_true_iff 1 c.deg).mp hConfl
    have hProd : 0 < D * c.deg := Nat.mul_pos hD (by omega)
    omega

private theorem vpbStoreStep_scaled_sound (D : Nat) (hD : 0 < D) (y : Nat → Nat)
    (db : VpbMap VpbConstraint) (cid : Nat) (c : VpbConstraint)
    (hMap : vpbMapHoldsScaled D y db) (hC : vpbHoldsScaled D y c) :
    vpbMapHoldsScaled D y (vpbStoreStep db false cid c).1 ∧
    (vpbStoreStep db false cid c).2 = false := by
  unfold vpbStoreStep
  have hNext := vpbMapHoldsScaled_set_some D y db cid c hMap hC
  have hNoConfl : vpbIsContradiction c = false := by
    cases hConfl : vpbIsContradiction c with
    | false => rfl
    | true => exact False.elim (vpbContradiction_scaled_absurd D hD y c hC hConfl)
  cases hSet : db.set cid (some c) with
  | empty => rw [hSet] at hNext; exact ⟨hNext, by simp [hNoConfl]⟩
  | node v l r => rw [hSet] at hNext; exact ⟨hNext, by simp [hNoConfl]⟩

private theorem vpbRunStep_scaled_sound (D : Nat) (hD : 0 < D) (y : Nat → Nat) (hB : ∀ v, y v ≤ D)
    (db db' : VpbMap VpbConstraint) (confl' : Bool) (st : VpbStep)
    (hLP : vpbStepLPOnly st = true)
    (hMap : vpbMapHoldsScaled D y db)
    (hRun : vpbRunStep db false st = some (db', confl')) :
    vpbMapHoldsScaled D y db' ∧ confl' = false := by
  cases st with
  | div _ _ _ => cases hLP
  | sat _ _ => cases hLP
  | del cids =>
    simp only [vpbRunStep] at hRun
    have hDel := vpbMapHoldsScaled_delCids D y cids db hMap
    cases hD' : vpbDelCids db cids with
    | empty => rw [hD'] at hRun hDel; cases hRun; exact ⟨hDel, rfl⟩
    | node v l r => rw [hD'] at hRun hDel; cases hRun; exact ⟨hDel, rfl⟩
  | add cid id1 id2 =>
    simp only [vpbRunStep] at hRun
    cases h1 : db.get id1 with
    | none => simp [h1] at hRun
    | some c1 =>
      cases h2 : db.get id2 with
      | none => simp [h1, h2] at hRun
      | some c2 =>
        simp only [h1, h2] at hRun
        have hC := vpbAdd_scaled_sound D y hB c1 c2 (hMap id1 c1 h1) (hMap id2 c2 h2)
        have hS := vpbStoreStep_scaled_sound D hD y db cid (vpbAdd c1 c2) hMap hC
        have hEq := Option.some.inj hRun
        rw [hEq] at hS; exact hS
  | linComb cid refs =>
    simp only [vpbRunStep] at hRun
    cases hLC : vpbEvalLinComb db ⟨[], 0⟩ refs with
    | none => simp [hLC] at hRun
    | some c =>
      simp only [hLC] at hRun
      have hZero : vpbHoldsScaled D y ⟨[], 0⟩ := by unfold vpbHoldsScaled; simp
      have hC := vpbEvalLinComb_scaled_sound D y hB db hMap refs ⟨[], 0⟩ c hZero hLC
      have hS := vpbStoreStep_scaled_sound D hD y db cid c hMap hC
      have hEq := Option.some.inj hRun
      rw [hEq] at hS; exact hS
  | scale cid id k =>
    simp only [vpbRunStep] at hRun
    cases hG : db.get id with
    | none => simp [hG] at hRun
    | some c =>
      simp only [hG] at hRun
      have hC := vpbScale_scaled_sound D y k c (hMap id c hG)
      have hS := vpbStoreStep_scaled_sound D hD y db cid (vpbScale k c) hMap hC
      have hEq := Option.some.inj hRun
      rw [hEq] at hS; exact hS
  | weaken cid id v =>
    simp only [vpbRunStep] at hRun
    cases hG : db.get id with
    | none => simp [hG] at hRun
    | some c =>
      simp only [hG] at hRun
      have hC := vpbWeaken_scaled_sound D y hB v c (hMap id c hG)
      have hS := vpbStoreStep_scaled_sound D hD y db cid (vpbWeaken v c) hMap hC
      have hEq := Option.some.inj hRun
      rw [hEq] at hS; exact hS

private theorem vpbRunList_scaled_sound (D : Nat) (hD : 0 < D) (y : Nat → Nat) (hB : ∀ v, y v ≤ D) :
    ∀ (ss : List VpbStep) (db db' : VpbMap VpbConstraint) (confl' : Bool),
      ss.all vpbStepLPOnly = true →
      vpbMapHoldsScaled D y db →
      vpbRunList db false ss = some (db', confl') →
      vpbMapHoldsScaled D y db' ∧ confl' = false
  | [], _, _, _, _, hMap, hRun => by cases hRun; exact ⟨hMap, rfl⟩
  | st :: rest, db, db', confl', hLP, hMap, hRun => by
    simp only [List.all_cons, Bool.and_eq_true] at hLP
    unfold vpbRunList at hRun
    cases hStep : vpbRunStep db false st with
    | none => simp [hStep] at hRun
    | some p =>
      cases p with
      | mk db1 confl1 =>
        simp only [hStep] at hRun
        rcases vpbRunStep_scaled_sound D hD y hB db db1 confl1 st hLP.1 hMap hStep with ⟨hMap1, rfl⟩
        exact vpbRunList_scaled_sound D hD y hB rest db1 db' confl' hLP.2 hMap1 hRun

private theorem vpbRunTree_scaled_sound (D : Nat) (hD : 0 < D) (y : Nat → Nat) (hB : ∀ v, y v ≤ D) :
    ∀ (pf : VpbProofTree) (db db' : VpbMap VpbConstraint) (confl' : Bool),
      vpbTreeLPOnly pf = true →
      vpbMapHoldsScaled D y db →
      vpbRunTree db false pf = some (db', confl') →
      vpbMapHoldsScaled D y db' ∧ confl' = false
  | .leaf ss, db, db', confl', hLP, hMap, hRun =>
    vpbRunList_scaled_sound D hD y hB ss db db' confl' hLP hMap hRun
  | .seq l r, db, db', confl', hLP, hMap, hRun => by
    unfold vpbTreeLPOnly at hLP
    simp only [Bool.and_eq_true] at hLP
    unfold vpbRunTree at hRun
    cases hL : vpbRunTree db false l with
    | none => simp [hL] at hRun
    | some p =>
      cases p with
      | mk db1 confl1 =>
        simp only [hL] at hRun
        rcases vpbRunTree_scaled_sound D hD y hB l db db1 confl1 hLP.1 hMap hL with ⟨hMap1, rfl⟩
        exact vpbRunTree_scaled_sound D hD y hB r db1 db' confl' hLP.2 hMap1 hRun

private theorem vpbOfClauseAux_scaled_sum {n : Nat} (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D) :
    ∀ (c : Clause n),
      vpbEvalTermsScaled D y (vpbOfClauseAux c).1 + D * (vpbOfClauseAux c).2 =
      c.foldr (fun l acc => vpbEvalLitScaled D y l.1.val l.2 + acc) 0
  | [] => by simp [vpbOfClauseAux, vpbEvalTermsScaled]
  | l :: rest => by
    have ih := vpbOfClauseAux_scaled_sum D y hB rest
    simp only [vpbOfClauseAux]
    cases hSub : vpbOfClauseAux rest with
    | mk ts cancel =>
      rw [hSub] at ih
      simp only [] at ih
      have hAddEq := vpbEvalTermsScaled_add D y hB [⟨l.1.val, l.2, 1⟩] ts
      cases hAdd : vpbAddTerms [⟨l.1.val, l.2, 1⟩] ts with
      | mk ts' c' =>
        rw [hAdd] at hAddEq
        simp only [vpbEvalTermsScaled, Nat.one_mul, Nat.add_zero, List.foldr_cons] at hAddEq ⊢
        have hAddN : Nat.add cancel c' = cancel + c' := rfl
        rw [hAddN]
        have hMulAdd := Nat.mul_add D cancel c'
        omega

private theorem vpbClauseToUnitTerms_scaled_sum {n : Nat} (D : Nat) (y : Nat → Nat) :
    ∀ (c : Clause n),
      vpbEvalTermsScaled D y (vpbClauseToUnitTerms c) =
      c.foldr (fun l acc => vpbEvalLitScaled D y l.1.val l.2 + acc) 0
  | [] => rfl
  | l :: rest => by
    simp only [vpbClauseToUnitTerms, vpbEvalTermsScaled, Nat.one_mul, List.foldr_cons,
      vpbClauseToUnitTerms_scaled_sum D y rest]

private theorem vpbOfClause_scaled_holds {n : Nat} (D : Nat) (y : Nat → Nat) (hB : ∀ v, y v ≤ D)
    (c : Clause n)
    (hGe : D ≤ c.foldr (fun l acc => vpbEvalLitScaled D y l.1.val l.2 + acc) 0) :
    vpbHoldsScaled D y (vpbOfClause c) := by
  unfold vpbHoldsScaled vpbOfClause
  cases hAsc : vpbClauseIsAsc c with
  | true =>
    simp only [Nat.mul_one, vpbClauseToUnitTerms_scaled_sum]
    exact hGe
  | false =>
    have hEq := vpbOfClauseAux_scaled_sum D y hB c
    cases hSub : vpbOfClauseAux c with
    | mk ts cancel =>
      rw [hSub] at hEq
      simp only [] at hEq ⊢
      have hSubN : Nat.sub 1 cancel = 1 - cancel := rfl
      rw [hSubN]
      have hMulSub := Nat.mul_sub_left_distrib D 1 cancel
      have hMulOne : D * 1 = D := Nat.mul_one D
      omega

private theorem vpbPhpPigeonClauseAux_scaled_sum (n i : Nat) (hi : i < n + 1) :
    ∀ (k : Nat) (hk : k ≤ n),
      (vpbPhpPigeonClauseAux n i hi k hk).foldr
        (fun l acc => vpbEvalLitScaled n (fun _ => 1) l.1.val l.2 + acc) 0 = k
  | 0, _ => rfl
  | k + 1, hk => by
    have ih := vpbPhpPigeonClauseAux_scaled_sum n i hi k (by omega)
    unfold vpbPhpPigeonClauseAux
    rw [List.foldr_cons, ih]
    unfold vpbEvalLitScaled
    dsimp only
    omega

private theorem vpbPhpPigeonClausesAux_scaled (n : Nat) (hn : 2 ≤ n) :
    ∀ (rem : Nat) (hrem : rem ≤ n + 1) (c : Clause ((n + 1) * n)),
      c ∈ vpbPhpPigeonClausesAux n rem hrem → vpbHoldsScaled n (fun _ => 1) (vpbOfClause c)
  | 0, _, _, h => by cases h
  | rem + 1, hrem, c, h => by
    unfold vpbPhpPigeonClausesAux at h
    cases h with
    | head =>
      have hB : ∀ _ : Nat, (1 : Nat) ≤ n := fun _ => by omega
      apply vpbOfClause_scaled_holds n (fun _ => 1) hB
      rw [vpbPhpPigeonClauseAux_scaled_sum]
      exact Nat.le_refl n
    | tail _ hIn => exact vpbPhpPigeonClausesAux_scaled n hn rem (by omega) c hIn

private theorem vpbPhpRowPairsAux_scaled (n j i1 : Nat) (hn : 2 ≤ n) (hj : j < n) (hi1 : i1 < n + 1) :
    ∀ (rem : Nat) (hrem : i1 + rem ≤ n) (c : Clause ((n + 1) * n)),
      c ∈ vpbPhpRowPairsAux n j i1 hj hi1 rem hrem → vpbHoldsScaled n (fun _ => 1) (vpbOfClause c)
  | 0, _, _, h => by cases h
  | rem + 1, hrem, c, h => by
    unfold vpbPhpRowPairsAux at h
    cases h with
    | head =>
      have hB : ∀ _ : Nat, (1 : Nat) ≤ n := fun _ => by omega
      apply vpbOfClause_scaled_holds n (fun _ => 1) hB
      simp only [List.foldr_cons, List.foldr_nil, vpbEvalLitScaled]
      omega
    | tail _ hIn => exact vpbPhpRowPairsAux_scaled n j i1 hn hj hi1 rem (by omega) c hIn

private theorem vpbPhpHoleTreeAux_scaled (n j : Nat) (hn : 2 ≤ n) (hj : j < n) :
    ∀ (rem : Nat) (hrem : rem ≤ n + 1) (t : ProofTree (Clause ((n + 1) * n))) (c : Clause ((n + 1) * n)),
      t ∈ vpbPhpHoleTreeAux n j hj rem hrem → c ∈ t.toList →
      vpbHoldsScaled n (fun _ => 1) (vpbOfClause c)
  | 0, _, _, _, ht, _ => by cases ht
  | rem + 1, hrem, t, c, ht, hc => by
    unfold vpbPhpHoleTreeAux at ht
    cases ht with
    | head => exact vpbPhpRowPairsAux_scaled n j _ hn hj _ _ _ c hc
    | tail _ hIn => exact vpbPhpHoleTreeAux_scaled n j hn hj rem (by omega) t c hIn hc

private theorem vpbPhpAllHolesTreeAux_scaled (n : Nat) (hn : 2 ≤ n) :
    ∀ (rem : Nat) (hrem : rem ≤ n) (t : ProofTree (Clause ((n + 1) * n))) (c : Clause ((n + 1) * n)),
      t ∈ vpbPhpAllHolesTreeAux n rem hrem → c ∈ t.toList →
      vpbHoldsScaled n (fun _ => 1) (vpbOfClause c)
  | 0, _, _, _, ht, _ => by cases ht
  | rem + 1, hrem, t, c, ht, hc => by
    unfold vpbPhpAllHolesTreeAux at ht
    cases ht with
    | head =>
      rcases vpbBalTreeAux_mem_rev c _ _ hc with ⟨t', ht', hc'⟩
      exact vpbPhpHoleTreeAux_scaled n _ hn _ _ _ t' c ht' hc'
    | tail _ hIn => exact vpbPhpAllHolesTreeAux_scaled n hn rem (by omega) t c hIn hc

private theorem vpbPhp_fractional_holds (n : Nat) (hn : 2 ≤ n) :
    ∀ c ∈ vpbPhpCNF n, vpbHoldsScaled n (fun _ => 1) (vpbOfClause c) := by
  intro c hc
  unfold vpbPhpCNF vpbPhpTree ProofTree.toList at hc
  rcases List.mem_append.mp hc with hPig | hHole
  · exact vpbPhpPigeonClausesAux_scaled n hn (n + 1) (Nat.le_refl (n + 1)) c hPig
  · rcases vpbBalTreeAux_mem_rev c _ _ hHole with ⟨t, ht, hct⟩
    exact vpbPhpAllHolesTreeAux_scaled n hn n (Nat.le_refl n) t c ht hct

private theorem vpbMapHoldsScaled_initAux {n : Nat} (D : Nat) (y : Nat → Nat) :
    ∀ (φ : CNF n) (idx : Nat) (db : VpbMap VpbConstraint),
      vpbMapHoldsScaled D y db →
      (∀ c ∈ φ, vpbHoldsScaled D y (vpbOfClause c)) →
      vpbMapHoldsScaled D y (vpbInitMapAux idx db φ).2
  | [], _, _, hMap, _ => hMap
  | c :: rest, idx, db, hMap, hAll => by
    unfold vpbInitMapAux
    have hC := hAll c (List.mem_cons_self c rest)
    have hRest : ∀ c' ∈ rest, vpbHoldsScaled D y (vpbOfClause c') :=
      fun c' hc' => hAll c' (List.mem_cons_of_mem c hc')
    have hNext := vpbMapHoldsScaled_set_some D y db idx (vpbOfClause c) hMap hC
    cases hEq : db.set idx (some (vpbOfClause c)) with
    | empty => rw [hEq] at hNext; exact vpbMapHoldsScaled_initAux D y rest (idx + 1) .empty hNext hRest
    | node v l r => rw [hEq] at hNext; exact vpbMapHoldsScaled_initAux D y rest (idx + 1) (.node v l r) hNext hRest

/-- H-391 (Main Incompleteness Theorem): WITHOUT Chvátal–Gomory division (`div`) and
    saturation (`sat`), NO LP-only VeriPB proof of ANY size can refute `PHP_n` (`n ≥ 2`),
    because the fractional point `x_{i,j} = 1/n` satisfies every clause and every LP inference! -/
theorem vpb_lp_rules_cannot_refute_php (n : Nat) (hn : 2 ≤ n) (pf : VpbProofTree)
    (hLP : vpbTreeLPOnly pf = true) :
    checkVpbProof (vpbPhpCNF n) pf = false := by
  have hD : 0 < n := by omega
  have hB : ∀ v : Nat, (1 : Nat) ≤ n := fun _ => by omega
  have hEmpty : vpbMapHoldsScaled n (fun _ => 1) (.empty : VpbMap VpbConstraint) := by
    intro k c h; cases h
  have hInit := vpbMapHoldsScaled_initAux n (fun _ => 1) (vpbPhpCNF n) 0 .empty hEmpty
    (vpbPhp_fractional_holds n hn)
  unfold checkVpbProof
  cases hInitEq : vpbInitMapAux 0 .empty (vpbPhpCNF n) with
  | mk idx db0 =>
    rw [hInitEq] at hInit
    simp only [] at hInit ⊢
    cases hRun : vpbRunTree db0 false pf with
    | none => rfl
    | some p =>
      cases p with
      | mk db' b =>
        rcases vpbRunTree_scaled_sound n hD (fun _ => 1) hB pf db0 db' b hLP hInit hRun with ⟨_, rfl⟩
        rfl

/-- H-391 Witness #1: `div 2` strictly cuts off the fractional LP point `(1/2, 1/2, 1/2)` on
    `2 x_0 + 2 x_1 + 2 x_2 ≥ 3` (which holds fractionally as `3 ≥ 3`, while `div 2` yields
    `x_0 + x_1 + x_2 ≥ 2`, violated fractionally as `3/2 < 2`). -/
theorem vpb_div_cuts_fractional_point :
    let c : VpbConstraint := ⟨[⟨0, true, 2⟩, ⟨1, true, 2⟩, ⟨2, true, 2⟩], 3⟩
    vpbHoldsScaled 2 (fun _ => 1) c ∧ ¬ vpbHoldsScaled 2 (fun _ => 1) (vpbDiv 2 c) := by
  constructor
  · unfold vpbHoldsScaled vpbEvalTermsScaled vpbEvalLitScaled; decide
  · unfold vpbHoldsScaled vpbDiv vpbDivTerms vpbCeilDiv vpbEvalTermsScaled vpbEvalLitScaled; decide

/-- H-391 Witness #2: `sat` strictly cuts off the fractional LP point `(1/3, 1/3)` on
    `3 x_0 + 3 x_1 ≥ 2` (which holds fractionally as `2 ≥ 2`, while `sat` yields
    `2 x_0 + 2 x_1 ≥ 2`, violated fractionally as `4/3 < 2`). -/
theorem vpb_sat_cuts_fractional_point :
    let c : VpbConstraint := ⟨[⟨0, true, 3⟩, ⟨1, true, 3⟩], 2⟩
    vpbHoldsScaled 3 (fun _ => 1) c ∧ ¬ vpbHoldsScaled 3 (fun _ => 1) (vpbSat c) := by
  constructor
  · unfold vpbHoldsScaled vpbEvalTermsScaled vpbEvalLitScaled; decide
  · unfold vpbHoldsScaled vpbSat vpbSatTerms vpbEvalTermsScaled vpbEvalLitScaled; decide

/-! ### Part 6: Live Pure-Kernel LRAT Certification of Ramsey `R(3, 4) = 9` (`K_9`, H-390) -/

private def vpbRamseyK9TriTree_l0 : ProofTree (Clause 36) := .leaf [
  [(0, false), (1, false), (8, false)],
  [(0, false), (2, false), (9, false)],
  [(0, false), (3, false), (10, false)],
  [(0, false), (4, false), (11, false)],
  [(0, false), (5, false), (12, false)],
  [(0, false), (6, false), (13, false)],
  [(0, false), (7, false), (14, false)],
  [(1, false), (2, false), (15, false)],
  [(1, false), (3, false), (16, false)],
  [(1, false), (4, false), (17, false)],
  [(1, false), (5, false), (18, false)],
  [(1, false), (6, false), (19, false)],
  [(1, false), (7, false), (20, false)],
  [(2, false), (3, false), (21, false)],
  [(2, false), (4, false), (22, false)],
  [(2, false), (5, false), (23, false)],
  [(2, false), (6, false), (24, false)],
  [(2, false), (7, false), (25, false)],
  [(3, false), (4, false), (26, false)],
  [(3, false), (5, false), (27, false)],
  [(3, false), (6, false), (28, false)]
]
private def vpbRamseyK9TriTree_l1 : ProofTree (Clause 36) := .leaf [
  [(3, false), (7, false), (29, false)],
  [(4, false), (5, false), (30, false)],
  [(4, false), (6, false), (31, false)],
  [(4, false), (7, false), (32, false)],
  [(5, false), (6, false), (33, false)],
  [(5, false), (7, false), (34, false)],
  [(6, false), (7, false), (35, false)],
  [(8, false), (9, false), (15, false)],
  [(8, false), (10, false), (16, false)],
  [(8, false), (11, false), (17, false)],
  [(8, false), (12, false), (18, false)],
  [(8, false), (13, false), (19, false)],
  [(8, false), (14, false), (20, false)],
  [(9, false), (10, false), (21, false)],
  [(9, false), (11, false), (22, false)],
  [(9, false), (12, false), (23, false)],
  [(9, false), (13, false), (24, false)],
  [(9, false), (14, false), (25, false)],
  [(10, false), (11, false), (26, false)],
  [(10, false), (12, false), (27, false)],
  [(10, false), (13, false), (28, false)]
]
private def vpbRamseyK9TriTree_l2 : ProofTree (Clause 36) := .leaf [
  [(10, false), (14, false), (29, false)],
  [(11, false), (12, false), (30, false)],
  [(11, false), (13, false), (31, false)],
  [(11, false), (14, false), (32, false)],
  [(12, false), (13, false), (33, false)],
  [(12, false), (14, false), (34, false)],
  [(13, false), (14, false), (35, false)],
  [(15, false), (16, false), (21, false)],
  [(15, false), (17, false), (22, false)],
  [(15, false), (18, false), (23, false)],
  [(15, false), (19, false), (24, false)],
  [(15, false), (20, false), (25, false)],
  [(16, false), (17, false), (26, false)],
  [(16, false), (18, false), (27, false)],
  [(16, false), (19, false), (28, false)],
  [(16, false), (20, false), (29, false)],
  [(17, false), (18, false), (30, false)],
  [(17, false), (19, false), (31, false)],
  [(17, false), (20, false), (32, false)],
  [(18, false), (19, false), (33, false)],
  [(18, false), (20, false), (34, false)]
]
private def vpbRamseyK9TriTree_l3 : ProofTree (Clause 36) := .leaf [
  [(19, false), (20, false), (35, false)],
  [(21, false), (22, false), (26, false)],
  [(21, false), (23, false), (27, false)],
  [(21, false), (24, false), (28, false)],
  [(21, false), (25, false), (29, false)],
  [(22, false), (23, false), (30, false)],
  [(22, false), (24, false), (31, false)],
  [(22, false), (25, false), (32, false)],
  [(23, false), (24, false), (33, false)],
  [(23, false), (25, false), (34, false)],
  [(24, false), (25, false), (35, false)],
  [(26, false), (27, false), (30, false)],
  [(26, false), (28, false), (31, false)],
  [(26, false), (29, false), (32, false)],
  [(27, false), (28, false), (33, false)],
  [(27, false), (29, false), (34, false)],
  [(28, false), (29, false), (35, false)],
  [(30, false), (31, false), (33, false)],
  [(30, false), (32, false), (34, false)],
  [(31, false), (32, false), (35, false)],
  [(33, false), (34, false), (35, false)]
]
def vpbRamseyK9TriTree : ProofTree (Clause 36) := (.seq (.seq vpbRamseyK9TriTree_l0 vpbRamseyK9TriTree_l1) (.seq vpbRamseyK9TriTree_l2 vpbRamseyK9TriTree_l3))
private def vpbRamseyK9QuadTree_l0 : ProofTree (Clause 36) := .leaf [
  [(0, true), (1, true), (2, true), (8, true), (9, true), (15, true)],
  [(0, true), (1, true), (3, true), (8, true), (10, true), (16, true)],
  [(0, true), (1, true), (4, true), (8, true), (11, true), (17, true)],
  [(0, true), (1, true), (5, true), (8, true), (12, true), (18, true)],
  [(0, true), (1, true), (6, true), (8, true), (13, true), (19, true)],
  [(0, true), (1, true), (7, true), (8, true), (14, true), (20, true)],
  [(0, true), (2, true), (3, true), (9, true), (10, true), (21, true)],
  [(0, true), (2, true), (4, true), (9, true), (11, true), (22, true)],
  [(0, true), (2, true), (5, true), (9, true), (12, true), (23, true)],
  [(0, true), (2, true), (6, true), (9, true), (13, true), (24, true)],
  [(0, true), (2, true), (7, true), (9, true), (14, true), (25, true)],
  [(0, true), (3, true), (4, true), (10, true), (11, true), (26, true)],
  [(0, true), (3, true), (5, true), (10, true), (12, true), (27, true)],
  [(0, true), (3, true), (6, true), (10, true), (13, true), (28, true)],
  [(0, true), (3, true), (7, true), (10, true), (14, true), (29, true)],
  [(0, true), (4, true), (5, true), (11, true), (12, true), (30, true)],
  [(0, true), (4, true), (6, true), (11, true), (13, true), (31, true)],
  [(0, true), (4, true), (7, true), (11, true), (14, true), (32, true)],
  [(0, true), (5, true), (6, true), (12, true), (13, true), (33, true)],
  [(0, true), (5, true), (7, true), (12, true), (14, true), (34, true)],
  [(0, true), (6, true), (7, true), (13, true), (14, true), (35, true)]
]
private def vpbRamseyK9QuadTree_l1 : ProofTree (Clause 36) := .leaf [
  [(1, true), (2, true), (3, true), (15, true), (16, true), (21, true)],
  [(1, true), (2, true), (4, true), (15, true), (17, true), (22, true)],
  [(1, true), (2, true), (5, true), (15, true), (18, true), (23, true)],
  [(1, true), (2, true), (6, true), (15, true), (19, true), (24, true)],
  [(1, true), (2, true), (7, true), (15, true), (20, true), (25, true)],
  [(1, true), (3, true), (4, true), (16, true), (17, true), (26, true)],
  [(1, true), (3, true), (5, true), (16, true), (18, true), (27, true)],
  [(1, true), (3, true), (6, true), (16, true), (19, true), (28, true)],
  [(1, true), (3, true), (7, true), (16, true), (20, true), (29, true)],
  [(1, true), (4, true), (5, true), (17, true), (18, true), (30, true)],
  [(1, true), (4, true), (6, true), (17, true), (19, true), (31, true)],
  [(1, true), (4, true), (7, true), (17, true), (20, true), (32, true)],
  [(1, true), (5, true), (6, true), (18, true), (19, true), (33, true)],
  [(1, true), (5, true), (7, true), (18, true), (20, true), (34, true)],
  [(1, true), (6, true), (7, true), (19, true), (20, true), (35, true)],
  [(2, true), (3, true), (4, true), (21, true), (22, true), (26, true)],
  [(2, true), (3, true), (5, true), (21, true), (23, true), (27, true)],
  [(2, true), (3, true), (6, true), (21, true), (24, true), (28, true)],
  [(2, true), (3, true), (7, true), (21, true), (25, true), (29, true)],
  [(2, true), (4, true), (5, true), (22, true), (23, true), (30, true)],
  [(2, true), (4, true), (6, true), (22, true), (24, true), (31, true)]
]
private def vpbRamseyK9QuadTree_l2 : ProofTree (Clause 36) := .leaf [
  [(2, true), (4, true), (7, true), (22, true), (25, true), (32, true)],
  [(2, true), (5, true), (6, true), (23, true), (24, true), (33, true)],
  [(2, true), (5, true), (7, true), (23, true), (25, true), (34, true)],
  [(2, true), (6, true), (7, true), (24, true), (25, true), (35, true)],
  [(3, true), (4, true), (5, true), (26, true), (27, true), (30, true)],
  [(3, true), (4, true), (6, true), (26, true), (28, true), (31, true)],
  [(3, true), (4, true), (7, true), (26, true), (29, true), (32, true)],
  [(3, true), (5, true), (6, true), (27, true), (28, true), (33, true)],
  [(3, true), (5, true), (7, true), (27, true), (29, true), (34, true)],
  [(3, true), (6, true), (7, true), (28, true), (29, true), (35, true)],
  [(4, true), (5, true), (6, true), (30, true), (31, true), (33, true)],
  [(4, true), (5, true), (7, true), (30, true), (32, true), (34, true)],
  [(4, true), (6, true), (7, true), (31, true), (32, true), (35, true)],
  [(5, true), (6, true), (7, true), (33, true), (34, true), (35, true)],
  [(8, true), (9, true), (10, true), (15, true), (16, true), (21, true)],
  [(8, true), (9, true), (11, true), (15, true), (17, true), (22, true)],
  [(8, true), (9, true), (12, true), (15, true), (18, true), (23, true)],
  [(8, true), (9, true), (13, true), (15, true), (19, true), (24, true)],
  [(8, true), (9, true), (14, true), (15, true), (20, true), (25, true)],
  [(8, true), (10, true), (11, true), (16, true), (17, true), (26, true)],
  [(8, true), (10, true), (12, true), (16, true), (18, true), (27, true)]
]
private def vpbRamseyK9QuadTree_l3 : ProofTree (Clause 36) := .leaf [
  [(8, true), (10, true), (13, true), (16, true), (19, true), (28, true)],
  [(8, true), (10, true), (14, true), (16, true), (20, true), (29, true)],
  [(8, true), (11, true), (12, true), (17, true), (18, true), (30, true)],
  [(8, true), (11, true), (13, true), (17, true), (19, true), (31, true)],
  [(8, true), (11, true), (14, true), (17, true), (20, true), (32, true)],
  [(8, true), (12, true), (13, true), (18, true), (19, true), (33, true)],
  [(8, true), (12, true), (14, true), (18, true), (20, true), (34, true)],
  [(8, true), (13, true), (14, true), (19, true), (20, true), (35, true)],
  [(9, true), (10, true), (11, true), (21, true), (22, true), (26, true)],
  [(9, true), (10, true), (12, true), (21, true), (23, true), (27, true)],
  [(9, true), (10, true), (13, true), (21, true), (24, true), (28, true)],
  [(9, true), (10, true), (14, true), (21, true), (25, true), (29, true)],
  [(9, true), (11, true), (12, true), (22, true), (23, true), (30, true)],
  [(9, true), (11, true), (13, true), (22, true), (24, true), (31, true)],
  [(9, true), (11, true), (14, true), (22, true), (25, true), (32, true)],
  [(9, true), (12, true), (13, true), (23, true), (24, true), (33, true)],
  [(9, true), (12, true), (14, true), (23, true), (25, true), (34, true)],
  [(9, true), (13, true), (14, true), (24, true), (25, true), (35, true)],
  [(10, true), (11, true), (12, true), (26, true), (27, true), (30, true)],
  [(10, true), (11, true), (13, true), (26, true), (28, true), (31, true)],
  [(10, true), (11, true), (14, true), (26, true), (29, true), (32, true)]
]
private def vpbRamseyK9QuadTree_l4 : ProofTree (Clause 36) := .leaf [
  [(10, true), (12, true), (13, true), (27, true), (28, true), (33, true)],
  [(10, true), (12, true), (14, true), (27, true), (29, true), (34, true)],
  [(10, true), (13, true), (14, true), (28, true), (29, true), (35, true)],
  [(11, true), (12, true), (13, true), (30, true), (31, true), (33, true)],
  [(11, true), (12, true), (14, true), (30, true), (32, true), (34, true)],
  [(11, true), (13, true), (14, true), (31, true), (32, true), (35, true)],
  [(12, true), (13, true), (14, true), (33, true), (34, true), (35, true)],
  [(15, true), (16, true), (17, true), (21, true), (22, true), (26, true)],
  [(15, true), (16, true), (18, true), (21, true), (23, true), (27, true)],
  [(15, true), (16, true), (19, true), (21, true), (24, true), (28, true)],
  [(15, true), (16, true), (20, true), (21, true), (25, true), (29, true)],
  [(15, true), (17, true), (18, true), (22, true), (23, true), (30, true)],
  [(15, true), (17, true), (19, true), (22, true), (24, true), (31, true)],
  [(15, true), (17, true), (20, true), (22, true), (25, true), (32, true)],
  [(15, true), (18, true), (19, true), (23, true), (24, true), (33, true)],
  [(15, true), (18, true), (20, true), (23, true), (25, true), (34, true)],
  [(15, true), (19, true), (20, true), (24, true), (25, true), (35, true)],
  [(16, true), (17, true), (18, true), (26, true), (27, true), (30, true)],
  [(16, true), (17, true), (19, true), (26, true), (28, true), (31, true)],
  [(16, true), (17, true), (20, true), (26, true), (29, true), (32, true)],
  [(16, true), (18, true), (19, true), (27, true), (28, true), (33, true)]
]
private def vpbRamseyK9QuadTree_l5 : ProofTree (Clause 36) := .leaf [
  [(16, true), (18, true), (20, true), (27, true), (29, true), (34, true)],
  [(16, true), (19, true), (20, true), (28, true), (29, true), (35, true)],
  [(17, true), (18, true), (19, true), (30, true), (31, true), (33, true)],
  [(17, true), (18, true), (20, true), (30, true), (32, true), (34, true)],
  [(17, true), (19, true), (20, true), (31, true), (32, true), (35, true)],
  [(18, true), (19, true), (20, true), (33, true), (34, true), (35, true)],
  [(21, true), (22, true), (23, true), (26, true), (27, true), (30, true)],
  [(21, true), (22, true), (24, true), (26, true), (28, true), (31, true)],
  [(21, true), (22, true), (25, true), (26, true), (29, true), (32, true)],
  [(21, true), (23, true), (24, true), (27, true), (28, true), (33, true)],
  [(21, true), (23, true), (25, true), (27, true), (29, true), (34, true)],
  [(21, true), (24, true), (25, true), (28, true), (29, true), (35, true)],
  [(22, true), (23, true), (24, true), (30, true), (31, true), (33, true)],
  [(22, true), (23, true), (25, true), (30, true), (32, true), (34, true)],
  [(22, true), (24, true), (25, true), (31, true), (32, true), (35, true)],
  [(23, true), (24, true), (25, true), (33, true), (34, true), (35, true)],
  [(26, true), (27, true), (28, true), (30, true), (31, true), (33, true)],
  [(26, true), (27, true), (29, true), (30, true), (32, true), (34, true)],
  [(26, true), (28, true), (29, true), (31, true), (32, true), (35, true)],
  [(27, true), (28, true), (29, true), (33, true), (34, true), (35, true)],
  [(30, true), (31, true), (32, true), (33, true), (34, true), (35, true)]
]
def vpbRamseyK9QuadTree : ProofTree (Clause 36) := (.seq (.seq vpbRamseyK9QuadTree_l0 (.seq vpbRamseyK9QuadTree_l1 vpbRamseyK9QuadTree_l2)) (.seq vpbRamseyK9QuadTree_l3 (.seq vpbRamseyK9QuadTree_l4 vpbRamseyK9QuadTree_l5)))
private def vpbRamseyK9SymOnlyTree_l0 : ProofTree (Clause 36) := .leaf [
  [(1, false), (0, true)],
  [(2, false), (1, true)],
  [(3, false), (2, true)],
  [(4, false), (3, true)],
  [(5, false), (4, true)],
  [(6, false), (5, true)],
  [(7, false), (6, true)]
]
def vpbRamseyK9SymOnlyTree : ProofTree (Clause 36) := vpbRamseyK9SymOnlyTree_l0
def vpbRamseyK9NaiveTree : ProofTree (Clause 36) := .seq vpbRamseyK9TriTree vpbRamseyK9QuadTree
def vpbRamseyK9NaiveCNF : CNF 36 := vpbRamseyK9NaiveTree.toList
def vpbRamseyK9SymTree : ProofTree (Clause 36) := .seq vpbRamseyK9NaiveTree vpbRamseyK9SymOnlyTree
def vpbRamseyK9SymCNF : CNF 36 := vpbRamseyK9SymTree.toList
def vpbRamseyK9Blue6LRATProof : ProofTree NatLRATStep := .leaf [
  .del [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211],
  .add 218 [44, 55, 46, 42] [217, 212, 213, 214, 120, 124, 74],
  .del [74],
  .add 219 [48, 55, 46, 42] [217, 212, 213, 214, 215, 122, 127, 77],
  .del [77],
  .add 220 [50, 55, 46, 42] [217, 212, 213, 214, 215, 216, 123, 128, 78],
  .del [78],
  .add 221 [46, 42] [217, 212, 213, 214, 215, 216, 121, 218, 219, 69, 220, 70, 73, 138],
  .del [121, 138, 218, 219, 220],
  .add 222 [49, 68, 51, 47] [217, 212, 213, 214, 215, 216, 71, 73, 139],
  .del [139],
  .add 223 [48, 59, 50, 42] [217, 212, 213, 214, 215, 216, 122, 129, 79],
  .del [79],
  .add 224 [44, 59, 50, 42] [217, 212, 213, 214, 215, 216, 120, 126, 76],
  .del [76],
  .add 225 [50, 47, 42] [217, 212, 213, 214, 215, 216, 123, 223, 224, 71, 68, 69, 136],
  .del [123, 136, 223, 224],
  .add 226 [47, 58, 51, 43] [217, 212, 213, 214, 215, 216, 65, 72, 134],
  .del [134],
  .add 227 [44, 67, 46, 48] [217, 212, 213, 214, 215, 125, 124, 80],
  .del [80],
  .add 228 [45, 58, 51, 43] [217, 212, 213, 214, 215, 216, 64, 70, 132],
  .del [132],
  .add 229 [48, 46, 44] [217, 212, 213, 214, 215, 127, 227],
  .del [227],
  .add 230 [51, 43] [217, 212, 213, 214, 215, 216, 67, 226, 228, 229, 66, 73, 135],
  .del [67, 73, 135, 226, 228, 229],
  .add 231 [44, 69, 50, 46] [217, 212, 213, 214, 215, 216, 124, 126, 81],
  .del [81, 124],
  .add 232 [49, 52, 45, 43] [217, 212, 213, 214, 215, 66, 69, 131],
  .del [69, 131],
  .add 233 [46, 50, 43] [217, 212, 213, 214, 215, 216, 128, 231, 64, 232, 127, 129, 83],
  .del [83, 127, 128, 231, 232],
  .add 234 [45, 54, 47, 43] [217, 212, 213, 214, 64, 68, 130],
  .del [64, 130],
  .add 235 [48, 65, 44, 50] [217, 212, 213, 214, 215, 216, 129, 125, 82],
  .del [82, 129],
  .add 236 [43] [217, 212, 213, 214, 215, 216, 230, 233, 65, 234, 126, 235, 66, 71, 133],
  .del [65, 66, 71, 126, 133, 230, 233, 234, 235],
  .add 237 [44] [217, 212, 213, 214, 215, 236, 221, 225, 72, 222, 122, 120, 125, 75],
  .del [75, 120, 122, 125, 222],
  .add 238 [] [217, 212, 213, 214, 215, 216, 236, 221, 225, 72, 237, 68, 70, 137]
]

def vpbRamseyK9Blue6Tree : ProofTree (Clause 36) :=
  .seq vpbRamseyK9SymTree (.leaf [[(2, false)]])

def vpbRamseyK9Blue6CNF : CNF 36 := vpbRamseyK9Blue6Tree.toList

/-- H-390 (Core LRAT Lemma): Live Lean 4.14.0 pure-kernel LRAT UNSAT certification of
    `K_9` Ramsey `R(3, 4)` with `s_star_lex` + `¬e(0, 3)` (`blue_deg(0) ≥ 6`):
    36 vars, 218 clauses, 21 LRAT adds + 21 deletions via `checkNatLRATTree_sound`. -/
theorem ramsey_k9_blue6_lrat_unsat : ¬ Satisfiable vpbRamseyK9Blue6CNF :=
  checkNatLRATTree_sound vpbRamseyK9Blue6Tree vpbRamseyK9Blue6LRATProof rfl

/-! #### Constructive `S_9` Symmetry + Handshaking Bridge to Full Un-Broken `K_9` (`210` Clauses) -/

private def vpbFinRangeFrom (n : Nat) : (start : Nat) → (len : Nat) → start + len ≤ n → List (Fin n)
  | _, 0, _ => []
  | s, len + 1, h => ⟨s, by omega⟩ :: vpbFinRangeFrom n (s + 1) len (by omega)

private def vpbFinList (n : Nat) : List (Fin n) :=
  vpbFinRangeFrom n 0 n (by omega)

private def vpbNatRangeFrom : Nat → Nat → List Nat
  | _, 0 => []
  | s, len + 1 => s :: vpbNatRangeFrom (s + 1) len

private theorem vpbNatRangeFrom_mem : ∀ (s len x : Nat),
    x ∈ vpbNatRangeFrom s len ↔ s ≤ x ∧ x < s + len
  | _, 0, _ => by simp [vpbNatRangeFrom]
  | s, len + 1, x => by
    unfold vpbNatRangeFrom
    rw [List.mem_cons, vpbNatRangeFrom_mem (s + 1) len x]
    constructor
    · rintro (rfl | ⟨h1, h2⟩)
      · exact ⟨Nat.le_refl _, by omega⟩
      · exact ⟨by omega, by omega⟩
    · rintro ⟨h1, h2⟩
      rcases Decidable.em (x = s) with rfl | hNe
      · exact Or.inl rfl
      · exact Or.inr ⟨by omega, by omega⟩

private def vpbRamseyEdgeNat (u v : Nat) : Nat :=
  let a := if u < v then u else v
  let b := if u < v then v else u
  a * 9 - (a * (a + 1)) / 2 + (b - a - 1)

private theorem vpbRamseyEdge_lt : ∀ (u v : Fin 9), u ≠ v → vpbRamseyEdgeNat u.val v.val < 36 := by
  decide

private theorem vpbRamseyEdge_symm : ∀ (u v : Fin 9),
    vpbRamseyEdgeNat u.val v.val = vpbRamseyEdgeNat v.val u.val := by
  decide

private def vpbRamseyEdgeFin (u v : Fin 9) (h : u ≠ v) : Fin 36 :=
  ⟨vpbRamseyEdgeNat u.val v.val, vpbRamseyEdge_lt u v h⟩

private def vpbRamseyPairsList : List (Fin 9 × Fin 9) :=
  (vpbFinList 9).flatMap fun u =>
    (vpbFinRangeFrom 9 (u.val + 1) (8 - u.val) (by omega)).map fun v => (u, v)

private theorem vpbRamseyPairsList_len : vpbRamseyPairsList.length = 36 := rfl

private def vpbRamseyEndpoints (e : Fin 36) : Fin 9 × Fin 9 :=
  vpbRamseyPairsList[e.val]'(by rw [vpbRamseyPairsList_len]; exact e.isLt)

private theorem vpbRamseyEndpoints_inv : ∀ (u v : Fin 9) (h : u ≠ v),
    (vpbRamseyEndpoints (vpbRamseyEdgeFin u v h) = (u, v)) ∨
    (vpbRamseyEndpoints (vpbRamseyEdgeFin u v h) = (v, u)) := by
  decide

private def vpbRedEdge (a : Assignment 36) (u v : Fin 9) : Bool :=
  if h : u = v then false else a (vpbRamseyEdgeFin u v h)

private theorem vpbRedEdge_symm (a : Assignment 36) (u v : Fin 9) :
    vpbRedEdge a u v = vpbRedEdge a v u := by
  unfold vpbRedEdge
  rcases Decidable.em (u = v) with huv | huv
  · subst huv; simp
  · have hvu : v ≠ u := fun h => huv h.symm
    simp only [dif_neg huv, dif_neg hvu]
    congr 1; apply Fin.ext; exact vpbRamseyEdge_symm u v

private theorem vpbRedEdge_irrefl (a : Assignment 36) (v : Fin 9) :
    vpbRedEdge a v v = false := by
  unfold vpbRedEdge; simp

private def vpbTriClause (i j k : Fin 9) (h1 : i ≠ j) (h2 : i ≠ k) (h3 : j ≠ k) : Clause 36 :=
  [(vpbRamseyEdgeFin i j h1, false), (vpbRamseyEdgeFin i k h2, false), (vpbRamseyEdgeFin j k h3, false)]

private def vpbQuadClause (x y z w : Fin 9)
    (h1 : x ≠ y) (h2 : x ≠ z) (h3 : x ≠ w) (h4 : y ≠ z) (h5 : y ≠ w) (h6 : z ≠ w) : Clause 36 :=
  [(vpbRamseyEdgeFin x y h1, true), (vpbRamseyEdgeFin x z h2, true), (vpbRamseyEdgeFin x w h3, true),
   (vpbRamseyEdgeFin y z h4, true), (vpbRamseyEdgeFin y w h5, true), (vpbRamseyEdgeFin z w h6, true)]

private def vpbTriClauseFast (i j k : Nat) : List (Nat × Bool) :=
  [(vpbRamseyEdgeNat i j, false), (vpbRamseyEdgeNat i k, false), (vpbRamseyEdgeNat j k, false)]

private def vpbQuadClauseFast (x y z w : Nat) : List (Nat × Bool) :=
  [(vpbRamseyEdgeNat x y, true), (vpbRamseyEdgeNat x z, true), (vpbRamseyEdgeNat x w, true),
   (vpbRamseyEdgeNat y z, true), (vpbRamseyEdgeNat y w, true), (vpbRamseyEdgeNat z w, true)]

private def vpbClauseToRaw (c : Clause 36) : List (Nat × Bool) :=
  c.map fun l => (l.1.val, l.2)

private theorem vpbClauseToRaw_inj (c1 c2 : Clause 36) :
    vpbClauseToRaw c1 = vpbClauseToRaw c2 → c1 = c2 := by
  induction c1 generalizing c2 with
  | nil =>
    cases c2 with
    | nil => intro _; rfl
    | cons _ _ => intro h; cases h
  | cons x xs ih =>
    cases c2 with
    | nil => intro h; cases h
    | cons y ys =>
      intro h
      simp only [vpbClauseToRaw, List.map_cons, List.cons.injEq, Prod.mk.injEq] at h
      rcases h with ⟨⟨h1, h2⟩, h3⟩
      have hLit : x = y := by
        cases x; cases y; simp only [Prod.mk.injEq]
        exact ⟨Fin.ext h1, h2⟩
      rw [hLit, ih ys h3]

private theorem vpbMem_of_raw_mem (c : Clause 36) (φ : CNF 36) :
    vpbClauseToRaw c ∈ φ.map vpbClauseToRaw → c ∈ φ := by
  intro h
  rcases List.mem_map.mp h with ⟨c', hc', hEq⟩
  rw [vpbClauseToRaw_inj c c' hEq.symm]
  exact hc'

-- O(84 + 126) linear 1-to-1 structural equality (verifies in <0.05s!)
private def vpbTriRawList : List (List (Nat × Bool)) :=
  (vpbNatRangeFrom 0 9).flatMap fun i =>
    (vpbNatRangeFrom (i + 1) (8 - i)).flatMap fun j =>
      (vpbNatRangeFrom (j + 1) (8 - j)).map fun k =>
        vpbTriClauseFast i j k

private def vpbQuadRawList : List (List (Nat × Bool)) :=
  (vpbNatRangeFrom 0 9).flatMap fun x =>
    (vpbNatRangeFrom (x + 1) (8 - x)).flatMap fun y =>
      (vpbNatRangeFrom (y + 1) (8 - y)).flatMap fun z =>
        (vpbNatRangeFrom (z + 1) (8 - z)).map fun w =>
          vpbQuadClauseFast x y z w

private theorem vpbTriRaw_eq : vpbRamseyK9TriTree.toList.map vpbClauseToRaw = vpbTriRawList := rfl
private theorem vpbQuadRaw_eq : vpbRamseyK9QuadTree.toList.map vpbClauseToRaw = vpbQuadRawList := rfl

private theorem vpbFinRangeFrom_mem (n : Nat) :
    ∀ (s len : Nat) (h : s + len ≤ n) (x : Fin n),
      x ∈ vpbFinRangeFrom n s len h ↔ s ≤ x.val ∧ x.val < s + len
  | _, 0, _, x => by simp [vpbFinRangeFrom]
  | s, len + 1, h, x => by
    unfold vpbFinRangeFrom
    rw [List.mem_cons, vpbFinRangeFrom_mem n (s + 1) len (by omega) x]
    constructor
    · rintro (rfl | ⟨h1, h2⟩)
      · dsimp only; exact ⟨Nat.le_refl _, by omega⟩
      · exact ⟨by omega, by omega⟩
    · rintro ⟨h1, h2⟩
      rcases Decidable.em (x.val = s) with hEq | hEq
      · exact Or.inl (Fin.ext hEq)
      · exact Or.inr ⟨by omega, by omega⟩

private theorem vpbFinList_mem (n : Nat) (x : Fin n) : x ∈ vpbFinList n :=
  (vpbFinRangeFrom_mem n 0 n (by omega) x).mpr ⟨Nat.zero_le _, by omega⟩

private theorem vpbFinRangeFrom_nodup (n : Nat) :
    ∀ (s len : Nat) (h : s + len ≤ n), (vpbFinRangeFrom n s len h).Nodup
  | _, 0, _ => List.nodup_nil
  | s, len + 1, h => by
    unfold vpbFinRangeFrom
    refine List.nodup_cons.mpr ⟨?_, vpbFinRangeFrom_nodup n (s + 1) len (by omega)⟩
    intro hIn
    have := (vpbFinRangeFrom_mem n (s + 1) len (by omega) ⟨s, by omega⟩).mp hIn
    dsimp only at this; omega

private theorem vpbFinList_nodup (n : Nat) : (vpbFinList n).Nodup :=
  vpbFinRangeFrom_nodup n 0 n (by omega)

private theorem vpbNodup_filter {α : Type} (p : α → Bool) :
    ∀ (xs : List α), xs.Nodup → (xs.filter p).Nodup
  | [], _ => List.nodup_nil
  | x :: xs, hNd => by
    rcases List.nodup_cons.mp hNd with ⟨hxNot, hXsNd⟩
    have ih := vpbNodup_filter p xs hXsNd
    simp only [List.filter_cons]
    cases p x with
    | false => exact ih
    | true =>
      exact List.nodup_cons.mpr ⟨fun hIn => hxNot (List.mem_filter.mp hIn).1, ih⟩

private theorem vpbNodup_append {α : Type} :
    ∀ (xs ys : List α), xs.Nodup → ys.Nodup → (∀ x ∈ xs, x ∉ ys) → (xs ++ ys).Nodup
  | [], ys, _, hY, _ => hY
  | x :: xs, ys, hX, hY, hDisj => by
    rcases List.nodup_cons.mp hX with ⟨hxNotXs, hXsNd⟩
    rw [List.cons_append]
    refine List.nodup_cons.mpr ⟨?_, vpbNodup_append xs ys hXsNd hY (fun z hz => hDisj z (List.mem_cons_of_mem _ hz))⟩
    intro hIn
    rcases List.mem_append.mp hIn with h1 | h2
    · exact hxNotXs h1
    · exact hDisj x (List.mem_cons_self _ _) h2

private theorem vpbNodup_getElem_inj {α : Type} :
    ∀ (xs : List α), xs.Nodup →
      ∀ (i j : Nat) (hi : i < xs.length) (hj : j < xs.length),
        xs[i]'hi = xs[j]'hj → i = j
  | [], _, _, _, hi, _, _ => False.elim (Nat.not_lt_zero _ hi)
  | _ :: _, _, 0, 0, _, _, _ => rfl
  | x :: xs, hNd, 0, j + 1, _, hj, hEq => by
    rcases List.nodup_cons.mp hNd with ⟨hxNot, _⟩
    simp only [List.length_cons] at hj
    simp only [List.getElem_cons_zero, List.getElem_cons_succ] at hEq
    exact False.elim (hxNot (hEq ▸ List.getElem_mem (by omega)))
  | x :: xs, hNd, i + 1, 0, hi, _, hEq => by
    rcases List.nodup_cons.mp hNd with ⟨hxNot, _⟩
    simp only [List.length_cons] at hi
    simp only [List.getElem_cons_zero, List.getElem_cons_succ] at hEq
    exact False.elim (hxNot (hEq.symm ▸ List.getElem_mem (by omega)))
  | _ :: xs, hNd, i + 1, j + 1, hi, hj, hEq => by
    rcases List.nodup_cons.mp hNd with ⟨_, hXsNd⟩
    simp only [List.length_cons] at hi hj
    simp only [List.getElem_cons_succ] at hEq
    exact congrArg Nat.succ (vpbNodup_getElem_inj xs hXsNd i j (by omega) (by omega) hEq)

private theorem vpbNaive_tri_sorted (a : Assignment 36) (ha : Satisfies a vpbRamseyK9NaiveCNF)
    (i j k : Fin 9) (h1 : i.val < j.val) (h2 : j.val < k.val) :
    vpbRedEdge a i j = false ∨ vpbRedEdge a i k = false ∨ vpbRedEdge a j k = false := by
  have hMemRaw : vpbTriClauseFast i.val j.val k.val ∈ vpbRamseyK9TriTree.toList.map vpbClauseToRaw := by
    rw [vpbTriRaw_eq]
    unfold vpbTriRawList
    apply List.mem_flatMap.mpr
    refine ⟨i.val, (vpbNatRangeFrom_mem 0 9 i.val).mpr ⟨by omega, i.isLt⟩, ?_⟩
    apply List.mem_flatMap.mpr
    refine ⟨j.val, (vpbNatRangeFrom_mem (i.val + 1) (8 - i.val) j.val).mpr ⟨by omega, by omega⟩, ?_⟩
    apply List.mem_map.mpr
    refine ⟨k.val, (vpbNatRangeFrom_mem (j.val + 1) (8 - j.val) k.val).mpr ⟨by omega, by omega⟩, rfl⟩
  have hMemTri : vpbTriClause i j k (fun e => by cases e; omega) (fun e => by cases e; omega)
      (fun e => by cases e; omega) ∈ vpbRamseyK9TriTree.toList :=
    vpbMem_of_raw_mem _ _ hMemRaw
  have hMem : vpbTriClause i j k (fun e => by cases e; omega) (fun e => by cases e; omega)
      (fun e => by cases e; omega) ∈ vpbRamseyK9NaiveCNF :=
    List.mem_append_left vpbRamseyK9QuadTree.toList hMemTri
  rcases ha _ hMem with ⟨l, hl, hSat⟩
  unfold vpbTriClause at hl
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  rcases hl with rfl | rfl | rfl
  · left; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat
  · right; left; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat
  · right; right; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat

private theorem vpbNaive_no_red_k3 (a : Assignment 36) (ha : Satisfies a vpbRamseyK9NaiveCNF)
    (u v w : Fin 9) (huv : u ≠ v) (huw : u ≠ w) (hvw : v ≠ w) :
    vpbRedEdge a u v = false ∨ vpbRedEdge a u w = false ∨ vpbRedEdge a v w = false := by
  have hne1 : u.val ≠ v.val := fun h => huv (Fin.ext h)
  have hne2 : u.val ≠ w.val := fun h => huw (Fin.ext h)
  have hne3 : v.val ≠ w.val := fun h => hvw (Fin.ext h)
  rcases Nat.lt_or_gt_of_ne hne1 with h1 | h1 <;>
  rcases Nat.lt_or_gt_of_ne hne2 with h2 | h2 <;>
  rcases Nat.lt_or_gt_of_ne hne3 with h3 | h3
  · exact vpbNaive_tri_sorted a ha u v w h1 h3
  · rcases vpbNaive_tri_sorted a ha u w v h2 h3 with h | h | h
    · exact Or.inr (Or.inl h)
    · exact Or.inl h
    · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inr h)
  · exact False.elim (by omega)
  · rcases vpbNaive_tri_sorted a ha w u v h2 h1 with h | h | h
    · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inl h)
    · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inr h)
    · exact Or.inl h
  · rcases vpbNaive_tri_sorted a ha v u w h1 h2 with h | h | h
    · rw [vpbRedEdge_symm] at h; exact Or.inl h
    · exact Or.inr (Or.inr h)
    · exact Or.inr (Or.inl h)
  · exact False.elim (by omega)
  · rcases vpbNaive_tri_sorted a ha v w u h3 h2 with h | h | h
    · exact Or.inr (Or.inr h)
    · rw [vpbRedEdge_symm] at h; exact Or.inl h
    · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inl h)
  · rcases vpbNaive_tri_sorted a ha w v u h3 h1 with h | h | h
    · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inr h)
    · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inl h)
    · rw [vpbRedEdge_symm] at h; exact Or.inl h

private def vpbHasRedIn4 (a : Assignment 36) (x y z w : Fin 9) : Prop :=
  vpbRedEdge a x y = true ∨ vpbRedEdge a x z = true ∨ vpbRedEdge a x w = true ∨
  vpbRedEdge a y z = true ∨ vpbRedEdge a y w = true ∨ vpbRedEdge a z w = true

private theorem vpbHasRedIn4_swap12 (a : Assignment 36) (x y z w : Fin 9) :
    vpbHasRedIn4 a x y z w → vpbHasRedIn4 a y x z w := by
  unfold vpbHasRedIn4
  rintro (h | h | h | h | h | h)
  · rw [vpbRedEdge_symm] at h; exact Or.inl h
  · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr (Or.inl h))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))

private theorem vpbHasRedIn4_swap23 (a : Assignment 36) (x y z w : Fin 9) :
    vpbHasRedIn4 a x y z w → vpbHasRedIn4 a x z y w := by
  unfold vpbHasRedIn4
  rintro (h | h | h | h | h | h)
  · exact Or.inr (Or.inl h)
  · exact Or.inl h
  · exact Or.inr (Or.inr (Or.inl h))
  · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inr (Or.inr (Or.inl h)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))

private theorem vpbHasRedIn4_swap34 (a : Assignment 36) (x y z w : Fin 9) :
    vpbHasRedIn4 a x y z w → vpbHasRedIn4 a x y w z := by
  unfold vpbHasRedIn4
  rintro (h | h | h | h | h | h)
  · exact Or.inl h
  · exact Or.inr (Or.inr (Or.inl h))
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))
  · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
  · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))

private theorem vpbNaive_quad_sorted (a : Assignment 36) (ha : Satisfies a vpbRamseyK9NaiveCNF)
    (x y z w : Fin 9) (h1 : x.val < y.val) (h2 : y.val < z.val) (h3 : z.val < w.val) :
    vpbHasRedIn4 a x y z w := by
  have hMemRaw : vpbQuadClauseFast x.val y.val z.val w.val ∈ vpbRamseyK9QuadTree.toList.map vpbClauseToRaw := by
    rw [vpbQuadRaw_eq]
    unfold vpbQuadRawList
    apply List.mem_flatMap.mpr
    refine ⟨x.val, (vpbNatRangeFrom_mem 0 9 x.val).mpr ⟨by omega, x.isLt⟩, ?_⟩
    apply List.mem_flatMap.mpr
    refine ⟨y.val, (vpbNatRangeFrom_mem (x.val + 1) (8 - x.val) y.val).mpr ⟨by omega, by omega⟩, ?_⟩
    apply List.mem_flatMap.mpr
    refine ⟨z.val, (vpbNatRangeFrom_mem (y.val + 1) (8 - y.val) z.val).mpr ⟨by omega, by omega⟩, ?_⟩
    apply List.mem_map.mpr
    refine ⟨w.val, (vpbNatRangeFrom_mem (z.val + 1) (8 - z.val) w.val).mpr ⟨by omega, by omega⟩, rfl⟩
  have hMemQ : vpbQuadClause x y z w
      (fun e => by cases e; omega) (fun e => by cases e; omega) (fun e => by cases e; omega)
      (fun e => by cases e; omega) (fun e => by cases e; omega) (fun e => by cases e; omega) ∈
      vpbRamseyK9QuadTree.toList :=
    vpbMem_of_raw_mem _ _ hMemRaw
  have hMem : vpbQuadClause x y z w
      (fun e => by cases e; omega) (fun e => by cases e; omega) (fun e => by cases e; omega)
      (fun e => by cases e; omega) (fun e => by cases e; omega) (fun e => by cases e; omega) ∈
      vpbRamseyK9NaiveCNF :=
    List.mem_append_right vpbRamseyK9TriTree.toList hMemQ
  rcases ha _ hMem with ⟨l, hl, hSat⟩
  unfold vpbQuadClause at hl
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
  unfold vpbHasRedIn4
  rcases hl with rfl | rfl | rfl | rfl | rfl | rfl
  · left; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat
  · right; left; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat
  · right; right; left; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat
  · right; right; right; left; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat
  · right; right; right; right; left; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat
  · right; right; right; right; right; unfold vpbRedEdge; rw [dif_neg (fun e => by cases e; omega)]; exact hSat

private theorem vpbNaive_no_blue_k4 (a : Assignment 36) (ha : Satisfies a vpbRamseyK9NaiveCNF)
    (x y z w : Fin 9)
    (h1 : x ≠ y) (h2 : x ≠ z) (h3 : x ≠ w) (h4 : y ≠ z) (h5 : y ≠ w) (h6 : z ≠ w) :
    vpbHasRedIn4 a x y z w := by
  suffices s1 : ∀ (a1 a2 a3 a4 : Fin 9), a1.val < a2.val →
      a1 ≠ a3 → a1 ≠ a4 → a2 ≠ a3 → a2 ≠ a4 → a3 ≠ a4 → vpbHasRedIn4 a a1 a2 a3 a4 by
    have hxy : x.val ≠ y.val := fun e => h1 (Fin.ext e)
    rcases Nat.lt_or_gt_of_ne hxy with hlt | hgt
    · exact s1 x y z w hlt h2 h3 h4 h5 h6
    · exact vpbHasRedIn4_swap12 a y x z w (s1 y x z w hgt h4 h5 h2 h3 h6)
  intro a1 a2 a3 a4 h12 h13 h14 h23 h24 h34
  suffices s2 : ∀ (b1 b2 b3 b4 : Fin 9), b1.val < b2.val → b3.val < b4.val →
      b1 ≠ b3 → b1 ≠ b4 → b2 ≠ b3 → b2 ≠ b4 → vpbHasRedIn4 a b1 b2 b3 b4 by
    have h34v : a3.val ≠ a4.val := fun e => h34 (Fin.ext e)
    rcases Nat.lt_or_gt_of_ne h34v with hlt | hgt
    · exact s2 a1 a2 a3 a4 h12 hlt h13 h14 h23 h24
    · exact vpbHasRedIn4_swap34 a a1 a2 a4 a3 (s2 a1 a2 a4 a3 h12 hgt h14 h13 h24 h23)
  intro b1 b2 b3 b4 h12 h34 h13 h14 h23 h24
  suffices s3 : ∀ (c1 c2 c3 c4 : Fin 9), c1.val < c2.val → c1.val < c3.val → c3.val < c4.val →
      c2 ≠ c3 → c2 ≠ c4 → vpbHasRedIn4 a c1 c2 c3 c4 by
    have h13v : b1.val ≠ b3.val := fun e => h13 (Fin.ext e)
    rcases Nat.lt_or_gt_of_ne h13v with hlt | hgt
    · exact s3 b1 b2 b3 b4 h12 hlt h34 h23 h24
    · have hRes := s3 b3 b4 b1 b2 h34 hgt h12 h14.symm h24.symm
      unfold vpbHasRedIn4 at hRes ⊢
      rcases hRes with h | h | h | h | h | h
      · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))
      · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inl h)
      · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inr (Or.inr (Or.inl h)))
      · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inr (Or.inl h))
      · rw [vpbRedEdge_symm] at h; exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))
      · exact Or.inl h
  intro c1 c2 c3 c4 h12 h13 h34 h23 h24
  have h23v : c2.val ≠ c3.val := fun e => h23 (Fin.ext e)
  rcases Nat.lt_or_gt_of_ne h23v with hlt23 | hgt23
  · exact vpbNaive_quad_sorted a ha c1 c2 c3 c4 h12 hlt23 h34
  · have h24v : c2.val ≠ c4.val := fun e => h24 (Fin.ext e)
    rcases Nat.lt_or_gt_of_ne h24v with hlt24 | hgt24
    · exact vpbHasRedIn4_swap23 a c1 c3 c2 c4 (vpbNaive_quad_sorted a ha c1 c3 c2 c4 h13 hgt23 hlt24)
    · exact vpbHasRedIn4_swap23 a c1 c3 c2 c4
        (vpbHasRedIn4_swap34 a c1 c3 c4 c2 (vpbNaive_quad_sorted a ha c1 c3 c4 c2 h13 h34 hgt24))

private theorem vpbNaive_pullback (a : Assignment 36) (ha : Satisfies a vpbRamseyK9NaiveCNF)
    (π : Fin 9 → Fin 9) (hInj : ∀ u v : Fin 9, π u = π v → u = v) :
    let a' : Assignment 36 := fun e => vpbRedEdge a (π (vpbRamseyEndpoints e).1) (π (vpbRamseyEndpoints e).2)
    Satisfies a' vpbRamseyK9NaiveCNF := by
  intro a'
  have hEdge : ∀ (u v : Fin 9) (h : u ≠ v), a' (vpbRamseyEdgeFin u v h) = vpbRedEdge a (π u) (π v) := by
    intro u v h
    dsimp only [a']
    rcases vpbRamseyEndpoints_inv u v h with hUV | hVU
    · rw [hUV]
    · rw [hVU]; exact vpbRedEdge_symm a (π v) (π u)
  intro c hc
  rcases List.mem_append.mp hc with hTri | hQuad
  · have hRaw : vpbClauseToRaw c ∈ vpbTriRawList := by
      rw [← vpbTriRaw_eq]; exact List.mem_map_of_mem vpbClauseToRaw hTri
    unfold vpbTriRawList at hRaw
    rcases List.mem_flatMap.mp hRaw with ⟨i, hiM, h1⟩
    rcases List.mem_flatMap.mp h1 with ⟨j, hjM, h2⟩
    rcases List.mem_map.mp h2 with ⟨k, hkM, hEqRaw⟩
    have hiR := (vpbNatRangeFrom_mem 0 9 i).mp hiM
    have hjR := (vpbNatRangeFrom_mem (i + 1) (8 - i) j).mp hjM
    have hkR := (vpbNatRangeFrom_mem (j + 1) (8 - j) k).mp hkM
    let fi : Fin 9 := ⟨i, by omega⟩
    let fj : Fin 9 := ⟨j, by omega⟩
    let fk : Fin 9 := ⟨k, by omega⟩
    have hij : fi ≠ fj := fun e => by have := congrArg Fin.val e; dsimp only [fi, fj] at this; omega
    have hik : fi ≠ fk := fun e => by have := congrArg Fin.val e; dsimp only [fi, fk] at this; omega
    have hjk : fj ≠ fk := fun e => by have := congrArg Fin.val e; dsimp only [fj, fk] at this; omega
    have hcEq : c = vpbTriClause fi fj fk hij hik hjk := vpbClauseToRaw_inj c _ hEqRaw.symm
    rw [hcEq]
    rcases vpbNaive_no_red_k3 a ha (π fi) (π fj) (π fk)
      (fun e => hij (hInj _ _ e)) (fun e => hik (hInj _ _ e)) (fun e => hjk (hInj _ _ e))
      with h | h | h
    · exact ⟨(vpbRamseyEdgeFin fi fj hij, false), List.mem_cons_self _ _, by rw [hEdge]; exact h⟩
    · exact ⟨(vpbRamseyEdgeFin fi fk hik, false), List.mem_cons_of_mem _ (List.mem_cons_self _ _), by rw [hEdge]; exact h⟩
    · exact ⟨(vpbRamseyEdgeFin fj fk hjk, false), List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self _ _)), by rw [hEdge]; exact h⟩
  · have hRaw : vpbClauseToRaw c ∈ vpbQuadRawList := by
      rw [← vpbQuadRaw_eq]; exact List.mem_map_of_mem vpbClauseToRaw hQuad
    unfold vpbQuadRawList at hRaw
    rcases List.mem_flatMap.mp hRaw with ⟨x, hxM, h1⟩
    rcases List.mem_flatMap.mp h1 with ⟨y, hyM, h2⟩
    rcases List.mem_flatMap.mp h2 with ⟨z, hzM, h3⟩
    rcases List.mem_map.mp h3 with ⟨w, hwM, hEqRaw⟩
    have hxR := (vpbNatRangeFrom_mem 0 9 x).mp hxM
    have hyR := (vpbNatRangeFrom_mem (x + 1) (8 - x) y).mp hyM
    have hzR := (vpbNatRangeFrom_mem (y + 1) (8 - y) z).mp hzM
    have hwR := (vpbNatRangeFrom_mem (z + 1) (8 - z) w).mp hwM
    let fx : Fin 9 := ⟨x, by omega⟩
    let fy : Fin 9 := ⟨y, by omega⟩
    let fz : Fin 9 := ⟨z, by omega⟩
    let fw : Fin 9 := ⟨w, by omega⟩
    have hxy : fx ≠ fy := fun e => by have := congrArg Fin.val e; dsimp only [fx, fy] at this; omega
    have hxz : fx ≠ fz := fun e => by have := congrArg Fin.val e; dsimp only [fx, fz] at this; omega
    have hxw : fx ≠ fw := fun e => by have := congrArg Fin.val e; dsimp only [fx, fw] at this; omega
    have hyz : fy ≠ fz := fun e => by have := congrArg Fin.val e; dsimp only [fy, fz] at this; omega
    have hyw : fy ≠ fw := fun e => by have := congrArg Fin.val e; dsimp only [fy, fw] at this; omega
    have hzw : fz ≠ fw := fun e => by have := congrArg Fin.val e; dsimp only [fz, fw] at this; omega
    have hcEq : c = vpbQuadClause fx fy fz fw hxy hxz hxw hyz hyw hzw := vpbClauseToRaw_inj c _ hEqRaw.symm
    rw [hcEq]
    rcases vpbNaive_no_blue_k4 a ha (π fx) (π fy) (π fz) (π fw)
      (fun e => hxy (hInj _ _ e)) (fun e => hxz (hInj _ _ e)) (fun e => hxw (hInj _ _ e))
      (fun e => hyz (hInj _ _ e)) (fun e => hyw (hInj _ _ e)) (fun e => hzw (hInj _ _ e))
      with h | h | h | h | h | h
    · exact ⟨(vpbRamseyEdgeFin fx fy hxy, true), by simp [vpbQuadClause], by rw [hEdge]; exact h⟩
    · exact ⟨(vpbRamseyEdgeFin fx fz hxz, true), by simp [vpbQuadClause], by rw [hEdge]; exact h⟩
    · exact ⟨(vpbRamseyEdgeFin fx fw hxw, true), by simp [vpbQuadClause], by rw [hEdge]; exact h⟩
    · exact ⟨(vpbRamseyEdgeFin fy fz hyz, true), by simp [vpbQuadClause], by rw [hEdge]; exact h⟩
    · exact ⟨(vpbRamseyEdgeFin fy fw hyw, true), by simp [vpbQuadClause], by rw [hEdge]; exact h⟩
    · exact ⟨(vpbRamseyEdgeFin fz fw hzw, true), by simp [vpbQuadClause], by rw [hEdge]; exact h⟩

private def vpbRedNeighbors (a : Assignment 36) (v : Fin 9) : List (Fin 9) :=
  (vpbFinList 9).filter (fun u => vpbRedEdge a v u)

private def vpbBlueNeighbors (a : Assignment 36) (v : Fin 9) : List (Fin 9) :=
  (vpbFinList 9).filter (fun u => !(u == v) && !(vpbRedEdge a v u))

private theorem vpbFilter_split_len {α : Type} (p : α → Bool) :
    ∀ (xs : List α), (xs.filter p).length + (xs.filter (fun x => !p x)).length = xs.length
  | [] => rfl
  | x :: xs => by
    have ih := vpbFilter_split_len p xs
    simp only [List.filter_cons]
    cases p x <;> simp only [Bool.not_false, Bool.not_true, Bool.false_eq_true, ite_true, ite_false, List.length_cons] <;> omega

private theorem vpbRedBlue_len (a : Assignment 36) (v : Fin 9) :
    (vpbRedNeighbors a v).length + (vpbBlueNeighbors a v).length = 8 := by
  have h1 : vpbRedNeighbors a v = ((vpbFinList 9).filter (fun u => !(u == v))).filter (fun u => vpbRedEdge a v u) := by
    unfold vpbRedNeighbors
    rw [List.filter_filter]
    congr 1; funext u
    rcases Decidable.em (u = v) with hEq | hEq
    · subst hEq; simp [vpbRedEdge_irrefl]
    · have hBeq : (u == v) = false := by
        cases hb : (u == v)
        · rfl
        · exact False.elim (hEq (eq_of_beq hb))
      simp [hBeq]
  have h2 : vpbBlueNeighbors a v = ((vpbFinList 9).filter (fun u => !(u == v))).filter (fun u => !(vpbRedEdge a v u)) := by
    unfold vpbBlueNeighbors
    rw [List.filter_filter]
    congr 1; funext u
    exact Bool.and_comm _ _
  rw [h1, h2, vpbFilter_split_len]
  have hNonV : ∀ (v : Fin 9), ((vpbFinList 9).filter (fun u => !(u == v))).length = 8 := by
    decide
  exact hNonV v

private theorem vpbRedDeg_le_3 (a : Assignment 36) (ha : Satisfies a vpbRamseyK9NaiveCNF) (v : Fin 9) :
    (vpbRedNeighbors a v).length ≤ 3 := by
  have hNd : (vpbRedNeighbors a v).Nodup := vpbNodup_filter _ _ (vpbFinList_nodup 9)
  have hMem : ∀ u ∈ vpbRedNeighbors a v, vpbRedEdge a v u = true ∧ u ≠ v := by
    intro u hu
    unfold vpbRedNeighbors at hu
    have hR := (List.mem_filter.mp hu).2
    refine ⟨hR, ?_⟩
    intro hEq; subst hEq; rw [vpbRedEdge_irrefl] at hR; cases hR
  match hL : vpbRedNeighbors a v with
  | [] => simp
  | [_] => simp
  | [_, _] => simp
  | [_, _, _] => simp
  | x1 :: x2 :: x3 :: x4 :: rest =>
    rw [hL] at hNd hMem
    have hx1 := hMem x1 (by simp)
    have hx2 := hMem x2 (by simp)
    have hx3 := hMem x3 (by simp)
    have hx4 := hMem x4 (by simp)
    simp only [List.nodup_cons, List.mem_cons, not_or] at hNd
    rcases hNd with ⟨⟨h12, h13, h14, _⟩, ⟨h23, h24, _⟩, ⟨h34, _⟩, _⟩
    have hNoRed : ∀ p q : Fin 9, p ≠ q → vpbRedEdge a v p = true → vpbRedEdge a v q = true →
        p ≠ v → q ≠ v → vpbRedEdge a p q = false := by
      intro p q hpq hp hq hpv hqv
      rcases vpbNaive_no_red_k3 a ha v p q hpv.symm hqv.symm hpq with h | h | h
      · rw [hp] at h; cases h
      · rw [hq] at h; cases h
      · exact h
    rcases vpbNaive_no_blue_k4 a ha x1 x2 x3 x4 h12 h13 h14 h23 h24 h34 with h | h | h | h | h | h
    · rw [hNoRed x1 x2 h12 hx1.1 hx2.1 hx1.2 hx2.2] at h; cases h
    · rw [hNoRed x1 x3 h13 hx1.1 hx3.1 hx1.2 hx3.2] at h; cases h
    · rw [hNoRed x1 x4 h14 hx1.1 hx4.1 hx1.2 hx4.2] at h; cases h
    · rw [hNoRed x2 x3 h23 hx2.1 hx3.1 hx2.2 hx3.2] at h; cases h
    · rw [hNoRed x2 x4 h24 hx2.1 hx4.1 hx2.2 hx4.2] at h; cases h
    · rw [hNoRed x3 x4 h34 hx3.1 hx4.1 hx3.2 hx4.2] at h; cases h

private theorem vpbBlue6CNF_split :
    vpbRamseyK9Blue6CNF =
      (vpbRamseyK9NaiveCNF ++ vpbRamseyK9SymOnlyTree.toList) ++ [[(⟨2, by omega⟩, false)]] := rfl

private def vpbPermAt (v : Fin 9) (L : List (Fin 9)) (hLen : L.length = 8) (k : Fin 9) : Fin 9 :=
  if hk : k.val = 0 then v else L[k.val - 1]'(by rw [hLen]; omega)

private def vpbPullbackAsgn (a : Assignment 36) (π : Fin 9 → Fin 9) : Assignment 36 :=
  fun e => vpbRedEdge a (π (vpbRamseyEndpoints e).1) (π (vpbRamseyEndpoints e).2)

private theorem vpbPullbackAsgn_edge (a : Assignment 36) (π : Fin 9 → Fin 9)
    (u w : Fin 9) (h : u ≠ w) :
    vpbPullbackAsgn a π (vpbRamseyEdgeFin u w h) = vpbRedEdge a (π u) (π w) := by
  unfold vpbPullbackAsgn
  rcases vpbRamseyEndpoints_inv u w h with hUW | hWU
  · rw [hUW]
  · rw [hWU]; exact vpbRedEdge_symm a (π w) (π u)

private theorem vpbEdge0_eq (m : Nat) (hm : m < 8) :
    (⟨m, by omega⟩ : Fin 36) = vpbRamseyEdgeFin ⟨0, by omega⟩ ⟨m + 1, by omega⟩
      (fun e => by have := congrArg Fin.val e; dsimp only at this; omega) := by
  apply Fin.ext
  unfold vpbRamseyEdgeFin vpbRamseyEdgeNat
  simp

private theorem vpbSymOnly_clauses :
    vpbRamseyK9SymOnlyTree.toList =
      [[(⟨1, by omega⟩, false), (⟨0, by omega⟩, true)],
       [(⟨2, by omega⟩, false), (⟨1, by omega⟩, true)],
       [(⟨3, by omega⟩, false), (⟨2, by omega⟩, true)],
       [(⟨4, by omega⟩, false), (⟨3, by omega⟩, true)],
       [(⟨5, by omega⟩, false), (⟨4, by omega⟩, true)],
       [(⟨6, by omega⟩, false), (⟨5, by omega⟩, true)],
       [(⟨7, by omega⟩, false), (⟨6, by omega⟩, true)]] := rfl

private theorem vpbRedDeg_ge_3_aux (a : Assignment 36) (ha : Satisfies a vpbRamseyK9NaiveCNF)
    (v : Fin 9) (L : List (Fin 9)) (rLen : Nat)
    (hLen : L.length = 8)
    (hNodupL : L.Nodup)
    (hNotV : ∀ u ∈ L, u ≠ v)
    (hAtRed : ∀ (idx : Nat) (hIdx : idx < L.length), vpbRedEdge a v (L[idx]'hIdx) = true ↔ idx < rLen)
    (hLt3 : ¬ (3 ≤ rLen)) : False := by
  have hPi0 : vpbPermAt v L hLen ⟨0, by omega⟩ = v := by
    unfold vpbPermAt; exact dif_pos rfl
  have hPiSucc : ∀ (m : Nat) (hm : m + 1 < 9),
      vpbPermAt v L hLen ⟨m + 1, hm⟩ = L[m]'(by rw [hLen]; omega) := by
    intro m hm
    unfold vpbPermAt
    rw [dif_neg (Nat.succ_ne_zero m)]
    rfl
  have hInj : ∀ i j : Fin 9, vpbPermAt v L hLen i = vpbPermAt v L hLen j → i = j := by
    intro i j hEq
    unfold vpbPermAt at hEq
    rcases Decidable.em (i.val = 0) with hi | hi <;> rcases Decidable.em (j.val = 0) with hj | hj
    · exact Fin.ext (by omega)
    · rw [dif_pos hi, dif_neg hj] at hEq
      exact False.elim (hNotV _ (List.getElem_mem _) hEq.symm)
    · rw [dif_neg hi, dif_pos hj] at hEq
      exact False.elim (hNotV _ (List.getElem_mem _) hEq)
    · rw [dif_neg hi, dif_neg hj] at hEq
      have hIdx := vpbNodup_getElem_inj L hNodupL (i.val - 1) (j.val - 1)
        (by rw [hLen]; omega) (by rw [hLen]; omega) hEq
      exact Fin.ext (by omega)
  have hSatNaive : Satisfies (vpbPullbackAsgn a (vpbPermAt v L hLen)) vpbRamseyK9NaiveCNF :=
    vpbNaive_pullback a ha (vpbPermAt v L hLen) hInj
  have hEdge0 : ∀ (m : Nat) (hm : m < 8),
      vpbPullbackAsgn a (vpbPermAt v L hLen) ⟨m, by omega⟩ = vpbRedEdge a v (L[m]'(by rw [hLen]; omega)) := by
    intro m hm
    rw [vpbEdge0_eq m hm, vpbPullbackAsgn_edge, hPi0, hPiSucc m (by omega)]
  have hSatBlue6 : Satisfies (vpbPullbackAsgn a (vpbPermAt v L hLen)) vpbRamseyK9Blue6CNF := by
    intro c hc
    rw [vpbBlue6CNF_split] at hc
    rcases List.mem_append.mp hc with hSym | hUnit
    · rcases List.mem_append.mp hSym with hN | hS
      · exact hSatNaive c hN
      · have hSym7 : ∀ (k : Nat) (hk : k < 7),
            SatisfiesClause (vpbPullbackAsgn a (vpbPermAt v L hLen))
              [(⟨k + 1, by omega⟩, false), (⟨k, by omega⟩, true)] := by
          intro k hk
          cases hVal2 : vpbPullbackAsgn a (vpbPermAt v L hLen) ⟨k + 1, by omega⟩ with
          | false => exact ⟨(⟨k + 1, by omega⟩, false), List.mem_cons_self _ _, hVal2⟩
          | true =>
            rw [hEdge0 (k + 1) (by omega)] at hVal2
            have hk1Lt : k + 1 < rLen := (hAtRed (k + 1) (by rw [hLen]; omega)).mp hVal2
            have hVal1 : vpbRedEdge a v (L[k]'(by rw [hLen]; omega)) = true :=
              (hAtRed k (by rw [hLen]; omega)).mpr (by omega)
            refine ⟨(⟨k, by omega⟩, true), List.mem_cons_of_mem _ (List.mem_cons_self _ _), ?_⟩
            rw [hEdge0 k (by omega)]
            exact hVal1
        rw [vpbSymOnly_clauses] at hS
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hS
        rcases hS with rfl | rfl | rfl | rfl | rfl | rfl | rfl
        · exact hSym7 0 (by omega)
        · exact hSym7 1 (by omega)
        · exact hSym7 2 (by omega)
        · exact hSym7 3 (by omega)
        · exact hSym7 4 (by omega)
        · exact hSym7 5 (by omega)
        · exact hSym7 6 (by omega)
    · simp only [List.mem_singleton] at hUnit
      subst hUnit
      refine ⟨(⟨2, by omega⟩, false), List.mem_cons_self _ _, ?_⟩
      rw [hEdge0 2 (by omega)]
      cases hT : vpbRedEdge a v (L[2]'(by rw [hLen]; omega)) with
      | false => rfl
      | true =>
        have hLt := (hAtRed 2 (by rw [hLen]; omega)).mp hT
        exact False.elim (by omega)
  exact ramsey_k9_blue6_lrat_unsat ⟨vpbPullbackAsgn a (vpbPermAt v L hLen), hSatBlue6⟩

private theorem vpbRedDeg_ge_3 (a : Assignment 36) (ha : Satisfies a vpbRamseyK9NaiveCNF) (v : Fin 9) :
    3 ≤ (vpbRedNeighbors a v).length := by
  rcases Decidable.em (3 ≤ (vpbRedNeighbors a v).length) with hGe | hGe
  · exact hGe
  · exfalso
    let reds := vpbRedNeighbors a v
    let blues := vpbBlueNeighbors a v
    have hLen : (reds ++ blues).length = 8 := by
      rw [List.length_append]; exact vpbRedBlue_len a v
    have hNodupL : (reds ++ blues).Nodup := by
      apply vpbNodup_append reds blues (vpbNodup_filter _ _ (vpbFinList_nodup 9))
        (vpbNodup_filter _ _ (vpbFinList_nodup 9))
      intro x hxR hxB
      have hT : vpbRedEdge a v x = true := (List.mem_filter.mp hxR).2
      have hF : (!(x == v) && !(vpbRedEdge a v x)) = true := (List.mem_filter.mp hxB).2
      rw [hT] at hF; simp at hF
    have hNotV : ∀ u ∈ reds ++ blues, u ≠ v := by
      intro u hu hEq; subst hEq
      rcases List.mem_append.mp hu with hR | hB
      · have hT := (List.mem_filter.mp hR).2; rw [vpbRedEdge_irrefl] at hT; cases hT
      · have hF := (List.mem_filter.mp hB).2; simp at hF
    have hAtRed : ∀ (idx : Nat) (hIdx : idx < (reds ++ blues).length),
        vpbRedEdge a v ((reds ++ blues)[idx]'hIdx) = true ↔ idx < reds.length := by
      intro idx hIdx
      rcases Decidable.em (idx < reds.length) with hLt | hLt
      · have hGet : (reds ++ blues)[idx]'hIdx = reds[idx]'hLt := List.getElem_append_left hLt
        rw [hGet]
        have hIn : reds[idx]'hLt ∈ reds := List.getElem_mem hLt
        have hT := (List.mem_filter.mp hIn).2
        simp [hT, hLt]
      · have hGeR : reds.length ≤ idx := by omega
        have hSub : idx - reds.length < blues.length := by
          rw [List.length_append] at hIdx; omega
        have hGet : (reds ++ blues)[idx]'hIdx = blues[idx - reds.length]'hSub := List.getElem_append_right hGeR
        rw [hGet]
        have hIn : blues[idx - reds.length]'hSub ∈ blues := List.getElem_mem hSub
        have hF := (List.mem_filter.mp hIn).2
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hF
        simp [hF.2, hLt]
    exact vpbRedDeg_ge_3_aux a ha v (reds ++ blues) reds.length hLen hNodupL hNotV hAtRed hGe

/-! #### General Constructive Handshaking Lemma (Instant `O(n)` Induction!) -/

private def vpbBoolToNat : Bool → Nat
  | true => 1
  | false => 0

private def vpbRowSum (R : Nat → Nat → Bool) (u : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => vpbRowSum R u k + vpbBoolToNat (R u k)

private def vpbColSum (R : Nat → Nat → Bool) (v : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => vpbColSum R v k + vpbBoolToNat (R k v)

private def vpbMatSum (R : Nat → Nat → Bool) : Nat → Nat → Nat
  | 0, _ => 0
  | m + 1, k => vpbMatSum R m k + vpbRowSum R m k

private theorem vpbRowCol_eq (R : Nat → Nat → Bool)
    (hSym : ∀ u v : Nat, R u v = R v u) (x : Nat) :
    ∀ k : Nat, vpbRowSum R x k = vpbColSum R x k
  | 0 => rfl
  | k + 1 => by
    simp only [vpbRowSum, vpbColSum, vpbRowCol_eq R hSym x k, hSym x k]

private theorem vpbMatSum_succ_right (R : Nat → Nat → Bool) :
    ∀ (m k : Nat), vpbMatSum R m (k + 1) = vpbMatSum R m k + vpbColSum R k m
  | 0, _ => rfl
  | m + 1, k => by
    simp only [vpbMatSum, vpbRowSum, vpbColSum, vpbMatSum_succ_right R m k]
    omega

private theorem vpbHandshake_even (R : Nat → Nat → Bool)
    (hSym : ∀ u v : Nat, R u v = R v u)
    (hIrr : ∀ v : Nat, R v v = false) :
    ∀ n : Nat, ∃ E : Nat, vpbMatSum R n n = 2 * E
  | 0 => ⟨0, rfl⟩
  | n + 1 => by
    rcases vpbHandshake_even R hSym hIrr n with ⟨E, hE⟩
    refine ⟨E + vpbRowSum R n n, ?_⟩
    simp only [vpbMatSum, vpbRowSum, hIrr n, vpbBoolToNat, vpbMatSum_succ_right R n n]
    rw [← vpbRowCol_eq R hSym n n, hE]
    omega

private def vpbRedAdj (a : Assignment 36) (x y : Nat) : Bool :=
  if hx : x < 9 then if hy : y < 9 then vpbRedEdge a ⟨x, hx⟩ ⟨y, hy⟩ else false else false

private theorem vpbFilter_finRange_eq_rowSum (a : Assignment 36) (v : Fin 9) :
    ((vpbFinList 9).filter (fun u => vpbRedEdge a v u)).length = vpbRowSum (vpbRedAdj a) v.val 9 := by
  have aux : ∀ (k : Nat) (hk : k ≤ 9),
      ((vpbFinRangeFrom 9 0 k (by omega)).filter (fun u => vpbRedEdge a v u)).length =
      vpbRowSum (vpbRedAdj a) v.val k := by
    intro k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
      intro hk
      have hkLt : k < 9 := by omega
      have hSplit : vpbFinRangeFrom 9 0 (k + 1) (by omega) =
          vpbFinRangeFrom 9 0 k (by omega) ++ [⟨k, hkLt⟩] := by
        have gen : ∀ (s len : Nat) (h : s + (len + 1) ≤ 9),
            vpbFinRangeFrom 9 s (len + 1) h =
            vpbFinRangeFrom 9 s len (by omega) ++ [⟨s + len, by omega⟩] := by
          intro s len
          induction len generalizing s with
          | zero => intro _; rfl
          | succ len ihL =>
            intro h
            unfold vpbFinRangeFrom
            rw [ihL (s + 1) (by omega), List.cons_append]
            have hAdd : s + 1 + len = s + (len + 1) := by omega
            simp [hAdd]
        simpa using gen 0 k (by omega)
      rw [hSplit, List.filter_append, List.length_append, ih (by omega)]
      simp only [vpbRowSum, vpbRedAdj, dif_pos v.isLt, dif_pos hkLt, List.filter_cons, List.filter_nil]
      cases vpbRedEdge a v ⟨k, hkLt⟩ <;> rfl
  exact aux 9 (Nat.le_refl 9)

/-- H-390 (Unconditional Full `K_9` Ramsey `R(3, 4) ≤ 9` Theorem):
    Live pure-kernel Lean 4.14.0 certification that the FULL un-broken `K_9` Ramsey `R(3, 4)`
    CNF (36 edge vars, 210 clauses: 84 red `K_3` + 126 blue `K_4`) is UNSAT!
    Combines our live 21-add C99 LRAT kernel proof (`ramsey_k9_blue6_lrat_unsat`) with
    constructive `S_9` vertex symmetry and the Handshaking Lemma (`9 × 3 = 27 ≠ 2E`). -/
theorem ramsey_k9_r34_lrat_unsat : ¬ Satisfiable vpbRamseyK9NaiveCNF := by
  rintro ⟨a, ha⟩
  have hSym : ∀ u v : Nat, vpbRedAdj a u v = vpbRedAdj a v u := by
    intro u v
    unfold vpbRedAdj
    rcases Decidable.em (u < 9) with hu | hu <;> rcases Decidable.em (v < 9) with hv | hv
    · simp only [dif_pos hu, dif_pos hv]; exact vpbRedEdge_symm a ⟨u, hu⟩ ⟨v, hv⟩
    · simp only [dif_pos hu, dif_neg hv]
    · simp only [dif_neg hu, dif_pos hv]
    · simp only [dif_neg hu, dif_neg hv]
  have hIrr : ∀ v : Nat, vpbRedAdj a v v = false := by
    intro v
    unfold vpbRedAdj
    rcases Decidable.em (v < 9) with hv | hv
    · simp only [dif_pos hv]; exact vpbRedEdge_irrefl a ⟨v, hv⟩
    · simp only [dif_neg hv]
  have hRow3 : ∀ (m : Nat) (hm : m < 9), vpbRowSum (vpbRedAdj a) m 9 = 3 := by
    intro m hm
    have hDeg3 : (vpbRedNeighbors a ⟨m, hm⟩).length = 3 :=
      Nat.le_antisymm (vpbRedDeg_le_3 a ha ⟨m, hm⟩) (vpbRedDeg_ge_3 a ha ⟨m, hm⟩)
    have hEq := vpbFilter_finRange_eq_rowSum a ⟨m, hm⟩
    unfold vpbRedNeighbors at hDeg3
    rw [← hEq]; exact hDeg3
  have hSum27 : vpbMatSum (vpbRedAdj a) 9 9 = 27 := by
    have aux : ∀ (m : Nat) (hm : m ≤ 9), vpbMatSum (vpbRedAdj a) m 9 = 3 * m := by
      intro m
      induction m with
      | zero => intro _; rfl
      | succ m ih =>
        intro hm
        unfold vpbMatSum
        rw [ih (by omega), hRow3 m (by omega)]
        omega
    exact aux 9 (Nat.le_refl 9)
  rcases vpbHandshake_even (vpbRedAdj a) hSym hIrr 9 with ⟨E, hEven⟩
  omega

end PnpLab
