/-
  PnpLab.KarchmerWigderson — Constructive Karchmer-Wigderson Games, Formula Depth,
  Khrapchenko Lower Bound, and F_2 Monotone Span Programs in Lean 4.14.0

  Pure constructive Init + PnpLab.Basic (zero Mathlib, zero sorry, zero admit,
  zero native_decide, zero Classical.choice, zero custom axioms).
  All declarations (public and private) carry the unique `c7kw_` / `C7KW` prefix.
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Constructive Assignment Enumeration, Witness Search & Monotone Formulas -/

/-- Pointwise partial order `x ≤ y` on Boolean assignments `Fin n → Bool`. -/
def c7kw_le {n : Nat} (x y : Assignment n) : Prop :=
  ∀ i : Fin n, x i = true → y i = true

/-- Prepend bit `b` at index `0` of an `n`-variable assignment. -/
def c7kw_extend (b : Bool) {n : Nat} (a : Assignment n) : Assignment (n + 1) :=
  fun i => Fin.cases b a i

/-- Canonical exhaustive enumeration of `{0,1}^n` (`2^n` assignments). -/
def c7kw_all_assigns : (n : Nat) → List (Assignment n)
  | 0 => [fun i => Fin.elim0 i]
  | n + 1 =>
    (c7kw_all_assigns n).map (c7kw_extend false) ++
    (c7kw_all_assigns n).map (c7kw_extend true)

/-- Elementary computable witness search avoiding `Classical.choice`. -/
def c7kw_find {α : Type} (P : α → Bool) : List α → Option α
  | [] => none
  | a :: as =>
    match P a with
    | true => some a
    | false => c7kw_find P as

private theorem c7kw_mem_allAssigns : ∀ {n : Nat} (a : Assignment n), a ∈ c7kw_all_assigns n
  | 0, a => by
    have ha : a = (fun i : Fin 0 => Fin.elim0 i) := by
      funext i
      exact Fin.elim0 i
    rw [ha]
    simp only [c7kw_all_assigns, List.mem_singleton]
  | n + 1, a => by
    let tail : Assignment n := fun i => a i.succ
    have htail : tail ∈ c7kw_all_assigns n := c7kw_mem_allAssigns tail
    have ha_eq : a = c7kw_extend (a ⟨0, Nat.zero_lt_succ n⟩) tail := by
      funext i
      refine Fin.cases ?_ ?_ i
      · rfl
      · intro j
        rfl
    rw [ha_eq]
    cases hb : a ⟨0, Nat.zero_lt_succ n⟩
    · simp only [c7kw_all_assigns, List.mem_append, List.mem_map]
      exact Or.inl ⟨tail, htail, rfl⟩
    · simp only [c7kw_all_assigns, List.mem_append, List.mem_map]
      exact Or.inr ⟨tail, htail, rfl⟩

private theorem c7kw_find_some {α : Type} {P : α → Bool} :
    ∀ {xs : List α} {a : α}, c7kw_find P xs = some a → P a = true
  | [], _, h => by cases h
  | x :: xs, a, h => by
    simp only [c7kw_find] at h
    cases hx : P x
    · rw [hx] at h
      exact c7kw_find_some h
    · rw [hx] at h
      injection h with hEq
      rw [← hEq]
      exact hx

private theorem c7kw_find_none {α : Type} {P : α → Bool} :
    ∀ {xs : List α}, c7kw_find P xs = none → ∀ a ∈ xs, P a = false
  | [], _, _, hmem => by cases hmem
  | x :: xs, h, a, hmem => by
    simp only [c7kw_find] at h
    cases hx : P x
    · rw [hx] at h
      cases hmem with
      | head => exact hx
      | tail _ htail => exact c7kw_find_none h a htail
    · rw [hx] at h
      cases h

private theorem c7kw_pow2_mono (a b : Nat) (h : a ≤ b) : 2 ^ a ≤ 2 ^ b := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    rw [ha]
    exact Nat.le_refl _
  | succ b ih =>
    cases Nat.eq_or_lt_of_le h with
    | inl heq =>
      rw [heq]
      exact Nat.le_refl _
    | inr hlt =>
      have hle : a ≤ b := Nat.le_of_lt_succ hlt
      have h1 : 2 ^ a ≤ 2 ^ b := ih hle
      have h2 : 2 ^ b ≤ 2 ^ (b + 1) := by
        rw [Nat.pow_succ]
        omega
      exact Nat.le_trans h1 h2

/-- Monotone Boolean formulas over `n` variables (with constants for empty-rectangle branches). -/
inductive C7KWMonFormula (n : Nat) : Type
  | constF (b : Bool) : C7KWMonFormula n
  | var (i : Fin n) : C7KWMonFormula n
  | andF (l r : C7KWMonFormula n) : C7KWMonFormula n
  | orF (l r : C7KWMonFormula n) : C7KWMonFormula n

/-- Evaluation of a monotone Boolean formula on an assignment. -/
def c7kw_mon_eval {n : Nat} : C7KWMonFormula n → Assignment n → Bool
  | .constF b, _ => b
  | .var i, x => x i
  | .andF l r, x => c7kw_mon_eval l x && c7kw_mon_eval r x
  | .orF l r, x => c7kw_mon_eval l x || c7kw_mon_eval r x

/-- Depth (longest root-to-leaf path) of a monotone Boolean formula. -/
def c7kw_mon_depth {n : Nat} : C7KWMonFormula n → Nat
  | .constF _ => 0
  | .var _ => 0
  | .andF l r => 1 + max (c7kw_mon_depth l) (c7kw_mon_depth r)
  | .orF l r => 1 + max (c7kw_mon_depth l) (c7kw_mon_depth r)

/-- Leaf count (De Morgan formula size) of a monotone Boolean formula. -/
def c7kw_mon_leaves {n : Nat} : C7KWMonFormula n → Nat
  | .constF _ => 1
  | .var _ => 1
  | .andF l r => c7kw_mon_leaves l + c7kw_mon_leaves r
  | .orF l r => c7kw_mon_leaves l + c7kw_mon_leaves r

/-- Theorem 1: Every monotone Boolean formula computes a monotone function. -/
theorem c7kw_mon_eval_monotone {n : Nat} (F : C7KWMonFormula n)
    {x y : Assignment n} (hle : c7kw_le x y) (hx : c7kw_mon_eval F x = true) :
    c7kw_mon_eval F y = true := by
  induction F with
  | constF b => exact hx
  | var i => exact hle i hx
  | andF l r ihl ihr =>
    simp only [c7kw_mon_eval, Bool.and_eq_true] at hx ⊢
    exact ⟨ihl hx.1, ihr hx.2⟩
  | orF l r ihl ihr =>
    simp only [c7kw_mon_eval, Bool.or_eq_true] at hx ⊢
    cases hx with
    | inl hl => exact Or.inl (ihl hl)
    | inr hr => exact Or.inr (ihr hr)

/-- Theorem 2: Binary tree leaf-depth inequality `leaves(F) ≤ 2^depth(F)`. -/
theorem c7kw_mon_leaves_le_pow_depth {n : Nat} (F : C7KWMonFormula n) :
    c7kw_mon_leaves F ≤ 2 ^ c7kw_mon_depth F := by
  induction F with
  | constF _ => exact Nat.le_refl 1
  | var _ => exact Nat.le_refl 1
  | andF l r ihl ihr =>
    simp only [c7kw_mon_leaves, c7kw_mon_depth]
    have h1 : c7kw_mon_leaves l ≤ 2 ^ max (c7kw_mon_depth l) (c7kw_mon_depth r) :=
      Nat.le_trans ihl (c7kw_pow2_mono _ _ (Nat.le_max_left _ _))
    have h2 : c7kw_mon_leaves r ≤ 2 ^ max (c7kw_mon_depth l) (c7kw_mon_depth r) :=
      Nat.le_trans ihr (c7kw_pow2_mono _ _ (Nat.le_max_right _ _))
    rw [Nat.add_comm 1, Nat.pow_succ]
    omega
  | orF l r ihl ihr =>
    simp only [c7kw_mon_leaves, c7kw_mon_depth]
    have h1 : c7kw_mon_leaves l ≤ 2 ^ max (c7kw_mon_depth l) (c7kw_mon_depth r) :=
      Nat.le_trans ihl (c7kw_pow2_mono _ _ (Nat.le_max_left _ _))
    have h2 : c7kw_mon_leaves r ≤ 2 ^ max (c7kw_mon_depth l) (c7kw_mon_depth r) :=
      Nat.le_trans ihr (c7kw_pow2_mono _ _ (Nat.le_max_right _ _))
    rw [Nat.add_comm 1, Nat.pow_succ]
    omega

/-! ### Part 2: Exact Constructive Monotone Karchmer-Wigderson Theorem (`KW^+`) -/

/-- Deterministic 2-party Karchmer-Wigderson communication protocol tree. -/
inductive C7KWProto (n : Nat) : Type
  | leaf (i : Fin n) : C7KWProto n
  | alice (msg : Assignment n → Bool) (left right : C7KWProto n) : C7KWProto n
  | bob (msg : Assignment n → Bool) (left right : C7KWProto n) : C7KWProto n

/-- Execute protocol `p` on Alice's input `x` and Bob's input `y` to output a coordinate. -/
def c7kw_proto_run {n : Nat} : C7KWProto n → Assignment n → Assignment n → Fin n
  | .leaf i, _, _ => i
  | .alice msg l r, x, y =>
    match msg x with
    | false => c7kw_proto_run l x y
    | true => c7kw_proto_run r x y
  | .bob msg l r, x, y =>
    match msg y with
    | false => c7kw_proto_run l x y
    | true => c7kw_proto_run r x y

/-- Communication depth (worst-case bits exchanged) of a KW protocol. -/
def c7kw_proto_depth {n : Nat} : C7KWProto n → Nat
  | .leaf _ => 0
  | .alice _ l r => 1 + max (c7kw_proto_depth l) (c7kw_proto_depth r)
  | .bob _ l r => 1 + max (c7kw_proto_depth l) (c7kw_proto_depth r)

/-- Leaf count (number of combinatorial rectangles) of a KW protocol. -/
def c7kw_proto_leaves {n : Nat} : C7KWProto n → Nat
  | .leaf _ => 1
  | .alice _ l r => c7kw_proto_leaves l + c7kw_proto_leaves r
  | .bob _ l r => c7kw_proto_leaves l + c7kw_proto_leaves r

/-- Monotone KW relation solved on rectangle `U × V`: output `i` satisfies `x_i = 1, y_i = 0`. -/
def c7kw_proto_solves_rect {n : Nat} (p : C7KWProto n) (U V : Assignment n → Bool) : Prop :=
  ∀ x y : Assignment n, U x = true → V y = true →
    x (c7kw_proto_run p x y) = true ∧ y (c7kw_proto_run p x y) = false

/-- Monotone KW game `KW^+(f)` on `f^{-1}(1) × f^{-1}(0)`. -/
def c7kw_proto_solves_mon {n : Nat} (p : C7KWProto n) (f : Assignment n → Bool) : Prop :=
  c7kw_proto_solves_rect p f (fun y => !(f y))

/-- Forward compiler: monotone formula to `KW^+` protocol tree. -/
def c7kw_formula_to_proto {n : Nat} (hn : 0 < n) : C7KWMonFormula n → C7KWProto n
  | .constF _ => .leaf ⟨0, hn⟩
  | .var i => .leaf i
  | .andF l r =>
    .bob (fun y => c7kw_mon_eval l y) (c7kw_formula_to_proto hn l) (c7kw_formula_to_proto hn r)
  | .orF l r =>
    .alice (fun x => !(c7kw_mon_eval l x)) (c7kw_formula_to_proto hn l) (c7kw_formula_to_proto hn r)

/-- Reverse compiler: `KW^+` protocol tree to monotone formula (structurally recursive on `p`). -/
def c7kw_proto_to_formula {n : Nat} (U V : Assignment n → Bool) : C7KWProto n → C7KWMonFormula n
  | .leaf i =>
    match c7kw_find U (c7kw_all_assigns n), c7kw_find V (c7kw_all_assigns n) with
    | none, _ => .constF false
    | some _, none => .constF true
    | some _, some _ => .var i
  | .alice msg l r =>
    match c7kw_find U (c7kw_all_assigns n), c7kw_find V (c7kw_all_assigns n) with
    | none, _ => .constF false
    | some _, none => .constF true
    | some _, some _ =>
      .orF (c7kw_proto_to_formula (fun x => U x && !(msg x)) V l)
           (c7kw_proto_to_formula (fun x => U x && msg x) V r)
  | .bob msg l r =>
    match c7kw_find U (c7kw_all_assigns n), c7kw_find V (c7kw_all_assigns n) with
    | none, _ => .constF false
    | some _, none => .constF true
    | some _, some _ =>
      .andF (c7kw_proto_to_formula U (fun y => V y && !(msg y)) l)
            (c7kw_proto_to_formula U (fun y => V y && msg y) r)

/-- Theorem 3: Protocol leaf-depth inequality `leaves(p) ≤ 2^depth(p)`. -/
theorem c7kw_proto_leaves_le_pow_depth {n : Nat} (p : C7KWProto n) :
    c7kw_proto_leaves p ≤ 2 ^ c7kw_proto_depth p := by
  induction p with
  | leaf _ => exact Nat.le_refl 1
  | alice _ l r ihl ihr =>
    simp only [c7kw_proto_leaves, c7kw_proto_depth]
    have h1 : c7kw_proto_leaves l ≤ 2 ^ max (c7kw_proto_depth l) (c7kw_proto_depth r) :=
      Nat.le_trans ihl (c7kw_pow2_mono _ _ (Nat.le_max_left _ _))
    have h2 : c7kw_proto_leaves r ≤ 2 ^ max (c7kw_proto_depth l) (c7kw_proto_depth r) :=
      Nat.le_trans ihr (c7kw_pow2_mono _ _ (Nat.le_max_right _ _))
    rw [Nat.add_comm 1, Nat.pow_succ]
    omega
  | bob _ l r ihl ihr =>
    simp only [c7kw_proto_leaves, c7kw_proto_depth]
    have h1 : c7kw_proto_leaves l ≤ 2 ^ max (c7kw_proto_depth l) (c7kw_proto_depth r) :=
      Nat.le_trans ihl (c7kw_pow2_mono _ _ (Nat.le_max_left _ _))
    have h2 : c7kw_proto_leaves r ≤ 2 ^ max (c7kw_proto_depth l) (c7kw_proto_depth r) :=
      Nat.le_trans ihr (c7kw_pow2_mono _ _ (Nat.le_max_right _ _))
    rw [Nat.add_comm 1, Nat.pow_succ]
    omega

/-- Theorem 4: Any function admitting a valid `KW^+` protocol is necessarily monotone. -/
theorem c7kw_proto_implies_monotone {n : Nat} {p : C7KWProto n} {f : Assignment n → Bool}
    (hp : c7kw_proto_solves_mon p f) {x y : Assignment n}
    (hle : c7kw_le x y) (hx : f x = true) : f y = true := by
  cases hy : f y
  · have hvy : (!(f y)) = true := by rw [hy]; rfl
    have hxy := hp x y hx hvy
    have hyi : y (c7kw_proto_run p x y) = true := hle (c7kw_proto_run p x y) hxy.1
    rw [hyi] at hxy
    cases hxy.2
  · rfl

/-- Theorem 5: Forward compiler `c7kw_formula_to_proto` is sound for `KW^+`. -/
theorem c7kw_formula_to_proto_sound {n : Nat} (hn : 0 < n) (F : C7KWMonFormula n) :
    c7kw_proto_solves_mon (c7kw_formula_to_proto hn F) (c7kw_mon_eval F) := by
  induction F with
  | constF b =>
    intro x y hx hy
    cases b
    · cases hx
    · cases hy
  | var i =>
    intro x y hx hy
    simp only [c7kw_formula_to_proto, c7kw_proto_run]
    simp only [c7kw_mon_eval] at hx hy
    cases h : y i
    · exact ⟨hx, rfl⟩
    · rw [h] at hy; cases hy
  | andF l r ihl ihr =>
    intro x y hx hy
    simp only [c7kw_mon_eval, Bool.and_eq_true] at hx
    simp only [c7kw_mon_eval, Bool.not_eq_true', Bool.and_eq_false_iff] at hy
    simp only [c7kw_formula_to_proto, c7kw_proto_run]
    cases hly : c7kw_mon_eval l y
    · exact ihl x y hx.1 (by dsimp only; rw [hly]; rfl)
    · have hry : c7kw_mon_eval r y = false := by
        cases hy with
        | inl h => rw [hly] at h; cases h
        | inr h => exact h
      exact ihr x y hx.2 (by dsimp only; rw [hry]; rfl)
  | orF l r ihl ihr =>
    intro x y hx hy
    simp only [c7kw_mon_eval, Bool.or_eq_true] at hx
    simp only [c7kw_mon_eval, Bool.not_eq_true', Bool.or_eq_false_iff] at hy
    simp only [c7kw_formula_to_proto, c7kw_proto_run]
    cases hlx : c7kw_mon_eval l x
    · have hrx : c7kw_mon_eval r x = true := by
        cases hx with
        | inl h => rw [hlx] at h; cases h
        | inr h => exact h
      exact ihr x y hrx (by dsimp only; rw [hy.2]; rfl)
    · exact ihl x y hlx (by dsimp only; rw [hy.1]; rfl)

/-- Theorem 6: Forward compiler preserves depth identically. -/
theorem c7kw_formula_to_proto_depth {n : Nat} (hn : 0 < n) (F : C7KWMonFormula n) :
    c7kw_proto_depth (c7kw_formula_to_proto hn F) = c7kw_mon_depth F := by
  induction F with
  | constF _ => rfl
  | var _ => rfl
  | andF l r ihl ihr =>
    simp only [c7kw_formula_to_proto, c7kw_proto_depth, c7kw_mon_depth, ihl, ihr]
  | orF l r ihl ihr =>
    simp only [c7kw_formula_to_proto, c7kw_proto_depth, c7kw_mon_depth, ihl, ihr]

/-- Theorem 7: Forward compiler preserves leaf count identically. -/
theorem c7kw_formula_to_proto_leaves {n : Nat} (hn : 0 < n) (F : C7KWMonFormula n) :
    c7kw_proto_leaves (c7kw_formula_to_proto hn F) = c7kw_mon_leaves F := by
  induction F with
  | constF _ => rfl
  | var _ => rfl
  | andF l r ihl ihr =>
    simp only [c7kw_formula_to_proto, c7kw_proto_leaves, c7kw_mon_leaves, ihl, ihr]
  | orF l r ihl ihr =>
    simp only [c7kw_formula_to_proto, c7kw_proto_leaves, c7kw_mon_leaves, ihl, ihr]

/-- Theorem 8: Reverse compiler `c7kw_proto_to_formula` separates `U` from `V` soundly. -/
theorem c7kw_proto_to_formula_sound {n : Nat} (p : C7KWProto n) :
    ∀ (U V : Assignment n → Bool), c7kw_proto_solves_rect p U V →
      (∀ x, U x = true → c7kw_mon_eval (c7kw_proto_to_formula U V p) x = true) ∧
      (∀ y, V y = true → c7kw_mon_eval (c7kw_proto_to_formula U V p) y = false) := by
  induction p with
  | leaf i =>
    intro U V hp
    simp only [c7kw_proto_to_formula]
    cases hU : c7kw_find U (c7kw_all_assigns n) with
    | none =>
      refine ⟨?_, fun _ _ => rfl⟩
      intro x hx
      have hf := c7kw_find_none hU x (c7kw_mem_allAssigns x)
      rw [hx] at hf; cases hf
    | some x0 =>
      cases hV : c7kw_find V (c7kw_all_assigns n) with
      | none =>
        refine ⟨fun _ _ => rfl, ?_⟩
        intro y hy
        have hf := c7kw_find_none hV y (c7kw_mem_allAssigns y)
        rw [hy] at hf; cases hf
      | some y0 =>
        have hx0 : U x0 = true := c7kw_find_some hU
        have hy0 : V y0 = true := c7kw_find_some hV
        refine ⟨?_, ?_⟩
        · intro x hx
          exact (hp x y0 hx hy0).1
        · intro y hy
          exact (hp x0 y hx0 hy).2
  | alice msg l r ihl ihr =>
    intro U V hp
    simp only [c7kw_proto_to_formula]
    cases hU : c7kw_find U (c7kw_all_assigns n) with
    | none =>
      refine ⟨?_, fun _ _ => rfl⟩
      intro x hx
      have hf := c7kw_find_none hU x (c7kw_mem_allAssigns x)
      rw [hx] at hf; cases hf
    | some x0 =>
      cases hV : c7kw_find V (c7kw_all_assigns n) with
      | none =>
        refine ⟨fun _ _ => rfl, ?_⟩
        intro y hy
        have hf := c7kw_find_none hV y (c7kw_mem_allAssigns y)
        rw [hy] at hf; cases hf
      | some y0 =>
        have hpl : c7kw_proto_solves_rect l (fun x => U x && !(msg x)) V := by
          intro x y hx hy
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hx
          have hrun := hp x y hx.1 hy
          simp only [c7kw_proto_run, hx.2] at hrun
          exact hrun
        have hpr : c7kw_proto_solves_rect r (fun x => U x && msg x) V := by
          intro x y hx hy
          simp only [Bool.and_eq_true] at hx
          have hrun := hp x y hx.1 hy
          simp only [c7kw_proto_run, hx.2] at hrun
          exact hrun
        have hsoundL := ihl (fun x => U x && !(msg x)) V hpl
        have hsoundR := ihr (fun x => U x && msg x) V hpr
        refine ⟨?_, ?_⟩
        · intro x hx
          simp only [c7kw_mon_eval, Bool.or_eq_true]
          cases hm : msg x
          · exact Or.inl (hsoundL.1 x (by simp only [hx, hm]; rfl))
          · exact Or.inr (hsoundR.1 x (by simp only [hx, hm]; rfl))
        · intro y hy
          simp only [c7kw_mon_eval, hsoundL.2 y hy, hsoundR.2 y hy]
          rfl
  | bob msg l r ihl ihr =>
    intro U V hp
    simp only [c7kw_proto_to_formula]
    cases hU : c7kw_find U (c7kw_all_assigns n) with
    | none =>
      refine ⟨?_, fun _ _ => rfl⟩
      intro x hx
      have hf := c7kw_find_none hU x (c7kw_mem_allAssigns x)
      rw [hx] at hf; cases hf
    | some x0 =>
      cases hV : c7kw_find V (c7kw_all_assigns n) with
      | none =>
        refine ⟨fun _ _ => rfl, ?_⟩
        intro y hy
        have hf := c7kw_find_none hV y (c7kw_mem_allAssigns y)
        rw [hy] at hf; cases hf
      | some y0 =>
        have hpl : c7kw_proto_solves_rect l U (fun y => V y && !(msg y)) := by
          intro x y hx hy
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hy
          have hrun := hp x y hx hy.1
          simp only [c7kw_proto_run, hy.2] at hrun
          exact hrun
        have hpr : c7kw_proto_solves_rect r U (fun y => V y && msg y) := by
          intro x y hx hy
          simp only [Bool.and_eq_true] at hy
          have hrun := hp x y hx hy.1
          simp only [c7kw_proto_run, hy.2] at hrun
          exact hrun
        have hsoundL := ihl U (fun y => V y && !(msg y)) hpl
        have hsoundR := ihr U (fun y => V y && msg y) hpr
        refine ⟨?_, ?_⟩
        · intro x hx
          simp only [c7kw_mon_eval, hsoundL.1 x hx, hsoundR.1 x hx]
          rfl
        · intro y hy
          simp only [c7kw_mon_eval, Bool.and_eq_false_iff]
          cases hm : msg y
          · exact Or.inl (hsoundL.2 y (by simp only [hy, hm]; rfl))
          · exact Or.inr (hsoundR.2 y (by simp only [hy, hm]; rfl))

/-- Theorem 9: Reverse compiler never increases depth. -/
theorem c7kw_proto_to_formula_depth {n : Nat} (p : C7KWProto n) :
    ∀ (U V : Assignment n → Bool), c7kw_mon_depth (c7kw_proto_to_formula U V p) ≤ c7kw_proto_depth p := by
  induction p with
  | leaf i =>
    intro U V
    simp only [c7kw_proto_to_formula, c7kw_proto_depth]
    cases c7kw_find U (c7kw_all_assigns n)
    · exact Nat.le_refl 0
    · cases c7kw_find V (c7kw_all_assigns n) <;> exact Nat.le_refl 0
  | alice msg l r ihl ihr =>
    intro U V
    simp only [c7kw_proto_to_formula, c7kw_proto_depth]
    cases c7kw_find U (c7kw_all_assigns n)
    · simp only [c7kw_mon_depth]; omega
    · cases c7kw_find V (c7kw_all_assigns n)
      · simp only [c7kw_mon_depth]; omega
      · simp only [c7kw_mon_depth]
        have hl := ihl (fun x => U x && !(msg x)) V
        have hr := ihr (fun x => U x && msg x) V
        omega
  | bob msg l r ihl ihr =>
    intro U V
    simp only [c7kw_proto_to_formula, c7kw_proto_depth]
    cases c7kw_find U (c7kw_all_assigns n)
    · simp only [c7kw_mon_depth]; omega
    · cases c7kw_find V (c7kw_all_assigns n)
      · simp only [c7kw_mon_depth]; omega
      · simp only [c7kw_mon_depth]
        have hl := ihl U (fun y => V y && !(msg y))
        have hr := ihr U (fun y => V y && msg y)
        omega

private theorem c7kw_proto_leaves_pos {n : Nat} (p : C7KWProto n) : 1 ≤ c7kw_proto_leaves p := by
  induction p with
  | leaf _ => exact Nat.le_refl 1
  | alice _ _ _ ihl ihr => simp only [c7kw_proto_leaves]; omega
  | bob _ _ _ ihl ihr => simp only [c7kw_proto_leaves]; omega

/-- Theorem 10: Reverse compiler never increases leaf count. -/
theorem c7kw_proto_to_formula_leaves {n : Nat} (p : C7KWProto n) :
    ∀ (U V : Assignment n → Bool), c7kw_mon_leaves (c7kw_proto_to_formula U V p) ≤ c7kw_proto_leaves p := by
  induction p with
  | leaf i =>
    intro U V
    simp only [c7kw_proto_to_formula, c7kw_proto_leaves]
    cases c7kw_find U (c7kw_all_assigns n)
    · exact Nat.le_refl 1
    · cases c7kw_find V (c7kw_all_assigns n) <;> exact Nat.le_refl 1
  | alice msg l r ihl ihr =>
    intro U V
    simp only [c7kw_proto_to_formula, c7kw_proto_leaves]
    cases c7kw_find U (c7kw_all_assigns n)
    · simp only [c7kw_mon_leaves]
      have hl := c7kw_proto_leaves_pos l
      have hr := c7kw_proto_leaves_pos r
      omega
    · cases c7kw_find V (c7kw_all_assigns n)
      · simp only [c7kw_mon_leaves]
        have hl := c7kw_proto_leaves_pos l
        have hr := c7kw_proto_leaves_pos r
        omega
      · simp only [c7kw_mon_leaves]
        have hl := ihl (fun x => U x && !(msg x)) V
        have hr := ihr (fun x => U x && msg x) V
        omega
  | bob msg l r ihl ihr =>
    intro U V
    simp only [c7kw_proto_to_formula, c7kw_proto_leaves]
    cases c7kw_find U (c7kw_all_assigns n)
    · simp only [c7kw_mon_leaves]
      have hl := c7kw_proto_leaves_pos l
      have hr := c7kw_proto_leaves_pos r
      omega
    · cases c7kw_find V (c7kw_all_assigns n)
      · simp only [c7kw_mon_leaves]
        have hl := c7kw_proto_leaves_pos l
        have hr := c7kw_proto_leaves_pos r
        omega
      · simp only [c7kw_mon_leaves]
        have hl := ihl U (fun y => V y && !(msg y))
        have hr := ihr U (fun y => V y && msg y)
        omega

/-- Theorem 11: Exact Monotone Karchmer-Wigderson Depth Equivalence Theorem. -/
theorem c7kw_kw_depth_iff_formula_depth {n : Nat} (hn : 0 < n) (f : Assignment n → Bool) (d : Nat) :
    (∃ F : C7KWMonFormula n, (∀ x, c7kw_mon_eval F x = f x) ∧ c7kw_mon_depth F ≤ d) ↔
    (∃ p : C7KWProto n, c7kw_proto_solves_mon p f ∧ c7kw_proto_depth p ≤ d) := by
  constructor
  · rintro ⟨F, heval, hdep⟩
    refine ⟨c7kw_formula_to_proto hn F, ?_, ?_⟩
    · intro x y hx hy
      have hsound := c7kw_formula_to_proto_sound hn F x y
      dsimp only at hy hsound
      rw [heval x, heval y] at hsound
      exact hsound hx hy
    · rw [c7kw_formula_to_proto_depth hn F]
      exact hdep
  · rintro ⟨p, hp, hdep⟩
    refine ⟨c7kw_proto_to_formula f (fun y => !(f y)) p, ?_, ?_⟩
    · intro x
      have hsound := c7kw_proto_to_formula_sound p f (fun y => !(f y)) hp
      cases hfx : f x
      · exact hsound.2 x (by dsimp only; rw [hfx]; rfl)
      · exact hsound.1 x hfx
    · exact Nat.le_trans (c7kw_proto_to_formula_depth p f (fun y => !(f y))) hdep

/-- Theorem 12: Exact Monotone Karchmer-Wigderson Leaf-Size Equivalence Theorem. -/
theorem c7kw_kw_leaves_iff_formula_leaves {n : Nat} (hn : 0 < n) (f : Assignment n → Bool) (s : Nat) :
    (∃ F : C7KWMonFormula n, (∀ x, c7kw_mon_eval F x = f x) ∧ c7kw_mon_leaves F ≤ s) ↔
    (∃ p : C7KWProto n, c7kw_proto_solves_mon p f ∧ c7kw_proto_leaves p ≤ s) := by
  constructor
  · rintro ⟨F, heval, hsz⟩
    refine ⟨c7kw_formula_to_proto hn F, ?_, ?_⟩
    · intro x y hx hy
      have hsound := c7kw_formula_to_proto_sound hn F x y
      dsimp only at hy hsound
      rw [heval x, heval y] at hsound
      exact hsound hx hy
    · rw [c7kw_formula_to_proto_leaves hn F]
      exact hsz
  · rintro ⟨p, hp, hsz⟩
    refine ⟨c7kw_proto_to_formula f (fun y => !(f y)) p, ?_, ?_⟩
    · intro x
      have hsound := c7kw_proto_to_formula_sound p f (fun y => !(f y)) hp
      cases hfx : f x
      · exact hsound.2 x (by dsimp only; rw [hfx]; rfl)
      · exact hsound.1 x hfx
    · exact Nat.le_trans (c7kw_proto_to_formula_leaves p f (fun y => !(f y))) hsz

/-! ### Part 3: General (Non-Monotone) Karchmer-Wigderson Theorem (`KW(f)`) -/

/-- General De Morgan Boolean formulas over `n` variables (with literals `x_i` and `¬x_i`). -/
inductive C7KWGenFormula (n : Nat) : Type
  | constF (b : Bool) : C7KWGenFormula n
  | lit (i : Fin n) (pol : Bool) : C7KWGenFormula n
  | andF (l r : C7KWGenFormula n) : C7KWGenFormula n
  | orF (l r : C7KWGenFormula n) : C7KWGenFormula n

/-- Evaluation of a general De Morgan formula. -/
def c7kw_gen_eval {n : Nat} : C7KWGenFormula n → Assignment n → Bool
  | .constF b, _ => b
  | .lit i pol, x => x i == pol
  | .andF l r, x => c7kw_gen_eval l x && c7kw_gen_eval r x
  | .orF l r, x => c7kw_gen_eval l x || c7kw_gen_eval r x

/-- Depth of a general De Morgan formula. -/
def c7kw_gen_depth {n : Nat} : C7KWGenFormula n → Nat
  | .constF _ => 0
  | .lit _ _ => 0
  | .andF l r => 1 + max (c7kw_gen_depth l) (c7kw_gen_depth r)
  | .orF l r => 1 + max (c7kw_gen_depth l) (c7kw_gen_depth r)

/-- Leaf count (De Morgan size) of a general De Morgan formula. -/
def c7kw_gen_leaves {n : Nat} : C7KWGenFormula n → Nat
  | .constF _ => 1
  | .lit _ _ => 1
  | .andF l r => c7kw_gen_leaves l + c7kw_gen_leaves r
  | .orF l r => c7kw_gen_leaves l + c7kw_gen_leaves r

/-- General KW relation on rectangle `U × V`: output `i` satisfies `x_i ≠ y_i`. -/
def c7kw_proto_solves_gen_rect {n : Nat} (p : C7KWProto n) (U V : Assignment n → Bool) : Prop :=
  ∀ x y : Assignment n, U x = true → V y = true →
    x (c7kw_proto_run p x y) ≠ y (c7kw_proto_run p x y)

/-- General KW game `KW(f)` on `f^{-1}(1) × f^{-1}(0)`. -/
def c7kw_proto_solves_gen {n : Nat} (p : C7KWProto n) (f : Assignment n → Bool) : Prop :=
  c7kw_proto_solves_gen_rect p f (fun y => !(f y))

/-- Forward compiler: general De Morgan formula to `KW` protocol tree. -/
def c7kw_gen_formula_to_proto {n : Nat} (hn : 0 < n) : C7KWGenFormula n → C7KWProto n
  | .constF _ => .leaf ⟨0, hn⟩
  | .lit i _ => .leaf i
  | .andF l r =>
    .bob (fun y => c7kw_gen_eval l y) (c7kw_gen_formula_to_proto hn l) (c7kw_gen_formula_to_proto hn r)
  | .orF l r =>
    .alice (fun x => !(c7kw_gen_eval l x)) (c7kw_gen_formula_to_proto hn l) (c7kw_gen_formula_to_proto hn r)

/-- Reverse compiler: `KW` protocol tree to general De Morgan formula. -/
def c7kw_proto_to_gen_formula {n : Nat} (U V : Assignment n → Bool) : C7KWProto n → C7KWGenFormula n
  | .leaf i =>
    match c7kw_find U (c7kw_all_assigns n), c7kw_find V (c7kw_all_assigns n) with
    | none, _ => .constF false
    | some _, none => .constF true
    | some x0, some _ => .lit i (x0 i)
  | .alice msg l r =>
    match c7kw_find U (c7kw_all_assigns n), c7kw_find V (c7kw_all_assigns n) with
    | none, _ => .constF false
    | some _, none => .constF true
    | some _, some _ =>
      .orF (c7kw_proto_to_gen_formula (fun x => U x && !(msg x)) V l)
           (c7kw_proto_to_gen_formula (fun x => U x && msg x) V r)
  | .bob msg l r =>
    match c7kw_find U (c7kw_all_assigns n), c7kw_find V (c7kw_all_assigns n) with
    | none, _ => .constF false
    | some _, none => .constF true
    | some _, some _ =>
      .andF (c7kw_proto_to_gen_formula U (fun y => V y && !(msg y)) l)
            (c7kw_proto_to_gen_formula U (fun y => V y && msg y) r)

private theorem c7kw_gen_formula_to_proto_sound {n : Nat} (hn : 0 < n) (F : C7KWGenFormula n) :
    c7kw_proto_solves_gen (c7kw_gen_formula_to_proto hn F) (c7kw_gen_eval F) := by
  induction F with
  | constF b =>
    intro x y hx hy
    cases b
    · cases hx
    · cases hy
  | lit i pol =>
    intro x y hx hy
    simp only [c7kw_gen_formula_to_proto, c7kw_proto_run]
    simp only [c7kw_gen_eval] at hx hy
    have hxi : x i = pol := beq_iff_eq.mp hx
    intro hEq
    rw [← hEq, hxi] at hy
    cases pol <;> cases hy
  | andF l r ihl ihr =>
    intro x y hx hy
    simp only [c7kw_gen_eval, Bool.and_eq_true] at hx
    simp only [c7kw_gen_eval, Bool.not_eq_true', Bool.and_eq_false_iff] at hy
    simp only [c7kw_gen_formula_to_proto, c7kw_proto_run]
    cases hly : c7kw_gen_eval l y
    · exact ihl x y hx.1 (by dsimp only; rw [hly]; rfl)
    · have hry : c7kw_gen_eval r y = false := by
        cases hy with
        | inl h => rw [hly] at h; cases h
        | inr h => exact h
      exact ihr x y hx.2 (by dsimp only; rw [hry]; rfl)
  | orF l r ihl ihr =>
    intro x y hx hy
    simp only [c7kw_gen_eval, Bool.or_eq_true] at hx
    simp only [c7kw_gen_eval, Bool.not_eq_true', Bool.or_eq_false_iff] at hy
    simp only [c7kw_gen_formula_to_proto, c7kw_proto_run]
    cases hlx : c7kw_gen_eval l x
    · have hrx : c7kw_gen_eval r x = true := by
        cases hx with
        | inl h => rw [hlx] at h; cases h
        | inr h => exact h
      exact ihr x y hrx (by dsimp only; rw [hy.2]; rfl)
    · exact ihl x y hlx (by dsimp only; rw [hy.1]; rfl)

private theorem c7kw_gen_formula_to_proto_depth {n : Nat} (hn : 0 < n) (F : C7KWGenFormula n) :
    c7kw_proto_depth (c7kw_gen_formula_to_proto hn F) = c7kw_gen_depth F := by
  induction F with
  | constF _ => rfl
  | lit _ _ => rfl
  | andF l r ihl ihr =>
    simp only [c7kw_gen_formula_to_proto, c7kw_proto_depth, c7kw_gen_depth, ihl, ihr]
  | orF l r ihl ihr =>
    simp only [c7kw_gen_formula_to_proto, c7kw_proto_depth, c7kw_gen_depth, ihl, ihr]

private theorem c7kw_proto_to_gen_formula_sound {n : Nat} (p : C7KWProto n) :
    ∀ (U V : Assignment n → Bool), c7kw_proto_solves_gen_rect p U V →
      (∀ x, U x = true → c7kw_gen_eval (c7kw_proto_to_gen_formula U V p) x = true) ∧
      (∀ y, V y = true → c7kw_gen_eval (c7kw_proto_to_gen_formula U V p) y = false) := by
  induction p with
  | leaf i =>
    intro U V hp
    simp only [c7kw_proto_to_gen_formula]
    cases hU : c7kw_find U (c7kw_all_assigns n) with
    | none =>
      refine ⟨?_, fun _ _ => rfl⟩
      intro x hx
      have hf := c7kw_find_none hU x (c7kw_mem_allAssigns x)
      rw [hx] at hf; cases hf
    | some x0 =>
      cases hV : c7kw_find V (c7kw_all_assigns n) with
      | none =>
        refine ⟨fun _ _ => rfl, ?_⟩
        intro y hy
        have hf := c7kw_find_none hV y (c7kw_mem_allAssigns y)
        rw [hy] at hf; cases hf
      | some y0 =>
        have hx0 : U x0 = true := c7kw_find_some hU
        have hy0 : V y0 = true := c7kw_find_some hV
        have hneq0 : x0 i ≠ y0 i := hp x0 y0 hx0 hy0
        refine ⟨?_, ?_⟩
        · intro x hx
          have hneq : x i ≠ y0 i := hp x y0 hx hy0
          simp only [c7kw_gen_eval]
          cases hxi : x i <;> cases hx0i : x0 i <;> cases hy0i : y0 i <;>
            simp only [hxi, hx0i, hy0i] at hneq hneq0 ⊢ <;>
            first | rfl | exact absurd rfl hneq | exact absurd rfl hneq0
        · intro y hy
          have hneq : x0 i ≠ y i := hp x0 y hx0 hy
          simp only [c7kw_gen_eval]
          cases hyi : y i <;> cases hx0i : x0 i <;>
            simp only [hyi, hx0i] at hneq ⊢ <;>
            first | rfl | exact absurd rfl hneq
  | alice msg l r ihl ihr =>
    intro U V hp
    simp only [c7kw_proto_to_gen_formula]
    cases hU : c7kw_find U (c7kw_all_assigns n) with
    | none =>
      refine ⟨?_, fun _ _ => rfl⟩
      intro x hx
      have hf := c7kw_find_none hU x (c7kw_mem_allAssigns x)
      rw [hx] at hf; cases hf
    | some x0 =>
      cases hV : c7kw_find V (c7kw_all_assigns n) with
      | none =>
        refine ⟨fun _ _ => rfl, ?_⟩
        intro y hy
        have hf := c7kw_find_none hV y (c7kw_mem_allAssigns y)
        rw [hy] at hf; cases hf
      | some y0 =>
        have hpl : c7kw_proto_solves_gen_rect l (fun x => U x && !(msg x)) V := by
          intro x y hx hy
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hx
          have hrun := hp x y hx.1 hy
          simp only [c7kw_proto_run, hx.2] at hrun
          exact hrun
        have hpr : c7kw_proto_solves_gen_rect r (fun x => U x && msg x) V := by
          intro x y hx hy
          simp only [Bool.and_eq_true] at hx
          have hrun := hp x y hx.1 hy
          simp only [c7kw_proto_run, hx.2] at hrun
          exact hrun
        have hsoundL := ihl (fun x => U x && !(msg x)) V hpl
        have hsoundR := ihr (fun x => U x && msg x) V hpr
        refine ⟨?_, ?_⟩
        · intro x hx
          simp only [c7kw_gen_eval, Bool.or_eq_true]
          cases hm : msg x
          · exact Or.inl (hsoundL.1 x (by simp only [hx, hm]; rfl))
          · exact Or.inr (hsoundR.1 x (by simp only [hx, hm]; rfl))
        · intro y hy
          simp only [c7kw_gen_eval, hsoundL.2 y hy, hsoundR.2 y hy]
          rfl
  | bob msg l r ihl ihr =>
    intro U V hp
    simp only [c7kw_proto_to_gen_formula]
    cases hU : c7kw_find U (c7kw_all_assigns n) with
    | none =>
      refine ⟨?_, fun _ _ => rfl⟩
      intro x hx
      have hf := c7kw_find_none hU x (c7kw_mem_allAssigns x)
      rw [hx] at hf; cases hf
    | some x0 =>
      cases hV : c7kw_find V (c7kw_all_assigns n) with
      | none =>
        refine ⟨fun _ _ => rfl, ?_⟩
        intro y hy
        have hf := c7kw_find_none hV y (c7kw_mem_allAssigns y)
        rw [hy] at hf; cases hf
      | some y0 =>
        have hpl : c7kw_proto_solves_gen_rect l U (fun y => V y && !(msg y)) := by
          intro x y hx hy
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hy
          have hrun := hp x y hx hy.1
          simp only [c7kw_proto_run, hy.2] at hrun
          exact hrun
        have hpr : c7kw_proto_solves_gen_rect r U (fun y => V y && msg y) := by
          intro x y hx hy
          simp only [Bool.and_eq_true] at hy
          have hrun := hp x y hx hy.1
          simp only [c7kw_proto_run, hy.2] at hrun
          exact hrun
        have hsoundL := ihl U (fun y => V y && !(msg y)) hpl
        have hsoundR := ihr U (fun y => V y && msg y) hpr
        refine ⟨?_, ?_⟩
        · intro x hx
          simp only [c7kw_gen_eval, hsoundL.1 x hx, hsoundR.1 x hx]
          rfl
        · intro y hy
          simp only [c7kw_gen_eval, Bool.and_eq_false_iff]
          cases hm : msg y
          · exact Or.inl (hsoundL.2 y (by simp only [hy, hm]; rfl))
          · exact Or.inr (hsoundR.2 y (by simp only [hy, hm]; rfl))

private theorem c7kw_proto_to_gen_formula_depth {n : Nat} (p : C7KWProto n) :
    ∀ (U V : Assignment n → Bool), c7kw_gen_depth (c7kw_proto_to_gen_formula U V p) ≤ c7kw_proto_depth p := by
  induction p with
  | leaf _ =>
    intro U V
    simp only [c7kw_proto_to_gen_formula, c7kw_proto_depth]
    cases c7kw_find U (c7kw_all_assigns n)
    · exact Nat.le_refl 0
    · cases c7kw_find V (c7kw_all_assigns n) <;> exact Nat.le_refl 0
  | alice msg l r ihl ihr =>
    intro U V
    simp only [c7kw_proto_to_gen_formula, c7kw_proto_depth]
    cases c7kw_find U (c7kw_all_assigns n)
    · simp only [c7kw_gen_depth]; omega
    · cases c7kw_find V (c7kw_all_assigns n)
      · simp only [c7kw_gen_depth]; omega
      · simp only [c7kw_gen_depth]
        have hl := ihl (fun x => U x && !(msg x)) V
        have hr := ihr (fun x => U x && msg x) V
        omega
  | bob msg l r ihl ihr =>
    intro U V
    simp only [c7kw_proto_to_gen_formula, c7kw_proto_depth]
    cases c7kw_find U (c7kw_all_assigns n)
    · simp only [c7kw_gen_depth]; omega
    · cases c7kw_find V (c7kw_all_assigns n)
      · simp only [c7kw_gen_depth]; omega
      · simp only [c7kw_gen_depth]
        have hl := ihl U (fun y => V y && !(msg y))
        have hr := ihr U (fun y => V y && msg y)
        omega

/-- Theorem 13: Exact General (Non-Monotone) Karchmer-Wigderson Depth Equivalence Theorem. -/
theorem c7kw_gen_kw_depth_iff_formula_depth {n : Nat} (hn : 0 < n) (f : Assignment n → Bool) (d : Nat) :
    (∃ F : C7KWGenFormula n, (∀ x, c7kw_gen_eval F x = f x) ∧ c7kw_gen_depth F ≤ d) ↔
    (∃ p : C7KWProto n, c7kw_proto_solves_gen p f ∧ c7kw_proto_depth p ≤ d) := by
  constructor
  · rintro ⟨F, heval, hdep⟩
    refine ⟨c7kw_gen_formula_to_proto hn F, ?_, ?_⟩
    · intro x y hx hy
      have hsound := c7kw_gen_formula_to_proto_sound hn F x y
      dsimp only at hy hsound
      rw [heval x, heval y] at hsound
      exact hsound hx hy
    · rw [c7kw_gen_formula_to_proto_depth hn F]
      exact hdep
  · rintro ⟨p, hp, hdep⟩
    refine ⟨c7kw_proto_to_gen_formula f (fun y => !(f y)) p, ?_, ?_⟩
    · intro x
      have hsound := c7kw_proto_to_gen_formula_sound p f (fun y => !(f y)) hp
      cases hfx : f x
      · exact hsound.2 x (by dsimp only; rw [hfx]; rfl)
      · exact hsound.1 x hfx
    · exact Nat.le_trans (c7kw_proto_to_gen_formula_depth p f (fun y => !(f y))) hdep

/-! ### Part 4: Exact `KW^+(MAJ_3) = 3` & Constructive Khrapchenko Formula-Size Lower Bound -/

/-- 3-variable Majority function `MAJ_3`. -/
def c7kw_maj3 (x : Assignment 3) : Bool :=
  (x ⟨0, by decide⟩ && x ⟨1, by decide⟩) ||
  (x ⟨0, by decide⟩ && x ⟨2, by decide⟩) ||
  (x ⟨1, by decide⟩ && x ⟨2, by decide⟩)

/-- Canonical depth-3 monotone formula `(x0 ∧ x1) ∨ (x2 ∧ (x0 ∨ x1))` for `MAJ_3`. -/
def c7kw_maj3_formula : C7KWMonFormula 3 :=
  .orF
    (.andF (.var ⟨0, by decide⟩) (.var ⟨1, by decide⟩))
    (.andF (.var ⟨2, by decide⟩) (.orF (.var ⟨0, by decide⟩) (.var ⟨1, by decide⟩)))

private def c7kw_assign3 (b0 b1 b2 : Bool) : Assignment 3 :=
  fun i =>
    match i.val with
    | 0 => b0
    | 1 => b1
    | _ => b2

private def c7kw_bool_to_nat (b : Bool) : Nat :=
  match b with
  | false => 0
  | true => 1

private theorem c7kw_fin3_cases (i : Fin 3) :
    i = ⟨0, by decide⟩ ∨ i = ⟨1, by decide⟩ ∨ i = ⟨2, by decide⟩ := by
  rcases i with ⟨v, hv⟩
  match v with
  | 0 => exact Or.inl rfl
  | 1 => exact Or.inr (Or.inl rfl)
  | 2 => exact Or.inr (Or.inr rfl)
  | v + 3 => omega

private theorem c7kw_depth0_false_on_w1 (G : C7KWMonFormula 3) (hd : c7kw_mon_depth G = 0)
    (h0 : c7kw_mon_eval G (c7kw_assign3 true false false) = false)
    (h1 : c7kw_mon_eval G (c7kw_assign3 false true false) = false)
    (h2 : c7kw_mon_eval G (c7kw_assign3 false false true) = false) :
    c7kw_bool_to_nat (c7kw_mon_eval G (c7kw_assign3 true true false)) +
    c7kw_bool_to_nat (c7kw_mon_eval G (c7kw_assign3 true false true)) +
    c7kw_bool_to_nat (c7kw_mon_eval G (c7kw_assign3 false true true)) = 0 := by
  cases G with
  | constF b =>
    cases b
    · rfl
    · cases h0
  | var i =>
    rcases c7kw_fin3_cases i with rfl | rfl | rfl
    · cases h0
    · cases h1
    · cases h2
  | andF _ _ => simp only [c7kw_mon_depth] at hd; omega
  | orF _ _ => simp only [c7kw_mon_depth] at hd; omega

private theorem c7kw_depth0_true_on_w2 (G : C7KWMonFormula 3) (hd : c7kw_mon_depth G = 0)
    (h01 : c7kw_mon_eval G (c7kw_assign3 true true false) = true)
    (h02 : c7kw_mon_eval G (c7kw_assign3 true false true) = true)
    (h12 : c7kw_mon_eval G (c7kw_assign3 false true true) = true) :
    c7kw_bool_to_nat (!(c7kw_mon_eval G (c7kw_assign3 true false false))) +
    c7kw_bool_to_nat (!(c7kw_mon_eval G (c7kw_assign3 false true false))) +
    c7kw_bool_to_nat (!(c7kw_mon_eval G (c7kw_assign3 false false true))) = 0 := by
  cases G with
  | constF b =>
    cases b
    · cases h01
    · rfl
  | var i =>
    rcases c7kw_fin3_cases i with rfl | rfl | rfl
    · cases h12
    · cases h02
    · cases h01
  | andF _ _ => simp only [c7kw_mon_depth] at hd; omega
  | orF _ _ => simp only [c7kw_mon_depth] at hd; omega

private theorem c7kw_or_count_le_one (a1 a2 a3 b1 b2 b3 : Bool)
    (ha : c7kw_bool_to_nat a1 + c7kw_bool_to_nat a2 + c7kw_bool_to_nat a3 = 0)
    (hb : c7kw_bool_to_nat b1 + c7kw_bool_to_nat b2 + c7kw_bool_to_nat b3 = 0) :
    c7kw_bool_to_nat (a1 || b1) + c7kw_bool_to_nat (a2 || b2) + c7kw_bool_to_nat (a3 || b3) ≤ 1 := by
  revert a1 a2 a3 b1 b2 b3 ha hb
  decide

private theorem c7kw_and_not_count_le_one (a1 a2 a3 b1 b2 b3 : Bool)
    (ha : c7kw_bool_to_nat (!a1) + c7kw_bool_to_nat (!a2) + c7kw_bool_to_nat (!a3) = 0)
    (hb : c7kw_bool_to_nat (!b1) + c7kw_bool_to_nat (!b2) + c7kw_bool_to_nat (!b3) = 0) :
    c7kw_bool_to_nat (!(a1 && b1)) + c7kw_bool_to_nat (!(a2 && b2)) + c7kw_bool_to_nat (!(a3 && b3)) ≤ 1 := by
  revert a1 a2 a3 b1 b2 b3 ha hb
  decide

private theorem c7kw_two_cover_three_impossible (a1 a2 a3 b1 b2 b3 : Bool)
    (ha : c7kw_bool_to_nat a1 + c7kw_bool_to_nat a2 + c7kw_bool_to_nat a3 ≤ 1)
    (hb : c7kw_bool_to_nat b1 + c7kw_bool_to_nat b2 + c7kw_bool_to_nat b3 ≤ 1)
    (h1 : (a1 || b1) = true) (h2 : (a2 || b2) = true) (h3 : (a3 || b3) = true) : False := by
  revert a1 a2 a3 b1 b2 b3 ha hb h1 h2 h3
  decide

private theorem c7kw_two_cover_three_dual_impossible (a1 a2 a3 b1 b2 b3 : Bool)
    (ha : c7kw_bool_to_nat (!a1) + c7kw_bool_to_nat (!a2) + c7kw_bool_to_nat (!a3) ≤ 1)
    (hb : c7kw_bool_to_nat (!b1) + c7kw_bool_to_nat (!b2) + c7kw_bool_to_nat (!b3) ≤ 1)
    (h1 : (a1 && b1) = false) (h2 : (a2 && b2) = false) (h3 : (a3 && b3) = false) : False := by
  revert a1 a2 a3 b1 b2 b3 ha hb h1 h2 h3
  decide

private theorem c7kw_depth1_false_on_w1 (G : C7KWMonFormula 3) (hd : c7kw_mon_depth G ≤ 1)
    (h0 : c7kw_mon_eval G (c7kw_assign3 true false false) = false)
    (h1 : c7kw_mon_eval G (c7kw_assign3 false true false) = false)
    (h2 : c7kw_mon_eval G (c7kw_assign3 false false true) = false) :
    c7kw_bool_to_nat (c7kw_mon_eval G (c7kw_assign3 true true false)) +
    c7kw_bool_to_nat (c7kw_mon_eval G (c7kw_assign3 true false true)) +
    c7kw_bool_to_nat (c7kw_mon_eval G (c7kw_assign3 false true true)) ≤ 1 := by
  cases G with
  | constF b =>
    cases b
    · decide
    · cases h0
  | var i =>
    rcases c7kw_fin3_cases i with rfl | rfl | rfl
    · cases h0
    · cases h1
    · cases h2
  | orF l r =>
    simp only [c7kw_mon_depth] at hd
    have hdl : c7kw_mon_depth l = 0 := by omega
    have hdr : c7kw_mon_depth r = 0 := by omega
    simp only [c7kw_mon_eval, Bool.or_eq_false_iff] at h0 h1 h2
    have sl := c7kw_depth0_false_on_w1 l hdl h0.1 h1.1 h2.1
    have sr := c7kw_depth0_false_on_w1 r hdr h0.2 h1.2 h2.2
    exact c7kw_or_count_le_one _ _ _ _ _ _ sl sr
  | andF l r =>
    simp only [c7kw_mon_depth] at hd
    have hdl : c7kw_mon_depth l = 0 := by omega
    have hdr : c7kw_mon_depth r = 0 := by omega
    cases l with
    | constF bl =>
      cases r with
      | constF br =>
        cases bl <;> cases br <;> simp only [c7kw_mon_eval] at h0 ⊢ <;> first | decide | cases h0
      | var j =>
        cases bl
        · simp only [c7kw_mon_eval, Bool.false_and, c7kw_bool_to_nat]; exact Nat.zero_le 1
        · rcases c7kw_fin3_cases j with rfl | rfl | rfl <;>
            simp only [c7kw_mon_eval, c7kw_assign3, Bool.true_and] at h0 h1 h2
          · cases h0
          · cases h1
          · cases h2
      | andF _ _ => simp only [c7kw_mon_depth] at hdr; omega
      | orF _ _ => simp only [c7kw_mon_depth] at hdr; omega
    | var i =>
      cases r with
      | constF br =>
        cases br
        · simp only [c7kw_mon_eval, Bool.and_false, c7kw_bool_to_nat]; exact Nat.zero_le 1
        · rcases c7kw_fin3_cases i with rfl | rfl | rfl <;>
            simp only [c7kw_mon_eval, c7kw_assign3, Bool.and_true] at h0 h1 h2
          · cases h0
          · cases h1
          · cases h2
      | var j =>
        rcases c7kw_fin3_cases i with rfl | rfl | rfl <;>
        rcases c7kw_fin3_cases j with rfl | rfl | rfl <;>
        simp only [c7kw_mon_eval, c7kw_assign3, c7kw_bool_to_nat,
                   Bool.and_true, Bool.and_false, Bool.false_and, Bool.true_and] at h0 h1 h2 ⊢ <;>
        first | decide | exact absurd h0 (by decide) | exact absurd h1 (by decide) | exact absurd h2 (by decide)
      | andF _ _ => simp only [c7kw_mon_depth] at hdr; omega
      | orF _ _ => simp only [c7kw_mon_depth] at hdr; omega
    | andF _ _ => simp only [c7kw_mon_depth] at hdl; omega
    | orF _ _ => simp only [c7kw_mon_depth] at hdl; omega

private theorem c7kw_depth1_true_on_w2 (G : C7KWMonFormula 3) (hd : c7kw_mon_depth G ≤ 1)
    (h01 : c7kw_mon_eval G (c7kw_assign3 true true false) = true)
    (h02 : c7kw_mon_eval G (c7kw_assign3 true false true) = true)
    (h12 : c7kw_mon_eval G (c7kw_assign3 false true true) = true) :
    c7kw_bool_to_nat (!(c7kw_mon_eval G (c7kw_assign3 true false false))) +
    c7kw_bool_to_nat (!(c7kw_mon_eval G (c7kw_assign3 false true false))) +
    c7kw_bool_to_nat (!(c7kw_mon_eval G (c7kw_assign3 false false true))) ≤ 1 := by
  cases G with
  | constF b =>
    cases b
    · cases h01
    · decide
  | var i =>
    rcases c7kw_fin3_cases i with rfl | rfl | rfl
    · cases h12
    · cases h02
    · cases h01
  | andF l r =>
    simp only [c7kw_mon_depth] at hd
    have hdl : c7kw_mon_depth l = 0 := by omega
    have hdr : c7kw_mon_depth r = 0 := by omega
    simp only [c7kw_mon_eval, Bool.and_eq_true] at h01 h02 h12
    have sl := c7kw_depth0_true_on_w2 l hdl h01.1 h02.1 h12.1
    have sr := c7kw_depth0_true_on_w2 r hdr h01.2 h02.2 h12.2
    exact c7kw_and_not_count_le_one _ _ _ _ _ _ sl sr
  | orF l r =>
    simp only [c7kw_mon_depth] at hd
    have hdl : c7kw_mon_depth l = 0 := by omega
    have hdr : c7kw_mon_depth r = 0 := by omega
    cases l with
    | constF bl =>
      cases r with
      | constF br =>
        cases bl <;> cases br <;> simp only [c7kw_mon_eval] at h01 ⊢ <;> first | decide | cases h01
      | var j =>
        cases bl
        · rcases c7kw_fin3_cases j with rfl | rfl | rfl <;>
            simp only [c7kw_mon_eval, c7kw_assign3, Bool.false_or] at h01 h02 h12
          · cases h12
          · cases h02
          · cases h01
        · simp only [c7kw_mon_eval, Bool.true_or, Bool.not_true, c7kw_bool_to_nat]; exact Nat.zero_le 1
      | andF _ _ => simp only [c7kw_mon_depth] at hdr; omega
      | orF _ _ => simp only [c7kw_mon_depth] at hdr; omega
    | var i =>
      cases r with
      | constF br =>
        cases br
        · rcases c7kw_fin3_cases i with rfl | rfl | rfl <;>
            simp only [c7kw_mon_eval, c7kw_assign3, Bool.or_false] at h01 h02 h12
          · cases h12
          · cases h02
          · cases h01
        · simp only [c7kw_mon_eval, Bool.or_true, Bool.not_true, c7kw_bool_to_nat]; exact Nat.zero_le 1
      | var j =>
        rcases c7kw_fin3_cases i with rfl | rfl | rfl <;>
        rcases c7kw_fin3_cases j with rfl | rfl | rfl <;>
        simp only [c7kw_mon_eval, c7kw_assign3, c7kw_bool_to_nat,
                   Bool.or_true, Bool.or_false, Bool.false_or, Bool.true_or] at h01 h02 h12 ⊢ <;>
        first | decide | exact absurd h01 (by decide) | exact absurd h02 (by decide) | exact absurd h12 (by decide)
      | andF _ _ => simp only [c7kw_mon_depth] at hdr; omega
      | orF _ _ => simp only [c7kw_mon_depth] at hdr; omega
    | andF _ _ => simp only [c7kw_mon_depth] at hdl; omega
    | orF _ _ => simp only [c7kw_mon_depth] at hdl; omega

private theorem c7kw_maj3_no_depth_le_two (F : C7KWMonFormula 3)
    (heval : ∀ x, c7kw_mon_eval F x = c7kw_maj3 x) (hd : c7kw_mon_depth F ≤ 2) : False := by
  have h0 : c7kw_mon_eval F (c7kw_assign3 true false false) = false := heval _
  have h1 : c7kw_mon_eval F (c7kw_assign3 false true false) = false := heval _
  have h2 : c7kw_mon_eval F (c7kw_assign3 false false true) = false := heval _
  have h01 : c7kw_mon_eval F (c7kw_assign3 true true false) = true := heval _
  have h02 : c7kw_mon_eval F (c7kw_assign3 true false true) = true := heval _
  have h12 : c7kw_mon_eval F (c7kw_assign3 false true true) = true := heval _
  cases F with
  | constF b =>
    cases b
    · cases h01
    · cases h0
  | var i =>
    rcases c7kw_fin3_cases i with rfl | rfl | rfl
    · cases h0
    · cases h1
    · cases h2
  | orF l r =>
    simp only [c7kw_mon_depth] at hd
    have hdl : c7kw_mon_depth l ≤ 1 := by omega
    have hdr : c7kw_mon_depth r ≤ 1 := by omega
    simp only [c7kw_mon_eval, Bool.or_eq_false_iff] at h0 h1 h2
    simp only [c7kw_mon_eval] at h01 h02 h12
    have sl := c7kw_depth1_false_on_w1 l hdl h0.1 h1.1 h2.1
    have sr := c7kw_depth1_false_on_w1 r hdr h0.2 h1.2 h2.2
    exact c7kw_two_cover_three_impossible _ _ _ _ _ _ sl sr h01 h02 h12
  | andF l r =>
    simp only [c7kw_mon_depth] at hd
    have hdl : c7kw_mon_depth l ≤ 1 := by omega
    have hdr : c7kw_mon_depth r ≤ 1 := by omega
    simp only [c7kw_mon_eval, Bool.and_eq_true] at h01 h02 h12
    simp only [c7kw_mon_eval] at h0 h1 h2
    have sl := c7kw_depth1_true_on_w2 l hdl h01.1 h02.1 h12.1
    have sr := c7kw_depth1_true_on_w2 r hdr h01.2 h02.2 h12.2
    exact c7kw_two_cover_three_dual_impossible _ _ _ _ _ _ sl sr h0 h1 h2

/-- Theorem 14: Explicit depth-3 `KW^+(MAJ_3)` protocol exists. -/
theorem c7kw_maj3_kw_depth_le_three :
    ∃ p : C7KWProto 3, c7kw_proto_solves_mon p c7kw_maj3 ∧ c7kw_proto_depth p = 3 := by
  refine ⟨c7kw_formula_to_proto (by decide : 0 < 3) c7kw_maj3_formula, ?_, rfl⟩
  have heval : ∀ x : Assignment 3, c7kw_mon_eval c7kw_maj3_formula x = c7kw_maj3 x := by
    intro x
    simp only [c7kw_maj3_formula, c7kw_mon_eval, c7kw_maj3]
    cases x ⟨0, by decide⟩ <;> cases x ⟨1, by decide⟩ <;> cases x ⟨2, by decide⟩ <;> rfl
  intro x y hx hy
  have hsound := c7kw_formula_to_proto_sound (by decide : 0 < 3) c7kw_maj3_formula x y
  dsimp only at hy hsound
  rw [heval x, heval y] at hsound
  exact hsound hx hy

/-- Theorem 15: Exact lower bound `KW^+(MAJ_3) ≥ 3` (combined with Theorem 14: `KW^+(MAJ_3) = 3`). -/
theorem c7kw_maj3_kw_depth_ge_three (p : C7KWProto 3) (hp : c7kw_proto_solves_mon p c7kw_maj3) :
    3 ≤ c7kw_proto_depth p := by
  cases Nat.lt_or_ge (c7kw_proto_depth p) 3 with
  | inr hge => exact hge
  | inl hlt =>
    have hd2 : c7kw_proto_depth p ≤ 2 := Nat.le_of_lt_succ hlt
    have hex : ∃ F : C7KWMonFormula 3, (∀ x, c7kw_mon_eval F x = c7kw_maj3 x) ∧ c7kw_mon_depth F ≤ 2 :=
      (c7kw_kw_depth_iff_formula_depth (by decide : 0 < 3) c7kw_maj3 2).mpr ⟨p, hp, hd2⟩
    rcases hex with ⟨F, heval, hdep⟩
    exact False.elim (c7kw_maj3_no_depth_le_two F heval hdep)

/-- Hamming distance between two `n`-bit assignments. -/
def c7kw_diff_count : (n : Nat) → Assignment n → Assignment n → Nat
  | 0, _, _ => 0
  | n + 1, x, y =>
    (if x ⟨0, Nat.zero_lt_succ n⟩ == y ⟨0, Nat.zero_lt_succ n⟩ then 0 else 1) +
    c7kw_diff_count n (fun i => x i.succ) (fun i => y i.succ)

/-- Flip coordinate `i` of an assignment. -/
def c7kw_flip {n : Nat} (i : Fin n) (x : Assignment n) : Assignment n :=
  fun j => if j == i then !(x j) else x j

/-- Elementary list sum over `Nat`. -/
def c7kw_sum_list {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | a :: as => f a + c7kw_sum_list f as

/-- Number of Hamming-1 cross-edges between lists `U` and `V`. -/
def c7kw_edge_count {n : Nat} (U V : List (Assignment n)) : Nat :=
  c7kw_sum_list (fun x =>
    c7kw_sum_list (fun y => match c7kw_diff_count n x y == 1 with | true => 1 | false => 0) V) U

/-- Duplicate-free list predicate. -/
def c7kw_no_dup {α : Type} : List α → Prop
  | [] => True
  | x :: xs => x ∉ xs ∧ c7kw_no_dup xs

private theorem c7kw_bool_eq_of_ite_zero (a b : Bool)
    (h : (if a == b then 0 else 1) = 0) : a = b := by
  cases a <;> cases b <;> first | rfl | cases h

private theorem c7kw_bool_ite_one_of_ne (a b : Bool)
    (h : a ≠ b) : (if a == b then 0 else 1) = 1 := by
  cases a <;> cases b <;> first | rfl | exact absurd rfl h

private theorem c7kw_bool_ne_eq_not (a b : Bool) (h : a ≠ b) : b = !a := by
  cases a <;> cases b <;> first | rfl | exact absurd rfl h

private theorem c7kw_diffCount_zero_iff :
    ∀ (n : Nat) (x y : Assignment n), c7kw_diff_count n x y = 0 ↔ x = y
  | 0, x, y => by
    constructor
    · intro _; funext i; exact Fin.elim0 i
    · intro _; rfl
  | n + 1, x, y => by
    constructor
    · intro h
      simp only [c7kw_diff_count] at h
      have h0 : (if x ⟨0, Nat.zero_lt_succ n⟩ == y ⟨0, Nat.zero_lt_succ n⟩ then 0 else 1) = 0 := by omega
      have htl : c7kw_diff_count n (fun i => x i.succ) (fun i => y i.succ) = 0 := by omega
      have h0eq : x ⟨0, Nat.zero_lt_succ n⟩ = y ⟨0, Nat.zero_lt_succ n⟩ :=
        c7kw_bool_eq_of_ite_zero _ _ h0
      have htleq : (fun i : Fin n => x i.succ) = (fun i : Fin n => y i.succ) :=
        (c7kw_diffCount_zero_iff n _ _).mp htl
      funext i
      refine Fin.cases h0eq (fun j => congrFun htleq j) i
    · intro hEq
      subst hEq
      simp only [c7kw_diff_count, beq_self_eq_true, ↓reduceIte, Nat.zero_add]
      exact (c7kw_diffCount_zero_iff n _ _).mpr rfl

private theorem c7kw_diffCount_pos_of_ne :
    ∀ {n : Nat} {x y : Assignment n} (i : Fin n), x i ≠ y i → 1 ≤ c7kw_diff_count n x y
  | 0, _, _, i, _ => Fin.elim0 i
  | n + 1, x, y, i, hne => by
    refine Fin.cases ?_ ?_ i hne
    · intro h0
      simp only [c7kw_diff_count]
      have h1 : (if x ⟨0, Nat.zero_lt_succ n⟩ == y ⟨0, Nat.zero_lt_succ n⟩ then 0 else 1) = 1 :=
        c7kw_bool_ite_one_of_ne _ _ h0
      rw [h1]
      omega
    · intro j hj
      simp only [c7kw_diff_count]
      have hsub := c7kw_diffCount_pos_of_ne (x := fun k => x k.succ) (y := fun k => y k.succ) j hj
      omega

private theorem c7kw_eq_flip_of_diffCount_one :
    ∀ {n : Nat} {x y : Assignment n} (i : Fin n),
      c7kw_diff_count n x y = 1 → x i ≠ y i → y = c7kw_flip i x
  | 0, _, _, i, _, _ => Fin.elim0 i
  | n + 1, x, y, i, hd, hne => by
    refine Fin.cases ?_ ?_ i hne
    · intro h0
      simp only [c7kw_diff_count] at hd
      have h0one : (if x ⟨0, Nat.zero_lt_succ n⟩ == y ⟨0, Nat.zero_lt_succ n⟩ then 0 else 1) = 1 :=
        c7kw_bool_ite_one_of_ne _ _ h0
      have htl : c7kw_diff_count n (fun k => x k.succ) (fun k => y k.succ) = 0 := by omega
      have htleq := (c7kw_diffCount_zero_iff n _ _).mp htl
      funext j
      refine Fin.cases ?_ ?_ j
      · simp only [c7kw_flip, beq_self_eq_true, ↓reduceIte]
        exact c7kw_bool_ne_eq_not _ _ h0
      · intro k
        have hkne : (k.succ == ⟨0, Nat.zero_lt_succ n⟩) = false := by
          simp only [beq_eq_false_iff_ne]
          intro h
          have hv : k.succ.val = 0 := congrArg Fin.val h
          exact Nat.succ_ne_zero k.val hv
        simp only [c7kw_flip, hkne]
        exact (congrFun htleq k).symm
    · intro j hj
      simp only [c7kw_diff_count] at hd
      have hsub := c7kw_diffCount_pos_of_ne (x := fun k => x k.succ) (y := fun k => y k.succ) j hj
      have h0zero : (if x ⟨0, Nat.zero_lt_succ n⟩ == y ⟨0, Nat.zero_lt_succ n⟩ then 0 else 1) = 0 := by omega
      have htl1 : c7kw_diff_count n (fun k => x k.succ) (fun k => y k.succ) = 1 := by omega
      have h0eq : x ⟨0, Nat.zero_lt_succ n⟩ = y ⟨0, Nat.zero_lt_succ n⟩ :=
        c7kw_bool_eq_of_ite_zero _ _ h0zero
      have hrec := c7kw_eq_flip_of_diffCount_one (x := fun k => x k.succ) (y := fun k => y k.succ) j htl1 hj
      funext k
      refine Fin.cases ?_ ?_ k
      · have h0ne : ((⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) == j.succ) = false := by
          simp only [beq_eq_false_iff_ne]
          intro h
          have hv : 0 = j.succ.val := congrArg Fin.val h
          exact Nat.succ_ne_zero j.val hv.symm
        simp only [c7kw_flip, h0ne]
        exact h0eq.symm
      · intro m
        have hm := congrFun hrec m
        simp only [c7kw_flip] at hm ⊢
        have hbeq : (m.succ == j.succ) = (m == j) := by
          cases h1 : (m == j)
          · simp only [beq_eq_false_iff_ne] at h1 ⊢
            intro h
            apply h1
            exact Fin.ext (Nat.succ.inj (congrArg Fin.val h))
          · have hmeq : m = j := beq_iff_eq.mp h1
            rw [hmeq]
            exact beq_self_eq_true _
        rw [hbeq]
        exact hm

private theorem c7kw_diffCount_symm :
    ∀ (n : Nat) (x y : Assignment n), c7kw_diff_count n x y = c7kw_diff_count n y x
  | 0, _, _ => rfl
  | n + 1, x, y => by
    simp only [c7kw_diff_count]
    have htl := c7kw_diffCount_symm n (fun i => x i.succ) (fun i => y i.succ)
    rw [htl]
    cases x ⟨0, Nat.zero_lt_succ n⟩ <;> cases y ⟨0, Nat.zero_lt_succ n⟩ <;> rfl

private theorem c7kw_sumList_indicator_le_one {α : Type} (target : α) (f : α → Nat) :
    ∀ (xs : List α), c7kw_no_dup xs →
      (∀ z ∈ xs, f z ≤ 1) →
      (∀ z ∈ xs, f z ≠ 0 → z = target) →
      c7kw_sum_list f xs ≤ 1
  | [], _, _, _ => Nat.zero_le 1
  | z :: zs, ⟨hnotmem, hnodup⟩, hle1, huniq => by
    simp only [c7kw_sum_list]
    cases hfz : f z with
    | zero =>
      simp only [Nat.zero_add]
      exact c7kw_sumList_indicator_le_one target f zs hnodup
        (fun w hw => hle1 w (List.mem_cons_of_mem z hw))
        (fun w hw hnz => huniq w (List.mem_cons_of_mem z hw) hnz)
    | succ k =>
      have hle : k + 1 ≤ 1 := by
        have := hle1 z (List.mem_cons_self z zs)
        omega
      have hzt : z = target := huniq z (List.mem_cons_self z zs) (by rw [hfz]; omega)
      have hrest : c7kw_sum_list f zs = 0 := by
        clear hle hfz
        induction zs with
        | nil => rfl
        | cons w ws ih =>
          simp only [c7kw_sum_list]
          have hwf : f w = 0 := by
            cases hfw : f w with
            | zero => rfl
            | succ m =>
              have hwt : w = target :=
                huniq w (List.mem_cons_of_mem z (List.mem_cons_self w ws)) (by rw [hfw]; omega)
              have hzw : z = w := hzt.trans hwt.symm
              rw [hzw] at hnotmem
              exact False.elim (hnotmem (List.mem_cons_self w ws))
          rw [hwf, Nat.zero_add]
          exact ih (fun hm => hnotmem (List.mem_cons_of_mem w hm))
            hnodup.2
            (fun u hu => hle1 u (by cases hu with | head => exact List.mem_cons_self z _ | tail _ hu' => exact List.mem_cons_of_mem z (List.mem_cons_of_mem w hu')))
            (fun u hu => huniq u (by cases hu with | head => exact List.mem_cons_self z _ | tail _ hu' => exact List.mem_cons_of_mem z (List.mem_cons_of_mem w hu')))
      omega

private theorem c7kw_sumList_le_length {α : Type} (f : α → Nat) :
    ∀ (xs : List α), (∀ x ∈ xs, f x ≤ 1) → c7kw_sum_list f xs ≤ xs.length
  | [], _ => Nat.le_refl 0
  | x :: xs, h => by
    simp only [c7kw_sum_list, List.length_cons]
    have hx := h x (List.mem_cons_self x xs)
    have hxs := c7kw_sumList_le_length f xs (fun y hy => h y (List.mem_cons_of_mem x hy))
    omega

private theorem c7kw_sumList_add {α : Type} (f g : α → Nat) :
    ∀ (xs : List α), c7kw_sum_list (fun x => f x + g x) xs = c7kw_sum_list f xs + c7kw_sum_list g xs
  | [] => rfl
  | x :: xs => by
    simp only [c7kw_sum_list, c7kw_sumList_add f g xs]
    omega

private theorem c7kw_sumList_swap {α β : Type} (f : α → β → Nat) :
    ∀ (xs : List α) (ys : List β),
      c7kw_sum_list (fun x => c7kw_sum_list (fun y => f x y) ys) xs =
      c7kw_sum_list (fun y => c7kw_sum_list (fun x => f x y) xs) ys
  | [], ys => by
    simp only [c7kw_sum_list]
    induction ys with
    | nil => rfl
    | cons y ys ih =>
      simp only [c7kw_sum_list, Nat.zero_add]
      exact ih
  | x :: xs, ys => by
    show c7kw_sum_list (fun y => f x y) ys +
        c7kw_sum_list (fun x' => c7kw_sum_list (fun y => f x' y) ys) xs =
      c7kw_sum_list (fun y => f x y + c7kw_sum_list (fun x' => f x' y) xs) ys
    rw [c7kw_sumList_swap f xs ys, c7kw_sumList_add]

private theorem c7kw_edgeCount_symm {n : Nat} (U V : List (Assignment n)) :
    c7kw_edge_count U V = c7kw_edge_count V U := by
  unfold c7kw_edge_count
  rw [c7kw_sumList_swap]
  have hfn : ∀ y : Assignment n,
      c7kw_sum_list (fun x => match c7kw_diff_count n x y == 1 with | true => 1 | false => 0) U =
      c7kw_sum_list (fun x => match c7kw_diff_count n y x == 1 with | true => 1 | false => 0) U := by
    intro y
    induction U with
    | nil => rfl
    | cons x xs ih =>
      simp only [c7kw_sum_list, c7kw_diffCount_symm n x y, ih]
  induction V with
  | nil => rfl
  | cons y ys ih =>
    simp only [c7kw_sum_list, hfn y, ih]

private theorem c7kw_noDup_filter {α : Type} (p : α → Bool) :
    ∀ {xs : List α}, c7kw_no_dup xs → c7kw_no_dup (xs.filter p)
  | [], _ => trivial
  | x :: xs, ⟨hnot, hnodup⟩ => by
    simp only [List.filter]
    cases p x
    · exact c7kw_noDup_filter p hnodup
    · refine ⟨?_, c7kw_noDup_filter p hnodup⟩
      intro hmem
      have hmem' := (List.mem_filter.mp hmem).1
      exact hnot hmem'

private theorem c7kw_filter_length_add {α : Type} (p : α → Bool) :
    ∀ (xs : List α), (xs.filter p).length + (xs.filter (fun x => !(p x))).length = xs.length
  | [] => rfl
  | x :: xs => by
    have ih := c7kw_filter_length_add p xs
    simp only [List.filter, List.length_cons]
    cases p x <;> simp only [Bool.not_false, Bool.not_true, List.length_cons] <;> omega

private theorem c7kw_sumList_filter_add {α : Type} (p : α → Bool) (f : α → Nat) :
    ∀ (xs : List α),
      c7kw_sum_list f (xs.filter p) + c7kw_sum_list f (xs.filter (fun x => !(p x))) = c7kw_sum_list f xs
  | [] => rfl
  | x :: xs => by
    have ih := c7kw_sumList_filter_add p f xs
    simp only [List.filter, c7kw_sum_list]
    cases p x <;> simp only [Bool.not_false, Bool.not_true, c7kw_sum_list] <;> omega

private theorem c7kw_le_of_sq_le {x y : Nat} (h : x * x ≤ y * y) : x ≤ y := by
  cases Nat.lt_or_ge y x with
  | inr hle => exact hle
  | inl hgt =>
    have h1 : y + 1 ≤ x := hgt
    have h2 : (y + 1) * (y + 1) ≤ x * x := Nat.mul_le_mul h1 h1
    have h3 : y * y < (y + 1) * (y + 1) := by
      rw [Nat.mul_add, Nat.add_mul, Nat.mul_one, Nat.one_mul]
      omega
    omega

private theorem c7kw_four_mul_le_sq_add (p q : Nat) : 4 * p * q ≤ (p + q) * (p + q) := by
  cases Nat.lt_or_ge q p with
  | inr hle =>
    have hq : q = p + (q - p) := by omega
    rw [hq]
    have h1 : 4 * p * (p + (q - p)) = 4 * p * p + 4 * p * (q - p) := Nat.mul_add (4 * p) p (q - p)
    have h2 : (p + (p + (q - p))) * (p + (p + (q - p))) =
        4 * p * p + 4 * p * (q - p) + (q - p) * (q - p) := by
      have hpp : p + (p + (q - p)) = 2 * p + (q - p) := by omega
      rw [hpp, Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have ha : 2 * p * (2 * p) = 4 * p * p := by
        rw [Nat.mul_assoc, Nat.mul_left_comm p 2 p, ← Nat.mul_assoc, ← Nat.mul_assoc]
      have hb : 2 * p * (q - p) + (q - p) * (2 * p) = 4 * p * (q - p) := by
        rw [Nat.mul_comm (q - p) (2 * p)]
        have : 2 * p * (q - p) + 2 * p * (q - p) = (2 * p + 2 * p) * (q - p) :=
          (Nat.add_mul (2 * p) (2 * p) (q - p)).symm
        rw [this]
        have h4 : 2 * p + 2 * p = 4 * p := by omega
        rw [h4]
      omega
    omega
  | inl hgt =>
    have hp : p = q + (p - q) := by omega
    rw [hp]
    have h1 : 4 * (q + (p - q)) * q = 4 * q * q + 4 * (p - q) * q := by
      rw [Nat.mul_add, Nat.add_mul]
    have h2 : (q + (p - q) + q) * (q + (p - q) + q) =
        4 * q * q + 4 * (p - q) * q + (p - q) * (p - q) := by
      have hqq : q + (p - q) + q = 2 * q + (p - q) := by omega
      rw [hqq, Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have ha : 2 * q * (2 * q) = 4 * q * q := by
        rw [Nat.mul_assoc, Nat.mul_left_comm q 2 q, ← Nat.mul_assoc, ← Nat.mul_assoc]
      have hb : 2 * q * (p - q) + (p - q) * (2 * q) = 4 * (p - q) * q := by
        rw [Nat.mul_comm (2 * q) (p - q)]
        have : (p - q) * (2 * q) + (p - q) * (2 * q) = (p - q) * (2 * q + 2 * q) :=
          (Nat.mul_add (p - q) (2 * q) (2 * q)).symm
        rw [this]
        have h4 : 2 * q + 2 * q = 4 * q := by omega
        rw [h4, ← Nat.mul_assoc, Nat.mul_comm (p - q) 4]
      omega
    omega

private theorem c7kw_cauchy_schwarz_nat {e1 e2 a b c d : Nat}
    (h1 : e1 * e1 ≤ a * c) (h2 : e2 * e2 ≤ b * d) :
    (e1 + e2) * (e1 + e2) ≤ (a + b) * (c + d) := by
  have hmid_sq : (2 * e1 * e2) * (2 * e1 * e2) ≤ (a * d + b * c) * (a * d + b * c) := by
    have hlhs : (2 * e1 * e2) * (2 * e1 * e2) = 4 * (e1 * e1) * (e2 * e2) := by
      have s1 : (2 * e1 * e2) * (2 * e1 * e2) = (2 * 2) * (e1 * e1) * (e2 * e2) := by
        rw [Nat.mul_assoc (2 * e1) e2, Nat.mul_left_comm e2 (2 * e1) e2]
        rw [← Nat.mul_assoc (2 * e1) (2 * e1) (e2 * e2)]
        have t1 : (2 * e1) * (2 * e1) = (2 * 2) * (e1 * e1) := by
          rw [Nat.mul_assoc 2 e1 (2 * e1), Nat.mul_left_comm e1 2 e1, ← Nat.mul_assoc 2 2 (e1 * e1)]
        rw [t1]
      exact s1
    have hmul : 4 * (e1 * e1) * (e2 * e2) ≤ 4 * (a * c) * (b * d) :=
      Nat.mul_le_mul (Nat.mul_le_mul_left 4 h1) h2
    have hrearr : 4 * (a * c) * (b * d) = 4 * (a * d) * (b * c) := by
      rw [Nat.mul_assoc 4 (a * c) (b * d), Nat.mul_assoc 4 (a * d) (b * c)]
      congr 1
      rw [Nat.mul_assoc a c (b * d), Nat.mul_left_comm c b d, ← Nat.mul_assoc a b (c * d)]
      rw [Nat.mul_assoc a d (b * c), Nat.mul_left_comm d b c, ← Nat.mul_assoc a b (d * c)]
      rw [Nat.mul_comm c d]
    have h4 := c7kw_four_mul_le_sq_add (a * d) (b * c)
    omega
  have hmid : 2 * e1 * e2 ≤ a * d + b * c := c7kw_le_of_sq_le hmid_sq
  have hexpL : (e1 + e2) * (e1 + e2) = e1 * e1 + e2 * e2 + 2 * e1 * e2 := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm e2 e1]
    have : e1 * e2 + e1 * e2 = 2 * e1 * e2 := by
      rw [Nat.mul_assoc 2 e1 e2]
      omega
    omega
  have hexpR : (a + b) * (c + d) = a * c + b * d + (a * d + b * c) := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    omega
  omega

/-- Theorem 16: General Constructive Khrapchenko Formula-Size Lower Bound Theorem:
    `|E(U, V)|^2 ≤ |U| · |V| · leaves(F)` for any general De Morgan formula `F` separating `U` from `V`. -/
theorem c7kw_khrapchenko_general {n : Nat} (F : C7KWGenFormula n) :
    ∀ (U V : List (Assignment n)),
      c7kw_no_dup U → c7kw_no_dup V →
      (∀ x ∈ U, c7kw_gen_eval F x = true) →
      (∀ y ∈ V, c7kw_gen_eval F y = false) →
      (c7kw_edge_count U V) ^ 2 ≤ U.length * V.length * c7kw_gen_leaves F := by
  induction F with
  | constF b =>
    intro U V hU hV h1 h0
    cases b
    · cases U with
      | nil => simp only [c7kw_edge_count, c7kw_sum_list, Nat.zero_pow (by decide : 0 < 2), Nat.zero_le]
      | cons x _ =>
        have hx := h1 x (List.mem_cons_self x _)
        cases hx
    · cases V with
      | nil =>
        have hz : c7kw_edge_count U [] = 0 := by
          unfold c7kw_edge_count
          clear hU hV h1 h0
          induction U with
          | nil => rfl
          | cons _ _ ih =>
            simp only [c7kw_sum_list, Nat.zero_add]
            exact ih
        rw [hz]
        exact Nat.zero_le _
      | cons y _ =>
        have hy := h0 y (List.mem_cons_self y _)
        cases hy
  | lit i pol =>
    intro U V hU hV h1 h0
    have hleU : c7kw_edge_count U V ≤ U.length := by
      unfold c7kw_edge_count
      apply c7kw_sumList_le_length
      intro x hx
      have hxi : x i = pol := beq_iff_eq.mp (h1 x hx)
      apply c7kw_sumList_indicator_le_one (c7kw_flip i x) _ V hV
      · intro y _
        cases (c7kw_diff_count n x y == 1) <;> decide
      · intro y hy hnz
        have hd1 : c7kw_diff_count n x y = 1 := by
          cases hcmp : (c7kw_diff_count n x y == 1)
          · rw [hcmp] at hnz; exact absurd rfl hnz
          · exact beq_iff_eq.mp hcmp
        have hne : x i ≠ y i := by
          intro heq
          have hy0 := h0 y hy
          simp only [c7kw_gen_eval] at hy0
          rw [← heq, hxi] at hy0
          cases pol <;> cases hy0
        exact c7kw_eq_flip_of_diffCount_one i hd1 hne
    have hleV : c7kw_edge_count U V ≤ V.length := by
      rw [c7kw_edgeCount_symm]
      unfold c7kw_edge_count
      apply c7kw_sumList_le_length
      intro y hy
      apply c7kw_sumList_indicator_le_one (c7kw_flip i y) _ U hU
      · intro x _
        cases (c7kw_diff_count n y x == 1) <;> decide
      · intro x hx hnz
        have hd1 : c7kw_diff_count n y x = 1 := by
          cases hcmp : (c7kw_diff_count n y x == 1)
          · rw [hcmp] at hnz; exact absurd rfl hnz
          · exact beq_iff_eq.mp hcmp
        have hxi : x i = pol := beq_iff_eq.mp (h1 x hx)
        have hne : y i ≠ x i := by
          intro heq
          have hy0 := h0 y hy
          simp only [c7kw_gen_eval] at hy0
          rw [heq, hxi] at hy0
          cases pol <;> cases hy0
        exact c7kw_eq_flip_of_diffCount_one i hd1 hne
    simp only [c7kw_gen_leaves, Nat.mul_one, Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    exact Nat.mul_le_mul hleU hleV
  | orF l r ihl ihr =>
    intro U V hU hV h1 h0
    let U1 := U.filter (c7kw_gen_eval l)
    let U2 := U.filter (fun x => !(c7kw_gen_eval l x))
    have hU1 : c7kw_no_dup U1 := c7kw_noDup_filter _ hU
    have hU2 : c7kw_no_dup U2 := c7kw_noDup_filter _ hU
    have h1L : ∀ x ∈ U1, c7kw_gen_eval l x = true := fun x hx => (List.mem_filter.mp hx).2
    have h1R : ∀ x ∈ U2, c7kw_gen_eval r x = true := by
      intro x hx
      have hpair := List.mem_filter.mp hx
      have hboth := h1 x hpair.1
      simp only [c7kw_gen_eval, Bool.or_eq_true] at hboth
      have hlf : c7kw_gen_eval l x = false := by
        cases hlv : c7kw_gen_eval l x
        · rfl
        · have h2 := hpair.2; rw [hlv] at h2; cases h2
      cases hboth with
      | inl hl => rw [hlf] at hl; cases hl
      | inr hr => exact hr
    have h0L : ∀ y ∈ V, c7kw_gen_eval l y = false := by
      intro y hy
      have hb := h0 y hy
      simp only [c7kw_gen_eval, Bool.or_eq_false_iff] at hb
      exact hb.1
    have h0R : ∀ y ∈ V, c7kw_gen_eval r y = false := by
      intro y hy
      have hb := h0 y hy
      simp only [c7kw_gen_eval, Bool.or_eq_false_iff] at hb
      exact hb.2
    have hL := ihl U1 V hU1 hV h1L h0L
    have hR := ihr U2 V hU2 hV h1R h0R
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul] at hL hR ⊢
    have hEdgeAdd : c7kw_edge_count U1 V + c7kw_edge_count U2 V = c7kw_edge_count U V :=
      c7kw_sumList_filter_add (c7kw_gen_eval l) _ U
    have hLenAdd : U1.length + U2.length = U.length := c7kw_filter_length_add (c7kw_gen_eval l) U
    rw [← hEdgeAdd]
    have hcs := c7kw_cauchy_schwarz_nat hL hR
    have hRHS : (U1.length * V.length + U2.length * V.length) * (c7kw_gen_leaves l + c7kw_gen_leaves r) =
        U.length * V.length * c7kw_gen_leaves (.orF l r) := by
      rw [← Nat.add_mul U1.length U2.length V.length, hLenAdd]
      rfl
    rw [hRHS] at hcs
    exact hcs
  | andF l r ihl ihr =>
    intro U V hU hV h1 h0
    let V1 := V.filter (fun y => !(c7kw_gen_eval l y))
    let V2 := V.filter (c7kw_gen_eval l)
    have hV1 : c7kw_no_dup V1 := c7kw_noDup_filter _ hV
    have hV2 : c7kw_no_dup V2 := c7kw_noDup_filter _ hV
    have h1L : ∀ x ∈ U, c7kw_gen_eval l x = true := by
      intro x hx
      have hb := h1 x hx
      simp only [c7kw_gen_eval, Bool.and_eq_true] at hb
      exact hb.1
    have h1R : ∀ x ∈ U, c7kw_gen_eval r x = true := by
      intro x hx
      have hb := h1 x hx
      simp only [c7kw_gen_eval, Bool.and_eq_true] at hb
      exact hb.2
    have h0L : ∀ y ∈ V1, c7kw_gen_eval l y = false := by
      intro y hy
      have hp := (List.mem_filter.mp hy).2
      cases hlv : c7kw_gen_eval l y
      · rfl
      · rw [hlv] at hp; cases hp
    have h0R : ∀ y ∈ V2, c7kw_gen_eval r y = false := by
      intro y hy
      have hpair := List.mem_filter.mp hy
      have hboth := h0 y hpair.1
      simp only [c7kw_gen_eval, Bool.and_eq_false_iff] at hboth
      cases hboth with
      | inl hl => rw [hpair.2] at hl; cases hl
      | inr hr => exact hr
    have hL := ihl U V1 hU hV1 h1L h0L
    have hR := ihr U V2 hU hV2 h1R h0R
    simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul] at hL hR ⊢
    have hEdgeAdd : c7kw_edge_count U V1 + c7kw_edge_count U V2 = c7kw_edge_count U V := by
      rw [c7kw_edgeCount_symm U V1, c7kw_edgeCount_symm U V2, c7kw_edgeCount_symm U V]
      have hsw := c7kw_sumList_filter_add (c7kw_gen_eval l)
        (fun y => c7kw_sum_list (fun x => match c7kw_diff_count n y x == 1 with | true => 1 | false => 0) U) V
      dsimp only [c7kw_edge_count, V1, V2]
      omega
    have hLenAdd : V1.length + V2.length = V.length := by
      have hfl := c7kw_filter_length_add (c7kw_gen_eval l) V
      dsimp only [V1, V2]
      omega
    rw [← hEdgeAdd]
    have hcs := c7kw_cauchy_schwarz_nat hL hR
    have hRHS : (U.length * V1.length + U.length * V2.length) * (c7kw_gen_leaves l + c7kw_gen_leaves r) =
        U.length * V.length * c7kw_gen_leaves (.andF l r) := by
      rw [← Nat.mul_add U.length V1.length V2.length, hLenAdd]
      rfl
    rw [hRHS] at hcs
    exact hcs

/-! ### Part 5: Constructive Monotone Span Programs over `F_2` -/

/-- `F_2` parity fold over `Fin m`. -/
def c7kw_xor_fin : (m : Nat) → (Fin m → Bool) → Bool
  | 0, _ => false
  | m + 1, f => xor (f ⟨0, Nat.zero_lt_succ m⟩) (c7kw_xor_fin m (fun i => f i.succ))

/-- `F_2` inner product on `Bool^c`. -/
def c7kw_dot_f2 (c : Nat) (u v : Fin c → Bool) : Bool :=
  c7kw_xor_fin c (fun j => u j && v j)

/-- Monotone Span Program over `F_2` with `n` input variables, `r` rows, and `c` columns. -/
structure C7KWMonSpanProg (n r c : Nat) where
  label : Fin r → Fin n
  mat : Fin r → Fin c → Bool
  target : Fin c → Bool

/-- Acceptance semantics: `P` accepts `x` iff the active rows (`x_{label(k)} = 1`) span `target` over `F_2`. -/
def c7kw_msp_accepts {n r c : Nat} (P : C7KWMonSpanProg n r c) (x : Assignment n) : Prop :=
  ∃ w : Fin r → Bool,
    (∀ k : Fin r, w k = true → x (P.label k) = true) ∧
    (∀ j : Fin c, c7kw_xor_fin r (fun k => w k && P.mat k j) = P.target j)

private theorem c7kw_xorFin_zero (m : Nat) : c7kw_xor_fin m (fun _ => false) = false := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [c7kw_xor_fin, ih]
    rfl

private theorem c7kw_xorFin_xor :
    ∀ (m : Nat) (f g : Fin m → Bool),
      c7kw_xor_fin m (fun i => xor (f i) (g i)) = xor (c7kw_xor_fin m f) (c7kw_xor_fin m g)
  | 0, _, _ => rfl
  | m + 1, f, g => by
    simp only [c7kw_xor_fin, c7kw_xorFin_xor m (fun i => f i.succ) (fun i => g i.succ)]
    cases f ⟨0, Nat.zero_lt_succ m⟩ <;> cases g ⟨0, Nat.zero_lt_succ m⟩ <;>
    cases c7kw_xor_fin m (fun i => f i.succ) <;> cases c7kw_xor_fin m (fun i => g i.succ) <;> rfl

private theorem c7kw_xorFin_and_left :
    ∀ (m : Nat) (b : Bool) (f : Fin m → Bool),
      c7kw_xor_fin m (fun i => b && f i) = (b && c7kw_xor_fin m f)
  | 0, b, _ => by cases b <;> rfl
  | m + 1, b, f => by
    simp only [c7kw_xor_fin, c7kw_xorFin_and_left m b (fun i => f i.succ)]
    cases b <;> cases f ⟨0, Nat.zero_lt_succ m⟩ <;> cases c7kw_xor_fin m (fun i => f i.succ) <;> rfl

private theorem c7kw_xorFin_and_right :
    ∀ (m : Nat) (b : Bool) (f : Fin m → Bool),
      c7kw_xor_fin m (fun i => f i && b) = (c7kw_xor_fin m f && b)
  | 0, b, _ => by cases b <;> rfl
  | m + 1, b, f => by
    simp only [c7kw_xor_fin, c7kw_xorFin_and_right m b (fun i => f i.succ)]
    cases b <;> cases f ⟨0, Nat.zero_lt_succ m⟩ <;> cases c7kw_xor_fin m (fun i => f i.succ) <;> rfl

private theorem c7kw_xorFin_swap :
    ∀ (r c : Nat) (f : Fin r → Fin c → Bool),
      c7kw_xor_fin r (fun k => c7kw_xor_fin c (fun j => f k j)) =
      c7kw_xor_fin c (fun j => c7kw_xor_fin r (fun k => f k j))
  | 0, c, _ => by
    simp only [c7kw_xor_fin]
    exact (c7kw_xorFin_zero c).symm
  | r + 1, c, f => by
    simp only [c7kw_xor_fin]
    rw [c7kw_xorFin_swap r c (fun k j => f k.succ j)]
    exact (c7kw_xorFin_xor c (fun j => f ⟨0, Nat.zero_lt_succ r⟩ j)
      (fun j => c7kw_xor_fin r (fun k => f k.succ j))).symm

private theorem c7kw_xorFin_ext :
    ∀ (m : Nat) (f g : Fin m → Bool), (∀ i, f i = g i) → c7kw_xor_fin m f = c7kw_xor_fin m g
  | 0, _, _, _ => rfl
  | m + 1, f, g, h => by
    simp only [c7kw_xor_fin, h ⟨0, Nat.zero_lt_succ m⟩]
    rw [c7kw_xorFin_ext m (fun i => f i.succ) (fun i => g i.succ) (fun i => h i.succ)]

private theorem c7kw_xorFin4 (f : Fin 4 → Bool) :
    c7kw_xor_fin 4 f =
    xor (f ⟨0, by decide⟩) (xor (f ⟨1, by decide⟩) (xor (f ⟨2, by decide⟩) (f ⟨3, by decide⟩))) := by
  simp only [c7kw_xor_fin, Bool.xor_false]
  rfl

private theorem c7kw_f2_combine (w20 w21 w30 w31 u v a b t : Bool)
    (h23 : xor a b = t)
    (h2 : xor (w20 && u) (xor (w21 && v) (xor a false)) = t)
    (h3 : xor (w30 && u) (xor (w31 && v) (xor false b)) = t) :
    xor (xor w20 w30 && u) (xor (xor w21 w31 && v) (xor false false)) = t := by
  revert w20 w21 w30 w31 u v a b t h23 h2 h3
  decide

/-- Theorem 17: Every `F_2` Monotone Span Program computes a monotone predicate. -/
theorem c7kw_msp_monotone {n r c : Nat} (P : C7KWMonSpanProg n r c)
    {x y : Assignment n} (hle : c7kw_le x y) (hx : c7kw_msp_accepts P x) :
    c7kw_msp_accepts P y := by
  rcases hx with ⟨w, hact, hspan⟩
  exact ⟨w, fun k hwk => hle (P.label k) (hact k hwk), hspan⟩

/-- Theorem 18: Constructive `F_2` Farkas / Dual-Vector Rejection Soundness for Monotone Span Programs. -/
theorem c7kw_msp_farkas_dual_sound {n r c : Nat} (P : C7KWMonSpanProg n r c)
    (x : Assignment n) (u : Fin c → Bool)
    (htgt : c7kw_dot_f2 c P.target u = true)
    (horth : ∀ k : Fin r, x (P.label k) = true → c7kw_dot_f2 c (P.mat k) u = false) :
    ¬ c7kw_msp_accepts P x := by
  rintro ⟨w, hact, hspan⟩
  have h1 : c7kw_dot_f2 c P.target u =
      c7kw_xor_fin c (fun j => c7kw_xor_fin r (fun k => w k && P.mat k j) && u j) := by
    unfold c7kw_dot_f2
    exact c7kw_xorFin_ext c _ _ (fun j => by rw [hspan j])
  have h2 : c7kw_xor_fin c (fun j => c7kw_xor_fin r (fun k => w k && P.mat k j) && u j) =
      c7kw_xor_fin c (fun j => c7kw_xor_fin r (fun k => w k && (P.mat k j && u j))) := by
    apply c7kw_xorFin_ext
    intro j
    rw [← c7kw_xorFin_and_right r (u j) (fun k => w k && P.mat k j)]
    apply c7kw_xorFin_ext
    intro k
    exact Bool.and_assoc (w k) (P.mat k j) (u j)
  have h3 : c7kw_xor_fin c (fun j => c7kw_xor_fin r (fun k => w k && (P.mat k j && u j))) =
      c7kw_xor_fin r (fun k => c7kw_xor_fin c (fun j => w k && (P.mat k j && u j))) :=
    (c7kw_xorFin_swap r c (fun k j => w k && (P.mat k j && u j))).symm
  have h4 : c7kw_xor_fin r (fun k => c7kw_xor_fin c (fun j => w k && (P.mat k j && u j))) = false := by
    rw [← c7kw_xorFin_zero r]
    apply c7kw_xorFin_ext
    intro k
    rw [c7kw_xorFin_and_left c (w k) (fun j => P.mat k j && u j)]
    cases hwk : w k
    · rfl
    · have hxk := hact k hwk
      have hzk := horth k hxk
      unfold c7kw_dot_f2 at hzk
      simp only [Bool.true_and, hzk]
  rw [h1, h2, h3, h4] at htgt
  cases htgt

/-- Theorem 19: Algebraic `F_2` Field Obstruction for `MAJ_3` in Arbitrary Dimension `c`:
    No 4-row `F_2` Monotone Span Program with label multiplicities `(2, 1, 1)` computes `MAJ_3`. -/
theorem c7kw_maj3_f2_no_size4_msp {c : Nat} (P : C7KWMonSpanProg 3 4 c)
    (hL0 : P.label ⟨0, by decide⟩ = ⟨0, by decide⟩)
    (hL1 : P.label ⟨1, by decide⟩ = ⟨0, by decide⟩)
    (hL2 : P.label ⟨2, by decide⟩ = ⟨1, by decide⟩)
    (hL3 : P.label ⟨3, by decide⟩ = ⟨2, by decide⟩)
    (hspec : ∀ x : Assignment 3, c7kw_msp_accepts P x ↔ c7kw_maj3 x = true) :
    False := by
  have h100 : ¬ c7kw_msp_accepts P (c7kw_assign3 true false false) := by
    intro h; have := (hspec _).mp h; cases this
  have h010 : ¬ c7kw_msp_accepts P (c7kw_assign3 false true false) := by
    intro h; have := (hspec _).mp h; cases this
  have h001 : ¬ c7kw_msp_accepts P (c7kw_assign3 false false true) := by
    intro h; have := (hspec _).mp h; cases this
  have h011 : c7kw_msp_accepts P (c7kw_assign3 false true true) := (hspec _).mpr rfl
  have h110 : c7kw_msp_accepts P (c7kw_assign3 true true false) := (hspec _).mpr rfl
  have h101 : c7kw_msp_accepts P (c7kw_assign3 true false true) := (hspec _).mpr rfl
  rcases h011 with ⟨w1, hw1_act, hw1_span⟩
  have hw1_0 : w1 ⟨0, by decide⟩ = false := by
    cases h : w1 ⟨0, by decide⟩
    · rfl
    · have := hw1_act ⟨0, by decide⟩ h; rw [hL0] at this; cases this
  have hw1_1 : w1 ⟨1, by decide⟩ = false := by
    cases h : w1 ⟨1, by decide⟩
    · rfl
    · have := hw1_act ⟨1, by decide⟩ h; rw [hL1] at this; cases this
  have hw1_2 : w1 ⟨2, by decide⟩ = true := by
    cases h2 : w1 ⟨2, by decide⟩
    · exfalso
      apply h001
      refine ⟨w1, ?_, hw1_span⟩
      intro k hk
      rcases k with ⟨v, hv⟩
      match v with
      | 0 => rw [hw1_0] at hk; cases hk
      | 1 => rw [hw1_1] at hk; cases hk
      | 2 => rw [h2] at hk; cases hk
      | 3 => rw [hL3]; rfl
      | v + 4 => omega
    · rfl
  have hw1_3 : w1 ⟨3, by decide⟩ = true := by
    cases h3 : w1 ⟨3, by decide⟩
    · exfalso
      apply h010
      refine ⟨w1, ?_, hw1_span⟩
      intro k hk
      rcases k with ⟨v, hv⟩
      match v with
      | 0 => rw [hw1_0] at hk; cases hk
      | 1 => rw [hw1_1] at hk; cases hk
      | 2 => rw [hL2]; rfl
      | 3 => rw [h3] at hk; cases hk
      | v + 4 => omega
    · rfl
  have h23 : ∀ j : Fin c, xor (P.mat ⟨2, by decide⟩ j) (P.mat ⟨3, by decide⟩ j) = P.target j := by
    intro j
    have hs := hw1_span j
    rw [c7kw_xorFin4] at hs
    rw [hw1_0, hw1_1, hw1_2, hw1_3] at hs
    simp only [Bool.false_and, Bool.true_and, Bool.false_xor] at hs
    exact hs
  rcases h110 with ⟨w2, hw2_act, hw2_span⟩
  have hw2_3 : w2 ⟨3, by decide⟩ = false := by
    cases h : w2 ⟨3, by decide⟩
    · rfl
    · have := hw2_act ⟨3, by decide⟩ h; rw [hL3] at this; cases this
  have hw2_2 : w2 ⟨2, by decide⟩ = true := by
    cases h2 : w2 ⟨2, by decide⟩
    · exfalso
      apply h100
      refine ⟨w2, ?_, hw2_span⟩
      intro k hk
      rcases k with ⟨v, hv⟩
      match v with
      | 0 => rw [hL0]; rfl
      | 1 => rw [hL1]; rfl
      | 2 => rw [h2] at hk; cases hk
      | 3 => rw [hw2_3] at hk; cases hk
      | v + 4 => omega
    · rfl
  rcases h101 with ⟨w3, hw3_act, hw3_span⟩
  have hw3_2 : w3 ⟨2, by decide⟩ = false := by
    cases h : w3 ⟨2, by decide⟩
    · rfl
    · have := hw3_act ⟨2, by decide⟩ h; rw [hL2] at this; cases this
  have hw3_3 : w3 ⟨3, by decide⟩ = true := by
    cases h3 : w3 ⟨3, by decide⟩
    · exfalso
      apply h100
      refine ⟨w3, ?_, hw3_span⟩
      intro k hk
      rcases k with ⟨v, hv⟩
      match v with
      | 0 => rw [hL0]; rfl
      | 1 => rw [hL1]; rfl
      | 2 => rw [hw3_2] at hk; cases hk
      | 3 => rw [h3] at hk; cases hk
      | v + 4 => omega
    · rfl
  let w0 : Fin 4 → Bool := fun k =>
    match k.val with
    | 0 => xor (w2 ⟨0, by decide⟩) (w3 ⟨0, by decide⟩)
    | 1 => xor (w2 ⟨1, by decide⟩) (w3 ⟨1, by decide⟩)
    | _ => false
  apply h100
  refine ⟨w0, ?_, ?_⟩
  · intro k hk
    rcases k with ⟨v, hv⟩
    match v with
    | 0 => rw [hL0]; rfl
    | 1 => rw [hL1]; rfl
    | 2 => cases hk
    | 3 => cases hk
    | v + 4 => omega
  · intro j
    have hs2 := hw2_span j
    have hs3 := hw3_span j
    rw [c7kw_xorFin4] at hs2 hs3 ⊢
    dsimp only [w0] at hs2 hs3 ⊢
    rw [hw2_2, hw2_3] at hs2
    rw [hw3_2, hw3_3] at hs3
    simp only [Bool.false_and, Bool.true_and] at hs2 hs3 ⊢
    exact c7kw_f2_combine _ _ _ _ _ _ _ _ _ (h23 j) hs2 hs3

end PnpLab
