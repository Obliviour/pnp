/-
  PnpLab.FineGrainedSeth — Constructive Fine-Grained Complexity Kernel (Campaign 7, Wave 48)

  Zero-dependency constructive formalization over Lean 4.14.0 Init + PnpLab.Basic ONLY
  (zero Classical.choice, zero sorry, zero native_decide, zero custom axioms).

  Four formal domains (15 public constructive theorems, all c7fg_/C7FG prefixed):
    1. Williams k-SAT <-> 2-OV and general k-way split-and-list k-SAT <-> k-OV (SETH)
    2. Roditty-Vassilevska Williams OV -> Graph Diameter (2 vs 3) and ABW OV -> LCS
    3. Patrascu Conv3SUM <-> Zero-Triangle and APSP Min-Plus / Negative-Triangle / Metricity
    4. Planted k-XOR over GF(2) (linearity, noise weight, Gaussian soundness) and k-SUM over Int
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Domain 1: Williams k-SAT <-> 2-OV & General k-OV Split-and-List (SETH) -/

/-- Boolean orthogonality check on two equal-length coordinate vectors (`u_j && v_j = false` for all `j`). -/
def c7fg_vec_orth2 : List Bool → List Bool → Bool
  | [], [] => true
  | x :: xs, y :: ys => !(x && y) && c7fg_vec_orth2 xs ys
  | _, _ => false

/-- Combine a left assignment on `Fin n₁` and right assignment on `Fin n₂` into `Assignment (n₁ + n₂)`. -/
def c7fg_split_combine {n₁ n₂ : Nat} (aL : Assignment n₁) (aR : Assignment n₂) :
    Assignment (n₁ + n₂) :=
  fun i => if h : i.val < n₁ then aL ⟨i.val, h⟩ else aR ⟨i.val - n₁, by omega⟩

/-- Project an assignment on `Fin (n₁ + n₂)` to its left block `Fin n₁`. -/
def c7fg_split_left {n₁ n₂ : Nat} (a : Assignment (n₁ + n₂)) : Assignment n₁ :=
  fun i => a ⟨i.val, by omega⟩

/-- Project an assignment on `Fin (n₁ + n₂)` to its right block `Fin n₂`. -/
def c7fg_split_right {n₁ n₂ : Nat} (a : Assignment (n₁ + n₂)) : Assignment n₂ :=
  fun j => a ⟨n₁ + j.val, by omega⟩

/-- Check whether literal `l` belongs to the left block and is satisfied by `aL`. -/
def c7fg_lit_left {n₁ n₂ : Nat} (aL : Assignment n₁) (l : Lit (n₁ + n₂)) : Bool :=
  if h : l.1.val < n₁ then aL ⟨l.1.val, h⟩ == l.2 else false

/-- Check whether literal `l` belongs to the right block and is satisfied by `aR`. -/
def c7fg_lit_right {n₁ n₂ : Nat} (aR : Assignment n₂) (l : Lit (n₁ + n₂)) : Bool :=
  if _ : l.1.val < n₁ then false else aR ⟨l.1.val - n₁, by omega⟩ == l.2

/-- Left OV vector for Williams 2-way split: coordinate `c` is `true` iff `aL` fails to satisfy clause `c`. -/
def c7fg_ov_vec_left {n₁ n₂ : Nat} (φ : CNF (n₁ + n₂)) (aL : Assignment n₁) : List Bool :=
  φ.map (fun c => !(c.any (c7fg_lit_left aL)))

/-- Right OV vector for Williams 2-way split: coordinate `c` is `true` iff `aR` fails to satisfy clause `c`. -/
def c7fg_ov_vec_right {n₁ n₂ : Nat} (φ : CNF (n₁ + n₂)) (aR : Assignment n₂) : List Bool :=
  φ.map (fun c => !(c.any (c7fg_lit_right aR)))

/-- Merge `k` block assignments according to partition map `part : Fin n → Fin k`. -/
def c7fg_merge_k {n k : Nat} (part : Fin n → Fin k) (asgn : Fin k → Assignment n) : Assignment n :=
  fun i => asgn (part i) i

/-- Check whether literal `l` lies in block `p` and is satisfied by `ap`. -/
def c7fg_lit_sat_part {n k : Nat} (part : Fin n → Fin k) (p : Fin k)
    (ap : Assignment n) (l : Lit n) : Bool :=
  (part l.1 == p) && evalLit ap l

/-- Coordinate bit for block `p` on clause `c`: `true` iff block `p` fails to satisfy `c`. -/
def c7fg_clause_fails_part {n k : Nat} (part : Fin n → Fin k) (p : Fin k)
    (ap : Assignment n) (c : Clause n) : Bool :=
  !(c.any (c7fg_lit_sat_part part p ap))

/-- Constructive existential disjunction over `Fin k`. -/
def c7fg_any_fin : (k : Nat) → (Fin k → Bool) → Bool
  | 0, _ => false
  | k + 1, f => f ⟨0, Nat.zero_lt_succ k⟩ || c7fg_any_fin k (fun i => f i.succ)

/-- `k`-way coordinate orthogonality: at least one of the `k` bits is `false` (product = 0). -/
def c7fg_k_coord_orth (k : Nat) (bits : Fin k → Bool) : Bool :=
  c7fg_any_fin k (fun p => !(bits p))

private theorem c7fg_evalLit_split {n₁ n₂ : Nat} (aL : Assignment n₁) (aR : Assignment n₂)
    (l : Lit (n₁ + n₂)) :
    evalLit (c7fg_split_combine aL aR) l = (c7fg_lit_left aL l || c7fg_lit_right aR l) := by
  unfold evalLit c7fg_split_combine c7fg_lit_left c7fg_lit_right
  by_cases h : l.1.val < n₁
  · simp [h]
  · simp [h]

private theorem c7fg_evalClause_split {n₁ n₂ : Nat} (aL : Assignment n₁) (aR : Assignment n₂)
    (c : Clause (n₁ + n₂)) :
    evalClause (c7fg_split_combine aL aR) c =
      (c.any (c7fg_lit_left aL) || c.any (c7fg_lit_right aR)) := by
  induction c with
  | nil => rfl
  | cons l ls ih =>
    unfold evalClause at ih ⊢
    simp only [List.any_cons, c7fg_evalLit_split, ih]
    cases c7fg_lit_left aL l <;> cases c7fg_lit_right aR l <;>
      cases ls.any (c7fg_lit_left aL) <;> cases ls.any (c7fg_lit_right aR) <;> rfl

private theorem c7fg_split_combine_proj {n₁ n₂ : Nat} (a : Assignment (n₁ + n₂))
    (i : Fin (n₁ + n₂)) :
    c7fg_split_combine (c7fg_split_left a) (c7fg_split_right a) i = a i := by
  unfold c7fg_split_combine c7fg_split_left c7fg_split_right
  by_cases h : i.val < n₁
  · simp only [dif_pos h]
  · simp only [dif_neg h]
    have heq : (⟨n₁ + (i.val - n₁), by omega⟩ : Fin (n₁ + n₂)) = i := by
      apply Fin.ext
      dsimp
      omega
    rw [heq]

private theorem c7fg_evalLit_proj {n₁ n₂ : Nat} (a : Assignment (n₁ + n₂)) (l : Lit (n₁ + n₂)) :
    evalLit (c7fg_split_combine (c7fg_split_left a) (c7fg_split_right a)) l = evalLit a l := by
  unfold evalLit
  rw [c7fg_split_combine_proj]

private theorem c7fg_evalClause_proj {n₁ n₂ : Nat} (a : Assignment (n₁ + n₂)) (c : Clause (n₁ + n₂)) :
    evalClause (c7fg_split_combine (c7fg_split_left a) (c7fg_split_right a)) c = evalClause a c := by
  induction c with
  | nil => rfl
  | cons l ls ih =>
    unfold evalClause at ih ⊢
    simp only [List.any_cons, c7fg_evalLit_proj, ih]

private theorem c7fg_verify_proj {n₁ n₂ : Nat} (φ : CNF (n₁ + n₂)) (a : Assignment (n₁ + n₂)) :
    verifySolution φ (c7fg_split_combine (c7fg_split_left a) (c7fg_split_right a)) =
      verifySolution φ a := by
  induction φ with
  | nil => rfl
  | cons c cs ih =>
    unfold verifySolution at ih ⊢
    simp only [List.all_cons, c7fg_evalClause_proj, ih]

/-- Theorem 1: Williams 2-way split OV orthogonality holds iff `verifySolution` accepts the combined assignment. -/
theorem c7fg_williams_2ov_verify_iff {n₁ n₂ : Nat} (φ : CNF (n₁ + n₂))
    (aL : Assignment n₁) (aR : Assignment n₂) :
    c7fg_vec_orth2 (c7fg_ov_vec_left φ aL) (c7fg_ov_vec_right φ aR) = true ↔
    verifySolution φ (c7fg_split_combine aL aR) = true := by
  induction φ with
  | nil =>
    simp [c7fg_ov_vec_left, c7fg_ov_vec_right, c7fg_vec_orth2, verifySolution]
  | cons c cs ih =>
    simp only [c7fg_ov_vec_left, c7fg_ov_vec_right, List.map_cons, c7fg_vec_orth2,
      verifySolution, List.all_cons, Bool.and_eq_true] at ih ⊢
    rw [c7fg_evalClause_split]
    have hdem : (!(!(c.any (c7fg_lit_left aL)) && !(c.any (c7fg_lit_right aR)))) =
        (c.any (c7fg_lit_left aL) || c.any (c7fg_lit_right aR)) := by
      cases c.any (c7fg_lit_left aL) <;> cases c.any (c7fg_lit_right aR) <;> rfl
    rw [hdem]
    exact ⟨fun ⟨h1, h2⟩ => ⟨h1, ih.mp h2⟩, fun ⟨h1, h2⟩ => ⟨h1, ih.mpr h2⟩⟩

/-- Theorem 2: Exact SAT <-> 2-OV existential equivalence under Williams split-and-list. -/
theorem c7fg_williams_2ov_sat_iff {n₁ n₂ : Nat} (φ : CNF (n₁ + n₂)) :
    Satisfiable φ ↔
    ∃ (aL : Assignment n₁) (aR : Assignment n₂),
      c7fg_vec_orth2 (c7fg_ov_vec_left φ aL) (c7fg_ov_vec_right φ aR) = true := by
  constructor
  · rintro ⟨a, ha⟩
    refine ⟨c7fg_split_left a, c7fg_split_right a, ?_⟩
    rw [c7fg_williams_2ov_verify_iff, c7fg_verify_proj]
    exact (verifySolution_eq_true φ a).mpr ha
  · rintro ⟨aL, aR, horth⟩
    exact satisfiable_of_verify ((c7fg_williams_2ov_verify_iff φ aL aR).mp horth)

private theorem c7fg_any_fin_eq_true :
    ∀ (k : Nat) (f : Fin k → Bool),
      c7fg_any_fin k f = true ↔ ∃ p : Fin k, f p = true
  | 0, _ => by
    constructor
    · intro h; simp [c7fg_any_fin] at h
    · rintro ⟨p, _⟩; exact Fin.elim0 p
  | k + 1, f => by
    simp only [c7fg_any_fin, Bool.or_eq_true, c7fg_any_fin_eq_true k]
    constructor
    · intro h
      cases h with
      | inl h0 => exact ⟨⟨0, Nat.zero_lt_succ k⟩, h0⟩
      | inr htail =>
        rcases htail with ⟨p, hp⟩
        exact ⟨p.succ, hp⟩
    · rintro ⟨p, hp⟩
      refine Fin.cases ?_ ?_ p hp
      · intro h0; exact Or.inl h0
      · intro q hq; exact Or.inr ⟨q, hq⟩

/-- Theorem 3: Generalized `k`-way split-and-list verification iff `k`-OV orthogonality on every clause. -/
theorem c7fg_k_split_verify_iff {n k : Nat} (part : Fin n → Fin k)
    (asgn : Fin k → Assignment n) (φ : CNF n) :
    verifySolution φ (c7fg_merge_k part asgn) = true ↔
    ∀ c ∈ φ, c7fg_k_coord_orth k (fun p => c7fg_clause_fails_part part p (asgn p) c) = true := by
  rw [verifySolution_eq_true]
  constructor
  · intro hsat c hc
    rcases hsat c hc with ⟨l, hl, hlit⟩
    unfold c7fg_k_coord_orth
    rw [c7fg_any_fin_eq_true]
    refine ⟨part l.1, ?_⟩
    unfold c7fg_clause_fails_part
    simp only [Bool.not_not, List.any_eq_true]
    refine ⟨l, hl, ?_⟩
    unfold c7fg_lit_sat_part
    simp [evalLit_eq_true]
    exact hlit
  · intro horth c hc
    have hc' := horth c hc
    unfold c7fg_k_coord_orth at hc'
    rw [c7fg_any_fin_eq_true] at hc'
    rcases hc' with ⟨p, hp⟩
    unfold c7fg_clause_fails_part at hp
    simp only [Bool.not_not, List.any_eq_true] at hp
    rcases hp with ⟨l, hl, hlp⟩
    unfold c7fg_lit_sat_part at hlp
    simp only [Bool.and_eq_true, beq_iff_eq, evalLit_eq_true] at hlp
    rcases hlp with ⟨hpart, heval⟩
    refine ⟨l, hl, ?_⟩
    unfold c7fg_merge_k
    rw [hpart]
    exact heval

/-- Theorem 4: Exact `Satisfiable φ <-> ∃ k-OV tuple` equivalence for arbitrary `k`-way partition. -/
theorem c7fg_k_split_sat_iff {n k : Nat} (part : Fin n → Fin k) (φ : CNF n) :
    Satisfiable φ ↔
    ∃ asgn : Fin k → Assignment n,
      ∀ c ∈ φ, c7fg_k_coord_orth k (fun p => c7fg_clause_fails_part part p (asgn p) c) = true := by
  constructor
  · rintro ⟨a, ha⟩
    refine ⟨fun _ => a, ?_⟩
    have hv : verifySolution φ (c7fg_merge_k part (fun _ => a)) = true :=
      (verifySolution_eq_true φ a).mpr ha
    exact (c7fg_k_split_verify_iff part (fun _ => a) φ).mp hv
  · rintro ⟨asgn, horth⟩
    exact satisfiable_of_verify ((c7fg_k_split_verify_iff part asgn φ).mpr horth)

/-! ### Domain 2: OV -> Graph Diameter (2 vs 3) & OV -> LCS Reductions -/

/-- Vertex set of the Roditty-Vassilevska Williams `OV -> Diameter (2 vs 3)` split graph. -/
inductive C7FGDiamVert (nA nB d : Nat) : Type
  | vA : Fin nA → C7FGDiamVert nA nB d
  | vB : Fin nB → C7FGDiamVert nA nB d
  | vC : Fin d → C7FGDiamVert nA nB d
  | hA : C7FGDiamVert nA nB d
  | hB : C7FGDiamVert nA nB d

/-- Symmetric adjacency predicate of the Roditty-Vassilevska Williams split graph. -/
def c7fg_diam_adj {nA nB d : Nat} (A : Fin nA → Fin d → Bool) (B : Fin nB → Fin d → Bool) :
    C7FGDiamVert nA nB d → C7FGDiamVert nA nB d → Bool
  | .vA i, .vC r => A i r
  | .vC r, .vA i => A i r
  | .vB j, .vC r => B j r
  | .vC r, .vB j => B j r
  | .vA _, .hA => true
  | .hA, .vA _ => true
  | .vB _, .hB => true
  | .hB, .vB _ => true
  | .vC _, .hA => true
  | .hA, .vC _ => true
  | .vC _, .hB => true
  | .hB, .vC _ => true
  | .hA, .hB => true
  | .hB, .hA => true
  | _, _ => false

/-- Graph distance at most 2 predicate. -/
def c7fg_dist_le2 {V : Type} (adj : V → V → Bool) (u v : V) : Prop :=
  u = v ∨ adj u v = true ∨ ∃ w : V, adj u w = true ∧ adj w v = true

/-- Graph distance at most 3 predicate. -/
def c7fg_dist_le3 {V : Type} (adj : V → V → Bool) (u v : V) : Prop :=
  c7fg_dist_le2 adj u v ∨
    ∃ w₁ w₂ : V, adj u w₁ = true ∧ adj w₁ w₂ = true ∧ adj w₂ v = true

/-- Coordinate-wise orthogonality for `Fin d → Bool` vectors. -/
def c7fg_fin_orth {d : Nat} (u v : Fin d → Bool) : Prop :=
  ∀ r : Fin d, (u r && v r) = false

/-- Theorem 5: In the Roditty-VW split graph, `(vA i, vB j)` has distance > 2 iff `A i` and `B j` are orthogonal. -/
theorem c7fg_ov_diam_pair_iff {nA nB d : Nat}
    (A : Fin nA → Fin d → Bool) (B : Fin nB → Fin d → Bool)
    (i : Fin nA) (j : Fin nB) :
    (¬ c7fg_dist_le2 (c7fg_diam_adj A B) (.vA i) (.vB j)) ↔
    c7fg_fin_orth (A i) (B j) := by
  constructor
  · intro hnot r
    cases hA : A i r
    · rfl
    · cases hB : B j r
      · rfl
      · exfalso
        apply hnot
        exact Or.inr (Or.inr ⟨.vC r, hA, hB⟩)
  · intro horth hd2
    rcases hd2 with heq | hadj | ⟨w, hw1, hw2⟩
    · cases heq
    · simp [c7fg_diam_adj] at hadj
    · cases w with
      | vA _ => simp [c7fg_diam_adj] at hw1
      | vB _ => simp [c7fg_diam_adj] at hw1
      | vC r =>
        simp only [c7fg_diam_adj] at hw1 hw2
        have hr := horth r
        rw [hw1, hw2] at hr
        cases hr
      | hA => simp [c7fg_diam_adj] at hw2
      | hB => simp [c7fg_diam_adj] at hw1

/-- Theorem 6: Global Diameter 2-vs-3 equivalence for the Roditty-VW reduction (every pair is at distance <= 3,
    and every pair is at distance <= 2 iff no orthogonal pair exists). -/
theorem c7fg_ov_diam_2_vs_3_iff {nA nB d : Nat}
    (A : Fin nA → Fin d → Bool) (B : Fin nB → Fin d → Bool) :
    (∀ u v : C7FGDiamVert nA nB d, c7fg_dist_le3 (c7fg_diam_adj A B) u v) ∧
    ((∀ u v : C7FGDiamVert nA nB d, c7fg_dist_le2 (c7fg_diam_adj A B) u v) ↔
     ∀ (i : Fin nA) (j : Fin nB), ∃ r : Fin d, A i r = true ∧ B j r = true) := by
  constructor
  · intro u v
    cases u with
    | vA i =>
      cases v with
      | vA _ => exact Or.inl (Or.inr (Or.inr ⟨.hA, rfl, rfl⟩))
      | vB _ => exact Or.inr ⟨.hA, .hB, rfl, rfl, rfl⟩
      | vC _ => exact Or.inl (Or.inr (Or.inr ⟨.hA, rfl, rfl⟩))
      | hA => exact Or.inl (Or.inr (Or.inl rfl))
      | hB => exact Or.inl (Or.inr (Or.inr ⟨.hA, rfl, rfl⟩))
    | vB j =>
      cases v with
      | vA _ => exact Or.inr ⟨.hB, .hA, rfl, rfl, rfl⟩
      | vB _ => exact Or.inl (Or.inr (Or.inr ⟨.hB, rfl, rfl⟩))
      | vC _ => exact Or.inl (Or.inr (Or.inr ⟨.hB, rfl, rfl⟩))
      | hA => exact Or.inl (Or.inr (Or.inr ⟨.hB, rfl, rfl⟩))
      | hB => exact Or.inl (Or.inr (Or.inl rfl))
    | vC r =>
      cases v with
      | vA _ => exact Or.inl (Or.inr (Or.inr ⟨.hA, rfl, rfl⟩))
      | vB _ => exact Or.inl (Or.inr (Or.inr ⟨.hB, rfl, rfl⟩))
      | vC _ => exact Or.inl (Or.inr (Or.inr ⟨.hA, rfl, rfl⟩))
      | hA => exact Or.inl (Or.inr (Or.inl rfl))
      | hB => exact Or.inl (Or.inr (Or.inl rfl))
    | hA =>
      cases v with
      | vA _ => exact Or.inl (Or.inr (Or.inl rfl))
      | vB _ => exact Or.inl (Or.inr (Or.inr ⟨.hB, rfl, rfl⟩))
      | vC _ => exact Or.inl (Or.inr (Or.inl rfl))
      | hA => exact Or.inl (Or.inl rfl)
      | hB => exact Or.inl (Or.inr (Or.inl rfl))
    | hB =>
      cases v with
      | vA _ => exact Or.inl (Or.inr (Or.inr ⟨.hA, rfl, rfl⟩))
      | vB _ => exact Or.inl (Or.inr (Or.inl rfl))
      | vC _ => exact Or.inl (Or.inr (Or.inl rfl))
      | hA => exact Or.inl (Or.inr (Or.inl rfl))
      | hB => exact Or.inl (Or.inl rfl)
  · constructor
    · intro hall i j
      rcases hall (.vA i) (.vB j) with heq | hadj | ⟨w, hw1, hw2⟩
      · cases heq
      · simp [c7fg_diam_adj] at hadj
      · cases w with
        | vA _ => simp [c7fg_diam_adj] at hw1
        | vB _ => simp [c7fg_diam_adj] at hw1
        | vC r => exact ⟨r, hw1, hw2⟩
        | hA => simp [c7fg_diam_adj] at hw2
        | hB => simp [c7fg_diam_adj] at hw1
    · intro hnonorth u v
      cases u with
      | vA i =>
        cases v with
        | vA _ => exact Or.inr (Or.inr ⟨.hA, rfl, rfl⟩)
        | vB j =>
          rcases hnonorth i j with ⟨r, hAr, hBr⟩
          exact Or.inr (Or.inr ⟨.vC r, hAr, hBr⟩)
        | vC _ => exact Or.inr (Or.inr ⟨.hA, rfl, rfl⟩)
        | hA => exact Or.inr (Or.inl rfl)
        | hB => exact Or.inr (Or.inr ⟨.hA, rfl, rfl⟩)
      | vB j =>
        cases v with
        | vA i =>
          rcases hnonorth i j with ⟨r, hAr, hBr⟩
          exact Or.inr (Or.inr ⟨.vC r, hBr, hAr⟩)
        | vB _ => exact Or.inr (Or.inr ⟨.hB, rfl, rfl⟩)
        | vC _ => exact Or.inr (Or.inr ⟨.hB, rfl, rfl⟩)
        | hA => exact Or.inr (Or.inr ⟨.hB, rfl, rfl⟩)
        | hB => exact Or.inr (Or.inl rfl)
      | vC r =>
        cases v with
        | vA _ => exact Or.inr (Or.inr ⟨.hA, rfl, rfl⟩)
        | vB _ => exact Or.inr (Or.inr ⟨.hB, rfl, rfl⟩)
        | vC _ => exact Or.inr (Or.inr ⟨.hA, rfl, rfl⟩)
        | hA => exact Or.inr (Or.inl rfl)
        | hB => exact Or.inr (Or.inl rfl)
      | hA =>
        cases v with
        | vA _ => exact Or.inr (Or.inl rfl)
        | vB _ => exact Or.inr (Or.inr ⟨.hB, rfl, rfl⟩)
        | vC _ => exact Or.inr (Or.inl rfl)
        | hA => exact Or.inl rfl
        | hB => exact Or.inr (Or.inl rfl)
      | hB =>
        cases v with
        | vA _ => exact Or.inr (Or.inr ⟨.hA, rfl, rfl⟩)
        | vB _ => exact Or.inr (Or.inl rfl)
        | vC _ => exact Or.inr (Or.inl rfl)
        | hA => exact Or.inr (Or.inl rfl)
        | hB => exact Or.inl rfl

/-- Constructive inductive subsequence relation on lists. -/
inductive C7FGSubseq {α : Type} : List α → List α → Prop
  | nil : C7FGSubseq [] []
  | skip {xs ys : List α} (b : α) : C7FGSubseq xs ys → C7FGSubseq xs (b :: ys)
  | take {xs ys : List α} (a : α) : C7FGSubseq xs ys → C7FGSubseq (a :: xs) (a :: ys)

/-- ABW coordinate gadget for vector `A` at coordinate `r`. -/
def c7fg_lcs_gadA (r : Nat) (x : Bool) : List (Nat × Bool) :=
  if x then [(r, true), (r, false)] else [(r, false), (r, true), (r, false)]

/-- ABW coordinate gadget for vector `B` at coordinate `r`. -/
def c7fg_lcs_gadB (r : Nat) (y : Bool) : List (Nat × Bool) :=
  if y then [(r, false), (r, true)] else [(r, true), (r, false)]

/-- Encode vector `u` into coordinate-tagged LCS string starting at index `r`. -/
def c7fg_lcs_encA_from (r : Nat) : List Bool → List (Nat × Bool)
  | [] => []
  | x :: xs => c7fg_lcs_gadA r x ++ c7fg_lcs_encA_from (r + 1) xs

/-- Encode vector `v` into coordinate-tagged LCS string starting at index `r`. -/
def c7fg_lcs_encB_from (r : Nat) : List Bool → List (Nat × Bool)
  | [] => []
  | y :: ys => c7fg_lcs_gadB r y ++ c7fg_lcs_encB_from (r + 1) ys

/-- Top-level ABW vector encoding for `A`. -/
def c7fg_lcs_encA (u : List Bool) : List (Nat × Bool) :=
  c7fg_lcs_encA_from 0 u

/-- Top-level ABW vector encoding for `B`. -/
def c7fg_lcs_encB (v : List Bool) : List (Nat × Bool) :=
  c7fg_lcs_encB_from 0 v

/-- Number of coordinate positions where both `u` and `v` are `true` (inner product over `Nat`). -/
def c7fg_dot_ones : List Bool → List Bool → Nat
  | x :: xs, y :: ys => (if x && y then 1 else 0) + c7fg_dot_ones xs ys
  | _, _ => 0

private theorem c7fg_subseq_length {α : Type} {xs ys : List α} (h : C7FGSubseq xs ys) :
    xs.length ≤ ys.length := by
  induction h with
  | nil => exact Nat.le_refl 0
  | skip _ _ ih => simp only [List.length_cons]; omega
  | take _ _ ih => simp only [List.length_cons]; omega

private theorem c7fg_subseq_eq_of_length_eq {α : Type} {xs ys : List α}
    (h : C7FGSubseq xs ys) (hlen : xs.length = ys.length) : xs = ys := by
  induction h with
  | nil => rfl
  | skip _ hsub _ =>
    have hle := c7fg_subseq_length hsub
    simp only [List.length_cons] at hlen
    exact False.elim (Nat.not_lt_of_ge hle (by rw [hlen]; exact Nat.lt_succ_self _))
  | take a _ ih =>
    simp only [List.length_cons] at hlen
    rw [ih (Nat.succ.inj hlen)]

private theorem c7fg_subseq_filter {α : Type} (p : α → Bool) {xs ys : List α}
    (h : C7FGSubseq xs ys) : C7FGSubseq (xs.filter p) (ys.filter p) := by
  induction h with
  | nil => exact C7FGSubseq.nil
  | skip b _ ih =>
    simp only [List.filter_cons]
    cases p b
    · exact ih
    · exact C7FGSubseq.skip b ih
  | take a _ ih =>
    simp only [List.filter_cons]
    cases p a
    · exact ih
    · exact C7FGSubseq.take a ih

private theorem c7fg_subseq_append {α : Type} {xs₁ ys₁ xs₂ ys₂ : List α}
    (h1 : C7FGSubseq xs₁ ys₁) (h2 : C7FGSubseq xs₂ ys₂) :
    C7FGSubseq (xs₁ ++ xs₂) (ys₁ ++ ys₂) := by
  induction h1 with
  | nil => exact h2
  | skip b _ ih => exact C7FGSubseq.skip b ih
  | take a _ ih => exact C7FGSubseq.take a ih

private theorem c7fg_filter_len_split {α : Type} (p : α → Bool) (w : List α) :
    (w.filter p).length + (w.filter (fun z => !p z)).length = w.length := by
  induction w with
  | nil => rfl
  | cons a ws ih =>
    simp only [List.filter_cons, List.length_cons]
    cases p a
    · simp only [Bool.false_eq_true, ite_false, Bool.not_false, ite_true, List.length_cons]
      rw [← ih]
      exact Nat.add_succ _ _
    · simp only [ite_true, Bool.not_true, Bool.false_eq_true, ite_false, List.length_cons]
      rw [← ih]
      exact Nat.succ_add _ _

private theorem c7fg_filter_eq_of_all {α : Type} (p : α → Bool) (xs : List α)
    (hall : ∀ z ∈ xs, p z = true) : xs.filter p = xs := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    have ha : p a = true := hall a (List.mem_cons_self a as)
    have has : ∀ z ∈ as, p z = true := fun z hz => hall z (List.mem_cons_of_mem a hz)
    simp [List.filter_cons, ha, ih has]

private theorem c7fg_filter_nil_of_none {α : Type} (p : α → Bool) (xs : List α)
    (hnone : ∀ z ∈ xs, p z = false) : xs.filter p = [] := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    have ha : p a = false := hnone a (List.mem_cons_self a as)
    have has : ∀ z ∈ as, p z = false := fun z hz => hnone z (List.mem_cons_of_mem a hz)
    simp [List.filter_cons, ha, ih has]

private theorem c7fg_encA_from_ge (r : Nat) (xs : List Bool) :
    ∀ z ∈ c7fg_lcs_encA_from r xs, r ≤ z.1 := by
  induction xs generalizing r with
  | nil => intro z hz; cases hz
  | cons x xs ih =>
    intro z hz
    simp only [c7fg_lcs_encA_from, List.mem_append] at hz
    cases hz with
    | inl hgad =>
      cases x <;> simp [c7fg_lcs_gadA] at hgad
      · rcases hgad with rfl | rfl | rfl <;> exact Nat.le_refl r
      · rcases hgad with rfl | rfl <;> exact Nat.le_refl r
    | inr hrest =>
      have hge := ih (r + 1) z hrest
      omega

private theorem c7fg_encB_from_ge (r : Nat) (ys : List Bool) :
    ∀ z ∈ c7fg_lcs_encB_from r ys, r ≤ z.1 := by
  induction ys generalizing r with
  | nil => intro z hz; cases hz
  | cons y ys ih =>
    intro z hz
    simp only [c7fg_lcs_encB_from, List.mem_append] at hz
    cases hz with
    | inl hgad =>
      cases y <;> simp [c7fg_lcs_gadB] at hgad <;>
        (rcases hgad with rfl | rfl <;> exact Nat.le_refl r)
    | inr hrest =>
      have hge := ih (r + 1) z hrest
      omega

private theorem c7fg_gadA_fst (r : Nat) (x : Bool) :
    ∀ z ∈ c7fg_lcs_gadA r x, z.1 = r := by
  intro z hz
  cases x <;> simp [c7fg_lcs_gadA] at hz
  · rcases hz with rfl | rfl | rfl <;> rfl
  · rcases hz with rfl | rfl <;> rfl

private theorem c7fg_gadB_fst (r : Nat) (y : Bool) :
    ∀ z ∈ c7fg_lcs_gadB r y, z.1 = r := by
  intro z hz
  cases y <;> simp [c7fg_lcs_gadB] at hz <;>
    (rcases hz with rfl | rfl <;> rfl)

private theorem c7fg_not_subseq_swap (r : Nat) :
    ¬ C7FGSubseq [(r, false), (r, true)] [(r, true), (r, false)] := by
  intro h
  cases h with
  | skip _ h1 =>
    have hle := c7fg_subseq_length h1
    simp only [List.length_cons, List.length_nil] at hle
    omega

private theorem c7fg_gad_lcs_upper (r : Nat) (x y : Bool) (w : List (Nat × Bool))
    (hA : C7FGSubseq w (c7fg_lcs_gadA r x)) (hB : C7FGSubseq w (c7fg_lcs_gadB r y)) :
    w.length ≤ 2 - (if x && y then 1 else 0) := by
  have hlenB := c7fg_subseq_length hB
  cases x with
  | false =>
    cases y <;> simp [c7fg_lcs_gadB] at hlenB ⊢ <;> exact hlenB
  | true =>
    cases y with
    | false =>
      simp [c7fg_lcs_gadB] at hlenB ⊢
      exact hlenB
    | true =>
      simp only [c7fg_lcs_gadA, c7fg_lcs_gadB, Bool.and_true, ite_true] at hA hB hlenB ⊢
      simp only [List.length_cons, List.length_nil] at hlenB
      cases hcmp : decide (w.length = 2) with
      | true =>
        exfalso
        have heq : w.length = 2 := of_decide_eq_true hcmp
        have hw : w = [(r, false), (r, true)] := c7fg_subseq_eq_of_length_eq hB heq
        rw [hw] at hA
        exact c7fg_not_subseq_swap r hA
      | false =>
        have hne : w.length ≠ 2 := of_decide_eq_false hcmp
        exact Nat.le_of_lt_succ (Nat.lt_of_le_of_ne hlenB hne)

private theorem c7fg_dot_ones_le_len :
    ∀ (u v : List Bool), c7fg_dot_ones u v ≤ u.length
  | [], _ => Nat.le_refl 0
  | _ :: _, [] => Nat.zero_le _
  | x :: xs, y :: ys => by
    simp only [c7fg_dot_ones, List.length_cons]
    have ih := c7fg_dot_ones_le_len xs ys
    cases x <;> cases y <;> simp
    · exact Nat.le_succ_of_le ih
    · exact Nat.le_succ_of_le ih
    · exact Nat.le_succ_of_le ih
    · rw [Nat.add_comm 1]
      exact Nat.add_le_add_right ih 1

private theorem c7fg_lcs_upper_from :
    ∀ (r : Nat) (u v : List Bool), u.length = v.length →
      ∀ (w : List (Nat × Bool)),
        C7FGSubseq w (c7fg_lcs_encA_from r u) →
        C7FGSubseq w (c7fg_lcs_encB_from r v) →
        w.length ≤ 2 * u.length - c7fg_dot_ones u v
  | _, [], [], _, _, hA, _ => by
    cases hA
    exact Nat.le_refl 0
  | _, _ :: _, [], hlen, _, _, _ => by cases hlen
  | _, [], _ :: _, hlen, _, _, _ => by cases hlen
  | r, x :: xs, y :: ys, hlen, w, hA, hB => by
    simp only [List.length_cons] at hlen
    have hlen' : xs.length = ys.length := Nat.succ.inj hlen
    let p : Nat × Bool → Bool := fun z => z.1 == r
    let q : Nat × Bool → Bool := fun z => !(z.1 == r)
    have hA_p : C7FGSubseq (w.filter p) ((c7fg_lcs_encA_from r (x :: xs)).filter p) :=
      c7fg_subseq_filter p hA
    have hB_p : C7FGSubseq (w.filter p) ((c7fg_lcs_encB_from r (y :: ys)).filter p) :=
      c7fg_subseq_filter p hB
    have hA_q : C7FGSubseq (w.filter q) ((c7fg_lcs_encA_from r (x :: xs)).filter q) :=
      c7fg_subseq_filter q hA
    have hB_q : C7FGSubseq (w.filter q) ((c7fg_lcs_encB_from r (y :: ys)).filter q) :=
      c7fg_subseq_filter q hB
    have hgadA_p : (c7fg_lcs_gadA r x).filter p = c7fg_lcs_gadA r x :=
      c7fg_filter_eq_of_all p _ (fun z hz => by simp [p, c7fg_gadA_fst r x z hz])
    have hgadB_p : (c7fg_lcs_gadB r y).filter p = c7fg_lcs_gadB r y :=
      c7fg_filter_eq_of_all p _ (fun z hz => by simp [p, c7fg_gadB_fst r y z hz])
    have hrestA_p : (c7fg_lcs_encA_from (r + 1) xs).filter p = [] :=
      c7fg_filter_nil_of_none p _ (fun z hz => by
        have hge := c7fg_encA_from_ge (r + 1) xs z hz
        have hne : z.1 ≠ r := Nat.ne_of_gt (Nat.lt_of_lt_of_le (Nat.lt_succ_self r) hge)
        simp [p, hne])
    have hrestB_p : (c7fg_lcs_encB_from (r + 1) ys).filter p = [] :=
      c7fg_filter_nil_of_none p _ (fun z hz => by
        have hge := c7fg_encB_from_ge (r + 1) ys z hz
        have hne : z.1 ≠ r := Nat.ne_of_gt (Nat.lt_of_lt_of_le (Nat.lt_succ_self r) hge)
        simp [p, hne])
    have hgadA_q : (c7fg_lcs_gadA r x).filter q = [] :=
      c7fg_filter_nil_of_none q _ (fun z hz => by simp [q, c7fg_gadA_fst r x z hz])
    have hgadB_q : (c7fg_lcs_gadB r y).filter q = [] :=
      c7fg_filter_nil_of_none q _ (fun z hz => by simp [q, c7fg_gadB_fst r y z hz])
    have hrestA_q : (c7fg_lcs_encA_from (r + 1) xs).filter q = c7fg_lcs_encA_from (r + 1) xs :=
      c7fg_filter_eq_of_all q _ (fun z hz => by
        have hge := c7fg_encA_from_ge (r + 1) xs z hz
        have hne : z.1 ≠ r := Nat.ne_of_gt (Nat.lt_of_lt_of_le (Nat.lt_succ_self r) hge)
        simp [q, hne])
    have hrestB_q : (c7fg_lcs_encB_from (r + 1) ys).filter q = c7fg_lcs_encB_from (r + 1) ys :=
      c7fg_filter_eq_of_all q _ (fun z hz => by
        have hge := c7fg_encB_from_ge (r + 1) ys z hz
        have hne : z.1 ≠ r := Nat.ne_of_gt (Nat.lt_of_lt_of_le (Nat.lt_succ_self r) hge)
        simp [q, hne])
    simp only [c7fg_lcs_encA_from, List.filter_append, hgadA_p, hrestA_p, List.append_nil] at hA_p
    simp only [c7fg_lcs_encB_from, List.filter_append, hgadB_p, hrestB_p, List.append_nil] at hB_p
    simp only [c7fg_lcs_encA_from, List.filter_append, hgadA_q, hrestA_q, List.nil_append] at hA_q
    simp only [c7fg_lcs_encB_from, List.filter_append, hgadB_q, hrestB_q, List.nil_append] at hB_q
    have h1 := c7fg_gad_lcs_upper r x y (w.filter p) hA_p hB_p
    have h2 := c7fg_lcs_upper_from (r + 1) xs ys hlen' (w.filter q) hA_q hB_q
    have hsplit : (w.filter p).length + (w.filter q).length = w.length :=
      c7fg_filter_len_split p w
    have hdot := c7fg_dot_ones_le_len xs ys
    simp only [c7fg_dot_ones, List.length_cons]
    cases x <;> cases y <;> simp at h1 ⊢ <;> omega

private def c7fg_lcs_witness_from (r : Nat) : List Bool → List Bool → List (Nat × Bool)
  | x :: xs, y :: ys =>
    (if !(x && y) then c7fg_lcs_gadB r y else [(r, true)]) ++
      c7fg_lcs_witness_from (r + 1) xs ys
  | _, _ => []

private theorem c7fg_lcs_witness_valid :
    ∀ (r : Nat) (u v : List Bool),
      u.length = v.length →
      c7fg_vec_orth2 u v = true →
      C7FGSubseq (c7fg_lcs_witness_from r u v) (c7fg_lcs_encA_from r u) ∧
      C7FGSubseq (c7fg_lcs_witness_from r u v) (c7fg_lcs_encB_from r v) ∧
      (c7fg_lcs_witness_from r u v).length = 2 * u.length
  | _, [], [], _, _ => ⟨C7FGSubseq.nil, C7FGSubseq.nil, rfl⟩
  | _, _ :: _, [], hlen, _ => by cases hlen
  | _, [], _ :: _, hlen, _ => by cases hlen
  | r, x :: xs, y :: ys, hlen, horth => by
    simp only [List.length_cons] at hlen
    simp only [c7fg_vec_orth2, Bool.and_eq_true] at horth
    rcases horth with ⟨hxy, htail⟩
    rcases c7fg_lcs_witness_valid (r + 1) xs ys (Nat.succ.inj hlen) htail with ⟨ihA, ihB, ihLen⟩
    have hgadA : C7FGSubseq (c7fg_lcs_gadB r y) (c7fg_lcs_gadA r x) := by
      cases x with
      | false =>
        cases y with
        | false =>
          exact C7FGSubseq.skip (r, false) (C7FGSubseq.take (r, true) (C7FGSubseq.take (r, false) C7FGSubseq.nil))
        | true =>
          exact C7FGSubseq.take (r, false) (C7FGSubseq.take (r, true) (C7FGSubseq.skip (r, false) C7FGSubseq.nil))
      | true =>
        cases y with
        | false =>
          exact C7FGSubseq.take (r, true) (C7FGSubseq.take (r, false) C7FGSubseq.nil)
        | true => cases hxy
    have hgadB : C7FGSubseq (c7fg_lcs_gadB r y) (c7fg_lcs_gadB r y) := by
      cases y with
      | false => exact C7FGSubseq.take (r, true) (C7FGSubseq.take (r, false) C7FGSubseq.nil)
      | true => exact C7FGSubseq.take (r, false) (C7FGSubseq.take (r, true) C7FGSubseq.nil)
    have hgadLen : (c7fg_lcs_gadB r y).length = 2 := by cases y <;> rfl
    simp only [c7fg_lcs_witness_from, hxy, ite_true, c7fg_lcs_encA_from, c7fg_lcs_encB_from,
      List.length_append, List.length_cons]
    refine ⟨c7fg_subseq_append hgadA ihA, c7fg_subseq_append hgadB ihB, ?_⟩
    rw [hgadLen, ihLen, Nat.mul_succ, Nat.add_comm]

private theorem c7fg_orth2_of_dot_zero :
    ∀ (u v : List Bool), u.length = v.length → c7fg_dot_ones u v = 0 → c7fg_vec_orth2 u v = true
  | [], [], _, _ => rfl
  | _ :: _, [], hlen, _ => by cases hlen
  | [], _ :: _, hlen, _ => by cases hlen
  | x :: xs, y :: ys, hlen, hdot => by
    simp only [List.length_cons] at hlen
    simp only [c7fg_dot_ones] at hdot
    simp only [c7fg_vec_orth2, Bool.and_eq_true]
    cases x <;> cases y <;> simp at hdot ⊢
    · exact c7fg_orth2_of_dot_zero xs ys (Nat.succ.inj hlen) hdot
    · exact c7fg_orth2_of_dot_zero xs ys (Nat.succ.inj hlen) hdot
    · exact c7fg_orth2_of_dot_zero xs ys (Nat.succ.inj hlen) hdot

/-- Theorem 7: Exact ABW `OV -> LCS` upper bound and threshold-iff-orthogonality equivalence. -/
theorem c7fg_ov_lcs_threshold_iff (u v : List Bool) (hlen : u.length = v.length) :
    (∀ w : List (Nat × Bool),
      C7FGSubseq w (c7fg_lcs_encA u) → C7FGSubseq w (c7fg_lcs_encB v) →
      w.length ≤ 2 * u.length - c7fg_dot_ones u v) ∧
    (c7fg_vec_orth2 u v = true ↔
      ∃ w : List (Nat × Bool),
        C7FGSubseq w (c7fg_lcs_encA u) ∧ C7FGSubseq w (c7fg_lcs_encB v) ∧
        2 * u.length ≤ w.length) := by
  have hupper : ∀ w : List (Nat × Bool),
      C7FGSubseq w (c7fg_lcs_encA u) → C7FGSubseq w (c7fg_lcs_encB v) →
      w.length ≤ 2 * u.length - c7fg_dot_ones u v :=
    c7fg_lcs_upper_from 0 u v hlen
  refine ⟨hupper, ?_⟩
  constructor
  · intro horth
    rcases c7fg_lcs_witness_valid 0 u v hlen horth with ⟨hA, hB, hL⟩
    exact ⟨c7fg_lcs_witness_from 0 u v, hA, hB, Nat.le_of_eq hL.symm⟩
  · rintro ⟨w, hA, hB, hge⟩
    have hle := hupper w hA hB
    have hdot_le := c7fg_dot_ones_le_len u v
    have hdot0 : c7fg_dot_ones u v = 0 := Nat.eq_zero_of_le_zero (by omega)
    exact c7fg_orth2_of_dot_zero u v hlen hdot0

/-! ### Domain 3: Patrascu Conv3SUM <-> Zero-Triangle & APSP Equivalence Triangle -/

/-- Tripartite edge weight `X -> Y` in Patrascu's `Conv3SUM -> Zero-Triangle` reduction. -/
def c7fg_z3_wXY (A : Nat → Int) (s x y : Nat) : Int :=
  A (s * x + y)

/-- Tripartite edge weight `Y -> Z` for remainder class `δ` and carry bit `carry`. -/
def c7fg_z3_wYZ (B : Nat → Int) (s δ : Nat) (carry : Bool) (y z : Nat) : Int :=
  B (s * z + (if carry then s + δ - y else δ - y))

/-- Tripartite edge weight `Z -> X` for remainder class `δ` and carry bit `carry`. -/
def c7fg_z3_wZX (C : Nat → Int) (s δ : Nat) (carry : Bool) (z x : Nat) : Int :=
  C (s * (x + z + if carry then 1 else 0) + δ)

/-- Valid remainder domain condition separating non-carry (`y <= δ`) and carry (`δ < y`) branches. -/
def c7fg_z3_valid_rem (δ : Nat) (carry : Bool) (y : Nat) : Prop :=
  if carry then δ < y else y ≤ δ

private theorem c7fg_div_lt_of_lt_mul (i s m : Nat) (hi : i < s * m) : i / s < m := by
  cases hcmp : decide (i / s < m) with
  | true => exact of_decide_eq_true hcmp
  | false =>
    exfalso
    have hge : m ≤ i / s := Nat.le_of_not_lt (of_decide_eq_false hcmp)
    have hmul : s * m ≤ s * (i / s) := Nat.mul_le_mul_left s hge
    have hmod := Nat.div_add_mod i s
    have hle2 : s * (i / s) ≤ i :=
      Eq.ndrec (motive := fun t => s * (i / s) ≤ t) (Nat.le_add_right (s * (i / s)) (i % s)) hmod
    have hle : s * m ≤ i := Nat.le_trans hmul hle2
    exact Nat.not_lt_of_ge hle hi

/-- Theorem 8: Exact Patrascu `Conv3SUM <-> Zero-Triangle` bidirectional witness equivalence. -/
theorem c7fg_conv3sum_iff_zero_triangle (m s : Nat) (hs : 0 < s) (A B C : Nat → Int) :
    (∃ i j : Nat, i < s * m ∧ j < s * m ∧ A i + B j + C (i + j) = 0) ↔
    (∃ (δ : Nat) (carry : Bool) (x y z : Nat),
      δ < s ∧ x < m ∧ y < s ∧ z < m ∧ c7fg_z3_valid_rem δ carry y ∧
      c7fg_z3_wXY A s x y + c7fg_z3_wYZ B s δ carry y z + c7fg_z3_wZX C s δ carry z x = 0) := by
  constructor
  · rintro ⟨i, j, hi, hj, hsum⟩
    let x := i / s
    let y := i % s
    let z := j / s
    let r := j % s
    have hix : s * x + y = i := Nat.div_add_mod i s
    have hjz : s * z + r = j := Nat.div_add_mod j s
    have hy : y < s := Nat.mod_lt i hs
    have hr : r < s := Nat.mod_lt j hs
    have hx : x < m := c7fg_div_lt_of_lt_mul i s m hi
    have hz : z < m := c7fg_div_lt_of_lt_mul j s m hj
    cases hcmp : decide (y + r < s) with
    | true =>
      have hlt : y + r < s := of_decide_eq_true hcmp
      refine ⟨y + r, false, x, y, z, hlt, hx, hy, hz, ?_, ?_⟩
      · simp [c7fg_z3_valid_rem]
      · unfold c7fg_z3_wXY c7fg_z3_wYZ c7fg_z3_wZX
        simp only [Bool.false_eq_true, ite_false, Nat.add_zero]
        have hsub : y + r - y = r := Nat.add_sub_cancel_left y r
        have hij : s * (x + z) + (y + r) = i + j :=
          Nat.le_antisymm (by rw [Nat.mul_add]; omega) (by rw [Nat.mul_add]; omega)
        rw [hsub, hix, hjz, hij]
        exact hsum
    | false =>
      have hge : s ≤ y + r := Nat.le_of_not_lt (of_decide_eq_false hcmp)
      refine ⟨y + r - s, true, x, y, z, by omega, hx, hy, hz, ?_, ?_⟩
      · simp only [c7fg_z3_valid_rem, ite_true]
        omega
      · unfold c7fg_z3_wXY c7fg_z3_wYZ c7fg_z3_wZX
        simp only [ite_true]
        have hsub : s + (y + r - s) - y = r :=
          Nat.le_antisymm (by omega) (by omega)
        have hij : s * (x + z + 1) + (y + r - s) = i + j :=
          Nat.le_antisymm
            (by rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]; omega)
            (by rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]; omega)
        rw [hsub, hix, hjz, hij]
        exact hsum
  · rintro ⟨δ, carry, x, y, z, hδ, hx, hy, hz, hrem, hsum⟩
    let r := if carry then s + δ - y else δ - y
    have hr : r < s := by
      cases carry with
      | false =>
        simp only [c7fg_z3_valid_rem, Bool.false_eq_true, ite_false] at hrem
        simp only [r, Bool.false_eq_true, ite_false]
        omega
      | true =>
        simp only [c7fg_z3_valid_rem, ite_true] at hrem
        simp only [r, ite_true]
        omega
    let i := s * x + y
    let j := s * z + r
    have hi : i < s * m := by
      have h1 : s * (x + 1) ≤ s * m := Nat.mul_le_mul_left s (Nat.succ_le_of_lt hx)
      rw [Nat.mul_add, Nat.mul_one] at h1
      omega
    have hj : j < s * m := by
      have h1 : s * (z + 1) ≤ s * m := Nat.mul_le_mul_left s (Nat.succ_le_of_lt hz)
      rw [Nat.mul_add, Nat.mul_one] at h1
      omega
    have hij : i + j = s * (x + z + if carry then 1 else 0) + δ := by
      cases carry with
      | false =>
        simp only [c7fg_z3_valid_rem, Bool.false_eq_true, ite_false] at hrem
        simp only [i, j, r, Bool.false_eq_true, ite_false, Nat.add_zero]
        exact Nat.le_antisymm (by rw [Nat.mul_add]; omega) (by rw [Nat.mul_add]; omega)
      | true =>
        simp only [c7fg_z3_valid_rem, ite_true] at hrem
        simp only [i, j, r, ite_true]
        exact Nat.le_antisymm
          (by rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]; omega)
          (by rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]; omega)
    refine ⟨i, j, hi, hj, ?_⟩
    unfold c7fg_z3_wXY c7fg_z3_wYZ c7fg_z3_wZX at hsum
    rw [hij]
    exact hsum

/-- Constructive prefix minimum of `f : Fin (n + 1) → Int` over indices `0 .. k`. -/
def c7fg_min_fin_aux {n : Nat} (f : Fin (n + 1) → Int) : (k : Nat) → (k ≤ n) → Int
  | 0, _ => f ⟨0, Nat.zero_lt_succ n⟩
  | k + 1, hk =>
    let prev := c7fg_min_fin_aux f k (Nat.le_of_succ_le hk)
    let cur := f ⟨k + 1, Nat.lt_succ_of_le hk⟩
    if cur ≤ prev then cur else prev

/-- Constructive minimum of `f : Fin (n + 1) → Int` across all `Fin (n + 1)`. -/
def c7fg_min_fin {n : Nat} (f : Fin (n + 1) → Int) : Int :=
  c7fg_min_fin_aux f n (Nat.le_refl n)

/-- Constructive tropical `(min, +)` matrix product on `Fin (n + 1)`. -/
def c7fg_minplus_mul {n : Nat} (A B : Fin (n + 1) → Fin (n + 1) → Int)
    (i k : Fin (n + 1)) : Int :=
  c7fg_min_fin (fun j => A i j + B j k)

private theorem c7fg_min_fin_aux_le {n : Nat} (f : Fin (n + 1) → Int) :
    ∀ (k : Nat) (hk : k ≤ n) (j : Fin (n + 1)), j.val ≤ k →
      c7fg_min_fin_aux f k hk ≤ f j
  | 0, _, j, hj => by
    have hj0 : j = ⟨0, Nat.zero_lt_succ n⟩ := Fin.ext (Nat.eq_zero_of_le_zero hj)
    rw [hj0]
    exact Int.le_refl _
  | k + 1, hk, j, hj => by
    unfold c7fg_min_fin_aux
    dsimp only
    by_cases heq : j.val = k + 1
    · have hj' : j = ⟨k + 1, Nat.lt_succ_of_le hk⟩ := Fin.ext heq
      rw [hj']
      by_cases hcmp : f ⟨k + 1, Nat.lt_succ_of_le hk⟩ ≤ c7fg_min_fin_aux f k (Nat.le_of_succ_le hk)
      · simp only [if_pos hcmp]; exact Int.le_refl _
      · simp only [if_neg hcmp]; omega
    · have hjle : j.val ≤ k := by omega
      have ih := c7fg_min_fin_aux_le f k (Nat.le_of_succ_le hk) j hjle
      by_cases hcmp : f ⟨k + 1, Nat.lt_succ_of_le hk⟩ ≤ c7fg_min_fin_aux f k (Nat.le_of_succ_le hk)
      · simp only [if_pos hcmp]; omega
      · simp only [if_neg hcmp]; exact ih

private theorem c7fg_min_fin_aux_witness {n : Nat} (f : Fin (n + 1) → Int) :
    ∀ (k : Nat) (hk : k ≤ n), ∃ j : Fin (n + 1), c7fg_min_fin_aux f k hk = f j
  | 0, _ => ⟨⟨0, Nat.zero_lt_succ n⟩, rfl⟩
  | k + 1, hk => by
    unfold c7fg_min_fin_aux
    dsimp only
    by_cases hcmp : f ⟨k + 1, Nat.lt_succ_of_le hk⟩ ≤ c7fg_min_fin_aux f k (Nat.le_of_succ_le hk)
    · simp only [if_pos hcmp]
      exact ⟨⟨k + 1, Nat.lt_succ_of_le hk⟩, rfl⟩
    · simp only [if_neg hcmp]
      exact c7fg_min_fin_aux_witness f k (Nat.le_of_succ_le hk)

/-- Theorem 9: Tropical `(min, +)` product is bounded above by every intermediate path and attains its witness. -/
theorem c7fg_minplus_le_and_witness {n : Nat}
    (A B : Fin (n + 1) → Fin (n + 1) → Int) (i k : Fin (n + 1)) :
    (∀ j : Fin (n + 1), c7fg_minplus_mul A B i k ≤ A i j + B j k) ∧
    (∃ j : Fin (n + 1), c7fg_minplus_mul A B i k = A i j + B j k) := by
  unfold c7fg_minplus_mul c7fg_min_fin
  refine ⟨fun j => c7fg_min_fin_aux_le (fun j' => A i j' + B j' k) n (Nat.le_refl n) j
            (Nat.le_of_lt_succ j.isLt),
          c7fg_min_fin_aux_witness (fun j' => A i j' + B j' k) n (Nat.le_refl n)⟩

/-- Theorem 10: Negative Triangle exists in `W` iff the tropical cube `((W ★ W) ★ W)` has a negative diagonal entry. -/
theorem c7fg_neg_triangle_iff_cube_diag {n : Nat}
    (W : Fin (n + 1) → Fin (n + 1) → Int) :
    (∃ i j k : Fin (n + 1), W i j + W j k + W k i < 0) ↔
    (∃ i : Fin (n + 1), c7fg_minplus_mul (c7fg_minplus_mul W W) W i i < 0) := by
  constructor
  · rintro ⟨i, j, k, hneg⟩
    have h1 := (c7fg_minplus_le_and_witness W W i k).1 j
    have h2 := (c7fg_minplus_le_and_witness (c7fg_minplus_mul W W) W i i).1 k
    exact ⟨i, by omega⟩
  · rintro ⟨i, hdiag⟩
    rcases (c7fg_minplus_le_and_witness (c7fg_minplus_mul W W) W i i).2 with ⟨k, hk⟩
    rcases (c7fg_minplus_le_and_witness W W i k).2 with ⟨j, hj⟩
    exact ⟨i, j, k, by omega⟩

/-- Theorem 11: A zero-diagonal matrix `W` satisfies the triangle inequality (Metricity) iff it is tropically idempotent (`W ★ W = W`). -/
theorem c7fg_metricity_iff_idempotent {n : Nat}
    (W : Fin (n + 1) → Fin (n + 1) → Int) (hDiag : ∀ i : Fin (n + 1), W i i = 0) :
    (∀ i j k : Fin (n + 1), W i k ≤ W i j + W j k) ↔
    (∀ i k : Fin (n + 1), c7fg_minplus_mul W W i k = W i k) := by
  constructor
  · intro htri i k
    have hle := (c7fg_minplus_le_and_witness W W i k).1 i
    have hdi := hDiag i
    rcases (c7fg_minplus_le_and_witness W W i k).2 with ⟨j, hj⟩
    have hge := htri i j k
    omega
  · intro hidem i j k
    have hle := (c7fg_minplus_le_and_witness W W i k).1 j
    rw [hidem i k] at hle
    exact hle

/-! ### Domain 4: Planted k-XOR over GF(2) & k-SUM over Int (arXiv:2612.39335) -/

/-- A `k`-XOR linear equation over GF(2) with variable scope and Boolean RHS. -/
structure C7FGXorEq (n : Nat) where
  scope : List (Fin n)
  rhs : Bool

/-- Evaluate XOR parity of `x` over `scope`. -/
def c7fg_xor_eval {n : Nat} : List (Fin n) → Assignment n → Bool
  | [], _ => false
  | i :: is, x => xor (x i) (c7fg_xor_eval is x)

/-- Pointwise XOR sum of two Boolean assignments. -/
def c7fg_assign_xor {n : Nat} (a b : Assignment n) : Assignment n :=
  fun i => xor (a i) (b i)

/-- Check whether assignment `x` satisfies XOR equation `eq`. -/
def c7fg_xor_eq_sat {n : Nat} (eq : C7FGXorEq n) (x : Assignment n) : Bool :=
  c7fg_xor_eval eq.scope x == eq.rhs

/-- Plant a secret `s` into scopes with explicit Bernoulli noise vector `noise`. -/
def c7fg_plant_xor {n : Nat} (s : Assignment n) :
    List (List (Fin n)) → List Bool → List (C7FGXorEq n)
  | sc :: scs, e :: es => ⟨sc, xor (c7fg_xor_eval sc s) e⟩ :: c7fg_plant_xor s scs es
  | _, _ => []

/-- Count equations in `eqs` violated by assignment `x`. -/
def c7fg_xor_unsat_count {n : Nat} : List (C7FGXorEq n) → Assignment n → Nat
  | [], _ => 0
  | eq :: rest, x => (if c7fg_xor_eq_sat eq x then 0 else 1) + c7fg_xor_unsat_count rest x

/-- Hamming weight (number of `true` bits) of a Boolean vector. -/
def c7fg_hamming_weight : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + c7fg_hamming_weight bs

/-- Linear combination (XOR sum) of a subset of XOR equations indexed by `coeffs`. -/
def c7fg_xor_combine_rows {n : Nat} : List Bool → List (C7FGXorEq n) → C7FGXorEq n
  | c :: cs, eq :: rest =>
    let t := c7fg_xor_combine_rows cs rest
    if c then ⟨eq.scope ++ t.scope, xor eq.rhs t.rhs⟩ else t
  | _, _ => ⟨[], false⟩

/-- Evaluate an integer `k`-SUM over `scope`. -/
def c7fg_ksum_eval {n : Nat} : List (Fin n) → (Fin n → Int) → Int
  | [], _ => 0
  | i :: is, x => x i + c7fg_ksum_eval is x

private theorem c7fg_xor_eval_append {n : Nat} (s₁ s₂ : List (Fin n)) (x : Assignment n) :
    c7fg_xor_eval (s₁ ++ s₂) x = xor (c7fg_xor_eval s₁ x) (c7fg_xor_eval s₂ x) := by
  induction s₁ with
  | nil => simp [c7fg_xor_eval]
  | cons i is ih =>
    change xor (x i) (c7fg_xor_eval (is ++ s₂) x) = xor (xor (x i) (c7fg_xor_eval is x)) (c7fg_xor_eval s₂ x)
    rw [ih]
    cases x i <;> cases c7fg_xor_eval is x <;> cases c7fg_xor_eval s₂ x <;> rfl

/-- Theorem 12: `k`-XOR evaluation is strictly linear over GF(2) (`f(a ⊕ b) = f(a) ⊕ f(b)`). -/
theorem c7fg_xor_eval_linear {n : Nat} (scope : List (Fin n)) (a b : Assignment n) :
    c7fg_xor_eval scope (c7fg_assign_xor a b) =
    xor (c7fg_xor_eval scope a) (c7fg_xor_eval scope b) := by
  induction scope with
  | nil => rfl
  | cons i is ih =>
    simp only [c7fg_xor_eval, c7fg_assign_xor, ih]
    cases a i <;> cases b i <;> cases c7fg_xor_eval is a <;> cases c7fg_xor_eval is b <;> rfl

/-- Theorem 13: The planted secret `s` violates exactly `HammingWeight(noise)` equations in a noisy planted `k`-XOR system. -/
theorem c7fg_planted_xor_unsat_eq_noise_weight {n : Nat} (s : Assignment n)
    (scopes : List (List (Fin n))) (noise : List Bool)
    (hlen : scopes.length = noise.length) :
    c7fg_xor_unsat_count (c7fg_plant_xor s scopes noise) s = c7fg_hamming_weight noise := by
  induction scopes generalizing noise with
  | nil =>
    cases noise with
    | nil => rfl
    | cons _ _ => cases hlen
  | cons sc scs ih =>
    cases noise with
    | nil => cases hlen
    | cons e es =>
      simp only [List.length_cons] at hlen
      simp only [c7fg_plant_xor, c7fg_xor_unsat_count, c7fg_xor_eq_sat, c7fg_hamming_weight]
      rw [ih es (Nat.succ.inj hlen)]
      have hcost : ∀ b : Bool,
          (if (b == xor b e) = true then 0 else 1) = (if e = true then 1 else 0) := by
        intro b
        cases b <;> cases e <;> rfl
      rw [hcost (c7fg_xor_eval sc s)]

/-- Theorem 14: GF(2) Gaussian row-combination soundness — any XOR combination of satisfied equations remains satisfied by `s`. -/
theorem c7fg_xor_gaussian_comb_sat {n : Nat} (s : Assignment n)
    (eqs : List (C7FGXorEq n)) (coeffs : List Bool)
    (hsat : ∀ eq ∈ eqs, c7fg_xor_eq_sat eq s = true) :
    c7fg_xor_eq_sat (c7fg_xor_combine_rows coeffs eqs) s = true := by
  induction coeffs generalizing eqs with
  | nil =>
    cases eqs <;> rfl
  | cons c cs ih =>
    cases eqs with
    | nil => rfl
    | cons eq rest =>
      have hrest : ∀ e ∈ rest, c7fg_xor_eq_sat e s = true :=
        fun e he => hsat e (List.mem_cons_of_mem eq he)
      have iht := ih rest hrest
      simp only [c7fg_xor_combine_rows]
      cases c with
      | false =>
        simp only [Bool.false_eq_true, ite_false]
        exact iht
      | true =>
        simp only [ite_true]
        have heq : c7fg_xor_eq_sat eq s = true := hsat eq (List.mem_cons_self eq rest)
        unfold c7fg_xor_eq_sat at heq iht ⊢
        simp only [beq_iff_eq] at heq iht ⊢
        rw [c7fg_xor_eval_append, heq, iht]

/-- Theorem 15: Planted `k`-SUM over `Int` obeys exact additivity and uniform shift scaling (`+ k * δ`). -/
theorem c7fg_ksum_add_and_shift_law {n : Nat} (scope : List (Fin n))
    (x y : Fin n → Int) (δ : Int) :
    c7fg_ksum_eval scope (fun i => x i + y i) =
      c7fg_ksum_eval scope x + c7fg_ksum_eval scope y ∧
    c7fg_ksum_eval scope (fun i => x i + δ) =
      c7fg_ksum_eval scope x + Int.ofNat scope.length * δ := by
  induction scope with
  | nil =>
    simp [c7fg_ksum_eval]
  | cons i is ih =>
    rcases ih with ⟨ihAdd, ihShift⟩
    simp only [c7fg_ksum_eval, List.length_cons]
    constructor
    · rw [ihAdd]; omega
    · rw [ihShift]
      have hcast : Int.ofNat (is.length + 1) = Int.ofNat is.length + 1 := rfl
      rw [hcast, Int.add_mul, Int.one_mul]
      omega

end PnpLab
