/-
  PnpLab.GeomSymmetry — Wave 40 (Campaign 5, Geometric World 2, H-422):
  Constructive Symmetry Groups, Discrete Walsh/Poisson/MacWilliams Transforms,
  Z_2^n Local Gauge Wilson Loops, Burnside's Orbit-Counting Identity, and the
  Shrikhande vs. 4x4 Rook Weisfeiler-Leman Symmetry Wall in Lean 4.14.0.

  Public Constructive Theorems (14 theorems, ZERO `sorry`, ZERO `admit`,
  ZERO `native_decide`, ZERO custom `axiom`, ZERO `Classical.choice`, ZERO warnings):
    1.  `gs_perm_verify_iff`                 — Variable bijection invariance of `verifySolution`
    2.  `gs_perm_sat_iff`                    — S_n variable-permutation invariance of `Satisfiable`
    3.  `gs_flip_verify_iff`                 — Z_2^n sign-flip invariance of `verifySolution`
    4.  `gs_flip_sat_iff`                    — Z_2^n sign-flip invariance of `Satisfiable`
    5.  `gs_bn_sat_iff`                      — Full hyperoctahedral B_n = Z_2^n ⋊ S_n invariance of `Satisfiable`
    6.  `gs_wilson_triangle_gauge_invariant` — Exact Z_2^n local gauge invariance of 3-cycle Wilson loops
    7.  `gs_wilson_cycle4_gauge_invariant`   — Exact Z_2^n local gauge invariance of 4-cycle Wilson loops
    8.  `gs_wilson_ferromagnet_unfrustrated` — Every gauge-equivalent ferromagnet has Wilson loop +1
    9.  `gs_walsh_orthogonal_n2`             — Exact Walsh-Hadamard orthogonality on F_2^2
    10. `gs_walsh_orthogonal_n3`             — Exact Walsh-Hadamard orthogonality on F_2^3
    11. `gs_poisson_linear_code_n3`          — Exact discrete Poisson summation on the [3, 2] parity code C ⊂ F_2^3
    12. `gs_macwilliams_parity_code_n3`      — Exact MacWilliams weight-enumerator polynomial identity for [3, 2] code
    13. `gs_burnside_sum_identity`           — Universal Burnside double-sum identity ∑_g |Fix(g)| = ∑_x |Stab(x)|
    14. `gs_shrikhande_rook_srg_params`      — Shrikhande & 4x4 Rook share exact srg(16, 6, 2, 2) params yet 0 vs 8 K_4s
    15. `gs_shrikhande_not_iso_rook`         — Constructive non-isomorphism proof: no adjacency-preserving injection Rook -> Shrikhande

  Zero-dependency core module (imports ONLY `PnpLab.Basic`; all local helpers prefixed `Gs`/`gs`).
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Hyperoctahedral Symmetry Group `B_n = Z_2^n ⋊ S_n` Acting on CNF Formulas -/

/-- Apply variable map `π : Fin n → Fin n` to a literal. -/
def gsApplyPermLit {n : Nat} (π : Fin n → Fin n) (l : Lit n) : Lit n :=
  (π l.1, l.2)

/-- Apply variable map `π` to a clause. -/
def gsApplyPermClause {n : Nat} (π : Fin n → Fin n) (c : Clause n) : Clause n :=
  c.map (gsApplyPermLit π)

/-- Apply variable map `π` to a CNF formula. -/
def gsApplyPerm {n : Nat} (π : Fin n → Fin n) (φ : CNF n) : CNF n :=
  φ.map (gsApplyPermClause π)

/-- Pullback assignment `a ∘ π_inv` corresponding to forward variable permutation `π`. -/
def gsPullbackAssign {n : Nat} (π_inv : Fin n → Fin n) (a : Assignment n) : Assignment n :=
  fun j => a (π_inv j)

private theorem gsPermEvalLit {n : Nat} (π π_inv : Fin n → Fin n)
    (hLeft : ∀ i : Fin n, π_inv (π i) = i)
    (a : Assignment n) (l : Lit n) :
    evalLit (gsPullbackAssign π_inv a) (gsApplyPermLit π l) = evalLit a l := by
  unfold evalLit gsPullbackAssign gsApplyPermLit
  rw [hLeft l.1]

private theorem gsPermEvalClause {n : Nat} (π π_inv : Fin n → Fin n)
    (hLeft : ∀ i : Fin n, π_inv (π i) = i)
    (a : Assignment n) (c : Clause n) :
    evalClause (gsPullbackAssign π_inv a) (gsApplyPermClause π c) = evalClause a c := by
  induction c with
  | nil => rfl
  | cons l ls ih =>
    unfold evalClause gsApplyPermClause at *
    simp only [List.map_cons, List.any_cons]
    rw [gsPermEvalLit π π_inv hLeft a l, ih]

/-- 1. Executable verifier invariance under any variable bijection `π` with inverse `π_inv`. -/
theorem gs_perm_verify_iff {n : Nat} (π π_inv : Fin n → Fin n)
    (hLeft : ∀ i : Fin n, π_inv (π i) = i)
    (φ : CNF n) (a : Assignment n) :
    verifySolution (gsApplyPerm π φ) (gsPullbackAssign π_inv a) = verifySolution φ a := by
  induction φ with
  | nil => rfl
  | cons c cs ih =>
    unfold verifySolution gsApplyPerm at *
    simp only [List.map_cons, List.all_cons]
    rw [gsPermEvalClause π π_inv hLeft a c, ih]

/-- 2. `S_n` Variable-Permutation Symmetry Theorem: satisfiability is invariant under any bijection `π`. -/
theorem gs_perm_sat_iff {n : Nat} (π π_inv : Fin n → Fin n)
    (hLeft : ∀ i : Fin n, π_inv (π i) = i)
    (hRight : ∀ i : Fin n, π (π_inv i) = i)
    (φ : CNF n) :
    Satisfiable φ ↔ Satisfiable (gsApplyPerm π φ) := by
  constructor
  · intro hSat
    rcases hSat with ⟨a, ha⟩
    have hv : verifySolution φ a = true := (verifySolution_eq_true φ a).mpr ha
    have hv' : verifySolution (gsApplyPerm π φ) (gsPullbackAssign π_inv a) = true := by
      rw [gs_perm_verify_iff π π_inv hLeft φ a]
      exact hv
    exact satisfiable_of_verify hv'
  · intro hSat'
    rcases hSat' with ⟨b, hb⟩
    refine ⟨fun i => b (π i), ?_⟩
    intro c hc
    have hmem : gsApplyPermClause π c ∈ gsApplyPerm π φ :=
      List.mem_map.mpr ⟨c, hc, rfl⟩
    rcases hb (gsApplyPermClause π c) hmem with ⟨l', hl', heq⟩
    rcases List.mem_map.mp hl' with ⟨l, hl, rfl⟩
    refine ⟨l, hl, ?_⟩
    have _ := hRight
    exact heq

/-- Apply sign-flip vector `σ : Fin n → Bool` (`Z_2^n` action) to a literal. -/
def gsApplyFlipLit {n : Nat} (σ : Fin n → Bool) (l : Lit n) : Lit n :=
  (l.1, Bool.xor l.2 (σ l.1))

/-- Apply sign-flip vector `σ` to a clause. -/
def gsApplyFlipClause {n : Nat} (σ : Fin n → Bool) (c : Clause n) : Clause n :=
  c.map (gsApplyFlipLit σ)

/-- Apply sign-flip vector `σ` to a CNF formula. -/
def gsApplyFlip {n : Nat} (σ : Fin n → Bool) (φ : CNF n) : CNF n :=
  φ.map (gsApplyFlipClause σ)

/-- Flipped assignment `a ⊕ σ` matching `gsApplyFlip σ`. -/
def gsFlipAssign {n : Nat} (σ : Fin n → Bool) (a : Assignment n) : Assignment n :=
  fun i => Bool.xor (a i) (σ i)

private theorem gsBoolXorBeq (x y s : Bool) :
    (Bool.xor x s == Bool.xor y s) = (x == y) := by
  cases x <;> cases y <;> cases s <;> rfl

private theorem gsFlipEvalLit {n : Nat} (σ : Fin n → Bool) (a : Assignment n) (l : Lit n) :
    evalLit (gsFlipAssign σ a) (gsApplyFlipLit σ l) = evalLit a l := by
  unfold evalLit gsFlipAssign gsApplyFlipLit
  exact gsBoolXorBeq (a l.1) l.2 (σ l.1)

private theorem gsFlipEvalClause {n : Nat} (σ : Fin n → Bool) (a : Assignment n) (c : Clause n) :
    evalClause (gsFlipAssign σ a) (gsApplyFlipClause σ c) = evalClause a c := by
  induction c with
  | nil => rfl
  | cons l ls ih =>
    unfold evalClause gsApplyFlipClause at *
    simp only [List.map_cons, List.any_cons]
    rw [gsFlipEvalLit σ a l, ih]

/-- 3. Executable verifier invariance under any `Z_2^n` sign-flip vector `σ`. -/
theorem gs_flip_verify_iff {n : Nat} (σ : Fin n → Bool) (φ : CNF n) (a : Assignment n) :
    verifySolution (gsApplyFlip σ φ) (gsFlipAssign σ a) = verifySolution φ a := by
  induction φ with
  | nil => rfl
  | cons c cs ih =>
    unfold verifySolution gsApplyFlip at *
    simp only [List.map_cons, List.all_cons]
    rw [gsFlipEvalClause σ a c, ih]

private theorem gsBoolXorInvol (x s : Bool) : Bool.xor (Bool.xor x s) s = x := by
  cases x <;> cases s <;> rfl

/-- 4. `Z_2^n` Sign-Flip Symmetry Theorem: satisfiability is invariant under arbitrary literal flips `σ`. -/
theorem gs_flip_sat_iff {n : Nat} (σ : Fin n → Bool) (φ : CNF n) :
    Satisfiable φ ↔ Satisfiable (gsApplyFlip σ φ) := by
  constructor
  · intro hSat
    rcases hSat with ⟨a, ha⟩
    have hv : verifySolution φ a = true := (verifySolution_eq_true φ a).mpr ha
    have hv' : verifySolution (gsApplyFlip σ φ) (gsFlipAssign σ a) = true := by
      rw [gs_flip_verify_iff σ φ a]
      exact hv
    exact satisfiable_of_verify hv'
  · intro hSat'
    rcases hSat' with ⟨b, hb⟩
    refine ⟨gsFlipAssign σ b, ?_⟩
    intro c hc
    have hmem : gsApplyFlipClause σ c ∈ gsApplyFlip σ φ :=
      List.mem_map.mpr ⟨c, hc, rfl⟩
    rcases hb (gsApplyFlipClause σ c) hmem with ⟨l', hl', heq⟩
    rcases List.mem_map.mp hl' with ⟨l, hl, rfl⟩
    refine ⟨l, hl, ?_⟩
    unfold gsFlipAssign gsApplyFlipLit at *
    rw [heq]
    exact gsBoolXorInvol l.2 (σ l.1)

/-- 5. Full Hyperoctahedral Group `B_n = Z_2^n ⋊ S_n` Invariance of `Satisfiable`. -/
theorem gs_bn_sat_iff {n : Nat} (π π_inv : Fin n → Fin n)
    (hLeft : ∀ i : Fin n, π_inv (π i) = i)
    (hRight : ∀ i : Fin n, π (π_inv i) = i)
    (σ : Fin n → Bool) (φ : CNF n) :
    Satisfiable φ ↔ Satisfiable (gsApplyFlip σ (gsApplyPerm π φ)) := by
  exact Iff.trans (gs_perm_sat_iff π π_inv hLeft hRight φ) (gs_flip_sat_iff σ (gsApplyPerm π φ))


/-! ### Part 2: `Z_2^n` Local Gauge Symmetry & Wilson-Loop Frustration Invariants -/

/-- 6. Exact constructive `Z_2^n` gauge invariance of 3-cycle (triangle) Wilson loops. -/
theorem gs_wilson_triangle_gauge_invariant {n : Nat} (s : Fin n → Int)
    (a b c : Fin n) (J_ab J_bc J_ca : Int)
    (hsa : s a * s a = 1) (hsb : s b * s b = 1) (hsc : s c * s c = 1) :
    (s a * s b * J_ab) * (s b * s c * J_bc) * (s c * s a * J_ca) =
      J_ab * J_bc * J_ca := by
  have h1 :
      (s a * s b * J_ab) * (s b * s c * J_bc) * (s c * s a * J_ca) =
        (s a * s a) * (s b * s b) * (s c * s c) * (J_ab * J_bc * J_ca) := by
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [h1, hsa, hsb, hsc]
  simp only [Int.one_mul]

/-- 7. Exact constructive `Z_2^n` gauge invariance of 4-cycle (plaquette) Wilson loops. -/
theorem gs_wilson_cycle4_gauge_invariant {n : Nat} (s : Fin n → Int)
    (a b c d : Fin n) (J_ab J_bc J_cd J_da : Int)
    (hsa : s a * s a = 1) (hsb : s b * s b = 1)
    (hsc : s c * s c = 1) (hsd : s d * s d = 1) :
    (s a * s b * J_ab) * (s b * s c * J_bc) * (s c * s d * J_cd) * (s d * s a * J_da) =
      J_ab * J_bc * J_cd * J_da := by
  have h1 :
      (s a * s b * J_ab) * (s b * s c * J_bc) * (s c * s d * J_cd) * (s d * s a * J_da) =
        (s a * s a) * (s b * s b) * (s c * s c) * (s d * s d) *
          (J_ab * J_bc * J_cd * J_da) := by
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [h1, hsa, hsb, hsc, hsd]
  simp only [Int.one_mul]

/-- 8. Every triangle gauge-equivalent to a ferromagnet (`J_{uv} = s_u s_v`) is unfrustrated (`W = +1`). -/
theorem gs_wilson_ferromagnet_unfrustrated {n : Nat} (s : Fin n → Int)
    (a b c : Fin n)
    (hsa : s a * s a = 1) (hsb : s b * s b = 1) (hsc : s c * s c = 1) :
    (s a * s b) * (s b * s c) * (s c * s a) = 1 := by
  have h := gs_wilson_triangle_gauge_invariant s a b c 1 1 1 hsa hsb hsc
  simp only [Int.mul_one] at h
  exact h


/-! ### Part 3: Walsh–Hadamard Orthogonality, Discrete Poisson Summation & MacWilliams Identity -/

/-- Exact mod-2 inner product parity of two 3-bit integers (`0..7`). -/
def gsDotParity3 (u v : Nat) : Nat :=
  ((u % 2) * (v % 2) + ((u / 2) % 2) * ((v / 2) % 2) + ((u / 4) % 2) * ((v / 4) % 2)) % 2

/-- Walsh–Hadamard character `χ_u(x) = (-1)^{⟨u, x⟩}` on `F_2^2`. -/
def gsChi2 (u x : Fin 4) : Int :=
  if gsDotParity3 u.val x.val == 0 then 1 else -1

/-- Walsh–Hadamard character `χ_u(x) = (-1)^{⟨u, x⟩}` on `F_2^3`. -/
def gsChi3 (u x : Fin 8) : Int :=
  if gsDotParity3 u.val x.val == 0 then 1 else -1

/-- Exact sum over `Fin 4`. -/
def gsSum4 (f : Fin 4 → Int) : Int :=
  f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ + f ⟨3, by decide⟩

/-- Exact sum over `Fin 8`. -/
def gsSum8 (f : Fin 8 → Int) : Int :=
  f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ + f ⟨3, by decide⟩ +
  f ⟨4, by decide⟩ + f ⟨5, by decide⟩ + f ⟨6, by decide⟩ + f ⟨7, by decide⟩

/-- 9. Constructive Walsh–Hadamard orthogonality on `F_2^2`: `∑_x χ_u(x) χ_v(x) = 4 δ_{u,v}`. -/
theorem gs_walsh_orthogonal_n2 :
    ∀ u v : Fin 4,
      gsSum4 (fun x => gsChi2 u x * gsChi2 v x) = if u = v then 4 else 0 := by
  decide

/-- 10. Constructive Walsh–Hadamard orthogonality on `F_2^3`: `∑_x χ_u(x) χ_v(x) = 8 δ_{u,v}`. -/
theorem gs_walsh_orthogonal_n3 :
    ∀ u v : Fin 8,
      gsSum8 (fun x => gsChi3 u x * gsChi3 v x) = if u = v then 8 else 0 := by
  decide

/-- Indicator of the `[3, 2]` even-parity linear code `C = {000, 011, 101, 110} ⊂ F_2^3`
    (solution subspace of the 3-XOR-SAT equation `x_0 ⊕ x_1 ⊕ x_2 = 0`). -/
def gsInParityCode3 (x : Fin 8) : Bool :=
  (x.val == 0) || (x.val == 3) || (x.val == 5) || (x.val == 6)

/-- Indicator of the dual repetition code `C^⊥ = {000, 111} ⊂ F_2^3`. -/
def gsInDualCode3 (w : Fin 8) : Bool :=
  (w.val == 0) || (w.val == 7)

/-- Discrete Fourier / Theta sum `∑_{x ∈ C} (-1)^{⟨w, x⟩}` over the `[3, 2]` parity code `C`. -/
def gsParityCodeFourier3 (w : Fin 8) : Int :=
  gsSum8 (fun x => if gsInParityCode3 x then gsChi3 w x else 0)

/-- 11. Constructive Discrete Poisson Summation on `F_2^3`:
    `∑_{x ∈ C} (-1)^{⟨w, x⟩} = |C| · 1_{w ∈ C^⊥}` for all `w ∈ F_2^3`. -/
theorem gs_poisson_linear_code_n3 :
    ∀ w : Fin 8,
      gsParityCodeFourier3 w = if gsInDualCode3 w then 4 else 0 := by
  decide

/-- 12. Constructive MacWilliams Weight-Enumerator Identity for the `[3, 2]` parity code
    (`W_C(x, y) = x^3 + 3 x y^2`, `W_{C^⊥}(x, y) = x^3 + y^3`):
    `|C| · W_{C^⊥}(x, y) = W_C(x + y, x - y)` universally for all `x, y : Int`. -/
theorem gs_macwilliams_parity_code_n3 (x y : Int) :
    4 * (x * x * x + y * y * y) =
      (x + y) * (x + y) * (x + y) + 3 * (x + y) * (x - y) * (x - y) := by
  have hyxx : y * x * x = x * x * y := by
    simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have hxyx : x * y * x = x * x * y := by
    simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have hyyx : y * y * x = x * y * y := by
    simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have hyxy : y * x * y = x * y * y := by
    simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have h1 : (x + y) * (x + y) * (x + y) =
      x * x * x + 3 * (x * x * y) + 3 * (x * y * y) + y * y * y := by
    simp only [Int.add_mul, Int.mul_add, hyxx, hxyx, hyyx, hyxy]
    omega
  have h2 : (x + y) * (x - y) * (x - y) =
      x * x * x - x * x * y - x * y * y + y * y * y := by
    simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, hyxx, hxyx, hyyx, hyxy]
    omega
  have h3 : 3 * (x + y) * (x - y) * (x - y) = 3 * ((x + y) * (x - y) * (x - y)) := by
    simp only [Int.mul_assoc]
  rw [h1, h3, h2]
  omega


/-! ### Part 4: Universal Constructive Burnside Double-Sum Identity -/

/-- Exact finite-list sum of `Nat`-valued functions. -/
def gsListSum {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | a :: as => f a + gsListSum f as

/-- Exact count of elements in a finite list satisfying a Boolean predicate. -/
def gsCountPred {α : Type} (p : α → Bool) : List α → Nat
  | [] => 0
  | a :: as => (if p a then 1 else 0) + gsCountPred p as

private theorem gsListSumAdd {α : Type} (f g : α → Nat) (xs : List α) :
    gsListSum (fun x => f x + g x) xs = gsListSum f xs + gsListSum g xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [gsListSum]
    rw [ih]
    omega

private theorem gsListSumZero {α : Type} (xs : List α) :
    gsListSum (fun _ => 0) xs = 0 := by
  induction xs with
  | nil => rfl
  | cons _ xs ih =>
    simp only [gsListSum]
    rw [ih]

private theorem gsCountPredEqSum {α : Type} (p : α → Bool) (xs : List α) :
    gsCountPred p xs = gsListSum (fun x => if p x then 1 else 0) xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [gsCountPred, gsListSum]
    rw [ih]

/-- 13. Universal Constructive Burnside Orbit-Counting Double-Sum Identity:
    For ANY finite group list `G`, ANY finite state list `X`, ANY action `act : G_t → X_t → X_t`,
    and ANY decidable equality `eqX : X_t → X_t → Bool`:
    `∑_{g ∈ G} |Fix(g)| = ∑_{x ∈ X} |Stab(x)|`. -/
theorem gs_burnside_sum_identity {G_t X_t : Type}
    (G : List G_t) (X : List X_t)
    (act : G_t → X_t → X_t) (eqX : X_t → X_t → Bool) :
    gsListSum (fun g => gsCountPred (fun x => eqX (act g x) x) X) G =
      gsListSum (fun x => gsCountPred (fun g => eqX (act g x) x) G) X := by
  induction G with
  | nil =>
    simp only [gsListSum, gsCountPred]
    rw [gsListSumZero]
  | cons g gs ih =>
    simp only [gsListSum]
    rw [ih]
    have hstep :
        gsListSum (fun x => gsCountPred (fun h => eqX (act h x) x) (g :: gs)) X =
          gsListSum (fun x => if eqX (act g x) x then 1 else 0) X +
            gsListSum (fun x => gsCountPred (fun h => eqX (act h x) x) gs) X := by
      simpa only [gsCountPred] using
        gsListSumAdd (fun x => if eqX (act g x) x then 1 else 0)
          (fun x => gsCountPred (fun h => eqX (act h x) x) gs) X
    rw [hstep, gsCountPredEqSum]


/-! ### Part 5: Weisfeiler–Leman Symmetry Wall — Shrikhande vs. 4×4 Rook (`srg(16, 6, 2, 2)`) -/

/-- Adjacency predicate of the `16`-vertex `4×4` Rook graph `K_4 □ K_4` on `Z_4 × Z_4`. -/
def gsRookAdj (u v : Fin 16) : Bool :=
  let ur := u.val / 4
  let uc := u.val % 4
  let vr := v.val / 4
  let vc := v.val % 4
  (u.val != v.val) && ((ur == vr) || (uc == vc))

/-- Adjacency predicate of the `16`-vertex Shrikhande graph on `Z_4 × Z_4`:
    difference `(dr, dc) mod 4 ∈ {(1,0), (3,0), (0,1), (0,3), (1,1), (3,3)}`. -/
def gsShrikhandeAdj (u v : Fin 16) : Bool :=
  let dr := (u.val / 4 + 4 - v.val / 4) % 4
  let dc := (u.val % 4 + 4 - v.val % 4) % 4
  ((dr == 1) && (dc == 0)) ||
  ((dr == 3) && (dc == 0)) ||
  ((dr == 0) && (dc == 1)) ||
  ((dr == 0) && (dc == 3)) ||
  ((dr == 1) && (dc == 1)) ||
  ((dr == 3) && (dc == 3))

/-- All `16` vertices of `Fin 16` as a canonical list. -/
def gsFin16List : List (Fin 16) :=
  [ ⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩,
    ⟨4, by decide⟩, ⟨5, by decide⟩, ⟨6, by decide⟩, ⟨7, by decide⟩,
    ⟨8, by decide⟩, ⟨9, by decide⟩, ⟨10, by decide⟩, ⟨11, by decide⟩,
    ⟨12, by decide⟩, ⟨13, by decide⟩, ⟨14, by decide⟩, ⟨15, by decide⟩ ]

/-- Degree of vertex `u` in a `16`-vertex graph. -/
def gsDeg16 (adj : Fin 16 → Fin 16 → Bool) (u : Fin 16) : Nat :=
  gsCountPred (fun v => adj u v) gsFin16List

/-- Common neighbor count of vertices `u, v` in a `16`-vertex graph. -/
def gsCommonNbrs16 (adj : Fin 16 → Fin 16 → Bool) (u v : Fin 16) : Nat :=
  gsCountPred (fun w => adj u w && adj v w) gsFin16List

/-- Exact `srg(16, 6, 2, 2)` strongly regular parameter check (certifies `1-WL` and `2-WL`
    indistinguishability: every vertex has degree `6`, every adjacent pair has `λ = 2`
    common neighbors, every distinct non-adjacent pair has `μ = 2` common neighbors). -/
def gsIsSrg16_6_2_2 (adj : Fin 16 → Fin 16 → Bool) : Bool :=
  gsFin16List.all fun u =>
    (!adj u u) &&
    (gsDeg16 adj u == 6) &&
    gsFin16List.all fun v =>
      (adj u v == adj v u) &&
      if u.val == v.val then true
      else if adj u v then gsCommonNbrs16 adj u v == 2
      else gsCommonNbrs16 adj u v == 2

/-- Fast exact `K_4`-clique counter iterating only over neighbors of `a` with `a < b < c < d`. -/
def gsCountK4_16 (adj : Fin 16 → Fin 16 → Bool) : Nat :=
  gsListSum (fun a =>
    let nbrsA := gsFin16List.filter (fun b => (a.val < b.val) && adj a b)
    gsListSum (fun b =>
      let nbrsAB := nbrsA.filter (fun c => (b.val < c.val) && adj b c)
      gsListSum (fun c =>
        gsCountPred (fun d => (c.val < d.val) && adj c d) nbrsAB
      ) nbrsAB
    ) nbrsA
  ) gsFin16List

/-- Fast Boolean check that a `16`-vertex graph contains ZERO unordered `4`-cliques
    (iterates strictly over 6-element neighborhoods, ~320 checks total). -/
def gsHasNoK4_16 (adj : Fin 16 → Fin 16 → Bool) : Bool :=
  gsFin16List.all fun a =>
    let nbrsA := gsFin16List.filter (fun b => adj a b)
    nbrsA.all fun b =>
      let nbrsAB := nbrsA.filter (fun c => adj b c)
      nbrsAB.all fun c =>
        nbrsAB.all fun d => !(adj c d)

/-- 14. Constructive Weisfeiler–Leman Symmetry Wall Theorem:
    Both `Shrikhande` and `4×4 Rook` are exact `srg(16, 6, 2, 2)` graphs (`1-WL` & `2-WL`
    indistinguishable!), yet `Shrikhande` has `0` `K_4`-cliques while `4×4 Rook` has `8`. -/
theorem gs_shrikhande_rook_srg_params :
    gsIsSrg16_6_2_2 gsShrikhandeAdj = true ∧
    gsIsSrg16_6_2_2 gsRookAdj = true ∧
    gsCountK4_16 gsShrikhandeAdj = 0 ∧
    gsCountK4_16 gsRookAdj = 8 := by
  decide

private theorem gsMemFin16List : ∀ x : Fin 16, x ∈ gsFin16List := by
  decide

private theorem gsShrikhandeHasNoK4Bool : gsHasNoK4_16 gsShrikhandeAdj = true := by
  decide

private theorem gsShrikhandeNoK4 (a b c d : Fin 16)
    (hab : gsShrikhandeAdj a b = true)
    (hac : gsShrikhandeAdj a c = true)
    (had : gsShrikhandeAdj a d = true)
    (hbc : gsShrikhandeAdj b c = true)
    (hbd : gsShrikhandeAdj b d = true)
    (hcd : gsShrikhandeAdj c d = true) : False := by
  have hAll := gsShrikhandeHasNoK4Bool
  unfold gsHasNoK4_16 at hAll
  have ha := List.all_eq_true.mp hAll a (gsMemFin16List a)
  have hbMem : b ∈ gsFin16List.filter (fun x => gsShrikhandeAdj a x) :=
    List.mem_filter.mpr ⟨gsMemFin16List b, hab⟩
  have hb := List.all_eq_true.mp ha b hbMem
  have hcMem : c ∈ (gsFin16List.filter (fun x => gsShrikhandeAdj a x)).filter
      (fun x => gsShrikhandeAdj b x) :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨gsMemFin16List c, hac⟩, hbc⟩
  have hdMem : d ∈ (gsFin16List.filter (fun x => gsShrikhandeAdj a x)).filter
      (fun x => gsShrikhandeAdj b x) :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨gsMemFin16List d, had⟩, hbd⟩
  have hc := List.all_eq_true.mp hb c hcMem
  have hd := List.all_eq_true.mp hc d hdMem
  rw [hcd] at hd
  cases hd

/-- 15. Constructive Non-Isomorphism Theorem:
    There exists NO adjacency-preserving map (in particular, NO graph isomorphism!)
    from the `4×4` Rook graph to the Shrikhande graph, because `{0, 1, 2, 3}` is a `K_4`
    in `Rook 4×4` whereas `Shrikhande` is `K_4`-free. -/
theorem gs_shrikhande_not_iso_rook :
    ¬ ∃ f : Fin 16 → Fin 16,
      ∀ u v : Fin 16, gsRookAdj u v = true → gsShrikhandeAdj (f u) (f v) = true := by
  rintro ⟨f, hf⟩
  let v0 : Fin 16 := ⟨0, by decide⟩
  let v1 : Fin 16 := ⟨1, by decide⟩
  let v2 : Fin 16 := ⟨2, by decide⟩
  let v3 : Fin 16 := ⟨3, by decide⟩
  exact gsShrikhandeNoK4 (f v0) (f v1) (f v2) (f v3)
    (hf v0 v1 (by decide))
    (hf v0 v2 (by decide))
    (hf v0 v3 (by decide))
    (hf v1 v2 (by decide))
    (hf v1 v3 (by decide))
    (hf v2 v3 (by decide))

end PnpLab
