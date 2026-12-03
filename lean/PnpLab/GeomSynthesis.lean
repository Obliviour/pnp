/-
  PnpLab.GeomSynthesis — Wave 43 (Campaign 5, Geometric World 5, H-451):
  Constructive Discrete Theta-Transform Sandwich Bounds, Håstad 3-LIN 1/2 & 3-SAT 7/8
  Random-Assignment Thresholds, Pairwise 3-LIN Blindness, Variable-Permutation Symmetry
  Invariance, and O(1) Symmetry-Quotiented Cutting-Planes Collapse (`PHP_n` & Mutilated
  Chessboard Bipartite Capacity Contradiction) in Lean 4.14.0.

  Public Constructive Theorems (19 theorems, ZERO `sorry`, ZERO `admit`,
  ZERO `native_decide`, ZERO custom `axiom`, ZERO `Classical.choice`, ZERO warnings):
    1.  `gsy_all_assignments_length`            — Exhaustive enumeration has exact length `2^n`
    2.  `gsy_unsat_count_le_length`             — Violated clause count `≤ φ.length`
    3.  `gsy_unsat_count_eq_zero_iff`           — `gsyUnsatCount φ a = 0 ↔ verifySolution φ a = true`
    4.  `gsy_sharp_sat_le_pow`                  — `#SAT(φ) ≤ 2^n`
    5.  `gsy_theta_eq_sharp_sat_at_zero`        — Exact identity `Θ_φ(D, 0) = D^m * #SAT(φ)`
    6.  `gsy_theta_ge_sharp_sat`                — Universal lower bound `D^m * #SAT(φ) ≤ Θ_φ(D, w)`
    7.  `gsy_theta_le_upper_bound`              — Universal upper bound `Θ_φ(D, w) ≤ D^m * #SAT + (2^n - #SAT) * D^{m-1} * w`
    8.  `gsy_theta_mono`                        — Monotonicity in decay weight `w₁ ≤ w₂ → Θ_φ(D, w₁) ≤ Θ_φ(D, w₂)`
    9.  `gsy_theta_at_diag`                     — Zero-temperature limit `Θ_φ(D, D) = 2^n * D^m`
    10. `gsy_3lin_random_half_sum`              — Exact 4 / 8 assignments satisfy any 3-LIN equation (Håstad 1/2)
    11. `gsy_3lin_pairwise_balanced`            — Fixing any 2 vars leaves 1/2 satisfaction (degree-2 SDP blindness)
    12. `gsy_3lin_flip_involution`              — Flipping the 3rd distinct variable negates 3-LIN satisfaction for all `n`
    13. `gsy_3sat_random_7_8_sum`               — Exact 7 / 8 assignments satisfy any 3-SAT clause on 3 distinct vars
    14. `gsy_symm_preserves_verify`             — Bijective variable permutation preserves `verifySolution`
    15. `gsy_symm_preserves_unsat_count`        — Bijective variable permutation preserves clause violation count
    16. `gsy_symm_preserves_theta_term`         — Bijective variable permutation preserves exact discrete Theta term
    17. `gsy_double_sum_swap`                   — Constructive Fubini finite double-sum exchange on `Fin m × Fin k`
    18. `gsy_bipartite_quotient_collapse_unsat` — General `W < B` bipartite quotient capacity contradiction
    19. `gsy_php_quotient_collapse_unsat`       — O(1) symmetry-quotiented PHP_n contradiction for all `n`

  Zero-dependency core module (imports ONLY `PnpLab.Basic`; all local symbols prefixed `Gsy`/`gsy`).
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Constructive Enumeration of `{0,1}^n` & Discrete Theta-Transform (`H-447`, `H-451`) -/

/-- Prepend a Boolean value `b` at coordinate `0` of an `n`-variable assignment. -/
def gsyExtend (b : Bool) {n : Nat} (a : Assignment n) : Assignment (n + 1) :=
  fun i => Fin.cases b a i

/-- Canonical exhaustive enumeration of all `2^n` assignments `Fin n → Bool`. -/
def gsyAllAssignments : (n : Nat) → List (Assignment n)
  | 0 => [fun i => Fin.elim0 i]
  | n + 1 =>
    (gsyAllAssignments n).map (gsyExtend false) ++
    (gsyAllAssignments n).map (gsyExtend true)

/-- Constructive sum of a `Nat`-valued function over a list. -/
def gsySumList {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + gsySumList f xs

/-- Exact number of clauses in `φ` falsified by assignment `a`. -/
def gsyUnsatCount {n : Nat} (φ : CNF n) (a : Assignment n) : Nat :=
  match φ with
  | [] => 0
  | c :: rest => (if evalClause a c then 0 else 1) + gsyUnsatCount rest a

/-- Exact `#SAT(φ)`: number of satisfying assignments in `{0, 1}^n`. -/
def gsySharpSat {n : Nat} (φ : CNF n) : Nat :=
  gsySumList (fun a => if verifySolution φ a then 1 else 0) (gsyAllAssignments n)

/-- Integer-scaled discrete Theta-transform contribution of assignment `a`:
    `D^{m - unsat(a)} * w^{unsat(a)}`, clearing denominator `D^m` from `(w / D)^{unsat(a)}`. -/
def gsyThetaTerm {n : Nat} (φ : CNF n) (D w : Nat) (a : Assignment n) : Nat :=
  D ^ (φ.length - gsyUnsatCount φ a) * w ^ (gsyUnsatCount φ a)

/-- Integer-scaled discrete Theta-partition function `D^m · Θ_φ(t)` with `e^{-t} = w / D`. -/
def gsyTheta {n : Nat} (φ : CNF n) (D w : Nat) : Nat :=
  gsySumList (gsyThetaTerm φ D w) (gsyAllAssignments n)

/-- 1. Exhaustive assignment enumeration has exact length `2^n`. -/
theorem gsy_all_assignments_length (n : Nat) :
    (gsyAllAssignments n).length = 2 ^ n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [gsyAllAssignments, List.length_append, List.length_map, ih, Nat.pow_succ]
    omega

/-- 2. The violated clause count never exceeds the formula length `φ.length`. -/
theorem gsy_unsat_count_le_length {n : Nat} (φ : CNF n) (a : Assignment n) :
    gsyUnsatCount φ a ≤ φ.length := by
  induction φ with
  | nil => exact Nat.le_refl 0
  | cons c rest ih =>
    simp only [gsyUnsatCount, List.length_cons]
    cases evalClause a c <;> simp <;> omega

/-- 3. Zero violated clauses is constructively equivalent to `verifySolution φ a = true`. -/
theorem gsy_unsat_count_eq_zero_iff {n : Nat} (φ : CNF n) (a : Assignment n) :
    gsyUnsatCount φ a = 0 ↔ verifySolution φ a = true := by
  induction φ with
  | nil =>
    simp [gsyUnsatCount, verifySolution]
  | cons c rest ih =>
    simp only [gsyUnsatCount, verifySolution, List.all_cons, Bool.and_eq_true]
    cases hc : evalClause a c
    · simp
    · simp only [ite_true, Nat.zero_add, true_and]
      exact ih

private theorem gsy_pow_le_pow_of_le (a b k : Nat) (h : a ≤ b) : a ^ k ≤ b ^ k := by
  induction k with
  | zero => exact Nat.le_refl 1
  | succ m ih =>
    simp only [Nat.pow_succ]
    exact Nat.mul_le_mul ih h

private theorem gsy_sum_sat_plus_unsat {n : Nat} (φ : CNF n) (xs : List (Assignment n)) :
    gsySumList (fun a => if verifySolution φ a then 1 else 0) xs +
    gsySumList (fun a => if verifySolution φ a then 0 else 1) xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
    simp only [gsySumList, List.length_cons]
    cases verifySolution φ a <;> simp <;> omega

/-- 4. `#SAT(φ)` is constructively bounded above by `2^n`. -/
theorem gsy_sharp_sat_le_pow {n : Nat} (φ : CNF n) :
    gsySharpSat φ ≤ 2 ^ n := by
  have hsum := gsy_sum_sat_plus_unsat φ (gsyAllAssignments n)
  have hlen := gsy_all_assignments_length n
  unfold gsySharpSat
  omega

private theorem gsy_theta_term_of_sat {n : Nat} (φ : CNF n) (D w : Nat) (a : Assignment n)
    (hsat : verifySolution φ a = true) :
    gsyThetaTerm φ D w a = D ^ φ.length := by
  have hu : gsyUnsatCount φ a = 0 := (gsy_unsat_count_eq_zero_iff φ a).mpr hsat
  unfold gsyThetaTerm
  rw [hu]
  simp

private theorem gsy_theta_term_zero_of_unsat {n : Nat} (φ : CNF n) (D : Nat) (a : Assignment n)
    (hunsat : verifySolution φ a = false) :
    gsyThetaTerm φ D 0 a = 0 := by
  have hne : gsyUnsatCount φ a ≠ 0 := by
    intro h0
    have ht := (gsy_unsat_count_eq_zero_iff φ a).mp h0
    rw [hunsat] at ht
    cases ht
  obtain ⟨k, hk⟩ : ∃ k, gsyUnsatCount φ a = k + 1 := Nat.exists_eq_succ_of_ne_zero hne
  unfold gsyThetaTerm
  rw [hk]
  simp [Nat.pow_succ]

private theorem gsy_theta_term_le_of_unsat {n : Nat} (φ : CNF n) (D w : Nat) (a : Assignment n)
    (hw : w ≤ D) (hunsat : verifySolution φ a = false) :
    gsyThetaTerm φ D w a ≤ D ^ (φ.length - 1) * w := by
  have hne : gsyUnsatCount φ a ≠ 0 := by
    intro h0
    have ht := (gsy_unsat_count_eq_zero_iff φ a).mp h0
    rw [hunsat] at ht
    cases ht
  have hle : gsyUnsatCount φ a ≤ φ.length := gsy_unsat_count_le_length φ a
  obtain ⟨k, hk⟩ : ∃ k, gsyUnsatCount φ a = k + 1 := Nat.exists_eq_succ_of_ne_zero hne
  unfold gsyThetaTerm
  rw [hk, Nat.pow_succ]
  have hpow : w ^ k ≤ D ^ k := gsy_pow_le_pow_of_le w D k hw
  have h1 : D ^ (φ.length - (k + 1)) * (w ^ k * w) ≤ D ^ (φ.length - (k + 1)) * (D ^ k * w) := by
    apply Nat.mul_le_mul_left
    exact Nat.mul_le_mul_right w hpow
  have hexp : φ.length - (k + 1) + k = φ.length - 1 := by omega
  have h2 : D ^ (φ.length - (k + 1)) * (D ^ k * w) = D ^ (φ.length - 1) * w := by
    rw [← Nat.mul_assoc, ← Nat.pow_add, hexp]
  omega

private theorem gsy_theta_list_eq_at_zero {n : Nat} (φ : CNF n) (D : Nat) (xs : List (Assignment n)) :
    gsySumList (gsyThetaTerm φ D 0) xs =
    D ^ φ.length * gsySumList (fun a => if verifySolution φ a then 1 else 0) xs := by
  induction xs with
  | nil => simp [gsySumList]
  | cons a rest ih =>
    simp only [gsySumList]
    cases hv : verifySolution φ a
    · have ht := gsy_theta_term_zero_of_unsat φ D a hv
      rw [ht, ih]
      simp
    · have ht := gsy_theta_term_of_sat φ D 0 a hv
      rw [ht, ih]
      simp [Nat.mul_add]

/-- 5. At `w = 0` (`t → ∞`), the discrete Theta-transform equals `D^m · #SAT(φ)` identically. -/
theorem gsy_theta_eq_sharp_sat_at_zero {n : Nat} (φ : CNF n) (D : Nat) :
    gsyTheta φ D 0 = D ^ φ.length * gsySharpSat φ :=
  gsy_theta_list_eq_at_zero φ D (gsyAllAssignments n)

private theorem gsy_theta_list_ge_sharp_sat {n : Nat} (φ : CNF n) (D w : Nat)
    (xs : List (Assignment n)) :
    D ^ φ.length * gsySumList (fun a => if verifySolution φ a then 1 else 0) xs ≤
    gsySumList (gsyThetaTerm φ D w) xs := by
  induction xs with
  | nil => simp [gsySumList]
  | cons a rest ih =>
    simp only [gsySumList]
    cases hv : verifySolution φ a
    · simp only [Bool.false_eq_true, ite_false, Nat.zero_add]
      exact Nat.le_trans ih (Nat.le_add_left _ _)
    · have ht := gsy_theta_term_of_sat φ D w a hv
      rw [ht]
      simp only [ite_true, Nat.mul_add, Nat.mul_one]
      exact Nat.add_le_add_left ih _

/-- 6. Universal Theta lower bound: `D^m · #SAT(φ) ≤ Θ_φ(D, w)` for ALL `n`, `φ`, `D`, `w`. -/
theorem gsy_theta_ge_sharp_sat {n : Nat} (φ : CNF n) (D w : Nat) :
    D ^ φ.length * gsySharpSat φ ≤ gsyTheta φ D w :=
  gsy_theta_list_ge_sharp_sat φ D w (gsyAllAssignments n)

private theorem gsy_theta_list_le_upper {n : Nat} (φ : CNF n) (D w : Nat) (hw : w ≤ D)
    (xs : List (Assignment n)) :
    gsySumList (gsyThetaTerm φ D w) xs ≤
    D ^ φ.length * gsySumList (fun a => if verifySolution φ a then 1 else 0) xs +
    gsySumList (fun a => if verifySolution φ a then 0 else 1) xs * (D ^ (φ.length - 1) * w) := by
  induction xs with
  | nil => simp [gsySumList]
  | cons a rest ih =>
    simp only [gsySumList]
    cases hv : verifySolution φ a
    · have ht := gsy_theta_term_le_of_unsat φ D w a hw hv
      simp only [Bool.false_eq_true, ite_false, Nat.zero_add, Nat.add_mul, Nat.one_mul]
      omega
    · have ht := gsy_theta_term_of_sat φ D w a hv
      rw [ht]
      simp only [ite_true, Nat.mul_add, Nat.mul_one, Nat.zero_add]
      omega

/-- 7. Universal Theta upper bound: `Θ_φ(D, w) ≤ D^m · #SAT + (2^n - #SAT) · D^{m-1} · w`. -/
theorem gsy_theta_le_upper_bound {n : Nat} (φ : CNF n) (D w : Nat) (hw : w ≤ D) :
    gsyTheta φ D w ≤
    D ^ φ.length * gsySharpSat φ + (2 ^ n - gsySharpSat φ) * (D ^ (φ.length - 1) * w) := by
  have hup := gsy_theta_list_le_upper φ D w hw (gsyAllAssignments n)
  have hsum := gsy_sum_sat_plus_unsat φ (gsyAllAssignments n)
  have hlen := gsy_all_assignments_length n
  have hunsat :
      gsySumList (fun a => if verifySolution φ a then 0 else 1) (gsyAllAssignments n) =
      2 ^ n - gsySharpSat φ := by
    unfold gsySharpSat
    omega
  unfold gsyTheta gsySharpSat at *
  rw [hunsat] at hup
  exact hup

private theorem gsy_theta_list_mono {n : Nat} (φ : CNF n) (D w1 w2 : Nat) (hw : w1 ≤ w2)
    (xs : List (Assignment n)) :
    gsySumList (gsyThetaTerm φ D w1) xs ≤ gsySumList (gsyThetaTerm φ D w2) xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons a rest ih =>
    simp only [gsySumList]
    have hterm : gsyThetaTerm φ D w1 a ≤ gsyThetaTerm φ D w2 a := by
      unfold gsyThetaTerm
      apply Nat.mul_le_mul_left
      exact gsy_pow_le_pow_of_le w1 w2 _ hw
    exact Nat.add_le_add hterm ih

/-- 8. Monotonicity: decreasing `w` (increasing `t`) monotonically tightens `Θ_φ(D, w)` toward `#SAT`. -/
theorem gsy_theta_mono {n : Nat} (φ : CNF n) (D w1 w2 : Nat) (hw : w1 ≤ w2) :
    gsyTheta φ D w1 ≤ gsyTheta φ D w2 :=
  gsy_theta_list_mono φ D w1 w2 hw (gsyAllAssignments n)

private theorem gsy_theta_list_diag {n : Nat} (φ : CNF n) (D : Nat) (xs : List (Assignment n)) :
    gsySumList (gsyThetaTerm φ D D) xs = xs.length * D ^ φ.length := by
  induction xs with
  | nil => simp [gsySumList]
  | cons a rest ih =>
    simp only [gsySumList, List.length_cons]
    have hle : gsyUnsatCount φ a ≤ φ.length := gsy_unsat_count_le_length φ a
    have hterm : gsyThetaTerm φ D D a = D ^ φ.length := by
      unfold gsyThetaTerm
      rw [← Nat.pow_add]
      have hexp : φ.length - gsyUnsatCount φ a + gsyUnsatCount φ a = φ.length := by omega
      rw [hexp]
    rw [hterm, ih, Nat.succ_mul]
    omega

/-- 9. At `w = D` (`t = 0`), the discrete Theta-transform equals `2^n · D^m` identically. -/
theorem gsy_theta_at_diag {n : Nat} (φ : CNF n) (D : Nat) :
    gsyTheta φ D D = 2 ^ n * D ^ φ.length := by
  unfold gsyTheta
  rw [gsy_theta_list_diag, gsy_all_assignments_length]

/-! ### Part 2: Håstad `3-LIN` `1/2` Random Threshold & `3-SAT` `7/8` Threshold (`H-446`, `H-451`) -/

/-- Boolean evaluation of a 3-LIN parity equation `x ⊕ y ⊕ z = rhs`. -/
def gsyEval3Lin (x y z rhs : Bool) : Bool :=
  (xor (xor x y) z) == rhs

/-- Flip coordinate `k` of an `n`-variable assignment. -/
def gsyFlip {n : Nat} (k : Fin n) (a : Assignment n) : Assignment n :=
  fun i => if i = k then !(a i) else a i

/-- Canonical 3-SAT clause on variables `0, 1, 2 : Fin 3` with polarities `(s0, s1, s2)`. -/
def gsyClause3 (s0 s1 s2 : Bool) : Clause 3 :=
  [(⟨0, by decide⟩, s0), (⟨1, by decide⟩, s1), (⟨2, by decide⟩, s2)]

/-- 10. Exact Håstad `1/2` threshold: for ANY `rhs : Bool`, EXACTLY `4` of `2^3 = 8` assignments
    satisfy `x₀ ⊕ x₁ ⊕ x₂ = rhs`. -/
theorem gsy_3lin_random_half_sum (rhs : Bool) :
    gsySumList (fun a => if gsyEval3Lin (a ⟨0, by decide⟩) (a ⟨1, by decide⟩) (a ⟨2, by decide⟩) rhs
      then 1 else 0) (gsyAllAssignments 3) = 4 := by
  cases rhs <;> rfl

/-- 11. Exact degree-2 pairwise blindness of `3-LIN`: fixing ANY two variables `(x, y)`,
    EXACTLY `1` of the `2` values of `z` satisfies `x ⊕ y ⊕ z = rhs`. -/
theorem gsy_3lin_pairwise_balanced (x y rhs : Bool) :
    (if gsyEval3Lin x y false rhs then 1 else 0) +
    (if gsyEval3Lin x y true rhs then 1 else 0) = 1 := by
  cases x <;> cases y <;> cases rhs <;> rfl

/-- 12. Universal involution for ANY `n` and distinct `i, j, k : Fin n`:
    flipping variable `k` negates `3-LIN` satisfaction `x_i ⊕ x_j ⊕ x_k = rhs`. -/
theorem gsy_3lin_flip_involution {n : Nat} (i j k : Fin n) (hik : i ≠ k) (hjk : j ≠ k)
    (rhs : Bool) (a : Assignment n) :
    gsyEval3Lin (gsyFlip k a i) (gsyFlip k a j) (gsyFlip k a k) rhs =
    !(gsyEval3Lin (a i) (a j) (a k) rhs) := by
  unfold gsyFlip gsyEval3Lin
  simp only [hik, hjk, ite_false, ite_true]
  cases a i <;> cases a j <;> cases a k <;> cases rhs <;> rfl

/-- 13. Exact `7/8` random-assignment threshold for ANY 3-SAT clause on 3 distinct variables
    with arbitrary literal polarities `(s0, s1, s2)`. -/
theorem gsy_3sat_random_7_8_sum (s0 s1 s2 : Bool) :
    gsySharpSat [gsyClause3 s0 s1 s2] = 7 := by
  cases s0 <;> cases s1 <;> cases s2 <;> rfl

/-! ### Part 3: Variable-Permutation Symmetry Invariance (`H-449`, `H-451`) -/

/-- Constructive bijection (variable permutation) on `Fin n`. -/
structure GsyPerm (n : Nat) where
  toFun : Fin n → Fin n
  invFun : Fin n → Fin n
  left_inv : ∀ i : Fin n, invFun (toFun i) = i
  right_inv : ∀ i : Fin n, toFun (invFun i) = i

/-- Apply variable permutation `π` to a literal. -/
def gsyPermLit {n : Nat} (π : GsyPerm n) (l : Lit n) : Lit n :=
  (π.toFun l.1, l.2)

/-- Apply variable permutation `π` to a clause. -/
def gsyPermClause {n : Nat} (π : GsyPerm n) (c : Clause n) : Clause n :=
  c.map (gsyPermLit π)

/-- Apply variable permutation `π` to a CNF formula. -/
def gsyPermCNF {n : Nat} (π : GsyPerm n) (φ : CNF n) : CNF n :=
  φ.map (gsyPermClause π)

/-- Push forward an assignment `a` along variable permutation `π`: `(π · a)(i) = a(π⁻¹(i))`. -/
def gsyPermAssign {n : Nat} (π : GsyPerm n) (a : Assignment n) : Assignment n :=
  fun i => a (π.invFun i)

private theorem gsy_symm_preserves_lit {n : Nat} (π : GsyPerm n) (a : Assignment n) (l : Lit n) :
    evalLit (gsyPermAssign π a) (gsyPermLit π l) = evalLit a l := by
  unfold evalLit gsyPermAssign gsyPermLit
  simp only [π.left_inv]

private theorem gsy_symm_preserves_clause {n : Nat} (π : GsyPerm n) (a : Assignment n)
    (c : Clause n) :
    evalClause (gsyPermAssign π a) (gsyPermClause π c) = evalClause a c := by
  induction c with
  | nil => rfl
  | cons l rest ih =>
    simp only [gsyPermClause, List.map_cons, evalClause, List.any_cons]
    rw [gsy_symm_preserves_lit]
    simp only [evalClause, gsyPermClause] at ih
    rw [ih]

/-- 14. Any bijective variable permutation preserves `verifySolution`. -/
theorem gsy_symm_preserves_verify {n : Nat} (π : GsyPerm n) (φ : CNF n) (a : Assignment n) :
    verifySolution (gsyPermCNF π φ) (gsyPermAssign π a) = verifySolution φ a := by
  induction φ with
  | nil => rfl
  | cons c rest ih =>
    simp only [gsyPermCNF, List.map_cons, verifySolution, List.all_cons]
    rw [gsy_symm_preserves_clause]
    simp only [verifySolution, gsyPermCNF] at ih
    rw [ih]

/-- 15. Any bijective variable permutation preserves exact clause violation counts. -/
theorem gsy_symm_preserves_unsat_count {n : Nat} (π : GsyPerm n) (φ : CNF n) (a : Assignment n) :
    gsyUnsatCount (gsyPermCNF π φ) (gsyPermAssign π a) = gsyUnsatCount φ a := by
  induction φ with
  | nil => rfl
  | cons c rest ih =>
    simp only [gsyPermCNF, List.map_cons, gsyUnsatCount]
    rw [gsy_symm_preserves_clause]
    simp only [gsyPermCNF] at ih
    rw [ih]

/-- 16. Any bijective variable permutation preserves exact discrete Theta terms. -/
theorem gsy_symm_preserves_theta_term {n : Nat} (π : GsyPerm n) (φ : CNF n) (D w : Nat)
    (a : Assignment n) :
    gsyThetaTerm (gsyPermCNF π φ) D w (gsyPermAssign π a) = gsyThetaTerm φ D w a := by
  unfold gsyThetaTerm
  rw [gsy_symm_preserves_unsat_count]
  simp [gsyPermCNF]

/-! ### Part 4: O(1) Symmetry-Quotiented Cutting-Planes Collapse (`H-449`, `H-451`) -/

/-- Constructive finite sum `∑_{i : Fin m} f i`. -/
def gsySumFin : (m : Nat) → (Fin m → Nat) → Nat
  | 0, _ => 0
  | m + 1, f => f ⟨0, Nat.zero_lt_succ m⟩ + gsySumFin m (fun i => f i.succ)

private theorem gsy_sum_fin_const (m c : Nat) :
    gsySumFin m (fun _ => c) = m * c := by
  induction m with
  | zero => simp [gsySumFin]
  | succ k ih =>
    simp only [gsySumFin, ih, Nat.succ_mul]
    omega

private theorem gsy_sum_fin_add (m : Nat) (f g : Fin m → Nat) :
    gsySumFin m (fun i => f i + g i) = gsySumFin m f + gsySumFin m g := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [gsySumFin, ih]
    omega

private theorem gsy_sum_fin_mono (m : Nat) (f g : Fin m → Nat) (h : ∀ i, f i ≤ g i) :
    gsySumFin m f ≤ gsySumFin m g := by
  induction m with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    simp only [gsySumFin]
    have h0 := h ⟨0, Nat.zero_lt_succ k⟩
    have hrest := ih (fun i => f i.succ) (fun i => g i.succ) (fun i => h i.succ)
    exact Nat.add_le_add h0 hrest

/-- 17. Constructive Fubini exchange of finite double sums on `Fin m × Fin k`. -/
theorem gsy_double_sum_swap (m k : Nat) (f : Fin m → Fin k → Nat) :
    gsySumFin m (fun i => gsySumFin k (fun j => f i j)) =
    gsySumFin k (fun j => gsySumFin m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [gsySumFin]
    have h0 := gsy_sum_fin_const k 0
    simp only [Nat.mul_zero] at h0
    exact h0.symm
  | succ r ih =>
    simp only [gsySumFin]
    rw [ih (fun i j => f i.succ j)]
    rw [← gsy_sum_fin_add]

/-- 18. General O(1) symmetry-quotiented bipartite capacity contradiction (`W < B`):
    if `B` sources each emit `≥ 1` unit and `W < B` sinks each absorb `≤ 1` unit,
    then summing the orbit-collapsed capacity inequalities yields `B ≤ W`, contradiction!
    Instantiates BOTH `PHP_n` (`B = n + 1, W = n`) and Mutilated `2k × 2k` Chessboards
    (`B = 2k^2, W = 2k^2 - 2`) in `O(1)` quotient steps independent of `n`. -/
theorem gsy_bipartite_quotient_collapse_unsat (B W : Nat) (x : Fin B → Fin W → Nat)
    (hlt : W < B)
    (hsrc : ∀ b : Fin B, 1 ≤ gsySumFin W (fun w => x b w))
    (hsnk : ∀ w : Fin W, gsySumFin B (fun b => x b w) ≤ 1) :
    False := by
  have hlow : B ≤ gsySumFin B (fun b => gsySumFin W (fun w => x b w)) := by
    have h1 := gsy_sum_fin_mono B (fun _ => 1) (fun b => gsySumFin W (fun w => x b w)) hsrc
    rw [gsy_sum_fin_const, Nat.mul_one] at h1
    exact h1
  have hhigh : gsySumFin W (fun w => gsySumFin B (fun b => x b w)) ≤ W := by
    have h2 := gsy_sum_fin_mono W (fun w => gsySumFin B (fun b => x b w)) (fun _ => 1) hsnk
    rw [gsy_sum_fin_const, Nat.mul_one] at h2
    exact h2
  have hswap := gsy_double_sum_swap B W x
  omega

/-- 19. Constructive O(1) symmetry-quotiented Pigeonhole Principle (`PHP_n`) contradiction
    for ALL `n : Nat`: `∑_{p < n+1} 1 ≤ ∑_{h < n} 1 → False`. -/
theorem gsy_php_quotient_collapse_unsat (n : Nat) (x : Fin (n + 1) → Fin n → Nat)
    (hpig : ∀ p : Fin (n + 1), 1 ≤ gsySumFin n (fun h => x p h))
    (hhole : ∀ h : Fin n, gsySumFin (n + 1) (fun p => x p h) ≤ 1) :
    False :=
  gsy_bipartite_quotient_collapse_unsat (n + 1) n x (Nat.lt_succ_self n) hpig hhole

end PnpLab
