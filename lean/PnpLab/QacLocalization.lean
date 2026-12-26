/-
  PnpLab.QacLocalization — Constructive QAC^0 vs QAC_f^0 / TC^0 Boundary & Natural Proofs Kernel
  Campaign 7, Milestone M5 (Wave 51, H-543..H-552: F4-qac0-vs-qacf0-boundary).

  Pure Lean 4.14.0 `Init` + `import PnpLab.Basic` (zero Mathlib, zero `sorry`,
  zero `Classical.choice`, zero `native_decide`, zero custom axioms).
  Every declaration (public and private) uses the unique `c7qac` / `C7QAC` prefix.
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Depth-2 `TC^0` Threshold-Circuit Exactness for `Parity` & `Majority` -/

/-- Hamming weight (number of `true` bits) of a Boolean vector. -/
def c7qac_weight : List Bool → Nat
  | [] => 0
  | b :: xs => (if b then 1 else 0) + c7qac_weight xs

/-- Exact Boolean parity (XOR of all bits). -/
def c7qac_parity : List Bool → Bool
  | [] => false
  | b :: xs => xor b (c7qac_parity xs)

/-- Bitwise complement of a Boolean vector. -/
def c7qac_bit_not (xs : List Bool) : List Bool :=
  xs.map (fun b => !b)

/-- Unweighted threshold gate `T_t(xs) := [weight(xs) ≥ t]`. -/
def c7qac_threshold (t : Nat) (xs : List Bool) : Bool :=
  decide (t ≤ c7qac_weight xs)

/-- Depth-1 `TC^0` majority gate `MAJ(xs) := T_{⌊n/2⌋ + 1}(xs)`. -/
def c7qac_majority (xs : List Bool) : Bool :=
  c7qac_threshold (xs.length / 2 + 1) xs

/-- Signed alternating term `(-1)^k · [b]` used in the depth-2 `TC^0` parity top gate. -/
def c7qac_alt_term (k : Nat) (b : Bool) : Int :=
  if b then (if k % 2 = 0 then 1 else -1) else 0

/-- Alternating threshold sum `∑_{k=0}^{m-1} (-1)^k · T_{k+1}(xs)`. -/
def c7qac_tc0_parity_sum (m : Nat) (xs : List Bool) : Int :=
  match m with
  | 0 => 0
  | k + 1 => c7qac_tc0_parity_sum k xs + c7qac_alt_term k (c7qac_threshold (k + 1) xs)

/-- Depth-2 `TC^0` threshold-of-thresholds gate computing exact `Parity_n`. -/
def c7qac_tc0_parity_gate (xs : List Bool) : Bool :=
  decide (1 ≤ c7qac_tc0_parity_sum xs.length xs)

/-- Pointwise dominance `xs ≤ ys` on equal-length bitstrings. -/
inductive C7QACBitLe : List Bool → List Bool → Prop where
  | nil : C7QACBitLe [] []
  | cons {x y : Bool} {xs ys : List Bool}
      (hxy : x = true → y = true) (hrest : C7QACBitLe xs ys) :
      C7QACBitLe (x :: xs) (y :: ys)

private theorem c7qac_weight_le_length (xs : List Bool) :
    c7qac_weight xs ≤ xs.length := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons b xs ih =>
    cases b <;> simp [c7qac_weight] <;> omega

private theorem c7qac_alt_sum_prefix (xs : List Bool) (m : Nat)
    (hm : m ≤ c7qac_weight xs) :
    c7qac_tc0_parity_sum m xs = (m % 2 : Int) := by
  induction m with
  | zero => rfl
  | succ k ih =>
    have hk : k ≤ c7qac_weight xs := by omega
    have hprev := ih hk
    have hthr : c7qac_threshold (k + 1) xs = true := by
      unfold c7qac_threshold
      exact decide_eq_true hm
    simp only [c7qac_tc0_parity_sum, hprev, hthr, c7qac_alt_term, ↓reduceIte]
    by_cases hev : k % 2 = 0
    · simp only [hev, ↓reduceIte]
      omega
    · simp only [hev, ↓reduceIte]
      omega

private theorem c7qac_alt_sum_tail (xs : List Bool) (m : Nat)
    (hm : c7qac_weight xs ≤ m) :
    c7qac_tc0_parity_sum m xs = (c7qac_weight xs % 2 : Int) := by
  induction m with
  | zero =>
    have hw : c7qac_weight xs = 0 := by omega
    simp only [c7qac_tc0_parity_sum, hw]
    rfl
  | succ k ih =>
    by_cases hle : k + 1 ≤ c7qac_weight xs
    · have heq : c7qac_weight xs = k + 1 := by omega
      rw [← heq]
      exact c7qac_alt_sum_prefix xs (c7qac_weight xs) (Nat.le_refl _)
    · have hk : c7qac_weight xs ≤ k := by omega
      have hthr : c7qac_threshold (k + 1) xs = false := by
        unfold c7qac_threshold
        exact decide_eq_false hle
      simp only [c7qac_tc0_parity_sum, hthr, c7qac_alt_term, Bool.false_eq_true, ↓reduceIte, Int.add_zero]
      exact ih hk

/-- Theorem 1: Parity equals oddness of Hamming weight for every Boolean string. -/
theorem c7qac_parity_iff_weight_odd (xs : List Bool) :
    c7qac_parity xs = decide (c7qac_weight xs % 2 = 1) := by
  induction xs with
  | nil => rfl
  | cons b xs ih =>
    simp only [c7qac_parity, c7qac_weight, ih]
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Bool.false_xor]
    · simp only [↓reduceIte, Bool.true_xor]
      by_cases h : c7qac_weight xs % 2 = 1
      · have h1 : (1 + c7qac_weight xs) % 2 ≠ 1 := by omega
        simp only [decide_eq_true h, Bool.not_true, decide_eq_false h1]
      · have h1 : (1 + c7qac_weight xs) % 2 = 1 := by omega
        simp only [decide_eq_false h, Bool.not_false, decide_eq_true h1]

/-- Theorem 2: Exact depth-2 `TC^0` threshold-of-thresholds gate computes `Parity_n` for all `n`. -/
theorem c7qac_tc0_depth2_parity_exact (xs : List Bool) :
    c7qac_tc0_parity_gate xs = c7qac_parity xs := by
  rw [c7qac_parity_iff_weight_odd]
  unfold c7qac_tc0_parity_gate
  rw [c7qac_alt_sum_tail xs xs.length (c7qac_weight_le_length xs)]
  by_cases h : c7qac_weight xs % 2 = 1
  · have h1 : (1 : Int) ≤ (c7qac_weight xs % 2 : Int) := by omega
    simp only [decide_eq_true h, decide_eq_true h1]
  · have h1 : ¬ ((1 : Int) ≤ (c7qac_weight xs % 2 : Int)) := by omega
    simp only [decide_eq_false h, decide_eq_false h1]

private theorem c7qac_bitle_len_and_weight {xs ys : List Bool} (h : C7QACBitLe xs ys) :
    xs.length = ys.length ∧ c7qac_weight xs ≤ c7qac_weight ys := by
  induction h with
  | nil => exact ⟨rfl, Nat.le_refl 0⟩
  | @cons x y xs ys hxy _ ih =>
    rcases ih with ⟨hlen, hw⟩
    refine ⟨by simp only [List.length, hlen], ?_⟩
    cases x
    · cases y <;> simp [c7qac_weight] <;> omega
    · have hy : y = true := hxy rfl
      subst hy
      simp [c7qac_weight]
      omega

/-- Theorem 3: Depth-1 `TC^0` Majority is monotone under pointwise bit dominance. -/
theorem c7qac_majority_monotone (xs ys : List Bool)
    (h : C7QACBitLe xs ys) (hmaj : c7qac_majority xs = true) :
    c7qac_majority ys = true := by
  rcases c7qac_bitle_len_and_weight h with ⟨hlen, hw⟩
  unfold c7qac_majority c7qac_threshold at hmaj ⊢
  have h1 : xs.length / 2 + 1 ≤ c7qac_weight xs := of_decide_eq_true hmaj
  exact decide_eq_true (by omega)

private theorem c7qac_weight_bitnot_add (xs : List Bool) :
    c7qac_weight (c7qac_bit_not xs) + c7qac_weight xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons b xs ih =>
    cases b <;> simp [c7qac_bit_not, c7qac_weight] at ih ⊢ <;> omega

/-- Theorem 4: Majority is self-dual (`MAJ(!xs) = !MAJ(xs)`) on every odd-length string. -/
theorem c7qac_majority_odd_self_dual (xs : List Bool) (hodd : xs.length % 2 = 1) :
    c7qac_majority (c7qac_bit_not xs) = !(c7qac_majority xs) := by
  have hlen : (c7qac_bit_not xs).length = xs.length := List.length_map _ _
  have hsum : c7qac_weight (c7qac_bit_not xs) + c7qac_weight xs = xs.length :=
    c7qac_weight_bitnot_add xs
  unfold c7qac_majority c7qac_threshold
  rw [hlen]
  by_cases h : xs.length / 2 + 1 ≤ c7qac_weight xs
  · have hnot : ¬ (xs.length / 2 + 1 ≤ c7qac_weight (c7qac_bit_not xs)) := by omega
    simp only [decide_eq_true h, Bool.not_true, decide_eq_false hnot]
  · have hyes : xs.length / 2 + 1 ≤ c7qac_weight (c7qac_bit_not xs) := by omega
    simp only [decide_eq_false h, Bool.not_false, decide_eq_true hyes]

/-! ### Part 2: Quantum Fan-Out Involution, Bounded Fan-Out & `CAT`/Parity Duality -/

/-- Classical action of unbounded fan-out on target wires: `t ↦ t ⊕ c^m`. -/
def c7qac_xor_all (c : Bool) (ts : List Bool) : List Bool :=
  ts.map (fun b => xor b c)

/-- Unbounded quantum fan-out basis action `F_m |c, ts⟩ = |c, ts ⊕ c^m⟩`. -/
def c7qac_fan_out (c : Bool) (ts : List Bool) : Bool × List Bool :=
  (c, c7qac_xor_all c ts)

/-- Bounded `k`-fan-out basis action: flips at most the first `k` target bits when `c = true`. -/
def c7qac_bounded_fan_out : Nat → Bool → List Bool → List Bool
  | 0, _, ts => ts
  | _, _, [] => []
  | k + 1, c, b :: ts => xor b c :: c7qac_bounded_fan_out k c ts

/-- GF(2) inner product `⟨u, v⟩ mod 2` on Boolean strings. -/
def c7qac_inner_mod2 : List Bool → List Bool → Bool
  | [], _ => false
  | _, [] => false
  | a :: u, b :: v => xor (a && b) (c7qac_inner_mod2 u v)

/-- Phase sign `(-1)^b ∈ {+1, -1}`. -/
def c7qac_sign (b : Bool) : Int :=
  if b then -1 else 1

/-- Exact Hamming distance on `List Bool`. -/
def c7qac_hamming : List Bool → List Bool → Nat
  | [], _ => 0
  | _, [] => 0
  | a :: xs, b :: ys => (if a == b then 0 else 1) + c7qac_hamming xs ys

private theorem c7qac_xorAll_invol (c : Bool) (ts : List Bool) :
    c7qac_xor_all c (c7qac_xor_all c ts) = ts := by
  induction ts with
  | nil => rfl
  | cons b ts ih =>
    unfold c7qac_xor_all at ih ⊢
    simp only [List.map]
    rw [ih]
    cases b <;> cases c <;> rfl

/-- Theorem 5: Quantum fan-out `F_m` is an exact involution (`F_m² = I`) for all widths `m`. -/
theorem c7qac_fanout_involution (c : Bool) (ts : List Bool) :
    let r := c7qac_fan_out c ts
    c7qac_fan_out r.1 r.2 = (c, ts) := by
  simp only [c7qac_fan_out, c7qac_xorAll_invol]

/-- Theorem 6: Single-layer fan-out maps `|c, 0^m⟩` to `|c, c^m⟩`, creating `CAT_{m+1}` in depth 1. -/
theorem c7qac_fanout_cat_creation (m : Nat) (c : Bool) :
    c7qac_fan_out c (List.replicate m false) = (c, List.replicate m c) := by
  unfold c7qac_fan_out c7qac_xor_all
  congr 1
  induction m with
  | zero => rfl
  | succ m ih =>
    cases c <;> simp only [List.replicate, List.map, Bool.false_xor, ih]

/-- Theorem 7: Universal phase-exponent identity `⟨y, t ⊕ c^m⟩ = ⟨y, t⟩ ⊕ (c ∧ Parity(y))`
    underpinning the Hadamard conjugation `H^{⊗(m+1)} F_m H^{⊗(m+1)} = PAR_m`. -/
theorem c7qac_fanout_phase_parity_duality (c : Bool) (y t : List Bool)
    (hlen : y.length = t.length) :
    c7qac_inner_mod2 y (c7qac_xor_all c t) = xor (c7qac_inner_mod2 y t) (c && c7qac_parity y) := by
  induction y generalizing t with
  | nil =>
    cases t with
    | nil =>
      cases c <;> rfl
    | cons _ _ =>
      simp only [List.length] at hlen
      omega
  | cons a ys ih =>
    cases t with
    | nil =>
      simp only [List.length] at hlen
      omega
    | cons b ts =>
      simp only [List.length] at hlen
      have hsub : ys.length = ts.length := by omega
      simp only [c7qac_xor_all, List.map, c7qac_inner_mod2, c7qac_parity]
      have hrec := ih ts hsub
      unfold c7qac_xor_all at hrec
      rw [hrec]
      cases a <;> cases b <;> cases c <;>
        cases c7qac_inner_mod2 ys ts <;> cases c7qac_parity ys <;> rfl

/-- Theorem 8: Hadamard control-wire interference sum `∑_{c ∈ {0,1}} (-1)^{c(b ⊕ a ⊕ Parity(y))}`
    equals `2` iff `b = a ⊕ Parity(y)` and `0` otherwise. -/
theorem c7qac_fanout_hadamard_control_sum (a b : Bool) (y : List Bool) :
    c7qac_sign (xor (xor b a) (c7qac_parity y) && false) +
    c7qac_sign (xor (xor b a) (c7qac_parity y) && true) =
      if b == xor a (c7qac_parity y) then 2 else 0 := by
  cases a <;> cases b <;> cases c7qac_parity y <;> rfl

private theorem c7qac_bounded_fanout_hamming_le (k : Nat) (c : Bool) (ts : List Bool) :
    c7qac_hamming ts (c7qac_bounded_fan_out k c ts) ≤ k := by
  induction k generalizing ts with
  | zero =>
    induction ts with
    | nil => exact Nat.le_refl 0
    | cons b ts ih =>
      simp only [c7qac_bounded_fan_out, c7qac_hamming] at ih ⊢
      cases b <;> simp only [beq_self_eq_true, ↓reduceIte, Nat.zero_add] <;> exact ih
  | succ k ih =>
    cases ts with
    | nil => exact Nat.zero_le _
    | cons b ts =>
      have htail := ih ts
      cases b <;> cases c <;> simp [c7qac_bounded_fan_out, c7qac_hamming] <;> omega

private theorem c7qac_hamming_replicate_false_true (n : Nat) :
    c7qac_hamming (List.replicate n false) (List.replicate n true) = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [List.replicate, c7qac_hamming, ih]
    omega

/-- Theorem 9: Single-layer `k`-bounded fan-out cannot map `|0^n⟩` to `|1^n⟩` whenever `k < n`. -/
theorem c7qac_bounded_fanout_cat_obstruction (k n : Nat) (hkn : k < n) :
    c7qac_bounded_fan_out k true (List.replicate n false) ≠ List.replicate n true := by
  intro heq
  have hle := c7qac_bounded_fanout_hamming_le k true (List.replicate n false)
  rw [heq, c7qac_hamming_replicate_false_true n] at hle
  omega

/-! ### Part 3: Hamming-Ball Geometry & Bounded-Fanin Depth-`d` Lightcone Lower Bounds -/

private theorem c7qac_hamming_symm (xs ys : List Bool) :
    c7qac_hamming xs ys = c7qac_hamming ys xs := by
  induction xs generalizing ys with
  | nil =>
    cases ys <;> rfl
  | cons a xs ih =>
    cases ys with
    | nil => rfl
    | cons b ys =>
      simp only [c7qac_hamming, ih ys]
      cases a <;> cases b <;> rfl

private theorem c7qac_hamming_bitnot_self (xs : List Bool) :
    c7qac_hamming xs (c7qac_bit_not xs) = xs.length := by
  induction xs with
  | nil => rfl
  | cons b xs ih =>
    unfold c7qac_bit_not at ih ⊢
    cases b <;> simp [c7qac_hamming, ih] <;> omega

/-- Theorem 10: Universal Hamming triangle inequality on equal-length bitstrings. -/
theorem c7qac_hamming_triangle (xs ys zs : List Bool)
    (hxy : xs.length = ys.length) (hyz : ys.length = zs.length) :
    c7qac_hamming xs zs ≤ c7qac_hamming xs ys + c7qac_hamming ys zs := by
  induction xs generalizing ys zs with
  | nil =>
    simp only [c7qac_hamming]
    exact Nat.zero_le _
  | cons x xs ih =>
    cases ys with
    | nil =>
      simp only [List.length] at hxy
      omega
    | cons y ys =>
      cases zs with
      | nil =>
        simp only [List.length] at hyz
        omega
      | cons z zs =>
        simp only [List.length] at hxy hyz
        have hrec := ih ys zs (by omega) (by omega)
        simp only [c7qac_hamming]
        cases x <;> cases y <;> cases z <;> simp only [beq_self_eq_true, ↓reduceIte] <;> omega

/-- Theorem 11: Antipodal Hamming balls of radius `r` are disjoint whenever `2 * r < n`. -/
theorem c7qac_antipodal_balls_disjoint (xs z : List Bool) (r : Nat)
    (hz : z.length = xs.length) (hr : 2 * r < xs.length)
    (hin : c7qac_hamming xs z ≤ r) :
    r < c7qac_hamming (c7qac_bit_not xs) z := by
  have hlen_not : (c7qac_bit_not xs).length = xs.length := List.length_map _ _
  have htri := c7qac_hamming_triangle xs z (c7qac_bit_not xs) hz.symm (by omega)
  rw [c7qac_hamming_bitnot_self xs] at htri
  rw [c7qac_hamming_symm z (c7qac_bit_not xs)] at htri
  omega

/-- Constructive enumeration `[0, 1, ..., n-1]` of `Fin n` (zero Mathlib). -/
def c7qac_fin_range : (n : Nat) → List (Fin n)
  | 0 => []
  | n + 1 => ⟨0, Nat.zero_lt_succ n⟩ :: (c7qac_fin_range n).map Fin.succ

/-- Computable Boolean membership test on `List (Fin n)` (zero `Classical.choice`). -/
def c7qac_fin_mem {n : Nat} (i : Fin n) (S : List (Fin n)) : Bool :=
  S.any (fun j => j == i)

/-- Depth-`d` Boolean circuit with fan-in `f` on `n` input variables. -/
inductive C7QACCircuit (f n : Nat) : Nat → Type where
  | leaf (i : Fin n) : C7QACCircuit f n 0
  | const (b : Bool) : C7QACCircuit f n 0
  | gate {d : Nat} (op : (Fin f → Bool) → Bool)
      (children : Fin f → C7QACCircuit f n d) : C7QACCircuit f n (d + 1)

/-- Exact evaluation of a depth-`d` fan-in-`f` circuit on `Assignment n` (from `PnpLab.Basic`). -/
def c7qac_eval {f n : Nat} : {d : Nat} → C7QACCircuit f n d → Assignment n → Bool
  | 0, C7QACCircuit.leaf i, x => x i
  | 0, C7QACCircuit.const b, _ => b
  | _ + 1, C7QACCircuit.gate op children, x => op (fun j => c7qac_eval (children j) x)

/-- Exact causal lightcone (list of input coordinates queried by a circuit). -/
def c7qac_lightcone {f n : Nat} : {d : Nat} → C7QACCircuit f n d → List (Fin n)
  | 0, C7QACCircuit.leaf i => [i]
  | 0, C7QACCircuit.const _ => []
  | _ + 1, C7QACCircuit.gate _ children =>
      (c7qac_fin_range f).flatMap (fun j => c7qac_lightcone (children j))

/-- Parity of an `Assignment n` over `0 .. n-1`. -/
def c7qac_assign_parity {n : Nat} (x : Assignment n) : Bool :=
  c7qac_parity ((c7qac_fin_range n).map x)

/-- Bitwise complement of an `Assignment n`. -/
def c7qac_assign_not {n : Nat} (x : Assignment n) : Assignment n :=
  fun i => !(x i)

/-- Flip every coordinate outside `S`, keeping coordinates inside `S` fixed. -/
def c7qac_anti_outside {n : Nat} (S : List (Fin n)) (x : Assignment n) : Assignment n :=
  fun i => if c7qac_fin_mem i S then x i else !(x i)

/-- Hamming distance between two `Assignment n` maps. -/
def c7qac_assign_hamming {n : Nat} (x y : Assignment n) : Nat :=
  c7qac_hamming ((c7qac_fin_range n).map x) ((c7qac_fin_range n).map y)

private theorem c7qac_finRange_length (n : Nat) :
    (c7qac_fin_range n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [c7qac_fin_range, List.length, List.length_map, ih]

private theorem c7qac_mem_finRange {n : Nat} (i : Fin n) :
    i ∈ c7qac_fin_range n := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    refine Fin.cases ?_ ?_ i
    · exact List.mem_cons_self _ _
    · intro j
      exact List.mem_cons_of_mem _ (List.mem_map_of_mem Fin.succ (ih j))

private theorem c7qac_finRange_nodup (n : Nat) :
    (c7qac_fin_range n).Nodup := by
  induction n with
  | zero => exact List.nodup_nil
  | succ n ih =>
    unfold c7qac_fin_range
    refine List.nodup_cons.mpr ⟨?_, ?_⟩
    · intro hmem
      rcases List.mem_map.mp hmem with ⟨j, _, hj⟩
      exact Fin.succ_ne_zero j hj
    · exact List.Pairwise.map Fin.succ (fun _ _ hne heq => hne (Fin.succ_inj.mp heq)) ih

private theorem c7qac_flatMap_length_le {α β : Type} (ls : List α) (g : α → List β) (B : Nat)
    (hB : ∀ a ∈ ls, (g a).length ≤ B) :
    (ls.flatMap g).length ≤ ls.length * B := by
  induction ls with
  | nil => simp only [List.flatMap_nil, List.length, Nat.zero_mul, Nat.le_refl]
  | cons a as ih =>
    simp only [List.flatMap_cons, List.length_append, List.length]
    have ha : (g a).length ≤ B := hB a (List.mem_cons_self _ _)
    have has : (as.flatMap g).length ≤ as.length * B :=
      ih (fun x hx => hB x (List.mem_cons_of_mem _ hx))
    have hmul : (as.length + 1) * B = as.length * B + B := Nat.succ_mul as.length B
    omega

/-- Theorem 12: Every depth-`d`, fan-in-`f` circuit has lightcone size at most `f^d`. -/
theorem c7qac_lightcone_size_le_pow {f n d : Nat} (C : C7QACCircuit f n d) :
    (c7qac_lightcone C).length ≤ f ^ d := by
  induction C with
  | leaf _ =>
    simp only [c7qac_lightcone, List.length, Nat.pow_zero, Nat.le_refl]
  | const _ =>
    simp only [c7qac_lightcone, List.length, Nat.pow_zero]
    exact Nat.zero_le 1
  | @gate d _ children ih =>
    simp only [c7qac_lightcone]
    have hle := c7qac_flatMap_length_le (c7qac_fin_range f)
      (fun j => c7qac_lightcone (children j)) (f ^ d)
      (fun j _ => ih j)
    rw [c7qac_finRange_length f] at hle
    have hpow : f * f ^ d = f ^ (d + 1) := by
      rw [Nat.pow_succ, Nat.mul_comm]
    omega

private theorem c7qac_finMem_eq_true {n : Nat} (i : Fin n) (S : List (Fin n)) :
    c7qac_fin_mem i S = true ↔ i ∈ S := by
  unfold c7qac_fin_mem
  simp only [List.any_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨j, hj, rfl⟩
    exact hj
  · intro hi
    exact ⟨i, hi, rfl⟩

private theorem c7qac_eval_depends_only_on_lightcone {f n d : Nat}
    (C : C7QACCircuit f n d) (x y : Assignment n)
    (hagree : ∀ i : Fin n, c7qac_fin_mem i (c7qac_lightcone C) = true → x i = y i) :
    c7qac_eval C x = c7qac_eval C y := by
  induction C with
  | leaf i =>
    apply hagree i
    exact (c7qac_finMem_eq_true i [i]).mpr (List.mem_cons_self _ _)
  | const _ => rfl
  | @gate _ op children ih =>
    simp only [c7qac_eval]
    congr 1
    funext j
    apply ih j
    intro i hi
    apply hagree i
    have hmem : i ∈ c7qac_lightcone (children j) := (c7qac_finMem_eq_true i _).mp hi
    apply (c7qac_finMem_eq_true i _).mpr
    simp only [c7qac_lightcone, List.mem_flatMap]
    exact ⟨j, c7qac_mem_finRange j, hmem⟩

private def c7qac_erase_one {n : Nat} (i : Fin n) : List (Fin n) → List (Fin n)
  | [] => []
  | j :: js => if j == i then js else j :: c7qac_erase_one i js

private theorem c7qac_eraseOne_length {n : Nat} (i : Fin n) (S : List (Fin n))
    (hmem : c7qac_fin_mem i S = true) :
    (c7qac_erase_one i S).length + 1 = S.length := by
  induction S with
  | nil =>
    simp only [c7qac_fin_mem, List.any_nil, Bool.false_eq_true] at hmem
  | cons j js ih =>
    unfold c7qac_erase_one
    by_cases hji : j == i
    · simp only [hji, ↓reduceIte, List.length]
    · simp only [hji, Bool.false_eq_true, ↓reduceIte, List.length]
      have hjs : c7qac_fin_mem i js = true := by
        unfold c7qac_fin_mem at hmem ⊢
        simp only [List.any_cons, Bool.or_eq_true] at hmem
        rcases hmem with h1 | h2
        · exact absurd h1 hji
        · exact h2
      have hrec := ih hjs
      omega

private theorem c7qac_finMem_eraseOne_ne {n : Nat} (i k : Fin n) (S : List (Fin n))
    (hne : k ≠ i) :
    c7qac_fin_mem k (c7qac_erase_one i S) = c7qac_fin_mem k S := by
  induction S with
  | nil => rfl
  | cons j js ih =>
    unfold c7qac_erase_one
    by_cases hji : j == i
    · have hjeq : j = i := beq_iff_eq.mp hji
      have hjk : (j == k) = false := beq_false_of_ne (fun h => hne (h.symm.trans hjeq))
      simp only [hji, ↓reduceIte, c7qac_fin_mem, List.any_cons, hjk, Bool.false_or]
    · simp only [hji, Bool.false_eq_true, ↓reduceIte, c7qac_fin_mem, List.any_cons]
      unfold c7qac_fin_mem at ih
      rw [ih]

private theorem c7qac_pigeonhole_outside {n : Nat} (ls S : List (Fin n))
    (hnodup : ls.Nodup) (hlt : S.length < ls.length) :
    ∃ i : Fin n, i ∈ ls ∧ c7qac_fin_mem i S = false := by
  induction ls generalizing S with
  | nil =>
    simp only [List.length] at hlt
    omega
  | cons a as ih =>
    rcases List.nodup_cons.mp hnodup with ⟨ha_not, has_nodup⟩
    cases hmem : c7qac_fin_mem a S
    · exact ⟨a, List.mem_cons_self _ _, hmem⟩
    · have hlen := c7qac_eraseOne_length a S hmem
      simp only [List.length] at hlt
      have hlt' : (c7qac_erase_one a S).length < as.length := by omega
      rcases ih (c7qac_erase_one a S) has_nodup hlt' with ⟨i, hi_as, hi_not⟩
      have hne : i ≠ a := fun heq => ha_not (heq ▸ hi_as)
      rw [c7qac_finMem_eraseOne_ne a i S hne] at hi_not
      exact ⟨i, List.mem_cons_of_mem _ hi_as, hi_not⟩

private theorem c7qac_map_flip_outside {n : Nat} (ls : List (Fin n)) (i₀ : Fin n)
    (x : Assignment n) (hnot : i₀ ∉ ls) :
    ls.map (fun j => if j == i₀ then !(x j) else x j) = ls.map x := by
  induction ls with
  | nil => rfl
  | cons a as ih =>
    have hne : a ≠ i₀ := fun heq => hnot (heq ▸ List.mem_cons_self _ _)
    have hnot' : i₀ ∉ as := fun hm => hnot (List.mem_cons_of_mem _ hm)
    have hbeq : (a == i₀) = false := beq_false_of_ne hne
    simp only [List.map, hbeq, Bool.false_eq_true, ↓reduceIte, ih hnot']

private theorem c7qac_parity_flip_in_nodup {n : Nat} (ls : List (Fin n)) (i₀ : Fin n)
    (x : Assignment n) (hnodup : ls.Nodup) (hmem : i₀ ∈ ls) :
    c7qac_parity (ls.map (fun j => if j == i₀ then !(x j) else x j)) =
      !(c7qac_parity (ls.map x)) := by
  induction ls with
  | nil => cases hmem
  | cons a as ih =>
    rcases List.nodup_cons.mp hnodup with ⟨ha_not, has_nodup⟩
    simp only [List.map, c7qac_parity]
    by_cases heq : a = i₀
    · subst heq
      rw [beq_self_eq_true, if_pos rfl, c7qac_map_flip_outside as a x ha_not]
      cases x a <;> cases c7qac_parity (as.map x) <;> rfl
    · have hbeq : (a == i₀) = false := beq_false_of_ne heq
      have hi_as : i₀ ∈ as := by
        rcases List.mem_cons.mp hmem with h1 | h2
        · exact absurd h1.symm heq
        · exact h2
      rw [hbeq, if_neg Bool.false_ne_true, ih has_nodup hi_as]
      cases x a <;> cases c7qac_parity (as.map x) <;> rfl

/-- Theorem 13: Constructive lightcone impossibility — whenever `f^d < n`, every depth-`d`
    fan-in-`f` circuit explicitly disagrees with `Parity_n` on a constructed assignment `x`. -/
theorem c7qac_lightcone_parity_impossibility {f n d : Nat}
    (C : C7QACCircuit f n d) (hlt : f ^ d < n) :
    ∃ x : Assignment n, c7qac_eval C x ≠ c7qac_assign_parity x := by
  have hlc : (c7qac_lightcone C).length < (c7qac_fin_range n).length := by
    rw [c7qac_finRange_length n]
    exact Nat.lt_of_le_of_lt (c7qac_lightcone_size_le_pow C) hlt
  rcases c7qac_pigeonhole_outside (c7qac_fin_range n) (c7qac_lightcone C)
      (c7qac_finRange_nodup n) hlc with ⟨i₀, hi₀_mem, hi₀_out⟩
  let x₀ : Assignment n := fun _ => false
  let x₁ : Assignment n := fun j => if j == i₀ then !(x₀ j) else x₀ j
  have heval : c7qac_eval C x₀ = c7qac_eval C x₁ := by
    apply c7qac_eval_depends_only_on_lightcone C x₀ x₁
    intro j hj
    have hne : j ≠ i₀ := by
      intro heq
      subst heq
      rw [hi₀_out] at hj
      exact Bool.false_ne_true hj
    have hbeq : (j == i₀) = false := beq_false_of_ne hne
    simp only [x₁, hbeq, Bool.false_eq_true, ↓reduceIte]
  have hpar : c7qac_assign_parity x₁ = !(c7qac_assign_parity x₀) :=
    c7qac_parity_flip_in_nodup (c7qac_fin_range n) i₀ x₀ (c7qac_finRange_nodup n) hi₀_mem
  by_cases h : c7qac_eval C x₀ = c7qac_assign_parity x₀
  · refine ⟨x₁, ?_⟩
    rw [← heval, h, hpar]
    cases c7qac_assign_parity x₀ <;> decide
  · exact ⟨x₀, h⟩

private def c7qac_count_in {n : Nat} (S : List (Fin n)) : List (Fin n) → Nat
  | [] => 0
  | a :: as => (if c7qac_fin_mem a S then 1 else 0) + c7qac_count_in S as

private theorem c7qac_countIn_congr {n : Nat} (S₁ S₂ ls : List (Fin n))
    (h : ∀ j ∈ ls, c7qac_fin_mem j S₁ = c7qac_fin_mem j S₂) :
    c7qac_count_in S₁ ls = c7qac_count_in S₂ ls := by
  induction ls with
  | nil => rfl
  | cons a as ih =>
    simp only [c7qac_count_in, h a (List.mem_cons_self _ _),
      ih (fun j hj => h j (List.mem_cons_of_mem _ hj))]

private theorem c7qac_countIn_le_length {n : Nat} (ls S : List (Fin n))
    (hnodup : ls.Nodup) :
    c7qac_count_in S ls ≤ S.length := by
  induction ls generalizing S with
  | nil => exact Nat.zero_le _
  | cons a as ih =>
    rcases List.nodup_cons.mp hnodup with ⟨ha_not, has_nodup⟩
    simp only [c7qac_count_in]
    cases hmem : c7qac_fin_mem a S
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      exact ih S has_nodup
    · simp only [↓reduceIte]
      have hlen := c7qac_eraseOne_length a S hmem
      have hrec := ih (c7qac_erase_one a S) has_nodup
      have hcongr : c7qac_count_in S as = c7qac_count_in (c7qac_erase_one a S) as := by
        apply c7qac_countIn_congr
        intro j hj
        have hne : j ≠ a := fun heq => ha_not (heq ▸ hj)
        exact (c7qac_finMem_eraseOne_ne a j S hne).symm
      omega

private theorem c7qac_bool_anti_step (m b : Bool) :
    (if (b == if m then b else !b) then 0 else 1) + (if m then 1 else 0) = 1 ∧
    (if ((if m then b else !b) == !b) then 0 else 1) = (if m then 1 else 0) := by
  cases m <;> cases b <;> decide

private theorem c7qac_add4_reassoc (a b c d : Nat) :
    (a + b) + (c + d) = (a + c) + (b + d) := by
  omega

private theorem c7qac_antiOutside_hamming_split {n : Nat} (ls S : List (Fin n)) (x : Assignment n) :
    c7qac_hamming (ls.map x) (ls.map (c7qac_anti_outside S x)) + c7qac_count_in S ls = ls.length ∧
    c7qac_hamming (ls.map (c7qac_anti_outside S x)) (ls.map (c7qac_assign_not x)) = c7qac_count_in S ls := by
  induction ls with
  | nil => exact ⟨rfl, rfl⟩
  | cons a as ih =>
    rcases ih with ⟨h1, h2⟩
    rcases c7qac_bool_anti_step (c7qac_fin_mem a S) (x a) with ⟨hs1, hs2⟩
    simp only [List.map, c7qac_hamming, c7qac_count_in, c7qac_anti_outside, c7qac_assign_not, List.length]
    refine ⟨?_, by rw [hs2, h2]⟩
    rw [c7qac_add4_reassoc, hs1, h1, Nat.add_comm]

/-- Theorem 14: Antipodal lightcone blindness — flipping every bit outside `lightcone(C)` yields
    an assignment `y` with identical output `eval C y = eval C x`, Hamming distance `≥ n - f^d`
    from `x`, and antipodal distance `≤ f^d` from `!x`. -/
theorem c7qac_lightcone_antipodal_blindness {f n d : Nat}
    (C : C7QACCircuit f n d) (x : Assignment n) :
    let y := c7qac_anti_outside (c7qac_lightcone C) x
    c7qac_eval C y = c7qac_eval C x ∧
    n ≤ c7qac_assign_hamming x y + f ^ d ∧
    c7qac_assign_hamming y (c7qac_assign_not x) ≤ f ^ d := by
  dsimp only
  have heval : c7qac_eval C (c7qac_anti_outside (c7qac_lightcone C) x) = c7qac_eval C x := by
    apply c7qac_eval_depends_only_on_lightcone
    intro i hi
    simp only [c7qac_anti_outside, hi, ↓reduceIte]
  have hsplit := c7qac_antiOutside_hamming_split (c7qac_fin_range n) (c7qac_lightcone C) x
  have hcnt : c7qac_count_in (c7qac_lightcone C) (c7qac_fin_range n) ≤ (c7qac_lightcone C).length :=
    c7qac_countIn_le_length (c7qac_fin_range n) (c7qac_lightcone C) (c7qac_finRange_nodup n)
  have hpow : (c7qac_lightcone C).length ≤ f ^ d := c7qac_lightcone_size_le_pow C
  have hlen : (c7qac_fin_range n).length = n := c7qac_finRange_length n
  unfold c7qac_assign_hamming
  rcases hsplit with ⟨h1, h2⟩
  refine ⟨heval, ?_, ?_⟩ <;> omega

/-! ### Part 4: Constructive Razborov–Rudich Natural Proofs Barrier (Exact Scaled `Nat`) -/

/-- Exact acceptance count `|{x ∈ xs : P x = true}|`. -/
def c7qac_count_true {α : Type} (P : α → Bool) : List α → Nat
  | [] => 0
  | x :: xs => (if P x then 1 else 0) + c7qac_count_true P xs

private theorem c7qac_rr_useful_kills_prf_count {α κ : Type}
    (keys : List κ) (P inClass : α → Bool) (prf : κ → α)
    (hUseful : ∀ f : α, inClass f = true → P f = false)
    (hPrfIn : ∀ k : κ, k ∈ keys → inClass (prf k) = true) :
    c7qac_count_true (fun k => P (prf k)) keys = 0 := by
  induction keys with
  | nil => rfl
  | cons k ks ih =>
    have hk : P (prf k) = false := hUseful (prf k) (hPrfIn k (List.mem_cons_self _ _))
    have hks : c7qac_count_true (fun k' => P (prf k')) ks = 0 :=
      ih (fun k' hk' => hPrfIn k' (List.mem_cons_of_mem _ hk'))
    simp only [c7qac_count_true, hk, Bool.false_eq_true, ↓reduceIte, Nat.zero_add, hks]

/-- Theorem 15: Constructive Razborov–Rudich Natural Proofs Barrier (exact scaled `Nat`).
    If decidable property `P` is `(1/L)`-large on universe `U` and useful against circuit class
    `inClass`, then `P` distinguishes every `inClass`-computable PRF from uniform random with
    advantage strictly exceeding `1/D` for every `D > L` (ruling out `(1/D)`-secure `inClass`-PRFs). -/
theorem c7qac_rr_natural_proofs_barrier {α κ : Type}
    (U : List α) (keys : List κ)
    (P inClass : α → Bool) (prf : κ → α)
    (L D : Nat)
    (hU : 0 < U.length) (hK : 0 < keys.length) (hLD : L < D)
    (hLarge : U.length ≤ L * c7qac_count_true P U)
    (hUseful : ∀ f : α, inClass f = true → P f = false)
    (hPrfIn : ∀ k : κ, k ∈ keys → inClass (prf k) = true) :
    D * (c7qac_count_true (fun k => P (prf k)) keys * U.length) + U.length * keys.length <
      D * (c7qac_count_true P U * keys.length) := by
  have hzero : c7qac_count_true (fun k => P (prf k)) keys = 0 :=
    c7qac_rr_useful_kills_prf_count keys P inClass prf hUseful hPrfIn
  rw [hzero, Nat.zero_mul, Nat.mul_zero, Nat.zero_add]
  have hcnt_pos : 0 < c7qac_count_true P U := by
    cases hcnt : c7qac_count_true P U with
    | zero =>
      rw [hcnt, Nat.mul_zero] at hLarge
      omega
    | succ m => exact Nat.zero_lt_succ m
  have h1 : U.length * keys.length ≤ (L * c7qac_count_true P U) * keys.length :=
    Nat.mul_le_mul_right keys.length hLarge
  have hprod_pos : 0 < c7qac_count_true P U * keys.length := Nat.mul_pos hcnt_pos hK
  have h2 : L * (c7qac_count_true P U * keys.length) < D * (c7qac_count_true P U * keys.length) :=
    Nat.mul_lt_mul_of_pos_right hLD hprod_pos
  rw [Nat.mul_assoc] at h1
  exact Nat.lt_of_le_of_lt h1 h2

/-- Theorem 16: Superclass monotonicity of the Natural Proofs barrier (`TC^0 ⊆ QAC_f^0`).
    Any PRF family computable in `inSub` (`TC^0`) immediately enforces the exact same Razborov–Rudich
    distinguisher wall against every superclass `inSuper` (`QAC_f^0`). -/
theorem c7qac_rr_barrier_class_monotonicity {α κ : Type}
    (U : List α) (keys : List κ)
    (P inSub inSuper : α → Bool) (prf : κ → α)
    (L D : Nat)
    (hU : 0 < U.length) (hK : 0 < keys.length) (hLD : L < D)
    (hSubSuper : ∀ f : α, inSub f = true → inSuper f = true)
    (hLarge : U.length ≤ L * c7qac_count_true P U)
    (hUsefulSuper : ∀ f : α, inSuper f = true → P f = false)
    (hPrfInSub : ∀ k : κ, k ∈ keys → inSub (prf k) = true) :
    D * (c7qac_count_true (fun k => P (prf k)) keys * U.length) + U.length * keys.length <
      D * (c7qac_count_true P U * keys.length) :=
  c7qac_rr_natural_proofs_barrier U keys P inSuper prf L D hU hK hLD hLarge hUsefulSuper
    (fun k hk => hSubSuper (prf k) (hPrfInSub k hk))

end PnpLab
