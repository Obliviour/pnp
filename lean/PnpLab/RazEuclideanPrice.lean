import PnpLab.Basic

/-!
# Constructive Algebraic Foundations of Raz's Euclidean Price (Campaign 7, Wave 49)

Strictly constructive Lean 4.14.0 formalization (`Init` + `PnpLab.Basic` only,
zero `sorry`, zero `Classical.choice`, zero `native_decide`, zero custom axioms)
backing Milestone M3 (`F3-raz-euclidean-price-deep`, Hypotheses `H-523..H-532`):

1. Ordered-circuit interval budget and product-split identity (`6 * prodSplits n = n(n+1)(n+5)`).
2. Constructive integer Cauchy-Schwarz (via Lagrange identity), outer-product Frobenius norm,
   and spectral/nuclear/Frobenius rank floors (`(Tr M)^2 <= r * ||M||_F^2`, `||M||_* <= r * ||M||_op`).
3. Non-commutative word reversal, mirror-palindrome involution & injectivity, interval-cut
   splitting bijection, and multi-cut maximum dominance.
4. Commutative symmetrization collision witness (mirror palindrome vs copy word) and
   exact integer Frobenius energy deficit under matrix symmetrization.
-/

namespace PnpLab

/-! ### Part 1: Ordered-Circuit Interval Budget and Product-Split Count -/

/-- Count of nonempty contiguous intervals `[i, j] ⊆ [1..n]`. -/
def c7ep_intervals : Nat → Nat
  | 0 => 0
  | n + 1 => c7ep_intervals n + (n + 1)

/-- Number of binary product splits `∑_{L=1}^{n} (L + 1)` over nonempty intervals ending at `n`. -/
def c7ep_splits_ending : Nat → Nat
  | 0 => 0
  | n + 1 => c7ep_splits_ending n + (n + 2)

/-- Total binary product splits `∑_{1 ≤ i ≤ j ≤ n} (j - i + 2)` per ordered multiplication gate. -/
def c7ep_prod_splits : Nat → Nat
  | 0 => 0
  | n + 1 => c7ep_prod_splits n + c7ep_splits_ending (n + 1)

/-- Closed form for the nonempty interval budget: `2 * c7ep_intervals n = n * (n + 1)`. -/
theorem c7ep_intervals_closed_form (n : Nat) :
    2 * c7ep_intervals n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [c7ep_intervals]
    rw [Nat.mul_add, ih]
    have h1 : k * (k + 1) + 2 * (k + 1) = (k + 2) * (k + 1) := by
      rw [Nat.add_mul]
    rw [h1, Nat.mul_comm]

/-- Closed form for intervals ending at `n`: `2 * c7ep_splits_ending n = n * (n + 3)`. -/
theorem c7ep_splits_ending_closed_form (n : Nat) :
    2 * c7ep_splits_ending n = n * (n + 3) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [c7ep_splits_ending]
    rw [Nat.mul_add, ih]
    have hl : k * (k + 3) = k * k + 3 * k := by
      rw [Nat.mul_add, Nat.mul_comm k 3]
    have hr : (k + 1) * (k + 1 + 3) = k * k + 5 * k + 4 := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.one_mul]
      omega
    omega

/-- Raz product-split count identity: `6 * c7ep_prod_splits n = n * (n + 1) * (n + 5)`. -/
theorem c7ep_prod_splits_closed_form (n : Nat) :
    6 * c7ep_prod_splits n = n * (n + 1) * (n + 5) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [c7ep_prod_splits]
    rw [Nat.mul_add, ih]
    have hsplit : 2 * c7ep_splits_ending (k + 1) = (k + 1) * (k + 4) :=
      c7ep_splits_ending_closed_form (k + 1)
    have h6split : 6 * c7ep_splits_ending (k + 1) = 3 * ((k + 1) * (k + 4)) := by
      omega
    rw [h6split]
    have hstep1 : k * (k + 1) * (k + 5) = (k + 1) * (k * (k + 5)) := by
      rw [Nat.mul_comm k (k + 1), Nat.mul_assoc]
    have hstep2 : 3 * ((k + 1) * (k + 4)) = (k + 1) * (3 * (k + 4)) := by
      rw [Nat.mul_left_comm]
    rw [hstep1, hstep2, ← Nat.mul_add]
    have hquad1 : k * (k + 5) + 3 * (k + 4) = (k + 2) * (k + 6) := by
      rw [Nat.mul_add, Nat.mul_add, Nat.add_mul, Nat.mul_add, Nat.mul_add]
      omega
    rw [hquad1, ← Nat.mul_assoc]

/-- Every nonempty interval has at least two binary splits (empty-left and empty-right). -/
theorem c7ep_prod_splits_ge_two_intervals (n : Nat) :
    2 * c7ep_intervals n ≤ c7ep_prod_splits n := by
  have hi : 2 * c7ep_intervals n = n * (n + 1) := c7ep_intervals_closed_form n
  have hp : 6 * c7ep_prod_splits n = n * (n + 1) * (n + 5) := c7ep_prod_splits_closed_form n
  have hge : 6 * (n * (n + 1)) ≤ n * (n + 1) * (n + 5) := by
    cases n with
    | zero => simp
    | succ k =>
      have h6 : 6 ≤ (k + 1) + 5 := by omega
      have hm := Nat.mul_le_mul_left ((k + 1) * (k + 2)) h6
      rw [Nat.mul_comm 6 ((k + 1) * (k + 2))]
      exact hm
  omega

/-! ### Part 2: Constructive Integer Cauchy-Schwarz and Spectral Rank Floors -/

private theorem c7ep_sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases Int.le_total 0 a with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 ≤ -a := by omega
    have hmul : 0 ≤ (-a) * (-a) := Int.mul_nonneg hneg hneg
    have heq : (-a) * (-a) = a * a := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

/-- Sum of an integer list `∑ x_i`. -/
def c7ep_sum_int : List Int → Int
  | [] => 0
  | x :: xs => x + c7ep_sum_int xs

/-- Integer dot product `⟨u, v⟩ = ∑ u_i v_i`. -/
def c7ep_dot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: us, b :: vs => a * b + c7ep_dot us vs

/-- Squared Euclidean norm `‖u‖₂² = ∑ u_i²`. -/
def c7ep_norm_sq : List Int → Int
  | [] => 0
  | a :: us => a * a + c7ep_norm_sq us

/-- Cross-term squared sum `∑_i (x * v_i - y * u_i)²`. -/
def c7ep_cross_sq (x y : Int) : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: us, b :: vs => (x * b - y * a) * (x * b - y * a) + c7ep_cross_sq x y us vs

/-- Lagrange pairwise defect `∑_{i < j} (u_i v_j - u_j v_i)²`. -/
def c7ep_lagrange_diff : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: us, b :: vs => c7ep_cross_sq a b us vs + c7ep_lagrange_diff us vs

/-- All-ones integer vector of length `n`. -/
def c7ep_ones : Nat → List Int
  | 0 => []
  | n + 1 => 1 :: c7ep_ones n

/-- Row Frobenius energy `∑_j (a * v_j)²`. -/
def c7ep_row_scale_norm_sq (a : Int) : List Int → Int
  | [] => 0
  | b :: vs => (a * b) * (a * b) + c7ep_row_scale_norm_sq a vs

/-- Squared Frobenius norm of rank-1 outer product `‖u ⊗ v‖_F²`. -/
def c7ep_outer_frob_sq : List Int → List Int → Int
  | [], _ => 0
  | a :: us, v => c7ep_row_scale_norm_sq a v + c7ep_outer_frob_sq us v

/-- Trace of a sum of rank-1 outer products `Tr(∑_k u_k v_kᵀ) = ∑_k ⟨u_k, v_k⟩`. -/
def c7ep_sum_rank1_trace : List (List Int × List Int) → Int
  | [] => 0
  | (u, v) :: rest => c7ep_dot u v + c7ep_sum_rank1_trace rest

/-- Sum of squared Frobenius norms of rank-1 summands `∑_k ‖u_k v_kᵀ‖_F²`. -/
def c7ep_sum_rank1_frob_sq : List (List Int × List Int) → Int
  | [] => 0
  | (u, v) :: rest => c7ep_outer_frob_sq u v + c7ep_sum_rank1_frob_sq rest

private theorem c7ep_cross_sq_nonneg (x y : Int) (u v : List Int) :
    0 ≤ c7ep_cross_sq x y u v := by
  induction u generalizing v with
  | nil => simp [c7ep_cross_sq]
  | cons a us ih =>
    cases v with
    | nil => simp [c7ep_cross_sq]
    | cons b vs =>
      simp only [c7ep_cross_sq]
      have h1 : 0 ≤ (x * b - y * a) * (x * b - y * a) := c7ep_sq_nonneg (x * b - y * a)
      have h2 : 0 ≤ c7ep_cross_sq x y us vs := ih vs
      omega

private theorem c7ep_lagrange_diff_nonneg (u v : List Int) :
    0 ≤ c7ep_lagrange_diff u v := by
  induction u generalizing v with
  | nil => simp [c7ep_lagrange_diff]
  | cons a us ih =>
    cases v with
    | nil => simp [c7ep_lagrange_diff]
    | cons b vs =>
      simp only [c7ep_lagrange_diff]
      have h1 : 0 ≤ c7ep_cross_sq a b us vs := c7ep_cross_sq_nonneg a b us vs
      have h2 : 0 ≤ c7ep_lagrange_diff us vs := ih vs
      omega

private theorem c7ep_cross_sq_expand (x y : Int) (u v : List Int) (hlen : u.length = v.length) :
    c7ep_cross_sq x y u v =
      (x * x) * c7ep_norm_sq v - 2 * ((x * y) * c7ep_dot u v) + (y * y) * c7ep_norm_sq u := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => simp [c7ep_cross_sq, c7ep_norm_sq, c7ep_dot]
    | cons _ _ => cases hlen
  | cons a us ih =>
    cases v with
    | nil => cases hlen
    | cons b vs =>
      have hlen' : us.length = vs.length := Nat.succ.inj hlen
      simp only [c7ep_cross_sq, c7ep_norm_sq, c7ep_dot]
      rw [ih vs hlen']
      have hterm :
          (x * b - y * a) * (x * b - y * a) =
            (x * x) * (b * b) - 2 * ((x * y) * (a * b)) + (y * y) * (a * a) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
        have t1 : (x * b) * (x * b) = (x * x) * (b * b) := by
          rw [Int.mul_assoc, Int.mul_left_comm b x b, ← Int.mul_assoc]
        have t2 : (y * a) * (y * a) = (y * y) * (a * a) := by
          rw [Int.mul_assoc, Int.mul_left_comm a y a, ← Int.mul_assoc]
        have t3 : (x * b) * (y * a) = (x * y) * (a * b) := by
          rw [Int.mul_assoc, Int.mul_left_comm b y a, ← Int.mul_assoc, Int.mul_comm b a]
        have t4 : (y * a) * (x * b) = (x * y) * (a * b) := by
          rw [Int.mul_comm (y * a) (x * b)]
          exact t3
        rw [t1, t2, t3, t4]
        omega
      rw [hterm]
      rw [Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
      omega

/-- Exact Lagrange identity over `Int`: `‖u‖₂² ‖v‖₂² - ⟨u, v⟩² = ∑_{i < j} (u_i v_j - u_j v_i)²`. -/
theorem c7ep_lagrange_cauchy_identity (u v : List Int) (hlen : u.length = v.length) :
    c7ep_norm_sq u * c7ep_norm_sq v - c7ep_dot u v * c7ep_dot u v = c7ep_lagrange_diff u v := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => simp [c7ep_norm_sq, c7ep_dot, c7ep_lagrange_diff]
    | cons _ _ => cases hlen
  | cons a us ih =>
    cases v with
    | nil => cases hlen
    | cons b vs =>
      have hlen' : us.length = vs.length := Nat.succ.inj hlen
      simp only [c7ep_norm_sq, c7ep_dot, c7ep_lagrange_diff]
      have hih := ih vs hlen'
      have hcr := c7ep_cross_sq_expand a b us vs hlen'
      have hprod :
          (a * a + c7ep_norm_sq us) * (b * b + c7ep_norm_sq vs) =
            (a * a) * (b * b) + (a * a) * c7ep_norm_sq vs +
            c7ep_norm_sq us * (b * b) + c7ep_norm_sq us * c7ep_norm_sq vs := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        omega
      have hdsq :
          (a * b + c7ep_dot us vs) * (a * b + c7ep_dot us vs) =
            (a * a) * (b * b) + 2 * ((a * b) * c7ep_dot us vs) +
            c7ep_dot us vs * c7ep_dot us vs := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        have h1 : (a * b) * (a * b) = (a * a) * (b * b) := by
          rw [Int.mul_assoc, Int.mul_left_comm b a b, ← Int.mul_assoc]
        have h2 : c7ep_dot us vs * (a * b) = (a * b) * c7ep_dot us vs := Int.mul_comm _ _
        rw [h1, h2]
        omega
      have hcomm : c7ep_norm_sq us * (b * b) = (b * b) * c7ep_norm_sq us := Int.mul_comm _ _
      rw [hprod, hdsq, hcr, hcomm]
      omega

/-- Constructive integer Cauchy-Schwarz inequality `⟨u, v⟩² ≤ ‖u‖₂² ‖v‖₂²`. -/
theorem c7ep_cauchy_schwarz_eq_len (u v : List Int) (hlen : u.length = v.length) :
    c7ep_dot u v * c7ep_dot u v ≤ c7ep_norm_sq u * c7ep_norm_sq v := by
  have hid := c7ep_lagrange_cauchy_identity u v hlen
  have hnn := c7ep_lagrange_diff_nonneg u v
  omega

private theorem c7ep_ones_length (n : Nat) : (c7ep_ones n).length = n := by
  induction n with
  | zero => rfl
  | succ k ih => simp [c7ep_ones, ih]

private theorem c7ep_dot_ones (σ : List Int) :
    c7ep_dot σ (c7ep_ones σ.length) = c7ep_sum_int σ := by
  induction σ with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.length_cons, c7ep_ones, c7ep_dot, c7ep_sum_int, Int.mul_one, ih]

private theorem c7ep_norm_sq_ones (n : Nat) :
    c7ep_norm_sq (c7ep_ones n) = (n : Int) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [c7ep_ones, c7ep_norm_sq, ih]
    omega

/-- Integer nuclear-vs-Frobenius rank floor: `(∑ σ_i)² ≤ r · ∑ σ_i²` (`‖M‖_*² ≤ rank(M) · ‖M‖_F²`). -/
theorem c7ep_nuclear_frob_rank_floor (σ : List Int) :
    c7ep_sum_int σ * c7ep_sum_int σ ≤ (σ.length : Int) * c7ep_norm_sq σ := by
  have hlen : σ.length = (c7ep_ones σ.length).length := (c7ep_ones_length σ.length).symm
  have hcs := c7ep_cauchy_schwarz_eq_len σ (c7ep_ones σ.length) hlen
  rw [c7ep_dot_ones, c7ep_norm_sq_ones, Int.mul_comm (c7ep_norm_sq σ) (σ.length : Int)] at hcs
  exact hcs

private theorem c7ep_row_scale_norm_sq_eq (a : Int) (v : List Int) :
    c7ep_row_scale_norm_sq a v = (a * a) * c7ep_norm_sq v := by
  induction v with
  | nil => simp [c7ep_row_scale_norm_sq, c7ep_norm_sq]
  | cons b vs ih =>
    simp only [c7ep_row_scale_norm_sq, c7ep_norm_sq, ih]
    have hab : (a * b) * (a * b) = (a * a) * (b * b) := by
      rw [Int.mul_assoc, Int.mul_left_comm b a b, ← Int.mul_assoc]
    rw [hab, Int.mul_add]

/-- Exact rank-1 outer-product Frobenius energy: `‖u ⊗ v‖_F² = ‖u‖₂² · ‖v‖₂²`. -/
theorem c7ep_outer_frob_sq_eq (u v : List Int) :
    c7ep_outer_frob_sq u v = c7ep_norm_sq u * c7ep_norm_sq v := by
  induction u with
  | nil => simp [c7ep_outer_frob_sq, c7ep_norm_sq]
  | cons a us ih =>
    simp only [c7ep_outer_frob_sq, c7ep_norm_sq, c7ep_row_scale_norm_sq_eq, ih, Int.add_mul]

private def c7ep_factor_traces : List (List Int × List Int) → List Int
  | [] => []
  | (u, v) :: rest => c7ep_dot u v :: c7ep_factor_traces rest

private theorem c7ep_factor_traces_len (ts : List (List Int × List Int)) :
    (c7ep_factor_traces ts).length = ts.length := by
  induction ts with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨u, v⟩
    simp [c7ep_factor_traces, ih]

private theorem c7ep_factor_traces_sum (ts : List (List Int × List Int)) :
    c7ep_sum_int (c7ep_factor_traces ts) = c7ep_sum_rank1_trace ts := by
  induction ts with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨u, v⟩
    simp [c7ep_factor_traces, c7ep_sum_int, c7ep_sum_rank1_trace, ih]

private theorem c7ep_factor_traces_norm_le (ts : List (List Int × List Int))
    (hbal : ∀ p ∈ ts, p.1.length = p.2.length) :
    c7ep_norm_sq (c7ep_factor_traces ts) ≤ c7ep_sum_rank1_frob_sq ts := by
  induction ts with
  | nil => simp [c7ep_factor_traces, c7ep_norm_sq, c7ep_sum_rank1_frob_sq]
  | cons p rest ih =>
    rcases p with ⟨u, v⟩
    simp only [c7ep_factor_traces, c7ep_norm_sq, c7ep_sum_rank1_frob_sq]
    have hlen : u.length = v.length := hbal (u, v) (List.mem_cons_self _ _)
    have hcs : c7ep_dot u v * c7ep_dot u v ≤ c7ep_outer_frob_sq u v := by
      rw [c7ep_outer_frob_sq_eq]
      exact c7ep_cauchy_schwarz_eq_len u v hlen
    have hrest : c7ep_norm_sq (c7ep_factor_traces rest) ≤ c7ep_sum_rank1_frob_sq rest :=
      ih (fun q hq => hbal q (List.mem_cons_of_mem _ hq))
    omega

/-- Rank-1 decomposition trace-vs-Frobenius bound: `(Tr ∑_k u_k v_kᵀ)² ≤ r · ∑_k ‖u_k v_kᵀ‖_F²`. -/
theorem c7ep_sum_rank1_trace_frob_bound (ts : List (List Int × List Int))
    (hbal : ∀ p ∈ ts, p.1.length = p.2.length) :
    c7ep_sum_rank1_trace ts * c7ep_sum_rank1_trace ts ≤
      (ts.length : Int) * c7ep_sum_rank1_frob_sq ts := by
  have h1 := c7ep_nuclear_frob_rank_floor (c7ep_factor_traces ts)
  rw [c7ep_factor_traces_sum, c7ep_factor_traces_len] at h1
  have h2 := c7ep_factor_traces_norm_le ts hbal
  have hnn : (0 : Int) ≤ (ts.length : Int) := by omega
  have h3 := Int.mul_le_mul_of_nonneg_left h2 hnn
  omega

/-- Nuclear-to-operator rank floor: if `σ_i ≤ B` for all `i`, then `∑ σ_i ≤ r · B`. -/
theorem c7ep_nuclear_le_rank_mul_op (σ : List Int) (B : Int) (hB : ∀ x ∈ σ, x ≤ B) :
    c7ep_sum_int σ ≤ (σ.length : Int) * B := by
  induction σ with
  | nil => simp [c7ep_sum_int]
  | cons x xs ih =>
    simp only [c7ep_sum_int, List.length_cons]
    have hx : x ≤ B := hB x (List.mem_cons_self _ _)
    have hxs : c7ep_sum_int xs ≤ (xs.length : Int) * B :=
      ih (fun y hy => hB y (List.mem_cons_of_mem _ hy))
    have hcast : ((xs.length + 1 : Nat) : Int) * B = (xs.length : Int) * B + B := by
      have h1 : ((xs.length + 1 : Nat) : Int) = (xs.length : Int) + 1 := by omega
      rw [h1, Int.add_mul, Int.one_mul]
    omega

/-- Spectral interpolation inequality: if `0 ≤ σ_i ≤ B`, then `‖M‖_F² ≤ ‖M‖_op · ‖M‖_*`. -/
theorem c7ep_frob_sq_le_op_mul_nuclear (σ : List Int) (B : Int)
    (hB : ∀ x ∈ σ, 0 ≤ x ∧ x ≤ B) :
    c7ep_norm_sq σ ≤ B * c7ep_sum_int σ := by
  induction σ with
  | nil => simp [c7ep_norm_sq, c7ep_sum_int]
  | cons x xs ih =>
    simp only [c7ep_norm_sq, c7ep_sum_int]
    have hx := hB x (List.mem_cons_self _ _)
    have hxs : c7ep_norm_sq xs ≤ B * c7ep_sum_int xs :=
      ih (fun y hy => hB y (List.mem_cons_of_mem _ hy))
    have hxx : x * x ≤ B * x := Int.mul_le_mul_of_nonneg_right hx.2 hx.1
    rw [Int.mul_add]
    omega

/-! ### Part 3: Word Reversal, Mirror Palindrome Involution, Cuts and Max-Cut Dominance -/

/-- Structural list reversal without auxiliary accumulator. -/
def c7ep_rev {α : Type} : List α → List α
  | [] => []
  | x :: xs => c7ep_rev xs ++ [x]

/-- Mirror palindrome embedding `w ↦ w ++ w^R`. -/
def c7ep_mirror_pal {α : Type} (w : List α) : List α := w ++ c7ep_rev w

/-- Prefix/suffix cut at index `k`. -/
def c7ep_split_at {α : Type} (k : Nat) (w : List α) : List α × List α := (w.take k, w.drop k)

/-- Recombine a prefix/suffix pair into a word. -/
def c7ep_join {α : Type} (p : List α × List α) : List α := p.1 ++ p.2

/-- Maximum value across a list of cut ranks / prices. -/
def c7ep_max_cut : List Nat → Nat
  | [] => 0
  | x :: xs => if c7ep_max_cut xs ≤ x then x else c7ep_max_cut xs

private theorem c7ep_rev_append {α : Type} (u v : List α) :
    c7ep_rev (u ++ v) = c7ep_rev v ++ c7ep_rev u := by
  induction u with
  | nil => simp [c7ep_rev]
  | cons x xs ih =>
    change c7ep_rev (x :: (xs ++ v)) = c7ep_rev v ++ (c7ep_rev xs ++ [x])
    simp only [c7ep_rev, ih, List.append_assoc]

private theorem c7ep_append_inj_of_len {α : Type} (u1 u2 v1 v2 : List α)
    (hlen : u1.length = v1.length) (heq : u1 ++ u2 = v1 ++ v2) :
    u1 = v1 ∧ u2 = v2 := by
  induction u1 generalizing v1 with
  | nil =>
    cases v1 with
    | nil => exact ⟨rfl, heq⟩
    | cons _ _ => cases hlen
  | cons a us ih =>
    cases v1 with
    | nil => cases hlen
    | cons b vs =>
      have hlen' : us.length = vs.length := Nat.succ.inj hlen
      have hcons : a :: (us ++ u2) = b :: (vs ++ v2) := heq
      injection hcons with hab htail
      have ⟨hu, hu2⟩ := ih vs hlen' htail
      exact ⟨by rw [hab, hu], hu2⟩

/-- Word reversal is an involution: `(w^R)^R = w`. -/
theorem c7ep_rev_rev {α : Type} (w : List α) :
    c7ep_rev (c7ep_rev w) = w := by
  induction w with
  | nil => rfl
  | cons x xs ih =>
    simp only [c7ep_rev, c7ep_rev_append, ih]
    rfl

/-- Every mirror palindrome `w ++ w^R` is fixed by reversal. -/
theorem c7ep_mirror_pal_self_rev {α : Type} (w : List α) :
    c7ep_rev (c7ep_mirror_pal w) = c7ep_mirror_pal w := by
  simp only [c7ep_mirror_pal, c7ep_rev_append, c7ep_rev_rev]

/-- Fixed-length mirror palindromes are injective in the half-word `w` (exponential prefix rank). -/
theorem c7ep_mirror_pal_injective {α : Type} (u v : List α)
    (hlen : u.length = v.length) (heq : c7ep_mirror_pal u = c7ep_mirror_pal v) :
    u = v :=
  (c7ep_append_inj_of_len u (c7ep_rev u) v (c7ep_rev v) hlen heq).1

/-- Splitting a word at cut `k` and rejoining recovers the original word identically. -/
theorem c7ep_split_join_id {α : Type} (k : Nat) (w : List α) :
    c7ep_join (c7ep_split_at k w) = w :=
  List.take_append_drop k w

/-- Rejoining fixed-length prefix/suffix pairs is injective (exact coordinate bijection on cut flattenings). -/
theorem c7ep_join_injective_of_len {α : Type} (p q : List α × List α)
    (hlen : p.1.length = q.1.length) (heq : c7ep_join p = c7ep_join q) :
    p = q := by
  rcases p with ⟨p1, p2⟩
  rcases q with ⟨q1, q2⟩
  dsimp only [c7ep_join] at hlen heq
  have ⟨h1, h2⟩ := c7ep_append_inj_of_len p1 p2 q1 q2 hlen heq
  rw [h1, h2]

/-- Any single cut in the family lower-bounds the multi-cut maximum. -/
theorem c7ep_max_cut_ge_mem (cuts : List Nat) (x : Nat) (hx : x ∈ cuts) :
    x ≤ c7ep_max_cut cuts := by
  induction cuts with
  | nil => cases hx
  | cons y ys ih =>
    simp only [c7ep_max_cut]
    cases h : decide (c7ep_max_cut ys ≤ y) with
    | true =>
      rw [if_pos (of_decide_eq_true h)]
      have hle : c7ep_max_cut ys ≤ y := of_decide_eq_true h
      cases hx with
      | head => exact Nat.le_refl x
      | tail _ hmem => exact Nat.le_trans (ih hmem) hle
    | false =>
      rw [if_neg (of_decide_eq_false h)]
      have hgt : y < c7ep_max_cut ys := by
        have hnot : ¬ (c7ep_max_cut ys ≤ y) := of_decide_eq_false h
        omega
      cases hx with
      | head => omega
      | tail _ hmem => exact ih hmem

/-- Tightness of the multi-cut maximum: if every cut is at most `B`, then so is the max cut. -/
theorem c7ep_max_cut_le_of_all (cuts : List Nat) (B : Nat) (hall : ∀ x ∈ cuts, x ≤ B) :
    c7ep_max_cut cuts ≤ B := by
  induction cuts with
  | nil => simp [c7ep_max_cut]
  | cons y ys ih =>
    simp only [c7ep_max_cut]
    have hy : y ≤ B := hall y (List.mem_cons_self _ _)
    have hys : c7ep_max_cut ys ≤ B := ih (fun z hz => hall z (List.mem_cons_of_mem _ hz))
    cases h : decide (c7ep_max_cut ys ≤ y) with
    | true =>
      rw [if_pos (of_decide_eq_true h)]
      exact hy
    | false =>
      rw [if_neg (of_decide_eq_false h)]
      exact hys

/-! ### Part 4: Commutative Symmetrization Collision and Exact Energy Deficit -/

/-- Multiplicity of letter `a` in a word (abelianization / commutative monomial degree). -/
def c7ep_abelian_count (a : Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => (if x = a then 1 else 0) + c7ep_abelian_count a xs

/-- Determinant of a `2 × 2` integer matrix `[[a, b], [c, d]]`. -/
def c7ep_det2 (a b c d : Int) : Int := a * d - b * c

/-- Squared Frobenius norm of a `2 × 2` integer matrix `[[a, b], [c, d]]`. -/
def c7ep_frob_sq2 (a b c d : Int) : Int := a * a + b * b + c * c + d * d

/-- Abelianization collides the mirror palindrome `[0, 1, 1, 0]` with the non-palindrome copy word `[0, 1, 0, 1]`. -/
theorem c7ep_symmetrization_palindrome_collision :
    [0, 1, 1, 0] ≠ [0, 1, 0, 1] ∧
    c7ep_rev [0, 1, 1, 0] = [0, 1, 1, 0] ∧
    c7ep_rev [0, 1, 0, 1] ≠ [0, 1, 0, 1] ∧
    (∀ a : Nat, c7ep_abelian_count a [0, 1, 1, 0] = c7ep_abelian_count a [0, 1, 0, 1]) := by
  refine ⟨by decide, rfl, by decide, ?_⟩
  intro a
  cases a with
  | zero => rfl
  | succ k =>
    cases k with
    | zero => rfl
    | succ m =>
      simp only [c7ep_abelian_count]
      have h0 : ¬ (0 = m + 2) := by omega
      have h1 : ¬ (1 = m + 2) := by omega
      rw [if_neg h0, if_neg h1]

/-- Exact rank-2 to rank-0 collapse of the antisymmetric commutator `[[0, 1], [-1, 0]]` under `M + Mᵀ`. -/
theorem c7ep_commutator_symmetrization_rank_drop :
    c7ep_det2 0 1 (-1) 0 = 1 ∧
    c7ep_frob_sq2 0 1 (-1) 0 = 2 ∧
    c7ep_det2 (0 + 0) (1 + -1) (-1 + 1) (0 + 0) = 0 ∧
    c7ep_frob_sq2 (0 + 0) (1 + -1) (-1 + 1) (0 + 0) = 0 :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- Exact integer Frobenius energy conservation law under `2 × 2` symmetrization: `4 ‖M‖_F² - ‖M + Mᵀ‖_F² = 2 (b - c)²`. -/
theorem c7ep_symmetrization_frob_deficit (a b c d : Int) :
    4 * c7ep_frob_sq2 a b c d - c7ep_frob_sq2 (a + a) (b + c) (c + b) (d + d) =
      2 * ((b - c) * (b - c)) := by
  simp only [c7ep_frob_sq2]
  have ha : (a + a) * (a + a) = 4 * (a * a) := by
    rw [Int.add_mul, Int.mul_add]
    omega
  have hd : (d + d) * (d + d) = 4 * (d * d) := by
    rw [Int.add_mul, Int.mul_add]
    omega
  have hbc : (b + c) * (b + c) = b * b + 2 * (b * c) + c * c := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm c b]
    omega
  have hcb : (c + b) * (c + b) = b * b + 2 * (b * c) + c * c := by
    rw [Int.add_comm c b]
    exact hbc
  have hsub : (b - c) * (b - c) = b * b - 2 * (b * c) + c * c := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm c b]
    omega
  rw [ha, hd, hbc, hcb, hsub]
  omega

/-- Symmetrization never increases Frobenius energy: `‖M + Mᵀ‖_F² ≤ 4 ‖M‖_F²`. -/
theorem c7ep_symmetrization_frob_le (a b c d : Int) :
    c7ep_frob_sq2 (a + a) (b + c) (c + b) (d + d) ≤ 4 * c7ep_frob_sq2 a b c d := by
  have hdef := c7ep_symmetrization_frob_deficit a b c d
  have hsq := c7ep_sq_nonneg (b - c)
  omega

end PnpLab
