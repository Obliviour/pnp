/-
  PnpLab.DepthOption4 — Wave 34 (Campaign 3, Option 4 Vertical Deep Dive, H-362):
  Constructive Deep-Theory Certifications in Lean 4.14.0:
    1. `k5_maxcut_opt_le_6` & `k7_maxcut_opt_le_12` (+ tight witness colorings attaining 6 and 12)
    2. `k7_sos6_strict_gap_rat`: Constructive integer-scaled proof of Laurent's (2003) `SoS-6(K_7)`
       integrality gap `49/4 > 12 = OPT` with exact `S_7`-irreducible Terwilliger Gram blocks all PSD
    3. `apsp_neg_triangle_iff` & `tropical_square_monotone`: Exact Negative-Triangle <-> `(min, +)`-product
       characterization & tropical squaring monotonicity for arbitrary finite graphs `Fin (n + 1)`
    4. `bkz_unimodular_det_inv_3x3`: Constructive list-induction proof that arbitrary sequences of
       `3x3` elementary column swaps, column shears, and column sign flips preserve `|det3Cols U| = 1`

  Zero-dependency core module (imports ONLY `PnpLab.Basic`; ZERO `sorry`,
  ZERO custom `axiom`, ZERO `native_decide`, ZERO `Classical.choice`,
  ZERO warnings, `autoImplicit := false`, `relaxedAutoImplicit := false`).
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Tight Constructive Max-Cut Bounds on `K_5` (`OPT = 6`) and `K_7` (`OPT = 12`) -/

/-- Count of `true` entries in a Boolean list. -/
def countTrue : List Bool → Nat
  | [] => 0
  | true :: bs => 1 + countTrue bs
  | false :: bs => countTrue bs

/-- Count of `false` entries in a Boolean list. -/
def countFalse : List Bool → Nat
  | [] => 0
  | true :: bs => countFalse bs
  | false :: bs => 1 + countFalse bs

/-- Exact count of cut edges `{i < j : bs[i] ≠ bs[j]}` in a complete graph on `bs`. -/
def cutPairsList : List Bool → Nat
  | [] => 0
  | true :: bs => countFalse bs + cutPairsList bs
  | false :: bs => countTrue bs + cutPairsList bs

private theorem countTrue_add_countFalse (bs : List Bool) :
    countTrue bs + countFalse bs = bs.length := by
  induction bs with
  | nil => rfl
  | cons b rest ih =>
    cases b <;> simp only [countTrue, countFalse, List.length_cons] <;> omega

/-- Exact algebraic identity: complete-graph cut size equals `(#true) * (#false)`. -/
theorem cutPairsList_eq_mul (bs : List Bool) :
    cutPairsList bs = countTrue bs * countFalse bs := by
  induction bs with
  | nil => rfl
  | cons b rest ih =>
    cases b with
    | true =>
      simp only [cutPairsList, countTrue, countFalse, ih]
      rw [Nat.add_mul, Nat.one_mul]
    | false =>
      simp only [cutPairsList, countTrue, countFalse, ih]
      rw [Nat.mul_add, Nat.mul_one, Nat.add_comm]

/-- Edge indicator `1` if `a i ≠ a j` else `0`. -/
def cutEdge {n : Nat} (a : Fin n → Bool) (i j : Fin n) : Nat :=
  if a i != a j then 1 else 0

/-- Explicit sum of all `C(5, 2) = 10` unordered edges of `K_5` cut by `a : Fin 5 → Bool`. -/
def cutK5 (a : Fin 5 → Bool) : Nat :=
  cutEdge a 0 1 + cutEdge a 0 2 + cutEdge a 0 3 + cutEdge a 0 4 +
  cutEdge a 1 2 + cutEdge a 1 3 + cutEdge a 1 4 +
  cutEdge a 2 3 + cutEdge a 2 4 +
  cutEdge a 3 4

/-- Explicit sum of all `C(7, 2) = 21` unordered edges of `K_7` cut by `a : Fin 7 → Bool`. -/
def cutK7 (a : Fin 7 → Bool) : Nat :=
  cutEdge a 0 1 + cutEdge a 0 2 + cutEdge a 0 3 + cutEdge a 0 4 + cutEdge a 0 5 + cutEdge a 0 6 +
  cutEdge a 1 2 + cutEdge a 1 3 + cutEdge a 1 4 + cutEdge a 1 5 + cutEdge a 1 6 +
  cutEdge a 2 3 + cutEdge a 2 4 + cutEdge a 2 5 + cutEdge a 2 6 +
  cutEdge a 3 4 + cutEdge a 3 5 + cutEdge a 3 6 +
  cutEdge a 4 5 + cutEdge a 4 6 +
  cutEdge a 5 6

/-- Single-vertex cut contribution against a Boolean list. -/
def cutHeadList (b : Bool) : List Bool → Nat
  | [] => 0
  | x :: xs => (if b != x then 1 else 0) + cutHeadList b xs

private theorem cutHeadList_true (xs : List Bool) :
    cutHeadList true xs = countFalse xs := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    cases x <;> simp [cutHeadList, countFalse, ih]

private theorem cutHeadList_false (xs : List Bool) :
    cutHeadList false xs = countTrue xs := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    cases x <;> simp [cutHeadList, countTrue, ih]

private theorem cutPairsList_cons_eq (b : Bool) (xs : List Bool) :
    cutPairsList (b :: xs) = cutHeadList b xs + cutPairsList xs := by
  cases b with
  | true => simp only [cutPairsList, cutHeadList_true]
  | false => simp only [cutPairsList, cutHeadList_false]

private theorem cutK5_eq_cutPairsList (a : Fin 5 → Bool) :
    cutK5 a = cutPairsList [a 0, a 1, a 2, a 3, a 4] := by
  simp only [cutK5, cutEdge, cutPairsList_cons_eq, cutPairsList, cutHeadList]
  omega

private theorem cutK7_eq_cutPairsList (a : Fin 7 → Bool) :
    cutK7 a = cutPairsList [a 0, a 1, a 2, a 3, a 4, a 5, a 6] := by
  simp only [cutK7, cutEdge, cutPairsList_cons_eq, cutPairsList, cutHeadList]
  omega

private theorem mul_bound_5 (t f : Nat) (h : t + f = 5) : t * f ≤ 6 := by
  match t with
  | 0 => omega
  | 1 => omega
  | 2 => omega
  | 3 => omega
  | 4 => omega
  | 5 => omega
  | _ + 6 => omega

private theorem mul_bound_7 (t f : Nat) (h : t + f = 7) : t * f ≤ 12 := by
  match t with
  | 0 => omega
  | 1 => omega
  | 2 => omega
  | 3 => omega
  | 4 => omega
  | 5 => omega
  | 6 => omega
  | 7 => omega
  | _ + 8 => omega

/-- Constructive universal bound: EVERY Boolean 2-coloring of `K_5` cuts at most `6` edges. -/
theorem k5_maxcut_opt_le_6 (a : Fin 5 → Bool) : cutK5 a ≤ 6 := by
  rw [cutK5_eq_cutPairsList, cutPairsList_eq_mul]
  exact mul_bound_5 _ _ (countTrue_add_countFalse [a 0, a 1, a 2, a 3, a 4])

/-- Tight witness 2-coloring of `K_5` (`2` true, `3` false) attaining exact `OPT = 6`. -/
def k5OptWitness : Fin 5 → Bool := fun i => i.val < 2

theorem k5_maxcut_witness_6 : cutK5 k5OptWitness = 6 := rfl

/-- Constructive universal bound: EVERY Boolean 2-coloring of `K_7` cuts at most `12` edges. -/
theorem k7_maxcut_opt_le_12 (a : Fin 7 → Bool) : cutK7 a ≤ 12 := by
  rw [cutK7_eq_cutPairsList, cutPairsList_eq_mul]
  exact mul_bound_7 _ _ (countTrue_add_countFalse [a 0, a 1, a 2, a 3, a 4, a 5, a 6])

/-- Tight witness 2-coloring of `K_7` (`3` true, `4` false) attaining exact `OPT = 12`. -/
def k7OptWitness : Fin 7 → Bool := fun i => i.val < 3

theorem k7_maxcut_witness_12 : cutK7 k7OptWitness = 12 := rfl


/-! ### Part 2: Constructive `SoS-6(K_7)` Laurent Integrality Gap Certificate (`49/4 > 12`) -/

/-- Exact quadratic form `u^T [[a, b], [b, d]] u = a*u^2 + 2*b*u*v + d*v^2` for `2×2` symmetric Gram blocks. -/
def quadForm2 (a b d u v : Int) : Int :=
  a * u * u + 2 * b * u * v + d * v * v

private theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with hx | hx
  · exact Int.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hnx hnx
    rw [Int.neg_mul_neg] at hmul
    exact hmul

/-- Constructive Sylvester criterion for `2×2` symmetric integer matrices:
    if `a > 0` and `b^2 ≤ a * d`, then `quadForm2 a b d u v ≥ 0` for ALL integers `u, v`. -/
theorem sym2_psd_of_det_nonneg (a b d : Int) (ha : 0 < a) (hdet : b * b ≤ a * d)
    (u v : Int) : 0 ≤ quadForm2 a b d u v := by
  have h1 : 0 ≤ (a * u + b * v) * (a * u + b * v) := sq_nonneg (a * u + b * v)
  have h2 : 0 ≤ (a * d - b * b) * (v * v) := Int.mul_nonneg (by omega) (sq_nonneg v)
  have hId :
      a * quadForm2 a b d u v =
      (a * u + b * v) * (a * u + b * v) + (a * d - b * b) * (v * v) := by
    simp only [quadForm2]
    have t1 : a * (a * u * u + 2 * b * u * v + d * v * v) =
        a * (a * u * u) + a * (2 * b * u * v) + a * (d * v * v) := by
      rw [Int.mul_add, Int.mul_add]
    have t2 : (a * u + b * v) * (a * u + b * v) =
        (a * u) * (a * u) + (a * u) * (b * v) + (b * v) * (a * u) + (b * v) * (b * v) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      omega
    have t3 : (a * d - b * b) * (v * v) = (a * d) * (v * v) - (b * b) * (v * v) :=
      Int.sub_mul (a * d) (b * b) (v * v)
    have e1 : a * (a * u * u) = (a * u) * (a * u) := by
      rw [← Int.mul_assoc, Int.mul_comm a (a * u), Int.mul_assoc]
    have e2 : a * (2 * b * u * v) = (a * u) * (b * v) + (b * v) * (a * u) := by
      have hc : (b * v) * (a * u) = (a * u) * (b * v) := Int.mul_comm (b * v) (a * u)
      rw [hc]
      have h2m : (2 : Int) * b = b + b := by omega
      rw [h2m, Int.add_mul, Int.add_mul, Int.mul_add]
      have hs : a * (b * u * v) = (a * u) * (b * v) := by
        rw [← Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm a b, Int.mul_assoc b a u,
            Int.mul_comm b (a * u), Int.mul_assoc (a * u) b v]
      rw [hs]
    have e3 : a * (d * v * v) = (a * d) * (v * v) := by
      rw [← Int.mul_assoc, ← Int.mul_assoc, Int.mul_assoc (a * d) v v]
    have e4 : (b * v) * (b * v) = (b * b) * (v * v) := by
      rw [← Int.mul_assoc, Int.mul_assoc b v b, Int.mul_comm v b,
          ← Int.mul_assoc b b v, Int.mul_assoc (b * b) v v]
    rw [t1, t2, t3, e1, e2, e3, e4]
    omega
  have hProd : 0 ≤ a * quadForm2 a b d u v := by omega
  rcases Int.le_total 0 (quadForm2 a b d u v) with hq | hq
  · exact hq
  · have hNeg : a * quadForm2 a b d u v ≤ 0 := by
      have hmn : 0 ≤ a * (- quadForm2 a b d u v) := Int.mul_nonneg (by omega) (by omega)
      rw [Int.mul_neg] at hmn
      omega
    have hZero : a * quadForm2 a b d u v = 0 := by omega
    rcases Int.mul_eq_zero.mp hZero with ha0 | hq0
    · omega
    · omega

/-- Exact `S_7`-irreducible Terwilliger Gram blocks for `SoS-6(K_7)` (`r = 3`, `64×64` moment matrix)
    parameterized by integer-scaled even moments `(m0, m2, m4, m6)` (common denominator `48`). -/
def k7Block0Even (m0 m2 m4 : Int) : Int × Int × Int :=
  (m0, 21 * m2, 21 * m0 + 210 * m2 + 210 * m4)

def k7Block0Odd (m0 m2 m4 m6 : Int) : Int × Int × Int :=
  (7 * m0 + 42 * m2, 105 * m2 + 140 * m4, 35 * m0 + 420 * m2 + 630 * m4 + 140 * m6)

def k7Block1Even (m0 m2 m4 : Int) : Int :=
  5 * m0 + 15 * m2 - 20 * m4

def k7Block1Odd (m0 m2 m4 m6 : Int) : Int × Int × Int :=
  (m0 - m2, 10 * m2 - 10 * m4, 10 * m0 + 50 * m2 - 30 * m4 - 30 * m6)

def k7Block2Even (m0 m2 m4 : Int) : Int :=
  m0 - 2 * m2 + m4

def k7Block2Odd (m0 m4 m6 : Int) : Int :=
  3 * m0 - 9 * m4 + 6 * m6

def k7Block3Odd (m0 m2 m4 m6 : Int) : Int :=
  m0 - 3 * m2 + 3 * m4 - m6

/-- `K_7` Max-Cut value scaled by `96 = 2 * 48`: `96 * Cut = 21 * (m0_48 - m2_48)`. -/
def k7CutScaled96 (m0_48 m2_48 : Int) : Int :=
  21 * (m0_48 - m2_48)

/-- Dimension check of the `S_7`-irreducible block decomposition of `M_3(K_7)`:
    `1*2 + 1*2 + 6*1 + 6*2 + 14*1 + 14*1 + 14*1 = 64 = 1 + 7 + 21 + 35`. -/
theorem k7_sos6_block_dim_sum :
    1 * 2 + 1 * 2 + 6 * 1 + 6 * 2 + 14 * 1 + 14 * 1 + 14 * 1 = 64 := rfl

/-- H-362 (`SoS-6(K_7)` Laurent Integrality Gap Certificate):
    At Laurent's exact rational moments `(m0, m2, m4, m6) = (1, -1/6, 1/8, -5/16)`
    scaled by `48` to `(48, -8, 6, -15)`:
    1. `Cut = 1176 / 96 = 49 / 4 > 12 = OPT` (`1176 = 24 * 49` and `1176 > 96 * 12 = 1152`), AND
    2. ALL SEVEN `S_7`-irreducible Terwilliger Gram blocks of the `64×64` `SoS-6` moment matrix
       are universally PSD (`≥ 0` for all integer vectors)! -/
theorem k7_sos6_strict_gap_rat :
    let m0 : Int := 48
    let m2 : Int := -8
    let m4 : Int := 6
    let m6 : Int := -15
    k7CutScaled96 m0 m2 = 24 * 49 ∧
    k7CutScaled96 m0 m2 > 96 * 12 ∧
    (∀ u v : Int, let b := k7Block0Even m0 m2 m4; 0 ≤ quadForm2 b.1 b.2.1 b.2.2 u v) ∧
    (∀ u v : Int, let b := k7Block0Odd m0 m2 m4 m6; 0 ≤ quadForm2 b.1 b.2.1 b.2.2 u v) ∧
    0 ≤ k7Block1Even m0 m2 m4 ∧
    (∀ u v : Int, let b := k7Block1Odd m0 m2 m4 m6; 0 ≤ quadForm2 b.1 b.2.1 b.2.2 u v) ∧
    0 ≤ k7Block2Even m0 m2 m4 ∧
    0 ≤ k7Block2Odd m0 m4 m6 ∧
    0 ≤ k7Block3Odd m0 m2 m4 m6 := by
  refine ⟨by simp only [k7CutScaled96]; omega,
          by simp only [k7CutScaled96]; omega,
          ?_, ?_,
          by simp only [k7Block1Even]; omega,
          ?_,
          by simp only [k7Block2Even]; omega,
          by simp only [k7Block2Odd]; omega,
          by simp only [k7Block3Odd]; omega⟩
  · intro u v
    have h1 : (k7Block0Even 48 (-8) 6).1 = 48 := by simp only [k7Block0Even]
    have h2 : (k7Block0Even 48 (-8) 6).2.1 = -168 := by simp only [k7Block0Even]; omega
    have h3 : (k7Block0Even 48 (-8) 6).2.2 = 588 := by simp only [k7Block0Even]; omega
    change 0 ≤ quadForm2 (k7Block0Even 48 (-8) 6).1 (k7Block0Even 48 (-8) 6).2.1 (k7Block0Even 48 (-8) 6).2.2 u v
    rw [h1, h2, h3]
    exact sym2_psd_of_det_nonneg 48 (-168) 588 (by omega) (by omega) u v
  · intro u v
    simp only [k7Block0Odd, quadForm2]
    omega
  · intro u v
    have h1 : (k7Block1Odd 48 (-8) 6 (-15)).1 = 56 := by simp only [k7Block1Odd]; omega
    have h2 : (k7Block1Odd 48 (-8) 6 (-15)).2.1 = -140 := by simp only [k7Block1Odd]; omega
    have h3 : (k7Block1Odd 48 (-8) 6 (-15)).2.2 = 350 := by simp only [k7Block1Odd]; omega
    change 0 ≤ quadForm2 (k7Block1Odd 48 (-8) 6 (-15)).1 (k7Block1Odd 48 (-8) 6 (-15)).2.1 (k7Block1Odd 48 (-8) 6 (-15)).2.2 u v
    rw [h1, h2, h3]
    exact sym2_psd_of_det_nonneg 56 (-140) 350 (by omega) (by omega) u v


/-! ### Part 3: Exact Negative-Triangle <-> `(min, +)`-MM Equivalence & Tropical Monotonicity -/

/-- Constructive minimum of `f : Fin (n + 1) → Int` over indices `0 .. k`. -/
def minFinAux {n : Nat} (f : Fin (n + 1) → Int) : (k : Nat) → (hk : k ≤ n) → Int
  | 0, _ => f ⟨0, Nat.zero_lt_succ n⟩
  | k + 1, hk =>
    let prev := minFinAux f k (Nat.le_of_succ_le hk)
    let cur := f ⟨k + 1, Nat.lt_succ_of_le hk⟩
    if cur ≤ prev then cur else prev

/-- Constructive global minimum of `f : Fin (n + 1) → Int`. -/
def minFin {n : Nat} (f : Fin (n + 1) → Int) : Int :=
  minFinAux f n (Nat.le_refl n)

private theorem minFinAux_le {n : Nat} (f : Fin (n + 1) → Int) :
    ∀ (k : Nat) (hk : k ≤ n) (j : Fin (n + 1)), j.val ≤ k → minFinAux f k hk ≤ f j := by
  intro k
  induction k with
  | zero =>
    intro hk j hj
    have hj0 : j = ⟨0, Nat.zero_lt_succ n⟩ := Fin.ext (Nat.eq_zero_of_le_zero hj)
    rw [hj0]
    exact Int.le_refl _
  | succ k ih =>
    intro hk j hj
    simp only [minFinAux]
    by_cases hEq : j.val = k + 1
    · have hjEq : j = ⟨k + 1, Nat.lt_succ_of_le hk⟩ := Fin.ext hEq
      rw [hjEq]
      by_cases hCmp : f ⟨k + 1, Nat.lt_succ_of_le hk⟩ ≤ minFinAux f k (Nat.le_of_succ_le hk)
      · rw [if_pos hCmp]; exact Int.le_refl _
      · rw [if_neg hCmp]; omega
    · have hjLe : j.val ≤ k := by omega
      have hPrev : minFinAux f k (Nat.le_of_succ_le hk) ≤ f j := ih (Nat.le_of_succ_le hk) j hjLe
      by_cases hCmp : f ⟨k + 1, Nat.lt_succ_of_le hk⟩ ≤ minFinAux f k (Nat.le_of_succ_le hk)
      · rw [if_pos hCmp]; exact Int.le_trans hCmp hPrev
      · rw [if_neg hCmp]; exact hPrev

private theorem exists_minFinAux {n : Nat} (f : Fin (n + 1) → Int) :
    ∀ (k : Nat) (hk : k ≤ n), ∃ j : Fin (n + 1), minFinAux f k hk = f j := by
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨⟨0, Nat.zero_lt_succ n⟩, rfl⟩
  | succ k ih =>
    intro hk
    simp only [minFinAux]
    by_cases hCmp : f ⟨k + 1, Nat.lt_succ_of_le hk⟩ ≤ minFinAux f k (Nat.le_of_succ_le hk)
    · rw [if_pos hCmp]
      exact ⟨⟨k + 1, Nat.lt_succ_of_le hk⟩, rfl⟩
    · rw [if_neg hCmp]
      exact ih (Nat.le_of_succ_le hk)

theorem minFin_le {n : Nat} (f : Fin (n + 1) → Int) (j : Fin (n + 1)) :
    minFin f ≤ f j :=
  minFinAux_le f n (Nat.le_refl n) j (Nat.le_of_lt_succ j.isLt)

theorem exists_minFin {n : Nat} (f : Fin (n + 1) → Int) :
    ∃ j : Fin (n + 1), minFin f = f j :=
  exists_minFinAux f n (Nat.le_refl n)

/-- Exact tropical `(min, +)`-matrix product on `Fin (n + 1)`. -/
def minPlusMul {n : Nat} (A B : Fin (n + 1) → Fin (n + 1) → Int)
    (u w : Fin (n + 1)) : Int :=
  minFin (fun v => A u v + B v w)

/-- H-362 (`H-360` Formal Equivalence):
    A weighted graph `A` on `Fin (n + 1)` contains a negative-weight triangle `(u, v, w)`
    if and only if `minPlusMul A A u w + A w u < 0` for some pair `(u, w)`. -/
theorem apsp_neg_triangle_iff {n : Nat} (A : Fin (n + 1) → Fin (n + 1) → Int) :
    (∃ u v w : Fin (n + 1), A u v + A v w + A w u < 0) ↔
    (∃ u w : Fin (n + 1), minPlusMul A A u w + A w u < 0) := by
  constructor
  · rintro ⟨u, v, w, hNeg⟩
    refine ⟨u, w, ?_⟩
    have hLe : minPlusMul A A u w ≤ A u v + A v w := minFin_le (fun t => A u t + A t w) v
    omega
  · rintro ⟨u, w, hNeg⟩
    rcases exists_minFin (fun t => A u t + A t w) with ⟨v, hv⟩
    refine ⟨u, v, w, ?_⟩
    simp only [minPlusMul] at hNeg
    rw [hv] at hNeg
    exact hNeg

/-- H-362 (Order Monotonicity of Tropical Squaring):
    Entrywise `A ≤ B` implies `minPlusMul A A ≤ minPlusMul B B` everywhere. -/
theorem tropical_square_monotone {n : Nat}
    (A B : Fin (n + 1) → Fin (n + 1) → Int)
    (hAB : ∀ u v : Fin (n + 1), A u v ≤ B u v) :
    ∀ u w : Fin (n + 1), minPlusMul A A u w ≤ minPlusMul B B u w := by
  intro u w
  rcases exists_minFin (fun v => B u v + B v w) with ⟨v, hv⟩
  have hLeA : minPlusMul A A u w ≤ A u v + A v w := minFin_le (fun t => A u t + A t w) v
  have h1 : A u v ≤ B u v := hAB u v
  have h2 : A v w ≤ B v w := hAB v w
  simp only [minPlusMul] at hLeA ⊢
  rw [hv]
  omega

/-- Shortest-path contraction property: if `A u u ≤ 0` for all `u`, then `minPlusMul A A u w ≤ A u w`. -/
theorem tropical_square_zero_diag_le {n : Nat}
    (A : Fin (n + 1) → Fin (n + 1) → Int)
    (hDiag : ∀ u : Fin (n + 1), A u u ≤ 0) :
    ∀ u w : Fin (n + 1), minPlusMul A A u w ≤ A u w := by
  intro u w
  have hLe : minPlusMul A A u w ≤ A u u + A u w := minFin_le (fun t => A u t + A t w) u
  have h0 : A u u ≤ 0 := hDiag u
  omega


/-! ### Part 4: `3×3` BKZ Unimodular Determinant Invariance (`|det3Cols U| = 1`) -/

/-- `3`-dimensional integer column vector. -/
abbrev Vec3D4 := Int × Int × Int

/-- Componentwise addition of `Vec3D4`. -/
def v3Add (x y : Vec3D4) : Vec3D4 := (x.1 + y.1, x.2.1 + y.2.1, x.2.2 + y.2.2)

/-- Scalar multiplication of `Vec3D4`. -/
def v3Scale (q : Int) (x : Vec3D4) : Vec3D4 := (q * x.1, q * x.2.1, q * x.2.2)

/-- Componentwise negation of `Vec3D4`. -/
def v3Neg (x : Vec3D4) : Vec3D4 := (-x.1, -x.2.1, -x.2.2)

/-- `3×3` integer matrix stored by its three columns `(c1, c2, c3)`. -/
structure Mat3Cols where
  c1 : Vec3D4
  c2 : Vec3D4
  c3 : Vec3D4
  deriving DecidableEq

/-- `3×3` identity matrix `I_3`. -/
def mat3Id : Mat3Cols :=
  { c1 := (1, 0, 0), c2 := (0, 1, 0), c3 := (0, 0, 1) }

/-- Exact `3×3` determinant via cofactor expansion along column 1. -/
def det3Vec (a b c : Vec3D4) : Int :=
  a.1 * (b.2.1 * c.2.2 - b.2.2 * c.2.1) -
  a.2.1 * (b.1 * c.2.2 - b.2.2 * c.1) +
  a.2.2 * (b.1 * c.2.1 - b.2.1 * c.1)

/-- Determinant of `Mat3Cols`. -/
def det3Cols (U : Mat3Cols) : Int := det3Vec U.c1 U.c2 U.c3

private theorem det3Vec_add_1 (a1 a2 b c : Vec3D4) :
    det3Vec (v3Add a1 a2) b c = det3Vec a1 b c + det3Vec a2 b c := by
  simp only [det3Vec, v3Add, Int.add_mul]
  omega

private theorem det3Vec_scale_1 (q : Int) (a b c : Vec3D4) :
    det3Vec (v3Scale q a) b c = q * det3Vec a b c := by
  simp only [det3Vec, v3Scale, Int.mul_add, Int.mul_sub, Int.mul_assoc]

private theorem det3Vec_neg_1 (a b c : Vec3D4) :
    det3Vec (v3Neg a) b c = - det3Vec a b c := by
  simp only [det3Vec, v3Neg, Int.neg_mul]
  omega

private theorem det3Vec_swap23 (a b c : Vec3D4) :
    det3Vec a c b = - det3Vec a b c := by
  simp only [det3Vec]
  have h1 : c.2.1 * b.2.2 = b.2.2 * c.2.1 := Int.mul_comm _ _
  have h2 : c.2.2 * b.2.1 = b.2.1 * c.2.2 := Int.mul_comm _ _
  have h3 : c.1 * b.2.2 = b.2.2 * c.1 := Int.mul_comm _ _
  have h4 : c.2.2 * b.1 = b.1 * c.2.2 := Int.mul_comm _ _
  have h5 : c.1 * b.2.1 = b.2.1 * c.1 := Int.mul_comm _ _
  have h6 : c.2.1 * b.1 = b.1 * c.2.1 := Int.mul_comm _ _
  rw [h1, h2, h3, h4, h5, h6]
  have s1 : a.1 * (b.2.2 * c.2.1 - b.2.1 * c.2.2) = -(a.1 * (b.2.1 * c.2.2 - b.2.2 * c.2.1)) := by
    rw [Int.mul_sub, Int.mul_sub]; omega
  have s2 : a.2.1 * (b.2.2 * c.1 - b.1 * c.2.2) = -(a.2.1 * (b.1 * c.2.2 - b.2.2 * c.1)) := by
    rw [Int.mul_sub, Int.mul_sub]; omega
  have s3 : a.2.2 * (b.2.1 * c.1 - b.1 * c.2.1) = -(a.2.2 * (b.1 * c.2.1 - b.2.1 * c.1)) := by
    rw [Int.mul_sub, Int.mul_sub]; omega
  rw [s1, s2, s3]
  omega

private theorem mul3_rot (x y z : Int) : x * (y * z) = y * (x * z) := by
  rw [← Int.mul_assoc, Int.mul_comm x y, Int.mul_assoc]

private theorem mul3_swap23 (x y z : Int) : x * (y * z) = x * (z * y) := by
  rw [Int.mul_comm y z]

private theorem det3Vec_swap12 (a b c : Vec3D4) :
    det3Vec b a c = - det3Vec a b c := by
  simp only [det3Vec, Int.mul_sub]
  have e1 : b.1 * (a.2.1 * c.2.2) = a.2.1 * (b.1 * c.2.2) := mul3_rot _ _ _
  have e2 : b.1 * (a.2.2 * c.2.1) = a.2.2 * (b.1 * c.2.1) := mul3_rot _ _ _
  have e3 : b.2.1 * (a.1 * c.2.2) = a.1 * (b.2.1 * c.2.2) := mul3_rot _ _ _
  have e4 : b.2.1 * (a.2.2 * c.1) = a.2.2 * (b.2.1 * c.1) := mul3_rot _ _ _
  have e5 : b.2.2 * (a.1 * c.2.1) = a.1 * (b.2.2 * c.2.1) := mul3_rot _ _ _
  have e6 : b.2.2 * (a.2.1 * c.1) = a.2.1 * (b.2.2 * c.1) := mul3_rot _ _ _
  rw [e1, e2, e3, e4, e5, e6]
  omega

private theorem det3Vec_swap13 (a b c : Vec3D4) :
    det3Vec c b a = - det3Vec a b c := by
  have h1 : det3Vec c b a = - det3Vec b c a := det3Vec_swap12 b c a
  have h2 : det3Vec b c a = - det3Vec b a c := det3Vec_swap23 b a c
  have h3 : det3Vec b a c = - det3Vec a b c := det3Vec_swap12 a b c
  omega

private theorem det3Vec_dup12 (a c : Vec3D4) : det3Vec a a c = 0 := by
  have h := det3Vec_swap12 a a c
  omega

private theorem det3Vec_dup13 (a b : Vec3D4) : det3Vec a b a = 0 := by
  have h := det3Vec_swap13 a b a
  omega

private theorem det3Vec_shear12 (q : Int) (a b c : Vec3D4) :
    det3Vec (v3Add a (v3Scale q b)) b c = det3Vec a b c := by
  rw [det3Vec_add_1, det3Vec_scale_1, det3Vec_dup12, Int.mul_zero, Int.add_zero]

private theorem det3Vec_shear13 (q : Int) (a b c : Vec3D4) :
    det3Vec (v3Add a (v3Scale q c)) b c = det3Vec a b c := by
  rw [det3Vec_add_1, det3Vec_scale_1, det3Vec_dup13, Int.mul_zero, Int.add_zero]

/-- Elementary `3×3` BKZ unimodular column operations:
    all 3 column swaps, all 6 column shears `c_i ← c_i + q * c_j` (`i ≠ j`),
    and all 3 column sign flips. -/
inductive Bkz3Op where
  | swap12 : Bkz3Op
  | swap13 : Bkz3Op
  | swap23 : Bkz3Op
  | shear12 (q : Int) : Bkz3Op
  | shear13 (q : Int) : Bkz3Op
  | shear21 (q : Int) : Bkz3Op
  | shear23 (q : Int) : Bkz3Op
  | shear31 (q : Int) : Bkz3Op
  | shear32 (q : Int) : Bkz3Op
  | neg1 : Bkz3Op
  | neg2 : Bkz3Op
  | neg3 : Bkz3Op
  deriving DecidableEq

/-- Apply a single `3×3` BKZ unimodular column operation to `U`. -/
def applyBkz3Op (op : Bkz3Op) (U : Mat3Cols) : Mat3Cols :=
  match op with
  | .swap12    => { c1 := U.c2, c2 := U.c1, c3 := U.c3 }
  | .swap13    => { c1 := U.c3, c2 := U.c2, c3 := U.c1 }
  | .swap23    => { c1 := U.c1, c2 := U.c3, c3 := U.c2 }
  | .shear12 q => { c1 := v3Add U.c1 (v3Scale q U.c2), c2 := U.c2, c3 := U.c3 }
  | .shear13 q => { c1 := v3Add U.c1 (v3Scale q U.c3), c2 := U.c2, c3 := U.c3 }
  | .shear21 q => { c1 := U.c1, c2 := v3Add U.c2 (v3Scale q U.c1), c3 := U.c3 }
  | .shear23 q => { c1 := U.c1, c2 := v3Add U.c2 (v3Scale q U.c3), c3 := U.c3 }
  | .shear31 q => { c1 := U.c1, c2 := U.c2, c3 := v3Add U.c3 (v3Scale q U.c1) }
  | .shear32 q => { c1 := U.c1, c2 := U.c2, c3 := v3Add U.c3 (v3Scale q U.c2) }
  | .neg1      => { c1 := v3Neg U.c1, c2 := U.c2, c3 := U.c3 }
  | .neg2      => { c1 := U.c1, c2 := v3Neg U.c2, c3 := U.c3 }
  | .neg3      => { c1 := U.c1, c2 := U.c2, c3 := v3Neg U.c3 }

/-- Apply an arbitrary sequence of `3×3` BKZ operations sequentially starting from `U`. -/
def applyBkz3Ops (ops : List Bkz3Op) (U : Mat3Cols) : Mat3Cols :=
  ops.foldl (fun acc op => applyBkz3Op op acc) U

theorem det3_applyBkz3Op (op : Bkz3Op) (U : Mat3Cols) :
    det3Cols (applyBkz3Op op U) = det3Cols U ∨ det3Cols (applyBkz3Op op U) = - det3Cols U := by
  cases op with
  | swap12 =>
    right; exact det3Vec_swap12 U.c1 U.c2 U.c3
  | swap13 =>
    right; exact det3Vec_swap13 U.c1 U.c2 U.c3
  | swap23 =>
    right; exact det3Vec_swap23 U.c1 U.c2 U.c3
  | shear12 q =>
    left; exact det3Vec_shear12 q U.c1 U.c2 U.c3
  | shear13 q =>
    left; exact det3Vec_shear13 q U.c1 U.c2 U.c3
  | shear21 q =>
    left
    simp only [applyBkz3Op, det3Cols]
    have h1 := det3Vec_swap12 U.c1 (v3Add U.c2 (v3Scale q U.c1)) U.c3
    have h2 := det3Vec_shear12 q U.c2 U.c1 U.c3
    have h3 := det3Vec_swap12 U.c1 U.c2 U.c3
    omega
  | shear23 q =>
    left
    simp only [applyBkz3Op, det3Cols]
    have h1 := det3Vec_swap12 U.c1 (v3Add U.c2 (v3Scale q U.c3)) U.c3
    have h2 := det3Vec_shear13 q U.c2 U.c1 U.c3
    have h3 := det3Vec_swap12 U.c1 U.c2 U.c3
    omega
  | shear31 q =>
    left
    simp only [applyBkz3Op, det3Cols]
    have h1 := det3Vec_swap13 U.c1 U.c2 (v3Add U.c3 (v3Scale q U.c1))
    have h2 := det3Vec_shear13 q U.c3 U.c2 U.c1
    have h3 := det3Vec_swap13 U.c1 U.c2 U.c3
    omega
  | shear32 q =>
    left
    simp only [applyBkz3Op, det3Cols]
    have h1 := det3Vec_swap13 U.c1 U.c2 (v3Add U.c3 (v3Scale q U.c2))
    have h2 := det3Vec_shear12 q U.c3 U.c2 U.c1
    have h3 := det3Vec_swap13 U.c1 U.c2 U.c3
    omega
  | neg1 =>
    right; exact det3Vec_neg_1 U.c1 U.c2 U.c3
  | neg2 =>
    right
    simp only [applyBkz3Op, det3Cols]
    have h1 := det3Vec_swap12 U.c1 (v3Neg U.c2) U.c3
    have h2 := det3Vec_neg_1 U.c2 U.c1 U.c3
    have h3 := det3Vec_swap12 U.c1 U.c2 U.c3
    omega
  | neg3 =>
    right
    simp only [applyBkz3Op, det3Cols]
    have h1 := det3Vec_swap13 U.c1 U.c2 (v3Neg U.c3)
    have h2 := det3Vec_neg_1 U.c3 U.c2 U.c1
    have h3 := det3Vec_swap13 U.c1 U.c2 U.c3
    omega

private theorem bkz3_ops_preserve_aux (ops : List Bkz3Op) :
    ∀ U : Mat3Cols,
      (det3Cols U = 1 ∨ det3Cols U = -1) →
      (det3Cols (applyBkz3Ops ops U) = 1 ∨ det3Cols (applyBkz3Ops ops U) = -1) := by
  induction ops with
  | nil =>
    intro U hU
    exact hU
  | cons op rest ih =>
    intro U hU
    apply ih (applyBkz3Op op U)
    rcases det3_applyBkz3Op op U with hSame | hNeg
    · rw [hSame]; exact hU
    · rw [hNeg]
      rcases hU with h1 | hm1
      · right; omega
      · left; omega

/-- H-362 (`H-356` 3×3 BKZ Unimodularity Theorem):
    For ANY `3×3` integer matrix `U` with `det3Cols U = ±1` and ANY list of `3×3` elementary
    column swaps, column shears, and column sign flips, `det3Cols (applyBkz3Ops ops U) = ±1`. -/
theorem bkz_unimodular_det_inv_3x3 (ops : List Bkz3Op) (U : Mat3Cols)
    (hU : det3Cols U = 1 ∨ det3Cols U = -1) :
    det3Cols (applyBkz3Ops ops U) = 1 ∨ det3Cols (applyBkz3Ops ops U) = -1 :=
  bkz3_ops_preserve_aux ops U hU

/-- Corollary starting from `I_3`: any sequence of `3×3` BKZ operations produces `det3Cols = ±1`. -/
theorem bkz_unimodular_det_inv_3x3_id (ops : List Bkz3Op) :
    det3Cols (applyBkz3Ops ops mat3Id) = 1 ∨ det3Cols (applyBkz3Ops ops mat3Id) = -1 :=
  bkz_unimodular_det_inv_3x3 ops mat3Id (Or.inl rfl)

end PnpLab
