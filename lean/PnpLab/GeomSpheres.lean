/-
  PnpLab.GeomSpheres — Wave 41 (Campaign 5 — The Geometric & Symmetry Lens, H-432):
  Constructive Spherical Lifting, Cauchy–Schwarz, PSD Gram Determinant, K_3 SDP Gap,
  Smooth Polynomial 3-SAT Energy, Convexity vs. Non-Convexity, Poincaré Disk Metric
  & Hamming Energy-Barrier Proofs in Lean 4.14.0.

  Public constructive theorems (ZERO `sorry`, ZERO `admit`, ZERO `native_decide`,
  ZERO custom `axiom`, ZERO `Classical.choice`, ZERO warnings, `autoImplicit := false`):
    1.  `gsph_dot_comm`                 : Inner product symmetry `⟨u, v⟩ = ⟨v, u⟩`
    2.  `gsph_normSq_nonneg`            : Nonnegativity `0 ≤ ‖u‖²` for all `u : List Int`
    3.  `gsph_lagrange_identity`        : Exact Lagrange identity `‖u‖²‖v‖² = ⟨u,v⟩² + ∑_{i<j}(u_i v_j - u_j v_i)²`
    4.  `gsph_cauchy_schwarz_int`       : Universal Cauchy–Schwarz `⟨u, v⟩² ≤ ‖u‖²‖v‖²` for ANY `u v : List Int`
    5.  `gsph_gram2_det_nonneg`         : Constructive 2×2 PSD Gram determinant `‖u‖²‖v‖² - ⟨u, v⟩² ≥ 0`
    6.  `gsph_vec_add3_normSq`          : Exact norm expansion `‖v₁ + v₂ + v₃‖² = ∑‖vᵢ‖² + 2∑_{i<j}⟨vᵢ, vⱼ⟩`
    7.  `gsph_k3_spherical_sum_ge`      : Universal spherical lower bound `2(⟨v₁,v₂⟩+⟨v₂,v₃⟩+⟨v₃,v₁⟩) ≥ -3R`
    8.  `gsph_k3_sdp_cut_upper`         : Exact `K_3` GW SDP upper bound `2(3R - ∑⟨vᵢ,vⱼ⟩) ≤ 9R` (`SDP ≤ 9/4`)
    9.  `gsph_k3_sdp_tight_witness`     : Exact integer lattice witness on `R=2` attaining `SDP(K_3) = 9/4`
    10. `gsph_k3_int_cut_le_2`          : Integer `Max-Cut(K_3) ≤ 2` for all Boolean assignments
    11. `gsph_k3_sdp_gt_int`            : Strict `K_3` SDP integrality gap `4 · MaxCut(K_3) < 9` (`8 < 9`)
    12. `gsph_poly_energy_nonneg`       : Smooth polynomial CNF energy `gsphEnergy φ a ≥ 0` for all `φ, a`
    13. `gsph_poly_energy_zero_iff_sat` : `gsphEnergy φ a = 0 ↔ verifySolution φ a = true` for all `n, φ, a`
    14. `gsph_poly_energy_sat_exists_iff`: `(∃ a, gsphEnergy φ a = 0) ↔ Satisfiable φ`
    15. `gsph_convex_quadratic_mid`     : Universal midpoint convexity of every square `(a x + b)²`
    16. `gsph_3sat_nonconvex_witness`   : Explicit 3-SAT clause energy `((2-x)(2-y)(2-z))²` midpoint non-convexity
    17. `gsph_poincare_metric_arg_ge_one`: Poincaré disk metric argument positivity & `≥ 1` (cleared denom.)
    18. `gsph_hamming_barrier_witness`  : Constructive 2-cluster 3-CNF with strict energy barrier `> 0` between clusters

  Zero-dependency core module (imports ONLY `PnpLab.Basic`). All local helper names are
  prefixed with `Gsph`/`gsph` to guarantee ZERO symbol collisions across `lean/PnpLab/`.
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Euclidean Inner Products, Lagrange Identity, Cauchy–Schwarz & PSD Gram Determinant -/

/-- Standard integer inner product on `List Int` (zips up to shorter list). -/
def gsphDot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: us, b :: vs => a * b + gsphDot us vs

/-- Squared Euclidean norm `‖u‖² = ∑_i u_i²` on `List Int`. -/
def gsphNormSq : List Int → Int
  | [] => 0
  | a :: us => a * a + gsphNormSq us

/-- Pairwise squared cross terms `∑_j (a * v_j - b * u_j)²` against tails `us, vs`. -/
def gsphCrossPair (a b : Int) : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => (a * y - b * x) * (a * y - b * x) + gsphCrossPair a b xs ys

/-- Full Lagrange cross-term sum `∑_{i < j} (u_i v_j - u_j v_i)²`. -/
def gsphCrossSq : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: us, b :: vs => gsphCrossPair a b us vs + gsphCrossSq us vs

private theorem gsph_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.le_total 0 x with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

private theorem gsph_two_mul_int (z : Int) : 2 * z = z + z := by
  omega

/-- Inner product symmetry `⟨u, v⟩ = ⟨v, u⟩` for arbitrary `u v : List Int`. -/
theorem gsph_dot_comm (u v : List Int) : gsphDot u v = gsphDot v u := by
  induction u generalizing v with
  | nil =>
    cases v <;> rfl
  | cons a us ih =>
    cases v with
    | nil => rfl
    | cons b vs =>
      simp only [gsphDot, ih vs, Int.mul_comm]

/-- Nonnegativity of squared Euclidean norm `0 ≤ ‖u‖²` for every `u : List Int`. -/
theorem gsph_normSq_nonneg (u : List Int) : 0 ≤ gsphNormSq u := by
  induction u with
  | nil => exact Int.le_refl 0
  | cons a us ih =>
    simp only [gsphNormSq]
    have ha : 0 ≤ a * a := gsph_sq_nonneg a
    omega

private theorem gsph_cross_alg (a b x y : Int) :
    (a * y - b * x) * (a * y - b * x) =
      a * a * (y * y) + b * b * (x * x) - 2 * a * b * (x * y) := by
  have h1 : (a * y - b * x) * (a * y - b * x) =
      (a * y) * (a * y) - (a * y) * (b * x) - (b * x) * (a * y) + (b * x) * (b * x) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  have h2 : (a * y) * (a * y) = a * a * (y * y) := by
    calc (a * y) * (a * y) = a * (y * (a * y)) := by rw [Int.mul_assoc]
      _ = a * ((a * y) * y) := by rw [Int.mul_comm y (a * y)]
      _ = a * (a * (y * y)) := by rw [Int.mul_assoc]
      _ = (a * a) * (y * y) := by rw [← Int.mul_assoc]
  have h3 : (b * x) * (b * x) = b * b * (x * x) := by
    calc (b * x) * (b * x) = b * (x * (b * x)) := by rw [Int.mul_assoc]
      _ = b * ((b * x) * x) := by rw [Int.mul_comm x (b * x)]
      _ = b * (b * (x * x)) := by rw [Int.mul_assoc]
      _ = (b * b) * (x * x) := by rw [← Int.mul_assoc]
  have h4 : (a * y) * (b * x) = a * b * (x * y) := by
    calc (a * y) * (b * x) = a * (y * (b * x)) := by rw [Int.mul_assoc]
      _ = a * (b * (x * y)) := by
            have : y * (b * x) = b * (x * y) := by
              calc y * (b * x) = (b * x) * y := Int.mul_comm _ _
                _ = b * (x * y) := Int.mul_assoc _ _ _
            rw [this]
      _ = (a * b) * (x * y) := by rw [← Int.mul_assoc]
  have h5 : (b * x) * (a * y) = a * b * (x * y) := by
    rw [Int.mul_comm, h4]
  have h6 : 2 * a * b * (x * y) = a * b * (x * y) + a * b * (x * y) := by
    have : 2 * a * b * (x * y) = 2 * (a * b * (x * y)) := by
      rw [Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
    rw [this, gsph_two_mul_int]
  rw [h1, h2, h3, h4, h5, h6]
  omega

private theorem gsph_crossPair_eq_of_len (a b : Int) (us vs : List Int)
    (hlen : us.length = vs.length) :
    gsphCrossPair a b us vs =
      a * a * gsphNormSq vs + b * b * gsphNormSq us - 2 * a * b * gsphDot us vs := by
  induction us generalizing vs with
  | nil =>
    cases vs with
    | nil => simp only [gsphCrossPair, gsphNormSq, gsphDot, Int.mul_zero, Int.add_zero, Int.sub_zero]
    | cons _ _ => cases hlen
  | cons x xs ih =>
    cases vs with
    | nil => cases hlen
    | cons y ys =>
      have hlen' : xs.length = ys.length := Nat.succ.inj hlen
      simp only [gsphCrossPair, gsphNormSq, gsphDot, ih ys hlen']
      rw [gsph_cross_alg a b x y, Int.mul_add, Int.mul_add, Int.mul_add]
      omega

private theorem gsph_cross_step_ge (a b : Int) (us vs : List Int) :
    2 * a * b * gsphDot us vs ≤ a * a * gsphNormSq vs + b * b * gsphNormSq us := by
  induction us generalizing vs with
  | nil =>
    simp only [gsphDot, gsphNormSq, Int.mul_zero, Int.add_zero]
    exact Int.mul_nonneg (gsph_sq_nonneg a) (gsph_normSq_nonneg vs)
  | cons x xs ih =>
    cases vs with
    | nil =>
      simp only [gsphDot, gsphNormSq, Int.mul_zero, Int.zero_add]
      exact Int.mul_nonneg (gsph_sq_nonneg b) (gsph_normSq_nonneg (x :: xs))
    | cons y ys =>
      simp only [gsphDot, gsphNormSq]
      have hsub := ih ys
      have hsq : 0 ≤ (a * y - b * x) * (a * y - b * x) := gsph_sq_nonneg (a * y - b * x)
      rw [gsph_cross_alg a b x y] at hsq
      rw [Int.mul_add, Int.mul_add, Int.mul_add]
      omega

private theorem gsph_ab_dot_sq (a b d : Int) :
    (a * b + d) * (a * b + d) = a * a * (b * b) + 2 * a * b * d + d * d := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have h1 : (a * b) * (a * b) = a * a * (b * b) := by
    calc (a * b) * (a * b) = a * (b * (a * b)) := Int.mul_assoc _ _ _
      _ = a * ((a * b) * b) := by rw [Int.mul_comm b (a * b)]
      _ = a * (a * (b * b)) := by rw [Int.mul_assoc]
      _ = (a * a) * (b * b) := by rw [← Int.mul_assoc]
  have h2 : d * (a * b) = a * b * d := Int.mul_comm _ _
  have h3 : 2 * a * b * d = a * b * d + a * b * d := by
    have : 2 * a * b * d = 2 * (a * b * d) := by
      rw [Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
    rw [this, gsph_two_mul_int]
  rw [h1, h2, h3]
  omega

/-- Exact Constructive Lagrange Identity for equal-length integer vectors:
    `‖u‖² · ‖v‖² = ⟨u, v⟩² + ∑_{i < j} (u_i v_j - u_j v_i)²`. -/
theorem gsph_lagrange_identity (u v : List Int) (hlen : u.length = v.length) :
    gsphNormSq u * gsphNormSq v = gsphDot u v * gsphDot u v + gsphCrossSq u v := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons _ _ => cases hlen
  | cons a us ih =>
    cases v with
    | nil => cases hlen
    | cons b vs =>
      have hlen' : us.length = vs.length := Nat.succ.inj hlen
      simp only [gsphNormSq, gsphDot, gsphCrossSq]
      have hih := ih vs hlen'
      have hcp := gsph_crossPair_eq_of_len a b us vs hlen'
      have hmulL : (a * a + gsphNormSq us) * (b * b + gsphNormSq vs) =
          a * a * (b * b) + a * a * gsphNormSq vs + b * b * gsphNormSq us +
          gsphNormSq us * gsphNormSq vs := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        have hcomm : gsphNormSq us * (b * b) = b * b * gsphNormSq us := Int.mul_comm _ _
        omega
      rw [hmulL, gsph_ab_dot_sq, hih, hcp]
      omega

/-- Universal Constructive Cauchy–Schwarz Inequality over `Int`:
    `(∑_i u_i v_i)² ≤ (∑_i u_i²)(∑_i v_i²)` for ANY `u v : List Int` (arbitrary dimension). -/
theorem gsph_cauchy_schwarz_int (u v : List Int) :
    gsphDot u v * gsphDot u v ≤ gsphNormSq u * gsphNormSq v := by
  induction u generalizing v with
  | nil =>
    simp only [gsphDot, gsphNormSq, Int.zero_mul]
    exact Int.le_refl 0
  | cons a us ih =>
    cases v with
    | nil =>
      simp only [gsphDot, gsphNormSq, Int.mul_zero]
      exact Int.le_refl 0
    | cons b vs =>
      simp only [gsphDot, gsphNormSq]
      have hih := ih vs
      have hstep := gsph_cross_step_ge a b us vs
      have hmulR : (a * a + gsphNormSq us) * (b * b + gsphNormSq vs) =
          a * a * (b * b) + a * a * gsphNormSq vs + b * b * gsphNormSq us +
          gsphNormSq us * gsphNormSq vs := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
        have hcomm : gsphNormSq us * (b * b) = b * b * gsphNormSq us := Int.mul_comm _ _
        omega
      rw [gsph_ab_dot_sq, hmulR]
      omega

/-- Constructive 2×2 PSD Gram Matrix Determinant: `det [[⟨u,u⟩, ⟨u,v⟩], [⟨v,u⟩, ⟨v,v⟩]] ≥ 0`. -/
theorem gsph_gram2_det_nonneg (u v : List Int) :
    0 ≤ gsphNormSq u * gsphNormSq v - gsphDot u v * gsphDot u v := by
  have h := gsph_cauchy_schwarz_int u v
  omega

/-! ### Part 2: Spherical Lifting on `K_3` & Exact Goemans–Williamson SDP Integrality Gap (`9/4 > 2`) -/

/-- Coordinatewise addition of three equal-length integer vectors. -/
def gsphVecAdd3 : List Int → List Int → List Int → List Int
  | a :: us, b :: vs, c :: ws => (a + b + c) :: gsphVecAdd3 us vs ws
  | _, _, _ => []

private theorem gsph_add3_sq (a b c : Int) :
    (a + b + c) * (a + b + c) =
      a * a + b * b + c * c + 2 * (a * b + b * c + c * a) := by
  rw [Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add,
      Int.mul_add, Int.mul_add]
  have hba : b * a = a * b := Int.mul_comm b a
  have hcb : c * b = b * c := Int.mul_comm c b
  have hac : a * c = c * a := Int.mul_comm a c
  have h2 : 2 * (a * b + b * c + c * a) =
      (a * b + b * c + c * a) + (a * b + b * c + c * a) := gsph_two_mul_int _
  rw [hba, hcb, hac, h2]
  omega

/-- Exact squared norm expansion of the sum of three vectors `‖v₁ + v₂ + v₃‖²`. -/
theorem gsph_vec_add3_normSq (v1 v2 v3 : List Int)
    (h12 : v1.length = v2.length) (h23 : v2.length = v3.length) :
    gsphNormSq (gsphVecAdd3 v1 v2 v3) =
      gsphNormSq v1 + gsphNormSq v2 + gsphNormSq v3 +
      2 * (gsphDot v1 v2 + gsphDot v2 v3 + gsphDot v3 v1) := by
  induction v1 generalizing v2 v3 with
  | nil =>
    cases v2 with
    | nil =>
      cases v3 with
      | nil => rfl
      | cons _ _ => cases h23
    | cons _ _ => cases h12
  | cons a us ih =>
    cases v2 with
    | nil => cases h12
    | cons b vs =>
      cases v3 with
      | nil => cases h23
      | cons c ws =>
        have h12' : us.length = vs.length := Nat.succ.inj h12
        have h23' : vs.length = ws.length := Nat.succ.inj h23
        simp only [gsphVecAdd3, gsphNormSq, gsphDot]
        rw [ih vs ws h12' h23', gsph_add3_sq a b c]
        omega

/-- Universal Spherical Sum Lower Bound for `K_3`:
    For ANY three equal-length vectors on the sphere `‖v_i‖² = R`,
    `2(⟨v₁, v₂⟩ + ⟨v₂, v₃⟩ + ⟨v₃, v₁⟩) ≥ -3R` (immediate consequence of `‖v₁+v₂+v₃‖² ≥ 0`). -/
theorem gsph_k3_spherical_sum_ge (v1 v2 v3 : List Int) (R : Int)
    (h12 : v1.length = v2.length) (h23 : v2.length = v3.length)
    (hr1 : gsphNormSq v1 = R) (hr2 : gsphNormSq v2 = R) (hr3 : gsphNormSq v3 = R) :
    -(3 * R) ≤ 2 * (gsphDot v1 v2 + gsphDot v2 v3 + gsphDot v3 v1) := by
  have hnn : 0 ≤ gsphNormSq (gsphVecAdd3 v1 v2 v3) := gsph_normSq_nonneg _
  rw [gsph_vec_add3_normSq v1 v2 v3 h12 h23, hr1, hr2, hr3] at hnn
  omega

/-- Exact `K_3` Goemans–Williamson SDP Cut Upper Bound (`SDP(K_3) ≤ 9/4`):
    Cleared by `4R`: `4 · ∑_{(i,j)∈E(K_3)} (R - ⟨v_i,v_j⟩)/(2R) · R = 2(3R - ∑⟨v_i,v_j⟩) ≤ 9R`. -/
theorem gsph_k3_sdp_cut_upper (v1 v2 v3 : List Int) (R : Int)
    (h12 : v1.length = v2.length) (h23 : v2.length = v3.length)
    (hr1 : gsphNormSq v1 = R) (hr2 : gsphNormSq v2 = R) (hr3 : gsphNormSq v3 = R) :
    2 * (3 * R - (gsphDot v1 v2 + gsphDot v2 v3 + gsphDot v3 v1)) ≤ 9 * R := by
  have hge := gsph_k3_spherical_sum_ge v1 v2 v3 R h12 h23 hr1 hr2 hr3
  omega

/-- Exact integer spherical embedding of `K_3` on `R = 2` (`‖v_i‖² = 2` in `ℤ³`) attaining `SDP(K_3) = 9/4`. -/
def gsphK3Vec1 : List Int := [1, -1, 0]
def gsphK3Vec2 : List Int := [0, 1, -1]
def gsphK3Vec3 : List Int := [-1, 0, 1]

/-- Tightness of the `K_3` SDP upper bound `9/4`: the lattice equilateral triangle achieves
    `‖v_i‖² = 2` and `2(3·2 - ∑⟨v_i, v_j⟩) = 18 = 9 · 2` identically! -/
theorem gsph_k3_sdp_tight_witness :
    gsphNormSq gsphK3Vec1 = 2 ∧
    gsphNormSq gsphK3Vec2 = 2 ∧
    gsphNormSq gsphK3Vec3 = 2 ∧
    2 * (3 * 2 - (gsphDot gsphK3Vec1 gsphK3Vec2 +
                  gsphDot gsphK3Vec2 gsphK3Vec3 +
                  gsphDot gsphK3Vec3 gsphK3Vec1)) = 9 * 2 := by
  decide

/-- Number of cut edges in `K_3` for any Boolean vertex partition `(a, b, c)`. -/
def gsphK3Cut (a b c : Bool) : Nat :=
  (if a != b then 1 else 0) + (if b != c then 1 else 0) + (if c != a then 1 else 0)

/-- Integer `Max-Cut(K_3) ≤ 2` across all `2³ = 8` Boolean partitions. -/
theorem gsph_k3_int_cut_le_2 (a b c : Bool) : gsphK3Cut a b c ≤ 2 := by
  cases a <;> cases b <;> cases c <;> decide

/-- Strict `K_3` SDP Integrality Gap (`9/4 > 2`, cleared by `4`: `4 · MaxCut(K_3) ≤ 8 < 9`). -/
theorem gsph_k3_sdp_gt_int (a b c : Bool) : 4 * gsphK3Cut a b c < 9 := by
  have h := gsph_k3_int_cut_le_2 a b c
  omega

/-! ### Part 3: Smooth Polynomial 3-SAT Energy `V(x) = ∑_j ∏_{ℓ ∈ C_j} (1 - ℓ(x))²` -/

/-- Literal violation indicator `1 - ℓ(a) ∈ {0, 1}` as an integer (`0` if satisfied, `1` if falsified). -/
def gsphLitViol {n : Nat} (a : Assignment n) (l : Lit n) : Int :=
  if evalLit a l then 0 else 1

/-- Clause violation polynomial `∏_{ℓ ∈ c} (1 - ℓ(a))` evaluated on a Boolean assignment. -/
def gsphClauseProd {n : Nat} (a : Assignment n) : Clause n → Int
  | [] => 1
  | l :: rest => gsphLitViol a l * gsphClauseProd a rest

/-- Smooth squared polynomial energy `V(φ, a) = ∑_{c ∈ φ} (∏_{ℓ ∈ c} (1 - ℓ(a)))²`. -/
def gsphEnergy {n : Nat} (φ : CNF n) (a : Assignment n) : Int :=
  match φ with
  | [] => 0
  | c :: rest => gsphClauseProd a c * gsphClauseProd a c + gsphEnergy rest a

private theorem gsph_clauseProd_eq {n : Nat} (a : Assignment n) (c : Clause n) :
    gsphClauseProd a c = if evalClause a c then 0 else 1 := by
  induction c with
  | nil => rfl
  | cons l rest ih =>
    simp only [gsphClauseProd, evalClause, List.any_cons, gsphLitViol]
    simp only [evalClause] at ih
    rw [ih]
    rcases Bool.eq_false_or_eq_true (evalLit a l) with hl | hl <;>
      rcases Bool.eq_false_or_eq_true (rest.any (evalLit a)) with hr | hr <;>
      simp [hl, hr]

/-- Universal Nonnegativity of Smooth Polynomial CNF Energy: `0 ≤ gsphEnergy φ a` for all `φ, a`. -/
theorem gsph_poly_energy_nonneg {n : Nat} (φ : CNF n) (a : Assignment n) :
    0 ≤ gsphEnergy φ a := by
  induction φ with
  | nil => exact Int.le_refl 0
  | cons c rest ih =>
    simp only [gsphEnergy]
    have h1 : 0 ≤ gsphClauseProd a c * gsphClauseProd a c := gsph_sq_nonneg _
    omega

/-- Exact Constructive Zero-Energy Equivalence:
    `gsphEnergy φ a = 0 ↔ verifySolution φ a = true` for ALL `n`, ALL `φ : CNF n`, ALL `a : Assignment n`. -/
theorem gsph_poly_energy_zero_iff_sat {n : Nat} (φ : CNF n) (a : Assignment n) :
    gsphEnergy φ a = 0 ↔ verifySolution φ a = true := by
  induction φ with
  | nil =>
    simp [gsphEnergy, verifySolution]
  | cons c rest ih =>
    simp only [gsphEnergy, verifySolution, List.all_cons, Bool.and_eq_true]
    have hrest : 0 ≤ gsphEnergy rest a := gsph_poly_energy_nonneg rest a
    rw [gsph_clauseProd_eq a c]
    constructor
    · intro hzero
      cases hc : evalClause a c with
      | true =>
        simp only [hc, ite_true, Int.zero_mul, Int.zero_add] at hzero
        exact ⟨rfl, ih.mp hzero⟩
      | false =>
        simp only [hc, Bool.false_eq_true, ite_false, Int.one_mul] at hzero
        exfalso
        omega
    · rintro ⟨hc, hrestSat⟩
      rw [hc]
      simp only [ite_true, Int.zero_mul, Int.zero_add]
      exact ih.mpr hrestSat

/-- Global Minimum Existence Equivalence: `φ` has a zero-energy assignment iff `Satisfiable φ`. -/
theorem gsph_poly_energy_sat_exists_iff {n : Nat} (φ : CNF n) :
    (∃ a : Assignment n, gsphEnergy φ a = 0) ↔ Satisfiable φ := by
  constructor
  · rintro ⟨a, ha⟩
    exact satisfiable_of_verify ((gsph_poly_energy_zero_iff_sat φ a).mp ha)
  · rintro ⟨a, ha⟩
    exact ⟨a, (gsph_poly_energy_zero_iff_sat φ a).mpr ((verifySolution_eq_true φ a).mpr ha)⟩

/-! ### Part 4: Convexity of Quadratic Squares vs. Non-Convexity / Saddle Violation of 3-SAT -/

private theorem gsph_parallelogram_int (p q : Int) :
    (p + q) * (p + q) + (p - q) * (p - q) = 2 * (p * p + q * q) := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have hqp : q * p = p * q := Int.mul_comm q p
  have h2m : 2 * (p * p + q * q) = (p * p + q * q) + (p * p + q * q) := gsph_two_mul_int _
  rw [hqp, h2m]
  omega

/-- Universal Midpoint Convexity of Every 1D Quadratic `(a x + b)²`:
    `(a(x + y) + 2b)² ≤ 2((ax + b)² + (ay + b)²)`, proved via exact square defect `(a(x - y))² ≥ 0`. -/
theorem gsph_convex_quadratic_mid (a b x y : Int) :
    (a * (x + y) + 2 * b) * (a * (x + y) + 2 * b) ≤
      2 * ((a * x + b) * (a * x + b) + (a * y + b) * (a * y + b)) := by
  have hpar := gsph_parallelogram_int (a * x + b) (a * y + b)
  have hdef : 0 ≤ ((a * x + b) - (a * y + b)) * ((a * x + b) - (a * y + b)) := gsph_sq_nonneg _
  have hlin : a * (x + y) + 2 * b = (a * x + b) + (a * y + b) := by
    rw [Int.mul_add, gsph_two_mul_int]
    omega
  rw [hlin]
  omega

/-- Scaled-by-2 smooth 3-SAT clause energy for `(x ∨ y ∨ z)` on `[0, 2]³`:
    `E(x, y, z) = ((2 - x)(2 - y)(2 - z))²` (equals `2⁶ · ((1 - x/2)(1 - y/2)(1 - z/2))²`). -/
def gsphClause3Energy2 (x y z : Int) : Int :=
  ((2 - x) * (2 - y) * (2 - z)) * ((2 - x) * (2 - y) * (2 - z))

/-- Constructive 3-SAT Non-Convexity / Saddle-Ridge Witness:
    Both `p = (0, 0, 2)` and `q = (0, 2, 0)` are zero-energy solutions (`E = 0`),
    yet their midpoint `m = (0, 1, 1)` has strictly positive energy `E(m) = 4 > 0 = (E(p)+E(q))/2`! -/
theorem gsph_3sat_nonconvex_witness :
    gsphClause3Energy2 0 0 2 = 0 ∧
    gsphClause3Energy2 0 2 0 = 0 ∧
    gsphClause3Energy2 0 0 2 + gsphClause3Energy2 0 2 0 < 2 * gsphClause3Energy2 0 1 1 := by
  decide

/-! ### Part 5: Poincaré Disk Hyperbolic Metric & Hamming-Cube Energy Barrier Witness -/

/-- Squared Euclidean distance `‖u - v‖²` between integer vectors. -/
def gsphDistSq : List Int → List Int → Int
  | [], [] => 0
  | a :: us, [] => a * a + gsphDistSq us []
  | [], b :: vs => b * b + gsphDistSq [] vs
  | a :: us, b :: vs => (a - b) * (a - b) + gsphDistSq us vs

private theorem gsph_distSq_nonneg (u v : List Int) : 0 ≤ gsphDistSq u v := by
  induction u generalizing v with
  | nil =>
    induction v with
    | nil =>
      simp only [gsphDistSq]
      exact Int.le_refl 0
    | cons b vs ihv =>
      simp only [gsphDistSq]
      have hb : 0 ≤ b * b := gsph_sq_nonneg b
      omega
  | cons a us ihu =>
    cases v with
    | nil =>
      simp only [gsphDistSq]
      have ha : 0 ≤ a * a := gsph_sq_nonneg a
      have hr : 0 ≤ gsphDistSq us [] := ihu []
      omega
    | cons b vs =>
      simp only [gsphDistSq]
      have hd : 0 ≤ (a - b) * (a - b) := gsph_sq_nonneg (a - b)
      have hr : 0 ≤ gsphDistSq us vs := ihu vs
      omega

/-- Poincaré Disk Metric Positivity & `arccosh`-Domain Theorem (cleared denominator):
    For any points `u, v` strictly inside the scaled open disk `‖u‖² < R`, `‖v‖² < R` (`R > 0`),
    the denominator `D = (R - ‖u‖²)(R - ‖v‖²)` is strictly positive and
    `D ≤ D + 2 R ‖u - v‖²` (so `1 + 2R‖u - v‖² / D ≥ 1`, guaranteeing real `arccosh ≥ 0`). -/
theorem gsph_poincare_metric_arg_ge_one (u v : List Int) (R : Int)
    (hR : 0 < R) (hu : gsphNormSq u < R) (hv : gsphNormSq v < R) :
    0 < (R - gsphNormSq u) * (R - gsphNormSq v) ∧
    (R - gsphNormSq u) * (R - gsphNormSq v) ≤
      (R - gsphNormSq u) * (R - gsphNormSq v) + 2 * R * gsphDistSq u v := by
  have hdu : 0 < R - gsphNormSq u := by omega
  have hdv : 0 < R - gsphNormSq v := by omega
  have hden : 0 < (R - gsphNormSq u) * (R - gsphNormSq v) := Int.mul_pos hdu hdv
  have hdist : 0 ≤ gsphDistSq u v := gsph_distSq_nonneg u v
  have h2R : 0 ≤ 2 * R := by omega
  have hnum : 0 ≤ 2 * R * gsphDistSq u v := Int.mul_nonneg h2R hdist
  exact ⟨hden, by omega⟩

/-- Canonical 3-variable indices in `Fin 3`. -/
def gsphV0 : Fin 3 := ⟨0, by decide⟩
def gsphV1 : Fin 3 := ⟨1, by decide⟩
def gsphV2 : Fin 3 := ⟨2, by decide⟩

/-- Explicit 6-clause 3-CNF on `Fin 3` whose exact solution set is the two antipodal
    clusters `{000, 111}` at Hamming distance `3` (forbidding all 6 intermediate states). -/
def gsphTwoClusterCNF : CNF 3 :=
  [ [(gsphV0, true),  (gsphV1, true),  (gsphV2, false)]
  , [(gsphV0, true),  (gsphV1, false), (gsphV2, true)]
  , [(gsphV0, true),  (gsphV1, false), (gsphV2, false)]
  , [(gsphV0, false), (gsphV1, true),  (gsphV2, true)]
  , [(gsphV0, false), (gsphV1, true),  (gsphV2, false)]
  , [(gsphV0, false), (gsphV1, false), (gsphV2, true)] ]

/-- Antipodal cluster representatives `000` and `111`. -/
def gsphAllFalse : Assignment 3 := fun _ => false
def gsphAllTrue  : Assignment 3 := fun _ => true

/-- Constructive Hamming-Cube Energy-Barrier Theorem:
    Both antipodal clusters `000` and `111` satisfy `gsphTwoClusterCNF` (`energy = 0`),
    yet EVERY other vertex `b ∈ {0,1}³` on any Hamming path between them has strictly
    positive polynomial energy `0 < gsphEnergy gsphTwoClusterCNF b` (mountain-ridge barrier `≥ 1`)! -/
theorem gsph_hamming_barrier_witness :
    gsphEnergy gsphTwoClusterCNF gsphAllFalse = 0 ∧
    gsphEnergy gsphTwoClusterCNF gsphAllTrue = 0 ∧
    ∀ b : Assignment 3,
      (¬ (b gsphV0 = false ∧ b gsphV1 = false ∧ b gsphV2 = false)) →
      (¬ (b gsphV0 = true  ∧ b gsphV1 = true  ∧ b gsphV2 = true)) →
      0 < gsphEnergy gsphTwoClusterCNF b := by
  refine ⟨by decide, by decide, ?_⟩
  intro b hnot0 hnot1
  cases h0 : b gsphV0 <;> cases h1 : b gsphV1 <;> cases h2 : b gsphV2
  · exact False.elim (hnot0 ⟨h0, h1, h2⟩)
  · simp [gsphEnergy, gsphTwoClusterCNF, gsphClauseProd, gsphLitViol, evalLit, h0, h1, h2]
  · simp [gsphEnergy, gsphTwoClusterCNF, gsphClauseProd, gsphLitViol, evalLit, h0, h1, h2]
  · simp [gsphEnergy, gsphTwoClusterCNF, gsphClauseProd, gsphLitViol, evalLit, h0, h1, h2]
  · simp [gsphEnergy, gsphTwoClusterCNF, gsphClauseProd, gsphLitViol, evalLit, h0, h1, h2]
  · simp [gsphEnergy, gsphTwoClusterCNF, gsphClauseProd, gsphLitViol, evalLit, h0, h1, h2]
  · simp [gsphEnergy, gsphTwoClusterCNF, gsphClauseProd, gsphLitViol, evalLit, h0, h1, h2]
  · exact False.elim (hnot1 ⟨h0, h1, h2⟩)

end PnpLab
