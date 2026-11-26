/-
  PnpLab.DepthOption1 — Wave 31 (Campaign 3, Option 1 Vertical Deep Dive, H-332):
  Constructive Tensor-Rank Lower-Bound Theorems & Wave 31 Champion Certifications

  Zero-dependency core module (Lean 4.14.0 stdlib `Init` only; ZERO `sorry`,
  ZERO custom `axiom`, ZERO `native_decide`, ZERO `Classical.choice`,
  `autoImplicit := false`, `relaxedAutoImplicit := false`).

  Contents:
  1. General Bilinear-Scheme Framework (`BilinScheme`, `evalScheme`, `finSum`)
     and Constructive Fraction-Free Integer Gaussian Dependence (`exists_nontrivial_z_combo_of_lt`).
  2. General Bilinear-Rank Flattening Lower Bound (`bilin_rank_ge_of_indep_outputs`
     and scale-invariant `bilin_rank_ge_of_scaled_indep_outputs`): if `K` output
     coordinates are `Int`-linearly independent, NO rank `< K` scheme can compute `T`.
  3. Concrete Constructive Lower Bound `skew3_int_rank_ge_9`: proves NO integer
     bilinear scheme of rank `≤ 8` can compute `Skew3 × Skew3` (matching `R_Z = 9`).
  4. Constructive Substitution-Method Rank-Reduction Lemmas (`substitution_kills_one_term_u`,
     `substitution_kills_one_term_v`, trilinear rotation `BilinScheme.rotate`) and
     Concrete Constructive Lower Bounds:
       - `bini_int_rank_ge_6`: proves NO integer bilinear scheme of rank `≤ 5` can
         compute Bini's `3×4×4` partial `2×2` matmul tensor (proving strict separation
         `border rank 5 < 6 = exact rank` constructively!).
       - `ut3_int_rank_ge_10`: proves NO integer bilinear scheme of rank `≤ 9` can
         compute `UT3 × UT3` (`3 + 3 + 4 = 10` substitution chain, matching schoolbook 10!).
  5. Wave 31 Newly Discovered Champions (`mat3_fast23_nnz141_correct` for H-327 <3,3,3>
     rank-23 nnz=141 AND `zorn_octonion_fast22_correct` for H-330 Zorn split-octonion rank-22!).
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Finite Integer Sums, Constructive Witness Search & Integer Dependence -/

/-- Structural finite sum over `Fin k` in `Int`. -/
def finSum : {k : Nat} → (Fin k → Int) → Int
  | 0, _ => 0
  | _ + 1, f => f 0 + finSum (fun i => f i.succ)

theorem finSum_zero {k : Nat} : finSum (fun _ : Fin k => (0 : Int)) = 0 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih, Int.add_zero]

theorem finSum_congr {k : Nat} {f g : Fin k → Int} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, h 0]
    have hsub := ih (f := fun i => f i.succ) (g := fun i => g i.succ) (fun i => h i.succ)
    omega

theorem finSum_add {k : Nat} (f g : Fin k → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    have hsub := ih (fun i => f i.succ) (fun i => g i.succ)
    omega

theorem finSum_sub {k : Nat} (f g : Fin k → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    have hsub := ih (fun i => f i.succ) (fun i => g i.succ)
    omega

theorem finSum_neg {k : Nat} (f : Fin k → Int) :
    finSum (fun i => -f i) = -finSum f := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    have hsub := ih (fun i => f i.succ)
    omega

theorem finSum_mul_left {k : Nat} (a : Int) (f : Fin k → Int) :
    finSum (fun i => a * f i) = a * finSum f := by
  induction k with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih (fun i => f i.succ), Int.mul_add]

theorem finSum_mul_right {k : Nat} (f : Fin k → Int) (a : Int) :
    finSum (fun i => f i * a) = finSum f * a := by
  induction k with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih (fun i => f i.succ), Int.add_mul]

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum (fun i => finSum (fun j => f i j)) =
    finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero (k := n)).symm
  | succ m ih =>
    simp only [finSum]
    have hsub := ih (fun i j => f i.succ j)
    rw [hsub]
    exact (finSum_add (fun j => f 0 j) (fun j => finSum (fun i => f i.succ j))).symm

/-- Order-preserving embedding `Fin k → Fin (k + 1)` skipping index `p`. -/
def skipIdx {k : Nat} (p : Fin (k + 1)) (j : Fin k) : Fin (k + 1) :=
  if j.val < p.val then ⟨j.val, by omega⟩ else ⟨j.val + 1, by omega⟩

theorem skipIdx_ne {k : Nat} (p : Fin (k + 1)) (j : Fin k) : skipIdx p j ≠ p := by
  intro h
  unfold skipIdx at h
  split at h
  · have hv := congrArg Fin.val h
    dsimp at hv
    omega
  · have hv := congrArg Fin.val h
    dsimp at hv
    omega

theorem skipIdx_zero {k : Nat} (j : Fin k) :
    skipIdx (0 : Fin (k + 1)) j = j.succ := by
  apply Fin.ext
  simp [skipIdx, Fin.succ]

theorem skipIdx_succ_zero {k : Nat} (q : Fin (k + 1)) :
    skipIdx q.succ (0 : Fin (k + 1)) = (0 : Fin (k + 2)) := by
  apply Fin.ext
  simp [skipIdx, Fin.succ]

theorem skipIdx_succ_succ {k : Nat} (q : Fin (k + 1)) (j : Fin k) :
    skipIdx q.succ j.succ = (skipIdx q j).succ := by
  apply Fin.ext
  unfold skipIdx
  simp only [Fin.succ]
  by_cases h : j.val < q.val
  · have h1 : j.val + 1 < q.val + 1 := by omega
    simp [h, h1]
  · have h1 : ¬ (j.val + 1 < q.val + 1) := by omega
    simp [h, h1]

/-- Split `finSum` over `Fin (k + 1)` into pivot term `f p` plus remaining terms `skipIdx p`. -/
theorem finSum_skipIdx_add {k : Nat} (p : Fin (k + 1)) (f : Fin (k + 1) → Int) :
    finSum f = f p + finSum (fun j : Fin k => f (skipIdx p j)) := by
  induction k with
  | zero =>
    have hp : p = (0 : Fin 1) := Fin.ext (by omega)
    subst hp
    simp [finSum]
  | succ k ih =>
    cases p using Fin.cases with
    | zero =>
      have hcongr : finSum (fun j : Fin (k + 1) => f j.succ) =
          finSum (fun j : Fin (k + 1) => f (skipIdx (0 : Fin (k + 2)) j)) := by
        apply finSum_congr
        intro j
        rw [skipIdx_zero]
      show f 0 + finSum (fun j : Fin (k + 1) => f j.succ) =
        f 0 + finSum (fun j : Fin (k + 1) => f (skipIdx 0 j))
      rw [hcongr]
    | succ q =>
      have hsub := ih q (fun i => f i.succ)
      have h0 : skipIdx q.succ (0 : Fin (k + 1)) = (0 : Fin (k + 2)) := skipIdx_succ_zero q
      have htail : finSum (fun j : Fin k => f (skipIdx q.succ j.succ)) =
          finSum (fun j : Fin k => f (skipIdx q j).succ) := by
        apply finSum_congr
        intro j
        rw [skipIdx_succ_succ]
      show f 0 + finSum (fun i : Fin (k + 1) => f i.succ) =
        f q.succ + (f (skipIdx q.succ 0) + finSum (fun j : Fin k => f (skipIdx q.succ j.succ)))
      rw [hsub, h0, htail]
      omega

/-- Insert scalar `vp` at coordinate `p` and fill remaining coordinates from `c' : Fin k → Int`. -/
def insertAt {k : Nat} (p : Fin (k + 1)) (vp : Int) (c' : Fin k → Int) (q : Fin (k + 1)) : Int :=
  if hlt : q.val < p.val then c' ⟨q.val, by omega⟩
  else if heq : q.val = p.val then vp
  else c' ⟨q.val - 1, by omega⟩

theorem insertAt_self {k : Nat} (p : Fin (k + 1)) (vp : Int) (c' : Fin k → Int) :
    insertAt p vp c' p = vp := by
  unfold insertAt
  have h1 : ¬ (p.val < p.val) := Nat.lt_irrefl _
  simp [h1]

theorem insertAt_skipIdx {k : Nat} (p : Fin (k + 1)) (vp : Int) (c' : Fin k → Int) (j : Fin k) :
    insertAt p vp c' (skipIdx p j) = c' j := by
  unfold insertAt skipIdx
  by_cases h : j.val < p.val
  · simp [h]
  · have h1 : ¬ (j.val + 1 < p.val) := by omega
    have h2 : ¬ (j.val + 1 = p.val) := by omega
    simp [h, h1, h2]

/-- Constructive search for a nonzero coordinate of `f : Fin k → Int` (zero `Classical.choice`). -/
def findNonzero : {k : Nat} → (Fin k → Int) → Option (Fin k)
  | 0, _ => none
  | _ + 1, f =>
    if f 0 = 0 then (findNonzero (fun i => f i.succ)).map Fin.succ
    else some 0

theorem findNonzero_some {k : Nat} {f : Fin k → Int} {p : Fin k}
    (h : findNonzero f = some p) : f p ≠ 0 := by
  induction k with
  | zero => simp [findNonzero] at h
  | succ k ih =>
    unfold findNonzero at h
    by_cases h0 : f 0 = 0
    · simp [h0] at h
      rcases h with ⟨q, hq, rfl⟩
      exact ih hq
    · simp [h0] at h
      subst h
      exact h0

theorem findNonzero_none {k : Nat} {f : Fin k → Int}
    (h : findNonzero f = none) : ∀ i : Fin k, f i = 0 := by
  induction k with
  | zero => intro i; exact i.elim0
  | succ k ih =>
    unfold findNonzero at h
    by_cases h0 : f 0 = 0
    · simp [h0] at h
      have hsub := ih h
      intro i
      cases i using Fin.cases with
      | zero => exact h0
      | succ j => exact hsub j
    · simp [h0] at h

/-- Constructive fraction-free integer Gaussian elimination:
    for ANY `R × K` integer matrix `M` with `R < K`, there exists a nonzero integer vector
    `c : Fin K → Int` in the right kernel (`∀ r, ∑_j c j * M r j = 0`). -/
theorem exists_nontrivial_z_combo_of_lt :
    ∀ {R K : Nat} (_hlt : R < K) (M : Fin R → Fin K → Int),
      ∃ c : Fin K → Int, (∃ j0 : Fin K, c j0 ≠ 0) ∧
        ∀ r : Fin R, finSum (fun j : Fin K => c j * M r j) = 0 := by
  intro R
  induction R with
  | zero =>
    intro K hlt M
    refine ⟨fun j => if j.val = 0 then 1 else 0, ?_, ?_⟩
    · refine ⟨⟨0, hlt⟩, ?_⟩
      simp
    · intro r
      exact r.elim0
  | succ R ih =>
    intro K hlt M
    cases hfind : findNonzero (fun j => M 0 j) with
    | none =>
      have hrow0 : ∀ j, M 0 j = 0 := findNonzero_none hfind
      have hlt' : R < K := Nat.lt_of_succ_lt hlt
      rcases ih hlt' (fun r j => M r.succ j) with ⟨c, ⟨j0, hj0⟩, hkill⟩
      refine ⟨c, ⟨j0, hj0⟩, ?_⟩
      intro r
      cases r using Fin.cases with
      | zero =>
        have hz : finSum (fun j => c j * M 0 j) = finSum (fun _ : Fin K => (0 : Int)) := by
          apply finSum_congr
          intro j
          rw [hrow0 j, Int.mul_zero]
        rw [hz, finSum_zero]
      | succ r' =>
        exact hkill r'
    | some p =>
      cases K with
      | zero => exact False.elim (Nat.not_lt_zero _ hlt)
      | succ K' =>
        have hp_ne : M 0 p ≠ 0 := findNonzero_some hfind
        let a : Int := M 0 p
        have hlt' : R < K' := Nat.lt_of_succ_lt_succ hlt
        let M' : Fin R → Fin K' → Int := fun r j =>
          a * M r.succ (skipIdx p j) - M r.succ p * M 0 (skipIdx p j)
        rcases ih hlt' M' with ⟨c', ⟨j0, hj0⟩, hkill'⟩
        let vp : Int := - finSum (fun j : Fin K' => c' j * M 0 (skipIdx p j))
        let c : Fin (K' + 1) → Int := insertAt p vp (fun j => a * c' j)
        refine ⟨c, ?_, ?_⟩
        · refine ⟨skipIdx p j0, ?_⟩
          show insertAt p vp (fun j => a * c' j) (skipIdx p j0) ≠ 0
          rw [insertAt_skipIdx]
          exact Int.mul_ne_zero hp_ne hj0
        · intro r
          rw [finSum_skipIdx_add p (fun q => c q * M r q)]
          have hc_p : c p = vp := insertAt_self p vp (fun j => a * c' j)
          have hc_skip : finSum (fun j : Fin K' => c (skipIdx p j) * M r (skipIdx p j)) =
              finSum (fun j : Fin K' => (a * c' j) * M r (skipIdx p j)) := by
            apply finSum_congr
            intro j
            show insertAt p vp (fun j => a * c' j) (skipIdx p j) * M r (skipIdx p j) = _
            rw [insertAt_skipIdx]
          rw [hc_p, hc_skip]
          cases r using Fin.cases with
          | zero =>
            have h1 : finSum (fun j : Fin K' => (a * c' j) * M 0 (skipIdx p j)) =
                a * finSum (fun j : Fin K' => c' j * M 0 (skipIdx p j)) := by
              rw [← finSum_mul_left]
              apply finSum_congr
              intro j
              rw [Int.mul_assoc]
            rw [h1]
            show (- finSum (fun j : Fin K' => c' j * M 0 (skipIdx p j))) * a +
                 a * finSum (fun j : Fin K' => c' j * M 0 (skipIdx p j)) = 0
            rw [Int.neg_mul, Int.mul_comm _ a]
            exact Int.add_left_neg _
          | succ r' =>
            have hk := hkill' r'
            have hexp : finSum (fun j : Fin K' => c' j * M' r' j) =
                finSum (fun j : Fin K' => (a * c' j) * M r'.succ (skipIdx p j)) -
                finSum (fun j : Fin K' => c' j * M 0 (skipIdx p j)) * M r'.succ p := by
              rw [← finSum_mul_right, ← finSum_sub]
              apply finSum_congr
              intro j
              show c' j * (a * M r'.succ (skipIdx p j) - M r'.succ p * M 0 (skipIdx p j)) =
                a * c' j * M r'.succ (skipIdx p j) - c' j * M 0 (skipIdx p j) * M r'.succ p
              rw [Int.mul_sub]
              have t1 : c' j * (a * M r'.succ (skipIdx p j)) =
                  a * c' j * M r'.succ (skipIdx p j) := by
                rw [← Int.mul_assoc, Int.mul_comm (c' j) a]
              have t2 : c' j * (M r'.succ p * M 0 (skipIdx p j)) =
                  c' j * M 0 (skipIdx p j) * M r'.succ p := by
                rw [Int.mul_comm (M r'.succ p) (M 0 (skipIdx p j)), ← Int.mul_assoc]
              rw [t1, t2]
            have hneg : vp * M r'.succ p =
                - (finSum (fun j : Fin K' => c' j * M 0 (skipIdx p j)) * M r'.succ p) := by
              show (- finSum (fun j : Fin K' => c' j * M 0 (skipIdx p j))) * M r'.succ p = _
              rw [Int.neg_mul]
            rw [hneg]
            have hsub0 : finSum (fun j : Fin K' => (a * c' j) * M r'.succ (skipIdx p j)) -
                finSum (fun j : Fin K' => c' j * M 0 (skipIdx p j)) * M r'.succ p = 0 :=
              hexp.symm.trans hk
            rw [Int.sub_eq_add_neg, Int.add_comm] at hsub0
            exact hsub0

/-! ### Part 2: General Bilinear Schemes & Flattening Rank Lower Bound -/

/-- General rank-`R` bilinear scheme over `Int` computing an `(m × n → p)` bilinear map. -/
structure BilinScheme (m n p R : Nat) where
  u : Fin R → Fin m → Int
  v : Fin R → Fin n → Int
  w : Fin R → Fin p → Int

/-- Evaluate a rank-`R` bilinear scheme `S` on integer input vectors `x : Fin m → Int`,
    `y : Fin n → Int` at output coordinate `out : Fin p`. -/
def evalScheme {m n p R : Nat} (S : BilinScheme m n p R)
    (x : Fin m → Int) (y : Fin n → Int) (out : Fin p) : Int :=
  finSum (fun r : Fin R =>
    S.w r out * (finSum (fun i : Fin m => S.u r i * x i) *
                 finSum (fun j : Fin n => S.v r j * y j)))

/-- Scale-invariant general flattening lower bound over `Int` (constructive, zero `Classical.choice`):
    If a rank-`R` bilinear scheme `S` computes `scale * T` (`scale ≠ 0`) on an input domain
    `(XPred, YPred)` over `K` output coordinates `outIdx : Fin K → Fin p` that are `Int`-linearly
    independent on `(XPred, YPred)`, then `K ≤ R`! -/
theorem bilin_rank_ge_of_scaled_indep_outputs
    {m n p R K : Nat}
    (S : BilinScheme m n p R)
    (T : (Fin m → Int) → (Fin n → Int) → Fin p → Int)
    (XPred : (Fin m → Int) → Prop)
    (YPred : (Fin n → Int) → Prop)
    (scale : Int) (hscale : scale ≠ 0)
    (outIdx : Fin K → Fin p)
    (hcomp : ∀ x y, XPred x → YPred y → ∀ k : Fin K,
      evalScheme S x y (outIdx k) = scale * T x y (outIdx k))
    (hindep : ∀ c : Fin K → Int,
      (∀ x y, XPred x → YPred y → finSum (fun k : Fin K => c k * T x y (outIdx k)) = 0) →
      ∀ k : Fin K, c k = 0) :
    K ≤ R := by
  rcases Nat.lt_or_ge R K with hlt | hle
  · exfalso
    rcases exists_nontrivial_z_combo_of_lt hlt (fun r k => S.w r (outIdx k)) with
      ⟨c, ⟨j0, hj0⟩, hkill⟩
    have hzero : ∀ x y, XPred x → YPred y →
        finSum (fun k : Fin K => c k * T x y (outIdx k)) = 0 := by
      intro x y hx hy
      have hmul : scale * finSum (fun k : Fin K => c k * T x y (outIdx k)) = 0 := by
        rw [← finSum_mul_left]
        have hstep1 : finSum (fun k : Fin K => scale * (c k * T x y (outIdx k))) =
            finSum (fun k : Fin K => c k * evalScheme S x y (outIdx k)) := by
          apply finSum_congr
          intro k
          rw [hcomp x y hx hy k, ← Int.mul_assoc, Int.mul_comm scale (c k), Int.mul_assoc]
        rw [hstep1]
        let prod : Fin R → Int := fun r =>
          finSum (fun i : Fin m => S.u r i * x i) *
          finSum (fun j : Fin n => S.v r j * y j)
        have hstep2 : finSum (fun k : Fin K => c k * evalScheme S x y (outIdx k)) =
            finSum (fun k : Fin K => finSum (fun r : Fin R => (c k * S.w r (outIdx k)) * prod r)) := by
          apply finSum_congr
          intro k
          unfold evalScheme
          rw [← finSum_mul_left]
          apply finSum_congr
          intro r
          exact (Int.mul_assoc (c k) (S.w r (outIdx k)) (prod r)).symm
        rw [hstep2, finSum_comm]
        have hstep3 : finSum (fun r : Fin R => finSum (fun k : Fin K => (c k * S.w r (outIdx k)) * prod r)) =
            finSum (fun _ : Fin R => (0 : Int)) := by
          apply finSum_congr
          intro r
          rw [finSum_mul_right, hkill r, Int.zero_mul]
        rw [hstep3, finSum_zero]
      rcases Int.mul_eq_zero.mp hmul with hs0 | ht0
      · exact False.elim (hscale hs0)
      · exact ht0
    exact hj0 (hindep c hzero j0)
  · exact hle

/-- General Bilinear-Rank Flattening Lower Bound (`scale = 1`, unrestricted inputs):
    If `K` outputs of bilinear map `T` are `Int`-linearly independent, then NO rank `< K`
    integer bilinear scheme can compute `T` (`K ≤ R`). -/
theorem bilin_rank_ge_of_indep_outputs
    {m n p R K : Nat}
    (S : BilinScheme m n p R)
    (T : (Fin m → Int) → (Fin n → Int) → Fin p → Int)
    (outIdx : Fin K → Fin p)
    (hcomp : ∀ x y out, evalScheme S x y out = T x y out)
    (hindep : ∀ c : Fin K → Int,
      (∀ x y, finSum (fun k : Fin K => c k * T x y (outIdx k)) = 0) →
      ∀ k : Fin K, c k = 0) :
    K ≤ R :=
  bilin_rank_ge_of_scaled_indep_outputs S T (fun _ => True) (fun _ => True)
    1 (by decide) outIdx
    (fun x y _ _ k => by rw [hcomp x y (outIdx k), Int.one_mul])
    (fun c hc => hindep c (fun x y => hc x y trivial trivial))

/-! ### Part 3: Concrete Constructive Lower Bound `skew3_int_rank_ge_9` -/

/-- Exact `3×3` skew-symmetric matrix product `K(a) @ K(b)` as a `3 × 3 → 9` bilinear map over `Int`,
    where `K(a) = [[0, a₀, a₁], [-a₀, 0, a₂], [-a₁, -a₂, 0]]`. -/
def skew3Mul (a b : Fin 3 → Int) : Fin 9 → Int
  | ⟨0, _⟩ => -(a 0 * b 0) - a 1 * b 1
  | ⟨1, _⟩ => -(a 1 * b 2)
  | ⟨2, _⟩ => a 0 * b 2
  | ⟨3, _⟩ => a 2 * b 1
  | ⟨4, _⟩ => -(a 0 * b 0) - a 2 * b 2
  | ⟨5, _⟩ => -(a 0 * b 1)
  | ⟨6, _⟩ => -(a 2 * b 0)
  | ⟨7, _⟩ => a 1 * b 0
  | ⟨8, _⟩ => -(a 1 * b 1) - a 2 * b 2

/-- Standard basis vector `e_idx : Fin d → Int`. -/
def stdBasis {d : Nat} (idx : Fin d) (j : Fin d) : Int :=
  if j = idx then 1 else 0

private theorem finSum_fin9 (f : Fin 9 → Int) :
    finSum f = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 := by
  show f 0 + (f 1 + (f 2 + (f 3 + (f 4 + (f 5 + (f 6 + (f 7 + (f 8 + 0)))))))) = _
  omega

/-- Constructive proof that all 9 outputs of `Skew3 × Skew3` are `Int`-linearly independent. -/
theorem skew3Mul_outputs_indep (c : Fin 9 → Int)
    (h : ∀ a b, finSum (fun k : Fin 9 => c k * skew3Mul a b k) = 0) :
    ∀ k : Fin 9, c k = 0 := by
  have h00 := h (stdBasis 0) (stdBasis 0)
  have h01 := h (stdBasis 0) (stdBasis 1)
  have h02 := h (stdBasis 0) (stdBasis 2)
  have h10 := h (stdBasis 1) (stdBasis 0)
  have h11 := h (stdBasis 1) (stdBasis 1)
  have h12 := h (stdBasis 1) (stdBasis 2)
  have h20 := h (stdBasis 2) (stdBasis 0)
  have h21 := h (stdBasis 2) (stdBasis 1)
  have h22 := h (stdBasis 2) (stdBasis 2)
  rw [finSum_fin9] at h00 h01 h02 h10 h11 h12 h20 h21 h22
  simp [skew3Mul, stdBasis] at h00 h01 h02 h10 h11 h12 h20 h21 h22
  intro k
  match k with
  | ⟨0, _⟩ => change c 0 = 0; omega
  | ⟨1, _⟩ => change c 1 = 0; omega
  | ⟨2, _⟩ => change c 2 = 0; omega
  | ⟨3, _⟩ => change c 3 = 0; omega
  | ⟨4, _⟩ => change c 4 = 0; omega
  | ⟨5, _⟩ => change c 5 = 0; omega
  | ⟨6, _⟩ => change c 6 = 0; omega
  | ⟨7, _⟩ => change c 7 = 0; omega
  | ⟨8, _⟩ => change c 8 = 0; omega

/-- Concrete Constructive Lower Bound (`Skew3 × Skew3`):
    NO integer bilinear scheme of rank `R ≤ 8` can compute `Skew3 × Skew3` (`9 ≤ R`).
    Combined with Wave 16 (`H-179`) / Wave 20's rank-9 witness, this proves `R_Z(Skew3) = 9`! -/
theorem skew3_int_rank_ge_9 {R : Nat} (S : BilinScheme 3 3 9 R)
    (h : ∀ a b out, evalScheme S a b out = skew3Mul a b out) :
    9 ≤ R :=
  bilin_rank_ge_of_indep_outputs S skew3Mul id h skew3Mul_outputs_indep

/-! ### Part 4: Constructive Substitution-Method Lemmas & `bini_int_rank_ge_6`, `ut3_int_rank_ge_10` -/

/-- Exact fraction-free integer substitution vector replacing coordinate `i0` with
    `- ∑_{q ≠ i0} u0 q * x q` and scaling every other coordinate `j ≠ i0` by `u0 i0`. -/
def subVec {m : Nat} (i0 : Fin m) (u0 : Fin m → Int) (x : Fin m → Int) (j : Fin m) : Int :=
  if j = i0 then
    - finSum (fun q : Fin m => if q = i0 then 0 else u0 q * x q)
  else
    u0 i0 * x j

theorem subVec_ne {m : Nat} (i0 : Fin m) (u0 : Fin m → Int) (x : Fin m → Int)
    {j : Fin m} (hj : j ≠ i0) :
    subVec i0 u0 x j = u0 i0 * x j := by
  unfold subVec
  simp [hj]

private theorem finSum_ite_eq {m : Nat} (i0 : Fin m) (a : Int) (g : Fin m → Int) :
    finSum (fun j : Fin m => if j = i0 then a else g j) =
    a + finSum (fun j : Fin m => if j = i0 then 0 else g j) := by
  induction m with
  | zero => exact i0.elim0
  | succ m ih =>
    cases i0 using Fin.cases with
    | zero =>
      simp only [finSum, ↓reduceIte]
      have htail : finSum (fun j : Fin m => if j.succ = (0 : Fin (m + 1)) then a else g j.succ) =
          finSum (fun j : Fin m => if j.succ = (0 : Fin (m + 1)) then 0 else g j.succ) := by
        apply finSum_congr
        intro j
        have hne : j.succ ≠ (0 : Fin (m + 1)) := Fin.succ_ne_zero j
        simp [hne]
      omega
    | succ q =>
      simp only [finSum]
      have h0 : (0 : Fin (m + 1)) ≠ q.succ := (Fin.succ_ne_zero q).symm
      simp only [h0, ↓reduceIte]
      have hsub := ih q (fun j => g j.succ)
      have hcongr1 : finSum (fun j : Fin m => if j.succ = q.succ then a else g j.succ) =
          finSum (fun j : Fin m => if j = q then a else g j.succ) := by
        apply finSum_congr
        intro j
        by_cases hj : j = q
        · subst hj; simp
        · have hne : j.succ ≠ q.succ := fun h => hj (Fin.succ_inj.mp h)
          simp [hj, hne]
      have hcongr2 : finSum (fun j : Fin m => if j.succ = q.succ then 0 else g j.succ) =
          finSum (fun j : Fin m => if j = q then 0 else g j.succ) := by
        apply finSum_congr
        intro j
        by_cases hj : j = q
        · subst hj; simp
        · have hne : j.succ ≠ q.succ := fun h => hj (Fin.succ_inj.mp h)
          simp [hj, hne]
      rw [hcongr1, hcongr2, hsub]
      omega

/-- Exact annihilation: `u0 · subVec i0 u0 x = 0` identically for all `x`. -/
theorem dot_subVec_kill {m : Nat} (i0 : Fin m) (u0 x : Fin m → Int) :
    finSum (fun j : Fin m => u0 j * subVec i0 u0 x j) = 0 := by
  let rest : Int := finSum (fun q : Fin m => if q = i0 then 0 else u0 q * x q)
  have hrew : finSum (fun j : Fin m => u0 j * subVec i0 u0 x j) =
      finSum (fun j : Fin m => if j = i0 then u0 i0 * (-rest) else u0 j * (u0 i0 * x j)) := by
    apply finSum_congr
    intro j
    unfold subVec
    by_cases hj : j = i0
    · subst hj; simp [rest]
    · simp [hj]
  rw [hrew, finSum_ite_eq]
  have h2 : finSum (fun j : Fin m => if j = i0 then (0 : Int) else u0 j * (u0 i0 * x j)) =
      u0 i0 * rest := by
    rw [← finSum_mul_left]
    apply finSum_congr
    intro j
    by_cases hj : j = i0
    · simp [hj]
    · simp only [hj, ↓reduceIte]
      rw [← Int.mul_assoc, Int.mul_comm (u0 j) (u0 i0), Int.mul_assoc]
  rw [h2, Int.mul_neg]
  omega

/-- Exact linear-form pushforward through `subVec`:
    `ur · subVec i0 u0 x = ∑_j (if j = i0 then 0 else u0 i0 * ur j - ur i0 * u0 j) * x j`. -/
theorem dot_subVec_push {m : Nat} (i0 : Fin m) (u0 ur x : Fin m → Int) :
    finSum (fun j : Fin m => ur j * subVec i0 u0 x j) =
    finSum (fun j : Fin m => (if j = i0 then 0 else u0 i0 * ur j - ur i0 * u0 j) * x j) := by
  let rest : Int := finSum (fun q : Fin m => if q = i0 then 0 else u0 q * x q)
  have hrew : finSum (fun j : Fin m => ur j * subVec i0 u0 x j) =
      finSum (fun j : Fin m => if j = i0 then ur i0 * (-rest) else ur j * (u0 i0 * x j)) := by
    apply finSum_congr
    intro j
    unfold subVec
    by_cases hj : j = i0
    · subst hj; simp [rest]
    · simp [hj]
  rw [hrew, finSum_ite_eq]
  have hpart1 : ur i0 * (-rest) =
      - finSum (fun j : Fin m => if j = i0 then (0 : Int) else (ur i0 * u0 j) * x j) := by
    rw [Int.mul_neg]
    have hmul : ur i0 * rest =
        finSum (fun j : Fin m => if j = i0 then (0 : Int) else (ur i0 * u0 j) * x j) := by
      rw [← finSum_mul_left]
      apply finSum_congr
      intro j
      by_cases hj : j = i0
      · simp [hj]
      · simp only [hj, ↓reduceIte, Int.mul_assoc]
    rw [hmul]
  have hpart2 : finSum (fun j : Fin m => if j = i0 then (0 : Int) else ur j * (u0 i0 * x j)) =
      finSum (fun j : Fin m => if j = i0 then (0 : Int) else (u0 i0 * ur j) * x j) := by
    apply finSum_congr
    intro j
    by_cases hj : j = i0
    · simp [hj]
    · simp only [hj, ↓reduceIte]
      rw [← Int.mul_assoc, Int.mul_comm (ur j) (u0 i0)]
  rw [hpart1, hpart2]
  have hcomb : - finSum (fun j : Fin m => if j = i0 then (0 : Int) else (ur i0 * u0 j) * x j) +
      finSum (fun j : Fin m => if j = i0 then (0 : Int) else (u0 i0 * ur j) * x j) =
      finSum (fun j : Fin m =>
        (if j = i0 then (0 : Int) else (u0 i0 * ur j) * x j) -
        (if j = i0 then (0 : Int) else (ur i0 * u0 j) * x j)) := by
    rw [finSum_sub]
    omega
  rw [hcomb]
  apply finSum_congr
  intro j
  by_cases hj : j = i0
  · simp [hj]
  · simp only [hj, ↓reduceIte, Int.sub_mul]

/-- Constructive Mode-0 Substitution-Step Lemma (`substitution_kills_one_term`):
    If coordinate `i0` has a nonzero output witness under `S` (so `S` cannot vanish on `i0`),
    then `R = R' + 1` and specializing `x ↦ subVec i0 u0 x` kills at least 1 product term,
    producing an exact rank-`R'` scheme `S'` with nonzero scale `d = u0 i0 ≠ 0`. -/
theorem substitution_kills_one_term
    {m n p R : Nat} (S : BilinScheme m n p R) (i0 : Fin m)
    (h_active : ∃ x y out, evalScheme S x y out ≠ 0 ∧ ∀ j, j ≠ i0 → x j = 0) :
    ∃ (R' : Nat) (_hR : R = R' + 1) (d : Int) (_hd : d ≠ 0)
      (u0 : Fin m → Int) (_hu0 : u0 i0 = d) (S' : BilinScheme m n p R'),
      ∀ x y out, evalScheme S' x y out = evalScheme S (subVec i0 u0 x) y out := by
  cases hfind : findNonzero (fun r : Fin R => S.u r i0) with
  | none =>
    exfalso
    have hall0 : ∀ r, S.u r i0 = 0 := findNonzero_none hfind
    rcases h_active with ⟨x, y, out, hne, hx0⟩
    apply hne
    unfold evalScheme
    have hz : finSum (fun r : Fin R =>
        S.w r out * (finSum (fun i : Fin m => S.u r i * x i) *
                     finSum (fun j : Fin n => S.v r j * y j))) =
        finSum (fun _ : Fin R => (0 : Int)) := by
      apply finSum_congr
      intro r
      have hu : finSum (fun i : Fin m => S.u r i * x i) = 0 := by
        have h0 : finSum (fun i : Fin m => S.u r i * x i) =
            finSum (fun _ : Fin m => (0 : Int)) := by
          apply finSum_congr
          intro i
          by_cases hi : i = i0
          · subst hi; rw [hall0 r, Int.zero_mul]
          · rw [hx0 i hi, Int.mul_zero]
        rw [h0, finSum_zero]
      rw [hu, Int.zero_mul, Int.mul_zero]
    rw [hz, finSum_zero]
  | some r0 =>
    cases R with
    | zero => exact r0.elim0
    | succ R' =>
      have hd : S.u r0 i0 ≠ 0 := findNonzero_some (f := fun r : Fin (R' + 1) => S.u r i0) hfind
      let S' : BilinScheme m n p R' := {
        u := fun r j => if j = i0 then 0 else S.u r0 i0 * S.u (skipIdx r0 r) j - S.u (skipIdx r0 r) i0 * S.u r0 j
        v := fun r j => S.v (skipIdx r0 r) j
        w := fun r out => S.w (skipIdx r0 r) out
      }
      refine ⟨R', rfl, S.u r0 i0, hd, S.u r0, rfl, S', ?_⟩
      intro x y out
      unfold evalScheme
      rw [finSum_skipIdx_add r0]
      have hkill0 : S.w r0 out *
          (finSum (fun i : Fin m => S.u r0 i * subVec i0 (S.u r0) x i) *
           finSum (fun j : Fin n => S.v r0 j * y j)) = 0 := by
        rw [dot_subVec_kill, Int.zero_mul, Int.mul_zero]
      rw [hkill0, Int.zero_add]
      apply finSum_congr
      intro r
      dsimp [S']
      rw [dot_subVec_push]

/-- Exact Mode-0/Mode-1 transpose symmetry of bilinear schemes (`(U, V, W) ↦ (V, U, W)`). -/
def BilinScheme.swapUV {m n p R : Nat} (S : BilinScheme m n p R) : BilinScheme n m p R :=
  { u := S.v, v := S.u, w := S.w }

theorem evalScheme_swapUV {m n p R : Nat} (S : BilinScheme m n p R)
    (x : Fin m → Int) (y : Fin n → Int) (out : Fin p) :
    evalScheme S.swapUV y x out = evalScheme S x y out := by
  unfold evalScheme BilinScheme.swapUV
  apply finSum_congr
  intro r
  rw [Int.mul_comm (finSum (fun i : Fin n => S.v r i * y i))]

/-- Constructive Mode-1 Substitution-Step Lemma (`substitution_kills_one_term_v`):
    Symmetric corollary via `BilinScheme.swapUV`. -/
theorem substitution_kills_one_term_v
    {m n p R : Nat} (S : BilinScheme m n p R) (j0 : Fin n)
    (h_active : ∃ x y out, evalScheme S x y out ≠ 0 ∧ ∀ j, j ≠ j0 → y j = 0) :
    ∃ (R' : Nat) (_hR : R = R' + 1) (d : Int) (_hd : d ≠ 0)
      (v0 : Fin n → Int) (_hv0 : v0 j0 = d) (S' : BilinScheme m n p R'),
      ∀ x y out, evalScheme S' x y out = evalScheme S x (subVec j0 v0 y) out := by
  have hact' : ∃ y x out, evalScheme S.swapUV y x out ≠ 0 ∧ ∀ j, j ≠ j0 → y j = 0 := by
    rcases h_active with ⟨x, y, out, hne, hy0⟩
    exact ⟨y, x, out, by rw [evalScheme_swapUV]; exact hne, hy0⟩
  rcases substitution_kills_one_term S.swapUV j0 hact' with
    ⟨R', hR, d, hd, v0, hv0, S'sw, hev⟩
  refine ⟨R', hR, d, hd, v0, hv0, S'sw.swapUV, ?_⟩
  intro x y out
  rw [evalScheme_swapUV, hev y x out, evalScheme_swapUV]

/-- Exact cyclic trilinear rotation `(U, V, W) ↦ (W, U, V)` preserving rank `R`. -/
def BilinScheme.rotate {m n p R : Nat} (S : BilinScheme m n p R) : BilinScheme p m n R :=
  { u := S.w, v := S.u, w := S.v }

/-- Exact trilinear equivalence between `S` and `S.rotate`! -/
theorem evalScheme_rotate_eq {m n p R : Nat} (S : BilinScheme m n p R)
    (z : Fin p → Int) (x : Fin m → Int) (j : Fin n) :
    evalScheme S.rotate z x j =
    finSum (fun out : Fin p => z out * evalScheme S x (stdBasis j) out) := by
  unfold evalScheme BilinScheme.rotate
  have h1 : finSum (fun out : Fin p => z out *
      finSum (fun r : Fin R => S.w r out *
        (finSum (fun i : Fin m => S.u r i * x i) *
         finSum (fun q : Fin n => S.v r q * stdBasis j q)))) =
      finSum (fun r : Fin R =>
        finSum (fun out : Fin p =>
          z out * (S.w r out *
            (finSum (fun i : Fin m => S.u r i * x i) *
             finSum (fun q : Fin n => S.v r q * stdBasis j q))))) := by
    rw [← finSum_comm]
    apply finSum_congr
    intro out
    rw [finSum_mul_left]
  rw [h1]
  apply finSum_congr
  intro r
  have hstd : finSum (fun q : Fin n => S.v r q * stdBasis j q) = S.v r j := by
    have hrew : finSum (fun q : Fin n => S.v r q * stdBasis j q) =
        finSum (fun q : Fin n => if q = j then S.v r j else 0) := by
      apply finSum_congr
      intro q
      unfold stdBasis
      by_cases hq : q = j
      · subst hq; simp
      · simp [hq]
    rw [hrew, finSum_ite_eq]
    have hz : finSum (fun q : Fin n => if q = j then (0 : Int) else (0 : Int)) = 0 := by
      have : finSum (fun q : Fin n => if q = j then (0 : Int) else (0 : Int)) =
          finSum (fun _ : Fin n => (0 : Int)) := by
        apply finSum_congr; intro q; split <;> rfl
      rw [this, finSum_zero]
    rw [hz, Int.add_zero]
  rw [hstd]
  have hpull : finSum (fun out : Fin p =>
      z out * (S.w r out * (finSum (fun i : Fin m => S.u r i * x i) * S.v r j))) =
      finSum (fun out : Fin p => (S.w r out * z out) *
        (S.v r j * finSum (fun i : Fin m => S.u r i * x i))) := by
    apply finSum_congr
    intro out
    have hm1 : finSum (fun i : Fin m => S.u r i * x i) * S.v r j =
        S.v r j * finSum (fun i : Fin m => S.u r i * x i) := Int.mul_comm _ _
    rw [hm1, ← Int.mul_assoc, Int.mul_comm (z out) (S.w r out)]
  rw [hpull, finSum_mul_right]
  let Wz := finSum (fun out : Fin p => S.w r out * z out)
  let Ux := finSum (fun i : Fin m => S.u r i * x i)
  show S.v r j * (Wz * Ux) = Wz * (S.v r j * Ux)
  rw [← Int.mul_assoc, Int.mul_comm (S.v r j) Wz, Int.mul_assoc]

/-! #### Application 1: Constructive Proof `bini_int_rank_ge_6` (`R_Z(Bini) ≥ 6 > 5 = border rank`) -/

/-- Bini's `3×4×4` partial `2×2` matrix multiplication tensor (`A = [[a0, 0], [a1, a2]]`, `B = [[b0, b1], [b2, b3]]`):
    `c0 = a0*b0`, `c1 = a0*b1`, `c2 = a1*b0 + a2*b2`, `c3 = a1*b1 + a2*b3`. -/
def biniMul (a : Fin 3 → Int) (b : Fin 4 → Int) : Fin 4 → Int
  | ⟨0, _⟩ => a 0 * b 0
  | ⟨1, _⟩ => a 0 * b 1
  | ⟨2, _⟩ => a 1 * b 0 + a 2 * b 2
  | ⟨3, _⟩ => a 1 * b 1 + a 2 * b 3

/-- Rotated Bini tensor `biniRot z a j = ∑_out z out * biniMul a (stdBasis j) out`. -/
def biniRot (z : Fin 4 → Int) (a : Fin 3 → Int) : Fin 4 → Int
  | ⟨0, _⟩ => z 0 * a 0 + z 2 * a 1
  | ⟨1, _⟩ => z 1 * a 0 + z 3 * a 1
  | ⟨2, _⟩ => z 2 * a 2
  | ⟨3, _⟩ => z 3 * a 2

private theorem biniRot_eq_sum (z : Fin 4 → Int) (a : Fin 3 → Int) (j : Fin 4) :
    finSum (fun out : Fin 4 => z out * biniMul a (stdBasis j) out) = biniRot z a j := by
  match j with
  | ⟨0, _⟩ => simp [finSum, Fin.succ, biniMul, biniRot, stdBasis]
  | ⟨1, _⟩ => simp [finSum, Fin.succ, biniMul, biniRot, stdBasis]
  | ⟨2, _⟩ => simp [finSum, Fin.succ, biniMul, biniRot, stdBasis]
  | ⟨3, _⟩ => simp [finSum, Fin.succ, biniMul, biniRot, stdBasis]

/-- Concrete Constructive Lower Bound (`Bini 3×4×4` partial `2×2` matmul):
    NO integer bilinear scheme of rank `R ≤ 5` can compute `biniMul` (`6 ≤ R`).
    Combined with Bini's rank-5 border witness (Wave 21 / Wave 25), this constructively
    certifies strict exact-rank separation `R_Z(Bini) ≥ 6 > 5 = border rank`! -/
theorem bini_int_rank_ge_6 {R : Nat} (S : BilinScheme 3 4 4 R)
    (h : ∀ a b out, evalScheme S a b out = biniMul a b out) :
    6 ≤ R := by
  -- Rotate S : BilinScheme 3 4 4 R to S0 : BilinScheme 4 3 4 R computing biniRot!
  let S0 : BilinScheme 4 3 4 R := S.rotate
  have hS0 : ∀ z a j, evalScheme S0 z a j = biniRot z a j := by
    intro z a j
    show evalScheme S.rotate z a j = biniRot z a j
    rw [evalScheme_rotate_eq]
    have hcongr : finSum (fun out : Fin 4 => z out * evalScheme S a (stdBasis j) out) =
        finSum (fun out : Fin 4 => z out * biniMul a (stdBasis j) out) := by
      apply finSum_congr; intro out; rw [h]
    rw [hcongr, biniRot_eq_sum]
  -- Step 1: Kill z 0 (active at z = e0, a = e0, j = 0 -> biniRot = 1)
  have hact1 : ∃ z a j, evalScheme S0 z a j ≠ 0 ∧ ∀ q, q ≠ (0 : Fin 4) → z q = 0 := by
    refine ⟨stdBasis 0, stdBasis 0, 0, ?_, ?_⟩
    · rw [hS0]; decide
    · intro q hq; unfold stdBasis; simp [hq]
  rcases substitution_kills_one_term S0 0 hact1 with
    ⟨R1, hR1, d1, hd1, u1, hu1, S1, hS1⟩
  -- Step 2: Kill z 1 in S1 (active at z = e1, a = e0, j = 1 -> biniRot = d1 * 1 ≠ 0)
  have hact2 : ∃ z a j, evalScheme S1 z a j ≠ 0 ∧ ∀ q, q ≠ (1 : Fin 4) → z q = 0 := by
    refine ⟨stdBasis 1, stdBasis 0, 1, ?_, ?_⟩
    · rw [hS1, hS0]
      have h1 : subVec 0 u1 (stdBasis 1) 1 = d1 := by
        rw [subVec_ne 0 u1 (stdBasis 1) (by decide), hu1]; simp [stdBasis]
      have h3 : subVec 0 u1 (stdBasis 1) 3 = 0 := by
        rw [subVec_ne 0 u1 (stdBasis 1) (by decide)]; simp [stdBasis]
      simp [biniRot, stdBasis, h1, h3]
      exact hd1
    · intro q hq; unfold stdBasis; simp [hq]
  rcases substitution_kills_one_term S1 1 hact2 with
    ⟨R2, hR2, d2, hd2, u2, hu2, S2, hS2⟩
  -- Step 3: Restrict to a 0 = 0 (so z 0, z 1 never appear!) -> S2 computes (d1*d2)*biniRot on all 4 outputs!
  have hd12 : d1 * d2 ≠ 0 := Int.mul_ne_zero hd1 hd2
  have hS2_comp : ∀ z a, True → a 0 = 0 → ∀ j : Fin 4,
      evalScheme S2 z a j = (d1 * d2) * biniRot z a j := by
    intro z a _ ha0 j
    rw [hS2, hS1, hS0]
    have hz2 : subVec 0 u1 (subVec 1 u2 z) 2 = d1 * d2 * z 2 := by
      rw [subVec_ne 0 u1 _ (by decide), subVec_ne 1 u2 _ (by decide), hu1, hu2, Int.mul_assoc]
    have hz3 : subVec 0 u1 (subVec 1 u2 z) 3 = d1 * d2 * z 3 := by
      rw [subVec_ne 0 u1 _ (by decide), subVec_ne 1 u2 _ (by decide), hu1, hu2, Int.mul_assoc]
    match j with
    | ⟨0, _⟩ => simp only [biniRot, ha0, hz2]; rw [Int.mul_zero, Int.zero_add, Int.mul_zero, Int.zero_add, Int.mul_assoc]
    | ⟨1, _⟩ => simp only [biniRot, ha0, hz3]; rw [Int.mul_zero, Int.zero_add, Int.mul_zero, Int.zero_add, Int.mul_assoc]
    | ⟨2, _⟩ => simp only [biniRot, hz2]; rw [Int.mul_assoc]
    | ⟨3, _⟩ => simp only [biniRot, hz3]; rw [Int.mul_assoc]
  -- 4 outputs of biniRot on {a | a 0 = 0} are Int-linearly independent (via z ∈ {e2, e3}, a ∈ {e1, e2})!
  have hindep : ∀ c : Fin 4 → Int,
      (∀ z a, True → a 0 = 0 → finSum (fun j : Fin 4 => c j * biniRot z a j) = 0) →
      ∀ j : Fin 4, c j = 0 := by
    intro c hc
    have h21 := hc (stdBasis 2) (stdBasis 1) trivial (by decide)
    have h31 := hc (stdBasis 3) (stdBasis 1) trivial (by decide)
    have h22 := hc (stdBasis 2) (stdBasis 2) trivial (by decide)
    have h32 := hc (stdBasis 3) (stdBasis 2) trivial (by decide)
    simp [finSum, Fin.succ, biniRot, stdBasis] at h21 h31 h22 h32
    intro j
    match j with
    | ⟨0, _⟩ => exact h21
    | ⟨1, _⟩ => exact h31
    | ⟨2, _⟩ => exact h22
    | ⟨3, _⟩ => exact h32
  have hge4 : 4 ≤ R2 :=
    bilin_rank_ge_of_scaled_indep_outputs S2 biniRot (fun _ => True) (fun a => a 0 = 0)
      (d1 * d2) hd12 id hS2_comp hindep
  omega

/-! #### Application 2: Constructive Proof `ut3_int_rank_ge_10` (`R_Z(UT3) ≥ 10 = schoolbook`) -/

/-- Exact `UT3 × UT3` (`3×3` upper-triangular matrix multiplication) as a `6 × 6 → 6` bilinear map.
    Basis ordering: `0=(0,0), 1=(0,1), 2=(0,2), 3=(1,1), 4=(1,2), 5=(2,2)`. -/
def ut3Mul (a b : Fin 6 → Int) : Fin 6 → Int
  | ⟨0, _⟩ => a 0 * b 0
  | ⟨1, _⟩ => a 0 * b 1 + a 1 * b 3
  | ⟨2, _⟩ => a 0 * b 2 + a 1 * b 4 + a 2 * b 5
  | ⟨3, _⟩ => a 3 * b 3
  | ⟨4, _⟩ => a 3 * b 4 + a 4 * b 5
  | ⟨5, _⟩ => a 5 * b 5

/-- Concrete Constructive Lower Bound (`UT3 × UT3`):
    NO integer bilinear scheme of rank `R ≤ 9` can compute `UT3 × UT3` (`10 ≤ R`),
    proved via the exact 6-step constructive substitution chain (`b00, b01, b02` killing 3 terms
    + `a02, a12, a22` killing 3 terms) leaving `<2, 1, 2>` with 4 independent outputs (`3 + 3 + 4 = 10`). -/
theorem ut3_int_rank_ge_10 {R : Nat} (S : BilinScheme 6 6 6 R)
    (h : ∀ a b out, evalScheme S a b out = ut3Mul a b out) :
    10 ≤ R := by
  -- Step 1: Kill b0 (b00) via (e0, e0, c0)
  have ha1 : ∃ a b out, evalScheme S a b out ≠ 0 ∧ ∀ j, j ≠ (0 : Fin 6) → b j = 0 := by
    refine ⟨stdBasis 0, stdBasis 0, 0, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [h]; decide
  rcases substitution_kills_one_term_v S 0 ha1 with ⟨R1, hR1, d1, hd1, v1, hv1, S1, hS1⟩
  -- Step 2: Kill b1 (b01) via (e0, e1, c1)
  have ha2 : ∃ a b out, evalScheme S1 a b out ≠ 0 ∧ ∀ j, j ≠ (1 : Fin 6) → b j = 0 := by
    refine ⟨stdBasis 0, stdBasis 1, 1, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS1, h]
    have hb1 : subVec 0 v1 (stdBasis 1) 1 = d1 := by
      rw [subVec_ne 0 v1 _ (by decide), hv1]; simp [stdBasis]
    simp [ut3Mul, stdBasis, hb1]
    exact hd1
  rcases substitution_kills_one_term_v S1 1 ha2 with ⟨R2, hR2, d2, hd2, v2, hv2, S2, hS2⟩
  -- Step 3: Kill b2 (b02) via (e0, e2, c2)
  have ha3 : ∃ a b out, evalScheme S2 a b out ≠ 0 ∧ ∀ j, j ≠ (2 : Fin 6) → b j = 0 := by
    refine ⟨stdBasis 0, stdBasis 2, 2, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS2, hS1, h]
    have hb2 : subVec 0 v1 (subVec 1 v2 (stdBasis 2)) 2 = d1 * d2 := by
      rw [subVec_ne 0 v1 _ (by decide), subVec_ne 1 v2 _ (by decide), hv1, hv2]
      simp [stdBasis]
    simp [ut3Mul, stdBasis, hb2]
    exact ⟨hd1, hd2⟩
  rcases substitution_kills_one_term_v S2 2 ha3 with ⟨R3, hR3, d3, hd3, v3, hv3, S3, hS3⟩
  -- Helper: On {a | a 0 = 0}, S3 computes (d1*d2*d3) * ut3Mul a b on ALL outputs!
  let cB : Int := d1 * d2 * d3
  have hcB : cB ≠ 0 := Int.mul_ne_zero (Int.mul_ne_zero hd1 hd2) hd3
  have hS3_eq : ∀ a b out, a 0 = 0 → evalScheme S3 a b out = cB * ut3Mul a b out := by
    intro a b out ha0
    rw [hS3, hS2, hS1, h]
    have hb3 : subVec 0 v1 (subVec 1 v2 (subVec 2 v3 b)) 3 = cB * b 3 := by
      rw [subVec_ne 0 v1 _ (by decide), subVec_ne 1 v2 _ (by decide), subVec_ne 2 v3 _ (by decide),
          hv1, hv2, hv3]
      simp only [cB, Int.mul_assoc]
    have hb4 : subVec 0 v1 (subVec 1 v2 (subVec 2 v3 b)) 4 = cB * b 4 := by
      rw [subVec_ne 0 v1 _ (by decide), subVec_ne 1 v2 _ (by decide), subVec_ne 2 v3 _ (by decide),
          hv1, hv2, hv3]
      simp only [cB, Int.mul_assoc]
    have hb5 : subVec 0 v1 (subVec 1 v2 (subVec 2 v3 b)) 5 = cB * b 5 := by
      rw [subVec_ne 0 v1 _ (by decide), subVec_ne 1 v2 _ (by decide), subVec_ne 2 v3 _ (by decide),
          hv1, hv2, hv3]
      simp only [cB, Int.mul_assoc]
    match out with
    | ⟨0, _⟩ => simp only [ut3Mul, ha0, Int.zero_mul, Int.mul_zero]
    | ⟨1, _⟩ => simp only [ut3Mul, ha0, hb3, Int.zero_mul, Int.zero_add]; rw [← Int.mul_assoc, Int.mul_comm (a 1) cB, Int.mul_assoc]
    | ⟨2, _⟩ =>
      simp only [ut3Mul, ha0, hb4, hb5, Int.zero_mul, Int.zero_add, Int.mul_add]
      have t1 : a 1 * (cB * b 4) = cB * (a 1 * b 4) := by rw [← Int.mul_assoc, Int.mul_comm (a 1) cB, Int.mul_assoc]
      have t2 : a 2 * (cB * b 5) = cB * (a 2 * b 5) := by rw [← Int.mul_assoc, Int.mul_comm (a 2) cB, Int.mul_assoc]
      omega
    | ⟨3, _⟩ => simp only [ut3Mul, hb3]; rw [← Int.mul_assoc, Int.mul_comm (a 3) cB, Int.mul_assoc]
    | ⟨4, _⟩ =>
      simp only [ut3Mul, hb4, hb5, Int.mul_add]
      have t1 : a 3 * (cB * b 4) = cB * (a 3 * b 4) := by rw [← Int.mul_assoc, Int.mul_comm (a 3) cB, Int.mul_assoc]
      have t2 : a 4 * (cB * b 5) = cB * (a 4 * b 5) := by rw [← Int.mul_assoc, Int.mul_comm (a 4) cB, Int.mul_assoc]
      omega
    | ⟨5, _⟩ => simp only [ut3Mul, hb5]; rw [← Int.mul_assoc, Int.mul_comm (a 5) cB, Int.mul_assoc]
  -- Step 4: Kill a2 (a02) in S3 via (e2, e5, c2) (note e2 has a 0 = 0!)
  have ha4 : ∃ a b out, evalScheme S3 a b out ≠ 0 ∧ ∀ j, j ≠ (2 : Fin 6) → a j = 0 := by
    refine ⟨stdBasis 2, stdBasis 5, 2, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS3_eq _ _ _ (by decide)]
    simp [ut3Mul, stdBasis]
    exact hcB
  rcases substitution_kills_one_term S3 2 ha4 with ⟨R4, hR4, d4, hd4, u4, hu4, S4, hS4⟩
  -- Step 5: Kill a4 (a12) in S4 via (e4, e5, c4) (note subVec 2 u4 (stdBasis 4) has coord 0 = 0!)
  have ha5 : ∃ a b out, evalScheme S4 a b out ≠ 0 ∧ ∀ j, j ≠ (4 : Fin 6) → a j = 0 := by
    refine ⟨stdBasis 4, stdBasis 5, 4, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS4]
    have ha0 : subVec 2 u4 (stdBasis 4) 0 = 0 := by
      rw [subVec_ne 2 u4 _ (by decide)]; simp [stdBasis]
    rw [hS3_eq _ _ _ ha0]
    have ha4v : subVec 2 u4 (stdBasis 4) 4 = d4 := by
      rw [subVec_ne 2 u4 _ (by decide), hu4]; simp [stdBasis]
    have ha3v : subVec 2 u4 (stdBasis 4) 3 = 0 := by
      rw [subVec_ne 2 u4 _ (by decide)]; simp [stdBasis]
    simp [ut3Mul, stdBasis, ha3v, ha4v]
    exact ⟨hcB, hd4⟩
  rcases substitution_kills_one_term S4 4 ha5 with ⟨R5, hR5, d5, hd5, u5, hu5, S5, hS5⟩
  -- Step 6: Kill a5 (a22) in S5 via (e5, e5, c5)
  have ha6 : ∃ a b out, evalScheme S5 a b out ≠ 0 ∧ ∀ j, j ≠ (5 : Fin 6) → a j = 0 := by
    refine ⟨stdBasis 5, stdBasis 5, 5, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS5, hS4]
    have ha0 : subVec 2 u4 (subVec 4 u5 (stdBasis 5)) 0 = 0 := by
      rw [subVec_ne 2 u4 _ (by decide), subVec_ne 4 u5 _ (by decide)]; simp [stdBasis]
    rw [hS3_eq _ _ _ ha0]
    have ha5v : subVec 2 u4 (subVec 4 u5 (stdBasis 5)) 5 = d4 * d5 := by
      rw [subVec_ne 2 u4 _ (by decide), subVec_ne 4 u5 _ (by decide), hu4, hu5]; simp [stdBasis]
    simp [ut3Mul, stdBasis, ha5v]
    exact ⟨hcB, hd4, hd5⟩
  rcases substitution_kills_one_term S5 5 ha6 with ⟨R6, hR6, d6, hd6, u6, hu6, S6, hS6⟩
  -- Step 7: On {a | a 0 = 0} × {b | b 5 = 0}, S6 computes (cB * d4 * d5 * d6) * ut3Mul on outputs {1, 2, 3, 4}!
  let cA : Int := d4 * d5 * d6
  let cAll : Int := cB * cA
  have hcAll : cAll ≠ 0 := Int.mul_ne_zero hcB (Int.mul_ne_zero (Int.mul_ne_zero hd4 hd5) hd6)
  let out4 : Fin 4 → Fin 6 := fun k =>
    match k with
    | ⟨0, _⟩ => 1
    | ⟨1, _⟩ => 2
    | ⟨2, _⟩ => 3
    | ⟨3, _⟩ => 4
  have hS6_comp : ∀ a b, a 0 = 0 → b 5 = 0 → ∀ k : Fin 4,
      evalScheme S6 a b (out4 k) = cAll * ut3Mul a b (out4 k) := by
    intro a b ha0 hb5 k
    rw [hS6, hS5, hS4]
    have ha0' : subVec 2 u4 (subVec 4 u5 (subVec 5 u6 a)) 0 = 0 := by
      rw [subVec_ne 2 u4 _ (by decide), subVec_ne 4 u5 _ (by decide), subVec_ne 5 u6 _ (by decide), ha0]
      simp
    rw [hS3_eq _ _ _ ha0']
    have ha1' : subVec 2 u4 (subVec 4 u5 (subVec 5 u6 a)) 1 = cA * a 1 := by
      rw [subVec_ne 2 u4 _ (by decide), subVec_ne 4 u5 _ (by decide), subVec_ne 5 u6 _ (by decide),
          hu4, hu5, hu6]
      simp only [cA, Int.mul_assoc]
    have ha3' : subVec 2 u4 (subVec 4 u5 (subVec 5 u6 a)) 3 = cA * a 3 := by
      rw [subVec_ne 2 u4 _ (by decide), subVec_ne 4 u5 _ (by decide), subVec_ne 5 u6 _ (by decide),
          hu4, hu5, hu6]
      simp only [cA, Int.mul_assoc]
    match k with
    | ⟨0, _⟩ =>
      simp only [out4, ut3Mul, ha0, ha0', ha1', Int.zero_mul, Int.zero_add, cAll]
      rw [Int.mul_assoc cA, ← Int.mul_assoc cB cA]
    | ⟨1, _⟩ =>
      simp only [out4, ut3Mul, ha0, ha0', ha1', hb5, Int.zero_mul, Int.mul_zero, Int.zero_add, Int.add_zero, cAll]
      rw [Int.mul_assoc cA, ← Int.mul_assoc cB cA]
    | ⟨2, _⟩ =>
      simp only [out4, ut3Mul, ha3', cAll]
      rw [Int.mul_assoc cA, ← Int.mul_assoc cB cA]
    | ⟨3, _⟩ =>
      simp only [out4, ut3Mul, ha3', hb5, Int.mul_zero, Int.add_zero, cAll]
      rw [Int.mul_assoc cA, ← Int.mul_assoc cB cA]
  -- 4 residual outputs {c01, c02, c11, c12} are Int-linearly independent on {a | a 0 = 0} × {b | b 5 = 0}!
  have hindep4 : ∀ c : Fin 4 → Int,
      (∀ a b, a 0 = 0 → b 5 = 0 → finSum (fun k : Fin 4 => c k * ut3Mul a b (out4 k)) = 0) →
      ∀ k : Fin 4, c k = 0 := by
    intro c hc
    have h13 := hc (stdBasis 1) (stdBasis 3) (by decide) (by decide)
    have h14 := hc (stdBasis 1) (stdBasis 4) (by decide) (by decide)
    have h33 := hc (stdBasis 3) (stdBasis 3) (by decide) (by decide)
    have h34 := hc (stdBasis 3) (stdBasis 4) (by decide) (by decide)
    simp [finSum, Fin.succ, out4, ut3Mul, stdBasis] at h13 h14 h33 h34
    intro k
    match k with
    | ⟨0, _⟩ => exact h13
    | ⟨1, _⟩ => exact h14
    | ⟨2, _⟩ => exact h33
    | ⟨3, _⟩ => exact h34
  have hge4 : 4 ≤ R6 :=
    bilin_rank_ge_of_scaled_indep_outputs S6 ut3Mul (fun a => a 0 = 0) (fun b => b 5 = 0)
      cAll hcAll out4 hS6_comp hindep4
  omega

/-! ### Part 5: Wave 31 Newly Discovered Champions (`H-327` nnz=141 & `H-330` Zorn-22) -/

structure Mat3D1 where
  a00 : Int
  a01 : Int
  a02 : Int
  a10 : Int
  a11 : Int
  a12 : Int
  a20 : Int
  a21 : Int
  a22 : Int
  deriving DecidableEq

def mat3Fast23Nnz141 (A B : Mat3D1) : Mat3D1 :=
  let m1 := (A.a20) * (B.a02)
  let m2 := (A.a00 - A.a01 - A.a11 + A.a21) * (B.a00 + B.a01 + B.a10)
  let m3 := (A.a20) * (B.a00 - B.a20)
  let m4 := (A.a11 - A.a21) * (B.a11)
  let m5 := (A.a12 + A.a21) * (B.a11 - B.a12 + B.a22)
  let m6 := (A.a00) * (B.a00 + B.a10)
  let m7 := (A.a12) * (B.a01 + B.a11 - B.a12 - B.a21 + B.a22)
  let m8 := (A.a02) * (B.a10 - B.a12 - B.a20 + B.a22)
  let m9 := (A.a10 + A.a12) * (B.a01)
  let m10 := (A.a21) * (B.a12 - B.a22)
  let m11 := (A.a02 + A.a12 - A.a22) * (B.a20 + B.a21)
  let m12 := (A.a12 + A.a20) * (B.a01 + B.a20)
  let m13 := (A.a00) * (B.a02 + B.a10)
  let m14 := (A.a00 - A.a01 + A.a10 - A.a11 - A.a20 + A.a21) * (B.a00 + B.a01)
  let m15 := (A.a10) * (B.a02)
  let m16 := (A.a00 - A.a01 + A.a21) * (B.a10)
  let m17 := (-A.a01 - A.a02) * (B.a10 - B.a12)
  let m18 := (A.a11 + A.a12) * (-B.a11 + B.a12)
  let m19 := (A.a02 - A.a20 - A.a22) * (B.a20)
  let m20 := (A.a02) * (B.a21)
  let m21 := (A.a02 + A.a21) * (B.a10 - B.a12 + B.a22)
  let m22 := (A.a21 + A.a22) * (B.a22)
  let m23 := (A.a01 + A.a11 - A.a21) * (B.a00 + B.a01 + B.a10 + B.a11)
  {
    a00 := m6 - m8 + m10 - m16 + m21
    a01 := m2 - m4 - m6 + m20 + m23
    a02 := m10 + m13 - m16 + m17 + m21
    a10 := -m2 + m3 - m9 + m12 + m14 + m16
    a11 := m4 + m5 - m7 + m9 + m10
    a12 := m4 + m5 + m10 + m15 + m18
    a20 := m3 - m8 + m10 - m19 + m21
    a21 := m5 - m7 + m10 - m11 + m12 + m19 + m20
    a22 := m1 + m10 + m22
  }

private theorem mat3_fast23_nnz141_correct_a00 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a00 = A.a00 * B.a00 + A.a01 * B.a10 + A.a02 * B.a20 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem mat3_fast23_nnz141_correct_a01 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a01 = A.a00 * B.a01 + A.a01 * B.a11 + A.a02 * B.a21 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem mat3_fast23_nnz141_correct_a02 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a02 = A.a00 * B.a02 + A.a01 * B.a12 + A.a02 * B.a22 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem mat3_fast23_nnz141_correct_a10 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a10 = A.a10 * B.a00 + A.a11 * B.a10 + A.a12 * B.a20 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem mat3_fast23_nnz141_correct_a11 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a11 = A.a10 * B.a01 + A.a11 * B.a11 + A.a12 * B.a21 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem mat3_fast23_nnz141_correct_a12 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a12 = A.a10 * B.a02 + A.a11 * B.a12 + A.a12 * B.a22 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem mat3_fast23_nnz141_correct_a20 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a20 = A.a20 * B.a00 + A.a21 * B.a10 + A.a22 * B.a20 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem mat3_fast23_nnz141_correct_a21 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a21 = A.a20 * B.a01 + A.a21 * B.a11 + A.a22 * B.a21 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem mat3_fast23_nnz141_correct_a22 (A B : Mat3D1) :
    (mat3Fast23Nnz141 A B).a22 = A.a20 * B.a02 + A.a21 * B.a12 + A.a22 * B.a22 := by
  cases A; cases B
  simp only [mat3Fast23Nnz141, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

/-- Wave 31 (H-327) Champion: Universal exact integer correctness of our newly discovered connected unit-{-1,0,+1} rank-23 3x3 matrix multiplication algorithm with nnz = 141 (shattering Wave 11 nnz = 147 by 6 nonzeros!). -/
theorem mat3_fast23_nnz141_correct (A B : Mat3D1) :
    mat3Fast23Nnz141 A B = { a00 := A.a00 * B.a00 + A.a01 * B.a10 + A.a02 * B.a20, a01 := A.a00 * B.a01 + A.a01 * B.a11 + A.a02 * B.a21, a02 := A.a00 * B.a02 + A.a01 * B.a12 + A.a02 * B.a22, a10 := A.a10 * B.a00 + A.a11 * B.a10 + A.a12 * B.a20, a11 := A.a10 * B.a01 + A.a11 * B.a11 + A.a12 * B.a21, a12 := A.a10 * B.a02 + A.a11 * B.a12 + A.a12 * B.a22, a20 := A.a20 * B.a00 + A.a21 * B.a10 + A.a22 * B.a20, a21 := A.a20 * B.a01 + A.a21 * B.a11 + A.a22 * B.a21, a22 := A.a20 * B.a02 + A.a21 * B.a12 + A.a22 * B.a22 } := by
  have h0 := mat3_fast23_nnz141_correct_a00 A B
  have h1 := mat3_fast23_nnz141_correct_a01 A B
  have h2 := mat3_fast23_nnz141_correct_a02 A B
  have h3 := mat3_fast23_nnz141_correct_a10 A B
  have h4 := mat3_fast23_nnz141_correct_a11 A B
  have h5 := mat3_fast23_nnz141_correct_a12 A B
  have h6 := mat3_fast23_nnz141_correct_a20 A B
  have h7 := mat3_fast23_nnz141_correct_a21 A B
  have h8 := mat3_fast23_nnz141_correct_a22 A B
  cases hres : mat3Fast23Nnz141 A B
  simp only [hres] at h0 h1 h2 h3 h4 h5 h6 h7 h8
  simp only [h0, h1, h2, h3, h4, h5, h6, h7, h8]

structure ZornOct where
  a : Int
  b : Int
  u0 : Int
  u1 : Int
  u2 : Int
  v0 : Int
  v1 : Int
  v2 : Int
  deriving DecidableEq

def zornOctFast22 (A B : ZornOct) : ZornOct :=
  let m1 := (A.b - A.u0 + A.v2) * (-B.b)
  let m2 := (A.a) * (B.u0 + B.u2)
  let m3 := (-A.u1) * (B.a + B.u0 + B.u1 + B.u2)
  let m4 := (-A.u0 + A.v2) * (-B.b + B.u2)
  let m5 := (A.a - A.u0 - A.u1) * (-B.u1 - B.u2)
  let m6 := (A.v1) * (B.a + B.u1)
  let m7 := (A.b - A.u2 - A.v0) * (-B.v1)
  let m8 := (-A.a) * (-B.a - B.u1)
  let m9 := (-A.b - A.u1 + A.v0 - A.v2) * (B.v2)
  let m10 := (A.u2) * (B.b + B.u0 - B.u1 + B.v0 + B.v1 - B.v2)
  let m11 := (A.a - A.u0) * (B.u2)
  let m12 := (-A.v2) * (-B.b + B.u2 - B.v1)
  let m13 := (-A.u1 - A.v2) * (-B.a + B.b - B.u2 - B.v0 + B.v1 + B.v2)
  let m14 := (A.u1) * (-B.u2 - B.v0 + B.v1)
  let m15 := (-A.u1 + A.v0 + A.v1 - A.v2) * (B.a - B.v2)
  let m16 := (A.a - A.v0) * (-B.a - B.u0)
  let m17 := (A.b - A.u0 - A.u1 - A.u2 + A.v1) * (-B.v0)
  let m18 := (A.v1) * (-B.v2)
  let m19 := (-A.u0 - A.u1 - A.u2 + A.v1) * (-B.u1 + B.v0)
  let m20 := (-A.u2 + A.v1) * (-B.u1 + B.v0 - B.v2)
  let m21 := (A.a - A.v0 - A.v1) * (-B.a)
  let m22 := (A.u2 + A.v0) * (B.u0 + B.v1)
  {
    a := m5 + m8 + m11 + m14 - m18 - m19 + m20
    b := -m1 + m2 + m4 + m6 - m11 + m16 - m21
    u0 := m2 + m4 - m11 + m12 + m18
    u1 := m8 - m12 - m13 - m14 - m15 + m18 + m21
    u2 := m2 + m6 + m10 + m16 - m18 + m20 - m21 - m22
    v0 := m5 - m6 + m8 + m11 - m17 - m19 + m21
    v1 := -m2 - m7 + m11 - m16 + m21 + m22
    v2 := m3 + m5 + m8 - m9 + m11 - m15 + m18 + m21
  }

private theorem zorn_octonion_fast22_correct_a (A B : ZornOct) :
    (zornOctFast22 A B).a = A.a * B.a + A.u0 * B.v0 + A.u1 * B.v1 + A.u2 * B.v2 := by
  cases A; cases B
  simp only [zornOctFast22, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem zorn_octonion_fast22_correct_b (A B : ZornOct) :
    (zornOctFast22 A B).b = A.v0 * B.u0 + A.v1 * B.u1 + A.v2 * B.u2 + A.b * B.b := by
  cases A; cases B
  simp only [zornOctFast22, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem zorn_octonion_fast22_correct_u0 (A B : ZornOct) :
    (zornOctFast22 A B).u0 = A.a * B.u0 + A.u0 * B.b - A.v1 * B.v2 + A.v2 * B.v1 := by
  cases A; cases B
  simp only [zornOctFast22, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem zorn_octonion_fast22_correct_u1 (A B : ZornOct) :
    (zornOctFast22 A B).u1 = A.a * B.u1 + A.u1 * B.b - A.v2 * B.v0 + A.v0 * B.v2 := by
  cases A; cases B
  simp only [zornOctFast22, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem zorn_octonion_fast22_correct_u2 (A B : ZornOct) :
    (zornOctFast22 A B).u2 = A.a * B.u2 + A.u2 * B.b - A.v0 * B.v1 + A.v1 * B.v0 := by
  cases A; cases B
  simp only [zornOctFast22, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem zorn_octonion_fast22_correct_v0 (A B : ZornOct) :
    (zornOctFast22 A B).v0 = A.v0 * B.a + A.b * B.v0 + A.u1 * B.u2 - A.u2 * B.u1 := by
  cases A; cases B
  simp only [zornOctFast22, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem zorn_octonion_fast22_correct_v1 (A B : ZornOct) :
    (zornOctFast22 A B).v1 = A.v1 * B.a + A.b * B.v1 + A.u2 * B.u0 - A.u0 * B.u2 := by
  cases A; cases B
  simp only [zornOctFast22, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

private theorem zorn_octonion_fast22_correct_v2 (A B : ZornOct) :
    (zornOctFast22 A B).v2 = A.v2 * B.a + A.b * B.v2 + A.u0 * B.u1 - A.u1 * B.u0 := by
  cases A; cases B
  simp only [zornOctFast22, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub,
    Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_zero, Int.zero_mul]
  omega

/-- Wave 31 (H-330) Champion: Universal exact integer correctness of our newly discovered unit-{-1,0,+1} rank-22 Zorn split-octonion multiplication algorithm (nnz = 154, saving 10 multiplications over schoolbook 32 and certifying R_{F_p}(O) <= 22 & R_C(O) <= 22!). -/
theorem zorn_octonion_fast22_correct (A B : ZornOct) :
    zornOctFast22 A B = { a := A.a * B.a + A.u0 * B.v0 + A.u1 * B.v1 + A.u2 * B.v2, b := A.v0 * B.u0 + A.v1 * B.u1 + A.v2 * B.u2 + A.b * B.b, u0 := A.a * B.u0 + A.u0 * B.b - A.v1 * B.v2 + A.v2 * B.v1, u1 := A.a * B.u1 + A.u1 * B.b - A.v2 * B.v0 + A.v0 * B.v2, u2 := A.a * B.u2 + A.u2 * B.b - A.v0 * B.v1 + A.v1 * B.v0, v0 := A.v0 * B.a + A.b * B.v0 + A.u1 * B.u2 - A.u2 * B.u1, v1 := A.v1 * B.a + A.b * B.v1 + A.u2 * B.u0 - A.u0 * B.u2, v2 := A.v2 * B.a + A.b * B.v2 + A.u0 * B.u1 - A.u1 * B.u0 } := by
  have h0 := zorn_octonion_fast22_correct_a A B
  have h1 := zorn_octonion_fast22_correct_b A B
  have h2 := zorn_octonion_fast22_correct_u0 A B
  have h3 := zorn_octonion_fast22_correct_u1 A B
  have h4 := zorn_octonion_fast22_correct_u2 A B
  have h5 := zorn_octonion_fast22_correct_v0 A B
  have h6 := zorn_octonion_fast22_correct_v1 A B
  have h7 := zorn_octonion_fast22_correct_v2 A B
  cases hres : zornOctFast22 A B
  simp only [hres] at h0 h1 h2 h3 h4 h5 h6 h7
  simp only [h0, h1, h2, h3, h4, h5, h6, h7]

end PnpLab
