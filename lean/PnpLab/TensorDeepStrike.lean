/-
  PnpLab.TensorDeepStrike — Wave 36 (Campaign 4 Deep Strike, Track 2, H-382):
  Constructive Bilinear-Rank Lower Bounds (`<2, 2, 2> ≥ 7` Winograd, `UT4 ≥ 19` Sharp,
  `so_3 ≥ 5` Sharp) & Wave 36 Exact Integer Champion Certifications

  Imports `PnpLab.DepthOption1` (zero external dependencies; ZERO `sorry`, ZERO custom `axiom`,
  ZERO `native_decide`, ZERO `Classical.choice`, `autoImplicit := false`, `relaxedAutoImplicit := false`).
-/

import PnpLab.DepthOption1

namespace PnpLab

/-! ### Part 1: Constructive Index Peeling, Scheme Padding & `Fin 4` Dot Helpers -/

/-- Inverse of `skipIdx p`: embed any `q ≠ p` in `Fin (k + 1)` into `Fin k`. -/
def tdsUnskip {k : Nat} (p q : Fin (k + 1)) (h : q ≠ p) : Fin k :=
  if hlt : q.val < p.val then ⟨q.val, by omega⟩
  else ⟨q.val - 1, by
    have hne : q.val ≠ p.val := fun heq => h (Fin.ext heq)
    omega⟩

theorem tdsSkip_unskip {k : Nat} (p q : Fin (k + 1)) (h : q ≠ p) :
    skipIdx p (tdsUnskip p q h) = q := by
  apply Fin.ext
  unfold skipIdx tdsUnskip
  by_cases hlt : q.val < p.val
  · simp [hlt]
  · have hne : q.val ≠ p.val := fun heq => h (Fin.ext heq)
    have hlt2 : ¬ (q.val - 1 < p.val) := by omega
    simp only [hlt, ↓reduceDIte, hlt2, ↓reduceIte]
    omega

theorem tdsUnskip_ne {k : Nat} {p q1 q2 : Fin (k + 1)}
    (h1 : q1 ≠ p) (h2 : q2 ≠ p) (h12 : q1 ≠ q2) :
    tdsUnskip p q1 h1 ≠ tdsUnskip p q2 h2 := by
  intro heq
  apply h12
  have hs := congrArg (skipIdx p) heq
  rw [tdsSkip_unskip, tdsSkip_unskip] at hs
  exact hs

/-- Prepend a single zero product term to a bilinear scheme (rank `R → R + 1`). -/
def tdsPadOne {m n p R : Nat} (S : BilinScheme m n p R) : BilinScheme m n p (R + 1) :=
  {
    u := fun r j => Fin.cases (fun _ => 0) (fun r' j => S.u r' j) r j
    v := fun r j => Fin.cases (fun _ => 0) (fun r' j => S.v r' j) r j
    w := fun r out => Fin.cases (fun _ => 0) (fun r' out => S.w r' out) r out
  }

theorem tdsEval_padOne {m n p R : Nat} (S : BilinScheme m n p R)
    (x : Fin m → Int) (y : Fin n → Int) (out : Fin p) :
    evalScheme (tdsPadOne S) x y out = evalScheme S x y out := by
  unfold evalScheme
  simp only [finSum, tdsPadOne, Fin.cases_zero, Fin.cases_succ, Int.zero_mul, Int.zero_add]

/-- Prepend `k` zero product terms to a bilinear scheme (rank `R → R + k`). -/
def tdsPadAdd {m n p R : Nat} (S : BilinScheme m n p R) : (k : Nat) → BilinScheme m n p (R + k)
  | 0 => S
  | k + 1 => tdsPadOne (tdsPadAdd S k)

theorem tdsEval_padAdd {m n p R : Nat} (S : BilinScheme m n p R) (k : Nat)
    (x : Fin m → Int) (y : Fin n → Int) (out : Fin p) :
    evalScheme (tdsPadAdd S k) x y out = evalScheme S x y out := by
  induction k with
  | zero => rfl
  | succ k ih =>
    unfold tdsPadAdd
    rw [tdsEval_padOne, ih]

/-- Constructive `Fin` inequality from `.val` inequality (immune to free proof variables). -/
private theorem tdsFinNe {n : Nat} {a b : Fin n} (h : a.val ≠ b.val) : a ≠ b :=
  fun heq => h (congrArg Fin.val heq)

/-- Pad any bilinear scheme of rank `R ≤ K` to exact rank `K` preserving evaluation. -/
theorem tdsPadTo {m n p R K : Nat} (S : BilinScheme m n p R) (h : R ≤ K) :
    ∃ SK : BilinScheme m n p K, ∀ x y out, evalScheme SK x y out = evalScheme S x y out := by
  rw [← Nat.add_sub_of_le h]
  exact ⟨tdsPadAdd S (K - R), tdsEval_padAdd S (K - R)⟩

/-- Constructive 3-index peeling on `Fin 6`: splits `finSum` into `f r0 + f r1 + f r2 + ∑_{j:Fin 3} f (rest j)`. -/
theorem tdsPeel3_fin6 (r0 r1 r2 : Fin 6) (h01 : r1 ≠ r0) (h02 : r2 ≠ r0) (h12 : r2 ≠ r1) :
    ∃ rest : Fin 3 → Fin 6,
      ∀ f : Fin 6 → Int, finSum f = f r0 + f r1 + f r2 + finSum (fun j : Fin 3 => f (rest j)) := by
  let q1 : Fin 5 := tdsUnskip r0 r1 h01
  let q2 : Fin 5 := tdsUnskip r0 r2 h02
  have hq : q2 ≠ q1 := tdsUnskip_ne h02 h01 h12
  let t2 : Fin 4 := tdsUnskip q1 q2 hq
  refine ⟨fun j : Fin 3 => skipIdx r0 (skipIdx q1 (skipIdx t2 j)), ?_⟩
  intro f
  rw [finSum_skipIdx_add r0 f]
  rw [finSum_skipIdx_add q1 (fun j : Fin 5 => f (skipIdx r0 j))]
  rw [tdsSkip_unskip]
  rw [finSum_skipIdx_add t2 (fun j : Fin 4 => f (skipIdx r0 (skipIdx q1 j)))]
  rw [tdsSkip_unskip, tdsSkip_unskip]
  rw [← Int.add_assoc, ← Int.add_assoc]

/-- Constructive 4-index peeling on `Fin 6`: yields the 2 remaining distinct indices `q0, q1`. -/
theorem tdsPeel4_fin6 (p : Fin 4 → Fin 6) (hinj : ∀ i j : Fin 4, i ≠ j → p i ≠ p j) :
    ∃ q0 q1 : Fin 6, q0 ≠ q1 ∧
      (∀ i : Fin 4, q0 ≠ p i) ∧ (∀ i : Fin 4, q1 ≠ p i) ∧
      ∀ f : Fin 6 → Int, finSum f = f (p 0) + f (p 1) + f (p 2) + f (p 3) + f q0 + f q1 := by
  have h10 : p 1 ≠ p 0 := hinj 1 0 (by decide)
  have h20 : p 2 ≠ p 0 := hinj 2 0 (by decide)
  have h30 : p 3 ≠ p 0 := hinj 3 0 (by decide)
  have h21 : p 2 ≠ p 1 := hinj 2 1 (by decide)
  have h31 : p 3 ≠ p 1 := hinj 3 1 (by decide)
  have h32 : p 3 ≠ p 2 := hinj 3 2 (by decide)
  let a1 : Fin 5 := tdsUnskip (p 0) (p 1) h10
  let a2 : Fin 5 := tdsUnskip (p 0) (p 2) h20
  let a3 : Fin 5 := tdsUnskip (p 0) (p 3) h30
  have ha21 : a2 ≠ a1 := tdsUnskip_ne h20 h10 h21
  have ha31 : a3 ≠ a1 := tdsUnskip_ne h30 h10 h31
  have ha32 : a3 ≠ a2 := tdsUnskip_ne h30 h20 h32
  let b2 : Fin 4 := tdsUnskip a1 a2 ha21
  let b3 : Fin 4 := tdsUnskip a1 a3 ha31
  have hb32 : b3 ≠ b2 := tdsUnskip_ne ha31 ha21 ha32
  let c3 : Fin 3 := tdsUnskip b2 b3 hb32
  let g : Fin 2 → Fin 6 := fun j => skipIdx (p 0) (skipIdx a1 (skipIdx b2 (skipIdx c3 j)))
  have hstep : ∀ {k : Nat} {x : Fin (k + 1)} {u v : Fin k}, skipIdx x u = skipIdx x v → u = v := by
    intro k x u v hs
    apply Fin.ext
    have hv := congrArg Fin.val hs
    unfold skipIdx at hv
    by_cases hu : u.val < x.val <;> by_cases hv' : v.val < x.val <;> simp [hu, hv'] at hv <;> omega
  have hg_inj : ∀ j1 j2 : Fin 2, g j1 = g j2 → j1 = j2 := by
    intro j1 j2 heq
    exact hstep (hstep (hstep (hstep heq)))
  have hne_p : ∀ (j : Fin 2) (i : Fin 4), g j ≠ p i := by
    intro j i
    match i with
    | ⟨0, _⟩ => exact skipIdx_ne (p 0) _
    | ⟨1, _⟩ =>
      intro heq
      have h1 : skipIdx (p 0) a1 = p 1 := tdsSkip_unskip (p 0) (p 1) h10
      have heq' : skipIdx (p 0) (skipIdx a1 (skipIdx b2 (skipIdx c3 j))) = skipIdx (p 0) a1 := heq.trans h1.symm
      exact skipIdx_ne a1 _ (hstep heq')
    | ⟨2, _⟩ =>
      intro heq
      have h2 : skipIdx (p 0) (skipIdx a1 b2) = p 2 := by rw [tdsSkip_unskip, tdsSkip_unskip]
      have heq' : skipIdx (p 0) (skipIdx a1 (skipIdx b2 (skipIdx c3 j))) = skipIdx (p 0) (skipIdx a1 b2) := heq.trans h2.symm
      exact skipIdx_ne b2 _ (hstep (hstep heq'))
    | ⟨3, _⟩ =>
      intro heq
      have h3 : skipIdx (p 0) (skipIdx a1 (skipIdx b2 c3)) = p 3 := by
        rw [tdsSkip_unskip, tdsSkip_unskip, tdsSkip_unskip]
      have heq' : skipIdx (p 0) (skipIdx a1 (skipIdx b2 (skipIdx c3 j))) = skipIdx (p 0) (skipIdx a1 (skipIdx b2 c3)) := heq.trans h3.symm
      exact skipIdx_ne c3 _ (hstep (hstep (hstep heq')))
  refine ⟨g 0, g 1, fun heq => (by decide : (0 : Fin 2) ≠ 1) (hg_inj 0 1 heq),
          hne_p 0, hne_p 1, ?_⟩
  intro f
  rw [finSum_skipIdx_add (p 0) f]
  rw [finSum_skipIdx_add a1 (fun j : Fin 5 => f (skipIdx (p 0) j))]
  rw [tdsSkip_unskip]
  rw [finSum_skipIdx_add b2 (fun j : Fin 4 => f (skipIdx (p 0) (skipIdx a1 j)))]
  rw [tdsSkip_unskip, tdsSkip_unskip]
  rw [finSum_skipIdx_add c3 (fun j : Fin 3 => f (skipIdx (p 0) (skipIdx a1 (skipIdx b2 j))))]
  rw [tdsSkip_unskip, tdsSkip_unskip, tdsSkip_unskip]
  have h2sum : finSum (fun j : Fin 2 => f (g j)) = f (g 0) + f (g 1) := by
    show f (g 0) + (f (g 1) + 0) = f (g 0) + f (g 1)
    omega
  change f (p 0) + (f (p 1) + (f (p 2) + (f (p 3) + finSum (fun j : Fin 2 => f (g j))))) = _
  rw [h2sum]
  omega

/-- Dot product on `Fin 4 → Int`. -/
def tdsDot4 (u a : Fin 4 → Int) : Int :=
  finSum (fun i : Fin 4 => u i * a i)

theorem tdsDot4_eq (u a : Fin 4 → Int) :
    tdsDot4 u a = u 0 * a 0 + u 1 * a 1 + u 2 * a 2 + u 3 * a 3 := by
  show u 0 * a 0 + (u 1 * a 1 + (u 2 * a 2 + (u 3 * a 3 + 0))) = _
  omega

theorem tdsDot4_lin (u a b : Fin 4 → Int) (α β : Int) :
    tdsDot4 u (fun i => α * a i + β * b i) = α * tdsDot4 u a + β * tdsDot4 u b := by
  rw [tdsDot4_eq, tdsDot4_eq, tdsDot4_eq]
  simp only [Int.mul_add, Int.add_mul]
  have h0 : u 0 * (α * a 0) = α * (u 0 * a 0) := by rw [← Int.mul_assoc, Int.mul_comm (u 0) α, Int.mul_assoc]
  have h1 : u 1 * (α * a 1) = α * (u 1 * a 1) := by rw [← Int.mul_assoc, Int.mul_comm (u 1) α, Int.mul_assoc]
  have h2 : u 2 * (α * a 2) = α * (u 2 * a 2) := by rw [← Int.mul_assoc, Int.mul_comm (u 2) α, Int.mul_assoc]
  have h3 : u 3 * (α * a 3) = α * (u 3 * a 3) := by rw [← Int.mul_assoc, Int.mul_comm (u 3) α, Int.mul_assoc]
  have g0 : u 0 * (β * b 0) = β * (u 0 * b 0) := by rw [← Int.mul_assoc, Int.mul_comm (u 0) β, Int.mul_assoc]
  have g1 : u 1 * (β * b 1) = β * (u 1 * b 1) := by rw [← Int.mul_assoc, Int.mul_comm (u 1) β, Int.mul_assoc]
  have g2 : u 2 * (β * b 2) = β * (u 2 * b 2) := by rw [← Int.mul_assoc, Int.mul_comm (u 2) β, Int.mul_assoc]
  have g3 : u 3 * (β * b 3) = β * (u 3 * b 3) := by rw [← Int.mul_assoc, Int.mul_comm (u 3) β, Int.mul_assoc]
  rw [h0, h1, h2, h3, g0, g1, g2, g3]
  omega

theorem tdsDot4_sub_lin (u a b : Fin 4 → Int) (α β : Int) :
    tdsDot4 u (fun i => α * a i - β * b i) = α * tdsDot4 u a - β * tdsDot4 u b := by
  have h := tdsDot4_lin u a b α (-β)
  have hrew : (fun i => α * a i - β * b i) = (fun i => α * a i + (-β) * b i) := by
    funext i; rw [Int.neg_mul]; omega
  rw [hrew, h, Int.neg_mul]
  omega

/-! ### Part 2: Constructive `<2, 2, 2>` Lower Bounds (`≥ 6` & Winograd `≥ 7` over `Int`) -/

/-- Exact `2×2` matrix multiplication `<2, 2, 2>` as a `4 × 4 → 4` bilinear map over `Int`.
    `A = [[a0, a1], [a2, a3]]`, `B = [[b0, b1], [b2, b3]]`. -/
def tdsMat222Mul (a b : Fin 4 → Int) : Fin 4 → Int
  | ⟨0, _⟩ => a 0 * b 0 + a 1 * b 2
  | ⟨1, _⟩ => a 0 * b 1 + a 1 * b 3
  | ⟨2, _⟩ => a 2 * b 0 + a 3 * b 2
  | ⟨3, _⟩ => a 2 * b 1 + a 3 * b 3

/-- Determinant of a `2×2` matrix represented as `Fin 4 → Int`. -/
def tdsDet2 (a : Fin 4 → Int) : Int :=
  a 0 * a 3 - a 1 * a 2

/-- Polar symmetric bilinear form of `tdsDet2`: `det(x + y) - det(x) - det(y)`. -/
def tdsBilinDet (x y : Fin 4 → Int) : Int :=
  x 0 * y 3 + x 3 * y 0 - x 1 * y 2 - x 2 * y 1

private theorem tdsDet2_sub_lin (x y : Fin 4 → Int) (α β : Int) :
    tdsDet2 (fun i => α * x i - β * y i) =
      (α * α) * tdsDet2 x + (β * β) * tdsDet2 y - (α * β) * tdsBilinDet x y := by
  unfold tdsDet2 tdsBilinDet
  simp only [Int.sub_mul, Int.mul_sub, Int.mul_add]
  have e1 : α * x 0 * (α * x 3) = α * α * (x 0 * x 3) := by
    rw [Int.mul_assoc, ← Int.mul_assoc (x 0) α, Int.mul_comm (x 0) α, Int.mul_assoc, Int.mul_assoc]
  have e2 : α * x 1 * (α * x 2) = α * α * (x 1 * x 2) := by
    rw [Int.mul_assoc, ← Int.mul_assoc (x 1) α, Int.mul_comm (x 1) α, Int.mul_assoc, Int.mul_assoc]
  have e3 : β * y 0 * (β * y 3) = β * β * (y 0 * y 3) := by
    rw [Int.mul_assoc, ← Int.mul_assoc (y 0) β, Int.mul_comm (y 0) β, Int.mul_assoc, Int.mul_assoc]
  have e4 : β * y 1 * (β * y 2) = β * β * (y 1 * y 2) := by
    rw [Int.mul_assoc, ← Int.mul_assoc (y 1) β, Int.mul_comm (y 1) β, Int.mul_assoc, Int.mul_assoc]
  have e5 : α * x 0 * (β * y 3) = α * β * (x 0 * y 3) := by
    rw [Int.mul_assoc, ← Int.mul_assoc (x 0) β, Int.mul_comm (x 0) β, Int.mul_assoc, Int.mul_assoc]
  have e6 : β * y 0 * (α * x 3) = α * β * (x 3 * y 0) := by
    rw [Int.mul_comm (β * y 0) (α * x 3), Int.mul_assoc, ← Int.mul_assoc (x 3) β, Int.mul_comm (x 3) β, Int.mul_assoc, Int.mul_assoc]
  have e7 : α * x 1 * (β * y 2) = α * β * (x 1 * y 2) := by
    rw [Int.mul_assoc, ← Int.mul_assoc (x 1) β, Int.mul_comm (x 1) β, Int.mul_assoc, Int.mul_assoc]
  have e8 : β * y 1 * (α * x 2) = α * β * (x 2 * y 1) := by
    rw [Int.mul_comm (β * y 1) (α * x 2), Int.mul_assoc, ← Int.mul_assoc (x 2) β, Int.mul_comm (x 2) β, Int.mul_assoc, Int.mul_assoc]
  rw [e1, e2, e3, e4, e5, e6, e7, e8]
  omega

/-- Constructive `R_Z(<2, 2, 2>) ≥ 6` via 2-step substitution + 4-output flattening independence. -/
theorem mat222_int_rank_ge_6 {R : Nat} (S : BilinScheme 4 4 4 R)
    (h : ∀ a b out, evalScheme S a b out = tdsMat222Mul a b out) :
    6 ≤ R := by
  -- Step 1: Kill a 2 via (e2, e0, c2 -> 1)
  have ha1 : ∃ a b out, evalScheme S a b out ≠ 0 ∧ ∀ j, j ≠ (2 : Fin 4) → a j = 0 := by
    refine ⟨stdBasis 2, stdBasis 0, 2, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [h]; decide
  rcases substitution_kills_one_term S 2 ha1 with ⟨R1, hR1, d1, hd1, u1, hu1, S1, hS1⟩
  -- Step 2: Kill a 3 via (e3, e2, c2 -> d1 ≠ 0)
  have ha2 : ∃ a b out, evalScheme S1 a b out ≠ 0 ∧ ∀ j, j ≠ (3 : Fin 4) → a j = 0 := by
    refine ⟨stdBasis 3, stdBasis 2, 2, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS1, h]
    have h3 : subVec 2 u1 (stdBasis 3) 3 = d1 := by
      rw [subVec_ne 2 u1 _ (by decide), hu1]; simp [stdBasis]
    simp [tdsMat222Mul, stdBasis, h3]
    exact hd1
  rcases substitution_kills_one_term S1 3 ha2 with ⟨R2, hR2, d2, hd2, u2, hu2, S2, hS2⟩
  -- Rotate S2 so b (mode 1) becomes output mode (S2.rotate has outputs = b0, b1, b2, b3!)
  let T2 : (Fin 4 → Int) → (Fin 4 → Int) → Fin 4 → Int := fun z a j =>
    finSum (fun out : Fin 4 => z out * tdsMat222Mul a (stdBasis j) out)
  have hS2_rot : ∀ z a, (z 2 = 0 ∧ z 3 = 0) → True → ∀ j : Fin 4,
      evalScheme S2.rotate z a j = (d1 * d2) * T2 z a j := by
    intro z a ⟨hz2, hz3⟩ _ j
    rw [evalScheme_rotate_eq]
    have ha0 : subVec 2 u1 (subVec 3 u2 a) 0 = d1 * d2 * a 0 := by
      rw [subVec_ne 2 u1 _ (by decide), subVec_ne 3 u2 _ (by decide), hu1, hu2, Int.mul_assoc]
    have ha1' : subVec 2 u1 (subVec 3 u2 a) 1 = d1 * d2 * a 1 := by
      rw [subVec_ne 2 u1 _ (by decide), subVec_ne 3 u2 _ (by decide), hu1, hu2, Int.mul_assoc]
    have hpull : ∀ (zv av bv : Int), zv * (d1 * d2 * av * bv) = d1 * d2 * (zv * (av * bv)) := by
      intro zv av bv
      rw [Int.mul_assoc (d1 * d2) av bv, ← Int.mul_assoc zv (d1 * d2), Int.mul_comm zv (d1 * d2), Int.mul_assoc]
    have hcongr : finSum (fun out : Fin 4 => z out * evalScheme S2 a (stdBasis j) out) =
        finSum (fun out : Fin 4 => (d1 * d2) * (z out * tdsMat222Mul a (stdBasis j) out)) := by
      apply finSum_congr
      intro out
      rw [hS2, hS1, h]
      match out with
      | ⟨0, _⟩ =>
        simp only [tdsMat222Mul, ha0, ha1', Int.mul_add]
        rw [hpull, hpull]
      | ⟨1, _⟩ =>
        simp only [tdsMat222Mul, ha0, ha1', Int.mul_add]
        rw [hpull, hpull]
      | ⟨2, _⟩ => simp [hz2]
      | ⟨3, _⟩ => simp [hz3]
    rw [hcongr, finSum_mul_left]
  have hindep : ∀ c : Fin 4 → Int,
      (∀ z a, (z 2 = 0 ∧ z 3 = 0) → True → finSum (fun j : Fin 4 => c j * T2 z a j) = 0) →
      ∀ j : Fin 4, c j = 0 := by
    intro c hc
    have h00 := hc (stdBasis 0) (stdBasis 0) ⟨by decide, by decide⟩ trivial
    have h10 := hc (stdBasis 1) (stdBasis 0) ⟨by decide, by decide⟩ trivial
    have h01 := hc (stdBasis 0) (stdBasis 1) ⟨by decide, by decide⟩ trivial
    have h11 := hc (stdBasis 1) (stdBasis 1) ⟨by decide, by decide⟩ trivial
    simp [T2, finSum, Fin.succ, tdsMat222Mul, stdBasis] at h00 h10 h01 h11
    intro j
    match j with
    | ⟨0, _⟩ => exact h00
    | ⟨1, _⟩ => exact h10
    | ⟨2, _⟩ => exact h01
    | ⟨3, _⟩ => exact h11
  have hge4 : 4 ≤ R2 :=
    bilin_rank_ge_of_scaled_indep_outputs S2.rotate T2 (fun z => z 2 = 0 ∧ z 3 = 0) (fun _ => True)
      (d1 * d2) (Int.mul_ne_zero hd1 hd2) id hS2_rot hindep
  omega

/-- Helper: If `tdsDet2 a ≠ 0`, NO 3 distinct terms of a rank-6 scheme for `scale * tdsMat222Mul` can all vanish on `a`. -/
private theorem tdsRank4Kill (S6 : BilinScheme 4 4 4 6) (scale : Int) (hscale : scale ≠ 0)
    (hcomp : ∀ a b out, evalScheme S6 a b out = scale * tdsMat222Mul a b out)
    (a : Fin 4 → Int) (hdet : tdsDet2 a ≠ 0)
    (r0 r1 r2 : Fin 6) (h01 : r1 ≠ r0) (h02 : r2 ≠ r0) (h12 : r2 ≠ r1)
    (hz0 : tdsDot4 (S6.u r0) a = 0)
    (hz1 : tdsDot4 (S6.u r1) a = 0)
    (hz2 : tdsDot4 (S6.u r2) a = 0) : False := by
  rcases tdsPeel3_fin6 r0 r1 r2 h01 h02 h12 with ⟨rest, hpeel⟩
  rcases exists_nontrivial_z_combo_of_lt (R := 3) (K := 4) (by decide) (fun j k => S6.w (rest j) k) with
    ⟨c, ⟨k0, hk0⟩, hkill⟩
  have hzero_b : ∀ b : Fin 4 → Int, finSum (fun k : Fin 4 => c k * tdsMat222Mul a b k) = 0 := by
    intro b
    have hmul : scale * finSum (fun k : Fin 4 => c k * tdsMat222Mul a b k) = 0 := by
      rw [← finSum_mul_left]
      have h1 : finSum (fun k : Fin 4 => scale * (c k * tdsMat222Mul a b k)) =
          finSum (fun k : Fin 4 => c k * evalScheme S6 a b k) := by
        apply finSum_congr; intro k
        rw [hcomp a b k, ← Int.mul_assoc, Int.mul_comm scale (c k), Int.mul_assoc]
      rw [h1]
      have h2 : ∀ k : Fin 4, evalScheme S6 a b k =
          finSum (fun j : Fin 3 => S6.w (rest j) k * (tdsDot4 (S6.u (rest j)) a * tdsDot4 (S6.v (rest j)) b)) := by
        intro k
        unfold evalScheme
        rw [hpeel]
        change S6.w r0 k * (tdsDot4 (S6.u r0) a * tdsDot4 (S6.v r0) b) +
               S6.w r1 k * (tdsDot4 (S6.u r1) a * tdsDot4 (S6.v r1) b) +
               S6.w r2 k * (tdsDot4 (S6.u r2) a * tdsDot4 (S6.v r2) b) +
               finSum (fun j : Fin 3 => S6.w (rest j) k * (tdsDot4 (S6.u (rest j)) a * tdsDot4 (S6.v (rest j)) b)) = _
        rw [hz0, hz1, hz2]
        simp
      have h3 : finSum (fun k : Fin 4 => c k * evalScheme S6 a b k) =
          finSum (fun j : Fin 3 =>
            finSum (fun k : Fin 4 => c k * S6.w (rest j) k) *
              (tdsDot4 (S6.u (rest j)) a * tdsDot4 (S6.v (rest j)) b)) := by
        have hstep : finSum (fun k : Fin 4 => c k * evalScheme S6 a b k) =
            finSum (fun k : Fin 4 => finSum (fun j : Fin 3 =>
              (c k * S6.w (rest j) k) * (tdsDot4 (S6.u (rest j)) a * tdsDot4 (S6.v (rest j)) b))) := by
          apply finSum_congr; intro k
          rw [h2 k, ← finSum_mul_left]
          apply finSum_congr; intro j
          exact (Int.mul_assoc _ _ _).symm
        rw [hstep, finSum_comm]
        apply finSum_congr; intro j
        rw [finSum_mul_right]
      rw [h3]
      have h4 : finSum (fun j : Fin 3 =>
          finSum (fun k : Fin 4 => c k * S6.w (rest j) k) *
            (tdsDot4 (S6.u (rest j)) a * tdsDot4 (S6.v (rest j)) b)) =
          finSum (fun _ : Fin 3 => (0 : Int)) := by
        apply finSum_congr; intro j
        rw [hkill j, Int.zero_mul]
      rw [h4, finSum_zero]
    rcases Int.mul_eq_zero.mp hmul with hs0 | ht0
    · exact False.elim (hscale hs0)
    · exact ht0
  have hb0 := hzero_b (stdBasis 0)
  have hb1 := hzero_b (stdBasis 1)
  have hb2 := hzero_b (stdBasis 2)
  have hb3 := hzero_b (stdBasis 3)
  simp [finSum, Fin.succ, tdsMat222Mul, stdBasis] at hb0 hb1 hb2 hb3
  -- Universal 2x2 Cramer solver: if x*a0 + y*a2 = 0 and x*a1 + y*a3 = 0 then det2(a)*x = 0 and det2(a)*y = 0!
  have cramer : ∀ x y : Int, x * a 0 + y * a 2 = 0 → x * a 1 + y * a 3 = 0 →
      tdsDet2 a * x = 0 ∧ tdsDet2 a * y = 0 := by
    intro x y e0 e1
    have hx : tdsDet2 a * x = 0 := by
      have t1 : a 3 * (x * a 0 + y * a 2) - a 2 * (x * a 1 + y * a 3) = 0 := by rw [e0, e1]; simp
      have t2 : a 3 * (x * a 0 + y * a 2) - a 2 * (x * a 1 + y * a 3) = tdsDet2 a * x := by
        unfold tdsDet2; simp only [Int.mul_add, Int.sub_mul]
        have q1 : a 3 * (x * a 0) = a 0 * a 3 * x := by
          rw [Int.mul_comm x (a 0), ← Int.mul_assoc, Int.mul_comm (a 3) (a 0)]
        have q2 : a 3 * (y * a 2) = a 2 * (y * a 3) := by
          rw [Int.mul_comm y (a 2), ← Int.mul_assoc, Int.mul_comm (a 3) (a 2), Int.mul_assoc, Int.mul_comm (a 3) y]
        have q3 : a 2 * (x * a 1) = a 1 * a 2 * x := by
          rw [Int.mul_comm x (a 1), ← Int.mul_assoc, Int.mul_comm (a 2) (a 1)]
        rw [q1, q2, q3]; omega
      exact t2.symm.trans t1
    have hy : tdsDet2 a * y = 0 := by
      have t1 : a 0 * (x * a 1 + y * a 3) - a 1 * (x * a 0 + y * a 2) = 0 := by rw [e0, e1]; simp
      have t2 : a 0 * (x * a 1 + y * a 3) - a 1 * (x * a 0 + y * a 2) = tdsDet2 a * y := by
        unfold tdsDet2; simp only [Int.mul_add, Int.sub_mul]
        have q1 : a 0 * (x * a 1) = a 1 * (x * a 0) := by
          rw [Int.mul_comm x (a 1), ← Int.mul_assoc, Int.mul_comm (a 0) (a 1), Int.mul_assoc, Int.mul_comm (a 0) x]
        have q2 : a 0 * (y * a 3) = a 0 * a 3 * y := by
          rw [Int.mul_comm y (a 3), ← Int.mul_assoc]
        have q3 : a 1 * (y * a 2) = a 1 * a 2 * y := by
          rw [Int.mul_comm y (a 2), ← Int.mul_assoc]
        rw [q1, q2, q3]; omega
      exact t2.symm.trans t1
    exact ⟨hx, hy⟩
  rcases cramer (c 0) (c 2) hb0 hb2 with ⟨hc0, hc2⟩
  rcases cramer (c 1) (c 3) hb1 hb3 with ⟨hc1, hc3⟩
  have hall0 : ∀ k : Fin 4, c k = 0 := by
    intro k
    match k with
    | ⟨0, _⟩ => exact (Int.mul_eq_zero.mp hc0).resolve_left hdet
    | ⟨1, _⟩ => exact (Int.mul_eq_zero.mp hc1).resolve_left hdet
    | ⟨2, _⟩ => exact (Int.mul_eq_zero.mp hc2).resolve_left hdet
    | ⟨3, _⟩ => exact (Int.mul_eq_zero.mp hc3).resolve_left hdet
  exact hk0 (hall0 k0)

/-- Helper: Constructive 4-pivot + dual-basis extraction for any rank-4 matrix `U : Fin 6 → Fin 4 → Int`. -/
private theorem tdsExtractDualBasis4 (U : Fin 6 → Fin 4 → Int)
    (hfull : ∀ a : Fin 4 → Int, (∀ r : Fin 6, tdsDot4 (U r) a = 0) → ∀ i : Fin 4, a i = 0) :
    ∃ (p : Fin 4 → Fin 6) (A : Fin 4 → Fin 4 → Int),
      (∀ i j : Fin 4, i ≠ j → p i ≠ p j) ∧
      (∀ i j : Fin 4, i ≠ j → tdsDot4 (U (p i)) (A j) = 0) ∧
      (∀ j : Fin 4, tdsDot4 (U (p j)) (A j) ≠ 0) := by
  -- Step 1: pivot p0 on column 0
  cases hf0 : findNonzero (fun r : Fin 6 => U r 0) with
  | none =>
    exfalso
    have h0 := findNonzero_none hf0
    have ha := hfull (stdBasis 0) (fun r => by rw [tdsDot4_eq]; simp [stdBasis, h0 r]) 0
    simp [stdBasis] at ha
  | some p0 =>
    have hp0 : U p0 0 ≠ 0 := findNonzero_some (f := fun r : Fin 6 => U r 0) hf0
    let U1 : Fin 6 → Fin 4 → Int := fun r j =>
      if j = (0 : Fin 4) then 0 else U p0 0 * U r j - U r 0 * U p0 j
    have hU1_eq : ∀ r a, tdsDot4 (U1 r) a = U p0 0 * tdsDot4 (U r) a - U r 0 * tdsDot4 (U p0) a := by
      intro r a
      rw [tdsDot4_eq, tdsDot4_eq, tdsDot4_eq]
      simp only [U1, ↓reduceIte, show (1 : Fin 4) ≠ 0 by decide, show (2 : Fin 4) ≠ 0 by decide,
        show (3 : Fin 4) ≠ 0 by decide, Int.sub_mul, Int.mul_add, Int.zero_mul, Int.zero_add]
      have q0 : U p0 0 * (U r 0 * a 0) = U r 0 * (U p0 0 * a 0) := by
        rw [← Int.mul_assoc, Int.mul_comm (U p0 0) (U r 0), Int.mul_assoc]
      have q1 : U p0 0 * U r 1 * a 1 = U p0 0 * (U r 1 * a 1) := Int.mul_assoc _ _ _
      have q2 : U p0 0 * U r 2 * a 2 = U p0 0 * (U r 2 * a 2) := Int.mul_assoc _ _ _
      have q3 : U p0 0 * U r 3 * a 3 = U p0 0 * (U r 3 * a 3) := Int.mul_assoc _ _ _
      have s1 : U r 0 * U p0 1 * a 1 = U r 0 * (U p0 1 * a 1) := Int.mul_assoc _ _ _
      have s2 : U r 0 * U p0 2 * a 2 = U r 0 * (U p0 2 * a 2) := Int.mul_assoc _ _ _
      have s3 : U r 0 * U p0 3 * a 3 = U r 0 * (U p0 3 * a 3) := Int.mul_assoc _ _ _
      rw [q0, q1, q2, q3, s1, s2, s3]; omega
    -- Step 2: pivot p1 on column 1 of U1
    cases hf1 : findNonzero (fun r : Fin 6 => U1 r 1) with
    | none =>
      exfalso
      have h1 := findNonzero_none hf1
      let a1 := subVec 0 (U p0) (stdBasis 1)
      have ha : ∀ r : Fin 6, tdsDot4 (U r) a1 = 0 := by
        intro r
        have hp := dot_subVec_push 0 (U p0) (U r) (stdBasis 1)
        change finSum (fun j : Fin 4 => U r j * a1 j) = 0
        rw [hp]
        change tdsDot4 (U1 r) (stdBasis 1) = 0
        rw [tdsDot4_eq]; simp [stdBasis, h1 r]
      have h1z := hfull a1 ha 1
      have h1v : a1 1 = U p0 0 := by
        show subVec 0 (U p0) (stdBasis 1) 1 = U p0 0
        rw [subVec_ne 0 (U p0) _ (by decide)]; simp [stdBasis]
      exact hp0 (h1v.symm.trans h1z)
    | some p1 =>
      have hp1 : U1 p1 1 ≠ 0 := findNonzero_some (f := fun r : Fin 6 => U1 r 1) hf1
      have h10 : p1 ≠ p0 := by
        intro heq; rw [heq] at hp1; apply hp1
        simp only [U1, show (1 : Fin 4) ≠ 0 by decide, ↓reduceIte]; omega
      let U2 : Fin 6 → Fin 4 → Int := fun r j =>
        if j = (1 : Fin 4) then 0 else U1 p1 1 * U1 r j - U1 r 1 * U1 p1 j
      have hU2_0 : ∀ r, U2 r 0 = 0 := by
        intro r; simp [U2, U1]
      have hU2_eq : ∀ r a, tdsDot4 (U2 r) a = U1 p1 1 * tdsDot4 (U1 r) a - U1 r 1 * tdsDot4 (U1 p1) a := by
        intro r a
        rw [tdsDot4_eq, tdsDot4_eq, tdsDot4_eq]
        have z0r : U1 r 0 = 0 := by simp [U1]
        have z0p : U1 p1 0 = 0 := by simp [U1]
        have z20 : U2 r 0 = 0 := hU2_0 r
        have z21 : U2 r 1 = 0 := by simp [U2]
        have d22 : U2 r 2 = U1 p1 1 * U1 r 2 - U1 r 1 * U1 p1 2 := by simp [U2]
        have d23 : U2 r 3 = U1 p1 1 * U1 r 3 - U1 r 1 * U1 p1 3 := by simp [U2]
        rw [z0r, z0p, z20, z21, d22, d23]
        simp only [Int.zero_mul, Int.zero_add, Int.sub_mul, Int.mul_add]
        have q1 : U1 p1 1 * (U1 r 1 * a 1) = U1 r 1 * (U1 p1 1 * a 1) := by
          rw [← Int.mul_assoc, Int.mul_comm (U1 p1 1) (U1 r 1), Int.mul_assoc]
        have q2 : U1 p1 1 * U1 r 2 * a 2 = U1 p1 1 * (U1 r 2 * a 2) := Int.mul_assoc _ _ _
        have q3 : U1 p1 1 * U1 r 3 * a 3 = U1 p1 1 * (U1 r 3 * a 3) := Int.mul_assoc _ _ _
        have s2 : U1 r 1 * U1 p1 2 * a 2 = U1 r 1 * (U1 p1 2 * a 2) := Int.mul_assoc _ _ _
        have s3 : U1 r 1 * U1 p1 3 * a 3 = U1 r 1 * (U1 p1 3 * a 3) := Int.mul_assoc _ _ _
        rw [q1, q2, q3, s2, s3]; omega
      -- Step 3: pivot p2 on column 2 of U2
      cases hf2 : findNonzero (fun r : Fin 6 => U2 r 2) with
      | none =>
        exfalso
        have h2 := findNonzero_none hf2
        let a2 := subVec 0 (U p0) (subVec 1 (U1 p1) (stdBasis 2))
        have ha : ∀ r : Fin 6, tdsDot4 (U r) a2 = 0 := by
          intro r
          change finSum (fun j : Fin 4 => U r j * a2 j) = 0
          rw [dot_subVec_push 0 (U p0) (U r)]
          change finSum (fun j : Fin 4 => U1 r j * subVec 1 (U1 p1) (stdBasis 2) j) = 0
          rw [dot_subVec_push 1 (U1 p1) (U1 r)]
          change tdsDot4 (U2 r) (stdBasis 2) = 0
          rw [tdsDot4_eq]; simp [stdBasis, h2 r]
        have h2z := hfull a2 ha 2
        have h2v : a2 2 = U p0 0 * U1 p1 1 := by
          show subVec 0 (U p0) (subVec 1 (U1 p1) (stdBasis 2)) 2 = U p0 0 * U1 p1 1
          rw [subVec_ne 0 (U p0) _ (by decide), subVec_ne 1 (U1 p1) _ (by decide)]; simp [stdBasis]
        exact Int.mul_ne_zero hp0 hp1 (h2v.symm.trans h2z)
      | some p2 =>
        have hp2 : U2 p2 2 ≠ 0 := findNonzero_some (f := fun r : Fin 6 => U2 r 2) hf2
        have h20 : p2 ≠ p0 := by
          intro heq; rw [heq] at hp2; apply hp2
          have hu1z : ∀ j : Fin 4, U1 p0 j = 0 := fun j => by
            unfold U1; by_cases hj : j = 0
            · simp [hj]
            · simp [hj, Int.mul_comm]
          simp [U2, hu1z]
        have h21 : p2 ≠ p1 := by
          intro heq; rw [heq] at hp2; apply hp2
          simp only [U2, show (2 : Fin 4) ≠ 1 by decide, ↓reduceIte]; omega
        let U3 : Fin 6 → Fin 4 → Int := fun r j =>
          if j = (2 : Fin 4) then 0 else U2 p2 2 * U2 r j - U2 r 2 * U2 p2 j
        have hU3_eq : ∀ r a, tdsDot4 (U3 r) a = U2 p2 2 * tdsDot4 (U2 r) a - U2 r 2 * tdsDot4 (U2 p2) a := by
          intro r a
          rw [tdsDot4_eq, tdsDot4_eq, tdsDot4_eq]
          have z0 : U2 r 0 = 0 := hU2_0 r
          have z0p : U2 p2 0 = 0 := hU2_0 p2
          have z1 : U2 r 1 = 0 := by simp [U2]
          have z1p : U2 p2 1 = 0 := by simp [U2]
          simp only [U3, z0, z0p, z1, z1p, ↓reduceIte, show (0 : Fin 4) ≠ 2 by decide,
            show (1 : Fin 4) ≠ 2 by decide, show (3 : Fin 4) ≠ 2 by decide,
            Int.sub_mul, Int.mul_add, Int.zero_mul, Int.mul_zero, Int.zero_add, Int.sub_zero]
          have q2 : U2 p2 2 * (U2 r 2 * a 2) = U2 r 2 * (U2 p2 2 * a 2) := by
            rw [← Int.mul_assoc, Int.mul_comm (U2 p2 2) (U2 r 2), Int.mul_assoc]
          have q3 : U2 p2 2 * U2 r 3 * a 3 = U2 p2 2 * (U2 r 3 * a 3) := Int.mul_assoc _ _ _
          have s3 : U2 r 2 * U2 p2 3 * a 3 = U2 r 2 * (U2 p2 3 * a 3) := Int.mul_assoc _ _ _
          rw [q2, q3, s3]; omega
        -- Step 4: pivot p3 on column 3 of U3
        cases hf3 : findNonzero (fun r : Fin 6 => U3 r 3) with
        | none =>
          exfalso
          have h3 := findNonzero_none hf3
          let a3 := subVec 0 (U p0) (subVec 1 (U1 p1) (subVec 2 (U2 p2) (stdBasis 3)))
          have ha : ∀ r : Fin 6, tdsDot4 (U r) a3 = 0 := by
            intro r
            change finSum (fun j : Fin 4 => U r j * a3 j) = 0
            rw [dot_subVec_push 0 (U p0) (U r)]
            change finSum (fun j : Fin 4 => U1 r j * subVec 1 (U1 p1) (subVec 2 (U2 p2) (stdBasis 3)) j) = 0
            rw [dot_subVec_push 1 (U1 p1) (U1 r)]
            change finSum (fun j : Fin 4 => U2 r j * subVec 2 (U2 p2) (stdBasis 3) j) = 0
            rw [dot_subVec_push 2 (U2 p2) (U2 r)]
            change tdsDot4 (U3 r) (stdBasis 3) = 0
            rw [tdsDot4_eq]; simp [stdBasis, h3 r]
          have h3z := hfull a3 ha 3
          have h3v : a3 3 = U p0 0 * (U1 p1 1 * U2 p2 2) := by
            show subVec 0 (U p0) (subVec 1 (U1 p1) (subVec 2 (U2 p2) (stdBasis 3))) 3 = _
            rw [subVec_ne 0 (U p0) _ (by decide), subVec_ne 1 (U1 p1) _ (by decide),
                subVec_ne 2 (U2 p2) _ (by decide)]; simp [stdBasis]
          exact Int.mul_ne_zero hp0 (Int.mul_ne_zero hp1 hp2) (h3v.symm.trans h3z)
        | some p3 =>
          have hp3 : U3 p3 3 ≠ 0 := findNonzero_some (f := fun r : Fin 6 => U3 r 3) hf3
          have h30 : p3 ≠ p0 := by
            intro heq; rw [heq] at hp3; apply hp3
            have hu1z : ∀ j : Fin 4, U1 p0 j = 0 := fun j => by
              unfold U1; by_cases hj : j = 0
              · simp [hj]
              · simp [hj, Int.mul_comm]
            have hu2z : ∀ j : Fin 4, U2 p0 j = 0 := by
              intro j; unfold U2; by_cases hj : j = 1 <;> simp [hj, hu1z]
            simp [U3, hu2z]
          have h31 : p3 ≠ p1 := by
            intro heq; rw [heq] at hp3; apply hp3
            have hu2z : ∀ j : Fin 4, U2 p1 j = 0 := fun j => by
              unfold U2; by_cases hj : j = 1
              · simp [hj]
              · simp [hj, Int.mul_comm]
            simp [U3, hu2z]
          have h32 : p3 ≠ p2 := by
            intro heq; rw [heq] at hp3; apply hp3
            simp only [U3, show (3 : Fin 4) ≠ 2 by decide, ↓reduceIte]; omega
          -- 4-row kernel injectivity!
          have hker : ∀ a : Fin 4 → Int,
              tdsDot4 (U p0) a = 0 → tdsDot4 (U p1) a = 0 →
              tdsDot4 (U p2) a = 0 → tdsDot4 (U p3) a = 0 → ∀ i : Fin 4, a i = 0 := by
            intro a z0 z1 z2 z3
            have z1_1 : tdsDot4 (U1 p1) a = 0 := by rw [hU1_eq, z1, z0]; simp
            have z1_2 : tdsDot4 (U1 p2) a = 0 := by rw [hU1_eq, z2, z0]; simp
            have z1_3 : tdsDot4 (U1 p3) a = 0 := by rw [hU1_eq, z3, z0]; simp
            have z2_2 : tdsDot4 (U2 p2) a = 0 := by rw [hU2_eq, z1_2, z1_1]; simp
            have z2_3 : tdsDot4 (U2 p3) a = 0 := by rw [hU2_eq, z1_3, z1_1]; simp
            have z3_3 : tdsDot4 (U3 p3) a = 0 := by rw [hU3_eq, z2_3, z2_2]; simp
            have ha3 : a 3 = 0 := by
              rw [tdsDot4_eq] at z3_3
              have u30 : U3 p3 0 = 0 := by simp [U3, hU2_0]
              have u31 : U3 p3 1 = 0 := by simp [U3, U2]
              have u32 : U3 p3 2 = 0 := by simp [U3]
              rw [u30, u31, u32] at z3_3
              simp only [Int.zero_mul, Int.zero_add] at z3_3
              exact (Int.mul_eq_zero.mp z3_3).resolve_left hp3
            have ha2 : a 2 = 0 := by
              rw [tdsDot4_eq, ha3] at z2_2
              have u20 : U2 p2 0 = 0 := hU2_0 p2
              have u21 : U2 p2 1 = 0 := by simp [U2]
              rw [u20, u21] at z2_2
              simp only [Int.zero_mul, Int.mul_zero, Int.zero_add, Int.add_zero] at z2_2
              exact (Int.mul_eq_zero.mp z2_2).resolve_left hp2
            have ha1 : a 1 = 0 := by
              rw [tdsDot4_eq, ha2, ha3] at z1_1
              have u10 : U1 p1 0 = 0 := by simp [U1]
              rw [u10] at z1_1
              simp only [Int.zero_mul, Int.mul_zero, Int.zero_add, Int.add_zero] at z1_1
              exact (Int.mul_eq_zero.mp z1_1).resolve_left hp1
            have ha0 : a 0 = 0 := by
              rw [tdsDot4_eq, ha1, ha2, ha3] at z0
              simp only [Int.mul_zero, Int.add_zero] at z0
              exact (Int.mul_eq_zero.mp z0).resolve_left hp0
            intro i
            match i with
            | ⟨0, _⟩ => exact ha0
            | ⟨1, _⟩ => exact ha1
            | ⟨2, _⟩ => exact ha2
            | ⟨3, _⟩ => exact ha3
          let p : Fin 4 → Fin 6 := fun i =>
            match i with | ⟨0, _⟩ => p0 | ⟨1, _⟩ => p1 | ⟨2, _⟩ => p2 | ⟨3, _⟩ => p3
          have hpinj : ∀ i j : Fin 4, i ≠ j → p i ≠ p j := by
            intro i j hij
            match i, j with
            | ⟨0, _⟩, ⟨0, _⟩ => exact False.elim (hij rfl)
            | ⟨0, _⟩, ⟨1, _⟩ => exact h10.symm
            | ⟨0, _⟩, ⟨2, _⟩ => exact h20.symm
            | ⟨0, _⟩, ⟨3, _⟩ => exact h30.symm
            | ⟨1, _⟩, ⟨0, _⟩ => exact h10
            | ⟨1, _⟩, ⟨1, _⟩ => exact False.elim (hij rfl)
            | ⟨1, _⟩, ⟨2, _⟩ => exact h21.symm
            | ⟨1, _⟩, ⟨3, _⟩ => exact h31.symm
            | ⟨2, _⟩, ⟨0, _⟩ => exact h20
            | ⟨2, _⟩, ⟨1, _⟩ => exact h21
            | ⟨2, _⟩, ⟨2, _⟩ => exact False.elim (hij rfl)
            | ⟨2, _⟩, ⟨3, _⟩ => exact h32.symm
            | ⟨3, _⟩, ⟨0, _⟩ => exact h30
            | ⟨3, _⟩, ⟨1, _⟩ => exact h31
            | ⟨3, _⟩, ⟨2, _⟩ => exact h32
            | ⟨3, _⟩, ⟨3, _⟩ => exact False.elim (hij rfl)
          -- Construct dual basis vectors A0, A1, A2, A3 via 4 calls to exists_nontrivial_z_combo_of_lt!
          have mkDual : ∀ j : Fin 4, ∃ Aj : Fin 4 → Int,
              (∀ i : Fin 4, i ≠ j → tdsDot4 (U (p i)) Aj = 0) ∧ tdsDot4 (U (p j)) Aj ≠ 0 := by
            intro j
            rcases exists_nontrivial_z_combo_of_lt (R := 3) (K := 4) (by decide)
              (fun k col => U (p (skipIdx j k)) col) with ⟨Aj, ⟨c0, hc0⟩, hkill⟩
            have horth : ∀ i : Fin 4, i ≠ j → tdsDot4 (U (p i)) Aj = 0 := by
              intro i hij
              have hk := hkill (tdsUnskip j i hij)
              rw [tdsSkip_unskip] at hk
              unfold tdsDot4
              have hcomm : finSum (fun col : Fin 4 => U (p i) col * Aj col) =
                  finSum (fun col : Fin 4 => Aj col * U (p i) col) := by
                apply finSum_congr; intro col; exact Int.mul_comm _ _
              exact hcomm.trans hk
            refine ⟨Aj, horth, ?_⟩
            intro hzj
            have hall : ∀ i : Fin 4, tdsDot4 (U (p i)) Aj = 0 := by
              intro i
              by_cases hij : i = j
              · subst hij; exact hzj
              · exact horth i hij
            exact hc0 (hker Aj (hall 0) (hall 1) (hall 2) (hall 3) c0)
          rcases mkDual 0 with ⟨A0, hA0o, hA0n⟩
          rcases mkDual 1 with ⟨A1, hA1o, hA1n⟩
          rcases mkDual 2 with ⟨A2, hA2o, hA2n⟩
          rcases mkDual 3 with ⟨A3, hA3o, hA3n⟩
          let A : Fin 4 → Fin 4 → Int := fun j =>
            match j with | ⟨0, _⟩ => A0 | ⟨1, _⟩ => A1 | ⟨2, _⟩ => A2 | ⟨3, _⟩ => A3
          refine ⟨p, A, hpinj, ?_, ?_⟩
          · intro i j hij
            match j with
            | ⟨0, _⟩ => exact hA0o i hij
            | ⟨1, _⟩ => exact hA1o i hij
            | ⟨2, _⟩ => exact hA2o i hij
            | ⟨3, _⟩ => exact hA3o i hij
          · intro j
            match j with
            | ⟨0, _⟩ => exact hA0n
            | ⟨1, _⟩ => exact hA1n
            | ⟨2, _⟩ => exact hA2n
            | ⟨3, _⟩ => exact hA3n

/-- Helper: 3 linearly independent vectors in `Z^4` cannot be pairwise `tdsBilinDet`-orthogonal. -/
private theorem tdsNo3Isotropic (Y : Fin 3 → Fin 4 → Int)
    (hindep : ∀ c : Fin 3 → Int,
      (∀ col : Fin 4, c 0 * Y 0 col + c 1 * Y 1 col + c 2 * Y 2 col = 0) →
      c 0 = 0 ∧ c 1 = 0 ∧ c 2 = 0)
    (hiso : ∀ a b : Fin 3, tdsBilinDet (Y a) (Y b) = 0) : False := by
  have hlin : ∀ (c : Fin 3 → Int) (b : Fin 3),
      tdsBilinDet (fun col => c 0 * Y 0 col + c 1 * Y 1 col + c 2 * Y 2 col) (Y b) = 0 := by
    intro c b
    have h0 := hiso 0 b; have h1 := hiso 1 b; have h2 := hiso 2 b
    unfold tdsBilinDet at h0 h1 h2 ⊢
    have e : (c 0 * Y 0 0 + c 1 * Y 1 0 + c 2 * Y 2 0) * Y b 3 +
             (c 0 * Y 0 3 + c 1 * Y 1 3 + c 2 * Y 2 3) * Y b 0 -
             (c 0 * Y 0 1 + c 1 * Y 1 1 + c 2 * Y 2 1) * Y b 2 -
             (c 0 * Y 0 2 + c 1 * Y 1 2 + c 2 * Y 2 2) * Y b 1 =
             c 0 * (Y 0 0 * Y b 3 + Y 0 3 * Y b 0 - Y 0 1 * Y b 2 - Y 0 2 * Y b 1) +
             c 1 * (Y 1 0 * Y b 3 + Y 1 3 * Y b 0 - Y 1 1 * Y b 2 - Y 1 2 * Y b 1) +
             c 2 * (Y 2 0 * Y b 3 + Y 2 3 * Y b 0 - Y 2 1 * Y b 2 - Y 2 2 * Y b 1) := by
      simp only [Int.add_mul, Int.mul_add, Int.mul_sub, Int.mul_assoc]; omega
    rw [e, h0, h1, h2]; simp
  -- Find nonzero X in span(Y) with X 0 = 0, X 1 = 0
  rcases exists_nontrivial_z_combo_of_lt (R := 2) (K := 3) (by decide)
    (fun r k => match r with | ⟨0, _⟩ => Y k 0 | ⟨1, _⟩ => Y k 1) with ⟨cx, ⟨jx0, hjx0⟩, hkx⟩
  let X : Fin 4 → Int := fun col => cx 0 * Y 0 col + cx 1 * Y 1 col + cx 2 * Y 2 col
  have hX0 : X 0 = 0 := by
    have h := hkx 0; simp [finSum, Fin.succ] at h; change cx 0 * Y 0 0 + cx 1 * Y 1 0 + cx 2 * Y 2 0 = 0; omega
  have hX1 : X 1 = 0 := by
    have h := hkx 1; simp [finSum, Fin.succ] at h; change cx 0 * Y 0 1 + cx 1 * Y 1 1 + cx 2 * Y 2 1 = 0; omega
  have hX_nz : X 2 ≠ 0 ∨ X 3 ≠ 0 := by
    by_cases h2 : X 2 = 0
    · by_cases h3 : X 3 = 0
      · exfalso
        have hall : ∀ col : Fin 4, X col = 0 := fun col => match col with
          | ⟨0, _⟩ => hX0 | ⟨1, _⟩ => hX1 | ⟨2, _⟩ => h2 | ⟨3, _⟩ => h3
        rcases hindep cx hall with ⟨z0, z1, z2⟩
        match jx0 with | ⟨0, _⟩ => exact hjx0 z0 | ⟨1, _⟩ => exact hjx0 z1 | ⟨2, _⟩ => exact hjx0 z2
      · exact Or.inr h3
    · exact Or.inl h2
  have hrel01 : ∀ b : Fin 3, X 3 * Y b 0 = X 2 * Y b 1 := by
    intro b
    have h := hlin cx b
    change X 0 * Y b 3 + X 3 * Y b 0 - X 1 * Y b 2 - X 2 * Y b 1 = 0 at h
    rw [hX0, hX1] at h; simp at h; omega
  -- Find nonzero W in span(Y) with W 2 = 0, W 3 = 0
  rcases exists_nontrivial_z_combo_of_lt (R := 2) (K := 3) (by decide)
    (fun r k => match r with | ⟨0, _⟩ => Y k 2 | ⟨1, _⟩ => Y k 3) with ⟨cw, ⟨jw0, hjw0⟩, hkw⟩
  let W : Fin 4 → Int := fun col => cw 0 * Y 0 col + cw 1 * Y 1 col + cw 2 * Y 2 col
  have hW2 : W 2 = 0 := by
    have h := hkw 0; simp [finSum, Fin.succ] at h; change cw 0 * Y 0 2 + cw 1 * Y 1 2 + cw 2 * Y 2 2 = 0; omega
  have hW3 : W 3 = 0 := by
    have h := hkw 1; simp [finSum, Fin.succ] at h; change cw 0 * Y 0 3 + cw 1 * Y 1 3 + cw 2 * Y 2 3 = 0; omega
  have hW_nz : W 0 ≠ 0 ∨ W 1 ≠ 0 := by
    by_cases h0 : W 0 = 0
    · by_cases h1 : W 1 = 0
      · exfalso
        have hall : ∀ col : Fin 4, W col = 0 := fun col => match col with
          | ⟨0, _⟩ => h0 | ⟨1, _⟩ => h1 | ⟨2, _⟩ => hW2 | ⟨3, _⟩ => hW3
        rcases hindep cw hall with ⟨z0, z1, z2⟩
        match jw0 with | ⟨0, _⟩ => exact hjw0 z0 | ⟨1, _⟩ => exact hjw0 z1 | ⟨2, _⟩ => exact hjw0 z2
      · exact Or.inr h1
    · exact Or.inl h0
  have hrel23 : ∀ b : Fin 3, W 0 * Y b 3 = W 1 * Y b 2 := by
    intro b
    have h := hlin cw b
    change W 0 * Y b 3 + W 3 * Y b 0 - W 1 * Y b 2 - W 2 * Y b 1 = 0 at h
    rw [hW2, hW3] at h; simp at h; omega
  -- Pick 1 free coord from {0, 1} and 1 free coord from {2, 3}: 3 vectors cannot be independent!
  have finish : ∀ (iA iB : Fin 4),
      (∀ e : Fin 3 → Int,
        (e 0 * Y 0 iA + e 1 * Y 1 iA + e 2 * Y 2 iA = 0) →
        (e 0 * Y 0 iB + e 1 * Y 1 iB + e 2 * Y 2 iB = 0) →
        ∀ col : Fin 4, e 0 * Y 0 col + e 1 * Y 1 col + e 2 * Y 2 col = 0) → False := by
    intro iA iB hdet
    rcases exists_nontrivial_z_combo_of_lt (R := 2) (K := 3) (by decide)
      (fun r k => match r with | ⟨0, _⟩ => Y k iA | ⟨1, _⟩ => Y k iB) with ⟨ce, ⟨je0, hje0⟩, hke⟩
    have hA : ce 0 * Y 0 iA + ce 1 * Y 1 iA + ce 2 * Y 2 iA = 0 := by
      have h := hke 0; simp [finSum, Fin.succ] at h; omega
    have hB : ce 0 * Y 0 iB + ce 1 * Y 1 iB + ce 2 * Y 2 iB = 0 := by
      have h := hke 1; simp [finSum, Fin.succ] at h; omega
    rcases hindep ce (hdet ce hA hB) with ⟨z0, z1, z2⟩
    match je0 with | ⟨0, _⟩ => exact hje0 z0 | ⟨1, _⟩ => exact hje0 z1 | ⟨2, _⟩ => exact hje0 z2
  have propRel : ∀ (a b : Int) (c0 c1 : Fin 4), a ≠ 0 →
      (∀ k : Fin 3, a * Y k c0 = b * Y k c1) →
      ∀ (e : Fin 3 → Int),
        (e 0 * Y 0 c1 + e 1 * Y 1 c1 + e 2 * Y 2 c1 = 0) →
        (e 0 * Y 0 c0 + e 1 * Y 1 c0 + e 2 * Y 2 c0 = 0) := by
    intro a b c0 c1 ha hrel e he
    have hm : a * (e 0 * Y 0 c0 + e 1 * Y 1 c0 + e 2 * Y 2 c0) = 0 := by
      have h1 : a * (e 0 * Y 0 c0 + e 1 * Y 1 c0 + e 2 * Y 2 c0) =
          e 0 * (a * Y 0 c0) + e 1 * (a * Y 1 c0) + e 2 * (a * Y 2 c0) := by
        simp only [Int.mul_add]
        have t0 : a * (e 0 * Y 0 c0) = e 0 * (a * Y 0 c0) := by rw [← Int.mul_assoc, Int.mul_comm a (e 0), Int.mul_assoc]
        have t1 : a * (e 1 * Y 1 c0) = e 1 * (a * Y 1 c0) := by rw [← Int.mul_assoc, Int.mul_comm a (e 1), Int.mul_assoc]
        have t2 : a * (e 2 * Y 2 c0) = e 2 * (a * Y 2 c0) := by rw [← Int.mul_assoc, Int.mul_comm a (e 2), Int.mul_assoc]
        rw [t0, t1, t2]
      rw [h1, hrel 0, hrel 1, hrel 2]
      have h2 : e 0 * (b * Y 0 c1) + e 1 * (b * Y 1 c1) + e 2 * (b * Y 2 c1) =
          b * (e 0 * Y 0 c1 + e 1 * Y 1 c1 + e 2 * Y 2 c1) := by
        simp only [Int.mul_add]
        have t0 : e 0 * (b * Y 0 c1) = b * (e 0 * Y 0 c1) := by rw [← Int.mul_assoc, Int.mul_comm (e 0) b, Int.mul_assoc]
        have t1 : e 1 * (b * Y 1 c1) = b * (e 1 * Y 1 c1) := by rw [← Int.mul_assoc, Int.mul_comm (e 1) b, Int.mul_assoc]
        have t2 : e 2 * (b * Y 2 c1) = b * (e 2 * Y 2 c1) := by rw [← Int.mul_assoc, Int.mul_comm (e 2) b, Int.mul_assoc]
        rw [t0, t1, t2]
      rw [h2, he, Int.mul_zero]
    exact (Int.mul_eq_zero.mp hm).resolve_left ha
  rcases hX_nz with hX2 | hX3 <;> rcases hW_nz with hW0 | hW1
  · exact finish 0 2 (fun e h0 h2 col => match col with
      | ⟨0, _⟩ => h0
      | ⟨1, _⟩ => propRel (X 2) (X 3) 1 0 hX2 (fun k => (hrel01 k).symm) e h0
      | ⟨2, _⟩ => h2
      | ⟨3, _⟩ => propRel (W 0) (W 1) 3 2 hW0 hrel23 e h2)
  · exact finish 0 3 (fun e h0 h3 col => match col with
      | ⟨0, _⟩ => h0
      | ⟨1, _⟩ => propRel (X 2) (X 3) 1 0 hX2 (fun k => (hrel01 k).symm) e h0
      | ⟨2, _⟩ => propRel (W 1) (W 0) 2 3 hW1 (fun k => (hrel23 k).symm) e h3
      | ⟨3, _⟩ => h3)
  · exact finish 1 2 (fun e h1 h2 col => match col with
      | ⟨0, _⟩ => propRel (X 3) (X 2) 0 1 hX3 hrel01 e h1
      | ⟨1, _⟩ => h1
      | ⟨2, _⟩ => h2
      | ⟨3, _⟩ => propRel (W 0) (W 1) 3 2 hW0 hrel23 e h2)
  · exact finish 1 3 (fun e h1 h3 col => match col with
      | ⟨0, _⟩ => propRel (X 3) (X 2) 0 1 hX3 hrel01 e h1
      | ⟨1, _⟩ => h1
      | ⟨2, _⟩ => propRel (W 1) (W 0) 2 3 hW1 (fun k => (hrel23 k).symm) e h3
      | ⟨3, _⟩ => h3)

/-- Helper: A 2D plane `span(Y1, Y2)` of `2×2` matrices CANNOT be simultaneously killed on the right by a nonzero `B0`
    AND killed on the left output by a nonzero `C0`! -/
private theorem tdsNo3TermsFor2Plane (Y1 Y2 B0 C0 : Fin 4 → Int)
    (hYind : ∀ a b : Int, (∀ col : Fin 4, a * Y1 col + b * Y2 col = 0) → a = 0 ∧ b = 0)
    (hBnz : ∃ j : Fin 4, B0 j ≠ 0) (hCnz : ∃ k : Fin 4, C0 k ≠ 0)
    (hB1 : ∀ out : Fin 4, tdsMat222Mul Y1 B0 out = 0)
    (hB2 : ∀ out : Fin 4, tdsMat222Mul Y2 B0 out = 0)
    (hC1 : ∀ b : Fin 4 → Int, finSum (fun k : Fin 4 => C0 k * tdsMat222Mul Y1 b k) = 0)
    (hC2 : ∀ b : Fin 4 → Int, finSum (fun k : Fin 4 => C0 k * tdsMat222Mul Y2 b k) = 0) :
    False := by
  -- Extract nonzero column (bx, by_) of B0 annihilating all rows of Y1, Y2
  have hcol : ∃ bx by_ : Int, (bx ≠ 0 ∨ by_ ≠ 0) ∧
      Y1 0 * bx + Y1 1 * by_ = 0 ∧ Y1 2 * bx + Y1 3 * by_ = 0 ∧
      Y2 0 * bx + Y2 1 * by_ = 0 ∧ Y2 2 * bx + Y2 3 * by_ = 0 := by
    rcases hBnz with ⟨j, hj⟩
    match j with
    | ⟨0, _⟩ => exact ⟨B0 0, B0 2, Or.inl hj, hB1 0, hB1 2, hB2 0, hB2 2⟩
    | ⟨2, _⟩ => exact ⟨B0 0, B0 2, Or.inr hj, hB1 0, hB1 2, hB2 0, hB2 2⟩
    | ⟨1, _⟩ => exact ⟨B0 1, B0 3, Or.inl hj, hB1 1, hB1 3, hB2 1, hB2 3⟩
    | ⟨3, _⟩ => exact ⟨B0 1, B0 3, Or.inr hj, hB1 1, hB1 3, hB2 1, hB2 3⟩
  rcases hcol with ⟨bx, by_, hbnz, e10, e12, e20, e22⟩
  -- Extract linear equations on C0 from plugging b = e0, e1, e2, e3
  have c1_0 := hC1 (stdBasis 0); have c1_1 := hC1 (stdBasis 1)
  have c1_2 := hC1 (stdBasis 2); have c1_3 := hC1 (stdBasis 3)
  have c2_0 := hC2 (stdBasis 0); have c2_1 := hC2 (stdBasis 1)
  have c2_2 := hC2 (stdBasis 2); have c2_3 := hC2 (stdBasis 3)
  simp [finSum, Fin.succ, tdsMat222Mul, stdBasis] at c1_0 c1_1 c1_2 c1_3 c2_0 c2_1 c2_2 c2_3
  -- Helper: if 2x2 determinant D = u1*v2 - v1*u2 ≠ 0 and x*u1 + y*v1 = 0, x*u2 + y*v2 = 0, then x = 0 ∧ y = 0
  have kill2 : ∀ u1 v1 u2 v2 x y : Int, u1 * v2 - v1 * u2 ≠ 0 →
      x * u1 + y * v1 = 0 → x * u2 + y * v2 = 0 → x = 0 ∧ y = 0 := by
    intro u1 v1 u2 v2 x y hD h1 h2
    have hx : (u1 * v2 - v1 * u2) * x = 0 := by
      have t : v2 * (x * u1 + y * v1) - v1 * (x * u2 + y * v2) = 0 := by rw [h1, h2]; simp
      have t' : v2 * (x * u1 + y * v1) - v1 * (x * u2 + y * v2) = (u1 * v2 - v1 * u2) * x := by
        simp only [Int.mul_add, Int.sub_mul]
        have q1 : v2 * (x * u1) = u1 * v2 * x := by
          rw [Int.mul_comm x u1, ← Int.mul_assoc, Int.mul_comm v2 u1]
        have q2 : v2 * (y * v1) = v1 * (y * v2) := by
          rw [Int.mul_comm y v1, ← Int.mul_assoc, Int.mul_comm v2 v1, Int.mul_assoc, Int.mul_comm v2 y]
        have q3 : v1 * (x * u2) = v1 * u2 * x := by
          rw [Int.mul_comm x u2, ← Int.mul_assoc]
        rw [q1, q2, q3]; omega
      exact t'.symm.trans t
    have hy : (u1 * v2 - v1 * u2) * y = 0 := by
      have t : u1 * (x * u2 + y * v2) - u2 * (x * u1 + y * v1) = 0 := by rw [h1, h2]; simp
      have t' : u1 * (x * u2 + y * v2) - u2 * (x * u1 + y * v1) = (u1 * v2 - v1 * u2) * y := by
        simp only [Int.mul_add, Int.sub_mul]
        have q1 : u1 * (x * u2) = u2 * (x * u1) := by
          rw [Int.mul_comm x u2, ← Int.mul_assoc, Int.mul_comm u1 u2, Int.mul_assoc, Int.mul_comm u1 x]
        have q2 : u1 * (y * v2) = u1 * v2 * y := by
          rw [Int.mul_comm y v2, ← Int.mul_assoc]
        have q3 : u2 * (y * v1) = v1 * u2 * y := by
          rw [Int.mul_comm y v1, ← Int.mul_assoc, Int.mul_comm u2 v1]
        rw [q1, q2, q3]; omega
      exact t'.symm.trans t
    exact ⟨(Int.mul_eq_zero.mp hx).resolve_left hD, (Int.mul_eq_zero.mp hy).resolve_left hD⟩
  -- Helper: if a*u1 + b*u2 = 0 ∧ a*v1 + b*v2 = 0 → a = 0 ∧ b = 0, then u1*v2 - v1*u2 ≠ 0!
  have detNe : ∀ u1 v1 u2 v2 : Int,
      (∀ a b : Int, a * u1 + b * u2 = 0 → a * v1 + b * v2 = 0 → a = 0 ∧ b = 0) →
      u1 * v2 - v1 * u2 ≠ 0 := by
    intro u1 v1 u2 v2 hcomb hD0
    by_cases hu1 : u1 = 0
    · by_cases hv1 : v1 = 0
      · have hz := (hcomb 1 0 (by simp [hu1]) (by simp [hv1])).1; omega
      · have hv1u2 : v1 * u2 = 0 := by rw [hu1, Int.zero_mul, Int.zero_sub] at hD0; omega
        have hu2 : u2 = 0 := (Int.mul_eq_zero.mp hv1u2).resolve_left hv1
        have hz := (hcomb v2 (-v1) (by rw [hu1, hu2]; simp)
          (by rw [Int.neg_mul, Int.mul_comm v1 v2]; omega)).2
        exact hv1 (by omega)
    · have hz := (hcomb u2 (-u1)
        (by rw [Int.neg_mul, Int.mul_comm u1 u2]; omega)
        (by rw [Int.neg_mul, Int.mul_comm u2 v1]; omega)).2
      exact hu1 (by omega)
  rcases hbnz with hbx | hby
  · -- bx ≠ 0: cols {1, 3} determine cols {0, 2}, so D = Y1 1 * Y2 3 - Y1 3 * Y2 1 ≠ 0!
    have hD : Y1 1 * Y2 3 - Y1 3 * Y2 1 ≠ 0 := by
      apply detNe (Y1 1) (Y1 3) (Y2 1) (Y2 3)
      intro a b h1 h3
      have h0 : a * Y1 0 + b * Y2 0 = 0 := by
        have hm : (a * Y1 0 + b * Y2 0) * bx = 0 := by
          have t : a * (Y1 0 * bx + Y1 1 * by_) + b * (Y2 0 * bx + Y2 1 * by_) = 0 := by rw [e10, e20]; simp
          have t' : a * (Y1 0 * bx + Y1 1 * by_) + b * (Y2 0 * bx + Y2 1 * by_) =
              (a * Y1 0 + b * Y2 0) * bx + (a * Y1 1 + b * Y2 1) * by_ := by
            simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]; omega
          rw [t', h1, Int.zero_mul, Int.add_zero] at t; exact t
        exact (Int.mul_eq_zero.mp hm).resolve_right hbx
      have h2 : a * Y1 2 + b * Y2 2 = 0 := by
        have hm : (a * Y1 2 + b * Y2 2) * bx = 0 := by
          have t : a * (Y1 2 * bx + Y1 3 * by_) + b * (Y2 2 * bx + Y2 3 * by_) = 0 := by rw [e12, e22]; simp
          have t' : a * (Y1 2 * bx + Y1 3 * by_) + b * (Y2 2 * bx + Y2 3 * by_) =
              (a * Y1 2 + b * Y2 2) * bx + (a * Y1 3 + b * Y2 3) * by_ := by
            simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]; omega
          rw [t', h3, Int.zero_mul, Int.add_zero] at t; exact t
        exact (Int.mul_eq_zero.mp hm).resolve_right hbx
      exact hYind a b (fun col => match col with | ⟨0, _⟩ => h0 | ⟨1, _⟩ => h1 | ⟨2, _⟩ => h2 | ⟨3, _⟩ => h3)
    rcases kill2 (Y1 1) (Y1 3) (Y2 1) (Y2 3) (C0 0) (C0 2) hD c1_2 c2_2 with ⟨z0, z2⟩
    rcases kill2 (Y1 1) (Y1 3) (Y2 1) (Y2 3) (C0 1) (C0 3) hD c1_3 c2_3 with ⟨z1, z3⟩
    rcases hCnz with ⟨k, hk⟩
    match k with | ⟨0, _⟩ => exact hk z0 | ⟨1, _⟩ => exact hk z1 | ⟨2, _⟩ => exact hk z2 | ⟨3, _⟩ => exact hk z3
  · -- by_ ≠ 0: symmetric using cols {0, 2}!
    have hD : Y1 0 * Y2 2 - Y1 2 * Y2 0 ≠ 0 := by
      apply detNe (Y1 0) (Y1 2) (Y2 0) (Y2 2)
      intro a b h0 h2
      have h1 : a * Y1 1 + b * Y2 1 = 0 := by
        have hm : (a * Y1 1 + b * Y2 1) * by_ = 0 := by
          have t : a * (Y1 0 * bx + Y1 1 * by_) + b * (Y2 0 * bx + Y2 1 * by_) = 0 := by rw [e10, e20]; simp
          have t' : a * (Y1 0 * bx + Y1 1 * by_) + b * (Y2 0 * bx + Y2 1 * by_) =
              (a * Y1 0 + b * Y2 0) * bx + (a * Y1 1 + b * Y2 1) * by_ := by
            simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]; omega
          rw [t', h0, Int.zero_mul, Int.zero_add] at t; exact t
        exact (Int.mul_eq_zero.mp hm).resolve_right hby
      have h3 : a * Y1 3 + b * Y2 3 = 0 := by
        have hm : (a * Y1 3 + b * Y2 3) * by_ = 0 := by
          have t : a * (Y1 2 * bx + Y1 3 * by_) + b * (Y2 2 * bx + Y2 3 * by_) = 0 := by rw [e12, e22]; simp
          have t' : a * (Y1 2 * bx + Y1 3 * by_) + b * (Y2 2 * bx + Y2 3 * by_) =
              (a * Y1 2 + b * Y2 2) * bx + (a * Y1 3 + b * Y2 3) * by_ := by
            simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]; omega
          rw [t', h2, Int.zero_mul, Int.zero_add] at t; exact t
        exact (Int.mul_eq_zero.mp hm).resolve_right hby
      exact hYind a b (fun col => match col with | ⟨0, _⟩ => h0 | ⟨1, _⟩ => h1 | ⟨2, _⟩ => h2 | ⟨3, _⟩ => h3)
    rcases kill2 (Y1 0) (Y1 2) (Y2 0) (Y2 2) (C0 0) (C0 2) hD c1_0 c2_0 with ⟨z0, z2⟩
    rcases kill2 (Y1 0) (Y1 2) (Y2 0) (Y2 2) (C0 1) (C0 3) hD c1_1 c2_1 with ⟨z1, z3⟩
    rcases hCnz with ⟨k, hk⟩
    match k with | ⟨0, _⟩ => exact hk z0 | ⟨1, _⟩ => exact hk z1 | ⟨2, _⟩ => exact hk z2 | ⟨3, _⟩ => exact hk z3

/-- Constructive Winograd (1971) Scale-Invariant Lower Bound (`7 ≤ R`):
    NO integer bilinear scheme of rank `R ≤ 6` can compute `scale * <2, 2, 2>` (`scale ≠ 0`)!
    Zero `Classical.choice`, zero `sorry`, pure constructive `Int` arithmetic! -/
theorem mat222_scaled_int_rank_ge_7 {R : Nat} (S : BilinScheme 4 4 4 R)
    (scale : Int) (hscale : scale ≠ 0)
    (h : ∀ a b out, evalScheme S a b out = scale * tdsMat222Mul a b out) :
    7 ≤ R := by
  rcases Nat.lt_or_ge R 7 with hlt | hge
  · exfalso
    have hle6 : R ≤ 6 := Nat.lt_succ_iff.mp hlt
    rcases tdsPadTo S hle6 with ⟨S6, hS6⟩
    have hcomp : ∀ a b out, evalScheme S6 a b out = scale * tdsMat222Mul a b out :=
      fun a b out => (hS6 a b out).trans (h a b out)
    -- Step 1: U has full rank 4
    have hfull : ∀ a : Fin 4 → Int, (∀ r : Fin 6, tdsDot4 (S6.u r) a = 0) → ∀ i : Fin 4, a i = 0 := by
      intro a hall
      have h0 : ∀ b out, tdsMat222Mul a b out = 0 := by
        intro b out
        have hev : evalScheme S6 a b out = 0 := by
          unfold evalScheme
          have hz : finSum (fun r : Fin 6 => S6.w r out * (tdsDot4 (S6.u r) a * tdsDot4 (S6.v r) b)) =
              finSum (fun _ : Fin 6 => (0 : Int)) := by
            apply finSum_congr; intro r; rw [hall r, Int.zero_mul, Int.mul_zero]
          exact hz.trans finSum_zero
        rw [hcomp a b out] at hev
        exact (Int.mul_eq_zero.mp hev).resolve_left hscale
      let I2 : Fin 4 → Int := fun j => match j with | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 0 | ⟨2, _⟩ => 0 | ⟨3, _⟩ => 1
      intro i
      have hi := h0 I2 i
      match i with
      | ⟨0, _⟩ => simp [tdsMat222Mul, I2] at hi; exact hi
      | ⟨1, _⟩ => simp [tdsMat222Mul, I2] at hi; exact hi
      | ⟨2, _⟩ => simp [tdsMat222Mul, I2] at hi; exact hi
      | ⟨3, _⟩ => simp [tdsMat222Mul, I2] at hi; exact hi
    -- Step 2: Extract 4 distinct pivot rows p0..p3 and dual basis A0..A3, plus remaining 2 rows q0, q1
    rcases tdsExtractDualBasis4 S6.u hfull with ⟨p, A, hpinj, hAorth, hAdiag⟩
    rcases tdsPeel4_fin6 p hpinj with ⟨q0, q1, hq01, hq0p, hq1p, hpeel4⟩
    -- Step 3: Each A_j has det2(A_j) = 0 (kills 3 other pivots!)
    have hskip_inj : ∀ (j : Fin 4) (u v : Fin 3), u ≠ v → skipIdx j u ≠ skipIdx j v := by
      intro j u v huv heq
      apply huv; apply Fin.ext
      have hv := congrArg Fin.val heq
      unfold skipIdx at hv
      by_cases hu : u.val < j.val <;> by_cases hv' : v.val < j.val <;> simp [hu, hv'] at hv <;> omega
    have hAdet : ∀ j : Fin 4, tdsDet2 (A j) = 0 := by
      intro j
      by_cases hd : tdsDet2 (A j) = 0
      · exact hd
      · exfalso
        let i0 := skipIdx j 0; let i1 := skipIdx j 1; let i2 := skipIdx j 2
        exact tdsRank4Kill S6 scale hscale hcomp (A j) hd (p i0) (p i1) (p i2)
          (hpinj i1 i0 (hskip_inj j 1 0 (by decide)))
          (hpinj i2 i0 (hskip_inj j 2 0 (by decide)))
          (hpinj i2 i1 (hskip_inj j 2 1 (by decide)))
          (hAorth i0 j (skipIdx_ne j 0)) (hAorth i1 j (skipIdx_ne j 1)) (hAorth i2 j (skipIdx_ne j 2))
    -- Step 4: Each A_j must be hit by q0 or q1 (otherwise only 1 term p_j remains, contradicting rank(A_j*.) >= 2!)
    have hAhit : ∀ j : Fin 4, tdsDot4 (S6.u q0) (A j) ≠ 0 ∨ tdsDot4 (S6.u q1) (A j) ≠ 0 := by
      intro j
      by_cases h0 : tdsDot4 (S6.u q0) (A j) = 0
      · by_cases h1 : tdsDot4 (S6.u q1) (A j) = 0
        · exfalso
          -- Only term p j survives on A j!
          have h1term : ∀ b out, scale * tdsMat222Mul (A j) b out =
              S6.w (p j) out * (tdsDot4 (S6.u (p j)) (A j) * tdsDot4 (S6.v (p j)) b) := by
            intro b out
            rw [← hcomp]
            unfold evalScheme
            rw [hpeel4]
            have hz : ∀ i : Fin 4, i ≠ j → S6.w (p i) out * (tdsDot4 (S6.u (p i)) (A j) * tdsDot4 (S6.v (p i)) b) = 0 := by
              intro i hij; rw [hAorth i j hij]; simp
            change S6.w (p 0) out * (tdsDot4 (S6.u (p 0)) (A j) * tdsDot4 (S6.v (p 0)) b) +
                   S6.w (p 1) out * (tdsDot4 (S6.u (p 1)) (A j) * tdsDot4 (S6.v (p 1)) b) +
                   S6.w (p 2) out * (tdsDot4 (S6.u (p 2)) (A j) * tdsDot4 (S6.v (p 2)) b) +
                   S6.w (p 3) out * (tdsDot4 (S6.u (p 3)) (A j) * tdsDot4 (S6.v (p 3)) b) +
                   S6.w q0 out * (tdsDot4 (S6.u q0) (A j) * tdsDot4 (S6.v q0) b) +
                   S6.w q1 out * (tdsDot4 (S6.u q1) (A j) * tdsDot4 (S6.v q1) b) = _
            rw [h0, h1]
            have hdj : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by
              rcases j with ⟨v, hv⟩; match v, hv with | 0, _ => exact Or.inl rfl | 1, _ => exact Or.inr (Or.inl rfl) | 2, _ => exact Or.inr (Or.inr (Or.inl rfl)) | 3, _ => exact Or.inr (Or.inr (Or.inr rfl))
            rcases hdj with rfl | rfl | rfl | rfl
            · rw [hz 1 (by decide), hz 2 (by decide), hz 3 (by decide)]; simp
            · rw [hz 0 (by decide), hz 2 (by decide), hz 3 (by decide)]; simp
            · rw [hz 0 (by decide), hz 1 (by decide), hz 3 (by decide)]; simp
            · rw [hz 0 (by decide), hz 1 (by decide), hz 2 (by decide)]; simp
          -- A j is nonzero (since tdsDot4 (S6.u (p j)) (A j) ≠ 0)
          have hAnz : A j 0 ≠ 0 ∨ A j 1 ≠ 0 ∨ A j 2 ≠ 0 ∨ A j 3 ≠ 0 := by
            by_cases e0 : A j 0 = 0
            · by_cases e1 : A j 1 = 0
              · by_cases e2 : A j 2 = 0
                · by_cases e3 : A j 3 = 0
                  · exfalso; apply hAdiag j; rw [tdsDot4_eq, e0, e1, e2, e3]; simp
                  · exact Or.inr (Or.inr (Or.inr e3))
                · exact Or.inr (Or.inr (Or.inl e2))
              · exact Or.inr (Or.inl e1)
            · exact Or.inl e0
          -- For any 2 outputs (o0, o1), rank-1 implies w(p j) o1 * out_o0 - w(p j) o0 * out_o1 = 0
          have killPair : ∀ o0 o1 b0 b1,
              tdsMat222Mul (A j) b0 o0 ≠ 0 → tdsMat222Mul (A j) b0 o1 = 0 →
              tdsMat222Mul (A j) b1 o0 = 0 → tdsMat222Mul (A j) b1 o1 ≠ 0 → False := by
            intro o0 o1 b0 b1 h00 h01 h10 h11
            rcases exists_nontrivial_z_combo_of_lt (R := 1) (K := 2) (by decide)
              (fun _ k => match k with | ⟨0, _⟩ => S6.w (p j) o0 | ⟨1, _⟩ => S6.w (p j) o1) with
              ⟨c, ⟨k0, hk0⟩, hkc⟩
            have hrel := hkc 0; simp [finSum, Fin.succ] at hrel
            have hkillB : ∀ b, c 0 * tdsMat222Mul (A j) b o0 + c 1 * tdsMat222Mul (A j) b o1 = 0 := by
              intro b
              have hm : scale * (c 0 * tdsMat222Mul (A j) b o0 + c 1 * tdsMat222Mul (A j) b o1) = 0 := by
                rw [Int.mul_add]
                have s0 : scale * (c 0 * tdsMat222Mul (A j) b o0) = c 0 * (scale * tdsMat222Mul (A j) b o0) := by
                  rw [← Int.mul_assoc, Int.mul_comm scale (c 0), Int.mul_assoc]
                have s1 : scale * (c 1 * tdsMat222Mul (A j) b o1) = c 1 * (scale * tdsMat222Mul (A j) b o1) := by
                  rw [← Int.mul_assoc, Int.mul_comm scale (c 1), Int.mul_assoc]
                rw [s0, s1, h1term b o0, h1term b o1, ← Int.mul_assoc (c 0), ← Int.mul_assoc (c 1), ← Int.add_mul, hrel, Int.zero_mul]
              exact (Int.mul_eq_zero.mp hm).resolve_left hscale
            have z0 : c 0 = 0 := by
              have hb := hkillB b0; rw [h01, Int.mul_zero, Int.add_zero] at hb
              exact (Int.mul_eq_zero.mp hb).resolve_right h00
            have z1 : c 1 = 0 := by
              have hb := hkillB b1; rw [h10, Int.mul_zero, Int.zero_add] at hb
              exact (Int.mul_eq_zero.mp hb).resolve_right h11
            match k0 with | ⟨0, _⟩ => exact hk0 z0 | ⟨1, _⟩ => exact hk0 z1
          rcases hAnz with hA0 | hA1 | hA2 | hA3
          · exact killPair 0 1 (stdBasis 0) (stdBasis 1) (by simp [tdsMat222Mul, stdBasis]; exact hA0) (by simp [tdsMat222Mul, stdBasis]) (by simp [tdsMat222Mul, stdBasis]) (by simp [tdsMat222Mul, stdBasis]; exact hA0)
          · exact killPair 0 1 (stdBasis 2) (stdBasis 3) (by simp [tdsMat222Mul, stdBasis]; exact hA1) (by simp [tdsMat222Mul, stdBasis]) (by simp [tdsMat222Mul, stdBasis]) (by simp [tdsMat222Mul, stdBasis]; exact hA1)
          · exact killPair 2 3 (stdBasis 0) (stdBasis 1) (by simp [tdsMat222Mul, stdBasis]; exact hA2) (by simp [tdsMat222Mul, stdBasis]) (by simp [tdsMat222Mul, stdBasis]) (by simp [tdsMat222Mul, stdBasis]; exact hA2)
          · exact killPair 2 3 (stdBasis 2) (stdBasis 3) (by simp [tdsMat222Mul, stdBasis]; exact hA3) (by simp [tdsMat222Mul, stdBasis]) (by simp [tdsMat222Mul, stdBasis]) (by simp [tdsMat222Mul, stdBasis]; exact hA3)
        · exact Or.inr h1
      · exact Or.inl h0
    -- Step 5: If q hits BOTH A_i and A_j (i ≠ j), then tdsBilinDet (A i) (A j) = 0!
    have hPairIso : ∀ (q : Fin 6), (∀ i : Fin 4, q ≠ p i) →
        ∀ i j : Fin 4, i ≠ j → tdsDot4 (S6.u q) (A i) ≠ 0 → tdsDot4 (S6.u q) (A j) ≠ 0 →
        tdsBilinDet (A i) (A j) = 0 := by
      intro q hqp i j hij hci hcj
      let ci := tdsDot4 (S6.u q) (A i)
      let cj := tdsDot4 (S6.u q) (A j)
      let X : Fin 4 → Int := fun col => cj * A i col - ci * A j col
      have hdetX : tdsDet2 X = 0 := by
        by_cases hdx : tdsDet2 X = 0
        · exact hdx
        · exfalso
          -- Find the 2 indices k1, k2 in Fin 4 distinct from i and j!
          have htwo : ∃ k1 k2 : Fin 4, k1 ≠ k2 ∧ k1 ≠ i ∧ k1 ≠ j ∧ k2 ≠ i ∧ k2 ≠ j := by
            let u_j : Fin 3 := tdsUnskip i j hij.symm
            let k1 : Fin 4 := skipIdx i (skipIdx u_j 0)
            let k2 : Fin 4 := skipIdx i (skipIdx u_j 1)
            refine ⟨k1, k2, ?_, skipIdx_ne i _, ?_, skipIdx_ne i _, ?_⟩
            · intro heq
              have hstep : ∀ {k : Nat} {x : Fin (k + 1)} {u v : Fin k}, skipIdx x u = skipIdx x v → u = v := by
                intro k x u v hs; apply Fin.ext; have hv := congrArg Fin.val hs; unfold skipIdx at hv
                by_cases hu : u.val < x.val <;> by_cases hv' : v.val < x.val <;> simp [hu, hv'] at hv <;> omega
              exact (by decide : (0 : Fin 2) ≠ 1) (hstep (hstep heq))
            · intro heq; have h' : skipIdx i u_j = j := tdsSkip_unskip i j hij.symm
              have heq' : skipIdx i (skipIdx u_j 0) = skipIdx i u_j := heq.trans h'.symm
              have hstep : ∀ {k : Nat} {x : Fin (k + 1)} {u v : Fin k}, skipIdx x u = skipIdx x v → u = v := by
                intro k x u v hs; apply Fin.ext; have hv := congrArg Fin.val hs; unfold skipIdx at hv
                by_cases hu : u.val < x.val <;> by_cases hv' : v.val < x.val <;> simp [hu, hv'] at hv <;> omega
              exact skipIdx_ne u_j 0 (hstep heq')
            · intro heq; have h' : skipIdx i u_j = j := tdsSkip_unskip i j hij.symm
              have heq' : skipIdx i (skipIdx u_j 1) = skipIdx i u_j := heq.trans h'.symm
              have hstep : ∀ {k : Nat} {x : Fin (k + 1)} {u v : Fin k}, skipIdx x u = skipIdx x v → u = v := by
                intro k x u v hs; apply Fin.ext; have hv := congrArg Fin.val hs; unfold skipIdx at hv
                by_cases hu : u.val < x.val <;> by_cases hv' : v.val < x.val <;> simp [hu, hv'] at hv <;> omega
              exact skipIdx_ne u_j 1 (hstep heq')
          rcases htwo with ⟨k1, k2, hk12, hk1i, hk1j, hk2i, hk2j⟩
          have hz1 : tdsDot4 (S6.u (p k1)) X = 0 := by
            rw [tdsDot4_sub_lin, hAorth k1 i hk1i, hAorth k1 j hk1j]; simp
          have hz2 : tdsDot4 (S6.u (p k2)) X = 0 := by
            rw [tdsDot4_sub_lin, hAorth k2 i hk2i, hAorth k2 j hk2j]; simp
          have hzq : tdsDot4 (S6.u q) X = 0 := by
            rw [tdsDot4_sub_lin]; change cj * ci - ci * cj = 0; rw [Int.mul_comm cj ci]; omega
          exact tdsRank4Kill S6 scale hscale hcomp X hdx (p k1) (p k2) q
            (hpinj k2 k1 hk12.symm) (hqp k1) (hqp k2) hz1 hz2 hzq
      have hexp := tdsDet2_sub_lin (A i) (A j) cj ci
      change tdsDet2 X = _ at hexp
      rw [hdetX, hAdet i, hAdet j] at hexp
      simp only [Int.mul_zero, Int.add_zero, Int.zero_sub] at hexp
      have hneg0 : cj * ci * tdsBilinDet (A i) (A j) = 0 := by omega
      exact (Int.mul_eq_zero.mp hneg0).resolve_left (Int.mul_ne_zero hcj hci)
    -- Step 6: Neither q0 nor q1 can hit >= 3 of A0..A3!
    have hNo3Hit : ∀ (q : Fin 6), (∀ i : Fin 4, q ≠ p i) →
        ∀ (i0 i1 i2 : Fin 4), i0 ≠ i1 → i0 ≠ i2 → i1 ≠ i2 →
        tdsDot4 (S6.u q) (A i0) ≠ 0 → tdsDot4 (S6.u q) (A i1) ≠ 0 → tdsDot4 (S6.u q) (A i2) ≠ 0 → False := by
      intro q hqp i0 i1 i2 h01 h02 h12 hh0 hh1 hh2
      let Y : Fin 3 → Fin 4 → Int := fun k => match k with | ⟨0, _⟩ => A i0 | ⟨1, _⟩ => A i1 | ⟨2, _⟩ => A i2
      have hind : ∀ c : Fin 3 → Int,
          (∀ col : Fin 4, c 0 * Y 0 col + c 1 * Y 1 col + c 2 * Y 2 col = 0) →
          c 0 = 0 ∧ c 1 = 0 ∧ c 2 = 0 := by
        intro c hc
        have hdot : ∀ r : Fin 6, c 0 * tdsDot4 (S6.u r) (A i0) + c 1 * tdsDot4 (S6.u r) (A i1) +
            c 2 * tdsDot4 (S6.u r) (A i2) = 0 := by
          intro r
          have h1 := tdsDot4_lin (S6.u r) (fun col => c 0 * A i0 col + c 1 * A i1 col) (A i2) 1 (c 2)
          have h2 := tdsDot4_lin (S6.u r) (A i0) (A i1) (c 0) (c 1)
          have hz : tdsDot4 (S6.u r) (fun col => 1 * (c 0 * A i0 col + c 1 * A i1 col) + c 2 * A i2 col) = 0 := by
            rw [tdsDot4_eq]
            have z0 : 1 * (c 0 * A i0 0 + c 1 * A i1 0) + c 2 * A i2 0 = 0 := by have := hc 0; simp [Y] at this; omega
            have z1 : 1 * (c 0 * A i0 1 + c 1 * A i1 1) + c 2 * A i2 1 = 0 := by have := hc 1; simp [Y] at this; omega
            have z2 : 1 * (c 0 * A i0 2 + c 1 * A i1 2) + c 2 * A i2 2 = 0 := by have := hc 2; simp [Y] at this; omega
            have z3 : 1 * (c 0 * A i0 3 + c 1 * A i1 3) + c 2 * A i2 3 = 0 := by have := hc 3; simp [Y] at this; omega
            rw [z0, z1, z2, z3]; simp
          rw [hz, Int.one_mul, h2] at h1; exact h1.symm
        have z0 : c 0 = 0 := by
          have d := hdot (p i0); rw [hAorth i0 i1 h01, hAorth i0 i2 h02] at d; simp at d
          exact (Int.mul_eq_zero.mp d).resolve_right (hAdiag i0)
        have z1 : c 1 = 0 := by
          have d := hdot (p i1); rw [hAorth i1 i0 h01.symm, hAorth i1 i2 h12] at d; simp at d
          exact (Int.mul_eq_zero.mp d).resolve_right (hAdiag i1)
        have z2 : c 2 = 0 := by
          have d := hdot (p i2); rw [hAorth i2 i0 h02.symm, hAorth i2 i1 h12.symm] at d; simp at d
          exact (Int.mul_eq_zero.mp d).resolve_right (hAdiag i2)
        exact ⟨z0, z1, z2⟩
      have hiso : ∀ a b : Fin 3, tdsBilinDet (Y a) (Y b) = 0 := by
        intro a b
        have hdiag : ∀ j : Fin 4, tdsBilinDet (A j) (A j) = 0 := by
          intro j; have hd := hAdet j; unfold tdsDet2 at hd; unfold tdsBilinDet
          have e : A j 0 * A j 3 + A j 3 * A j 0 - A j 1 * A j 2 - A j 2 * A j 1 = 2 * (A j 0 * A j 3 - A j 1 * A j 2) := by
            rw [Int.mul_comm (A j 3) (A j 0), Int.mul_comm (A j 2) (A j 1)]; omega
          rw [e, hd]; simp
        match a, b with
        | ⟨0, _⟩, ⟨0, _⟩ => exact hdiag i0
        | ⟨1, _⟩, ⟨1, _⟩ => exact hdiag i1
        | ⟨2, _⟩, ⟨2, _⟩ => exact hdiag i2
        | ⟨0, _⟩, ⟨1, _⟩ => exact hPairIso q hqp i0 i1 h01 hh0 hh1
        | ⟨1, _⟩, ⟨0, _⟩ => exact hPairIso q hqp i1 i0 h01.symm hh1 hh0
        | ⟨0, _⟩, ⟨2, _⟩ => exact hPairIso q hqp i0 i2 h02 hh0 hh2
        | ⟨2, _⟩, ⟨0, _⟩ => exact hPairIso q hqp i2 i0 h02.symm hh2 hh0
        | ⟨1, _⟩, ⟨2, _⟩ => exact hPairIso q hqp i1 i2 h12 hh1 hh2
        | ⟨2, _⟩, ⟨1, _⟩ => exact hPairIso q hqp i2 i1 h12.symm hh2 hh1
      exact tdsNo3Isotropic Y hind hiso
    -- Step 7: Therefore there exist 2 distinct indices i1, i2 BOTH missed by q1!
    have h2miss : ∃ i1 i2 : Fin 4, i1 ≠ i2 ∧
        tdsDot4 (S6.u q1) (A i1) = 0 ∧ tdsDot4 (S6.u q1) (A i2) = 0 := by
      by_cases z0 : tdsDot4 (S6.u q1) (A 0) = 0
      · by_cases z1 : tdsDot4 (S6.u q1) (A 1) = 0
        · exact ⟨0, 1, by decide, z0, z1⟩
        · by_cases z2 : tdsDot4 (S6.u q1) (A 2) = 0
          · exact ⟨0, 2, by decide, z0, z2⟩
          · by_cases z3 : tdsDot4 (S6.u q1) (A 3) = 0
            · exact ⟨0, 3, by decide, z0, z3⟩
            · exact False.elim (hNo3Hit q1 hq1p 1 2 3 (by decide) (by decide) (by decide) z1 z2 z3)
      · by_cases z1 : tdsDot4 (S6.u q1) (A 1) = 0
        · by_cases z2 : tdsDot4 (S6.u q1) (A 2) = 0
          · exact ⟨1, 2, by decide, z1, z2⟩
          · by_cases z3 : tdsDot4 (S6.u q1) (A 3) = 0
            · exact ⟨1, 3, by decide, z1, z3⟩
            · exact False.elim (hNo3Hit q1 hq1p 0 2 3 (by decide) (by decide) (by decide) z0 z2 z3)
        · by_cases z2 : tdsDot4 (S6.u q1) (A 2) = 0
          · by_cases z3 : tdsDot4 (S6.u q1) (A 3) = 0
            · exact ⟨2, 3, by decide, z2, z3⟩
            · exact False.elim (hNo3Hit q1 hq1p 0 1 3 (by decide) (by decide) (by decide) z0 z1 z3)
          · exact False.elim (hNo3Hit q1 hq1p 0 1 2 (by decide) (by decide) (by decide) z0 z1 z2)
    rcases h2miss with ⟨i1, i2, hi12, hm1, hm2⟩
    -- Step 8: On A i1 and A i2, ONLY the 3 terms {p i1, p i2, q0} are active!
    have h3active : ∀ (k : Fin 4), (k = i1 ∨ k = i2) → ∀ b out,
        scale * tdsMat222Mul (A k) b out =
          S6.w (p i1) out * (tdsDot4 (S6.u (p i1)) (A k) * tdsDot4 (S6.v (p i1)) b) +
          S6.w (p i2) out * (tdsDot4 (S6.u (p i2)) (A k) * tdsDot4 (S6.v (p i2)) b) +
          S6.w q0 out * (tdsDot4 (S6.u q0) (A k) * tdsDot4 (S6.v q0) b) := by
      intro k hk b out
      rw [← hcomp]
      unfold evalScheme
      rw [hpeel4]
      have hmq1 : tdsDot4 (S6.u q1) (A k) = 0 := by rcases hk with rfl | rfl; exact hm1; exact hm2
      have hterm : ∀ i : Fin 4, i ≠ i1 → i ≠ i2 →
          S6.w (p i) out * (tdsDot4 (S6.u (p i)) (A k) * tdsDot4 (S6.v (p i)) b) = 0 := by
        intro i h1 h2
        have hne : i ≠ k := by rcases hk with rfl | rfl; exact h1; exact h2
        rw [hAorth i k hne]; simp
      let f : Fin 6 → Int := fun r => S6.w r out * (tdsDot4 (S6.u r) (A k) * tdsDot4 (S6.v r) b)
      change f (p 0) + f (p 1) + f (p 2) + f (p 3) + f q0 + f q1 = f (p i1) + f (p i2) + f q0
      have hfq1 : f q1 = 0 := by simp [f, hmq1]
      rw [hfq1, Int.add_zero]
      have hf0 : ∀ i : Fin 4, i ≠ i1 → i ≠ i2 → f (p i) = 0 := fun i h1 h2 => hterm i h1 h2
      have hdi1 : i1 = 0 ∨ i1 = 1 ∨ i1 = 2 ∨ i1 = 3 := by
        rcases i1 with ⟨v, hv⟩; match v, hv with | 0, _ => exact Or.inl rfl | 1, _ => exact Or.inr (Or.inl rfl) | 2, _ => exact Or.inr (Or.inr (Or.inl rfl)) | 3, _ => exact Or.inr (Or.inr (Or.inr rfl))
      have hdi2 : i2 = 0 ∨ i2 = 1 ∨ i2 = 2 ∨ i2 = 3 := by
        rcases i2 with ⟨v, hv⟩; match v, hv with | 0, _ => exact Or.inl rfl | 1, _ => exact Or.inr (Or.inl rfl) | 2, _ => exact Or.inr (Or.inr (Or.inl rfl)) | 3, _ => exact Or.inr (Or.inr (Or.inr rfl))
      rcases hdi1 with rfl | rfl | rfl | rfl <;> rcases hdi2 with rfl | rfl | rfl | rfl
      · exact False.elim (hi12 rfl)
      · rw [hf0 2 (by decide) (by decide), hf0 3 (by decide) (by decide)]; omega
      · rw [hf0 1 (by decide) (by decide), hf0 3 (by decide) (by decide)]; omega
      · rw [hf0 1 (by decide) (by decide), hf0 2 (by decide) (by decide)]; omega
      · rw [hf0 2 (by decide) (by decide), hf0 3 (by decide) (by decide)]; omega
      · exact False.elim (hi12 rfl)
      · rw [hf0 0 (by decide) (by decide), hf0 3 (by decide) (by decide)]; omega
      · rw [hf0 0 (by decide) (by decide), hf0 2 (by decide) (by decide)]; omega
      · rw [hf0 1 (by decide) (by decide), hf0 3 (by decide) (by decide)]; omega
      · rw [hf0 0 (by decide) (by decide), hf0 3 (by decide) (by decide)]; omega
      · exact False.elim (hi12 rfl)
      · rw [hf0 0 (by decide) (by decide), hf0 1 (by decide) (by decide)]; omega
      · rw [hf0 1 (by decide) (by decide), hf0 2 (by decide) (by decide)]; omega
      · rw [hf0 0 (by decide) (by decide), hf0 2 (by decide) (by decide)]; omega
      · rw [hf0 0 (by decide) (by decide), hf0 1 (by decide) (by decide)]; omega
      · exact False.elim (hi12 rfl)
    -- Step 9: Find nonzero B0 killing v_{p i1}, v_{p i2}, v_{q0}, and nonzero C0 killing w_{p i1}, w_{p i2}, w_{q0}!
    rcases exists_nontrivial_z_combo_of_lt (R := 3) (K := 4) (by decide)
      (fun r j => match r with | ⟨0, _⟩ => S6.v (p i1) j | ⟨1, _⟩ => S6.v (p i2) j | ⟨2, _⟩ => S6.v q0 j) with
      ⟨B0, hBnz, hBkill⟩
    rcases exists_nontrivial_z_combo_of_lt (R := 3) (K := 4) (by decide)
      (fun r j => match r with | ⟨0, _⟩ => S6.w (p i1) j | ⟨1, _⟩ => S6.w (p i2) j | ⟨2, _⟩ => S6.w q0 j) with
      ⟨C0, hCnz, hCkill⟩
    have hdotComm : ∀ (u x : Fin 4 → Int), tdsDot4 u x = finSum (fun j : Fin 4 => x j * u j) := by
      intro u x; unfold tdsDot4; apply finSum_congr; intro j; exact Int.mul_comm _ _
    have hB0_eq : ∀ k, (k = i1 ∨ k = i2) → ∀ out, tdsMat222Mul (A k) B0 out = 0 := by
      intro k hk out
      have hs := h3active k hk B0 out
      rw [hdotComm (S6.v (p i1)) B0, hdotComm (S6.v (p i2)) B0, hdotComm (S6.v q0) B0,
          hBkill 0, hBkill 1, hBkill 2] at hs
      simp at hs
      exact (Int.mul_eq_zero.mp hs).resolve_left hscale
    have hC0_eq : ∀ k, (k = i1 ∨ k = i2) → ∀ b, finSum (fun out : Fin 4 => C0 out * tdsMat222Mul (A k) b out) = 0 := by
      intro k hk b
      have hm : scale * finSum (fun out : Fin 4 => C0 out * tdsMat222Mul (A k) b out) = 0 := by
        rw [← finSum_mul_left]
        have h1 : finSum (fun out : Fin 4 => scale * (C0 out * tdsMat222Mul (A k) b out)) =
            finSum (fun out : Fin 4 => C0 out * (scale * tdsMat222Mul (A k) b out)) := by
          apply finSum_congr; intro out
          rw [← Int.mul_assoc, Int.mul_comm scale (C0 out), Int.mul_assoc]
        rw [h1]
        let t1 := tdsDot4 (S6.u (p i1)) (A k) * tdsDot4 (S6.v (p i1)) b
        let t2 := tdsDot4 (S6.u (p i2)) (A k) * tdsDot4 (S6.v (p i2)) b
        let t3 := tdsDot4 (S6.u q0) (A k) * tdsDot4 (S6.v q0) b
        have h2 : finSum (fun out : Fin 4 => C0 out * (scale * tdsMat222Mul (A k) b out)) =
            finSum (fun out : Fin 4 => C0 out * S6.w (p i1) out) * t1 +
            finSum (fun out : Fin 4 => C0 out * S6.w (p i2) out) * t2 +
            finSum (fun out : Fin 4 => C0 out * S6.w q0 out) * t3 := by
          rw [← finSum_mul_right, ← finSum_mul_right, ← finSum_mul_right, ← finSum_add, ← finSum_add]
          apply finSum_congr; intro out
          rw [h3active k hk b out]
          simp only [t1, t2, t3, Int.mul_add, Int.mul_assoc]
        rw [h2, hCkill 0, hCkill 1, hCkill 2]; simp
      exact (Int.mul_eq_zero.mp hm).resolve_left hscale
    have hYind : ∀ a b : Int, (∀ col : Fin 4, a * A i1 col + b * A i2 col = 0) → a = 0 ∧ b = 0 := by
      intro a b hab
      have hdot : ∀ r : Fin 6, a * tdsDot4 (S6.u r) (A i1) + b * tdsDot4 (S6.u r) (A i2) = 0 := by
        intro r
        have h := tdsDot4_lin (S6.u r) (A i1) (A i2) a b
        have hz : tdsDot4 (S6.u r) (fun col => a * A i1 col + b * A i2 col) = 0 := by
          rw [tdsDot4_eq, hab 0, hab 1, hab 2, hab 3]; simp
        exact h.symm.trans hz
      have za : a = 0 := by
        have d := hdot (p i1); rw [hAorth i1 i2 hi12] at d; simp at d
        exact (Int.mul_eq_zero.mp d).resolve_right (hAdiag i1)
      have zb : b = 0 := by
        have d := hdot (p i2); rw [hAorth i2 i1 hi12.symm] at d; simp at d
        exact (Int.mul_eq_zero.mp d).resolve_right (hAdiag i2)
      exact ⟨za, zb⟩
    exact tdsNo3TermsFor2Plane (A i1) (A i2) B0 C0 hYind hBnz hCnz
      (hB0_eq i1 (Or.inl rfl)) (hB0_eq i2 (Or.inr rfl))
      (hC0_eq i1 (Or.inl rfl)) (hC0_eq i2 (Or.inr rfl))
  · exact hge

/-- Constructive Winograd (1971) Lower Bound (`R_Z(<2, 2, 2>) ≥ 7`, matching Strassen's 7!). -/
theorem mat222_int_rank_ge_7 {R : Nat} (S : BilinScheme 4 4 4 R)
    (h : ∀ a b out, evalScheme S a b out = tdsMat222Mul a b out) :
    7 ≤ R :=
  mat222_scaled_int_rank_ge_7 S 1 (by decide) (fun a b out => by rw [h, Int.one_mul])

/-! ### Part 3: Constructive Sharp `UT4 × UT4` Lower Bound (`19 ≤ R`, matching `ut4_fast19_correct`!) -/

/-- Exact `UT4 × UT4` (`4×4` upper-triangular matrix multiplication) as a `10 × 10 → 10` bilinear map.
    Basis ordering: `0=(0,0), 1=(0,1), 2=(0,2), 3=(0,3), 4=(1,1), 5=(1,2), 6=(1,3), 7=(2,2), 8=(2,3), 9=(3,3)`. -/
def tdsUt4Mul (a b : Fin 10 → Int) : Fin 10 → Int
  | ⟨0, _⟩ => a 0 * b 0
  | ⟨1, _⟩ => a 0 * b 1 + a 1 * b 4
  | ⟨2, _⟩ => a 0 * b 2 + a 1 * b 5 + a 2 * b 7
  | ⟨3, _⟩ => a 0 * b 3 + a 1 * b 6 + a 2 * b 8 + a 3 * b 9
  | ⟨4, _⟩ => a 4 * b 4
  | ⟨5, _⟩ => a 4 * b 5 + a 5 * b 7
  | ⟨6, _⟩ => a 4 * b 6 + a 5 * b 8 + a 6 * b 9
  | ⟨7, _⟩ => a 7 * b 7
  | ⟨8, _⟩ => a 7 * b 8 + a 8 * b 9
  | ⟨9, _⟩ => a 9 * b 9

private theorem finSum_fin10 (f : Fin 10 → Int) :
    finSum f = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 := by
  show f 0 + (f 1 + (f 2 + (f 3 + (f 4 + (f 5 + (f 6 + (f 7 + (f 8 + (f 9 + 0))))))))) = _
  omega

/-- Constructive Sharp `UT4 × UT4` Lower Bound (`19 ≤ R` over `Int`!):
    Applies `substitution_kills_one_term` / `_v` / `rotate` through the exact 12-term substitution
    chain (`4 + 4 + 2 + 2 = 12` killed terms), leaving an exact scaled `<2, 2, 2>` core on
    `a ∈ {1,2,4,5}`, `b ∈ {5,6,7,8}`, `out ∈ {2,3,5,6}`, then invokes `mat222_scaled_int_rank_ge_7`
    to prove `12 + 7 = 19 ≤ R` — sealing `R_Z(UT4) = 19` with zero gap! -/
theorem ut4_int_rank_ge_19 {R : Nat} (S : BilinScheme 10 10 10 R)
    (h : ∀ a b out, evalScheme S a b out = tdsUt4Mul a b out) :
    19 ≤ R := by
  -- Phase 1 (4 steps): Kill b0, b1, b2, b3 via a = e0
  have hb0_act : ∃ a b out, evalScheme S a b out ≠ 0 ∧ ∀ j, j ≠ (0 : Fin 10) → b j = 0 := by
    refine ⟨stdBasis 0, stdBasis 0, 0, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩; rw [h]; decide
  rcases substitution_kills_one_term_v S 0 hb0_act with ⟨R1, hR1, d1, hd1, v1, hv1, S1, hS1⟩
  have hb1_act : ∃ a b out, evalScheme S1 a b out ≠ 0 ∧ ∀ j, j ≠ (1 : Fin 10) → b j = 0 := by
    refine ⟨stdBasis 0, stdBasis 1, 1, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS1, h]
    have h1 : subVec 0 v1 (stdBasis 1) 1 = d1 := by rw [subVec_ne 0 v1 _ (by decide), hv1]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h1]; exact hd1
  rcases substitution_kills_one_term_v S1 1 hb1_act with ⟨R2, hR2, d2, hd2, v2, hv2, S2, hS2⟩
  have hb2_act : ∃ a b out, evalScheme S2 a b out ≠ 0 ∧ ∀ j, j ≠ (2 : Fin 10) → b j = 0 := by
    refine ⟨stdBasis 0, stdBasis 2, 2, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS2, hS1, h]
    have h2 : subVec 0 v1 (subVec 1 v2 (stdBasis 2)) 2 = d1 * d2 := by
      rw [subVec_ne 0 v1 _ (by decide), subVec_ne 1 v2 _ (by decide), hv1, hv2]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h2]; exact ⟨hd1, hd2⟩
  rcases substitution_kills_one_term_v S2 2 hb2_act with ⟨R3, hR3, d3, hd3, v3, hv3, S3, hS3⟩
  have hb3_act : ∃ a b out, evalScheme S3 a b out ≠ 0 ∧ ∀ j, j ≠ (3 : Fin 10) → b j = 0 := by
    refine ⟨stdBasis 0, stdBasis 3, 3, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS3, hS2, hS1, h]
    have h3 : subVec 0 v1 (subVec 1 v2 (subVec 2 v3 (stdBasis 3))) 3 = d1 * (d2 * d3) := by
      rw [subVec_ne 0 v1 _ (by decide), subVec_ne 1 v2 _ (by decide), subVec_ne 2 v3 _ (by decide),
          hv1, hv2, hv3]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h3]; exact ⟨hd1, hd2, hd3⟩
  rcases substitution_kills_one_term_v S3 3 hb3_act with ⟨R4, hR4, d4, hd4, v4, hv4, S4, hS4⟩
  let cB : Int := d1 * (d2 * (d3 * d4))
  have hcB : cB ≠ 0 := Int.mul_ne_zero hd1 (Int.mul_ne_zero hd2 (Int.mul_ne_zero hd3 hd4))
  have hS4_eq : ∀ a b out, a 0 = 0 → evalScheme S4 a b out = cB * tdsUt4Mul a b out := by
    intro a b out ha0
    rw [hS4, hS3, hS2, hS1, h]
    have hbg : ∀ j : Fin 10, j ≠ 0 → j ≠ 1 → j ≠ 2 → j ≠ 3 →
        subVec 0 v1 (subVec 1 v2 (subVec 2 v3 (subVec 3 v4 b))) j = cB * b j := by
      intro j n0 n1 n2 n3
      rw [subVec_ne 0 v1 _ n0, subVec_ne 1 v2 _ n1, subVec_ne 2 v3 _ n2, subVec_ne 3 v4 _ n3,
          hv1, hv2, hv3, hv4]
      simp only [cB, Int.mul_assoc]
    have hb4 := hbg 4 (by decide) (by decide) (by decide) (by decide)
    have hb5 := hbg 5 (by decide) (by decide) (by decide) (by decide)
    have hb6 := hbg 6 (by decide) (by decide) (by decide) (by decide)
    have hb7 := hbg 7 (by decide) (by decide) (by decide) (by decide)
    have hb8 := hbg 8 (by decide) (by decide) (by decide) (by decide)
    have hb9 := hbg 9 (by decide) (by decide) (by decide) (by decide)
    have comm : ∀ x y : Int, x * (cB * y) = cB * (x * y) := fun x y => by
      rw [← Int.mul_assoc, Int.mul_comm x cB, Int.mul_assoc]
    match out with
    | ⟨0, _⟩ => simp only [tdsUt4Mul, ha0, Int.zero_mul, Int.mul_zero]
    | ⟨1, _⟩ => simp only [tdsUt4Mul, ha0, hb4, Int.zero_mul, Int.zero_add]; exact comm _ _
    | ⟨2, _⟩ => simp only [tdsUt4Mul, ha0, hb5, hb7, Int.zero_mul, Int.zero_add, Int.mul_add, comm]
    | ⟨3, _⟩ => simp only [tdsUt4Mul, ha0, hb6, hb8, hb9, Int.zero_mul, Int.zero_add, Int.mul_add, comm]
    | ⟨4, _⟩ => simp only [tdsUt4Mul, hb4]; exact comm _ _
    | ⟨5, _⟩ => simp only [tdsUt4Mul, hb5, hb7, Int.mul_add, comm]
    | ⟨6, _⟩ => simp only [tdsUt4Mul, hb6, hb8, hb9, Int.mul_add, comm]
    | ⟨7, _⟩ => simp only [tdsUt4Mul, hb7]; exact comm _ _
    | ⟨8, _⟩ => simp only [tdsUt4Mul, hb8, hb9, Int.mul_add, comm]
    | ⟨9, _⟩ => simp only [tdsUt4Mul, hb9]; exact comm _ _
  -- Phase 2 (4 steps): Kill a3, a6, a8, a9 via b = e9
  have ha3_act : ∃ a b out, evalScheme S4 a b out ≠ 0 ∧ ∀ j, j ≠ (3 : Fin 10) → a j = 0 := by
    refine ⟨stdBasis 3, stdBasis 9, 3, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS4_eq _ _ _ (by decide)]; simp [tdsUt4Mul, stdBasis]; exact hcB
  rcases substitution_kills_one_term S4 3 ha3_act with ⟨R5, hR5, d5, hd5, u5, hu5, S5, hS5⟩
  have ha6_act : ∃ a b out, evalScheme S5 a b out ≠ 0 ∧ ∀ j, j ≠ (6 : Fin 10) → a j = 0 := by
    refine ⟨stdBasis 6, stdBasis 9, 6, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS5]
    have ha0 : subVec 3 u5 (stdBasis 6) 0 = 0 := by rw [subVec_ne 3 u5 _ (by decide)]; simp [stdBasis]
    rw [hS4_eq _ _ _ ha0]
    have h4 : subVec 3 u5 (stdBasis 6) 4 = 0 := by rw [subVec_ne 3 u5 _ (by decide)]; simp [stdBasis]
    have h5 : subVec 3 u5 (stdBasis 6) 5 = 0 := by rw [subVec_ne 3 u5 _ (by decide)]; simp [stdBasis]
    have h6 : subVec 3 u5 (stdBasis 6) 6 = d5 := by rw [subVec_ne 3 u5 _ (by decide), hu5]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h4, h5, h6]; exact ⟨hcB, hd5⟩
  rcases substitution_kills_one_term S5 6 ha6_act with ⟨R6, hR6, d6, hd6, u6, hu6, S6, hS6⟩
  have ha8_act : ∃ a b out, evalScheme S6 a b out ≠ 0 ∧ ∀ j, j ≠ (8 : Fin 10) → a j = 0 := by
    refine ⟨stdBasis 8, stdBasis 9, 8, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS6, hS5]
    have ha0 : subVec 3 u5 (subVec 6 u6 (stdBasis 8)) 0 = 0 := by
      rw [subVec_ne 3 u5 _ (by decide), subVec_ne 6 u6 _ (by decide)]; simp [stdBasis]
    rw [hS4_eq _ _ _ ha0]
    have h7 : subVec 3 u5 (subVec 6 u6 (stdBasis 8)) 7 = 0 := by
      rw [subVec_ne 3 u5 _ (by decide), subVec_ne 6 u6 _ (by decide)]; simp [stdBasis]
    have h8 : subVec 3 u5 (subVec 6 u6 (stdBasis 8)) 8 = d5 * d6 := by
      rw [subVec_ne 3 u5 _ (by decide), subVec_ne 6 u6 _ (by decide), hu5, hu6]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h7, h8]; exact ⟨hcB, hd5, hd6⟩
  rcases substitution_kills_one_term S6 8 ha8_act with ⟨R7, hR7, d7, hd7, u7, hu7, S7, hS7⟩
  have ha9_act : ∃ a b out, evalScheme S7 a b out ≠ 0 ∧ ∀ j, j ≠ (9 : Fin 10) → a j = 0 := by
    refine ⟨stdBasis 9, stdBasis 9, 9, ?_, fun j hj => by unfold stdBasis; simp [hj]⟩
    rw [hS7, hS6, hS5]
    have ha0 : subVec 3 u5 (subVec 6 u6 (subVec 8 u7 (stdBasis 9))) 0 = 0 := by
      rw [subVec_ne 3 u5 _ (by decide), subVec_ne 6 u6 _ (by decide), subVec_ne 8 u7 _ (by decide)]; simp [stdBasis]
    rw [hS4_eq _ _ _ ha0]
    have h9 : subVec 3 u5 (subVec 6 u6 (subVec 8 u7 (stdBasis 9))) 9 = d5 * (d6 * d7) := by
      rw [subVec_ne 3 u5 _ (by decide), subVec_ne 6 u6 _ (by decide), subVec_ne 8 u7 _ (by decide),
          hu5, hu6, hu7]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h9]; exact ⟨hcB, hd5, hd6, hd7⟩
  rcases substitution_kills_one_term S7 9 ha9_act with ⟨R8, hR8, d8, hd8, u8, hu8, S8, hS8⟩
  let cA : Int := d5 * (d6 * (d7 * d8))
  let cBA : Int := cB * cA
  have hcA : cA ≠ 0 := Int.mul_ne_zero hd5 (Int.mul_ne_zero hd6 (Int.mul_ne_zero hd7 hd8))
  have hcBA : cBA ≠ 0 := Int.mul_ne_zero hcB hcA
  have hS8_eq : ∀ a b out, a 0 = 0 → b 9 = 0 → evalScheme S8 a b out = cBA * tdsUt4Mul a b out := by
    intro a b out ha0 hb9
    rw [hS8, hS7, hS6, hS5]
    have hag : ∀ j : Fin 10, j ≠ 3 → j ≠ 6 → j ≠ 8 → j ≠ 9 →
        subVec 3 u5 (subVec 6 u6 (subVec 8 u7 (subVec 9 u8 a))) j = cA * a j := by
      intro j n3 n6 n8 n9
      rw [subVec_ne 3 u5 _ n3, subVec_ne 6 u6 _ n6, subVec_ne 8 u7 _ n8, subVec_ne 9 u8 _ n9,
          hu5, hu6, hu7, hu8]
      simp only [cA, Int.mul_assoc]
    have ha0' : subVec 3 u5 (subVec 6 u6 (subVec 8 u7 (subVec 9 u8 a))) 0 = 0 := by
      rw [hag 0 (by decide) (by decide) (by decide) (by decide), ha0, Int.mul_zero]
    rw [hS4_eq _ _ _ ha0']
    have ha1 := hag 1 (by decide) (by decide) (by decide) (by decide)
    have ha2 := hag 2 (by decide) (by decide) (by decide) (by decide)
    have ha4 := hag 4 (by decide) (by decide) (by decide) (by decide)
    have ha5 := hag 5 (by decide) (by decide) (by decide) (by decide)
    have ha7 := hag 7 (by decide) (by decide) (by decide) (by decide)
    have reassoc : ∀ x y : Int, cB * (cA * x * y) = cBA * (x * y) := fun x y => by
      simp only [cBA, Int.mul_assoc]
    match out with
    | ⟨0, _⟩ => simp only [tdsUt4Mul, ha0, ha0', Int.zero_mul, Int.mul_zero]
    | ⟨1, _⟩ => simp only [tdsUt4Mul, ha0, ha0', ha1, Int.zero_mul, Int.zero_add]; exact reassoc _ _
    | ⟨2, _⟩ => simp only [tdsUt4Mul, ha0, ha0', ha1, ha2, Int.zero_mul, Int.zero_add, Int.mul_add, reassoc]
    | ⟨3, _⟩ => simp only [tdsUt4Mul, ha0, ha0', ha1, ha2, hb9, Int.zero_mul, Int.mul_zero, Int.zero_add, Int.add_zero, Int.mul_add, reassoc]
    | ⟨4, _⟩ => simp only [tdsUt4Mul, ha4]; exact reassoc _ _
    | ⟨5, _⟩ => simp only [tdsUt4Mul, ha4, ha5, Int.mul_add, reassoc]
    | ⟨6, _⟩ => simp only [tdsUt4Mul, ha4, ha5, hb9, Int.mul_zero, Int.add_zero, Int.mul_add, reassoc]
    | ⟨7, _⟩ => simp only [tdsUt4Mul, ha7]; exact reassoc _ _
    | ⟨8, _⟩ => simp only [tdsUt4Mul, ha7, hb9, Int.mul_zero, Int.add_zero]; exact reassoc _ _
    | ⟨9, _⟩ => simp only [tdsUt4Mul, hb9, Int.mul_zero]
  -- Phase 3 (4 steps): Rotate S8 (z becomes mode 0!) and kill z1, z4 (via b4=1), z7, z8 (via a7=1)!
  let S8r : BilinScheme 10 10 10 R8 := S8.rotate
  have hS8r_eq : ∀ z a j, a 0 = 0 → j ≠ (9 : Fin 10) →
      evalScheme S8r z a j = cBA * finSum (fun out : Fin 10 => z out * tdsUt4Mul a (stdBasis j) out) := by
    intro z a j ha0 hj9
    rw [evalScheme_rotate_eq]
    have hb9 : stdBasis j 9 = 0 := by unfold stdBasis; simp [hj9.symm]
    have hcongr : finSum (fun out : Fin 10 => z out * evalScheme S8 a (stdBasis j) out) =
        finSum (fun out : Fin 10 => cBA * (z out * tdsUt4Mul a (stdBasis j) out)) := by
      apply finSum_congr; intro out
      rw [hS8_eq a (stdBasis j) out ha0 hb9, ← Int.mul_assoc, Int.mul_comm (z out) cBA, Int.mul_assoc]
    rw [hcongr, finSum_mul_left]
  -- Step 9: Kill z1 via (z = e1, a = e1, j = 4)
  have hz1_act : ∃ z a j, evalScheme S8r z a j ≠ 0 ∧ ∀ q, q ≠ (1 : Fin 10) → z q = 0 := by
    refine ⟨stdBasis 1, stdBasis 1, 4, ?_, fun q hq => by unfold stdBasis; simp [hq]⟩
    rw [hS8r_eq _ _ _ (by decide) (by decide), finSum_fin10]
    simp [tdsUt4Mul, stdBasis]; exact hcBA
  rcases substitution_kills_one_term S8r 1 hz1_act with ⟨R9, hR9, d9, hd9, w9, hw9, S9, hS9⟩
  -- Step 10: Kill z4 via (z = e4, a = e4, j = 4)
  have hz4_act : ∃ z a j, evalScheme S9 z a j ≠ 0 ∧ ∀ q, q ≠ (4 : Fin 10) → z q = 0 := by
    refine ⟨stdBasis 4, stdBasis 4, 4, ?_, fun q hq => by unfold stdBasis; simp [hq]⟩
    rw [hS9, hS8r_eq _ _ _ (by decide) (by decide), finSum_fin10]
    have h4 : subVec 1 w9 (stdBasis 4) 4 = d9 := by rw [subVec_ne 1 w9 _ (by decide), hw9]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h4]; exact ⟨hcBA, hd9⟩
  rcases substitution_kills_one_term S9 4 hz4_act with ⟨R10, hR10, d10, hd10, w10, hw10, S10, hS10⟩
  -- Step 11: Kill z7 via (z = e7, a = e7, j = 7)
  have hz7_act : ∃ z a j, evalScheme S10 z a j ≠ 0 ∧ ∀ q, q ≠ (7 : Fin 10) → z q = 0 := by
    refine ⟨stdBasis 7, stdBasis 7, 7, ?_, fun q hq => by unfold stdBasis; simp [hq]⟩
    rw [hS10, hS9, hS8r_eq _ _ _ (by decide) (by decide), finSum_fin10]
    have h7 : subVec 1 w9 (subVec 4 w10 (stdBasis 7)) 7 = d9 * d10 := by
      rw [subVec_ne 1 w9 _ (by decide), subVec_ne 4 w10 _ (by decide), hw9, hw10]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h7]; exact ⟨hcBA, hd9, hd10⟩
  rcases substitution_kills_one_term S10 7 hz7_act with ⟨R11, hR11, d11, hd11, w11, hw11, S11, hS11⟩
  -- Step 12: Kill z8 via (z = e8, a = e7, j = 8)
  have hz8_act : ∃ z a j, evalScheme S11 z a j ≠ 0 ∧ ∀ q, q ≠ (8 : Fin 10) → z q = 0 := by
    refine ⟨stdBasis 8, stdBasis 7, 8, ?_, fun q hq => by unfold stdBasis; simp [hq]⟩
    rw [hS11, hS10, hS9, hS8r_eq _ _ _ (by decide) (by decide), finSum_fin10]
    have h8 : subVec 1 w9 (subVec 4 w10 (subVec 7 w11 (stdBasis 8))) 8 = d9 * (d10 * d11) := by
      rw [subVec_ne 1 w9 _ (by decide), subVec_ne 4 w10 _ (by decide), subVec_ne 7 w11 _ (by decide),
          hw9, hw10, hw11]; simp [stdBasis]
    simp [tdsUt4Mul, stdBasis, h8]; exact ⟨hcBA, hd9, hd10, hd11⟩
  rcases substitution_kills_one_term S11 8 hz8_act with ⟨R12, hR12, d12, hd12, w12, hw12, S12, hS12⟩
  -- Phase 4: Extract exact rank-R12 <2, 2, 2> scheme S_core from S12.rotate.rotate!
  -- Embedding indices: aIdx = [1, 2, 4, 5], bIdx = [5, 6, 7, 8], cIdx = [2, 3, 5, 6]
  let aIdx : Fin 4 → Fin 10 := fun i => match i with | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 2 | ⟨2, _⟩ => 4 | ⟨3, _⟩ => 5
  let bIdx : Fin 4 → Fin 10 := fun j => match j with | ⟨0, _⟩ => 5 | ⟨1, _⟩ => 6 | ⟨2, _⟩ => 7 | ⟨3, _⟩ => 8
  let cIdx : Fin 4 → Fin 10 := fun k => match k with | ⟨0, _⟩ => 2 | ⟨1, _⟩ => 3 | ⟨2, _⟩ => 5 | ⟨3, _⟩ => 6
  -- Note: S12 : BilinScheme 10 10 10 R12 has (u = z-mode, v = a-mode, w = b-mode)!
  -- So S_core with u = S12.v ∘ aIdx, v = S12.w ∘ bIdx, w = S12.u ∘ cIdx satisfies:
  --   evalScheme S_core a b out = finSum_j (b j * evalScheme S12 (stdBasis (cIdx out)) (embedA a) (bIdx j))!
  let S_core : BilinScheme 4 4 4 R12 := {
    u := fun r i => S12.v r (aIdx i)
    v := fun r j => S12.w r (bIdx j)
    w := fun r k => S12.u r (cIdx k)
  }
  let embedA : (Fin 4 → Int) → (Fin 10 → Int) := fun a q =>
    match q with | ⟨1, _⟩ => a 0 | ⟨2, _⟩ => a 1 | ⟨4, _⟩ => a 2 | ⟨5, _⟩ => a 3 | _ => 0
  let cW : Int := d9 * (d10 * (d11 * d12))
  let cAll : Int := cBA * cW
  have hcW : cW ≠ 0 := Int.mul_ne_zero hd9 (Int.mul_ne_zero hd10 (Int.mul_ne_zero hd11 hd12))
  have hcAll : cAll ≠ 0 := Int.mul_ne_zero hcBA hcW
  have hCore : ∀ a b out, evalScheme S_core a b out = cAll * tdsMat222Mul a b out := by
    intro a b out
    -- Relate evalScheme S_core a b out to ∑_{j:Fin 4} b j * evalScheme S12 (stdBasis (cIdx out)) (embedA a) (bIdx j)!
    have hlink : evalScheme S_core a b out =
        finSum (fun j : Fin 4 => b j * evalScheme S12 (stdBasis (cIdx out)) (embedA a) (bIdx j)) := by
      unfold evalScheme
      have h1 : finSum (fun j : Fin 4 => b j *
          finSum (fun r : Fin R12 => S12.w r (bIdx j) *
            (finSum (fun q : Fin 10 => S12.u r q * stdBasis (cIdx out) q) *
             finSum (fun q : Fin 10 => S12.v r q * embedA a q)))) =
          finSum (fun r : Fin R12 =>
            finSum (fun j : Fin 4 => b j * (S12.w r (bIdx j) *
              (finSum (fun q : Fin 10 => S12.u r q * stdBasis (cIdx out) q) *
               finSum (fun q : Fin 10 => S12.v r q * embedA a q))))) := by
        rw [← finSum_comm]
        apply finSum_congr; intro j; rw [finSum_mul_left]
      rw [h1]
      apply finSum_congr; intro r
      have hu : finSum (fun q : Fin 10 => S12.u r q * stdBasis (cIdx out) q) = S12.u r (cIdx out) := by
        rw [finSum_fin10]
        match out with
        | ⟨0, _⟩ => simp [cIdx, stdBasis]
        | ⟨1, _⟩ => simp [cIdx, stdBasis]
        | ⟨2, _⟩ => simp [cIdx, stdBasis]
        | ⟨3, _⟩ => simp [cIdx, stdBasis]
      have hv : finSum (fun q : Fin 10 => S12.v r q * embedA a q) =
          finSum (fun i : Fin 4 => S12.v r (aIdx i) * a i) := by
        rw [finSum_fin10]
        show S12.v r 0 * 0 + S12.v r 1 * a 0 + S12.v r 2 * a 1 + S12.v r 3 * 0 +
             S12.v r 4 * a 2 + S12.v r 5 * a 3 + S12.v r 6 * 0 + S12.v r 7 * 0 +
             S12.v r 8 * 0 + S12.v r 9 * 0 =
             S12.v r 1 * a 0 + (S12.v r 2 * a 1 + (S12.v r 4 * a 2 + (S12.v r 5 * a 3 + 0)))
        simp only [Int.mul_zero]; omega
      rw [hu, hv]
      have hpull : finSum (fun j : Fin 4 => b j * (S12.w r (bIdx j) *
          (S12.u r (cIdx out) * finSum (fun i : Fin 4 => S12.v r (aIdx i) * a i)))) =
          finSum (fun j : Fin 4 => (S12.w r (bIdx j) * b j) *
            (S12.u r (cIdx out) * finSum (fun i : Fin 4 => S12.v r (aIdx i) * a i))) := by
        apply finSum_congr; intro j
        rw [← Int.mul_assoc, Int.mul_comm (b j) (S12.w r (bIdx j))]
      rw [hpull, finSum_mul_right]
      let P := finSum (fun i : Fin 4 => S12.v r (aIdx i) * a i)
      let Q := finSum (fun j : Fin 4 => S12.w r (bIdx j) * b j)
      show S12.u r (cIdx out) * (P * Q) = Q * (S12.u r (cIdx out) * P)
      rw [Int.mul_comm Q, Int.mul_assoc]
    rw [hlink]
    -- Evaluate each term evalScheme S12 (stdBasis (cIdx out)) (embedA a) (bIdx j)
    have hZscale : ∀ (k : Fin 4) (q : Fin 10), q ≠ 1 → q ≠ 4 → q ≠ 7 → q ≠ 8 →
        subVec 1 w9 (subVec 4 w10 (subVec 7 w11 (subVec 8 w12 (stdBasis (cIdx k))))) q =
        cW * stdBasis (cIdx k) q := by
      intro k q n1 n4 n7 n8
      rw [subVec_ne 1 w9 _ n1, subVec_ne 4 w10 _ n4, subVec_ne 7 w11 _ n7, subVec_ne 8 w12 _ n8,
          hw9, hw10, hw11, hw12]
      simp only [cW, Int.mul_assoc]
    have hTerm : ∀ j : Fin 4,
        evalScheme S12 (stdBasis (cIdx out)) (embedA a) (bIdx j) =
        cAll * tdsUt4Mul (embedA a) (stdBasis (bIdx j)) (cIdx out) := by
      intro j
      rw [hS12, hS11, hS10, hS9]
      have hj9 : bIdx j ≠ (9 : Fin 10) := by
        have hdj : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by
          rcases j with ⟨v, hv⟩; match v, hv with | 0, _ => exact Or.inl rfl | 1, _ => exact Or.inr (Or.inl rfl) | 2, _ => exact Or.inr (Or.inr (Or.inl rfl)) | 3, _ => exact Or.inr (Or.inr (Or.inr rfl))
        rcases hdj with rfl | rfl | rfl | rfl <;> decide
      rw [hS8r_eq _ _ _ rfl hj9, finSum_fin10]
      have h0 := hZscale out 0 (by decide) (by decide) (by decide) (by decide)
      have h2 := hZscale out 2 (by decide) (by decide) (by decide) (by decide)
      have h3 := hZscale out 3 (by decide) (by decide) (by decide) (by decide)
      have h5 := hZscale out 5 (by decide) (by decide) (by decide) (by decide)
      have h6 := hZscale out 6 (by decide) (by decide) (by decide) (by decide)
      have h9 := hZscale out 9 (by decide) (by decide) (by decide) (by decide)
      -- Note tdsUt4Mul (embedA a) (stdBasis (bIdx j)) vanishes on outputs {0, 1, 4, 7, 8, 9}!
      have hz1 : tdsUt4Mul (embedA a) (stdBasis (bIdx j)) 1 = 0 := by
        match j with | ⟨0, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨1, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨2, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨3, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis]
      have hz4 : tdsUt4Mul (embedA a) (stdBasis (bIdx j)) 4 = 0 := by
        match j with | ⟨0, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨1, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨2, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨3, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis]
      have hz7 : tdsUt4Mul (embedA a) (stdBasis (bIdx j)) 7 = 0 := by
        match j with | ⟨0, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨1, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨2, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨3, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis]
      have hz8 : tdsUt4Mul (embedA a) (stdBasis (bIdx j)) 8 = 0 := by
        match j with | ⟨0, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨1, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨2, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis] | ⟨3, _⟩ => simp [tdsUt4Mul, embedA, bIdx, stdBasis]
      rw [h0, h2, h3, h5, h6, h9, hz1, hz4, hz7, hz8]
      match out with
      | ⟨0, _⟩ => simp only [cIdx, stdBasis, ↓reduceIte, show (0:Fin 10)≠2 by decide, show (3:Fin 10)≠2 by decide, show (5:Fin 10)≠2 by decide, show (6:Fin 10)≠2 by decide, show (9:Fin 10)≠2 by decide, Int.mul_zero, Int.zero_mul, Int.mul_one, Int.zero_add, Int.add_zero, cAll, Int.mul_assoc]
      | ⟨1, _⟩ => simp only [cIdx, stdBasis, ↓reduceIte, show (0:Fin 10)≠3 by decide, show (2:Fin 10)≠3 by decide, show (5:Fin 10)≠3 by decide, show (6:Fin 10)≠3 by decide, show (9:Fin 10)≠3 by decide, Int.mul_zero, Int.zero_mul, Int.mul_one, Int.zero_add, Int.add_zero, cAll, Int.mul_assoc]
      | ⟨2, _⟩ => simp only [cIdx, stdBasis, ↓reduceIte, show (0:Fin 10)≠5 by decide, show (2:Fin 10)≠5 by decide, show (3:Fin 10)≠5 by decide, show (6:Fin 10)≠5 by decide, show (9:Fin 10)≠5 by decide, Int.mul_zero, Int.zero_mul, Int.mul_one, Int.zero_add, Int.add_zero, cAll, Int.mul_assoc]
      | ⟨3, _⟩ => simp only [cIdx, stdBasis, ↓reduceIte, show (0:Fin 10)≠6 by decide, show (2:Fin 10)≠6 by decide, show (3:Fin 10)≠6 by decide, show (5:Fin 10)≠6 by decide, show (9:Fin 10)≠6 by decide, Int.mul_zero, Int.zero_mul, Int.mul_one, Int.zero_add, Int.add_zero, cAll, Int.mul_assoc]
    have hsum : finSum (fun j : Fin 4 => b j * evalScheme S12 (stdBasis (cIdx out)) (embedA a) (bIdx j)) =
        cAll * finSum (fun j : Fin 4 => b j * tdsUt4Mul (embedA a) (stdBasis (bIdx j)) (cIdx out)) := by
      rw [← finSum_mul_left]
      apply finSum_congr; intro j
      rw [hTerm j, ← Int.mul_assoc, Int.mul_comm (b j) cAll, Int.mul_assoc]
    rw [hsum]
    congr 1
    have hfin4 : ∀ f : Fin 4 → Int, finSum f = f 0 + f 1 + f 2 + f 3 := by
      intro f; show f 0 + (f 1 + (f 2 + (f 3 + 0))) = _; omega
    rw [hfin4]
    match out with
    | ⟨0, _⟩ =>
      simp only [cIdx, bIdx, tdsUt4Mul, embedA, stdBasis, tdsMat222Mul,
        show (5:Fin 10)≠6 by decide, show (5:Fin 10)≠7 by decide, show (5:Fin 10)≠8 by decide,
        show (6:Fin 10)≠5 by decide, show (6:Fin 10)≠7 by decide, show (6:Fin 10)≠8 by decide,
        show (7:Fin 10)≠5 by decide, show (7:Fin 10)≠6 by decide, show (7:Fin 10)≠8 by decide,
        show (8:Fin 10)≠5 by decide, show (8:Fin 10)≠6 by decide, show (8:Fin 10)≠7 by decide,
        show (2:Fin 10)≠5 by decide, show (2:Fin 10)≠6 by decide, show (2:Fin 10)≠7 by decide, show (2:Fin 10)≠8 by decide,
        ↓reduceIte, Int.mul_zero, Int.zero_mul, Int.mul_one, Int.zero_add, Int.add_zero]
      rw [Int.mul_comm (b 0) (a 0), Int.mul_comm (b 2) (a 1)]
    | ⟨1, _⟩ =>
      simp only [cIdx, bIdx, tdsUt4Mul, embedA, stdBasis, tdsMat222Mul,
        show (5:Fin 10)≠6 by decide, show (5:Fin 10)≠7 by decide, show (5:Fin 10)≠8 by decide,
        show (6:Fin 10)≠5 by decide, show (6:Fin 10)≠7 by decide, show (6:Fin 10)≠8 by decide,
        show (7:Fin 10)≠5 by decide, show (7:Fin 10)≠6 by decide, show (7:Fin 10)≠8 by decide,
        show (8:Fin 10)≠5 by decide, show (8:Fin 10)≠6 by decide, show (8:Fin 10)≠7 by decide,
        show (3:Fin 10)≠5 by decide, show (3:Fin 10)≠6 by decide, show (3:Fin 10)≠7 by decide, show (3:Fin 10)≠8 by decide,
        show (9:Fin 10)≠5 by decide, show (9:Fin 10)≠6 by decide, show (9:Fin 10)≠7 by decide, show (9:Fin 10)≠8 by decide,
        ↓reduceIte, Int.mul_zero, Int.zero_mul, Int.mul_one, Int.zero_add, Int.add_zero]
      rw [Int.mul_comm (b 1) (a 0), Int.mul_comm (b 3) (a 1)]
    | ⟨2, _⟩ =>
      simp only [cIdx, bIdx, tdsUt4Mul, embedA, stdBasis, tdsMat222Mul,
        show (5:Fin 10)≠6 by decide, show (5:Fin 10)≠7 by decide, show (5:Fin 10)≠8 by decide,
        show (6:Fin 10)≠5 by decide, show (6:Fin 10)≠7 by decide, show (6:Fin 10)≠8 by decide,
        show (7:Fin 10)≠5 by decide, show (7:Fin 10)≠6 by decide, show (7:Fin 10)≠8 by decide,
        show (8:Fin 10)≠5 by decide, show (8:Fin 10)≠6 by decide, show (8:Fin 10)≠7 by decide,
        ↓reduceIte, Int.mul_zero, Int.zero_mul, Int.mul_one, Int.zero_add, Int.add_zero]
      rw [Int.mul_comm (b 0) (a 2), Int.mul_comm (b 2) (a 3)]
    | ⟨3, _⟩ =>
      simp only [cIdx, bIdx, tdsUt4Mul, embedA, stdBasis, tdsMat222Mul,
        show (5:Fin 10)≠6 by decide, show (5:Fin 10)≠7 by decide, show (5:Fin 10)≠8 by decide,
        show (6:Fin 10)≠5 by decide, show (6:Fin 10)≠7 by decide, show (6:Fin 10)≠8 by decide,
        show (7:Fin 10)≠5 by decide, show (7:Fin 10)≠6 by decide, show (7:Fin 10)≠8 by decide,
        show (8:Fin 10)≠5 by decide, show (8:Fin 10)≠6 by decide, show (8:Fin 10)≠7 by decide,
        show (9:Fin 10)≠5 by decide, show (9:Fin 10)≠6 by decide, show (9:Fin 10)≠7 by decide, show (9:Fin 10)≠8 by decide,
        ↓reduceIte, Int.mul_zero, Int.zero_mul, Int.mul_one, Int.zero_add, Int.add_zero]
      rw [Int.mul_comm (b 1) (a 2), Int.mul_comm (b 3) (a 3)]
  have hge7 : 7 ≤ R12 := mat222_scaled_int_rank_ge_7 S_core cAll hcAll hCore
  omega

/-- Immediate corollary: `18 ≤ R` for `UT4 × UT4` over `Int`. -/
theorem ut4_int_rank_ge_18 {R : Nat} (S : BilinScheme 10 10 10 R)
    (h : ∀ a b out, evalScheme S a b out = tdsUt4Mul a b out) :
    18 ≤ R :=
  Nat.le_trans (by decide : 18 ≤ 19) (ut4_int_rank_ge_19 S h)

/-! ### Part 4: Constructive Sharp `so_3` Cross-Product Lower Bound (`5 ≤ R`) -/

/-- Exact 3D cross product `a × b` (`so_3` Lie bracket) as a `3 × 3 → 3` bilinear map over `Int`. -/
def tdsCross3Mul (a b : Fin 3 → Int) : Fin 3 → Int
  | ⟨0, _⟩ => a 1 * b 2 - a 2 * b 1
  | ⟨1, _⟩ => a 2 * b 0 - a 0 * b 2
  | ⟨2, _⟩ => a 0 * b 1 - a 1 * b 0

/-- Dot product on `Fin 3 → Int`. -/
def tdsDot3 (u a : Fin 3 → Int) : Int :=
  finSum (fun i : Fin 3 => u i * a i)

theorem tdsDot3_eq (u a : Fin 3 → Int) :
    tdsDot3 u a = u 0 * a 0 + u 1 * a 1 + u 2 * a 2 := by
  show u 0 * a 0 + (u 1 * a 1 + (u 2 * a 2 + 0)) = _
  omega

theorem tdsDot3_sub_lin (u a b : Fin 3 → Int) (α β : Int) :
    tdsDot3 u (fun i => α * a i - β * b i) = α * tdsDot3 u a - β * tdsDot3 u b := by
  rw [tdsDot3_eq, tdsDot3_eq, tdsDot3_eq]
  simp only [Int.mul_sub, Int.mul_add]
  have h0 : u 0 * (α * a 0) = α * (u 0 * a 0) := by rw [← Int.mul_assoc, Int.mul_comm (u 0) α, Int.mul_assoc]
  have h1 : u 1 * (α * a 1) = α * (u 1 * a 1) := by rw [← Int.mul_assoc, Int.mul_comm (u 1) α, Int.mul_assoc]
  have h2 : u 2 * (α * a 2) = α * (u 2 * a 2) := by rw [← Int.mul_assoc, Int.mul_comm (u 2) α, Int.mul_assoc]
  have g0 : u 0 * (β * b 0) = β * (u 0 * b 0) := by rw [← Int.mul_assoc, Int.mul_comm (u 0) β, Int.mul_assoc]
  have g1 : u 1 * (β * b 1) = β * (u 1 * b 1) := by rw [← Int.mul_assoc, Int.mul_comm (u 1) β, Int.mul_assoc]
  have g2 : u 2 * (β * b 2) = β * (u 2 * b 2) := by rw [← Int.mul_assoc, Int.mul_comm (u 2) β, Int.mul_assoc]
  rw [h0, h1, h2, g0, g1, g2]; omega

private theorem tdsPeel3_fin4 (p : Fin 3 → Fin 4) (hinj : ∀ i j : Fin 3, i ≠ j → p i ≠ p j) :
    ∃ q0 : Fin 4, (∀ i : Fin 3, q0 ≠ p i) ∧
      (∀ r : Fin 4, r = p 0 ∨ r = p 1 ∨ r = p 2 ∨ r = q0) ∧
      ∀ f : Fin 4 → Int, finSum f = f (p 0) + f (p 1) + f (p 2) + f q0 := by
  have h10 : p 1 ≠ p 0 := hinj 1 0 (by decide)
  have h20 : p 2 ≠ p 0 := hinj 2 0 (by decide)
  have h21 : p 2 ≠ p 1 := hinj 2 1 (by decide)
  let a1 : Fin 3 := tdsUnskip (p 0) (p 1) h10
  let a2 : Fin 3 := tdsUnskip (p 0) (p 2) h20
  have ha21 : a2 ≠ a1 := tdsUnskip_ne h20 h10 h21
  let b2 : Fin 2 := tdsUnskip a1 a2 ha21
  let q0 : Fin 4 := skipIdx (p 0) (skipIdx a1 (skipIdx b2 0))
  have hstep : ∀ {k : Nat} {x : Fin (k + 1)} {u v : Fin k}, skipIdx x u = skipIdx x v → u = v := by
    intro k x u v hs; apply Fin.ext; have hv := congrArg Fin.val hs; unfold skipIdx at hv
    by_cases hu : u.val < x.val <;> by_cases hv' : v.val < x.val <;> simp [hu, hv'] at hv <;> omega
  have hpeel : ∀ f : Fin 4 → Int, finSum f = f (p 0) + f (p 1) + f (p 2) + f q0 := by
    intro f
    rw [finSum_skipIdx_add (p 0) f]
    rw [finSum_skipIdx_add a1 (fun j : Fin 3 => f (skipIdx (p 0) j)), tdsSkip_unskip]
    rw [finSum_skipIdx_add b2 (fun j : Fin 2 => f (skipIdx (p 0) (skipIdx a1 j))), tdsSkip_unskip, tdsSkip_unskip]
    have h1s : finSum (fun j : Fin 1 => f (skipIdx (p 0) (skipIdx a1 (skipIdx b2 j)))) = f q0 := by
      show f q0 + 0 = f q0; omega
    rw [h1s]; omega
  refine ⟨q0, ?_, ?_, hpeel⟩
  · intro i
    match i with
    | ⟨0, _⟩ => exact skipIdx_ne (p 0) _
    | ⟨1, _⟩ =>
      intro heq; have h1 : skipIdx (p 0) a1 = p 1 := tdsSkip_unskip (p 0) (p 1) h10
      have heq' : skipIdx (p 0) (skipIdx a1 (skipIdx b2 0)) = skipIdx (p 0) a1 := heq.trans h1.symm
      exact skipIdx_ne a1 _ (hstep heq')
    | ⟨2, _⟩ =>
      intro heq; have h2 : skipIdx (p 0) (skipIdx a1 b2) = p 2 := by rw [tdsSkip_unskip, tdsSkip_unskip]
      have heq' : skipIdx (p 0) (skipIdx a1 (skipIdx b2 0)) = skipIdx (p 0) (skipIdx a1 b2) := heq.trans h2.symm
      exact skipIdx_ne b2 _ (hstep (hstep heq'))
  · intro r
    by_cases h0 : r = p 0
    · exact Or.inl h0
    · by_cases h1 : r = p 1
      · exact Or.inr (Or.inl h1)
      · by_cases h2 : r = p 2
        · exact Or.inr (Or.inr (Or.inl h2))
        · by_cases hq : r = q0
          · exact Or.inr (Or.inr (Or.inr hq))
          · exfalso
            have hs := hpeel (fun x => if x = r then (1 : Int) else 0)
            have hsum1 : finSum (fun x : Fin 4 => if x = r then (1 : Int) else 0) = 1 := by
              have hfin4 : finSum (fun x : Fin 4 => if x = r then (1 : Int) else 0) =
                  (if (0 : Fin 4) = r then 1 else 0) + (if (1 : Fin 4) = r then 1 else 0) +
                  (if (2 : Fin 4) = r then 1 else 0) + (if (3 : Fin 4) = r then 1 else 0) := by
                show (if (0 : Fin 4) = r then 1 else 0) + ((if (1 : Fin 4) = r then 1 else 0) +
                     ((if (2 : Fin 4) = r then 1 else 0) + ((if (3 : Fin 4) = r then 1 else 0) + 0))) = _
                omega
              rw [hfin4]
              have hr : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by
                rcases r with ⟨v, hv⟩
                match v, hv with
                | 0, _ => exact Or.inl rfl
                | 1, _ => exact Or.inr (Or.inl rfl)
                | 2, _ => exact Or.inr (Or.inr (Or.inl rfl))
                | 3, _ => exact Or.inr (Or.inr (Or.inr rfl))
              rcases hr with rfl | rfl | rfl | rfl <;> decide
            rw [hsum1] at hs
            have n0 : p 0 ≠ r := Ne.symm h0
            have n1 : p 1 ≠ r := Ne.symm h1
            have n2 : p 2 ≠ r := Ne.symm h2
            have nq : q0 ≠ r := Ne.symm hq
            simp [n0, n1, n2, nq] at hs

private theorem tdsExtractDualBasis3 (U : Fin 4 → Fin 3 → Int)
    (hfull : ∀ a : Fin 3 → Int, (∀ r : Fin 4, tdsDot3 (U r) a = 0) → ∀ i : Fin 3, a i = 0) :
    ∃ (p : Fin 3 → Fin 4) (A : Fin 3 → Fin 3 → Int),
      (∀ i j : Fin 3, i ≠ j → p i ≠ p j) ∧
      (∀ i j : Fin 3, i ≠ j → tdsDot3 (U (p i)) (A j) = 0) ∧
      (∀ j : Fin 3, tdsDot3 (U (p j)) (A j) ≠ 0) := by
  cases hf0 : findNonzero (fun r : Fin 4 => U r 0) with
  | none =>
    exfalso; have h0 := findNonzero_none hf0
    have ha := hfull (stdBasis 0) (fun r => by rw [tdsDot3_eq]; simp [stdBasis, h0 r]) 0
    simp [stdBasis] at ha
  | some p0 =>
    have hp0 : U p0 0 ≠ 0 := findNonzero_some (f := fun r : Fin 4 => U r 0) hf0
    let U1 : Fin 4 → Fin 3 → Int := fun r j =>
      if j = (0 : Fin 3) then 0 else U p0 0 * U r j - U r 0 * U p0 j
    have hU1_eq : ∀ r a, tdsDot3 (U1 r) a = U p0 0 * tdsDot3 (U r) a - U r 0 * tdsDot3 (U p0) a := by
      intro r a; rw [tdsDot3_eq, tdsDot3_eq, tdsDot3_eq]
      simp only [U1, ↓reduceIte, show (1 : Fin 3) ≠ 0 by decide, show (2 : Fin 3) ≠ 0 by decide,
        Int.sub_mul, Int.mul_add, Int.zero_mul, Int.zero_add]
      have q0 : U p0 0 * (U r 0 * a 0) = U r 0 * (U p0 0 * a 0) := by
        rw [← Int.mul_assoc, Int.mul_comm (U p0 0) (U r 0), Int.mul_assoc]
      have q1 : U p0 0 * U r 1 * a 1 = U p0 0 * (U r 1 * a 1) := Int.mul_assoc _ _ _
      have q2 : U p0 0 * U r 2 * a 2 = U p0 0 * (U r 2 * a 2) := Int.mul_assoc _ _ _
      have s1 : U r 0 * U p0 1 * a 1 = U r 0 * (U p0 1 * a 1) := Int.mul_assoc _ _ _
      have s2 : U r 0 * U p0 2 * a 2 = U r 0 * (U p0 2 * a 2) := Int.mul_assoc _ _ _
      rw [q0, q1, q2, s1, s2]; omega
    cases hf1 : findNonzero (fun r : Fin 4 => U1 r 1) with
    | none =>
      exfalso; have h1 := findNonzero_none hf1
      let a1 := subVec 0 (U p0) (stdBasis 1)
      have ha : ∀ r : Fin 4, tdsDot3 (U r) a1 = 0 := by
        intro r; change finSum (fun j : Fin 3 => U r j * a1 j) = 0
        rw [dot_subVec_push 0 (U p0) (U r)]
        change tdsDot3 (U1 r) (stdBasis 1) = 0; rw [tdsDot3_eq]; simp [stdBasis, h1 r]
      have h1z := hfull a1 ha 1
      have h1v : a1 1 = U p0 0 := by
        show subVec 0 (U p0) (stdBasis 1) 1 = U p0 0
        rw [subVec_ne 0 (U p0) _ (by decide)]; simp [stdBasis]
      exact hp0 (h1v.symm.trans h1z)
    | some p1 =>
      have hp1 : U1 p1 1 ≠ 0 := findNonzero_some (f := fun r : Fin 4 => U1 r 1) hf1
      have h10 : p1 ≠ p0 := by
        intro heq; rw [heq] at hp1; apply hp1; simp only [U1, show (1 : Fin 3) ≠ 0 by decide, ↓reduceIte]; omega
      let U2 : Fin 4 → Fin 3 → Int := fun r j =>
        if j = (1 : Fin 3) then 0 else U1 p1 1 * U1 r j - U1 r 1 * U1 p1 j
      have hU2_0 : ∀ r, U2 r 0 = 0 := fun r => by simp [U2, U1]
      have hU2_eq : ∀ r a, tdsDot3 (U2 r) a = U1 p1 1 * tdsDot3 (U1 r) a - U1 r 1 * tdsDot3 (U1 p1) a := by
        intro r a; rw [tdsDot3_eq, tdsDot3_eq, tdsDot3_eq]
        have z0r : U1 r 0 = 0 := by simp [U1]
        have z0p : U1 p1 0 = 0 := by simp [U1]
        have z20 : U2 r 0 = 0 := hU2_0 r
        have z21 : U2 r 1 = 0 := by simp [U2]
        have d22 : U2 r 2 = U1 p1 1 * U1 r 2 - U1 r 1 * U1 p1 2 := by simp [U2]
        rw [z0r, z0p, z20, z21, d22]
        simp only [Int.zero_mul, Int.zero_add, Int.sub_mul, Int.mul_add]
        have q1 : U1 p1 1 * (U1 r 1 * a 1) = U1 r 1 * (U1 p1 1 * a 1) := by
          rw [← Int.mul_assoc, Int.mul_comm (U1 p1 1) (U1 r 1), Int.mul_assoc]
        have q2 : U1 p1 1 * U1 r 2 * a 2 = U1 p1 1 * (U1 r 2 * a 2) := Int.mul_assoc _ _ _
        have s2 : U1 r 1 * U1 p1 2 * a 2 = U1 r 1 * (U1 p1 2 * a 2) := Int.mul_assoc _ _ _
        rw [q1, q2, s2]; omega
      cases hf2 : findNonzero (fun r : Fin 4 => U2 r 2) with
      | none =>
        exfalso; have h2 := findNonzero_none hf2
        let a2 := subVec 0 (U p0) (subVec 1 (U1 p1) (stdBasis 2))
        have ha : ∀ r : Fin 4, tdsDot3 (U r) a2 = 0 := by
          intro r; change finSum (fun j : Fin 3 => U r j * a2 j) = 0
          rw [dot_subVec_push 0 (U p0) (U r)]
          change finSum (fun j : Fin 3 => U1 r j * subVec 1 (U1 p1) (stdBasis 2) j) = 0
          rw [dot_subVec_push 1 (U1 p1) (U1 r)]
          change tdsDot3 (U2 r) (stdBasis 2) = 0; rw [tdsDot3_eq]; simp [stdBasis, h2 r]
        have h2z := hfull a2 ha 2
        have h2v : a2 2 = U p0 0 * U1 p1 1 := by
          show subVec 0 (U p0) (subVec 1 (U1 p1) (stdBasis 2)) 2 = U p0 0 * U1 p1 1
          rw [subVec_ne 0 (U p0) _ (by decide), subVec_ne 1 (U1 p1) _ (by decide)]; simp [stdBasis]
        exact Int.mul_ne_zero hp0 hp1 (h2v.symm.trans h2z)
      | some p2 =>
        have hp2 : U2 p2 2 ≠ 0 := findNonzero_some (f := fun r : Fin 4 => U2 r 2) hf2
        have h20 : p2 ≠ p0 := by
          intro heq; rw [heq] at hp2; apply hp2
          have hu1z : ∀ j : Fin 3, U1 p0 j = 0 := fun j => by
            unfold U1
            by_cases hj : j = 0
            · simp [hj]
            · simp [hj, Int.mul_comm]
          simp [U2, hu1z]
        have h21 : p2 ≠ p1 := by
          intro heq; rw [heq] at hp2; apply hp2; simp only [U2, show (2 : Fin 3) ≠ 1 by decide, ↓reduceIte]; omega
        have hker : ∀ a : Fin 3 → Int,
            tdsDot3 (U p0) a = 0 → tdsDot3 (U p1) a = 0 → tdsDot3 (U p2) a = 0 → ∀ i : Fin 3, a i = 0 := by
          intro a z0 z1 z2
          have z1_1 : tdsDot3 (U1 p1) a = 0 := by rw [hU1_eq, z1, z0]; simp
          have z1_2 : tdsDot3 (U1 p2) a = 0 := by rw [hU1_eq, z2, z0]; simp
          have z2_2 : tdsDot3 (U2 p2) a = 0 := by rw [hU2_eq, z1_2, z1_1]; simp
          have ha2 : a 2 = 0 := by
            rw [tdsDot3_eq, hU2_0 p2] at z2_2
            have u21 : U2 p2 1 = 0 := by simp [U2]
            rw [u21] at z2_2; simp only [Int.zero_mul, Int.zero_add] at z2_2
            exact (Int.mul_eq_zero.mp z2_2).resolve_left hp2
          have ha1 : a 1 = 0 := by
            rw [tdsDot3_eq, ha2] at z1_1
            have u10 : U1 p1 0 = 0 := by simp [U1]
            rw [u10] at z1_1; simp only [Int.zero_mul, Int.mul_zero, Int.zero_add, Int.add_zero] at z1_1
            exact (Int.mul_eq_zero.mp z1_1).resolve_left hp1
          have ha0 : a 0 = 0 := by
            rw [tdsDot3_eq, ha1, ha2] at z0; simp only [Int.mul_zero, Int.add_zero] at z0
            exact (Int.mul_eq_zero.mp z0).resolve_left hp0
          intro i; match i with | ⟨0, _⟩ => exact ha0 | ⟨1, _⟩ => exact ha1 | ⟨2, _⟩ => exact ha2
        let p : Fin 3 → Fin 4 := fun i => match i with | ⟨0, _⟩ => p0 | ⟨1, _⟩ => p1 | ⟨2, _⟩ => p2
        have hpinj : ∀ i j : Fin 3, i ≠ j → p i ≠ p j := by
          intro i j hij
          match i, j with
          | ⟨0, _⟩, ⟨0, _⟩ => exact False.elim (hij rfl)
          | ⟨0, _⟩, ⟨1, _⟩ => exact h10.symm
          | ⟨0, _⟩, ⟨2, _⟩ => exact h20.symm
          | ⟨1, _⟩, ⟨0, _⟩ => exact h10
          | ⟨1, _⟩, ⟨1, _⟩ => exact False.elim (hij rfl)
          | ⟨1, _⟩, ⟨2, _⟩ => exact h21.symm
          | ⟨2, _⟩, ⟨0, _⟩ => exact h20
          | ⟨2, _⟩, ⟨1, _⟩ => exact h21
          | ⟨2, _⟩, ⟨2, _⟩ => exact False.elim (hij rfl)
        have mkDual : ∀ j : Fin 3, ∃ Aj : Fin 3 → Int,
            (∀ i : Fin 3, i ≠ j → tdsDot3 (U (p i)) Aj = 0) ∧ tdsDot3 (U (p j)) Aj ≠ 0 := by
          intro j
          rcases exists_nontrivial_z_combo_of_lt (R := 2) (K := 3) (by decide)
            (fun k col => U (p (skipIdx j k)) col) with ⟨Aj, ⟨c0, hc0⟩, hkill⟩
          have horth : ∀ i : Fin 3, i ≠ j → tdsDot3 (U (p i)) Aj = 0 := by
            intro i hij
            have hk := hkill (tdsUnskip j i hij); rw [tdsSkip_unskip] at hk
            unfold tdsDot3
            have hcomm : finSum (fun col : Fin 3 => U (p i) col * Aj col) =
                finSum (fun col : Fin 3 => Aj col * U (p i) col) := by
              apply finSum_congr; intro col; exact Int.mul_comm _ _
            exact hcomm.trans hk
          refine ⟨Aj, horth, ?_⟩
          intro hzj
          have hall : ∀ i : Fin 3, tdsDot3 (U (p i)) Aj = 0 := fun i =>
            if hij : i = j then hij ▸ hzj else horth i hij
          exact hc0 (hker Aj (hall 0) (hall 1) (hall 2) c0)
        rcases mkDual 0 with ⟨A0, hA0o, hA0n⟩
        rcases mkDual 1 with ⟨A1, hA1o, hA1n⟩
        rcases mkDual 2 with ⟨A2, hA2o, hA2n⟩
        let A : Fin 3 → Fin 3 → Int := fun j => match j with | ⟨0, _⟩ => A0 | ⟨1, _⟩ => A1 | ⟨2, _⟩ => A2
        refine ⟨p, A, hpinj, ?_, ?_⟩
        · intro i j hij; match j with | ⟨0, _⟩ => exact hA0o i hij | ⟨1, _⟩ => exact hA1o i hij | ⟨2, _⟩ => exact hA2o i hij
        · intro j; match j with | ⟨0, _⟩ => exact hA0n | ⟨1, _⟩ => exact hA1n | ⟨2, _⟩ => exact hA2n

/-- Constructive Sharp `so_3` (3D Cross Product) Lower Bound (`5 ≤ R` over `Int`!):
    NO integer bilinear scheme of rank `R ≤ 4` can compute `a × b`!
    Combined with `cross3_fast5_correct`, this constructively proves `R_Z(so_3) = 5`! -/
theorem cross3_int_rank_ge_5 {R : Nat} (S : BilinScheme 3 3 3 R)
    (h : ∀ a b out, evalScheme S a b out = tdsCross3Mul a b out) :
    5 ≤ R := by
  rcases Nat.lt_or_ge R 5 with hlt | hge
  · exfalso
    rcases tdsPadTo S (Nat.lt_succ_iff.mp hlt) with ⟨S4, hS4⟩
    have hcomp : ∀ a b out, evalScheme S4 a b out = tdsCross3Mul a b out :=
      fun a b out => (hS4 a b out).trans (h a b out)
    have hfull : ∀ a : Fin 3 → Int, (∀ r : Fin 4, tdsDot3 (S4.u r) a = 0) → ∀ i : Fin 3, a i = 0 := by
      intro a hall
      have hz : ∀ b out, tdsCross3Mul a b out = 0 := by
        intro b out
        rw [← hcomp a b out]; unfold evalScheme
        have h0 : finSum (fun r : Fin 4 => S4.w r out * (tdsDot3 (S4.u r) a * tdsDot3 (S4.v r) b)) =
            finSum (fun _ : Fin 4 => (0 : Int)) := by
          apply finSum_congr; intro r; rw [hall r, Int.zero_mul, Int.mul_zero]
        exact h0.trans finSum_zero
      have h0 := hz (stdBasis 1) 2; have h1 := hz (stdBasis 2) 0; have h2 := hz (stdBasis 0) 1
      simp [tdsCross3Mul, stdBasis] at h0 h1 h2
      intro i; match i with | ⟨0, _⟩ => exact h0 | ⟨1, _⟩ => exact h1 | ⟨2, _⟩ => exact h2
    rcases tdsExtractDualBasis3 S4.u hfull with ⟨p, A, hpinj, hAorth, hAdiag⟩
    rcases tdsPeel3_fin4 p hpinj with ⟨q0, hq0p, hmem4, hpeel3⟩
    -- Reusable rank-1 contradiction for nonzero `v : Fin 3 → Int`: `v × ·` has rank 2!
    have hRank2Contra : ∀ (v : Fin 3 → Int) (scale : Int) (wVec : Fin 3 → Int) (g : (Fin 3 → Int) → Int),
        scale ≠ 0 → (v 0 ≠ 0 ∨ v 1 ≠ 0 ∨ v 2 ≠ 0) →
        (∀ b out, scale * tdsCross3Mul v b out = wVec out * g b) → False := by
      intro v scale wVec g hsc hvnz h1s
      have kill2 : ∀ o0 o1 b0 b1,
          tdsCross3Mul v b0 o0 ≠ 0 → tdsCross3Mul v b0 o1 = 0 →
          tdsCross3Mul v b1 o0 = 0 → tdsCross3Mul v b1 o1 ≠ 0 → False := by
        intro o0 o1 b0 b1 h00 h01 h10 h11
        rcases exists_nontrivial_z_combo_of_lt (R := 1) (K := 2) (by decide)
          (fun _ k => match k with | ⟨0, _⟩ => wVec o0 | ⟨1, _⟩ => wVec o1) with
          ⟨cc, ⟨k0, hk0⟩, hkc⟩
        have hrel := hkc 0; simp [finSum, Fin.succ] at hrel
        have hkb : ∀ b, cc 0 * tdsCross3Mul v b o0 + cc 1 * tdsCross3Mul v b o1 = 0 := by
          intro b
          have hm : scale * (cc 0 * tdsCross3Mul v b o0 + cc 1 * tdsCross3Mul v b o1) = 0 := by
            rw [Int.mul_add]
            have s0 : scale * (cc 0 * tdsCross3Mul v b o0) = cc 0 * (scale * tdsCross3Mul v b o0) := by
              rw [← Int.mul_assoc, Int.mul_comm scale (cc 0), Int.mul_assoc]
            have s1 : scale * (cc 1 * tdsCross3Mul v b o1) = cc 1 * (scale * tdsCross3Mul v b o1) := by
              rw [← Int.mul_assoc, Int.mul_comm scale (cc 1), Int.mul_assoc]
            rw [s0, s1, h1s b o0, h1s b o1, ← Int.mul_assoc, ← Int.mul_assoc, ← Int.add_mul, hrel, Int.zero_mul]
          exact (Int.mul_eq_zero.mp hm).resolve_left hsc
        have z0 : cc 0 = 0 := (Int.mul_eq_zero.mp (by have hb := hkb b0; rw [h01, Int.mul_zero, Int.add_zero] at hb; exact hb)).resolve_right h00
        have z1 : cc 1 = 0 := (Int.mul_eq_zero.mp (by have hb := hkb b1; rw [h10, Int.mul_zero, Int.zero_add] at hb; exact hb)).resolve_right h11
        match k0 with | ⟨0, _⟩ => exact hk0 z0 | ⟨1, _⟩ => exact hk0 z1
      rcases hvnz with hv0 | hv1 | hv2
      · exact kill2 1 2 (stdBasis 2) (stdBasis 1) (by simp [tdsCross3Mul, stdBasis]; omega) (by simp [tdsCross3Mul, stdBasis]) (by simp [tdsCross3Mul, stdBasis]) (by simp [tdsCross3Mul, stdBasis]; exact hv0)
      · exact kill2 0 2 (stdBasis 2) (stdBasis 0) (by simp [tdsCross3Mul, stdBasis]; exact hv1) (by simp [tdsCross3Mul, stdBasis]) (by simp [tdsCross3Mul, stdBasis]) (by simp [tdsCross3Mul, stdBasis]; omega)
      · exact kill2 0 1 (stdBasis 1) (stdBasis 0) (by simp [tdsCross3Mul, stdBasis]; omega) (by simp [tdsCross3Mul, stdBasis]) (by simp [tdsCross3Mul, stdBasis]) (by simp [tdsCross3Mul, stdBasis]; exact hv2)
    -- Every A_j must have c_j := U q0 · A_j ≠ 0
    have hcj : ∀ j : Fin 3, tdsDot3 (S4.u q0) (A j) ≠ 0 := by
      intro j hzq
      have h1t : ∀ b out, 1 * tdsCross3Mul (A j) b out =
          S4.w (p j) out * (tdsDot3 (S4.u (p j)) (A j) * tdsDot3 (S4.v (p j)) b) := by
        intro b out
        rw [Int.one_mul, ← hcomp]; unfold evalScheme; rw [hpeel3]
        have hz : ∀ i : Fin 3, i ≠ j → S4.w (p i) out * (tdsDot3 (S4.u (p i)) (A j) * tdsDot3 (S4.v (p i)) b) = 0 := by
          intro i hij; rw [hAorth i j hij]; simp
        change S4.w (p 0) out * (tdsDot3 (S4.u (p 0)) (A j) * tdsDot3 (S4.v (p 0)) b) +
               S4.w (p 1) out * (tdsDot3 (S4.u (p 1)) (A j) * tdsDot3 (S4.v (p 1)) b) +
               S4.w (p 2) out * (tdsDot3 (S4.u (p 2)) (A j) * tdsDot3 (S4.v (p 2)) b) +
               S4.w q0 out * (tdsDot3 (S4.u q0) (A j) * tdsDot3 (S4.v q0) b) = _
        rw [hzq]
        have hdj : j = 0 ∨ j = 1 ∨ j = 2 := by
          rcases j with ⟨v, hv⟩; match v, hv with | 0, _ => exact Or.inl rfl | 1, _ => exact Or.inr (Or.inl rfl) | 2, _ => exact Or.inr (Or.inr rfl)
        rcases hdj with rfl | rfl | rfl
        · rw [hz 1 (by decide), hz 2 (by decide)]; simp
        · rw [hz 0 (by decide), hz 2 (by decide)]; simp
        · rw [hz 0 (by decide), hz 1 (by decide)]; simp
      have hAnz : A j 0 ≠ 0 ∨ A j 1 ≠ 0 ∨ A j 2 ≠ 0 := by
        by_cases e0 : A j 0 = 0
        · by_cases e1 : A j 1 = 0
          · by_cases e2 : A j 2 = 0
            · exfalso; apply hAdiag j; rw [tdsDot3_eq, e0, e1, e2]; simp
            · exact Or.inr (Or.inr e2)
          · exact Or.inr (Or.inl e1)
        · exact Or.inl e0
      exact hRank2Contra (A j) 1 (S4.w (p j)) (fun b => tdsDot3 (S4.u (p j)) (A j) * tdsDot3 (S4.v (p j)) b)
        (by decide) hAnz h1t
    let c : Fin 3 → Int := fun j => tdsDot3 (S4.u q0) (A j)
    let X : Fin 3 → Fin 3 → Fin 3 → Int := fun i j col => c j * A i col - c i * A j col
    have hX_orth_w : ∀ (i j : Fin 3), i ≠ j →
        tdsDot3 (S4.w (p i)) (X i j) = 0 ∧ tdsDot3 (S4.w (p j)) (X i j) = 0 := by
      intro i j hij
      have h2t : ∀ b out, tdsCross3Mul (X i j) b out =
          S4.w (p i) out * (c j * tdsDot3 (S4.u (p i)) (A i) * tdsDot3 (S4.v (p i)) b) +
          S4.w (p j) out * (-(c i * tdsDot3 (S4.u (p j)) (A j)) * tdsDot3 (S4.v (p j)) b) := by
        intro b out
        rw [← hcomp]; unfold evalScheme; rw [hpeel3]
        have hq : tdsDot3 (S4.u q0) (X i j) = 0 := by
          rw [tdsDot3_sub_lin]; change c j * c i - c i * c j = 0; rw [Int.mul_comm (c j) (c i)]; omega
        have hi : tdsDot3 (S4.u (p i)) (X i j) = c j * tdsDot3 (S4.u (p i)) (A i) := by
          rw [tdsDot3_sub_lin, hAorth i j hij, Int.mul_zero, Int.sub_zero]
        have hj : tdsDot3 (S4.u (p j)) (X i j) = -(c i * tdsDot3 (S4.u (p j)) (A j)) := by
          rw [tdsDot3_sub_lin, hAorth j i hij.symm, Int.mul_zero, Int.zero_sub]
        have hk : ∀ k : Fin 3, k ≠ i → k ≠ j → tdsDot3 (S4.u (p k)) (X i j) = 0 := by
          intro k hki hkj; rw [tdsDot3_sub_lin, hAorth k i hki, hAorth k j hkj]; simp
        have hfq : S4.w q0 out * (tdsDot3 (S4.u q0) (X i j) * tdsDot3 (S4.v q0) b) = 0 := by
          rw [hq, Int.zero_mul, Int.mul_zero]
        change S4.w (p 0) out * (tdsDot3 (S4.u (p 0)) (X i j) * tdsDot3 (S4.v (p 0)) b) +
               S4.w (p 1) out * (tdsDot3 (S4.u (p 1)) (X i j) * tdsDot3 (S4.v (p 1)) b) +
               S4.w (p 2) out * (tdsDot3 (S4.u (p 2)) (X i j) * tdsDot3 (S4.v (p 2)) b) +
               S4.w q0 out * (tdsDot3 (S4.u q0) (X i j) * tdsDot3 (S4.v q0) b) = _
        rw [hfq, Int.add_zero]
        have h3to2 : ∀ (g : Fin 3 → Int), (∀ k : Fin 3, k ≠ i → k ≠ j → g k = 0) →
            g 0 + g 1 + g 2 = g i + g j := by
          intro g hgk
          have hdi : i = 0 ∨ i = 1 ∨ i = 2 := by
            rcases i with ⟨v, hv⟩
            match v, hv with
            | 0, _ => exact Or.inl rfl
            | 1, _ => exact Or.inr (Or.inl rfl)
            | 2, _ => exact Or.inr (Or.inr rfl)
          have hdj : j = 0 ∨ j = 1 ∨ j = 2 := by
            rcases j with ⟨v, hv⟩
            match v, hv with
            | 0, _ => exact Or.inl rfl
            | 1, _ => exact Or.inr (Or.inl rfl)
            | 2, _ => exact Or.inr (Or.inr rfl)
          rcases hdi with rfl | rfl | rfl <;> rcases hdj with rfl | rfl | rfl
          · exact False.elim (hij rfl)
          · rw [hgk 2 (by decide) (by decide), Int.add_zero]
          · rw [hgk 1 (by decide) (by decide), Int.add_zero]
          · rw [hgk 2 (by decide) (by decide), Int.add_zero, Int.add_comm]
          · exact False.elim (hij rfl)
          · rw [hgk 0 (by decide) (by decide), Int.zero_add]
          · rw [hgk 1 (by decide) (by decide), Int.add_zero, Int.add_comm]
          · rw [hgk 0 (by decide) (by decide), Int.zero_add, Int.add_comm]
          · exact False.elim (hij rfl)
        have hstep := h3to2 (fun k => S4.w (p k) out * (tdsDot3 (S4.u (p k)) (X i j) * tdsDot3 (S4.v (p k)) b))
          (fun k hki hkj => by dsimp only; rw [hk k hki hkj]; simp)
        rw [hstep]; dsimp only; rw [hi, hj]
      have hXnz : X i j 0 ≠ 0 ∨ X i j 1 ≠ 0 ∨ X i j 2 ≠ 0 := by
        have hnz : tdsDot3 (S4.u (p i)) (X i j) ≠ 0 := by
          rw [tdsDot3_sub_lin, hAorth i j hij, Int.mul_zero, Int.sub_zero]
          exact Int.mul_ne_zero (hcj j) (hAdiag i)
        by_cases e0 : X i j 0 = 0
        · by_cases e1 : X i j 1 = 0
          · by_cases e2 : X i j 2 = 0
            · exfalso; apply hnz; rw [tdsDot3_eq, e0, e1, e2]; simp
            · exact Or.inr (Or.inr e2)
          · exact Or.inr (Or.inl e1)
        · exact Or.inl e0
      have hvind : ∀ α β : Int, (∀ b : Fin 3 → Int, α * tdsDot3 (S4.v (p i)) b + β * tdsDot3 (S4.v (p j)) b = 0) →
          α = 0 ∧ β = 0 := by
        intro α β hlin
        by_cases ha : α = 0
        · by_cases hb : β = 0
          · exact ⟨ha, hb⟩
          · exfalso
            have hvj0 : ∀ b, tdsDot3 (S4.v (p j)) b = 0 := fun b =>
              (Int.mul_eq_zero.mp (by have h := hlin b; rw [ha, Int.zero_mul, Int.zero_add] at h; exact h)).resolve_left hb
            exact hRank2Contra (X i j) 1 (S4.w (p i))
              (fun b => c j * tdsDot3 (S4.u (p i)) (A i) * tdsDot3 (S4.v (p i)) b)
              (by decide) hXnz (fun b out => by rw [Int.one_mul, h2t b out, hvj0 b]; simp)
        · exfalso
          let s1 : Int := c j * tdsDot3 (S4.u (p i)) (A i)
          let s2 : Int := -(c i * tdsDot3 (S4.u (p j)) (A j))
          let wComb : Fin 3 → Int := fun out =>
            S4.w (p i) out * (-(β * s1)) + S4.w (p j) out * (α * s2)
          have h1s : ∀ b out, α * tdsCross3Mul (X i j) b out = wComb out * tdsDot3 (S4.v (p j)) b := by
            intro b out
            rw [h2t b out, Int.mul_add]
            have hb : α * tdsDot3 (S4.v (p i)) b = - (β * tdsDot3 (S4.v (p j)) b) := by
              have h := hlin b; omega
            have t1 : α * (S4.w (p i) out * (s1 * tdsDot3 (S4.v (p i)) b)) =
                S4.w (p i) out * (-(β * s1)) * tdsDot3 (S4.v (p j)) b := by
              have e1 : α * (S4.w (p i) out * (s1 * tdsDot3 (S4.v (p i)) b)) =
                  S4.w (p i) out * (s1 * (α * tdsDot3 (S4.v (p i)) b)) := by
                rw [← Int.mul_assoc, Int.mul_comm α (S4.w (p i) out), Int.mul_assoc,
                    ← Int.mul_assoc α s1, Int.mul_comm α s1, Int.mul_assoc]
              rw [e1, hb, Int.mul_neg, Int.mul_neg, Int.mul_neg, Int.neg_mul]
              congr 1
              rw [← Int.mul_assoc s1 β, Int.mul_comm s1 β, ← Int.mul_assoc]
            have t2 : α * (S4.w (p j) out * (s2 * tdsDot3 (S4.v (p j)) b)) =
                S4.w (p j) out * (α * s2) * tdsDot3 (S4.v (p j)) b := by
              rw [← Int.mul_assoc, Int.mul_comm α (S4.w (p j) out), Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
            change α * (S4.w (p i) out * (s1 * tdsDot3 (S4.v (p i)) b)) +
                   α * (S4.w (p j) out * (s2 * tdsDot3 (S4.v (p j)) b)) = _
            rw [t1, t2, ← Int.add_mul]
          exact hRank2Contra (X i j) α wComb (fun b => tdsDot3 (S4.v (p j)) b) ha hXnz h1s
      have hdot0 : ∀ b : Fin 3 → Int,
          (tdsDot3 (S4.w (p i)) (X i j) * (c j * tdsDot3 (S4.u (p i)) (A i))) * tdsDot3 (S4.v (p i)) b +
          (tdsDot3 (S4.w (p j)) (X i j) * (-(c i * tdsDot3 (S4.u (p j)) (A j)))) * tdsDot3 (S4.v (p j)) b = 0 := by
        intro b
        have horth : X i j 0 * tdsCross3Mul (X i j) b 0 +
                     X i j 1 * tdsCross3Mul (X i j) b 1 +
                     X i j 2 * tdsCross3Mul (X i j) b 2 = 0 := by
          simp only [tdsCross3Mul, Int.mul_sub]
          have e0 : X i j 0 * (X i j 1 * b 2) = X i j 1 * (X i j 0 * b 2) := by rw [← Int.mul_assoc, Int.mul_comm (X i j 0) (X i j 1), Int.mul_assoc]
          have e1 : X i j 0 * (X i j 2 * b 1) = X i j 2 * (X i j 0 * b 1) := by rw [← Int.mul_assoc, Int.mul_comm (X i j 0) (X i j 2), Int.mul_assoc]
          have e2 : X i j 1 * (X i j 2 * b 0) = X i j 2 * (X i j 1 * b 0) := by rw [← Int.mul_assoc, Int.mul_comm (X i j 1) (X i j 2), Int.mul_assoc]
          rw [e0, e1, e2]; omega
        rw [h2t b 0, h2t b 1, h2t b 2] at horth
        let t1 := c j * tdsDot3 (S4.u (p i)) (A i)
        let t2 := -(c i * tdsDot3 (S4.u (p j)) (A j))
        let v1 := tdsDot3 (S4.v (p i)) b
        let v2 := tdsDot3 (S4.v (p j)) b
        have assoc4 : ∀ x w t v : Int, x * (w * (t * v)) = w * x * t * v := by
          intro x w t v
          rw [← Int.mul_assoc x w, Int.mul_comm x w, ← Int.mul_assoc]
        have hexp : X i j 0 * (S4.w (p i) 0 * (t1 * v1) + S4.w (p j) 0 * (t2 * v2)) +
                    X i j 1 * (S4.w (p i) 1 * (t1 * v1) + S4.w (p j) 1 * (t2 * v2)) +
                    X i j 2 * (S4.w (p i) 2 * (t1 * v1) + S4.w (p j) 2 * (t2 * v2)) =
                    tdsDot3 (S4.w (p i)) (X i j) * t1 * v1 +
                    tdsDot3 (S4.w (p j)) (X i j) * t2 * v2 := by
          rw [tdsDot3_eq (S4.w (p i)), tdsDot3_eq (S4.w (p j))]
          simp only [Int.mul_add, Int.add_mul, assoc4]; omega
        exact hexp.symm.trans horth
      rcases hvind _ _ hdot0 with ⟨z1, z2⟩
      have hi_nz : c j * tdsDot3 (S4.u (p i)) (A i) ≠ 0 := Int.mul_ne_zero (hcj j) (hAdiag i)
      have hj_nz : -(c i * tdsDot3 (S4.u (p j)) (A j)) ≠ 0 := by
        intro hneg; exact Int.mul_ne_zero (hcj i) (hAdiag j) (Int.neg_eq_zero.mp hneg)
      exact ⟨(Int.mul_eq_zero.mp z1).resolve_right hi_nz, (Int.mul_eq_zero.mp z2).resolve_right hj_nz⟩
    have h01 := hX_orth_w 0 1 (by decide)
    have h02 := hX_orth_w 0 2 (by decide)
    have h12 := hX_orth_w 1 2 (by decide)
    have hrelX : ∀ col, c 0 * X 1 2 col = c 1 * X 0 2 col - c 2 * X 0 1 col := by
      intro col; simp only [X, Int.mul_sub]
      have t1 : c 0 * (c 2 * A 1 col) = c 2 * (c 0 * A 1 col) := by rw [← Int.mul_assoc, Int.mul_comm (c 0) (c 2), Int.mul_assoc]
      have t2 : c 0 * (c 1 * A 2 col) = c 1 * (c 0 * A 2 col) := by rw [← Int.mul_assoc, Int.mul_comm (c 0) (c 1), Int.mul_assoc]
      have t3 : c 1 * (c 2 * A 0 col) = c 2 * (c 1 * A 0 col) := by rw [← Int.mul_assoc, Int.mul_comm (c 1) (c 2), Int.mul_assoc]
      rw [t1, t2, t3]; omega
    have hw1_02 : tdsDot3 (S4.w (p 1)) (X 0 2) = 0 := by
      have hm : c 1 * tdsDot3 (S4.w (p 1)) (X 0 2) = 0 := by
        have h := tdsDot3_sub_lin (S4.w (p 1)) (X 0 2) (X 0 1) (c 1) (c 2)
        have hl : tdsDot3 (S4.w (p 1)) (fun col => c 1 * X 0 2 col - c 2 * X 0 1 col) = c 0 * tdsDot3 (S4.w (p 1)) (X 1 2) := by
          rw [tdsDot3_eq, tdsDot3_eq, ← hrelX 0, ← hrelX 1, ← hrelX 2]
          simp only [Int.mul_add]
          have a0 : S4.w (p 1) 0 * (c 0 * X 1 2 0) = c 0 * (S4.w (p 1) 0 * X 1 2 0) := by rw [← Int.mul_assoc, Int.mul_comm (S4.w (p 1) 0) (c 0), Int.mul_assoc]
          have a1 : S4.w (p 1) 1 * (c 0 * X 1 2 1) = c 0 * (S4.w (p 1) 1 * X 1 2 1) := by rw [← Int.mul_assoc, Int.mul_comm (S4.w (p 1) 1) (c 0), Int.mul_assoc]
          have a2 : S4.w (p 1) 2 * (c 0 * X 1 2 2) = c 0 * (S4.w (p 1) 2 * X 1 2 2) := by rw [← Int.mul_assoc, Int.mul_comm (S4.w (p 1) 2) (c 0), Int.mul_assoc]
          rw [a0, a1, a2]
        rw [hl, h12.1, h01.2] at h; simp at h; exact h.symm
      exact (Int.mul_eq_zero.mp hm).resolve_left (hcj 1)
    have hw2_01 : tdsDot3 (S4.w (p 2)) (X 0 1) = 0 := by
      have hm : c 2 * tdsDot3 (S4.w (p 2)) (X 0 1) = 0 := by
        have h := tdsDot3_sub_lin (S4.w (p 2)) (X 0 2) (X 0 1) (c 1) (c 2)
        have hl : tdsDot3 (S4.w (p 2)) (fun col => c 1 * X 0 2 col - c 2 * X 0 1 col) = c 0 * tdsDot3 (S4.w (p 2)) (X 1 2) := by
          rw [tdsDot3_eq, tdsDot3_eq, ← hrelX 0, ← hrelX 1, ← hrelX 2]
          simp only [Int.mul_add]
          have a0 : S4.w (p 2) 0 * (c 0 * X 1 2 0) = c 0 * (S4.w (p 2) 0 * X 1 2 0) := by rw [← Int.mul_assoc, Int.mul_comm (S4.w (p 2) 0) (c 0), Int.mul_assoc]
          have a1 : S4.w (p 2) 1 * (c 0 * X 1 2 1) = c 0 * (S4.w (p 2) 1 * X 1 2 1) := by rw [← Int.mul_assoc, Int.mul_comm (S4.w (p 2) 1) (c 0), Int.mul_assoc]
          have a2 : S4.w (p 2) 2 * (c 0 * X 1 2 2) = c 0 * (S4.w (p 2) 2 * X 1 2 2) := by rw [← Int.mul_assoc, Int.mul_comm (S4.w (p 2) 2) (c 0), Int.mul_assoc]
          rw [a0, a1, a2]
        rw [hl, h12.2, h02.2] at h; simp at h; omega
      exact (Int.mul_eq_zero.mp hm).resolve_left (hcj 2)
    let α : Int := tdsDot3 (S4.w q0) (X 0 2)
    let β : Int := tdsDot3 (S4.w q0) (X 0 1)
    have hC0_exists : ∃ C0 : Fin 3 → Int, (C0 0 ≠ 0 ∨ C0 1 ≠ 0 ∨ C0 2 ≠ 0) ∧
        (∀ r : Fin 4, tdsDot3 (S4.w r) C0 = 0) := by
      by_cases ha : α = 0
      · refine ⟨X 0 2, ?_, ?_⟩
        · have hnz : tdsDot3 (S4.u (p 2)) (X 0 2) ≠ 0 := by
            rw [tdsDot3_sub_lin, hAorth 2 0 (by decide), Int.mul_zero, Int.zero_sub]
            intro hneg; exact Int.mul_ne_zero (hcj 0) (hAdiag 2) (Int.neg_eq_zero.mp hneg)
          by_cases e0 : X 0 2 0 = 0
          · by_cases e1 : X 0 2 1 = 0
            · by_cases e2 : X 0 2 2 = 0
              · exfalso; apply hnz; rw [tdsDot3_eq, e0, e1, e2]; simp
              · exact Or.inr (Or.inr e2)
            · exact Or.inr (Or.inl e1)
          · exact Or.inl e0
        · intro r
          rcases hmem4 r with rfl | rfl | rfl | rfl
          · exact h02.1
          · exact hw1_02
          · exact h02.2
          · exact ha
      · let C0 : Fin 3 → Int := fun col => α * X 0 1 col - β * X 0 2 col
        refine ⟨C0, ?_, ?_⟩
        · have hnz : tdsDot3 (S4.u (p 1)) C0 ≠ 0 := by
            rw [tdsDot3_sub_lin]
            have h11 : tdsDot3 (S4.u (p 1)) (X 0 1) = -(c 0 * tdsDot3 (S4.u (p 1)) (A 1)) := by
              rw [tdsDot3_sub_lin, hAorth 1 0 (by decide), Int.mul_zero, Int.zero_sub]
            have h12' : tdsDot3 (S4.u (p 1)) (X 0 2) = 0 := by
              rw [tdsDot3_sub_lin, hAorth 1 0 (by decide), hAorth 1 2 (by decide)]; simp
            rw [h11, h12', Int.mul_zero, Int.sub_zero]
            have hneg_nz : -(c 0 * tdsDot3 (S4.u (p 1)) (A 1)) ≠ 0 := by
              intro hneg; exact Int.mul_ne_zero (hcj 0) (hAdiag 1) (Int.neg_eq_zero.mp hneg)
            exact Int.mul_ne_zero ha hneg_nz
          by_cases e0 : C0 0 = 0
          · by_cases e1 : C0 1 = 0
            · by_cases e2 : C0 2 = 0
              · exfalso; apply hnz; rw [tdsDot3_eq, e0, e1, e2]; simp
              · exact Or.inr (Or.inr e2)
            · exact Or.inr (Or.inl e1)
          · exact Or.inl e0
        · intro r
          rcases hmem4 r with rfl | rfl | rfl | rfl
          · rw [tdsDot3_sub_lin, h01.1, h02.1]; simp
          · rw [tdsDot3_sub_lin, h01.2, hw1_02]; simp
          · rw [tdsDot3_sub_lin, hw2_01, h02.2]; simp
          · rw [tdsDot3_sub_lin]; change α * β - β * α = 0; rw [Int.mul_comm α β]; omega
    rcases hC0_exists with ⟨C0, hC0nz, hC0kill⟩
    have hkillOut : ∀ a b, tdsDot3 C0 (tdsCross3Mul a b) = 0 := by
      intro a b
      have h1 : tdsDot3 C0 (tdsCross3Mul a b) =
          finSum (fun out : Fin 3 => C0 out * evalScheme S4 a b out) := by
        unfold tdsDot3; apply finSum_congr; intro out; rw [hcomp]
      rw [h1]
      have h2 : finSum (fun out : Fin 3 => C0 out * evalScheme S4 a b out) =
          finSum (fun r : Fin 4 => tdsDot3 (S4.w r) C0 * (tdsDot3 (S4.u r) a * tdsDot3 (S4.v r) b)) := by
        have hs : finSum (fun out : Fin 3 => C0 out * evalScheme S4 a b out) =
            finSum (fun out : Fin 3 => finSum (fun r : Fin 4 =>
              (S4.w r out * C0 out) * (tdsDot3 (S4.u r) a * tdsDot3 (S4.v r) b))) := by
          apply finSum_congr; intro out; unfold evalScheme; rw [← finSum_mul_left]
          apply finSum_congr; intro r
          dsimp only [tdsDot3]
          rw [← Int.mul_assoc, Int.mul_comm (C0 out) (S4.w r out)]
        rw [hs, finSum_comm]
        apply finSum_congr; intro r; rw [finSum_mul_right]; rfl
      rw [h2]
      have hz : finSum (fun r : Fin 4 => tdsDot3 (S4.w r) C0 * (tdsDot3 (S4.u r) a * tdsDot3 (S4.v r) b)) =
          finSum (fun _ : Fin 4 => (0 : Int)) := by
        apply finSum_congr; intro r; rw [hC0kill r, Int.zero_mul]
      exact hz.trans finSum_zero
    have z0 := hkillOut (stdBasis 1) (stdBasis 2)
    have z1 := hkillOut (stdBasis 2) (stdBasis 0)
    have z2 := hkillOut (stdBasis 0) (stdBasis 1)
    rw [tdsDot3_eq] at z0 z1 z2
    simp [tdsCross3Mul, stdBasis] at z0 z1 z2
    rcases hC0nz with h0 | h1 | h2
    · exact h0 z0
    · exact h1 z1
    · exact h2 z2
  · exact hge

/-! ## Part 5: Wave 36 Exact Integer Champion Certifications

Pure algebraic `Int` certifications (zero `sorry`, zero `Classical.choice`, zero `native_decide`):
1. `cross3_fast5_correct` & `cross3_fast5_scheme_correct`: Exact unit-`{-1, 0, +1}` 5-mul
   3D cross-product (`so_3`, `nnz = 24`), sealing `R_Z(so_3) = 5` with `cross3_int_rank_ge_5`!
2. `so4_scaled2_fast10_correct`: Exact unit-`{-1, 0, +1}` 10-mul scheme computing `2 * [A, B]`
   on `so_4` (`6×6×6`, `nnz = 96`, slashing schoolbook 24 / naive 36 -> 10), certifying `R_Q(so_4) ≤ 10`!
3. `sym3_jordan_fast13_correct`: Exact `denom = 1` 13-mul scheme for the `Sym3` Jordan algebra
   `S1 * S2 + S2 * S1` (`6×6×6`, `nnz = 75`, slashing schoolbook `27 -> 13`, saving 14 muls)!
4. `zorn_octonion_fast22_nnz150_correct`: Wave 36's new unit-`{-1, 0, +1}` rank-22 `nnz = 150`
   Zorn split-octonion sparsity champion (saving 4 nonzeros over Wave 31's `nnz = 154`)! -/

/-- 3D vector for `so_3` cross-product certification (unique `TDS` name). -/
structure Vec3TDS where
  x0 : Int
  x1 : Int
  x2 : Int
  deriving Repr, DecidableEq

/-- Schoolbook 3D cross product `a × b` (`so_3` Lie bracket, 6 muls). -/
def cross3Schoolbook (a b : Vec3TDS) : Vec3TDS :=
  {
    x0 := a.x1 * b.x2 - a.x2 * b.x1
    x1 := a.x2 * b.x0 - a.x0 * b.x2
    x2 := a.x0 * b.x1 - a.x1 * b.x0
  }

/-- Exact unit-`{-1, 0, +1}` 5-multiplication 3D cross product (`nnz = 24`). -/
def cross3Fast5 (a b : Vec3TDS) : Vec3TDS :=
  let m0 := a.x1 * (-b.x0 + b.x1 + b.x2)
  let m1 := (-a.x0 + a.x1) * (b.x1 + b.x2)
  let m2 := a.x0 * b.x2
  let m3 := a.x2 * b.x0
  let m4 := (a.x1 + a.x2) * (-b.x0 + b.x1)
  {
    x0 := m0 - m3 - m4
    x1 := -m2 + m3
    x2 := m0 - m1 - m2
  }

/-- Formal certification that `cross3Fast5` computes `a × b` for all `a, b : Vec3TDS` over `Int`. -/
theorem cross3_fast5_correct (a b : Vec3TDS) :
    cross3Fast5 a b = cross3Schoolbook a b := by
  unfold cross3Fast5 cross3Schoolbook
  dsimp only
  congr 1 <;>
    ((try simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]); omega)

/-- Explicit rank-5 `BilinScheme 3 3 3 5` for `so_3` (`a × b`), matching `cross3_int_rank_ge_5`. -/
def cross3Fast5Scheme : BilinScheme 3 3 3 5 where
  u r i := match r.val, i.val with
    | 0, 1 => 1
    | 1, 0 => -1
    | 1, 1 => 1
    | 2, 0 => 1
    | 3, 2 => 1
    | 4, 1 => 1
    | 4, 2 => 1
    | _, _ => 0
  v r j := match r.val, j.val with
    | 0, 0 => -1
    | 0, 1 => 1
    | 0, 2 => 1
    | 1, 1 => 1
    | 1, 2 => 1
    | 2, 2 => 1
    | 3, 0 => 1
    | 4, 0 => -1
    | 4, 1 => 1
    | _, _ => 0
  w r k := match r.val, k.val with
    | 0, 0 => 1
    | 0, 2 => 1
    | 1, 2 => -1
    | 2, 1 => -1
    | 2, 2 => -1
    | 3, 0 => -1
    | 3, 1 => 1
    | 4, 0 => -1
    | _, _ => 0

/-- Formal certification that `cross3Fast5Scheme` computes `tdsCross3Mul` (sealing `R_Z(so_3) = 5`
    together with `cross3_int_rank_ge_5`!). -/
theorem cross3_fast5_scheme_correct (a b : Fin 3 → Int) (out : Fin 3) :
    evalScheme cross3Fast5Scheme a b out = tdsCross3Mul a b out := by
  have hf5 : ∀ g : Fin 5 → Int, finSum g = g 0 + g 1 + g 2 + g 3 + g 4 := by
    intro g; show g 0 + (g 1 + (g 2 + (g 3 + (g 4 + 0)))) = _; omega
  have hf3 : ∀ g : Fin 3 → Int, finSum g = g 0 + g 1 + g 2 := by
    intro g; show g 0 + (g 1 + (g 2 + 0)) = _; omega
  have hu0 : finSum (fun i : Fin 3 => cross3Fast5Scheme.u 0 i * a i) = a 1 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hu1 : finSum (fun i : Fin 3 => cross3Fast5Scheme.u 1 i * a i) = -a 0 + a 1 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hu2 : finSum (fun i : Fin 3 => cross3Fast5Scheme.u 2 i * a i) = a 0 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hu3 : finSum (fun i : Fin 3 => cross3Fast5Scheme.u 3 i * a i) = a 2 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hu4 : finSum (fun i : Fin 3 => cross3Fast5Scheme.u 4 i * a i) = a 1 + a 2 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hv0 : finSum (fun j : Fin 3 => cross3Fast5Scheme.v 0 j * b j) = -b 0 + b 1 + b 2 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hv1 : finSum (fun j : Fin 3 => cross3Fast5Scheme.v 1 j * b j) = b 1 + b 2 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hv2 : finSum (fun j : Fin 3 => cross3Fast5Scheme.v 2 j * b j) = b 2 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hv3 : finSum (fun j : Fin 3 => cross3Fast5Scheme.v 3 j * b j) = b 0 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hv4 : finSum (fun j : Fin 3 => cross3Fast5Scheme.v 4 j * b j) = -b 0 + b 1 := by rw [hf3]; dsimp [cross3Fast5Scheme]; omega
  have hout : out = 0 ∨ out = 1 ∨ out = 2 := by
    rcases out with ⟨v, hv⟩
    match v, hv with
    | 0, _ => exact Or.inl rfl
    | 1, _ => exact Or.inr (Or.inl rfl)
    | 2, _ => exact Or.inr (Or.inr rfl)
  rcases hout with rfl | rfl | rfl <;> (
    unfold evalScheme tdsCross3Mul
    rw [hf5]
    dsimp only
    rw [hu0, hu1, hu2, hu3, hu4, hv0, hv1, hv2, hv3, hv4]
    dsimp only [cross3Fast5Scheme]
    (try simp only [Int.zero_mul, Int.mul_zero, Int.one_mul, Int.mul_one,
      Int.neg_mul, Int.mul_neg, Int.add_zero, Int.zero_add, Int.add_mul, Int.mul_add,
      Int.sub_mul, Int.mul_sub, Int.neg_neg])
    omega)

/-- Skew-symmetric `4×4` matrix (`so_4`, 6 independent upper-triangular entries). -/
structure Skew4TDS where
  e01 : Int
  e02 : Int
  e03 : Int
  e12 : Int
  e13 : Int
  e23 : Int
  deriving Repr, DecidableEq

/-- Schoolbook `2 * [A, B]` on `so_4` (`6×6×6`, 24 bracket terms). -/
def so4Scaled2Schoolbook (a b : Skew4TDS) : Skew4TDS :=
  {
    e01 := (-2) * (a.e02 * b.e12) - 2 * (a.e03 * b.e13) + 2 * (a.e12 * b.e02) + 2 * (a.e13 * b.e03)
    e02 := 2 * (a.e01 * b.e12) - 2 * (a.e03 * b.e23) - 2 * (a.e12 * b.e01) + 2 * (a.e23 * b.e03)
    e03 := 2 * (a.e01 * b.e13) + 2 * (a.e02 * b.e23) - 2 * (a.e13 * b.e01) - 2 * (a.e23 * b.e02)
    e12 := (-2) * (a.e01 * b.e02) + 2 * (a.e02 * b.e01) - 2 * (a.e13 * b.e23) + 2 * (a.e23 * b.e13)
    e13 := (-2) * (a.e01 * b.e03) + 2 * (a.e03 * b.e01) + 2 * (a.e12 * b.e23) - 2 * (a.e23 * b.e12)
    e23 := (-2) * (a.e02 * b.e03) + 2 * (a.e03 * b.e02) - 2 * (a.e12 * b.e13) + 2 * (a.e13 * b.e12)
  }

/-- Wave 36 exact unit-`{-1, 0, +1}` 10-multiplication scheme computing `2 * [A, B]` on `so_4`
    (`nnz = 96`, derived from `so_4 ≅ so_3 ⊕ so_3`, certifying `R_Q(so_4) ≤ 10` with `W_denom = 2`). -/
def so4Scaled2Fast10 (a b : Skew4TDS) : Skew4TDS :=
  let m0 := (a.e02 - a.e13) * (-b.e01 + b.e02 + b.e03 + b.e12 - b.e13 - b.e23)
  let m1 := (-a.e01 + a.e02 - a.e13 - a.e23) * (b.e02 + b.e03 + b.e12 - b.e13)
  let m2 := (a.e01 + a.e23) * (b.e03 + b.e12)
  let m3 := (a.e03 + a.e12) * (b.e01 + b.e23)
  let m4 := (a.e02 + a.e03 + a.e12 - a.e13) * (-b.e01 + b.e02 - b.e13 - b.e23)
  let m5 := (a.e02 + a.e13) * (-b.e01 + b.e02 + b.e03 - b.e12 + b.e13 + b.e23)
  let m6 := (-a.e01 + a.e02 + a.e13 + a.e23) * (b.e02 + b.e03 - b.e12 + b.e13)
  let m7 := (a.e01 - a.e23) * (b.e03 - b.e12)
  let m8 := (a.e03 - a.e12) * (b.e01 - b.e23)
  let m9 := (a.e02 + a.e03 - a.e12 + a.e13) * (-b.e01 + b.e02 + b.e13 + b.e23)
  {
    e01 := -m0 + m3 + m4 + m5 - m8 - m9
    e02 := m2 - m3 - m7 + m8
    e03 := -m0 + m1 + m2 + m5 - m6 - m7
    e12 := -m0 + m1 + m2 - m5 + m6 + m7
    e13 := -m2 + m3 - m7 + m8
    e23 := -m0 + m3 + m4 - m5 + m8 + m9
  }

/-- Formal certification of Wave 36's rank-10 `so_4` scheme (`2 * [A, B]`) over `Int`. -/
theorem so4_scaled2_fast10_correct (a b : Skew4TDS) :
    so4Scaled2Fast10 a b = so4Scaled2Schoolbook a b := by
  unfold so4Scaled2Fast10 so4Scaled2Schoolbook
  dsimp only
  congr 1 <;>
    (simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]; omega)

/-- Symmetric `3×3` matrix (`Sym3` Jordan algebra, 6 coordinates). -/
structure Sym3TDS where
  s00 : Int
  s01 : Int
  s02 : Int
  s11 : Int
  s12 : Int
  s22 : Int
  deriving Repr, DecidableEq

/-- Schoolbook `Sym3` Jordan product `S1 * S2 + S2 * S1` (`6×6×6`, 27 schoolbook products). -/
def sym3JordanSchoolbook (a b : Sym3TDS) : Sym3TDS :=
  {
    s00 := 2 * (a.s00 * b.s00) + 2 * (a.s01 * b.s01) + 2 * (a.s02 * b.s02)
    s01 := a.s00 * b.s01 + a.s01 * b.s00 + a.s01 * b.s11 + a.s02 * b.s12 + a.s11 * b.s01 + a.s12 * b.s02
    s02 := a.s00 * b.s02 + a.s01 * b.s12 + a.s02 * b.s00 + a.s02 * b.s22 + a.s12 * b.s01 + a.s22 * b.s02
    s11 := 2 * (a.s01 * b.s01) + 2 * (a.s11 * b.s11) + 2 * (a.s12 * b.s12)
    s12 := a.s01 * b.s02 + a.s02 * b.s01 + a.s11 * b.s12 + a.s12 * b.s11 + a.s12 * b.s22 + a.s22 * b.s12
    s22 := 2 * (a.s02 * b.s02) + 2 * (a.s12 * b.s12) + 2 * (a.s22 * b.s22)
  }

/-- Wave 36 exact `denom = 1` 13-multiplication `Sym3` Jordan scheme (`nnz = 75`, saving 14 muls). -/
def sym3JordanFast13 (a b : Sym3TDS) : Sym3TDS :=
  let m0 := a.s00 * b.s00
  let m1 := (-a.s01) * (-b.s00 + b.s01 + b.s02 - b.s11 + b.s12)
  let m2 := (-a.s12) * (-b.s12)
  let m3 := (a.s00 - a.s01 - a.s12 + a.s22) * b.s02
  let m4 := (a.s01 + a.s02 + a.s12) * (-b.s01 - b.s02 - b.s12)
  let m5 := (-a.s12) * (-b.s01 - b.s02 + b.s11 + b.s22)
  let m6 := (a.s00 - a.s02 + a.s11 - a.s12) * (-b.s01)
  let m7 := (-a.s01) * (-b.s01)
  let m8 := (-a.s02) * (-b.s00 + b.s01 + b.s02 + b.s12 - b.s22)
  let m9 := a.s11 * b.s11
  let m10 := (a.s01 + a.s02 - a.s11 - a.s22) * (-b.s12)
  let m11 := (-a.s02) * b.s02
  let m12 := a.s22 * b.s22
  {
    s00 := 2 * m0 + 2 * m7 - 2 * m11
    s01 := m1 - m2 - m4 - m6 + m11
    s02 := -m2 + m3 - m4 - m7 + m8
    s11 := 2 * m2 + 2 * m7 + 2 * m9
    s12 := -m2 - m4 - m5 - m7 + m10 + m11
    s22 := 2 * m2 - 2 * m11 + 2 * m12
  }

/-- Formal certification of Wave 36's exact-`Z` rank-13 `Sym3` Jordan champion (`27 -> 13`). -/
theorem sym3_jordan_fast13_correct (a b : Sym3TDS) :
    sym3JordanFast13 a b = sym3JordanSchoolbook a b := by
  unfold sym3JordanFast13 sym3JordanSchoolbook
  dsimp only
  congr 1 <;>
    (simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]; omega)

/-- Zorn split-octonion vector-matrix (`2×2` with `a0, a1` scalars, `(a2,a3,b0)` & `(b1,b2,b3)` vectors). -/
structure ZornOctTDS where
  a0 : Int
  a1 : Int
  a2 : Int
  a3 : Int
  b0 : Int
  b1 : Int
  b2 : Int
  b3 : Int
  deriving Repr, DecidableEq

/-- Schoolbook Zorn split-octonion multiplication (32 bilinear terms). -/
def zornSchoolbookTDS (a b : ZornOctTDS) : ZornOctTDS :=
  {
    a0 := a.a0 * b.a0 + a.a2 * b.b1 + a.a3 * b.b2 + a.b0 * b.b3
    a1 := a.a1 * b.a1 + a.b1 * b.a2 + a.b2 * b.a3 + a.b3 * b.b0
    a2 := a.a0 * b.a2 + a.a2 * b.a1 - a.b2 * b.b3 + a.b3 * b.b2
    a3 := a.a0 * b.a3 + a.a3 * b.a1 + a.b1 * b.b3 - a.b3 * b.b1
    b0 := a.a0 * b.b0 + a.b0 * b.a1 - a.b1 * b.b2 + a.b2 * b.b1
    b1 := a.a1 * b.b1 + a.a3 * b.b0 - a.b0 * b.a3 + a.b1 * b.a0
    b2 := a.a1 * b.b2 - a.a2 * b.b0 + a.b0 * b.a2 + a.b2 * b.a0
    b3 := a.a1 * b.b3 + a.a2 * b.a3 - a.a3 * b.a2 + a.b3 * b.a0
  }

/-- Wave 36 exact unit-`{-1, 0, +1}` rank-22 `nnz = 150` Zorn split-octonion champion
    (improving Wave 31's `nnz = 154` by 4 nonzeros!). -/
def zornFast22Nnz150 (a b : ZornOctTDS) : ZornOctTDS :=
  let m0 := (a.a1 - a.a2 + a.b3) * (-b.a1)
  let m1 := (a.a2 - a.b3) * (-b.a1 + b.b0)
  let m2 := (a.a0 + a.a3 - a.b1) * (-b.a0 - b.a2)
  let m3 := (a.b0 + a.b1) * (b.a2 + b.b2)
  let m4 := (-a.a1 - a.a3 + a.b1 + a.b2 - a.b3) * b.b3
  let m5 := (-a.a2 - a.b0 + a.b2) * (-b.a3 + b.b1)
  let m6 := (a.a3 - a.b1 + a.b3) * (-b.a0 + b.b3)
  let m7 := a.a0 * (-b.a2 - b.b0)
  let m8 := (-a.b2) * (b.a3 + b.b3)
  let m9 := a.b0 * (b.a1 + b.a2 - b.a3 + b.b1 + b.b2 - b.b3)
  let m10 := (a.a0 - a.b1) * b.a2
  let m11 := (-a.b3) * (-b.a1 + b.b0 - b.b2)
  let m12 := (-a.a3 - a.b3) * (-b.a0 + b.a1 - b.b0 - b.b1 + b.b2 + b.b3)
  let m13 := (a.a0 - a.a2 + a.b2) * (-b.a3)
  let m14 := (a.a1 - a.b0 - a.b1) * b.b2
  let m15 := (a.a0 - a.a2) * (-b.a3 - b.b0)
  let m16 := (a.a1 - a.a2 - a.a3 - a.b0 + a.b2) * (-b.b1)
  let m17 := (-a.b2) * (b.a0 + b.a3)
  let m18 := (-a.a3) * (-b.a0 - b.a2 - b.b0 - b.b1)
  let m19 := (-a.b0 + a.b2) * (-b.a3 + b.b1 - b.b3)
  let m20 := (-a.a0) * (-b.a0 - b.a3)
  let m21 := (-a.a3) * (-b.b2)
  {
    a0 := -m5 - m8 + m13 + m19 + m20 + m21
    a1 := -m0 - m1 - m7 - m10 - m13 + m15
    a2 := -m1 - m7 + m8 + m11 - m13 + m15
    a3 := m2 - m6 + m10 - m11 - m12 + m18 + m20 - m21
    b0 := -m3 - m7 - m8 + m9 - m10 + m19
    b1 := m2 - m5 + m10 + m13 - m16 + m18 + m20
    b2 := m3 + m7 + m10 + m13 + m14 - m15 - m17
    b3 := m2 - m4 - m6 - m8 + m10 + m13 + m20
  }

/-- Formal certification of Wave 36's new unit-`{-1, 0, +1}` Zorn rank-22 `nnz = 150` champion! -/
theorem zorn_octonion_fast22_nnz150_correct (a b : ZornOctTDS) :
    zornFast22Nnz150 a b = zornSchoolbookTDS a b := by
  unfold zornFast22Nnz150 zornSchoolbookTDS
  dsimp only
  congr 1 <;>
    (simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.neg_mul, Int.mul_neg, Int.neg_neg]; omega)

end PnpLab

