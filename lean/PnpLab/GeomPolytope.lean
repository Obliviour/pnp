/-
  PnpLab.GeomPolytope — Wave 39 (Campaign 5 — The Geometric & Symmetry Lens, H-412):
  Constructive Polytope, Tropical Geometry, Slack-Matrix, Simplicial Homology &
  Discrete Curvature Proofs in Lean 4.14.0.

  Public constructive theorems (ZERO `sorry`, ZERO `admit`, ZERO `native_decide`,
  ZERO custom `axiom`, ZERO `Classical.choice`, ZERO warnings, `autoImplicit := false`):
    1.  `gp_int_point_lp_iff_clause`       : 0/1 vertex satisfies scaled LP iff `evalClause = true`
    2.  `gp_int_point_lp_iff_verify`       : 0/1 vertex satisfies all LP clauses iff `verifySolution = true`
    3.  `gp_half_center_satisfies_all_3clauses`: Half-center `(1/2,...,1/2)` satisfies every ≥3-clause
    4.  `gp_half_center_slack_pos`         : Half-center has strict positive slack `> 0` on every ≥3-clause
    5.  `gp_unsat_3cnf_lp_gap_witness`     : Explicit UNSAT 3-CNF (`n=3`, 8 clauses) with LP feasibility
    6.  `gp_slack_matrix_nonneg`           : Nonnegativity of polytope slack matrix `b - a·v ≥ 0`
    7.  `gp_fooling_set_rank_bound`        : Universal Yannakakis fooling-set lower bound `t ≤ rank_+(S)`
    8.  `gp_tropical_clause_iff`           : Clause tropical min evaluation vanishes iff `evalClause = true`
    9.  `gp_tropical_sat_iff`              : `gpTropicalEval φ a = 0 ↔ verifySolution φ a = true`
    10. `gp_tropical_sat_exists_iff`       : Tropical variety non-emptiness iff `Satisfiable φ`
    11. `gp_boundary_sq_zero`              : Simplicial homology `∂_1 ∘ ∂_2 = 0 (mod 2)` on any triangle
    12. `gp_boundary_sq_zero_chain`        : `∂_1 ∘ ∂_2 = 0 (mod 2)` on arbitrary 2-chains
    13. `gp_boundary2_boundary3_sq_zero`   : `∂_2 ∘ ∂_3 = 0 (mod 2)` on any tetrahedron
    14. `gp_euler_poincare_universal`      : Universal rank-nullity Euler–Poincaré identity
    15. `gp_euler_poincare_triangle`       : Exact Euler–Poincaré identity on filled & hollow triangle
    16. `gp_euler_poincare_tetrahedron`    : Exact Euler–Poincaré identity on filled & hollow tetrahedron
    17. `gp_forman_ricci_bipartite_negative`: Triangle-free factor graph edge curvature `≤ -2`
    18. `gp_forman_ricci_clique_positive`  : Complete-graph `K_m` Forman–Ricci edge curvature `= m`

  Zero-dependency core module (imports ONLY `PnpLab.Basic`). All helper definitions
  are prefixed with `Gp`/`gp` to prevent symbol collisions across `lean/PnpLab/`.
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Hypercube Carving & Fractional `1/2`-Center LP Trap -/

/-- Evaluate a literal at a 2×-scaled rational point `x2 : Fin n → Nat`
    representing `x_i = (x2 i) / 2` (for `x2 i ∈ {0, 1, 2}`). -/
def gpEvalLitScaled2 {n : Nat} (x2 : Fin n → Nat) (l : Lit n) : Nat :=
  if l.2 then x2 l.1 else 2 - x2 l.1

/-- Sum of 2×-scaled literal values across a clause (LP feasibility requires `≥ 2`). -/
def gpClauseSumScaled2 {n : Nat} (x2 : Fin n → Nat) : Clause n → Nat
  | [] => 0
  | l :: rest => gpEvalLitScaled2 x2 l + gpClauseSumScaled2 x2 rest

/-- The fractional center `(1/2, ..., 1/2)` scaled by 2 is identically `1`. -/
def gpHalfCenter2 (n : Nat) : Fin n → Nat :=
  fun _ => 1

/-- Embed a Boolean assignment `a : Assignment n` as a 2×-scaled hypercube vertex in `{0, 2}^n`. -/
def gpIntPoint2 {n : Nat} (a : Assignment n) : Fin n → Nat :=
  fun i => if a i then 2 else 0

private theorem gp_evalLitScaled2_int {n : Nat} (a : Assignment n) (l : Lit n) :
    gpEvalLitScaled2 (gpIntPoint2 a) l = if evalLit a l then 2 else 0 := by
  unfold gpEvalLitScaled2 gpIntPoint2 evalLit
  cases h1 : a l.1 <;> cases h2 : l.2 <;> rfl

/-- On any Boolean hypercube vertex `{0, 1}^n`, the scaled LP inequality `2·∑ℓ ≥ 2`
    holds if and only if `evalClause a c = true`. -/
theorem gp_int_point_lp_iff_clause {n : Nat} (a : Assignment n) (c : Clause n) :
    2 ≤ gpClauseSumScaled2 (gpIntPoint2 a) c ↔ evalClause a c = true := by
  induction c with
  | nil =>
    simp [gpClauseSumScaled2, evalClause]
  | cons l rest ih =>
    simp only [gpClauseSumScaled2, evalClause, List.any_cons, Bool.or_eq_true]
    rw [gp_evalLitScaled2_int]
    cases hl : evalLit a l
    · simp only [Bool.false_eq_true, false_or, ite_false, Nat.zero_add]
      exact ih
    · simp only [true_or, ite_true, iff_true]
      omega

/-- On any Boolean hypercube vertex `{0, 1}^n`, all scaled clause LP inequalities hold
    if and only if `verifySolution φ a = true`. -/
theorem gp_int_point_lp_iff_verify {n : Nat} (φ : CNF n) (a : Assignment n) :
    (∀ c ∈ φ, 2 ≤ gpClauseSumScaled2 (gpIntPoint2 a) c) ↔ verifySolution φ a = true := by
  unfold verifySolution
  rw [List.all_eq_true]
  constructor
  · intro h c hc
    exact (gp_int_point_lp_iff_clause a c).mp (h c hc)
  · intro h c hc
    exact (gp_int_point_lp_iff_clause a c).mpr (h c hc)

private theorem gp_clauseSumScaled2_halfCenter {n : Nat} (c : Clause n) :
    gpClauseSumScaled2 (gpHalfCenter2 n) c = c.length := by
  induction c with
  | nil => rfl
  | cons l rest ih =>
    simp only [gpClauseSumScaled2, List.length_cons, ih]
    unfold gpEvalLitScaled2 gpHalfCenter2
    cases l.2 <;> simp <;> omega

/-- Universal Fractional `1/2`-Center Theorem: for ANY CNF `φ` where every clause has
    length `≥ 3`, the half-integral point `(1/2, ..., 1/2)` (scaled by 2) achieves sum
    `≥ 3` on EVERY clause — regardless of whether `φ` is satisfiable or UNSAT! -/
theorem gp_half_center_satisfies_all_3clauses {n : Nat} (φ : CNF n)
    (h3 : ∀ c ∈ φ, 3 ≤ c.length) :
    ∀ c ∈ φ, 3 ≤ gpClauseSumScaled2 (gpHalfCenter2 n) c := by
  intro c hc
  rw [gp_clauseSumScaled2_halfCenter]
  exact h3 c hc

/-- Strict Positive LP Slack at the Half-Center: every clause of width `≥ 3` enjoys
    strict positive slack (`2·∑ℓ > 2`, i.e., unscaled slack `≥ +1/2 > 0`) at `(1/2,...,1/2)`. -/
theorem gp_half_center_slack_pos {n : Nat} (φ : CNF n)
    (h3 : ∀ c ∈ φ, 3 ≤ c.length) :
    ∀ c ∈ φ, 2 < gpClauseSumScaled2 (gpHalfCenter2 n) c := by
  intro c hc
  have h := gp_half_center_satisfies_all_3clauses φ h3 c hc
  omega

/-- Canonical 3-variable indices in `Fin 3`. -/
def gpV0 : Fin 3 := ⟨0, by decide⟩
def gpV1 : Fin 3 := ⟨1, by decide⟩
def gpV2 : Fin 3 := ⟨2, by decide⟩

/-- The complete 8-clause UNSAT 3-CNF on 3 variables `(±x_0 ∨ ±x_1 ∨ ±x_2)`. -/
def gpFull3Cnf : CNF 3 :=
  [ [(gpV0, true),  (gpV1, true),  (gpV2, true)],
    [(gpV0, true),  (gpV1, true),  (gpV2, false)],
    [(gpV0, true),  (gpV1, false), (gpV2, true)],
    [(gpV0, true),  (gpV1, false), (gpV2, false)],
    [(gpV0, false), (gpV1, true),  (gpV2, true)],
    [(gpV0, false), (gpV1, true),  (gpV2, false)],
    [(gpV0, false), (gpV1, false), (gpV2, true)],
    [(gpV0, false), (gpV1, false), (gpV2, false)] ]

private theorem gp_full3cnf_unsat : ¬ Satisfiable gpFull3Cnf := by
  rintro ⟨a, ha⟩
  cases h0 : a gpV0 <;> cases h1 : a gpV1 <;> cases h2 : a gpV2
  · rcases ha [(gpV0, true), (gpV1, true), (gpV2, true)] (by simp [gpFull3Cnf]) with ⟨l, hl, hsat⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl <;> simp_all
  · rcases ha [(gpV0, true), (gpV1, true), (gpV2, false)] (by simp [gpFull3Cnf]) with ⟨l, hl, hsat⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl <;> simp_all
  · rcases ha [(gpV0, true), (gpV1, false), (gpV2, true)] (by simp [gpFull3Cnf]) with ⟨l, hl, hsat⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl <;> simp_all
  · rcases ha [(gpV0, true), (gpV1, false), (gpV2, false)] (by simp [gpFull3Cnf]) with ⟨l, hl, hsat⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl <;> simp_all
  · rcases ha [(gpV0, false), (gpV1, true), (gpV2, true)] (by simp [gpFull3Cnf]) with ⟨l, hl, hsat⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl <;> simp_all
  · rcases ha [(gpV0, false), (gpV1, true), (gpV2, false)] (by simp [gpFull3Cnf]) with ⟨l, hl, hsat⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl <;> simp_all
  · rcases ha [(gpV0, false), (gpV1, false), (gpV2, true)] (by simp [gpFull3Cnf]) with ⟨l, hl, hsat⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl <;> simp_all
  · rcases ha [(gpV0, false), (gpV1, false), (gpV2, false)] (by simp [gpFull3Cnf]) with ⟨l, hl, hsat⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl <;> simp_all

/-- Explicit LP-vs-ILP Integrality Gap Witness: `gpFull3Cnf` is constructively proved
    BOTH unsatisfiable over `{0, 1}^3` AND strictly LP-feasible at `(1/2, 1/2, 1/2)`
    with scaled clause value `3 > 2` (unscaled `3/2 > 1`) on all 8 clauses. -/
theorem gp_unsat_3cnf_lp_gap_witness :
    (¬ Satisfiable gpFull3Cnf) ∧
    (∀ c ∈ gpFull3Cnf, c.length = 3) ∧
    (∀ c ∈ gpFull3Cnf, 3 ≤ gpClauseSumScaled2 (gpHalfCenter2 3) c) := by
  have hlen : ∀ c ∈ gpFull3Cnf, c.length = 3 := by
    intro c hc
    simp only [gpFull3Cnf, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
  have h3 : ∀ c ∈ gpFull3Cnf, 3 ≤ c.length := by
    intro c hc
    rw [hlen c hc]
    exact Nat.le_refl 3
  exact ⟨gp_full3cnf_unsat, hlen, gp_half_center_satisfies_all_3clauses gpFull3Cnf h3⟩


/-! ### Part 2: Yannakakis Slack Matrix & Constructive Fooling-Set Rank Lower Bound -/

/-- Recursive integer dot product on `Fin d` (indexed from `0` to `k - 1`). -/
def gpDotAux {d : Nat} (a v : Fin d → Int) : (k : Nat) → k ≤ d → Int
  | 0, _ => 0
  | k + 1, hk =>
    gpDotAux a v k (Nat.le_of_succ_le hk) + a ⟨k, hk⟩ * v ⟨k, hk⟩

/-- Exact integer inner product `a · v` in `ℤ^d`. -/
def gpDot {d : Nat} (a v : Fin d → Int) : Int :=
  gpDotAux a v d (Nat.le_refl d)

/-- Linear half-space `a · v ≤ b` in `ℤ^d`. -/
structure GpLinearIneq (d : Nat) where
  a : Fin d → Int
  b : Int

/-- Slack matrix entry `S_{f,v} = b_f - a_f · v`. -/
def gpSlack {d : Nat} (f : GpLinearIneq d) (v : Fin d → Int) : Int :=
  f.b - gpDot f.a v

/-- Slack Matrix Nonnegativity: every valid facet inequality `a_f · v ≤ b_f` across
    polytope vertices yields a nonnegative slack entry `0 ≤ S_{f,v}`. -/
theorem gp_slack_matrix_nonneg {d m n : Nat}
    (facets : Fin m → GpLinearIneq d)
    (verts : Fin n → (Fin d → Int))
    (hvalid : ∀ (i : Fin m) (j : Fin n), gpDot (facets i).a (verts j) ≤ (facets i).b) :
    ∀ (i : Fin m) (j : Fin n), 0 ≤ gpSlack (facets i) (verts j) := by
  intro i j
  unfold gpSlack
  have h := hvalid i j
  omega

/-- Recursive finite sum of `Nat`-valued terms over `0 .. k-1` (for nonnegative factorizations). -/
def gpNatSumAux {r : Nat} (f : Fin r → Nat) : (k : Nat) → k ≤ r → Nat
  | 0, _ => 0
  | k + 1, hk => gpNatSumAux f k (Nat.le_of_succ_le hk) + f ⟨k, hk⟩

/-- Exact nonnegative sum `∑_{k : Fin r} f k`. -/
def gpNatSum {r : Nat} (f : Fin r → Nat) : Nat :=
  gpNatSumAux f r (Nat.le_refl r)

private theorem gp_natSumAux_ge_term {r : Nat} (f : Fin r → Nat)
    (k : Nat) (hk : k ≤ r) (idx : Fin r) (hidx : idx.val < k) :
    f idx ≤ gpNatSumAux f k hk := by
  induction k with
  | zero => omega
  | succ k ih =>
    simp only [gpNatSumAux]
    by_cases hlt : idx.val < k
    · have h1 := ih (Nat.le_of_succ_le hk) hlt
      omega
    · have hval : idx.val = k := by omega
      have heq : idx = ⟨k, hk⟩ := Fin.ext hval
      rw [heq]
      omega

private theorem gp_natSum_ge_term {r : Nat} (f : Fin r → Nat) (idx : Fin r) :
    f idx ≤ gpNatSum f :=
  gp_natSumAux_ge_term f r (Nat.le_refl r) idx idx.isLt

/-- Constructive search for an index `idx : Fin r` with `0 < f idx` whenever `0 < ∑ f`.
    Returns `Option (Fin r)` completely constructively (ZERO `Classical.choice`). -/
def gpFindPosAux {r : Nat} (f : Fin r → Nat) : (k : Nat) → k ≤ r → Option (Fin r)
  | 0, _ => none
  | k + 1, hk =>
    if 0 < f ⟨k, hk⟩ then some ⟨k, hk⟩
    else gpFindPosAux f k (Nat.le_of_succ_le hk)

private theorem gp_findPosAux_some {r : Nat} (f : Fin r → Nat) (k : Nat) (hk : k ≤ r)
    (hpos : 0 < gpNatSumAux f k hk) :
    ∃ idx : Fin r, gpFindPosAux f k hk = some idx ∧ 0 < f idx := by
  induction k with
  | zero =>
    simp [gpNatSumAux] at hpos
  | succ k ih =>
    simp only [gpFindPosAux]
    by_cases hcur : 0 < f ⟨k, hk⟩
    · simp only [hcur, ↓reduceIte]
      exact ⟨⟨k, hk⟩, rfl, hcur⟩
    · simp only [hcur, ↓reduceIte]
      simp only [gpNatSumAux] at hpos
      have hprev : 0 < gpNatSumAux f k (Nat.le_of_succ_le hk) := by omega
      exact ih (Nat.le_of_succ_le hk) hprev

/-- Helper map deleting a single value `top : Fin (r + 1)` from the codomain of `Fin (r + 1)`. -/
private def gpSkipVal {r : Nat} (top y : Fin (r + 1)) (hne : y ≠ top) : Fin r :=
  if hlt : y.val < top.val then
    ⟨y.val, by omega⟩
  else
    ⟨y.val - 1, by
      have hvalne : y.val ≠ top.val := fun hv => hne (Fin.ext hv)
      omega⟩

private theorem gp_skipVal_inj {r : Nat} (top y1 y2 : Fin (r + 1))
    (h1 : y1 ≠ top) (h2 : y2 ≠ top)
    (heq : gpSkipVal top y1 h1 = gpSkipVal top y2 h2) : y1 = y2 := by
  have hv : (gpSkipVal top y1 h1).val = (gpSkipVal top y2 h2).val := congrArg Fin.val heq
  unfold gpSkipVal at hv
  have h1v : y1.val ≠ top.val := fun h => h1 (Fin.ext h)
  have h2v : y2.val ≠ top.val := fun h => h2 (Fin.ext h)
  by_cases c1 : y1.val < top.val <;> by_cases c2 : y2.val < top.val
  · simp only [c1, c2, ↓reduceDIte] at hv
    exact Fin.ext hv
  · simp only [c1, c2, ↓reduceDIte] at hv
    omega
  · simp only [c1, c2, ↓reduceDIte] at hv
    omega
  · simp only [c1, c2, ↓reduceDIte] at hv
    exact Fin.ext (by omega)

/-- Constructive `Fin`-pigeonhole: any injective map `f : Fin t → Fin r` forces `t ≤ r`.
    Uses zero classical axioms via elementary induction on `r` with swap-to-top reduction. -/
private theorem gp_fin_inj_le : ∀ (t r : Nat) (f : Fin t → Fin r),
    (∀ a b : Fin t, f a = f b → a = b) → t ≤ r
  | 0, _, _, _ => Nat.zero_le _
  | t + 1, 0, f, _ => Fin.elim0 (f ⟨0, Nat.zero_lt_succ t⟩)
  | t + 1, r + 1, f, hinj => by
    let last : Fin (t + 1) := ⟨t, Nat.lt_succ_self t⟩
    let top : Fin (r + 1) := f last
    have hne : ∀ i : Fin t, f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ ≠ top := by
      intro i heq
      have hli := hinj ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ last heq
      have hv : i.val = t := congrArg Fin.val hli
      omega
    let g : Fin t → Fin r := fun i =>
      gpSkipVal top (f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (hne i)
    have hginj : ∀ a b : Fin t, g a = g b → a = b := by
      intro a b hgab
      have hfy := gp_skipVal_inj top
        (f ⟨a.val, Nat.lt_succ_of_lt a.isLt⟩)
        (f ⟨b.val, Nat.lt_succ_of_lt b.isLt⟩)
        (hne a) (hne b) hgab
      have hab' : (⟨a.val, Nat.lt_succ_of_lt a.isLt⟩ : Fin (t + 1)) =
                  ⟨b.val, Nat.lt_succ_of_lt b.isLt⟩ := hinj _ _ hfy
      have hveq : a.val = b.val := congrArg (fun z : Fin (t + 1) => z.val) hab'
      exact Fin.ext hveq
    exact Nat.succ_le_succ (gp_fin_inj_le t r g hginj)

/-- Universal Constructive Yannakakis Fooling-Set Lower Bound on Nonnegative Rank:
    If a nonnegative integer matrix `S : Fin m → Fin n → Nat` admits a nonnegative
    rank-`r` factorization `S i j = ∑_{k : Fin r} U i k * V k j`, and `(row, col)` is
    a fooling set of size `t` (strictly positive diagonal `S (row p) (col p) > 0`, and
    for all `p ≠ q` at least one of `S (row p) (col q) = 0` or `S (row q) (col p) = 0`),
    then `t ≤ r`! Proved 100% constructively (ZERO `Classical.choice`). -/
theorem gp_fooling_set_rank_bound {m n r t : Nat}
    (S : Fin m → Fin n → Nat)
    (U : Fin m → Fin r → Nat)
    (V : Fin r → Fin n → Nat)
    (hfact : ∀ (i : Fin m) (j : Fin n), S i j = gpNatSum (fun k => U i k * V k j))
    (row : Fin t → Fin m)
    (col : Fin t → Fin n)
    (hdiag : ∀ p : Fin t, 0 < S (row p) (col p))
    (hoff : ∀ p q : Fin t, p ≠ q → S (row p) (col q) = 0 ∨ S (row q) (col p) = 0) :
    t ≤ r := by
  -- Constructively extract a witness rank-1 component `w p : Fin r` for each `p : Fin t`.
  have hsum_pos : ∀ p : Fin t,
      0 < gpNatSumAux (fun k => U (row p) k * V k (col p)) r (Nat.le_refl r) := by
    intro p
    have hd := hdiag p
    rw [hfact (row p) (col p)] at hd
    exact hd
  -- Define `w : Fin t → Fin r` via `gpFindPosAux` (falls back only in unreachable `none` branch).
  cases r with
  | zero =>
    cases t with
    | zero => exact Nat.le_refl 0
    | succ t' =>
      have h0 := hsum_pos ⟨0, Nat.zero_lt_succ t'⟩
      simp [gpNatSumAux] at h0
  | succ r' =>
    let w : Fin t → Fin (r' + 1) := fun p =>
      match gpFindPosAux (fun k => U (row p) k * V k (col p)) (r' + 1) (Nat.le_refl (r' + 1)) with
      | some k => k
      | none => ⟨0, Nat.zero_lt_succ r'⟩
    have hw_pos : ∀ p : Fin t, 0 < U (row p) (w p) * V (w p) (col p) := by
      intro p
      rcases gp_findPosAux_some (fun k => U (row p) k * V k (col p)) (r' + 1)
          (Nat.le_refl (r' + 1)) (hsum_pos p) with ⟨k, hk_eq, hk_pos⟩
      dsimp [w]
      rw [hk_eq]
      exact hk_pos
    have hwinj : ∀ p q : Fin t, w p = w q → p = q := by
      intro p q hwpq
      by_cases hpq : p = q
      · exact hpq
      · exfalso
        have hp := hw_pos p
        have hq := hw_pos q
        rw [← hwpq] at hq
        have hup : 0 < U (row p) (w p) := Nat.pos_of_mul_pos_right hp
        have hvp : 0 < V (w p) (col p) := Nat.pos_of_mul_pos_left hp
        have huq : 0 < U (row q) (w p) := Nat.pos_of_mul_pos_right hq
        have hvq : 0 < V (w p) (col q) := Nat.pos_of_mul_pos_left hq
        have hcross1 : 0 < S (row p) (col q) := by
          rw [hfact (row p) (col q)]
          have hge := gp_natSum_ge_term (fun k => U (row p) k * V k (col q)) (w p)
          have hmul : 0 < U (row p) (w p) * V (w p) (col q) := Nat.mul_pos hup hvq
          omega
        have hcross2 : 0 < S (row q) (col p) := by
          rw [hfact (row q) (col p)]
          have hge := gp_natSum_ge_term (fun k => U (row q) k * V k (col p)) (w p)
          have hmul : 0 < U (row q) (w p) * V (w p) (col p) := Nat.mul_pos huq hvp
          omega
        rcases hoff p q hpq with h0 | h0 <;> omega
    exact gp_fin_inj_le t (r' + 1) w hwinj


/-! ### Part 3: Tropical Geometry Exact Equivalence `T(x) = 0 ↔ SAT` -/

/-- Tropical literal valuation `1 - ℓ(x) ∈ {0, 1}` (`0` = satisfied, `1` = falsified). -/
def gpTropLit {n : Nat} (a : Assignment n) (l : Lit n) : Nat :=
  if evalLit a l then 0 else 1

/-- Tropical clause valuation `min_{ℓ ∈ c} (1 - ℓ(x))` (empty clause has penalty `1`). -/
def gpTropClause {n : Nat} (a : Assignment n) : Clause n → Nat
  | [] => 1
  | l :: rest => Nat.min (gpTropLit a l) (gpTropClause a rest)

/-- Tropical CNF valuation `T_φ(a) = max_{c ∈ φ} min_{ℓ ∈ c} (1 - ℓ(a))`. -/
def gpTropicalEval {n : Nat} (φ : CNF n) (a : Assignment n) : Nat :=
  match φ with
  | [] => 0
  | c :: rest => Nat.max (gpTropClause a c) (gpTropicalEval rest a)

private theorem gp_nat_min_one_eq_zero (b : Nat) :
    Nat.min 1 b = 0 ↔ b = 0 := by
  cases b with
  | zero => simp
  | succ b' =>
    have h1 : Nat.min 1 (b' + 1) = 1 := by
      simp only [Nat.min_def]
      have hle : (1 : Nat) ≤ b' + 1 := Nat.succ_le_succ (Nat.zero_le b')
      simp [hle]
    rw [h1]
    constructor <;> intro h <;> cases h

private theorem gp_nat_min_zero_eq_zero (b : Nat) :
    Nat.min 0 b = 0 := by
  simp only [Nat.min_def]
  have hle : (0 : Nat) ≤ b := Nat.zero_le b
  simp [hle]

private theorem gp_nat_max_eq_zero (a b : Nat) :
    Nat.max a b = 0 ↔ a = 0 ∧ b = 0 := by
  cases a with
  | zero =>
    simp only [Nat.max_def]
    have hle : (0 : Nat) ≤ b := Nat.zero_le b
    simp [hle]
  | succ a' =>
    cases b with
    | zero =>
      simp only [Nat.max_def]
      have hnot : ¬ (a' + 1 ≤ 0) := Nat.not_succ_le_zero a'
      simp [hnot]
    | succ b' =>
      simp only [Nat.max_def]
      constructor
      · intro h
        by_cases hle : a' + 1 ≤ b' + 1
        · simp [hle] at h
        · simp [hle] at h
      · intro h
        cases h.1

/-- Exact clause-level tropical equivalence: `min_{ℓ ∈ c} (1 - ℓ(a)) = 0 ↔ evalClause a c = true`. -/
theorem gp_tropical_clause_iff {n : Nat} (a : Assignment n) (c : Clause n) :
    gpTropClause a c = 0 ↔ evalClause a c = true := by
  induction c with
  | nil =>
    simp [gpTropClause, evalClause]
  | cons l rest ih =>
    simp only [gpTropClause, evalClause, List.any_cons, Bool.or_eq_true]
    unfold gpTropLit
    cases hl : evalLit a l
    · simp only [Bool.false_eq_true, false_or, ite_false]
      exact (gp_nat_min_one_eq_zero (gpTropClause a rest)).trans ih
    · simp only [ite_true, true_or, iff_true]
      exact gp_nat_min_zero_eq_zero (gpTropClause a rest)

/-- Exact Tropical Geometry Theorem for ALL `n`, ALL `φ : CNF n`, ALL `a : Assignment n`:
    the tropical hypersurface polynomial vanishes (`gpTropicalEval φ a = 0`) if and only
    if the O(m) verifier accepts (`verifySolution φ a = true`). -/
theorem gp_tropical_sat_iff {n : Nat} (φ : CNF n) (a : Assignment n) :
    gpTropicalEval φ a = 0 ↔ verifySolution φ a = true := by
  induction φ with
  | nil =>
    simp [gpTropicalEval, verifySolution]
  | cons c rest ih =>
    simp only [gpTropicalEval, verifySolution, List.all_cons, Bool.and_eq_true]
    exact (gp_nat_max_eq_zero (gpTropClause a c) (gpTropicalEval rest a)).trans
      (and_congr (gp_tropical_clause_iff a c) ih)

/-- Existential Tropical Variety Theorem: `φ` is satisfiable if and only if its tropical
    variety `{a ∈ {0,1}^n : T_φ(a) = 0}` is non-empty. -/
theorem gp_tropical_sat_exists_iff {n : Nat} (φ : CNF n) :
    (∃ a : Assignment n, gpTropicalEval φ a = 0) ↔ Satisfiable φ := by
  constructor
  · rintro ⟨a, ha⟩
    exact satisfiable_of_verify ((gp_tropical_sat_iff φ a).mp ha)
  · rintro ⟨a, ha⟩
    exact ⟨a, (gp_tropical_sat_iff φ a).mpr ((verifySolution_eq_true φ a).mpr ha)⟩


/-! ### Part 4: Simplicial Homology `∂² = 0 (mod 2)` & Exact Euler–Poincaré Identities -/

/-- Mod-2 multiplicity (parity in `Bool`) of target `x` in a list of simplices. -/
def gpMod2Count {α : Type} [BEq α] (x : α) : List α → Bool
  | [] => false
  | y :: rest => xor (y == x) (gpMod2Count x rest)

private theorem gp_mod2Count_append {α : Type} [BEq α] (x : α) (L1 L2 : List α) :
    gpMod2Count x (L1 ++ L2) = xor (gpMod2Count x L1) (gpMod2Count x L2) := by
  induction L1 with
  | nil => simp [gpMod2Count]
  | cons y rest ih =>
    change gpMod2Count x (y :: (rest ++ L2)) = xor (gpMod2Count x (y :: rest)) (gpMod2Count x L2)
    simp only [gpMod2Count, ih]
    cases (y == x) <;> cases (gpMod2Count x rest) <;> cases (gpMod2Count x L2) <;> rfl

/-- Oriented 1-boundary `∂_1(u, v) = [v, u]` of an edge. -/
def gpBoundary1 (e : Nat × Nat) : List Nat :=
  [e.2, e.1]

/-- Linear extension of `∂_1` to arbitrary 1-chains (lists of edges). -/
def gpBoundary1OfChain : List (Nat × Nat) → List Nat
  | [] => []
  | e :: rest => gpBoundary1 e ++ gpBoundary1OfChain rest

/-- Oriented 2-boundary `∂_2(u, v, w) = [(v, w), (u, w), (u, v)]` of a triangle. -/
def gpBoundary2 (t : Nat × Nat × Nat) : List (Nat × Nat) :=
  [(t.2.1, t.2.2), (t.1, t.2.2), (t.1, t.2.1)]

/-- Linear extension of `∂_2` to arbitrary 2-chains (lists of triangles). -/
def gpBoundary2OfChain : List (Nat × Nat × Nat) → List (Nat × Nat)
  | [] => []
  | t :: rest => gpBoundary2 t ++ gpBoundary2OfChain rest

/-- Oriented 3-boundary `∂_3(a, b, c, d)` of a tetrahedron (4 triangular faces). -/
def gpBoundary3 (tet : Nat × Nat × Nat × Nat) : List (Nat × Nat × Nat) :=
  [ (tet.2.1, tet.2.2.1, tet.2.2.2),
    (tet.1,   tet.2.2.1, tet.2.2.2),
    (tet.1,   tet.2.1,   tet.2.2.2),
    (tet.1,   tet.2.1,   tet.2.2.1) ]

/-- Foundational Theorem of Simplicial Homology (`∂_1 ∘ ∂_2 = 0` over `𝔽_2`):
    for EVERY triangle `(u, v, w)` and EVERY vertex `x`, `x` appears an even number of
    times in `∂_1(∂_2(u, v, w))`, proving `im ∂_2 ⊆ ker ∂_1`. -/
theorem gp_boundary_sq_zero (u v w x : Nat) :
    gpMod2Count x (gpBoundary1OfChain (gpBoundary2 (u, v, w))) = false := by
  simp only [gpBoundary2, gpBoundary1OfChain, gpBoundary1, List.cons_append, List.nil_append,
             gpMod2Count]
  cases (u == x) <;> cases (v == x) <;> cases (w == x) <;> rfl

/-- Universal `∂_1 ∘ ∂_2 = 0 (mod 2)` on ARBITRARY 2-chains `C`:
    linearity over `𝔽_2` lifts the single-triangle theorem to the entire chain complex! -/
theorem gp_boundary_sq_zero_chain (C : List (Nat × Nat × Nat)) (x : Nat) :
    gpMod2Count x (gpBoundary1OfChain (gpBoundary2OfChain C)) = false := by
  induction C with
  | nil => rfl
  | cons t rest ih =>
    simp only [gpBoundary2OfChain]
    have happ : ∀ (L1 L2 : List (Nat × Nat)),
        gpBoundary1OfChain (L1 ++ L2) = gpBoundary1OfChain L1 ++ gpBoundary1OfChain L2 := by
      intro L1 L2
      induction L1 with
      | nil => rfl
      | cons e es ihe => simp [gpBoundary1OfChain, ihe, List.append_assoc]
    rw [happ, gp_mod2Count_append]
    rcases t with ⟨u, v, w⟩
    rw [gp_boundary_sq_zero u v w x, ih]
    rfl

/-- Dimension-2 Homology Chain Condition (`∂_2 ∘ ∂_3 = 0` over `𝔽_2`):
    for EVERY tetrahedron `(a, b, c, d)` and EVERY edge `e`, `e` appears an even number
    of times in `∂_2(∂_3(a, b, c, d))`, proving `im ∂_3 ⊆ ker ∂_2`. -/
theorem gp_boundary2_boundary3_sq_zero (a b c d : Nat) (e : Nat × Nat) :
    gpMod2Count e (gpBoundary2OfChain (gpBoundary3 (a, b, c, d))) = false := by
  simp only [gpBoundary3, gpBoundary2OfChain, gpBoundary2, List.cons_append, List.nil_append,
             gpMod2Count]
  cases ((c, d) == e) <;> cases ((b, d) == e) <;> cases ((b, c) == e) <;>
  cases ((a, d) == e) <;> cases ((a, c) == e) <;> cases ((a, b) == e) <;> rfl

/-- Universal Euler–Poincaré Rank-Nullity Theorem:
    For ANY 3-dimensional chain complex with face counts `(V, E, F, T)` and boundary
    ranks `(r1, r2, r3)` giving Betti numbers `β_0 = V - r1`, `β_1 = (E - r1) - r2`,
    `β_2 = (F - r2) - r3`, `β_3 = T - r3`, the alternating simplex count ALWAYS equals
    the alternating Betti sum: `V - E + F - T = β_0 - β_1 + β_2 - β_3`. -/
theorem gp_euler_poincare_universal (V E F T r1 r2 r3 : Int) :
    V - E + F - T = (V - r1) - ((E - r1) - r2) + ((F - r2) - r3) - (T - r3) := by
  omega

/-- Exact Euler–Poincaré Identity on the Filled Triangle (`V=3, E=3, F=1`, `β=(1,0,0)`)
    and the Hollow Triangle / 3-Cycle `S^1` (`V=3, E=3, F=0`, `β=(1,1,0)`). -/
theorem gp_euler_poincare_triangle :
    ((3 : Int) - 3 + 1 = (3 - 2) - ((3 - 2) - 1) + (1 - 1)) ∧
    ((3 : Int) - 3 + 0 = (3 - 2) - ((3 - 2) - 0) + (0 - 0)) ∧
    ((3 : Int) - 2 = 1 ∧ ((3 : Int) - 2) - 0 = 1) :=
  ⟨rfl, rfl, ⟨rfl, rfl⟩⟩

/-- Exact Euler–Poincaré Identity on the Filled Tetrahedron (`V=4, E=6, F=4, T=1`, `β=(1,0,0,0)`)
    and the Hollow Tetrahedron / 2-Sphere `S^2` (`V=4, E=6, F=4, T=0`, `β=(1,0,1,0)`). -/
theorem gp_euler_poincare_tetrahedron :
    ((4 : Int) - 6 + 4 - 1 = (4 - 3) - ((6 - 3) - 3) + ((4 - 3) - 1) - (1 - 1)) ∧
    ((4 : Int) - 6 + 4 - 0 = (4 - 3) - ((6 - 3) - 3) + ((4 - 3) - 0) - (0 - 0)) ∧
    ((4 : Int) - 3 = 1 ∧ ((6 : Int) - 3) - 3 = 0 ∧ (4 : Int) - 3 - 0 = 1) :=
  ⟨rfl, rfl, ⟨rfl, rfl, rfl⟩⟩


/-! ### Part 5: Discrete Forman–Ricci Curvature of Bipartite Factor Graphs vs. Cliques -/

/-- Exact augmented Forman–Ricci edge curvature `F(e) = 4 - deg(u) - deg(v) + 3·#triangles(e)`. -/
def gpFormanRicci (degU degV triangles : Int) : Int :=
  4 - degU - degV + 3 * triangles

/-- Bipartite Factor-Graph Negative Curvature Theorem: in ANY triangle-free graph
    (including every variable-clause bipartite factor graph of `k-SAT`), every edge
    between vertices of degree `≥ 3` has strictly negative Forman–Ricci curvature `≤ -2`. -/
theorem gp_forman_ricci_bipartite_negative (degU degV : Int)
    (hu : 3 ≤ degU) (hv : 3 ≤ degV) :
    gpFormanRicci degU degV 0 ≤ -2 := by
  unfold gpFormanRicci
  omega

/-- Complete-Graph Positive Curvature Theorem: in `K_m` (`m ≥ 2`), every edge joins
    vertices of degree `m - 1` and lies in `m - 2` triangles, giving exact curvature
    `F(e) = 4 - (m - 1) - (m - 1) + 3(m - 2) = m > 0`. -/
theorem gp_forman_ricci_clique_positive (m : Int) (hm : 2 ≤ m) :
    gpFormanRicci (m - 1) (m - 1) (m - 2) = m ∧ 0 < gpFormanRicci (m - 1) (m - 1) (m - 2) := by
  unfold gpFormanRicci
  exact ⟨by omega, by omega⟩

end PnpLab
