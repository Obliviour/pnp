/-
  PnpLab.GeomSpectral — Wave 42 (Campaign 5, Geometric World 4, H-442):
  Constructive Discrete Graph Laplacian, Glauber Dirichlet Forms, Discrete Hodge
  Decomposition (d₁ ∘ d₀ = 0 & grad ⊥ curl), Walsh-Hadamard Parseval Identities,
  Lagrange/Fisher Variance Nonnegativity, Schmidt Rank-1 Entanglement Witness,
  and Discrete Fukui-Hatsugai-Suzuki Berry Plaquette Gauge Invariance in Lean 4.14.0.

  Public Constructive Theorems (19 theorems, ZERO `sorry`, ZERO `admit`,
  ZERO `native_decide`, ZERO custom `axiom`, ZERO `Classical.choice`, ZERO warnings):
    1.  `gsp_laplacian_quad_nonneg`                — Universal `0 ≤ ∑_{(u,v)∈E} (x u - x v)^2`
    2.  `gsp_laplacian_quad_const_zero`            — Constant 0-forms lie in `ker(L)`
    3.  `gsp_laplacian_quad_eq_zero_iff`           — `L(x, x) = 0 ↔ ∀ (u,v) ∈ E, x u = x v`
    4.  `gsp_laplacian_quad_shift_invariant`       — Translation invariance `x ↦ x + c` of Dirichlet energy
    5.  `gsp_glauber_dirichlet_nonneg`             — Reversible weighted Glauber Dirichlet form `≥ 0`
    6.  `gsp_hodge_curl_grad_zero`                 — Universal `d₁ (d₀ f) = 0` on any oriented square `(a,b,c,d)`
    7.  `gsp_hodge_curl_grad_triangle_zero`        — Universal `d₁ (d₀ f) = 0` on any oriented triangle `(a,b,c)`
    8.  `gsp_hodge_nonzero_curl_not_grad`          — Nonzero circulation cannot equal `d₀ f` for any potential `f`
    9.  `gsp_hodge_inner_grad_curl_zero`           — Exact Hodge orthogonality `⟨d₀ f, curl(c)⟩ = 0` on `Q₂`
    10. `gsp_hodge_pythagoras_q2`                  — Exact Hodge Pythagorean identity on `Q₂`
    11. `gsp_parallelogram_int`                    — Fundamental FWHT butterfly `(a+b)^2 + (a-b)^2 = 2(a^2+b^2)`
    12. `gsp_parseval_n2`                          — Universal Walsh-Hadamard Parseval identity on `Q₂` (`Fin 4 → Int`)
    13. `gsp_parseval_n3`                          — Universal Walsh-Hadamard Parseval identity on `Q₃` (`Fin 8 → Int`)
    14. `gsp_wh_involution_n2`                     — Universal Walsh-Hadamard inversion `H(H f)(x) = 4 f(x)` on `Q₂`
    15. `gsp_lagrange_variance_identity`           — Exact Lagrange identity `N ∑ x_i^2 - (∑ x_i)^2 = ∑_{i<j} (x_i - x_j)^2`
    16. `gsp_variance_nonneg`                      — Universal Fisher information / variance bound `(∑ x_i)^2 ≤ N ∑ x_i^2`
    17. `gsp_schmidt_rank1_product_zero_entanglement` — Any rank-1 product matrix `M_{ij} = a_i b_j` has zero `2×2` minor
    18. `gsp_bell_state_nonzero_entanglement`      — Bell matrix `[[1,0],[0,1]]` has minor `1 ≠ 0` and no rank-1 factorization
    19. `gsp_berry_plaquette_gauge_invariant`      — Exact gauge invariance of discrete Berry plaquette holonomy

  Zero-dependency core module (imports ONLY `PnpLab.Basic`; all helpers prefixed `Gsp`/`gsp`).
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 0: Constructive Integer Square Helpers -/

private theorem gsp_sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases Int.le_total 0 a with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 ≤ -a := by omega
    have hmul : 0 ≤ (-a) * (-a) := Int.mul_nonneg hneg hneg
    have heq : (-a) * (-a) = a * a := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

private theorem gsp_sq_eq_zero_iff (a : Int) : a * a = 0 ↔ a = 0 := by
  constructor
  · intro h
    rcases Int.mul_eq_zero.mp h with h1 | h2
    · exact h1
    · exact h2
  · intro h
    subst h
    rfl

/-! ### Part 1: Discrete Graph Laplacian & Reversible Glauber Dirichlet Forms (H-434, H-439) -/

/-- Graph Laplacian quadratic form (Dirichlet energy) `∑_{(u,v) ∈ E} (x u - x v)^2`. -/
def gspLaplacianQuad (E : List (Nat × Nat)) (x : Nat → Int) : Int :=
  match E with
  | [] => 0
  | (u, v) :: rest => (x u - x v) * (x u - x v) + gspLaplacianQuad rest x

/-- 1. Universal Constructive Nonnegativity of the Graph Laplacian Quadratic Form. -/
theorem gsp_laplacian_quad_nonneg (E : List (Nat × Nat)) (x : Nat → Int) :
    0 ≤ gspLaplacianQuad E x := by
  induction E with
  | nil => simp [gspLaplacianQuad]
  | cons e rest ih =>
    rcases e with ⟨u, v⟩
    simp only [gspLaplacianQuad]
    have hsq : 0 ≤ (x u - x v) * (x u - x v) := gsp_sq_nonneg (x u - x v)
    omega

/-- 2. Constant signals lie in the kernel of every graph Laplacian (`L(c, c) = 0`). -/
theorem gsp_laplacian_quad_const_zero (E : List (Nat × Nat)) (c : Int) :
    gspLaplacianQuad E (fun _ => c) = 0 := by
  induction E with
  | nil => rfl
  | cons e rest ih =>
    rcases e with ⟨u, v⟩
    simp only [gspLaplacianQuad, Int.sub_self, Int.zero_mul, Int.zero_add]
    exact ih

/-- 3. Universal Kernel Characterization: `gspLaplacianQuad E x = 0` iff `x` is constant across every edge. -/
theorem gsp_laplacian_quad_eq_zero_iff (E : List (Nat × Nat)) (x : Nat → Int) :
    gspLaplacianQuad E x = 0 ↔ ∀ e : Nat × Nat, e ∈ E → x e.1 = x e.2 := by
  induction E with
  | nil =>
    simp [gspLaplacianQuad]
  | cons e rest ih =>
    rcases e with ⟨u, v⟩
    simp only [gspLaplacianQuad, List.mem_cons]
    have hsq : 0 ≤ (x u - x v) * (x u - x v) := gsp_sq_nonneg (x u - x v)
    have hrest : 0 ≤ gspLaplacianQuad rest x := gsp_laplacian_quad_nonneg rest x
    constructor
    · intro hzero e' he'
      have h1 : (x u - x v) * (x u - x v) = 0 := by omega
      have h2 : gspLaplacianQuad rest x = 0 := by omega
      have huv : x u - x v = 0 := (gsp_sq_eq_zero_iff (x u - x v)).mp h1
      rcases he' with rfl | hmem
      · dsimp only; omega
      · exact ih.mp h2 e' hmem
    · intro hall
      have huv : x u = x v := hall (u, v) (Or.inl rfl)
      have hrest_zero : gspLaplacianQuad rest x = 0 :=
        ih.mpr (fun e' hmem => hall e' (Or.inr hmem))
      rw [huv, hrest_zero]
      simp

/-- 4. Translation invariance of the Laplacian Dirichlet energy under constant shifts `x ↦ x + c`. -/
theorem gsp_laplacian_quad_shift_invariant (E : List (Nat × Nat)) (x : Nat → Int) (c : Int) :
    gspLaplacianQuad E (fun v => x v + c) = gspLaplacianQuad E x := by
  induction E with
  | nil => rfl
  | cons e rest ih =>
    rcases e with ⟨u, v⟩
    simp only [gspLaplacianQuad]
    have hsub : (x u + c) - (x v + c) = x u - x v := by omega
    rw [hsub, ih]

/-- Weighted Glauber Dirichlet form `∑_{(u,v) ∈ E} π(u) * W(u,v) * (f u - f v)^2`. -/
def gspGlauberDirichlet (E : List (Nat × Nat)) (π : Nat → Int) (W : Nat → Nat → Int)
    (f : Nat → Int) : Int :=
  match E with
  | [] => 0
  | (u, v) :: rest =>
    π u * W u v * ((f u - f v) * (f u - f v)) + gspGlauberDirichlet rest π W f

/-- 5. Reversible Glauber Dirichlet Form Nonnegativity for any nonnegative stationary weights `π`
    and transition rates `W`. -/
theorem gsp_glauber_dirichlet_nonneg (E : List (Nat × Nat)) (π : Nat → Int) (W : Nat → Nat → Int)
    (hπ : ∀ u, 0 ≤ π u) (hW : ∀ u v, 0 ≤ W u v) (f : Nat → Int) :
    0 ≤ gspGlauberDirichlet E π W f := by
  induction E with
  | nil => simp [gspGlauberDirichlet]
  | cons e rest ih =>
    rcases e with ⟨u, v⟩
    simp only [gspGlauberDirichlet]
    have hpW : 0 ≤ π u * W u v := Int.mul_nonneg (hπ u) (hW u v)
    have hsq : 0 ≤ (f u - f v) * (f u - f v) := gsp_sq_nonneg (f u - f v)
    have hterm : 0 ≤ π u * W u v * ((f u - f v) * (f u - f v)) := Int.mul_nonneg hpW hsq
    omega

/-! ### Part 2: Discrete Hodge Theory — `d₁ ∘ d₀ = 0`, Orthogonality & Curl Obstruction (H-438) -/

/-- Discrete gradient (0-coboundary `d₀`) of a vertex potential `f : Nat → Int`. -/
def gspGrad (f : Nat → Int) (u v : Nat) : Int := f v - f u

/-- Discrete curl (1-coboundary `d₁`) of a 1-cochain `ω` around an oriented 4-cycle plaquette `(a,b,c,d)`. -/
def gspCurlPlaquette (ω : Nat → Nat → Int) (a b c d : Nat) : Int :=
  ω a b + ω b c + ω c d + ω d a

/-- Discrete curl of a 1-cochain `ω` around an oriented triangle `(a,b,c)`. -/
def gspCurlTriangle (ω : Nat → Nat → Int) (a b c : Nat) : Int :=
  ω a b + ω b c + ω c a

/-- 6. Universal Discrete Hodge Identity `d₁ (d₀ f) = 0` on ANY oriented square plaquette `(a, b, c, d)`. -/
theorem gsp_hodge_curl_grad_zero (f : Nat → Int) (a b c d : Nat) :
    gspCurlPlaquette (gspGrad f) a b c d = 0 := by
  unfold gspCurlPlaquette gspGrad
  omega

/-- 7. Universal Discrete Hodge Identity `d₁ (d₀ f) = 0` on ANY oriented triangle `(a, b, c)`. -/
theorem gsp_hodge_curl_grad_triangle_zero (f : Nat → Int) (a b c : Nat) :
    gspCurlTriangle (gspGrad f) a b c = 0 := by
  unfold gspCurlTriangle gspGrad
  omega

/-- 8. Constructive Curl Obstruction: if a local-search drift field `ω` has nonzero plaquette
    circulation `d₁ ω ≠ 0`, then NO scalar potential `f` can represent `ω` on those four edges. -/
theorem gsp_hodge_nonzero_curl_not_grad (ω : Nat → Nat → Int) (a b c d : Nat)
    (hcurl : gspCurlPlaquette ω a b c d ≠ 0) :
    ¬ ∃ f : Nat → Int,
        gspGrad f a b = ω a b ∧
        gspGrad f b c = ω b c ∧
        gspGrad f c d = ω c d ∧
        gspGrad f d a = ω d a := by
  rintro ⟨f, h1, h2, h3, h4⟩
  have hzero : gspCurlPlaquette (gspGrad f) a b c d = 0 := gsp_hodge_curl_grad_zero f a b c d
  unfold gspCurlPlaquette at hzero hcurl
  rw [h1, h2, h3, h4] at hzero
  exact hcurl hzero

/-- Edge 1-cochain on the oriented 2-cube `Q₂` cycle `0 → 1 → 2 → 3 → 0`. -/
structure GspSquare1Form where
  e01 : Int
  e12 : Int
  e23 : Int
  e30 : Int

/-- Discrete gradient `d₀ f` on the oriented 4-cycle `Q₂`. -/
def gspSquareGrad (f : Fin 4 → Int) : GspSquare1Form :=
  { e01 := f ⟨1, by decide⟩ - f ⟨0, by decide⟩
  , e12 := f ⟨2, by decide⟩ - f ⟨1, by decide⟩
  , e23 := f ⟨3, by decide⟩ - f ⟨2, by decide⟩
  , e30 := f ⟨0, by decide⟩ - f ⟨3, by decide⟩ }

/-- Constant circulation (pure curl) 1-cochain `c` around the `Q₂` cycle. -/
def gspSquareConstCurl (c : Int) : GspSquare1Form :=
  { e01 := c, e12 := c, e23 := c, e30 := c }

/-- Pointwise addition of 1-cochains on `Q₂`. -/
def gspSquareAdd (u v : GspSquare1Form) : GspSquare1Form :=
  { e01 := u.e01 + v.e01
  , e12 := u.e12 + v.e12
  , e23 := u.e23 + v.e23
  , e30 := u.e30 + v.e30 }

/-- Euclidean inner product on the 4-edge 1-cochain space of `Q₂`. -/
def gspSquareInner (u v : GspSquare1Form) : Int :=
  u.e01 * v.e01 + u.e12 * v.e12 + u.e23 * v.e23 + u.e30 * v.e30

/-- Squared L² norm of a 1-cochain on `Q₂`. -/
def gspSquareNormSq (u : GspSquare1Form) : Int :=
  gspSquareInner u u

/-- 9. Exact Discrete Hodge Orthogonality on `Q₂`: `⟨d₀ f, curl(c)⟩ = 0` for ALL potentials `f`
    and ALL circulation amplitudes `c`. -/
theorem gsp_hodge_inner_grad_curl_zero (f : Fin 4 → Int) (c : Int) :
    gspSquareInner (gspSquareGrad f) (gspSquareConstCurl c) = 0 := by
  unfold gspSquareInner gspSquareGrad gspSquareConstCurl
  simp only
  have hfactor :
      (f ⟨1, by decide⟩ - f ⟨0, by decide⟩) * c +
      (f ⟨2, by decide⟩ - f ⟨1, by decide⟩) * c +
      (f ⟨3, by decide⟩ - f ⟨2, by decide⟩) * c +
      (f ⟨0, by decide⟩ - f ⟨3, by decide⟩) * c =
      ((f ⟨1, by decide⟩ - f ⟨0, by decide⟩) +
       (f ⟨2, by decide⟩ - f ⟨1, by decide⟩) +
       (f ⟨3, by decide⟩ - f ⟨2, by decide⟩) +
       (f ⟨0, by decide⟩ - f ⟨3, by decide⟩)) * c := by
    rw [Int.add_mul, Int.add_mul, Int.add_mul]
  rw [hfactor]
  have hsum :
      (f ⟨1, by decide⟩ - f ⟨0, by decide⟩) +
      (f ⟨2, by decide⟩ - f ⟨1, by decide⟩) +
      (f ⟨3, by decide⟩ - f ⟨2, by decide⟩) +
      (f ⟨0, by decide⟩ - f ⟨3, by decide⟩) = 0 := by omega
  rw [hsum, Int.zero_mul]

private theorem gsp_sq_add_expand (a b : Int) :
    (a + b) * (a + b) = a * a + 2 * (a * b) + b * b := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]
  omega

/-- 10. Exact Discrete Hodge Pythagorean Theorem on `Q₂`:
    `‖d₀ f + curl(c)‖² = ‖d₀ f‖² + ‖curl(c)‖²` for ALL potentials `f` and ALL circulations `c`. -/
theorem gsp_hodge_pythagoras_q2 (f : Fin 4 → Int) (c : Int) :
    gspSquareNormSq (gspSquareAdd (gspSquareGrad f) (gspSquareConstCurl c)) =
      gspSquareNormSq (gspSquareGrad f) + gspSquareNormSq (gspSquareConstCurl c) := by
  have horth : gspSquareInner (gspSquareGrad f) (gspSquareConstCurl c) = 0 :=
    gsp_hodge_inner_grad_curl_zero f c
  unfold gspSquareNormSq gspSquareInner gspSquareAdd at *
  simp only at *
  rw [gsp_sq_add_expand, gsp_sq_add_expand, gsp_sq_add_expand, gsp_sq_add_expand]
  omega

/-! ### Part 3: Constructive Walsh–Hadamard Parseval & Inversion Identities (H-433) -/

/-- 11. Fundamental FWHT Butterfly / Parallelogram Identity over `Int`:
    `(a + b)^2 + (a - b)^2 = 2 * (a^2 + b^2)`. -/
theorem gsp_parallelogram_int (a b : Int) :
    (a + b) * (a + b) + (a - b) * (a - b) = 2 * (a * a + b * b) := by
  have h1 : (a + b) * (a + b) = a * a + a * b + b * a + b * b := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  have h2 : (a - b) * (a - b) = a * a - a * b - b * a + b * b := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
  omega

/-- Unnormalized 1D Walsh-Hadamard pair energy. -/
def gspWhEnergy1 (a b : Int) : Int :=
  (a + b) * (a + b) + (a - b) * (a - b)

/-- Unnormalized Walsh-Hadamard transform coefficient on `Q₂` (`Fin 4 → Int`). -/
def gspWhCoeff2 (f : Fin 4 → Int) (S : Fin 4) : Int :=
  let f0 := f ⟨0, by decide⟩
  let f1 := f ⟨1, by decide⟩
  let f2 := f ⟨2, by decide⟩
  let f3 := f ⟨3, by decide⟩
  match S.1 with
  | 0 => (f0 + f1) + (f2 + f3)
  | 1 => (f0 - f1) + (f2 - f3)
  | 2 => (f0 + f1) - (f2 + f3)
  | _ => (f0 - f1) - (f2 - f3)

/-- Total unnormalized Fourier energy `∑_{S ∈ F₂²} (4 f̂(S))^2`. -/
def gspWhEnergy2 (f : Fin 4 → Int) : Int :=
  let c0 := gspWhCoeff2 f ⟨0, by decide⟩
  let c1 := gspWhCoeff2 f ⟨1, by decide⟩
  let c2 := gspWhCoeff2 f ⟨2, by decide⟩
  let c3 := gspWhCoeff2 f ⟨3, by decide⟩
  c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3

/-- Pointwise L² energy `∑_{x ∈ F₂²} f(x)^2`. -/
def gspPointEnergy2 (f : Fin 4 → Int) : Int :=
  let f0 := f ⟨0, by decide⟩
  let f1 := f ⟨1, by decide⟩
  let f2 := f ⟨2, by decide⟩
  let f3 := f ⟨3, by decide⟩
  f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3

/-- 12. Universal Constructive Walsh–Hadamard Parseval Identity on `Q₂`:
    `∑_S (∑_x (-1)^{⟨S,x⟩} f(x))^2 = 4 · ∑_x f(x)^2` for ALL `f : Fin 4 → Int`. -/
theorem gsp_parseval_n2 (f : Fin 4 → Int) :
    gspWhEnergy2 f = 4 * gspPointEnergy2 f := by
  unfold gspWhEnergy2 gspWhCoeff2 gspPointEnergy2
  dsimp only
  have hp1 := gsp_parallelogram_int
    (f ⟨0, by decide⟩ + f ⟨1, by decide⟩) (f ⟨2, by decide⟩ + f ⟨3, by decide⟩)
  have hp2 := gsp_parallelogram_int
    (f ⟨0, by decide⟩ - f ⟨1, by decide⟩) (f ⟨2, by decide⟩ - f ⟨3, by decide⟩)
  have hp3 := gsp_parallelogram_int (f ⟨0, by decide⟩) (f ⟨1, by decide⟩)
  have hp4 := gsp_parallelogram_int (f ⟨2, by decide⟩) (f ⟨3, by decide⟩)
  omega

/-- Low half `i ↦ f i` of a function `f : Fin 8 → Int`. -/
def gspLo4 (f : Fin 8 → Int) : Fin 4 → Int :=
  fun i => f ⟨i.1, by omega⟩

/-- High half `i ↦ f (i + 4)` of a function `f : Fin 8 → Int`. -/
def gspHi4 (f : Fin 8 → Int) (i : Fin 4) : Int :=
  match i.1 with
  | 0 => f ⟨4, by decide⟩
  | 1 => f ⟨5, by decide⟩
  | 2 => f ⟨6, by decide⟩
  | _ => f ⟨7, by decide⟩

/-- Unnormalized Walsh-Hadamard transform coefficient on `Q₃` (`Fin 8 → Int`) via 1-bit butterfly
    splitting into `gspLo4 f` and `gspHi4 f`. -/
def gspWhCoeff3 (f : Fin 8 → Int) (S : Fin 8) : Int :=
  match S.1 with
  | 0 => gspWhCoeff2 (gspLo4 f) ⟨0, by decide⟩ + gspWhCoeff2 (gspHi4 f) ⟨0, by decide⟩
  | 1 => gspWhCoeff2 (gspLo4 f) ⟨1, by decide⟩ + gspWhCoeff2 (gspHi4 f) ⟨1, by decide⟩
  | 2 => gspWhCoeff2 (gspLo4 f) ⟨2, by decide⟩ + gspWhCoeff2 (gspHi4 f) ⟨2, by decide⟩
  | 3 => gspWhCoeff2 (gspLo4 f) ⟨3, by decide⟩ + gspWhCoeff2 (gspHi4 f) ⟨3, by decide⟩
  | 4 => gspWhCoeff2 (gspLo4 f) ⟨0, by decide⟩ - gspWhCoeff2 (gspHi4 f) ⟨0, by decide⟩
  | 5 => gspWhCoeff2 (gspLo4 f) ⟨1, by decide⟩ - gspWhCoeff2 (gspHi4 f) ⟨1, by decide⟩
  | 6 => gspWhCoeff2 (gspLo4 f) ⟨2, by decide⟩ - gspWhCoeff2 (gspHi4 f) ⟨2, by decide⟩
  | _ => gspWhCoeff2 (gspLo4 f) ⟨3, by decide⟩ - gspWhCoeff2 (gspHi4 f) ⟨3, by decide⟩

/-- Total unnormalized Fourier energy `∑_{S ∈ F₂³} (8 f̂(S))^2`. -/
def gspWhEnergy3 (f : Fin 8 → Int) : Int :=
  let c0 := gspWhCoeff3 f ⟨0, by decide⟩
  let c1 := gspWhCoeff3 f ⟨1, by decide⟩
  let c2 := gspWhCoeff3 f ⟨2, by decide⟩
  let c3 := gspWhCoeff3 f ⟨3, by decide⟩
  let c4 := gspWhCoeff3 f ⟨4, by decide⟩
  let c5 := gspWhCoeff3 f ⟨5, by decide⟩
  let c6 := gspWhCoeff3 f ⟨6, by decide⟩
  let c7 := gspWhCoeff3 f ⟨7, by decide⟩
  c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4 + c5 * c5 + c6 * c6 + c7 * c7

/-- Pointwise L² energy `∑_{x ∈ F₂³} f(x)^2`. -/
def gspPointEnergy3 (f : Fin 8 → Int) : Int :=
  let f0 := f ⟨0, by decide⟩
  let f1 := f ⟨1, by decide⟩
  let f2 := f ⟨2, by decide⟩
  let f3 := f ⟨3, by decide⟩
  let f4 := f ⟨4, by decide⟩
  let f5 := f ⟨5, by decide⟩
  let f6 := f ⟨6, by decide⟩
  let f7 := f ⟨7, by decide⟩
  f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3 + f4 * f4 + f5 * f5 + f6 * f6 + f7 * f7

/-- 13. Universal Constructive Walsh–Hadamard Parseval Identity on `Q₃`:
    `∑_S (∑_x (-1)^{⟨S,x⟩} f(x))^2 = 8 · ∑_x f(x)^2` for ALL `f : Fin 8 → Int`. -/
theorem gsp_parseval_n3 (f : Fin 8 → Int) :
    gspWhEnergy3 f = 8 * gspPointEnergy3 f := by
  have hlo : gspWhEnergy2 (gspLo4 f) = 4 * gspPointEnergy2 (gspLo4 f) := gsp_parseval_n2 (gspLo4 f)
  have hhi : gspWhEnergy2 (gspHi4 f) = 4 * gspPointEnergy2 (gspHi4 f) := gsp_parseval_n2 (gspHi4 f)
  have hp0 := gsp_parallelogram_int
    (gspWhCoeff2 (gspLo4 f) ⟨0, by decide⟩) (gspWhCoeff2 (gspHi4 f) ⟨0, by decide⟩)
  have hp1 := gsp_parallelogram_int
    (gspWhCoeff2 (gspLo4 f) ⟨1, by decide⟩) (gspWhCoeff2 (gspHi4 f) ⟨1, by decide⟩)
  have hp2 := gsp_parallelogram_int
    (gspWhCoeff2 (gspLo4 f) ⟨2, by decide⟩) (gspWhCoeff2 (gspHi4 f) ⟨2, by decide⟩)
  have hp3 := gsp_parallelogram_int
    (gspWhCoeff2 (gspLo4 f) ⟨3, by decide⟩) (gspWhCoeff2 (gspHi4 f) ⟨3, by decide⟩)
  have hsplit : gspPointEnergy3 f = gspPointEnergy2 (gspLo4 f) + gspPointEnergy2 (gspHi4 f) := by
    unfold gspPointEnergy3 gspPointEnergy2 gspLo4 gspHi4
    simp only
    omega
  unfold gspWhEnergy3 gspWhCoeff3
  dsimp only
  unfold gspWhEnergy2 at hlo hhi
  dsimp only at hlo hhi
  omega

/-- 14. Universal Constructive Walsh–Hadamard Involution on `Q₂`:
    applying the unnormalized transform twice recovers `4 * f x` for ALL `f : Fin 4 → Int` and `x`. -/
theorem gsp_wh_involution_n2 (f : Fin 4 → Int) (x : Fin 4) :
    gspWhCoeff2 (gspWhCoeff2 f) x = 4 * f x := by
  rcases x with ⟨v, hv⟩
  match v, hv with
  | 0, _ => unfold gspWhCoeff2; dsimp only; omega
  | 1, _ => unfold gspWhCoeff2; dsimp only; omega
  | 2, _ => unfold gspWhCoeff2; dsimp only; omega
  | 3, _ => unfold gspWhCoeff2; dsimp only; omega

/-! ### Part 4: Exact Lagrange Identity & Fisher Information / Variance Nonnegativity (H-441) -/

/-- Sum of an integer list `∑ x_i`. -/
def gspListSum : List Int → Int
  | [] => 0
  | x :: xs => x + gspListSum xs

/-- Sum of squares of an integer list `∑ x_i^2`. -/
def gspListSumSq : List Int → Int
  | [] => 0
  | x :: xs => x * x + gspListSumSq xs

/-- Sum of squared differences from a pivot `∑_{y ∈ xs} (a - y)^2`. -/
def gspDiffSqFrom (a : Int) : List Int → Int
  | [] => 0
  | y :: ys => (a - y) * (a - y) + gspDiffSqFrom a ys

/-- Pairwise squared difference sum `∑_{i < j} (x_i - x_j)^2`. -/
def gspPairwiseSqDiff : List Int → Int
  | [] => 0
  | x :: xs => gspDiffSqFrom x xs + gspPairwiseSqDiff xs

private theorem gsp_diffSqFrom_nonneg (a : Int) (xs : List Int) :
    0 ≤ gspDiffSqFrom a xs := by
  induction xs with
  | nil => simp [gspDiffSqFrom]
  | cons y ys ih =>
    simp only [gspDiffSqFrom]
    have hsq : 0 ≤ (a - y) * (a - y) := gsp_sq_nonneg (a - y)
    omega

private theorem gsp_pairwiseSqDiff_nonneg (xs : List Int) :
    0 ≤ gspPairwiseSqDiff xs := by
  induction xs with
  | nil => simp [gspPairwiseSqDiff]
  | cons x xs ih =>
    simp only [gspPairwiseSqDiff]
    have hd : 0 ≤ gspDiffSqFrom x xs := gsp_diffSqFrom_nonneg x xs
    omega

private theorem gsp_diffSqFrom_expand (a : Int) (xs : List Int) :
    gspDiffSqFrom a xs =
      (xs.length : Int) * (a * a) - 2 * a * gspListSum xs + gspListSumSq xs := by
  induction xs with
  | nil =>
    simp [gspDiffSqFrom, gspListSum, gspListSumSq]
  | cons y ys ih =>
    simp only [gspDiffSqFrom, gspListSum, gspListSumSq, List.length_cons]
    have hlen : ((ys.length + 1 : Nat) : Int) = (ys.length : Int) + 1 := by omega
    rw [hlen, Int.add_mul, Int.one_mul, Int.mul_add]
    have hsq : (a - y) * (a - y) = a * a - 2 * a * y + y * y := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm y a, Int.mul_assoc]
      omega
    rw [hsq, ih]
    omega

/-- 15. Exact Constructive Lagrange Variance Identity for ANY finite sample `xs : List Int`:
    `N · ∑ x_i^2 - (∑ x_i)^2 = ∑_{i < j} (x_i - x_j)^2`. -/
theorem gsp_lagrange_variance_identity (xs : List Int) :
    (xs.length : Int) * gspListSumSq xs - (gspListSum xs) * (gspListSum xs) =
      gspPairwiseSqDiff xs := by
  induction xs with
  | nil =>
    simp [gspListSum, gspListSumSq, gspPairwiseSqDiff]
  | cons a ts ih =>
    simp only [gspListSum, gspListSumSq, gspPairwiseSqDiff, List.length_cons]
    have hlen : ((ts.length + 1 : Nat) : Int) = (ts.length : Int) + 1 := by omega
    rw [hlen]
    have hdiff := gsp_diffSqFrom_expand a ts
    have hmul : ((ts.length : Int) + 1) * (a * a + gspListSumSq ts) =
        (ts.length : Int) * (a * a) + (ts.length : Int) * gspListSumSq ts +
        a * a + gspListSumSq ts := by
      rw [Int.add_mul, Int.mul_add, Int.one_mul]
      omega
    have hsq : (a + gspListSum ts) * (a + gspListSum ts) =
        a * a + 2 * a * gspListSum ts + gspListSum ts * gspListSum ts := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (gspListSum ts) a, Int.mul_assoc]
      omega
    rw [hmul, hsq, hdiff]
    omega

/-- 16. Universal Constructive Fisher Information / Variance Nonnegativity (Discrete Cauchy-Schwarz):
    `(∑ x_i)^2 ≤ N · ∑ x_i^2` for ANY sample `xs : List Int`. -/
theorem gsp_variance_nonneg (xs : List Int) :
    (gspListSum xs) * (gspListSum xs) ≤ (xs.length : Int) * gspListSumSq xs := by
  have hlag := gsp_lagrange_variance_identity xs
  have hnonneg := gsp_pairwiseSqDiff_nonneg xs
  omega

/-! ### Part 5: Schmidt Rank-1 Zero Entanglement & Discrete Berry Plaquette Gauge Invariance (H-436, H-437) -/

/-- Determinant (2×2 entanglement minor) of a 2×2 integer Schmidt matrix. -/
def gspDet2 (m00 m01 m10 m11 : Int) : Int :=
  m00 * m11 - m01 * m10

/-- 17. Product-State Zero Entanglement Witness: every rank-1 product matrix `M_{ij} = a_i b_j`
    has identically vanishing `2×2` determinant (zero concurrence / zero entanglement). -/
theorem gsp_schmidt_rank1_product_zero_entanglement (a0 a1 b0 b1 : Int) :
    gspDet2 (a0 * b0) (a0 * b1) (a1 * b0) (a1 * b1) = 0 := by
  unfold gspDet2
  have h1 : (a0 * b0) * (a1 * b1) = a0 * a1 * (b0 * b1) := by
    rw [Int.mul_assoc, Int.mul_left_comm b0 a1 b1, ← Int.mul_assoc]
  have h2 : (a0 * b1) * (a1 * b0) = a0 * a1 * (b0 * b1) := by
    rw [Int.mul_assoc, Int.mul_left_comm b1 a1 b0, Int.mul_comm b1 b0, ← Int.mul_assoc]
  rw [h1, h2]
  omega

/-- 18. Bell-State Entanglement Witness: `[[1, 0], [0, 1]]` has `det = 1 ≠ 0` and admits NO
    rank-1 product factorization `M_{ij} = a_i b_j` over `Int`. -/
theorem gsp_bell_state_nonzero_entanglement :
    gspDet2 1 0 0 1 = 1 ∧
    ¬ ∃ a0 a1 b0 b1 : Int,
        a0 * b0 = 1 ∧ a0 * b1 = 0 ∧ a1 * b0 = 0 ∧ a1 * b1 = 1 := by
  constructor
  · rfl
  · rintro ⟨a0, a1, b0, b1, h00, h01, h10, h11⟩
    have hzero := gsp_schmidt_rank1_product_zero_entanglement a0 a1 b0 b1
    rw [h00, h01, h10, h11] at hzero
    exact absurd hzero (by decide)

/-- Gauge-transformed discrete Berry connection `A'(u, v) = A(u, v) + θ(v) - θ(u)`. -/
def gspGaugeShift (A : Nat → Nat → Int) (θ : Nat → Int) (u v : Nat) : Int :=
  A u v + θ v - θ u

/-- 19. Exact Gauge Invariance of Discrete Fukui–Hatsugai–Suzuki Berry Plaquette Holonomy:
    for ANY connection `A`, ANY local gauge phase field `θ`, and ANY plaquette `(a,b,c,d)`,
    the plaquette Berry flux is strictly invariant under `A ↦ A + d₀ θ`. -/
theorem gsp_berry_plaquette_gauge_invariant (A : Nat → Nat → Int) (θ : Nat → Int)
    (a b c d : Nat) :
    gspCurlPlaquette (gspGaugeShift A θ) a b c d = gspCurlPlaquette A a b c d := by
  unfold gspCurlPlaquette gspGaugeShift
  omega

end PnpLab
