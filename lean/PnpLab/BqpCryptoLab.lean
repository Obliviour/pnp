/-
  PnpLab.BqpCryptoLab — Wave 35 (Campaign 4 Deep Strike, Track 1, H-372):
  Constructive BQP & Cryptographic Certifications in Lean 4.14.0:
    1. `shor_factor_nontrivial_of_sq_mod`: Universal constructive proof for ALL `N, x : Nat`
       that any non-trivial square root of `1 mod N` (`N ≥ 2`, `x ≥ 1`, `N ∣ (x - 1) * (x + 1)`,
       `¬ (N ∣ (x - 1))`, `¬ (N ∣ (x + 1))`) yields a strictly non-trivial factor
       `1 < Nat.gcd (x - 1) N < N` (the number-theoretic core of Shor's algorithm & Quadratic Sieve).
    2. `clifford_h_x_conj`, `clifford_h_z_conj`, `clifford_cnot_xi_conj`, `clifford_cnot_iz_conj`:
       Constructive exact integer-matrix proofs of Gottesman-Knill Pauli conjugation
       (`H X H = 2 Z`, `H Z H = 2 X`, `CNOT (X ⊗ I) CNOT = X ⊗ X`, `CNOT (I ⊗ Z) CNOT = Z ⊗ Z`).
    3. `ring_lwe_eval1_add_hom` & `ring_lwe_eval1_mul_hom`: Universal constructive proof for ALL
       `n ≥ 1` and ALL `p, q : List Int` that evaluating cyclic polynomial arithmetic mod `(x^n - 1)`
       at `x = 1` (`bqpListSum`) is an exact ring homomorphism, formally certifying the `x ↦ 1`
       algebraic collapse of reducible `Z_q[x]/(x^n - 1)` Ring-LWE.
    4. `forrelation_n2_sum_identity` & `forrelation_n2_fourier_symmetry`: Constructive proof for
       ALL `f, g : Fin 4 → Int` that the 1-query 2-qubit quantum Forrelation circuit
       `H^⊗2 · U_f · H^⊗2 · U_g · H^⊗2 |00⟩` produces the exact bilinear Hadamard-Fourier sum
       `∑_{x,y} f(x) (-1)^{⟨x,y⟩} g(y) = ∑_y f_hat(y) g(y)`.

  Zero-dependency core module (imports ONLY `PnpLab.Basic`; ZERO `sorry`,
  ZERO custom `axiom`, ZERO `native_decide`, ZERO `Classical.choice`,
  ZERO warnings, `autoImplicit := false`, `relaxedAutoImplicit := false`).
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Universal Constructive Core of Shor's Algorithm & Congruence-of-Squares -/

/-- Universal constructive proof that any non-trivial square root of `1 mod N`
    (`x ≥ 1`, `N ≥ 2`, `N ∣ (x - 1) * (x + 1)`, neither factor divisible by `N`)
    yields a strictly non-trivial factor `1 < gcd(x - 1, N) < N`. -/
theorem shor_factor_nontrivial_of_sq_mod (N x : Nat)
    (hN : 2 ≤ N)
    (hx : 1 ≤ x)
    (hdvd : N ∣ (x - 1) * (x + 1))
    (hnd1 : ¬ (N ∣ (x - 1)))
    (hnd2 : ¬ (N ∣ (x + 1))) :
    1 < Nat.gcd (x - 1) N ∧ Nat.gcd (x - 1) N < N := by
  have _hx : 0 < x := Nat.lt_of_lt_of_le (Nat.zero_lt_one) hx
  have hNpos : 0 < N := Nat.lt_of_lt_of_le (by decide : 0 < 2) hN
  have hle : Nat.gcd (x - 1) N ≤ N := Nat.le_of_dvd hNpos (Nat.gcd_dvd_right (x - 1) N)
  have hltN : Nat.gcd (x - 1) N < N := by
    have hne : Nat.gcd (x - 1) N ≠ N := by
      intro heq
      have hd : N ∣ (x - 1) := heq ▸ Nat.gcd_dvd_left (x - 1) N
      exact hnd1 hd
    exact Nat.lt_of_le_of_ne hle hne
  have hne0 : Nat.gcd (x - 1) N ≠ 0 := by
    intro h0
    have hd : 0 ∣ N := h0 ▸ Nat.gcd_dvd_right (x - 1) N
    rcases hd with ⟨k, hk⟩
    omega
  have hne1 : Nat.gcd (x - 1) N ≠ 1 := by
    intro h1
    have hcomm : Nat.gcd N (x - 1) = 1 := by
      rw [Nat.gcd_comm]
      exact h1
    have hd1 : N ∣ N * (x + 1) := Nat.dvd_mul_right N (x + 1)
    have hdg : N ∣ Nat.gcd (N * (x + 1)) ((x - 1) * (x + 1)) := Nat.dvd_gcd hd1 hdvd
    rw [Nat.gcd_mul_right, hcomm, Nat.one_mul] at hdg
    exact hnd2 hdg
  have hgt1 : 1 < Nat.gcd (x - 1) N := by omega
  exact ⟨hgt1, hltN⟩

/-- Symmetric companion: the complementary factor `gcd(x + 1, N)` is also strictly non-trivial. -/
theorem shor_factor_nontrivial_right (N x : Nat)
    (hN : 2 ≤ N)
    (hdvd : N ∣ (x - 1) * (x + 1))
    (hnd1 : ¬ (N ∣ (x - 1)))
    (hnd2 : ¬ (N ∣ (x + 1))) :
    1 < Nat.gcd (x + 1) N ∧ Nat.gcd (x + 1) N < N := by
  have hNpos : 0 < N := Nat.lt_of_lt_of_le (by decide : 0 < 2) hN
  have hle : Nat.gcd (x + 1) N ≤ N := Nat.le_of_dvd hNpos (Nat.gcd_dvd_right (x + 1) N)
  have hltN : Nat.gcd (x + 1) N < N := by
    have hne : Nat.gcd (x + 1) N ≠ N := by
      intro heq
      have hd : N ∣ (x + 1) := heq ▸ Nat.gcd_dvd_left (x + 1) N
      exact hnd2 hd
    exact Nat.lt_of_le_of_ne hle hne
  have hne0 : Nat.gcd (x + 1) N ≠ 0 := by
    intro h0
    have hd : 0 ∣ N := h0 ▸ Nat.gcd_dvd_right (x + 1) N
    rcases hd with ⟨k, hk⟩
    omega
  have hne1 : Nat.gcd (x + 1) N ≠ 1 := by
    intro h1
    have hcomm : Nat.gcd N (x + 1) = 1 := by
      rw [Nat.gcd_comm]
      exact h1
    have hd1 : N ∣ N * (x - 1) := Nat.dvd_mul_right N (x - 1)
    have hdvd' : N ∣ (x + 1) * (x - 1) := by
      rw [Nat.mul_comm]
      exact hdvd
    have hdg : N ∣ Nat.gcd (N * (x - 1)) ((x + 1) * (x - 1)) := Nat.dvd_gcd hd1 hdvd'
    rw [Nat.gcd_mul_right, hcomm, Nat.one_mul] at hdg
    exact hnd1 hdg
  have hgt1 : 1 < Nat.gcd (x + 1) N := by omega
  exact ⟨hgt1, hltN⟩


/-! ### Part 2: Constructive Gottesman-Knill Clifford Pauli Conjugation Identities -/

/-- Integer `2 × 2` matrix type for exact Clifford/Pauli algebra. -/
abbrev bqpMat2 := Fin 2 → Fin 2 → Int

/-- Integer `4 × 4` matrix type for exact 2-qubit Clifford/Pauli algebra. -/
abbrev bqpMat4 := Fin 4 → Fin 4 → Int

/-- Exact `2 × 2` integer matrix multiplication. -/
def bqpMat2Mul (A B : bqpMat2) : bqpMat2 :=
  fun i j => A i 0 * B 0 j + A i 1 * B 1 j

/-- Exact `4 × 4` integer matrix multiplication. -/
def bqpMat4Mul (A B : bqpMat4) : bqpMat4 :=
  fun i j =>
    A i 0 * B 0 j + A i 1 * B 1 j + A i 2 * B 2 j + A i 3 * B 3 j

/-- Exact upper bit of `Fin 4` as `Fin 2` (reduces definitionally without proof terms). -/
def bqpDiv2 : Fin 4 → Fin 2
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩ => ⟨0, by decide⟩
  | ⟨2, _⟩ => ⟨1, by decide⟩
  | ⟨3, _⟩ => ⟨1, by decide⟩

/-- Exact lower bit of `Fin 4` as `Fin 2` (reduces definitionally without proof terms). -/
def bqpMod2 : Fin 4 → Fin 2
  | ⟨0, _⟩ => ⟨0, by decide⟩
  | ⟨1, _⟩ => ⟨1, by decide⟩
  | ⟨2, _⟩ => ⟨0, by decide⟩
  | ⟨3, _⟩ => ⟨1, by decide⟩

/-- Exact Kronecker product `A ⊗ B` of two `2 × 2` integer matrices. -/
def bqpKron2 (A B : bqpMat2) : bqpMat4 :=
  fun i j => A (bqpDiv2 i) (bqpDiv2 j) * B (bqpMod2 i) (bqpMod2 j)

/-- Single-qubit identity matrix `I`. -/
def bqpI2 : bqpMat2
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | _, _ => 0

/-- Single-qubit Pauli `X` matrix. -/
def bqpX2 : bqpMat2
  | ⟨0, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨0, _⟩ => 1
  | _, _ => 0

/-- Single-qubit Pauli `Z` matrix. -/
def bqpZ2 : bqpMat2
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => -1
  | _, _ => 0

/-- Unnormalized Hadamard matrix `√2 · H = [[1, 1], [1, -1]]`. -/
def bqpH2 : bqpMat2
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => -1

/-- Exact 2-qubit `CNOT` matrix (`|00⟩↦|00⟩, |01⟩↦|01⟩, |10⟩↦|11⟩, |11⟩↦|10⟩`). -/
def bqpCNOT4 : bqpMat4
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | ⟨2, _⟩, ⟨3, _⟩ => 1
  | ⟨3, _⟩, ⟨2, _⟩ => 1
  | _, _ => 0

/-- Gottesman-Knill Hadamard conjugation of Pauli `X`: `(√2 H) X (√2 H) = 2 Z`. -/
theorem clifford_h_x_conj (i j : Fin 2) :
    bqpMat2Mul (bqpMat2Mul bqpH2 bqpX2) bqpH2 i j = 2 * bqpZ2 i j := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

/-- Gottesman-Knill Hadamard conjugation of Pauli `Z`: `(√2 H) Z (√2 H) = 2 X`. -/
theorem clifford_h_z_conj (i j : Fin 2) :
    bqpMat2Mul (bqpMat2Mul bqpH2 bqpZ2) bqpH2 i j = 2 * bqpX2 i j := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

/-- Gottesman-Knill Hadamard involution: `(√2 H)^2 = 2 I`. -/
theorem clifford_h_sq_eq_2I (i j : Fin 2) :
    bqpMat2Mul bqpH2 bqpH2 i j = 2 * bqpI2 i j := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

/-- Gottesman-Knill `CNOT` conjugation: `CNOT (X ⊗ I) CNOT = X ⊗ X`. -/
theorem clifford_cnot_xi_conj (i j : Fin 4) :
    bqpMat4Mul (bqpMat4Mul bqpCNOT4 (bqpKron2 bqpX2 bqpI2)) bqpCNOT4 i j =
      bqpKron2 bqpX2 bqpX2 i j := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl | ⟨0, _⟩, ⟨1, _⟩ => rfl | ⟨0, _⟩, ⟨2, _⟩ => rfl | ⟨0, _⟩, ⟨3, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl | ⟨1, _⟩, ⟨1, _⟩ => rfl | ⟨1, _⟩, ⟨2, _⟩ => rfl | ⟨1, _⟩, ⟨3, _⟩ => rfl
  | ⟨2, _⟩, ⟨0, _⟩ => rfl | ⟨2, _⟩, ⟨1, _⟩ => rfl | ⟨2, _⟩, ⟨2, _⟩ => rfl | ⟨2, _⟩, ⟨3, _⟩ => rfl
  | ⟨3, _⟩, ⟨0, _⟩ => rfl | ⟨3, _⟩, ⟨1, _⟩ => rfl | ⟨3, _⟩, ⟨2, _⟩ => rfl | ⟨3, _⟩, ⟨3, _⟩ => rfl

/-- Gottesman-Knill `CNOT` conjugation: `CNOT (I ⊗ Z) CNOT = Z ⊗ Z`. -/
theorem clifford_cnot_iz_conj (i j : Fin 4) :
    bqpMat4Mul (bqpMat4Mul bqpCNOT4 (bqpKron2 bqpI2 bqpZ2)) bqpCNOT4 i j =
      bqpKron2 bqpZ2 bqpZ2 i j := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl | ⟨0, _⟩, ⟨1, _⟩ => rfl | ⟨0, _⟩, ⟨2, _⟩ => rfl | ⟨0, _⟩, ⟨3, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl | ⟨1, _⟩, ⟨1, _⟩ => rfl | ⟨1, _⟩, ⟨2, _⟩ => rfl | ⟨1, _⟩, ⟨3, _⟩ => rfl
  | ⟨2, _⟩, ⟨0, _⟩ => rfl | ⟨2, _⟩, ⟨1, _⟩ => rfl | ⟨2, _⟩, ⟨2, _⟩ => rfl | ⟨2, _⟩, ⟨3, _⟩ => rfl
  | ⟨3, _⟩, ⟨0, _⟩ => rfl | ⟨3, _⟩, ⟨1, _⟩ => rfl | ⟨3, _⟩, ⟨2, _⟩ => rfl | ⟨3, _⟩, ⟨3, _⟩ => rfl

/-- Gottesman-Knill `CNOT` involution: `CNOT^2 = I ⊗ I`. -/
theorem clifford_cnot_sq_eq_I (i j : Fin 4) :
    bqpMat4Mul bqpCNOT4 bqpCNOT4 i j = bqpKron2 bqpI2 bqpI2 i j := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl | ⟨0, _⟩, ⟨1, _⟩ => rfl | ⟨0, _⟩, ⟨2, _⟩ => rfl | ⟨0, _⟩, ⟨3, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl | ⟨1, _⟩, ⟨1, _⟩ => rfl | ⟨1, _⟩, ⟨2, _⟩ => rfl | ⟨1, _⟩, ⟨3, _⟩ => rfl
  | ⟨2, _⟩, ⟨0, _⟩ => rfl | ⟨2, _⟩, ⟨1, _⟩ => rfl | ⟨2, _⟩, ⟨2, _⟩ => rfl | ⟨2, _⟩, ⟨3, _⟩ => rfl
  | ⟨3, _⟩, ⟨0, _⟩ => rfl | ⟨3, _⟩, ⟨1, _⟩ => rfl | ⟨3, _⟩, ⟨2, _⟩ => rfl | ⟨3, _⟩, ⟨3, _⟩ => rfl


/-! ### Part 3: Universal `x ↦ 1` Ring Homomorphism for Cyclic Ring-LWE (`Z[x]/(x^n - 1)`) -/

/-- Evaluation of an integer polynomial (coefficient list `[a_0, a_1, ...]`) at `x = 1`. -/
def bqpListSum : List Int → Int
  | [] => 0
  | a :: as => a + bqpListSum as

/-- Coefficient-wise polynomial addition over `Z[x]`. -/
def bqpPolyAdd : List Int → List Int → List Int
  | [], qs => qs
  | ps, [] => ps
  | p :: ps, q :: qs => (p + q) :: bqpPolyAdd ps qs

/-- Scalar multiplication of a polynomial over `Z[x]`. -/
def bqpScalePoly (c : Int) : List Int → List Int
  | [] => []
  | a :: as => (c * a) :: bqpScalePoly c as

/-- Exact Cauchy polynomial multiplication over `Z[x]`. -/
def bqpPolyMul : List Int → List Int → List Int
  | [], _ => []
  | a :: as, q => bqpPolyAdd (bqpScalePoly a q) (0 :: bqpPolyMul as q)

/-- Add `v` into position `idx` of a fixed-length coefficient list `acc`. -/
def bqpAddAt : List Int → Nat → Int → List Int
  | [], _, _ => []
  | x :: xs, 0, v => (x + v) :: xs
  | x :: xs, k + 1, v => x :: bqpAddAt xs k v

/-- Fold polynomial coefficients modulo `(x^n - 1)` by accumulating degree `deg` into `deg % n`. -/
def bqpReduceCyclicAux (n : Nat) (acc : List Int) (deg : Nat) : List Int → List Int
  | [] => acc
  | c :: cs => bqpReduceCyclicAux n (bqpAddAt acc (deg % n) c) (deg + 1) cs

/-- Exact reduction of `r : List Int` modulo `(x^n - 1)` into a length-`n` list. -/
def bqpReduceCyclic (n : Nat) (r : List Int) : List Int :=
  bqpReduceCyclicAux n (List.replicate n 0) 0 r

/-- Cyclic polynomial addition modulo `(x^n - 1)`. -/
def bqpCyclicAddMod (n : Nat) (p q : List Int) : List Int :=
  bqpReduceCyclic n (bqpPolyAdd p q)

/-- Cyclic polynomial convolution modulo `(x^n - 1)`. -/
def bqpCyclicConvMod (n : Nat) (p q : List Int) : List Int :=
  bqpReduceCyclic n (bqpPolyMul p q)

private theorem bqpAddAt_length (acc : List Int) (idx : Nat) (v : Int) :
    (bqpAddAt acc idx v).length = acc.length := by
  induction acc generalizing idx with
  | nil => rfl
  | cons x xs ih =>
    cases idx with
    | zero => rfl
    | succ k =>
      simp only [bqpAddAt, List.length_cons, ih]

private theorem bqpAddAt_sum (acc : List Int) (idx : Nat) (v : Int) (hidx : idx < acc.length) :
    bqpListSum (bqpAddAt acc idx v) = bqpListSum acc + v := by
  induction acc generalizing idx with
  | nil =>
    simp at hidx
  | cons x xs ih =>
    cases idx with
    | zero =>
      simp only [bqpAddAt, bqpListSum]
      omega
    | succ k =>
      simp only [bqpAddAt, bqpListSum]
      have hk : k < xs.length := by
        simp only [List.length_cons] at hidx
        omega
      rw [ih k hk]
      omega

private theorem bqpListSum_replicate_zero (n : Nat) :
    bqpListSum (List.replicate n (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [List.replicate, bqpListSum, ih]
    omega

private theorem bqpReduceCyclicAux_sum (n : Nat) (hn : 1 ≤ n) (r acc : List Int) (deg : Nat)
    (hlen : acc.length = n) :
    bqpListSum (bqpReduceCyclicAux n acc deg r) = bqpListSum acc + bqpListSum r := by
  induction r generalizing acc deg with
  | nil =>
    simp only [bqpReduceCyclicAux, bqpListSum]
    omega
  | cons c cs ih =>
    simp only [bqpReduceCyclicAux, bqpListSum]
    have hnpos : 0 < n := by omega
    have hmod : deg % n < acc.length := by
      rw [hlen]
      exact Nat.mod_lt deg hnpos
    have hlen' : (bqpAddAt acc (deg % n) c).length = n := by
      rw [bqpAddAt_length, hlen]
    rw [ih (bqpAddAt acc (deg % n) c) (deg + 1) hlen']
    rw [bqpAddAt_sum acc (deg % n) c hmod]
    omega

private theorem bqpReduceCyclic_sum (n : Nat) (hn : 1 ≤ n) (r : List Int) :
    bqpListSum (bqpReduceCyclic n r) = bqpListSum r := by
  unfold bqpReduceCyclic
  have hlen : (List.replicate n (0 : Int)).length = n := List.length_replicate n 0
  rw [bqpReduceCyclicAux_sum n hn r (List.replicate n 0) 0 hlen]
  rw [bqpListSum_replicate_zero n]
  omega

private theorem bqpPolyAdd_sum (p q : List Int) :
    bqpListSum (bqpPolyAdd p q) = bqpListSum p + bqpListSum q := by
  induction p generalizing q with
  | nil =>
    cases q <;> simp [bqpPolyAdd, bqpListSum]
  | cons a as ih =>
    cases q with
    | nil =>
      simp [bqpPolyAdd, bqpListSum]
    | cons b bs =>
      simp only [bqpPolyAdd, bqpListSum, ih bs]
      omega

private theorem bqpScalePoly_sum (c : Int) (q : List Int) :
    bqpListSum (bqpScalePoly c q) = c * bqpListSum q := by
  induction q with
  | nil =>
    simp [bqpScalePoly, bqpListSum]
  | cons b bs ih =>
    simp only [bqpScalePoly, bqpListSum, ih, Int.mul_add]

private theorem bqpPolyMul_sum (p q : List Int) :
    bqpListSum (bqpPolyMul p q) = bqpListSum p * bqpListSum q := by
  induction p with
  | nil =>
    simp [bqpPolyMul, bqpListSum]
  | cons a as ih =>
    simp only [bqpPolyMul, bqpPolyAdd_sum, bqpScalePoly_sum, bqpListSum, ih, Int.add_mul]
    omega

/-- Universal additive homomorphism of `x ↦ 1` on `Z[x]/(x^n - 1)` for ALL `n ≥ 1`. -/
theorem ring_lwe_eval1_add_hom (n : Nat) (hn : 1 ≤ n) (p q : List Int) :
    bqpListSum (bqpCyclicAddMod n p q) = bqpListSum p + bqpListSum q := by
  unfold bqpCyclicAddMod
  rw [bqpReduceCyclic_sum n hn (bqpPolyAdd p q)]
  exact bqpPolyAdd_sum p q

/-- Universal multiplicative homomorphism of `x ↦ 1` on `Z[x]/(x^n - 1)` for ALL `n ≥ 1`.
    Certifies that cyclic Ring-LWE collapses to a 1-dimensional scalar LWE instance via `p ↦ p(1)`. -/
theorem ring_lwe_eval1_mul_hom (n : Nat) (hn : 1 ≤ n) (p q : List Int) :
    bqpListSum (bqpCyclicConvMod n p q) = bqpListSum p * bqpListSum q := by
  unfold bqpCyclicConvMod
  rw [bqpReduceCyclic_sum n hn (bqpPolyMul p q)]
  exact bqpPolyMul_sum p q


/-! ### Part 4: Exact 1-Query Quantum Forrelation Bilinear-Hadamard Identity (`n = 2`) -/

/-- Exact sign `(-1)^{⟨x, y⟩}` for 2-bit strings `x, y : Fin 4` (`H^⊗2` entry scaled by 2). -/
def bqpHadSign2 (x y : Fin 4) : Int :=
  match x.val, y.val with
  | 0, _ => 1
  | _, 0 => 1
  | 1, 1 => -1
  | 1, 2 => 1
  | 1, 3 => -1
  | 2, 1 => 1
  | 2, 2 => -1
  | 2, 3 => -1
  | 3, 1 => -1
  | 3, 2 => -1
  | 3, 3 => 1
  | _, _ => 1

/-- Computational basis state `|00⟩` on `2` qubits. -/
def bqpKet00 : Fin 4 → Int
  | ⟨0, _⟩ => 1
  | _ => 0

/-- Apply unnormalized `2 · H^⊗2` to a 2-qubit integer statevector. -/
def bqpHad2Apply (v : Fin 4 → Int) : Fin 4 → Int :=
  fun x =>
    bqpHadSign2 x 0 * v 0 + bqpHadSign2 x 1 * v 1 +
    bqpHadSign2 x 2 * v 2 + bqpHadSign2 x 3 * v 3

/-- Apply phase oracle `U_h` (`|x⟩ ↦ h(x) |x⟩`) to a 2-qubit integer statevector. -/
def bqpDiagApply (h v : Fin 4 → Int) : Fin 4 → Int :=
  fun x => h x * v x

/-- Unnormalized `⟨00 | (2 H^⊗2) · U_f · (2 H^⊗2) · U_g · (2 H^⊗2) | 00⟩` (= `8 · Φ(f, g)`). -/
def bqpCircuitForr2 (f g : Fin 4 → Int) : Int :=
  bqpHad2Apply (bqpDiagApply f (bqpHad2Apply (bqpDiagApply g (bqpHad2Apply bqpKet00)))) 0

/-- Exact bilinear Hadamard sum `∑_{x,y ∈ Fin 4} f(x) (-1)^{⟨x,y⟩} g(y)`. -/
def bqpForrBilinear2 (f g : Fin 4 → Int) : Int :=
  let row (x : Fin 4) : Int :=
    f x * bqpHadSign2 x 0 * g 0 + f x * bqpHadSign2 x 1 * g 1 +
    f x * bqpHadSign2 x 2 * g 2 + f x * bqpHadSign2 x 3 * g 3
  row 0 + row 1 + row 2 + row 3

/-- Exact unnormalized Walsh-Hadamard transform `f_hat(y) = ∑_x (-1)^{⟨x,y⟩} f(x)`. -/
def bqpWht2 (f : Fin 4 → Int) (y : Fin 4) : Int :=
  bqpHadSign2 0 y * f 0 + bqpHadSign2 1 y * f 1 +
  bqpHadSign2 2 y * f 2 + bqpHadSign2 3 y * f 3

/-- Exact Fourier inner product `∑_{y ∈ Fin 4} f_hat(y) g(y)`. -/
def bqpForrFourierInner2 (f g : Fin 4 → Int) : Int :=
  bqpWht2 f 0 * g 0 + bqpWht2 f 1 * g 1 + bqpWht2 f 2 * g 2 + bqpWht2 f 3 * g 3

private theorem bqp_mul_sub_add4 (a b c d e : Int) :
    a * (b + c + d + e) = a * b + a * c + a * d + a * e := by
  rw [Int.mul_add, Int.mul_add, Int.mul_add]

private theorem bqp_add4_mul (a b c d e : Int) :
    (a + b + c + d) * e = a * e + b * e + c * e + d * e := by
  rw [Int.add_mul, Int.add_mul, Int.add_mul]

/-- Constructive exact identity for ALL `f, g : Fin 4 → Int`: the 1-query 2-qubit
    quantum Forrelation circuit amplitude (`8 · ⟨00|ψ⟩`) equals the bilinear Hadamard sum. -/
theorem forrelation_n2_sum_identity (f g : Fin 4 → Int) :
    bqpCircuitForr2 f g = bqpForrBilinear2 f g := by
  simp only [bqpCircuitForr2, bqpForrBilinear2, bqpHad2Apply, bqpDiagApply, bqpKet00, bqpHadSign2,
    Int.one_mul, Int.mul_one, Int.zero_mul, Int.mul_zero, Int.add_zero, Int.zero_add,
    Int.neg_mul, Int.mul_neg]
  rw [bqp_mul_sub_add4 (f 0), bqp_mul_sub_add4 (f 1), bqp_mul_sub_add4 (f 2), bqp_mul_sub_add4 (f 3)]
  simp only [Int.mul_neg, Int.neg_mul]

/-- Constructive exact Fourier symmetry for ALL `f, g : Fin 4 → Int`: the bilinear
    Forrelation sum equals the Walsh-Hadamard inner product `∑_y f_hat(y) g(y)`. -/
theorem forrelation_n2_fourier_symmetry (f g : Fin 4 → Int) :
    bqpForrBilinear2 f g = bqpForrFourierInner2 f g := by
  simp only [bqpForrBilinear2, bqpForrFourierInner2, bqpWht2, bqpHadSign2,
    Int.one_mul, Int.mul_one, Int.neg_mul, Int.mul_neg]
  rw [bqp_add4_mul _ _ _ _ (g 0), bqp_add4_mul _ _ _ _ (g 1),
      bqp_add4_mul _ _ _ _ (g 2), bqp_add4_mul _ _ _ _ (g 3)]
  simp only [Int.neg_mul]
  omega

end PnpLab
