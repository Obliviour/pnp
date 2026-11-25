/-
  PnpLab.Algebraic — Algebraic Complexity (VP vs. VNP) Foundations in Lean 4

  Zero-dependency core module (Lean 4 stdlib Init only; zero external axioms).
  Formalizes arithmetic expression circuits (`ArithCircuit`), characteristic-0 (`Int`)
  vs. characteristic-2 (`GF(2)` / `Bool`) evaluation, and 2×2 / 3×3 Determinant vs.
  Permanent separation — including the characteristic-2 collapse (`det ≡ perm mod 2`)
  that explains why Valiant's `VP ≠ VNP` separation via `perm` requires `char(F) ≠ 2`.
-/

namespace PnpLab

/-- An arithmetic circuit (fan-out-1 formula tree) over `n` input variables. -/
inductive ArithCircuit (n : Nat) : Type
  | const (v : Int) : ArithCircuit n
  | var (i : Fin n) : ArithCircuit n
  | add (c₁ c₂ : ArithCircuit n) : ArithCircuit n
  | mul (c₁ c₂ : ArithCircuit n) : ArithCircuit n

/-- Evaluate an arithmetic circuit over `Int` (characteristic 0). -/
def evalCircuit {n : Nat} (env : Fin n → Int) : ArithCircuit n → Int
  | .const v => v
  | .var i => env i
  | .add c₁ c₂ => evalCircuit env c₁ + evalCircuit env c₂
  | .mul c₁ c₂ => evalCircuit env c₁ * evalCircuit env c₂

/-- Standard arithmetic formula size (leaf count): every leaf contributes 1.
    Note: total AST node count satisfies `nodeCount c + 1 = 2 * circuitSize c`. -/
def circuitSize {n : Nat} : ArithCircuit n → Nat
  | .const _ => 1
  | .var _ => 1
  | .add c₁ c₂ => circuitSize c₁ + circuitSize c₂
  | .mul c₁ c₂ => circuitSize c₁ + circuitSize c₂

/-- Total AST node count (leaves + internal arithmetic gates). -/
def nodeCount {n : Nat} : ArithCircuit n → Nat
  | .const _ => 1
  | .var _ => 1
  | .add c₁ c₂ => 1 + nodeCount c₁ + nodeCount c₂
  | .mul c₁ c₂ => 1 + nodeCount c₁ + nodeCount c₂

/-- Evaluate an arithmetic circuit over `GF(2)` (characteristic 2):
    addition is `xor` and multiplication is `&&`. -/
def evalMod2 {n : Nat} (env : Fin n → Bool) : ArithCircuit n → Bool
  | .const v => (v % 2) == 1
  | .var i => env i
  | .add c₁ c₂ => xor (evalMod2 env c₁) (evalMod2 env c₂)
  | .mul c₁ c₂ => (evalMod2 env c₁) && (evalMod2 env c₂)

/-- 2×2 matrix determinant over `Int`: `ad - bc`. -/
def det2 (a b c d : Int) : Int :=
  a * d - b * c

/-- 2×2 matrix permanent over `Int`: `ad + bc`. -/
def perm2 (a b c d : Int) : Int :=
  a * d + b * c

/-- 3×3 matrix determinant over `Int` via cofactor expansion along row 0. -/
def det3 (m : Fin 3 → Fin 3 → Int) : Int :=
  m 0 0 * det2 (m 1 1) (m 1 2) (m 2 1) (m 2 2)
  - m 0 1 * det2 (m 1 0) (m 1 2) (m 2 0) (m 2 2)
  + m 0 2 * det2 (m 1 0) (m 1 1) (m 2 0) (m 2 1)

/-- 3×3 matrix permanent over `Int` via all-positive expansion along row 0. -/
def perm3 (m : Fin 3 → Fin 3 → Int) : Int :=
  m 0 0 * perm2 (m 1 1) (m 1 2) (m 2 1) (m 2 2)
  + m 0 1 * perm2 (m 1 0) (m 1 2) (m 2 0) (m 2 2)
  + m 0 2 * perm2 (m 1 0) (m 1 1) (m 2 0) (m 2 1)

/-! ### Structural & Homomorphism Theorems -/

/-- Every arithmetic circuit has positive size (`≥ 1`). -/
theorem circuitSize_pos {n : Nat} (c : ArithCircuit n) : 1 ≤ circuitSize c := by
  induction c with
  | const _ => exact Nat.le_refl 1
  | var _ => exact Nat.le_refl 1
  | add _ _ ih₁ _ => exact Nat.le_trans ih₁ (Nat.le_add_right _ _)
  | mul _ _ ih₁ _ => exact Nat.le_trans ih₁ (Nat.le_add_right _ _)

/-- Exact tree identity relating total AST nodes to formula leaf size. -/
theorem nodeCount_eq {n : Nat} (c : ArithCircuit n) :
    nodeCount c + 1 = 2 * circuitSize c := by
  induction c with
  | const _ => rfl
  | var _ => rfl
  | add _ _ ih₁ ih₂ =>
    simp only [nodeCount, circuitSize]
    omega
  | mul _ _ ih₁ ih₂ =>
    simp only [nodeCount, circuitSize]
    omega

private theorem add_mod2_eq_xor (x y : Int) :
    ((x + y) % 2 == 1) = xor (x % 2 == 1) (y % 2 == 1) := by
  have hx : x % 2 = 0 ∨ x % 2 = 1 := by omega
  have hy : y % 2 = 0 ∨ y % 2 = 1 := by omega
  rcases hx with hx | hx <;> rcases hy with hy | hy <;>
    have hxy : (x + y) % 2 = (x % 2 + y % 2) % 2 := Int.add_emod x y 2 <;>
    simp [hxy, hx, hy]

private theorem mul_mod2_eq_and (x y : Int) :
    ((x * y) % 2 == 1) = ((x % 2 == 1) && (y % 2 == 1)) := by
  have hx : x % 2 = 0 ∨ x % 2 = 1 := by omega
  have hy : y % 2 = 0 ∨ y % 2 = 1 := by omega
  rcases hx with hx | hx <;> rcases hy with hy | hy <;>
    have hxy : (x * y) % 2 = (x % 2 * (y % 2)) % 2 := Int.mul_emod x y 2 <;>
    simp [hxy, hx, hy]

/-- Ring homomorphism theorem: evaluating over `Int` and reducing mod 2 agrees
    identically with evaluating directly in `GF(2)` (`evalMod2`). -/
theorem evalMod2_eq_evalCircuit_mod2 {n : Nat} (env : Fin n → Int) (c : ArithCircuit n) :
    evalMod2 (fun i => (env i % 2) == 1) c = ((evalCircuit env c % 2) == 1) := by
  induction c with
  | const _ => rfl
  | var _ => rfl
  | add c₁ c₂ ih₁ ih₂ =>
    simp only [evalMod2, evalCircuit, ih₁, ih₂, add_mod2_eq_xor]
  | mul c₁ c₂ ih₁ ih₂ =>
    simp only [evalMod2, evalCircuit, ih₁, ih₂, mul_mod2_eq_and]

/-! ### Determinant vs. Permanent: Separation in Char 0 & Collapse in Char 2 -/

/-- Concrete separation witness in characteristic 0: the all-ones 2×2 matrix
    `[[1, 1], [1, 1]]` has `det2 = 0` and `perm2 = 2`, so `det2 ≠ perm2`. -/
theorem det2_ne_perm2_witness : det2 1 1 1 1 = 0 ∧ perm2 1 1 1 1 = 2 ∧ det2 1 1 1 1 ≠ perm2 1 1 1 1 := by
  decide

/-- Characteristic-2 collapse for 2×2 matrices: `det2 ≡ perm2 (mod 2)` universally,
    since `-1 ≡ +1 (mod 2)` turns every sign flip into an even difference `2bc`. -/
theorem det2_mod2_eq_perm2_mod2 (a b c d : Int) :
    det2 a b c d % 2 = perm2 a b c d % 2 := by
  unfold det2 perm2
  omega

/-- Concrete separation witness for 3×3 matrices: the all-ones matrix has `det3 = 0` and `perm3 = 6`. -/
theorem det3_ne_perm3_witness :
    let ones : Fin 3 → Fin 3 → Int := fun _ _ => 1
    det3 ones = 0 ∧ perm3 ones = 6 ∧ det3 ones ≠ perm3 ones := by
  decide

/-- Characteristic-2 collapse for 3×3 matrices: `det3 m ≡ perm3 m (mod 2)` universally. -/
theorem det3_mod2_eq_perm3_mod2 (m : Fin 3 → Fin 3 → Int) :
    det3 m % 2 = perm3 m % 2 := by
  unfold det3 det2 perm3 perm2
  have hDiff :
      (m 0 0 * (m 1 1 * m 2 2 + m 1 2 * m 2 1)
       + m 0 1 * (m 1 0 * m 2 2 + m 1 2 * m 2 0)
       + m 0 2 * (m 1 0 * m 2 1 + m 1 1 * m 2 0))
      - (m 0 0 * (m 1 1 * m 2 2 - m 1 2 * m 2 1)
       - m 0 1 * (m 1 0 * m 2 2 - m 1 2 * m 2 0)
       + m 0 2 * (m 1 0 * m 2 1 - m 1 1 * m 2 0))
      = 2 * (m 0 0 * (m 1 2 * m 2 1)
             + m 0 1 * (m 1 0 * m 2 2)
             + m 0 2 * (m 1 1 * m 2 0)) := by
    simp only [Int.mul_add, Int.mul_sub]
    omega
  omega

/-- Pack 2×2 matrix entries `(a, b, c, d)` into a `Fin 4 → Int` circuit environment. -/
def mat2Env (a b c d : Int) : Fin 4 → Int
  | 0 => a
  | 1 => b
  | 2 => c
  | 3 => d

/-- Explicit `ArithCircuit 4` computing the 2×2 permanent `a * d + b * c`. -/
def perm2Circuit : ArithCircuit 4 :=
  .add (.mul (.var 0) (.var 3)) (.mul (.var 1) (.var 2))

/-- Explicit circuit construction for `perm2`: `perm2Circuit` has `circuitSize ≤ 5`
    (exact leaf size 4, total AST nodes 7) and computes `perm2` identically on all inputs. -/
theorem circuit_perm2_exists :
    ∃ c : ArithCircuit 4,
      circuitSize c ≤ 5 ∧
      ∀ a b c' d : Int,
        evalCircuit (mat2Env a b c' d) c = perm2 a b c' d := by
  refine ⟨perm2Circuit, by decide, ?_⟩
  intro a b c' d
  rfl

end PnpLab
