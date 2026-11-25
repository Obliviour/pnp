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

/-! ### Indexed Straight-Line DAG Circuits (`VP` Fan-Out Reuse vs. `VF` Trees) -/

/-- A single gate in an indexed straight-line arithmetic DAG over `n` inputs
    with access to `r` previously computed registers (`Fin r`).
    Mirrors the straight-line `Program` model in OpenAI's `MatrixExponent.lean`
    and upgrades `ArithCircuit` (fan-out-1 `VF`) to arbitrary fan-out `VP` DAGs. -/
inductive DAGGate (n r : Nat) : Type
  | const (v : Int) : DAGGate n r
  | var (i : Fin n) : DAGGate n r
  | add (i j : Fin r) : DAGGate n r
  | sub (i j : Fin r) : DAGGate n r
  | mul (i j : Fin r) : DAGGate n r

/-- Size-indexed straight-line arithmetic DAG (`r` registers). -/
inductive ArithDAG (n : Nat) : Nat → Type
  | nil : ArithDAG n 0
  | step {r : Nat} (p : ArithDAG n r) (g : DAGGate n r) : ArithDAG n (r + 1)

/-- Evaluate one `DAGGate` given input environment `env` and prior register values `regs`. -/
def evalDAGGate {n r : Nat} (env : Fin n → Int) (regs : Fin r → Int) : DAGGate n r → Int
  | .const v => v
  | .var i => env i
  | .add i j => regs i + regs j
  | .sub i j => regs i - regs j
  | .mul i j => regs i * regs j

/-- Evaluate register `k` of an `ArithDAG`. Register `0` is the earliest step and
    `Fin.last r` is the most recently appended gate (matching forward indexing). -/
def evalDAG {n : Nat} (env : Fin n → Int) : {r : Nat} → ArithDAG n r → Fin r → Int
  | 0, .nil, k => Fin.elim0 k
  | r + 1, .step p g, k =>
    if h : k.val < r then
      evalDAG env p ⟨k.val, h⟩
    else
      evalDAGGate env (evalDAG env p) g

/-- Constructive `ArithDAG` fan-out reuse witness: computes `x^(2^k)` in only `k + 1`
    registers (`k` squaring multiplications). Informally, any fan-out-1 formal polynomial
    tree requires `2^k` leaves to reach degree `2^k` (that lower bound is not formalized here). -/
def repeatedSquaringDAG : (k : Nat) → ArithDAG 1 (k + 1)
  | 0 => .step .nil (.var ⟨0, by omega⟩)
  | k + 1 =>
    let prev := repeatedSquaringDAG k
    let top : Fin (k + 1) := ⟨k, by omega⟩
    .step prev (.mul top top)

/-- Helper: evaluating the top register `⟨r, _⟩` of `.step p g` evaluates gate `g`. -/
theorem evalDAG_step_top {n r : Nat} (env : Fin n → Int) (p : ArithDAG n r) (g : DAGGate n r) :
    evalDAG env (.step p g) ⟨r, Nat.lt_succ_self r⟩ = evalDAGGate env (evalDAG env p) g := by
  simp [evalDAG]

private theorem int_pow_add (x : Int) (m n : Nat) : x ^ (m + n) = x ^ m * x ^ n := by
  induction n with
  | zero => simp [Int.pow_zero]
  | succ n ih =>
    rw [Nat.add_succ, Int.pow_succ, Int.pow_succ, ih, Int.mul_assoc]

/-- Constructive correctness of `repeatedSquaringDAG k`: using `k + 1` registers,
    the top register evaluates to `x^(2^k)` for all `x : Int`. -/
theorem evalDAG_repeatedSquaring (k : Nat) (x : Int) :
    evalDAG (fun _ => x) (repeatedSquaringDAG k) ⟨k, Nat.lt_succ_self k⟩ = x ^ (2 ^ k) := by
  induction k with
  | zero =>
    simp [repeatedSquaringDAG, evalDAG, evalDAGGate, Int.pow_succ, Int.pow_zero]
  | succ k ih =>
    change evalDAG (fun _ => x) (.step (repeatedSquaringDAG k) (.mul ⟨k, _⟩ ⟨k, _⟩))
        ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ = x ^ (2 ^ (k + 1))
    rw [evalDAG_step_top]
    simp only [evalDAGGate, ih]
    rw [Nat.pow_succ, Nat.mul_two, int_pow_add]

/-! ### Strassen's 1969 7-Product Bilinear Scheme -/

/-- A 2×2 integer matrix. -/
structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
  deriving DecidableEq

/-- Schoolbook 2×2 matrix multiplication (8 scalar multiplications). -/
def mul2Naive (A B : Mat2) : Mat2 :=
  { a11 := A.a11 * B.a11 + A.a12 * B.a21
    a12 := A.a11 * B.a12 + A.a12 * B.a22
    a21 := A.a21 * B.a11 + A.a22 * B.a21
    a22 := A.a21 * B.a12 + A.a22 * B.a22 }

/-- Strassen's 1969 7-product bilinear scheme for 2×2 integer matrices. -/
def mul2Strassen (A B : Mat2) : Mat2 :=
  let m1 := (A.a11 + A.a22) * (B.a11 + B.a22)
  let m2 := (A.a21 + A.a22) * B.a11
  let m3 := A.a11 * (B.a12 - B.a22)
  let m4 := A.a22 * (B.a21 - B.a11)
  let m5 := (A.a11 + A.a12) * B.a22
  let m6 := (A.a21 - A.a11) * (B.a11 + B.a12)
  let m7 := (A.a12 - A.a22) * (B.a21 + B.a22)
  { a11 := m1 + m4 - m5 + m7
    a12 := m3 + m5
    a21 := m2 + m4
    a22 := m1 - m2 + m3 + m6 }

/-- Constructive functional correctness of Strassen's 7-product 2×2 scheme for ALL `Int` matrices
    (depends only on standard Lean axioms `[propext, Quot.sound]`, zero custom axioms / zero
    `Classical.choice`). Note: proves algebraic equality `mul2Strassen A B = mul2Naive A B`
    directly; tensor rank and asymptotic `ω` are not defined in this module. -/
theorem strassen_2x2_correct (A B : Mat2) :
    mul2Strassen A B = mul2Naive A B := by
  cases A with
  | mk a11 a12 a21 a22 =>
    cases B with
    | mk b11 b12 b21 b22 =>
      simp only [mul2Strassen, mul2Naive, Mat2.mk.injEq]
      refine ⟨?_, ?_, ?_, ?_⟩
      · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]; omega
      · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]; omega
      · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]; omega
      · simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]; omega

/-- Trivial integer-cleared arithmetic sanity check for the square evaluation `(1, 1, 1) ↦ 9/4`
    of OpenAI's claimed rectangular formula (`4*(1+1) + (2-1)^2 = 9`) and simplification
    `(1+1)*z ≤ 1*1 ↔ 2*z ≤ 1`. Does NOT formalize matrix multiplication complexity. -/
theorem omega_formula_square_check :
    4 * (1 + 1) + ((1 + 1) * 1 - 1 * 1) ^ 2 = 9 ∧
    ∀ z : Int, ((1 + 1) * z ≤ 1 * 1 ↔ 2 * z ≤ 1) := by
  refine ⟨by decide, fun z => ?_⟩
  change 2 * z ≤ 1 ↔ 2 * z ≤ 1
  exact Iff.rfl

end PnpLab
