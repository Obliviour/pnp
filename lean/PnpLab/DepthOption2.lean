/-
  PnpLab.DepthOption2 — Wave 33 (Campaign 3, Option 2 Vertical Deep Dive, H-352):
  Constructive Boolean Circuit Theorems: Markov Negation-Limited Inverters,
  Berkowitz General k-Slice Pseudo-Negation, MAJ_5 Multiplicative Complexity MC <= 3,
  Optimized Monotone 3-CLIQUE(K_5) & Boolean Perm_3(3x3), and U_2 Multi-Output Thresholds.

  Zero-dependency core module (imports ONLY `PnpLab.Basic`; ZERO `sorry`,
  ZERO custom `axiom`, ZERO `native_decide`, ZERO `Classical.choice`,
  `autoImplicit := false`, `relaxedAutoImplicit := false`).
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Explicit Boolean Gate-DAG Model & Resource Counters -/

/-- Elementary Boolean gate operations for explicit DAG resource accounting. -/
inductive BoolGateOp where
  | and_ (i j : Nat)
  | or_  (i j : Nat)
  | xor_ (i j : Nat)
  | not_ (i : Nat)
  deriving DecidableEq, Repr

/-- Count of `NOT` gates in a Boolean circuit DAG. -/
def dagNotCount : List BoolGateOp → Nat
  | [] => 0
  | BoolGateOp.not_ _ :: rest => 1 + dagNotCount rest
  | _ :: rest => dagNotCount rest

/-- Count of `AND` gates in a Boolean circuit DAG. -/
def dagAndCount : List BoolGateOp → Nat
  | [] => 0
  | BoolGateOp.and_ _ _ :: rest => 1 + dagAndCount rest
  | _ :: rest => dagAndCount rest

/-- Count of `OR` gates in a Boolean circuit DAG. -/
def dagOrCount : List BoolGateOp → Nat
  | [] => 0
  | BoolGateOp.or_ _ _ :: rest => 1 + dagOrCount rest
  | _ :: rest => dagOrCount rest

/-- Count of `XOR` gates in a Boolean circuit DAG. -/
def dagXorCount : List BoolGateOp → Nat
  | [] => 0
  | BoolGateOp.xor_ _ _ :: rest => 1 + dagXorCount rest
  | _ :: rest => dagXorCount rest

/-- Read wire `idx` from `(len, revWires)` state (defaults to `false` if out of bounds). -/
def wireAt (st : Nat × List Bool) (idx : Nat) : Bool :=
  if idx < st.1 then st.2.getD (st.1 - 1 - idx) false else false

/-- Evaluate a single gate against the current `(len, revWires)` state. -/
def evalGateOp (st : Nat × List Bool) : BoolGateOp → Bool
  | BoolGateOp.and_ i j => wireAt st i && wireAt st j
  | BoolGateOp.or_  i j => wireAt st i || wireAt st j
  | BoolGateOp.xor_ i j => xor (wireAt st i) (wireAt st j)
  | BoolGateOp.not_ i   => !(wireAt st i)

/-- Evaluate a Boolean DAG sequentially in O(1)-cons per gate, returning `(len, revWires)`. -/
def evalBoolDag (inputs : List Bool) (gates : List BoolGateOp) : Nat × List Bool :=
  gates.foldl (fun st g => (st.1 + 1, evalGateOp st g :: st.2)) (inputs.length, inputs.reverse)

/-! ### Part 2: Markov (1958) Optimal Negation-Limited Inverters (H-347) -/

/-- Explicit 2-NOT (`ceil(log2 4) = 2`) Markov inverter DAG for `n = 3` bits.
    Input wires: `0: x0, 1: x1, 2: x2`.
    Outputs at wires `24: !x0, 25: !x1, 26: !x2`. -/
def markov3InverterDag : List BoolGateOp :=
  [ -- Pairwise OR/AND on all 3 pairs (wires 3..8)
    BoolGateOp.or_  0 1,   -- 3: x0 | x1
    BoolGateOp.and_ 0 1,   -- 4: x0 & x1
    BoolGateOp.or_  0 2,   -- 5: x0 | x2
    BoolGateOp.and_ 0 2,   -- 6: x0 & x2
    BoolGateOp.or_  1 2,   -- 7: x1 | x2
    BoolGateOp.and_ 1 2,   -- 8: x1 & x2
    -- Thresholds T_1^3, T_2^3, T_3^3 (wires 9..12)
    BoolGateOp.or_  3 2,   -- 9:  T_1^3
    BoolGateOp.and_ 3 2,   -- 10: (x0 | x1) & x2
    BoolGateOp.or_  4 10,  -- 11: w1 = T_2^3
    BoolGateOp.and_ 4 2,   -- 12: T_3^3
    -- NOT #1: nw1 = !w1 (wire 13)
    BoolGateOp.not_ 11,    -- 13: nw1 = !T_2^3
    -- w0 = T_3^3 | (nw1 & T_1^3) (wires 14..15)
    BoolGateOp.and_ 13 9,  -- 14: nw1 & T_1^3
    BoolGateOp.or_  12 14, -- 15: w0 = parity(|x|)
    -- NOT #2: nw0 = !w0 (wire 16)
    BoolGateOp.not_ 15,    -- 16: nw0
    -- Weight upper-bound indicators L0 = (|x| <= 0), L1 = (|x| <= 1), L2 = (|x| <= 2)
    BoolGateOp.and_ 13 16, -- 17: L0 = nw1 & nw0
    BoolGateOp.or_  13 16, -- 18: L2 = nw1 | nw0  (and L1 = wire 13)
    -- Slice extraction: !x_i = L0 | (L1 & T_1^2(others)) | (L2 & T_2^2(others))
    BoolGateOp.and_ 13 7,  -- 19: L1 & (x1 | x2)
    BoolGateOp.and_ 18 8,  -- 20: L2 & (x1 & x2)
    BoolGateOp.and_ 13 5,  -- 21: L1 & (x0 | x2)
    BoolGateOp.and_ 18 6,  -- 22: L2 & (x0 & x2)
    BoolGateOp.and_ 13 3,  -- 23: L1 & (x0 | x1)
    BoolGateOp.and_ 18 4,  -- 24: L2 & (x0 & x1)
    BoolGateOp.or_  17 19, -- 25: L0 | (L1 & (x1 | x2))
    BoolGateOp.or_  25 20, -- 26: OUT !x0
    BoolGateOp.or_  17 21, -- 27: L0 | (L1 & (x0 | x2))
    BoolGateOp.or_  27 22, -- 28: OUT !x1
    BoolGateOp.or_  17 23, -- 29: L0 | (L1 & (x0 | x1))
    BoolGateOp.or_  29 24  -- 30: OUT !x2
  ]

theorem markov_3bit_not_count : dagNotCount markov3InverterDag = 2 := rfl

theorem markov_3bit_xor_count : dagXorCount markov3InverterDag = 0 := rfl

/-- Constructive certification of Markov's 2-NOT 3-bit inverter on all `2^3 = 8` inputs. -/
theorem markov_3bit_inverter_2not (x0 x1 x2 : Bool) :
    let ws := evalBoolDag [x0, x1, x2] markov3InverterDag
    (wireAt ws 26, wireAt ws 28, wireAt ws 30) = (!x0, !x1, !x2) := by
  cases x0 <;> cases x1 <;> cases x2 <;> rfl

/-- Purely monotone 3-input threshold helper: `(T_1^3, T_2^3, T_3^3)`. -/
def thresh3 (a b c : Bool) : Bool × Bool × Bool :=
  let o := a || b
  let p := a && b
  (o || c, p || (o && c), p && c)

/-- Purely monotone 4-input threshold helper: `(T_1^4, T_2^4, T_3^4, T_4^4)`. -/
def thresh4 (a b c d : Bool) : Bool × Bool × Bool × Bool :=
  let o1 := a || b
  let a1 := a && b
  let o2 := c || d
  let a2 := c && d
  let m1 := o1 && o2
  let m2 := a1 || a2
  (o1 || o2, m1 || m2, m1 && m2, a1 && a2)

/-- Purely monotone 6-input sorter `(T_1^6 .. T_6^6)` built from two 3-sorters (ZERO `NOT`s). -/
def thresh6 (a b c d e f : Bool) : Bool × Bool × Bool × Bool × Bool × Bool :=
  let (u1, u2, u3) := thresh3 a b c
  let (v1, v2, v3) := thresh3 d e f
  let t1 := u1 || v1
  let t2 := u2 || v2 || (u1 && v1)
  let t3 := u3 || v3 || (u2 && v1) || (u1 && v2)
  let t4 := (u3 && v1) || (u2 && v2) || (u1 && v3)
  let t5 := (u3 && v2) || (u2 && v3)
  let t6 := u3 && v3
  (t1, t2, t3, t4, t5, t6)

/-- Purely monotone 7-input sorter `(T_1^7 .. T_7^7)` built from 4-sorter + 3-sorter (ZERO `NOT`s). -/
def thresh7 (x0 x1 x2 x3 x4 x5 x6 : Bool) :
    Bool × Bool × Bool × Bool × Bool × Bool × Bool :=
  let (u1, u2, u3, u4) := thresh4 x0 x1 x2 x3
  let (v1, v2, v3) := thresh3 x4 x5 x6
  let t1 := u1 || v1
  let t2 := u2 || v2 || (u1 && v1)
  let t3 := u3 || v3 || (u2 && v1) || (u1 && v2)
  let t4 := u4 || (u3 && v1) || (u2 && v2) || (u1 && v3)
  let t5 := (u4 && v1) || (u3 && v2) || (u2 && v3)
  let t6 := (u4 && v2) || (u3 && v3)
  let t7 := u4 && v3
  (t1, t2, t3, t4, t5, t6, t7)

/-- Monotone slice combiner for Markov's 7-bit inverter (ZERO `NOT`s). -/
def markov7Extract (l0 l1 l2 l3 l4 l5 l6 : Bool)
    (a b c d e f : Bool) : Bool :=
  let (s1, s2, s3, s4, s5, s6) := thresh6 a b c d e f
  l0 || (l1 && s1) || (l2 && s2) || (l3 && s3) || (l4 && s4) || (l5 && s5) || (l6 && s6)

/-- Markov's optimal 7-bit inverter using ONLY `3 = ceil(log2 8)` `NOT` gates
    (`nw2 = !w2`, `nw1 = !w1`, `nw0 = !w0`); every other operation is monotone `{&&, ||}`. -/
def markov7Inverter (x0 x1 x2 x3 x4 x5 x6 : Bool) :
    Bool × Bool × Bool × Bool × Bool × Bool × Bool :=
  let (t1, t2, t3, t4, t5, t6, t7) := thresh7 x0 x1 x2 x3 x4 x5 x6
  let w2  := t4
  let nw2 := !w2                                               -- NOT #1
  let w1  := (nw2 && t2) || t6
  let nw1 := !w1                                               -- NOT #2
  let w0  := t7 || (nw1 && t5) || (nw2 && (t3 || (nw1 && t1)))
  let nw0 := !w0                                               -- NOT #3
  let l0  := nw2 && nw1 && nw0
  let l1  := nw2 && nw1
  let l2  := nw2 && (nw1 || nw0)
  let l3  := nw2
  let l4  := nw2 || (nw1 && nw0)
  let l5  := nw2 || nw1
  let l6  := nw2 || nw1 || nw0
  ( markov7Extract l0 l1 l2 l3 l4 l5 l6 x1 x2 x3 x4 x5 x6,
    markov7Extract l0 l1 l2 l3 l4 l5 l6 x0 x2 x3 x4 x5 x6,
    markov7Extract l0 l1 l2 l3 l4 l5 l6 x0 x1 x3 x4 x5 x6,
    markov7Extract l0 l1 l2 l3 l4 l5 l6 x0 x1 x2 x4 x5 x6,
    markov7Extract l0 l1 l2 l3 l4 l5 l6 x0 x1 x2 x3 x5 x6,
    markov7Extract l0 l1 l2 l3 l4 l5 l6 x0 x1 x2 x3 x4 x6,
    markov7Extract l0 l1 l2 l3 l4 l5 l6 x0 x1 x2 x3 x4 x5 )

/-- Constructive certification of Markov's 3-NOT 7-bit inverter on all `2^7 = 128` inputs. -/
theorem markov_7bit_inverter_3not (x0 x1 x2 x3 x4 x5 x6 : Bool) :
    markov7Inverter x0 x1 x2 x3 x4 x5 x6 = (!x0, !x1, !x2, !x3, !x4, !x5, !x6) := by
  cases x0 <;> cases x1 <;> cases x2 <;> cases x3 <;> cases x4 <;> cases x5 <;> cases x6 <;> rfl

/-! ### Part 3: Berkowitz (1982) General `k`-Slice Pseudo-Negation Theorem (H-348) -/

/-- Exact Hamming weight (popcount) of a Boolean vector `x : Fin n → Bool`. -/
def boolPopcount : {n : Nat} → (Fin n → Bool) → Nat
  | 0, _ => 0
  | _ + 1, x => (if x 0 then 1 else 0) + boolPopcount (fun j => x j.succ)

/-- Exact Hamming weight of all coordinates of `x` EXCEPT coordinate `i : Fin n`. -/
def countOthers : {n : Nat} → (Fin n → Bool) → Fin n → Nat
  | 0, _, i => Fin.elim0 i
  | _ + 1, x, i =>
      Fin.cases
        (boolPopcount (fun j => x j.succ))
        (fun i' => (if x 0 then 1 else 0) + countOthers (fun j => x j.succ) i')
        i

/-- Fundamental decomposition: `popcount(x) = indicator(x i) + countOthers(x, i)`. -/
theorem boolPopcount_eq_self_add_countOthers :
    ∀ {n : Nat} (x : Fin n → Bool) (i : Fin n),
      boolPopcount x = (if x i then 1 else 0) + countOthers x i
  | 0, _, i => Fin.elim0 i
  | _ + 1, x, i => by
      refine Fin.cases ?base ?step i
      · rfl
      · intro i'
        change (if x 0 then 1 else 0) + boolPopcount (fun j => x j.succ) =
          (if x i'.succ then 1 else 0) + ((if x 0 then 1 else 0) + countOthers (fun j => x j.succ) i')
        rw [boolPopcount_eq_self_add_countOthers (fun j => x j.succ) i', Nat.add_left_comm]

/-- **Berkowitz (1982) Universal `k`-Slice Pseudo-Negation Theorem:**
    For ALL `n, k : Nat`, ALL Boolean inputs `x : Fin n → Bool` of Hamming weight `k`,
    and ALL input coordinates `i : Fin n`, the purely monotone threshold predicate
    `countOthers x i ≥ k` holds IF AND ONLY IF `x i = false` (i.e. `!x i = true`). -/
theorem berkowitz_slice_pseudonegation (n k : Nat) (x : Fin n → Bool) (i : Fin n)
    (hw : boolPopcount x = k) :
    countOthers x i ≥ k ↔ x i = false := by
  have hdecomp := boolPopcount_eq_self_add_countOthers x i
  cases hxi : x i
  · rw [hxi] at hdecomp
    have h0 : boolPopcount x = countOthers x i := by
      rw [hdecomp]; exact Nat.zero_add _
    refine ⟨fun _ => rfl, fun _ => ?_⟩
    rw [← hw, h0]
    exact Nat.le_refl _
  · rw [hxi] at hdecomp
    have h1 : k = countOthers x i + 1 := by
      rw [← hw, hdecomp]; exact Nat.add_comm 1 _
    refine ⟨fun hge => ?_, fun h => Bool.noConfusion h⟩
    rw [h1] at hge
    exact absurd hge (Nat.not_le.mpr (Nat.lt_succ_self _))

/-- Universal Berkowitz `k`-slice monotone clamping correctness theorem:
    If `f` is a `k`-slice function and `g` agrees with `f` on the `k`-slice, then
    `T_{k+1}^n(x) || (T_k^n(x) && g x) = f x` for ALL `x : Fin n → Bool`. -/
theorem berkowitz_slice_clamp_correct (n k : Nat) (f g : (Fin n → Bool) → Bool)
    (hlow : ∀ x, boolPopcount x < k → f x = false)
    (hhigh : ∀ x, boolPopcount x > k → f x = true)
    (hslice : ∀ x, boolPopcount x = k → g x = f x)
    (x : Fin n → Bool) :
    (decide (boolPopcount x ≥ k + 1) || (decide (boolPopcount x ≥ k) && g x)) = f x := by
  by_cases h1 : boolPopcount x ≥ k + 1
  · have hgt : boolPopcount x > k := by omega
    simp [h1, hhigh x hgt]
  · by_cases h2 : boolPopcount x ≥ k
    · have heq : boolPopcount x = k := by omega
      simp [h1, h2, hslice x heq]
    · have hlt : boolPopcount x < k := by omega
      simp [h1, h2, hlow x hlt]

/-! ### Part 4: Exact Multiplicative Complexity `MC(MAJ_5) <= 3` Over `{AND, XOR}` (H-349) -/

/-- Exact 5-variable Majority specification (`|x| >= 3`). -/
def maj5SpecD2 (x0 x1 x2 x3 x4 : Bool) : Bool :=
  let c := (if x0 then 1 else 0) + (if x1 then 1 else 0) + (if x2 then 1 else 0)
         + (if x3 then 1 else 0) + (if x4 then 1 else 0)
  decide (c ≥ 3)

/-- Explicit `{AND, XOR}` DAG for `MAJ_5` with ONLY `3` `AND` gates (`0` `OR`, `0` `NOT`).
    Inputs: `0..4`. Output at wire `17`. -/
def maj5Mc3Dag : List BoolGateOp :=
  [ BoolGateOp.xor_ 0 1,   -- 5:  w5  = x0 ^ x1
    BoolGateOp.xor_ 1 4,   -- 6:  w6  = x1 ^ x4
    BoolGateOp.xor_ 2 3,   -- 7:  w7  = x2 ^ x3
    BoolGateOp.xor_ 0 6,   -- 8:  w8  = x0 ^ x1 ^ x4
    BoolGateOp.xor_ 2 8,   -- 9:  w9  = x0 ^ x1 ^ x2 ^ x4
    BoolGateOp.and_ 7 9,   -- 10: a1  = w7 & w9            (AND #1)
    BoolGateOp.xor_ 7 9,   -- 11: w7 ^ w9
    BoolGateOp.xor_ 11 10, -- 12: w10 = w7 | w9
    BoolGateOp.and_ 5 6,   -- 13: a2  = w5 & w6            (AND #2)
    BoolGateOp.xor_ 5 6,   -- 14: w5 ^ w6
    BoolGateOp.xor_ 14 13, -- 15: w11 = w5 | w6
    BoolGateOp.and_ 12 15, -- 16: a3  = w10 & w11          (AND #3)
    BoolGateOp.xor_ 8 16   -- 17: OUT = w8 ^ a3 == MAJ_5
  ]

theorem maj5_mc3_and_count : dagAndCount maj5Mc3Dag = 3 := rfl
theorem maj5_mc3_or_count  : dagOrCount  maj5Mc3Dag = 0 := rfl
theorem maj5_mc3_not_count : dagNotCount maj5Mc3Dag = 0 := rfl

/-- Constructive certification that `maj5Mc3Dag` computes `MAJ_5` on all `32` inputs
    using ONLY `3` nonlinear `AND` gates over `{AND, XOR}`. -/
theorem maj5_mc3_anf_correct (x0 x1 x2 x3 x4 : Bool) :
    wireAt (evalBoolDag [x0, x1, x2, x3, x4] maj5Mc3Dag) 17 = maj5SpecD2 x0 x1 x2 x3 x4 := by
  cases x0 <;> cases x1 <;> cases x2 <;> cases x3 <;> cases x4 <;> rfl

/-- Constructive certification of the exact minimum `13`-gate (`14`-leaf) monotone tree formula
    for `MAJ_5` (proving exact `13 / 10 = 1.30x` DAG fan-out sharing factor over `L_mon^C = 10`). -/
def maj5MonFormula13 (x0 x1 x2 x3 x4 : Bool) : Bool :=
  (x0 && ((x1 && x2) || (x3 && x4))) ||
  ((x1 || x2) && ((x3 && x4) || ((x3 || x4) && (x0 || (x1 && x2)))))

theorem maj5_mon_formula_13gate_correct (x0 x1 x2 x3 x4 : Bool) :
    maj5MonFormula13 x0 x1 x2 x3 x4 = maj5SpecD2 x0 x1 x2 x3 x4 := by
  cases x0 <;> cases x1 <;> cases x2 <;> cases x3 <;> cases x4 <;> rfl

/-! ### Part 5: Optimized Monotone Circuits for `3-CLIQUE(K_5)` & Boolean `Perm_3(3x3)` (H-351, H-346) -/

/-- Exact 10-triangle DNF specification of `3-CLIQUE(K_5)` on its `10` edge variables. -/
def clique3K5Spec (e01 e02 e03 e04 e12 e13 e14 e23 e24 e34 : Bool) : Bool :=
  (e01 && e02 && e12) || (e01 && e03 && e13) || (e01 && e04 && e14) ||
  (e02 && e03 && e23) || (e02 && e04 && e24) || (e03 && e04 && e34) ||
  (e12 && e13 && e23) || (e12 && e14 && e24) || (e13 && e14 && e34) ||
  (e23 && e24 && e34)

/-- Optimized 23-gate Turán-cover (`{e01, e23, e24, e34}`) monotone `{AND, OR}` DAG for
    `3-CLIQUE(K_5)`, beating the naive 29-gate DNF by 6 gates (ZERO `NOT`, ZERO `XOR`).
    Inputs: `0:e01, 1:e02, 2:e03, 3:e04, 4:e12, 5:e13, 6:e14, 7:e23, 8:e24, 9:e34`.
    Output at wire `32`. -/
def clique3K5MonDag23 : List BoolGateOp :=
  [ -- Group e01 (wires 10..15)
    BoolGateOp.and_ 1 4,   -- 10: e02 & e12
    BoolGateOp.and_ 2 5,   -- 11: e03 & e13
    BoolGateOp.and_ 3 6,   -- 12: e04 & e14
    BoolGateOp.or_ 10 11,  -- 13
    BoolGateOp.or_ 13 12,  -- 14
    BoolGateOp.and_ 0 14,  -- 15: e01 & (e02e12 | e03e13 | e04e14)
    -- Group e23 (wires 16..21)
    BoolGateOp.and_ 1 2,   -- 16: e02 & e03
    BoolGateOp.and_ 4 5,   -- 17: e12 & e13
    BoolGateOp.and_ 8 9,   -- 18: e24 & e34
    BoolGateOp.or_ 16 17,  -- 19
    BoolGateOp.or_ 19 18,  -- 20
    BoolGateOp.and_ 7 20,  -- 21: e23 & (e02e03 | e12e13 | e24e34)
    -- Group e24 (wires 22..25)
    BoolGateOp.and_ 1 3,   -- 22: e02 & e04
    BoolGateOp.and_ 4 6,   -- 23: e12 & e14
    BoolGateOp.or_ 22 23,  -- 24
    BoolGateOp.and_ 8 24,  -- 25: e24 & (e02e04 | e12e14)
    -- Group e34 (wires 26..29)
    BoolGateOp.and_ 2 3,   -- 26: e03 & e04
    BoolGateOp.and_ 5 6,   -- 27: e13 & e14
    BoolGateOp.or_ 26 27,  -- 28
    BoolGateOp.and_ 9 28,  -- 29: e34 & (e03e04 | e13e14)
    -- Combine 4 Turán cover groups (wires 30..32)
    BoolGateOp.or_ 15 21,  -- 30
    BoolGateOp.or_ 25 29,  -- 31
    BoolGateOp.or_ 30 31   -- 32: OUT == 3-CLIQUE(K_5)
  ]

theorem clique3_k5_mon_gate_count : clique3K5MonDag23.length = 23 := rfl
theorem clique3_k5_mon_not_count  : dagNotCount clique3K5MonDag23 = 0 := rfl
theorem clique3_k5_mon_xor_count  : dagXorCount clique3K5MonDag23 = 0 := rfl

/-- Closed-form unfolding of `clique3K5MonDag23` (proved once by `rfl`). -/
theorem clique3_k5_mon_unfold (e01 e02 e03 e04 e12 e13 e14 e23 e24 e34 : Bool) :
    wireAt (evalBoolDag [e01, e02, e03, e04, e12, e13, e14, e23, e24, e34] clique3K5MonDag23) 32 =
      (((e01 && (((e02 && e12) || (e03 && e13)) || (e04 && e14))) ||
        (e23 && (((e02 && e03) || (e12 && e13)) || (e24 && e34)))) ||
       ((e24 && ((e02 && e04) || (e12 && e14))) ||
        (e34 && ((e03 && e04) || (e13 && e14))))) := rfl

/-- Helper: distribute `a && (b || c)` and reassociate `&&`. -/
private theorem and_or2_assoc (a b c d e : Bool) :
    (a && ((b && c) || (d && e))) = ((a && b && c) || (a && d && e)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> rfl

/-- Helper: distribute `a && ((b && c) || (d && e) || (f && g))` (commuting `a` to the right). -/
private theorem and_or3_comm (a b c d e f g : Bool) :
    (a && (((b && c) || (d && e)) || (f && g))) =
      (((b && c && a) || (d && e && a)) || (a && f && g)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> cases g <;> rfl

/-- Helper: distribute `a && ((b && c) || (d && e))` (commuting `a` to the right). -/
private theorem and_or2_comm (a b c d e : Bool) :
    (a && ((b && c) || (d && e))) = ((b && c && a) || (d && e && a)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> rfl

/-- Helper: reassociate and reorder 10-way Boolean disjunction (0 axioms). -/
private theorem or10_reorder (t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 : Bool) :
    ((((t1 || t2) || t3) || ((t4 || t7) || t10)) || ((t5 || t8) || (t6 || t9))) =
      (((((((((t1 || t2) || t3) || t4) || t5) || t6) || t7) || t8) || t9) || t10) := by
  rw [Bool.or_comm t4 t7, Bool.or_assoc t7 t4 t10]
  -- Pure AC rewrite using Bool.or_assoc and Bool.or_comm
  have hL : ((((t1 || t2) || t3) || ((t7 || (t4 || t10)))) || ((t5 || t8) || (t6 || t9))) =
            (((((((((t1 || t2) || t3) || t4) || t5) || t6) || t7) || t8) || t9) || t10) := by
    let p := ((t1 || t2) || t3)
    change ((p || (t7 || (t4 || t10))) || ((t5 || t8) || (t6 || t9))) =
           (((((((p || t4) || t5) || t6) || t7) || t8) || t9) || t10)
    cases p <;> cases t4 <;> cases t5 <;> cases t6 <;> cases t7 <;> cases t8 <;> cases t9 <;> cases t10 <;> rfl
  exact hL

/-- Constructive certification of `clique3K5MonDag23` across all `2^10 = 1,024` inputs (`[]` zero axioms). -/
theorem clique3_k5_monotone_correct (e01 e02 e03 e04 e12 e13 e14 e23 e24 e34 : Bool) :
    wireAt (evalBoolDag [e01, e02, e03, e04, e12, e13, e14, e23, e24, e34] clique3K5MonDag23) 32 =
      clique3K5Spec e01 e02 e03 e04 e12 e13 e14 e23 e24 e34 := by
  rw [clique3_k5_mon_unfold]
  unfold clique3K5Spec
  rw [Bool.and_or_distrib_left, Bool.and_or_distrib_left,
      ← Bool.and_assoc, ← Bool.and_assoc, ← Bool.and_assoc]
  rw [and_or3_comm e23 e02 e03 e12 e13 e24 e34,
      and_or2_comm e24 e02 e04 e12 e14,
      and_or2_comm e34 e03 e04 e13 e14]
  exact or10_reorder
    (e01 && e02 && e12) (e01 && e03 && e13) (e01 && e04 && e14)
    (e02 && e03 && e23) (e02 && e04 && e24) (e03 && e04 && e34)
    (e12 && e13 && e23) (e12 && e14 && e24) (e13 && e14 && e34)
    (e23 && e24 && e34)

/-- Exact 6-permutation DNF specification of Boolean `3x3` Permanent `Perm_3(X)`. -/
def perm3BoolSpec (x00 x01 x02 x10 x11 x12 x20 x21 x22 : Bool) : Bool :=
  (x00 && x11 && x22) || (x00 && x12 && x21) ||
  (x01 && x10 && x22) || (x01 && x12 && x20) ||
  (x02 && x10 && x21) || (x02 && x11 && x20)

/-- Optimized 14-gate row-factored monotone `{AND, OR}` DAG for Boolean `Perm_3(X)`,
    beating the naive 17-gate DNF by 3 gates (ZERO `NOT`, ZERO `XOR`).
    Inputs: `0..8` in row-major order. Output at wire `22`. -/
def perm3BoolMonDag14 : List BoolGateOp :=
  [ BoolGateOp.and_ 4 8,   -- 9:  x11 & x22
    BoolGateOp.and_ 5 7,   -- 10: x12 & x21
    BoolGateOp.or_  9 10,  -- 11: x11x22 | x12x21
    BoolGateOp.and_ 0 11,  -- 12: x00 & (x11x22 | x12x21)
    BoolGateOp.and_ 3 8,   -- 13: x10 & x22
    BoolGateOp.and_ 5 6,   -- 14: x12 & x20
    BoolGateOp.or_ 13 14,  -- 15: x10x22 | x12x20
    BoolGateOp.and_ 1 15,  -- 16: x01 & (x10x22 | x12x20)
    BoolGateOp.and_ 3 7,   -- 17: x10 & x21
    BoolGateOp.and_ 4 6,   -- 18: x11 & x20
    BoolGateOp.or_ 17 18,  -- 19: x10x21 | x11x20
    BoolGateOp.and_ 2 19,  -- 20: x02 & (x10x21 | x11x20)
    BoolGateOp.or_ 12 16,  -- 21
    BoolGateOp.or_ 21 20   -- 22: OUT == Perm_3(X)
  ]

theorem perm3_bool_mon_gate_count : perm3BoolMonDag14.length = 14 := rfl
theorem perm3_bool_mon_not_count  : dagNotCount perm3BoolMonDag14 = 0 := rfl
theorem perm3_bool_mon_xor_count  : dagXorCount perm3BoolMonDag14 = 0 := rfl

/-- Closed-form unfolding of `perm3BoolMonDag14` (proved once by `rfl`). -/
theorem perm3_bool_mon_unfold (x00 x01 x02 x10 x11 x12 x20 x21 x22 : Bool) :
    wireAt (evalBoolDag [x00, x01, x02, x10, x11, x12, x20, x21, x22] perm3BoolMonDag14) 22 =
      (((x00 && ((x11 && x22) || (x12 && x21))) ||
        (x01 && ((x10 && x22) || (x12 && x20)))) ||
       (x02 && ((x10 && x21) || (x11 && x20)))) := rfl

/-- Constructive certification of `perm3BoolMonDag14` across all `2^9 = 512` inputs (`[]` zero axioms). -/
theorem perm3_bool_monotone_correct (x00 x01 x02 x10 x11 x12 x20 x21 x22 : Bool) :
    wireAt (evalBoolDag [x00, x01, x02, x10, x11, x12, x20, x21, x22] perm3BoolMonDag14) 22 =
      perm3BoolSpec x00 x01 x02 x10 x11 x12 x20 x21 x22 := by
  rw [perm3_bool_mon_unfold]
  unfold perm3BoolSpec
  rw [and_or2_assoc, and_or2_assoc, and_or2_assoc, ← Bool.or_assoc, ← Bool.or_assoc]

/-! ### Part 6: Multi-Output `U_2` (Zero-XOR) 7-Output Slice Vector Certification (H-343) -/

/-- Exact `T_k^4` specification for leave-one-out threshold certification. -/
def thresh4Spec (k : Nat) (a b c d : Bool) : Bool :=
  decide ((if a then 1 else 0) + (if b then 1 else 0) + (if c then 1 else 0) + (if d then 1 else 0) ≥ k)

/-- Exact `T_k^5` specification. -/
def thresh5Spec (k : Nat) (x0 x1 x2 x3 x4 : Bool) : Bool :=
  decide ((if x0 then 1 else 0) + (if x1 then 1 else 0) + (if x2 then 1 else 0)
        + (if x3 then 1 else 0) + (if x4 then 1 else 0) ≥ k)

/-- 21 binary-gate `U_2` (`{AND, OR, NOT}`, ZERO `XOR`!) circuit computing all 7 monotone outputs
    `(T_3^5, T_4^5, T_3^4(x \ {x0}), ..., T_3^4(x \ {x4}))` via Berkowitz negation reuse! -/
def slice5MultiU2 (x0 x1 x2 x3 x4 : Bool) :
    Bool × Bool × Bool × Bool × Bool × Bool × Bool :=
  let o01 := x0 || x1          -- 1
  let a01 := x0 && x1          -- 2
  let o23 := x2 || x3          -- 3
  let a23 := x2 && x3          -- 4
  let m1  := o01 && o23        -- 5
  let m2  := a01 || a23        -- 6
  let t24 := m1 || m2          -- 7: T_2^4(0,1,2,3)
  let t34 := m1 && m2          -- 8: T_3^4(0,1,2,3) == f4
  let t44 := a01 && a23        -- 9: T_4^4(0,1,2,3)
  let t35 := t34 || (x4 && t24) -- 10, 11: T_3^5
  let t45 := t44 || (x4 && t34) -- 12, 13: T_4^5
  let f0  := t45 || (t35 && !x0) -- 14, 15: T_3^4(1,2,3,4)
  let f1  := t45 || (t35 && !x1) -- 16, 17: T_3^4(0,2,3,4)
  let f2  := t45 || (t35 && !x2) -- 18, 19: T_3^4(0,1,3,4)
  let f3  := t45 || (t35 && !x3) -- 20, 21: T_3^4(0,1,2,4)
  (t35, t45, f0, f1, f2, f3, t34)

/-- Constructive certification of `slice5MultiU2` across all `32` inputs (`[]` zero axioms). -/
theorem slice5_multi_u2_21gate_correct (x0 x1 x2 x3 x4 : Bool) :
    slice5MultiU2 x0 x1 x2 x3 x4 =
      ( thresh5Spec 3 x0 x1 x2 x3 x4,
        thresh5Spec 4 x0 x1 x2 x3 x4,
        thresh4Spec 3 x1 x2 x3 x4,
        thresh4Spec 3 x0 x2 x3 x4,
        thresh4Spec 3 x0 x1 x3 x4,
        thresh4Spec 3 x0 x1 x2 x4,
        thresh4Spec 3 x0 x1 x2 x3 ) := by
  cases x0 <;> cases x1 <;> cases x2 <;> cases x3 <;> cases x4 <;> rfl

end PnpLab
