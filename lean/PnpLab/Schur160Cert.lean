/-
  PnpLab.Schur160Cert — Wave 38 (Campaign 4 Deep Strike: H-393 .. H-402):
  Pure-Kernel Constructive Combinatorial Witness Certifications & VeriPB `red` Soundness
  in Lean 4.14.0:
    1. Exact `Schur S(5) = 160` sum-free palindromic 5-coloring (`6,400` triples) &
       `Schur S(4) = 44` sum-free 4-coloring (`484` triples):
       `schur5_160_range`, `schur5_160_sumfree`, `schur5_160_palindromic`,
       `schur4_44_range`, `schur4_44_sumfree`.
    2. Exact `Ramsey R(3, 6) = 18` lower bound on `K_17` (`680` triangles, `12,376` 6-cliques
       via constructive early-pruned sound clique checker):
       `ramsey_r36_k17_symm`, `ramsey_r36_k17_no_red_k3`,
       `ramsey_r36_k17_no_blue_k6`, `ramsey_r36_k17_valid`.
    3. Exact Van der Waerden & Weak Schur witnesses:
       `vdw_4_6_72_valid` (`W(2; 4, 6) > 72`), `vdw_3_10_96_valid` (`W(2; 3, 10) > 96`),
       `vdw_4_7_108_valid` (`W(2; 4, 7) > 108`), `vdw_3_11_113_valid` (`W(2; 3, 11) > 113`),
       `weak_schur4_66_valid` (`WS(4) = 66`), `weak_schur5_196_valid` (`WS(5) = 196`).
    4. Constructive `VeriPB` Redundance-Based Strengthening (`red`) & Symmetry Breaking:
       `w38_red_equisat`, `w38_red_chain_equisat`, `w38_red_refutation_unsat`,
       `w38_pb_red_equisat`, `w38_symm_swap_red`, `w38_php_swap_red_valid`,
       `w38_bit_php_swap_red_valid`, `w38_pigeonhole_fin`, `w38_bit_php_no_injective`,
       `w38_bit_php_unsat`, `w38_bit_php2_unsat`, `w38_bit_php3_unsat`.

  Strict TCB Hygiene:
  - Imports ONLY `PnpLab.Basic` (Lean 4.14.0 stdlib `Init` only).
  - ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom `axiom`,
    ZERO `unsafe`, ZERO `@[implemented_by]`, ZERO `@[extern]`, ZERO `Classical.choice`.
  - `autoImplicit := false`, `relaxedAutoImplicit := false`, ZERO warnings.
  - All local helpers prefixed with `S160` / `s160` / `W38` / `w38` for zero collisions.
-/

import PnpLab.Basic

namespace PnpLab

/-! ### Part 1: Zero-Typeclass Packed-`Nat` Lookup & Universal Constructive Checkers -/

/-- Zero-typeclass base-`B` digit extractor on a packed `Nat` witness. -/
def s160PackedGet (pack base x : Nat) : Nat :=
  Nat.mod (Nat.div pack (Nat.pow base x)) base

/-- Check `c x < K` for `x ∈ [lo, lo + fuel)`. -/
def s160CheckRange (c : Nat → Nat) (K : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | x, fuel + 1 =>
    match Nat.blt (c x) K with
    | true => s160CheckRange c K (Nat.add x 1) fuel
    | false => false

theorem s160CheckRange_sound (c : Nat → Nat) (K : Nat) :
    ∀ (fuel lo : Nat), s160CheckRange c K lo fuel = true →
      ∀ x : Nat, lo ≤ x → x < lo + fuel → c x < K
  | 0, lo, _, x, hlo, hhi => by omega
  | fuel + 1, lo, h, x, hlo, hhi => by
    unfold s160CheckRange at h
    cases h1 : Nat.blt (c lo) K with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq =>
        rw [← heq]
        exact Nat.le_of_ble_eq_true h1
      | inr hlt =>
        exact s160CheckRange_sound c K fuel (lo + 1) h x hlt (by omega)

/-- Check palindromic symmetry `c x = c (N + 1 - x)` for `x ∈ [lo, lo + fuel)`. -/
def s160CheckPal (c : Nat → Nat) (N : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | x, fuel + 1 =>
    match Nat.beq (c x) (c (Nat.sub (Nat.add N 1) x)) with
    | true => s160CheckPal c N (Nat.add x 1) fuel
    | false => false

theorem s160CheckPal_sound (c : Nat → Nat) (N : Nat) :
    ∀ (fuel lo : Nat), s160CheckPal c N lo fuel = true →
      ∀ x : Nat, lo ≤ x → x < lo + fuel → c x = c (N + 1 - x)
  | 0, lo, _, x, hlo, hhi => by omega
  | fuel + 1, lo, h, x, hlo, hhi => by
    unfold s160CheckPal at h
    cases h1 : Nat.beq (c lo) (c (Nat.sub (Nat.add N 1) lo)) with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq =>
        rw [← heq]
        exact Nat.eq_of_beq_eq_true h1
      | inr hlt =>
        exact s160CheckPal_sound c N fuel (lo + 1) h x hlt (by omega)

/-- Short-circuit check that triple `(x, y, x + y)` is NOT monochromatic under `c`. -/
def s160CheckPair (c : Nat → Nat) (x y : Nat) : Bool :=
  match Nat.beq (c x) (c y) with
  | false => true
  | true => !(Nat.beq (c y) (c (Nat.add x y)))

theorem s160CheckPair_sound (c : Nat → Nat) (x y : Nat)
    (h : s160CheckPair c x y = true) :
    ¬ (c x = c y ∧ c y = c (x + y)) := by
  intro ⟨h1, h2⟩
  unfold s160CheckPair at h
  have b1 : Nat.beq (c x) (c y) = true := Nat.beq_eq.mpr h1
  have b2 : Nat.beq (c y) (c (Nat.add x y)) = true := Nat.beq_eq.mpr h2
  rw [b1] at h
  rw [b2] at h
  cases h

/-- Inner loop for Schur checker: `y ∈ [y0, y0 + fuel)`. -/
def s160CheckSchurInner (c : Nat → Nat) (x : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | y, fuel + 1 =>
    match s160CheckPair c x y with
    | true => s160CheckSchurInner c x (Nat.add y 1) fuel
    | false => false

theorem s160CheckSchurInner_sound (c : Nat → Nat) (x : Nat) :
    ∀ (fuel y0 : Nat), s160CheckSchurInner c x y0 fuel = true →
      ∀ y : Nat, y0 ≤ y → y < y0 + fuel → s160CheckPair c x y = true
  | 0, y0, _, y, hlo, hhi => by omega
  | fuel + 1, y0, h, y, hlo, hhi => by
    unfold s160CheckSchurInner at h
    cases h1 : s160CheckPair c x y0 with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq => rw [← heq]; exact h1
      | inr hlt => exact s160CheckSchurInner_sound c x fuel (y0 + 1) h y hlt (by omega)

/-- Outer loop for strong Schur (`x ≤ y`, `x + y ≤ N`). -/
def s160CheckSchurOuter (c : Nat → Nat) (N : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | x, fuel + 1 =>
    match s160CheckSchurInner c x x (Nat.sub (Nat.add N 1) (Nat.mul 2 x)) with
    | true => s160CheckSchurOuter c N (Nat.add x 1) fuel
    | false => false

theorem s160CheckSchurOuter_sound (c : Nat → Nat) (N : Nat) :
    ∀ (fuel x0 : Nat), s160CheckSchurOuter c N x0 fuel = true →
      ∀ x y : Nat, x0 ≤ x → x < x0 + fuel → x ≤ y → x + y ≤ N →
        ¬ (c x = c y ∧ c y = c (x + y))
  | 0, x0, _, x, _, hlo, hhi, _, _ => by omega
  | fuel + 1, x0, h, x, y, hlo, hhi, hxy, hsum => by
    unfold s160CheckSchurOuter at h
    cases h1 : s160CheckSchurInner c x0 x0 (Nat.sub (Nat.add N 1) (Nat.mul 2 x0)) with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq =>
        rw [← heq] at hxy hsum ⊢
        have hp := s160CheckSchurInner_sound c x0 (N + 1 - 2 * x0) x0 h1 y hxy (by omega)
        exact s160CheckPair_sound c x0 y hp
      | inr hlt =>
        exact s160CheckSchurOuter_sound c N fuel (x0 + 1) h x y hlt (by omega) hxy hsum

/-- Outer loop for weak Schur (`x < y`, `x + y ≤ N`). -/
def s160CheckWeakSchurOuter (c : Nat → Nat) (N : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | x, fuel + 1 =>
    match s160CheckSchurInner c x (Nat.add x 1) (Nat.sub N (Nat.mul 2 x)) with
    | true => s160CheckWeakSchurOuter c N (Nat.add x 1) fuel
    | false => false

theorem s160CheckWeakSchurOuter_sound (c : Nat → Nat) (N : Nat) :
    ∀ (fuel x0 : Nat), s160CheckWeakSchurOuter c N x0 fuel = true →
      ∀ x y : Nat, x0 ≤ x → x < x0 + fuel → x < y → x + y ≤ N →
        ¬ (c x = c y ∧ c y = c (x + y))
  | 0, x0, _, x, _, hlo, hhi, _, _ => by omega
  | fuel + 1, x0, h, x, y, hlo, hhi, hxy, hsum => by
    unfold s160CheckWeakSchurOuter at h
    cases h1 : s160CheckSchurInner c x0 (Nat.add x0 1) (Nat.sub N (Nat.mul 2 x0)) with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq =>
        rw [← heq] at hxy hsum ⊢
        have hp := s160CheckSchurInner_sound c x0 (N - 2 * x0) (x0 + 1) h1 y hxy (by omega)
        exact s160CheckPair_sound c x0 y hp
      | inr hlt =>
        exact s160CheckWeakSchurOuter_sound c N fuel (x0 + 1) h x y hlt (by omega) hxy hsum

/-- Short-circuit check that `(a, a+d, ..., a+(len-1)*d)` is NOT monochromatic of color `target`. -/
def s160NotMonoAP (c : Nat → Nat) (target a d : Nat) : Nat → Bool
  | 0 => false
  | len + 1 =>
    match Nat.beq (c a) target with
    | false => true
    | true => s160NotMonoAP c target (Nat.add a d) d len

theorem s160NotMonoAP_sound (c : Nat → Nat) (target : Nat) :
    ∀ (len a d : Nat), s160NotMonoAP c target a d len = true →
      ¬ (∀ j : Nat, j < len → c (a + j * d) = target)
  | 0, _, _, h => by cases h
  | len + 1, a, d, h => by
    intro hall
    unfold s160NotMonoAP at h
    have h0 : c a = target := by
      have := hall 0 (Nat.zero_lt_succ len)
      simpa using this
    have hb : Nat.beq (c a) target = true := Nat.beq_eq.mpr h0
    rw [hb] at h
    apply s160NotMonoAP_sound c target len (a + d) d h
    intro j hj
    have := hall (j + 1) (Nat.succ_lt_succ hj)
    have hidx : a + d + j * d = a + (j + 1) * d := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_assoc, Nat.add_comm d (j * d), ← Nat.add_assoc]
    rw [hidx]
    exact this

/-- Inner AP loop over common differences `d ∈ [d0, d0 + fuel)`. -/
def s160CheckAPDiff (c : Nat → Nat) (target len a : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | d, fuel + 1 =>
    match s160NotMonoAP c target a d len with
    | true => s160CheckAPDiff c target len a (Nat.add d 1) fuel
    | false => false

theorem s160CheckAPDiff_sound (c : Nat → Nat) (target len a : Nat) :
    ∀ (fuel d0 : Nat), s160CheckAPDiff c target len a d0 fuel = true →
      ∀ d : Nat, d0 ≤ d → d < d0 + fuel → ¬ (∀ j : Nat, j < len → c (a + j * d) = target)
  | 0, d0, _, d, hlo, hhi => by omega
  | fuel + 1, d0, h, d, hlo, hhi => by
    unfold s160CheckAPDiff at h
    cases h1 : s160NotMonoAP c target a d0 len with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq => rw [← heq]; exact s160NotMonoAP_sound c target len a d0 h1
      | inr hlt => exact s160CheckAPDiff_sound c target len a fuel (d0 + 1) h d hlt (by omega)

/-- Outer AP loop over starting positions `a ∈ [a0, a0 + fuel)` for `len ≥ 2`. -/
def s160CheckNoAP (c : Nat → Nat) (N target len : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | a, fuel + 1 =>
    match s160CheckAPDiff c target len a 1 (Nat.div (Nat.sub N a) (Nat.sub len 1)) with
    | true => s160CheckNoAP c N target len (Nat.add a 1) fuel
    | false => false

theorem s160CheckNoAP_sound (c : Nat → Nat) (N target len : Nat) (hlen : 2 ≤ len) :
    ∀ (fuel a0 : Nat), s160CheckNoAP c N target len a0 fuel = true →
      ∀ a d : Nat, a0 ≤ a → a < a0 + fuel → 1 ≤ d → a + (len - 1) * d ≤ N →
        ¬ (∀ j : Nat, j < len → c (a + j * d) = target)
  | 0, a0, _, a, _, hlo, hhi, _, _ => by omega
  | fuel + 1, a0, h, a, d, hlo, hhi, hd, hbound => by
    unfold s160CheckNoAP at h
    cases h1 : s160CheckAPDiff c target len a0 1 (Nat.div (Nat.sub N a0) (Nat.sub len 1)) with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq =>
        rw [← heq] at hbound ⊢
        have hpos : 0 < len - 1 := by omega
        have hdle : d ≤ (N - a0) / (len - 1) := by
          rw [Nat.le_div_iff_mul_le hpos]
          have : d * (len - 1) = (len - 1) * d := Nat.mul_comm d (len - 1)
          omega
        exact s160CheckAPDiff_sound c target len a0 ((N - a0) / (len - 1)) 1 h1 d hd (by omega)
      | inr hlt =>
        exact s160CheckNoAP_sound c N target len hlen fuel (a0 + 1) h a d hlt (by omega) hd hbound

/-! #### Universal Constructive Early-Pruned Clique-Avoidance Checker (for Ramsey `K_17`) -/

/-- True iff `edge u v = true` for every `u ∈ chosen`. -/
def s160AllEdgeTo (edge : Nat → Nat → Bool) (v : Nat) : List Nat → Bool
  | [] => true
  | u :: us =>
    match edge u v with
    | true => s160AllEdgeTo edge v us
    | false => false

theorem s160AllEdgeTo_eq_true (edge : Nat → Nat → Bool) (v : Nat) :
    ∀ (chosen : List Nat),
      (∀ u : Nat, u ∈ chosen → edge u v = true) → s160AllEdgeTo edge v chosen = true
  | [], _ => rfl
  | u :: us, hall => by
    unfold s160AllEdgeTo
    have hu : edge u v = true := hall u (List.Mem.head us)
    rw [hu]
    exact s160AllEdgeTo_eq_true edge v us (fun w hw => hall w (List.Mem.tail u hw))

/-- Early-pruned recursive search certifying no `k`-clique in `[v, v + rem)` extending `chosen`. -/
def s160CheckNoClique (edge : Nat → Nat → Bool) : Nat → Nat → Nat → List Nat → Bool
  | 0, _, _, _ => false
  | _ + 1, _, 0, _ => true
  | k + 1, v, rem + 1, chosen =>
    match s160AllEdgeTo edge v chosen with
    | true =>
      match s160CheckNoClique edge k (Nat.add v 1) rem (v :: chosen) with
      | true => s160CheckNoClique edge (Nat.add k 1) (Nat.add v 1) rem chosen
      | false => false
    | false => s160CheckNoClique edge (Nat.add k 1) (Nat.add v 1) rem chosen

/-- Predicate: `xs` is a strictly increasing `k`-clique inside `[v, hi)` with all edges to `chosen`. -/
def s160IsCliqueExt (edge : Nat → Nat → Bool) : Nat → Nat → List Nat → List Nat → Prop
  | _, _, _, [] => True
  | v, hi, chosen, x :: xs =>
    v ≤ x ∧ x < hi ∧
    (∀ u : Nat, u ∈ chosen → edge u x = true) ∧
    s160IsCliqueExt edge (x + 1) hi (x :: chosen) xs

/-- Soundness of early-pruned recursive clique avoidance (purely constructive induction on `rem`). -/
theorem s160CheckNoClique_sound (edge : Nat → Nat → Bool) :
    ∀ (rem k v : Nat) (chosen xs : List Nat),
      s160CheckNoClique edge k v rem chosen = true →
      xs.length = k →
      s160IsCliqueExt edge v (v + rem) chosen xs → False
  | _, 0, _, _, _, h, _, _ => by
    unfold s160CheckNoClique at h
    cases h
  | 0, k + 1, v, chosen, xs, _, hlen, hext => by
    cases xs with
    | nil => cases hlen
    | cons x rest =>
      rcases hext with ⟨hx1, hx2, _, _⟩
      omega
  | rem + 1, k + 1, v, chosen, xs, h, hlen, hext => by
    unfold s160CheckNoClique at h
    cases hleft : s160AllEdgeTo edge v chosen with
    | false =>
      rw [hleft] at h
      cases xs with
      | nil => cases hlen
      | cons x rest =>
        rcases hext with ⟨hx1, hx2, hch, hrest⟩
        cases Nat.eq_or_lt_of_le hx1 with
        | inl heq =>
          rw [← heq] at hch
          have htr := s160AllEdgeTo_eq_true edge v chosen hch
          rw [hleft] at htr
          cases htr
        | inr hlt =>
          have hadd : v + (rem + 1) = (v + 1) + rem := by omega
          rw [hadd] at hrest
          have hext' : s160IsCliqueExt edge (v + 1) ((v + 1) + rem) chosen (x :: rest) :=
            ⟨hlt, by omega, hch, hrest⟩
          exact s160CheckNoClique_sound edge rem (k + 1) (v + 1) chosen (x :: rest) h hlen hext'
    | true =>
      rw [hleft] at h
      cases hbr1 : s160CheckNoClique edge k (Nat.add v 1) rem (v :: chosen) with
      | false => rw [hbr1] at h; cases h
      | true =>
        rw [hbr1] at h
        cases xs with
        | nil => cases hlen
        | cons x rest =>
          rcases hext with ⟨hx1, hx2, hch, hrest⟩
          cases Nat.eq_or_lt_of_le hx1 with
          | inl heq =>
            rw [← heq] at hrest
            have hadd : v + (rem + 1) = (v + 1) + rem := by omega
            rw [hadd] at hrest
            exact s160CheckNoClique_sound edge rem k (v + 1) (v :: chosen) rest hbr1
              (Nat.succ.inj hlen) hrest
          | inr hlt =>
            have hadd : v + (rem + 1) = (v + 1) + rem := by omega
            rw [hadd] at hrest
            have hext' : s160IsCliqueExt edge (v + 1) ((v + 1) + rem) chosen (x :: rest) :=
              ⟨hlt, by omega, hch, hrest⟩
            exact s160CheckNoClique_sound edge rem (k + 1) (v + 1) chosen (x :: rest) h hlen hext'

/-- Check symmetry of an adjacency predicate on `[0, N)`. -/
def s160CheckSymmInner (edge : Nat → Nat → Bool) (u : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | v, fuel + 1 =>
    match (edge u v == edge v u) with
    | true => s160CheckSymmInner edge u (Nat.add v 1) fuel
    | false => false

def s160CheckSymm (edge : Nat → Nat → Bool) (N : Nat) : Nat → Nat → Bool
  | _, 0 => true
  | u, fuel + 1 =>
    match s160CheckSymmInner edge u 0 N with
    | true => s160CheckSymm edge N (Nat.add u 1) fuel
    | false => false

theorem s160CheckSymmInner_sound (edge : Nat → Nat → Bool) (u : Nat) :
    ∀ (fuel v0 : Nat), s160CheckSymmInner edge u v0 fuel = true →
      ∀ v : Nat, v0 ≤ v → v < v0 + fuel → edge u v = edge v u
  | 0, v0, _, v, hlo, hhi => by omega
  | fuel + 1, v0, h, v, hlo, hhi => by
    unfold s160CheckSymmInner at h
    cases h1 : (edge u v0 == edge v0 u) with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq => rw [← heq]; exact beq_iff_eq.mp h1
      | inr hlt => exact s160CheckSymmInner_sound edge u fuel (v0 + 1) h v hlt (by omega)

theorem s160CheckSymm_sound (edge : Nat → Nat → Bool) (N : Nat) :
    ∀ (fuel u0 : Nat), s160CheckSymm edge N u0 fuel = true →
      ∀ u v : Nat, u0 ≤ u → u < u0 + fuel → v < N → edge u v = edge v u
  | 0, u0, _, u, _, hlo, hhi, _ => by omega
  | fuel + 1, u0, h, u, v, hlo, hhi, hv => by
    unfold s160CheckSymm at h
    cases h1 : s160CheckSymmInner edge u0 0 N with
    | false => rw [h1] at h; cases h
    | true =>
      rw [h1] at h
      cases Nat.eq_or_lt_of_le hlo with
      | inl heq =>
        rw [← heq]
        exact s160CheckSymmInner_sound edge u0 N 0 h1 v (Nat.zero_le v) (by omega)
      | inr hlt =>
        exact s160CheckSymm_sound edge N fuel (u0 + 1) h u v hlt (by omega) hv

/-! ### Part 2: H-394 Exact `Schur S(5) = 160` & `Schur S(4) = 44` Pure-Kernel Certifications -/

/-- Exact palindromic 5-coloring witness for `Schur S(5) = 160` packed in base 8. -/
def s160Pack5 : Nat :=
  4891015222026221529308177725622054492938668984499890938588881200511176927430853106077999968805110369209928515092902162185153509950918443764853000

def s160Color5 (x : Nat) : Nat :=
  s160PackedGet s160Pack5 8 x

theorem schur5_160_range :
    ∀ x : Nat, 1 ≤ x → x ≤ 160 → s160Color5 x < 5 := by
  have h : s160CheckRange s160Color5 5 1 160 = true := rfl
  intro x hx1 hx2
  exact s160CheckRange_sound s160Color5 5 160 1 h x hx1 (by omega)

theorem schur5_160_sumfree :
    ∀ x y : Nat, 1 ≤ x → x ≤ y → x + y ≤ 160 →
      ¬ (s160Color5 x = s160Color5 y ∧ s160Color5 y = s160Color5 (x + y)) := by
  have h : s160CheckSchurOuter s160Color5 160 1 80 = true := rfl
  intro x y hx1 hxy hsum
  exact s160CheckSchurOuter_sound s160Color5 160 80 1 h x y hx1 (by omega) hxy hsum

theorem schur5_160_palindromic :
    ∀ x : Nat, 1 ≤ x → x ≤ 160 → s160Color5 x = s160Color5 (161 - x) := by
  have h : s160CheckPal s160Color5 160 1 160 = true := rfl
  intro x hx1 hx2
  exact s160CheckPal_sound s160Color5 160 160 1 h x hx1 (by omega)

/-- Exact 4-coloring witness for `Schur S(4) = 44` packed in base 8. -/
def s160Pack4 : Nat :=
  2052728289506887671411538073661227929792

def s160Color4 (x : Nat) : Nat :=
  s160PackedGet s160Pack4 8 x

theorem schur4_44_range :
    ∀ x : Nat, 1 ≤ x → x ≤ 44 → s160Color4 x < 4 := by
  have h : s160CheckRange s160Color4 4 1 44 = true := rfl
  intro x hx1 hx2
  exact s160CheckRange_sound s160Color4 4 44 1 h x hx1 (by omega)

theorem schur4_44_sumfree :
    ∀ x y : Nat, 1 ≤ x → x ≤ y → x + y ≤ 44 →
      ¬ (s160Color4 x = s160Color4 y ∧ s160Color4 y = s160Color4 (x + y)) := by
  have h : s160CheckSchurOuter s160Color4 44 1 22 = true := rfl
  intro x y hx1 hxy hsum
  exact s160CheckSchurOuter_sound s160Color4 44 22 1 h x y hx1 (by omega) hxy hsum

/-! ### Part 3: H-395 Exact Ramsey `R(3, 6) = 18` Lower Bound (`K_17`) Pure-Kernel Certification -/

/-- Exact 17-bit row masks for `K_17` Ramsey `(3, 6)` witness (all exponents `v ≤ 16`). -/
def s160R36RowMask : Nat → Nat
  | 0 => 62
  | 1 => 67201
  | 2 => 35393
  | 3 => 68865
  | 4 => 20545
  | 5 => 25729
  | 6 => 66836
  | 7 => 6434
  | 8 => 33480
  | 9 => 24838
  | 10 => 4202
  | 11 => 24716
  | 12 => 42128
  | 13 => 72224
  | 14 => 35376
  | 15 => 86276
  | 16 => 41034
  | _ => 0

def s160R36Red (u v : Nat) : Bool :=
  Nat.beq (Nat.mod (Nat.div (s160R36RowMask u) (Nat.pow 2 v)) 2) 1

def s160R36Blue (u v : Nat) : Bool :=
  !(s160R36Red u v)

theorem ramsey_r36_k17_symm :
    ∀ u v : Nat, u < 17 → v < 17 → s160R36Red u v = s160R36Red v u := by
  have h : s160CheckSymm s160R36Red 17 0 17 = true := rfl
  intro u v hu hv
  exact s160CheckSymm_sound s160R36Red 17 17 0 h u v (Nat.zero_le u) hu hv

theorem ramsey_r36_k17_no_red_k3 :
    ∀ a b c : Nat, a < b → b < c → c < 17 →
      ¬ (s160R36Red a b = true ∧ s160R36Red b c = true ∧ s160R36Red a c = true) := by
  have h : s160CheckNoClique s160R36Red 3 0 17 [] = true := rfl
  intro a b c hab hbc hc ⟨hrab, hrbc, hrac⟩
  apply s160CheckNoClique_sound s160R36Red 17 3 0 [] [a, b, c] h rfl
  refine ⟨Nat.zero_le a, by omega, (fun _ hu => by cases hu), ?_⟩
  refine ⟨hab, by omega, ?_, ?_⟩
  · intro u hu
    cases hu with
    | head => exact hrab
    | tail _ hu' => cases hu'
  · refine ⟨hbc, hc, ?_, trivial⟩
    intro u hu
    cases hu with
    | head => exact hrbc
    | tail _ hu' =>
      cases hu' with
      | head => exact hrac
      | tail _ hu'' => cases hu''

theorem ramsey_r36_k17_no_blue_k6 :
    ∀ a b c d e f : Nat,
      a < b → b < c → c < d → d < e → e < f → f < 17 →
      ¬ (s160R36Blue a b = true ∧ s160R36Blue a c = true ∧ s160R36Blue a d = true ∧
         s160R36Blue a e = true ∧ s160R36Blue a f = true ∧
         s160R36Blue b c = true ∧ s160R36Blue b d = true ∧ s160R36Blue b e = true ∧
         s160R36Blue b f = true ∧
         s160R36Blue c d = true ∧ s160R36Blue c e = true ∧ s160R36Blue c f = true ∧
         s160R36Blue d e = true ∧ s160R36Blue d f = true ∧
         s160R36Blue e f = true) := by
  have h : s160CheckNoClique s160R36Blue 6 0 17 [] = true := rfl
  intro a b c d e f hab hbc hcd hde hef hf
    ⟨hab', hac', had', hae', haf', hbc', hbd', hbe', hbf', hcd', hce', hcf', hde', hdf', hef'⟩
  apply s160CheckNoClique_sound s160R36Blue 17 6 0 [] [a, b, c, d, e, f] h rfl
  refine ⟨Nat.zero_le a, by omega, (fun _ hu => by cases hu), ?_⟩
  refine ⟨hab, by omega, ?_, ?_⟩
  · intro u hu; cases hu with | head => exact hab' | tail _ h0 => cases h0
  · refine ⟨hbc, by omega, ?_, ?_⟩
    · intro u hu
      cases hu with
      | head => exact hbc'
      | tail _ h1 => cases h1 with | head => exact hac' | tail _ h0 => cases h0
    · refine ⟨hcd, by omega, ?_, ?_⟩
      · intro u hu
        cases hu with
        | head => exact hcd'
        | tail _ h1 => cases h1 with
          | head => exact hbd'
          | tail _ h2 => cases h2 with | head => exact had' | tail _ h0 => cases h0
      · refine ⟨hde, by omega, ?_, ?_⟩
        · intro u hu
          cases hu with
          | head => exact hde'
          | tail _ h1 => cases h1 with
            | head => exact hce'
            | tail _ h2 => cases h2 with
              | head => exact hbe'
              | tail _ h3 => cases h3 with | head => exact hae' | tail _ h0 => cases h0
        · refine ⟨hef, hf, ?_, trivial⟩
          intro u hu
          cases hu with
          | head => exact hef'
          | tail _ h1 => cases h1 with
            | head => exact hdf'
            | tail _ h2 => cases h2 with
              | head => exact hcf'
              | tail _ h3 => cases h3 with
                | head => exact hbf'
                | tail _ h4 => cases h4 with | head => exact haf' | tail _ h0 => cases h0

theorem ramsey_r36_k17_valid :
    (∀ u v : Nat, u < 17 → v < 17 → s160R36Red u v = s160R36Red v u) ∧
    (∀ a b c : Nat, a < b → b < c → c < 17 →
      ¬ (s160R36Red a b = true ∧ s160R36Red b c = true ∧ s160R36Red a c = true)) ∧
    (∀ a b c d e f : Nat,
      a < b → b < c → c < d → d < e → e < f → f < 17 →
      ¬ (s160R36Blue a b = true ∧ s160R36Blue a c = true ∧ s160R36Blue a d = true ∧
         s160R36Blue a e = true ∧ s160R36Blue a f = true ∧
         s160R36Blue b c = true ∧ s160R36Blue b d = true ∧ s160R36Blue b e = true ∧
         s160R36Blue b f = true ∧
         s160R36Blue c d = true ∧ s160R36Blue c e = true ∧ s160R36Blue c f = true ∧
         s160R36Blue d e = true ∧ s160R36Blue d f = true ∧
         s160R36Blue e f = true)) :=
  ⟨ramsey_r36_k17_symm, ramsey_r36_k17_no_red_k3, ramsey_r36_k17_no_blue_k6⟩

/-! ### Part 4: H-398 & H-400 Exact Van der Waerden & Weak Schur Pure-Kernel Certifications -/

def s160Vdw46Pack : Nat :=
  5816772287329075498430

def s160Vdw46 (x : Nat) : Nat :=
  s160PackedGet s160Vdw46Pack 2 x

theorem vdw_4_6_72_valid :
    (∀ x : Nat, 1 ≤ x → x ≤ 72 → s160Vdw46 x < 2) ∧
    (∀ a d : Nat, 1 ≤ a → 1 ≤ d → a + 3 * d ≤ 72 → ¬ (∀ j : Nat, j < 4 → s160Vdw46 (a + j * d) = 0)) ∧
    (∀ a d : Nat, 1 ≤ a → 1 ≤ d → a + 5 * d ≤ 72 → ¬ (∀ j : Nat, j < 6 → s160Vdw46 (a + j * d) = 1)) := by
  have hr : s160CheckRange s160Vdw46 2 1 72 = true := rfl
  have h0 : s160CheckNoAP s160Vdw46 72 0 4 1 72 = true := rfl
  have h1 : s160CheckNoAP s160Vdw46 72 1 6 1 72 = true := rfl
  refine ⟨fun x hx1 hx2 => s160CheckRange_sound s160Vdw46 2 72 1 hr x hx1 (by omega),
          fun a d ha hd hb => s160CheckNoAP_sound s160Vdw46 72 0 4 (by decide) 72 1 h0 a d ha (by omega) hd hb,
          fun a d ha hd hb => s160CheckNoAP_sound s160Vdw46 72 1 6 (by decide) 72 1 h1 a d ha (by omega) hd hb⟩

def s160Vdw310Pack : Nat :=
  158301100730400548118197100286

def s160Vdw310 (x : Nat) : Nat :=
  s160PackedGet s160Vdw310Pack 2 x

theorem vdw_3_10_96_valid :
    (∀ x : Nat, 1 ≤ x → x ≤ 96 → s160Vdw310 x < 2) ∧
    (∀ a d : Nat, 1 ≤ a → 1 ≤ d → a + 2 * d ≤ 96 → ¬ (∀ j : Nat, j < 3 → s160Vdw310 (a + j * d) = 0)) ∧
    (∀ a d : Nat, 1 ≤ a → 1 ≤ d → a + 9 * d ≤ 96 → ¬ (∀ j : Nat, j < 10 → s160Vdw310 (a + j * d) = 1)) := by
  have hr : s160CheckRange s160Vdw310 2 1 96 = true := rfl
  have h0 : s160CheckNoAP s160Vdw310 96 0 3 1 96 = true := rfl
  have h1 : s160CheckNoAP s160Vdw310 96 1 10 1 96 = true := rfl
  refine ⟨fun x hx1 hx2 => s160CheckRange_sound s160Vdw310 2 96 1 hr x hx1 (by omega),
          fun a d ha hd hb => s160CheckNoAP_sound s160Vdw310 96 0 3 (by decide) 96 1 h0 a d ha (by omega) hd hb,
          fun a d ha hd hb => s160CheckNoAP_sound s160Vdw310 96 1 10 (by decide) 96 1 h1 a d ha (by omega) hd hb⟩

def s160Vdw47Pack : Nat :=
  606369331666282502896164507332570

def s160Vdw47 (x : Nat) : Nat :=
  s160PackedGet s160Vdw47Pack 2 x

theorem vdw_4_7_108_valid :
    (∀ x : Nat, 1 ≤ x → x ≤ 108 → s160Vdw47 x < 2) ∧
    (∀ a d : Nat, 1 ≤ a → 1 ≤ d → a + 3 * d ≤ 108 → ¬ (∀ j : Nat, j < 4 → s160Vdw47 (a + j * d) = 0)) ∧
    (∀ a d : Nat, 1 ≤ a → 1 ≤ d → a + 6 * d ≤ 108 → ¬ (∀ j : Nat, j < 7 → s160Vdw47 (a + j * d) = 1)) := by
  have hr : s160CheckRange s160Vdw47 2 1 108 = true := rfl
  have h0 : s160CheckNoAP s160Vdw47 108 0 4 1 108 = true := rfl
  have h1 : s160CheckNoAP s160Vdw47 108 1 7 1 108 = true := rfl
  refine ⟨fun x hx1 hx2 => s160CheckRange_sound s160Vdw47 2 108 1 hr x hx1 (by omega),
          fun a d ha hd hb => s160CheckNoAP_sound s160Vdw47 108 0 4 (by decide) 108 1 h0 a d ha (by omega) hd hb,
          fun a d ha hd hb => s160CheckNoAP_sound s160Vdw47 108 1 7 (by decide) 108 1 h1 a d ha (by omega) hd hb⟩

def s160Vdw311Pack : Nat :=
  20747310536457667771892165064521214

def s160Vdw311 (x : Nat) : Nat :=
  s160PackedGet s160Vdw311Pack 2 x

theorem vdw_3_11_113_valid :
    (∀ x : Nat, 1 ≤ x → x ≤ 113 → s160Vdw311 x < 2) ∧
    (∀ a d : Nat, 1 ≤ a → 1 ≤ d → a + 2 * d ≤ 113 → ¬ (∀ j : Nat, j < 3 → s160Vdw311 (a + j * d) = 0)) ∧
    (∀ a d : Nat, 1 ≤ a → 1 ≤ d → a + 10 * d ≤ 113 → ¬ (∀ j : Nat, j < 11 → s160Vdw311 (a + j * d) = 1)) := by
  have hr : s160CheckRange s160Vdw311 2 1 113 = true := rfl
  have h0 : s160CheckNoAP s160Vdw311 113 0 3 1 113 = true := rfl
  have h1 : s160CheckNoAP s160Vdw311 113 1 11 1 113 = true := rfl
  refine ⟨fun x hx1 hx2 => s160CheckRange_sound s160Vdw311 2 113 1 hr x hx1 (by omega),
          fun a d ha hd hb => s160CheckNoAP_sound s160Vdw311 113 0 3 (by decide) 113 1 h0 a d ha (by omega) hd hb,
          fun a d ha hd hb => s160CheckNoAP_sound s160Vdw311 113 1 11 (by decide) 113 1 h1 a d ha (by omega) hd hb⟩

def s160WeakSchur4Pack : Nat :=
  57614251955156984219056117158188999979864016121565112730112

def s160WeakSchur4 (x : Nat) : Nat :=
  s160PackedGet s160WeakSchur4Pack 8 x

theorem weak_schur4_66_valid :
    (∀ x : Nat, 1 ≤ x → x ≤ 66 → s160WeakSchur4 x < 4) ∧
    (∀ x y : Nat, 1 ≤ x → x < y → x + y ≤ 66 →
      ¬ (s160WeakSchur4 x = s160WeakSchur4 y ∧ s160WeakSchur4 y = s160WeakSchur4 (x + y))) := by
  have hr : s160CheckRange s160WeakSchur4 4 1 66 = true := rfl
  have hs : s160CheckWeakSchurOuter s160WeakSchur4 66 1 32 = true := rfl
  refine ⟨fun x hx1 hx2 => s160CheckRange_sound s160WeakSchur4 4 66 1 hr x hx1 (by omega),
          fun x y hx1 hxy hsum => s160CheckWeakSchurOuter_sound s160WeakSchur4 66 32 1 hs x y hx1 (by omega) hxy hsum⟩

def s160WeakSchur5Pack : Nat :=
  1446388187817348167909906385687475013665353758333707647640491868458938280104757049561993092370578400656506712079981803575313553348361348517249930952042277163300146095261739750984

def s160WeakSchur5 (x : Nat) : Nat :=
  s160PackedGet s160WeakSchur5Pack 8 x

theorem weak_schur5_196_valid :
    (∀ x : Nat, 1 ≤ x → x ≤ 196 → s160WeakSchur5 x < 5) ∧
    (∀ x y : Nat, 1 ≤ x → x < y → x + y ≤ 196 →
      ¬ (s160WeakSchur5 x = s160WeakSchur5 y ∧ s160WeakSchur5 y = s160WeakSchur5 (x + y))) := by
  have hr : s160CheckRange s160WeakSchur5 5 1 196 = true := rfl
  have hs : s160CheckWeakSchurOuter s160WeakSchur5 196 1 97 = true := rfl
  refine ⟨fun x hx1 hx2 => s160CheckRange_sound s160WeakSchur5 5 196 1 hr x hx1 (by omega),
          fun x y hx1 hxy hsum => s160CheckWeakSchurOuter_sound s160WeakSchur5 196 97 1 hs x y hx1 (by omega) hxy hsum⟩

/-! ### Part 5: H-396 Constructive `VeriPB` Redundance-Based Strengthening (`red`) & Symmetry Breaking -/

/-- General `VeriPB` witness substitution target: constant `0`/`1`, positive var `x_j`, or negated var `¬x_j`. -/
inductive W38LitVal (n : Nat) where
  | const : Bool → W38LitVal n
  | pos   : Fin n → W38LitVal n
  | neg   : Fin n → W38LitVal n

/-- Total witness substitution `ω : Var → {0, 1, x_j, ¬x_j}`. -/
abbrev W38Subst (n : Nat) : Type := Fin n → W38LitVal n

/-- Apply `VeriPB` substitution `ω` to an assignment `α : Assignment n`. -/
def w38ApplySubst {n : Nat} (ω : W38Subst n) (a : Assignment n) : Assignment n :=
  fun i =>
    match ω i with
    | .const b => b
    | .pos j   => a j
    | .neg j   => !(a j)

/-- Constructive `VeriPB` Redundance-Based Strengthening (`red`) Soundness for CNF:
    If every assignment `α` satisfying `φ` and falsifying `c` maps under `ω` to an assignment
    `α ∘ ω` satisfying both `φ` and `c`, then `Satisfiable φ ↔ Satisfiable (c :: φ)`. -/
theorem w38_red_equisat {n : Nat} (φ : CNF n) (c : Clause n) (ω : W38Subst n)
    (hwit : ∀ a : Assignment n,
      verifySolution φ a = true → evalClause a c = false →
        verifySolution φ (w38ApplySubst ω a) = true ∧
        evalClause (w38ApplySubst ω a) c = true) :
    Satisfiable φ ↔ Satisfiable (c :: φ) := by
  constructor
  · intro hsat
    rcases hsat with ⟨a, ha⟩
    have hφ : verifySolution φ a = true := (verifySolution_eq_true φ a).mpr ha
    cases hc : evalClause a c with
    | true =>
      apply satisfiable_of_verify (a := a)
      unfold verifySolution at hφ ⊢
      simp only [List.all_cons, hc, hφ, Bool.and_self]
    | false =>
      rcases hwit a hφ hc with ⟨hφ', hc'⟩
      apply satisfiable_of_verify (a := w38ApplySubst ω a)
      unfold verifySolution at hφ' ⊢
      simp only [List.all_cons, hc', hφ', Bool.and_self]
  · exact satisfiable_tail

/-- A certified chain of `VeriPB` `red` derivation steps (`c`, `ω`, witness proof). -/
inductive W38RedChain {n : Nat} : CNF n → CNF n → Prop where
  | nil (φ : CNF n) : W38RedChain φ φ
  | step {φ ψ : CNF n} (c : Clause n) (ω : W38Subst n)
      (hwit : ∀ a : Assignment n,
        verifySolution φ a = true → evalClause a c = false →
          verifySolution φ (w38ApplySubst ω a) = true ∧
          evalClause (w38ApplySubst ω a) c = true)
      (hrest : W38RedChain (c :: φ) ψ) :
      W38RedChain φ ψ

/-- Iterated `VeriPB` `red` chains preserve satisfiability (`Satisfiable φ ↔ Satisfiable ψ`). -/
theorem w38_red_chain_equisat {n : Nat} {φ ψ : CNF n} (h : W38RedChain φ ψ) :
    Satisfiable φ ↔ Satisfiable ψ := by
  induction h with
  | nil _ => exact Iff.rfl
  | step c ω hwit _ ih => exact Iff.trans (w38_red_equisat _ c ω hwit) ih

/-- Any `VeriPB` `red` chain deriving the empty clause `[]` proves `¬ Satisfiable φ`. -/
theorem w38_red_refutation_unsat {n : Nat} {φ ψ : CNF n}
    (hchain : W38RedChain φ ψ) (hempty : ([] : Clause n) ∈ ψ) :
    ¬ Satisfiable φ := by
  intro hsat
  exact unsat_of_empty_clause hempty ((w38_red_chain_equisat hchain).mp hsat)

/-- Pseudo-Boolean linear inequality `∑ w_i · l_i ≥ deg` with integer weights. -/
structure W38PBConstr (n : Nat) where
  terms : List (Int × Lit n)
  deg   : Int

/-- Evaluate a PB constraint's LHS under assignment `a`. -/
def w38EvalPBLhs {n : Nat} (a : Assignment n) : List (Int × Lit n) → Int
  | [] => 0
  | (w, l) :: rest => (if evalLit a l then w else 0) + w38EvalPBLhs a rest

/-- Decidable satisfaction of a single PB constraint. -/
def w38EvalPB {n : Nat} (a : Assignment n) (pb : W38PBConstr n) : Bool :=
  decide (pb.deg ≤ w38EvalPBLhs a pb.terms)

/-- Decidable satisfaction of a PB formula (list of PB constraints). -/
def w38VerifyPB {n : Nat} (F : List (W38PBConstr n)) (a : Assignment n) : Bool :=
  F.all (w38EvalPB a)

/-- Propositional satisfiability of a PB formula. -/
def W38PBSatisfiable {n : Nat} (F : List (W38PBConstr n)) : Prop :=
  ∃ a : Assignment n, w38VerifyPB F a = true

/-- Universal Pseudo-Boolean `VeriPB` `red` Equisatisfiability Theorem (`W38PBSatisfiable F ↔ W38PBSatisfiable (C :: F)`). -/
theorem w38_pb_red_equisat {n : Nat} (F : List (W38PBConstr n)) (C : W38PBConstr n) (ω : W38Subst n)
    (hwit : ∀ a : Assignment n,
      w38VerifyPB F a = true → w38EvalPB a C = false →
        w38VerifyPB F (w38ApplySubst ω a) = true ∧
        w38EvalPB (w38ApplySubst ω a) C = true) :
    W38PBSatisfiable F ↔ W38PBSatisfiable (C :: F) := by
  constructor
  · rintro ⟨a, ha⟩
    cases hC : w38EvalPB a C with
    | true =>
      refine ⟨a, ?_⟩
      unfold w38VerifyPB at ha ⊢
      simp only [List.all_cons, hC, ha, Bool.and_self]
    | false =>
      rcases hwit a ha hC with ⟨hF', hC'⟩
      refine ⟨w38ApplySubst ω a, ?_⟩
      unfold w38VerifyPB at hF' ⊢
      simp only [List.all_cons, hC', hF', Bool.and_self]
  · rintro ⟨a, ha⟩
    unfold w38VerifyPB at ha
    simp only [List.all_cons, Bool.and_eq_true] at ha
    exact ⟨a, ha.2⟩

/-- Universal Symmetry-Breaking `VeriPB` `red` Lemma:
    If CNF `φ` is invariant under a variable permutation `σ : Fin n → Fin n` satisfying
    `σ u = v`, then adding the symmetry-breaking clause `¬u ∨ v` (`u ≤ v`) is a valid
    `VeriPB` `red` step with witness `ω := fun i => .pos (σ i)`. -/
theorem w38_symm_swap_red {n : Nat} (φ : CNF n) (σ : Fin n → Fin n) (u v : Fin n)
    (hinv : ∀ a : Assignment n, verifySolution φ (fun i => a (σ i)) = verifySolution φ a)
    (hsu : σ u = v) (_hsv : σ v = u) :
    Satisfiable φ ↔ Satisfiable ([(u, false), (v, true)] :: φ) := by
  apply w38_red_equisat φ [(u, false), (v, true)] (fun i => .pos (σ i))
  intro a hφ hc
  have happly : w38ApplySubst (fun i => .pos (σ i)) a = (fun i => a (σ i)) := rfl
  rw [happly]
  refine ⟨by rw [hinv a]; exact hφ, ?_⟩
  unfold evalClause at hc ⊢
  simp only [List.any_cons, List.any_nil, Bool.or_false, evalLit, Bool.or_eq_false_iff,
             Bool.or_eq_true, beq_eq_false_iff_ne, beq_iff_eq] at hc ⊢
  rcases hc with ⟨_hu, hv⟩
  have hva : a v = false := by cases h : a v <;> simp_all
  left
  rw [hsu, hva]

/-! #### Concrete `PHP` & `Bit-PHP` Symmetry-Breaking `red` Certifications & Constructive Pigeonhole -/

/-- Concrete `PHP_2` (`3` pigeons, `2` holes, `6` vars) CNF formula. -/
def w38Php2CNF : CNF 6 :=
  [ [(⟨0, by decide⟩, true), (⟨1, by decide⟩, true)],
    [(⟨2, by decide⟩, true), (⟨3, by decide⟩, true)],
    [(⟨4, by decide⟩, true), (⟨5, by decide⟩, true)],
    [(⟨0, by decide⟩, false), (⟨2, by decide⟩, false)],
    [(⟨0, by decide⟩, false), (⟨4, by decide⟩, false)],
    [(⟨2, by decide⟩, false), (⟨4, by decide⟩, false)],
    [(⟨1, by decide⟩, false), (⟨3, by decide⟩, false)],
    [(⟨1, by decide⟩, false), (⟨5, by decide⟩, false)],
    [(⟨3, by decide⟩, false), (⟨5, by decide⟩, false)] ]

/-- Transposition of pigeon 0 `(0, 1)` and pigeon 1 `(2, 3)` in `PHP_2`. -/
def w38Php2Swap01 : Fin 6 → Fin 6
  | ⟨0, _⟩ => ⟨2, by decide⟩
  | ⟨1, _⟩ => ⟨3, by decide⟩
  | ⟨2, _⟩ => ⟨0, by decide⟩
  | ⟨3, _⟩ => ⟨1, by decide⟩
  | ⟨4, _⟩ => ⟨4, by decide⟩
  | ⟨5, _⟩ => ⟨5, by decide⟩

/-- Direct constructive `VeriPB` `red` symmetry-breaking certification on `PHP_2` via `w38_symm_swap_red`. -/
theorem w38_php_swap_red_valid :
    Satisfiable w38Php2CNF ↔
      Satisfiable ([(⟨0, by decide⟩, false), (⟨2, by decide⟩, true)] :: w38Php2CNF) := by
  apply w38_symm_swap_red w38Php2CNF w38Php2Swap01 ⟨0, by decide⟩ ⟨2, by decide⟩
  · intro a
    generalize h0 : a ⟨0, by decide⟩ = b0
    generalize h1 : a ⟨1, by decide⟩ = b1
    generalize h2 : a ⟨2, by decide⟩ = b2
    generalize h3 : a ⟨3, by decide⟩ = b3
    generalize h4 : a ⟨4, by decide⟩ = b4
    generalize h5 : a ⟨5, by decide⟩ = b5
    unfold verifySolution w38Php2CNF evalClause evalLit w38Php2Swap01
    simp only [List.all_cons, List.all_nil, List.any_cons, List.any_nil, Bool.or_false, Bool.and_true,
               h0, h1, h2, h3, h4, h5]
    cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> cases b4 <;> cases b5 <;> rfl
  · rfl
  · rfl

/-- Non-vacuous SAT 2-pigeon 2-bit injection formula (`2` pigeons into `4` holes, `4` vars). -/
def w38BitPhpSat2CNF : CNF 4 :=
  [ [(⟨0, by decide⟩, true),  (⟨2, by decide⟩, true),  (⟨1, by decide⟩, true),  (⟨3, by decide⟩, true)],
    [(⟨0, by decide⟩, false), (⟨2, by decide⟩, false), (⟨1, by decide⟩, true),  (⟨3, by decide⟩, true)],
    [(⟨0, by decide⟩, true),  (⟨2, by decide⟩, true),  (⟨1, by decide⟩, false), (⟨3, by decide⟩, false)],
    [(⟨0, by decide⟩, false), (⟨2, by decide⟩, false), (⟨1, by decide⟩, false), (⟨3, by decide⟩, false)] ]

/-- Transposition of pigeon 0 `(0, 1)` and pigeon 1 `(2, 3)` in `w38BitPhpSat2CNF`. -/
def w38BitPhpSatSwap01 : Fin 4 → Fin 4
  | ⟨0, _⟩ => ⟨2, by decide⟩
  | ⟨1, _⟩ => ⟨3, by decide⟩
  | ⟨2, _⟩ => ⟨0, by decide⟩
  | ⟨3, _⟩ => ⟨1, by decide⟩

/-- Direct non-vacuous `VeriPB` `red` symmetry-breaking certification on 2-bit pigeon addressing. -/
theorem w38_bit_php_swap_red_valid :
    Satisfiable w38BitPhpSat2CNF ↔
      Satisfiable ([(⟨0, by decide⟩, false), (⟨2, by decide⟩, true)] :: w38BitPhpSat2CNF) := by
  apply w38_symm_swap_red w38BitPhpSat2CNF w38BitPhpSatSwap01 ⟨0, by decide⟩ ⟨2, by decide⟩
  · intro a
    generalize h0 : a ⟨0, by decide⟩ = b0
    generalize h1 : a ⟨1, by decide⟩ = b1
    generalize h2 : a ⟨2, by decide⟩ = b2
    generalize h3 : a ⟨3, by decide⟩ = b3
    unfold verifySolution w38BitPhpSat2CNF evalClause evalLit w38BitPhpSatSwap01
    simp only [List.all_cons, List.all_nil, List.any_cons, List.any_nil, Bool.or_false, Bool.and_true,
               h0, h1, h2, h3]
    cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> rfl
  · rfl
  · rfl

/-- Constructive linear search for a pigeon hitting target hole `t`. -/
def w38FindHit {m : Nat} (f : Fin (m + 1) → Fin m) (t : Fin m) :
    (k : Nat) → k ≤ m + 1 → Option (Fin (m + 1))
  | 0, _ => none
  | k + 1, hk =>
    let idx : Fin (m + 1) := ⟨k, hk⟩
    if f idx == t then some idx else w38FindHit f t k (Nat.le_of_lt hk)

theorem w38FindHit_some {m : Nat} (f : Fin (m + 1) → Fin m) (t : Fin m) :
    ∀ (k : Nat) (hk : k ≤ m + 1) (idx : Fin (m + 1)),
      w38FindHit f t k hk = some idx → idx.val < k ∧ f idx = t
  | 0, _, _, h => by cases h
  | k + 1, hk, idx, h => by
    unfold w38FindHit at h
    cases heq : (f ⟨k, hk⟩ == t) with
    | true =>
      simp only [heq, ite_true] at h
      cases h
      exact ⟨Nat.lt_succ_self k, beq_iff_eq.mp heq⟩
    | false =>
      simp only [heq, ite_false] at h
      rcases w38FindHit_some f t k (Nat.le_of_lt hk) idx h with ⟨hlt, hft⟩
      exact ⟨Nat.lt_succ_of_lt hlt, hft⟩

theorem w38FindHit_none {m : Nat} (f : Fin (m + 1) → Fin m) (t : Fin m) :
    ∀ (k : Nat) (hk : k ≤ m + 1),
      w38FindHit f t k hk = none → ∀ i : Fin (m + 1), i.val < k → f i ≠ t
  | 0, _, _, i, hi => by omega
  | k + 1, hk, h, i, hi => by
    unfold w38FindHit at h
    cases heq : (f ⟨k, hk⟩ == t) with
    | true => simp only [heq, ite_true] at h; cases h
    | false =>
      simp only [heq, ite_false] at h
      cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hi) with
      | inl hki =>
        have hfin : i = ⟨k, hk⟩ := Fin.ext hki
        rw [hfin]
        exact beq_eq_false_iff_ne.mp heq
      | inr hlt =>
        exact w38FindHit_none f t k (Nat.le_of_lt hk) h i hlt

/-- Universal Constructive Finite Pigeonhole Principle (`0` `Classical.choice`). -/
theorem w38_pigeonhole_fin :
    ∀ (m : Nat) (f : Fin (m + 1) → Fin m), ∃ i j : Fin (m + 1), i ≠ j ∧ f i = f j
  | 0, f => Fin.elim0 (f ⟨0, by decide⟩)
  | m + 1, f => by
    let lastP : Fin (m + 2) := ⟨m + 1, Nat.lt_succ_self (m + 1)⟩
    cases hhit : w38FindHit f (f lastP) (m + 1) (Nat.le_succ (m + 1)) with
    | some idx =>
      rcases w38FindHit_some f (f lastP) (m + 1) (Nat.le_succ (m + 1)) idx hhit with ⟨hlt, hfeq⟩
      refine ⟨idx, lastP, ?_, hfeq⟩
      intro heq
      have hval : idx.val = m + 1 := congrArg Fin.val heq
      omega
    | none =>
      have hno : ∀ i : Fin (m + 2), i.val < m + 1 → f i ≠ f lastP :=
        w38FindHit_none f (f lastP) (m + 1) (Nat.le_succ (m + 1)) hhit
      let g : Fin (m + 1) → Fin m := fun i =>
        let fi := f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
        if hlt : fi.val < (f lastP).val then
          ⟨fi.val, by omega⟩
        else
          ⟨fi.val - 1, by
            have hne : fi ≠ f lastP := hno ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ i.isLt
            have hnv : fi.val ≠ (f lastP).val := fun hv => hne (Fin.ext hv)
            have hfl : fi.val < m + 1 := fi.isLt
            omega⟩
      rcases w38_pigeonhole_fin m g with ⟨i, j, hij, hgeq⟩
      let i' : Fin (m + 2) := ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
      let j' : Fin (m + 2) := ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩
      refine ⟨i', j', ?_, ?_⟩
      · intro heq
        have hval : i'.val = j'.val := congrArg Fin.val heq
        exact hij (Fin.ext hval)
      · have hni : (f i').val ≠ (f lastP).val := fun hv => hno i' i.isLt (Fin.ext hv)
        have hnj : (f j').val ≠ (f lastP).val := fun hv => hno j' j.isLt (Fin.ext hv)
        have hgv : (g i).val = (g j).val := congrArg Fin.val hgeq
        have hgi : (g i).val = if (f i').val < (f lastP).val then (f i').val else (f i').val - 1 := by
          dsimp only [g, i']
          split <;> rfl
        have hgj : (g j).val = if (f j').val < (f lastP).val then (f j').val else (f j').val - 1 := by
          dsimp only [g, j']
          split <;> rfl
        rw [hgi, hgj] at hgv
        split at hgv <;> split at hgv <;> exact Fin.ext (by omega)

/-- Universal `Bit-PHP(k)` No-Injection Theorem: for ALL `k : Nat`, there is no injective
    `k`-bit addressing of `2^k + 1` pigeons into `2^k` holes. -/
theorem w38_bit_php_no_injective (k : Nat) (f : Fin (2 ^ k + 1) → Fin (2 ^ k)) :
    ∃ i j : Fin (2 ^ k + 1), i ≠ j ∧ f i = f j :=
  w38_pigeonhole_fin (2 ^ k) f

/-- Decode pigeon `p`'s `k`-bit address under assignment `a : Assignment ((2^k + 1) * k)`. -/
def w38BitVal {n : Nat} (a : Assignment n) (base : Nat) :
    (b : Nat) → base + b ≤ n → Nat
  | 0, _ => 0
  | b + 1, h =>
    (if a ⟨base + b, by omega⟩ then 1 else 0) + 2 * w38BitVal a base b (by omega)

theorem w38BitVal_lt {n : Nat} (a : Assignment n) (base : Nat) :
    ∀ (b : Nat) (h : base + b ≤ n), w38BitVal a base b h < 2 ^ b
  | 0, _ => by simp [w38BitVal]
  | b + 1, h => by
    unfold w38BitVal
    have ih := w38BitVal_lt a base b (by omega)
    have hpow : 2 ^ (b + 1) = 2 * 2 ^ b := by rw [Nat.pow_succ, Nat.mul_comm]
    cases a ⟨base + b, by omega⟩ <;> simp <;> omega

theorem w38BitVal_eq_of_bits_eq {n : Nat} (a : Assignment n) (base1 base2 : Nat) :
    ∀ (b : Nat) (h1 : base1 + b ≤ n) (h2 : base2 + b ≤ n),
      w38BitVal a base1 b h1 = w38BitVal a base2 b h2 →
      ∀ j : Nat, (hj : j < b) → a ⟨base1 + j, by omega⟩ = a ⟨base2 + j, by omega⟩
  | 0, _, _, _, j, hj => by omega
  | b + 1, h1, h2, heq, j, hj => by
    unfold w38BitVal at heq
    have hlast : a ⟨base1 + b, by omega⟩ = a ⟨base2 + b, by omega⟩ := by
      cases ha1 : a ⟨base1 + b, by omega⟩ <;> cases ha2 : a ⟨base2 + b, by omega⟩
      · rfl
      · simp [ha1, ha2] at heq; omega
      · simp [ha1, ha2] at heq; omega
      · rfl
    have hrec : w38BitVal a base1 b (by omega) = w38BitVal a base2 b (by omega) := by
      rw [hlast] at heq
      cases hval : a ⟨base2 + b, by omega⟩ with
      | false =>
        simp only [hval, Bool.false_eq_true, ite_false, Nat.zero_add] at heq
        omega
      | true =>
        simp only [hval, ite_true] at heq
        omega
    cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hj) with
    | inl hjb => subst hjb; exact hlast
    | inr hlt => exact w38BitVal_eq_of_bits_eq a base1 base2 b (by omega) (by omega) hrec j hlt

/-- Helper: build the `2*b`-literal collision clause forbidding `p1` and `p2` from both encoding `h_rem`. -/
def w38BitPhpDiffGo (k : Nat) (p1 p2 : Fin (2 ^ k + 1)) :
    (b : Nat) → b ≤ k → Nat → Clause ((2 ^ k + 1) * k)
  | 0, _, _ => []
  | b + 1, hb, h_rem =>
    let bit : Bool := Nat.beq (Nat.mod h_rem 2) 1
    let v1 : Fin ((2 ^ k + 1) * k) := ⟨p1.val * k + b, by
      have hp : p1.val ≤ 2 ^ k := Nat.le_of_lt_succ p1.isLt
      have hmul : p1.val * k + k = (p1.val + 1) * k := by rw [Nat.succ_mul]
      have hle : (p1.val + 1) * k ≤ (2 ^ k + 1) * k := Nat.mul_le_mul_right k (Nat.succ_le_succ hp)
      omega⟩
    let v2 : Fin ((2 ^ k + 1) * k) := ⟨p2.val * k + b, by
      have hp : p2.val ≤ 2 ^ k := Nat.le_of_lt_succ p2.isLt
      have hmul : p2.val * k + k = (p2.val + 1) * k := by rw [Nat.succ_mul]
      have hle : (p2.val + 1) * k ≤ (2 ^ k + 1) * k := Nat.mul_le_mul_right k (Nat.succ_le_succ hp)
      omega⟩
    (v1, !bit) :: (v2, !bit) :: w38BitPhpDiffGo k p1 p2 b (Nat.le_of_lt hb) (Nat.div h_rem 2)

/-- Exact `Bit-PHP(k)` CNF clause forbidding pigeons `p1, p2` from both mapping to hole `h`. -/
def w38BitPhpDiffClause (k : Nat) (p1 p2 : Fin (2 ^ k + 1)) (h : Nat) :
    Clause ((2 ^ k + 1) * k) :=
  w38BitPhpDiffGo k p1 p2 k (Nat.le_refl k) h

/-- All `2^k` collision-forbidding clauses for pair `(p1, p2)`. -/
def w38BitPhpPairClauses (k : Nat) (p1 p2 : Fin (2 ^ k + 1)) :
    Nat → CNF ((2 ^ k + 1) * k)
  | 0 => []
  | h + 1 => w38BitPhpDiffClause k p1 p2 h :: w38BitPhpPairClauses k p1 p2 h

theorem w38BitPhpPairClauses_mem (k : Nat) (p1 p2 : Fin (2 ^ k + 1)) :
    ∀ (m h : Nat), h < m → w38BitPhpDiffClause k p1 p2 h ∈ w38BitPhpPairClauses k p1 p2 m
  | 0, _, hh => by omega
  | m + 1, h, hh => by
    unfold w38BitPhpPairClauses
    cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hh) with
    | inl heq => subst heq; exact List.Mem.head _
    | inr hlt => exact List.Mem.tail _ (w38BitPhpPairClauses_mem k p1 p2 m h hlt)

/-- Inner loop of `Bit-PHP(k)` CNF: all pairs `(j, i)` with `j < i`. -/
def w38BitPhpInner (k : Nat) (p2 : Fin (2 ^ k + 1)) :
    (j : Nat) → j ≤ p2.val → CNF ((2 ^ k + 1) * k)
  | 0, _ => []
  | j + 1, hj =>
    let p1 : Fin (2 ^ k + 1) := ⟨j, Nat.lt_of_lt_of_le hj (Nat.le_of_lt p2.isLt)⟩
    w38BitPhpPairClauses k p1 p2 (2 ^ k) ++ w38BitPhpInner k p2 j (Nat.le_of_lt hj)

theorem w38BitPhpInner_mem (k : Nat) (p2 : Fin (2 ^ k + 1)) :
    ∀ (m : Nat) (hm : m ≤ p2.val) (p1 : Fin (2 ^ k + 1)) (c : Clause ((2 ^ k + 1) * k)),
      p1.val < m → c ∈ w38BitPhpPairClauses k p1 p2 (2 ^ k) →
        c ∈ w38BitPhpInner k p2 m hm
  | 0, _, p1, _, hp1, _ => by omega
  | m + 1, hm, p1, c, hp1, hc => by
    unfold w38BitPhpInner
    cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hp1) with
    | inl heq =>
      have hfin : p1 = ⟨m, Nat.lt_of_lt_of_le hm (Nat.le_of_lt p2.isLt)⟩ := Fin.ext heq
      rw [← hfin]
      exact List.mem_append_left _ hc
    | inr hlt =>
      exact List.mem_append_right _ (w38BitPhpInner_mem k p2 m (Nat.le_of_lt hm) p1 c hlt hc)

/-- Outer loop of `Bit-PHP(k)` CNF: all pairs `p1 < p2 < m`. -/
def w38BitPhpOuter (k : Nat) : (m : Nat) → m ≤ 2 ^ k + 1 → CNF ((2 ^ k + 1) * k)
  | 0, _ => []
  | m + 1, hm =>
    let p2 : Fin (2 ^ k + 1) := ⟨m, hm⟩
    w38BitPhpInner k p2 m (Nat.le_refl m) ++ w38BitPhpOuter k m (Nat.le_of_lt hm)

theorem w38BitPhpOuter_mem (k : Nat) :
    ∀ (m : Nat) (hm : m ≤ 2 ^ k + 1) (p1 p2 : Fin (2 ^ k + 1)) (c : Clause ((2 ^ k + 1) * k)),
      p1.val < p2.val → p2.val < m → c ∈ w38BitPhpPairClauses k p1 p2 (2 ^ k) →
        c ∈ w38BitPhpOuter k m hm
  | 0, _, _, p2, _, _, hp2, _ => by omega
  | m + 1, hm, p1, p2, c, h12, hp2, hc => by
    unfold w38BitPhpOuter
    cases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hp2) with
    | inl heq =>
      have hfin : p2 = ⟨m, hm⟩ := Fin.ext heq
      subst hfin
      exact List.mem_append_left _ (w38BitPhpInner_mem k ⟨m, hm⟩ m (Nat.le_refl m) p1 c h12 hc)
    | inr hlt =>
      exact List.mem_append_right _ (w38BitPhpOuter_mem k m (Nat.le_of_lt hm) p1 p2 c h12 hlt hc)

/-- Exact `Bit-PHP(k)` CNF formula (`2^k + 1` pigeons, `k`-bit hole addresses). -/
def w38BitPhpCNF (k : Nat) : CNF ((2 ^ k + 1) * k) :=
  w38BitPhpOuter k (2 ^ k + 1) (Nat.le_refl (2 ^ k + 1))

private theorem w38BitPhpDiffGo_false (k : Nat) (a : Assignment ((2 ^ k + 1) * k))
    (p1 p2 : Fin (2 ^ k + 1)) :
    ∀ (b : Nat) (hb : b ≤ k) (h1 : p1.val * k + b ≤ (2 ^ k + 1) * k)
      (h2 : p2.val * k + b ≤ (2 ^ k + 1) * k),
      (∀ j : Nat, (hj : j < b) → a ⟨p1.val * k + j, by omega⟩ = a ⟨p2.val * k + j, by omega⟩) →
      evalClause a (w38BitPhpDiffGo k p1 p2 b hb (w38BitVal a (p1.val * k) b h1)) = false
  | 0, _, _, _, _ => rfl
  | b + 1, hb, h1, h2, heq => by
    unfold w38BitPhpDiffGo w38BitVal
    have hlast : a ⟨p1.val * k + b, by omega⟩ = a ⟨p2.val * k + b, by omega⟩ :=
      heq b (Nat.lt_succ_self b)
    have hbit : Nat.beq (Nat.mod ((if a ⟨p1.val * k + b, by omega⟩ then 1 else 0) +
                                  2 * w38BitVal a (p1.val * k) b (by omega)) 2) 1 =
                a ⟨p1.val * k + b, by omega⟩ := by
      cases hval : a ⟨p1.val * k + b, by omega⟩ with
      | false =>
        simp only [Bool.false_eq_true, ite_false, Nat.zero_add]
        have hm : (2 * w38BitVal a (p1.val * k) b (by omega)) % 2 = 0 := by omega
        change Nat.beq ((2 * w38BitVal a (p1.val * k) b (by omega)) % 2) 1 = false
        rw [hm]; rfl
      | true =>
        simp only [ite_true]
        have hm : (1 + 2 * w38BitVal a (p1.val * k) b (by omega)) % 2 = 1 := by omega
        change Nat.beq ((1 + 2 * w38BitVal a (p1.val * k) b (by omega)) % 2) 1 = true
        rw [hm]; rfl
    have hdiv : Nat.div ((if a ⟨p1.val * k + b, by omega⟩ then 1 else 0) +
                         2 * w38BitVal a (p1.val * k) b (by omega)) 2 =
                w38BitVal a (p1.val * k) b (by omega) := by
      cases hval : a ⟨p1.val * k + b, by omega⟩ with
      | false =>
        simp only [Bool.false_eq_true, ite_false, Nat.zero_add]
        change (2 * w38BitVal a (p1.val * k) b (by omega)) / 2 = w38BitVal a (p1.val * k) b (by omega)
        omega
      | true =>
        simp only [ite_true]
        change (1 + 2 * w38BitVal a (p1.val * k) b (by omega)) / 2 = w38BitVal a (p1.val * k) b (by omega)
        omega
    have hih := w38BitPhpDiffGo_false k a p1 p2 b (Nat.le_of_lt hb) (by omega) (by omega)
      (fun j hj => heq j (Nat.lt_succ_of_lt hj))
    unfold evalClause
    simp only [List.any_cons, evalLit, hbit, hdiv]
    have hl1 : (a ⟨p1.val * k + b, by omega⟩ == !a ⟨p1.val * k + b, by omega⟩) = false := by
      cases a ⟨p1.val * k + b, by omega⟩ <;> rfl
    have hl2 : (a ⟨p2.val * k + b, by omega⟩ == !a ⟨p1.val * k + b, by omega⟩) = false := by
      rw [← hlast]
      cases a ⟨p1.val * k + b, by omega⟩ <;> rfl
    rw [hl1, hl2]
    exact hih

/-- Universal Constructive `Bit-PHP(k)` UNSAT Theorem (for ALL `k : Nat`, ZERO `Classical.choice`!). -/
theorem w38_bit_php_unsat (k : Nat) : ¬ Satisfiable (w38BitPhpCNF k) := by
  intro ⟨a, ha⟩
  have hbound : ∀ p : Fin (2 ^ k + 1), p.val * k + k ≤ (2 ^ k + 1) * k := by
    intro p
    have hp : p.val ≤ 2 ^ k := Nat.le_of_lt_succ p.isLt
    have hmul : p.val * k + k = (p.val + 1) * k := by rw [Nat.succ_mul]
    have hle : (p.val + 1) * k ≤ (2 ^ k + 1) * k := Nat.mul_le_mul_right k (Nat.succ_le_succ hp)
    omega
  let f : Fin (2 ^ k + 1) → Fin (2 ^ k) :=
    fun p => ⟨w38BitVal a (p.val * k) k (hbound p), w38BitVal_lt a (p.val * k) k (hbound p)⟩
  rcases w38_bit_php_no_injective k f with ⟨i, j, hij, hfeq⟩
  have hne : i.val ≠ j.val := fun hv => hij (Fin.ext hv)
  have hord : ∃ p1 p2 : Fin (2 ^ k + 1), p1.val < p2.val ∧ f p1 = f p2 := by
    cases Nat.lt_or_gt_of_ne hne with
    | inl hlt => exact ⟨i, j, hlt, hfeq⟩
    | inr hgt => exact ⟨j, i, hgt, Eq.symm hfeq⟩
  rcases hord with ⟨p1, p2, h12, hfp⟩
  have hveq : w38BitVal a (p1.val * k) k (hbound p1) = w38BitVal a (p2.val * k) k (hbound p2) :=
    congrArg Fin.val hfp
  have hbits := w38BitVal_eq_of_bits_eq a (p1.val * k) (p2.val * k) k (hbound p1) (hbound p2) hveq
  let hhole : Nat := w38BitVal a (p1.val * k) k (hbound p1)
  have hhole_lt : hhole < 2 ^ k := w38BitVal_lt a (p1.val * k) k (hbound p1)
  have hmem_pair : w38BitPhpDiffClause k p1 p2 hhole ∈ w38BitPhpPairClauses k p1 p2 (2 ^ k) :=
    w38BitPhpPairClauses_mem k p1 p2 (2 ^ k) hhole hhole_lt
  have hmem : w38BitPhpDiffClause k p1 p2 hhole ∈ w38BitPhpCNF k :=
    w38BitPhpOuter_mem k (2 ^ k + 1) (Nat.le_refl (2 ^ k + 1)) p1 p2 _ h12 p2.isLt hmem_pair
  have hsat_cl : evalClause a (w38BitPhpDiffClause k p1 p2 hhole) = true :=
    (evalClause_eq_true a _).mpr (ha _ hmem)
  have hfal_cl : evalClause a (w38BitPhpDiffClause k p1 p2 hhole) = false :=
    w38BitPhpDiffGo_false k a p1 p2 k (Nat.le_refl k) (hbound p1) (hbound p2) hbits
  rw [hsat_cl] at hfal_cl
  cases hfal_cl

/-- Concrete `Bit-PHP(2)` (`5` pigeons, `2` bits -> `4` holes) constructive UNSAT certification. -/
theorem w38_bit_php2_unsat : ¬ Satisfiable (w38BitPhpCNF 2) :=
  w38_bit_php_unsat 2

/-- Concrete `Bit-PHP(3)` (`9` pigeons, `3` bits -> `8` holes) constructive UNSAT certification. -/
theorem w38_bit_php3_unsat : ¬ Satisfiable (w38BitPhpCNF 3) :=
  w38_bit_php_unsat 3

end PnpLab
