---
id: vp-vnp-statement-audit
title: "TCB Statement-Fidelity Audit: Anthropic's vp-vnp/Statement.lean (Nov 2026)"
category: research
area: cs06-eth-lean-frontier
status: disputed
updated: "2026-11-24"
sources:
  - anthropic-vp-vnp-2026
  - openai-vp-vnp-2026
disputed_by: "pending-human-mathematician-verification-2026"
---

# TCB Statement-Fidelity Audit: Anthropic's `vp-vnp/Statement.lean` (Nov 2026)

- **Audit Date:** November 24, 2026
- **Target Artifacts Inspected Directly:**
  - `anthropics/formal-math/vp-vnp/Statement.lean` (98 lines, 76 LOC, commit `918c8e2`)
  - `anthropics/formal-math/vp-vnp/Challenge.lean` (33 lines, 23 LOC)
  - `anthropics/formal-math/vp-vnp/README.md` (29 lines) & Hexagon preprint `hexagon:2611.00954v1`
- **Scientific Status:** **Disputed / Pending Human Mathematician Verification** — Lean 4 + independent `nanoda` kernel (via Comparator) check the 73k-line proof against `Challenge.lean`, and **our line-by-line audit of `Statement.lean` found NO fatal definition loopholes**; however, 4 subtle technical caveats, 1 unformalized paper corollary, and full human review of `Appendix Q` + the 70-page proof remain open.

---

## 1. The Three-Layer Formal Verification Trust Boundary

Applying our [Lean 4 TCB Audit Checklist](../../lean/ANALYSIS.md), machine checking separates cleanly into three layers — and **only the first two are automated**:

| Layer | Question Answered | Tool / Process | Status as of Nov 24, 2026 |
| :--- | :--- | :--- | :--- |
| **Layer 1: Kernel Soundness** | Do the 324 Lean files (~73k lines) derive `Solution.lean` using only standard axioms (`propext`, `Classical.choice`, `Quot.sound`)? | `lake build` + `PrintAxioms.lean` + independent `nanoda` kernel (`comparator-check.sh`) | **PASS** (Anthropic CI + independent community rebuilds reported Nov 24). |
| **Layer 2: Statement Matching** | Do the proved theorems in `Solution.lean` match the exact types in `Challenge.lean` (with `sorry` isolated strictly to `Challenge.lean`)? | Comparator (`comparator-check.sh`) checking `Challenge.lean` against `Solution.lean` | **PASS** (all 5 challenge theorems match `Statement.lean`). |
| **Layer 3: Statement Fidelity & Human Review** | Does the 98-line `Statement.lean` faithfully encode Valiant's 1979 $\mathbf{VP}$, $\overline{\mathbf{VP}}$, and $\mathbf{VNP}$ without hidden loopholes, and does `paper.pdf` match Lean (`Appendix Q`)? | **Human complexity theorists & Lean experts** | **PENDING** (Anthropic README: *"no human mathematician has checked the proof"*). |

---

## 2. Line-by-Line TCB Audit of All 11 Definitions in `Statement.lean`

`Statement.lean` imports **only `Mathlib`** (`import Mathlib`, `open MvPolynomial`, `universe u`). Below is our direct audit of every single definition in `namespace Statement`.

### 2.1 `Computes` — Arithmetic Circuit Model (Lines 20–24)

```lean
def Computes {R : Type u} {V : Type} [CommSemiring R] (f : MvPolynomial V R) (s : ℕ) : Prop :=
  ∃ l : ℕ → MvPolynomial V R,
    (∀ k < s, (∃ v : V, l k = X v) ∨ (∃ a : R, l k = C a) ∨
      (∃ i < k, ∃ j < k, l k = l i + l j) ∨ (∃ i < k, ∃ j < k, l k = l i * l j)) ∧
    ∃ k < s, l k = f
```

| Loophole Check | Findings from Exact Lean Code | Verdict |
| :--- | :--- | :--- |
| **Unrestricted depth?** | **Yes.** Straight-line program DAG of arbitrary depth (`i < k`, `j < k`, allowing gate reuse and squaring `i = j`). No hidden depth, multilinearity, or homogeneity restriction. | **PASS** |
| **Arbitrary field constants?** | **Yes.** `∃ a : R, l k = C a` permits any scalar in `R` (including `-1`, so subtraction costs 2 gates). Each variable and constant counts as 1 gate. | **PASS** |
| **Fan-in restriction?** | **Fan-in 2** (`l i + l j`, `l i * l j`). Standard for Valiant circuits; simulating unbounded fan-in gates of arity $\le s$ blows up size by at most $s \mapsto s^2$, which is completely absorbed by any super-polynomial bound. | **PASS** |
| **Division gates?** | Absent (`CommSemiring` has `+` and `*` only). Matches textbook Valiant $\mathbf{VP}$ (and Strassen 1973 eliminates division with polynomial blowup over infinite fields). | **STANDARD** |
| **Edge case `s = 0`?** | `∃ k < 0` is `False`, so every polynomial needs $\ge 1$ gate. Since `Computes f s` means *"at most `s` gates"*, `MainTheorem` proving `Computes f s → Beyond c m s` genuinely bounds the minimum circuit size from below. | **PASS** |

### 2.2 `perm` & `hc` — Target Polynomials (Lines 27–33)

```lean
noncomputable def perm (F : Type u) [CommSemiring F] (m : ℕ) : MvPolynomial (Fin m × Fin m) F :=
  ∑ σ : Equiv.Perm (Fin m), ∏ i, X (σ i, i)

open Classical in
noncomputable def hc (F : Type u) [CommSemiring F] (m : ℕ) : MvPolynomial (Fin m × Fin m) F :=
  ∑ σ : Equiv.Perm (Fin m) with σ.IsCycleOn Set.univ, ∏ i, X (i, σ i)
```

- **`perm F m`:** Sums $\prod_{i \in \mathrm{Fin}\,m} X_{\sigma(i), i}$ over all $\sigma \in S_m$. By the bijection $\sigma \mapsto \sigma^{-1}$, this equals the standard matrix permanent $\sum_\sigma \prod_i X_{i, \sigma(i)}$. **PASS.**
- **`hc F m`:** Sums $\prod_{i \in \mathrm{Fin}\,m} X_{i, \sigma(i)}$ over all permutations $\sigma \in S_m$ satisfying `σ.IsCycleOn Set.univ` — i.e., permutations whose single orbit covers all $m$ vertices (the $(m-1)!$ directed Hamiltonian cycles of $K_m$ for $m \ge 2$).
  - *Audit Note:* Why include `hc` alongside `perm`? Over characteristic $2$, $-1 = +1$, so $\mathrm{perm} = \det \in \mathbf{VP}$! Using `hc` allows the theorem to hold over **every field** (including $\mathbb{F}_2$ and $\overline{\mathbb{F}}_2$), while restricting `perm` to `p ≠ 2`.
  - *Mathlib Verification Point:* Confirm against the pinned Mathlib version that `Equiv.Perm.IsCycleOn Set.univ` has no edge-case surprises for $m \ge 2$ (for $m \ge 2$, `Set.univ` is a single orbit iff $\sigma$ is a single $m$-cycle; degenerate $m \in \{0, 1\}$ are excluded by `m ≥ m₀`). **PASS (standard).**

### 2.3 `Beyond`, `MainTheorem` & `Challenge.lean` Instantiation (Lines 36–43)

```lean
def Beyond (c : ℝ) (m s : ℕ) : Prop := (m : ℝ) ^ (c * Real.logb 2 m ^ (1 / 3 : ℝ)) < s

def MainTheorem : Prop :=
  ∃ c : ℝ, 0 < c ∧ ∀ p : ℕ, ∃ m₀ : ℕ, ∀ (F : Type u) [Field F] [CharP F p], ∀ m ≥ m₀, ∀ s : ℕ,
    (Computes (hc F m) s → Beyond c m s) ∧ (p ≠ 2 → Computes (perm F m) s → Beyond c m s)
```

- **Asymptotic Growth:** $m^{c (\log_2 m)^{1/3}} = 2^{c (\log_2 m)^{4/3}}$ is strictly super-polynomial (quasipolynomial) in both $m$ and the number of variables $N = m^2$.
- **Quantifier Structure Audit:**
  - `c > 0` is an **absolute constant** independent of characteristic $p$ and field $F$.
  - `m₀` depends on the characteristic `p : ℕ` (where `CharP F 0` captures all characteristic-$0$ fields $\mathbb{Q}, \mathbb{R}, \mathbb{C}$, etc.), and is uniform across all fields `F` of characteristic `p`.
  - **Universe Hygiene Check:** `F : Type u` is universe-polymorphic, while `V : Type` in `Computes` is `Type 0` (matching `Fin m × Fin m : Type 0`). Furthermore, `Challenge.lean` explicitly instantiates `theorem permanent_over_real` for `perm ℝ m`, eliminating any risk of universe-level vacuity. **PASS.**

### 2.4 `Approximates` & `MainTheoremApprox` — Border Complexity (Lines 51–60)

```lean
def Approximates {F : Type u} {V : Type} [Field F] (f : MvPolynomial V F) (s : ℕ) : Prop :=
  ∃ q : MvPolynomial V (LaurentSeries F), Computes q s ∧
    ∀ (d : V →₀ ℕ) (i : ℤ), i ≤ 0 → (coeff d q).coeff i = if i = 0 then coeff d f else 0
```

- **How It Works:** A size-$s$ arithmetic circuit over the formal Laurent series field `LaurentSeries F` ($F((\varepsilon))$) computes $q(x, \varepsilon)$ such that every monomial coefficient $c_d(\varepsilon)$ has zero negative powers of $\varepsilon$ (`i < 0 → 0`) and constant term (`i = 0`) equal to `coeff d f` — i.e., $q(x, \varepsilon) = f(x) + \varepsilon \cdot g(x, \varepsilon)$ with $g \in F[[\varepsilon]][x]$.
- **Border Complexity Fidelity Audit:**
  - Over algebraically closed fields (like $\mathbb{C}$), algebraic border complexity via $F((\varepsilon))$ coincides with the **Zariski / Euclidean topological closure** of size-$s$ circuits (Alder 1984; Bürgisser 2004).
  - Over arbitrary (including finite or non-algebraically closed) fields, formal Laurent-series approximation is the **standard algebraic definition of border complexity** (and is strictly *more generous* to circuits than rational functions $F(\varepsilon)$ because arbitrary formal power/Laurent series constants are allowed!).
  - **Subtlety Checked (Base Field vs. Extension Field):** `Approximates` uses `LaurentSeries F` rather than `LaurentSeries (AlgebraicClosure F)`. Does this weaken `MainTheoremApprox`? **No** — because `MainTheoremApprox` holds for *every* field `F` of characteristic `p`, instantiating `F := AlgebraicClosure K` immediately rules out border circuits using constants from $\overline{K}((\varepsilon))$ as well! **PASS.**

### 2.5 `Family`, `VP`, `VPBar`, `VNP`, `Separation`, `SeparationClosure` (Lines 65–96)

```lean
structure Family (F : Type u) [CommSemiring F] where
  vars : ℕ → Type
  [fin : ∀ n, Fintype (vars n)]
  poly : ∀ n, MvPolynomial (vars n) F

def VP (F : Type u) [CommSemiring F] : Set (Family F) :=
  {f | ∃ a : ℕ, ∀ n, Fintype.card (f.vars n) ≤ n ^ a + a ∧
    (f.poly n).totalDegree ≤ n ^ a + a ∧ Computes (f.poly n) (n ^ a + a)}

def VPBar (F : Type u) [Field F] : Set (Family F) :=
  {f | ∃ a : ℕ, ∀ n, Fintype.card (f.vars n) ≤ n ^ a + a ∧
    (f.poly n).totalDegree ≤ n ^ a + a ∧ Approximates (f.poly n) (n ^ a + a)}

def VNP (F : Type u) [CommSemiring F] : Set (Family F) :=
  {f | ∃ (r : ℕ → ℕ) (g : ∀ n, MvPolynomial (f.vars n ⊕ Fin (r n)) F),
    ({ vars := fun n => f.vars n ⊕ Fin (r n), poly := g } : Family F) ∈ VP F ∧
    ∀ n, f.poly n = ∑ e : Fin (r n) → Bool,
      aeval (Sum.elim X fun i => if e i then 1 else 0) (g n)}

def Separation : Prop := ∀ (F : Type u) [Field F], VP F ⊂ VNP F
def SeparationClosure : Prop := ∀ (F : Type u) [Field F], ¬ VNP F ⊆ VPBar F
```

- **`VP` Audit:** Checks all three canonical Valiant conditions — polynomially many variables, polynomial total degree, and polynomial circuit size — using `n ^ a + a` (which cleanly avoids zero-at-$n=0$ artifacts while remaining strictly equivalent to $\mathrm{poly}(n)$). **PASS.**
- **`VPBar` Audit:** Crucially, the total-degree bound `(f.poly n).totalDegree ≤ n ^ a + a` is placed ONLY on the limit polynomial `f.poly n`, **not** on the approximating Laurent-series polynomial `q`! That avoids any artificial degree cap on the degenerating sequence (making `VPBar` maximally permissive and `SeparationClosure` strictly stronger). **PASS.**
- **`VNP` Audit (Does `VNP` enforce polynomial degree & witness length `r n`?):** **YES — cleverly by construction!** Requiring `{ vars := fun n => f.vars n ⊕ Fin (r n), poly := g } ∈ VP F` simultaneously forces:
  1. `card(f.vars n) + r n ≤ n^a + a` (so both the input variables and the Boolean summation variables `r n` are polynomially bounded),
  2. `(g n).totalDegree ≤ n^a + a` (which forces `(f.poly n).totalDegree ≤ n^a + a`, since substituting constants `0`/`1` never increases total degree), and
  3. `Computes (g n) (n^a + a)` (polynomial circuit size for `g n`).
  This matches Valiant's exact textbook definition of $\mathbf{VNP}_F$. **PASS.**
- **`Separation` & `SeparationClosure` Audit:** `VP F ⊂ VNP F` uses Mathlib's strict subset `SSubset` (`VP F ⊆ VNP F ∧ ¬ VNP F ⊆ VP F`), proving *both* the inclusion and strict separation over every field `F`, while `¬ VNP F ⊆ VPBar F` proves the stronger border separation. **PASS.**

---

## 3. Four Subtle Caveats & Non-Formalized Gaps Tracked as of Nov 24, 2026

Even though `Statement.lean` passes our definition-fidelity inspection with zero obvious loopholes, **four serious audit items remain open**:

1. **Unformalized GCT Headline Corollary ($\mathrm{perm} \notin \overline{\mathrm{Det}}$ over $\mathbb{C}$):**
   According to the preprint summary, the Mulmuley–Sohoni orbit-closure corollary (that $\mathrm{perm}$ cannot be approximated by polynomial-size affine determinants over $\mathbb{C}$) is **stated in `paper.pdf` but NOT formalized in `Statement.lean`**. (Mathematically, it follows from `MainTheoremApprox` + Berkowitz's $\det \in \mathbf{VP}$, which is standard — yet it sits outside the Lean TCB.)
2. **Ineffective Threshold $m_0(p)$ & Non-Constructivity (`Zorn's Lemma` / `Classical.choice`):**
   Anthropic's proof splits fields via a Strassen asymptotic-spectrum dichotomy into *"flat"* (handled via **Zorn's Lemma**, triggering a Nov 24 discussion on MathOverflow `#518140` about non-constructivity) and *"contracting"* (handled via diagonalization).
   - *Technical note:* Because `m₀` is existential and ineffective, the proof does not give an explicit matrix size where the bound kicks in, nor does it identify *which* branch (flat or contracting) holds for $\mathbb{R}$ or $\mathbb{C}$.
   - *Axiom hygiene note:* Using `Classical.choice` does *not* make the finite circuit lower bound "false for constructivists" in the sense of permitting a counterexample: for computable fields like $\mathbb{Q}$ or $\mathbb{F}_p$, an explicit polynomial-size circuit family for $\mathrm{perm}$ would directly contradict the ZFC theorem (Shoenfield absoluteness for arithmetic sentences).
3. **Unchecked Paper-to-Lean Diff (`Appendix Q` / Table 3):**
   Anthropic's README explicitly notes that `Appendix Q` of the 70-page `paper.pdf` documents where Lean statements differ from prose statements. Just as OpenAI's Oct 2026 ETH proof had a $(\log\log n)^2$ vs. $\log\log n$ gap ([Lean Analysis](../../lean/ANALYSIS.md)), **no human expert has yet audited `Appendix Q` or read the 70-page argument end-to-end**.
4. **Concurrent OpenAI Release (Nov 23–24, 2026) — Uninspected Statement Diff:**
   Hours after Anthropic's commit (Nov 23, 20:04 UTC), OpenAI committed its own claimed proof (Nov 24, 01:14 UTC; changelog asserting discovery on Nov 6): a 30-page manuscript + ~440,000 lines of Lean 4 across >1,000 files using a Euclidean wire-network tensor embedding + diagonalization (citing Claude's Oct 2026 ETH grid technique!).
   - *Epistemic Flag:* Secondary coverage as of Nov 24 conflicts on whether OpenAI's Lean formalization covers border complexity ($\overline{\mathbf{VP}}$) or only exact circuits. Because we have **not yet directly read OpenAI's Lean statement file**, its exact formal scope remains **unverified** in our lab.

---

## 4. Expert & Community Pulse (Nov 24, 2026)

- **Lance Fortnow** (*Computational Complexity* blog, Nov 24, 2026): Called Anthropic's drop *"for now, the most important computational complexity result of the year"*, noted that its Strassen asymptotic-spectrum split bypasses GCT's algebraic geometry/representation theory entirely, and cautioned that $\mathbf{VP} \neq \mathbf{VNP}$ leaves Boolean $\mathbf{P}$ vs. $\mathbf{NP}$ *"far out of reach for man or machine"* (citing the [Schwartz–Zippel PIT chasm](p-vs-np-barriers-rubric.md)).
- **Gil Kalai** (Nov 24, 2026): Highlighted Fortnow's technical assessment alongside 2026's wave of AI-assisted formal math drops (ETH, Riemann, $\mathbf{VP} \neq \mathbf{VNP}$).
- **Independent Kernel Rebuilds (Nov 24, 2026):** Third-party checks (e.g., Carlos Toledo and community `Statement.lean` check repos) reported clean re-verification across Lean 4 and independent proof checkers (`nanoda`), shifting the bottleneck entirely to **human algebraic-complexity peer review** of the 70-page paper and `Appendix Q`.

---

## 5. Summary Audit Scorecard for `Statement.lean`

| Definition / Target | Textbook Match? | Loophole Found? | Caveat / Action Needed |
| :--- | :---: | :---: | :--- |
| `Computes` | Yes | No | Fan-in 2, unrestricted depth, arbitrary constants, division-free (standard Valiant). |
| `perm` | Yes | No | Exact $m \times m$ permanent (`p ≠ 2` guard properly applied). |
| `hc` | Yes | No | Double-check Mathlib `IsCycleOn Set.univ` edge cases ($m \ge 2$). |
| `Beyond` / `MainTheorem` | Yes | No | Quasipolynomial $m^{c(\log_2 m)^{1/3}}$; `m₀(p)` is ineffective. |
| `Approximates` / `MainTheoremApprox` | Yes | No | Formal `LaurentSeries F` border complexity; universe-polymorphic over all fields. |
| `Family` / `VP` / `VPBar` | Yes | No | `VPBar` does not cap degree of approximating `q` (stronger bound). |
| `VNP` | Yes | No | `g ∈ VP F` automatically bounds both `r n` and `(f.poly n).totalDegree`. |
| `Separation` / `SeparationClosure` | Yes | No | Strict subset `VP ⊂ VNP` and `¬ VNP ⊆ VPBar` over every field. |
| **Overall Claim Status** | **High Statement Fidelity** | **0 Found** | **Remains `disputed` until human review of `paper.pdf` + `Appendix Q` completes.** |

## Related Pages
- [VP ≠ VNP (Nov 2026 Anthropic & OpenAI Claims)](vp-vs-vnp-2026-analysis.md)
- [The Three Classical P ≠ NP Barriers, Randomness & the Algebraic VP ≠ VNP Interface](p-vs-np-barriers-rubric.md)
- [CS-06: ETH Refutation & Lean 4 Verification Frontier](../case-studies/cs06-eth-lean-frontier.md)
- [Lean 4 Code Analysis & TCB Checklist](../../lean/ANALYSIS.md)
- [P vs. NP Complexity Map](../overview/p-vs-np-map.md)
