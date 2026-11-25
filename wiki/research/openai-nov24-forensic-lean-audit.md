---
id: openai-nov24-forensic-lean-audit
title: "Path #2 Forensic Audit: Verbatim Line-by-Line TCB Audit of OpenAI's Nov 24, 2026 Lean 4 Releases (Families 379 & 380)"
category: research
area: cs06-eth-lean-frontier
status: disputed
created: 2026-11-25
updated: 2026-11-25
sources:
  - openai-omega-nine-fourths-2026
  - openai-asymptotic-spectrum-geometry-2026
  - openai-family379-vp-sunflowers-2026
  - openai-family380-lp-hirsch-2026
  - anthropic-vp-vnp-2026
---

# Path #2 Forensic Audit: OpenAI's Nov 24, 2026 Lean 4 Releases (Families 379 & 380)

> **Mission (Level-2 Verification Novelty):** In late November 2026, AI labs are releasing hundreds of thousands of lines of Lean 4 code faster than human mathematicians can review them. Rather than accepting press headlines or dismissing Lean proofs blindly, we performed a **verbatim primary-source TCB audit** of **five** unreviewed November 24, 2026 `openai/math` Lean Comparator statements (`MatrixExponent.lean`, `SquareRankModel.lean`, `VPVNP.lean` + `Separation.lean`, `FixedBase.lean`, `LinearProgramming.lean`, and `Hirsch.lean`) and backed it with reproducible finite-field checks in [`scripts/audit_openai_math_claims.py`](../../scripts/audit_openai_math_claims.py).

---

## 1. Master Prose-vs.-Lean Delta Scorecard (Verbatim Primary-Source Audit)

| Nov 24 Manuscript | Audited Lean Files | Def. Loopholes | What Lean *Actually* Proves | Exact Prose-vs.-Lean Scope Delta Caught |
| :--- | :--- | :---: | :--- | :--- |
| **$\omega = 9/4$ Matrix Multiplication** (Family 379) | `MatrixExponent.lean`, `SquareRankModel.lean`, `ExactExponent.lean` | **0** | Asymptotic `formalOmega F 1 1 1 = 9/4`, `formalAlpha F = 1/2`, exact rectangular formula for **division-free** formal `MvPolynomial` straight-line DAGs (total `add+sub+mul` cost); separate `DivisionExponent.lean` (`docs/379.md`) proves division preserves the asymptotic square exponent. | Paper's concrete finite-$n$ arithmetic circuit lower bound $\lceil n^{9/4}/2 \rceil$ with **division gates** and **free additions** is **NOT** in the Comparator statement. Over $\mathbb{F}_2$, formal polynomial identity strictly forbids Frobenius collapse ($x^2 = x$). |
| **Hamiltonian Cycle & Permanent Lower Bounds** (Family 379) | `VPVNP.lean`, `Separation.lean` | **0** | Exact `VP ≠ VNP` over every field (`Fin n × Bool` family) + eventual `m ^ C` exact circuit lower bounds for HC (all char) & Permanent ($\text{char} \ne 2$). | Paper's headline **quantitative** rate $\exp(c(\log N)^2/(\log\log N)^2)$ AND **approximate/border circuits (`VPBar`)** are **NOT formalized** in `Separation.lean`! (By contrast, Anthropic's Nov 23 `Statement.lean` *did* formalize `VPBar` + explicit $m^{c(\log m)^{1/3}}$.) |
| **Fixed-Petal Sunflowers** (Family 379) | `FixedBase.lean`, `lean/docs/379.md` | **0** | Universe-polymorphic (`Type u`) existential fixed-base Erdős–Rado conjecture (`∃ C_r ≥ 1` for exact $k$-uniform families via `Classical.choose` on `SiteTensor`). | Quantitative base $\log B_r = O((\log r)^4 (\log\log(2r))^{5/2})$ and `≤ k`-element set families remain **unformalized**. |
| **Strongly Polynomial LP** (Family 380, Smale's 9th) | `LinearProgramming.lean`, `lean/docs/380.md` | **0** | **Genuinely clean elementary rational RAM** (`add/sub/mul/div`, zero cheat ops, `scalarBound` bit-length poly-bounded at every trace step, sparse Carathéodory Farkas certificates, exact primal-dual optimality) over $\mathbb{Q}$. | Arbitrary **real ($\mathbb{R}$) coefficients**, **convex quadratic programming**, and **turn-based mean-payoff games ($\mathbf{NP} \cap \mathbf{coNP}$)** are **NOT** in the Lean formalization! |
| **Hirsch Polytope Diameter Disproof** (Family 380) | `Hirsch.lean`, `lean/docs/380.md` | **0** | `not_polynomialHirsch`: genuine negation of polynomial Hirsch for bounded (`IsCompact`), finite-row, simple rational polytopes with edge graph `dim face ≤ 1`. | Independent human review & axiom replay of the underlying proof modules (`Hirsch/Main.lean`) remains pending. |

---

## 2. Deep Technical Findings

### A. Why `LinearProgramming.lean`'s RAM Model Passed Our Cheat-Instruction Audit
A classic failure mode in formalized "strongly polynomial" claims is smuggling a constant-time high-precision or oracle instruction into the RAM model. Inspecting lines 1–105 of `ComparatorChallenges/LinearProgramming.lean` verbatim ruled that out:
- `RAM.Instr` permits ONLY elementary scalar operations (`const`, `copy`, `add`, `sub`, `mul`, `div` with explicit zero-divisor halt `none`), indirect `load`/`store`, and unit-step index operations (`incr`, `decr`, `branchAddrLT`).
- `scalarBound` enforces `ratBits (s.data j) ≤ polyBound bC bE (totalBits input)` at **every single step** of the `k`-step execution trace, where `k ≤ polyBound c e (m + d)`.
- **Verdict:** If the proof files compiling against `LinearProgramming.lean` pass `Comparator` / `#print axioms` cleanly without custom axioms, the **rational** strongly polynomial LP theorem statement itself is watertight — though the paper's mean-payoff game and real-input extensions remain unformalized prose claims.

### B. The $\mathbb{F}_2$ Formal-vs.-Functional Distinction in `MatrixExponent.lean`
Our reproducible script [`scripts/audit_openai_math_claims.py`](../../scripts/audit_openai_math_claims.py) concretely demonstrates why `MatrixExponent.lean`'s `FormalCorrect` enforces formal `MvPolynomial` equality:
- Over $\mathbb{F}_2$, the degree-4 polynomial $a_{11}^2 b_{11}^2 + a_{12}^2 b_{21}^2$ agrees functionally with $a_{11} b_{11} + a_{12} b_{21}$ on **all $2^8 = 256$** binary $2 \times 2$ matrix pairs, while remaining strictly distinct in $\mathbb{F}_2[A, B]$.
- Likewise, $x^2 + x + y^2 + y$ is nonzero as a formal polynomial yet vanishes at **all 4 points** of $\mathbb{F}_2^2$, illustrating why transferring Strassen's (1973) division-elimination lemma from infinite fields to small finite fields requires passing to a field extension.

### C. Critical Contrast: OpenAI `Separation.lean` vs. Anthropic `Statement.lean` for `VP ≠ VNP`
Press summaries claimed OpenAI's Nov 24 paper "strictly subsumed" Anthropic's Nov 23 `VP ≠ VNP` proof. Our verbatim Lean audit shows an important **nuance**:
- **In prose:** OpenAI's Nov 24 manuscript claims the stronger rate $\exp(c(\log N)^2/(\log\log N)^2)$ plus approximate circuits.
- **In Lean 4:** OpenAI's `Separation.lean` formalizes only **exact** `m ^ C` lower bounds (`VP ≠ VNP`), whereas Anthropic's Nov 23 `Statement.lean` formalized BOTH **border circuits (`VPBar ≠ VNP`)** AND the explicit quantitative rate $m^{c(\log m)^{1/3}}$!

## See Also
- [VP ≠ VNP `Statement.lean` Line-by-Line TCB Audit](vp-vnp-statement-audit.md)
- [OpenAI's ω = 9/4 Preprint & Family 379 Analysis](omega-nine-fourths-2026-analysis.md)
- [Five-Track P vs. NP Frontier Sprint](five-tracks-exploration-2026.md)
