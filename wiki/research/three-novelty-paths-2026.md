---
id: three-novelty-paths-2026
title: "Three Novelty Paths Sprint: Schur/VdW Proof-Guided Encodings, OpenAI Forensic Lean Audit, <3,3,3> Tensor Rank Hunt & 81 Lean Theorems"
category: research
area: p-vs-np
status: active
created: 2026-11-25
updated: 2026-11-25
sources:
  - laderman-1976-3x3
  - kauers-moosbauer-2023-flip-graph
  - heule-2018-schur5
  - openai-omega-nine-fourths-2026
  - openai-family379-vp-sunflowers-2026
  - openai-family380-lp-hirsch-2026
---

# Three Novelty Paths Sprint: Empirical Discovery, Forensic Auditing & Open Micro-Problem Hunting

> **Sprint Summary:** Pivoting from textbook reproduction toward genuine research across all three realistic novelty tiers, we delivered concrete original empirical findings on **Schur & Van der Waerden proof-guided SAT encodings (Path #1)**, a **verbatim forensic audit of 5 unreviewed OpenAI Nov 24 Lean Comparator statements (Path #2)**, an **autonomous $\mathbb{F}_2$ Flip-Graph & CP-ALS hunt on the open $\langle 3, 3, 3 \rangle$ matrix multiplication rank problem (`19 ≤ R ≤ 23`, Path #3)**, and **7 new constructive Lean 4.14.0 theorems** (`laderman_3x3_correct` + `2.91×` faster $O(1)$-cons `H-019` `ProofCert`, now **81 constructive theorems across 11 files, `0` `Classical.choice`**).

---

## Path #1 (Level-1 Empirical Discovery) — Schur & Van der Waerden Proof-Guided Encodings
Built [`schur_vdw_encodings.py`](../../src/pnp_lab/case_studies/sat3/schur_vdw_encodings.py) (`22/22` tests PASS) with an automated 1-UIP conflict-bottleneck profiler (`profile_conflict_bottlenecks`) that inspects Resolution proofs to redesign CNF encodings:
- **Combinatorial Surprise on `VdW(2; 4, 4, 35)`:**
  - Pure `center_pin` (`x_18 = True`) cleanly beat standard edge-pinning (`x_1 = True`) across **every metric**: `109` vs. `137` conflicts, `973` vs. `1,220` verified Resolution steps, `14.10 ms` vs. `23.52 ms`.
  - Better yet, our blind conflict profiler surfaced **`(13, 23)`** as the #1 mirror pair (`uip_sum = 256`) — revealing that for even-length 4-APs (`k = 4, n = 35`), the true AP-degree peak (**28** 4-APs vs. `26` at `18` and `11` at edge `1`) sits at the **1/3 and 2/3 peaks `[13, 17, 19, 23]`**! Adding the single stabilizer-safe reflection clause `(-x_13, x_23)` cut `VdW(2; 4, 4, 35)` to **`73` conflicts (`2.82×`)**, **`697` verified steps (`2.55×`)**, and **`9.80 ms`**!
- **Dramatic Compression on `Schur(3, 14)`:**
  - The profiler automatically ranked `{1, 2, 3, 4, 5}` as top bottlenecks; adding $S_k$ first-use breaking + AMO + 2-step core-pair exclusions delivered **`7.26×` fewer conflicts (`138 -> 19`)**, **`8.34×` shorter verified proofs (`1,627 -> 195`)**, and **`31.5×` faster runtime (`145.7 -> 4.63 ms`)** — and solved `Schur(3, 13)` in **`0` conflicts / `2` decisions**!

---

## Path #2 (Level-2 Forensic Verification) — Verbatim Audit of 5 Unreviewed OpenAI Nov 24 Lean Statements
Full forensic scorecard lives in [`openai-nov24-forensic-lean-audit.md`](openai-nov24-forensic-lean-audit.md) with reproducible $\mathbb{F}_2$ checks in [`scripts/audit_openai_math_claims.py`](../../scripts/audit_openai_math_claims.py):
- **0 definition loopholes** across all 5 Comparator statements (`MatrixExponent.lean`, `VPVNP.lean` + `Separation.lean`, `FixedBase.lean`, `LinearProgramming.lean`, `Hirsch.lean`).
- **Four sharp prose-vs.-Lean deltas documented:**
  1. `LinearProgramming.lean` uses a genuinely clean elementary rational RAM (zero cheat ops, bit-lengths poly-bounded at every step), **yet omits** arbitrary real ($\mathbb{R}$) inputs, convex QP, and turn-based mean-payoff games.
  2. `Separation.lean` proves only **exact** `m ^ C` bounds (`VP ≠ VNP`), omitting both the prose paper's $\exp(c(\log N)^2/(\log\log N)^2)$ rate AND **border circuits (`VPBar`)** (unlike Anthropic's Nov 23 `Statement.lean`!).
  3. `MatrixExponent.lean` covers asymptotic division-free formal `MvPolynomial` programs (forbidding $\mathbb{F}_2$ Frobenius collapse $x^2 = x$), omitting the concrete finite-$n$ division-permitting floor $\lceil n^{9/4}/2 \rceil$.
  4. `FixedBase.lean` proves the existential fixed-base Erdős–Rado sunflower theorem (`∃ C_r`), omitting the quantitative $\log B_r$ bound.

---

## Path #3 (Level-3 Open Micro-Problem Hunt) — `<3, 3, 3>` Matrix Multiplication Tensor Rank (`19 ≤ R ≤ 23`)
Even after OpenAI's asymptotic $\omega = 9/4$ claim, the **exact finite tensor rank of $3 \times 3$ matrix multiplication** remains open (`19 ≤ R(<3,3,3>) ≤ 23`). Built [`tensor_rank_3x3.py`](../../src/pnp_lab/case_studies/algebraic/tensor_rank_3x3.py) (`12/12` tests PASS) + Lean 4 [`LadermanFastCert.lean`](../../lean/PnpLab/LadermanFastCert.lean):
- **Autonomous Bitmask Flip-Graph Search over $\mathbb{F}_2$ (Kauers–Moosbauer 2023):**
  - On `<2, 2, 2>`: autonomously discovered a verified **rank-`7` Strassen-equivalent scheme** from schoolbook `8` in **`24.25 ms`** (`1,444` steps).
  - On `<3, 3, 3>`: autonomously compressed schoolbook **`27 -> 26 -> 25 -> 24 -> 23`** in **`546.70 ms`** (`13,030` steps), landing in a **non-Laderman connected rank-23 component (`flip degree = 7`)** and discovering **`1,896` distinct verified rank-23 $\mathbb{F}_2$ schemes**!
  - **Structural Surprise:** Over $\mathbb{F}_2$, **Laderman's 1976 scheme has flip-graph degree `0`** (an **isolated vertex** with zero shared binary factors!). Even with targeted plus-transitions (`23 -> 24 -> 23`), all 11 reductions returned to Laderman. **Honest result:** no rank-`< 23` scheme was found (`19 ≤ R ≤ 23` remains open).
- **Continuous CP-ALS over $\mathbb{R}$:** Cleanly separated impossible `rank = 6` on `<2,2,2>` (Frobenius barrier `1.000000`) from `rank = 7` Strassen (`6.27e-7`), and `rank = 22` truncated Laderman (`1.000000`) from `rank = 23` perturbed Laderman (`7.19e-7` in `34.8 ms`).
- **Lean 4.14.0 ([`LadermanFastCert.lean`](../../lean/PnpLab/LadermanFastCert.lean)):**
  - Constructively proved **`laderman_3x3_correct`** (exact 23-product $3 \times 3$ multiplication over all `Int` matrices) + `laderman_rank_pow_bound` ($R(3^k) \le 23^k$).
  - Completed **`H-019`** (`checkRevTrace` + `listGet?`): **`2.91×` faster combined kernel verification on `PHP_3`** (`1,003 ms` vs. `2,920 ms`; `439 ms` in `by decide`) by replacing `db ++ [r]` with $O(1)$ cons AND replacing `GetElem?` (`List.length` + `Nat.decLt`) with direct structural `listGet?` — bringing `pnp-lab` to **81 constructive Lean theorems, `0` `Classical.choice`**!

## See Also
- [Path #2 Verbatim Forensic Audit of OpenAI Nov 24 Lean Releases](openai-nov24-forensic-lean-audit.md)
- [H-017/H-018: Pudlák Clique–Coloring & Backbone-Tilted SAT](h017-clique-coloring-and-backbone-tilted-2026.md)
- [OpenAI's ω = 9/4 Preprint & Family 379 Analysis](omega-nine-fourths-2026-analysis.md)
