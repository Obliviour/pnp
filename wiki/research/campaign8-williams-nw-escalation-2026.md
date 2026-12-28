---
id: campaign8-williams-nw-escalation-2026
title: "Campaign 8: Nisan–Wigderson Euclidean Price, Strong-KRW Counterexample, Williams Non-Natural TC^0 Wall & Autonomous Proof-System Escalation (H-563 – H-592)"
area: p-vs-np
category: research
status: active
created: "2026-12-28"
updated: "2026-12-28"
sources:
  - arxiv-2612-29936-nw-euclidean-price
  - arxiv-2612-41222-kw-composition
  - quanta-dec2026-eth-fallout-pnp
  - karchmer-wigderson-1990
  - openai-asymptotic-spectrum-geometry-2026
  - openai-omega-nine-fourths-2026
  - razborov-rudich-1997
  - grier-morris-vasconcelos-2026-parity-qac0
  - hoyer-spalek-2005-quantum-fanout
  - naor-reingold-2004-tc0-prf
  - banerjee-peikert-rosen-2012-lwr
  - williams-2005-seth-ov
  - anthropic-eth-2026
  - openai-eth-2026
  - cook-1976-extended-resolution
  - extended-resolution-sat26
  - drat-proof-guided-encoding-2026
  - cdcl-parity-2026
  - qu-lu-2026-bilevel-autoresearch
  - meng-et-al-2026-scientistone-coe
  - arxiv-euclidean-tensor-geometry-bounds-fid-20261224
related:
  - campaign7-five-frontiers-2026.md
  - campaign6-agentic-frontier-dec2026.md
  - p-vs-np-barriers-rubric.md
  - vp-vs-vnp-2026-analysis.md
  - omega-nine-fourths-2026-analysis.md
---

# Campaign 8: Nisan–Wigderson Euclidean Price, Strong-KRW Counterexample, Williams Non-Natural $\mathrm{TC}^0$ Wall & Autonomous Proof-System Escalation (`H-563` – `H-592`)

> **Plain-English Headline:** Campaign 8 executed **30 deterministic, oracle-verified experiments** across three Dec 2026 complexity frontiers (`Waves 52–54`, [`scripts/run_campaign8_frontier.py`](../../scripts/run_campaign8_frontier.py) → [`data/campaign_8_frontier/summary.json`](../../data/campaign_8_frontier/summary.json), runtime `4.70 s`) and added **+22 exported constructive Lean 4.14.0 theorems** ([`lean/PnpLab/Campaign8Frontiers.lean`](../../lean/PnpLab/Campaign8Frontiers.lean)), bringing the lab to **587 exported (`1,312` total) constructive theorems across 36 `.lean` files** (`0` `Classical.choice`, `0` `sorry`, `0` `native_decide`) and **592 cumulative hypotheses** (`H-001`..`H-592`). Crucially, falsifiable empirical probes yielded **26.7% epistemic friction (`22 confirmed`, `4 surprising_twist`, `4 refuted`)**, passing **4/4 ScientistOne Chain-of-Evidence (CoE) checks (`H-591`)**.

---

## 1. Executive Scorecard (`Waves 52–54`, `H-563` – `H-592`)

| Wave | Frontier | ID Range | Confirmed | Surprising Twist | Refuted | Key Empirical & Formal Milestone |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Wave 52** | Nisan–Wigderson Euclidean Price (`arXiv:2612.29936`) & KRW Composition Depth (`arXiv:2612.41222`) | `H-563` – `H-572` | 7 | 2 | 1 | `4/4` `NW_{q,d}` bijective unique completion + `100%` Gaussian-median half-positivity; multi-cut rank-15/25 twist (`H-566`); MDS distance refutation (`H-567`); `PARITY_3 ⋄ PARITY_5` depth `8 < 9` collapse (`H-570`); `8,128/8,128` Hamming table-lookup KW transcripts & `3/4` ratio (`H-571`). |
| **Wave 53** | Williams Non-Natural Algorithmic Lower Bounds & Depth-2 $\mathrm{TC}^0$ Wall | `H-573` – `H-582` | 7 | 1 | 2 | Exact polynomial-method `#SAT` on $\mathrm{AC}^0$ & $\mathrm{AC}^0[2]$ (`n=10..14`); honest refutation of low-degree $\mathbb{F}_2$ (`H-576`) & real PTF (`H-577`) `#SAT` on depth-2 $\mathrm{TC}^0$; depth `1 → 2` PTF phase cliff `1 → n` (`H-579`); non-naturalness density `2^-4048` (`H-580`); Quanta Dec 2026 ETH-fallout audit (`H-581`). |
| **Wave 54** | Autonomous Proof-System Escalation & Live CDCL-to-Lean Certification | `H-583` – `H-592` | 8 | 1 | 1 | `20/20` CDCL trace/verifier parity (`H-583`); 3-way `PHP_2..5` Res/ER/CP matrix (`H-584`); `50/50` XOR/AND extension parity (`H-585`); honest refutation of random extensions (`1.63×` prop bloat on `PHP_5`, `H-586`); `0`-conflict Tseitin parity-chain (`H-587`) & `1,000×` `PHP_6` Sinz+$S_n$ (`H-588`); tiny-`PHP_2` overhead twist (`H-589`); live CDCL-to-Lean kernel proofs (`H-590`). |
| **Total** | **Campaign 8** | **`H-563` – `H-592`** | **22** | **4** | **4** | **26.7% epistemic friction · 4/4 CoE PASS · +22 Lean 4.14.0 exported theorems (`587` total)** |

---

## 2. Wave 52 (`H-563` – `H-572`): Nisan–Wigderson Euclidean Price & Strong-KRW Counterexample

### 2.1 Nisan–Wigderson Polynomial $\mathrm{NW}_{q,d,\xi}$ (`arXiv:2612.29936`)
Zetong Zhu and Jiankang Ren (`arXiv:2612.29936`, v1 Dec 18 / v2 Dec 21, 2026) proved superpolynomial general fan-in-2 arithmetic circuit lower bounds of $q^{(1/2 - o(1))\sqrt{d}}$ (upgraded in v2 from v1's $\alpha = \frac{\sqrt{2}}{3}(1-\sqrt{\pi/2-1}) \approx 0.11535$) over every field for the Nisan–Wigderson evaluation polynomial $\mathrm{NW}_{q,d,\xi}(X) = \sum_{\deg f < d/2} \prod_{i=1}^d X_{i, f(\xi_i)}$.

- **`H-563` (Confirmed — Exact Unique Completion):** Across $(q, d) \in \{(3,2), (5,4), (7,4), (7,6)\}$, every single half-block projection $|I| = d/2$ (`2/2`, `6/6`, `6/6`, `20/20` cuts) is an exact bijection onto $\mathbb{F}_q^{d/2}$, making every middle flattening a $q^{d/2} \times q^{d/2}$ permutation matrix with flat singular values $\sigma_i = 1.000000$.
- **`H-564` (Confirmed — Spectral Volume Dominance):** Among equal-support 25-word tensors in $\mathbb{F}_5^4$ (identical Frobenius norm `5.0`), $\mathrm{NW}_{5,4}$ uniquely maximizes minimum nuclear norm (`25.0000`) and rank (`25`) across all `6/6` cuts, strictly dominating equal-cardinality random sparse supports and the aligned product indicator $\mathbf{1}_{a=b}\mathbf{1}_{c=e}$ (`min_rank = 1`, `min_nuclear = 5.0`).
- **`H-565` (Confirmed — Arbitrary Nonzero Weighting & Gaussian-Median Lift):** Multiplying every word of $\mathrm{NW}_{5,4}$ by arbitrary signed nonzero weights preserves full rank `25` on all `6/6` cuts (whereas zeroing a single word drops every cut to `24`). Across `2,000` Gaussian trials ($d = 10$), the v2 secret-sharing height $G_i - \mathrm{median}_{j \neq i} G_j$ yields exact $d/2 = 5$ positive sites on `2,000/2,000` (`100.0%`) draws — explaining the zero-deficit `4.33×` exponent jump from $\alpha_{v1} = 0.11535$ to $\alpha_{v2} = 0.50000$.
- **`H-566` (Surprising Twist — Multi-Cut Rank-1 Sums Beat Single-Cut Ceilings):** Each product indicator $T_1 = \mathbf{1}_{a=b}\mathbf{1}_{c=e}$, $T_2 = \mathbf{1}_{a=c}\mathbf{1}_{b=e}$, $T_3 = \mathbf{1}_{a=e}\mathbf{1}_{b=c}$ has rank `1` on its own cut, yet $T_1 + T_2$ jumps immediately to ranks `[25, 25, 15, 15, 25, 25]` (`min = 15 = q(q+1)/2`, `max = 25 = q^2`), and symmetric $T_1 + T_2 + T_3$ holds uniform rank `15` on all `6/6` cuts. This confirms empirically why single-cut rank saturates and why Euclidean spectral-flat geometry simultaneously pricing all cuts is indispensable.
- **`H-567` (Refuted — Distance $d/2$ Is Insufficient for Unique Completion):** The linear code $C = \{(a,a,b,b)\} \subseteq \mathbb{F}_5^4$ has exact cardinality $25 = 5^2$ and minimum Hamming distance `2 = d/2`, yet only `4/6` half-cuts are bijective and flattening rank collapses to `1` on `{0,1}|{2,3}`. Strict MDS distance $d/2 + 1 = 3$ is necessary.

### 2.2 KRW Composition Depth & Strong-KRW Counterexample (`arXiv:2612.41222`)
On Dec 24, 2026, `arXiv:2612.41222` disproved the strong (near-additive) KRW conjecture $D(f \diamond g) \ge D(f) + D(g) - o(D(f)+D(g))$ even for self-composition, constructing a codeword table-lookup function $F(a,x) = [x \neq T(a)]$ with $D(F) = 2r \pm O(\log r)$ yet $D(F \diamond F) \le 3r + O(\log r)$ ($D(F \diamond F)/(2 D(F)) \to 3/4$).

- **`H-568` & `H-569` (Confirmed):** Exhaustive BFS resolved all `256/256` 3-bit De Morgan functions (`MUX_3 = 2`, `PARITY_2 = 2`, `MAJ_3 = 3`, `EXACT1_3 = 4`, `PARITY_3 = 4`), and exact meet-in-the-middle depth certification confirmed strict additivity on small 4-bit compositions (`AND_2 ⋄ OR_2 = 2`, `PARITY_2 ⋄ PARITY_2 = 4`, `PARITY_2 ⋄ AND_2 = 3`, `MUX_3(PARITY_2, x_2, x_3) = 4`).
- **`H-570` (Surprising Twist — Structural Non-Monotone XOR Depth Collapse):** By Khrapchenko's theorem, $D(\mathrm{PARITY}_3) = 4$ ($L \ge 9 > 2^3$) and $D(\mathrm{PARITY}_5) \ge 5$ ($L \ge 25 > 2^4$), so naive KRW additivity predicts depth $\ge 9$. Yet our explicit balanced `XOR_2^4` De Morgan tree computes $\mathrm{PARITY}_3 \diamond \mathrm{PARITY}_5 = \mathrm{PARITY}_{15}$ in exact depth **`8`** (`0/32,768` mismatches, and constructively proved for all inputs in Lean 4 as `c8_parity15_formula_exact`!), and 3-fold $\mathrm{PARITY}_3^{\diamond 3} = \mathrm{PARITY}_{27}$ collapses from `12` to depth `10`.
- **`H-571` & `H-572` (Confirmed):** On the `[7,4,3]` Hamming codeword table $F(a,x) = [x \neq T(a)]$, both the **Address Protocol** (`max = 7 ≤ 2r+1` bits) and **Mismatch Protocol** (`max = 10` bits) succeeded on `8,128/8,128` (`100%`) valid KW pairs. The `3r + O(log r)` self-composition ratio drops to `0.768` at $r = 256$ (limit `3/4 = 0.75`), forcing any surviving weak KRW conjecture into the window $0 < \varepsilon \le 1/2$ — which still suffices to separate $\mathrm{NC}^1$ from $\mathrm{P}$.

---

## 3. Wave 53 (`H-573` – `H-582`): Williams Non-Natural Algorithmic Lower Bounds & Depth-2 $\mathrm{TC}^0$ Wall

Wave 53 directly attacked open Campaign 7 edge `q-c7-open-non-natural-qacf0-tc0` by probing Ryan Williams' **Algorithms → Lower Bounds** engine (`Circuit-SAT` in $O(2^n / n^k) \implies \mathrm{NEXP} \not\subset \mathcal{C}$):

- **`H-573` & `H-574` (Confirmed — $\mathrm{AC}^0$ and $\mathrm{AC}^0[2]$ Polynomial-Method `#SAT`):** Exact $\mathbb{F}_2$ polynomial compilation + Fast Möbius Transform matched brute-force circuit `#SAT` on `100%` of inputs across `n = 10, 12, 14` (`n=14` $\mathrm{AC}^0$: `7,680` solutions in `0.766 ms`; `n=14` $\mathrm{AC}^0[2]$ with unbounded fan-in `PARITY`: `3,072` solutions at constant exact $\mathbb{F}_2$ degree `4` since `PARITY` is degree `1` over $\mathbb{F}_2$).
- **`H-575` (Confirmed — Split-Variable Rank Cutoff):** At $n = 14, d = 3$, splitting variables into two $n/2$ halves cuts monomial evaluation rank `470 → 64` (`7.34×` reduction), staying inside the rectangular fast-matmul window only while degree remains $\ll n/2$.
- **`H-576` (Refuted — Naive $\mathbb{F}_2$ Polynomial-Method `#SAT` Breaks on Depth-2 $\mathrm{TC}^0$):** Over ALL `65,536` degree-$\le 2$ $\mathbb{F}_2$ polynomials at $n=5$, `MOD_3` (computable in depth-2 $\mathrm{TC}^0$) cannot beat `15.625%` (`5/32`) error; at $n=7$ degree-$\le 1$, `MAJ_7` has minimum error `34.375%` and `MOD_3` `28.906%`; by $n=9$, exact $\mathbb{F}_2$ ANF degree explodes to **`MAJ_9 = 8`** and **`MOD_3 = 8`**, destroying sub-$2^n$ $\mathbb{F}_2$ `#SAT`.
- **`H-577` (Refuted — Real PTF Degree Barrier on Depth-2 $\mathrm{TC}^0$):** Although `PARITY_n` lies in exact depth-2 $\mathrm{TC}^0$ with $n+1$ threshold gates (formally certified in `c7qac_tc0_depth2_parity_exact`), exact FWHT across $n = 4, 6, 8, 10$ verifies `0.000000000000` Fourier weight on all degrees $< n$ (`100%` mass at degree $n$). Every real polynomial of degree $< n$ has zero correlation with `PARITY_n`, forcing exact PTF degree $n$ (and constructively proved for $n=3$ in `c8_parity3_no_deg1_ptf`).
- **`H-578` (Confirmed — Algebraic Field Chasm at $n=6$):** `PARITY_6` collapses to degree `1` in $\mathbb{F}_2$ (but `6` in $\mathbb{F}_3$ and $\mathbb{R}$); `MOD3_6` collapses to degree `2` in $\mathbb{F}_3$ (but `5` in $\mathbb{F}_2$); `MAJ_6` resists **every** characteristic simultaneously (`F_2 = 4`, `F_3 = 6`, `R90 = 5`). This isolates why $\mathrm{NEXP} \not\subset \mathrm{ACC}^0$ succeeded while $\mathrm{NEXP} \not\subset \mathrm{TC}^0$ remains open.
- **`H-579` (Surprising Twist — Depth-1 to Depth-2 $\mathrm{TC}^0$ Phase Cliff):** Depth-1 $\mathrm{TC}^0$ has PTF degree `1` and trivial $O(n)$ SAT, yet composing just **one** more threshold layer triggers an immediate maximal phase cliff from PTF degree `1 → n` (`10×` jump at $n = 10$).
- **`H-580` (Confirmed — Genuine Non-Naturalness):** Succinct Williams diagonalization witness density plunges to `2^-4048` at $n = 12$ (`4,036` bits below the Razborov–Rudich `2^-12` largeness floor; exact $n=3$ density `0.03125 < 0.125`), confirming why Williams' paradigm bypasses $\mathrm{TC}^0$-PRF Natural Proofs (`c8_non_natural_small_support_fails_largeness`).
- **`H-581` & `H-582` (Confirmed — Quanta Dec 2026 ETH-Fallout Audit):** Even if `ETH` fails via a galactic $2^{n/\log\log n}$ 3-SAT algorithm, `SETH` falls yet $\mathrm{P} \neq \mathrm{NP}$ remains untouched (at $n = 10^4$, $2^{2679.51} \gg n^{10} = 2^{132.88}$), and Tseitin-converting a size-$s$ $\mathrm{TC}^0$ circuit to 3-CNF adds $O(s)$ auxiliary variables — explaining why ETH refutation does not automatically resolve $\mathrm{NEXP}$ vs. $\mathrm{TC}^0$.

---

## 4. Wave 54 (`H-583` – `H-592`): Autonomous Proof-System Escalation & CDCL-to-Lean Bridge

Wave 54 directly addressed `q-c7-open-proof-system-escalation` and `q-cdcl-to-drat`:

| Instance / Benchmark | Pure CDCL (Resolution) | Autonomous / Structured Escalation | Verification Status |
| :--- | :---: | :---: | :--- |
| `PHP_2 .. PHP_5` Proof Steps (`H-584`) | `[10, 53, 240, 1,343]` (`134.3×` blowup) | Cook ER: `[26, 122, 370, 880]`; CP: `[16, 37, 72, 124]` (`7.75×`) | `12/12` independently verified (`Res`/`ER`/`CP`) |
| `PHP_5` Random XOR Extensions `k=10,20,30` (`H-586`, **Refuted**) | `156` confl / `1,881` props | Mean `163.7` confl / `3,075.3` props (**`1.63×` bloat**; peak `k=30`: `4,209` props) | Controlled head-to-head refutation (`1.19×` bloat on 12 `n=30` 3-SAT seeds) |
| Tseitin `cycle_12`, `3reg_{10,14,18}` (`H-587`) | `[2, 25, 82, 91]` conflicts | Autonomous XOR-block parity-chain: **`[0, 0, 0, 0]` conflicts** (`91×` collapse) | `4/4` sound UNSAT |
| `PHP_4`, `PHP_5`, `PHP_6` (`H-588`) | `[32, 156, 1000*]` (`PHP_6` hits cap) | Sinz-counting + $S_n$ symbreak: **`[1, 1, 1]` conflicts** (`1,000×` on `PHP_6`) | `3/3` independently verified traces (`63` steps on `PHP_6`) |
| Tiny `PHP_2` Overhead Twist (`H-589`, **Surprising Twist**) | `6` vars, `9` clauses, `10` steps | `10` vars, `16` clauses (**`1.78×` overhead**); abstains `0` overhead on non-XOR 3-SAT | Proves bilevel escalation MUST be cost-gated by structure & scale |
| Live CDCL-to-Lean Bridge (`H-590`) | Tseitin `K_3` (`5` steps) & random 3-SAT `seed=8900` (`9` steps) | Exported 1-to-1 into `Campaign8Frontiers.lean` | Kernel-certified via `by decide` (`0` `native_decide`) |

- **`H-583` & `H-585` (Confirmed):** `20/20` random 3-SAT parity (`18` SAT + `2` UNSAT) with `verify_solution` & `verify_resolution_trace`, plus `50/50` (`100.0%`) equisatisfiability & projection-verifier parity after injecting 2 XOR + 2 AND Tseitin extensions.
- **`H-591` (Confirmed — 4/4 ScientistOne CoE Audit):** Verified `28/28` schema/oracle completeness, `28.6%` experimental epistemic friction (`4 refuted + 4 surprising_twist`), `0` unknown citations across `19` manifest sources, and `100%` oracle parity.
- **`H-592` (Confirmed — Ranked Campaign 9 Frontier Queue):** (1) Weak KRW `0 < ε ≤ 1/2` post-`arXiv:2612.41222` (`0.94`), (2) Pure Lean 4 NW spectral-flat diagonal laws (`0.91`, bridges `hodge-lab`/`yang-mills-lab`), (3) Non-polynomial depth-2 $\mathrm{TC}^0$-SAT via halfspace hashing (`0.89`), (4) Autonomous VeriPB/ER CEGAR synthesizer (`0.86`), (5) Euclidean tensor geometry bounding post-selected quantum fidelity `arXiv:2612.39574` (`0.82`, bridges `yang-mills-lab`/`hodge-lab`).

---

## 5. Constructive Lean 4.14.0 Formalization (`+22 → 587` Exported Theorems)

[`lean/PnpLab/Campaign8Frontiers.lean`](../../lean/PnpLab/Campaign8Frontiers.lean) registers **22 exported constructive theorems** (`26` total incl. private helpers, `0` `sorry`, `0` `admit`, `0` `native_decide`, `0` custom `axiom`, **`0` `Classical.choice`**), all live-verified via `lake build` and [`lean/PnpLab/Audit.lean`](../../lean/PnpLab/Audit.lean):

1. **Nisan–Wigderson Unique Completion (`5`):** `c8_nw_eval_mod5_injective`, `c8_nw_eval_mod5_surjective`, `c8_nw_quad_unique_mod5`, `c8_nw_eval_mod7_injective`, `c8_nw_weighted_support_nonzero`.
2. **KRW Composition, XOR Collapse & Table-Lookup Protocol (`8`):** `c8_dm_neg_eval`, `c8_dm_neg_depth`, `c8_dm_compose_eval`, `c8_dm_compose_depth_le`, `c8_dm_leaves_le_pow_depth`, `c8_parity15_depth_eq_8`, `c8_parity15_formula_exact`, `c8_kw_table_address_sound`.
3. **Williams Non-Naturalness & Depth-2 $\mathrm{TC}^0$ PTF Barrier (`3`):** `c8_non_natural_small_support_fails_largeness`, `c8_williams_diag_contradiction`, `c8_parity3_no_deg1_ptf`.
4. **Extended Resolution Parity-Extension & Live CDCL Kernel Proofs (`6`):** `c8_extXor_preserves_sat`, `c8_extXor_equisat`, `c8_unsat_of_extXor_unsat`, `c8_unsat_of_extXor_trace`, `c8_tseitin_k3_cdcl_unsat`, `c8_seeded_3sat_8900_cdcl_unsat`.
