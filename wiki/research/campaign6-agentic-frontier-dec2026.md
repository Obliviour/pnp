---
id: campaign6-agentic-frontier-dec2026
title: "Campaign 6: Agentic Frontier Investigation — Dec 2026 Circuit Lower Bounds & Bilevel Autoresearch (H-473 – H-502)"
area: p-vs-np
category: research
status: active
created: 2026-12-24
updated: 2026-12-24
sources:
  - raz-2026-noncommutative-circuits-exp
  - grier-morris-vasconcelos-2026-parity-qac0
  - yianni-allahyar-2026-binary-3sat-17-7n
  - gottweis-natarajan-2025-ai-coscientist
  - qu-lu-2026-bilevel-autoresearch
  - tie-et-al-2026-autoresearch-ai-survey
  - meng-et-al-2026-scientistone-coe
  - chen-agihouse-2026-autoresearch-brief
related:
  - vp-vs-vnp-2026-analysis.md
  - p-vs-np-barriers-rubric.md
  - campaign5-geometric-symmetry-lens-2026.md
  - daily-research-digest.md
---

# Campaign 6: Agentic Frontier Investigation (`H-473` – `H-502`) & 473 Exported Lean 4 Theorems

> **Plain-English Headline:** First, we researched the 2025–2026 literature on how to steer AI research agents into **unfamiliar domains ("unknown unknowns")**. The consensus across Google AI Co-Scientist, Karpathy's `autoresearch`, Bilevel Autoresearch, and ScientistOne is unmistakable: **don't micromanage the ideas — lock down the verification oracle, run a 4-Quadrant Blindspot Pass first, and evolve mechanisms rather than tweaking parameters.** Applying that exact 6-stage protocol immediately uncovered **three brand-new Nov–Dec 2026 complexity breakthroughs** and executed **30 deterministic, oracle-verified experiments (`H-473`–`H-502`: `27 confirmed`, `2 surprising_twist`, `1 honest refutation`)** plus **16 new constructive Lean 4.14.0 theorems** (`FrontierDec2026.lean`, bringing the lab to **473 exported / `0` `Classical.choice` theorems**).

---

## 1. How to Trigger Agents Well in Unfamiliar Domains (Playbook Summary)

Captured in [`agents/AGENTIC_INVESTIGATION_PLAYBOOK.md`](../../agents/AGENTIC_INVESTIGATION_PLAYBOOK.md) and our reusable `agentic-frontier-investigator` skill:

1. **Stage 0 — Blindspot Pass (4 Quadrants):** Map *Known Knowns*, *Known Unknowns*, *Unknown Knowns*, and *Unknown Unknowns* (0%-coverage frontiers + fresh arXiv papers).
2. **Stage 1 — Divergent Generation + Adversarial Elo Tournament:** Filter candidate hypotheses on 5 criteria (*Systematic, General, Surprising, Oracle-Falsifiable, Non-Trivial*) before writing code (`arXiv:2502.18864`).
3. **Stage 2 — Cheap, Honest Verification Oracles:** Anchor every experiment to an immutable verifier, fixed compute budget, and held-out / permutation controls (`autoresearch`, AGI House 2026).
4. **Stage 3 — Rapid Keep-or-Revert Execution:** Run 10–50 deterministic micro-experiments with structured JSON provenance (`data/campaign_6_frontier/`).
5. **Stage 4 — Bilevel Meta-Review:** Swap *mechanisms* when inner-loop parameter tuning stalls (`arXiv:2603.23420`).
6. **Stage 5 — Chain-of-Evidence (CoE) Audit:** Verify zero hallucinated references, 100% score-to-code reproducibility, and non-vacuous formal definitions (`arXiv:2605.26340`).

---

## 2. Three Brand-New Nov–Dec 2026 Complexity Frontiers Tested

### Wave 44 (`H-473` – `H-482`): Non-Commutative Circuits, `VP ≠ VNP` & Border Rank
- **Ran Raz (`arXiv:2612.06725v2`, Dec 10, 2026):** Proves $2^{\Omega(n)}$ exponential lower bounds for non-commutative arithmetic circuits computing the **Determinant or Permanent** over any field (and free non-commutative rings), using balanced interval cuts and Zariski-closed Euclidean Price sublevels.
- **Empirical & Formal Checks:**
  - `H-473`: Raz's palindrome tensor $f = \sum x_b x_b$ achieves exact full flattening rank $n^k$ (`27` vs `10` commutative at `n=3,k=3`), and non-commutative `Det_n` & `Perm_n` share identical binomial flattening ranks (`2, 3, 6`) — non-commutativity strips Determinant of its commutative shortcut.
  - `H-474` & `H-475`: `Perm_4 = Det_4 mod 2` (`100/100`), whereas Directed Hamiltonian Cycle `HC_3` disagrees with `Perm_3` on `256/512` (`50.0%`) of $3\times 3$ $\mathbb{F}_2$ matrices — explaining why Nov 2026 `VP ≠ VNP` claims hold over *every* field for `HC_n` but exclude `char = 2` for `Perm_n`.
  - `H-476`: Explicit rank-2 border sequence converges to the exact-rank-3 $W$-state tensor (`e100 + e010 + e001`) to `O(ε)` error while coefficients blow up as `1/ε`.
  - `H-479` (**`surprising_twist`**): Classical Shifted Partial Derivatives (SPD) tie `Det_3` and `Perm_3` at `(1,0)` [`9 vs 9`] and `(2,1)` [`54 vs 54`], give a narrow `86 vs 74` edge at `(1,1)`, and **misrank `HC_3` strictly below `Det_3` across all 3 settings (`6<9`, `56<74`, `45<54`)** — motivating why Dec 2026 breakthroughs needed stronger invariants.
  - `H-480` & `H-482`: Even trivial $O(n)$-gate `Parity_n` explodes to $2^n - 1$ real multilinear monomials (`1,023` at `n=10`, quantifying why `VP ≠ VNP` does **not** settle Boolean `P ≠ NP`); Nuclear norm achieves tight `16.0×` separation on $I_{\text{pal}}$ vs `4.0×` Frobenius and `1.0×` Operator norm.

### Wave 45 (`H-483` – `H-492`): Shallow Quantum `QAC^0` Localization & Binary 3-SAT `(17/7)n`
- **Grier, Morris, Vasconcelos (`arXiv:2612.13040`, Dec 8, 2026):** Exposition of OpenAI's resolution of Moore's 1999 conjecture ($\mathrm{Parity} \notin \mathrm{QAC}^0$) via **Localization**, plus its next wall ($\mathrm{QAC}_f^0 \supseteq \mathrm{TC}^0$ → Natural Proofs).
  - `H-483`: Exact $2^n$ statevector simulation shows CAT/GHZ antipodal probability mass `0.5000` vs mean depth-2 `QAC^0` `0.004253` at `n=6` (**`117.6×` gap**) and `0.000523` at `n=8` (**`956.9×` gap**).
  - `H-484` & `H-486`: Verified $H^{\otimes(m+1)} F_m H^{\otimes(m+1)} = \mathrm{PAR}_m$ to machine precision ($<10^{-15}$) and verified Nekomata ancilla immunity (`<10^{-15}` even-vs-odd overlap regardless of ancilla overlap).
  - `H-485`: Depth-2 `QAC^0` concentrates **`98.35%`** of its Boolean Fourier mass on degree $\le 2$ (`0.02%` on degree $\ge 5$), vs `100.0%` top-degree mass for `Parity_6`.
  - `H-487` & `H-492`: Depth-1 `QAC^0` computes exact 3-SAT clause phase oracles (`64/64`), while depth-2 `TC^0` computes `Parity_n` in `n+1` threshold gates and supports Fourier-flat Naor–Reingold PRFs — locating the exact Natural Proofs boundary.
- **Yianni & Allahyar (`arXiv:2611.30887`, Nov 23, 2026):** Lean-verified $(17/7 - o(1))n$ Boolean circuit lower bound directly for **binary-encoded 3-SAT** ($n = 3(2^w - 1)(w+1)$ bits).
  - `H-488`–`H-491`: Verified full $\mathbb{F}_2$ ANF degree forcing $\ge L - 1$ nonlinear gates, weighted elimination accounting (`90/90` steps meeting $\Delta\Phi \ge 14$), encoding-length tax (`75×` collapse under unary encoding at `w=10`), and the Shannon vs. linear gate-elimination gap (`845.6×` at `n=20`).

### Wave 46 (`H-493` – `H-502`): Bilevel Autoresearch & Unknown-Unknowns Meta-Lab
- `H-493` & `H-498`: On 20 verified-SAT critical `n=28` ($\alpha=4.26$) instances under a fixed 400-flip budget, best inner-loop WalkSAT parameter tuning (`p=0.65`) solved `18/20` (`mean 122.3 flips`), while **Bilevel mechanism injection (PAWS+Tabu)** solved **`20/20` in `63.2 flips` (`1.93×` faster)** — and at strict 100-flip budget jumped from `7/20` to **`16/20` (`2.29×`)**!
- `H-494`: Optimizing purely on an 8-instance public set produced `100.0%` public vs `75.0%` unseen held-out (**`+25.0%` reward-hacking optimism bias**).
- `H-495` (**`surprising_twist`**): Auditing our own 472-hypothesis ledger revealed surprise/refutation yield dropped from `22.84%` (early interactive) to `0.0%` in the fixed daily battery — proving why on-demand adversarial sprints are essential.
- `H-496` & `H-501`: `pnp-lab` passed **`4/4` ScientistOne CoE Audit checks** (`70` unique sources, `51/51` valid JSONs, `0` Lean code-level `sorry`/`native_decide`, `0` dangling KG edges) and **`0` trivial `: True` / vacuous `False` Lean theorems** across all modules.
- `H-499` (**honest `refuted`**) & `H-500` (**oracle verified**): Throwing 4 collinear unregularized features onto 60 small `n=18` instances *hurt* 5-fold CV $R^2$ (`0.1856 → 0.0539`, `-0.1318` lift), and our 100-shuffle permutation oracle (`H-500`) **rejected** the overfit model (`p = 0.0297 > 0.01`) while accepting the parsimonious baseline (`p = 0.0099 ≤ 0.01`)!

---

## 3. Constructive Lean 4.14.0 Formalization (`FrontierDec2026.lean`)

Added **16 new exported constructive theorems** in [`lean/PnpLab/FrontierDec2026.lean`](../../lean/PnpLab/FrontierDec2026.lean) (`0` `sorry`, `0` `Classical.choice`, `0` `native_decide`, `0` custom `axiom`), scaling `pnp-lab` to **473 exported `#print axioms`-verified theorems** across `30` Lean files:
- `fd26_hc3_ne_perm3_mod2_witness`, `fd26_hc3_zero_on_identity`, `fd26_hc3_cycle_witness_one`
- `fd26_wge_elimination_lift` (`7*(P+N) ≥ 17*L - 16*k - 3`), `fd26_wge_strictly_beats_2n`, `fd26_binary3sat_bits_pos`
- `fd26_nc_word_noncomm_witness`, `fd26_nc_abelianization_collapses`, `fd26_nc_palindrome_injective`, `fd26_nc_interval_count_formula`
- `fd26_hamming_self_zero`, `fd26_hamming_symm`, `fd26_cat_maximal_hamming_spread`, `fd26_parity_flip_head`
- `fd26_keepOrRevert_ge_both`, `fd26_keepOrRevert_fold_lower_bound`

---

## 4. Linked Cross-References
- See [VP ≠ VNP (Nov 2026 Analysis)](vp-vs-vnp-2026-analysis.md), [The Three P ≠ NP Barriers](p-vs-np-barriers-rubric.md), [Campaign 5: Geometric & Symmetry Lens](campaign5-geometric-symmetry-lens-2026.md), and [Daily 9:00 a.m. PT Research Pulse](daily-research-digest.md).
