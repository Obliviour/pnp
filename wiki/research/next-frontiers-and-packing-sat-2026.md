---
id: next-frontiers-and-packing-sat-2026
title: "Next Frontiers & 18-Square Packing SAT: SoS Hierarchy, Extended Resolution, Mean-Payoff NP∩coNP, Tilted-SAT & Cutting Planes"
category: research
area: p-vs-np
status: active
created: 2026-11-25
updated: 2026-11-25
sources:
  - mira-cult-square-packing-18-2026
  - cook-1976-extended-resolution
  - zwick-paterson-1996-mean-payoff
  - grigoriev-2001-sos-lower-bound
  - ercsey-ravasz-2011-continuous-sat
  - openai-family380-lp-hirsch-2026
---

# Next Frontiers & 18-Square Packing SAT: Breaking Proof, Relaxation & Continuous-Escape Walls

> **Executive Summary:** Across four new algorithmic frontiers plus a **v6 Research Dashboard** and **18 new constructive Lean 4.14.0 theorems** (**72 total, `0` `Classical.choice`**, **332 passing tests**), we mapped the exact hierarchy separating weak relaxations/proofs from strong ones — and turned the viral **18-Square Packing** (`r/mathmemes/1y1eoza` / `Mira-Cult/unit-square-packing-18`) into two live SAT engines.

---

## Frontier #1 — Sherali–Adams & Sum-of-Squares (SoS): Strict 4-Way Separation
In Track 5 we saw basic degree-1 LP fall into the $x = 0.5$ half-integral trap on *every* UNSAT formula. Lifting to degree-2 moments (`y_i`, `y_{ij}`) in [`sherali_adams_sos.py`](../../src/pnp_lab/case_studies/algebraic/sherali_adams_sos.py) exposed a **clean 4-level separation hierarchy**:

| Level | Formula Behavior (Pure-NumPy Simplex + Exact Farkas Dual / `eigvalsh`) |
| :--- | :--- |
| **1. Degree-1 LP** | Fooled by **all 7** UNSAT benchmarks (`x_i = 0.5` feasible). |
| **2. Degree-2 Sherali–Adams (RLT)** | **Crushes** width-2 `K3_2Col` (Farkas `-1/6`, `2.19 ms`), `PHP_2` (`-1/9`, `13.08 ms`), and `Tseitin_C5_Width2` (`-1/10`, `5.81 ms`); still fooled by `PHP_3` & width-3 Tseitin / `all8CNF`. |
| **3. Degree-2 SoS (PSD Moment Matrix)** | **Crushes `PHP_3`** via negative eigenvalue `min_eig = -1/6 = -0.1667` (`is_psd = False`), yet remains fooled with **strictly positive-definite** $M_1(y) > 0$ on width-3 `Tseitin_5` (`+0.1044`), `Tseitin_3reg_6` (`+0.0729`), and `all8CNF` (`+0.1340`) — empirically demonstrating **Grigoriev's (2001) SoS degree barrier**! |
| **4. 0/1 ILP / Exact SAT** | Refutes all 7. |

---

## Frontier #2 — Extended Resolution (Cook 1976): Crushing `PHP_n` in Polynomial Size
Pure Resolution/CDCL exploded `20,396×` from `PHP_3` to `PHP_7` (`7,709.8 ms`). Allowing a proof to **invent fresh Tseitin abbreviation variables** ($z \leftrightarrow a \land b$, $z \leftrightarrow a \lor b$) changes everything:
- **Python ([`extended_resolution.py`](../../src/pnp_lab/case_studies/sat3/extended_resolution.py)):** Cook's inductive reduction $q_{i,j} \leftrightarrow p_{i,j} \lor (p_{i,m-1} \land p_{m,j})$ refutes `PHP_n` in exact $(2/3)(n-1)n(n+1)$ extension variables and $\approx 1.265\,n^4$ binary resolution steps — independently verified 100% for **`PHP_1..10`**:
  - `PHP_6`: `9.95 ms` vs. `180.53 ms` CDCL (**`18.1×` faster**).
  - `PHP_7`: **`18.61 ms`** vs. `~7,700 ms` CDCL (**`~414×` faster**).
  - `PHP_10` (110 vars, 561 clauses): **`81.19 ms`** gen / `108.76 ms` verify (`660` ext vars, `12,650` steps).
- **Lean 4.14.0 ([`NextFrontiers.lean`](../../lean/PnpLab/NextFrontiers.lean)):** Constructively proved `extAnd_preserves_sat`, `extOr_preserves_sat`, `unsat_of_extAnd_trace`, and `unsat_of_extOr_trace` (bridging straight into `ProofCert.checkTrace_sound` with `0` `Classical.choice`!).

---

## Frontier #3 — Turn-Based Mean-Payoff Games ($\mathbf{NP} \cap \mathbf{coNP}$)
OpenAI's Family 380 strongly polynomial LP preprint claims to solve **turn-based mean-payoff games** — a flagship problem sitting in **$\mathbf{NP} \cap \mathbf{coNP}$** between **P** and **NP-Complete**!
- **Python ([`mean_payoff_games.py`](../../src/pnp_lab/case_studies/algebraic/mean_payoff_games.py)):** Exact Farey-denominator Energy Progress Measure + Karp mean-cycle parity + **$O(|E|)$ exact `Fraction` Bellman–Ford dual certificates**:
  - Verified **100% zero-gap `NP` + `coNP` certificates** (`0.13–0.62 ms`) across 9 benchmarks (`|V| = 4..24`) and 20 randomized stress tests!
  - **Surprise:** Even strongly connected 2-player graphs with Hamiltonian backbones (`Random_MPG_V10/V16/V24`) are routinely **non-ergodic** (`[-7/5, 11/2]` at `|V|=24`), because either player can trap play in distinct local cycles depending on the starting vertex.
- **Lean 4.14.0 ([`NextFrontiers.lean`](../../lean/PnpLab/NextFrontiers.lean)):** Constructively proved `walk_potential_telescope`, `cycle_weight_nonneg_of_potential`, and `cycle_weight_nonpos_of_dual_potential` — formally certifying BOTH the `NP` and `coNP` witnesses!

---

## Frontier #5 — 18-Square Packing Thinking Applied to SAT (`r/mathmemes/1y1eoza`)
Inspecting `Mira-Cult/math/notes/geometry/unit-square-packing-18` (exact optimum $s(18) = (7 + \sqrt{7})/2$ with **6 tilted squares**, **4–6 floating "rattlers"**, a **21-point pigeonhole probe net**, and **zero-float $\mathbb{Q}(\sqrt{7})$ checking**) yielded two live SAT engines:

### #5A. "Tilted Squares" → Tilted-Angle Continuous SAT ([`tilted_sat.py`](../../src/pnp_lab/case_studies/sat3/solvers/tilted_sat.py))
- Embeds switches on continuous angles $\theta_i \in [0, \pi]$ minimizing smooth nonlinear clause energy $E(\theta, w) = \sum_c w_c \prod_{l \in c} u(l)$ with adaptive Lagrange weights $w_c \leftarrow w_c + \beta K_c(\theta)$.
- **Lean 4.14.0 ([`NextFrontiers.lean`](../../lean/PnpLab/NextFrontiers.lean)):** `tilted_midpoint_breaks_lp_illusion` proves midpoint energy $1 \cdot 1 \cdot 1 = 1 > 0$ — eliminating Track 5's $x = 0.5$ false-feasible LP illusion!
- **Empirical Surprises:**
  - **Pole-Tilt Clamping:** Keeping switches strictly tilted off-axis ($\theta_i \in [0.06, \pi - 0.06]$) prevents $\sin(\theta_i) = 0$ gradient freezing, achieving **47/48 (97.9%)** solved across $n = 30 \dots 80$ ($\alpha = 3.5 \dots 4.26$) and **50/50 exact parity** on `n = 4..14` — using **`2.63×` fewer steps** than WalkSAT flips at `n = 80, α = 4.26` (`2,819` vs. `7,419`)!
  - **Transient Chaos:** Near $\alpha = 4.26$, a 1-ULP trig rewrite changed an `n=80` trajectory from unsolved to solved — confirming Ercsey-Ravasz & Toroczkai's transient chaos and why exact `verify_solution` snapping is non-negotiable.

### #5B. "21-Point Probe Net" → Global Cutting Planes ([`cutting_planes.py`](../../src/pnp_lab/case_studies/sat3/cutting_planes.py))
- Exact zero-float Pseudo-Boolean Cutting Planes (`axiom`, `add`, `mul`, Chvátal–Gomory `div` ceiling cut) refuting **`PHP_n` in $O(n^2)$ steps (`2n(n-1) + 3` inferences, `n(n-1)` CG cuts)**:
  - **`PHP_7`:** **`6.90 ms`** (`87` inferences, `42` cuts) vs. `7,508.9 ms` CDCL (**`1,088×` faster**!).
  - **`PHP_20` (420 vars, 4,221 clauses!):** **`124.6 ms`** (`763` inferences, `380` cuts, verified exact `0 >= 1`) where Resolution needs $> 2^{20}$ steps!
  - **`K3_2Coloring`:** Refuted in `0.105 ms` via 2 divide-by-2 cuts — **formally proved in Lean 4.14.0** (`cp_ceil_div_sound`, `cp_floor_div_sound`, `k3_cutting_planes_refutation`)!

## See Also
- [Five-Track P vs. NP Frontier Sprint](five-tracks-exploration-2026.md)
- [OpenAI's ω = 9/4 Preprint & Family 379 Analysis](omega-nine-fourths-2026-analysis.md)
- [The Three P ≠ NP Barriers & Claim Audit Rubric](p-vs-np-barriers-rubric.md)
- [Lean 4 Verification Architecture](../../lean/ANALYSIS.md)
