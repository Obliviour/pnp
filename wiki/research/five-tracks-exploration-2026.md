---
id: five-tracks-exploration-2026
title: "Five-Track P vs. NP Frontier Sprint: Spectrum, Sunflowers, 1-RSB SP, Certified CDCL & LP/ILP"
category: research
area: p-vs-np
status: active
created: 2026-11-25
updated: 2026-11-25
sources:
  - openai-omega-nine-fourths-2026
  - openai-asymptotic-spectrum-geometry-2026
  - openai-family379-vp-sunflowers-2026
  - openai-family380-lp-hirsch-2026
  - razborov-1985-monotone-clique
  - survey-propagation-mezard-2002
  - drat-proof-guided-encoding-2026
  - klee-minty-1972
---

# Five-Track P vs. NP Frontier Sprint: Plain-English Guide & Empirical Findings

> **Purpose:** Following our November 24–25 ingestion of OpenAI's unreviewed $\omega = 9/4$ (**Family 379**) and Strongly Polynomial LP / Hirsch (**Family 380**) preprints, we built **concrete Python experiments AND live-compiled Lean 4.14.0 proofs** across **all five recommended research tracks** (54 exported constructive Lean theorems at the time of this sprint; now **81 exported / 108 total** across `lean/PnpLab/`, all with `0` `sorry`, `0` custom axioms, and `0` `Classical.choice`).

---

## Track 1 — Toy Strassen Asymptotic Spectrum & CAT(0) vs. Euclidean Tripod Proxy
**Plain-English Intuition:** Think of a multiplication problem (like multiplying two matrices) as a **3-way phone call** between three parties (`A`, `B`, `C`). OpenAI's parent paper *Euclidean geometry in the asymptotic spectrum of tensors* (`SpectralFlatLaw.lean`, verbatim-audited) shows that on **Euclidean flats**, shared-bit cost equals the **normalized mean width of the convex hull** (giving ratio $P / (P/2) = 2$, never $9/4$!). Reaching $9/4$ requires a **non-Euclidean CAT(0) unit tripod** (3 unit arms at pairwise tree distance $2$ — impossible to embed isometrically in Euclidean space!).
- **Verbatim Lean Audit (`SpectralFlatLaw.lean`):** Five axioms (`diagonal_mono`, `intersectingSubmodular`, `JointlyConvexDiagonal`, `diagonal_pair`, `diagonal_triangle_le_half_perimeter`) force `P.diagonal (S.image e) = meanWidth S` on Euclidean flats.
- **Empirical Verification ([`asymptotic_spectrum.py`](../../src/pnp_lab/case_studies/algebraic/asymptotic_spectrum.py)):**
  - **Euclidean Equilateral-Triangle Proxy for Distance-2 Tips:** Placing tips at $\sqrt{2} e_i \in \mathbb{R}^3$ matches pairwise distance $2.0$ (perimeter $6.0$, exact Euclidean mean width $3.0$, 40k-sample Gaussian MC `3.0014`) at the cost of Euclidean arm length $\sqrt{2} \neq 1$; applying the manuscript's hardcoded non-Euclidean CAT(0) shared-label rate $8/3$ gives $6 / (8/3) = 9/4 = 2.25$.
  - **Concrete 3-Tensors:** `<2,2,2>` has flattening ranks `(4, 4, 4)` (trivial floor $\omega \ge 2$) and exact 7-term Strassen CP reconstruction (`0.0` max error); the quantum **W-state** $W = e_{100} + e_{010} + e_{001}$ is certified to have **exact rank $3$** (nilpotent slice pencil $J^2 = 0$) yet **border rank $2$** (explicit `W_eps` Frobenius decay `0.173 -> 1.73e-6`), visually showing why closure (`VPBar` vs. `VP`) matters!
- **Lean 4.14.0 ([`FrontierTracks.lean`](../../lean/PnpLab/FrontierTracks.lean)):** Constructively proved `triangle_perimeter_nonneg`, `rank_submultiplicative_pow`, and `strassen_rank_pow_bound` ($R(2^k) \le 7^k$), plus the integer-cleared arithmetic sanity check `tripod_nine_fourths_exact`.

---

## Track 2 — Sunflowers → Toy 1-Step Plucking vs. `NOT`-Gate Non-Monotonicity
**Plain-English Intuition:** A **sunflower** is a collection of $r$ distinct sets sharing the exact same center ("core") while their outer "petals" are pairwise disjoint. Razborov (1985) used the Sunflower Lemma to approximate monotone circuits (built only from `AND` and `OR`, with **zero `NOT` gates**) and prove superpolynomial lower bounds for `CLIQUE`. OpenAI's Nov 24 *An exponential bound for sunflowers* **claims** (unreviewed) the $B_r^k$ fixed-petal conjecture using Family 379's spectrum geometry.
- **Empirical Observations ([`sunflower_monotone.py`](../../src/pnp_lab/case_studies/algebraic/sunflower_monotone.py)):**
  1. **Illustrative Toy Base vs. Factorial Erdős–Rado:** Using an **illustrative toy constant** `B_r = 3(r-1)` (`B_3 = 6`, `B_4 = 9` — NOT OpenAI's actual ineffective/large constant $\log B_r = O((\log r)^4 (\log\log 2r)^{5/2})$), the ratio `k!(r-1)^k / (3(r-1))^k = k! / 3^k` cancels `(r-1)^k` identically and crosses `1` after `k = 6` (`720/729 = 0.9877`) before reaching `61.45×` at `k = 10` (`3.72e9` vs. `6.05e7`). Meanwhile, note that `(C * ln r)^k` is *not* a valid upper bound for large $r$ (`4 ln 11 = 9.59 < 10 = r - 1`); the real Erdős–Rado conjecture is `(C * r)^k` (`conjectured_linear_petal_bound`).
  2. **Pedagogical 1-Step Plucking on $K_5$ `3-CLIQUE`:** A single-step 3-petal pluck (`10 -> 8` DNF clauses, core size 1 — a small pedagogical illustration, not Razborov's full circuit approximation) causes **`0` false negatives** and `17.86%` (`10/56`) false positives on sparse graphs (`≤ 2` edges), yet hits **exactly `50.0%`** (`16/32`) on bipartite 2-colorings — showing concretely why full Razborov proofs need large $r$ and bounded clause width.
  3. **Monotone vs. Non-Monotone Formula Behavior:** Monotone `3-CLIQUE` has `0 / 5,120` monotonicity violations on $K_5$. Adding **a single `NOT` gate** (`(e0 AND e1) AND NOT(e2)`) immediately produces `8 / 192` (`4.17%`) violations on $K_4$, and `XOR` parity hits `96 / 192` (`50.0%`).
- **Lean 4.14.0 ([`FrontierTracks.lean`](../../lean/PnpLab/FrontierTracks.lean)):** Constructively proved `sunflower3_witness` (with pairwise set-distinctness in `IsSunflower3`), `evalMono_monotone` (fan-out-1 monotone formula trees), `not_gate_breaks_monotonicity`, and `not_circuit_no_mono_equiv`.

---

## Track 3 — 1-RSB Solution Clustering & Survey Propagation (SP) near $\alpha_d \approx 3.92 \dots 4.26$
**Plain-English Intuition:** Before random 3-SAT hits the SAT/UNSAT cliff at $\alpha_c \approx 4.26$, statistical physics predicts a hidden phase transition at **$\alpha_d \approx 3.92$** where the giant connected blob of solutions **shatters into exponentially many frozen islands (1-RSB clusters)**. Survey Propagation passes probability warnings ("surveys") between clauses and variables to identify frozen backbone variables before fixing them.
- **Empirical Verification ([`survey_prop.py`](../../src/pnp_lab/case_studies/sat3/solvers/survey_prop.py), exact values from [`data/five_tracks_results.json`](../../data/five_tracks_results.json)):**
  - **Sharp 1-RSB Onset Captured Live (`n = 100`):** Non-trivial survey warnings are **strictly `0.000`** at $\alpha = 3.20$ and $\alpha = 3.60$ (replica-symmetric phase), then **jump suddenly right at $\alpha_d = 3.92$** to `32.0%` non-trivial edges and `10.6%` frozen variables, rising to `61.9%` / `52.0%` at $\alpha = 4.26$!
  - **Candid Solver Race on WalkSAT-Confirmed SAT ($\alpha = 4.15$, `n = 80, 120, 160`):** `SP+SID` solved **9/9 (100%)** (`1.60s -> 2.86s -> 3.05s`), while `CDCL` grew **`203.6×`** (`8.00 ms -> 42.16 ms -> 1,628.65 ms`, `3,068` conflicts at `n = 160`) and `WalkSAT` took `21.01 ms` at `n = 160`. **Methodological caveats:** (1) instances were pre-filtered via `solve_walksat` (introducing WalkSAT selection bias); (2) at `n = 160`, our pure-Python SP+SID fixed only `13.67 / 160` (`8.5%`) variables before delegating the remaining `~91.5%` to WalkSAT, running **`1.87×` slower than CDCL** and **`145×` slower than WalkSAT** in wall-clock time (SP's asymptotic payoff occurs at much larger $N \ge 10^3\text{–}10^5$ in compiled C/C++).

---

## Track 4 — Live 1-UIP CDCL Resolution Proof Logger & Hand-Crafted Encoding Redesign
**Plain-English Intuition:** Every time CDCL hits a dead end, it learns a 1-UIP conflict clause by chaining binary Resolution steps. Logging those exact chains produces an **auditable UNSAT receipt** — and inspecting proof sizes lets us measure how encoding structure transforms refutation complexity.
- **Empirical Findings ([`cdcl_proof_logger.py`](../../src/pnp_lab/case_studies/sat3/cdcl_proof_logger.py), exact values from [`data/five_tracks_results.json`](../../data/five_tracks_results.json)):**
  - Logged & verified **100% of UNSAT Resolution proofs** via `verify_resolution_trace` across `PHP_2` (`10` steps), `PHP_3` (`53` steps), `PHP_4` (`240` steps), and **50/50 random 3-SAT parity seeds** (`n = 4..14`).
  - **Sharp Contrast on `PHP_6` (Hand-Crafted $S_n$ Symmetry Breaking vs. Sinz AMO):** Switching from naive pairwise At-Most-One to **Sinz sequential counters** cut CDCL conflicts by `2.15×` (`934 -> 435`), yet **barely changed proof length (`7,029 -> 6,970`, `-0.8%`)** because Haken's Resolution lower bound still traps symmetric `PHP_n`. Adding **hand-crafted** valid $S_n$ first-use hole-ordering symmetry-breaking clauses collapsed `PHP_6` to **level-0 unit propagation (`0` decisions, `1` conflict, `63` verified steps, `3.144 ms` vs. `397.747 ms` — `111.57×` proof compression and `126.5×` speedup)**! *(Note: this `PHP_6` symmetry breaker was hand-crafted rather than automatically discovered from DRAT traces; for genuine automated blind 1-UIP bottleneck discovery, see our later [Path #1 Schur/VdW study](three-novelty-paths-2026.md).)*
  - **Grötzsch Graph $M_4$ (triangle-free, $\chi = 4$) 3-Coloring:** Hand-crafted $S_3$ edge-color symmetry breaking yielded **`5.80×` fewer conflicts** (`29 -> 5`, matching $|S_3| = 6\times$), **`4.74×` shorter proofs** (`408 -> 86` steps), and **`4.32×` faster runtime** (`8.144 -> 1.884 ms`).

---

## Track 5 — OpenAI Family 380 Strongly Polynomial LP vs. 0/1 ILP & Klee–Minty Polytope
**Plain-English Intuition:** Linear Programming (LP, allowing fractional switches $0 \le x_i \le 1$) is in **P** — and OpenAI's Nov 24 **Family 380** (`lean/docs/380.md`, `status: disputed`, unreviewed) claims BOTH a **strongly polynomial-time LP algorithm** (Smale's 9th problem, also claiming mean-payoff games in $\mathbf{NP} \cap \mathbf{coNP}$ in prose) AND a **disproof of the polynomial Hirsch conjecture** (proving NO edge-following Simplex rule can ever be strongly polynomial!). Yet forcing switches to be **0 or 1 integers** (ILP / 3-SAT) jumps instantly across the **P → NP-Complete cliff**!
- **Empirical Verification ([`lp_vs_ilp_sat.py`](../../src/pnp_lab/case_studies/algebraic/lp_vs_ilp_sat.py)):**
  - **Half-Integral LP Trap:** Setting $x_i = 0.5$ satisfies **100% of clauses** (`84/84` with `+0.5` slack!) on provably UNSAT `Random_3SAT_n14`, `PHP_3`, `PHP_5`, and `K3_2Coloring` (`12` width-2 clauses).
  - **Vertex Cover Integrality Gap (Pure-NumPy Simplex, Strong Duality `gap = 0.0`):** Bipartite `C4` has gap `1.000`, whereas cliques climb toward the tight $2\times$ barrier (`K6`: LP `3.0` vs. ILP `5`, gap `1.667`).
  - **Klee–Minty Deformed Cube (`d = 3..8`) + Bonus Fibonacci Recurrence:** Dantzig's rule visits all **$2^d - 1$** vertices (`255` pivots at $d=8$ vs. Hirsch diameter `8`, `31.88×` blowup), while Bland's anti-cycling rule followed a clean **Fibonacci-exponential recurrence** (`5, 9, 15, 25, 41, 67`, differences `2 * F_k`), reproducing Avis–Chvátal (1978)!
- **Lean 4.14.0 ([`FrontierTracks.lean`](../../lean/PnpLab/FrontierTracks.lean)):** Constructively proved `half_assign_satisfies_every_3clause`, `lp_relaxation_sound`, and `all8_3sat_unsat_but_lp_feasible` (proving `all8CNF` is 0/1 UNSAT yet LP-feasible at $x = 1/2$!).

## See Also
- [OpenAI's ω = 9/4 Preprint & Family 379 Analysis](omega-nine-fourths-2026-analysis.md)
- [The Three P ≠ NP Barriers & Claim Audit Rubric](p-vs-np-barriers-rubric.md)
- [Self-Research Study: 3-SAT Community & Frontier](community-and-frontier-3sat-study.md)
- [Question-Driven Inquiry Knowledge Graph](../overview/knowledge-graph.md)
