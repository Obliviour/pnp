# LLM Wiki Episodic Operation Log

> Append-only chronological record. Format: `## [YYYY-MM-DD] <ingest|query|lint|benchmark|decision> | <Title>`.

## [2026-11-23] ingest | Google Doc Handoff & Workspace Bootstrap
- Archived `raw/handoff_google_doc.md` from Google Doc `1fGprj-1xxgiyRV3Z5Wepfl-Fy6u3uchrIFvDKz75kac`.
- Compiled initial exploration history into `wiki/overview/exploration-history.md` and `wiki/overview/p-vs-np-map.md`.
- Defined the **P vs. NP Main Area** and **6 Sub-Area Case Studies** (`cs01`–`cs06`).

## [2026-11-23] ingest | Online LLM Wiki, SAT Competition & Oct 2026 ETH Lean Research
- Registered external sources in `raw/sources_manifest.yaml`: Karpathy LLM Wiki gist, Anthropic `formal-math/eth`, OpenAI `math/lean/docs/378.md`, AESAT (IJCAI 2026), SATLUTION (arXiv 2509.07367).
- Authored `wiki/research/llm-wiki-architecture.md`, `wiki/research/sat-literature-survey.md`, `papers/lean_test_environment_paper.md`, and `lean/ANALYSIS.md`.

## [2026-11-23] benchmark | Baseline 3-SAT Scaling, Phase Transition & P-Control Suite
- Ran `pytest` (74 tests passed in 0.36s, including 50-seed Matmul/DPLL parity).
- Ran `benchmarks/run_scaling.py` and persisted measured data to `data/benchmark_results.json`.
- Confirmed Matmul RAM explosion (~113 MB at n=18, ~512 GB projected at n=30), DPLL phase-transition peak around alpha = 4.26–4.60, and millisecond P-side scaling at n=500 for 2-SAT (2.22 ms) and 3-XOR-SAT (25.68 ms).

## [2026-11-23] decision | ADR-001 Workspace Hierarchy & Agent Gatekeeper
- Recorded `wiki/decisions/adr-001-workspace-and-wiki.md`.
- Implemented deterministic `scripts/wiki_lint.py` and unified `scripts/agent_gate.py` for multi-agent safety.

## [2026-11-23] ingest | Question-Driven Inquiry Knowledge Graph
- Created canonical graph data in `wiki/graph/knowledge_graph.yaml` (17 concept nodes, 20 directed question edges, including full Linear Matrix Multiplication inquiry lineage and open frontiers).
- Added `wiki/overview/knowledge-graph.md`, extended `scripts/wiki_lint.py` with deterministic graph validation, and built the interactive Inquiry Knowledge Graph Explorer.

## [2026-11-24] ingest | Self-Research Study (Reddit & 2026 3-SAT Papers) + M2 CDCL, M3 Tensor #3-SAT, Lean 4 Phase 2
- Conducted self-research study across Reddit (`r/computerscience`, `r/AskComputerScience`, `r/ClaudeAI`) and 2024–2026 papers (`CDCL(⊕)`, Extended Resolution SAT 2026, DRAT proof-guided encodings, 1-RSB Survey Propagation, FTNMP, LLM SAT limits); registered 7 new sources in `raw/sources_manifest.yaml` and compiled `wiki/research/community-and-frontier-3sat-study.md`.
- Extended `wiki/graph/knowledge_graph.yaml` from 17n/20q to 24 nodes and 29 driving-question edges.
- Built & verified **Milestone 2 (`cdcl.py`)**: 50/50 parity, solves `n=100` at `alpha=4.26` in `43.50 ms` (`288` conflicts).
- Built & verified **Milestone 3 (`tensor_counter.py`)**: 30/30 exact `#3-SAT` parity with `count_matmul`, counts `n=40` banded 3-SAT (`1,120` solutions) in `19.04 ms` using `0.007 MB` RAM (vs. `~524 TB` for Matmul).
- Built & live-compiled **Lean 4 Phase 2 (`PnpLab/Resolution.lean`)** on Lean `4.14.0`: 14 kernel-verified theorems proving Unit Propagation, Binary Resolution, CDCL learned-clause invariance, and UNSAT refutation soundness with zero `sorry` and zero `Classical.choice`.

## [2026-11-24] ingest | Anthropic & OpenAI Nov 23 VP ≠ VNP Claims (r/technology 1y4eulr)
- Registered `anthropic-vp-vnp-2026` (`anthropics/formal-math/vp-vnp` + `r/technology` thread) and `openai-vp-vnp-2026` in `raw/sources_manifest.yaml`.
- Authored `wiki/research/vp-vs-vnp-2026-analysis.md` (marked `status: disputed` pending human mathematician verification of `Statement.lean`).
- Updated `vp-vs-vnp` node and added `q-vpvnp-to-tensors` edge in `wiki/graph/knowledge_graph.yaml` (now 24 nodes / 30 driving questions).

## [2026-11-24] ingest | AI Formal Proof Readability & Agent Swarm Steering (r/ArtificialInteligence 1y40yl0)
- Registered `reddit-alpoge-rh-lean-readability-2026` in `raw/sources_manifest.yaml`.
- Added Finding 6 (Kernel-Valid vs. Human-Understandable Lean Proofs & Swarm Steering) to `wiki/research/community-and-frontier-3sat-study.md`.
- Added `lean-readability-crisis` node and `q-lean-res-to-readability` question edge to `wiki/graph/knowledge_graph.yaml` (now 25 nodes / 31 driving questions).

## [2026-11-24] benchmark | 3-Agent Parallel Research Sprint + Knowledge Graph v3 Revisit + Cloud Researcher Pipeline
- **Subagent 1 (Solver & Algebraic Experimenter):** Built `hard_instances.py` (`PHP_n`, 3-regular `Tseitin`), `walksat.py`, `hybrid_parity.py` (`CDCL(⊕)`), and `algebraic/det_vs_perm.py` (`Determinant`, `Permanent` Ryser, Godsil-Gutman MC, Schwartz-Zippel PIT); **89 new tests passed** (198 total!). Key findings: `PHP_3->PHP_7` exploded CDCL 20,396x (`7.7s`); `CDCL(⊕)` beat CDCL `39x` on Tseitin `n=16`; WalkSAT solved `23/23` SAT (`0.5-3.4 ms`) but failed to certify `7/7` UNSAT; Godsil-Gutman Permanent MC collapsed to `0.0` (100% error) at `m=20` on block-diagonal `J_2^10`.
- **Subagent 2 (Lean 4 Formalizer):** Added `Algebraic.lean`, `Reduction.lean`, and `ProofCert.lean` (**20 new theorems**, **34 total** live-compiled on Lean `4.14.0` with zero `sorry`, zero custom axioms, zero `Classical.choice`).
- **Subagent 3 (Barriers & Statement Auditor):** Authored `wiki/research/p-vs-np-barriers-rubric.md` and `wiki/research/vp-vnp-statement-audit.md` (verbatim audit of Anthropic's 98-line `Statement.lean` commit `918c8e2`: 0 definition loopholes found + 4 open caveats).
- **Knowledge Graph v3 Revisit:** Upgraded `wiki/graph/knowledge_graph.yaml` to **31 nodes / 42 driving questions** and explicitly **revisited 5 earlier nodes** (`cdcl-frontier`, `xor-gf2`, `vp-vs-vnp`, `graph-3coloring`, `phase-transition`) with `revisit_notes`.
- **Curious Autonomous LLM Researcher Pipeline:** Replaced hardcoded web scrapers with a pure **Curious LLM Researcher** workflow (`.github/workflows/autonomous-researcher.yml` on 8h cron + `agents/RESEARCHER_PROMPT.md` + `wiki/research/hypothesis_ledger.yaml` + `scripts/research_budget.py` enforcing the `>=40%` weekly budget floor) that autonomously chooses open-ended web searches, runs Python/Lean experiments, revisits Knowledge Graph nodes, passes `agent_gate.py` (4/4), and opens a PR.

## [2026-11-25] ingest | Curious Research Round: OpenAI ω = 9/4 (Nov 24), Family 379 Spectrum Unification, Lean DAG/Strassen & Python→Lean Bridge
- **Primary Source & Lean TCB Audit:** Ingested OpenAI's Nov 24, 2026 `The matrix multiplication exponent is nine fourths` (`openai/math` commit `92b516e`, `lean/docs/107.md`, verbatim `ComparatorChallenges/MatrixExponent.lean`), plus Family 379 companions (*Euclidean geometry in the asymptotic spectrum of tensors*, *Circuit lower bounds for Hamiltonian cycle and the permanent*, *An exponential bound for sunflowers*). Authored `wiki/research/omega-nine-fourths-2026-analysis.md` (`status: disputed`) distinguishing the independently confirmed Oct 2 upper bound ($\omega \le 9/4$) from the unreviewed Nov 24 lower bound ($\omega \ge 9/4$) and documenting 4 TCB caveats.
- **Closed Hypothesis `H-006` (Python → Lean 4 UNSAT Bridge + `VP` DAGs):** Built `proof_bridge.py` + `scripts/certify_unsat_lean.py`, producing binary Resolution traces kernel-verified live in Lean 4.14.0 (`0` `Classical.choice`): `k3TwoCol` (5 steps, 0.85s), `php2` (10 steps, 1.20s, permanently wired into `lean/PnpLab/CertifiedPHP2.lean`), `rand3Sat8` (21 steps, 3.50s), and `php3` (40 steps, 4.66s). Upgraded `lean/PnpLab/Algebraic.lean` with indexed straight-line `ArithDAG` (`VP` fan-out reuse) and proved `evalDAG_repeatedSquaring` ($x^{2^k}$ in $k+1$ gates).
- **Tested Hypothesis `H-007` (Strassen Rank-7 & Rectangular $\omega = 9/4$ Floor):** Built `matmul_exponent.py` + `benchmarks/run_omega_and_bridge.py` (`data/omega_bridge_results.json`) and constructively proved `strassen_2x2_correct` & `omega_formula_square_check` in Lean 4.14.0 (**39 total constructive theorems** in `Audit.lean`!). Empirical surprise: All-Lines 3-SAT Matmul $A_{(m \times 2n)} \cdot B_{(2n \times 2^n)}$ actually pays a small tripod penalty for $n \le 45$ and only enters the exact free rectangular regime past $n \ge 53$, staying pinned $\ge \Theta(m \cdot 2^n)$ universally.
- **Knowledge Graph v4 Revisit:** Upgraded `wiki/graph/knowledge_graph.yaml` to **35 nodes / 49 driving questions** (adding `omega-nine-fourths`, `asymptotic-spectrum-unification`, `sunflower-monotone-circuits`, `python-lean-cert-bridge`) and explicitly **revisited 4 earlier nodes** (`linear-matmul`, `xor-gf2`, `vp-vs-vnp`, `tensor-sharp3sat`), synced to `dashboard/knowledge_graph.html` and `pnp_knowledge_graph.html`.

## [2026-11-25] benchmark | Five-Track P vs. NP Frontier Sprint (3 Parallel Subagents + 15 New Lean 4 Theorems + KG v5)
- **Track 1 (Asymptotic Spectrum & Tripod):** Built `asymptotic_spectrum.py` + verbatim-audited `SpectralFlatLaw.lean` (5 axioms forcing `diagonal = meanWidth`). Verified distance-2 tripod (`6 / (8/3) = 9/4`), Strassen 7-term CP (`0.0` error), and `W`-state exact rank `3` (nilpotent $J^2=0$) vs. border rank `2` (`W_eps` error `0.173 -> 1.73e-6`).
- **Track 2 (Sunflowers & Monotone `3-CLIQUE` vs. `NOT`-Gate Escape):** Built `sunflower_monotone.py`. Found finite-$k$ Erdős–Rado crossover ($k=6$ tighter than $B_3^k$, `61.45x` worse at $k=10$), $K_5$ plucking asymmetry (`0` FN, `17.86%` sparse FP vs. `50%` bipartite FP), and single-`NOT` escape (`8/192 = 4.17%` violations; XOR `50%`).
- **Track 3 (1-RSB Clustering & Survey Propagation):** Built `survey_prop.py`. Captured sharp 1-RSB onset right at $\alpha_d = 3.92$ (`0.000` warnings at $\alpha=3.2, 3.6 \to 32.0\%$ non-trivial edges / `10.6%` frozen backbone at `3.92`, `61.9%` / `52.0%` at `4.26`). Solved `9/9` SAT at $n=80..160$ with flat SP time while CDCL exploded `202x`.
- **Track 4 (Live 1-UIP CDCL Proof Logger & Encoding Redesign):** Built `cdcl_proof_logger.py` (`50/50` parity + `100%` verified Resolution traces). Surprise on `PHP_6`: Sinz AMO cut conflicts `2.15x` yet barely shrunk proof length (`7,029 -> 6,970`), while valid $S_n$ hole-ordering symmetry breaking collapsed `PHP_6` to `63` verified steps (`111.57x` proof compression, `147.7x` speedup)! Grötzsch $M_4$ 3-Coloring $S_3$ breaking gave `5.80x` fewer conflicts & `4.74x` shorter proofs.
- **Track 5 (OpenAI Family 380 LP vs. 0/1 ILP & Klee–Minty):** Built `lp_vs_ilp_sat.py` + verbatim-audited `lean/docs/380.md`. Verified half-integral $x=0.5$ LP trap on UNSAT CNFs, Vertex Cover pure-NumPy Simplex (`0.0` duality gap, `C4` gap `1.0` $\to$ `K6` gap `1.667`), and Klee–Minty `d=3..8` (`2^d-1 = 255` Dantzig pivots + Fibonacci-exponential Bland pivots `5, 9, 15, 25, 41, 67`).
- **Lean 4.14.0 (`FrontierTracks.lean`):** Added **15 constructive theorems** (`tripod_nine_fourths_exact`, `strassen_rank_pow_bound`, `sunflower3_witness`, `evalMono_monotone`, `not_circuit_no_mono_equiv`, `lp_relaxation_sound`, `all8_3sat_unsat_but_lp_feasible`, etc.) — **54 total constructive theorems, `0` `sorry`, `0` custom axioms, `0` `Classical.choice`!**
- **Knowledge Graph v5:** Upgraded `wiki/graph/knowledge_graph.yaml` to **37 nodes / 54 driving questions** (adding `lp-ilp-family380` and `monotone-not-escape`), revisiting `asymptotic-spectrum-unification`, `sunflower-monotone-circuits`, `clustering-1rsb-sp`, `drat-encoding-design`, and `lean-algebraic-reduction-cert`, synced to `dashboard/knowledge_graph.html` and `pnp_knowledge_graph.html`.

## [2026-11-25] benchmark | Next Frontiers #1–#5 Sprint: SoS Hierarchy, Cook Extended Res., Mean-Payoff NP∩coNP, 18-Square Tilted-SAT & Cutting Planes + Dashboard v6 + 72 Lean Theorems
- **Frontier #1 (Sherali–Adams & SoS):** Built `sherali_adams_sos.py` (pure-NumPy Phase-I Simplex + Farkas duals + `eigvalsh` PSD). Captured strict 4-way separation: LP-1 (fooled by all 7) ⊊ SA-2 (crushes `K3_2Col`, `PHP_2`, `Tseitin_C5`) ⊊ SoS-2 PSD (crushes `PHP_3` with `min_eig = -1/6`) ⊊ 0/1 ILP (width-3 `Tseitin_5`/`all8CNF` stay strictly PD `+0.073..+0.134` — Grigoriev barrier).
- **Frontier #2 (Cook Extended Resolution):** Built `extended_resolution.py`. Independently verified Cook's $O(n^4)$ `PHP_1..10` refutations: `PHP_7` in `18.61 ms` (`~414x` faster than CDCL), `PHP_10` in `81.2 ms` (`660` ext vars, `12,650` steps).
- **Frontier #3 (Mean-Payoff Games in NP ∩ coNP):** Built `mean_payoff_games.py`. Verified `100%` Karp parity and `0.13–0.62 ms` zero-gap exact `Fraction` dual certificates across `|V| = 4..24` & 20 random stress seeds; uncovered routine non-ergodicity even on Hamiltonian-backbone 2-player graphs.
- **Frontier #5 (18-Square Packing `r/mathmemes/1y1eoza` → Tilted-SAT & Cutting Planes):** Built `tilted_sat.py` (`47/48 = 97.9%` solved at `n=30..80`, `50/50` parity, `2.63x` fewer steps than WalkSAT at `n=80, α=4.26`; discovered pole-tilt clamping & transient chaos) and zero-float `cutting_planes.py` (`PHP_7` in `6.90 ms` = `1,088x` faster than CDCL; `PHP_20` in `124.6 ms`, `763` inferences, `380` CG cuts).
- **Lean 4.14.0 (`NextFrontiers.lean`):** Added **18 constructive theorems** (`extAnd_preserves_sat`, `unsat_of_extAnd_trace`, `cycle_weight_nonneg_of_potential`, `k3_cutting_planes_refutation`, `tilted_midpoint_breaks_lp_illusion`, etc.) — **72 total constructive theorems across 9 files, `0` `sorry`, `0` custom axioms, `0` `Classical.choice`!**
- **Frontier #4 (Dashboard v6) & Knowledge Graph v6:** Rebuilt `pnp_research_dashboard.html` + `dashboard/index.html` to **v6** and upgraded `wiki/graph/knowledge_graph.yaml` to **42 nodes / 62 driving questions** (adding `sherali-adams-sos`, `extended-resolution-cook`, `mean-payoff-np-conp`, `tilted-angle-sat`, `cutting-planes-probe-net`).

## [2026-11-25] benchmark | H-017/H-018 Round: Pudlák Clique–Coloring, Lean 4 ExtRes Bridge (74 Thms), Backbone-Tilted SAT & OpenAI Hirsch/Sunflower Audit
- **`H-017` (Pudlák Clique–Coloring & Lean 4 ExtRes Bridge):** Built `clique_coloring.py` + `scripts/certify_extres_lean.py` (`36/36` tests PASS). Extended Resolution refuted `CC(6,4,3)` in `67.4 ms` (`11.7x` faster than CDCL's `790 ms`) and `CC(7,5,4)` (`13,645` steps) in `179.4 ms` where CDCL timed out (`>20s`). Live Lean 4.14.0 kernel-verified Cook's `PHP_2` (`lean/PnpLab/CertifiedExtResPHP2.lean`, `2.51s`) AND `CC(2,2,1)` (`4.25s`) — **74 constructive theorems across 10 files, `0` `Classical.choice`!** Isolated `PHP_3` `by decide` bottleneck to `ProofCert.checkTraceAux`'s quadratic `db ++ [resolvent]` list-append.
- **`H-018` (18-Square Jammed Skeleton vs. Rattlers Backbone-Tilted SAT):** Built `backbone_tilted.py` (`8/8` tests PASS, `30`-seed parity). At `n=100`, detected skeleton climbed `17.7% -> 67.3% -> 73.7%`, and Two-Stage Backbone-Tilted hit `7/9` (`77.8%`, `2.33x` pure Tilted's `3/9`), cut RK2 steps by `53.7%`, and beat pure Tilted by `38.7%` in total time (`590 ms` vs `963 ms`) even with SP overhead (while candidly trailing discrete WalkSAT/CDCL at `n<=100`).
- **Level-2 Verbatim OpenAI Audits:** Audited `OAI/Combinatorics/Sunflower/FixedBase.lean` (0 loopholes; existential `C_r` formalized vs. quantitative $B_r^k$ unformalized) and `ComparatorChallenges/Hirsch.lean` (0 loopholes across `Polytope`, `IsCompact`, `Simple`, `not_polynomialHirsch`).
- **Knowledge Graph v7:** Upgraded `wiki/graph/knowledge_graph.yaml` to **44 nodes / 66 driving questions** (adding `pudlak-clique-coloring` and `backbone-tilted-hybrid`), synced to `dashboard/knowledge_graph.html` and `pnp_knowledge_graph.html`.

## [2026-11-25] benchmark | Three Novelty Paths Sprint: Schur/VdW Discovery, OpenAI Forensic Lean Audit, <3,3,3> Flip-Graph Hunt & 81 Lean Theorems
- **Path #1 (Schur & Van der Waerden Proof-Guided Discovery):** Built `schur_vdw_encodings.py` (`22/22` tests PASS). `center_pin` (`x_18=T`) beat edge-pinning on `VdW(2;4,4,35)` across every metric (`109` vs `137` confl.), and our blind 1-UIP profiler discovered the 1/3–2/3 max-AP-degree mirror pair `(13, 23)` (`28` APs vs `26` at `18`), cutting conflicts **`2.82x`** (`206 -> 73`) and proofs **`2.55x`** (`1,780 -> 697`). On `Schur(3,14)`, proof-guided redesign cut proofs **`8.34x`** (`1,627 -> 195`) and runtime **`31.5x`** (`145.7 -> 4.63 ms`).
- **Path #2 (Forensic Audit of OpenAI Nov 24 Lean Releases):** Authored `wiki/research/openai-nov24-forensic-lean-audit.md` + `scripts/audit_openai_math_claims.py`. Verified `0` definition loopholes across 5 Comparator statements (`MatrixExponent`, `VPVNP`/`Separation`, `FixedBase`, `LinearProgramming` RAM, `Hirsch`) while documenting 4 exact prose-vs.-Lean scope deltas (notably `Separation.lean` omitting `VPBar` & quantitative rate; `LinearProgramming.lean` omitting $\mathbb{R}$, QP & mean-payoff games).
- **Path #3 (`<3,3,3>` Tensor Rank Flip-Graph & ALS Hunt):** Built `tensor_rank_3x3.py` (`12/12` tests PASS). Bitmask $\mathbb{F}_2$ Flip-Graph autonomously rediscovered Strassen `8->7` (`24.3 ms`) and `<3,3,3>` `27->26->25->24->23` (`546.7 ms`), exploring `1,896` distinct rank-23 schemes in a connected degree-7 component — while discovering that **Laderman (1976) is an isolated degree-0 vertex** in the $\mathbb{F}_2$ flip graph! Honest result: no rank `< 23` found (`19 ≤ R ≤ 23` remains open).
- **Lean 4.14.0 (`LadermanFastCert.lean` — `H-019` + Laderman):** Added **7 constructive theorems** (`laderman_3x3_correct`, `laderman_rank_pow_bound`, `checkRevTrace_sound`, `verified_demo_rev_unsat`, etc.) — **81 total constructive theorems across 11 files, `0` `Classical.choice`!** `checkRevTrace` + structural `listGet?` verified `PHP_3` **`2.91x` faster** (`1,003 ms` vs `2,920 ms`).
- **Knowledge Graph v8:** Upgraded `wiki/graph/knowledge_graph.yaml` to **47 nodes / 72 driving questions** (adding `schur-vdw-proof-guided`, `openai-nov24-forensic-audit`, `tensor-rank-3x3-flipgraph`), synced to `dashboard/knowledge_graph.html` and `pnp_knowledge_graph.html`.





