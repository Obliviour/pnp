# P vs. NP Research Lab — Wiki Index

> **Navigation Rule for Agents:** Always read this index first to locate canonical pages before opening deep files or editing the wiki. Follow [SCHEMA.md](SCHEMA.md).

## Main Area: P vs. NP Overview
- [P vs. NP Complexity Map](overview/p-vs-np-map.md) — Core hierarchy (P, NP, NP-Complete, #P, PSPACE, NP-Hard) and the overarching research question.
- [Exploration History & Baseline Synthesis](overview/exploration-history.md) — Complete synthesis of our visual mental models, systems analogies, and live measured benchmark results.
- [Question-Driven Inquiry Knowledge Graph](overview/knowledge-graph.md) — Concept nodes linked by the exact driving questions (`wiki/graph/knowledge_graph.yaml`) tracking explored trails and open frontiers.

## Sub-Areas: P vs. NP Case Studies
- [Case Study Matrix — What Each Case Study Teaches](case-studies/overview.md) — Master comparative table of all 6 case studies and the exact phenomenon each isolates.
- [CS-01: 3-SAT (Switches & Padlocks)](case-studies/cs01-3sat.md) — Canonical NP-Complete sub-area: computational cliff, $\alpha \approx 4.26$ phase transition, Matmul RAM wall vs. DPLL.
- [CS-02: 2-SAT & 3-XOR-SAT (P-Side Control Group)](case-studies/cs02-tractable-twins.md) — Structural twins in P via implication graphs (iterative Kosaraju SCC) and $\mathbb{GF}(2)$ Gaussian elimination.
- [CS-03: Graph k-Coloring & Polynomial Reductions](case-studies/cs03-graph-coloring-reduction.md) — Concrete Karp reduction from 3-Coloring to 3-SAT proving cross-domain NP-Completeness.
- [CS-04: #3-SAT Model Counting & Tensor Networks](case-studies/cs04-sharp-3sat-tensors.md) — Counting all solutions (#P-Complete), tensor-network compression, and connection to claimed 2026 ETH proofs.
- [CS-05: NP-Hard Beyond NP](case-studies/cs05-np-hard-beyond-np.md) — Problems beyond / conjectured outside NP (Optimization functions, TQBF, Halting) anchoring the verifier boundary.
- [CS-06: ETH Refutation & Lean 4 Verification Frontier](case-studies/cs06-eth-lean-frontier.md) — Oct 2026 OpenAI & Anthropic $2^{o(n)}$ Lean 4 claims, crossover limits, and formal audit methodology.

## Literature & Methodology Research
- [SAT & P vs. NP Literature Survey](research/sat-literature-survey.md) — From Cook-Levin (1971) and DPLL/CDCL to AESAT/SATLUTION (2025–2026) and the Oct 2026 ETH claims.
- [Self-Research Study: Reddit & Academic Frontier in 3-SAT](research/community-and-frontier-3sat-study.md) — Plain-English guide to M2 CDCL, M3 Tensor `#3-SAT`, Lean 4 Phase 2, plus 2026 breakthroughs (`CDCL(⊕)`, Extended Resolution, DRAT encodings, 1-RSB Survey Propagation, FTNMP, Reddit pulse).
- [VP ≠ VNP (Nov 2026 Anthropic & OpenAI Claims)](research/vp-vs-vnp-2026-analysis.md) — Plain-English breakdown of Valiant's algebraic P vs. NP conjecture (Determinant vs. Permanent), `Statement.lean` audit, and why it leaves P vs. NP open.
- [VP ≠ VNP `Statement.lean` Line-by-Line TCB Audit](research/vp-vnp-statement-audit.md) — Verbatim audit of Anthropic's 98-line `Statement.lean` (commit `918c8e2`): 0 definition loopholes found, plus 4 open review caveats.
- [OpenAI's ω = 9/4 Preprint (Nov 24, 2026) & Euclidean Tensor Geometry](research/omega-nine-fourths-2026-analysis.md) — Two-part verification analysis (verified Oct upper bound vs. unverified Nov lower bound), verbatim `MatrixExponent.lean` audit, Family 379 asymptotic spectrum unification (`ω=9/4`, `VP≠VNP`, Sunflowers), and All-Lines 3-SAT rectangular floor proof.
- [Five-Track P vs. NP Frontier Sprint (Spectrum, Sunflowers, 1-RSB SP, Certified CDCL & LP/ILP)](research/five-tracks-exploration-2026.md) — Plain-English guide, live Python benchmarks, and 15 new constructive Lean 4.14.0 theorems across all five research tracks.
- [Next Frontiers & 18-Square Packing SAT (SoS, Extended Res., Mean-Payoff NP∩coNP, Tilted-SAT & Cutting Planes)](research/next-frontiers-and-packing-sat-2026.md) — 4-way LP→SA-2→SoS-2→ILP separation, Cook `PHP_10` ER, zero-gap `NP ∩ coNP` dual certificates, `r/mathmemes/1y1eoza` Tilted-SAT & Cutting Planes (`PHP_20` in 125ms), and 18 new Lean 4 theorems (72 total at milestone).
- [H-017/H-018: Pudlák Clique–Coloring, Lean 4 ExtRes Bridge, Backbone-Tilted SAT & Hirsch/Sunflower Audits](research/h017-clique-coloring-and-backbone-tilted-2026.md) — `CC(7,5,4)` ExtRes in 179ms vs CDCL >20s timeout, live Lean 4 Cook `PHP_2` & `CC(2,2,1)` proofs (74 theorems at milestone, 0 Classical.choice), 2.33× Backbone-Tilted gain at n=100, and verbatim OpenAI `Hirsch.lean`/`FixedBase.lean` audits.
- [Path #2 Forensic Audit: OpenAI Nov 24 Lean 4 Releases (Families 379 & 380)](research/openai-nov24-forensic-lean-audit.md) — Verbatim line-by-line TCB scorecard across 5 Comparator statements (`MatrixExponent`, `VPVNP`/`Separation`, `FixedBase`, `LinearProgramming` RAM, `Hirsch`) + reproducible $\mathbb{F}_2$ formal-vs.-functional checks.
- [Three Novelty Paths Sprint: Schur/VdW Proof-Guided Encodings, Forensic Audit, `<3,3,3>` Tensor Rank Hunt & 81 Lean Theorems](research/three-novelty-paths-2026.md) — `VdW(2;4,4,35)` 1/3–2/3 AP-peak discovery (`2.82×`), `Schur(3,14)` `31.5×` speedup, autonomous `27→23` $\mathbb{F}_2$ Flip-Graph rediscovery (`1,896` non-Laderman schemes vs. isolated Laderman deg-0), `laderman_3x3_correct`, and `2.91×` faster `H-019` `checkRevTrace`.
- [The 100-Hypothesis Autonomous Self-Iteration Campaign (H-023 – H-122)](research/hundred-hypothesis-campaign-2026.md) — 10 adaptive waves (`65 confirmed`, `15 partial`, `11 surprising_twist`, `9 refuted`): C99 `-O3` Flip-Graph + Hensel/CDCL lifter beating Laderman's `nnz=153` with orbit-inequivalent connected exact-$\mathbb{Z}$ `nnz=150, deg_Z=8`, `3×3` commutator rank `20`, Quaternion rank `9`, 5-system proof-complexity matrix, true in-search `CDCL(⊕)` (`650.6×`), empirical Razborov–Rudich Natural Proofs lab, and **101 exported (`152` total) Lean 4.14.0 constructive theorems** (`CampaignTheorems.lean`, `0` `Classical.choice`).
- [Campaign 2: 200-Hypothesis Autonomous Self-Iteration (H-123 – H-322) & 180 Lean 4 Constructive Theorems](research/campaign2-200-hypotheses-2026.md) — 20 adaptive waves (`160 confirmed`, `24 surprising_twist`, `11 partial`, `5 refuted`; `322` cumulative hypotheses): C99 exact-$\mathbb{Z}$ `Quat_8` (`denom=1`), `nnz=147` `<3,3,3>`, `UT3/4/5`, zero-float Laurent Bini/Schönhage border rank, C99 `CDCL`/`CDCL(⊕)`/`VeriPB`/`DRAT`/`LRAT`/`#SAT`/`MaxSAT`/`2-QBF` certifying `R(3,5)=14`, `R(4,4)=18`, `S(4)=44`, `W(2;3,9)=77`, `W(3;3,3,3)=27`, exact `D(4)=168` `B_2=MON` + `B_2(MAJ_5)=9 < 10`, `SPD = n^4 - dim(Stab)`, Savani–von Stengel `PPAD`, Laurent `SoS-4/6`, Sparse Lanczos Adiabatic, LFKN Sum-Check, and **180 exported (`478` total) Lean 4.14.0 constructive theorems** (`Campaign2Part1`–`4`, `0` `Classical.choice`).
- [The Three P ≠ NP Barriers & Claim Audit Rubric](research/p-vs-np-barriers-rubric.md) — Visual models of Relativization (1975), Natural Proofs (1997), and Algebrization (2009), randomness (`BPP`/`RP`/PIT), and why `VP ≠ VNP` sidesteps Algebraic Natural Proofs without breaking Boolean `P ≠ NP`.
- [LLM Wiki Architecture Research](research/llm-wiki-architecture.md) — How Karpathy's LLM Wiki, MindBase, Link, and OKF inform our persistent research knowledge base.

## Decisions (ADRs)
- [ADR-001: P vs. NP Workspace Hierarchy, Dual Verification & LLM Wiki](decisions/adr-001-workspace-and-wiki.md) — Foundational architecture decisions and rejected alternatives.

## External Artifacts Linked from Wiki
- [Lean Test Environment Working Paper](../papers/lean_test_environment_paper.md)
- [Lean 4 Code Analysis](../lean/ANALYSIS.md)
- [Multi-Agent Framework & Guardrails](../agents/PROTOCOL.md)
