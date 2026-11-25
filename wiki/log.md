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
