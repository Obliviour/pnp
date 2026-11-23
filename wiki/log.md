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
