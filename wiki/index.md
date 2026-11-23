# P vs. NP Research Lab — Wiki Index

> **Navigation Rule for Agents:** Always read this index first to locate canonical pages before opening deep files or editing the wiki. Follow [SCHEMA.md](SCHEMA.md).

## Main Area: P vs. NP Overview
- [P vs. NP Complexity Map](overview/p-vs-np-map.md) — Core hierarchy (P, NP, NP-Complete, #P, PSPACE, NP-Hard) and the overarching research question.
- [Exploration History & Baseline Synthesis](overview/exploration-history.md) — Complete synthesis of our visual mental models, systems analogies, and live measured benchmark results.
- [Question-Driven Inquiry Knowledge Graph](overview/knowledge-graph.md) — Concept nodes linked by the exact driving questions (`wiki/graph/knowledge_graph.yaml`) tracking explored trails and open frontiers.

## Sub-Areas: P vs. NP Case Studies
- [Case Study Matrix — What Each Case Study Teaches](case-studies/overview.md) — Master comparative table of all 6 case studies and the exact phenomenon each isolates.
- [CS-01: 3-SAT (Switches & Padlocks)](case-studies/cs01-3sat.md) — Canonical NP-Complete sub-area: computational cliff, $\alpha \approx 4.26$ phase transition, Matmul RAM wall vs. DPLL.
- [CS-02: 2-SAT & 3-XOR-SAT (P-Side Control Group)](case-studies/cs02-tractable-twins.md) — Structural twins in P via implication graphs (Tarjan/Kosaraju SCC) and $\mathbb{GF}(2)$ Gaussian elimination.
- [CS-03: Graph k-Coloring & Polynomial Reductions](case-studies/cs03-graph-coloring-reduction.md) — Concrete Karp reduction from 3-Coloring to 3-SAT proving cross-domain NP-Completeness.
- [CS-04: #3-SAT Model Counting & Tensor Networks](case-studies/cs04-sharp-3sat-tensors.md) — Counting all solutions (#P-Complete), tensor-network compression, and connection to 2026 ETH proofs.
- [CS-05: NP-Hard Beyond NP](case-studies/cs05-np-hard-beyond-np.md) — Problems strictly outside NP (Optimization TSP/MAX-SAT, TQBF, Halting) where no polynomial verifier exists.
- [CS-06: ETH Refutation & Lean 4 Verification Frontier](case-studies/cs06-eth-lean-frontier.md) — Oct 2026 OpenAI & Anthropic $2^{o(n)}$ Lean 4 claims, crossover limits, and formal audit methodology.

## Literature & Methodology Research
- [SAT & P vs. NP Literature Survey](research/sat-literature-survey.md) — From Cook-Levin (1971) and DPLL/CDCL to AESAT/SATLUTION (2025–2026) and the Oct 2026 ETH claims.
- [LLM Wiki Architecture Research](research/llm-wiki-architecture.md) — How Karpathy's LLM Wiki, MindBase, Link, and OKF inform our persistent research knowledge base.

## Decisions (ADRs)
- [ADR-001: P vs. NP Workspace Hierarchy, Dual Verification & LLM Wiki](decisions/adr-001-workspace-and-wiki.md) — Foundational architecture decisions and rejected alternatives.

## External Artifacts Linked from Wiki
- [Lean Test Environment Working Paper](../papers/lean_test_environment_paper.md)
- [Lean 4 Code Analysis](../lean/ANALYSIS.md)
- [Multi-Agent Framework & Guardrails](../agents/PROTOCOL.md)
