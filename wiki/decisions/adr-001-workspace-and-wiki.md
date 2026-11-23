---
id: adr-001-workspace-and-wiki
title: "ADR-001: P vs. NP Workspace Hierarchy, Dual Verification & LLM Wiki"
category: decision
area: meta
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - karpathy-llm-wiki
  - anthropic-eth-2026
---

# ADR-001: P vs. NP Workspace Hierarchy, Dual Verification & LLM Wiki

- **Date:** 2026-11-23
- **Status:** Accepted
- **Deciders:** Human Researcher & Lead Antigravity Agent

## Context

The initial handoff (`raw/handoff_google_doc.md`) focused solely on `sat-lab` (3-SAT). As our research scope expanded, we needed:
1. A clean conceptual hierarchy treating **P vs. NP** as the main research area and **3-SAT** (plus tractable controls, reductions, `#3-SAT`, NP-Hard-outside-NP, and Lean ETH verification) as explicit **Case Studies**.
2. Persistent memory across sessions and across multiple collaborating AI agents without broken links, duplicated notes, or silent test regressions.
3. A dual verification architecture pairing empirical Python solvers with a Lean 4 formal testbed.

## Decisions

1. **Package & Area Hierarchy:** Name the package `pnp_lab` (`src/pnp_lab/`) with `core/` for P vs. NP abstractions and `case_studies/sat3/` for the active 3-SAT & reduction modules.
2. **3-Layer LLM Wiki:** Adopt Karpathy's `raw/` $\to$ `wiki/` $\to$ `SCHEMA.md` pattern backed by a deterministic Python linter (`scripts/wiki_lint.py`) enforced by `pytest`.
3. **Dual-Verification Lean Testbed:** Maintain `lean/PnpLab/` with strict zero-`sorry` and standard-axiom hygiene rules, documented in `papers/lean_test_environment_paper.md` and `lean/ANALYSIS.md`.
4. **Enforced Agent Gatekeeper:** Keep root `AGENTS.md` concise ($< 180$ lines) and require every agent to pass `scripts/agent_gate.py` before closing any task.

## Alternatives Considered & Rejected

- **Vector-DB RAG for project notes:** Rejected — adds infrastructure complexity, fails to detect cross-note contradictions, and loses version-controlled readability at $< 200$ pages.
- **Flat `sat-lab` repo without case-study taxonomy:** Rejected — obscures the critical distinction between $\mathbf{P}$, $\mathbf{NP}$-Complete, $\mathbf{\#P}$, and $\mathbf{NP}$-Hard problems outside $\mathbf{NP}$.

## Related Pages
- [P vs. NP Complexity Map](../overview/p-vs-np-map.md)
- [Case Study Matrix](../case-studies/overview.md)
- [LLM Wiki Architecture Research](../research/llm-wiki-architecture.md)
