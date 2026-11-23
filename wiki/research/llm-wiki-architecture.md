---
id: llm-wiki-architecture
title: "LLM Wiki Architecture Research & Design Rationale"
category: research
area: meta
status: active
updated: "2026-11-23"
sources:
  - karpathy-llm-wiki
  - handoff-google-doc
---

# LLM Wiki Architecture Research & Design Rationale

## 1. Why Standard RAG Breaks Down for Long-Running Research

In conventional Retrieval-Augmented Generation (RAG), raw documents are chunked and embedded into a vector database. Every time an agent or human asks a question, the LLM retrieves isolated chunks and **rediscovers synthesis from scratch**. Nothing accumulates: contradictions between session 1 and session 12 remain invisible, cross-references never form, and architectural lessons evaporate into chat history.

## 2. Synthesis of 2026 Online LLM Wiki Research

Our wiki design integrates four complementary findings from the 2026 LLM Wiki ecosystem:

1. **Andrej Karpathy's LLM Wiki Pattern (April 2026):**
   - **Three layers:** Immutable `raw/` sources $\to$ agent-compiled `wiki/` Markdown graph $\to$ governing `SCHEMA.md` / `AGENTS.md`.
   - **Three operations:** `Ingest` (compile sources into canonical entity/concept pages), `Query` (read `index.md` first, drill down, file valuable answers back into the wiki), and `Lint` (periodic health checks for orphans, gaps, and contradictions).
   - **Two navigation primitives:** `index.md` (content-oriented catalog) and `log.md` (chronological append-only audit trail). At research-lab scale ($\sim 10$–$200$ pages), `index.md` + structured Markdown outperforms vector RAG with zero external infrastructure.

2. **AAIF Memory Taxonomy (June 2026):**
   - Maps wiki artifacts to distinct cognitive memory types: *Semantic* (`overview/`), *Entity* (`case-studies/`), *Episodic* (`log.md`), *Summary* (`research/`), and *Procedural* (`SCHEMA.md`, `AGENTS.md`).

3. **Deterministic Code-Level Linting (MindBase / Link v5, Oct 2026):**
   - LLMs hallucinate during self-audits ("I think this link exists"). Therefore, structural checks must be **computed in code, never guessed by an LLM**: broken relative links, orphan pages, missing frontmatter, stale code references, and unknown source citations are checked deterministically by `scripts/wiki_lint.py`.
   - **Extend, don't duplicate:** New findings should enrich canonical pages rather than spawning fragmented note clones.
   - **Claim lineage:** Superseded or scientifically disputed findings (such as uncertified Oct 2026 ETH proofs) carry explicit `status` and `disputed_by`/`superseded_by` metadata so newer truth ranks first.

4. **Human-Directed Curation (Nimbalyst Insight, Oct 2026):**
   - The wiki must stay concise, high-signal, and readable by the human researcher directing multiple agents — prioritizing *decisions, open questions, benchmark evidence, and mental models* over raw transcript dumps.

## 3. How This Applies to `pnp-lab`

- Every research area (**P vs. NP** main area, **6 Case Studies**, **Lean 4 formalization**, **SAT benchmarks**) has one canonical page in `wiki/`.
- `scripts/wiki_lint.py` runs inside `pytest` (`tests/test_wiki_integrity.py`) and inside `scripts/agent_gate.py`, making wiki health an enforceable CI invariant rather than a suggestion.

## Related Pages
- [Wiki Operating Schema](../SCHEMA.md)
- [ADR-001: Workspace & Wiki Architecture](../decisions/adr-001-workspace-and-wiki.md)
- [P vs. NP Complexity Map](../overview/p-vs-np-map.md)
