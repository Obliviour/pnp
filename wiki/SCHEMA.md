# LLM Wiki Schema & Operating Manual (Layer 3)

This repository implements a **3-Layer Compounding LLM Wiki**, adapted from Andrej Karpathy's *LLM Wiki* architecture (April 2026) and strengthened with deterministic linting practices from *MindBase*, *Link*, and *Open Knowledge Format (OKF)*.

## 1. Three-Layer Architecture

| Layer | Directory | Ownership | Mutability |
| :--- | :--- | :--- | :--- |
| **Layer 1: Raw Sources** | `raw/` | Human curator | **Immutable.** Agents read only; never edit or delete raw sources. |
| **Layer 2: Compiled Wiki** | `wiki/` | AI agents + human review | **Compounding.** Continuously updated on ingest, query, and lint. |
| **Layer 3: Schema & Linters** | `wiki/SCHEMA.md`, `scripts/wiki_lint.py`, `AGENTS.md` | Co-evolved by human & agents | **Governed.** Changes require ADR or explicit approval. |

## 2. Memory Functions Mapped to Wiki Directories

- **Overview / Semantic Memory (`wiki/overview/`):** Durable conceptual frameworks (P vs. NP map, exploration synthesis).
- **Entity / Sub-Area Memory (`wiki/case-studies/`):** Canonical pages for each P vs. NP Case Study (`cs01` through `cs06`).
- **Literature & Synthesis Memory (`wiki/research/`):** Cross-source research surveys (SAT literature, LLM Wiki methodology).
- **Decision Memory (`wiki/decisions/`):** Architectural Decision Records (ADRs) capturing *who decided what, when, and what alternatives were rejected*.
- **Navigation (`wiki/index.md`):** Content-oriented catalog with one-line summaries. Agents read `wiki/index.md` first before opening deep pages.
- **Inquiry Graph (`wiki/graph/knowledge_graph.yaml`):** Directed graph of learned concept **nodes** connected by **question edges** (`answered`, `partial`, `open`), capturing *what question led here* and *what follow-up questions emerged*.
- **Episodic Memory (`wiki/log.md`):** Append-only chronological record of every `ingest`, `query`, `lint`, and `benchmark` run.

## 3. Mandatory YAML Frontmatter

Every markdown file inside `wiki/` (except `index.md`, `log.md`, and `SCHEMA.md`) MUST begin with YAML frontmatter containing:

```yaml
---
id: unique-kebab-case-id
title: "Human Readable Page Title"
category: overview | case-study | research | decision
area: p-vs-np | cs01-3sat | cs02-tractable-twins | cs03-graph-coloring | cs04-sharp-3sat | cs05-np-hard-beyond-np | cs06-eth-lean-frontier | meta
status: active | draft | superseded | disputed
updated: "YYYY-MM-DD"
sources:
  - handoff-google-doc
---
```

Optional lineage keys when knowledge changes:
- `superseded_by: <page-id>` — marks an older claim explicitly superseded so agents never serve stale conclusions first.
- `disputed_by: <source-id>` — flags active scientific controversy (e.g., pending peer review of Oct 2026 ETH refutation claims).

## 4. Core Operations

### A. Ingest (`raw/` -> `wiki/`)
1. Place the immutable artifact or manifest entry in `raw/`.
2. **Extend, don't duplicate:** Check `wiki/index.md` first. Update existing canonical pages instead of creating redundant notes.
3. Add explicit relative Markdown links (`[Title](../path/to/page.md)`) between related pages.
4. Update `wiki/index.md` if a new page was created.
5. Append an entry to `wiki/log.md` using the exact prefix format:
   `## [YYYY-MM-DD] ingest | <Short Title>`

### B. Query (Synthesis & Write-Back)
1. Start by reading `wiki/index.md` to locate the 2–5 relevant canonical pages.
2. Synthesize an answer citing exact wiki pages, benchmark JSON data, or Lean files.
3. If the query produces a durable comparison, case study insight, or design decision, file it back into `wiki/` and log `## [YYYY-MM-DD] query | <Short Title>`.

### C. Lint (Deterministic + Semantic Health Check)
1. **Deterministic code check (mandatory):** Run `python3 scripts/wiki_lint.py` (zero LLM guesswork). It verifies:
   - Valid YAML frontmatter and required fields on all wiki pages
   - Zero broken relative Markdown links (`[label](target.md)`)
   - Every wiki page is cataloged in `wiki/index.md`
   - Zero orphan pages (every page has at least one inbound link from `index.md` or a sibling page)
   - Every `sources:` ID exists in `raw/sources_manifest.yaml`
   - `wiki/log.md` entries follow the parseable `## [YYYY-MM-DD] <op> | <title>` grammar
2. **Semantic audit (periodic):** Review pages for contradictions, outdated benchmark numbers vs. `data/benchmark_results.json`, or missing case studies. Log `## [YYYY-MM-DD] lint | <Summary>`.
