---
id: inquiry-knowledge-graph
title: "Question-Driven Inquiry Knowledge Graph"
category: overview
area: p-vs-np
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - karpathy-llm-wiki
  - anthropic-eth-2026
  - openai-eth-2026
---

# Question-Driven Inquiry Knowledge Graph

> **Core Idea:** Every **node** is a concept, mechanism, solver, barrier, or formal proof we have explored; every **directed edge** is the exact **question** that led us from one area to the next—or an **open question** waiting for us to revisit later.

## 1. Why Questions Are the Edges

Traditional documentation records *what* we found, but loses *why we thought to look there* and *what follow-up questions popped up along the way*. By storing our inquiry graph explicitly in [`wiki/graph/knowledge_graph.yaml`](../graph/knowledge_graph.yaml), both humans and joining AI agents can trace any research thread backward (*"What question sparked this?"*) and forward (*"What questions came out of this, and which ones are still open?"*).

## 2. Example Thread: Linear Matrix Multiplication (`linear-matmul`)

Walking the graph around **All-Lines Linear Matmul ($\mathbf{A} \cdot \mathbf{B} = \mathbf{C}$)** shows how one idea connects five distinct areas:

- **Incoming Questions (What generated this node?):**
  1. From *Sparse Matrix & Column-Lock* → *"Can we test ALL $2^n$ switch settings at once using a single linear matrix multiplication?"*
  2. From *Self-Attention & KV-Cache Analogy* → *"If we flatten all parallel attention/search lines into one dense matrix, what exact matrix equation do we get?"*
- **Outgoing Questions (What came out of it?):**
  1. → *O($2^n$) RAM Explosion Wall* `[answered]`: *"What breaks when we scale All-Lines Linear Matmul past $n = 18\text{–}20$?"*
  2. → *Distributed Sharding ($\log_2 K$ Limit)* `[answered]`: *"What if we shard those $2^n$ Matmul columns across 1,000,000 GPUs in parallel?"*
  3. → *DPLL Backtracking + Unit Propagation* `[answered]`: *"Instead of materializing all $2^n$ lines in RAM, what happens if we explore one branch at a time and force unit clauses?"*
  4. → *#3-SAT & Tensor-Network Contraction* `[partial]`: *"Can we keep the linear-algebra viewpoint without building $B_{(2n \times 2^n)}$ by contracting small local tensors instead?"*
  5. → *Open: Low-Rank / Structured GPU SAT* `[open]`: *"Within structured linear-algebraic SAT, can low-rank / sparse block factorization or XOR-subsystem extraction beat brute force on real benchmarks?"*

## 3. Graph Schema & Automated Validation

The canonical graph file (`wiki/graph/knowledge_graph.yaml`) is deterministically validated by `scripts/wiki_lint.py` (and `scripts/agent_gate.py`):
- Zero duplicate node IDs or edge IDs.
- Zero dangling edge endpoints (`from` / `to` must exist in `nodes`).
- Zero disconnected/isolated nodes.
- Every edge must carry a real question ending in `?` and a status in `{answered, partial, open}`.
- Every `wiki_page` and `code_ref` path referenced on a node must exist in the repository.

## 4. How Agents Update the Graph

Whenever a research session explores a new concept or uncovers a new follow-up question:
1. Add or update the corresponding node/edge in `wiki/graph/knowledge_graph.yaml`.
2. Mark open questions with `status: open` (and `kind: open_frontier` if it represents an unexplored territory).
3. Run `.venv/bin/python scripts/agent_gate.py` to confirm zero broken graph links or dangling references.

## Related Pages
- [P vs. NP Complexity Map](p-vs-np-map.md)
- [Exploration History & Baseline Synthesis](exploration-history.md)
- [Case Study Matrix](../case-studies/overview.md)
- [LLM Wiki Architecture Research](../research/llm-wiki-architecture.md)
