# AGENTS.md — P vs. NP Research Lab (`pnp-lab`)

> **Keep this file concise (< 150 lines).** Detailed multi-agent rules live in [`agents/PROTOCOL.md`](agents/PROTOCOL.md); wiki conventions live in [`wiki/SCHEMA.md`](wiki/SCHEMA.md).

## 1. Mission & Conceptual Hierarchy
- **Main Area:** **P vs. NP** — mapping the boundary between polynomial-time solvability ($\mathbf{P}$), polynomial-time verifiability ($\mathbf{NP}$), $\mathbf{NP}$-Completeness, $\mathbf{\#P}$ counting, and $\mathbf{NP}$-Hard problems outside $\mathbf{NP}$.
- **Sub-Areas (Case Studies):** Six concrete tracks (`cs01-3sat` through `cs06-eth-lean-frontier`), cataloged in [`wiki/case-studies/overview.md`](wiki/case-studies/overview.md) and [`src/pnp_lab/core/types.py`](src/pnp_lab/core/types.py).
- **Working Style:** Visual-first mental models (switches & padlocks), concrete systems analogies (matrices, sharding, tensor networks), and strict empirical + formal verification.

## 2. Session-Start Protocol (Do This First)
1. Read [`wiki/index.md`](wiki/index.md) (content map), [`wiki/graph/knowledge_graph.yaml`](wiki/graph/knowledge_graph.yaml) (question-driven inquiry trails & open frontiers), and the tail of [`wiki/log.md`](wiki/log.md).
2. Read [`agents/PROTOCOL.md`](agents/PROTOCOL.md) if modifying multiple subsystems or handing off to another agent.
3. Never assume prior claims are uncontested — check YAML frontmatter (`status`, `superseded_by`, `disputed_by`).

## 3. Repository Map & Write Boundaries
| Path | Purpose | Mutability Rule |
| :--- | :--- | :--- |
| `raw/` | Immutable source documents & manifest | **READ-ONLY.** Never edit existing raw files; only add new raw artifacts + manifest entry. |
| `src/pnp_lab/` | Python solvers, generators, verifiers, taxonomy | **Guarded.** Never weaken `verifier.py`. New solvers must pass parity tests. |
| `tests/` | Automated `pytest` parity & wiki integrity suite | **Additive.** Never delete or skip existing assertions to make tests pass. |
| `benchmarks/` & `data/` | Scaling & phase-transition scripts + JSON output | Regenerate via `benchmarks/run_scaling.py`; never fabricate metrics. |
| `lean/` | Lean 4 formal specifications & code analysis | **Zero `sorry` / custom `axiom`** in `lean/PnpLab/`. `autoImplicit := false` required. |
| `wiki/` | 3-Layer LLM Wiki (Markdown knowledge graph) | **Extend, don't duplicate.** Must pass `scripts/wiki_lint.py` and append to `wiki/log.md`. |
| `papers/` | Working papers on formal/empirical environments | Sync numbers with `data/benchmark_results.json`. |
| `agents/` | Multi-agent roles, handoff template, guardrails | Governed via ADRs in `wiki/decisions/`. |

## 4. Essential Commands
```bash
# Run full test suite (solvers + reductions + wiki integrity)
.venv/bin/pytest -v

# Run scaling, phase-transition & P-control benchmarks
.venv/bin/python benchmarks/run_scaling.py

# Run deterministic LLM Wiki linter alone
.venv/bin/python scripts/wiki_lint.py

# MANDATORY PRE-HANDOFF GATE (must exit 0 before finishing any task)
.venv/bin/python scripts/agent_gate.py
```

## 5. Seven Non-Negotiable Invariants
1. **O(m) Verifier Truth Check:** Every SAT assignment returned by any solver must pass `verify_solution`.
2. **Cross-Solver Parity:** Any new 3-SAT solver (e.g., CDCL) must agree 100% with `solve_matmul` and `solve_backtracking` across at least 50 randomized seeds ($n = 4 \dots 14$).
3. **Immutable Raw Layer:** Agents never rewrite `raw/` source files.
4. **Zero Broken Wiki Links / Orphans:** `scripts/wiki_lint.py` must pass with `errors=0`.
5. **Lean TCB Hygiene:** Zero `sorry`, `admit`, custom `axiom`, `unsafe`, `@[implemented_by]`, or `@[extern]` in `lean/PnpLab/`.
6. **Honest Metrics Only:** Never invent benchmark timings or claim unverified theorems as proved.
7. **Gatekeeper Pass Required:** Run `scripts/agent_gate.py` at the end of every session and report its status in your handoff.
