# Multi-Agent Collaboration Framework & Safety Protocol (`pnp-lab`)

> **Goal:** Enable multiple specialized AI agents (and human researchers) to join `pnp-lab` asynchronously, contribute code, proofs, benchmarks, or research notes, and **never break tests, corrupt the knowledge wiki, or smuggle unsound Lean proofs**.

---

## 1. Agent Role Topology

Every joining agent declares **one primary role** per session to prevent overlapping edits and scope drift:

| Role | Allowed Write Zones | Forbidden Zones | Primary Deliverable |
| :--- | :--- | :--- | :--- |
| **1. Solver Engineer** | `src/pnp_lab/case_studies/`, `tests/test_solvers.py`, `benchmarks/`, `data/` | `raw/`, `lean/PnpLab/`, `scripts/agent_gate.py` | New solvers (CDCL, tensor counter), generators, verified benchmarks |
| **2. Lean Formalizer** | `lean/PnpLab/`, `lean/ANALYSIS.md`, `papers/` | `raw/`, `src/pnp_lab/case_studies/sat3/verifier.py`, `scripts/agent_gate.py` | Zero-`sorry` Lean 4 specs, theorems, axiom audits |
| **3. Wiki Maintainer** | `wiki/`, `raw/sources_manifest.yaml` (append-only) | `src/`, `lean/PnpLab/`, existing files in `raw/` | Ingesting sources, resolving contradictions, updating `index.md` & `log.md` |
| **4. Research Analyst** | `wiki/research/`, `wiki/case-studies/`, `papers/`, `dashboard/` | `raw/` (existing), `src/pnp_lab/` | Literature synthesis, case-study framing, visual dashboards |
| **5. Gatekeeper / Reviewer** | Read-only audit + PR comments + `wiki/decisions/` (ADRs) | Direct edits to solver/proof logic without explicit handoff | Running `agent_gate.py`, auditing TCB & statement fidelity |

---

## 2. How We Prevent Agents from Breaking the System (Defense-in-Depth)

Inspired by 2026 agent-memory governance research (*Link v5* rule-gating, *MindBase* deterministic linting, *EasyProver* Lean anti-reward-hacking):

### Layer A — Structural Isolation (Zone Ownership)
- **`raw/` is immutable.** Ground truth can never be silently edited to match a hallucinated summary.
- **`verifier.py` is protected.** Agents implementing faster solvers cannot weaken the $O(m)$ verifier to hide bugs.
- **`lean/PnpLab/Basic.lean` is specification-frozen.** Proof modules must prove the exact exported types, never redefine `Satisfiable` to be trivially `True`.

### Layer B — Deterministic Automated Gatekeeper (`scripts/agent_gate.py`)
No agent's task is considered complete until `.venv/bin/python scripts/agent_gate.py` exits with code **0**. The gate runs four zero-LLM deterministic checks:
1. **Empirical Verification (`pytest`):** Runs all solver parity tests (50+ seeds), reduction tests, and wiki tests.
2. **Wiki Integrity (`scripts/wiki_lint.py`):** Verifies YAML frontmatter, zero broken relative links, zero orphan pages, full `index.md` coverage, valid `sources_manifest.yaml` citations, and parseable `log.md` headers.
3. **Lean 4 Hygiene Audit:** Scans `lean/lakefile.lean` (`autoImplicit := false`) and every `.lean` file in `lean/PnpLab/` to reject `sorry`, `admit`, custom `axiom`, `unsafe`, `@[implemented_by]`, and `@[extern]`.
4. **Raw Source Integrity:** Confirms every local raw artifact referenced in `raw/sources_manifest.yaml` exists and is non-empty.

### Layer C — Wiki Contradiction & Staleness Discipline
- **Extend, don't duplicate:** Before creating a new wiki file, inspect `wiki/index.md` and extend an existing canonical page whenever the topic already exists.
- **Explicit claim lineage:** If new research supersedes or disputes an earlier page, update frontmatter with `status: superseded` (`superseded_by: ...`) or `status: disputed` (`disputed_by: ...`).
- **Episodic trail:** Append every meaningful session outcome to `wiki/log.md` (`## [YYYY-MM-DD] <op> | <title>`).

### Layer D — Git & Branching Hygiene
- Work on scoped feature branches (e.g., `feat/cdcl-solver`, `lean/resolution-soundness`, `wiki/ingest-paper-xyz`) when collaborating concurrently.
- Never force-push (`git push --force`), never reset shared history, and never commit `.venv/` or temporary files.

---

## 3. Session Workflow Checklist

### Before Editing
- [ ] Read `AGENTS.md`, `wiki/index.md`, and the last 5 entries of `wiki/log.md` (`grep "^## \[" wiki/log.md | tail -5`).
- [ ] Identify your Role from Section 1 and confirm your edits stay within your Write Zone.
- [ ] Run `.venv/bin/python scripts/agent_gate.py` once to confirm baseline health.

### Before Finishing / Handing Off
- [ ] Add unit tests for any new solver, generator, or reduction.
- [ ] Update relevant `wiki/` canonical pages and append an entry to `wiki/log.md`.
- [ ] Run `.venv/bin/python scripts/agent_gate.py` and confirm **4/4 checks PASS**.
- [ ] Produce a concise handoff using [`agents/HANDOFF_TEMPLATE.md`](HANDOFF_TEMPLATE.md).
