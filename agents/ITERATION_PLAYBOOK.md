# `pnp-lab` Repeatable Research Iteration Playbook (8-Hour Cycle & Budget Caps)

> **Purpose:** Standardizes each recurring research iteration (recommended cadence: every ~8 hours when triggered by the human researcher or an active `/goal` / `/teamwork` session) so every pass compounds new web intelligence, Python experiments, Lean 4 formalizations, and Knowledge Graph revisits without wasting quota or breaking system invariants.

---

## 1. Platform Guardrail Transparency (Quota & Scheduling)

- **Weekly Quota Safety Rule (`>= 40%` floor):** AI agents inside the VM do **not** have programmatic API access to your Antigravity account's weekly quota percentage.
  - **Before starting a cycle:** Confirm your remaining weekly quota is comfortably above `40%` (pause new cycles immediately if remaining quota drops below `40%`).
  - **Built-in per-cycle budget cap:** Each iteration is strictly scoped to **one** bounded batch (see Section 2) so a single cycle cannot silently burn through weekly quota.
- **8-Hour Cadence:** Because the remote VM pauses between conversations, recurring 8-hour LLM iterations cannot run autonomously while the chat is idle. Trigger the next cycle manually every ~8 hours (or run `/goal` during an active session) using the prompt in Section 4.

---

## 2. Standard 4-Stage Iteration Loop (Bounded Scope)

Each iteration MUST stay within these tight per-cycle caps:

| Stage | Objective | Hard Per-Cycle Cap |
| :--- | :--- | :--- |
| **1. Web & Formal-Math Delta Scan** | Check for new verification updates, bugs, or human audits on `anthropics/formal-math` (`eth/`, `vp-vnp/`), `openai/math`, arXiv (`cs.CC` / `cs.LO`), and CS/Math Reddit threads. | Max **4–6 targeted queries**; register only verified, non-duplicate sources in `raw/sources_manifest.yaml`. |
| **2. Focused Empirical Experiment** | Add or extend **1** concrete Python experiment (e.g., `PHP_n`, `Tseitin`, `CDCL(⊕)`, WalkSAT, Determinant vs. Permanent, Survey Propagation, DRAT traces) + `pytest` parity tests. | Runtime **< 15s** total; save real measured metrics to `data/`. |
| **3. Lean 4 Formalization / Analysis** | Add **1** clean, readable, zero-bloat Lean 4 lemma/module in `lean/PnpLab/` (or update `lean/ANALYSIS.md` / `vp-vnp-statement-audit.md`) and run live `lake build` + `Audit.lean`. | **Zero `sorry`**, **zero custom `axiom`**, **zero bloat** (per `r/ArtificialInteligence` `1y40yl0` readability rule). |
| **4. Knowledge Graph Revisit & Gate** | Add new concept nodes & `?` edges in `wiki/graph/knowledge_graph.yaml`, explicitly **revisit** 1–3 earlier nodes impacted by the new interaction, sync `dashboard/knowledge_graph.html`, append to `wiki/log.md`, and run `scripts/agent_gate.py`. | **4/4 Gatekeeper PASS** mandatory before commit/push. |

---

## 3. Node Revisit Rule ("Closing the Feedback Loop")

Whenever a new experiment or paper reveals an interaction with an older node (for example, `vp-vs-vnp` clarifying `xor-gf2`, or `PHP_n` exposing the Resolution ceiling of `cdcl-frontier`):
1. Update the earlier node's `key_takeaway` and `revisited_on` / `revisit_notes` field in `wiki/graph/knowledge_graph.yaml`.
2. Add a directed `?` edge linking the new discovery back to the revisited node.
3. Update the canonical wiki page ("extend, don't duplicate").

---

## 4. Ready-to-Use 8-Hour Cycle Kickoff Prompt

When your remaining weekly quota is `> 40%`, start the next cycle with:

```text
Run one bounded research iteration following `agents/ITERATION_PLAYBOOK.md`:
1. Scan the web for new updates (since the last entry in `wiki/log.md`) on P vs. NP, 3-SAT, ETH, VP ≠ VNP Lean audits, and proof complexity.
2. Add one focused empirical experiment + pytest tests and one clean Lean 4 theorem/audit update.
3. Update `wiki/graph/knowledge_graph.yaml` (explicitly revisiting affected earlier nodes), sync the dashboard, pass `scripts/agent_gate.py` (4/4), and commit/push to `Obliviour/pnp`.
```
