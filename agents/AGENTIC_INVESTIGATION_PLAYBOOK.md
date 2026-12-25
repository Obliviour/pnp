# Agentic Frontier Investigation Playbook (`pnp-lab`)

> **How to trigger:** Tell your coding agent (Antigravity / Neon) *"run an agentic investigation on [topic]"*, *"do a blindspot pass and run 30 experiments"*, or *"trigger the frontier investigator"* — no GitHub Actions API secrets required.

## 1. Why This Protocol Exists (Lessons from 2025–2026 Autonomous Research)

Recent empirical studies of autonomous AI scientists converge on five hard-won engineering truths:

| System / Paper | Core Lesson | How `pnp-lab` Applies It |
| :--- | :--- | :--- |
| **Google AI Co-Scientist** (`arXiv:2502.18864`, 2025) | Multi-agent **Generation → Reflection → Elo Tournament → Proximity → Evolution → Meta-review** focuses compute on ideas that survive criticism. | Stage 1 forces candidate hypotheses through a 5-criterion tournament before writing code. |
| **Karpathy `autoresearch`** (Mar 2026) | A minimal **Keep-or-Revert loop** against an **immutable scorer** + **fixed compute budget** prevents brute-force gaming, yet undirected runs see only a ~2.8% hit rate. | Stage 2–3 pairs fixed-budget micro-experiments with immutable verifiers (`verify_solution`, Lean 4 kernel, held-out seeds). |
| **Bilevel Autoresearch** (`arXiv:2603.23420`, Jun 2026) | Parameter tweaking stalls; an **outer meta-loop that injects new search mechanisms** achieved a **5× gain** by breaking LLM priors. | Stage 4 audits stalled waves and swaps *mechanisms* (e.g., new invariants, proof systems, or solver heuristics), not just hyperparameters. |
| **ScientistOne / Chain-of-Evidence** (`arXiv:2605.26340`, May 2026) | Baseline research agents hallucinate up to 21% of citations and fail score verification up to 58% of the time; **Chain-of-Evidence (CoE) Audits** eliminate these failures. | Stage 5 enforces 4 CoE checks: Score Verification, Spec Compliance, Reference Verification (`raw/sources_manifest.yaml`), and Method-Code Alignment. |
| **4-Quadrant Blindspot Pass** (`AutoResearch AI` `arXiv:2605.23204` + practitioner guides, 2026) | When a human explores an **unfamiliar domain**, micromanaging the *how* degrades agent output; instead, constrain the **interaction protocol** and run a **Blindspot Pass** first. | Stage 0 maps Known Knowns, Known Unknowns, Unknown Knowns, and Unknown Unknowns (0%-coverage frontiers + fresh arXiv leads). |

---

## 2. How to Trigger the Agent Effectively (For Non-Experts Exploring Unfamiliar Domains)

When you don't know the deep math of a field yet, **you don't need to know the answers — you only need to set the compass and the truth-checks:**

1. **Ask for a Blindspot Pass first:** *"What are the unknown unknowns we haven't tested yet, and what broke in the literature in the last 90 days?"*
2. **Demand Falsification Criteria before Code:** *"Give me hypotheses that could genuinely fail (`refuted` or `surprising_twist`), not rubber-stamp confirmations."*
3. **Anchor to Cheap, Honest Oracles:** Require exact verification (`verify_solution`, exact algebra, held-out test splits, permutation nulls, or Lean 4 proofs) so the agent cannot fool itself with persuasive prose.
4. **Steer via Analogies & Lenses, not Formulas:** Asking *"look at this geometrically"* (Campaign 5) or *"check where algebraic proofs break in Boolean circuits"* (Campaign 6) shifts the agent into high-yield orthogonal search spaces.
5. **Require an ELI5 + Knowledge Graph Handoff:** Every sprint must translate its deepest discoveries back into visual intuition and update [`wiki/graph/knowledge_graph.yaml`](../wiki/graph/knowledge_graph.yaml).

---

## 3. Standard 6-Stage Sprint Checklist

1. **Stage 0 (Blindspot Pass):** Scan live literature + audit `hypothesis_ledger.yaml` domain gaps; append new primary references to `raw/sources_manifest.yaml`.
2. **Stage 1 (Elo Tournament):** Propose & filter hypotheses on 5 criteria (`Systematic`, `General`, `Surprising`, `Oracle-Falsifiable`, `Non-Trivial`).
3. **Stage 2 (Immutable Oracle):** Lock verifier, fixed budget, and held-out / null controls.
4. **Stage 3 (Empirical Execution):** Run 10–50 deterministic experiments → save JSON under `data/campaign_N_*/`.
5. **Stage 4 (Bilevel Meta-Review + Lean 4):** Identify mechanism wins vs walls; formalize the cleanest structural lemmas in `lean/PnpLab/` (zero `sorry`, zero `Classical.choice`, zero `native_decide`).
6. **Stage 5 (CoE Audit & Gatekeeper):** Update `wiki/`, `hypothesis_ledger.yaml`, `knowledge_graph.yaml`, and `dashboard/knowledge_graph.html`; pass 4/4 `scripts/agent_gate.py`; commit & push.
