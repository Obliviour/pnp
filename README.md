# `pnp-lab` — P vs. NP Research Lab, Case Studies, Lean 4 Testbed & LLM Wiki

An integrated research workspace exploring the **P vs. NP** problem (**Main Area**) through six structured **Case Studies (Sub-Areas)** led by **3-SAT**, pairing visual systems intuition with empirically tested Python solvers, a machine-checkable Lean 4 verification testbed, a 3-layer compounding LLM Wiki, and a multi-agent governance framework.

## Headline Breakthrough (Dec 28, 2026)

> **World Record — Seven-Dimensional Real $G_2$ Cross Product:** We strictly improve the published real tensor-rank upper bound for $\varphi(u, v) = \operatorname{Im}(u v)$ on $\mathbb{R}^7 = \operatorname{Im}(\mathbb{O})$ from Pullagurla (Nov 25, 2026, $15 \le R_{\mathbb{R}}(\varphi) \le 19$, numerical Krawczyk with no closed form) to **$15 \le R_{\mathbb{R}}(\varphi) \le \mathbf{18}$** via an **exact, zero-float, closed-form decomposition** over the totally real biquadratic field $\mathbb{Q}(\sqrt{65}, \sqrt{1081}) \subset \mathbb{R}$ (`343 / 343` Brent equations verified with `0` mismatches, `121 / 378` exact zeros, `272 / 378` rational coordinates), formally kernel-certified in pure-kernel **Lean 4.14.0** (`0 sorry`, `0 Classical.choice`, `0 native_decide`).
>
> - **Preprint (Markdown & LaTeX):** [`papers/g2_cross_product_rank18_2026.md`](papers/g2_cross_product_rank18_2026.md) · [`papers/g2_cross_product_rank18_2026.tex`](papers/g2_cross_product_rank18_2026.tex)
> - **Lean 4 Formal Proof:** [`lean/PnpLab/WorldRecordTensors.lean`](lean/PnpLab/WorldRecordTensors.lean) (`phi7_real_rank18_universal`, `phi7_lagrange_tensor_exact`, `phi7_f2_rank18_basis_exact`, `octonion_zorn_iso_exact`)
> - **Exact Zero-Float Witness & Verifier:** [`data/world_record_g2_phi_r18_2026.json`](data/world_record_g2_phi_r18_2026.json) · [`src/pnp_lab/case_studies/algebraic/world_record_g2_tensors.py`](src/pnp_lab/case_studies/algebraic/world_record_g2_tensors.py)

## Repository Architecture

| Directory / File | Purpose |
| :--- | :--- |
| [`AGENTS.md`](AGENTS.md) & [`agents/PROTOCOL.md`](agents/PROTOCOL.md) | Multi-agent onboarding, role boundaries, handoff template, and safety guardrails |
| [`src/pnp_lab/`](src/pnp_lab/) | Core P vs. NP taxonomy + solvers (`matmul.py`, `dpll.py`, `two_sat.py`, `xor_gauss.py`), algebraic tensor verifiers (`world_record_g2_tensors.py`), Karp reduction (`3-Coloring -> 3-SAT`), and $O(m)$ verifiers |
| [`tests/`](tests/) | Automated `pytest` suite (solver parity, reductions, world-record exact tensor verification, Wiki lint & Lean TCB hygiene) |
| [`benchmarks/run_scaling.py`](benchmarks/run_scaling.py) | Scaling, $\alpha \approx 4.26$ phase-transition sweep, and P-control benchmarks (`data/benchmark_results.json`) |
| [`raw/`](raw/) | **Layer 1 (Immutable):** Archived Google Doc handoff + curated external source manifest |
| [`wiki/`](wiki/) | **Layer 2 (Compounding):** Interlinked Markdown LLM Wiki (`index.md`, `log.md`, `SCHEMA.md`, `overview/`, `case-studies/`, `research/`, `decisions/`) |
| [`lean/`](lean/) | Lean 4.14.0 constructive formalization (`607` exported / `1,361` total theorems across `37` files; `0 Classical.choice`, `0 sorry`, `0 native_decide`) |
| [`papers/`](papers/) | Publishable preprints (`g2_cross_product_rank18_2026.{md,tex}`, `lean_test_environment_paper.md`) |
| [`scripts/`](scripts/) | Deterministic `wiki_lint.py` and unified `agent_gate.py` |
| [`dashboard/index.html`](dashboard/index.html) | Interactive visual research dashboard & Inquiry Knowledge Graph |

## Quickstart

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run the unified multi-agent gatekeeper (tests + wiki lint + Lean hygiene + raw integrity)
.venv/bin/python scripts/agent_gate.py

# Re-run empirical scaling & phase-transition benchmarks
.venv/bin/python benchmarks/run_scaling.py
```
