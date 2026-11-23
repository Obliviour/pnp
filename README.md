# `pnp-lab` — P vs. NP Research Lab, Case Studies, Lean 4 Testbed & LLM Wiki

An integrated research workspace exploring the **P vs. NP** problem (**Main Area**) through six structured **Case Studies (Sub-Areas)** led by **3-SAT**, pairing visual systems intuition with empirically tested Python solvers, a machine-checkable Lean 4 verification testbed, a 3-layer compounding LLM Wiki, and a multi-agent governance framework.

## Repository Architecture

| Directory / File | Purpose |
| :--- | :--- |
| [`AGENTS.md`](AGENTS.md) & [`agents/PROTOCOL.md`](agents/PROTOCOL.md) | Multi-agent onboarding, role boundaries, handoff template, and safety guardrails |
| [`src/pnp_lab/`](src/pnp_lab/) | Core P vs. NP taxonomy + solvers (`matmul.py`, `dpll.py`, `two_sat.py`, `xor_gauss.py`), generators, Karp reduction (`3-Coloring -> 3-SAT`), and $O(m)$ verifiers |
| [`tests/`](tests/) | Automated `pytest` suite (50-seed Matmul/DPLL parity, 2-SAT, 3-XOR-SAT, 3-Coloring reduction, Wiki lint & Lean TCB hygiene) |
| [`benchmarks/run_scaling.py`](benchmarks/run_scaling.py) | Scaling, $\alpha \approx 4.26$ phase-transition sweep, and P-control benchmarks (`data/benchmark_results.json`) |
| [`raw/`](raw/) | **Layer 1 (Immutable):** Archived Google Doc handoff + curated external source manifest |
| [`wiki/`](wiki/) | **Layer 2 (Compounding):** Interlinked Markdown LLM Wiki (`index.md`, `log.md`, `SCHEMA.md`, `overview/`, `case-studies/`, `research/`, `decisions/`) |
| [`lean/`](lean/) | Lean 4 specification core (`PnpLab/Basic.lean`, `Audit.lean`) + deep analysis of Oct 2026 ETH proofs (`lean/ANALYSIS.md`) |
| [`papers/lean_test_environment_paper.md`](papers/lean_test_environment_paper.md) | Working paper on our dual-verification Lean 4 + empirical Python test environment |
| [`scripts/`](scripts/) | Deterministic `wiki_lint.py` and unified `agent_gate.py` |
| [`dashboard/index.html`](dashboard/index.html) | Interactive visual research dashboard |

## Quickstart

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run the unified multi-agent gatekeeper (tests + wiki lint + Lean hygiene + raw integrity)
.venv/bin/python scripts/agent_gate.py

# Re-run empirical scaling & phase-transition benchmarks
.venv/bin/python benchmarks/run_scaling.py
```
