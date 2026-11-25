# A Dual-Verification Test Environment for P vs. NP Research: Bridging Empirical SAT Solvers with Machine-Checked Lean 4 Specifications

**Authors:** Obliviour P vs. NP Research Lab (Human Researcher & Antigravity Agents)  
**Date:** November 23, 2026  
**Repository:** `Obliviour/pnp` (`pnp-lab`)  
**Status:** Working Paper v0.1

---

## Abstract

The October 2026 release of two concurrent, AI-generated, Lean 4–checked refutations of the Exponential Time Hypothesis (ETH) exposed a sharp methodological divide in computational complexity research. On one hand, interactive theorem provers (Lean 4) now verify massive asymptotic proofs that exceed human line-by-line checking capacity, yet remain vulnerable to *statement-fidelity gaps* and *asymptotic irrelevance* (e.g., crossover thresholds beyond $2^{10^9}$ variables). On the other hand, empirical SAT solvers (DPLL, CDCL, and LLM-evolved solvers such as AESAT and SATLUTION) achieve striking practical performance yet provide no worst-case complexity guarantees. We present the architecture of **`pnp-lab`**, a dual-verification test environment organizing **P vs. NP** as a unified research domain subdivided into six targeted case studies (`3-SAT`, `2-SAT/3-XOR-SAT`, `3-Coloring Reductions`, `#3-SAT Tensor Networks`, `NP-Hard Beyond NP`, and `ETH/Lean 4`). Our environment couples (1) an empirically benchmarked Python solver and $O(m)$ certificate-parity suite, (2) a zero-`sorry` Lean 4 formal specification and axiom-audit harness, (3) a deterministic-linted 3-layer LLM Wiki for compounding research memory, and (4) an automated multi-agent gatekeeper that prevents regressions across human and AI contributors.

---

## 1. Introduction & Motivation

Understanding the $\mathbf{P}$ vs. $\mathbf{NP}$ boundary requires navigating three distinct regimes that are routinely conflated in informal discussions:

1. **The Practical Regime:** How fast do real algorithms (Matmul, DPLL, CDCL, AESAT, SATLUTION) solve structured or random instances at $n \in [10, 10^6]$?
2. **The Asymptotic Worst-Case Regime:** What is the growth rate as $n \to \infty$? Does an algorithm run in $O(n^k)$ ($\mathbf{P}$), subexponential $2^{o(n)}$ ($\neg\mathrm{ETH}$), or exponential $2^{\delta n}$?
3. **The Formal Verification Regime:** Given a purported proof or solver certificate, what mathematical guarantees are actually certified by a mechanical proof checker (Lean 4 kernel + independent kernel)?

The concurrent October 2026 ETH announcements by OpenAI (`openai/math` #378) and Anthropic (`anthropics/formal-math/eth`) demonstrated both the power and the hazard of AI-assisted formal mathematics:
- **Power:** Complex tensor-network contraction arguments for `#3-SAT` can be checked by Lean's type-theoretic kernel (and cross-checked by an independent kernel such as `nanoda`) in minutes.
- **Hazard:** Kernel acceptance guarantees only that the *formalized type* follows from Lean's axioms — not that the formalized statement matches the prose paper (e.g., $(\log\log n)^2$ in Lean vs. $\log\log n$ in manuscript), not that the input encoding is non-degenerate, and not that the algorithm is practical.

Our goal in building the **`pnp-lab` Lean Test Environment** is to unify empirical intuition, complexity-class case studies, and machine-checked formal rigor inside a single version-controlled workspace where both humans and multiple AI agents can collaborate safely.

---

## 2. System Architecture

The test environment is structured around four coupled planes:

```text
+-------------------------------------------------------------------+
|  PLANE 4: Multi-Agent Gatekeeper (`AGENTS.md`, `agent_gate.py`)   |
|  Enforces: pytest + wiki_lint + Lean hygiene + raw/ immutability  |
+-------------------------------------------------------------------+
        |                        |                        |
        v                        v                        v
+-------------------+   +---------------------+   +-----------------+
| PLANE 1: Empirical|   | PLANE 2: Formal     |   | PLANE 3: 3-Layer|
| Python Solver Lab |<->| Lean 4 Testbed      |<->| LLM Wiki Memory |
| - 3-SAT (Matmul,  |   | - PnpLab/Basic.lean |   | - raw/ (immut.) |
|   DPLL, CDCL)     |   | - PnpLab/Audit.lean |   | - wiki/ (graph) |
| - 2-SAT, 3-XOR    |   | - autoImplicit=false|   | - SCHEMA.md +   |
| - 3-Coloring red. |   | - Zero-sorry & TCB  |   |   wiki_lint.py  |
| - O(m) verifier   |   |   axiom auditing    |   |                 |
+-------------------+   +---------------------+   +-----------------+
```

### 2.1 Main Area vs. Case-Study Sub-Areas
Rather than treating 3-SAT in isolation, the architecture explicitly models **P vs. NP** as the root research area and defines **six Case Studies** (codified in `src/pnp_lab/core/types.py` and `wiki/case-studies/overview.md`):
- **CS-01 (`3-SAT`):** NP-Complete anchor exposing the $\alpha \approx 4.26$ phase transition and $O(2^n)$ Matmul RAM wall.
- **CS-02 (`2-SAT` & `3-XOR-SAT`):** P-side control group isolating forced implication graphs ($O(n+m)$) and $\mathbb{GF}(2)$ linearity ($O(n^3)$).
- **CS-03 (`Graph k-Coloring`):** Mechanical polynomial-time Karp reduction (`3-Coloring` $\le_p$ `3-SAT`).
- **CS-04 (`#3-SAT`):** Counting complexity (`#P-Complete`) and tensor-network state-space compression.
- **CS-05 (`NP-Hard Beyond NP`):** Optimization TSP/MAX-SAT, TQBF ($\mathbf{PSPACE}$-Complete), and Halting (Undecidable) — anchoring the verifier boundary.
- **CS-06 (`ETH & Lean 4 Frontier`):** Auditing machine-checked subexponential complexity claims.

---

## 3. Formal Specification Layer (`lean/PnpLab/`)

The Lean 4 testbed (`lean/PnpLab/Basic.lean`) intentionally starts from a **zero-dependency constructive core** (`autoImplicit := false`, `relaxedAutoImplicit := false`) modeling the same functional CNF semantics as our Python $O(m)$ verifier (`verifier.py`, without formalizing an $O(m)$ runtime proof or Python extraction) and aligning its core types (`Lit`, `Clause`, `CNF`, `IsKCNF`, `Satisfiable`) with `anthropics/formal-math/eth/MainResults.lean`. As of the current build, `lean/PnpLab/` spans **12 live-compiled modules** with **101 exported theorems (152 including `private` helpers)** — all verified by `lake build` and `#print axioms` (`[propext, Quot.sound]`, zero `Classical.choice`).

### 3.1 Proven Core Theorems (v0.1 `Basic.lean` Core)
1. **`verifySolution_eq_true`:** Proves exact functional equivalence between the computable Boolean verifier `verifySolution φ a = true` and the mathematical predicate `∀ c ∈ φ, ∃ l ∈ c, a l.1 = l.2`.
2. **`satisfiable_of_verify`:** Soundness bridge lifting any verified concrete assignment into `Satisfiable φ`.
3. **`sat_empty_cnf` & `unsat_of_empty_clause`:** Base cases for formalizing unit-propagation and Resolution refutation soundness.
4. **`satisfiable_tail`:** Clause-set monotonicity.

### 3.2 Threat Model & Anti-Reward-Hacking Controls
Recent Lean-proving literature (e.g., *EasyProver*, arXiv:2610.38174) documents how automated agents can "hack" Lean verification by injecting `sorry`, declaring custom axioms, exploiting `autoImplicit`, or rewriting target theorem statements. Our testbed neutralizes these vectors through four controls:
- **Frozen Specification Discipline:** Statement definitions (`Basic.lean`) are SHA-256 frozen inside `scripts/agent_gate.py`, separated from solver proofs, and audited via live `#print axioms` in `Audit.lean`.
- **Compiler Hardening:** `autoImplicit := false` and `relaxedAutoImplicit := false` in `lakefile.lean`.
- **Hardened Hygiene + Live Build Gate:** `scripts/agent_gate.py` uses a single-pass Lean comment/string lexer (blocking `-- /-` comment-ordering bypasses and nested block-comment escapes) to forbid `sorry`, `sorryAx`, `admit`, `native_decide`, any `axiom` (including `private`/`protected`), `unsafe`, `@[implemented_by]`, `@[extern]`, and `set_option autoImplicit true`, then runs `lake build` and parses every `#print axioms` line from `Audit.lean` (failing closed if `lake` is absent).
- **Dual-Kernel Ready:** Designed to mirror `anthropics/formal-math`'s Comparator + `nanoda` check when scaling to Mathlib-dependent complexity proofs.

---

## 4. Empirical Baseline & Cross-Verification Results

To ground our formal work in concrete empirical phenomena, we run `pytest` (411+ tests across solvers, reductions, formal bridges, and wiki/security integrity) and `benchmarks/run_scaling.py` (persisted verbatim to `data/benchmark_results.json`):

1. **50-Seed Solver Parity (CS-01):** Across 50 randomized 3-SAT instances ($n \in [4, 14]$ spanning under-constrained, critical $\alpha = 4.26$, and over-constrained regimes), `solve_matmul`, `solve_backtracking`, and `solve_cdcl` achieved **100% SAT/UNSAT agreement** and **100% $O(m)$ verifier pass rate**.
2. **Space vs. Search Tradeoff:** At $\alpha = 4.26$, `solve_matmul` consumed `113.01 MiB` RAM at $n = 18$ (`470.41 ms`) and hits an unrunnable OOM wall past $n = 20$ (`~500 MiB` at $n = 20$, `~752 GiB` at $n = 30$, `~1,000 TiB` at $n = 40$, `~35.25 PiB` at $n = 45$ counting all three `float32` tensors $A+B+C$), whereas `solve_backtracking` solved $n = 45$ in `107.68 ms` (`473` nodes) and `solve_cdcl` solved $n = 100$ UNSAT in `44.80 ms` (`288` conflicts).
3. **Phase Transition Peak ($n = 24$, 25 seeds/$\alpha$):** Satisfiability dropped from 100% ($\alpha \le 3.0$) through 68% ($\alpha = 4.26$) and 44% ($\alpha = 4.60$) to 0% ($\alpha = 6.0$), with median DPLL nodes peaking at 56.0 at $\alpha = 4.40$.
4. **P-Side Control Scaling (CS-02):** At $n = 500$ variables, `solve_2sat` (iterative Kosaraju SCC) completed in **`2.171 ms`** and `solve_xor_gauss` in **`26.092 ms`** — demonstrating empirically how linear implication structure and $\mathbb{GF}(2)$ algebra completely bypass the $2^n$ wall.
5. **Mechanical Reduction Verification (CS-03):** `reduce_3coloring_to_3sat` accurately translated $K_3$ (SAT), $K_4$ (UNSAT), and $C_5$ (SAT) into 3-CNF formulas whose decoded certificates passed `verify_coloring`.

---

## 5. Persistent Knowledge & Multi-Agent Governance

Inspired by Karpathy's *LLM Wiki* (April 2026) and deterministic code-linting extensions (*MindBase*, *Link v5*), all experimental evidence, literature synthesis, and Lean code audits are compiled into `wiki/` with immutable citations in `raw/sources_manifest.yaml`. Any collaborating agent must pass `scripts/agent_gate.py` — verifying unit tests, deterministic wiki link/frontmatter/log integrity, Lean axiom hygiene, and raw-source immutability — before handing off work.

---

## 6. Roadmap for Next Formal & Empirical Phases

| Phase | Empirical Track (Python) | Formal Track (Lean 4) |
| :--- | :--- | :--- |
| **Phase 1 (Complete)** | 3-SAT Matmul/DPLL, 2-SAT, 3-XOR-SAT, 3-Coloring reduction, 74 tests, scaling & phase benchmarks | `PnpLab.Basic` verifier soundness/completeness, `Audit.lean`, `ANALYSIS.md`, static gate |
| **Phase 2 (Next)** | Milestone 2: CDCL solver (2-watched literals, 1-UIP, VSIDS) solving $n = 100$ at $\alpha = 4.26$ in $< 2$s | Formalize Unit Propagation & Resolution soundness (`resolve_sound`) + DRAT proof checker in Lean 4 |
| **Phase 3** | Milestone 3: Tensor-network `#3-SAT` exact model counter ($n \le 30$, $< 500$ MB RAM) | Formalize `numSat` tensor-sum equivalence & 3-Coloring $\le_p$ 3-SAT equisatisfiability theorem |
| **Phase 4** | Milestone 5: Automated figure pipeline + live dashboard updates from CI benchmark runs | Provision `elan`/`lake` in CI to run full `lake build` + `PrintAxioms` + Comparator audit on every PR |

---

## References
1. S. A. Cook (1971), *The Complexity of Theorem-Proving Procedures*, STOC.
2. R. M. Karp (1972), *Reducibility Among Combinatorial Problems*.
3. R. Impagliazzo & R. Paturi (2001), *On the Complexity of k-SAT*, JCSS 62(2).
4. NVIDIA Research (2025), *Autonomous Code Evolution Meets NP-Completeness (SATLUTION)*, arXiv:2509.07367.
5. AESAT Authors (2026), *Bridging LLMs and SAT Solving (AE-Kissat-MAB)*, IJCAI 2026.
6. A. Karpathy (2026), *LLM Wiki*, GitHub Gist (`442a6bf555914893e9891c11519de94f`).
7. OpenAI (Oct 2026), *The Exponential Time Hypothesis is False*, `openai/math` (#378).
8. Claude / Anthropic (Oct 2026), *A $2^{o(n)}$ Time Algorithm for 3-SAT*, `anthropics/formal-math/eth`.
