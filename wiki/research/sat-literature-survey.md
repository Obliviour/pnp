---
id: sat-literature-survey
title: "SAT & P vs. NP Research Literature Survey"
category: research
area: p-vs-np
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - cook-1971-karp-1972
  - impagliazzo-paturi-2001
  - aesat-ijcai-2026
  - satlution-arxiv-2025
  - openai-eth-2026
  - anthropic-eth-2026
---

# SAT & P vs. NP Research Literature Survey

This survey synthesizes the major theoretical, algorithmic, and AI-assisted breakthroughs conducted *through SAT* to understand P vs. NP.

## 1. Foundations of NP-Completeness (1971–1972)
- **Cook-Levin Theorem (1971):** Stephen Cook (and independently Leonid Levin) proved that Boolean Satisfiability (SAT) is NP-Complete by encoding the execution tableau of any nondeterministic polynomial-time Turing machine into a CNF formula.
- **Karp's 21 NP-Complete Problems (1972):** Richard Karp demonstrated that 3-SAT reduces in polynomial time to Clique, Vertex Cover, 3-Coloring, Hamiltonian Cycle, Subset Sum, and 16 other central combinatorial problems — turning SAT into the universal lens for studying P vs. NP. See [CS-03: Graph k-Coloring](../case-studies/cs03-graph-coloring-reduction.md).

## 2. Practical SAT Solving Revolutions (1962–2024)
- **DPLL (Davis-Putnam-Logemann-Loveland, 1962):** Backtracking + Unit Propagation + Pure Literal Elimination. Avoids $O(2^n)$ space at the cost of worst-case exponential tree depth. Implemented in our baseline `dpll.py`.
- **CDCL (GRASP 1996, Chaff 2001, MiniSat 2003, CaDiCaL / Kissat):** Added Conflict-Driven Clause Learning (1-UIP), non-chronological backjumping, 2-watched literals, VSIDS/EVSIDS variable scoring, and Luby/glucose restarts. Transformed SAT into an industrial verification engine capable of solving million-variable hardware/software instances.
- **Phase Transitions & Proof Complexity:** Random 3-SAT exhibits a sharp satisfiability threshold near $\alpha \approx 4.26$ (Mitchell-Selman-Levesque 1992; Ding-Sly-Sun 2015 proved the sharp threshold for large $k$). Meanwhile, Haken (1985) and Ben-Sasson–Wigderson proved exponential *Resolution* lower bounds (e.g., Pigeonhole Principle), explaining why CDCL cannot break worst-case exponential complexity on crafted instances.

## 3. Fine-Grained Complexity & The Exponential Time Hypothesis (1999–2025)
- **ETH (Impagliazzo & Paturi, 1999/2001):** Conjectured that 3-SAT cannot be solved in subexponential time $2^{o(n)}$ (i.e., $s_3 > 0$ where $s_k = \inf \{ \delta : k\text{-SAT} \in O(2^{\delta n}) \}$).
- **SETH (Strong ETH):** Conjectured that as $k \to \infty$, $s_k \to 1$.
- **Classical Pre-2026 Worst-Case Bounds for 3-SAT:** Schöning's randomized local search ($O(1.334^n)$), PPSZ (Paturi-Pudlák-Saks-Zane, refined down to $\approx 1.307^n$), and deterministic derandomizations — all firmly $2^{\delta n}$ with $\delta > 0.38$.

## 4. AI-Evolved Practical SAT Solvers (2025–2026)
- **AESAT / AE-Kissat-MAB (IJCAI 2026):** Used LLM-driven automated heuristic evolution on top of `Kissat-MAB`. Its derivative `AE-Kissat-MAB` won the Main Track of the **2025 International SAT Competition**, marking the first time an LLM-evolved heuristic solver won the flagship competition.
- **SATLUTION (NVIDIA Research, arXiv:2509.07367, Sep 2025):** Autonomous full-codebase LLM evolution of C/C++ CDCL solvers with automated correctness verification, outperforming both 2024 and 2025 SAT Competition champions on PAR-2 scores.
- **Takeaway for P vs. NP:** AI-evolved solvers push *practical* runtime boundaries dramatically on structured benchmarks, but still operate inside CDCL/Resolution proof systems and do not resolve worst-case P vs. NP.

## 5. AI-Discovered Subexponential #3-SAT Proofs in Lean 4 (October 2026)
- **Concurrent Claims (Oct 26–27, 2026):** Both OpenAI (`openai/math`, item 378) and Anthropic (`anthropics/formal-math/eth`, authored by Claude) independently released papers and **Lean 4 machine-checked proofs** claiming a deterministic $2^{o(n)}$ algorithm for `#3-SAT` (counting satisfying assignments), refuting ETH:
  - **Anthropic (`MainTheorem`):** $2^{O(\min\{km/\sqrt{\log m},\; k^2 n \log\log n / \sqrt{\log n}\})}$ via grid tensor-network contraction and SWAP-singlet rank decomposition.
  - **OpenAI (`378.md`):** Lean-verified bound $2^{O_k(n (\log\log n)^2 / \sqrt{\log n})}$ (and sharper $2^{O_k(n \log\log n / \sqrt{\log n})}$ in the Oct 25 manuscript) in polynomial space.
- **Academic Status (as of Nov 2026):** Independent review led by Russell Impagliazzo, Ramamohan Paturi, and Ryan Williams is ongoing; their involvement is explicitly *not yet certification*. Dias & Lima noted that practical crossover against $2^n$ occurs only above $\sim 2^{10^9}$ variables.
- Deep dive: [CS-06: ETH & Lean 4 Frontier](../case-studies/cs06-eth-lean-frontier.md) and [Lean 4 Code Analysis](../../lean/ANALYSIS.md).
