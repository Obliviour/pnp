---
id: exploration-history
title: "Exploration History & Baseline Synthesis"
category: overview
area: p-vs-np
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - anthropic-eth-2026
  - openai-eth-2026
  - aesat-ijcai-2026
  - satlution-arxiv-2025
---

# Exploration History & Baseline Synthesis

This page records the full progression of our P vs. NP exploration migrated from `raw/handoff_google_doc.md` into the executable `pnp-lab` repository, combining our **visual-first mental models**, **systems engineering analogies**, and **empirical benchmark verification**.

## 1. Visual Mental Models & Core Insights Established

1. **Switches & Padlocks (3-SAT Intuition):**
   - Variables $x_1, \dots, x_n$ are binary light switches (True/False).
   - Clauses $C_1, \dots, C_m$ are physical padlocks in series, each unlocked if at least one of 3 literal contacts is satisfied.
   - Verification (`verify_solution`) checks every padlock in $O(m)$ time; solving requires finding a global switch setting or proving none exists.
   - Deep dive: [CS-01: 3-SAT](../case-studies/cs01-3sat.md).

2. **The 2-SAT vs. 3-SAT Computational Cliff:**
   - **2-SAT ($\mathbf{P}$):** Every clause $(a \lor b)$ becomes two forced implications ($\neg a \implies b$, $\neg b \implies a$), solvable in linear time $O(n + m)$ via strongly connected components.
   - **3-SAT ($\mathbf{NP}$-Complete):** A third literal introduces conditional choice rather than forced implication, creating an exponential branching tree.
   - **Graph-theory parallel:** 2-Coloring (BFS bipartiteness, $\mathbf{P}$) vs. 3-Coloring ($\mathbf{NP}$-Complete). See [CS-02](../case-studies/cs02-tractable-twins.md) and [CS-03](../case-studies/cs03-graph-coloring-reduction.md).

3. **Phase Transition Dynamics ($\alpha = m / n \approx 4.26$):**
   - Under-constrained ($\alpha < 4.0$): Easy-SAT (dense solution clusters).
   - Over-constrained ($\alpha > 4.5$): Easy-UNSAT (conflicts prune subtrees near the root).
   - Critical threshold ($\alpha \approx 4.26$): Sharp SAT-to-UNSAT cliff and peak search difficulty.

4. **Algebraic Breakpoint — 3-XOR-SAT vs. 3-SAT:**
   - 3-XOR-SAT is linear over $\mathbb{GF}(2)$ and solved in $O(n^3)$ by Gaussian elimination.
   - Inclusive `OR` introduces non-linear cross-product terms ($xy, xz, yz, xyz$) in Boolean polynomials, destroying row-reduction linearity.

5. **Systems Analogies & Hard Physical Limits:**
   - **Sparse Matrix Pathfinding & Column-Lock:** Clauses as rows, variables as columns with $+1 / -1 / 0$ entries; no column may be simultaneously locked $+1$ and $-1$.
   - **Distributed Sharding (Cube-and-Conquer):** $K$ parallel workers shave at most $\log_2(K)$ variables off a $2^n$ tree — $10^6$ GPUs reduce effective scale by only $\sim 20$ variables.
   - **Attention Mechanisms vs. Combinatorial Explosion:** Self-attention correlates clause pairs in $O(m^2)$ to prevent path amnesia, but cannot bypass $2^n$ branch multiplicity.
   - **All-Lines Matrix Multiplication:** $\mathbf{A}_{(m \times 2n)} \cdot \mathbf{B}_{(2n \times 2^n)} = \mathbf{C}_{(m \times 2^n)}$ tests all assignments in one GEMM call, but $\mathbf{B}$ and $\mathbf{C}$ explode in RAM as $O(m \cdot 2^n)$.

## 2. Empirical Baseline Results (Measured in `pnp-lab`)

All tests in `tests/test_solvers.py` (**74 passed in 0.36s**, including 50 randomized seeds for $n = 4 \dots 14$ confirming exact `solve_matmul` == `solve_backtracking` parity) and `benchmarks/run_scaling.py` were executed and logged to `data/benchmark_results.json`.

### 3-SAT Scaling at $\alpha = 4.26$ (All-Lines Matmul vs. DPLL)

| $n$ | Clauses | Matmul Time | Matmul RAM | DPLL Time | DPLL Nodes | Verdict |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 8 | 34 | 0.57 ms | 0.05 MB | 0.15 ms | 4 | SAT |
| 12 | 51 | 1.78 ms | 1.18 MB | 0.28 ms | 5 | SAT |
| 16 | 68 | 105.91 ms | 25.01 MB | 1.18 ms | 18 | SAT |
| 18 | 77 | 506.52 ms | 113.01 MB | 4.52 ms | 75 | UNSAT |
| 20 | 85 | OOM wall | ~340 MB | 0.51 ms | 7 | SAT |
| 30 | 128 | OOM wall | ~512 GB | 2.25 ms | 23 | SAT |
| 40 | 170 | OOM wall | ~696 TB | 46.37 ms | 207 | UNSAT |
| 45 | 192 | OOM wall | ~25 PB | 98.79 ms | 473 | UNSAT |

### P-Side Control Comparison ($n = 500$ variables)

- **2-SAT (`solve_2sat`):** 2.22 ms (verified)
- **3-XOR-SAT (`solve_xor_gauss`):** 25.68 ms (verified)
- For context, All-Lines Matmul at $n = 500$ would require $2^{500} \approx 3.27 \times 10^{150}$ columns — far more than the atoms in the observable universe.

## 3. Next Engineering Milestones
- **Milestone 2:** CDCL solver with 2-watched literals, 1-UIP clause learning, and VSIDS heuristics (`n = 100` at $\alpha = 4.26$ in $< 2.0$s).
- **Milestone 3:** Tensor-network contraction exact counter for `#3-SAT` ([CS-04](../case-studies/cs04-sharp-3sat-tensors.md)).
- **Milestone 4:** Expanded Lean 4 proofs & CI verification ([CS-06](../case-studies/cs06-eth-lean-frontier.md)).
