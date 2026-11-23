---
id: cs01-3sat
title: "CS-01: 3-SAT (Switches & Padlocks — Primary Sub-Area)"
category: case-study
area: cs01-3sat
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - cook-1971-karp-1972
---

# CS-01: 3-SAT (Switches & Padlocks)

- **Complexity Class:** $\mathbf{NP}$-Complete (in $\mathbf{NP}$, Cook-Levin canonical anchor)
- **Status:** Active primary sub-area — baseline solvers, 50-seed parity tests, and scaling/phase-transition benchmarks running.

## 1. What Is This Case Study?
Given $n$ binary switches $x_1, \dots, x_n \in \{\text{True}, \text{False}\}$ and $m$ padlock clauses $C_1, \dots, C_m$ where each padlock has 3 literal contacts (e.g., $(x_1 \lor \neg x_4 \lor x_7)$), decide whether there exists a switch configuration that unlocks all $m$ padlocks simultaneously (**SAT**), or prove that every one of the $2^n$ settings leaves at least one padlock locked (**UNSAT**).

## 2. What Is the Thing to Understand?
1. **Asymmetry between Verification and Search:** Given a proposed key, `verify_solution` checks every clause in $O(m)$ linear time. Finding the key without luck confronts a $2^n$ search space.
2. **The Phase Transition at $\alpha = m/n \approx 4.26$:**
   - $\alpha < 4.0$: Easy-SAT (many solutions exist; solvers stumble onto one quickly).
   - $\alpha > 4.5$: Easy-UNSAT (clauses conflict immediately, pruning branches near the top).
   - $\alpha \approx 4.26$: Hardest region — SAT probability plunges from $\sim 100\%$ to $\sim 0\%$ and DPLL search nodes peak sharply.
3. **Time vs. Memory Wall (Matmul vs. DPLL):**
   - `solve_matmul` computes $\mathbf{A}_{(m \times 2n)} \cdot \mathbf{B}_{(2n \times 2^n)} = \mathbf{C}_{(m \times 2^n)}$ in parallel, hitting a catastrophic RAM wall above $n = 20$ ($\sim 512$ GB at $n = 30$, $\sim 25$ PB at $n = 45$).
   - `solve_backtracking` (DPLL + unit propagation) uses $O(n)$ stack memory and solves $n = 45$ at $\alpha = 4.26$ in 98.79 ms (473 nodes).
4. **Why Hardware Sharding Doesn't Beat $2^n$:** Splitting search across $1,000,000$ GPUs shaves only $\log_2(10^6) \approx 20$ variables off the exponent.

## 3. Empirical Evidence in `pnp-lab`
- **Code:** `src/pnp_lab/case_studies/sat3/solvers/matmul.py`, `dpll.py`, `verifier.py`, `generator.py`.
- **Tests:** 50 randomized seeds ($n = 4 \dots 14$) pass exact `solve_matmul == solve_backtracking` parity and `verify_solution` checks (`tests/test_solvers.py`).
- **Phase Transition Sweep ($n = 24$, 25 seeds/$\alpha$):** SAT% drops from $100\%$ ($\alpha = 3.0$) to $68\%$ ($\alpha = 4.26$) to $0\%$ ($\alpha = 6.0$), while median DPLL nodes peak at $56.0$ around $\alpha = 4.40$.

## Related Pages
- [Case Study Matrix](overview.md)
- [CS-02: 2-SAT & 3-XOR-SAT (P-Side Control)](cs02-tractable-twins.md)
- [CS-03: Graph k-Coloring Reduction](cs03-graph-coloring-reduction.md)
- [Exploration History](../overview/exploration-history.md)
