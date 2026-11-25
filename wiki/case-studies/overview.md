---
id: case-studies-overview
title: "P vs. NP Case Study Matrix — What Each Case Study Teaches"
category: case-study
area: p-vs-np
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - cook-1971-karp-1972
  - impagliazzo-paturi-2001
  - anthropic-eth-2026
  - openai-eth-2026
---

# P vs. NP Case Study Matrix

In `pnp-lab`, **P vs. NP** is our **Main Area** ([P vs. NP Complexity Map](../overview/p-vs-np-map.md)). Rather than studying complexity classes in the abstract, we isolate six concrete **Case Studies (Sub-Areas)** — each engineered to expose one exact boundary between tractable ($\mathbf{P}$), verifiable-but-hard ($\mathbf{NP}$-Complete), counting ($\mathbf{\#P}$), and strictly-beyond-$\mathbf{NP}$ ($\mathbf{NP}$-Hard) computation.

## Master Comparison Table

| Case Study | Class | In NP? | What It Is | The Thing to Understand | Repo Artifacts |
| :--- | :--- | :---: | :--- | :--- | :--- |
| [CS-01: 3-SAT](cs01-3sat.md) | **NP-Complete** | Yes | Switches & 3-contact padlocks; find 1 unlocking assignment | The 2→3 computational cliff, $\alpha \approx 4.26$ phase transition, and $O(2^n)$ Matmul RAM wall vs. DPLL pruning | `matmul.py`, `dpll.py`, `run_scaling.py`, 50-seed tests |
| [CS-02: 2-SAT & 3-XOR-SAT](cs02-tractable-twins.md) | **P** | Yes | Structural twins of 3-SAT (2-OR clauses / 3-XOR parity) | Why forced implications (iterative Kosaraju SCC, $O(n+m)$) and $\mathbb{GF}(2)$ linearity ($O(n^3)$) collapse exponential search | `two_sat.py`, `xor_gauss.py`, benchmark up to $n=500$ |
| [CS-03: Graph k-Coloring](cs03-graph-coloring-reduction.md) | **NP-Complete** (k=3) / **P** (k=2) | Yes | Assign $k$ colors so adjacent nodes differ | How polynomial-time **Karp reductions** mechanically translate non-Boolean problems into 3-SAT | `reduce_3coloring_to_3sat`, $K_3$/$K_4$/$C_5$ tests |
| [CS-04: #3-SAT & Tensors](cs04-sharp-3sat-tensors.md) | **#P-Complete** | No (function class) | Count *all* satisfying assignments | How tensor-network contraction compresses state space and underpins the claimed Oct 2026 ETH proofs | `count_matmul` (baseline), Milestone 3 tensor counter |
| [CS-05: NP-Hard Beyond NP](cs05-np-hard-beyond-np.md) | **NP-Hard** (PSPACE / Undecidable) | **No** (Halting / funcs); **Conjectured No** (TQBF) | TSP-Opt / MAX-SAT, TQBF ($\forall\exists$), Halting Problem | Why **NP-Hard $\neq$ NP-Complete**: Halting & non-decision functions are unconditionally outside $\mathbf{NP}$, while TQBF is outside iff $\mathbf{NP} \neq \mathbf{PSPACE}$ | Conceptual taxonomy & verifier boundary analysis |
| [CS-06: ETH & Lean 4 Frontier](cs06-eth-lean-frontier.md) | **NP-Complete** (Subexp. frontier) | Yes | Machine-checked Lean 4 claimed proofs of $2^{o(n)}$ 3-SAT bounds | Why $2^{o(n)} \neq \mathbf{P}$, why crossover $> 2^{10^9}$ is non-practical, and what Lean checks vs. human audit | `lean/PnpLab/`, `lean/ANALYSIS.md`, Lean paper |

## How the Six Case Studies Fit Together

1. **CS-02 (P) vs. CS-01 (NP-Complete)** shows the **lower cliff** — the exact moment polynomial structure breaks.
2. **CS-03 (Reductions)** shows **horizontal equivalence** — why cracking CS-01 cracks all of NP simultaneously.
3. **CS-04 (#3-SAT)** and **CS-05 (NP-Hard Beyond NP)** show the **upper ceiling** — what lies above NP when we count solutions or lose polynomial verifiability.
4. **CS-06 (ETH & Lean 4)** shows the **formal frontier** — how 2026 AI theorem provers attack intermediate hypotheses between $\mathbf{P} \neq \mathbf{NP}$ and $2^{\delta n}$, and how we verify those proofs rigorously.
