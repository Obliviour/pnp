---
id: p-vs-np-map
title: "P vs. NP Complexity Map (Main Area)"
category: overview
area: p-vs-np
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - cook-1971-karp-1972
  - impagliazzo-paturi-2001
---

# P vs. NP Complexity Map (Main Area)

## The Overarching Research Question

> **Does $\mathbf{P} = \mathbf{NP}$?**
> Can every problem whose candidate solution can be *verified* quickly (in polynomial time) also be *solved* quickly (in polynomial time)?

In this research lab, **P vs. NP is the Main Area**. Every concrete computational problem we implement, benchmark, or formalize in Lean 4 is a **Case Study (Sub-Area)** chosen to illuminate a specific boundary on the complexity map. See the [Case Study Matrix](../case-studies/overview.md).

## Complexity Hierarchy & Mental Boundaries

| Class | Formal Condition | Systems Intuition | Representative Case Study |
| :--- | :--- | :--- | :--- |
| **P** | Decided deterministically in $O(n^k)$ time | Forced propagation or linear algebra — no exponential branching needed | [CS-02: 2-SAT & 3-XOR-SAT](../case-studies/cs02-tractable-twins.md) |
| **NP** | Yes-instances verified deterministically in $O(n^k)$ time given a poly-size certificate | "Easy to check a key in the padlocks" (`verify_solution` runs in $O(m)$) | All decision problems in CS-01, CS-02, CS-03 |
| **NP-Complete** | In **NP** AND every problem in NP reduces to it in polynomial time | The "universal bottleneck" of NP: break one in poly-time and $\mathbf{P} = \mathbf{NP}$ | [CS-01: 3-SAT](../case-studies/cs01-3sat.md), [CS-03: 3-Coloring](../case-studies/cs03-graph-coloring-reduction.md) |
| **#P-Complete** | Counts the number of accepting paths / solutions of an NP verifier | Counting *every* unlocking combination instead of finding just one | [CS-04: #3-SAT](../case-studies/cs04-sharp-3sat-tensors.md) |
| **PSPACE-Complete** | Solvable in polynomial *memory* (time may be exponential) | Alternating quantifiers ($\forall x_1 \exists x_2 \dots$), game-tree evaluation | [CS-05: TQBF](../case-studies/cs05-np-hard-beyond-np.md) |
| **NP-Hard (Outside NP)** | At least as hard as NP-Complete, **not** required to have a poly-time verifier | Even if someone hands you a proposed answer, you cannot verify it quickly (or at all) | [CS-05: TSP-Opt, Halting](../case-studies/cs05-np-hard-beyond-np.md) |

## Critical Distinctions (Common Pitfalls We Guard Against)

1. **NP-Hard $\neq$ NP-Complete.** Undecidable problems like the Halting Problem are NP-Hard but can *never* be in $\mathbf{P}$, regardless of whether $\mathbf{P} = \mathbf{NP}$.
2. **Subexponential ($2^{o(n)}$) $\neq$ Polynomial ($n^k$).** Even if the October 2026 [ETH refutation claims](../case-studies/cs06-eth-lean-frontier.md) ($2^{O(n \log\log n / \sqrt{\log n})}$) survive full peer review, $\mathbf{P}$ vs. $\mathbf{NP}$ remains completely open: $\mathrm{ETH} \implies \mathbf{P} \neq \mathbf{NP}$, but $\neg\mathrm{ETH} \not\implies \mathbf{P} = \mathbf{NP}$.
3. **Average-Case / Heuristic Speed $\neq$ Worst-Case Polynomial Time.** Modern CDCL solvers and AI-evolved solvers ([AESAT / SATLUTION](../research/sat-literature-survey.md)) solve industrial formulas with millions of variables, yet worst-case proof complexity lower bounds remain exponential for resolution-based solvers.

## Related Pages
- [Exploration History & Baseline Synthesis](exploration-history.md)
- [Case Study Matrix](../case-studies/overview.md)
- [SAT & P vs. NP Literature Survey](../research/sat-literature-survey.md)
