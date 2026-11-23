---
id: cs03-graph-coloring-reduction
title: "CS-03: Graph k-Coloring & Polynomial-Time Reductions"
category: case-study
area: cs03-graph-coloring
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - cook-1971-karp-1972
---

# CS-03: Graph k-Coloring & Polynomial-Time Reductions

- **Complexity Class:** 2-Coloring $\in \mathbf{P}$; 3-Coloring $\in \mathbf{NP}$-Complete
- **Status:** Active — `reduce_3coloring_to_3sat`, `extract_coloring_from_sat`, and `verify_coloring` implemented and verified on $K_3$ (SAT), $K_4$ (UNSAT), and $C_5$ (SAT).

## 1. What Is This Case Study?
Given an undirected graph $G = (V, E)$, can we assign one of $k$ colors to every vertex so that no two connected vertices share a color?
- **$k = 2$ (Bipartiteness):** Solvable in $O(|V| + |E|)$ time via simple BFS alternating colors.
- **$k = 3$ (3-Coloring):** Jumps straight into $\mathbf{NP}$-Completeness (one of Karp's 21 problems).

## 2. What Is the Thing to Understand?
This case study demystifies **why solving 3-SAT solves thousands of completely different problems** (scheduling, circuit routing, protein folding, register allocation):

1. **The Reduction Compiler (`reduce_3coloring_to_3sat`):**
   - Create $3|V|$ Boolean switches $x_{v,0}, x_{v,1}, x_{v,2}$ ("vertex $v$ has color $c$").
   - *At-least-one-color padlocks:* $(x_{v,0} \lor x_{v,1} \lor x_{v,2})$ for each vertex $v$.
   - *At-most-one-color padlocks:* $(\neg x_{v,c_1} \lor \neg x_{v,c_2})$ for $c_1 < c_2$.
   - *Edge conflict padlocks:* $(\neg x_{u,c} \lor \neg x_{v,c})$ for every edge $(u,v) \in E$ and color $c$.
2. **Polynomial Blowup Only:** Total variables $= 3|V|$, total clauses $= 4|V| + 3|E|$. Because this translation is linear in graph size, **any polynomial-time 3-SAT algorithm would instantly yield a polynomial-time 3-Coloring algorithm**.
3. **Echo of the 2-vs-3 Cliff:** Just like 2-SAT $\to$ 3-SAT, going from 2 choices per vertex (forced opposite color across edges) to 3 choices per vertex creates conditional branching.

## 3. Empirical Verification in `pnp-lab`
- $K_3$ (triangle, chromatic number 3): reduces to 9 vars, 21 clauses $\to$ DPLL finds valid coloring, passes `verify_coloring`.
- $K_4$ (4-clique, chromatic number 4): reduces to 12 vars, 34 clauses $\to$ DPLL proves UNSAT.
- $C_5$ (odd 5-cycle, not 2-colorable): reduces to 15 vars, 35 clauses $\to$ DPLL finds valid 3-coloring.

## Related Pages
- [Case Study Matrix](overview.md)
- [CS-01: 3-SAT](cs01-3sat.md)
- [SAT & P vs. NP Literature Survey](../research/sat-literature-survey.md)
