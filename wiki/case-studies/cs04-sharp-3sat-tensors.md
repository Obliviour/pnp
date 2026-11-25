---
id: cs04-sharp-3sat-tensors
title: "CS-04: #3-SAT Model Counting & Tensor Networks"
category: case-study
area: cs04-sharp-3sat
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
  - anthropic-eth-2026
  - openai-eth-2026
---

# CS-04: #3-SAT Model Counting & Tensor Networks

- **Complexity Class:** $\mathbf{\#P}$-Complete (strictly harder than $\mathbf{NP}$ under standard assumptions; by Toda's Theorem, $\mathbf{PH} \subseteq \mathbf{P}^{\mathbf{\#P}}$)
- **Status:** Active (Milestone 3 complete) — `tensor_counter.py` verified with 30/30 exact parity vs. `count_matmul`; counts `n=40` banded 3-SAT (`1,120` solutions) in `11.65 ms` using `0.007 MiB` RAM (vs. `832 TiB` for All-Lines Matmul $A+B+C$).

## 1. What Is This Case Study?
Instead of asking *"Does at least one satisfying assignment exist?"* (3-SAT), **#3-SAT** asks: *"Exactly how many of the $2^n$ assignments satisfy every clause?"*
- If `#3-SAT(φ) > 0`, then `φ` is SAT; if `#3-SAT(φ) == 0`, then `φ` is UNSAT.

## 2. What Is the Thing to Understand?
1. **Why Counting Connects Directly to Matrix Multiplication & Tensor Networks:**
   Each 3-clause is a tiny $2 \times 2 \times 2$ Boolean tensor $T_C(x_i, x_j, x_k) \in \{0, 1\}$ with a single $0$ entry (the one forbidden combination) and seven $1$ entries. Each variable is a copy-spider tensor ($\delta$). Contracting the entire network computes the exact sum:
   $$\#3\text{-SAT}(\varphi) = \sum_{x \in \{0,1\}^n} \prod_{C \in \varphi} T_C(x)$$
2. **Compression vs. All-Lines Matmul:**
   All-Lines Matmul contracts everything into a giant flat dimension of size $2^n$ (OOM at $n > 20$). Smart contraction ordering (treewidth / hypergraph partitioning) keeps intermediate tensors dramatically smaller — targeting $n \le 30$ under 500 MiB RAM in Milestone 3.
3. **Bridge to the Claimed Oct 2026 ETH Refutations (Unreviewed):**
   Remarkably, **both** Anthropic's and OpenAI's October 2026 claimed subexponential algorithms target **#3-SAT** (not merely decision 3-SAT) by recursively decomposing tensor-network contractions on complete graphs $K_K$ using low-rank $\mathrm{SWAP} = I - 2\cdot\text{singlet}$ decompositions! See [CS-06: ETH & Lean 4 Frontier](cs06-eth-lean-frontier.md).

## Related Pages
- [Case Study Matrix](overview.md)
- [CS-01: 3-SAT](cs01-3sat.md)
- [CS-06: ETH & Lean 4 Frontier](cs06-eth-lean-frontier.md)
- [Lean 4 Code Analysis](../../lean/ANALYSIS.md)
