---
id: cs06-eth-lean-frontier
title: "CS-06: ETH Refutation & Lean 4 Formal Verification Frontier"
category: case-study
area: cs06-eth-lean-frontier
status: disputed
updated: "2026-11-23"
sources:
  - anthropic-eth-2026
  - openai-eth-2026
  - impagliazzo-paturi-2001
  - handoff-google-doc
disputed_by: "pending-independent-peer-review-impagliazzo-paturi-williams-2026"
---

# CS-06: ETH Refutation & Lean 4 Formal Verification Frontier

- **Complexity Class Focus:** Subexponential frontier ($2^{o(n)}$) between $\mathbf{P}$ and $2^{\delta n}$
- **Scientific Status:** **Disputed / Under Independent Review** (Lean 4 kernels accept both Oct 2026 proofs, but academic review by Impagliazzo, Paturi, and Williams explicitly notes involvement is *not yet certification*).

## 1. What Is This Case Study?
On October 26–27, 2026, OpenAI (`openai/math` #378) and Anthropic (`anthropics/formal-math/eth`, authored by Claude) independently released manuscripts and machine-checked **Lean 4** proofs claiming deterministic $2^{o(n)}$ algorithms for `#3-SAT` and `3-SAT`, which would refute the 1999 **Exponential Time Hypothesis (ETH)**.

## 2. What Is the Thing to Understand?
1. **Why Refuting ETH Does NOT Solve P vs. NP:**
   - $\mathrm{ETH}$ says 3-SAT needs $2^{\Omega(n)}$ time. So $\mathrm{ETH} \implies \mathbf{P} \neq \mathbf{NP}$.
   - Breaking ETH with $2^{O(n \log\log n / \sqrt{\log n})}$ still grows **super-polynomially** (faster than every $n^k$). Thus $\neg\mathrm{ETH}$ leaves $\mathbf{P}$ vs. $\mathbf{NP}$ completely open!
2. **Asymptotic vs. Practical Complexity:**
   - Dias & Lima calculated that OpenAI's bound only beats brute-force $2^n$ above $\sim 2^{1,000,000,000}$ variables ($\sim 300$ million digits). Anthropic explicitly warns its result *"is purely asymptotic and says nothing about solving formulas in practice."*
3. **What Lean 4 Actually Certifies (and What It Doesn't):**
   - Lean's kernel (plus a second independent kernel like `nanoda` via Comparator) mathematically guarantees that **no deductive error** exists between the axioms (`[propext, Classical.choice, Quot.sound]`) and the formalized statement (`MainResults.ETHIsFalse`).
   - Lean does **not** automatically verify that the formal statement matches the natural-language paper (e.g., OpenAI's Lean file proves a $(\log\log n)^2$ factor while the Oct 25 manuscript claims a single $\log\log n$ factor; input encoding `φ.Nodup` and `FinTM2` simulation equivalence must be audited by humans).

## 3. Artifacts in `pnp-lab`
- **Working Paper:** [Lean Test Environment Paper](../../papers/lean_test_environment_paper.md)
- **Lean Code Analysis:** [Lean 4 Code Analysis](../../lean/ANALYSIS.md)
- **Lean 4 Scaffold:** `lean/PnpLab/Basic.lean` and `lean/PnpLab/Audit.lean`

## Related Pages
- [Case Study Matrix](overview.md)
- [CS-04: #3-SAT & Tensor Networks](cs04-sharp-3sat-tensors.md)
- [SAT & P vs. NP Literature Survey](../research/sat-literature-survey.md)
