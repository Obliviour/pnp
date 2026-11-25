---
id: vp-vs-vnp-2026-analysis
title: "VP ≠ VNP (Nov 2026 Anthropic & OpenAI Claims) — What It Means for P vs. NP"
category: research
area: p-vs-np
status: disputed
updated: "2026-11-24"
sources:
  - anthropic-vp-vnp-2026
  - openai-vp-vnp-2026
  - reddit-3sat-pnp-pulse-2026
disputed_by: "pending-human-mathematician-verification-2026"
---

# VP ≠ VNP (Nov 2026 Claims) — What It Means for P vs. NP

- **Scientific Status:** **Disputed / Unverified by Humans** (Lean 4 + `nanoda` kernel checks pass on `Statement.lean`, but Anthropic explicitly states *"no human mathematician has checked the proof"* and *"no machine checks that this file says what is claimed."*).
- **Primary Sources:** Anthropic `anthropics/formal-math/vp-vnp` (Nov 23, 2026), OpenAI concurrent release (Nov 23, 2026), and the `r/technology` discussion (`1y4eulr`).

---

## 1. Plain-English Visual Intuition: What Are VP and VNP?

Think of **P vs. NP** as a battle over **Boolean circuits** (wires carrying `0`/`1` bits through `AND`, `OR`, `NOT` gates — just like our switches & padlocks in [CS-01: 3-SAT](../case-studies/cs01-3sat.md)).

**VP vs. VNP** (posed by Leslie Valiant in 1979 — **"Valiant's Conjecture"**) is the **algebraic twin** of P vs. NP, where instead of Boolean bits we compute **multivariate polynomials** using **arithmetic circuits** (wires carrying numbers through only **`+` (addition)** and **`×` (multiplication)** gates):

- **VP (Valiant's P):** Families of polynomials $\{f_n\}$ of **polynomial degree** ($\deg(f_n) \le \mathrm{poly}(n)$) computable by a *polynomial-size* arithmetic circuit (DAG) of `+` and `×` gates.
  - **Star Example — The Determinant ($\det(X)$):** Given an $m \times m$ matrix $X$:
    $$\det(X) = \sum_{\sigma \in S_m} \mathrm{sgn}(\sigma) \prod_{i=1}^m X_{i, \sigma(i)}$$
    Even though the sum has $m!$ terms, alternating $\pm$ signs enable **division-free** polynomial-size arithmetic circuits via Berkowitz's (1984) or Mahajan–Vinay's (1997) branching-program / clow algorithms ($\implies \det \in \mathbf{VP}$; ordinary $O(m^3)$ Gaussian elimination uses divisions and pivot branching, which can be eliminated over infinite fields by Strassen 1973).
- **VNP (Valiant's NP):** Polynomials written as an exponential sum over Boolean switches of a small polynomial—just like `#3-SAT` sums over all $2^n$ assignments!
  - **Star Example — The Permanent ($\mathrm{perm}(X)$):** Identical formula to the determinant, **except erase the minus signs**:
    $$\mathrm{perm}(X) = \sum_{\sigma \in S_m} \prod_{i=1}^m X_{i, \sigma(i)}$$
    Without minus signs, algebraic cancellation collapses! Computing $\mathrm{perm}$ is $\mathbf{VNP}$-Complete (and $\mathbf{\#P}$-Complete in Boolean complexity, just like [CS-04: #3-SAT](../case-studies/cs04-sharp-3sat-tensors.md)!).
    *(Note: Over characteristic 2, $-1 = +1$, so $\det = \mathrm{perm}$; that is why Anthropic's theorem uses the **Hamiltonian Cycle polynomial `hc`** over every field and **`perm`** whenever $\text{char}(F) \neq 2$!)*

### Direct Mirror to Our Own Lab!
Notice the exact parallel to [CS-02: 3-XOR-SAT](../case-studies/cs02-tractable-twins.md) vs. [CS-04: #3-SAT](../case-studies/cs04-sharp-3sat-tensors.md):
- **Determinant ($\mathbf{VP}$) $\leftrightarrow$ 3-XOR-SAT ($\mathbf{P}$):** Algebraic symmetry / cancellation lets polynomial-size circuits (Berkowitz/Mahajan–Vinay) or Gaussian elimination solve it efficiently.
- **Permanent ($\mathbf{VNP}$) $\leftrightarrow$ #3-SAT ($\mathbf{\#P}$-Complete):** Removing cancellation breaks algebraic compression and explodes combinatorially!

---

## 2. What Anthropic & OpenAI Actually Claimed (Nov 23, 2026)

| Dimension | Anthropic (`formal-math/vp-vnp`) | OpenAI (Nov 23, 2026 release) |
| :--- | :--- | :--- |
| **Paper & Lean Scale** | 70-page paper by Claude; ~73,000 lines of Lean 4 across 324 files | 30-page manuscript (claimed reached Nov 6); ~440,000 lines of Lean 4 |
| **Quantitative Lower Bound** | Strictly $> m^{c (\log_2 m)^{1/3}}$ gates (quasipolynomial super-polynomial bound) | Super-polynomial circuit lower bound |
| **Fields Covered** | **Every field** for Hamiltonian cycle polynomial (`hc`); every field of **char $\neq 2$** for Permanent (`perm`) | Algebraic separation (excludes border closure result) |
| **Border Complexity ($\overline{\mathbf{VP}}$)?** | **Yes** (`SeparationClosure`: $\mathbf{VNP} \not\subseteq \overline{\mathbf{VP}}$ — also resolves the core GCT / approximating-circuits target!) | No |
| **Lean Verification** | `lake build` + `PrintAxioms` (`[propext, Classical.choice, Quot.sound]`) + `nanoda` kernel via Comparator | Lean 4 compiled |
| **Human Peer Review** | **None yet** (statement fidelity of `Statement.lean` still requires human expert audit) | **None yet** |

---

## 3. What Does This Mean for P vs. NP? (Clearing Up Reddit Misconceptions)

1. **Does $\mathbf{VP} \neq \mathbf{VNP}$ prove $\mathbf{P} \neq \mathbf{NP}$?**
   **No.** Both Anthropic's README and complexity theorists (e.g., Lance Fortnow) emphasize that **P vs. NP remains completely open**. Arithmetic circuits are strictly more restricted than general Boolean Turing machines/circuits (they cannot inspect individual bits or perform arbitrary branching).
2. **Exact Direction of Bürgisser's Theorem (2000, TCS 235:71–88):**
   In the non-uniform setting under the Generalized Riemann Hypothesis (GRH), Bürgisser proved that **$\mathbf{VP}_{\mathbb{C}} = \mathbf{VNP}_{\mathbb{C}} \implies \mathbf{PH}/\mathrm{poly} = \mathbf{P}/\mathrm{poly}$** (in particular $\mathbf{NP} \subseteq \mathbf{P}/\mathrm{poly}$, which is implied by $\mathbf{P} = \mathbf{NP}$). Taking the contrapositive: **$\mathbf{NP} \not\subseteq \mathbf{P}/\mathrm{poly} \implies \mathbf{VP}_{\mathbb{C}} \neq \mathbf{VNP}_{\mathbb{C}}$**, so $\mathbf{VP} \neq \mathbf{VNP}$ is a **necessary prerequisite** for proving $\mathbf{NP} \not\subseteq \mathbf{P}/\mathrm{poly}$, *not* a sufficient condition!
3. **Why This Is Still a Seismic Theoretical Milestone (If Verified):**
   - For **47 years (1979–2026)**, proving unrestricted super-polynomial lower bounds against general arithmetic circuits defeated every human technique (including Geometric Complexity Theory / GCT).
   - If human mathematicians verify that `Statement.lean` matches standard definitions of `VP`, `VNP`, and `VPBar`, it means we have finally breached the **algebraic lower-bound barrier**—offering new mathematical machinery (the paper's *"flat vs. contracting"* case split) that researchers will immediately study for Boolean complexity!
   - **Practical impact today:** Zero immediate effect on cryptography or SAT solvers (just like proving $\mathbf{P} \neq \mathbf{NP}$ wouldn't break encryption—it confirms hardness rather than breaking it).

---

## 4. What Still Must Be Audited in `Statement.lean`

Applying our [Lean 4 TCB Audit Checklist](../../lean/ANALYSIS.md):
1. Does `Computes f s` in `Statement.lean` faithfully allow arbitrary unbounded-depth arithmetic circuits over `CommSemiring R` (no hidden depth or multilinear restriction)?
2. Do `perm F m` and `hc F m` match the exact standard Permanent and Hamiltonian Cycle polynomials?
3. Does `Approximates` / `VPBar` capture true Zariski / formal-Laurent-series border complexity?
4. Do `VP` and `VNP` encode standard polynomial degree and circuit-size bounds?

## Related Pages
- [P vs. NP Complexity Map](../overview/p-vs-np-map.md)
- [Question-Driven Inquiry Knowledge Graph](../overview/knowledge-graph.md)
- [CS-02: 2-SAT & 3-XOR-SAT](../case-studies/cs02-tractable-twins.md)
- [CS-04: #3-SAT & Tensor Networks](../case-studies/cs04-sharp-3sat-tensors.md)
- [CS-06: ETH & Lean 4 Frontier](../case-studies/cs06-eth-lean-frontier.md)
- [Self-Research Study: Reddit & Academic Frontier in 3-SAT](community-and-frontier-3sat-study.md)
