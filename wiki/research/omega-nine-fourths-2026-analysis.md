---
id: omega-nine-fourths-2026-analysis
title: "OpenAI's ω = 9/4 Preprint (Nov 24, 2026), Euclidean Tensor Geometry & P vs. NP Impact"
category: research
area: p-vs-np
status: disputed
created: 2026-11-25
updated: 2026-11-25
sources:
  - openai-omega-nine-fourths-2026
  - openai-asymptotic-spectrum-geometry-2026
  - openai-family379-vp-sunflowers-2026
  - pass-zuiddam-omega-upper-2026
---

# OpenAI's $\omega = 9/4$ Preprint (Nov 24, 2026), Euclidean Tensor Geometry & P vs. NP Impact

> **Epistemic Status: `disputed` (Unverified Lower Bound).**
> This is a **two-part story** with sharply different verification levels as of November 25, 2026:
> 1. **Upper Bound ($\omega \le 9/4$ — Oct 2, 2026):** Already has independent human write-ups and expositions (Rafael Pass `arXiv:2610.28627`, Doğan–Lysikov–Sakabe–Walter `arXiv:2611.09716`, and Amanov–van den Berg–Zuiddam).
> 2. **Matching Lower Bound ($\omega \ge 9/4$ — Nov 24, 2026):** Newly posted to `openai/math` (`commit 92b516e`) with a **partial Lean 4 formalization** (`lean/docs/107.md`), but **zero independent human peer review yet**.

---

## 1. Visual Mental Model: The Tripod & The Speed Limit of Matrix Multiplication

Schoolbook multiplication of two $n \times n$ matrices takes $n^3$ scalar multiplications ($8$ for $2 \times 2$). In 1969, Volker Strassen discovered a clever bilinear trick using only **7** scalar products (`mul2Strassen`, now constructively proved exact in [`lean/PnpLab/Algebraic.lean`](../../lean/PnpLab/Algebraic.lean) as `strassen_2x2_correct`), dropping the exponent to $\log_2 7 \approx 2.8074$. For 57 years, researchers pushed the ceiling down to $2.371177$, while the floor remained stuck at the trivial $\omega \ge 2$ (reading and writing $n^2$ entries). Many complexity theorists conjectured $\omega = 2$.

OpenAI's Nov 24, 2026 manuscript *The matrix multiplication exponent is nine fourths* claims to **close the gap from below** and **refute $\omega = 2$** over every field $F$:

- **Exact square exponent:** $\omega(F; 1, 1, 1) = \frac{9}{4} = 2.25$ over every field $F$.
- **Exact dual exponent:** $\alpha(F) = \sup\{t \in [0, 1] : \omega(F; 1, 1, t) = 2\} = \frac{1}{2}$.
- **Concrete finite-$n$ lower bound (prose paper):** Every arithmetic circuit for $n \times n$ matrix multiplication ($n \ge 2$) needs at least $\lceil n^{9/4} / 2 \rceil$ nonscalar multiplication/division gates (and every bilinear scheme needs $\lceil n^{9/4} \rceil$ products).
- **Exact closed-form rectangular exponent** (for sorted positive weights $x \ge y \ge z > 0$, verified in `lean/docs/107.md`):
  $$\omega(F; a, b, c) = x + y + \frac{[\max(0,\, (x + y)z - xy)]^2}{4xyz}$$

### The Geometric Intuition (Why $9/4$ Requires Non-Euclidean CAT(0) Geometry!)
The parent manuscript *Euclidean geometry in the asymptotic spectrum of tensors* embeds tensor indices into metric spaces where Euclidean flats assign a bit shared among a finite set of sites a cost equal to the **normalized mean width of their convex hull** (for 2 sites: Euclidean distance; for 3 sites: half the triangle perimeter).
- Crucially, **Euclidean flats alone only ever give ratio $P / (P/2) = 2$** (never $9/4$)! A square matrix multiplication tensor $\langle n, n, n \rangle$ corresponds to a **non-Euclidean CAT(0) unit tripod** (a metric tree with 3 unit arms whose tips are pairwise at tree distance $2$ and cannot embed isometrically in Euclidean/Hilbert space; triangle perimeter $6$).
- In OpenAI's claimed CAT(0) tripod analysis, dividing perimeter $6$ by the shared-label rate $8/3$ yields $\frac{6}{8/3} = \frac{9}{4}$!
- If any algorithm beat $9/4$, repeated tensor-network compression would test distinctness of binary-word lists absurdly cheaply, contradicting an information-theoretic lower bound (still unreviewed).

---

## 2. Verbatim Lean 4 TCB Audit of `ComparatorChallenges/MatrixExponent.lean`

We inspected OpenAI's verbatim Comparator challenge file (`openai/math/lean/ComparatorChallenges/MatrixExponent.lean`) and `lean/OAI/LinearAlgebra/SpectralBooks/ExactExponent.lean` directly via GitHub API.

### What Is Clean (Zero Definition Loopholes in Scope)
- `Program F Input r` is a completely standard **indexed straight-line arithmetic DAG** (`const`, `input`, `add`, `sub`, `mul` referencing prior registers `Fin r`).
- `FormalCorrect P` enforces exact equality in `MvPolynomial (MatrixInput a b c) F`: every output register computes $\sum_{j} X_{\text{inl}(i, j)} X_{\text{inr}(j, k)}$ as a **formal polynomial identity**.
- `square_exponent`, `dual_exponent`, and `rectangular_exponent` faithfully match the formulas in `lean/docs/107.md`.

### Four Critical Caveats Caught by Our Audit
1. **Comparator Statement vs. `DivisionExponent.lean` & Concrete Finite-$n$ Bound:** `ComparatorChallenges/MatrixExponent.lean` itself has only division-free gates (`add`, `sub`, `mul`). While OpenAI's separate `DivisionExponent.lean` (`lean/docs/379.md`) formalizes that divisions do not lower the asymptotic square exponent, the prose paper's concrete finite-$n$ lower bound of $\ge \lceil n^{9/4}/2 \rceil$ nonscalar multiplication/division gates is **not** formalized in the Comparator statement.
2. **Formal Polynomial Identity vs. Functional Computation over $\mathbb{F}_q$:** `FormalCorrect` forbids finite-field identities like $x^2 = x$ over $\mathbb{F}_2$. This matches algebraic tensor rank, but distinguishes algebraic circuits from Boolean circuits.
3. **Total Arithmetic Cost (`add + sub + mul`) vs. Nonscalar Multiplications:** `Gate.cost` charges `1` for `add`, `sub`, and `mul`, whereas the prose floor counts only nonscalar multiplications/divisions with free additions.
4. **Zero Independent Human Review Yet:** Unlike the Oct 2 upper bound ($\omega \le 9/4$), no independent mathematician has yet verified the Nov 24 lower-bound proof or Family 379's spectrum machinery.

---

## 3. The Unifying Engine: OpenAI Family 379 ("One Geometry, Four Claimed Landmarks")

The biggest structural discovery of this research round is that **one single geometric framework** — *Euclidean geometry in Strassen's asymptotic spectrum of tensors* (plus its non-Euclidean CAT(0) tripod extension) — powers **four** simultaneous Nov 24, 2026 unreviewed manuscripts in `openai/math` Family 379:

| Family 379 Manuscript | Claimed Result (Unreviewed) | Direct Bridge to `pnp-lab` |
| :--- | :--- | :--- |
| **Euclidean geometry in the asymptotic spectrum of tensors** | Normalized mean-width cost on Euclidean flats + CAT(0) tripod analysis | Unifies all 2026 claimed breakthroughs (ETH, `VP ≠ VNP`, $\omega = 9/4$, Sunflowers) |
| **The matrix multiplication exponent is nine fourths** | $\omega = 9/4$, $\alpha = 1/2$, exact rectangular formula over every field | Sets claimed P-side linear algebra floor (`Determinant`, `3-XOR-SAT`) & confirms output-size floor $m \cdot 2^n$ for All-Lines 3-SAT Matmul |
| **Circuit lower bounds for Hamiltonian cycle and the permanent** + **Paths, trees and grids separate Valiant's hierarchy** | $\exp(c(\log N)^2 / (\log\log N)^2)$ gates for HC (all fields) & Perm ($\text{char} \ne 2$), subsuming Nov 23 `VP ≠ VNP` papers | Upgrades [`vp-vs-vnp-2026-analysis.md`](vp-vs-vnp-2026-analysis.md) beyond Anthropic's $2^{(\log n)^{4/3}}$ and OpenAI's Nov 23 $2^{(\log n)^{5/4}}$ (note: Lean `Separation.lean` only formalizes `m^C`!) |
| **An exponential bound for sunflowers** | Fixed-petal Erdős–Rado Sunflower Conjecture: $B_r^k$ bound independent of ground set | Directly linked to Razborov (1985) **monotone circuit lower bounds** for CLIQUE (blocked from general P vs. NP by Natural Proofs) |

---

## 4. What Changes in `pnp-lab` (Revisiting Earlier Knowledge Graph Nodes!)

Our empirical script [`benchmarks/run_omega_and_bridge.py`](../../benchmarks/run_omega_and_bridge.py) (`src/pnp_lab/case_studies/algebraic/matmul_exponent.py`) and Lean 4 upgrades in [`lean/PnpLab/Algebraic.lean`](../../lean/PnpLab/Algebraic.lean) forced us to **revisit four earlier nodes**:

1. **Revisited [`linear-matmul`](../overview/exploration-history.md):** Evaluating OpenAI's **asymptotic dense** rectangular exponent formula at the dimension ratios of All-Lines 3-SAT ($N = 2^n$, $a = \frac{\log_2 m}{n}$, $b = \frac{\log_2(2n)}{n}$, $c = 1$) gives $(1+a)b > a$ for $n \le 45$ and crosses into the free rectangular regime ($\omega = 1 + a$) at **$n = 46$** (corrected from an earlier misread of $n \ge 53$). **Modeling caveat:** `omega(a, b, c)` applies to *asymptotic dense* matrices, whereas 3-SAT's clause matrix $A$ is **3-sparse** ($\le 3$ nonzeros/row), so sparse $A \cdot B$ already takes $\le 3m \cdot 2^n$ operations for every $n$ with no dense tripod penalty! What *is* universal is the output-size lower bound $\Omega(m \cdot 2^n)$ for materializing $C$ — proving even $\omega = 9/4$ (or $\omega = 2$) cannot escape the $2^n$ output wall. Meanwhile, our Python Strassen rank-7 verification confirmed exact `7^k` vs. `8^k` parity up to $n = 32$ (`16,807` vs. `32,768` scalar muls, `1.95x` fewer muls vs. OpenAI's claimed `1,218`-gate theoretical floor).
2. **Revisited [`xor-gf2`](../case-studies/cs02-tractable-twins.md) & [`vp-vs-vnp`](vp-vs-vnp-2026-analysis.md):** Both `3-XOR-SAT` Gaussian elimination and `Determinant` reduce to $O(n^\omega)$ matrix multiplication. If OpenAI's claimed $\omega = 9/4$ holds, P-side dense linear algebra has a hard algebraic speed limit of $\Theta(n^{2.25})$ ($\sim 2.81 \times 10^6$ nonscalar gates minimum at $n = 1000$, vs. $10^9$ naive) — refuting the decades-old $O(n^{2+\varepsilon})$ hope. Meanwhile, Family 379's claimed $\exp(c(\log N)^2/(\log\log N)^2)$ Permanent/HC lower bound exceeds the Nov 23 `VP ≠ VNP` prose rates (though its Lean `Separation.lean` proves only `m^C` without `VPBar`).
3. **Revisited [`tensor-sharp3sat`](../case-studies/cs04-sharp-3sat-tensors.md):** Local tensor contractions inside `#3-SAT` multiply rectangular matrices $2^a \times 2^b$ by $2^b \times 2^c$. The exact phase boundary $\frac{1}{x} + \frac{1}{y} \le \frac{1}{z}$ ($\alpha = 1/2$, equivalent to $(x + y)z \le xy$) identifies the bond-dimension ratios where dense contraction is asymptotically free (dominated purely by input/output size $N^{x+y}$).
4. **Revisited [`lean-algebraic-reduction-cert`](../../lean/ANALYSIS.md) (H-006 & H-007 Live in Lean 4.14.0!):** Inspired directly by OpenAI's `Program` definition, we upgraded `PnpLab/Algebraic.lean` with indexed straight-line DAGs (`ArithDAG`, proving `evalDAG_repeatedSquaring` computes $x^{2^k}$ in $k + 1$ registers), proved Strassen's 7-product bilinear scheme functionally correct over `Int` (`strassen_2x2_correct`), AND closed the Python → Lean 4 UNSAT certificate bridge (`scripts/certify_unsat_lean.py`, using DPLL traces from `proof_bridge.py`) certifying `PHP_2`, `PHP_3`, and `K3` 2-Coloring live in Lean 4.14.0!

## See Also
- [VP ≠ VNP (2026) Deep-Dive Analysis](vp-vs-vnp-2026-analysis.md)
- [Verbatim Audit of Anthropic's `Statement.lean`](vp-vnp-statement-audit.md)
- [P vs. NP Barriers & Randomness Rubric](p-vs-np-barriers-rubric.md)
- [Case Study 04: #3-SAT Tensor Contraction](../case-studies/cs04-sharp-3sat-tensors.md)
- [Lean 4 Verification Architecture](../../lean/ANALYSIS.md)
