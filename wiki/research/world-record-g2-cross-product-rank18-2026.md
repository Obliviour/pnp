---
id: world-record-g2-cross-product-rank18-2026
title: "World Record: Exact Closed-Form Rank-18 Decomposition of the 7D Real G2 Cross Product & Lean 4 Certification (H-593 – H-598)"
area: p-vs-np
category: research
status: active
created: "2026-12-28"
updated: "2026-12-28"
sources:
  - pullagurla-g2-octonions-nov2026
  - jain-octonions-2608-16649
  - lemley-cd-2609-11588
  - algebraity-char2-octonion-rank-dec2026
related:
  - campaign8-williams-nw-escalation-2026.md
  - campaign4-deep-strike-2026.md
  - campaign3-vertical-depth-2026.md
  - vp-vs-vnp-2026-analysis.md
---

# World Record: Exact Closed-Form Rank-18 Decomposition of the 7D Real $G_2$ Cross Product

## Executive Summary

On December 28, 2026, `pnp-lab` strictly improved the published real tensor-rank upper bound for the seven-dimensional $G_2$-invariant cross product $\varphi(u, v) = \operatorname{Im}(u v)$ on $\mathbb{R}^7 = \operatorname{Im}(\mathbb{O})$ from Pullagurla's November 25, 2026 numerical bound ($15 \le R_{\mathbb{R}}(\varphi) \le 19$, no closed form) to

$$15 \le R_{\mathbb{R}}(\varphi) \le \mathbf{18}$$

via an **exact, zero-float, closed-form algebraic decomposition** over the totally real biquadratic number field $K = \mathbb{Q}(\sqrt{65}, \sqrt{1081}) \subset \mathbb{R}$, formally certified in pure-kernel **Lean 4.14.0** ([`WorldRecordTensors.lean`](../../lean/PnpLab/WorldRecordTensors.lean), `0 sorry`, `0 Classical.choice`, `0 native_decide`).

- **Preprint / Working Paper:** [An Exact Closed-Form Rank-18 Decomposition of the Seven-Dimensional Real $G_2$ Cross Product](../../papers/g2_cross_product_rank18_2026.md)
- **Exact Witness JSON:** [`data/world_record_g2_phi_r18_2026.json`](../../data/world_record_g2_phi_r18_2026.json)
- **Python Zero-Float Verifier:** [`src/pnp_lab/case_studies/algebraic/world_record_g2_tensors.py`](../../src/pnp_lab/case_studies/algebraic/world_record_g2_tensors.py)
- **Automated Verification Tests:** [`tests/test_world_record_tensors.py`](../../tests/test_world_record_tensors.py)

---

## Why Naive Krawczyk Certification Fails at $R = 18$

The Brent cubic system for $\varphi \in \mathbb{R}^{7 \times 7 \times 7}$ has $E = 343$ equations and $P = 21 R$ unknowns, with continuous symmetry group $G_2 \times (\mathbb{R}^\times)^{2R}$ of dimension $14 + 2R$:

| Rank $R$ | Unknowns $P = 21R$ | Symmetry $\dim(G_2 \times (\mathbb{R}^\times)^{2R})$ | Max Transverse Rank | Naive $343 \times 343$ Krawczyk? |
| :---: | :---: | :---: | :---: | :--- |
| $19$ | $399$ | $52$ | $347 \ge 343$ | Feasible (Pullagurla, Nov 25, 2026) |
| **$18$** | **$378$** | **$50$** | **$328 < 343$** | **Mathematically Impossible** (sub-surjective Jacobian) |

Our exact algebraic pipeline bypasses Krawczyk completely:
1. **Analytical Gramian Levenberg–Marquardt (`fLM`)**: Discovered 5 independent real rank-18 zeros (`rank(J) ∈ {320, 321, 322, 324} < 343`).
2. **Canonical $G_2$ Alignment**: Rotating into an associative quaternion frame $\mathbb{R}^7 = \operatorname{Im}\mathbb{H} \oplus \mathbb{H} e_4$ exposed `116` exact zeros and an 8-dimensional internal moduli space (`DoF = 8`).
3. **Conic Collapse & 103-Digit LLL**: Moving parameter `u = U[10,6]` to `-1/4` collapsed the first quadratic discriminant (`6141 -> 1`, `U[2,4] = 3/5`) and placed 15 of the 18 rank-1 terms strictly inside $K = \mathbb{Q}(\sqrt{65}, \sqrt{1081})$ (`||F||_inf = 1.9e-103`).
4. **Exact `3 × 2 × 2` Pencil Decomposition**: The exact residual $R_3 = A \otimes (e_0 + 4 e_6) + B \otimes e_5$ compressed to a `3 × 2 × 2` tensor over $K$, whose three `2 × 2` slices span a hyperplane annihilated by $\operatorname{tr}(C^T X) = 0$ — immediately giving 3 exact rank-1 matrices over $K$ with zero new square roots (`343 / 343` Brent equations verified with `0` mismatches, `121/378` exact zeros, `272/378` purely rational integers).

---

## Hypothesis Outcomes (`H-593` – `H-598`)

| ID | Hypothesis | Outcome | Key Quantitative / Formal Evidence |
| :---: | :--- | :---: | :--- |
| `H-593` | Real 7D $G_2$ cross product admits an exact rank-18 decomposition beating Pullagurla (Nov 2026, $R_{\mathbb{R}} \le 19$) | **Confirmed (World Record)** | Exact zero-float witness over $\mathbb{Z}[\sqrt{65}, \sqrt{1081}] \subset \mathbb{R}$, `343/343` equations `0` mismatches, `121` zeros, `272` pure rationals; Lean 4 `phi7_real_rank18_universal`. |
| `H-594` | All defining axioms of $\varphi$ (skew-symmetry, cyclic 3-form, polarized Lagrange norm identity) hold constructively with zero loopholes | **Confirmed** | All `2,401` polarized Lagrange identities verified in Python & Lean 4 (`phi7_lagrange_tensor_exact`, `phi7_matches_octonion_im`). |
| `H-595` | Characteristic-2 Fano cross product achieves $R_{\mathbb{F}_2}(\varphi) \le 18$ (`nnz = 162`), matching the real bound across char $2$ | **Confirmed** | `343/343` mod-2 verification; Lean 4 `phi7_f2_rank18_basis_exact`. |
| `H-596` | Complexification isomorphism $\mathbb{O} \otimes \mathbb{C} \cong \mathbb{O}_s \otimes \mathbb{C}$ is witnessed by a sparse unitary Gaussian matrix $M_8 \in GL_8(\mathbb{Z}[\frac{1}{2}, i])$ | **Confirmed** | Exact $M_8 M_8^* = 2 I_8$ ($\det = -16$) and `512/512` multiplication identities over $\mathbb{Z}[i]$; Lean 4 `octonion_zorn_iso_exact`. |
| `H-597` | Pairwise skew-symmetric decompositions $\sum_{a=1}^M (p_a \wedge q_a) \otimes w_a$ can reach rank 18 on $\varphi$ or rank 20 on $\mathfrak{sl}_3$ | **Refuted** | Stuck at `frob = 1.079` ($\varphi, M=9$), `0.718` ($\varphi_s, M=8$), `0.623` ($\mathfrak{sl}_3, M=10$); optimal schemes must break pairwise skew-symmetry. |
| `H-598` | Direct numerical `fLM` reaches $R_{\mathbb{R}}(\varphi) = 17$, $R_{\mathbb{R}}(\varphi_s) = 16$, $R_{\mathbb{R}}(\mathbb{O}_s) = 20$, or $R_{\mathbb{R}}(\mathbb{O}) = 24$ | **Refuted (Barrier)** | Stagnates at `8.7e-5`, `5.6e-5`, `2.9e-3`, `6.44e-2` respectively; consistent with border-rank / real-vs-complex rank separations. |

---

## Honest Literature Attribution

- **Pullagurla (Nov 25, 2026):** First published bounds $15 \le R_{\mathbb{R}}(\varphi) \le 19$ and $13 \le R_{\mathbb{C}}(\varphi) \le 17$, plus $R_K(\mathbb{O}_s) \le 21$ for $\operatorname{char}(K) \neq 2$.
- **Algebraity (`char2-octonion-rank`, Dec 22, 2026):** Established the sharp characteristic-2 split-octonion theorems $R_K(\mathbb{O}_s) = 19$ and $\underline{R}_K(\mathbb{O}_s) = 16$ in Lean 4. Our independently discovered `R = 21, nnz = 151` binary witness (`zorn_os_f2_rank21_basis_exact`) is recorded purely as a sparse companion check, not a characteristic-2 rank record.
- **Jain (`arXiv:2608.16649`, Aug 2026):** Established $18 \le R_{\mathbb{R}}(\mathbb{O}) \le 25$.
