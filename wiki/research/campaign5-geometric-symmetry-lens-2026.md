---
id: campaign5-geometric-symmetry-lens-2026
title: "Campaign 5: The Geometric & Symmetry Lens on P vs. NP & 3-SAT (H-403 – H-452) & 457 Lean 4 Constructive Theorems"
category: research
area: p-vs-np
status: active
created: "2026-12-03"
updated: "2026-12-03"
sources:
  - razborov-rudich-1997
  - grigoriev-2001-sos-lower-bound
  - ercsey-ravasz-2011-continuous-sat
  - cook-1976-extended-resolution
  - pudlak-1997-clique-coloring
  - laderman-1976-3x3
---

# Campaign 5: The Geometric & Symmetry Lens on P vs. NP & 3-SAT (`H-403` – `H-452`)

> **Executive Summary:** Inspired by the classical geometric-translation ethos in modern mathematics (turning messy discrete problems into polytopes, symmetries, dual transforms, curved manifolds, and spectral waves), we executed **50 falsifiable geometric & symmetry experiments (`H-403` through `H-452`, Waves 39–43)** across **5 distinct geometric worlds** (`data/campaign_5_geometry/wave_39.json`..`wave_43.json`). Every experiment cleared the hardened [`scripts/agent_gate.py`](../../scripts/agent_gate.py), adding **+89 exported constructive Lean 4.14.0 theorems** across 5 new modules (`GeomPolytope`, `GeomSymmetry`, `GeomSpheres`, `GeomSpectral`, `GeomSynthesis`) to reach **457 exported (`1,041` total) theorems across 29 files (`27,255` lines)** with **zero `sorry`, zero `native_decide`, and zero `Classical.choice`**, plus an interactive visual [`dashboard/geometric_atlas.html`](../../dashboard/geometric_atlas.html).

## 1. Global Verdict Scoreboard (`H-403` – `H-452` & Cumulative `H-001` – `H-452`)

| Metric | Campaign 5 (`H-403`–`H-452`) | Cumulative Lab (`H-001`–`H-452`) |
| :--- | :---: | :---: |
| **Total Hypotheses Executed** | **50** (`Waves 39–43`) | **452** ([`hypothesis_ledger.yaml`](hypothesis_ledger.yaml) `v13`) |
| **Confirmed** | **49** (`98.0%`) | **343** (`75.9%`) |
| **Surprising Twist** | **1** (`2.0%`, `H-448`) | **55** (`12.2%`) |
| **Partial / Nuanced** | **0** (`0.0%`) | **40** (`8.8%`) |
| **Refuted / Falsified** | **0** (`0.0%`) | **14** (`3.1%`) |
| **Lean 4.14.0 Exported Theorems** | **+89 new** (`5` Geometric modules) | **457 exported (`1,041` total)** across **29 files** (`27,255` lines) |
| **Lean 4.14.0 TCB / Axiom Hygiene** | **0 `sorry`, 0 `native_decide`, 0 `Classical.choice`** | **Frozen `Basic.lean` SHA OK, 457/457 `#print axioms` verified** |

---

## 2. World 1 — Polytopes, Tropical Geometry, Homology & Curvature (`Wave 39: H-403`–`H-412`)

- **Hypercube Carving & `1/2`-Center Trap (`H-403`, `H-404`, `H-405`):** `60/60 (100%)` UNSAT random `3-SAT` instances (`n = 10..14`) strictly contain the fractional center `(1/2,...,1/2)` with `+0.50` slack, while UNSAT `Horn-SAT` fails LP immediately (`0/10`) and `2-SAT` sits on the zero-slack boundary (`0.00`). Chvátal–Gomory rounds collapse `PHP_3..PHP_5` in `(2, 2, 3)` rounds. Exact Yannakakis slack matrices expose fooling-set gaps `Cut(K_5)` (`rank = 11 < fs = 16`) and non-bipartite `Matching(K_4)` (`rank = 7 < fs = 10`).
- **Tropical & Nullstellensatz (`H-406`, `H-407`, `H-408`):** Exact tropical equivalence `T(x) = 0 ↔ SAT` holds on 100% of `2^n` vertices with monotone `O((log m)/β)` Maslov convergence; `Tseitin K_4` exhibits a 2-degree `F_2` Nullstellensatz collapse (`3` vs. `5` in `F_{1009}`), whereas UNSAT `3-SAT` shows zero char-2 collapse (`[3, 4, 4]`); Sinkhorn Birkhoff scaling matches `Perm(A)/Cap(A)` to `1.54e-15` yet misses `J_{10}` by `2,755.7×`.
- **Shattering, Betti Homology & Forman–Ricci Curvature (`H-409`–`H-412`):** Solution spaces shatter from `1.07` giant clusters (`α = 1.5`) to peak `3.20` clusters (`α = 3.2`) and `50.5%` frozen backbone (`α = 4.26`). Exact `F_2` homology (`∂_1 ∂_2 = 0`, `∂_2 ∂_3 = 0` on `107/107` complexes) detects genuine **non-contractible `VR_2` 1-holes** (`V = 26, β_0 = 1, β_1 = 4, β_2 = 0`). Forman–Ricci curvature separates critical `2-SAT` (`-0.81`) vs. `3-XOR-SAT` (`-2.57`) vs. deep negative hyperbolicity of `3-SAT` (`-12.68`, `r = 0.873` vs. `log(1 + CDCL conflicts)`). Certified by **18 constructive theorems** in [`GeomPolytope.lean`](../../lean/PnpLab/GeomPolytope.lean) (including `gp_half_center_satisfies_all_3clauses`, `gp_tropical_sat_iff`, `gp_boundary_sq_zero`, `gp_boundary2_boundary3_sq_zero`).

---

## 3. World 2 — Symmetry Groups, Discrete Theta/MacWilliams & Gauge Frustration (`Wave 40: H-413`–`H-422`)

- **Automorphism Collapse & Fragility (`H-413`, `H-414`):** Combinatorial benchmarks carry huge `|Aut(φ)|` (`PHP_4 = 2,880`, `PHP_7 = 203,212,800`, `Ramsey K_6 = 1,440`), whereas **`80/80 (100%)` random `3-SAT` instances at `α = 4.26` are completely rigid (`|Aut| = 1`)**. Automated Shatter SBP slashes `PHP_7` conflicts **`322.1×`** (`7,086 → 22`), yet injecting just `2` weak UNSAT-preserving clauses collapses `|Aut|` to `1` and snaps conflicts back up **`165.6×`**.
- **Discrete Theta-Lift / MacWilliams Wall (`H-415`, `H-416`):** On `3-XOR-SAT`, discrete Poisson summation & MacWilliams transforms are `0.00`-error exact (`0.00%` off-lattice energy, sharp dual lattice); on nonlinear `3-SAT`, dual support inflates **`16.9×`** and smears across **`93.0%` of the entire `2^{14}` dual cube** (`85.5%` off-lattice energy), visually explaining why linear Theta lifts shatter on `3-SAT`.
- **WL Wall, GCT Orbits, Cheeger, Wilson Loops & Zaslavsky (`H-417`–`H-422`):** Both `1-WL` and `2-WL` fail on `Shrikhande` vs. `Rook 4×4` (`srg(16,6,2,2)`) and `CFI(K_4)`; `dim Stab(Det_n) = 2n^2 - 2` vs. `dim Stab(Perm_n) = 2n - 2`; Cheeger's inequality passes `155/155` solution components as `λ_2 → 0`; `Z_2^n` gauge-invariant **Wilson loops** are `0.0%` frustrated on scrambled ferromagnets (`∈ P`) vs. **`51.7%` irreducible negative loops (`W = -1`)** on hard `3-SAT`; and Zaslavsky's chamber identity matches `10/10` graphs (`Grötzsch = 167,400`). Certified by **15 constructive theorems** in [`GeomSymmetry.lean`](../../lean/PnpLab/GeomSymmetry.lean) (`6` zero-axiom `∅` proofs including `gs_poisson_linear_code_n3`, `gs_shrikhande_not_iso_rook`, `gs_wilson_triangle_gauge_invariant`, `gs_burnside_sum_identity`).

---

## 4. World 3 — Spheres, Morse Landscapes, Chaos & Hyperbolic Embeddings (`Wave 41: H-423`–`H-432`)

- **Spherical SDP & Degree-3 Wall (`H-423`, `H-424`):** Certified Burer–Monteiro SDP matches exact `C_5 = 4.52254` (`4/SDP = 0.88446`) and achieves `0.9659` GW ratio on random `3-regular` Max-Cut (`0.9805` on Max-2-SAT), while `3-XOR`-encoded `3-SAT` vanishes identically in the pairwise SDP (`max|C| = 0.0000`), trapping GW at random `7/8`.
- **Morse Saddles, CTDS Chaos, Optimal Transport & Bethe Hessian (`H-425`–`H-428`):** Spurious positive-energy local minima surge from `0.0%` (`α = 1.5`) to `28.3%` (`α = 4.26`); `CTDS` RK4 chaos jumps to `62.5%` chaotic trajectories (`mean λ_max > 0`, exponential escape tail `R^2 = 0.957`, `24×24` fractal basin roughness doubling `6.7% → 14.6%`); `100%` of inter-cluster pairs face positive minimax energy barriers (`mean = 1.156`, `W_1 = 4.946`); and Bethe Free Energy convexity (`2-SAT: λ_min = +1.189`) breaks into spin-glass instability (`3-SAT @ 4.26: λ_min = -1.343`, `92%` unstable).
- **Hyperbolic `H^2` Poincaré Disk, Hilbert Ideals & Ramanujan Expanders (`H-429`–`H-432`):** Hyperbolic `H^2` slashes binary-tree distortion **`11.63×`** (`0.1612 → 0.0139`) and beats `R^2` on tree-like `2-SAT` (`0.1542 → 0.0746`), while random `3-SAT` expanders resist BOTH (`H^2 = 0.3060`, `22.09×` worse than trees); `dim_{F_2}(F_2[x]/I) == #SAT` on `80/80`; and random `3-SAT` sustains a Ramanujan-like bipartite spectral gap `0.2326` (**`181×` larger** than banded `0.00128` at `n = 80`). Certified by **18 constructive theorems** in [`GeomSpheres.lean`](../../lean/PnpLab/GeomSpheres.lean) (universal `gsph_cauchy_schwarz_int`, `gsph_k3_sdp_gt_int`, `gsph_poly_energy_zero_iff_sat`, `gsph_3sat_nonconvex_witness`).

---

## 5. World 4 — Waves, Quantum Curvature, Entanglement, Hodge & `GOE` Chaos (`Wave 42: H-433`–`H-442`)

- **Fourier Sensitivity & Glauber Slowdown (`H-433`, `H-434`):** Mean Fourier degree climbs monotonically `3.21 → 5.47` (`α = 1.5 → 4.26`) while noise stability drops `0.517 → 0.318`; Glauber relaxation `τ_rel` at `n = 10, β = 3` hits `863.7` (**`11.1×`** slower than `2-SAT` and `480,568` on the 2-valley trap).
- **Quantum Fubini–Study Curvature & Berry Phase (`H-435`, `H-436`):** On the `n = 8` 2-valley `3-SAT` trap, the Fubini–Study metric explodes to **`g(s*) = 731,171.9`** (**`91,396×`** above easy SAT `8.00`), aligned exactly with the minimum gap `s* = 0.57348`; 2-parameter complex non-stoquastic Berry curvature concentrates `14.6×` at the crossing (`U(1)` gauge-invariant to `1.30e-15`).
- **Entanglement, Discrete Hodge, Spectral Dimension, `GOE` Chaos & Fisher Curvature (`H-437`–`H-442`):** Banded 1D `3-SAT` obeys strict **Area Law** (`S_A ≤ 1.526 bits`, Schmidt rank `≤ 4`) vs. **Volume Law** growth on random `3-SAT` (`1.842 → 2.631 bits`); WalkSAT local-search drift carries **`13.39%` discrete Hodge curl energy** (`1.95×` higher than `2-SAT`, vs. `0%` for gradient descent); heat-kernel spectral dimension collapses `4.32 → 0.60`; **Random-Matrix Theory** moves from integrable `1-SAT` (`⟨r⟩ = 0.3931`, `Poisson = 0.3863`) through `2-SAT` (`0.4195`) to **Wigner–Dyson `GOE` quantum chaos on hard `3-SAT` (`⟨r⟩ = 0.5360` vs. `GOE = 0.5307`)**; and Fisher heat capacity `C_V` peaks `5.9×` across the phase transition. Certified by **19 constructive theorems** in [`GeomSpectral.lean`](../../lean/PnpLab/GeomSpectral.lean) (`gsp_laplacian_quad_eq_zero_iff`, `gsp_hodge_pythagoras_q2`, `gsp_parseval_n3`, `gsp_berry_plaquette_gauge_invariant`).

---

## 6. World 5 — The 10-Invariant Fingerprint, Barriers, Discrete `Θ_φ(t)` & Synthesis (`Wave 43: H-443`–`H-452`)

- **10-Invariant Geometric Fingerprint Matrix (`H-443`):** Every tractable family exhibits a distinct geometric degeneracy (`Horn`: LP slack `-0.50`; `2-SAT`: `B_n` deg-3 `0.00`; `3-XOR-SAT`: MacWilliams off-lattice `0.0000`; `Banded 3-SAT`: Area-Law `S_A = 0.45`; `PHP_3`: `|Aut| = 144`), while `Random 3-SAT @ 4.26` simultaneously blocks ALL 10 shortcuts (min standardized pairwise separation `1.63σ`).
- **Why Naive Geometry Hits the Barriers (`H-444`–`H-447`):** Across 5 geometric invariants, `AC^0` (`28.56σ`) and `2-SAT` (`22.45σ`) separate starkly from uniform random functions, yet P-computable **5-round reversible Feistel PRFs collapse to `max |z| = 0.54σ`** (Razborov–Rudich Natural Proofs wall!). Degree-2 SDP is completely blind to `3-LIN` Håstad gaps (`0.0052` vs. true `0.2539`). And while the literal discrete Theta-transform `Θ_φ(t) = ∑ e^{-t·unsat(x)}` converges to `#SAT` to `6.06e-09`, inverting poly-time small-`t` moments hits an exponentially exploding Laplace–Vandermonde condition number (`κ = 10^{18.1}` at `K = 16`).
- **Surprising Twist (`H-448`) & Synergy (`H-449`–`H-452`):** Fiedler spectral ordering recovered scrambled spatial bandwidth by **`4.68×`** (`41.1 → 8.8`), yet dynamic VSIDS inside `c_cdcl_super.c` remained largely invariant (`0.952×` conflicts). Combining World 2 symmetry quotienting with World 1 Cutting Planes collapsed `PHP_4..PHP_20` and `Mutilated 4×4..12×12` to exact **`O(1)` (`2` inequalities, `1` step)**. Certified by **19 constructive theorems** in [`GeomSynthesis.lean`](../../lean/PnpLab/GeomSynthesis.lean) (`gsy_theta_ge_sharp_sat`, `gsy_theta_le_upper_bound`, `gsy_3lin_random_half_sum`, `gsy_php_quotient_collapse_unsat`).

## 7. Cross-Links
- [Interactive Visual Geometric SAT Atlas](../../dashboard/geometric_atlas.html)
- [Hypothesis Ledger (`H-001`–`H-452`)](hypothesis_ledger.yaml)
- [Knowledge Graph `v14`](../overview/knowledge-graph.md)
- [Campaign 4: Deep Strike (`H-363`–`H-402`)](campaign4-deep-strike-2026.md)
- [Lean 4 Code Analysis](../../lean/ANALYSIS.md)
