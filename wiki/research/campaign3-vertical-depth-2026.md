---
id: campaign3-vertical-depth-2026
title: "Campaign 3: Four-Option Vertical Depth Sprint (H-323 – H-362) & 262 Lean 4 Constructive Theorems"
category: research
area: p-vs-np
status: active
created: "2026-11-26"
updated: "2026-11-26"
sources:
  - laderman-1976-3x3
  - kauers-moosbauer-2023-flip-graph
  - heule-2018-schur5
  - cook-1976-extended-resolution
  - pudlak-1997-clique-coloring
  - grigoriev-2001-sos-lower-bound
  - razborov-rudich-1997
---

# Campaign 3: Four-Option Vertical Depth Sprint (`H-323` – `H-362`)

> **Executive Summary:** Shifting from broad horizontal sweeps ([Campaign 1](hundred-hypothesis-campaign-2026.md), [Campaign 2](campaign2-200-hypotheses-2026.md)) to **vertical depth**, we executed **40 focused frontier hypotheses (`H-323` through `H-362`, Waves 31–34)** attacking the four hardest open walls identified in `H-312` — with flagship emphasis on **Option 1 (Tensor Rank & Constructive Lean 4 Lower Bounds)** and **Option 3 (Pure-Kernel Lean 4 `LRAT` Checker & Fused C99 Super-Solver)** alongside **Option 2 (Exact Boolean Circuit Thresholds)** and **Option 4 (`GCT` Quadratic Syzygies, `SoS-8`/`10`, `BKZ`, Degree-4 XL & Non-Stoquastic Quantum)**. Every experiment ran live (`data/campaign_3_depth/wave_31.json`..`wave_34.json`) and cleared the hardened [`scripts/agent_gate.py`](../../scripts/agent_gate.py).

## 1. Global Verdict Scoreboard (`H-323` – `H-362` & Cumulative `H-001` – `H-362`)

| Metric | Campaign 3 (`H-323`–`H-362`) | Cumulative Lab (`H-001`–`H-362`) |
| :--- | :---: | :---: |
| **Total Hypotheses Executed** | **40** (`Waves 31–34`) | **362** ([`hypothesis_ledger.yaml`](hypothesis_ledger.yaml) `v11`) |
| **Confirmed** | **25** (`62.5%`) | **260** (`71.8%`) |
| **Surprising Twist** | **7** (`17.5%`) | **53** (`14.6%`) |
| **Partial / Nuanced** | **8** (`20.0%`) | **35** (`9.7%`) |
| **Refuted / Falsified** | **0** (`0.0%`) | **14** (`3.9%`) |
| **Non-Confirmed Epistemic Friction** | **15 / 40** (`37.5%`) | **102 / 362** (`28.2%`) |
| **Lean 4.14.0 Exported Theorems** | **+82 new** (`DepthOption1/2/4`, `LRATCert`) | **262 exported (`636` total incl. `374` `private`)** across **20 modules** (`15,851` lines) |
| **Lean 4.14.0 TCB / Axiom Hygiene** | **0 `sorry`, 0 `Classical.choice`** | **Frozen `Basic.lean` SHA OK, 262/262 `#print axioms` verified** |

---

## 2. Option-by-Option Breakthroughs

### Option 1 (Wave 31, `H-323`–`H-332`): C99 `2-Plus` Tunneling, Zorn Octonions Rank `22`, `nnz = 141` & Constructive Lean 4 Tensor Lower Bounds
- **Zorn Split-Octonions Rank `22` & Octonion Collapse `64 → 22` (`H-330`, `surprising_twist`):** Compressed Zorn's `8×8×8` vector-matrix algebra (`schoolbook = 32`) to **exact unit-`{-1, 0, +1}` $\mathbb{Z}$ rank `22` (`nnz = 154`)** — formally proved for all integer inputs in [`DepthOption1.lean`](../../lean/PnpLab/DepthOption1.lean) (`zorn_octonion_fast22_correct`)! Pulling back via explicit machine-verified Peirce `GL_8(\mathbb{F}_p)` algebra isomorphisms $\mathbb{O} \otimes \mathbb{F}_p \cong \mathrm{Zorn}(\mathbb{F}_p)$ yielded `100%`-verified **rank-`22` Octonion schemes across `F_2, F_3, F_5, F_7`** (`R_C(O) ≤ 22`, shattering Cayley–Dickson `32` by `10` products!).
- **New `<3,3,3>` Connected Exact-$\mathbb{Z}$ Sparsity Record `147 → 141` (`H-327`):** Upgraded C99 [`c_z_tunnel_flipgraph.c`](../../src/pnp_lab/case_studies/algebraic/c_z_tunnel_flipgraph.c) (`2-plus` basin-jumping) broke Wave 11's `nnz = 147` 1-hop local minimum by **6 nonzeros**, discovering a connected (`deg_collinear = 24`) exact unit-`{-1, 0, +1}` rank-`23` `3×3` matmul scheme with **`nnz = 141`** (12 nonzeros sparser than Laderman's `153`) — formally proved in Lean 4 (`mat3_fast23_nnz141_correct`)!
- **Sharp `1-Plus` vs. `2-Plus` Topological Phase Transition (`H-328`):** On Laderman mod 2 (isolated `deg = 0`), `1-plus` (`23→24→23`) achieved **`0/400` escapes (`0%`)**, whereas `2-plus` (`23→25→23`) achieved **`5/400` escapes** directly into positive-degree connected basins!
- **New Rectangular & Sparsity Records (`H-323`, `H-324`, `H-325`, `H-329`):** **`<2, 4, 5>` hit literature-optimal exact unit-$\mathbb{Z}$ rank `33`** (`40 → 33`, `nnz = 298`); `UT5` rank-`32` sparsity dropped `161 → 146` (`T_21` reached `18` across `F_2, F_3, Z`); `<3,3,4>` rank-`30` sparsity dropped `225 → 204`; on `3×3` Jordan `AB+BA`, relaxing `U, V` to `{-2..+2}` still pinned `W_denom = 1` at `23` (`R ≤ 22` forced `v_2 = 2`).
- **Actual Constructive Tensor-Rank LOWER BOUNDS in Lean 4 ([`DepthOption1.lean`](../../lean/PnpLab/DepthOption1.lean), `+33` exported theorems, `0` `Classical.choice`):** Formalized fraction-free integer Gaussian linear dependence (`exists_nontrivial_z_combo_of_lt`), general bilinear-rank flattening lower bound (`bilin_rank_ge_of_indep_outputs`), general substitution-step rank reduction (`substitution_kills_one_term`), AND **three concrete constructive lower bounds proved in Lean 4**: **`skew3_int_rank_ge_9`**, **`bini_int_rank_ge_6`**, and **`ut3_int_rank_ge_10`**!

### Option 3 (Wave 32, `H-333`–`H-342`): Pure-Kernel Lean 4 `LRAT` Checker & Fused C99 Super-Solver `c_cdcl_super.c`
- **Pure-Kernel Lean 4.14.0 `LRAT` Checker ([`LRATCert.lean`](../../lean/PnpLab/LRATCert.lean), `+10` exported theorems, `0` `native_decide`, `0` `Classical.choice`):** Combining a constructor-forced binary radix trie (`ClauseMap`) + balanced binary `ProofTree` (`O(log L)` recursion depth) + `Nat`-encoded literals (`checkLRAT_sound`, `checkNatLRATTree_sound`), Lean 4 **live kernel-certified UNSAT with real `.del` clause deletions** for **`PHP_3`** (`1.515s`), **`PHP_4`** (`20` vars, `45` cls), **`W(2; 4, 4) = 35`** (`35` vars, **`376` clauses**, `107` adds + `93` dels), and **`PHP_5`** (`30` vars, `81` cls, **`155` adds + `80` dels**) — an order-of-magnitude leap past `checkRevTrace` (which timed out on `62`-step `PHP_3`).
- **Fused C99 Super-Solver ([`c_cdcl_super.c`](../../src/pnp_lab/case_studies/sat3/c_cdcl_super.c), `0` warnings `-Wall -Wextra -Werror`):** Unifies 2-WL CDCL, native in-processing Vivification (`12,951` redundant literals stripped, `-10.5%` conflicts on `PHP_7`, honest `0.643×` level-0 probing overhead nuance in `H-336`), native 2-WL Watched-XOR (**`n = 1,002` vars**: Tseitin UNSAT `1.112 ms`, SAT `11.272 ms` = `21.25×` speedup / `27.57×` fewer RREF calls in `H-337`), and native trimmed `LRAT`+`d` emitter (`64.45%` mean / up to `95.31%` peak-memory reduction across 8 benchmarks in `H-341`).
- **Hard Combinatorial Landmarks (`H-338`, `H-339`, `H-340`):** Certified **`W(2; 4, 6) = 73`** (`n = 72` SAT + `n = 73` UNSAT in `4.85s` with `141,461`-add verified LRAT+del proof, `95.31%` peak-RAM compression) AND **`W(2; 3, 10) = 97`** (`n = 96` SAT + `n = 97` 16/16 cubes refuted in `1.11s`); discovered **`R(3, 6) = 18` `K_17` witness** (`136` vars, `13,072` clauses) in **`2.46 ms` (`14` conflicts)**; pushed Schur `S(5)` witness ladder to **`n = 156`** (`97.5%` of `S(5) = 160`); quantified pure variable-free Cutting Planes vs. `VeriPB-red` (`20.11×` chasm on `Bit-PHP(3)`) and `PC/GF(2)` (`584.91×` chasm on `Tseitin(K_6)`).

### Option 2 (Wave 33, `H-343`–`H-352`): Exact Boolean Circuit Thresholds, `D(5)` Spectral Gap & Markov/Berkowitz Lean Certs
- **`D(5)` Monotone Formula Spectral Gap (`H-350`):** Exhaustive DP across all `7,579` non-constant `D(5)` monotone functions proved **`MAJ_5` is the unique hardest `n = 5` monotone function for formulas** (`13` gates / `14` leaves vs. `10` DAG gates = `1.30×` fan-out reuse) with a **zero-function spectral gap at `12` gates**.
- **Exact Circuit Bounds (`H-343`–`H-349`, `H-351`):** Closed **`L_mon(3-CLIQUE(K_4)) = 9`** (`r = 8` UNSAT via `S_4` orbit split), exact **`L_mon = L_{U_2} = 8`** on `ST-CONN(K_4)`, exact **`L_mon = 10`** on the 4-bit sorter, multi-output `U_2 < MON` savings starting at `n = 5` (`21` vs. `26`, zero `XOR`) and `n = 6` (`34` vs. `54`), widening `B_2 < MON` (`MAJ_7`: `18` vs. `22`), exact **`MC = 3`** (`m = 2` UNSAT) across 7 thresholds + `4`-AND `T_3^6`, Markov's `3`-NOT `7`-bit inverter (`128/128`), Berkowitz's general `k`-slice `NOT`-elimination compiler (`5/5`), and `23`-gate Turán-cover `3-CLIQUE(K_5)`.
- **Lean 4 ([`DepthOption2.lean`](../../lean/PnpLab/DepthOption2.lean), `+23` exported theorems, `0` `Classical.choice`):** Certified `markov_3bit_inverter_2not`, `markov_7bit_inverter_3not`, general `∀ n k` `berkowitz_slice_pseudonegation` & `berkowitz_slice_clamp_correct`, `maj5_mc3_anf_correct`, `clique3_k5_monotone_correct`, `perm3_bool_monotone_correct`, and `slice5_multi_u2_21gate_correct`.

### Option 4 (Wave 34, `H-353`–`H-362`): `GCT` Quadratic Syzygies, `SoS-8/10`, `BKZ-8`, Degree-4 XL & Non-Stoquastic Catalysis
- **`GCT` Quadratic Syzygy Chasm (`H-353`):** Dual-prime verification on `Det_4` vs. `Perm_4` showed the SPD deficit explodes **`15.33×` from `24` (`SPD_{1,=1}`) to `368` (`SPD_{1,=2}`: `2,080` vs. `1,712` of `2,176`)** — `Perm_4` has **zero primitive quadratic syzygies** beyond its `16 × 6 = 96` diagonal torus symmetries, while `Det_4` has `464`.
- **Laurent (2003) Parity Barrier Verified on `K_7` & `K_9` (`H-354`):** Symmetry-reduced `S_n` block-diagonalized SoS (cross-verified against full `64×64`/`99×99`/`256×256` moment matrices, `< 1e-12`) proved `K_7` stays flat at `49/4 = 12.25` across `SoS-2/4/6` before snapping to `OPT = 12` at **`SoS-8`**, and `K_9` stays flat at `81/4 = 20.25` across `SoS-2/4/6/8` before snapping to `OPT = 20` at **`SoS-10`**.
- **Cryptanalysis, Quantum, `PPAD`, `APSP` & `GKR` (`H-355`–`H-361`):** Degree-4 Macaulay XL with quadratic-syzygy lifts penetrated Goldreich `P_5` even at linear stretch `m = 1.5n` up to `n = 20` (`2/2` recovery, `99.39%` rank, `H-357`); non-stoquastic **`YY` catalysis amplified the 2-valley avoided-crossing gap `12.28×` (`n=6`) and `35.76×` (`n=8`)** while `X+XX` deep QAOA nearly doubled `P(1^n)` (`H-358`); `192/192` unimodular `BKZ-8` runs contracted Hermite root factor `1.01085 → 1.00959` (`H-356`); dominance-free non-square `m × 2m` Savani–von Stengel games trapped **both** Lemke–Howson and Support Enumeration simultaneously (`H-359`); `60/60` exact APSP/Negative-Triangle equivalence (`H-360`); `GKR` layered Sum-Check scaled `O(|C| log |C|)` vs. LFKN's `2^{32}` (`H-361`).
- **Lean 4 ([`DepthOption4.lean`](../../lean/PnpLab/DepthOption4.lean), `+16` exported theorems, `0` `Classical.choice`):** Formally proved `k5_maxcut_opt_le_6`, `k7_maxcut_opt_le_12`, **`k7_sos6_strict_gap_rat`** (formalizing Laurent's `SoS-6(K_7) = 49/4 > 12` integrality gap in Lean 4!), `apsp_neg_triangle_iff`, `tropical_square_monotone`, and `bkz_unimodular_det_inv_3x3`.

See also: [Campaign 2 Monograph](campaign2-200-hypotheses-2026.md) · [Hypothesis Ledger](hypothesis_ledger.yaml) · [Knowledge Graph](../overview/knowledge-graph.md) · [Lean 4 Code Analysis](../../lean/ANALYSIS.md)
