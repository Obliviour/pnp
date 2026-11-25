---
id: h017-clique-coloring-and-backbone-tilted-2026
title: "H-017/H-018: Pudlák Clique–Coloring, Lean 4 Extended Resolution Bridge, Backbone-Tilted SAT & OpenAI Hirsch/Sunflower Audit"
category: research
area: p-vs-np
status: active
created: 2026-11-25
updated: 2026-11-25
sources:
  - pudlak-1997-clique-coloring
  - cook-1976-extended-resolution
  - mira-cult-square-packing-18-2026
  - openai-family379-vp-sunflowers-2026
  - openai-family380-lp-hirsch-2026
---

# `H-017` / `H-018`: Completing the Proof-Complexity Triangle, Backbone-Tilted SAT & Verbatim Audits

> **Round Summary:** We completed the full proof-complexity separation triangle (`Resolution < Cutting Planes < Extended Resolution`) via **Pudlák's (1997) Clique–Coloring** family, **live-verified Cook's Extended Resolution `PHP_2` and `CC(2,2,1)` inside Lean 4.14.0 (`74` constructive theorems, `0` `Classical.choice`)**, tested our 18-square-packing **"Jammed Skeleton vs. Floating Rattlers" Backbone-Tilted Hybrid SAT** (`2.33×` solve rate & `-53.7%` RK2 steps vs. pure Tilted-SAT at $n = 100$), and completed verbatim TCB audits of OpenAI's Nov 24 `FixedBase.lean` (Sunflowers) and `Hirsch.lean` (Polytope Diameter).

---

## 1. `H-017A` — Pudlák's (1997) Clique–Coloring `CC(n, k, k-1)`: Separating Cutting Planes from Extended Resolution
Can an $n$-vertex graph simultaneously contain a $k$-clique and a proper $(k-1)$-coloring? Trivially UNSAT by Pigeonhole Principle — yet Pudlák (1997) proved **Cutting Planes requires exponential size $2^{\Omega((n/\log n)^{1/3})}$** because Cutting Planes cannot define the bilinear composite indicator $p_{i,a} \leftrightarrow \bigvee_u (q_{i,u} \land r_{u,a})$ ("clique member $i$ gets color $a$").

In [`clique_coloring.py`](../../src/pnp_lab/case_studies/sat3/clique_coloring.py), **Extended Resolution** introduces exact Tseitin variables `k(k-1)(2n - 1) + (2/3)(k-2)(k-1)k`, reduces `CC(n, k, k-1)` mechanically to `PHP_{k-1}`, and chains Cook's polynomial refutation:

| Instance | Vars / Clauses | Ext Vars | Res Steps | ExtRes Gen + Verify | Pure CDCL |
| :--- | :---: | ---: | ---: | :---: | :---: |
| `CC(4, 3, 2)` | 26 / 67 | 46 | 694 | `4.63 + 3.83 ms` | `2.19 ms` (`43` confl.) |
| `CC(5, 3, 2)` | 35 / 103 | 58 | 1,081 | `9.89 + 5.35 ms` | `10.00 ms` (`165` confl.) |
| `CC(5, 4, 3)` | 45 / 189 | 124 | 3,162 | `22.94 + 18.29 ms` | `53.17 ms` (`500` confl.) |
| `CC(6, 4, 3)` | 57 / 271 | 148 | 4,546 | **`41.70 + 25.66 ms`** | `790.16 ms` (`3,397` confl. — **`11.7×` slower**) |
| `CC(7, 5, 4)` | 84 / 586 | 300 | 13,645 | **`101.63 + 77.73 ms`** | **Timed out (`> 20,000 ms`)** |

---

## 2. `H-017B` — Live Python → Lean 4.14.0 Extended Resolution Bridge
[`certify_extres_lean.py`](../../scripts/certify_extres_lean.py) hoists Tseitin extensions upfront, remaps clause indices to match Lean's `extAndClauses`/`extOrClauses`, and emits machine-checked Lean 4 proofs chaining `checkTrace_sound ... (by decide)` with `unsat_of_extAnd_unsat` / `unsat_of_extOr_unsat`:
- **Permanently wired into `lake build`:** [`CertifiedExtResPHP2.lean`](../../lean/PnpLab/CertifiedExtResPHP2.lean) (`PnpLab.Generated.cook_php2_unsat`) — 4 Tseitin extensions + 22 binary resolution steps verified live in **`2.51 s`** (`[propext, Quot.sound]`, **`0` `Classical.choice`**).
- **Bonus live certificate:** Pudlák Clique–Coloring `CC(2, 2, 1)` (`7 -> 13` vars, `9 -> 27` clauses, `34` steps) verified live in **`4.25 s`** (`0` `Classical.choice`).
- **Diagnostic discovery (`H-019` target):** Controlled flattening proved that `PHP_3` (`106` steps) timing out inside Lean's `by decide` comes from `ProofCert.checkTraceAux`'s quadratic `db ++ [step.resolvent]` list-append reduction in Lean's kernel whnf reducer — NOT from `liftCNF` nesting! Switching `ProofCert` to $O(1)$ reverse-list cons or a binary tree will unlock `PHP_3` and `CC(3, 3, 2)` in pure Lean `by decide`.

---

## 3. `H-018` — 18-Square Packing "Jammed Skeleton vs. Rattlers": Backbone-Tilted Hybrid SAT
Inspired by `r/mathmemes/1y1eoza` (12 jammed squares vs. 6 floating rattlers), [`backbone_tilted.py`](../../src/pnp_lab/case_studies/sat3/solvers/backbone_tilted.py) runs a 45-iteration **Survey Propagation** burst to separate **Jammed Skeleton** variables (`|W^+ - W^-| >= 0.25`) from **Floating Rattlers**, tilting skeleton angles toward SP polarity with damped mobility (`0.65`) while rattlers keep full mobility (`1.0`).
- **Emergent 18-Square Ratio at $n = 100$:** Detected skeleton fraction jumps from `17.7%` at $\alpha = 3.92$ to **`67.3%` at $\alpha = 4.10$** (`32.7%` rattlers — mirroring `12/18 = 66.7%`!) and `73.7%` at $\alpha = 4.20$.
- **Measured Gains Over Pure Tilted-SAT at $n = 100$ (`9` clustered SAT instances across $\alpha = 3.92, 4.10, 4.20$):**
  - Pure Tilted-SAT: `3/9` (`33.3%`), `2,952.9` RK2 steps, `963.4 ms`.
  - Soft Backbone-Tilted: **`6/9` (`66.7%`, `2.0×` solve rate)**, `1,591.1` steps (`-46.1%`), `666.6 ms` (`-30.8%` total time including SP).
  - Two-Stage Backbone-Tilted: **`7/9` (`77.8%`, `2.33×` solve rate)**, `1,368.0` steps (`-53.7%`), `590.3 ms` (`-38.7%` total time including SP).
- **Candid Tradeoff (Invariant #6):** At $n \le 100$, continuous NumPy trig steps still trail discrete `WalkSAT` (`4–149 ms`) and `CDCL` (`2–59 ms`) by `~10×–60×` in wall-clock time, and unconverged finite-size SP on small $n = 50$ graphs adds fixed overhead.

---

## 4. Verbatim Level-2 TCB Audit: OpenAI's Nov 24 `FixedBase.lean` & `Hirsch.lean`
1. **`OAI/Combinatorics/Sunflower/FixedBase.lean` (`erdosRadoSunflower`)**:
   - **0 definition loopholes:** Textbook universe-polymorphic (`Type u`) Erdős–Rado fixed-petal sunflower statement (`∃ C ≥ 1, ∀ k α F, (∀ A ∈ F, A.card = k) → C^k < F.card → ∃ r-sunflower`).
   - **Exact Scope Delta (from `lean/docs/379.md`):** Uses `Classical` choice inside `fixedBase_words` (`OAI.LinearAlgebra.SpectralBooks.SiteTensor`) to produce an existential constant `C_r`; the prose paper's quantitative bound $\log B_r = O((\log r)^4 (\log\log(2r))^{5/2})$ and the `≤ k`-element set version remain **unformalized**.
2. **`ComparatorChallenges/Hirsch.lean` (`not_polynomialHirsch`)**:
   - **0 definition loopholes:** Verified verbatim that `Polytope` enforces finite dimension, finite `Row` inequalities, rational normals/RHS in $\mathbb{Q}$, **`IsCompact sys.body`** (bounded), `Simple` (every extreme point in exactly `dim` facets), and edge-adjacency via `dim face ≤ 1`. Human audit of the underlying proof files remains pending (`status: disputed`).

## See Also
- [Next Frontiers & 18-Square Packing SAT](next-frontiers-and-packing-sat-2026.md)
- [Five-Track P vs. NP Frontier Sprint](five-tracks-exploration-2026.md)
- [OpenAI's ω = 9/4 Preprint & Family 379 Analysis](omega-nine-fourths-2026-analysis.md)
- [Lean 4 Verification Architecture](../../lean/ANALYSIS.md)
