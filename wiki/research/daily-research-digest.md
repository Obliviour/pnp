---
id: daily-research-digest
title: Daily 9:00 a.m. PT Research Pulse — Automated Reddit/arXiv Ingest & Top-10 Experiments
category: research
area: p-vs-np
status: active
created: '2026-12-23'
updated: '2026-12-25'
sources:
- handoff-google-doc
- scottaaronson-bqp-lives-dec2026
- reddit-crypto-subexp-ecdlp-dec2026
- hexagon-ecdlp-lhalf-dec2026
- reddit-accelerate-1ycpm75-postai-crypto
- reddit-accelerate-1yjbz27-galactic-lean
- reddit-compsci-thin-matmul-dec2026
- reddit-accelerate-1yk0h12-riemann-encabulator
- arxiv-lower-bounds-for-the-weisfeiler-lema-20261223
- reddit-thin-matrix-multiplication-in-o-n-ti-20261223
- arxiv-hitting-is-nullstellensatz-in-disgui-20261223
- reddit-microsoft-ceo-shares-update-on-the-c-20261223
- arxiv-exact-subexponential-counting-of-lin-20261223
- arxiv-complexity-of-real-time-quantum-impu-20261224
- arxiv-high-order-unitary-designs-with-opti-20261224
- reddit-a-subexponential-quantum-algorithm-f-20261224
- arxiv-gradient-descent-is-optimal-for-nonc-20261224
- arxiv-euclidean-tensor-geometry-bounds-fid-20261224
- reddit-announcing-verified-garbage-an-exper-20261224
- reddit-a-statement-from-cryptography-resear-20261224
- arxiv-average-case-hardness-of-planted-k-x-20261224
- arxiv-a-superquadratic-quantum-speedup-in-20261225
- arxiv-don-t-trust-certify-neuro-symbolic-t-20261225
- arxiv-from-one-bit-selection-to-total-sear-20261225
- arxiv-complexity-of-clearance-constrained-20261225
- arxiv-settling-the-complexity-of-computing-20261225
- arxiv-edge-disjoint-stable-matchings-in-th-20261225
- reddit-open-source-pqc-migration-kit-20261225
- reddit-meet-in-the-middle-meets-guess-and-d-20261225
---

# Daily 9:00 a.m. PT Research Pulse — Automated Reddit/arXiv Ingest & Top-10 Experiments

> **Living Digest:** Automatically updated once daily at **9:00 a.m. Pacific Time** by [`.github/workflows/daily-pnp-research.yml`](../../.github/workflows/daily-pnp-research.yml) and [`scripts/daily_research_pipeline.py`](../../scripts/daily_research_pipeline.py). External Reddit posts are tagged `unverified_discussion` and arXiv preprints `preprint_unreviewed` until independently reproduced or formally verified in Lean 4.

## 2026-12-25 — 8 New Sources & Top-10 Experiments (`H-553 .. H-562`)

- **Data Artifact:** [`data/daily_runs/2026-12-25.json`](../../data/daily_runs/2026-12-25.json) (`0.09s` total runtime)
- **Detected Daily Themes:** `ecdlp_crypto` (5), `quantum_bqp` (3), `geometry_topology` (1), `matmul_tensors` (1), `proof_complexity_cp` (1), `sat_phase_cdcl` (1)
- **Verdicts:** `{"confirmed": 9, "partial": 1}`

### Ingested External Sources
| ID | Title | Published | Epistemic Status |
| :--- | :--- | :---: | :---: |
| `arxiv-a-superquadratic-quantum-speedup-in-20261225` | [A Superquadratic Quantum Speedup in the Random Oracle Model](http://arxiv.org/abs/2612.41299v1) | 2026-12-24 | `preprint_unreviewed` |
| `arxiv-don-t-trust-certify-neuro-symbolic-t-20261225` | [Don't Trust, Certify: Neuro-Symbolic Triage of Quantum-Vulnerable Cryptography](http://arxiv.org/abs/2612.40263v1) | 2026-12-24 | `preprint_unreviewed` |
| `arxiv-from-one-bit-selection-to-total-sear-20261225` | [From One-Bit Selection to Total Search with Few Solutions](http://arxiv.org/abs/2612.40947v1) | 2026-12-24 | `preprint_unreviewed` |
| `arxiv-complexity-of-clearance-constrained-20261225` | [Complexity of Clearance-Constrained Geometric Matching](http://arxiv.org/abs/2612.40661v1) | 2026-12-24 | `preprint_unreviewed` |
| `arxiv-settling-the-complexity-of-computing-20261225` | [Settling the Complexity of Computing Approximate Nash Equilibria in Anonymous Games](http://arxiv.org/abs/2612.41106v1) | 2026-12-24 | `preprint_unreviewed` |
| `arxiv-edge-disjoint-stable-matchings-in-th-20261225` | [Edge-Disjoint Stable Matchings in the Stable Roommates Problem: A Complexity Dichotomy](http://arxiv.org/abs/2612.40845v1) | 2026-12-24 | `preprint_unreviewed` |
| `reddit-open-source-pqc-migration-kit-20261225` | [Open Source PQC Migration Kit (r/crypto via RSS)](https://news.google.com/rss/articles/CBMihgFBVV95cUxNMGppMUlxdTAyejhEZDJ6SkxCUUU3UG1ubHJ4YnhWN1BIanlPWXZWZ3U1Q2pkNzFYZU54dGp5NFhILWpFOEd1M0JKQ24yanlNeElOUEZtSTgwQTFGamlZMFc5NmZIVUhmcjBrdFNNRnNzOTh6ajJnNHBqdFhVbUVaTkYxZXJhUQ?oc=5) | 2026-12-13 | `unverified_discussion` |
| `reddit-meet-in-the-middle-meets-guess-and-d-20261225` | [Meet-in-the-Middle Meets Guess-and-Determine Rebound: Applications to AES (r/crypto via RSS)](https://news.google.com/rss/articles/CBMingFBVV95cUxPZVhIUExxZkJBVS0tblZQUEtRU2hzNW9fSzFlOFZwR3BQTVZ2Ri1YTUpYRDlLLUlySElxV1RWZmVVaWtjdHpETjRGdU5EWVlhdEdQZUhYQUVuSGhaNk9WLWZkeTBzVGRxMlBTc0ZycHBUWk1POXk1bWRrd3pobjRCQlRycXNXZjVzRGNRcG1mdW5objJ1YUlmTm45aG9jdw?oc=5) | 2026-12-20 | `unverified_discussion` |

### Top-10 Live Experiments Executed
| Hypothesis | Domain | Experiment | Status | Verified Outcome |
| :--- | :--- | :--- | :---: | :--- |
| `H-553` | `complexity` | Galactic Constants Crossover Audit: ETH, Module-Lattice >2^1000 & 10^126 Bounds | `confirmed` | For C=10, C*log2(log2 n)/sqrt(log2 n) < 1 requires log2(n) >= 20520 (~10^6177); module-lattice galactic bound >2^1000 ops exceeds 2^266 universe-scale budget by >2^734x. |
| `H-554` | `crypto` | Ring-LWE Algebraic Quotient Audit: x^n-1 & x^12+1 Collapse vs. NIST x^8+1 | `confirmed` | q=257: x^8-1 eval1 collapse=25/25; x^12+1 -> x^4+1 fold=25/25; NIST x^8+1 eval1 collisions=0/25. |
| `H-555` | `crypto` | E(F_p) ECDLP: Pohlig-Hellman Smooth Collapse vs. Prime-Order & L[1/2] Crossovers | `confirmed` | p=1039: smooth ord=988 (max p_i=19) solved in 16 PH ops vs. prime ord=271 in 20 BSGS ops (100% verified); P-256 log2 L[1/2,2]=87.47 vs Pollard-rho=128.0. |
| `H-556` | `quantum` | Random-Matrix Quantum Chaos: Integrable 1-SAT (Poisson) vs. 3-SAT (GOE) | `partial` | n=7 (128x128 eigh): 1-SAT <r>=0.4961 (Poisson 0.3863) vs 3-SAT@4.26 <r>=0.5299 (GOE 0.5307). |
| `H-557` | `quantum` | Raz-Tal Forrelation 1-Query Exact Unitary BQP Separation | `confirmed` | n=6 (N=64): mean Forr P(0)=0.6220 vs rand=0.0162 (38.3x separation; unitarity err=1.11e-16). |
| `H-558` | `sat3` | Fresh-Seed 3-SAT Phase-Transition CDCL Sweep & O(m) Witness Audit | `confirmed` | n=30: SAT frac [1.0, 1.0, 0.8, 0.6]; mean conflicts [4.2, 3.4, 16.8, 12.8] (17/17 SAT witnesses O(m)-verified). |
| `H-559` | `proof-complexity` | Shuffled PHP_n: CDCL Resolution Blowup vs. Polynomial Cutting Planes | `confirmed` | PHP_3..5 CDCL conflicts=[9, 31, 151] (16.8x blowup) vs. CP steps=[21, 44, 80]. |
| `H-560` | `geometry` | Hypercube Solution VR_2 Homology (d1*d2=0) & Forman-Ricci Curvature | `confirmed` | n=10: Ricci 2-SAT=-1.40 vs 3-SAT=-10.24; VR_2 (V=18, E=41, T=26) gives beta_0=1, beta_1=2 (d1*d2=0 verified). |
| `H-561` | `geometry` | Discrete Hodge Decomposition on Q_5: Exact Gradient vs. WalkSAT Curl Eddies | `confirmed` | Q_5 (d1*d0 err=0.0e+00): exact gradient curl=3.07e-29% vs WalkSAT drift curl=16.64%. |
| `H-562` | `sat3` | 3-XOR-SAT GF(2) Gauss (P) vs. Pure CDCL Branching Conflicts | `confirmed` | n=14, m=11: Gauss=0.041ms (0 confl.) vs CDCL=0.203ms (2 confl.); both verify_solution=True. |

## 2026-12-24 — 8 New Sources & Top-10 Experiments (`H-463 .. H-472`)

- **Data Artifact:** [`data/daily_runs/2026-12-24.json`](../../data/daily_runs/2026-12-24.json) (`0.12s` total runtime)
- **Detected Daily Themes:** `quantum_bqp` (4), `ecdlp_crypto` (3), `natural_proofs_barriers` (2), `galactic_constants` (1), `geometry_topology` (1), `matmul_tensors` (1)
- **Verdicts:** `{"confirmed": 9, "partial": 1}`

### Ingested External Sources
| ID | Title | Published | Epistemic Status |
| :--- | :--- | :---: | :---: |
| `arxiv-complexity-of-real-time-quantum-impu-20261224` | [Complexity of Real-Time Quantum Impurity Dynamics](http://arxiv.org/abs/2612.39674v1) | 2026-12-23 | `preprint_unreviewed` |
| `arxiv-high-order-unitary-designs-with-opti-20261224` | [High-order unitary designs with optimal gate count and depth](http://arxiv.org/abs/2612.39543v1) | 2026-12-23 | `preprint_unreviewed` |
| `reddit-a-subexponential-quantum-algorithm-f-20261224` | [A subexponential quantum algorithm for the supersingular endomorphism ring problem (r/crypto via RSS)](https://news.google.com/rss/articles/CBMilwFBVV95cUxNUWlWdVp3aWNOMXljY19xOVpkVFZGd09nUUw4SlhVbXhPZ1g3bHVNcXdEbVlhMGtpNG5QSEVqVFI5YWVNZVpMRlEyNnduMmpLRTFzekRlVnphdFBlYjFYMmhQMTVqMEpRTkJVT2J2cTlIWEFOQUhVem5HeVp2dEc5MTRoYkphVDBfUE1JUklJWDhQVmYzdm5F?oc=5) | 2026-12-23 | `unverified_discussion` |
| `arxiv-gradient-descent-is-optimal-for-nonc-20261224` | [Gradient Descent is Optimal for Nonconvex Optimization when $d \geq 7$](http://arxiv.org/abs/2612.39689v1) | 2026-12-23 | `preprint_unreviewed` |
| `arxiv-euclidean-tensor-geometry-bounds-fid-20261224` | [Euclidean tensor geometry bounds fidelity of post-selected circuits](http://arxiv.org/abs/2612.39574v1) | 2026-12-23 | `preprint_unreviewed` |
| `reddit-announcing-verified-garbage-an-exper-20261224` | [Announcing Verified Garbage: An experimental formally verified cryptography library (r/crypto via RSS)](https://news.google.com/rss/articles/CBMimAFBVV95cUxQRTB1Z2lWSU1fWE9ydWZEQndtVGJnS1RIMURDNmFOX3l1MUlia3FRWTJVek1kTzZkeTJoQmgtWHZTTG9RRmd6QTJ1Wk55YWduOWlYZXlmZ0ZQNnRGMzVTU3dqb2lRTGpJbUZEd1JSaTRGMGJYRGtaWDgwekZ5ZnI1WktsaDdkcGstM2Z5aTJ4SGJhZkJNZFV1Sw?oc=5) | 2026-12-11 | `unverified_discussion` |
| `reddit-a-statement-from-cryptography-resear-20261224` | [A Statement from Cryptography Researchers (r/crypto via RSS)](https://news.google.com/rss/articles/CBMilgFBVV95cUxOTnBydzRHSE9pd2ZBbldXM0Noa0ZYS3JLcTJQNmxicm9wT3Vrd0JsY0VOVlB5Z29ZZE5JdVd4STdvd1Y5RGVBTEoxZnFZYURLVUEzNTVaTXJwQWxITWRBUi1JdGpnRmZxZnZCSVlKb0VBZWpCQktHTjlXLVJWWlQxV2VVRUxDQ29OY1dSOEpLcUpCNEdVSkE?oc=5) | 2026-12-11 | `unverified_discussion` |
| `arxiv-average-case-hardness-of-planted-k-x-20261224` | [Average-Case Hardness of Planted $k$-XOR and $k$-SUM in AC$^0$ with Applications to Fine-Grained Cryptography](http://arxiv.org/abs/2612.39335v1) | 2026-12-23 | `preprint_unreviewed` |

### Top-10 Live Experiments Executed
| Hypothesis | Domain | Experiment | Status | Verified Outcome |
| :--- | :--- | :--- | :---: | :--- |
| `H-463` | `complexity` | Galactic Constants Crossover Audit: ETH, Module-Lattice >2^1000 & 10^126 Bounds | `confirmed` | For C=8, C*log2(log2 n)/sqrt(log2 n) < 1 requires log2(n) >= 11686 (~10^3517); module-lattice galactic bound >2^1000 ops exceeds 2^266 universe-scale budget by >2^734x. |
| `H-464` | `quantum` | Random-Matrix Quantum Chaos: Integrable 1-SAT (Poisson) vs. 3-SAT (GOE) | `partial` | n=7 (128x128 eigh): 1-SAT <r>=0.5715 (Poisson 0.3863) vs 3-SAT@4.26 <r>=0.5143 (GOE 0.5307). |
| `H-465` | `quantum` | Raz-Tal Forrelation 1-Query Exact Unitary BQP Separation | `confirmed` | n=6 (N=64): mean Forr P(0)=0.6450 vs rand=0.0156 (41.4x separation; unitarity err=1.11e-16). |
| `H-466` | `crypto` | E(F_p) ECDLP: Pohlig-Hellman Smooth Collapse vs. Prime-Order & L[1/2] Crossovers | `confirmed` | p=1013: smooth ord=252 (max p_i=7) solved in 12 PH ops vs. prime ord=1063 in 46 BSGS ops (100% verified); P-256 log2 L[1/2,2]=87.47 vs Pollard-rho=128.0. |
| `H-467` | `crypto` | Ring-LWE Algebraic Quotient Audit: x^n-1 & x^12+1 Collapse vs. NIST x^8+1 | `confirmed` | q=257: x^8-1 eval1 collapse=25/25; x^12+1 -> x^4+1 fold=25/25; NIST x^8+1 eval1 collisions=0/25. |
| `H-468` | `barriers` | Razborov-Rudich Natural Proofs Barrier: AC^0 vs. 5-Round Feistel PRF vs. Random | `confirmed` | n=8: W_{<=2} AC^0=0.812 (22.0 sigma), Feistel-5=0.148 (0.37 sigma), Random=0.136. |
| `H-469` | `geometry` | Discrete Theta_phi(t) #SAT Convergence vs. Laplace-Vandermonde Conditioning Wall | `confirmed` | n=10: #SAT=4, \|Theta(25)-#SAT\|=4.44e-10; log10(cond) grows [6.48, 12.17, 17.9] for K=[6, 10, 14]. |
| `H-470` | `algebraic` | Thin Rectangular <n, k, n> Matrix Multiplication Parity & Dual Exponent Regime | `confirmed` | Exact 0-error parity across all 3 thin shapes (<16,2..8,16>), Strassen 1-level mul ratio=0.875 (7/8); dual exponent alpha~0.314 gives O(n^2) for tau<=alpha. |
| `H-471` | `geometry` | Hypercube Solution VR_2 Homology (d1*d2=0) & Forman-Ricci Curvature | `confirmed` | n=10: Ricci 2-SAT=-0.60 vs 3-SAT=-10.44; VR_2 (V=36, E=164, T=288) gives beta_0=1, beta_1=0 (d1*d2=0 verified). |
| `H-472` | `symmetry` | Discrete Poisson / MacWilliams Theta-Lift: 3-XOR-SAT Lattice vs. 3-SAT Smearing | `confirmed` | n=10: XOR dual supp=16/1024 (off-lattice=0.0000) vs 3-SAT supp=760/1024 (off-lattice=0.973). |

## 2026-12-23 — 12 New Sources & Top-10 Experiments (`H-453 .. H-462`)

- **Data Artifact:** [`data/daily_runs/2026-12-23.json`](../../data/daily_runs/2026-12-23.json) (`0.18s` total runtime)
- **Detected Daily Themes:** `ecdlp_crypto` (14), `galactic_constants` (13), `matmul_tensors` (7), `proof_complexity_cp` (5), `quantum_bqp` (4), `sat_phase_cdcl` (4)
- **Verdicts:** `{"confirmed": 9, "partial": 1}`

### Ingested External Sources
| ID | Title | Published | Epistemic Status |
| :--- | :--- | :---: | :---: |
| `scottaaronson-bqp-lives-dec2026` | [Shtetl-Optimized: BQP lives another day! (Debunking viral Dec 2026 P = BQP claim)](https://scottaaronson.blog/?p=10454) | 2026-12-05 | `expert_commentary` |
| `reddit-crypto-subexp-ecdlp-dec2026` | [A Subexponential Time Algorithm for Elliptic Curve Discrete Logarithm (Akshima et al. / r/crypto)](https://raw.githubusercontent.com/bochum-crypto/subexponential-ecdl/main/subexponential-ecdl.pdf) | 2026-12-02 | `preprint_unreviewed` |
| `hexagon-ecdlp-lhalf-dec2026` | [Elliptic Curve Discrete Logarithms in L[1/2] Time / Without Galactic Constants (Hexagon 2612.02490v1)](https://hexagonmath.org/2612.02490v1) | 2026-12-16 | `preprint_unreviewed` |
| `reddit-accelerate-1ycpm75-postai-crypto` | [Anthropic 541-Page Lean 4 Module-Lattice Quantum Research vs. NSA PP-26-4956 Advisory (r/accelerate 1ycpm75)](https://www.reddit.com/r/accelerate/comments/1ycpm75/i_asked_gemini_4_neon_to_reverseengineer_the) | 2026-12-04 | `unverified_discussion` |
| `reddit-accelerate-1yjbz27-galactic-lean` | [The Lean math proofs are outrunning the engineers! Galactic 3-SAT & Primality Constants (r/accelerate 1yjbz27)](https://www.reddit.com/r/accelerate/comments/1yjbz27/the_lean_math_proofs_are_outrunning_the_engineers) | 2026-12-12 | `unverified_discussion` |
| `reddit-compsci-thin-matmul-dec2026` | [Thin Matrix Multiplication in O(N^2) Time [D] (r/compsci)](https://www.reddit.com/r/compsci/new) | 2026-12-17 | `unverified_discussion` |
| `reddit-accelerate-1yk0h12-riemann-encabulator` | [Update 3: Riemann Hypothesis Proof Engine Discovering Mathematics (Structured Rank & Noncommuting Products, r/accelerate 1yk0h12)](https://www.reddit.com/r/accelerate/comments/1yk0h12/update_3_my_riemann_hypothesis_proof_engine_has) | 2026-12-13 | `unverified_discussion` |
| `arxiv-lower-bounds-for-the-weisfeiler-lema-20261223` | [Lower Bounds for the Weisfeiler--Leman Algorithm via Implicit Parity Systems](http://arxiv.org/abs/2612.37711v1) | 2026-12-22 | `preprint_unreviewed` |
| `reddit-thin-matrix-multiplication-in-o-n-ti-20261223` | [Thin Matrix Multiplication in O(N²) Time [D] (r/compsci via RSS)](https://news.google.com/rss/articles/CBMinAFBVV95cUxOWDJMRXBIVUNLVVdVU29Yd1A5Y0pEWmRmajZfSGFLWTdudjBodGZUa0FSWnFHb213eC12Z2E2eFNDUmNXVGdKMEZxczViek9DUU1rR2lRRkZWTnQzQ0lIN053cFF4by1YR21YY2ZyQzJkMnZadWJPUE1pRFZTR3lWWE5KZmNFTnNGWUtvaV9icGpKSFFiY1hDQ2RYamc?oc=5) | 2026-12-17 | `unverified_discussion` |
| `arxiv-hitting-is-nullstellensatz-in-disgui-20261223` | [Hitting is Nullstellensatz in disguise](http://arxiv.org/abs/2612.37676v1) | 2026-12-22 | `preprint_unreviewed` |
| `reddit-microsoft-ceo-shares-update-on-the-c-20261223` | [Microsoft CEO shares update on the company's transition to post-quantum cryptography (r/crypto via RSS)](https://news.google.com/rss/articles/CBMimAFBVV95cUxPRHhUZTgySTlqeEloLTB1M1o3OG5jaVFoUVV0TnhVWFdRRmxPYnlQZHVmNW16Rk5SZ1RJWjZiTVFhMy14QUtucm1aWVo5bElXWWZrVmpqeFMtWnNsR2N4RGxaMDVGZHBvQkRsQm02bC1teldiemFaSVFlN0hpMGdMR1pSYkV3UlpYNG5WM20wNDFoc25iQzU1Tw?oc=5) | 2026-12-21 | `unverified_discussion` |
| `arxiv-exact-subexponential-counting-of-lin-20261223` | [Exact subexponential counting of linear extensions](http://arxiv.org/abs/2612.36006v1) | 2026-12-21 | `preprint_unreviewed` |

### Top-10 Live Experiments Executed
| Hypothesis | Domain | Experiment | Status | Verified Outcome |
| :--- | :--- | :--- | :---: | :--- |
| `H-453` | `complexity` | Galactic Constants Crossover Audit: ETH, Module-Lattice >2^1000 & 10^126 Bounds | `confirmed` | For C=8, C*log2(log2 n)/sqrt(log2 n) < 1 requires log2(n) >= 11686 (~10^3517); module-lattice galactic bound >2^1000 ops exceeds 2^266 universe-scale budget by >2^734x. |
| `H-454` | `crypto` | E(F_p) ECDLP: Pohlig-Hellman Smooth Collapse vs. Prime-Order & L[1/2] Crossovers | `confirmed` | p=1051: smooth ord=1024 (max p_i=2) solved in 20 PH ops vs. prime ord=367 in 37 BSGS ops (100% verified); P-256 log2 L[1/2,2]=87.47 vs Pollard-rho=128.0. |
| `H-455` | `crypto` | Ring-LWE Algebraic Quotient Audit: x^n-1 & x^12+1 Collapse vs. NIST x^8+1 | `confirmed` | q=257: x^8-1 eval1 collapse=25/25; x^12+1 -> x^4+1 fold=25/25; NIST x^8+1 eval1 collisions=0/25. |
| `H-456` | `geometry` | Discrete Theta_phi(t) #SAT Convergence vs. Laplace-Vandermonde Conditioning Wall | `confirmed` | n=10: #SAT=16, \|Theta(25)-#SAT\|=7.36e-10; log10(cond) grows [6.48, 12.17, 17.9] for K=[6, 10, 14]. |
| `H-457` | `algebraic` | Thin Rectangular <n, k, n> Matrix Multiplication Parity & Dual Exponent Regime | `confirmed` | Exact 0-error parity across all 3 thin shapes (<20,2..8,20>), Strassen 1-level mul ratio=0.875 (7/8); dual exponent alpha~0.314 gives O(n^2) for tau<=alpha. |
| `H-458` | `proof-complexity` | Shuffled PHP_n: CDCL Resolution Blowup vs. Polynomial Cutting Planes | `confirmed` | PHP_3..5 CDCL conflicts=[9, 32, 153] (17.0x blowup) vs. CP steps=[21, 44, 80]. |
| `H-459` | `sat3` | Fresh-Seed 3-SAT Phase-Transition CDCL Sweep & O(m) Witness Audit | `confirmed` | n=30: SAT frac [1.0, 0.6, 0.6, 0.8]; mean conflicts [6.8, 10.6, 9.6, 12.2] (15/15 SAT witnesses O(m)-verified). |
| `H-460` | `quantum` | Raz-Tal Forrelation 1-Query Exact Unitary BQP Separation | `confirmed` | n=6 (N=64): mean Forr P(0)=0.6299 vs rand=0.0135 (46.7x separation; unitarity err=1.11e-16). |
| `H-461` | `quantum` | Random-Matrix Quantum Chaos: Integrable 1-SAT (Poisson) vs. 3-SAT (GOE) | `partial` | n=7 (128x128 eigh): 1-SAT <r>=0.5487 (Poisson 0.3863) vs 3-SAT@4.26 <r>=0.5160 (GOE 0.5307). |
| `H-462` | `sat3` | 3-XOR-SAT GF(2) Gauss (P) vs. Pure CDCL Branching Conflicts | `confirmed` | n=14, m=11: Gauss=0.048ms (0 confl.) vs CDCL=0.244ms (0 confl.); both verify_solution=True. |
