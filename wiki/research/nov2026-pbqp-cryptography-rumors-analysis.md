---
id: nov2026-pbqp-cryptography-rumors-analysis
title: "Epistemic Audit: Nov 2026 `P = BQP` & AI Cryptography Rumors (`r/accelerate` `1y6f1j9`)"
category: research
area: p-vs-np
status: active
created: "2026-11-27"
updated: "2026-11-27"
sources:
  - reddit-accelerate-pbqp-crypto-rumours-2026
  - aaronson-nov2026-crypto-bombshells-blog
  - razborov-rudich-1997
---

# Epistemic Audit: Nov 2026 `P = BQP` & AI Cryptography Rumors (`r/accelerate/1y6f1j9`)

> **Epistemic Status: UNVERIFIED RUMOR TRACKER (Zero Public Proof, Code, or Lab Statement as of 2026-11-27).**
> This page archives and rigorously separates **unverified social-media speculation** surfaced in [`r/accelerate/comments/1y6f1j9`](https://www.reddit.com/r/accelerate/comments/1y6f1j9/so_the_cryptography_rumours_are_most_likely_true/) (`u/decreement1`, Nov 26, 2026) from **primary public statements** and **exact complexity-theoretic implications** linked to our `pnp-lab` empirical/formal results.

---

## 1. What the Thread Says vs. What Is Actually Verified

The `r/accelerate` post (`361` upvotes, `131` comments at capture) shares a screenshot of a tweet discussing a rumor about a claimed proof of **`P = BQP`** (circulating alongside broader Nov 24–26, 2026 speculation about unpublished AI-lab cryptography results). Multiple commenters in the thread and sister `r/mathematics` discussion note that a widely shared Japanese tweet referencing MIT appears **mistranslated** (origin of rumor vs. verified result), and several anonymous commenters claim closed-door workshops without providing verifiable evidence.

| Circulating Claim | Current Verification Status (2026-11-27) | Primary Public Record & Epistemic Caveat |
| :--- | :---: | :--- |
| **"`P = BQP` has been proven (at MIT / by an AI lab)"** | **UNVERIFIED RUMOR** | Zero preprint, zero Lean certificate, zero named authors or institutional statement. Commenters flagged a likely mistranslated Japanese tweet. |
| **"OpenAI / Anthropic proved `Factoring ∈ P` (breaking RSA)"** | **UNVERIFIED RUMOR** | On Nov 24–25 (*Shtetl-Optimized*, `?p=10362` & `?p=10379`), Scott Aaronson wrote he had heard rumors of `Factoring ∈ P` and was *"virtually certain, from multiple reliable sources, that the AI labs are now sitting on one or more bombshells"* in cryptography — **and explicitly added:** *"A rumor is a rumor is a rumor, and the parts that I'm 'virtually certain' about fall well short of Factoring in P"* and *"until I either see details or hear directly from someone at a lab, I feel much, much less confident about the specific nature of those bombshells."* |
| **"Google published a new factoring algorithm (Nov 25, 2026)"** | **THEORETICAL PREPRINT ONLY** | Google Research posted a theoretical deterministic subexponential factoring / quadratic nonresidue paper (`Unconditional Deterministic Subexponential Integer Factoring and Quadratic Nonresidue Construction`); Aaronson noted it has *"nothing of practical relevance for cryptography."* |
| **"Elliptic-Curve (`ECDSA`) or Post-Quantum `Ring-LWE` is broken"** | **UNVERIFIED RUMOR** | Outgoing Ledger CTO Charles Guillemet noted hearing unverified rumors about factoring, ECC, and Ring-LWE while expressing doubt that any primitive has completely collapsed. Zero public attack, test vector, or paper exists. |
| **"`P = NP` has been solved"** | **FALSE / UNSOLVED** | Neither OpenAI nor Anthropic has claimed `P = NP` or `P ≠ NP`. October/November 2026 claimed Lean preprints target `¬ETH` (subexponential `2^{o(n)}` 3-SAT with astronomical crossover), `VP ≠ VNP`, and `ω = 9/4` — all still under external human review. |

---

## 2. Complexity-Theoretic Map: What *Would* Follow (and Common Thread Misconceptions)

The `r/accelerate` and `r/singularity` comment threads mix accurate complexity theory with several recurring technical errors. Below is the exact formal map:

### 2.1 If `P = BQP` Were Actually Proved
Since $\mathbf{P} \subseteq \mathbf{BPP} \subseteq \mathbf{BQP} \subseteq \mathbf{PP} \subseteq \mathbf{PSPACE}$:
1. **Immediate Class Collapses:**
   - **$\mathbf{P} = \mathbf{BPP}$** (full derandomization of bounded-error probabilistic polynomial time — directly touching our `H-293`–`H-295` Nisan–Wigderson, Expander Walk, and Pairwise/3-Wise derandomization lab!).
   - **$\mathrm{Factoring} \in \mathbf{P}$** and **$\mathrm{Discrete\ Log}\ (\text{finite fields & elliptic curves}) \in \mathbf{P}$** via Shor's algorithm (asymptotically putting RSA, Diffie–Hellman, and ECDSA/Schnorr into $\mathbf{P}$).
   - **$\mathbf{BQP} \subseteq \mathbf{NP}$** (trivially, since $\mathbf{P} \subseteq \mathbf{NP}$).
2. **Must Bypass Relativization (Correctly Noted by `u/mshwa42`):**
   - Because there exist oracle separations between $\mathbf{BQP}$ and the entire Polynomial Hierarchy $\mathbf{PH}$ (Raz–Tal 2019 via **Forrelation**, and Simon's problem relative to a black-box oracle — directly matching our exact unitary Simon separation in `H-211` and Baker–Gill–Solovay diagonalization in `H-299` / `bgs_unqueried_witness_exists`!), **any valid proof of `P = BQP` MUST be non-relativizing** and exploit the explicit white-box gate structure of uniform quantum circuits.
3. **Correction #1 — `P = BQP` Does NOT Break Post-Quantum Lattice Cryptography (`LWE` / `Ring-LWE`) or `AES`!**
   - One commenter in sister threads claimed `P = BQP` *"throws post-quantum replacements under the bus too."* **That is backwards:** `P = BQP` says quantum computers are *no more powerful* (up to polynomial factors) than classical computers — it **shrinks** `BQP` down to `P`, it does **not** expand `P` up to `NP` or solve lattice problems believed outside `BQP`! Post-quantum schemes like `ML-KEM` / `ML-DSA` (Module/Ring-LWE, empirically tested in our `H-256` LLL & `H-356` `BKZ-8` labs) are specifically designed to resist **both** `P` and `BQP`!
4. **Correction #2 — `P = BQP` Does NOT Settle `P vs. NP`!**
   - Neither `P = BQP` nor `Factoring ∈ P` implies `P = NP`, because neither `Factoring` nor `BQP` is believed to be `NP`-hard (consistent with our exact unitary Grover `O(\sqrt{N})` and 2-valley adiabatic tunneling exponential walls in `H-160`, `H-161`, `H-205`, and `H-358`, plus Beals et al. `deg_{1/3}(OR_n) = \Theta(\sqrt{n})` in `H-195`).
5. **Correction #3 — Asymptotic `P = BQP` vs. Practical Cryptography & Quantum Hardware ("Galactic" Caveat):**
   - Just as Oct 2026's claimed `¬ETH` `2^{o(n)}` algorithm only beats $2^n$ past astronomical input sizes (`> 2^{420}` clauses / `2^{10^9}` vars), a non-constructive or high-degree polynomial reduction ($O(n^{50})$) proving `P = BQP` would **not** break 2048-bit RSA in practice, nor would it erase **polynomial** quantum speedups (e.g., Grover quadratic speedups, quantum chemistry/Hamiltonian simulation overheads, or quantum communication/cryptography protocols).

### 2.2 Comparing the Three Rumored Cryptographic Targets

| Rumored Break | Mathematical Assumption | Deployed Systems Affected (Only If Practical!) | Relation to `P vs. NP` & `pnp-lab` Experiments |
| :--- | :--- | :--- | :--- |
| **`Factoring ∈ P`** | Integer factorization (`NP ∩ coNP`, in `BQP`) | **RSA** (legacy TLS/PKI, PGP, SSH-RSA) | Does **not** break ECDSA/Bitcoin, AES, or Lattice PQC; does **not** settle `P vs. NP`. |
| **Elliptic-Curve `DLP`** | Discrete Logarithm on elliptic curves (in `BQP`) | **ECDSA / EdDSA / Schnorr** (TLS, SSH, Bitcoin/Ethereum signatures) | Implied asymptotically by `P = BQP`; still does **not** break AES or Lattice PQC. |
| **`Ring-LWE` / Lattice Flaw** | Structured algebraic lattice `SVP`/`BDD` (conjectured outside `BQP`) | **NIST PQC** (`ML-KEM` / `ML-DSA` if ring/module structure exploited) | **Distinct from `P = BQP`**; connects directly to our `H-256` LLL & `H-356` unimodular `BKZ-8` LWE experiments (`bkz_unimodular_det_inv_3x3` in [`DepthOption4.lean`](../../lean/PnpLab/DepthOption4.lean)). |

---

## 3. `pnp-lab` Audit Protocol If a Preprint or Lean Artifact Drops

Following our [Three Barriers & Claim Audit Rubric](p-vs-np-barriers-rubric.md) and [OpenAI Nov 24 Forensic Lean Audit](openai-nov24-forensic-lean-audit.md), we will NOT upgrade any of the above rumors past `unverified` unless and until we can verify all five artifacts:
1. **Primary Preprint & Source Code:** Public mathematical proof or runnable factoring / simulation code (not second-hand blog/tweet relays).
2. **Formal Statement Audit (if Lean-certified):** Verbatim check of the theorem statement, finite-alphabet/uniformity/resource guards, zero `sorry`/`native_decide`/custom axioms, and prose-vs.-Lean delta.
3. **Barrier Check:** How the proof explicitly circumvents the **Raz–Tal `BQP` vs. `PH` oracle separation** (for `P = BQP`) or known algebraic/lattice barriers (for `Factoring` / `Ring-LWE`).
4. **Concrete Parameter / Test-Vector Check:** For any practical cryptographic claim, concrete key-size benchmarks (e.g., RSA-512/1024/2048, secp256k1, or Kyber-512 parameters) rather than purely asymptotic `O(n^c)` existence.
5. **Independent Peer Review:** External verification by independent complexity theorists / cryptographers outside the originating lab.

See also: [The Three `P ≠ NP` Barriers & Claim Audit Rubric](p-vs-np-barriers-rubric.md) · [Campaign 2 Monograph (`H-253`–`H-262` Crypto/IP/Quantum)](campaign2-200-hypotheses-2026.md) · [Campaign 3 Monograph (`H-356` `BKZ-8` & `H-358` Quantum Catalysis)](campaign3-vertical-depth-2026.md)
