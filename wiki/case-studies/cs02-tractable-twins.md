---
id: cs02-tractable-twins
title: "CS-02: 2-SAT & 3-XOR-SAT (The P-Side Control Group)"
category: case-study
area: cs02-tractable-twins
status: active
updated: "2026-11-23"
sources:
  - handoff-google-doc
---

# CS-02: 2-SAT & 3-XOR-SAT (The P-Side Control Group)

- **Complexity Class:** $\mathbf{P}$ (Polynomial Time)
- **Status:** Active — `two_sat.py` ($O(n+m)$ SCC) and `xor_gauss.py` ($O(n^3)$ $\mathbb{GF}(2)$ Gaussian elimination) implemented, tested, and benchmarked to $n = 500$.

## 1. What Is This Case Study?
Two close structural twins of 3-SAT that sit cleanly inside $\mathbf{P}$:
- **2-SAT:** Every clause has at most 2 literals, $(a \lor b)$.
- **3-XOR-SAT:** Every constraint still has 3 variables, but uses parity (`XOR`) instead of inclusive `OR`: $x_i \oplus x_j \oplus x_k = b \pmod 2$.

## 2. What Is the Thing to Understand?
To understand *why* 3-SAT is hard, we must see *what breaks* when moving from these tractable twins to 3-SAT:

1. **In 2-SAT, clauses are forced deterministic chains:**
   $(a \lor b) \equiv (\neg a \implies b) \land (\neg b \implies a)$.
   There is never a 2-way "either $b$ or $c$" conditional branch. Running iterative Kosaraju Strongly Connected Components on the $2n$-node implication graph decides satisfiability in linear $O(n + m)$ time: SAT iff no $x_i$ and $\neg x_i$ share an SCC.
2. **In 3-XOR-SAT, clauses preserve linearity over $\mathbb{GF}(2)$:**
   Row operations (XORing equations together) eliminate variables cleanly in $O(n^3)$ time.
   In contrast, converting an inclusive `OR` clause $(x \lor y \lor z) = 1$ into $\mathbb{GF}(2)$ polynomial form yields:
   $$x + y + z + xy + xz + yz + xyz = 1 \pmod 2$$
   Those **non-linear cross-product terms** ($xy, xz, yz, xyz$) shatter Gaussian elimination.

## 3. Empirical Evidence in `pnp-lab`
Measured via `benchmarks/run_scaling.py` (exact values in `data/benchmark_results.json`):

| Variables ($n$) | 2-SAT (`solve_2sat`) | 3-XOR-SAT (`solve_xor_gauss`) | All-Lines Matmul Space ($A{+}B{+}C$) |
| ---: | ---: | ---: | ---: |
| 20 | 0.090 ms | 0.064 ms | ~500 MiB |
| 100 | 0.313 ms | 1.012 ms | $> 10^{20}$ TiB |
| 500 | 2.171 ms | 26.092 ms | $> 10^{140}$ TiB |

## Related Pages
- [Case Study Matrix](overview.md)
- [CS-01: 3-SAT](cs01-3sat.md)
- [P vs. NP Complexity Map](../overview/p-vs-np-map.md)
