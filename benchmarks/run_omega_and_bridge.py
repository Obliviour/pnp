#!/usr/bin/env python3
"""Empirical Benchmark: Matrix Multiplication Exponent (omega = 9/4) & Strassen Tensor Rank.

Generates honest, reproducible metrics in `data/omega_bridge_results.json`:
1. Exact Strassen (7^k muls) vs. Schoolbook Naive (8^k muls) on integer matrices n=2..32.
2. OpenAI Nov 24, 2026 claimed rectangular exponent `omega(F; a, b, c)` across dual
   ratios t in [0.1, 1.0] (showing exact alpha = 1/2 transition) and All-Lines 3-SAT
   dimensions `A_(m x 2n) @ B_(2n x 2^n)` for n=12..60.
3. Python Resolution refutation trace statistics on K3 2-Coloring, PHP_2, PHP_3, and
   random UNSAT 3-SAT.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.matmul_exponent import (
    analyze_all_lines_3sat_rectangular_floor,
    compare_exponents_summary,
    is_free_rectangular_regime,
    naive_matmul_counted,
    openai_lower_bound_gates,
    rectangular_omega,
    strassen_matmul,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import (
    produce_resolution_refutation,
    verify_resolution_trace,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "data" / "omega_bridge_results.json"


def main() -> None:
    rng = np.random.default_rng(20261124)

    # 1. Exact Strassen vs Naive scalar multiplication counts
    strassen_rows = []
    for k in range(1, 6):  # n = 2, 4, 8, 16, 32
        n = 1 << k
        A = rng.integers(-9, 10, size=(n, n), dtype=np.int64)
        B = rng.integers(-9, 10, size=(n, n), dtype=np.int64)

        t0 = time.perf_counter()
        C_strassen, s_stats = strassen_matmul(A, B)
        t_strassen = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        C_naive, n_stats = naive_matmul_counted(A, B)
        t_naive = (time.perf_counter() - t1) * 1000.0

        assert np.array_equal(C_strassen, C_naive), f"Parity mismatch at n={n}!"
        assert s_stats.scalar_muls == 7 ** k
        assert n_stats.scalar_muls == 8 ** k

        strassen_rows.append(
            {
                "n": n,
                "k": k,
                "naive_muls": n_stats.scalar_muls,
                "strassen_muls": s_stats.scalar_muls,
                "mul_reduction_ratio": round(n_stats.scalar_muls / s_stats.scalar_muls, 4),
                "openai_floor_gates": openai_lower_bound_gates(n),
                "strassen_ms": round(t_strassen, 3),
                "naive_ms": round(t_naive, 3),
                "exact_parity": True,
            }
        )

    # 2. Dual exponent sweep omega(1, 1, t) showing sharp transition at alpha = 0.5
    dual_sweep = []
    for t in [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]:
        dual_sweep.append(
            {
                "t": t,
                "omega_1_1_t": round(rectangular_omega(1.0, 1.0, t), 6),
                "free_regime": is_free_rectangular_regime(1.0, 1.0, t),
            }
        )

    # 3. All-Lines 3-SAT Matmul rectangular floor analysis
    sat3_rect = [analyze_all_lines_3sat_rectangular_floor(n) for n in [12, 18, 30, 45, 60]]

    # 4. Resolution proof bridge statistics
    php2_cnf, php2_n = generate_php(2)
    php3_cnf, php3_n = generate_php(3)
    k3_cnf = [(1, 2), (-1, -2), (2, 3), (-2, -3), (1, 3), (-1, -3)]
    rand_cnf = None
    for seed in range(100):
        cand = generate_random_3sat(n_vars=8, ratio=6.0, seed=seed)
        if produce_resolution_refutation(cand, 8) is not None:
            rand_cnf = cand
            break
    assert rand_cnf is not None

    proof_rows = []
    for name, cnf, n_vars in [
        ("k3_2coloring", k3_cnf, 3),
        ("php2", php2_cnf, php2_n),
        ("rand_3sat_n8", rand_cnf, 8),
        ("php3", php3_cnf, php3_n),
    ]:
        t0 = time.perf_counter()
        trace = produce_resolution_refutation(cnf, n_vars)
        ms = (time.perf_counter() - t0) * 1000.0
        assert trace is not None and verify_resolution_trace(cnf, trace)
        proof_rows.append(
            {
                "instance": name,
                "n_vars": n_vars,
                "n_clauses": len(cnf),
                "resolution_steps": len(trace),
                "python_ms": round(ms, 3),
                "verified_python": True,
            }
        )

    payload = {
        "generated_on": "2026-11-25",
        "strassen_vs_naive": strassen_rows,
        "square_exponent_comparison_n1000": compare_exponents_summary(1000),
        "dual_exponent_sweep": dual_sweep,
        "all_lines_3sat_rectangular_floor": sat3_rect,
        "resolution_bridge_traces": proof_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
