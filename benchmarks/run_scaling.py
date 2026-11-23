"""Automated scaling & phase-transition benchmark suite for P vs. NP Case Studies.

Runs:
1. Baseline 3-SAT scaling benchmark (All-Lines Matmul vs. DPLL Backtracking) at alpha = 4.26.
2. Phase transition sweep (alpha in [2.5, 6.0]) at n = 22 across 30 seeds per alpha.
3. P-side control comparison: 2-SAT (O(n+m)) and 3-XOR-SAT (O(n^3)) up to n = 500.

Saves structured JSON metrics to `data/benchmark_results.json` for the dashboard and wiki.
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from pnp_lab.case_studies.sat3.generator import (
    generate_random_2sat,
    generate_random_3sat,
    generate_random_3xorsat,
)
from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
from pnp_lab.case_studies.sat3.solvers.matmul import solve_matmul
from pnp_lab.case_studies.sat3.solvers.two_sat import solve_2sat
from pnp_lab.case_studies.sat3.solvers.xor_gauss import solve_xor_gauss
from pnp_lab.case_studies.sat3.verifier import verify_solution, verify_xor_solution


def run_scaling_benchmark() -> List[Dict[str, Any]]:
    """Run the Google Doc Section 3 baseline benchmark (n = 8..45 at alpha = 4.26)."""
    rows: List[Dict[str, Any]] = []
    print("\n=== Benchmark 1: 3-SAT Scaling (All-Lines Matmul vs. DPLL, alpha=4.26) ===")
    print(
        f"{'n':>4} | {'Clauses':>7} | {'Matmul Time':>12} | {'Matmul RAM':>10} | "
        f"{'DPLL Time':>12} | {'DPLL Nodes':>10} | {'Result'}"
    )
    print("-" * 82)

    for n in [8, 12, 16, 18, 20, 25, 30, 35, 40, 45]:
        clauses = generate_random_3sat(n, ratio=4.26, seed=n)

        if n <= 18:
            t0 = time.perf_counter()
            sol_mm, mem_mb = solve_matmul(clauses, n)
            t_mm_ms = (time.perf_counter() - t0) * 1000.0
            mm_time_str = f"{t_mm_ms:9.2f} ms"
            mm_mem_str = f"{mem_mb:7.2f} MB"
            mm_status = "OK"
        else:
            sol_mm = "SKIPPED"
            t_mm_ms = None
            mem_mb = round((len(clauses) * (1 << n) * 4) / (1024 ** 2), 2)
            mm_time_str = " (OOM wall)"
            mm_mem_str = f"~{mem_mb / 1024:.1f} GB" if mem_mb >= 1024 else f"~{mem_mb:.0f} MB"
            mm_status = "OOM_WALL"

        t0 = time.perf_counter()
        sol_bt, nodes = solve_backtracking(clauses, n)
        t_bt_ms = (time.perf_counter() - t0) * 1000.0

        if sol_bt is not None:
            assert verify_solution(clauses, sol_bt), f"Verifier failed at n={n}"
        if sol_mm != "SKIPPED":
            assert (sol_mm is not None) == (sol_bt is not None), f"Parity mismatch at n={n}"

        verdict = "SAT" if sol_bt is not None else "UNSAT"
        print(
            f"{n:>4} | {len(clauses):>7} | {mm_time_str:>12} | {mm_mem_str:>10} | "
            f"{t_bt_ms:9.2f} ms | {nodes:>10} | {verdict}"
        )
        rows.append(
            {
                "n": n,
                "clauses": len(clauses),
                "matmul_ms": round(t_mm_ms, 3) if t_mm_ms is not None else None,
                "matmul_mem_mb": round(mem_mb, 3),
                "matmul_status": mm_status,
                "dpll_ms": round(t_bt_ms, 3),
                "dpll_nodes": nodes,
                "verdict": verdict,
            }
        )
    return rows


def run_phase_transition_sweep(n_vars: int = 24, seeds_per_alpha: int = 25) -> List[Dict[str, Any]]:
    """Measure SAT probability and median DPLL search nodes across alpha in [2.5, 6.0]."""
    alphas = [2.5, 3.0, 3.5, 3.8, 4.0, 4.15, 4.26, 4.4, 4.6, 5.0, 5.5, 6.0]
    results: List[Dict[str, Any]] = []
    print(f"\n=== Benchmark 2: Phase Transition Sweep (n={n_vars}, {seeds_per_alpha} seeds/alpha) ===")
    print(f"{'alpha':>6} | {'SAT %':>7} | {'Median Nodes':>12} | {'Mean ms':>9}")
    print("-" * 46)

    for alpha in alphas:
        sat_count = 0
        node_counts: List[int] = []
        times_ms: List[float] = []
        for s in range(seeds_per_alpha):
            clauses = generate_random_3sat(n_vars, ratio=alpha, seed=1000 + int(alpha * 100) + s)
            t0 = time.perf_counter()
            sol, nodes = solve_backtracking(clauses, n_vars)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if sol is not None:
                assert verify_solution(clauses, sol)
                sat_count += 1
            node_counts.append(nodes)
            times_ms.append(elapsed_ms)

        sat_pct = round(100.0 * sat_count / seeds_per_alpha, 1)
        med_nodes = round(statistics.median(node_counts), 1)
        mean_ms = round(statistics.mean(times_ms), 3)
        print(f"{alpha:>6.2f} | {sat_pct:>6.1f}% | {med_nodes:>12.1f} | {mean_ms:>7.3f}ms")
        results.append(
            {
                "alpha": alpha,
                "n_vars": n_vars,
                "seeds": seeds_per_alpha,
                "sat_pct": sat_pct,
                "median_nodes": med_nodes,
                "mean_ms": mean_ms,
            }
        )
    return results


def run_p_control_benchmark() -> List[Dict[str, Any]]:
    """Benchmark P-side control solvers (2-SAT and 3-XOR-SAT) at large n."""
    rows: List[Dict[str, Any]] = []
    print("\n=== Benchmark 3: P-Side Control Group (2-SAT & 3-XOR-SAT) ===")
    print(f"{'n':>5} | {'2-SAT (ms)':>11} | {'3-XOR-SAT (ms)':>14} | {'Verified'}")
    print("-" * 48)

    for n in [20, 50, 100, 250, 500]:
        c2 = generate_random_2sat(n, ratio=0.85, seed=n)
        t0 = time.perf_counter()
        sol2 = solve_2sat(c2, n)
        t2_ms = (time.perf_counter() - t0) * 1000.0
        if sol2 is not None:
            assert verify_solution(c2, sol2)

        eqs = generate_random_3xorsat(n, ratio=0.85, seed=n, planted_sat=True)
        t0 = time.perf_counter()
        solx = solve_xor_gauss(eqs, n)
        tx_ms = (time.perf_counter() - t0) * 1000.0
        assert solx is not None and verify_xor_solution(eqs, solx)

        print(f"{n:>5} | {t2_ms:>9.3f}ms | {tx_ms:>12.3f}ms | PASS")
        rows.append(
            {
                "n": n,
                "two_sat_ms": round(t2_ms, 3),
                "two_sat_verdict": "SAT" if sol2 is not None else "UNSAT",
                "xor_sat_ms": round(tx_ms, 3),
                "xor_sat_verdict": "SAT",
            }
        )
    return rows


def main() -> None:
    scaling = run_scaling_benchmark()
    phase = run_phase_transition_sweep(n_vars=24, seeds_per_alpha=25)
    p_control = run_p_control_benchmark()

    out_path = Path(__file__).resolve().parents[1] / "data" / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scaling_3sat": scaling,
        "phase_transition": phase,
        "p_side_control": p_control,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark data to {out_path}")


if __name__ == "__main__":
    main()
