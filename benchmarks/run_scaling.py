"""Automated scaling, CDCL, Tensor-Network #3-SAT, phase-transition & P-control benchmark suite.

Runs:
1. 3-SAT Scaling (All-Lines Matmul vs. DPLL vs. CDCL) at alpha = 4.26 up to n = 100.
2. Phase Transition Sweep (alpha in [2.5, 6.0]) at n = 24 across 25 seeds per alpha.
3. P-Side Control Group: 2-SAT (O(n+m)) and 3-XOR-SAT (O(n^3)) up to n = 500.
4. Tensor-Network #3-SAT Exact Model Counting: Random vs. Structured (Banded) up to n = 40.

Saves structured JSON metrics to `data/benchmark_results.json` for the wiki & dashboards.
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from pnp_lab.case_studies.sat3.generator import (
    generate_banded_3sat,
    generate_random_2sat,
    generate_random_3sat,
    generate_random_3xorsat,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
from pnp_lab.case_studies.sat3.solvers.matmul import solve_matmul
from pnp_lab.case_studies.sat3.solvers.tensor_counter import count_tensor_network
from pnp_lab.case_studies.sat3.solvers.two_sat import solve_2sat
from pnp_lab.case_studies.sat3.solvers.xor_gauss import solve_xor_gauss
from pnp_lab.case_studies.sat3.verifier import verify_solution, verify_xor_solution


def run_scaling_benchmark() -> List[Dict[str, Any]]:
    """Run 3-SAT scaling benchmark: Matmul vs. DPLL vs. CDCL (n = 8..100 at alpha = 4.26)."""
    rows: List[Dict[str, Any]] = []
    print("\n=== Benchmark 1: 3-SAT Scaling (Matmul vs. DPLL vs. CDCL, alpha=4.26) ===")
    print(
        f"{'n':>4} | {'Clauses':>7} | {'Matmul RAM':>11} | {'DPLL ms':>10} | "
        f"{'CDCL ms':>10} | {'Conflicts':>9} | {'Learned':>7} | {'Result'}"
    )
    print("-" * 88)

    for n in [8, 12, 16, 18, 20, 30, 40, 45, 60, 80, 100]:
        clauses = generate_random_3sat(n, ratio=4.26, seed=n)

        if n <= 18:
            t0 = time.perf_counter()
            sol_mm, mem_mb = solve_matmul(clauses, n)
            t_mm_ms = (time.perf_counter() - t0) * 1000.0
            mm_mem_str = f"{mem_mb:7.2f} MB"
            mm_status = "OK"
        else:
            sol_mm = "SKIPPED"
            t_mm_ms = None
            mem_mb = (
                round(((len(clauses) * 2 * n + (2 * n + len(clauses)) * (1 << n)) * 4) / (1024 ** 2), 2)
                if n <= 45
                else float("inf")
            )
            if n <= 45:
                mm_mem_str = f"~{mem_mb / 1024:.1f} GiB" if mem_mb >= 1024 else f"~{mem_mb:.0f} MiB"
            else:
                mm_mem_str = f"~2^{n} (OOM)"
            mm_status = "OOM_WALL"

        if n <= 45:
            t0 = time.perf_counter()
            sol_bt, nodes = solve_backtracking(clauses, n)
            t_bt_ms = (time.perf_counter() - t0) * 1000.0
            bt_str = f"{t_bt_ms:7.2f} ms"
        else:
            sol_bt = "SKIPPED"
            nodes = None
            t_bt_ms = None
            bt_str = " (timeout)"

        t0 = time.perf_counter()
        sol_cdcl, cstats = solve_cdcl(clauses, n)
        t_cdcl_ms = (time.perf_counter() - t0) * 1000.0

        if sol_cdcl is not None:
            assert verify_solution(clauses, sol_cdcl), f"CDCL verifier failed at n={n}"
        if sol_bt != "SKIPPED":
            assert (sol_bt is not None) == (sol_cdcl is not None), f"DPLL/CDCL mismatch at n={n}"
            if sol_bt is not None:
                assert verify_solution(clauses, sol_bt)
        if sol_mm != "SKIPPED":
            assert (sol_mm is not None) == (sol_cdcl is not None), f"Matmul/CDCL mismatch at n={n}"

        verdict = "SAT" if sol_cdcl is not None else "UNSAT"
        print(
            f"{n:>4} | {len(clauses):>7} | {mm_mem_str:>11} | {bt_str:>10} | "
            f"{t_cdcl_ms:7.2f} ms | {cstats['conflicts']:>9} | {cstats['learned_clauses']:>7} | {verdict}"
        )
        rows.append(
            {
                "n": n,
                "clauses": len(clauses),
                "matmul_ms": round(t_mm_ms, 3) if t_mm_ms is not None else None,
                "matmul_mem_mb": None if mem_mb == float("inf") else round(mem_mb, 3),
                "matmul_status": mm_status,
                "dpll_ms": round(t_bt_ms, 3) if t_bt_ms is not None else None,
                "dpll_nodes": nodes,
                "cdcl_ms": round(t_cdcl_ms, 3),
                "cdcl_conflicts": cstats["conflicts"],
                "cdcl_learned": cstats["learned_clauses"],
                "cdcl_backjumps": cstats["backjumps"],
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


def run_tensor_counting_benchmark() -> List[Dict[str, Any]]:
    """Milestone 3: Exact #3-SAT Tensor-Network Contraction on Random vs. Structured formulas."""
    rows: List[Dict[str, Any]] = []
    print("\n=== Benchmark 4: Tensor-Network #3-SAT Counting (Random vs. Banded Structure) ===")
    print(
        f"{'Family':>10} | {'n':>4} | {'Clauses':>7} | {'Peak Rank':>9} | "
        f"{'Tensor RAM':>10} | {'Matmul RAM':>11} | {'Time ms':>9} | {'#Solutions'}"
    )
    print("-" * 92)

    configs = [
        ("random", 12, 4.26, None),
        ("random", 16, 4.26, None),
        ("random", 18, 4.26, None),
        ("banded", 18, 3.2, 8),
        ("banded", 24, 3.2, 8),
        ("banded", 30, 3.2, 8),
        ("banded", 36, 3.2, 8),
        ("banded", 40, 3.2, 8),
    ]

    for family, n, ratio, bw in configs:
        if family == "random":
            clauses = generate_random_3sat(n, ratio=ratio, seed=n)
        else:
            clauses = generate_banded_3sat(n, bandwidth=bw or 8, ratio=ratio, seed=n)

        t0 = time.perf_counter()
        count, tstats = count_tensor_network(clauses, n_vars=n, max_rank=22)
        t_ms = (time.perf_counter() - t0) * 1000.0

        # Cross-verify satisfiability consistency with CDCL
        sol_cdcl, _ = solve_cdcl(clauses, n)
        assert (count > 0) == (sol_cdcl is not None)

        mm_mb = ((len(clauses) * 2 * n + (2 * n + len(clauses)) * (1 << n)) * 4) / (1024 ** 2)
        mm_str = f"{mm_mb / 1024:.1f} GiB" if mm_mb >= 1024 else f"{mm_mb:.1f} MiB"
        print(
            f"{family:>10} | {n:>4} | {len(clauses):>7} | {tstats['peak_rank']:>9} | "
            f"{tstats['peak_mem_mb']:7.3f} MB | {mm_str:>11} | {t_ms:7.2f}ms | {count}"
        )
        rows.append(
            {
                "family": family,
                "n": n,
                "clauses": len(clauses),
                "bandwidth": bw,
                "peak_rank": tstats["peak_rank"],
                "tensor_mem_mb": tstats["peak_mem_mb"],
                "matmul_est_mb": round(mm_mb, 2),
                "time_ms": round(t_ms, 3),
                "exact_count": count,
            }
        )
    return rows


def main() -> None:
    scaling = run_scaling_benchmark()
    phase = run_phase_transition_sweep(n_vars=24, seeds_per_alpha=25)
    p_control = run_p_control_benchmark()
    tensor_counts = run_tensor_counting_benchmark()

    out_path = Path(__file__).resolve().parents[1] / "data" / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scaling_3sat": scaling,
        "phase_transition": phase,
        "p_side_control": p_control,
        "tensor_sharp_3sat": tensor_counts,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark data to {out_path}")


if __name__ == "__main__":
    main()
