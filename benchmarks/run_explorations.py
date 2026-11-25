"""Empirical Exploration Suite: Proof Complexity, Randomness, Hybrid CDCL(⊕) & VP vs. VNP.

Runs four fast (< 10s total), strictly measured experiments:
  (a) Proof Complexity Barrier 1: Pigeonhole Principle `PHP_n` (n = 3..7) under CDCL.
  (b) Proof Complexity Barrier 2: 3-Regular Tseitin Parity Formulas (n = 8..16), comparing
      pure CDCL exponential blowup vs. `solve_hybrid_parity` O(n^3) GF(2) refutation.
  (c) Randomness (RP vs. coNP): `WalkSAT` local search vs. `CDCL` on random 3-SAT
      (n = 30, 50 at alpha = 3.5, 4.0, 4.26).
  (d) Algebraic Complexity (VP vs. VNP): `Determinant` vs. `Permanent (Ryser)` for
      m = 4..16, Godsil-Gutman Monte Carlo variance/accuracy, characteristic-2 collapse,
      and Schwartz-Zippel Polynomial Identity Testing (PIT).

Writes structured JSON results to `data/exploration_results.json`.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from pnp_lab.case_studies.algebraic.det_vs_perm import (
    determinant_exact,
    permanent_godsil_gutman_mc,
    permanent_ryser,
    schwartz_zippel_pit,
    verify_det_eq_perm_mod2,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import (
    generate_php,
    generate_tseitin_3regular,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.hybrid_parity import solve_hybrid_parity
from pnp_lab.case_studies.sat3.solvers.walksat import solve_walksat
from pnp_lab.case_studies.sat3.verifier import verify_solution


def run_php_benchmark() -> List[Dict[str, Any]]:
    """(a) Pigeonhole Principle PHP_n (n = 3..7): exponential Resolution/CDCL blowup."""
    rows: List[Dict[str, Any]] = []
    print("\n=== Exploration (a): Pigeonhole Principle PHP_n (CDCL Resolution Wall) ===")
    print(
        f"{'PHP_n':>6} | {'Vars':>5} | {'Clauses':>7} | {'CDCL ms':>9} | "
        f"{'Conflicts':>9} | {'Decisions':>9} | {'Learned':>7} | {'Result'}"
    )
    print("-" * 78)

    for n_holes in [3, 4, 5, 6, 7]:
        clauses, n_vars = generate_php(n_holes)
        t0 = time.perf_counter()
        sol, stats = solve_cdcl(clauses, n_vars)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert sol is None, f"PHP_{n_holes} must be UNSAT!"

        print(
            f"{f'PHP_{n_holes}':>6} | {n_vars:>5} | {len(clauses):>7} | "
            f"{elapsed_ms:7.2f}ms | {stats['conflicts']:>9} | "
            f"{stats['decisions']:>9} | {stats['learned_clauses']:>7} | UNSAT"
        )
        rows.append(
            {
                "n_holes": n_holes,
                "n_pigeons": n_holes + 1,
                "n_vars": n_vars,
                "n_clauses": len(clauses),
                "cdcl_ms": round(elapsed_ms, 3),
                "conflicts": stats["conflicts"],
                "decisions": stats["decisions"],
                "learned_clauses": stats["learned_clauses"],
                "propagations": stats["propagations"],
                "verdict": "UNSAT",
            }
        )
    return rows


def run_tseitin_benchmark() -> List[Dict[str, Any]]:
    """(b) Tseitin 3-regular parity formulas (n = 8..16): Pure CDCL vs. CDCL(⊕)."""
    rows: List[Dict[str, Any]] = []
    print("\n=== Exploration (b): Tseitin 3-Regular Graphs (Pure CDCL vs. Hybrid CDCL(⊕)) ===")
    print(
        f"{'n_vert':>6} | {'Vars':>4} | {'Clauses':>7} | {'CDCL ms':>9} | "
        f"{'Conflicts':>9} | {'Hybrid ms':>9} | {'XORs':>4} | {'Speedup':>9} | {'Decided By'}"
    )
    print("-" * 96)

    for n_v in [8, 10, 12, 14, 16]:
        clauses, _eqs, n_vars = generate_tseitin_3regular(n_v, seed=42 + n_v)

        t0 = time.perf_counter()
        sol_cdcl, cstats = solve_cdcl(clauses, n_vars)
        cdcl_ms = (time.perf_counter() - t0) * 1000.0
        assert sol_cdcl is None, f"Tseitin n={n_v} must be UNSAT for CDCL!"

        t0 = time.perf_counter()
        sol_hyb, hstats = solve_hybrid_parity(clauses, n_vars)
        hyb_ms = (time.perf_counter() - t0) * 1000.0
        assert sol_hyb is None, f"Tseitin n={n_v} must be UNSAT for Hybrid!"

        speedup = cdcl_ms / max(hyb_ms, 1e-6)
        print(
            f"{n_v:>6} | {n_vars:>4} | {len(clauses):>7} | {cdcl_ms:7.2f}ms | "
            f"{cstats['conflicts']:>9} | {hyb_ms:7.3f}ms | "
            f"{hstats['xor_equations_found']:>4} | {speedup:8.1f}x | {hstats['decided_by']}"
        )
        rows.append(
            {
                "n_vertices": n_v,
                "n_vars": n_vars,
                "n_clauses": len(clauses),
                "cdcl_ms": round(cdcl_ms, 3),
                "cdcl_conflicts": cstats["conflicts"],
                "cdcl_decisions": cstats["decisions"],
                "cdcl_learned": cstats["learned_clauses"],
                "hybrid_ms": round(hyb_ms, 4),
                "hybrid_xor_extracted": hstats["xor_equations_found"],
                "hybrid_decided_by": hstats["decided_by"],
                "speedup": round(speedup, 2),
                "verdict": "UNSAT",
            }
        )
    return rows


def run_walksat_vs_cdcl_benchmark() -> List[Dict[str, Any]]:
    """(c) WalkSAT local search vs. CDCL on random 3-SAT (n=30, 50; alpha=3.5, 4.0, 4.26)."""
    rows: List[Dict[str, Any]] = []
    seeds_per_cfg = 5
    max_flips = 20000

    print("\n=== Exploration (c): WalkSAT vs. CDCL on Random 3-SAT (5 seeds per config) ===")
    print(
        f"{'n':>4} | {'alpha':>5} | {'True SAT':>8} | {'WalkSAT Found':>13} | "
        f"{'WS SAT ms':>9} | {'WS SAT Flips':>12} | {'WS UNSAT ms':>11} | {'CDCL ms':>8}"
    )
    print("-" * 92)

    for n in [30, 50]:
        for alpha in [3.5, 4.0, 4.26]:
            true_sat = 0
            ws_found = 0
            ws_sat_ms_list: List[float] = []
            ws_sat_flips_list: List[int] = []
            ws_unsat_ms_list: List[float] = []
            cdcl_ms_list: List[float] = []
            per_seed: List[Dict[str, Any]] = []

            for s_idx in range(seeds_per_cfg):
                seed = 1000 * n + int(round(alpha * 100)) + s_idx
                clauses = generate_random_3sat(n, ratio=alpha, seed=seed)

                t0 = time.perf_counter()
                sol_cdcl, cstats = solve_cdcl(clauses, n)
                cdcl_ms = (time.perf_counter() - t0) * 1000.0
                if sol_cdcl is not None:
                    assert verify_solution(clauses, sol_cdcl)
                    true_sat += 1
                cdcl_ms_list.append(cdcl_ms)

                t0 = time.perf_counter()
                sol_ws, wstats = solve_walksat(
                    clauses, n, max_flips=max_flips, noise=0.4, seed=seed
                )
                ws_ms = (time.perf_counter() - t0) * 1000.0
                if sol_ws is not None:
                    assert verify_solution(clauses, sol_ws)
                    assert sol_cdcl is not None, "WalkSAT found SAT on CDCL-UNSAT formula!"
                    ws_found += 1
                    ws_sat_ms_list.append(ws_ms)
                    ws_sat_flips_list.append(wstats["flips"])
                elif sol_cdcl is None:
                    ws_unsat_ms_list.append(ws_ms)

                per_seed.append(
                    {
                        "seed": seed,
                        "true_sat": sol_cdcl is not None,
                        "walksat_found": sol_ws is not None,
                        "walksat_flips": wstats["flips"],
                        "walksat_unsat_end": wstats["unsat_clauses_end"],
                        "walksat_ms": round(ws_ms, 3),
                        "cdcl_ms": round(cdcl_ms, 3),
                        "cdcl_conflicts": cstats["conflicts"],
                    }
                )

            ws_sat_ms_med = statistics.median(ws_sat_ms_list) if ws_sat_ms_list else None
            ws_sat_flips_med = (
                int(round(statistics.median(ws_sat_flips_list))) if ws_sat_flips_list else None
            )
            ws_unsat_ms_med = (
                statistics.median(ws_unsat_ms_list) if ws_unsat_ms_list else None
            )
            cdcl_ms_med = statistics.median(cdcl_ms_list)

            ws_sat_str = f"{ws_sat_ms_med:7.2f}ms" if ws_sat_ms_med is not None else "      n/a"
            ws_flips_str = f"{ws_sat_flips_med:>12}" if ws_sat_flips_med is not None else "         n/a"
            ws_unsat_str = f"{ws_unsat_ms_med:9.2f}ms" if ws_unsat_ms_med is not None else "        n/a"

            print(
                f"{n:>4} | {alpha:5.2f} | {true_sat:>3}/{seeds_per_cfg:<4} | "
                f"{ws_found:>5}/{true_sat:<7} | {ws_sat_str} | {ws_flips_str} | "
                f"{ws_unsat_str} | {cdcl_ms_med:6.2f}ms"
            )
            rows.append(
                {
                    "n": n,
                    "alpha": alpha,
                    "trials": seeds_per_cfg,
                    "true_sat_count": true_sat,
                    "walksat_found_count": ws_found,
                    "walksat_sat_median_ms": (
                        round(ws_sat_ms_med, 3) if ws_sat_ms_med is not None else None
                    ),
                    "walksat_sat_median_flips": ws_sat_flips_med,
                    "walksat_unsat_median_ms": (
                        round(ws_unsat_ms_med, 3) if ws_unsat_ms_med is not None else None
                    ),
                    "cdcl_median_ms": round(cdcl_ms_med, 3),
                    "per_seed": per_seed,
                }
            )
    return rows


def _mod_det_vandermonde(xs: Tuple[int, ...], p: int) -> int:
    """Compute det(Vandermonde(xs)) mod p via O(n^3) modular Gaussian elimination."""
    n = len(xs)
    mat = [[pow(xs[i], j, p) for j in range(n)] for i in range(n)]
    det = 1
    for col in range(n):
        pivot = -1
        for r in range(col, n):
            if mat[r][col] % p != 0:
                pivot = r
                break
        if pivot == -1:
            return 0
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
            det = (-det) % p
        pv = mat[col][col]
        det = (det * pv) % p
        inv_pv = pow(pv, p - 2, p)
        for r in range(col + 1, n):
            if mat[r][col] != 0:
                factor = (mat[r][col] * inv_pv) % p
                for c in range(col, n):
                    mat[r][c] = (mat[r][c] - factor * mat[col][c]) % p
    return det


def _vandermonde_product(xs: Tuple[int, ...], p: int) -> int:
    """Factored Vandermonde polynomial: prod_{i < j} (x_j - x_i) mod p."""
    n = len(xs)
    acc = 1
    for i in range(n):
        for j in range(i + 1, n):
            acc = (acc * (xs[j] - xs[i])) % p
    return acc


def run_algebraic_benchmark() -> Dict[str, Any]:
    """(d) VP vs. VNP: Determinant vs. Permanent (Ryser), Godsil-Gutman MC & PIT."""
    scaling_rows: List[Dict[str, Any]] = []
    print("\n=== Exploration (d): Algebraic VP vs. VNP (Determinant vs. Permanent) ===")
    print(
        f"{'m':>3} | {'Det ms':>8} | {'Perm ms':>9} | {'Exact Perm':>12} | "
        f"{'GG-MC Est':>12} | {'MC RelErr':>9} | {'Mod2 Eq'}"
    )
    print("-" * 78)

    for m in [4, 6, 8, 10, 12, 14, 16]:
        rng = np.random.default_rng(100 + m)
        # Binary 0/1 matrix with 1s on main diagonal + random off-diagonals (p=0.55)
        # guarantees perm(A) >= 1 so Godsil-Gutman relative error is always well-defined.
        mat = (rng.random((m, m)) < 0.55).astype(np.int64)
        np.fill_diagonal(mat, 1)

        # Average determinant over 50 calls for sub-millisecond timing stability
        t0 = time.perf_counter()
        det_val = 0.0
        for _ in range(50):
            det_val = determinant_exact(mat)
        det_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0

        t0 = time.perf_counter()
        perm_val = permanent_ryser(mat)
        perm_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        mc_est = permanent_godsil_gutman_mc(mat, samples=2000, seed=42 + m)
        mc_ms = (time.perf_counter() - t0) * 1000.0

        rel_err = abs(mc_est - perm_val) / max(abs(perm_val), 1)
        mod2_ok = verify_det_eq_perm_mod2(mat)
        assert mod2_ok, f"Characteristic-2 collapse failed at m={m}!"

        print(
            f"{m:>3} | {det_ms:6.4f}ms | {perm_ms:7.3f}ms | {perm_val:>12} | "
            f"{mc_est:12.1f} | {rel_err * 100:8.2f}% | {mod2_ok}"
        )
        scaling_rows.append(
            {
                "m": m,
                "det_value": round(det_val, 3),
                "det_ms": round(det_ms, 5),
                "perm_exact": perm_val,
                "perm_ryser_ms": round(perm_ms, 3),
                "perm_over_det_ratio": round(perm_ms / max(det_ms, 1e-6), 1),
                "gg_mc_samples": 2000,
                "gg_mc_estimate": round(mc_est, 2),
                "gg_mc_ms": round(mc_ms, 3),
                "gg_mc_rel_error": round(rel_err, 4),
                "det_eq_perm_mod2": mod2_ok,
            }
        )

    # Godsil-Gutman variance-explosion probe on block-diagonal J_2^(m/2):
    # perm = 2^(m/2), yet det(B)^2 = 4^(m/2) with probability 2^(-m/2) and 0 otherwise!
    gg_variance_rows: List[Dict[str, Any]] = []
    print("\n--- Godsil-Gutman Variance Explosion on Block-Diagonal J_2^(m/2) (2000 samples) ---")
    print(f"{'m':>3} | {'Exact Perm':>10} | {'GG-MC Est':>10} | {'MC RelErr':>9} | {'P(det!=0)'}")
    print("-" * 56)
    for m in [4, 8, 12, 16, 20]:
        k = m // 2
        mat_blk = np.zeros((m, m), dtype=np.int64)
        for b in range(k):
            mat_blk[2 * b : 2 * b + 2, 2 * b : 2 * b + 2] = 1
        exact_p = 1 << k  # 2^(m/2)
        mc_est = permanent_godsil_gutman_mc(mat_blk, samples=2000, seed=77 + m)
        rel_err = abs(mc_est - exact_p) / exact_p
        p_nonzero = 2.0 ** (-k)
        print(
            f"{m:>3} | {exact_p:>10} | {mc_est:10.1f} | {rel_err * 100:8.2f}% | {p_nonzero:.6f}"
        )
        gg_variance_rows.append(
            {
                "m": m,
                "exact_perm": exact_p,
                "gg_mc_estimate": round(mc_est, 2),
                "gg_mc_rel_error": round(rel_err, 4),
                "prob_nonzero_sample": round(p_nonzero, 6),
            }
        )

    # Schwartz-Zippel PIT demonstration on degree-C(8,2)=28 Vandermonde identity
    n_pit = 8
    deg_pit = n_pit * (n_pit - 1) // 2
    field_p = 1000003
    trials = 20

    t0 = time.perf_counter()
    pit_same = schwartz_zippel_pit(
        _mod_det_vandermonde,
        _vandermonde_product,
        n_vars=n_pit,
        degree=deg_pit,
        trials=trials,
        field_p=field_p,
        seed=42,
    )
    pit_same_ms = (time.perf_counter() - t0) * 1000.0
    assert pit_same is True

    def _perturbed_vandermonde(xs: Tuple[int, ...], p: int) -> int:
        # Differs only by adding the tiny monomial x_0 * x_1 * ... * x_{n-1}
        monomial = 1
        for x in xs:
            monomial = (monomial * x) % p
        return (_vandermonde_product(xs, p) + monomial) % p

    t0 = time.perf_counter()
    pit_diff = schwartz_zippel_pit(
        _mod_det_vandermonde,
        _perturbed_vandermonde,
        n_vars=n_pit,
        degree=deg_pit,
        trials=trials,
        field_p=field_p,
        seed=42,
    )
    pit_diff_ms = (time.perf_counter() - t0) * 1000.0
    assert pit_diff is False

    err_bound = (deg_pit / field_p) ** trials
    print("\n--- Schwartz-Zippel PIT (Vandermonde det vs. product, n=8, deg=28, F_1000003) ---")
    print(
        f"  Identical circuits -> {pit_same} ({pit_same_ms:.3f} ms, "
        f"soundness error <= {err_bound:.2e})"
    )
    print(f"  Perturbed circuit  -> {pit_diff} ({pit_diff_ms:.3f} ms, certified non-identical)")

    pit_summary = {
        "identity": "det(Vandermonde_8) == prod_{i<j}(x_j - x_i)",
        "n_vars": n_pit,
        "degree": deg_pit,
        "field_p": field_p,
        "trials": trials,
        "theoretical_false_positive_bound": err_bound,
        "identical_result": pit_same,
        "identical_ms": round(pit_same_ms, 3),
        "perturbed_result": pit_diff,
        "perturbed_ms": round(pit_diff_ms, 3),
    }

    return {
        "det_vs_perm_scaling": scaling_rows,
        "godsil_gutman_block_variance_explosion": gg_variance_rows,
        "schwartz_zippel_pit": pit_summary,
    }


def main() -> None:
    t_start = time.perf_counter()
    php_rows = run_php_benchmark()
    tseitin_rows = run_tseitin_benchmark()
    walksat_rows = run_walksat_vs_cdcl_benchmark()
    algebraic_data = run_algebraic_benchmark()
    total_s = time.perf_counter() - t_start

    out_path = Path(__file__).resolve().parents[1] / "data" / "exploration_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(total_s, 3),
        "php_cdcl_barrier": php_rows,
        "tseitin_cdcl_vs_hybrid": tseitin_rows,
        "walksat_vs_cdcl_random_3sat": walksat_rows,
        "algebraic_vp_vs_vnp": algebraic_data,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved exploration results to {out_path} (total runtime: {total_s:.2f}s)")


if __name__ == "__main__":
    main()
