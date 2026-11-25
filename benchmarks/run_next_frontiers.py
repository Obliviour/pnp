#!/usr/bin/env python3
"""Unified Empirical Runner for Next Frontiers #1, #2, #3 & #5 (`benchmarks/run_next_frontiers.py`).

Saves honest, reproducible JSON metrics to `data/next_frontiers_results.json`:
  - Frontier #1: Sherali-Adams (deg-2) & SoS PSD 4-way relaxation separation
  - Frontier #2: Cook (1976) O(n^4) Extended Resolution refutations of PHP_2..10
  - Frontier #3: Turn-Based Mean-Payoff Games (NP ∩ coNP) & exact Fraction dual certs
  - Frontier #5A: 18-Square-Packing-inspired Tilted-Angle Continuous SAT vs WalkSAT/CDCL
  - Frontier #5B: 21-Point Probe-Net Cutting Planes refutations of PHP_2..20 & K3
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from pnp_lab.case_studies.algebraic.mean_payoff_games import run_frontier3_experiments
from pnp_lab.case_studies.algebraic.sherali_adams_sos import run_frontier1_experiments
from pnp_lab.case_studies.sat3.cutting_planes import run_frontier5b_experiments
from pnp_lab.case_studies.sat3.extended_resolution import run_frontier2_experiments
from pnp_lab.case_studies.sat3.solvers.tilted_sat import run_frontier5a_experiments

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "data" / "next_frontiers_results.json"


def main() -> None:
    t0 = time.perf_counter()
    f1 = run_frontier1_experiments()
    f2 = run_frontier2_experiments()
    f3 = run_frontier3_experiments()
    f5a = run_frontier5a_experiments()
    f5b = run_frontier5b_experiments()
    elapsed = round(time.perf_counter() - t0, 2)

    payload = {
        "generated_on": "2026-11-25",
        "total_runtime_s": elapsed,
        "frontier1_sherali_adams_sos": f1,
        "frontier2_extended_resolution_php": f2,
        "frontier3_mean_payoff_np_conp": f3,
        "frontier5a_tilted_angle_sat": f5a,
        "frontier5b_cutting_planes": f5b,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {elapsed}s")


if __name__ == "__main__":
    main()
