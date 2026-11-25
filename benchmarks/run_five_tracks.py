#!/usr/bin/env python3
"""Unified Empirical Runner for All Five Research Tracks (`benchmarks/run_five_tracks.py`).

Saves honest, reproducible JSON metrics to `data/five_tracks_results.json` covering:
  - Track 1: Toy Strassen Asymptotic Spectrum & Hilbert Mean-Width Tripod
  - Track 2: Sunflowers, Razborov Monotone 3-CLIQUE Plucking & NOT-Gate Escape
  - Track 3: 1-RSB Clustering & Survey Propagation (with compact reproducible sweep)
  - Track 4: Live 1-UIP CDCL Resolution Proof Logging & Proof-Guided Encoding Redesign
  - Track 5: Family 380 Strongly Polynomial LP vs. 0/1 ILP Integrality Gap & Klee-Minty
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from pnp_lab.case_studies.algebraic.asymptotic_spectrum import run_track1_experiments
from pnp_lab.case_studies.algebraic.lp_vs_ilp_sat import run_track5_experiments
from pnp_lab.case_studies.algebraic.sunflower_monotone import run_track2_experiments
from pnp_lab.case_studies.sat3.cdcl_proof_logger import run_track4_experiments
from pnp_lab.case_studies.sat3.solvers.survey_prop import run_track3_experiments

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "data" / "five_tracks_results.json"


def main() -> None:
    t0 = time.perf_counter()
    t1 = run_track1_experiments()
    t2 = run_track2_experiments()
    t3 = run_track3_experiments()
    t4 = run_track4_experiments()
    t5 = run_track5_experiments()
    elapsed = round(time.perf_counter() - t0, 2)

    payload = {
        "generated_on": "2026-11-25",
        "total_runtime_s": elapsed,
        "track1_asymptotic_spectrum": t1,
        "track2_sunflower_monotone": t2,
        "track3_survey_propagation_1rsb": t3,
        "track4_cdcl_proof_encoding": t4,
        "track5_lp_ilp_klee_minty": t5,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {elapsed}s")


if __name__ == "__main__":
    main()
