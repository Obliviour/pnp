#!/usr/bin/env python3
"""Campaign 7 Unified Frontier Runner (Waves 47-51, H-503..H-552).

Executes all five high-priority complexity frontiers (priority_score >= 0.7)
from H-502 (`data/campaign_6_frontier/wave_46.json`) in exact priority order:
  - Wave 47: F1-karchmer-wigderson               (H-503..H-512)
  - Wave 48: F2-fine-grained-seth-ov             (H-513..H-522)
  - Wave 49: F3-raz-euclidean-price-deep         (H-523..H-532)
  - Wave 50: F5-bilevel-sat-mechanism-evolution  (H-533..H-542)
  - Wave 51: F4-qac0-vs-qacf0-boundary           (H-543..H-552)

Writes deterministic wave JSONs (`data/campaign_7_frontier/wave_{47..51}.json`)
and the unified summary (`data/campaign_7_frontier/summary.json`).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pnp_lab.case_studies.algebraic import (
    wave47_karchmer_wigderson,
    wave48_finegrained_seth_kx,
    wave49_raz_euclidean_price,
    wave51_qac0_qacf0_boundary,
)
from pnp_lab.case_studies.sat3 import wave50_bilevel_cdcl_evolution

OUT_DIR = ROOT / "data" / "campaign_7_frontier"

WAVE_SPECS: list[tuple[int, str, Any]] = [
    (
        47,
        "Karchmer-Wigderson Communication Games & Monotone Circuit Depth Separation",
        wave47_karchmer_wigderson,
    ),
    (
        48,
        "Fine-Grained Complexity (SETH -> Orthogonal Vectors, 3SUM, APSP & Planted k-XOR)",
        wave48_finegrained_seth_kx,
    ),
    (
        49,
        "Non-Commutative Circuits & Euclidean Price Tensor Sublevels (Raz arXiv:2612.06725)",
        wave49_raz_euclidean_price,
    ),
    (
        50,
        "Bilevel Autoresearch Loop Evolving CDCL/Proof-System Mechanisms Under Held-Out Oracles",
        wave50_bilevel_cdcl_evolution,
    ),
    (
        51,
        "Shallow Quantum Localization vs Natural Proofs (QAC^0 -> QAC_f^0 / TC^0 Frontier)",
        wave51_qac0_qacf0_boundary,
    ),
]


def run_campaign7(out_dir: Path | None = None) -> dict[str, Any]:
    """Run Waves 47-51 deterministically and write wave JSONs + summary.json."""
    target_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    all_recs: list[dict[str, Any]] = []
    waves_meta: dict[str, dict[str, Any]] = {}

    for wave_num, wave_name, mod in WAVE_SPECS:
        assert mod.WAVE_NUMBER == wave_num, f"Expected WAVE_NUMBER={wave_num}, got {mod.WAVE_NUMBER}"
        wave_path = target_dir / f"wave_{wave_num}.json"
        payload = mod.run_wave(output_path=wave_path)
        recs = payload["hypotheses"]
        assert payload["wave"] == wave_num
        assert payload["count"] == len(recs) == 10
        assert [r["id"] for r in recs] == list(mod.HYPOTHESIS_IDS)
        all_recs.extend(recs)
        waves_meta[str(wave_num)] = {
            "frontier_id": payload["frontier_id"],
            "name": wave_name,
            "range": f"{recs[0]['id']}..{recs[-1]['id']}",
            "count": len(recs),
        }

    expected_ids = [f"H-{i}" for i in range(503, 553)]
    actual_ids = [r["id"] for r in all_recs]
    assert actual_ids == expected_ids, f"Non-contiguous Campaign 7 IDs: {actual_ids[:5]}..{actual_ids[-5:]}"
    assert len(all_recs) == 50

    counts = Counter(r["status"] for r in all_recs)
    valid_verdicts = {"confirmed", "surprising_twist", "partial", "refuted"}
    assert set(counts.keys()).issubset(valid_verdicts), f"Unexpected verdicts: {counts}"

    summary: dict[str, Any] = {
        "campaign": 7,
        "title": (
            "Five High-Priority Complexity Frontiers (H-502 Queue >= 0.7): "
            "KW Games, Fine-Grained SETH/k-XOR, Raz Euclidean Price, Bilevel CDCL & QAC^0/QAC_f^0"
        ),
        "date": "2026-12-25",
        "id_range": f"{all_recs[0]['id']}..{all_recs[-1]['id']}",
        "total_experiments": len(all_recs),
        "verdict_counts": {k: counts[k] for k in ["confirmed", "surprising_twist", "refuted", "partial"] if counts[k]},
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "waves": waves_meta,
    }
    (target_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"summary": summary, "hypotheses": all_recs}


def main() -> None:
    res = run_campaign7()
    print(json.dumps(res["summary"], indent=2))
    for r in res["hypotheses"]:
        print(f"  {r['id']} [{r['status']:16s}] ({r['elapsed_ms']:6.1f} ms) {r['title']}")


if __name__ == "__main__":
    main()
