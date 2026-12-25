"""Regression & Chain-of-Evidence integrity tests for Campaign 6 (H-473..H-502)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
C6_DIR = ROOT / "data" / "campaign_6_frontier"
LEDGER_PATH = ROOT / "wiki" / "research" / "hypothesis_ledger.yaml"
KG_PATH = ROOT / "wiki" / "graph" / "knowledge_graph.yaml"
LEAN_FILE = ROOT / "lean" / "PnpLab" / "FrontierDec2026.lean"
PLAYBOOK = ROOT / "agents" / "AGENTIC_INVESTIGATION_PLAYBOOK.md"


def test_campaign6_artifacts_and_honest_verdicts() -> None:
    summary = json.loads((C6_DIR / "summary.json").read_text(encoding="utf-8"))
    assert summary["campaign"] == 6
    assert summary["total_experiments"] == 30
    assert summary["id_range"] == "H-473..H-502"

    all_hyps = []
    for wave_num in (44, 45, 46):
        data = json.loads((C6_DIR / f"wave_{wave_num}.json").read_text(encoding="utf-8"))
        assert data["count"] == 10
        all_hyps.extend(data["hypotheses"])
    assert len(all_hyps) == 30

    ids = [h["id"] for h in all_hyps]
    assert ids == [f"H-{i}" for i in range(473, 503)]

    by_id = {h["id"]: h for h in all_hyps}
    # Wave 44 key verified numbers
    assert by_id["H-474"]["metrics"]["perm_eq_det_mod2"] == 100
    assert by_id["H-475"]["metrics"]["n3_hc_ne_perm_mod2"] > 0
    assert by_id["H-479"]["status"] == "surprising_twist"
    # Wave 45 QAC^0 localization & Fourier concentration
    assert by_id["H-483"]["metrics"]["localization_comparison"][1]["cat_over_qac0_ratio"] > 100.0
    assert by_id["H-484"]["metrics"]["fanout_parity_identity"]["m=5"]["max_matrix_err"] < 1e-12
    assert by_id["H-485"]["metrics"]["qac0_mean_low_deg_le2"] > 0.8
    # Wave 46 Bilevel Autoresearch, CoE & honest refutation
    assert by_id["H-493"]["metrics"]["bilevel_solved"] >= by_id["H-493"]["metrics"]["best_inner_solved"]
    assert by_id["H-496"]["metrics"]["coe_score"] == "4/4"
    assert by_id["H-499"]["status"] == "refuted"
    assert by_id["H-500"]["status"] == "confirmed"
    assert by_id["H-501"]["metrics"]["trivial_true_conclusions"] == 0
    assert by_id["H-501"]["metrics"]["vacuous_false_hyps"] == 0


def test_campaign6_ledger_kg_lean_and_playbook_synced() -> None:
    assert PLAYBOOK.exists()
    assert LEAN_FILE.exists()
    lean_txt = LEAN_FILE.read_text(encoding="utf-8")
    no_comments = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", lean_txt, flags=re.S))
    assert not re.search(r"\b(sorry|admit|native_decide|axiom)\b", no_comments)

    ledger = yaml.safe_load(LEDGER_PATH.read_text(encoding="utf-8"))
    ids = {h["id"] for h in ledger["hypotheses"]}
    assert "H-473" in ids and "H-502" in ids
    assert len(ledger["hypotheses"]) >= 502

    kg = yaml.safe_load(KG_PATH.read_text(encoding="utf-8"))
    node_ids = {n["id"] for n in kg["nodes"]}
    for expected in (
        "c6-dec2026-noncomm-circuits",
        "c6-dec2026-qac0-binary3sat",
        "c6-bilevel-autoresearch-protocol",
    ):
        assert expected in node_ids
