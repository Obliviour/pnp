"""Campaign 8 Frontier Test Suite (Waves 52-54, H-563..H-592, 587 Exported Lean 4 Theorems)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "campaign_8_frontier"


def test_campaign8_wave_artifacts_and_summary_integrity() -> None:
    summary_path = DATA_DIR / "summary.json"
    assert summary_path.exists(), "Missing data/campaign_8_frontier/summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["campaign"] == 8
    assert summary["id_range"] == "H-563..H-592"
    assert summary["total_experiments"] == 30
    assert summary["total_elapsed_s"] < 25.0

    all_recs = []
    for wave_num in (52, 53, 54):
        wp = DATA_DIR / f"wave_{wave_num}.json"
        assert wp.exists(), f"Missing {wp}"
        payload = json.loads(wp.read_text(encoding="utf-8"))
        assert payload["wave"] == wave_num
        assert payload["count"] == 10
        assert len(payload["hypotheses"]) == 10
        all_recs.extend(payload["hypotheses"])

    assert [r["id"] for r in all_recs] == [f"H-{i}" for i in range(563, 593)]
    verdicts = summary["verdict_counts"]
    assert sum(verdicts.values()) == 30
    # Genuine epistemic friction required: both honest refutations and surprising twists
    assert verdicts.get("refuted", 0) >= 4
    assert verdicts.get("surprising_twist", 0) >= 4

    by_id = {r["id"]: r for r in all_recs}
    # Wave 52 checks
    assert by_id["H-563"]["status"] == "confirmed"
    assert by_id["H-563"]["metrics"]["all_bijective"] is True
    assert by_id["H-565"]["metrics"]["gaussian_median_exact_half_trials"] == 2000
    assert by_id["H-566"]["status"] == "surprising_twist"
    assert by_id["H-567"]["status"] == "refuted"
    assert by_id["H-570"]["status"] == "surprising_twist"
    assert by_id["H-570"]["metrics"]["exhaustive_32768_mismatches"] == 0
    assert by_id["H-570"]["metrics"]["explicit_PARITY_15_depth"] == 8
    assert by_id["H-571"]["status"] == "confirmed"
    assert by_id["H-571"]["metrics"]["address_valid_pairs"] == by_id["H-571"]["metrics"]["total_kw_pairs"]

    # Wave 53 checks
    assert by_id["H-573"]["status"] == "confirmed"
    assert by_id["H-574"]["status"] == "confirmed"
    assert by_id["H-576"]["status"] == "refuted"
    assert by_id["H-577"]["status"] == "refuted"
    assert by_id["H-579"]["status"] == "surprising_twist"
    assert by_id["H-580"]["status"] == "confirmed"
    assert by_id["H-581"]["metrics"]["eth_refuted_implies_p_eq_np"] is False

    # Wave 54 checks
    assert by_id["H-583"]["metrics"]["parity_passed"] == 20
    assert by_id["H-584"]["status"] == "confirmed"
    assert by_id["H-585"]["metrics"]["passed"] == 50
    assert by_id["H-586"]["status"] == "refuted"
    assert by_id["H-587"]["status"] == "confirmed"
    assert all(r["struct_conflicts"] == 0 for r in by_id["H-587"]["metrics"]["tseitin_results"])
    assert by_id["H-588"]["status"] == "confirmed"
    assert by_id["H-589"]["status"] == "surprising_twist"
    assert by_id["H-590"]["status"] == "confirmed"
    assert by_id["H-591"]["status"] == "confirmed"
    assert by_id["H-591"]["metrics"]["coe_checks_passed"] == 4
    assert len(by_id["H-592"]["metrics"]["campaign9_frontier_queue"]) == 5


def test_campaign8_sources_ledger_kg_v20_and_wiki() -> None:
    manifest = yaml.safe_load((REPO_ROOT / "raw/sources_manifest.yaml").read_text(encoding="utf-8"))
    source_ids = {s["id"] for s in manifest["sources"]}
    for required_src in (
        "arxiv-2612-29936-nw-euclidean-price",
        "arxiv-2612-41222-kw-composition",
        "quanta-dec2026-eth-fallout-pnp",
    ):
        assert required_src in source_ids, f"Missing Campaign 8 source {required_src}"

    ledger = yaml.safe_load((REPO_ROOT / "wiki/research/hypothesis_ledger.yaml").read_text(encoding="utf-8"))
    kg = yaml.safe_load((REPO_ROOT / "wiki/graph/knowledge_graph.yaml").read_text(encoding="utf-8"))

    assert ledger["version"] >= 19
    assert len(ledger["hypotheses"]) >= 592
    ledger_ids = {h["id"] for h in ledger["hypotheses"]}
    for idx in range(563, 593):
        assert f"H-{idx}" in ledger_ids, f"Missing H-{idx} in hypothesis_ledger.yaml"

    assert kg["version"] >= 20
    assert len(kg["nodes"]) >= 88
    assert len(kg["edges"]) >= 166
    nodes_by_id = {n["id"]: n for n in kg["nodes"]}
    for nid in ("c8-nw-euclidean-krw", "c8-williams-non-natural-tc0", "c8-proof-system-escalation"):
        assert nid in nodes_by_id
        assert nodes_by_id[nid].get("bridges_to"), f"Missing cross-lab bridges_to on {nid}"
        assert 0.0 <= float(nodes_by_id[nid]["x"]) <= 1.0
        assert 0.0 <= float(nodes_by_id[nid]["y"]) <= 1.0

    # Zero isolated nodes in KG v20
    connected = {e["from"] for e in kg["edges"]} | {e["to"] for e in kg["edges"]}
    assert set(nodes_by_id.keys()) == connected

    c8_wiki = REPO_ROOT / "wiki/research/campaign8-williams-nw-escalation-2026.md"
    assert c8_wiki.exists()
    assert "research/campaign8-williams-nw-escalation-2026.md" in (REPO_ROOT / "wiki/index.md").read_text(encoding="utf-8")


def test_campaign8_lean_module_and_zero_classical_choice() -> None:
    c8_lean = REPO_ROOT / "lean/PnpLab/Campaign8Frontiers.lean"
    assert c8_lean.exists()
    src = c8_lean.read_text(encoding="utf-8")

    exported = re.findall(r"(?m)^theorem\s+(c8_[A-Za-z0-9_]+)\b", src)
    assert len(exported) >= 18, f"Expected >= 18 exported c8_ theorems, found {len(exported)}"

    audit_text = (REPO_ROOT / "lean/PnpLab/Audit.lean").read_text(encoding="utf-8")
    assert "import PnpLab.Campaign8Frontiers" in audit_text
    for thm in exported:
        assert f"#print axioms PnpLab.{thm}" in audit_text

    lakefile_text = (REPO_ROOT / "lean/lakefile.lean").read_text(encoding="utf-8")
    assert "`PnpLab.Campaign8Frontiers" in lakefile_text

    lake_bin = Path.home() / ".elan" / "bin" / "lake"
    lake_cmd = str(lake_bin) if lake_bin.exists() else shutil.which("lake")
    assert lake_cmd is not None, "Lean 4 `lake` binary is required"
    proc = subprocess.run(
        [lake_cmd, "env", "lean", "PnpLab/Audit.lean"],
        cwd=str(REPO_ROOT / "lean"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Audit.lean failed:\n{proc.stdout}\n{proc.stderr}"
    out = proc.stdout + "\n" + proc.stderr
    assert "Classical.choice" not in out, "Disallowed Classical.choice detected in Audit.lean output!"
    for thm in exported:
        assert f"'PnpLab.{thm}'" in out, f"Theorem {thm} missing from Audit.lean output"


def test_campaign8_dashboard_html_synced_with_v20_and_587_theorems() -> None:
    html = (REPO_ROOT / "dashboard/knowledge_graph.html").read_text(encoding="utf-8")
    m_ver = re.search(r"Inquiry Knowledge Graph v(\d+)", html)
    assert m_ver is not None and int(m_ver.group(1)) >= 20
    m_cnt = re.search(
        r"(\d+) Exported \(([\d,]+) Total\) Lean 4\.14\.0 Theorems · (\d+) Hypotheses",
        html,
    )
    assert m_cnt is not None
    assert int(m_cnt.group(1)) >= 587
    assert int(m_cnt.group(2).replace(",", "")) >= 1312
    assert int(m_cnt.group(3)) >= 592
    assert "c8-nw-euclidean-krw" in html
    assert "c8-williams-non-natural-tc0" in html
    assert "c8-proof-system-escalation" in html
