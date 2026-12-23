"""Deterministic fast unit tests for the Daily 9AM PT Research Automation Pipeline."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_pipeline():
    path = REPO_ROOT / "scripts" / "daily_research_pipeline.py"
    spec = importlib.util.spec_from_file_location("daily_research_pipeline", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gnews_rss_and_arxiv_atom_parsers() -> None:
    pipe = _load_pipeline()
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Subexponential ECDLP and P vs NP - Reddit</title>
        <link>https://news.google.com/rss/articles/abc</link>
        <pubDate>Wed, 16 Dec 2026 10:00:00 GMT</pubDate>
      </item>
      <item>
        <title>Funny cat video - Reddit</title>
        <link>https://news.google.com/rss/articles/cat</link>
        <pubDate>Wed, 16 Dec 2026 10:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""
    rss_items = pipe.parse_gnews_rss(rss_xml, "r/crypto")
    assert len(rss_items) == 2
    assert rss_items[0]["epistemic_tag"] == "unverified_discussion"
    assert rss_items[0]["published"] == "2026-12-16"
    assert rss_items[0]["relevance_score"] > rss_items[1]["relevance_score"]

    atom_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2612.99999v1</id>
        <title>Proof Complexity of Cutting Planes and VeriPB</title>
        <summary>New lower bounds for 3-SAT resolution and Lean 4 formalization.</summary>
        <published>2026-12-22T01:02:03Z</published>
        <author><name>Ada Lovelace</name></author>
      </entry>
    </feed>"""
    atom_items = pipe.parse_arxiv_atom(atom_xml)
    assert len(atom_items) == 1
    assert atom_items[0]["epistemic_tag"] == "preprint_unreviewed"
    assert atom_items[0]["author"] == "Ada Lovelace"
    assert atom_items[0]["relevance_score"] >= 10


def test_deduplication_and_title_normalization() -> None:
    pipe = _load_pipeline()
    assert pipe.normalize_title("Thin Matrix Multiplication in O(N^2) Time [D] (r/compsci)") == (
        pipe.normalize_title("Thin Matrix Multiplication in O(N^2) Time [D] - Reddit")
    )
    existing = [
        {"id": "src-1", "title": "Thin Matrix Multiplication in O(N^2) Time [D]", "url": "https://example.com/1"}
    ]
    cands = [
        {
            "title": "Thin Matrix Multiplication in O(N^2) Time [D] (r/compsci)",
            "url": "https://example.com/2",
            "relevance_score": 10,
            "published": "2026-12-17",
            "id_prefix": "reddit",
        },
        {
            "title": "Unrelated recipe",
            "url": "https://example.com/recipe",
            "relevance_score": 0,
            "published": "2026-12-17",
            "id_prefix": "reddit",
        },
        {
            "title": "New Lean 4 Proof Complexity Lower Bound",
            "url": "https://example.com/lean-pc",
            "relevance_score": 9,
            "published": "2026-12-22",
            "id_prefix": "arxiv",
        },
    ]
    picked = pipe.deduplicate_and_rank_sources(cands, existing, "2026-12-23", max_new_sources=5)
    assert len(picked) == 1
    assert picked[0]["url"] == "https://example.com/lean-pc"


def test_theme_routing_and_top10_selection() -> None:
    from pnp_lab.daily_battery import (
        DAILY_EXPERIMENTS,
        extract_themes_from_sources,
        select_top10_experiments,
    )

    assert len(DAILY_EXPERIMENTS) == 16
    weights = extract_themes_from_sources(
        [{"title": "Subexponential ECDLP elliptic curve and thin matrix multiplication galactic constants"}]
    )
    assert weights["ecdlp_crypto"] >= 2
    assert weights["matmul_tensors"] >= 1
    assert weights["galactic_constants"] >= 1

    sel_day0 = select_top10_experiments(weights, run_index=0)
    sel_day1 = select_top10_experiments(weights, run_index=1)
    assert len(sel_day0) == 10
    assert len(sel_day1) == 10
    assert len({s.key for s in sel_day0}) == 10
    top_keys = {s.key for s in sel_day0[:3]}
    assert "ecdlp_pollard_vs_smooth" in top_keys
    assert "galactic_crossover_audit" in top_keys
    # Tie rotation ensures quiet days cycle through experiments
    quiet0 = [s.key for s in select_top10_experiments({}, run_index=0)]
    quiet1 = [s.key for s in select_top10_experiments({}, run_index=1)]
    assert quiet0 != quiet1


def test_live_2026_12_23_run_artifact_and_workflow_integrity() -> None:
    run_path = REPO_ROOT / "data" / "daily_runs" / "2026-12-23.json"
    assert run_path.exists()
    data = json.loads(run_path.read_text(encoding="utf-8"))
    assert data["date"] == "2026-12-23"
    assert data["campaign"] == "daily_auto_pulse"
    assert data["hypotheses_count"] == 10
    assert len(data["hypotheses"]) == 10
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(453, 463)]

    # Verify honest data-driven status on RMT GOE if 1-SAT > 3-SAT
    for h in data["hypotheses"]:
        if h["key"] == "rmt_goe_quantum_chaos":
            m = h["metrics"]
            if m["mean_r_1sat"] >= m["mean_r_3sat"]:
                assert h["status"] == "partial"

    # Verify DST-safe daily 9AM PT workflow exists with both PST/PDT crons
    wf_path = REPO_ROOT / ".github" / "workflows" / "daily-pnp-research.yml"
    assert wf_path.exists()
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML parses top-level `on:` as boolean True
    on_block = wf.get("on") or wf.get(True)
    crons = [entry["cron"] for entry in on_block["schedule"]]
    assert "0 16 * * *" in crons
    assert "0 17 * * *" in crons

    # Verify old 8-hour cron was removed from autonomous-researcher.yml
    old_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "autonomous-researcher.yml").read_text(encoding="utf-8")
    )
    old_on = old_wf.get("on") or old_wf.get(True)
    assert "schedule" not in old_on
