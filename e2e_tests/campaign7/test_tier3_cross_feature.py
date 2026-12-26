"""Tier 3 — Cross-Feature Combinations & Multi-Artifact Consistency.

Verifies end-to-end parity across all coupled Campaign 7 artifacts:
- wave_{47..51}.json <-> summary.json
- wave_{47..51}.json <-> hypothesis_ledger.yaml
- knowledge_graph.yaml (v18) <-> campaign7-five-frontiers-2026.md <-> index.md <-> log.md <-> raw manifest
- knowledge_graph.yaml (v18) <-> dashboard/knowledge_graph.html <-> artifact mirror pnp_knowledge_graph.html
- lean/PnpLab/*.lean <-> lean/lakefile.lean <-> lean/PnpLab/Audit.lean
- H-502 (wave_46.json) priority >= 0.7 queue <-> Campaign 7 waves 47..51
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Set

from . import conftest as c7


# ---------------------------------------------------------------------------
# 1. wave_{47..51}.json <-> summary.json Exact Aggregation
# ---------------------------------------------------------------------------


def test_tier3_wave_jsons_match_summary_json_aggregation() -> None:
    """summary.json aggregates wave_{47..51}.json with exact experiment counts,
    per-wave keys/counts, and exact verdict_counts."""
    summary = c7.load_json(c7.SUMMARY_JSON_PATH)
    expected_verdicts: Counter[str] = Counter()
    total_count = 0

    assert set(summary["waves"].keys()) == {"47", "48", "49", "50", "51"}

    for spec in c7.WAVE_SPECS:
        wkey = str(spec["wave"])
        wdata = c7.load_json(c7.REPO_ROOT / spec["json_rel"])
        hyps = wdata["hypotheses"]
        assert len(hyps) == 10
        total_count += len(hyps)

        for rec in hyps:
            expected_verdicts[rec["status"]] += 1

        wave_entry = summary["waves"][wkey]
        assert isinstance(wave_entry, dict), f"summary.waves[{wkey!r}] must be a dict"
        if "count" in wave_entry:
            assert wave_entry["count"] == 10
        if "frontier_id" in wave_entry:
            assert wave_entry["frontier_id"] == spec["frontier_id"]
        if "range" in wave_entry:
            expected_range = f"H-{spec['id_start']}..H-{spec['id_end']}"
            assert wave_entry["range"] == expected_range

    assert summary["total_experiments"] == total_count == 50

    # Compare non-zero verdict counts exactly (allowing optional 0 entries in summary)
    summary_vc = {
        k: v for k, v in summary["verdict_counts"].items() if v != 0
    }
    assert summary_vc == dict(expected_verdicts), (
        f"summary.json verdict_counts mismatch: summary={summary['verdict_counts']} "
        f"vs wave JSONs={dict(expected_verdicts)}"
    )
    assert sum(summary["verdict_counts"].values()) == 50


# ---------------------------------------------------------------------------
# 2. wave_{47..51}.json <-> hypothesis_ledger.yaml Parity
# ---------------------------------------------------------------------------


def test_tier3_wave_jsons_match_hypothesis_ledger_552_entries() -> None:
    """hypothesis_ledger.yaml has contiguous H-001..H-552 (zero gaps/dupes),
    exact verbatim status parity with wave_{47..51}.json for H-503..H-552, and
    valid KG v18 revisited_nodes."""
    ledger = c7.load_yaml(c7.LEDGER_PATH)
    entries = ledger["hypotheses"]
    assert len(entries) == 552

    ids = [e.get("id") for e in entries]
    expected_all_ids = [f"H-{i:03d}" for i in range(1, 553)]
    assert ids == expected_all_ids, (
        "hypothesis_ledger.yaml IDs are not exact contiguous H-001..H-552"
    )

    kg = c7.load_yaml(c7.KG_YAML_PATH)
    valid_kg_ids: Set[str] = {n["id"] for n in kg["nodes"]}

    ledger_by_id = {e["id"]: e for e in entries}
    for spec in c7.WAVE_SPECS:
        wdata = c7.load_json(c7.REPO_ROOT / spec["json_rel"])
        for rec in wdata["hypotheses"]:
            hid = rec["id"]
            lentry = ledger_by_id[hid]
            missing = c7.REQUIRED_LEDGER_ENTRY_KEYS - set(lentry.keys())
            assert not missing, f"Ledger entry {hid} missing keys: {sorted(missing)}"

            assert lentry["status"] == rec["status"], (
                f"Status mismatch for {hid}: wave JSON={rec['status']!r} "
                f"vs ledger={lentry['status']!r}"
            )
            if "domain" in lentry:
                assert lentry["domain"] in c7.VALID_DOMAINS, (
                    f"Ledger entry {hid} invalid domain: {lentry['domain']!r}"
                )
            revisited = lentry["revisited_nodes"]
            assert isinstance(revisited, list) and len(revisited) >= 1
            bad_nodes = [n for n in revisited if n not in valid_kg_ids]
            assert not bad_nodes, (
                f"Ledger entry {hid} has non-KG revisited_nodes: {bad_nodes}"
            )


# ---------------------------------------------------------------------------
# 3. KG v18 <-> Wiki Synthesis <-> index.md <-> log.md <-> Raw Manifest
# ---------------------------------------------------------------------------


def test_tier3_kg_v18_wiki_index_log_and_raw_cross_sync() -> None:
    """Verify full cross-artifact sync across knowledge_graph.yaml v18,
    campaign7-five-frontiers-2026.md, wiki/index.md, wiki/log.md, and
    raw/sources_manifest.yaml."""
    kg = c7.load_yaml(c7.KG_YAML_PATH)
    assert int(kg["version"]) >= 18

    nodes = kg["nodes"]
    edges = kg["edges"]
    nodes_by_id = {n["id"]: n for n in nodes}
    edges_by_id = {e["id"]: e for e in edges}

    # All 79 baseline KG node IDs preserved
    baseline_set = set(c7.BASELINE_79_KG_NODE_IDS)
    missing_baseline = baseline_set - set(nodes_by_id.keys())
    assert not missing_baseline, (
        f"Baseline KG nodes removed in v18: {sorted(missing_baseline)}"
    )

    # New Campaign 7 nodes have full visual schema + existing wiki_page & code_ref
    new_node_ids = sorted(set(nodes_by_id.keys()) - baseline_set)
    assert len(new_node_ids) >= 2, (
        f"Expected new Campaign 7 nodes in KG v18, found only: {new_node_ids}"
    )
    for nid in new_node_ids:
        node = nodes_by_id[nid]
        for key in c7.REQUIRED_KG_VISUAL_KEYS:
            assert key in node and node[key] not in (None, ""), (
                f"New KG node {nid!r} missing {key!r}"
            )
        wiki_page = node.get("wiki_page")
        assert isinstance(wiki_page, str) and (c7.REPO_ROOT / wiki_page).exists(), (
            f"New KG node {nid!r} wiki_page does not exist: {wiki_page!r}"
        )
        code_ref = node.get("code_ref")
        assert isinstance(code_ref, str) and code_ref.strip(), (
            f"New KG node {nid!r} missing code_ref"
        )
        assert (c7.REPO_ROOT / code_ref).exists(), (
            f"New KG node {nid!r} code_ref does not exist: {code_ref!r}"
        )

    # Earlier node revisit verified
    revisited_count = sum(1 for n in nodes if n.get("revisited_on"))
    baseline_revisited_c7 = any(
        str(nodes_by_id[bid].get("revisited_on", "")) >= "2026-12-25"
        for bid in baseline_set
    )
    assert revisited_count > 23 or baseline_revisited_c7, (
        f"Expected >= 1 earlier node revisited for Campaign 7 "
        f"(revisited_count={revisited_count}, baseline_revisited_c7={baseline_revisited_c7})"
    )

    # C6 open frontier edges updated out of 'open'
    for edge_id in ("q-c6-open-karchmer-wigderson", "q-c6-open-fine-grained-seth"):
        assert edge_id in edges_by_id, f"Expected edge {edge_id!r} in KG v18"
        status = edges_by_id[edge_id].get("status")
        assert status in {"answered", "partial"}, (
            f"Edge {edge_id!r} must be updated out of 'open' after Campaign 7, "
            f"got status={status!r}"
        )

    # wiki/index.md links Campaign 7 synthesis page
    index_text = c7.WIKI_INDEX_PATH.read_text(encoding="utf-8")
    assert "research/campaign7-five-frontiers-2026.md" in index_text, (
        "wiki/index.md does not link research/campaign7-five-frontiers-2026.md"
    )

    # Campaign 7 synthesis page references all 5 frontiers & valid manifest sources
    c7_page_text = c7.WIKI_C7_PAGE.read_text(encoding="utf-8")
    fm, body = c7.parse_markdown_frontmatter(c7_page_text)
    assert fm is not None
    manifest = c7.load_yaml(c7.RAW_MANIFEST_PATH)
    known_sources = {s["id"] for s in manifest["sources"]}
    unknown_sources = [s for s in fm["sources"] if s not in known_sources]
    assert not unknown_sources, (
        f"campaign7-five-frontiers-2026.md references unknown raw sources: {unknown_sources}"
    )

    body_lower = body.lower()
    frontier_markers = [
        ("F1 / Wave 47 (Karchmer-Wigderson)", r"karchmer|wigderson|wave\s*47|h-503"),
        ("F2 / Wave 48 (Fine-Grained SETH/OV)", r"fine[- ]grained|seth|planted.*xor|wave\s*48|h-513"),
        ("F3 / Wave 49 (Raz Euclidean Price)", r"euclidean\s+price|raz|wave\s*49|h-523"),
        ("F5 / Wave 50 (Bilevel CDCL)", r"bilevel|cdcl|wave\s*50|h-533"),
        ("F4 / Wave 51 (QAC^0 vs QAC_f^0)", r"qac|localization|wave\s*51|h-543"),
    ]
    for label, pat in frontier_markers:
        assert re.search(pat, body_lower), (
            f"campaign7-five-frontiers-2026.md missing discussion of {label}"
        )

    # wiki/log.md includes Campaign 7 entry mentioning Campaign 7 / H-503 / H-552
    log_text = c7.WIKI_LOG_PATH.read_text(encoding="utf-8")
    assert re.search(r"Campaign\s*7|H-503|H-552", log_text), (
        "wiki/log.md missing Campaign 7 / H-503..H-552 log entry"
    )


# ---------------------------------------------------------------------------
# 4. KG v18 <-> dashboard/knowledge_graph.html <-> Artifact Mirror Parity
# ---------------------------------------------------------------------------


def test_tier3_kg_html_mirror_parity_embedded_graph_and_banners() -> None:
    """Dashboard HTML and artifact mirror are byte-for-byte identical, embed
    the exact KG v18 node/edge sets, and display synced Campaign 7 banners."""
    dash_sha = c7.sha256_file(c7.DASHBOARD_HTML_PATH)
    mirror_sha = c7.sha256_file(c7.ARTIFACT_MIRROR_HTML_PATH)
    assert dash_sha == mirror_sha, (
        f"Artifact mirror pnp_knowledge_graph.html is out of sync with "
        f"dashboard/knowledge_graph.html: dash={dash_sha} vs mirror={mirror_sha}"
    )

    kg = c7.load_yaml(c7.KG_YAML_PATH)
    kg_node_ids = [n["id"] for n in kg["nodes"]]
    kg_edge_ids = [e["id"] for e in kg["edges"]]

    vm_data = c7.evaluate_html_in_node_vm(c7.DASHBOARD_HTML_PATH)
    assert vm_data["initialNodeCount"] == len(kg_node_ids), (
        f"HTML INITIAL_NODES count {vm_data['initialNodeCount']} != KG v18 {len(kg_node_ids)}"
    )
    assert vm_data["initialEdgeCount"] == len(kg_edge_ids), (
        f"HTML INITIAL_EDGES count {vm_data['initialEdgeCount']} != KG v18 {len(kg_edge_ids)}"
    )
    assert set(vm_data["nodeIds"]) == set(kg_node_ids), (
        f"HTML node IDs diverge from KG v18: "
        f"missing={sorted(set(kg_node_ids) - set(vm_data['nodeIds']))}, "
        f"extra={sorted(set(vm_data['nodeIds']) - set(kg_node_ids))}"
    )
    assert set(vm_data["edgeIds"]) == set(kg_edge_ids), (
        f"HTML edge IDs diverge from KG v18: "
        f"missing={sorted(set(kg_edge_ids) - set(vm_data['edgeIds']))}, "
        f"extra={sorted(set(vm_data['edgeIds']) - set(kg_edge_ids))}"
    )

    # Banner & counter synchronization checks (strip <script> JSON so prose cannot mask/break markup)
    html_text = c7.DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    html_markup = re.sub(
        r"<script\b[\s\S]*?</script>", "", html_text, flags=re.IGNORECASE
    )
    audit_text = c7.AUDIT_LEAN_PATH.read_text(encoding="utf-8")
    audit_cleaned = c7.load_agent_gate().strip_lean_comments(audit_text)
    audit_theorem_count = len(
        re.findall(
            r"^\s*#print\s+axioms\s+(PnpLab\.[A-Za-z0-9_.']+)",
            audit_cleaned,
            flags=re.MULTILINE,
        )
    )
    assert audit_theorem_count >= 523

    assert "v18" in html_markup, "dashboard/knowledge_graph.html missing 'v18' banner"
    assert "552 Hypotheses" in html_markup, (
        "dashboard/knowledge_graph.html missing '552 Hypotheses' counter"
    )
    assert (
        str(audit_theorem_count) in html_markup
        or f"{audit_theorem_count:,}" in html_markup
    ), (
        f"dashboard/knowledge_graph.html missing exact exported Lean theorem count "
        f"{audit_theorem_count}"
    )
    assert "457 Exported" not in html_markup, (
        "dashboard/knowledge_graph.html still contains stale '457 Exported' text!"
    )
    assert "502 Hypotheses" not in html_markup, (
        "dashboard/knowledge_graph.html still contains stale '502 Hypotheses' text!"
    )


# ---------------------------------------------------------------------------
# 5. Lean Registry Consistency: lean/PnpLab/*.lean <-> lakefile.lean <-> Audit.lean
# ---------------------------------------------------------------------------


def test_tier3_lean_files_lakefile_roots_and_audit_100pct_coverage() -> None:
    """All 35 .lean files match all 35 lakefile roots, Audit.lean imports all
    34 non-Audit modules, exports >= 523 theorems, and covers 100% of public
    theorems declared in every Campaign 7 Lean module."""
    disk_modules = sorted(p.stem for p in c7.LEAN_SRC_DIR.glob("*.lean"))
    assert len(disk_modules) == 35, (
        f"Expected exactly 35 Lean modules in lean/PnpLab/, found {len(disk_modules)}: "
        f"{disk_modules}"
    )

    # Check lakefile.lean roots
    lake_text = c7.LAKEFILE_PATH.read_text(encoding="utf-8")
    roots_match = re.search(r"roots\s*:=\s*#\[([\s\S]*?)\]", lake_text)
    assert roots_match is not None, "Could not parse `roots := #[...]` in lean/lakefile.lean"
    lake_roots = re.findall(r"`PnpLab\.([A-Za-z0-9_]+)", roots_match.group(1))
    assert len(lake_roots) == len(set(lake_roots)), "Duplicate entries in lakefile.lean roots"
    assert sorted(lake_roots) == disk_modules, (
        f"lakefile.lean roots mismatch disk .lean files: "
        f"missing_in_lake={sorted(set(disk_modules) - set(lake_roots))}, "
        f"extra_in_lake={sorted(set(lake_roots) - set(disk_modules))}"
    )
    audit_idx = lake_roots.index("Audit")
    for spec in c7.WAVE_SPECS:
        mod_idx = lake_roots.index(spec["lean_module"])
        assert mod_idx < audit_idx, (
            f"lakefile.lean must list PnpLab.{spec['lean_module']} before PnpLab.Audit"
        )

    # Check Audit.lean imports & #print axioms after stripping Lean comments
    audit_text = c7.AUDIT_LEAN_PATH.read_text(encoding="utf-8")
    audit_cleaned = c7.load_agent_gate().strip_lean_comments(audit_text)
    audit_imports = re.findall(
        r"^\s*import\s+PnpLab\.([A-Za-z0-9_]+)", audit_cleaned, flags=re.MULTILINE
    )
    expected_imports = sorted(m for m in disk_modules if m != "Audit")
    assert sorted(audit_imports) == expected_imports, (
        f"Audit.lean imports mismatch: "
        f"missing={sorted(set(expected_imports) - set(audit_imports))}, "
        f"extra={sorted(set(audit_imports) - set(expected_imports))}"
    )

    # Check Audit.lean #print axioms total >= 523 & 100% coverage of Campaign 7 public theorems
    printed_theorems = re.findall(
        r"^\s*#print\s+axioms\s+(PnpLab\.[A-Za-z0-9_.']+)",
        audit_cleaned,
        flags=re.MULTILINE,
    )
    assert len(printed_theorems) >= 523, (
        f"Expected >= 523 `#print axioms` entries in Audit.lean, got {len(printed_theorems)}"
    )
    printed_set = set(printed_theorems)

    missing_exports: List[str] = []
    for spec in c7.WAVE_SPECS:
        lean_path = c7.REPO_ROOT / spec["lean_rel"]
        pub_theorems = c7.extract_lean_public_theorems(lean_path.read_text(encoding="utf-8"))
        assert len(pub_theorems) >= 10
        for thm in pub_theorems:
            fqn = f"PnpLab.{thm}"
            if fqn not in printed_set:
                missing_exports.append(f"{spec['lean_module']}: {fqn}")
    assert not missing_exports, (
        f"Public Campaign 7 theorems missing from Audit.lean `#print axioms`: "
        f"{missing_exports}"
    )


# ---------------------------------------------------------------------------
# 6. H-502 (Campaign 6 Wave 46) Queue <-> Campaign 7 Frontier Execution Parity
# ---------------------------------------------------------------------------


def _extract_h502_frontier_items(obj: Any) -> List[Dict[str, Any]]:
    """Recursively locate ranked frontier dicts with `id` and `priority_score`."""
    found: List[Dict[str, Any]] = []
    if isinstance(obj, dict):
        if "id" in obj and "priority_score" in obj:
            found.append(obj)
        else:
            for val in obj.values():
                found.extend(_extract_h502_frontier_items(val))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_extract_h502_frontier_items(item))
    return found


def test_tier3_h502_priority_ge_07_frontiers_executed_in_exact_wave_order() -> None:
    """Every frontier with priority_score >= 0.7 in H-502 (wave_46.json) is
    executed by its exact corresponding Campaign 7 wave (47=F1, 48=F2, 49=F3,
    50=F5, 51=F4)."""
    w46_path = c7.DATA_C6_DIR / "wave_46.json"
    assert w46_path.exists(), f"Missing baseline wave_46.json: {w46_path}"
    w46 = c7.load_json(w46_path)

    h502_list = [h for h in w46["hypotheses"] if h.get("id") == "H-502"]
    assert len(h502_list) == 1, "Could not locate H-502 in data/campaign_6_frontier/wave_46.json"

    frontiers = _extract_h502_frontier_items(h502_list[0]["metrics"])
    qualifying = [
        f for f in frontiers if float(f["priority_score"]) >= 0.7
    ]
    qualifying.sort(key=lambda f: float(f["priority_score"]), reverse=True)
    assert len(qualifying) == 5, (
        f"Expected 5 frontiers with priority_score >= 0.7 in H-502, got {len(qualifying)}"
    )

    expected_order = [f["id"] for f in qualifying]
    spec_order = [s["frontier_id"] for s in c7.WAVE_SPECS]
    assert expected_order == spec_order, (
        f"H-502 priority order {expected_order} != Campaign 7 wave order {spec_order}"
    )

    for rank_idx, frontier in enumerate(qualifying):
        spec = c7.WAVE_SPECS[rank_idx]
        wdata = c7.load_json(c7.REPO_ROOT / spec["json_rel"])
        mod = c7.load_wave_module(spec["wave"])
        assert wdata["frontier_id"] == frontier["id"], (
            f"Wave {spec['wave']} JSON frontier_id={wdata['frontier_id']!r} != {frontier['id']!r}"
        )
        assert getattr(mod, "FRONTIER_ID") == frontier["id"], (
            f"Wave {spec['wave']} module FRONTIER_ID != {frontier['id']!r}"
        )
