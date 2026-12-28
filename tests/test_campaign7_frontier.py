"""Cross-wave regression & integration test suite for Campaign 7 (Waves 47-51, H-503..H-552).

Fast (< 2s), deterministic, zero Lean subprocess calls (live `lake build` and
`PnpLab/Audit.lean` are verified by `scripts/agent_gate.py`).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import agent_gate
import daily_research_pipeline as pipe

BASIC_LEAN_SHA256 = "efdce24669d6c687025c76d894692d0415ed1e12c57fef187c650762dd43a950"

CAMPAIGN7_LEAN_THEOREMS: dict[str, list[str]] = {
    "KarchmerWigderson": [
        "c7kw_mon_eval_monotone",
        "c7kw_mon_leaves_le_pow_depth",
        "c7kw_proto_leaves_le_pow_depth",
        "c7kw_proto_implies_monotone",
        "c7kw_formula_to_proto_sound",
        "c7kw_formula_to_proto_depth",
        "c7kw_formula_to_proto_leaves",
        "c7kw_proto_to_formula_sound",
        "c7kw_proto_to_formula_depth",
        "c7kw_proto_to_formula_leaves",
        "c7kw_kw_depth_iff_formula_depth",
        "c7kw_kw_leaves_iff_formula_leaves",
        "c7kw_gen_kw_depth_iff_formula_depth",
        "c7kw_maj3_kw_depth_le_three",
        "c7kw_maj3_kw_depth_ge_three",
        "c7kw_khrapchenko_general",
        "c7kw_msp_monotone",
        "c7kw_msp_farkas_dual_sound",
        "c7kw_maj3_f2_no_size4_msp",
    ],
    "FineGrainedSeth": [
        "c7fg_williams_2ov_verify_iff",
        "c7fg_williams_2ov_sat_iff",
        "c7fg_k_split_verify_iff",
        "c7fg_k_split_sat_iff",
        "c7fg_ov_diam_pair_iff",
        "c7fg_ov_diam_2_vs_3_iff",
        "c7fg_ov_lcs_threshold_iff",
        "c7fg_conv3sum_iff_zero_triangle",
        "c7fg_minplus_le_and_witness",
        "c7fg_neg_triangle_iff_cube_diag",
        "c7fg_metricity_iff_idempotent",
        "c7fg_xor_eval_linear",
        "c7fg_planted_xor_unsat_eq_noise_weight",
        "c7fg_xor_gaussian_comb_sat",
        "c7fg_ksum_add_and_shift_law",
    ],
    "RazEuclideanPrice": [
        "c7ep_intervals_closed_form",
        "c7ep_splits_ending_closed_form",
        "c7ep_prod_splits_closed_form",
        "c7ep_prod_splits_ge_two_intervals",
        "c7ep_lagrange_cauchy_identity",
        "c7ep_cauchy_schwarz_eq_len",
        "c7ep_nuclear_frob_rank_floor",
        "c7ep_outer_frob_sq_eq",
        "c7ep_sum_rank1_trace_frob_bound",
        "c7ep_nuclear_le_rank_mul_op",
        "c7ep_frob_sq_le_op_mul_nuclear",
        "c7ep_rev_rev",
        "c7ep_mirror_pal_self_rev",
        "c7ep_mirror_pal_injective",
        "c7ep_split_join_id",
        "c7ep_join_injective_of_len",
        "c7ep_max_cut_ge_mem",
        "c7ep_max_cut_le_of_all",
        "c7ep_symmetrization_palindrome_collision",
        "c7ep_commutator_symmetrization_rank_drop",
        "c7ep_symmetrization_frob_deficit",
        "c7ep_symmetrization_frob_le",
    ],
    "BilevelCdcl": [
        "c7bl_learned_db_preserves_verify",
        "c7bl_clause_deletion_preserves_verify",
        "c7bl_clause_deletion_equisatisfiable",
        "c7bl_filter_deletion_equisatisfiable",
        "c7bl_restart_preserves_equisatisfiability",
        "c7bl_restart_idempotent_and_monotone",
        "c7bl_unit_clause_forces_lit",
        "c7bl_unit_simplify_preserves_verify",
        "c7bl_unit_propagation_equisatisfiable",
        "c7bl_subsumption_elimination_sound",
        "c7bl_tautology_elimination_sound",
        "c7bl_vivification_strengthen_sound",
        "c7bl_resolution_resolvent_sound",
        "c7bl_uip_chain_entailed",
        "c7bl_symmetry_preserves_satisfiable",
        "c7bl_xor_list_append_and_double_zero",
        "c7bl_xor_gaussian_pivot_sound",
        "c7bl_bilevel_keep_or_revert_monotone",
        "c7bl_selection_optimism_gap_and_regret",
        "c7bl_elo_tournament_dominance_and_conservation",
    ],
    "QacLocalization": [
        "c7qac_parity_iff_weight_odd",
        "c7qac_tc0_depth2_parity_exact",
        "c7qac_majority_monotone",
        "c7qac_majority_odd_self_dual",
        "c7qac_fanout_involution",
        "c7qac_fanout_cat_creation",
        "c7qac_fanout_phase_parity_duality",
        "c7qac_fanout_hadamard_control_sum",
        "c7qac_bounded_fanout_cat_obstruction",
        "c7qac_hamming_triangle",
        "c7qac_antipodal_balls_disjoint",
        "c7qac_lightcone_size_le_pow",
        "c7qac_lightcone_parity_impossibility",
        "c7qac_lightcone_antipodal_blindness",
        "c7qac_rr_natural_proofs_barrier",
        "c7qac_rr_barrier_class_monotonicity",
    ],
}


def test_campaign7_summary_and_wave_artifacts() -> None:
    data_dir = REPO_ROOT / "data" / "campaign_7_frontier"
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["campaign"] == 7
    assert summary["date"] == "2026-12-25"
    assert summary["id_range"] == "H-503..H-552"
    assert summary["total_experiments"] == 50
    assert summary["total_elapsed_s"] > 0
    assert summary["verdict_counts"] == {
        "confirmed": 30,
        "surprising_twist": 10,
        "refuted": 9,
        "partial": 1,
    }
    assert set(summary["waves"].keys()) == {"47", "48", "49", "50", "51"}

    expected_frontiers = {
        47: "F1-karchmer-wigderson",
        48: "F2-fine-grained-seth-ov",
        49: "F3-raz-euclidean-price-deep",
        50: "F5-bilevel-sat-mechanism-evolution",
        51: "F4-qac0-vs-qacf0-boundary",
    }
    valid_verdicts = {"confirmed", "surprising_twist", "partial", "refuted"}
    by_id: dict[str, dict] = {}
    ordered_ids: list[str] = []

    for wave_num in [47, 48, 49, 50, 51]:
        wpath = data_dir / f"wave_{wave_num}.json"
        payload = json.loads(wpath.read_text(encoding="utf-8"))
        assert payload["wave"] == wave_num
        assert payload["frontier_id"] == expected_frontiers[wave_num]
        assert payload["count"] == 10
        assert len(payload["hypotheses"]) == 10
        for h in payload["hypotheses"]:
            assert h["wave"] == wave_num
            assert h["status"] in valid_verdicts
            ordered_ids.append(h["id"])
            by_id[h["id"]] = h

    assert ordered_ids == [f"H-{i}" for i in range(503, 553)]

    # Spot-check honest non-confirmed & headline verified metrics across all 5 waves
    for refuted_id in ["H-504", "H-508", "H-510", "H-517", "H-522", "H-529", "H-538", "H-548", "H-551"]:
        assert by_id[refuted_id]["status"] == "refuted"
    assert by_id["H-513"]["status"] == "partial"
    assert by_id["H-533"]["status"] == "confirmed"
    assert by_id["H-533"]["metrics"]["total_checks"] == 300
    assert by_id["H-533"]["metrics"]["mismatches"] == 0
    assert by_id["H-541"]["metrics"]["public_theorem_count"] == 20
    assert by_id["H-552"]["metrics"]["rr_escaping_predicates"] == 0


def test_campaign7_lean_registry_tcb_and_zero_collisions() -> None:
    lean_dir = REPO_ROOT / "lean"
    lakefile = (lean_dir / "lakefile.lean").read_text(encoding="utf-8")
    assert "autoImplicit, false" in lakefile
    assert "relaxedAutoImplicit, false" in lakefile

    roots = re.findall(r"`(PnpLab\.[A-Za-z0-9_]+)", lakefile)
    assert len(roots) >= 35
    assert roots[-1] == "PnpLab.Audit"
    for mod in CAMPAIGN7_LEAN_THEOREMS:
        assert f"PnpLab.{mod}" in roots

    audit_text = (lean_dir / "PnpLab" / "Audit.lean").read_text(encoding="utf-8")
    imports = re.findall(r"^import\s+(PnpLab\.[A-Za-z0-9_]+)", audit_text, flags=re.MULTILINE)
    assert len(imports) >= 34
    for mod in CAMPAIGN7_LEAN_THEOREMS:
        assert f"PnpLab.{mod}" in imports

    audited = re.findall(r"^#print axioms\s+(PnpLab\.[A-Za-z0-9_.']+)", audit_text, flags=re.MULTILINE)
    assert len(audited) >= 565
    assert len(audited) == len(set(audited)), "Duplicate #print axioms entries in Audit.lean"
    audited_set = set(audited)
    total_c7 = 0
    for mod, thms in CAMPAIGN7_LEAN_THEOREMS.items():
        total_c7 += len(thms)
        for thm in thms:
            assert f"PnpLab.{thm}" in audited_set, f"Missing #print axioms for PnpLab.{thm}"
    assert total_c7 == 92

    # Frozen Basic.lean SHA-256
    basic_sha = hashlib.sha256((lean_dir / "PnpLab" / "Basic.lean").read_bytes()).hexdigest()
    assert basic_sha == BASIC_LEAN_SHA256

    # Static TCB scan + zero #print axioms in proof modules + zero cross-file collisions
    decl_re = re.compile(
        r"^(?:@\[[^\]]+\]\s*)*(?:noncomputable\s+)?(?:theorem|lemma|def|abbrev|structure|inductive|class)\s+([A-Za-z_][A-Za-z0-9_']*)",
        flags=re.MULTILINE,
    )
    seen_symbols: dict[str, str] = {}
    for lean_file in sorted((lean_dir / "PnpLab").glob("*.lean")):
        if lean_file.name == "Audit.lean":
            continue
        raw = lean_file.read_text(encoding="utf-8")
        cleaned = agent_gate.strip_lean_comments(raw)
        if lean_file.stem in CAMPAIGN7_LEAN_THEOREMS:
            assert agent_gate.scan_lean_source(raw, lean_file.name) == []
            assert "#print axioms" not in cleaned
        file_syms: set[str] = set()
        for m in decl_re.finditer(cleaned):
            line_start = cleaned.rfind("\n", 0, m.start()) + 1
            prefix = cleaned[line_start : m.start()]
            if "private " in prefix:
                continue
            file_syms.add(m.group(1))
        for sym in file_syms:
            assert sym not in seen_symbols, f"Cross-file Lean symbol collision: {sym} in {seen_symbols[sym]} and {lean_file.name}"
            seen_symbols[sym] = lean_file.name


def test_campaign7_ledger_wiki_and_kg_v18_synced() -> None:
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    ledger = yaml.load((REPO_ROOT / "wiki/research/hypothesis_ledger.yaml").read_text(encoding="utf-8"), Loader=loader)
    kg = yaml.load((REPO_ROOT / "wiki/graph/knowledge_graph.yaml").read_text(encoding="utf-8"), Loader=loader)

    assert ledger["version"] >= 17
    assert len(ledger["hypotheses"]) >= 552
    ledger_by_id = {h["id"]: h for h in ledger["hypotheses"]}
    node_ids = {n["id"] for n in kg["nodes"]}

    for idx in range(503, 553):
        hid = f"H-{idx}"
        assert hid in ledger_by_id, f"Missing {hid} in hypothesis_ledger.yaml"
        for rn in ledger_by_id[hid].get("revisited_nodes", []):
            assert rn in node_ids, f"Invalid revisited_node {rn} in {hid}"

    assert kg["version"] >= 18
    assert len(kg["nodes"]) >= 84
    assert len(kg["edges"]) >= 153

    nodes_by_id = {n["id"]: n for n in kg["nodes"]}
    c7_node_ids = [
        "c7-karchmer-wigderson-msp",
        "c7-fine-grained-seth-planted-kx",
        "c7-raz-euclidean-price-deep",
        "c7-bilevel-cdcl-mechanism-evol",
        "c7-qac0-qacf0-natural-proofs",
    ]
    c6_node_ids = [
        "c6-dec2026-noncomm-circuits",
        "c6-dec2026-qac0-binary3sat",
        "c6-bilevel-autoresearch-protocol",
    ]
    required_visual = {"id", "label", "area", "kind", "depth", "summary", "key_takeaway", "wiki_page", "code_ref", "x", "y"}
    for nid in c7_node_ids + c6_node_ids:
        assert nid in nodes_by_id
        missing = required_visual - set(nodes_by_id[nid].keys())
        assert not missing, f"Node {nid} missing visual keys: {missing}"
        assert 0.0 <= float(nodes_by_id[nid]["x"]) <= 1.0
        assert 0.0 <= float(nodes_by_id[nid]["y"]) <= 1.0

    # Zero isolated nodes
    connected: set[str] = set()
    for e in kg["edges"]:
        connected.add(e["from"])
        connected.add(e["to"])
    assert node_ids == connected, f"Isolated KG nodes: {node_ids - connected}"

    edges_by_id = {e["id"]: e for e in kg["edges"]}
    kw_edge = edges_by_id["q-c6-open-karchmer-wigderson"]
    assert "0.9325" not in kw_edge["answer_summary"]
    assert "0.94" in kw_edge["answer_summary"]
    assert kw_edge["status"] == "answered"
    assert edges_by_id["q-c6-open-fine-grained-seth"]["status"] == "answered"

    c8_open_edges = [
        e for e in kg["edges"] if e.get("discovered_in") == "campaign-7" and e.get("status") == "open"
    ]
    assert len(c8_open_edges) >= 1

    c7_wiki = REPO_ROOT / "wiki/research/campaign7-five-frontiers-2026.md"
    assert c7_wiki.exists()
    assert "research/campaign7-five-frontiers-2026.md" in (REPO_ROOT / "wiki/index.md").read_text(encoding="utf-8")


def test_campaign7_dashboard_html_js_syntax_and_normalization() -> None:
    html_path = REPO_ROOT / "dashboard/knowledge_graph.html"
    html = html_path.read_text(encoding="utf-8")
    kg = yaml.safe_load((REPO_ROOT / "wiki/graph/knowledge_graph.yaml").read_text(encoding="utf-8"))
    ledger = yaml.safe_load((REPO_ROOT / "wiki/research/hypothesis_ledger.yaml").read_text(encoding="utf-8"))
    kg_ver = int(kg["version"])
    total_hyps = len(ledger["hypotheses"])

    assert "// BEGIN_INITIAL_NODES" in html and "// END_INITIAL_NODES" in html
    assert "// BEGIN_INITIAL_EDGES" in html and "// END_INITIAL_EDGES" in html
    assert kg_ver >= 18
    assert total_hyps >= 552
    assert f"Inquiry Knowledge Graph v{kg_ver}" in html
    m_banner = re.search(
        r"(\d+) Exported \(([\d,]+) Total\) Lean 4\.14\.0 Theorems · (\d+) Hypotheses",
        html,
    )
    assert m_banner is not None, "Missing Lean 4.14.0 theorem/hypothesis banner in dashboard HTML"
    assert int(m_banner.group(1)) >= 565
    assert int(m_banner.group(2).replace(",", "")) >= 1286
    assert int(m_banner.group(3)) == total_hyps
    assert "457 Exported" not in html
    assert "cs04-sharp-3sat-tensors" in html
    assert "\n]; primal-dual SoS" not in html
    assert "\n]; sparse Lanczos" not in html

    node_bin = shutil.which("node")
    assert node_bin is not None, "node executable is required to verify dashboard JS syntax"
    js_check = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const m = html.match(/<script>([\s\S]*?)<\/script>/);
if (!m) throw new Error("Missing <script>");
const src = m[1];
new Function(src);

const els = {};
function mk(id, v = "all") {
  return { id, value: v, textContent: "", innerHTML: "", classList: { toggle() {} } };
}
["filter-area","filter-status","search-input","graph-stats","graph-svg","inspector-content","composer-panel","new-from","yaml-output"].forEach(k => els[k] = mk(k, k.startsWith("filter") ? "all" : ""));
const doc = { documentElement: {}, getElementById: id => els[id] || mk(id) };
const win = { addEventListener() {} };
const gcs = () => ({ getPropertyValue: () => "" });

const state = new Function("document","window","getComputedStyle", src + "\nreturn { nodes, edges, resetAll, renderAll };")(doc, win, gcs);
if (state.nodes.length < 84) throw new Error("Too few nodes: " + state.nodes.length);
if (state.edges.length < 153) throw new Error("Too few edges: " + state.edges.length);
for (const n of state.nodes) {
  if (!Number.isFinite(n.x) || !Number.isFinite(n.y) || n.x <= 1 || n.y <= 1) {
    throw new Error("Unnormalized coords on " + n.id);
  }
  if (!n.label || !n.takeaway || !n.wiki) throw new Error("Missing normalized field on " + n.id);
}
for (const e of state.edges) {
  if (typeof e.question !== "string" || typeof e.answer !== "string") throw new Error("Bad edge " + e.id);
}
state.nodes[0].x = 888; state.nodes[0].y = 666;
state.resetAll();
if (state.nodes[0].x <= 1 || state.nodes[0].y <= 1) throw new Error("resetAll collapsed coords");
console.log("OK");
"""
    proc = subprocess.run(
        [node_bin, "-e", js_check, str(html_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Dashboard JS validation failed:\n{proc.stderr}\n{proc.stdout}"
    assert "OK" in proc.stdout


def test_sync_kg_html_resilient_against_bracket_semicolon_and_banner_clobber(
    tmp_path: Path, monkeypatch
) -> None:
    tmp_html = tmp_path / "knowledge_graph.html"
    orig_html = (REPO_ROOT / "dashboard/knowledge_graph.html").read_text(encoding="utf-8")
    m_orig = re.search(
        r"(\d+ Exported \([\d,]+ Total\) Lean 4\.14\.0 Theorems)",
        orig_html,
    )
    assert m_orig is not None
    lean_banner_prefix = m_orig.group(1)
    tmp_html.write_text(orig_html, encoding="utf-8")
    monkeypatch.setattr(pipe, "KG_HTML_PATH", tmp_html)

    tricky_kg = {
        "version": 19,
        "nodes": [
            {
                "id": "node-a",
                "label": "Tricky Node A",
                "area": "p-vs-np",
                "kind": "mechanism",
                "depth": "deep",
                "summary": r"Contains [4,20,88,376]; and \Omega plus </script> safely.",
                "key_takeaway": "Survives sync_kg_html.",
                "wiki_page": "wiki/index.md",
                "revisited_on": "2026-12-25",
                "revisit_notes": "Revisited note [1,2]; ok.",
                "x": 0.4,
                "y": 0.5,
            }
        ],
        "edges": [
            {
                "id": "edge-a",
                "from": "node-a",
                "to": "node-a",
                "question": "Does sync_kg_html survive [4,20,88,376];?",
                "answer_summary": r"Yes, including \Omega and [4,20,88,376];!",
                "status": "answered",
            }
        ],
    }

    pipe.sync_kg_html(tricky_kg, total_hypotheses=562)
    out = tmp_html.read_text(encoding="utf-8")

    # Banner Lean counts preserved (NOT clobbered to 457 Exported) and hypotheses bumped to 562
    assert f"{lean_banner_prefix} · 562 Hypotheses" in out
    assert "457 Exported" not in out
    assert "Inquiry Knowledge Graph v19" in out
    assert "All Questions (1)" in out
    assert "↺ Revisited Nodes Only (1)" in out

    # Re-run a second time to prove idempotence even with `[4,20,88,376];` already embedded!
    pipe.sync_kg_html(tricky_kg, total_hypotheses=572)
    out2 = tmp_html.read_text(encoding="utf-8")
    assert f"{lean_banner_prefix} · 572 Hypotheses" in out2

    node_bin = shutil.which("node")
    assert node_bin is not None
    proc = subprocess.run(
        [
            node_bin,
            "-e",
            'const fs=require("fs"); const h=fs.readFileSync(process.argv[1],"utf8"); const s=h.match(/<script>([\\s\\S]*?)<\\/script>/)[1]; new Function(s);',
            str(tmp_html),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Post-sync JS syntax error:\n{proc.stderr}"
