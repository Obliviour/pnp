"""Tier 2 — Boundary, Negative, Immutability & Corner-Case Contracts.

Enforces frozen file hashes, append-only raw manifest preservation, Lean prefix
& cross-file collision boundaries, constructive zero-Classical.choice purity
(static + live Audit.lean), scoped KG node validation for H-503..H-552,
scientific honesty boundaries, HTML JS syntax validity, SAT3 verifier negative
witnesses, deterministic wave reproducibility, log header strictness, and
KG v18 visual schema / reconciliation boundaries.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Set

import pytest

from . import conftest as c7


# ---------------------------------------------------------------------------
# 1. Frozen File Immutability Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,path,expected_sha",
    [
        ("Basic.lean", c7.BASIC_LEAN_PATH, c7.FROZEN_BASIC_LEAN_SHA256),
        ("sat3/verifier.py", c7.VERIFIER_PY_PATH, c7.FROZEN_VERIFIER_SHA256),
        ("raw/handoff_google_doc.md", c7.RAW_HANDOFF_DOC, c7.FROZEN_HANDOFF_DOC_SHA256),
    ],
    ids=["Basic.lean", "verifier.py", "handoff_google_doc.md"],
)
def test_tier2_frozen_files_sha256_unchanged(
    label: str, path: Path, expected_sha: str
) -> None:
    """Frozen baseline files MUST match their exact baseline SHA-256 digests."""
    assert path.exists(), f"Frozen file missing: {path}"
    actual = c7.sha256_file(path)
    assert actual == expected_sha, (
        f"Frozen file {label} was modified! expected={expected_sha}, actual={actual}"
    )


# ---------------------------------------------------------------------------
# 2. Raw Sources Manifest Append-Only Boundary
# ---------------------------------------------------------------------------


def test_tier2_raw_manifest_append_only_boundary() -> None:
    """sources[:70] preserves exact baseline IDs in order; appended entries
    sources[70:] are valid external_reference records with unique IDs."""
    manifest = c7.load_yaml(c7.RAW_MANIFEST_PATH)
    sources = manifest.get("sources", [])
    assert isinstance(sources, list) and len(sources) > 70, (
        f"Expected > 70 raw sources after Campaign 7 append, got {len(sources)}"
    )

    first_70_ids = tuple(item.get("id") for item in sources[:70])
    assert first_70_ids == c7.BASELINE_70_SOURCE_IDS, (
        "Baseline 70 entries in raw/sources_manifest.yaml were reordered, "
        "renamed, or deleted!"
    )

    all_ids = [item.get("id") for item in sources]
    assert len(all_ids) == len(set(all_ids)), "Duplicate source IDs in raw/sources_manifest.yaml"

    for entry in sources[70:]:
        sid = entry.get("id")
        assert isinstance(sid, str) and sid.strip(), f"Appended entry missing id: {entry}"
        assert entry.get("kind") == "external_reference", (
            f"Appended source {sid!r} must have kind='external_reference', "
            f"got {entry.get('kind')!r}"
        )
        assert entry.get("status") == "ingested", (
            f"Appended source {sid!r} must have status='ingested', "
            f"got {entry.get('status')!r}"
        )
        for req_field in ("title", "published", "ingested_on"):
            val = entry.get(req_field)
            assert val is not None and str(val).strip(), (
                f"Appended source {sid!r} missing non-empty {req_field!r}"
            )
        has_url_or_venue = bool(str(entry.get("url") or "").strip()) or bool(
            str(entry.get("venue") or "").strip()
        )
        assert has_url_or_venue, (
            f"Appended source {sid!r} must specify non-empty `url` or `venue`"
        )


# ---------------------------------------------------------------------------
# 3. Lean Prefix, Zero-Collision, Static Constructive Purity & Live Audit Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec", c7.WAVE_SPECS, ids=[f"prefix_{s['lean_module']}" for s in c7.WAVE_SPECS]
)
def test_tier2_lean_mandatory_unique_prefixes(spec: Dict[str, Any]) -> None:
    """Every non-private top-level declaration in each Campaign 7 Lean module
    MUST start with its assigned unique module prefix."""
    lean_path = c7.REPO_ROOT / spec["lean_rel"]
    source = lean_path.read_text(encoding="utf-8")
    decls = c7.extract_lean_public_declarations(source)
    assert len(decls) >= 10, f"{spec['lean_rel']} has too few public declarations: {len(decls)}"

    prefixes: tuple[str, ...] = spec["lean_prefixes"]
    bad = [
        f"{kind} {name}"
        for kind, name in decls
        if not name.startswith(prefixes)
    ]
    assert not bad, (
        f"{spec['lean_rel']} has non-private declarations without mandatory prefix "
        f"{prefixes}: {bad}"
    )


def test_tier2_lean_zero_cross_file_symbol_collisions() -> None:
    """Zero cross-file Lean symbol collisions across ALL lean/PnpLab/*.lean files:
    (a) strict pairwise zero public symbol collisions across ALL files (comment-stripped,
        dotted-name aware), and
    (b) zero collisions between ANY Campaign 7 Lean file and ANY baseline Lean file using
        BOTH raw wave38 regex AND comment-stripped all-symbol regex (incl. @[...] private)."""
    lean_files = sorted(c7.LEAN_SRC_DIR.glob("*.lean"))
    assert len(lean_files) >= 35, f"Expected >= 35 Lean files, found {len(lean_files)}"

    # (a) Public declarations across all files (comment-stripped, dotted-name aware)
    public_owners: Dict[str, List[str]] = {}
    for lf in lean_files:
        if lf.name == "Audit.lean":
            continue
        for name in c7.extract_lean_public_symbols(lf.read_text(encoding="utf-8")):
            public_owners.setdefault(name, []).append(lf.name)

    public_collisions = {
        sym: owners for sym, owners in public_owners.items() if len(owners) > 1
    }
    assert not public_collisions, (
        f"Cross-file public Lean symbol collisions found: {public_collisions}"
    )

    # (b) Zero collisions between ANY Campaign 7 file and ANY non-Campaign-7 (baseline) file
    c7_set = set(c7.C7_LEAN_FILES)
    raw_owners: Dict[str, List[str]] = {}
    stripped_owners: Dict[str, List[str]] = {}
    for lf in lean_files:
        if lf.name == "Audit.lean":
            continue
        src = lf.read_text(encoding="utf-8")
        for sym in c7.extract_lean_wave38_all_symbols(src):
            raw_owners.setdefault(sym, []).append(lf.name)
        for sym in c7.extract_lean_all_symbols_comment_stripped(src):
            stripped_owners.setdefault(sym, []).append(lf.name)

    c7_baseline_raw_collisions = {
        sym: owners
        for sym, owners in raw_owners.items()
        if (set(owners) & c7_set) and (set(owners) - c7_set)
    }
    assert not c7_baseline_raw_collisions, (
        f"wave38-compatible (incl. private) collisions between Campaign 7 and baseline Lean files: "
        f"{c7_baseline_raw_collisions}"
    )

    c7_baseline_stripped_collisions = {
        sym: owners
        for sym, owners in stripped_owners.items()
        if (set(owners) & c7_set) and (set(owners) - c7_set)
    }
    assert not c7_baseline_stripped_collisions, (
        f"All-symbol (incl. @[...] private/dotted) collisions between Campaign 7 and baseline "
        f"Lean files: {c7_baseline_stripped_collisions}"
    )


def test_tier2_lean_static_constructive_purity_and_lakefile_options() -> None:
    """Zero Classical.choice, zero `open Classical`, zero trivial `: True`
    conclusions, zero vacuous `(h : False)` hypotheses in all 5 Campaign 7 Lean
    modules, and lakefile.lean preserves autoImplicit & relaxedAutoImplicit false."""
    lake_text = c7.LAKEFILE_PATH.read_text(encoding="utf-8")
    assert "`autoImplicit, false" in lake_text, "lakefile.lean missing autoImplicit := false"
    assert "`relaxedAutoImplicit, false" in lake_text, (
        "lakefile.lean missing relaxedAutoImplicit := false"
    )

    gate = c7.load_agent_gate()
    for spec in c7.WAVE_SPECS:
        lean_path = c7.REPO_ROOT / spec["lean_rel"]
        source = lean_path.read_text(encoding="utf-8")
        cleaned = gate.strip_lean_comments(source)

        assert "Classical.choice" not in cleaned, (
            f"{spec['lean_rel']} references forbidden Classical.choice"
        )
        assert not re.search(r"\bopen\s+Classical\b", cleaned), (
            f"{spec['lean_rel']} contains forbidden `open Classical`"
        )

        headers = c7.extract_lean_theorem_headers(source)
        assert len(headers) >= 10, (
            f"{spec['lean_rel']} expected >= 10 theorem headers, found {len(headers)}"
        )
        for thm_name, sig in headers:
            sig_stripped = sig.strip()
            assert not re.search(r"(?:[:→]|->)\s*\bTrue\s*$", sig_stripped), (
                f"{spec['lean_rel']}:{thm_name} has trivial `True` conclusion"
            )
            assert not re.search(
                r"[\(\{]\s*[A-Za-z0-9_']+(?:[ \t]+[A-Za-z0-9_']+)*\s*:\s*False\s*[\)\}]",
                sig,
            ), f"{spec['lean_rel']}:{thm_name} has vacuous `(h : False)` / `{{h : False}}` hypothesis"
            assert not c7.has_vacuous_false_arrow(sig), (
                f"{spec['lean_rel']}:{thm_name} has vacuous `False → ...` hypothesis"
            )


def test_tier2_lean_live_audit_constructive_zero_warnings() -> None:
    """Live `lake env lean -DautoImplicit=false -DrelaxedAutoImplicit=false PnpLab/Audit.lean`
    exits 0 with zero warnings, >= 523 audited theorems, and ZERO forbidden axioms
    (Classical.choice, sorryAx, Lean.ofReduceBool, Lean.trustCompiler)."""
    rc, combined, axioms_map, warnings = c7.run_live_lean_audit()
    assert rc == 0, f"Live Audit.lean failed (rc={rc}):\n{combined[-2000:]}"
    assert warnings == [], f"Compiler warnings in Audit.lean:\n" + "\n".join(warnings[:20])
    assert len(axioms_map) >= 523, (
        f"Expected >= 523 audited theorems in live Audit.lean output, got {len(axioms_map)}"
    )

    violations: List[str] = []
    for thm, axioms in sorted(axioms_map.items()):
        forbidden = axioms & c7.FORBIDDEN_LIVE_AXIOMS
        disallowed = axioms - c7.CONSTRUCTIVE_ALLOWED_AXIOMS
        if forbidden or disallowed:
            violations.append(f"{thm}: {sorted(axioms)}")
    assert not violations, (
        f"Non-constructive or forbidden axioms detected in Audit.lean "
        f"({len(violations)} theorems): {violations[:15]}"
    )


# ---------------------------------------------------------------------------
# 4. Scoped KG Node IDs, Verdict/Domain Enums & Scientific Honesty Boundaries
# ---------------------------------------------------------------------------


def test_tier2_c7_revisited_nodes_valid_in_kg_v18() -> None:
    """ALL 50 Campaign 7 hypotheses (H-503..H-552) in BOTH wave JSONs and
    hypothesis_ledger.yaml reference ONLY valid node IDs in knowledge_graph.yaml v18."""
    kg = c7.load_yaml(c7.KG_YAML_PATH)
    valid_kg_ids: Set[str] = {n["id"] for n in kg["nodes"]}

    # Check wave JSONs
    bad_wave_refs: List[str] = []
    for spec in c7.WAVE_SPECS:
        wdata = c7.load_json(c7.REPO_ROOT / spec["json_rel"])
        for rec in wdata["hypotheses"]:
            for nid in rec["revisited_nodes"]:
                if nid not in valid_kg_ids:
                    bad_wave_refs.append(f"{rec['id']} (wave {spec['wave']}): {nid!r}")
    assert not bad_wave_refs, (
        f"Invalid KG node IDs in Campaign 7 wave JSONs: {bad_wave_refs}"
    )

    # Check ledger entries scoped strictly to H-503..H-552
    ledger = c7.load_yaml(c7.LEDGER_PATH)
    c7_id_set = set(c7.C7_HYPOTHESIS_IDS)
    c7_ledger_entries = [e for e in ledger["hypotheses"] if e.get("id") in c7_id_set]
    assert len(c7_ledger_entries) == 50, (
        f"Expected 50 Campaign 7 entries in ledger, found {len(c7_ledger_entries)}"
    )
    bad_ledger_refs: List[str] = []
    for entry in c7_ledger_entries:
        revisited = entry.get("revisited_nodes", [])
        assert isinstance(revisited, list) and len(revisited) >= 1, (
            f"Ledger entry {entry['id']} must have non-empty revisited_nodes"
        )
        for nid in revisited:
            if nid not in valid_kg_ids:
                bad_ledger_refs.append(f"{entry['id']} (ledger): {nid!r}")
    assert not bad_ledger_refs, (
        f"Invalid KG node IDs in Campaign 7 ledger entries: {bad_ledger_refs}"
    )


def test_tier2_scientific_honesty_finite_metrics_and_no_duplicates() -> None:
    """Across all 50 Campaign 7 hypotheses: zero duplicate IDs, valid enums,
    all nested numeric metrics finite, non-empty oracle & outcome_summary, and
    zero placeholder strings."""
    seen_ids: Set[str] = set()
    all_records: List[Dict[str, Any]] = []
    for spec in c7.WAVE_SPECS:
        wdata = c7.load_json(c7.REPO_ROOT / spec["json_rel"])
        for rec in wdata["hypotheses"]:
            hid = rec["id"]
            assert hid not in seen_ids, f"Duplicate Campaign 7 hypothesis ID: {hid}"
            seen_ids.add(hid)
            all_records.append(rec)

    assert len(all_records) == 50
    for rec in all_records:
        assert rec["status"] in c7.VALID_STATUSES
        assert rec["domain"] in c7.VALID_DOMAINS
        assert isinstance(rec["oracle"], str) and len(rec["oracle"].strip()) >= 8
        assert isinstance(rec["outcome_summary"], str) and len(rec["outcome_summary"].strip()) >= 12
        assert not c7.find_nonfinite_numbers(rec, rec["id"])
        assert not c7.find_placeholder_strings(rec, rec["id"])


# ---------------------------------------------------------------------------
# 5. HTML JS Syntax & Broken Baseline Supersession Boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,html_path",
    [
        ("dashboard/knowledge_graph.html", c7.DASHBOARD_HTML_PATH),
        ("mirror pnp_knowledge_graph.html", c7.ARTIFACT_MIRROR_HTML_PATH),
    ],
    ids=["dashboard_html", "mirror_html"],
)
def test_tier2_html_js_syntax_and_not_broken_baseline(
    label: str, html_path: Path
) -> None:
    """Both dashboard HTML and artifact mirror MUST pass `node --check` and
    MUST supersede the broken pre-M6 baseline hash."""
    assert html_path.exists(), f"Missing HTML file: {html_path}"
    digest = c7.sha256_file(html_path)
    assert digest != c7.BROKEN_BASELINE_HTML_SHA256, (
        f"{label} still matches the broken pre-M6 baseline SHA-256!"
    )
    ok, msg = c7.check_html_js_syntax(html_path)
    assert ok, msg


# ---------------------------------------------------------------------------
# 6. SAT3 Verifier Negative & Boundary Semantics (Invariant #1)
# ---------------------------------------------------------------------------


def test_tier2_sat3_verify_solution_negative_and_boundary_cases() -> None:
    """Verify exact frozen verifier.py contract on empty, None, empty-clause,
    tampered-complete, and valid satisfying witnesses."""
    from pnp_lab.case_studies.sat3.generator import generate_random_3sat
    from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
    from pnp_lab.case_studies.sat3.verifier import verify_solution

    clauses = [(1, -2, 3), (-1, 2, -3)]

    # Empty witness on non-empty CNF raises KeyError
    with pytest.raises(KeyError):
        verify_solution(clauses, {})

    # None witness on non-empty CNF raises TypeError
    with pytest.raises(TypeError):
        verify_solution(clauses, None)  # type: ignore[arg-type]

    # Empty clause is always unsatisfiable -> False
    assert verify_solution([()], {1: True}) is False

    # Complete witness forcing every literal in clause 0 to False -> False
    falsifying_witness = {1: False, 2: True, 3: False}
    assert verify_solution(clauses, falsifying_witness) is False

    # Genuine satisfying witness from solve_backtracking -> True, tampered -> False
    sat_clauses = generate_random_3sat(n_vars=8, ratio=2.5, seed=7)
    sol, _ = solve_backtracking(sat_clauses, 8)
    assert sol is not None, "Expected satisfiable under-constrained 3-SAT instance"
    assert verify_solution(sat_clauses, sol) is True

    # Tamper a complete witness to falsify clause 0 completely
    tampered = dict(sol)
    for lit in sat_clauses[0]:
        tampered[abs(lit)] = lit < 0
    assert verify_solution(sat_clauses, tampered) is False


# ---------------------------------------------------------------------------
# 7. Deterministic Reproducibility & Zero-Stray-File Boundary for Each Wave
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec", c7.WAVE_SPECS, ids=[f"determinism_w{s['wave']}" for s in c7.WAVE_SPECS]
)
def test_tier2_wave_deterministic_reproducibility_and_none_output(
    spec: Dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated `run_wave` calls yield bit-identical semantic payloads modulo
    `elapsed_ms`, and `run_wave(output_path=None)` creates zero stray files."""
    mod = c7.load_wave_module(spec["wave"])

    out1 = tmp_path / "run1" / f"wave_{spec['wave']}.json"
    out2 = tmp_path / "run2" / f"wave_{spec['wave']}.json"
    p1 = mod.run_wave(output_path=out1)
    p2 = mod.run_wave(output_path=out2)

    assert out1.exists() and out2.exists()
    assert c7.strip_volatile_timing(p1) == c7.strip_volatile_timing(p2), (
        f"Wave {spec['wave']} run_wave is non-deterministic across repeated runs!"
    )

    # Verify output_path=None creates no stray files in CWD or data/campaign_7_frontier/
    scratch_cwd = tmp_path / "none_cwd"
    scratch_cwd.mkdir()
    c7_before = {
        p.name: p.read_bytes()
        for p in c7.DATA_C7_DIR.glob("*")
        if p.is_file()
    } if c7.DATA_C7_DIR.exists() else {}

    monkeypatch.chdir(scratch_cwd)
    p_none = mod.run_wave(output_path=None)

    assert list(scratch_cwd.iterdir()) == [], (
        f"Wave {spec['wave']} run_wave(None) created stray files in CWD: "
        f"{list(scratch_cwd.iterdir())}"
    )
    c7_after = {
        p.name: p.read_bytes()
        for p in c7.DATA_C7_DIR.glob("*")
        if p.is_file()
    } if c7.DATA_C7_DIR.exists() else {}
    assert c7_after == c7_before, (
        f"Wave {spec['wave']} run_wave(None) mutated data/campaign_7_frontier/"
    )
    assert c7.strip_volatile_timing(p_none) == c7.strip_volatile_timing(p1)


# ---------------------------------------------------------------------------
# 8. Wiki Log Header Strictness & KG v18 Schema / Reconciliation Boundaries
# ---------------------------------------------------------------------------


def test_tier2_wiki_log_strict_header_boundary() -> None:
    """Every `## ` line in wiki/log.md MUST match LOG_HEADER_RE (zero stray
    subheaders) and total log_entries >= 27."""
    lines = c7.WIKI_LOG_PATH.read_text(encoding="utf-8").splitlines()
    h2_lines = [(idx + 1, line) for idx, line in enumerate(lines) if line.startswith("## ")]
    bad_headers = [
        f"line {lineno}: {line!r}"
        for lineno, line in h2_lines
        if not c7.LOG_HEADER_RE.match(line)
    ]
    assert not bad_headers, (
        f"wiki/log.md contains invalid `## ` headers violating LOG_HEADER_RE: {bad_headers}"
    )
    assert len(h2_lines) >= 27, (
        f"Expected >= 27 log entries in wiki/log.md after Campaign 7, got {len(h2_lines)}"
    )


def test_tier2_kg_v18_visual_schema_c6_backfill_reconciliation_and_new_open_edge() -> None:
    """KG v18 boundary checks:
    - Zero stale '0.9325' anywhere in knowledge_graph.yaml;
    - All 3 C6 nodes backfilled with full 10-field visual schema;
    - Every node in KG v18 has full visual schema with finite x, y in [0.0, 1.0];
    - >= 1 NEW status='open' edge beyond the 11 baseline open edges."""
    raw_text = c7.KG_YAML_PATH.read_text(encoding="utf-8")
    assert "0.9325" not in raw_text, (
        "Stale score '0.9325' still appears in wiki/graph/knowledge_graph.yaml "
        "(must be reconciled to 0.94 matching H-502)"
    )

    kg = c7.load_yaml(c7.KG_YAML_PATH)
    nodes_by_id = {n["id"]: n for n in kg["nodes"]}

    # Explicit C6 backfill check
    for c6_id in c7.C6_BACKFILL_NODE_IDS:
        assert c6_id in nodes_by_id, f"Missing baseline C6 node: {c6_id}"
        node = nodes_by_id[c6_id]
        missing = [k for k in c7.REQUIRED_KG_VISUAL_KEYS if k not in node or node[k] in (None, "")]
        assert not missing, f"C6 node {c6_id!r} still missing visual fields: {missing}"

    # Full visual schema & finite bounded [0.0, 1.0] coordinates on EVERY node
    for node in kg["nodes"]:
        nid = node.get("id")
        for key in c7.REQUIRED_KG_VISUAL_KEYS:
            assert key in node and node[key] not in (None, ""), (
                f"KG node {nid!r} missing required visual field {key!r}"
            )
        for coord in ("x", "y"):
            val = node[coord]
            assert isinstance(val, (int, float)) and not isinstance(val, bool), (
                f"KG node {nid!r}.{coord} must be numeric, got {val!r}"
            )
            assert math.isfinite(val) and 0.0 <= float(val) <= 1.0, (
                f"KG node {nid!r}.{coord}={val!r} outside YAML normalized range [0.0, 1.0]"
            )

    # At least 1 NEW open edge beyond the 11 baseline open edges
    open_edge_ids = {
        e["id"] for e in kg["edges"] if e.get("status") == "open"
    }
    new_open_edges = open_edge_ids - c7.BASELINE_11_OPEN_EDGE_IDS
    assert len(new_open_edges) >= 1, (
        f"Expected >= 1 NEW Campaign 8 status='open' edge beyond baseline 11; "
        f"current open edges: {sorted(open_edge_ids)}"
    )
