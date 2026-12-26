"""Tier 4 — Real-World End-to-End Application Scenarios & Live Workloads.

Exercises full live end-to-end workflows with strict zero-repo-clobber guarantees:
1. Live deterministic per-wave execution (`wave47`..`wave51`) into `tmp_path`,
   comparing semantic output against committed wave JSONs modulo `elapsed_ms`.
2. Live full CLI execution of `scripts/run_campaign7_frontier.py` with atomic
   byte-snapshot backup & restore in `try/finally`.
3. Live `scripts/wiki_lint.py` CLI verification (`errors=0`, updated stats).
4. Live 50-seed CDCL cross-solver parity (`n=4..14`, densities 3.5/4.26/5.0) &
   OOD workload (`generate_banded_3sat`, `reduce_3coloring_to_3sat`, `generate_php`,
   `generate_tseitin_cycle`) plus live execution of `tests/test_wave50_bilevel_cdcl_evolution.py`.
5. Live headless Node.js `vm.runInNewContext` rendering of BOTH
   `dashboard/knowledge_graph.html` AND artifact mirror `pnp_knowledge_graph.html`,
   exercising `renderAll()`, EVERY `focusNode(n.id)`, and EVERY `focusEdge(e.id)`.
6. Live non-destructive `scripts/daily_research_pipeline.py:sync_kg_html`
   regression test on temp copies with `[4,20,88,376];` stress payload.
7. Live full `scripts/agent_gate.py` 4/4 end-to-end pass.
"""

from __future__ import annotations

import inspect
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

from . import conftest as c7


# ---------------------------------------------------------------------------
# 1. Live Per-Wave Deterministic Execution & Committed-Artifact Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec", c7.WAVE_SPECS, ids=[f"live_wave{s['wave']}" for s in c7.WAVE_SPECS]
)
def test_tier4_live_wave_execution_matches_committed_json(
    spec: Dict[str, Any], tmp_path: Path
) -> None:
    """Run each wave's `run_wave` live into a nested `tmp_path` directory;
    verify automatic parent creation, < 30s wall-clock ceiling, valid JSON,
    and exact semantic equality with committed `data/campaign_7_frontier/wave_<W>.json`."""
    mod = c7.load_wave_module(spec["wave"])
    nested_out = tmp_path / "nested" / "sub" / f"wave_{spec['wave']}.json"
    assert not nested_out.parent.exists()

    t0 = time.perf_counter()
    live_payload = mod.run_wave(output_path=nested_out)
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 30.0, (
        f"Wave {spec['wave']} exceeded 30s E2E ceiling: {elapsed_s:.2f}s"
    )
    assert nested_out.exists(), (
        f"Wave {spec['wave']} run_wave did not create parent dirs / write {nested_out}"
    )

    disk_live = c7.load_json(nested_out)
    assert disk_live == live_payload, (
        f"Wave {spec['wave']} written JSON differs from returned payload"
    )

    committed = c7.load_json(c7.REPO_ROOT / spec["json_rel"])
    assert c7.strip_volatile_timing(live_payload) == c7.strip_volatile_timing(committed), (
        f"Wave {spec['wave']} live execution diverged from committed {spec['json_rel']} "
        f"(metrics must be deterministically reproducible, never fabricated)"
    )


# ---------------------------------------------------------------------------
# 2. Live Full CLI Runner Execution (Atomic Backup & Restore — Zero Clobber)
# ---------------------------------------------------------------------------


def test_tier4_live_campaign7_cli_runner_zero_clobber() -> None:
    """Execute `scripts/run_campaign7_frontier.py` end-to-end with atomic byte
    backup & restore of `data/campaign_7_frontier/*.json`; verify exit 0 and
    deterministic parity modulo volatile timing fields."""
    assert c7.RUNNER_SCRIPT_PATH.exists()
    assert c7.DATA_C7_DIR.exists()

    orig_all_files: Dict[str, bytes] = {
        p.name: p.read_bytes()
        for p in sorted(c7.DATA_C7_DIR.glob("*"))
        if p.is_file()
    }
    orig_parsed: Dict[str, Any] = {
        name: json.loads(raw.decode("utf-8"))
        for name, raw in orig_all_files.items()
        if name.endswith(".json")
    }
    expected_names = {"summary.json", *(f"wave_{s['wave']}.json" for s in c7.WAVE_SPECS)}
    assert expected_names <= set(orig_parsed.keys()), (
        f"Missing expected JSON files in {c7.DATA_C7_DIR}: "
        f"{sorted(expected_names - set(orig_parsed.keys()))}"
    )

    try:
        proc = subprocess.run(
            [sys.executable, str(c7.RUNNER_SCRIPT_PATH)],
            cwd=str(c7.REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=150,
        )
        assert proc.returncode == 0, (
            f"run_campaign7_frontier.py failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

        # Verify fresh outputs match committed originals modulo volatile timing
        for name in sorted(expected_names):
            fresh_path = c7.DATA_C7_DIR / name
            assert fresh_path.exists(), f"Runner did not produce {name}"
            fresh_data = c7.load_json(fresh_path)
            assert c7.strip_volatile_timing(fresh_data) == c7.strip_volatile_timing(
                orig_parsed[name]
            ), f"Runner output {name} diverged from committed artifact!"
    finally:
        # Remove only newly created files not in orig_all_files and restore exact original bytes
        for current in list(c7.DATA_C7_DIR.glob("*")):
            if current.is_file() and current.name not in orig_all_files:
                current.unlink()
        for name, raw in orig_all_files.items():
            (c7.DATA_C7_DIR / name).write_bytes(raw)


# ---------------------------------------------------------------------------
# 3. Live Wiki Linter End-to-End Execution
# ---------------------------------------------------------------------------


def test_tier4_live_wiki_lint_passes_with_c7_stats() -> None:
    """Run `scripts/wiki_lint.py` live and assert exit 0, errors=0, pages>=32,
    sources>70, and log_entries>=27."""
    proc = subprocess.run(
        [sys.executable, str(c7.WIKI_LINT_PATH)],
        cwd=str(c7.REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    assert proc.returncode == 0, f"wiki_lint.py failed (rc={proc.returncode}):\n{combined}"

    m = re.search(
        r"pages=(\d+)\s+links=(\d+)\s+graph=(\d+)n/(\d+)q\s+sources=(\d+)\s+"
        r"log_entries=(\d+)\s+errors=(\d+)",
        combined,
    )
    assert m is not None, f"Unexpected wiki_lint.py summary format:\n{combined}"
    pages, _links, g_nodes, g_edges, sources, log_entries, errors = (
        int(x) for x in m.groups()
    )
    assert errors == 0, f"wiki_lint reported errors={errors}:\n{combined}"
    assert pages >= 32, f"Expected pages >= 32, got {pages}"
    assert g_nodes >= 81, f"Expected graph nodes >= 81, got {g_nodes}"
    assert g_edges > 140, f"Expected graph edges > 140, got {g_edges}"
    assert sources > 70, f"Expected sources > 70, got {sources}"
    assert log_entries >= 27, f"Expected log_entries >= 27, got {log_entries}"


# ---------------------------------------------------------------------------
# 4. Live CDCL 50-Seed Parity, OOD Workload & Wave 50 Pytest Execution
# ---------------------------------------------------------------------------


def test_tier4_cdcl_50_seed_parity_ood_and_wave50_pytest() -> None:
    """Verify 50-seed cross-solver parity (n=4..14, ratios 3.5/4.26/5.0),
    OOD structured/hard instances (banded 3-SAT, 3-Coloring, PHP, Tseitin),
    and live execution of `tests/test_wave50_bilevel_cdcl_evolution.py`."""
    from pnp_lab.case_studies.sat3.generator import (
        generate_banded_3sat,
        generate_random_3sat,
        reduce_3coloring_to_3sat,
    )
    from pnp_lab.case_studies.sat3.hard_instances import (
        generate_php,
        generate_tseitin_cycle,
    )
    from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
    from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
    from pnp_lab.case_studies.sat3.solvers.matmul import solve_matmul
    from pnp_lab.case_studies.sat3.verifier import (
        extract_coloring_from_sat,
        verify_coloring,
        verify_solution,
    )

    # (a) 50-seed random 3-SAT parity across n=4..14, mixed densities 3.5/4.26/5.0
    sat_count = 0
    unsat_count = 0
    for seed_idx in range(50):
        n_vars = 4 + (seed_idx % 11)
        ratio = 4.26 if seed_idx % 3 != 0 else (3.5 if seed_idx % 2 == 0 else 5.0)
        clauses = generate_random_3sat(n_vars=n_vars, ratio=ratio, seed=100 + seed_idx)

        sol_mm, _ = solve_matmul(clauses, n_vars)
        sol_bt, _ = solve_backtracking(clauses, n_vars)
        sol_cdcl, _ = solve_cdcl(clauses, n_vars)

        is_sat_mm = sol_mm is not None
        is_sat_bt = sol_bt is not None
        is_sat_cdcl = sol_cdcl is not None
        assert is_sat_mm == is_sat_bt == is_sat_cdcl, (
            f"Parity mismatch at seed_idx={seed_idx} (n={n_vars}, r={ratio}): "
            f"mm={is_sat_mm}, bt={is_sat_bt}, cdcl={is_sat_cdcl}"
        )
        if is_sat_cdcl:
            sat_count += 1
            assert verify_solution(clauses, sol_cdcl) is True
            assert verify_solution(clauses, sol_bt) is True
            assert verify_solution(clauses, sol_mm) is True
        else:
            unsat_count += 1

    assert sat_count > 0 and unsat_count > 0, (
        f"Expected mixed SAT/UNSAT 50-seed fixture, got sat={sat_count}, unsat={unsat_count}"
    )

    # (b) OOD instances: Banded 3-SAT, 3-Coloring (C4 SAT & K4 UNSAT), PHP(3), Tseitin(5)
    banded_cnf = generate_banded_3sat(n_vars=12, bandwidth=5, ratio=3.2, seed=2026)
    b_bt, _ = solve_backtracking(banded_cnf, 12)
    b_cdcl, _ = solve_cdcl(banded_cnf, 12)
    assert (b_bt is not None) == (b_cdcl is not None)
    if b_cdcl is not None:
        assert verify_solution(banded_cnf, b_cdcl) is True

    # 3-Coloring C4 (3-colorable -> SAT)
    c4_edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    c4_cnf, c4_vars = reduce_3coloring_to_3sat(4, c4_edges)
    c4_sol, _ = solve_cdcl(c4_cnf, c4_vars)
    assert c4_sol is not None and verify_solution(c4_cnf, c4_sol) is True
    c4_coloring = extract_coloring_from_sat(4, c4_sol)
    assert verify_coloring(4, c4_edges, c4_coloring, k=3) is True

    # 3-Coloring K4 (4-clique -> UNSAT)
    k4_edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    k4_cnf, k4_vars = reduce_3coloring_to_3sat(4, k4_edges)
    k4_sol, _ = solve_cdcl(k4_cnf, k4_vars)
    assert k4_sol is None

    # Pigeonhole Principle PHP(3) -> always UNSAT
    php_cnf, php_vars = generate_php(3)
    php_sol, _ = solve_cdcl(php_cnf, php_vars)
    assert php_sol is None

    # Tseitin cycle(5) -> always UNSAT
    ts_cnf, _ts_eqs, ts_vars = generate_tseitin_cycle(5)
    ts_sol, _ = solve_cdcl(ts_cnf, ts_vars)
    assert ts_sol is None

    # (c) Live execution of Wave 50's own pluggable-CDCL & bilevel pytest suite
    w50_test = c7.REPO_ROOT / c7.WAVE_SPECS_BY_NUM[50]["test_rel"]
    assert w50_test.exists(), f"Missing {w50_test}"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(w50_test)],
        cwd=str(c7.REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, (
        f"Wave 50 pytest failed (rc={proc.returncode}):\n"
        f"{proc.stdout}\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 5. Live Headless Node.js VM Rendering of Dashboard HTML & Artifact Mirror
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,html_path",
    [
        ("dashboard/knowledge_graph.html", c7.DASHBOARD_HTML_PATH),
        ("mirror pnp_knowledge_graph.html", c7.ARTIFACT_MIRROR_HTML_PATH),
    ],
    ids=["vm_render_dashboard", "vm_render_mirror"],
)
def test_tier4_headless_node_vm_renders_all_nodes_and_edges_cleanly(
    label: str, html_path: Path
) -> None:
    """Evaluate inline JS in Node.js vm.runInNewContext: execute renderAll(),
    focusNode() for EVERY node, and focusEdge() for EVERY edge; verify scaled
    SVG pixel coordinates (0 < x <= W, 0 < y <= H, max > 100) and ZERO 'NaN'
    or 'undefined' anywhere in SVG or inspector output."""
    kg = c7.load_yaml(c7.KG_YAML_PATH)
    res = c7.evaluate_html_in_node_vm(html_path)

    assert res["hasRenderAll"] is True, f"{label}: missing renderAll()"
    assert res["hasFocusNode"] is True, f"{label}: missing focusNode()"
    assert res["hasFocusEdge"] is True, f"{label}: missing focusEdge()"
    assert res["nodeCount"] == len(kg["nodes"])
    assert res["edgeCount"] == len(kg["edges"])

    assert res["badCoords"] == [], (
        f"{label}: nodes have invalid or unscaled coordinates: {res['badCoords'][:10]}"
    )
    assert res["maxX"] > 100.0 and res["maxY"] > 100.0, (
        f"{label}: coordinates were not scaled to SVG pixels "
        f"(maxX={res['maxX']}, maxY={res['maxY']})"
    )

    assert res["svgLength"] > 500, f"{label}: rendered SVG is unexpectedly empty"
    assert res["svgHasNaN"] is False, f"{label}: rendered SVG contains 'NaN'"
    assert res["svgHasUndefined"] is False, f"{label}: rendered SVG contains 'undefined'"
    assert res["nodeInspectorErrors"] == [], (
        f"{label}: inspector produced NaN/undefined on nodes: "
        f"{res['nodeInspectorErrors'][:5]}"
    )
    assert res["edgeInspectorErrors"] == [], (
        f"{label}: inspector produced NaN/undefined on edges: "
        f"{res['edgeInspectorErrors'][:5]}"
    )


# ---------------------------------------------------------------------------
# 6. Live Non-Destructive `sync_kg_html` Regression Probe (`[4,20,88,376];` Stress)
# ---------------------------------------------------------------------------


def test_tier4_sync_kg_html_regression_safe_on_temp_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise `scripts/daily_research_pipeline.py:sync_kg_html` on temp copies
    with an explicit `[4,20,88,376];` stress payload in node/edge text; verify
    `node --check` cleanliness, idempotency, zero `];` truncation, zero stale
    `457 Exported`, and zero mutation of real repo files."""
    orig_html_sha = c7.sha256_file(c7.DASHBOARD_HTML_PATH)
    orig_kg_sha = c7.sha256_file(c7.KG_YAML_PATH)
    orig_mirror_sha = c7.sha256_file(c7.ARTIFACT_MIRROR_HTML_PATH)

    tmp_html = tmp_path / "knowledge_graph.html"
    tmp_kg = tmp_path / "knowledge_graph.yaml"
    tmp_mirror = tmp_path / "pnp_knowledge_graph.html"
    shutil.copy2(c7.DASHBOARD_HTML_PATH, tmp_html)

    stress_marker = "[4,20,88,376];"
    kg_data = c7.load_yaml(c7.KG_YAML_PATH)
    kg_data["nodes"][0]["summary"] = (
        f"{kg_data['nodes'][0]['summary']} Stress seq {stress_marker} verified."
    )
    kg_data["edges"][0]["answer_summary"] = (
        f"{kg_data['edges'][0]['answer_summary']} Stress edge {stress_marker} verified."
    )
    tmp_kg.write_text(
        yaml.safe_dump(kg_data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    mod = c7.load_script_module(
        "scripts/daily_research_pipeline.py", "_c7_e2e_daily_pipeline"
    )
    sync_fn = getattr(mod, "sync_kg_html", None)
    assert callable(sync_fn), "scripts/daily_research_pipeline.py missing sync_kg_html"

    # Redirect any Path globals pointing to real KG/HTML/mirror paths into tmp_path
    for attr_name, attr_val in list(vars(mod).items()):
        if isinstance(attr_val, Path):
            name_str = attr_val.name
            if name_str == "knowledge_graph.html":
                monkeypatch.setattr(mod, attr_name, tmp_html)
            elif name_str == "knowledge_graph.yaml":
                monkeypatch.setattr(mod, attr_name, tmp_kg)
            elif name_str == "pnp_knowledge_graph.html":
                monkeypatch.setattr(mod, attr_name, tmp_mirror)

    sig = inspect.signature(sync_fn)
    req_params = [
        p
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]

    passed_552 = False

    def _invoke_sync() -> None:
        nonlocal passed_552
        if len(req_params) == 0:
            sync_fn()
        elif len(req_params) == 1:
            pname = req_params[0].name.lower()
            if "path" in pname or "file" in pname:
                sync_fn(tmp_kg)
            else:
                sync_fn(kg_data)
        elif len(req_params) == 2:
            p0 = req_params[0].name.lower()
            p1 = req_params[1].name.lower()
            arg0 = tmp_kg if ("path" in p0 or "file" in p0) else kg_data
            if any(
                tok in p1 for tok in ("hyp", "count", "total", "num")
            ) or req_params[1].annotation in (int, "int"):
                arg1: Any = 552
                passed_552 = True
            else:
                arg1 = tmp_html
            sync_fn(arg0, arg1)
        else:
            pytest.fail(f"Unexpected sync_kg_html signature: {sig}")

    # Run twice to guarantee idempotency against the `];` truncation bug
    _invoke_sync()
    _invoke_sync()

    ok, msg = c7.check_html_js_syntax(tmp_html)
    assert ok, f"sync_kg_html produced invalid JS on stress payload: {msg}"

    out_text = tmp_html.read_text(encoding="utf-8")
    assert "457 Exported" not in out_text, (
        "sync_kg_html re-introduced stale '457 Exported' counter!"
    )
    assert str(tmp_html) not in out_text, (
        f"sync_kg_html leaked temp path {tmp_html} into output HTML!"
    )
    if passed_552:
        assert "552 Hypotheses" in out_text, (
            "sync_kg_html did not write '552 Hypotheses' when called with total_hypotheses=552!"
        )

    vm_res = c7.evaluate_html_in_node_vm(tmp_html)
    assert vm_res["nodeCount"] == len(kg_data["nodes"])
    assert vm_res["edgeCount"] == len(kg_data["edges"])
    assert vm_res["badCoords"] == [], (
        f"sync_kg_html left invalid/unscaled coordinates: {vm_res['badCoords'][:10]}"
    )
    assert vm_res["svgHasNaN"] is False, "sync_kg_html rendered SVG with 'NaN'"
    assert vm_res["svgHasUndefined"] is False, "sync_kg_html rendered SVG with 'undefined'"
    assert vm_res["nodeInspectorErrors"] == [], (
        f"sync_kg_html node inspector errors: {vm_res['nodeInspectorErrors'][:5]}"
    )
    assert vm_res["edgeInspectorErrors"] == [], (
        f"sync_kg_html edge inspector errors: {vm_res['edgeInspectorErrors'][:5]}"
    )
    node0_blob = json.dumps(vm_res["initialNodes"][0])
    edge0_blob = json.dumps(vm_res["initialEdges"][0])
    assert stress_marker in node0_blob, (
        f"sync_kg_html corrupted node stress payload {stress_marker!r}"
    )
    assert stress_marker in edge0_blob, (
        f"sync_kg_html corrupted edge stress payload {stress_marker!r}"
    )

    # Confirm real repo files were NOT touched
    assert c7.sha256_file(c7.DASHBOARD_HTML_PATH) == orig_html_sha
    assert c7.sha256_file(c7.KG_YAML_PATH) == orig_kg_sha
    assert c7.sha256_file(c7.ARTIFACT_MIRROR_HTML_PATH) == orig_mirror_sha


# ---------------------------------------------------------------------------
# 7. Live Full `scripts/agent_gate.py` 4/4 End-to-End Check
# ---------------------------------------------------------------------------


def test_tier4_live_agent_gate_all_4_checks_pass() -> None:
    """Run full `scripts/agent_gate.py` with elan on PATH and assert exit 0
    and 'ALL 4/4 CHECKS PASSED'."""
    proc = subprocess.run(
        [sys.executable, str(c7.AGENT_GATE_PATH)],
        cwd=str(c7.REPO_ROOT),
        env=c7.elan_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    assert proc.returncode == 0, (
        f"scripts/agent_gate.py failed (rc={proc.returncode}):\n{combined[-3000:]}"
    )
    assert "ALL 4/4 CHECKS PASSED" in combined, (
        f"Expected 'ALL 4/4 CHECKS PASSED' in agent_gate.py output:\n{combined[-1500:]}"
    )
