"""Fast, deterministic verification suite for Campaign 7 Wave 50 (H-533..H-542).

Covers:
1. 50-seed cross-solver parity (n=4..14) against `solve_matmul` and `solve_backtracking`
   across mechanism profiles spanning all restart, deletion, branching, phase, and escalation axes.
2. Edge-case & soundness checks (empty CNF, empty clause, duplicate literals from 3-coloring,
   tautologies, timeout safety, exact-PHP S_n SAT equisatisfiability & non-trigger on random 3-SAT).
3. Live deterministic unit tests for LBD/deletion, LRB/rephasing, Elo zero-sum, Spearman rho,
   paired permutation p-value, 2..4-var XOR extraction + Tseitin collapse, vivification, and PHP symbreak.
4. Saved `data/campaign_7_frontier/wave_50.json` schema, KG node ID validation, finiteness, and consistency.
5. Static Lean 4.14.0 TCB hygiene, zero `#print axioms`, single-import check, and zero cross-file
   top-level symbol collisions for `lean/PnpLab/BilevelCdcl.lean`.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from pnp_lab.case_studies.sat3.cdcl_proof_logger import (
    generate_grotzsch_3coloring,
    generate_php_general,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_random_3sat,
    reduce_3coloring_to_3sat,
)
from pnp_lab.case_studies.sat3.hard_instances import (
    generate_php,
    generate_tseitin_3regular,
    xor_equation_to_cnf,
)
from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
from pnp_lab.case_studies.sat3.solvers.matmul import solve_matmul
from pnp_lab.case_studies.sat3.verifier import (
    extract_coloring_from_sat,
    verify_coloring,
    verify_solution,
)
from pnp_lab.case_studies.sat3.wave50_bilevel_cdcl_evolution import (
    FRONTIER_ID,
    HYPOTHESIS_IDS,
    WAVE_NUMBER,
    MechanismCDCLSolver,
    MechanismConfig,
    compute_spearman_rho,
    detect_exact_php_structure,
    elo_update,
    extract_xor_groups_234,
    paired_permutation_pvalue,
    run_wave,
    solve_mechanism_cdcl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE_JSON_PATH = REPO_ROOT / "data" / "campaign_7_frontier" / "wave_50.json"
KG_YAML_PATH = REPO_ROOT / "wiki" / "graph" / "knowledge_graph.yaml"
LEAN_DIR = REPO_ROOT / "lean" / "PnpLab"
LEAN_FILE = LEAN_DIR / "BilevelCdcl.lean"

VALID_DOMAINS = {
    "complexity",
    "algebraic",
    "quantum",
    "barriers",
    "meta-research",
    "formal-verification",
}
VALID_STATUSES = {"confirmed", "surprising_twist", "partial", "refuted"}


# ---------------------------------------------------------------------------
# 1. 50-Seed Cross-Solver Parity Across All Mechanism Axes
# ---------------------------------------------------------------------------


def test_50_seed_cross_solver_parity_all_mechanisms() -> None:
    """100% parity against solve_matmul and solve_backtracking across 50 seeds & all mechanism axes."""
    profiles = [
        MechanismConfig(
            restart_policy="luby",
            deletion_policy="none",
            branching_policy="vsids",
            phase_policy="saving",
        ),
        MechanismConfig(
            restart_policy="geometric",
            deletion_policy="size",
            branching_policy="lrb",
            phase_policy="rephasing",
            reduce_init=20,
            reduce_inc=15,
            rephase_interval=15,
        ),
        MechanismConfig(
            restart_policy="glucose_ema",
            deletion_policy="lbd_glue",
            branching_policy="vsids",
            phase_policy="positive",
            reduce_init=20,
            reduce_inc=15,
        ),
        MechanismConfig(
            restart_policy="adaptive_slope",
            deletion_policy="activity_decay",
            branching_policy="lrb",
            phase_policy="negative",
            reduce_init=20,
            reduce_inc=15,
        ),
        MechanismConfig(
            restart_policy="luby",
            deletion_policy="hybrid_usage",
            branching_policy="vsids",
            phase_policy="rephasing",
            enable_xor_gf2=True,
            enable_php_symbreak=True,
            reduce_init=20,
            reduce_inc=15,
        ),
        MechanismConfig(
            restart_policy="glucose_ema",
            deletion_policy="hybrid_usage",
            branching_policy="lrb",
            phase_policy="saving",
            enable_vivification=True,
            vivify_interval=15,
            reduce_init=20,
            reduce_inc=15,
        ),
    ]

    for seed_idx in range(50):
        n_vars = 4 + (seed_idx % 11)
        ratio = 4.26 if seed_idx % 3 != 0 else (3.5 if seed_idx % 2 == 0 else 5.0)
        clauses = generate_random_3sat(n_vars=n_vars, ratio=ratio, seed=100 + seed_idx)
        sol_mm, _ = solve_matmul(clauses, n_vars)
        sol_bt, _ = solve_backtracking(clauses, n_vars)
        gt_sat = sol_mm is not None
        assert gt_sat == (sol_bt is not None)

        for cfg in profiles:
            res = solve_mechanism_cdcl(clauses, n_vars, config=cfg)
            assert res.status in ("sat", "unsat")
            assert res.satisfiable is gt_sat
            if gt_sat:
                assert res.assignment is not None
                assert set(res.assignment.keys()) == set(range(1, n_vars + 1))
                assert verify_solution(clauses, res.assignment)
            else:
                assert res.assignment is None


# ---------------------------------------------------------------------------
# 2. Edge Cases, Duplicate Literals, Timeout Safety & PHP Equisatisfiability
# ---------------------------------------------------------------------------


def test_cdcl_edge_cases_and_timeout_safety() -> None:
    # Empty CNF with n=0
    r0 = solve_mechanism_cdcl([], 0)
    assert r0.status == "sat" and r0.satisfiable is True and r0.assignment == {}
    assert verify_solution([], r0.assignment)

    # Empty clause with n=0 (must detect UNSAT before n_vars == 0 shortcut!)
    r_empty_cl = solve_mechanism_cdcl([()], 0)
    assert r_empty_cl.status == "unsat" and r_empty_cl.satisfiable is False and r_empty_cl.assignment is None

    # Empty CNF with n=5
    r5 = solve_mechanism_cdcl([], 5)
    assert r5.status == "sat" and r5.satisfiable is True and r5.assignment is not None
    assert set(r5.assignment.keys()) == {1, 2, 3, 4, 5}
    assert verify_solution([], r5.assignment)

    # Contradictory unit clauses
    r_contra = solve_mechanism_cdcl([(1,), (-1,)], 1)
    assert r_contra.status == "unsat" and r_contra.satisfiable is False and r_contra.stats.conflicts == 0

    # Tautology and duplicate literals
    r_taut = solve_mechanism_cdcl([(1, -1, 2), (-1, -2, -2), (1, 1, 1)], 2)
    assert r_taut.status == "sat" and r_taut.assignment is not None
    assert verify_solution([(1, -1, 2), (-1, -2, -2), (1, 1, 1)], r_taut.assignment)
    assert r_taut.assignment[1] is True and r_taut.assignment[2] is False

    # Graph 3-coloring reduction (padded duplicate literals!) + verify_coloring
    edges_3col = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 0)]
    cnf_col, nv_col = reduce_3coloring_to_3sat(4, edges_3col)
    r_col = solve_mechanism_cdcl(cnf_col, nv_col)
    assert r_col.status == "sat" and r_col.assignment is not None
    assert verify_solution(cnf_col, r_col.assignment)
    coloring = extract_coloring_from_sat(4, r_col.assignment)
    assert verify_coloring(4, edges_3col, coloring, k=3)

    # Grötzsch M_4 (4-chromatic -> UNSAT)
    g_cnf, g_nv = generate_grotzsch_3coloring(break_symmetry=False)
    r_g = solve_mechanism_cdcl(g_cnf, g_nv)
    assert r_g.status == "unsat" and r_g.satisfiable is False

    # Timeout safety: tight max_conflicts=1 on hard PHP_5 must NEVER return unverified SAT
    php5_cnf, php5_nv = generate_php(5)
    r_to = solve_mechanism_cdcl(php5_cnf, php5_nv, max_conflicts=1)
    assert r_to.status == "timeout"
    assert r_to.satisfiable is None
    assert r_to.assignment is None
    assert r_to.stats.decided_by == "timeout"


def test_php_symbreak_exact_detection_and_sat_equisatisfiability() -> None:
    cfg_sb = MechanismConfig(enable_php_symbreak=True)

    # SAT control: PHP(4, 4) must remain SAT and pass verify_solution on raw clauses!
    cnf44, nv44 = generate_php_general(4, n_pigeons=4, encoding="naive_pairwise")
    mat44 = detect_exact_php_structure(cnf44, nv44)
    assert mat44 is not None and len(mat44) == 4 and len(mat44[0]) == 4
    r44 = solve_mechanism_cdcl(cnf44, nv44, config=cfg_sb)
    assert r44.status == "sat" and r44.assignment is not None
    assert r44.stats.symbreak_clauses_injected > 0
    assert verify_solution(cnf44, r44.assignment)

    # UNSAT PHP_5 solved rapidly with verified symmetry breaking
    cnf5, nv5 = generate_php(5)
    r5 = solve_mechanism_cdcl(cnf5, nv5, config=cfg_sb)
    assert r5.status == "unsat" and r5.stats.conflicts <= 10 and r5.stats.symbreak_clauses_injected == 24

    # Must NOT fire on random 3-SAT or perturbed PHP
    rand_cnf = generate_random_3sat(20, 4.26, seed=777)
    assert detect_exact_php_structure(rand_cnf, 20) is None
    assert detect_exact_php_structure(cnf5 + [(1, -2)], nv5) is None


def test_level0_unit_vivification_and_geometric_overflow_regression() -> None:
    """Regression test: level-0 learned units + restart + vivification & geometric restart overflow."""
    # (a) Crafted 28-var UNSAT CNF where learned level-0 units coincide with restart + vivification:
    # Block 0 learns a len-3 clause unrelated to unit 5; Block 1 forces 5=True at conflict 2;
    # 8 filler pairs advance conflicts; fresh len-3 generator + Block 2 forces 27=True; (-5, -27) is UNSAT.
    trap_clauses: list[tuple[int, ...]] = [
        (1, 2, 3, 4),
        (1, 2, 3, -4),
        (5, 6),
        (5, -6),
    ]
    nv = 6
    for _ in range(8):
        b = nv + 1
        trap_clauses.extend([(b, b + 1), (b, -(b + 1))])
        nv += 2
    g = nv + 1
    trap_clauses.extend([(g, g + 1, g + 2, g + 3), (g, g + 1, g + 2, -(g + 3))])
    nv += 4
    t = nv + 1
    trap_clauses.extend([(t, t + 1), (t, -(t + 1))])
    nv += 2
    trap_clauses.append((-5, -t))

    for viv_interval in (1, 2):
        cfg_trap = MechanismConfig(
            restart_policy="geometric",
            restart_base=1,
            geo_factor=1.0,
            deletion_policy="none",
            branching_policy="lrb",
            phase_policy="negative",
            enable_vivification=True,
            vivify_interval=viv_interval,
        )
        solver = MechanismCDCLSolver(trap_clauses, nv, config=cfg_trap)
        orig_viv = solver._vivify_round
        unprop_entries = 0

        def _checked_viv() -> bool:
            nonlocal unprop_entries
            if solver.qhead < len(solver.trail):
                unprop_entries += 1
            ok = orig_viv()
            if ok:
                assert solver.qhead == len(solver.trail)
            return ok

        solver._vivify_round = _checked_viv  # type: ignore[method-assign]
        res = solver.solve()
        assert res.status == "unsat" and res.satisfiable is False and res.assignment is None
        assert unprop_entries == 0

    # Also verify natural random 3-SAT stress seeds where level-0 units meet restart + vivification
    for seed, n_vars in ((9743, 23), (9766, 25)):
        cnf = generate_random_3sat(n_vars=n_vars, ratio=4.26, seed=seed)
        cfg_off = MechanismConfig(restart_policy="luby", restart_base=2, enable_vivification=False)
        cfg_on = MechanismConfig(
            restart_policy="luby", restart_base=2, enable_vivification=True, vivify_interval=2
        )
        r_off = solve_mechanism_cdcl(cnf, n_vars, config=cfg_off)
        solver_on = MechanismCDCLSolver(cnf, n_vars, config=cfg_on)
        orig_viv_on = solver_on._vivify_round

        def _checked_viv_on() -> bool:
            assert solver_on.qhead == len(solver_on.trail)
            ok = orig_viv_on()
            if ok:
                assert solver_on.qhead == len(solver_on.trail)
            return ok

        solver_on._vivify_round = _checked_viv_on  # type: ignore[method-assign]
        r_on = solver_on.solve()
        assert r_on.status == r_off.status and r_on.satisfiable == r_off.satisfiable
        if r_on.satisfiable:
            assert r_on.assignment is not None and verify_solution(cnf, r_on.assignment)

    # (b) Geometric restart with huge restart_idx or large geo_factor never raises OverflowError
    for gf, r_idx, csr, expected in [
        (1.5, 5000, 49999, False),
        (1.5, 5000, 50000, True),
        (10.0, 10000, 50000, True),
        (1e100, 10, 50000, True),
        (1.0, 100000, 32, True),
        (0.0, 100, 1, True),
    ]:
        s_geo = MechanismCDCLSolver(
            [(1, 2)],
            2,
            config=MechanismConfig(restart_policy="geometric", restart_base=32, geo_factor=gf),
        )
        s_geo.restart_idx = r_idx
        s_geo.conflicts_since_restart = csr
        assert s_geo._should_restart() is expected


# ---------------------------------------------------------------------------
# 3. Live Unit Checks for Core Mechanisms & Statistical Primitives
# ---------------------------------------------------------------------------


def test_core_mechanisms_and_stats_primitives() -> None:
    # 3a. Clause deletion, LRB & rephasing actively fire on PHP_5 (UNSAT, deterministic >50 conflicts)
    cnf_php5, nv_php5 = generate_php(5)
    cfg_del = MechanismConfig(
        restart_policy="luby",
        restart_base=10,
        deletion_policy="lbd_glue",
        reduce_init=10,
        reduce_inc=10,
        branching_policy="lrb",
        phase_policy="rephasing",
        rephase_interval=10,
    )
    res_del = solve_mechanism_cdcl(cnf_php5, nv_php5, config=cfg_del, max_conflicts=80)
    assert res_del.status in ("unsat", "timeout")
    assert res_del.stats.restarts > 0
    assert res_del.stats.deleted_clauses > 0
    assert res_del.stats.rephases > 0

    # 3b. 2-, 3-, and 4-var XOR extraction & 0-conflict Tseitin refutation
    cnf_xor4 = (
        xor_equation_to_cnf((1, 2), 1)
        + xor_equation_to_cnf((2, 3, 4), 0)
        + xor_equation_to_cnf((1, 3, 4, 5), 1)
    )
    eqs, rem = extract_xor_groups_234(cnf_xor4, 5)
    assert len(eqs) == 3 and len(rem) == 0

    ts_cnf, _, ts_nv = generate_tseitin_3regular(16, seed=54016)
    r_ts = solve_mechanism_cdcl(ts_cnf, ts_nv, config=MechanismConfig(enable_xor_gf2=True))
    assert r_ts.status == "unsat" and r_ts.stats.conflicts == 0 and r_ts.stats.decided_by == "gf2_gauss_unsat"

    # 3c. Level-0 vivification strengthens learned clauses cleanly
    cnf80 = generate_random_3sat(80, 4.26, seed=54050)
    cfg_viv = MechanismConfig(
        restart_policy="luby",
        restart_base=16,
        enable_vivification=True,
        vivify_interval=20,
        vivify_max_lbd=8,
    )
    r_viv = solve_mechanism_cdcl(cnf80, 80, config=cfg_viv, max_conflicts=100)
    assert r_viv.stats.vivify_rounds > 0
    assert r_viv.stats.vivify_lits_removed > 0
    if r_viv.status == "sat":
        assert r_viv.assignment is not None and verify_solution(cnf80, r_viv.assignment)

    # 3d. Elo zero-sum conservation
    ra, rb = elo_update(1520.0, 1480.0, 1.0, k=24.0)
    assert math.isclose(ra + rb, 3000.0, abs_tol=1e-9)
    assert ra > 1520.0 and rb < 1480.0

    # 3e. Exact Spearman rank correlation
    assert math.isclose(compute_spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0, abs_tol=1e-9)
    assert math.isclose(compute_spearman_rho([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]), -1.0, abs_tol=1e-9)

    # 3f. Paired permutation p-value
    p_pos = paired_permutation_pvalue([10.0] * 12, n_shuffles=200, seed=42)
    p_zero = paired_permutation_pvalue([0.0] * 12, n_shuffles=200, seed=42)
    assert p_pos["p_value"] <= 0.01
    assert p_zero["p_value"] == 1.0


# ---------------------------------------------------------------------------
# 4. Saved Wave 50 JSON Contract & Knowledge Graph Validation
# ---------------------------------------------------------------------------


def _assert_all_finite(obj: Any) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_all_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_all_finite(v)


def test_saved_wave50_json_contract_and_kg_nodes() -> None:
    assert WAVE_NUMBER == 50
    assert FRONTIER_ID == "F5-bilevel-sat-mechanism-evolution"
    assert HYPOTHESIS_IDS == [f"H-{i}" for i in range(533, 543)]
    assert callable(run_wave)

    assert WAVE_JSON_PATH.exists(), f"Missing {WAVE_JSON_PATH}"
    data = json.loads(WAVE_JSON_PATH.read_text(encoding="utf-8"))
    assert data["wave"] == 50
    assert data["frontier_id"] == FRONTIER_ID
    assert data["count"] == 10
    hyps = data["hypotheses"]
    assert isinstance(hyps, list) and len(hyps) == 10
    assert [h["id"] for h in hyps] == HYPOTHESIS_IDS

    kg = yaml.safe_load(KG_YAML_PATH.read_text(encoding="utf-8"))
    valid_kg_ids = {node["id"] for node in kg["nodes"]}

    required_keys = {
        "id",
        "wave",
        "date",
        "title",
        "domain",
        "hypothesis",
        "oracle",
        "status",
        "outcome_summary",
        "metrics",
        "revisited_nodes",
        "elapsed_ms",
    }
    for h in hyps:
        assert set(h.keys()) == required_keys
        assert h["wave"] == 50
        assert h["date"] == "2026-12-25"
        assert h["domain"] in VALID_DOMAINS
        assert h["status"] in VALID_STATUSES
        assert isinstance(h["revisited_nodes"], list) and len(h["revisited_nodes"]) >= 1
        unknown = set(h["revisited_nodes"]) - valid_kg_ids
        assert not unknown, f"{h['id']} cites unknown KG nodes: {unknown}"
        assert isinstance(h["elapsed_ms"], (int, float)) and h["elapsed_ms"] >= 0.0
        _assert_all_finite(h["metrics"])

    by_id = {h["id"]: h for h in hyps}
    assert by_id["H-533"]["status"] == "confirmed"
    assert by_id["H-533"]["metrics"]["mismatches"] == 0
    assert by_id["H-533"]["metrics"]["total_checks"] == 300

    assert by_id["H-534"]["metrics"]["total_restarts_fired"] > 0
    assert by_id["H-534"]["metrics"]["total_deletions_fired"] > 0

    assert math.isclose(
        by_id["H-536"]["metrics"]["elo_sum_max_budget"],
        by_id["H-536"]["metrics"]["elo_sum_expected"],
        abs_tol=0.1,
    )

    assert by_id["H-540"]["status"] == "confirmed"
    assert by_id["H-540"]["metrics"]["xor_all_zero_conflicts"] is True
    assert by_id["H-540"]["metrics"]["php6_conflict_speedup"] >= 10.0
    assert by_id["H-540"]["metrics"]["php_sat_equisat_verified"] is True
    assert by_id["H-540"]["metrics"]["vivify_lits_removed"] > 0
    assert by_id["H-540"]["metrics"]["escalation_50seed_mismatches"] == 0

    assert by_id["H-541"]["status"] == "confirmed"
    assert by_id["H-541"]["metrics"]["public_theorem_count"] >= 12
    assert by_id["H-541"]["metrics"]["tcb_issue_count"] == 0
    assert by_id["H-541"]["metrics"]["collision_count"] == 0

    assert by_id["H-542"]["status"] == "confirmed"
    assert by_id["H-542"]["metrics"]["tier3_dominates_resolution_walls"] is True


# ---------------------------------------------------------------------------
# 5. Static Lean 4.14.0 TCB & Cross-File Collision Audit (Zero Subprocess)
# ---------------------------------------------------------------------------


def test_bilevel_cdcl_lean_tcb_and_zero_collisions() -> None:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore

    assert LEAN_FILE.exists(), f"Missing {LEAN_FILE}"
    src = LEAN_FILE.read_text(encoding="utf-8")
    assert agent_gate.scan_lean_source(src, "lean/PnpLab/BilevelCdcl.lean") == []

    cleaned = agent_gate.strip_lean_comments(src)
    assert "#print axioms" not in cleaned
    imports = re.findall(r"^import\s+([A-Za-z0-9_.]+)", cleaned, re.M)
    assert imports == ["PnpLab.Basic"]

    thms = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", cleaned, re.M)
    assert len(thms) >= 12
    assert all(t.startswith("c7bl_") for t in thms)

    # Zero vacuous `: True` or `(h : False)` theorems
    assert not re.findall(r"^theorem\s+[A-Za-z0-9_]+[^\n]*:\s*True\s*:=", cleaned, re.M)
    assert not re.findall(r"\(\s*[A-Za-z0-9_]+\s*:\s*False\s*\)", cleaned)

    # Zero cross-file symbol collisions across ALL lean/PnpLab/*.lean (both stripped & raw regexes)
    decl_re = re.compile(
        r"^\s*(?:protected\s+)?(?:def|abbrev|structure|inductive|theorem|lemma|class)\s+([A-Za-z0-9_'.]+)",
        re.M,
    )
    raw_re = re.compile(
        r"^(?:def|abbrev|structure|inductive|theorem|lemma|class)\s+([A-Za-z0-9_]+)",
        re.M,
    )
    my_syms = set(decl_re.findall(cleaned)) | set(raw_re.findall(src))
    assert all(s.startswith("c7bl_") or s.startswith("C7BL") for s in my_syms)

    for sib in sorted(LEAN_DIR.glob("*.lean")):
        if sib == LEAN_FILE:
            continue
        sib_raw = sib.read_text(encoding="utf-8")
        sib_syms = set(decl_re.findall(agent_gate.strip_lean_comments(sib_raw))) | set(raw_re.findall(sib_raw))
        overlap = my_syms & sib_syms
        assert not overlap, f"Symbol collision with {sib.name}: {overlap}"
