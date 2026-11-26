"""Fast (< 2.0s) deterministic test suite for Wave 32 (H-333 .. H-342):
- Fused C99 super-solver `c_cdcl_super.c` (CDCL + Vivification + Watched-XOR + LRAT+del)
- Strict deletion-enforcing hint-only LRAT verifier & 4-way tamper rejection
- Pure variable-free Cutting Planes compiler (`verify_cp_proof_detailed`, 0 extension vars)
- Exact domain verifiers (VdW, Schur, Ramsey)
- Static Lean 4 TCB hygiene scan on `lean/PnpLab/LRATCert.lean` (NO `lake`/`lean` calls!)
- `data/campaign_3_depth/wave_32.json` structural & invariant checks
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import solve_c_cdcl
from pnp_lab.case_studies.sat3.wave17_c_cdcl_xor_bva import (
    GuardedXor,
    solve_c_cdcl_xor,
    verify_guarded_xor_equations,
)
from pnp_lab.case_studies.sat3.wave22_proof_complexity_zoo import (
    generate_bit_php_cnf,
    generate_sat_tseitin_3regular,
    generate_tseitin_3regular,
)
from pnp_lab.case_studies.sat3.wave32_lrat_lean_super_cdcl import (
    LRAT_LEAN_FILE,
    OUTPUT_JSON,
    compile_and_load_c_cdcl_super,
    compile_lrat_to_pure_cp,
    generate_ramsey_general_cnf,
    generate_tseitin_complete_graph,
    run_lrat_tamper_suite,
    solve_c_cdcl_super,
    verify_lrat_with_deletions,
    verify_ramsey_coloring_exact,
    verify_schur_coloring_exact,
    verify_vdw_coloring,
)


def test_c_cdcl_super_compiles_and_cnf_parity() -> None:
    _, info = compile_and_load_c_cdcl_super(force_rebuild=False)
    assert info["zero_warnings"] is True

    for i in range(20):
        n_vars = 8 + (i % 7)
        ratio = 3.8 if (i % 2 == 0) else 5.0
        clauses = generate_random_3sat(n_vars, ratio=ratio, seed=9200 + i)
        ref = solve_c_cdcl(clauses, n_vars)
        sup = solve_c_cdcl_super(
            clauses,
            n_vars,
            enable_vivify=False,
            log_lrat=True,
            trim_lrat=True,
            emit_deletions=True,
        )
        sup_v = solve_c_cdcl_super(
            clauses,
            n_vars,
            enable_vivify=True,
            vivify_interval=8,
            log_lrat=True,
            trim_lrat=True,
            emit_deletions=True,
        )
        assert sup.status == ref.status == sup_v.status
        if sup.status == "SAT":
            assert sup.assignment is not None and verify_solution(clauses, sup.assignment)
            assert sup_v.assignment is not None and verify_solution(clauses, sup_v.assignment)
        else:
            assert sup.lrat_steps is not None
            assert verify_lrat_with_deletions(clauses, sup.lrat_steps)["valid"] is True
            assert sup_v.lrat_steps is not None
            assert verify_lrat_with_deletions(clauses, sup_v.lrat_steps)["valid"] is True


def test_c_cdcl_super_watched_xor_parity_and_tseitin() -> None:
    # Auto-extracted Tseitin UNSAT & SAT
    cl_u, _, nv_u = generate_tseitin_3regular(20, seed=7)
    cl_s, _, nv_s = generate_sat_tseitin_3regular(20, seed=7)
    ru = solve_c_cdcl_super(cl_u, nv_u, enable_xor=True, auto_extract_xors=True, xor_watched=True)
    rs = solve_c_cdcl_super(cl_s, nv_s, enable_xor=True, auto_extract_xors=True, xor_watched=True)
    assert ru.status == "UNSAT"
    assert rs.status == "SAT" and rs.assignment is not None
    assert verify_solution(cl_s, rs.assignment)

    # Explicit XOR parity vs c_cdcl_xor.c
    rng = random.Random(32099)
    for i in range(8):
        n_vars = 12
        clauses = generate_random_3sat(n_vars, ratio=2.4, seed=9300 + i)
        xors: list[GuardedXor] = [
            ((), tuple(sorted(rng.sample(range(1, n_vars + 1), 4))), rng.randint(0, 1))
            for _ in range(3)
        ]
        ref = solve_c_cdcl_xor(clauses, n_vars, explicit_xors=xors)
        sup = solve_c_cdcl_super(
            clauses,
            n_vars,
            explicit_xors=xors,
            enable_xor=True,
            xor_watched=True,
            lazy_rref_interval=8,
        )
        assert sup.status == ref.status
        if sup.status == "SAT":
            assert sup.assignment is not None
            assert verify_solution(clauses, sup.assignment)
            assert verify_guarded_xor_equations(sup.assignment, xors)


def test_lrat_with_deletions_vivification_and_tamper_rejection() -> None:
    cl, nv = generate_php(4)
    res = solve_c_cdcl_super(
        cl,
        nv,
        enable_vivify=True,
        vivify_interval=10,
        vivify_max_lbd=6,
        log_lrat=True,
        trim_lrat=True,
        emit_deletions=True,
    )
    assert res.status == "UNSAT"
    assert res.lrat_steps is not None
    rep = verify_lrat_with_deletions(cl, res.lrat_steps)
    assert rep["valid"] is True
    assert rep["adds_checked"] > 0
    assert rep["dels_checked"] > 0
    assert rep["peak_active"] < rep["total_clauses"]

    tamper = run_lrat_tamper_suite(cl, res.lrat_steps)
    assert tamper["all_rejected"] is True
    assert tamper["corrupt_hint_id_rejected"] is True
    assert tamper["dropped_final_hint_rejected"] is True
    assert tamper["premature_del_dangling_rejected"] is True
    assert tamper["missing_empty_clause_rejected"] is True


def test_pure_variable_free_cp_compiler_on_bit_php2_and_tseitin_k4() -> None:
    for cl, nv in (
        generate_bit_php_cnf(2),
        generate_tseitin_complete_graph(4)[::2],
    ):
        sup = solve_c_cdcl_super(cl, nv, log_lrat=True, trim_lrat=True)
        assert sup.status == "UNSAT" and sup.lrat_steps is not None
        cp_rep = compile_lrat_to_pure_cp(cl, sup.lrat_steps)
        assert cp_rep["valid"] is True
        assert cp_rep["extension_vars_used"] == 0
        assert cp_rep["total_cp_steps"] > len(cl)


def test_domain_verifiers_and_ramsey_r36_k17_witness() -> None:
    # VdW verifier positive/negative
    assert verify_vdw_coloring([0, 0, 0, 1, 1, 0, 0, 1, 1], 3, 3, 8) is True
    assert verify_vdw_coloring([0, 0, 0, 0, 1, 1, 0, 1, 1], 3, 3, 8) is False

    # Schur verifier positive/negative (S(2) = 4: [1, 2, 2, 1])
    ok, bad = verify_schur_coloring_exact([0, 0, 1, 1, 0], 4)
    assert ok is True and bad is None
    ok2, bad2 = verify_schur_coloring_exact([0, 0, 0, 1, 0], 4)
    assert ok2 is False and bad2 == (1, 1, 2)

    # Ramsey R(3,6) K_17 witness solved & verified in milliseconds
    cl, nv, emap = generate_ramsey_general_cnf(17, 3, 6, fix_v0_red_deg=5)
    res = solve_c_cdcl_super(cl, nv, rand_seed=1, restart_base=32)
    assert res.status == "SAT" and res.assignment is not None
    adj = [[0] * 17 for _ in range(17)]
    for (u, v), vid in emap.items():
        if res.assignment[vid]:
            adj[u][v] = adj[v][u] = 1
    rep = verify_ramsey_coloring_exact(adj, 17, 3, 6)
    assert rep["valid"] is True
    assert rep["red_kr_count"] == 0 and rep["blue_ks_count"] == 0


def test_lean_lratcert_source_tcb_hygiene() -> None:
    assert LRAT_LEAN_FILE.exists()
    src = LRAT_LEAN_FILE.read_text(encoding="utf-8")
    clean = re.sub(r"/-.*?-/", "", src, flags=re.S)
    clean = re.sub(r"--[^\n]*", "", clean)

    for forbidden in (
        r"\bsorry\b",
        r"\badmit\b",
        r"\bnative_decide\b",
        r"^\s*axiom\b",
        r"\bunsafe\b",
        r"@\[implemented_by",
        r"@\[extern",
        r"#print\s+axioms",
        r"set_option\s+maxRecDepth",
    ):
        assert re.search(forbidden, clean, flags=re.M) is None, f"Forbidden TCB token: {forbidden}"

    for required_symbol in (
        "theorem ClauseMap.get_set_cases",
        "theorem checkRUPHints_sound",
        "theorem checkLRAT_sound",
        "theorem checkNatRUP_sound",
        "theorem checkNatLRATTree_sound",
        "theorem php3_lrat_unsat",
        "theorem php4_lrat_unsat",
        "theorem vdw_4_4_35_lrat_unsat",
        "theorem php5_lrat_unsat",
    ):
        assert required_symbol in src, f"Missing symbol in LRATCert.lean: {required_symbol}"


def test_wave32_json_artifact_invariants() -> None:
    assert OUTPUT_JSON.exists(), f"Missing Wave 32 artifact: {OUTPUT_JSON}"
    data = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 32
    hyps = data["hypotheses"]
    expected_ids = [f"H-{i}" for i in range(333, 343)]
    assert sorted(hyps.keys()) == sorted(expected_ids)
    valid_verdicts = {"confirmed", "partial", "surprising_twist", "refuted"}
    for hid in expected_ids:
        assert hyps[hid]["verdict"] in valid_verdicts

    # Strict cross-checks on key invariants
    assert hyps["H-333"]["verdict"] == "confirmed"
    assert hyps["H-333"]["cnf_parity"]["matched"] == 50
    assert hyps["H-333"]["xor_parity"]["matched"] == 20
    assert hyps["H-333"]["all_tamper_rejected"] is True

    assert hyps["H-334"]["verdict"] == "confirmed"
    assert hyps["H-334"]["compile_ok"] is True
    assert hyps["H-334"]["zero_warnings"] is True
    assert hyps["H-334"]["all_constructive_zero_classical_choice"] is True
    assert hyps["H-334"]["zero_sorry_ax"] is True
    assert hyps["H-334"]["zero_native_decide_ofReduceBool"] is True
    assert hyps["H-334"]["tcb_clean"] is True

    assert hyps["H-337"]["parity_100pct"] is True
    assert hyps["H-338"]["vdw_4_6_73"]["certified_exact"] is True
    assert hyps["H-338"]["vdw_4_6_73"]["n73_lrat_verified"] is True
    assert hyps["H-339"]["ramsey_r36_k17"]["verification"]["valid"] is True
    assert hyps["H-340"]["verdict"] == "confirmed"
    assert hyps["H-341"]["all_8_strictly_verified"] is True
    assert hyps["H-341"]["all_8_tamper_rejected"] is True
    assert hyps["H-342"]["all_7_lean_lrat_verified"] is True
