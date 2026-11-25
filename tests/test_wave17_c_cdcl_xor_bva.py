"""Fast (< 2.0s) verification suite for Wave 17 (H-183..H-192):
- C99 (-O3 -std=c99 -Wall -Wextra -Werror) in-search CDCL(+) (`c_cdcl_xor.c`)
- 50-seed parity vs. Python CDCL(+) + GF(2) verification + 0-conflict Tseitin expanders
- Exact Manthey-Heule-Biere BVA & Block-BVA equisatisfiability
- Ramsey R(3,5) = 14 (K_13 SAT + K_14 verified Resolution proof), Schur S(3)/S(4,44),
  VdW W(2;4,4) = 35 & W(2;3,8) = 58
- Direct machine-verified Res(2) compiler & exact backward-BFS proof trimming
- Sound Clause Vivification & Blocked Clause Elimination (BCE) with witness reconstruction
- Schema & integrity check of generated `data/campaign_200/wave_17.json`
"""

from __future__ import annotations

import json
from pathlib import Path

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php, generate_tseitin_3regular
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.schur_vdw_encodings import (
    extract_schur_coloring,
    generate_schur_cnf,
    verify_schur_coloring,
)
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave03_proof_complexity import (
    generate_bit_php_cnf,
    verify_bit_php_assignment,
)
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import (
    _AdvancedCDCLXorSolver,
    generate_asym_vdw_cnf,
    generate_ramsey_34_cnf,
    solve_c_cdcl,
    verify_asym_vdw_coloring,
    verify_resk_proof,
)
from pnp_lab.case_studies.sat3.wave17_c_cdcl_xor_bva import (
    _generate_sat_php,
    _generate_tseitin_3regular_with_parity,
    blocked_clause_elimination,
    block_factor_bva,
    bounded_variable_addition,
    build_and2_lifted_tseitin,
    compile_and_load_c_cdcl_xor,
    compile_base_trace_to_res2,
    generate_mixed_cnf_xor_instance,
    generate_ramsey_35_cnf,
    reconstruct_bce_assignment,
    solve_c_cdcl_xor,
    trim_resolution_proof,
    verify_guarded_xor_equations,
    verify_ramsey_35_coloring,
    verify_xor_equations,
    vivify_cnf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE17_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_17.json"


def test_c99_cdcl_xor_compiles_cleanly_and_handles_edge_cases() -> None:
    lib = compile_and_load_c_cdcl_xor()
    assert hasattr(lib, "cdcl_xor_solve")
    assert hasattr(lib, "cdcl_xor_free_output")

    # Empty formula (n=0) -> SAT
    r0 = solve_c_cdcl_xor([], 0)
    assert r0.status == "SAT" and r0.assignment == {}

    # Empty clause -> UNSAT
    r_emp = solve_c_cdcl_xor([()], 1)
    assert r_emp.status == "UNSAT"

    # Explicit 0-var XOR with rhs=1 -> UNSAT
    r_x0 = solve_c_cdcl_xor([], 0, explicit_xors=[((), (), 1)])
    assert r_x0.status == "UNSAT"

    # Contradictory explicit XORs: x1 ^ x2 = 0, x2 ^ x3 = 0, x1 ^ x3 = 1 -> 0-conflict UNSAT
    r_xu = solve_c_cdcl_xor(
        [],
        3,
        explicit_xors=[((), (1, 2), 0), ((), (2, 3), 0), ((), (1, 3), 1)],
        auto_extract_xors=False,
    )
    assert r_xu.status == "UNSAT" and r_xu.stats["conflicts"] == 0

    # Satisfiable mixed CNF + explicit guarded XOR -> verified
    gxors = [((-1,), (2, 3, 4), 1), ((), (2, 4), 0)]
    r_xs = solve_c_cdcl_xor([(1,)], 4, explicit_xors=gxors, auto_extract_xors=False)
    assert r_xs.status == "SAT" and r_xs.assignment is not None
    assert verify_solution([(1,)], r_xs.assignment)
    assert verify_guarded_xor_equations(r_xs.assignment, gxors)

    # Zero-overhead LBD histogram sums to learned_clauses on PHP_5
    c_php5, nv_php5 = generate_php(5)
    r_p5 = solve_c_cdcl_xor(c_php5, nv_php5, auto_extract_xors=False)
    assert r_p5.status == "UNSAT"
    lh = r_p5.stats["lbd_hist"]
    assert sum(lh.values()) == r_p5.stats["learned_clauses"]
    assert r_p5.stats["sum_conflict_depth"] >= r_p5.stats["conflicts"]


def test_c99_cdcl_xor_50_seed_parity_and_tseitin_zero_conflicts() -> None:
    # 50-seed mixed CNF+XOR parity vs Python CDCL(+)
    for idx in range(50):
        n = 8 + (idx % 9)  # n = 8..16
        cnf, g_xors, nv = generate_mixed_cnf_xor_instance(
            n, seed=18300 + idx * 19, cnf_ratio=2.4, xor_ratio=0.75, guarded_frac=0.35
        )
        c_res = solve_c_cdcl_xor(cnf, nv, auto_extract_xors=True, verify_sat=True)
        py_s = _AdvancedCDCLXorSolver(cnf, nv, reason_learning=True, max_conflicts=10_000)
        py_sol = py_s.solve()
        assert not py_s.hit_limit
        assert (c_res.status == "SAT") == (py_sol is not None)
        if c_res.status == "SAT":
            assert c_res.assignment is not None
            assert verify_solution(cnf, c_res.assignment)
            assert verify_guarded_xor_equations(c_res.assignment, g_xors)

    # Expander Tseitin UNSAT -> 0 conflicts; even-charge SAT -> verified
    for nv_graph in (30, 80):
        cnf_u, _, nv_u = generate_tseitin_3regular(nv_graph, seed=18400 + nv_graph)
        ru = solve_c_cdcl_xor(cnf_u, nv_u, auto_extract_xors=True)
        assert ru.status == "UNSAT" and ru.stats["conflicts"] == 0

    cnf_s, eqs_s, nv_s = _generate_tseitin_3regular_with_parity(30, seed=18455, odd_charge=False)
    rs = solve_c_cdcl_xor(cnf_s, nv_s, auto_extract_xors=True, verify_sat=True)
    assert rs.status == "SAT" and rs.assignment is not None
    assert verify_solution(cnf_s, rs.assignment)
    assert verify_xor_equations(rs.assignment, eqs_s)


def test_bva_and_block_bva_equisatisfiability() -> None:
    # Unary PHP_4 & PHP_5: strict clause reduction & UNSAT preserved
    for nh in (4, 5):
        cnf, nv = generate_php(nh)
        b_cnf, b_nv, info = bounded_variable_addition(cnf, nv)
        assert info["ext_vars_added"] > 0
        assert len(b_cnf) < len(cnf)
        assert solve_c_cdcl(b_cnf, b_nv).status == "UNSAT"

    # SAT control PHP_5x5: K_5 AMO cliques contain K_{2,3} bicliques -> strict clause reduction & SAT preserved
    c_sat, nv_sat = _generate_sat_php(5)
    b_sat, b_nv_sat, info_s = bounded_variable_addition(c_sat, nv_sat)
    assert info_s["ext_vars_added"] > 0 and len(b_sat) < len(c_sat)
    rs = solve_c_cdcl(b_sat, b_nv_sat)
    assert rs.status == "SAT" and rs.assignment is not None
    assert verify_solution(c_sat, {v: rs.assignment[v] for v in range(1, nv_sat + 1)})

    # Bit-PHP(3) 8-pigeon SAT control under Block-BVA + 1-literal BVA
    c_bp, nv_bp = generate_bit_php_cnf(3, n_pigeons=8)
    bb_cnf, bb_nv, _ = block_factor_bva(c_bp, nv_bp, block_size=3, min_occ=3)
    rb = solve_c_cdcl(bb_cnf, bb_nv)
    assert rb.status == "SAT" and rb.assignment is not None
    proj = {v: rb.assignment[v] for v in range(1, nv_bp + 1)}
    assert verify_solution(c_bp, proj) and verify_bit_php_assignment(proj, 3, 8)


def test_ramsey_35_schur_and_vdw_frontiers() -> None:
    # Ramsey R(3,5) = 14: K_13 SAT (naive + stabilizer) & K_14 UNSAT verified Resolution proof!
    for enc in ("naive", "v0_v5_stabilizer_lex"):
        c13, nv13 = generate_ramsey_35_cnf(13, encoding=enc)
        r13 = solve_c_cdcl(c13, nv13)
        assert r13.status == "SAT" and r13.assignment is not None
        assert verify_ramsey_35_coloring(13, r13.assignment)

    c14, nv14 = generate_ramsey_35_cnf(14, encoding="v0_v5_stabilizer_lex")
    r14 = solve_c_cdcl(c14, nv14, log_proof=True, verify_proof=True)
    assert r14.status == "UNSAT" and r14.proof_verified is True

    # Schur S(3,13) SAT, S(3,14) UNSAT verified proof, S(4,44) SAT verified
    c_s3_13, nv_s3_13, _ = generate_schur_cnf(3, 13, encoding="sym_broken")
    r_s3_13 = solve_c_cdcl(c_s3_13, nv_s3_13)
    assert r_s3_13.status == "SAT" and r_s3_13.assignment is not None
    assert verify_schur_coloring(extract_schur_coloring(r_s3_13.assignment, 3, 13), 3, 13)

    c_s3_14, nv_s3_14, _ = generate_schur_cnf(3, 14, encoding="sym_broken")
    r_s3_14 = solve_c_cdcl(c_s3_14, nv_s3_14, log_proof=True, verify_proof=True)
    assert r_s3_14.status == "UNSAT" and r_s3_14.proof_verified is True

    c_s4_44, nv_s4_44, _ = generate_schur_cnf(4, 44, encoding="sym_broken")
    r_s4_44 = solve_c_cdcl(c_s4_44, nv_s4_44)
    assert r_s4_44.status == "SAT" and r_s4_44.assignment is not None
    assert verify_schur_coloring(extract_schur_coloring(r_s4_44.assignment, 4, 44), 4, 44)

    # VdW W(2;4,4) = 35 & W(2;3,8) = 58
    c34, nv34 = generate_asym_vdw_cnf(4, 4, 34)
    r34 = solve_c_cdcl(c34, nv34)
    assert r34.status == "SAT" and r34.assignment is not None
    assert verify_asym_vdw_coloring(r34.assignment, 4, 4, 34)

    c35, nv35 = generate_asym_vdw_cnf(4, 4, 35, mirror_pair=13)
    c35.append((18,))
    r35 = solve_c_cdcl(c35, nv35, log_proof=True, verify_proof=True)
    assert r35.status == "UNSAT" and r35.proof_verified is True

    c57, nv57 = generate_asym_vdw_cnf(3, 8, 57, mirror_pair=28)
    r57 = solve_c_cdcl(c57, nv57)
    assert r57.status == "SAT" and r57.assignment is not None
    assert verify_asym_vdw_coloring(r57.assignment, 3, 8, 57)

    c58, nv58 = generate_asym_vdw_cnf(3, 8, 58, mirror_pair=29)
    r58 = solve_c_cdcl(c58, nv58)
    assert r58.status == "UNSAT"


def test_res2_compiler_and_backward_proof_trimming() -> None:
    # Direct verified Res(2) compiler on 2-AND Tseitin (n=10, 14) + SAT control
    _, raw_sat, ext_sat, nvr_s, nve_s, _ = build_and2_lifted_tseitin(5, odd_charge=False)
    rs_r = solve_c_cdcl(raw_sat, nvr_s)
    rs_e = solve_c_cdcl(ext_sat, nve_s)
    assert rs_r.status == "SAT" and rs_e.status == "SAT" and rs_e.assignment is not None
    assert verify_solution(raw_sat, {v: rs_e.assignment[v] for v in range(1, nvr_s + 1)})

    for m in (5, 7):
        base_cnf, raw_cnf, ext_cnf, nv_r, nv_e, groups = build_and2_lifted_tseitin(m, odd_charge=True)
        rb = solve_c_cdcl(base_cnf, m, log_proof=True, verify_proof=True)
        assert rb.status == "UNSAT" and rb.trace is not None
        tb, _ = trim_resolution_proof(base_cnf, rb.trace)
        assert verify_resolution_trace(base_cnf, tb)
        r2_steps = compile_base_trace_to_res2(tb, raw_cnf, groups)
        ok, msg = verify_resk_proof(raw_cnf, r2_steps, k=2)
        assert ok, msg
        assert solve_c_cdcl(raw_cnf, nv_r).status == "UNSAT"
        assert solve_c_cdcl(ext_cnf, nv_e).status == "UNSAT"

    # Backward-BFS proof trimming on PHP_5, R(3,4)=9, S(3,14)
    c_r34, nv_r34 = generate_ramsey_34_cnf(9, encoding="s_star_lex")
    c_php5, nv_php5 = generate_php(5)
    c_s3, nv_s3, _ = generate_schur_cnf(3, 14, encoding="sym_broken")
    for cnf, nv in ((c_php5, nv_php5), (c_r34, nv_r34), (c_s3, nv_s3)):
        r = solve_c_cdcl(cnf, nv, log_proof=True, verify_proof=True)
        assert r.status == "UNSAT" and r.trace is not None
        trimmed, st = trim_resolution_proof(cnf, r.trace)
        assert 0 < st["core_steps"] <= st["raw_steps"]
        assert verify_resolution_trace(cnf, trimmed)


def test_vivification_and_bce_soundness_and_reconstruction() -> None:
    # Synthetic unit test: redundant literal (1, 2) + (1, -2) makes (1, 2, 3) vivify to (1,)
    syn = [(1, 2), (1, -2), (1, 2, 3), (-1, 3)]
    v_cnf, vst = vivify_cnf(syn, 3)
    assert vst["lits_removed"] >= 2
    assert solve_c_cdcl(v_cnf, 3).status == "SAT"

    # Synthetic BCE test: (1, 2) with (-1, -2, 3) -> (1, 2) is blocked on 1 (only -1 clause has -2!)
    bce_syn = [(1, 2), (-1, -2, 3), (-3,)]
    b_cnf, b_stack, bst = blocked_clause_elimination(bce_syn, 3)
    assert bst["clauses_eliminated"] >= 1
    rb = solve_c_cdcl(b_cnf, 3)
    assert rb.status == "SAT" and rb.assignment is not None
    rec = reconstruct_bce_assignment(rb.assignment, b_stack, 3)
    assert verify_solution(bce_syn, rec)

    # 10 randomized critical 3-SAT instances (n=25) + PHP_4: 100% equivalence & reconstruction
    for idx in range(10):
        cnf = generate_random_3sat(25, ratio=4.26, seed=19150 + idx * 11)
        r_raw = solve_c_cdcl(cnf, 25)
        vc, _ = vivify_cnf(cnf, 25)
        bc, stack, _ = blocked_clause_elimination(vc, 25)
        r_prep = solve_c_cdcl(bc, 25)
        assert r_prep.status == r_raw.status
        if r_prep.status == "SAT":
            assert r_prep.assignment is not None
            rec_m = reconstruct_bce_assignment(r_prep.assignment, stack, 25)
            assert verify_solution(cnf, rec_m)

    c_p4, nv_p4 = generate_php(4)
    vp4, _ = vivify_cnf(c_p4, nv_p4)
    bp4, _, _ = blocked_clause_elimination(vp4, nv_p4)
    assert solve_c_cdcl(bp4, nv_p4).status == "UNSAT"


def test_wave17_json_artifact_integrity() -> None:
    assert WAVE17_JSON.exists(), f"Missing {WAVE17_JSON}"
    data = json.loads(WAVE17_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_17"
    assert data["campaign"] == "campaign_200"
    assert data["hypotheses_count"] == 10
    assert data["all_sat_witnesses_verified"] is True
    assert data["all_resolution_traces_verified"] is True
    assert data["all_res2_proofs_verified"] is True
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(183, 193)]
    valid_statuses = {"confirmed", "partial", "surprising_twist", "refuted"}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        assert isinstance(h["metrics"], dict)
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 20
    assert len(data["spawned_questions"]) >= 3
