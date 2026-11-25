"""Fast (< 2.0s) verification suite for Wave 12 (H-133..H-142):
- C99 (-O3 -std=c99 -Wall -Wextra -Werror) 2-WL 1-UIP CDCL + Binary Resolution Proof Logger
- 50-seed cross-solver parity vs. Python `solve_cdcl` & `solve_matmul` (n = 4..14)
- Ramsey R(3,4) = 9, VdW W(2;3,6) = 32 / W(2;3,7) = 46 / W(2;4,5) = 55, Schur S(4)
- Tseitin conflict-cube extension equisatisfiability on Bit-PHP(2)
- Exact GF(2)-witness reason-learning CDCL(+) vs. chronological XOR backtracking
- Independent k-DNF Resolution (Res(2)) proof verifier (positive & negative checks)
- Schema & integrity check of generated `data/campaign_200/wave_12.json`
"""

from __future__ import annotations

import json
from pathlib import Path

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.schur_vdw_encodings import (
    extract_schur_coloring,
    generate_schur_cnf,
    verify_schur_coloring,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.matmul import solve_matmul
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave03_proof_complexity import (
    generate_bit_php_cnf,
    verify_bit_php_assignment,
)
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import (
    ResKStep,
    _AdvancedCDCLXorSolver,
    _apply_tseitin_extensions,
    _mine_frequent_cubes,
    _semantic_check_resk_soundness,
    build_multiguard_mixed_parity_trap,
    build_res2_refutation_bit_php2,
    build_res2_refutation_php4,
    build_res2_refutation_tseitin_k4,
    compile_and_load_c_cdcl,
    generate_asym_vdw_cnf,
    generate_ramsey_34_cnf,
    solve_c_cdcl,
    verify_asym_vdw_coloring,
    verify_ramsey_34_coloring,
    verify_resk_proof,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE12_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_12.json"


def test_c99_cdcl_compiles_cleanly_and_handles_edge_cases() -> None:
    lib = compile_and_load_c_cdcl()
    assert hasattr(lib, "cdcl_solve")
    assert hasattr(lib, "cdcl_free_output")

    # Empty formula (n=0) -> SAT
    r0 = solve_c_cdcl([], 0)
    assert r0.status == "SAT" and r0.assignment == {}

    # Empty clause -> UNSAT with empty trace
    r_emp = solve_c_cdcl([()], 1, log_proof=True, verify_proof=True)
    assert r_emp.status == "UNSAT" and r_emp.proof_verified is True

    # Contradictory units -> UNSAT with 1-step verified proof
    r_unit = solve_c_cdcl([(1,), (-1,)], 1, log_proof=True, verify_proof=True)
    assert r_unit.status == "UNSAT" and r_unit.proof_verified is True
    assert r_unit.trace is not None and len(r_unit.trace) == 1

    # Duplicate literals and tautologies handled soundly
    cnf_dup = [(1, 1, 2), (-1, -1, 2), (-2, -2), (1, -1, 2)]
    r_dup = solve_c_cdcl(cnf_dup, 2, log_proof=True, verify_proof=True)
    assert r_dup.status == "UNSAT" and r_dup.proof_verified is True

    # Conflict cap returns LIMIT cleanly
    cnf_php6, nv_php6 = generate_php(6)
    r_lim = solve_c_cdcl(cnf_php6, nv_php6, max_conflicts=5, log_learned=True, max_learned_cap=5)
    assert r_lim.status == "LIMIT"
    assert r_lim.learned_clauses_list is not None and len(r_lim.learned_clauses_list) <= 5


def test_c99_cdcl_50_seed_parity_vs_python_cdcl_and_matmul() -> None:
    for idx in range(50):
        n = 4 + (idx % 11)  # n = 4..14
        cnf = generate_random_3sat(n, ratio=4.26, seed=13300 + idx * 17)
        c_res = solve_c_cdcl(cnf, n, log_proof=True, verify_sat=True, verify_proof=True)
        py_sol, _ = solve_cdcl(cnf, n)
        mm_sol, _ = solve_matmul(cnf, n)
        assert (c_res.status == "SAT") == (py_sol is not None) == (mm_sol is not None)
        if c_res.status == "SAT":
            assert c_res.assignment is not None
            assert verify_solution(cnf, c_res.assignment)
        else:
            assert c_res.trace is not None
            assert verify_resolution_trace(cnf, c_res.trace)


def test_ramsey_34_and_asym_vdw_and_schur_frontiers() -> None:
    # Ramsey R(3,4) = 9: K_8 SAT (naive & star lex) + K_9 UNSAT (star lex + verified proof)
    for enc in ("naive", "s_star_lex"):
        c8, nv8 = generate_ramsey_34_cnf(8, encoding=enc)
        r8 = solve_c_cdcl(c8, nv8)
        assert r8.status == "SAT" and r8.assignment is not None
        assert verify_ramsey_34_coloring(8, r8.assignment)

    c9, nv9 = generate_ramsey_34_cnf(9, encoding="s_star_lex")
    r9 = solve_c_cdcl(c9, nv9, log_proof=True, verify_proof=True)
    assert r9.status == "UNSAT" and r9.proof_verified is True

    # VdW W(2;3,6) = 32: n=31 SAT & n=32 UNSAT verified proof
    c31, nv31 = generate_asym_vdw_cnf(3, 6, 31, mirror_pair=14)
    r31 = solve_c_cdcl(c31, nv31)
    assert r31.status == "SAT" and r31.assignment is not None
    assert verify_asym_vdw_coloring(r31.assignment, 3, 6, 31)

    c32, nv32 = generate_asym_vdw_cnf(3, 6, 32, mirror_pair=14)
    r32 = solve_c_cdcl(c32, nv32, log_proof=True, verify_proof=True)
    assert r32.status == "UNSAT" and r32.proof_verified is True

    # VdW W(2;3,7,45) & W(2;4,5,54) SAT verified
    for k0, k1, n_sat in ((3, 7, 45), (4, 5, 54)):
        cs, nvs = generate_asym_vdw_cnf(k0, k1, n_sat, full_lex_reflection=True)
        rs = solve_c_cdcl(cs, nvs)
        assert rs.status == "SAT" and rs.assignment is not None
        assert verify_asym_vdw_coloring(rs.assignment, k0, k1, n_sat)

    # Schur S(4) up to n=40 verified sum-free 4-coloring
    c_s40, nv_s40, _ = generate_schur_cnf(4, 40, encoding="sym_broken")
    r_s40 = solve_c_cdcl(c_s40, nv_s40)
    assert r_s40.status == "SAT" and r_s40.assignment is not None
    col40 = extract_schur_coloring(r_s40.assignment, 4, 40)
    assert verify_schur_coloring(col40, 4, 40)


def test_conflict_cube_extension_equisatisfiability() -> None:
    c_u, nv_u = generate_bit_php_cnf(2)
    r_u = solve_c_cdcl(c_u, nv_u, log_learned=True, max_learned_cap=500)
    assert r_u.status == "UNSAT" and r_u.learned_clauses_list is not None
    cubes = [cb for cb, _ in _mine_frequent_cubes(r_u.learned_clauses_list, cube_width=2, top_k=6)]
    assert len(cubes) > 0

    ce_u, nve_u = _apply_tseitin_extensions(c_u, nv_u, cubes, rewrite_existing=True)
    assert solve_c_cdcl(ce_u, nve_u).status == "UNSAT"

    # 4-pigeon SAT control with extensions MUST remain SAT
    c_s, nv_s = generate_bit_php_cnf(2, n_pigeons=4)
    sat_cubes = [cb for cb in cubes if max(abs(x) for x in cb) <= nv_s]
    ce_s, nve_s = _apply_tseitin_extensions(c_s, nv_s, sat_cubes, rewrite_existing=True)
    rs = solve_c_cdcl(ce_s, nve_s)
    assert rs.status == "SAT" and rs.assignment is not None
    assert verify_bit_php_assignment(rs.assignment, 2, 4)


def test_cdcl_xor_reason_learning_vs_chronological() -> None:
    # SAT control
    cnf_sat, nv_sat = build_multiguard_mixed_parity_trap(seed=14199, n_distractors=16, all_odd=False)
    s_rl_sat = _AdvancedCDCLXorSolver(cnf_sat, nv_sat, reason_learning=True)
    sol = s_rl_sat.solve()
    assert sol is not None and verify_solution(cnf_sat, sol)

    # UNSAT trap: reason learning must certify UNSAT with far fewer conflicts than chronological
    cnf_u, nv_u = build_multiguard_mixed_parity_trap(seed=14100, n_distractors=18, all_odd=True)
    s_rl = _AdvancedCDCLXorSolver(cnf_u, nv_u, reason_learning=True, max_conflicts=2000)
    assert s_rl.solve() is None and not s_rl.hit_limit

    s_ch = _AdvancedCDCLXorSolver(cnf_u, nv_u, reason_learning=False, max_conflicts=500)
    assert s_ch.solve() is None
    assert s_rl.conflicts < s_ch.conflicts


def test_res2_proof_checker_positive_and_negative() -> None:
    # Positive verified proofs (full syntactic verification on all 3 + exhaustive truth-table on Tseitin(K_4))
    for builder, check_tt in (
        (build_res2_refutation_bit_php2, False),
        (build_res2_refutation_tseitin_k4, True),
        (build_res2_refutation_php4, False),
    ):
        clauses, nv, steps = builder()
        ok, msg = verify_resk_proof(clauses, steps, k=2)
        assert ok, msg
        if check_tt:
            assert _semantic_check_resk_soundness(clauses, nv, steps)

    # Negative tests: verifier must reject invalid width-3 term and bogus cut
    bad_width = [ResKStep("weaken", (0, [(1, 2, 3)]), frozenset({(1,), (1, 2, 3)}))]
    ok_bw, _ = verify_resk_proof([(1,)], [ResKStep("axiom", (0,), frozenset({(1,)}))] + bad_width, k=2)
    assert not ok_bw

    bad_cut = [
        ResKStep("axiom", (0,), frozenset({(1,), (2,)})),
        ResKStep("axiom", (1,), frozenset({(-1,), (2,)})),
        ResKStep("cut", (0, 1, (2,)), frozenset()),  # (-2,) not in premise 1!
    ]
    ok_bc, _ = verify_resk_proof([(1, 2), (-1, 2)], bad_cut, k=2)
    assert not ok_bc


def test_wave12_json_artifact_integrity() -> None:
    assert WAVE12_JSON.exists(), "data/campaign_200/wave_12.json must be generated!"
    data = json.loads(WAVE12_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_12"
    assert data["campaign"] == "campaign_200"
    assert data["hypotheses_count"] == 10
    assert data["all_sat_witnesses_verified"] is True
    assert data["all_resolution_traces_verified"] is True
    assert data["all_res2_proofs_verified"] is True

    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(133, 143)]
    valid_statuses = {"confirmed", "partial", "surprising_twist", "refuted"}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) > 0
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 20
