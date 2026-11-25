"""Path 1 Tests: Proof-Guided CNF Encoding Discovery on Schur & Van der Waerden Numbers."""

from __future__ import annotations

import pytest

from pnp_lab.case_studies.sat3.cdcl_proof_logger import solve_cdcl_with_proof
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.schur_vdw_encodings import (
    compute_vdw_ap_degrees,
    extract_schur_coloring,
    extract_vdw_coloring,
    generate_schur_cnf,
    generate_vdw_cnf,
    profile_conflict_bottlenecks,
    run_path1_schur_vdw_experiments,
    schur_var,
    verify_schur_coloring,
    verify_vdw_coloring,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
from pnp_lab.case_studies.sat3.solvers.tilted_sat import solve_tilted_sat
from pnp_lab.case_studies.sat3.solvers.walksat import solve_walksat
from pnp_lab.case_studies.sat3.verifier import verify_solution


# ---------------------------------------------------------------------------
# 1. Input Validation & Structural Invariants
# ---------------------------------------------------------------------------


def test_generator_validation_and_large_schur4_structure() -> None:
    with pytest.raises(ValueError):
        generate_schur_cnf(0, 5)
    with pytest.raises(ValueError):
        generate_schur_cnf(3, 0)
    with pytest.raises(ValueError):
        generate_schur_cnf(3, 5, encoding="bogus")

    with pytest.raises(ValueError):
        generate_vdw_cnf(1, 3, 9)
    with pytest.raises(ValueError):
        generate_vdw_cnf(2, 1, 9)
    with pytest.raises(ValueError):
        generate_vdw_cnf(2, 3, 0)
    with pytest.raises(ValueError):
        generate_vdw_cnf(2, 3, 9, encoding="bogus")

    # S(4) = 44 structural generation check (fast even with proof_guided bounded profiler!)
    cl_b, nv_b, meta_b = generate_schur_cnf(4, 44, "baseline")
    cl_s, nv_s, meta_s = generate_schur_cnf(4, 44, "sym_broken")
    cl_p, nv_p, meta_p = generate_schur_cnf(4, 44, "proof_guided")
    assert nv_b == nv_s == nv_p == 4 * 44
    assert meta_b["n_schur_triples"] == meta_s["n_schur_triples"] == meta_p["n_schur_triples"]
    assert len(cl_b) < len(cl_s) <= len(cl_p)

    # 3-color VdW structural sanity check (W(3; 3, 3, 3) = 27; n=6 is easily SAT)
    cl_v3, nv_v3, _ = generate_vdw_cnf(3, 3, 6, "sym_broken")
    sol_v3, _ = solve_cdcl(cl_v3, nv_v3)
    assert sol_v3 is not None
    assert verify_solution(cl_v3, sol_v3)
    assert verify_vdw_coloring(extract_vdw_coloring(sol_v3, 3, 6), 3, 3, 6)


def test_semantic_verifiers_reject_invalid_colorings() -> None:
    # Monochromatic Schur triple (2, 2, 4) must be rejected
    assert not verify_schur_coloring({1: 0, 2: 1, 3: 0, 4: 1}, k_colors=2, n_max=4)
    # Valid S(2) = 4 coloring: 1->0, 2->1, 3->1, 4->0 (1+3=4 mixed, 2+2=4 mixed, 1+1=2 mixed)
    assert verify_schur_coloring({1: 0, 2: 1, 3: 1, 4: 0}, k_colors=2, n_max=4)

    # Monochromatic 3-AP (1, 3, 5) must be rejected
    assert not verify_vdw_coloring({1: 1, 2: 0, 3: 1, 4: 0, 5: 1}, r_colors=2, k_ap=3, n_max=5)
    # Valid 2-coloring of {1..5} without 3-AP
    assert verify_vdw_coloring({1: 1, 2: 1, 3: 0, 4: 0, 5: 1}, r_colors=2, k_ap=3, n_max=5)


# ---------------------------------------------------------------------------
# 2. Exact Schur Numbers: S(2)=4, S(3)=13 + Equisatisfiability & Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["baseline", "sym_broken", "proof_guided"])
def test_schur_s2_exact_threshold_and_parity(encoding: str) -> None:
    # n = 1..4 are SAT; n = 5 is UNSAT (S(2) = 4)
    for n_sat in range(1, 5):
        cl, nv, _ = generate_schur_cnf(2, n_sat, encoding=encoding)
        sol_proof, trace, _ = solve_cdcl_with_proof(cl, nv, verify_proof=True)
        sol_cdcl, _ = solve_cdcl(cl, nv)
        sol_dpll, _ = solve_backtracking(cl, nv)

        assert sol_proof is not None and trace is None
        assert sol_cdcl is not None and sol_dpll is not None
        for sol in (sol_proof, sol_cdcl, sol_dpll):
            assert verify_solution(cl, sol)
            col = extract_schur_coloring(sol, 2, n_sat)
            assert verify_schur_coloring(col, 2, n_sat)
            if encoding != "baseline":
                assert col[1] == 0
                if n_sat >= 2:
                    assert col[2] == 1

    # n = 5 UNSAT with verified Resolution proof
    cl5, nv5, _ = generate_schur_cnf(2, 5, encoding=encoding)
    sol5, trace5, _ = solve_cdcl_with_proof(cl5, nv5, verify_proof=True)
    sol5_cdcl, _ = solve_cdcl(cl5, nv5)
    sol5_dpll, _ = solve_backtracking(cl5, nv5)
    assert sol5 is None and sol5_cdcl is None and sol5_dpll is None
    assert trace5 is not None and verify_resolution_trace(cl5, trace5)


@pytest.mark.parametrize("encoding", ["baseline", "sym_broken", "proof_guided"])
def test_schur_s3_exact_threshold_and_semantic_truth(encoding: str) -> None:
    # S(3) = 13: n=13 SAT, n=14 UNSAT across all 3 equisatisfiable encodings
    cl13, nv13, _ = generate_schur_cnf(3, 13, encoding=encoding)
    sol13, trace13, _ = solve_cdcl_with_proof(cl13, nv13, verify_proof=True)
    sol13_fast, _ = solve_cdcl(cl13, nv13)
    assert sol13 is not None and trace13 is None and sol13_fast is not None

    for sol in (sol13, sol13_fast):
        assert verify_solution(cl13, sol)
        col = extract_schur_coloring(sol, 3, 13)
        assert verify_schur_coloring(col, 3, 13)
        if encoding != "baseline":
            # Exact-one (AMO) check + canonical first-use color ordering
            for i in range(1, 14):
                true_colors = [c for c in range(3) if sol[schur_var(i, c, 3)]]
                assert len(true_colors) == 1
            assert col[1] == 0 and col[2] == 1

    cl14, nv14, _ = generate_schur_cnf(3, 14, encoding=encoding)
    sol14, trace14, _ = solve_cdcl_with_proof(cl14, nv14, verify_proof=True)
    sol14_fast, _ = solve_cdcl(cl14, nv14)
    assert sol14 is None and sol14_fast is None
    assert trace14 is not None and verify_resolution_trace(cl14, trace14)


def test_schur_s3_sym_broken_preserves_sat_for_all_n_1_to_13() -> None:
    for n in range(1, 14):
        cl, nv, _ = generate_schur_cnf(3, n, encoding="sym_broken")
        sol, _ = solve_cdcl(cl, nv)
        assert sol is not None
        assert verify_solution(cl, sol)
        assert verify_schur_coloring(extract_schur_coloring(sol, 3, n), 3, n)


# ---------------------------------------------------------------------------
# 3. Exact Van der Waerden Numbers: W(2;3,3)=9, W(2;4,4)=35 + AP Geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["baseline", "sym_broken", "center_pin", "proof_guided"])
def test_vdw_w2_3_3_exact_threshold_and_parity(encoding: str) -> None:
    # W(2; 3, 3) = 9: n=8 SAT, n=9 UNSAT
    cl8, nv8, _ = generate_vdw_cnf(2, 3, 8, encoding=encoding)
    sol8, trace8, _ = solve_cdcl_with_proof(cl8, nv8, verify_proof=True)
    sol8_fast, _ = solve_cdcl(cl8, nv8)
    sol8_dpll, _ = solve_backtracking(cl8, nv8)
    assert sol8 is not None and trace8 is None and sol8_fast is not None and sol8_dpll is not None
    for sol in (sol8, sol8_fast, sol8_dpll):
        assert verify_solution(cl8, sol)
        assert verify_vdw_coloring(extract_vdw_coloring(sol, 2, 8), 2, 3, 8)

    cl9, nv9, _ = generate_vdw_cnf(2, 3, 9, encoding=encoding)
    sol9, trace9, _ = solve_cdcl_with_proof(cl9, nv9, verify_proof=True)
    sol9_fast, _ = solve_cdcl(cl9, nv9)
    sol9_dpll, _ = solve_backtracking(cl9, nv9)
    assert sol9 is None and sol9_fast is None and sol9_dpll is None
    assert trace9 is not None and verify_resolution_trace(cl9, trace9)


@pytest.mark.parametrize("encoding", ["baseline", "sym_broken", "center_pin", "proof_guided"])
def test_vdw_w2_4_4_exact_threshold_and_parity(encoding: str) -> None:
    # W(2; 4, 4) = 35: n=34 SAT, n=35 UNSAT
    cl34, nv34, _ = generate_vdw_cnf(2, 4, 34, encoding=encoding)
    sol34, trace34, _ = solve_cdcl_with_proof(cl34, nv34, verify_proof=True)
    sol34_fast, _ = solve_cdcl(cl34, nv34)
    assert sol34 is not None and trace34 is None and sol34_fast is not None
    for sol in (sol34, sol34_fast):
        assert verify_solution(cl34, sol)
        assert verify_vdw_coloring(extract_vdw_coloring(sol, 2, 34), 2, 4, 34)

    cl35, nv35, _ = generate_vdw_cnf(2, 4, 35, encoding=encoding)
    sol35, trace35, _ = solve_cdcl_with_proof(cl35, nv35, verify_proof=True)
    sol35_fast, _ = solve_cdcl(cl35, nv35)
    assert sol35 is None and sol35_fast is None
    assert trace35 is not None and verify_resolution_trace(cl35, trace35)


def test_vdw_ap_incidence_degree_geometry() -> None:
    # For 3-APs (n=9), exact midpoint 5 uniquely maximizes AP degree (8 vs 4 at edge 1)
    deg9 = compute_vdw_ap_degrees(3, 9)
    assert deg9[1] == 4 and deg9[5] == 8
    assert [i for i, d in deg9.items() if d == max(deg9.values())] == [5]

    # For 4-APs (n=35), edge 1 has 11 APs, midpoint 18 has 26 APs, and true max (28 APs)
    # occurs at the 1/3, near-center, and 2/3 peaks [13, 17, 19, 23]!
    deg35 = compute_vdw_ap_degrees(4, 35)
    assert deg35[1] == 11
    assert deg35[18] == 26
    assert max(deg35.values()) == 28
    assert [i for i, d in deg35.items() if d == 28] == [13, 17, 19, 23]


# ---------------------------------------------------------------------------
# 4. Automated Conflict-Bottleneck Profiler Discoveries
# ---------------------------------------------------------------------------


def test_profiler_discovers_small_multiples_on_schur_and_central_core_on_vdw() -> None:
    # Schur(3, 14): profiler must automatically surface {1, 2, 3, 4} in top 5 UIP integers
    cl_s, nv_s, _ = generate_schur_cnf(3, 14, "baseline")
    prof_s = profile_conflict_bottlenecks(cl_s, nv_s, var_to_entity=lambda v: (v - 1) // 3 + 1)
    assert prof_s.satisfiable is False
    assert prof_s.conflicts > 0 and prof_s.resolution_steps > 0
    top5_schur = {row[0] for row in prof_s.top_entities[:5]}
    assert {1, 2, 3, 4}.issubset(top5_schur), f"Expected {{1,2,3,4}} in top 5, got {top5_schur}"

    # VdW(2; 4, 4, 35): profiler must automatically concentrate top 10 UIP integers in central core [13..23]
    cl_v, nv_v, _ = generate_vdw_cnf(2, 4, 35, "baseline")
    prof_v = profile_conflict_bottlenecks(cl_v, nv_v)
    assert prof_v.satisfiable is False
    top10_vdw = [row[0] for row in prof_v.top_entities[:10]]
    assert all(13 <= i <= 23 for i in top10_vdw), f"Expected central core [13..23], got {top10_vdw}"
    assert 18 in top10_vdw
    assert 1 not in top10_vdw and 35 not in top10_vdw

    # Bounded conflict cap works cleanly
    prof_cap = profile_conflict_bottlenecks(cl_v, nv_v, max_conflicts=25)
    assert prof_cap.satisfiable is None
    assert prof_cap.conflicts == 25


# ---------------------------------------------------------------------------
# 5. Empirical Encoding Speedup & Center-Pin vs. Edge-Pin Hypothesis
# ---------------------------------------------------------------------------


def test_proof_guided_strictly_improves_schur_and_vdw_unsat() -> None:
    # Schur(3, 14): baseline > sym_broken > proof_guided in conflicts & Resolution steps
    s_stats = {}
    for enc in ("baseline", "sym_broken", "proof_guided"):
        cl, nv, _ = generate_schur_cnf(3, 14, enc)
        sol, trace, st = solve_cdcl_with_proof(cl, nv, verify_proof=True)
        assert sol is None and trace is not None
        s_stats[enc] = st

    assert s_stats["proof_guided"]["conflicts"] < s_stats["sym_broken"]["conflicts"] < s_stats["baseline"]["conflicts"]
    assert (
        s_stats["proof_guided"]["resolution_steps"]
        < s_stats["sym_broken"]["resolution_steps"]
        < s_stats["baseline"]["resolution_steps"]
    )

    # VdW(2; 4, 4, 35): baseline > edge-pin (sym_broken) > center_pin > proof_guided!
    v_stats = {}
    for enc in ("baseline", "sym_broken", "center_pin", "proof_guided"):
        cl, nv, _ = generate_vdw_cnf(2, 4, 35, enc)
        sol, trace, st = solve_cdcl_with_proof(cl, nv, verify_proof=True)
        assert sol is None and trace is not None
        v_stats[enc] = st

    assert (
        v_stats["proof_guided"]["conflicts"]
        < v_stats["center_pin"]["conflicts"]
        < v_stats["sym_broken"]["conflicts"]
        < v_stats["baseline"]["conflicts"]
    )
    assert (
        v_stats["proof_guided"]["resolution_steps"]
        < v_stats["center_pin"]["resolution_steps"]
        < v_stats["sym_broken"]["resolution_steps"]
        < v_stats["baseline"]["resolution_steps"]
    )


# ---------------------------------------------------------------------------
# 6. Local Search & Continuous Solvers (WalkSAT + Tilted-SAT) on SAT Controls
# ---------------------------------------------------------------------------


def test_walksat_and_tilted_sat_solve_schur13_and_vdw34() -> None:
    cl_s13, nv_s13, _ = generate_schur_cnf(3, 13, "baseline")
    ws_s13, _ = solve_walksat(cl_s13, nv_s13, max_flips=20000, seed=42)
    assert ws_s13 is not None and verify_solution(cl_s13, ws_s13)
    assert verify_schur_coloring(extract_schur_coloring(ws_s13, 3, 13), 3, 13)

    ts_s13, _ = solve_tilted_sat(cl_s13, nv_s13, max_steps=6000, restarts=6, seed=42)
    assert ts_s13 is not None and verify_solution(cl_s13, ts_s13)
    assert verify_schur_coloring(extract_schur_coloring(ts_s13, 3, 13), 3, 13)

    cl_v34, nv_v34, _ = generate_vdw_cnf(2, 4, 34, "baseline")
    ws_v34, _ = solve_walksat(cl_v34, nv_v34, max_flips=20000, seed=42)
    assert ws_v34 is not None and verify_solution(cl_v34, ws_v34)
    assert verify_vdw_coloring(extract_vdw_coloring(ws_v34, 2, 34), 2, 4, 34)

    ts_v34, _ = solve_tilted_sat(cl_v34, nv_v34, max_steps=6000, restarts=6, seed=42)
    assert ts_v34 is not None and verify_solution(cl_v34, ts_v34)
    assert verify_vdw_coloring(extract_vdw_coloring(ts_v34, 2, 34), 2, 4, 34)


# ---------------------------------------------------------------------------
# 7. Full Benchmark Harness End-to-End Check
# ---------------------------------------------------------------------------


def test_run_path1_schur_vdw_experiments_end_to_end() -> None:
    report = run_path1_schur_vdw_experiments()
    assert report["total_elapsed_ms"] < 15000.0
    assert set(report["schur"].keys()) == {"Schur(2, 4)", "Schur(2, 5)", "Schur(3, 13)", "Schur(3, 14)"}
    assert set(report["vdw"].keys()) == {
        "VdW(2; 3, 3, 8)",
        "VdW(2; 3, 3, 9)",
        "VdW(2; 4, 4, 34)",
        "VdW(2; 4, 4, 35)",
    }
    assert report["vdw"]["VdW(2; 4, 4, 35)"]["proof_guided"]["meta"]["reflection_break_pair"] == (13, 23)
    assert report["local_search"]["Schur(3, 13) [baseline]"]["walksat"]["solved"] is True
    assert report["local_search"]["Schur(3, 13) [baseline]"]["tilted_sat"]["solved"] is True
    assert report["local_search"]["VdW(2; 4, 4, 34) [baseline]"]["walksat"]["solved"] is True
    assert report["local_search"]["VdW(2; 4, 4, 34) [baseline]"]["tilted_sat"]["solved"] is True
