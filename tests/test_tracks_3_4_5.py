"""Unit, parity, proof-verification, and scientific invariant tests for Tracks 3, 4, and 5."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.lp_vs_ilp_sat import (
    analyze_vertex_cover_gap,
    build_klee_minty_lp,
    encode_cnf_to_lp,
    evaluate_half_integral_lp_trap,
    exact_maxsat_ilp_opt,
    generate_k3_2coloring_cnf,
    is_lp_point_feasible,
    make_complete_graph,
    make_cycle_graph,
    run_klee_minty_demo,
    run_track5_experiments,
    solve_standard_max_lp_simplex,
)
from pnp_lab.case_studies.sat3.cdcl_proof_logger import (
    encode_at_most_one_sinz,
    generate_grotzsch_3coloring,
    generate_php_general,
    run_track4_experiments,
    solve_cdcl_with_proof,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_random_3sat,
    reduce_3coloring_to_3sat,
)
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
from pnp_lab.case_studies.sat3.solvers.matmul import solve_matmul
from pnp_lab.case_studies.sat3.solvers.survey_prop import (
    run_survey_propagation,
    run_track3_experiments,
    solve_survey_prop,
)
from pnp_lab.case_studies.sat3.verifier import verify_solution


# ===========================================================================
# Track 3 Tests: Survey Propagation (1-RSB) & Survey-Inspired Decimation
# ===========================================================================


def test_sp_bias_simplex_invariants_and_unit_forcing() -> None:
    # Formula forcing x_1 = True and x_2 = False via unit clauses
    cnf = [(1,), (-2,), (1, 2, 3), (-1, 2, 3)]
    res = run_survey_propagation(cnf, 3, max_iters=100, tol=1e-6, seed=7)
    assert res.converged
    assert not res.contradiction_detected
    for v, (wp, wn, w0) in res.biases.items():
        assert wp >= -1e-9 and wn >= -1e-9 and w0 >= -1e-9
        assert math.isclose(wp + wn + w0, 1.0, abs_tol=1e-6)
    # Unit clauses force x_1 -> True (W_1^+ = 1.0) and x_2 -> False (W_2^- = 1.0),
    # which in turn forces clause (-1, 2, 3) to send warning 1.0 to x_3 -> True!
    assert res.biases[1][0] > 0.999
    assert res.biases[2][1] > 0.999
    assert res.biases[3][0] > 0.999


def test_sp_empty_clause_and_empty_formula() -> None:
    res_empty_cnf = run_survey_propagation([], 4)
    assert res_empty_cnf.converged
    assert res_empty_cnf.max_eta == 0.0

    res_unsat = run_survey_propagation([()], 2)
    assert res_unsat.contradiction_detected
    sol, stats = solve_survey_prop([()], 2)
    assert sol is None
    assert stats["status"] == "unsat_empty_clause"


def test_sp_1rsb_clustering_onset_low_vs_high_alpha() -> None:
    """Verify SP collapses to paramagnetic trivial fixed point at alpha=2.5 vs non-trivial near 4.2."""
    low_cnf = generate_random_3sat(100, ratio=2.5, seed=77)
    low_res = run_survey_propagation(low_cnf, 100, max_iters=300, tol=1e-3, seed=77)
    assert low_res.converged
    assert low_res.mean_eta < 0.05

    high_cnfs = [generate_random_3sat(100, ratio=4.20, seed=s) for s in (101, 102, 103)]
    high_nontriv = [
        run_survey_propagation(c, 100, max_iters=350, tol=1e-3, seed=s + 5).nontrivial_edge_fraction
        for c, s in zip(high_cnfs, (101, 102, 103))
    ]
    assert max(high_nontriv) > low_res.nontrivial_edge_fraction


def test_sp_sid_never_lies_and_passes_verifier_across_50_seeds() -> None:
    """50-seed randomized check (n = 4..14): every SP+SID assignment passes `verify_solution`
    and never hallucinates a solution on UNSAT instances."""
    for idx in range(50):
        n_vars = 4 + (idx % 11)  # n = 4..14
        cnf = generate_random_3sat(n_vars, ratio=4.26, seed=2000 + idx)
        cdcl_sol, _ = solve_cdcl(cnf, n_vars)
        sp_sol, _ = solve_survey_prop(
            cnf, n_vars, finisher="cdcl", max_sp_iters=150, seed=idx + 1
        )
        if cdcl_sol is None:
            assert sp_sol is None, f"SP returned a fake witness on UNSAT seed {2000 + idx}"
        if sp_sol is not None:
            assert verify_solution(cnf, sp_sol), f"SP witness failed verifier on seed {2000 + idx}"


def test_sp_sid_solves_clustered_sat_instance_n80() -> None:
    """Confirm SP+SID+WalkSAT solves a verified SAT random 3-SAT instance at n=80, alpha=4.10."""
    solved_any = False
    for seed in range(500, 515):
        cnf = generate_random_3sat(80, ratio=4.10, seed=seed)
        sol, _ = solve_survey_prop(cnf, 80, finisher="walksat", walksat_max_flips=60000, seed=seed)
        if sol is not None:
            assert verify_solution(cnf, sol)
            solved_any = True
            break
    assert solved_any


# ===========================================================================
# Track 4 Tests: 1-UIP CDCL Live Resolution Proof Logger & Encoding Redesign
# ===========================================================================


def test_cdcl_proof_logger_edge_cases() -> None:
    # Empty CNF -> SAT
    sol, trace, _ = solve_cdcl_with_proof([], 3)
    assert sol is not None and trace is None and verify_solution([], sol)

    # Direct empty clause -> UNSAT with empty trace
    sol, trace, _ = solve_cdcl_with_proof([()], 2)
    assert sol is None and trace == [] and verify_resolution_trace([()], trace)

    # Contradictory unit clauses -> 1-step resolution to ()
    cnf_unit = [(1,), (-1,)]
    sol, trace, _ = solve_cdcl_with_proof(cnf_unit, 1)
    assert sol is None and trace is not None
    assert len(trace) == 1
    assert verify_resolution_trace(cnf_unit, trace)

    # Duplicate-literal padded 3-SAT (K_4 3-Coloring -> UNSAT)
    k4_edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    k4_cnf, k4_n = reduce_3coloring_to_3sat(4, k4_edges)
    sol, trace, _ = solve_cdcl_with_proof(k4_cnf, k4_n)
    assert sol is None and trace is not None
    assert verify_resolution_trace(k4_cnf, trace)


@pytest.mark.parametrize("n_holes", [2, 3, 4])
def test_cdcl_proof_logger_php_verified(n_holes: int) -> None:
    cnf, n_vars = generate_php(n_holes)
    sol, trace, stats = solve_cdcl_with_proof(cnf, n_vars, verify_proof=True)
    assert sol is None
    assert trace is not None and len(trace) > 0
    assert verify_resolution_trace(cnf, trace)
    assert stats["resolution_steps"] == len(trace)


def test_cdcl_proof_logger_50_seed_parity_and_100pct_verified() -> None:
    """Invariant 2 parity: 100% agreement with `solve_cdcl`, `solve_backtracking`, and
    `solve_matmul` (n <= 12) across 50 randomized seeds (n = 4..14), with 100% verified traces."""
    unsat_checked = 0
    sat_checked = 0
    for idx in range(50):
        n_vars = 4 + (idx % 11)  # n = 4..14
        cnf = generate_random_3sat(n_vars, ratio=4.26, seed=3000 + idx)

        sol_proof, trace, _ = solve_cdcl_with_proof(cnf, n_vars, verify_proof=True)
        sol_cdcl, _ = solve_cdcl(cnf, n_vars)
        sol_dpll, _ = solve_backtracking(cnf, n_vars)

        is_sat = sol_proof is not None
        assert is_sat == (sol_cdcl is not None)
        assert is_sat == (sol_dpll is not None)
        if n_vars <= 12:
            sol_mm, _ = solve_matmul(cnf, n_vars)
            assert is_sat == (sol_mm is not None)

        if is_sat:
            assert sol_proof is not None and verify_solution(cnf, sol_proof)
            assert trace is None
            sat_checked += 1
        else:
            assert trace is not None
            assert verify_resolution_trace(cnf, trace)
            unsat_checked += 1

    assert sat_checked > 0 and unsat_checked > 0


def test_sinz_amo_exact_cardinality_semantics() -> None:
    """Verify Sinz AMO encoding allows weight <= 1 and forbids weight >= 2 for k = 4 literals."""
    lits = [1, 2, 3, 4]
    amo_clauses, next_v = encode_at_most_one_sinz(lits, 5)
    n_total = next_v - 1
    assert len(amo_clauses) == 3 * 4 - 4  # 8 clauses

    # Weight 0 and weight 1 must be SAT
    for forced in ([(-1,), (-2,), (-3,), (-4,)], [(1,), (-2,), (-3,), (-4,)], [(-1,), (-2,), (3,), (-4,)]):
        sol, _, _ = solve_cdcl_with_proof(amo_clauses + list(forced), n_total)
        assert sol is not None and verify_solution(amo_clauses + list(forced), sol)

    # Weight 2 must be UNSAT with verified proof
    for pair in ([(1,), (2,)], [(1,), (4,)], [(2,), (3,)]):
        sol, trace, _ = solve_cdcl_with_proof(amo_clauses + pair, n_total)
        assert sol is None and trace is not None
        assert verify_resolution_trace(amo_clauses + pair, trace)


def test_php_encoding_equisatisfiability_and_redesign_speedup() -> None:
    """All 3 PHP encodings agree on SAT PHP(n, n) and UNSAT PHP(n+1, n), while symmetry-broken
    Sinz drastically compresses conflicts and verified proof length on PHP_5."""
    for n in (3, 4):
        for enc in ("naive_pairwise", "sinz_amo", "symmetry_broken_sinz"):
            cnf, n_vars = generate_php_general(n, n_pigeons=n, encoding=enc)
            sol, trace, _ = solve_cdcl_with_proof(cnf, n_vars)
            assert sol is not None and trace is None
            assert verify_solution(cnf, sol)

    cnf_naive, nv_naive = generate_php_general(5, encoding="naive_pairwise")
    sol_n, trace_n, stats_n = solve_cdcl_with_proof(cnf_naive, nv_naive)
    assert sol_n is None and trace_n is not None and verify_resolution_trace(cnf_naive, trace_n)

    cnf_sym, nv_sym = generate_php_general(5, encoding="symmetry_broken_sinz")
    sol_s, trace_s, stats_s = solve_cdcl_with_proof(cnf_sym, nv_sym)
    assert sol_s is None and trace_s is not None and verify_resolution_trace(cnf_sym, trace_s)

    assert len(trace_s) < len(trace_n)
    assert stats_s["conflicts"] < stats_n["conflicts"]


def test_grotzsch_m4_3coloring_both_unsat_verified() -> None:
    cnf_naive, nv_n = generate_grotzsch_3coloring(break_symmetry=False)
    sol_n, trace_n, _ = solve_cdcl_with_proof(cnf_naive, nv_n)
    assert sol_n is None and trace_n is not None and verify_resolution_trace(cnf_naive, trace_n)

    cnf_sym, nv_s = generate_grotzsch_3coloring(break_symmetry=True)
    sol_s, trace_s, _ = solve_cdcl_with_proof(cnf_sym, nv_s)
    assert sol_s is None and trace_s is not None and verify_resolution_trace(cnf_sym, trace_s)


# ===========================================================================
# Track 5 Tests: LP vs. 0/1 ILP, Half-Integral Trap & Klee-Minty Polytope
# ===========================================================================


def test_cnf_to_lp_matches_boolean_assignments_and_half_integral_trap() -> None:
    # A SAT assignment must satisfy A x >= b; an empty clause must fail LP feasibility
    cnf_sat = [(1, -2, 3), (-1, 2, -3)]
    A, b = encode_cnf_to_lp(cnf_sat, 3)
    assert is_lp_point_feasible(A, b, np.array([1.0, 0.0, 0.0]))
    assert is_lp_point_feasible(A, b, np.array([0.5, 0.5, 0.5]))

    A_empty, b_empty = encode_cnf_to_lp([()], 2)
    assert not is_lp_point_feasible(A_empty, b_empty, np.array([0.5, 0.5]))

    # Half-Integral LP Trap on provably UNSAT formulas: K3 2-Coloring, PHP_3, PHP_5, random alpha=6.0
    k3_cnf, k3_n = generate_k3_2coloring_cnf()
    k3_trap = evaluate_half_integral_lp_trap("K3_2Col", k3_cnf, k3_n)
    assert k3_trap["lp_half_integral_feasible"] is True
    assert k3_trap["ilp_satisfiable"] is False
    assert k3_trap["half_integral_trap_triggered"] is True
    assert int(k3_trap["ilp_exact_maxsat"]) < len(k3_cnf)

    php3_cnf, php3_n = generate_php(3)
    php3_trap = evaluate_half_integral_lp_trap("PHP_3", php3_cnf, php3_n)
    assert php3_trap["lp_half_integral_feasible"] is True
    assert php3_trap["ilp_satisfiable"] is False
    assert php3_trap["half_integral_trap_triggered"] is True

    php5_cnf, php5_n = generate_php(5)
    php5_trap = evaluate_half_integral_lp_trap("PHP_5", php5_cnf, php5_n, compute_exact_maxsat=False)
    assert php5_trap["lp_half_integral_feasible"] is True
    assert php5_trap["ilp_satisfiable"] is False

    # Random UNSAT 3-SAT at alpha = 6.0 has min slack = +0.5 at x = 0.5!
    rand_seed = 42
    rand_cnf = generate_random_3sat(14, ratio=6.0, seed=rand_seed)
    while solve_cdcl(rand_cnf, 14)[0] is not None:
        rand_seed += 1
        rand_cnf = generate_random_3sat(14, ratio=6.0, seed=rand_seed)
    rand_trap = evaluate_half_integral_lp_trap("Rand3SAT", rand_cnf, 14)
    assert rand_trap["lp_half_integral_feasible"] is True
    assert math.isclose(float(rand_trap["lp_min_slack_at_half"]), 0.5, abs_tol=1e-6)
    assert rand_trap["ilp_satisfiable"] is False
    assert exact_maxsat_ilp_opt(rand_cnf, 14) < len(rand_cnf)


def test_vertex_cover_lp_vs_ilp_exact_integrality_gaps() -> None:
    expected = [
        ("C4", make_cycle_graph(4), 2.0, 2, 1.0),
        ("C3", make_cycle_graph(3), 1.5, 2, 4.0 / 3.0),
        ("C5", make_cycle_graph(5), 2.5, 3, 6.0 / 5.0),
        ("C7", make_cycle_graph(7), 3.5, 4, 8.0 / 7.0),
        ("K4", make_complete_graph(4), 2.0, 3, 1.5),
        ("K5", make_complete_graph(5), 2.5, 4, 1.6),
        ("K6", make_complete_graph(6), 3.0, 5, 5.0 / 3.0),
    ]
    for name, (n_v, edges), exp_lp, exp_ilp, exp_gap in expected:
        res = analyze_vertex_cover_gap(name, n_v, edges)
        assert res["primal_feasible"] is True
        assert res["dual_feasible"] is True
        assert float(res["duality_gap"]) < 1e-9
        assert math.isclose(float(res["lp_opt"]), exp_lp, abs_tol=1e-6)
        assert int(res["ilp_opt"]) == exp_ilp
        assert math.isclose(float(res["integrality_gap"]), exp_gap, abs_tol=1e-5)


@pytest.mark.parametrize("d", [3, 4, 5, 6, 7, 8])
def test_klee_minty_cube_exact_exponential_simplex_pivots(d: int) -> None:
    """Dantzig's rule must take EXACTLY 2^d - 1 pivots on the d-dim Klee-Minty cube
    while reaching the exact optimal vertex (0, ..., 0, 9^(d-1)) of Hirsch diameter d."""
    res = run_klee_minty_demo(d, base=3.0)
    assert res["hirsch_graph_diameter"] == d
    assert res["shortest_edge_path_origin_to_opt"] == 1
    assert res["dantzig_simplex_pivots"] == (1 << d) - 1
    assert res["hit_exact_exponential_bound"] is True
    assert res["vertex_matches_exact_optimum"] is True
    assert math.isclose(
        float(res["optimal_value"]), float(9 ** (d - 1)), rel_tol=1e-7
    )


def test_simplex_solver_basic_lp_and_unbounded() -> None:
    # max 3x + 2y s.t. x + y <= 4, x <= 2, y <= 3, x,y >= 0 -> opt at (2, 2), val = 10
    c = np.array([3.0, 2.0])
    A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    b = np.array([4.0, 2.0, 3.0])
    res = solve_standard_max_lp_simplex(c, A, b, pivot_rule="dantzig")
    assert res.status == "optimal"
    assert math.isclose(res.optimal_value, 10.0, abs_tol=1e-8)
    assert np.allclose(res.primal_x, [2.0, 2.0], atol=1e-8)

    # Klee-Minty matrix shape sanity
    km_c, km_A, km_b = build_klee_minty_lp(4, base=3.0)
    assert km_c.shape == (4,) and km_A.shape == (4, 4) and km_b.shape == (4,)


def test_experiment_runners_return_json_serializable_dicts() -> None:
    """Smoke-test JSON serializability of Track 4 and Track 5 runners (Track 3 tested separately)."""
    r5 = run_track5_experiments()
    assert json.loads(json.dumps(r5))["track"] == "track5_lp_vs_ilp_sat"
    assert len(r5["klee_minty_simplex_vs_diameter"]) == 6

    r4 = run_track4_experiments()
    assert json.loads(json.dumps(r4))["track"] == "track4_cdcl_proof_logger"
    assert r4["random_3sat_verification"]["total_seeds"] == 30
    assert (
        r4["random_3sat_verification"]["unsat_proofs_verified"]
        == r4["random_3sat_verification"]["unsat_count"]
    )
