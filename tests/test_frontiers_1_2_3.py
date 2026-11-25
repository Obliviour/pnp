"""Comprehensive unit, parity, certificate-verification, and adversarial tests for Frontiers #1, #2, #3."""

from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.lp_vs_ilp_sat import (
    encode_cnf_to_lp,
    generate_k3_2coloring_cnf,
    is_lp_point_feasible,
)
from pnp_lab.case_studies.algebraic.mean_payoff_games import (
    MPGThresholdCertificate,
    MeanPayoffGame,
    evaluate_positional_strategy_karp,
    generate_conp_certificate,
    generate_np_certificate,
    generate_random_mpg,
    karp_min_mean_cycle_scc,
    make_alternating_parity_reduced_game,
    make_fractional_value_game,
    make_non_ergodic_multi_value_game,
    make_two_cycle_choice_game,
    run_frontier3_experiments,
    solve_mean_payoff_game,
    verify_mpg_threshold_certificate,
)
from pnp_lab.case_studies.algebraic.sherali_adams_sos import (
    build_sherali_adams_degree2,
    check_lp_feasibility_phase1,
    check_sos_moment_matrix_psd,
    generate_all8_3cnf,
    generate_k3_2coloring_3var_cnf,
    generate_tseitin_5_width3_cnf,
    moment_indexing,
    php_symmetric_sa2_moments,
    run_frontier1_experiments,
    solve_sherali_adams_degree2,
    uniform_pseudo_moments,
    verify_pseudo_moments_sa2_and_sos,
)
from pnp_lab.case_studies.sat3.extended_resolution import (
    ExtDef,
    ExtResTrace,
    generate_cook_php_proof,
    run_frontier2_experiments,
    verify_ext_res_trace,
)
from pnp_lab.case_studies.sat3.hard_instances import (
    generate_php,
    generate_tseitin_3regular,
    generate_tseitin_cycle,
)
from pnp_lab.case_studies.sat3.proof_bridge import ResolutionStep
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl


# ===========================================================================
# Frontier #1 Tests: Sherali-Adams (RLT) Degree-2 & SoS PSD Moment Matrix
# ===========================================================================


def test_phase1_simplex_feasible_and_farkas_infeasible() -> None:
    # Feasible: x1 + x2 >= 2, x1 <= 1.5, x2 <= 1.5, x >= 0
    G_feas = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    h_feas = np.array([-2.0, 1.5, 1.5])
    res_f = check_lp_feasibility_phase1(G_feas, h_feas)
    assert res_f.feasible
    assert res_f.status == "feasible"
    assert res_f.certificate_verified
    assert res_f.primal_y is not None
    assert np.all(G_feas @ res_f.primal_y <= h_feas + 1e-6)

    # Infeasible: x1 + x2 >= 3, x1 <= 1, x2 <= 1, x >= 0
    G_inf = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    h_inf = np.array([-3.0, 1.0, 1.0])
    res_i = check_lp_feasibility_phase1(G_inf, h_inf)
    assert not res_i.feasible
    assert res_i.status == "infeasible"
    assert res_i.certificate_verified
    assert res_i.farkas_dual is not None
    assert float(h_inf @ res_i.farkas_dual) < -1e-6
    assert np.all(G_inf.T @ res_i.farkas_dual >= -1e-6)


def test_sa2_breaks_x_half_trap_on_k3_2coloring_3var_and_6var() -> None:
    # 3-var, 6-binary-clause K3 2-Coloring
    cnf3, n3 = generate_k3_2coloring_3var_cnf()
    assert n3 == 3 and len(cnf3) == 6
    A1, b1 = encode_cnf_to_lp(cnf3, n3)
    assert is_lp_point_feasible(A1, b1, np.full(n3, 0.5))
    assert solve_cdcl(cnf3, n3)[0] is None

    _, res3 = solve_sherali_adams_degree2(cnf3, n3)
    assert not res3.feasible
    assert res3.certificate_verified

    # 6-var, 12-binary-clause K3 2-Coloring (from Track 5)
    cnf6, n6 = generate_k3_2coloring_cnf()
    A6, b6 = encode_cnf_to_lp(cnf6, n6)
    assert is_lp_point_feasible(A6, b6, np.full(n6, 0.5))
    _, res6 = solve_sherali_adams_degree2(cnf6, n6)
    assert not res6.feasible
    assert res6.certificate_verified


def test_sa2_breaks_php2_and_tseitin_c5_width2() -> None:
    for cnf, n_vars in (generate_php(2), generate_tseitin_cycle(5)[0::2]):
        A1, b1 = encode_cnf_to_lp(cnf, n_vars)
        assert is_lp_point_feasible(A1, b1, np.full(n_vars, 0.5))
        assert solve_cdcl(cnf, n_vars)[0] is None
        _, res = solve_sherali_adams_degree2(cnf, n_vars)
        assert not res.feasible
        assert res.certificate_verified


def test_sa2_vs_sos_separation_on_php3() -> None:
    """PHP_3 fools Degree-2 Sherali-Adams LP, yet Degree-2 SoS PSD catches min_eig < 0."""
    cnf, n_vars = generate_php(3)
    assert solve_cdcl(cnf, n_vars)[0] is None

    # Phase-I Simplex confirms SA-2 polytope is genuinely feasible
    _, res = solve_sherali_adams_degree2(cnf, n_vars)
    assert res.feasible
    assert res.certificate_verified

    # Symmetric SA-2 pseudo-moment satisfies ALL SA-2 constraints with 0 violation,
    # yet its SoS moment matrix M_1(y) has a strictly negative eigenvalue (-1/6)!
    y_sym = php_symmetric_sa2_moments(3)
    chk = verify_pseudo_moments_sa2_and_sos(cnf, n_vars, y_sym)
    assert chk["sa2_feasible"] is True
    assert float(chk["max_sa2_violation"]) < 1e-9
    assert chk["sos_psd"]["is_psd"] is False
    assert float(chk["sos_psd"]["min_eigenvalue"]) < -0.1


def test_sa2_and_sos_fooled_by_width3_tseitin_and_all8cnf() -> None:
    """Illustrates Grigoriev/Schoenebeck degree lower bound: uniform pseudo-moments fool SA-2 & SoS-2."""
    ts5_cnf, ts5_n = generate_tseitin_5_width3_cnf()
    ts6_cnf, _, ts6_n = generate_tseitin_3regular(6, seed=42)
    all8_cnf, all8_n = generate_all8_3cnf()

    for cnf, n_vars in ((ts5_cnf, ts5_n), (ts6_cnf, ts6_n), (all8_cnf, all8_n)):
        # Ground truth: provably UNSAT!
        assert solve_cdcl(cnf, n_vars)[0] is None

        # Phase-I Simplex confirms SA-2 feasible
        _, res = solve_sherali_adams_degree2(cnf, n_vars)
        assert res.feasible
        assert res.certificate_verified

        # Canonical uniform pseudo-distribution (y_i = 1/2, y_{ij} = 1/4) satisfies EVERY SA-2
        # constraint AND has strictly positive definite M_1(y) > 0!
        y_unif = uniform_pseudo_moments(n_vars)
        chk = verify_pseudo_moments_sa2_and_sos(cnf, n_vars, y_unif)
        assert chk["sa2_feasible"] is True
        assert float(chk["max_sa2_violation"]) < 1e-9
        assert chk["sos_psd"]["is_psd"] is True
        assert chk["sos_psd"]["is_strictly_pd"] is True
        assert float(chk["sos_psd"]["min_eigenvalue"]) > 0.0


def test_sa2_soundness_on_sat_and_empty_clause() -> None:
    # SAT formula: (x1 OR x2) AND (-x1 OR x3) AND (-x2 OR -x3) -> e.g. x=(1, 0, 1)
    sat_cnf = [(1, 2), (-1, 3), (-2, -3)]
    n_vars = 3
    _, res = solve_sherali_adams_degree2(sat_cnf, n_vars)
    assert res.feasible
    assert res.certificate_verified

    # Lift exact 0/1 witness x = (1, 0, 1) to rank-1 moment vector -> must pass SA-2 AND PSD!
    n_mom, p2c = moment_indexing(n_vars)
    x_bin = [1.0, 0.0, 1.0]
    y_bin = np.zeros(n_mom, dtype=np.float64)
    for i in range(n_vars):
        y_bin[i] = x_bin[i]
    for (i, j), col in p2c.items():
        y_bin[col] = x_bin[i] * x_bin[j]
    chk = verify_pseudo_moments_sa2_and_sos(sat_cnf, n_vars, y_bin)
    assert chk["sa2_feasible"] is True
    assert chk["sos_psd"]["is_psd"] is True

    # Unit contradiction & empty clause -> strictly infeasible
    _, res_unit = solve_sherali_adams_degree2([(1,), (-1,)], 1)
    assert not res_unit.feasible
    assert res_unit.certificate_verified

    _, res_empty = solve_sherali_adams_degree2([()], 2)
    assert not res_empty.feasible


def test_run_frontier1_experiments_json_serializable() -> None:
    summary = run_frontier1_experiments()
    encoded = json.dumps(summary)
    assert len(encoded) > 100
    by_name = {row["instance"]: row for row in summary["instances"]}
    assert by_name["K3_2Coloring_3var"]["breaks_x_half_trap"] is True
    assert by_name["PHP_2"]["breaks_x_half_trap"] is True
    assert by_name["Tseitin_C5_Width2"]["breaks_x_half_trap"] is True
    assert by_name["PHP_3"]["sa2_feasible"] is True
    assert by_name["PHP_3"]["symmetric_pseudo_check"]["sos_is_psd"] is False
    assert by_name["Tseitin_5_Width3"]["uniform_pseudo_check"]["sos_is_strictly_pd"] is True
    assert by_name["all8CNF_Width3"]["uniform_pseudo_check"]["sos_is_strictly_pd"] is True


# ===========================================================================
# Frontier #2 Tests: Cook (1976) Polynomial Extended Resolution for PHP_n
# ===========================================================================


def test_extdef_tseitin_clauses_truth_table_equivalence() -> None:
    for op in ("OR", "AND"):
        for sign_a in (1, -1):
            for sign_b in (1, -1):
                ext = ExtDef(var=3, op=op, a=sign_a * 1, b=sign_b * 2)
                c1, c2, c3 = ext.defining_clauses()
                for x1 in (False, True):
                    for x2 in (False, True):
                        val_a = x1 if sign_a > 0 else (not x1)
                        val_b = x2 if sign_b > 0 else (not x2)
                        expected_z = (val_a or val_b) if op == "OR" else (val_a and val_b)
                        for z in (False, True):
                            assign = {1: x1, 2: x2, 3: z}
                            all_sat = all(
                                any(
                                    (assign[abs(l)] if l > 0 else (not assign[abs(l)]))
                                    for l in cl
                                )
                                for cl in (c1, c2, c3)
                            )
                            assert all_sat == (z == expected_z)


@pytest.mark.parametrize("n_holes", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_cook_php_proof_verified_for_n_1_through_10(n_holes: int) -> None:
    clauses, n_vars, trace = generate_cook_php_proof(n_holes)
    assert verify_ext_res_trace(clauses, n_vars, trace) is True
    expected_ext = (2 * (n_holes - 1) * n_holes * (n_holes + 1)) // 3
    assert trace.n_ext_vars == expected_ext
    # Verify strictly polynomial O(n^4) resolution step bound
    assert trace.n_res_steps <= 2 * (n_holes**4) + 2


def test_ext_res_verifier_rejects_all_adversarial_forgeries() -> None:
    clauses, n_vars, trace = generate_cook_php_proof(2)
    assert verify_ext_res_trace(clauses, n_vars, trace) is True

    # 1. Truncated trace not deriving empty clause ()
    truncated = ExtResTrace(
        steps=trace.steps[:-1],
        n_input_vars=n_vars,
        n_ext_vars=trace.n_ext_vars,
        n_res_steps=trace.n_res_steps - 1,
        n_total_clauses=trace.n_total_clauses - 1,
    )
    assert verify_ext_res_trace(clauses, n_vars, truncated) is False

    # 2. Non-fresh extension variable (reusing input var 1 instead of next_var = 7)
    bad_ext = ExtDef(var=1, op="AND", a=2, b=3)
    bad_trace_reuse = ExtResTrace(
        steps=(bad_ext,) + trace.steps[1:],
        n_input_vars=n_vars,
        n_ext_vars=trace.n_ext_vars,
        n_res_steps=trace.n_res_steps,
        n_total_clauses=trace.n_total_clauses,
    )
    assert verify_ext_res_trace(clauses, n_vars, bad_trace_reuse) is False

    # 3. Skipped variable ID (var=8 instead of 7)
    bad_ext_skip = ExtDef(var=8, op="AND", a=1, b=2)
    bad_trace_skip = ExtResTrace(
        steps=(bad_ext_skip,) + trace.steps[1:],
        n_input_vars=n_vars,
        n_ext_vars=trace.n_ext_vars,
        n_res_steps=trace.n_res_steps,
        n_total_clauses=trace.n_total_clauses,
    )
    assert verify_ext_res_trace(clauses, n_vars, bad_trace_skip) is False

    # 4. Forward reference in ExtDef (referencing var 7 inside var 7's definition)
    bad_ext_fwd = ExtDef(var=7, op="AND", a=7, b=1)
    bad_trace_fwd = ExtResTrace(
        steps=(bad_ext_fwd,) + trace.steps[1:],
        n_input_vars=n_vars,
        n_ext_vars=trace.n_ext_vars,
        n_res_steps=trace.n_res_steps,
        n_total_clauses=trace.n_total_clauses,
    )
    assert verify_ext_res_trace(clauses, n_vars, bad_trace_fwd) is False

    # 5. Tampered ResolutionStep with smuggled extra literal (weakening forgery)
    tampered_steps = list(trace.steps)
    for idx, st in enumerate(tampered_steps):
        if isinstance(st, ResolutionStep):
            tampered_steps[idx] = ResolutionStep(
                pivot=st.pivot,
                idx1=st.idx1,
                idx2=st.idx2,
                resolvent=st.resolvent + (1,),
            )
            break
    bad_trace_res = ExtResTrace(
        steps=tuple(tampered_steps),
        n_input_vars=n_vars,
        n_ext_vars=trace.n_ext_vars,
        n_res_steps=trace.n_res_steps,
        n_total_clauses=trace.n_total_clauses,
    )
    assert verify_ext_res_trace(clauses, n_vars, bad_trace_res) is False

    # 6. Input clauses claiming wrong n_vars (hiding an input variable so ExtDef would collide)
    assert verify_ext_res_trace(clauses, n_vars - 1, trace) is False


def test_run_frontier2_experiments_json_serializable() -> None:
    summary = run_frontier2_experiments(n_values=(2, 3, 4, 5, 6, 7, 8, 9, 10), cdcl_max_n=5)
    encoded = json.dumps(summary)
    assert len(encoded) > 100
    assert summary["all_verified"] is True
    assert len(summary["php_scaling"]) == 9
    for row in summary["php_scaling"]:
        assert row["verified"] is True
        assert row["ext_vars"] == row["formula_2_over_3_n3_ext_vars"]


# ===========================================================================
# Frontier #3 Tests: Turn-Based Mean-Payoff Games (NP cap coNP)
# ===========================================================================


def test_mpg_input_validation() -> None:
    # Out-degree 0 vertex rejected
    with pytest.raises(ValueError, match="out-degree 0"):
        MeanPayoffGame(n_vertices=2, owner=("MAX", "MIN"), edges=((0, 1, 5),))
    # Duplicate directed edge rejected
    with pytest.raises(ValueError, match="Duplicate"):
        MeanPayoffGame(
            n_vertices=2, owner=("MAX", "MIN"), edges=((0, 1, 5), (0, 1, 3), (1, 0, 1))
        )
    # Invalid owner rejected
    with pytest.raises(ValueError, match="Invalid owner"):
        MeanPayoffGame(n_vertices=1, owner=("DRAW",), edges=((0, 0, 1),))


def test_karp_min_mean_cycle_exact() -> None:
    # 3-cycle with weights 1, 2, 2 -> mean 5/3; competing 2-cycle 4, 4 -> mean 4
    nodes = [0, 1, 2]
    edges = [(0, 1, 1), (1, 2, 2), (2, 0, 2), (0, 2, 4), (2, 1, 4)]
    assert karp_min_mean_cycle_scc(nodes, edges) == Fraction(5, 3)


def test_classic_mpgs_exact_values_and_dual_certificates() -> None:
    # 1. Two-cycle choice game: nu(0) = 2, nu(1) = -2
    g1 = make_two_cycle_choice_game()
    sol1 = solve_mean_payoff_game(g1)
    assert sol1.values[0] == Fraction(2, 1)
    assert sol1.values[1] == Fraction(-2, 1)
    assert evaluate_positional_strategy_karp(g1, "MAX", sol1.sigma_max) == sol1.values
    assert evaluate_positional_strategy_karp(g1, "MIN", sol1.sigma_min) == sol1.values

    # 2. Parity-reduced game: ergodic exact rational 73/3 > 0 (MAX wins Parity!)
    g2 = make_alternating_parity_reduced_game()
    sol2 = solve_mean_payoff_game(g2)
    assert set(sol2.values.values()) == {Fraction(73, 3)}
    np_c2 = generate_np_certificate(g2, sol2.sigma_max, Fraction(73, 3))
    conp_c2 = generate_conp_certificate(g2, sol2.sigma_min, Fraction(73, 3))
    assert np_c2 is not None and conp_c2 is not None
    assert verify_mpg_threshold_certificate(g2, Fraction(73, 3), np_c2)[0] is True
    assert verify_mpg_threshold_certificate(g2, Fraction(73, 3), conp_c2)[0] is True

    # 3. Fractional value game: exact 5/3
    g3 = make_fractional_value_game()
    sol3 = solve_mean_payoff_game(g3)
    assert set(sol3.values.values()) == {Fraction(5, 3)}
    assert evaluate_positional_strategy_karp(g3, "MAX", sol3.sigma_max) == sol3.values
    assert evaluate_positional_strategy_karp(g3, "MIN", sol3.sigma_min) == sol3.values

    # 4. Non-ergodic multi-value game: nu(0) = 4, nu(2) = -2, nu(4) = -2
    g4 = make_non_ergodic_multi_value_game()
    sol4 = solve_mean_payoff_game(g4)
    assert sol4.values[0] == Fraction(4, 1)
    assert sol4.values[2] == Fraction(-2, 1)
    assert sol4.values[4] == Fraction(-2, 1)
    for start in (0, 2, 4):
        th = sol4.values[start]
        c_np = generate_np_certificate(g4, sol4.sigma_max, th, start_vertex=start)
        c_conp = generate_conp_certificate(g4, sol4.sigma_min, th, start_vertex=start)
        assert c_np is not None and c_conp is not None
        assert verify_mpg_threshold_certificate(g4, th, c_np, start_vertex=start)[0] is True
        assert verify_mpg_threshold_certificate(g4, th, c_conp, start_vertex=start)[0] is True


def test_random_mpgs_20_seeds_exact_karp_parity_and_np_cap_conp_certificates() -> None:
    """Stress test across 20 random 2-player MPGs: 100% Karp parity + exact Fraction dual proofs."""
    for idx in range(20):
        n_v = 4 + (idx % 10)  # |V| = 4..13
        g = generate_random_mpg(n_v, seed=1000 + idx, out_degree=3, weight_range=(-8, 8))
        sol = solve_mean_payoff_game(g)

        karp_max = evaluate_positional_strategy_karp(g, "MAX", sol.sigma_max)
        karp_min = evaluate_positional_strategy_karp(g, "MIN", sol.sigma_min)
        assert karp_max == sol.values
        assert karp_min == sol.values

        # Verify zero-gap NP + coNP certificates from EVERY starting vertex
        for s in range(n_v):
            th = sol.values[s]
            c_np = generate_np_certificate(g, sol.sigma_max, th, start_vertex=s)
            c_conp = generate_conp_certificate(g, sol.sigma_min, th, start_vertex=s)
            assert c_np is not None
            assert c_conp is not None
            assert verify_mpg_threshold_certificate(g, th, c_np, start_vertex=s)[0] is True
            assert verify_mpg_threshold_certificate(g, th, c_conp, start_vertex=s)[0] is True


def test_mpg_certificate_verifier_rejects_forgeries() -> None:
    g = make_fractional_value_game()
    sol = solve_mean_payoff_game(g)
    theta = Fraction(5, 3)

    np_cert = generate_np_certificate(g, sol.sigma_max, theta)
    conp_cert = generate_conp_certificate(g, sol.sigma_min, theta)
    assert np_cert is not None and conp_cert is not None

    # 1. Strictly tighter thresholds cannot be certified
    assert generate_np_certificate(g, sol.sigma_max, theta + Fraction(1, 10)) is None
    assert generate_conp_certificate(g, sol.sigma_min, theta - Fraction(1, 10)) is None

    # 2. Tampered threshold query mismatch rejected
    ok, _ = verify_mpg_threshold_certificate(g, theta + Fraction(1, 10), np_cert)
    assert ok is False

    # 3. Tampered potential rejected
    bad_pot = dict(np_cert.potential)
    bad_pot[0] = bad_pot[0] + Fraction(100, 1)
    tampered_pot_cert = MPGThresholdCertificate(
        kind="NP_GEQ", threshold=theta, strategy=np_cert.strategy, potential=bad_pot
    )
    assert verify_mpg_threshold_certificate(g, theta, tampered_pot_cert)[0] is False

    # 4. Illegal edge in strategy rejected
    bad_strat = dict(np_cert.strategy)
    bad_strat[0] = 4  # (0, 4) does not exist in make_fractional_value_game
    illegal_edge_cert = MPGThresholdCertificate(
        kind="NP_GEQ", threshold=theta, strategy=bad_strat, potential=np_cert.potential
    )
    assert verify_mpg_threshold_certificate(g, theta, illegal_edge_cert)[0] is False

    # 5. Missing strategy move rejected
    missing_strat = dict(conp_cert.strategy)
    del missing_strat[1]
    missing_cert = MPGThresholdCertificate(
        kind="coNP_LEQ", threshold=theta, strategy=missing_strat, potential=conp_cert.potential
    )
    assert verify_mpg_threshold_certificate(g, theta, missing_cert)[0] is False


def test_run_frontier3_experiments_json_serializable() -> None:
    summary = run_frontier3_experiments()
    encoded = json.dumps(summary)
    assert len(encoded) > 100
    assert summary["all_zero_gap_certified"] is True
    assert summary["all_karp_parity"] is True
    assert len(summary["benchmarks"]) == 9
    for row in summary["benchmarks"]:
        assert row["strict_gap_rejected"] is True
