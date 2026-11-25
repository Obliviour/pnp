"""Fast automated verification & unit tests for Wave 7 (`H-083`..`H-092`).

Designed to run in < 5 seconds total under `.venv/bin/pytest`.
Verifies exact mathematical invariants across:
  - Goemans-Williamson Max-Cut SDP & All-Pairs Metric LP primal-dual certificates (H-083)
  - Lovász theta SDP, Degree-2 SoS PSD moment matrix, Clique LP & eigenvalue parity (H-084)
  - 4-way Simplex pivot rules on Klee-Minty cubes with exact primal-dual verification (H-085)
  - Exact Fraction Strategy Improvement vs. Energy Progress & W-scaling invariance (H-086)
  - Parity Games <=_p Mean-Payoff Games: Zielonka vs. reduced MPG dual certificates (H-087)
  - Grigoriev Degree-2 SoS PD barrier on GF(2)-certified UNSAT 3-XOR-SAT (H-088)
  - Chvátal-Gomory Rank-1 blossom cut closing odd-cycle matching integrality gap (H-089)
  - Log-space unnormalized CTDS soundness (verified SAT + zero false SAT on UNSAT) (H-090)
  - Planted 3x4 Torus Tseitin XOR extraction & even-charge SAT control (H-091)
  - Exact active-row SA-2 solver parity against full Phase-I SA-2 & (2+p)-SAT generator (H-092)
  - Wave 7 JSON campaign artifact integrity (`data/campaign_100/wave_07.json`)
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.lp_vs_ilp_sat import (
    build_klee_minty_lp,
    make_complete_graph,
    make_cycle_graph,
)
from pnp_lab.case_studies.algebraic.mean_payoff_games import (
    MeanPayoffGame,
    generate_random_mpg,
    make_fractional_value_game,
    make_non_ergodic_multi_value_game,
    solve_mean_payoff_game,
)
from pnp_lab.case_studies.algebraic.sherali_adams_sos import (
    generate_k3_2coloring_3var_cnf,
    generate_tseitin_5_width3_cnf,
    solve_sherali_adams_degree2,
    uniform_pseudo_moments,
    verify_pseudo_moments_sa2_and_sos,
)
from pnp_lab.case_studies.algebraic.wave07_convex_and_games import (
    build_embedded_torus_tseitin_3sat,
    certify_mpg_dual_all_vertices,
    generate_odd_charge_3xor_unsat,
    generate_random_2_plus_p_sat,
    generate_random_parity_game,
    lovasz_theta_regular_eigenvalue_formula,
    make_petersen_graph,
    reduce_parity_to_mpg,
    run_h089_chvatal_gomory_blossom_cut,
    solve_ctds_logspace,
    solve_independent_set_exact,
    solve_independent_set_lp,
    solve_lovasz_theta_sdp,
    solve_lp_simplex_pivots,
    solve_maxcut_gw_sdp,
    solve_maxcut_ilp_exact,
    solve_maxcut_metric_lp,
    solve_mpg_strategy_improvement,
    solve_parity_game_zielonka,
    solve_sa2_exact_active_row,
    verify_lp_primal_dual,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.hybrid_parity import solve_hybrid_parity
from pnp_lab.case_studies.sat3.solvers.tilted_sat import generate_all8_cnf
from pnp_lab.case_studies.sat3.solvers.xor_gauss import solve_xor_gauss
from pnp_lab.case_studies.sat3.verifier import verify_solution


def test_h083_maxcut_gw_sdp_and_metric_lp_certificates() -> None:
    # Exact canonical checks: C_5, K_5, K_6, plus asymmetric non-regular graph
    cases = [
        ("C_5", *make_cycle_graph(5), 4, (25.0 + 5.0 * math.sqrt(5.0)) / 8.0),
        ("K_5", *make_complete_graph(5), 6, 6.25),
        ("K_6", *make_complete_graph(6), 9, 9.0),
    ]
    for name, nv, edges, exp_opt, exp_sdp in cases:
        opt, _ = solve_maxcut_ilp_exact(nv, edges)
        assert opt == exp_opt, name
        metric = solve_maxcut_metric_lp(nv, edges)
        assert metric["verified"] and float(metric["duality_gap"]) < 1e-6
        assert float(metric["metric_lp_opt"]) >= opt - 1e-6

        sdp = solve_maxcut_gw_sdp(nv, edges)
        assert sdp["certified"]
        assert float(sdp["primal_min_eig"]) >= -1e-7
        assert float(sdp["dual_min_eig"]) >= -1e-7
        assert float(sdp["duality_gap"]) < 1e-4
        assert abs(float(sdp["sdp_primal_opt"]) - exp_sdp) < 1e-4

    # General asymmetric non-regular graph (diamond + pendant edge)
    asym_edges = [(0, 1), (1, 2), (2, 0), (1, 3), (2, 3), (3, 4)]
    opt_a, _ = solve_maxcut_ilp_exact(5, asym_edges)
    sdp_a = solve_maxcut_gw_sdp(5, asym_edges)
    assert sdp_a["certified"]
    assert opt_a - 1e-6 <= float(sdp_a["sdp_primal_opt"]) <= len(asym_edges) + 1e-6


def test_h084_lovasz_theta_and_sos_moment_certificates() -> None:
    expected = [
        ("C_5", *make_cycle_graph(5), 2, 2.5, 2.5, math.sqrt(5.0)),
        ("K_5", *make_complete_graph(5), 1, 2.5, 1.0, 1.0),
        ("Petersen", *make_petersen_graph(), 4, 5.0, 5.0, 4.0),
        ("C_7", *make_cycle_graph(7), 3, 3.5, 3.5, 7.0 * math.cos(math.pi / 7.0) / (1.0 + math.cos(math.pi / 7.0))),
    ]
    for name, nv, edges, exp_alpha, exp_basic, exp_clique, exp_theta in expected:
        alpha, witness = solve_independent_set_exact(nv, edges)
        assert alpha == exp_alpha and len(witness) == exp_alpha, name
        blp = solve_independent_set_lp(nv, edges, use_cliques=False)
        clp = solve_independent_set_lp(nv, edges, use_cliques=True)
        assert blp["verified"] and abs(float(blp["lp_opt"]) - exp_basic) < 1e-6
        assert clp["verified"] and abs(float(clp["lp_opt"]) - exp_clique) < 1e-6

        sdp = solve_lovasz_theta_sdp(nv, edges)
        eig_th = lovasz_theta_regular_eigenvalue_formula(nv, edges)
        assert sdp["certified"] and sdp["sos_moment_psd"]
        assert float(sdp["primal_min_eig"]) >= -1e-7
        assert float(sdp["dual_min_eig"]) >= -1e-7
        assert float(sdp["sos_moment_min_eig"]) >= -1e-7
        assert abs(float(sdp["theta_primal"]) - exp_theta) < 1e-4
        assert abs(eig_th - exp_theta) < 1e-6


def test_h085_simplex_4_pivot_rules_klee_minty() -> None:
    for d in range(3, 7):
        c, A, b = build_klee_minty_lp(d, base=3.0)
        exp_opt = float(9 ** (d - 1))
        for rule in ("dantzig", "bland", "steepest_edge", "random_edge"):
            res = solve_lp_simplex_pivots(c, A, b, pivot_rule=rule, seed=700 + d)
            cert = verify_lp_primal_dual(c, A, b, res, tol=1e-6)
            assert cert["verified"], f"d={d}, rule={rule}, cert={cert}"
            assert abs(res.optimal_value - exp_opt) <= 1e-4
            if rule == "dantzig":
                assert res.pivots == (1 << d) - 1


def test_h086_strategy_improvement_parity_and_weight_invariance() -> None:
    # Non-ergodic multi-value & fractional games
    for g in (make_fractional_value_game(), make_non_ergodic_multi_value_game()):
        epm = solve_mean_payoff_game(g)
        si = solve_mpg_strategy_improvement(g)
        assert si.values == epm.values
        assert certify_mpg_dual_all_vertices(g, si.values, si.sigma_max, si.sigma_min)

    # Weight scaling invariance: 100x scaled weights must produce exact 100x values and IDENTICAL SI iters
    g_small = generate_random_mpg(8, seed=703, out_degree=3, weight_range=(-5, 5))
    g_big = MeanPayoffGame(
        n_vertices=g_small.n_vertices,
        owner=g_small.owner,
        edges=tuple((u, v, w * 100) for u, v, w in g_small.edges),
    )
    si_small = solve_mpg_strategy_improvement(g_small)
    si_big = solve_mpg_strategy_improvement(g_big)
    epm_small = solve_mean_payoff_game(g_small)
    assert si_small.values == epm_small.values
    assert si_small.iterations == si_big.iterations
    assert all(si_big.values[v] == 100 * si_small.values[v] for v in range(8))
    assert certify_mpg_dual_all_vertices(g_big, si_big.values, si_big.sigma_max, si_big.sigma_min)


def test_h087_parity_game_zielonka_vs_mpg_reduction() -> None:
    for idx in range(5):
        pg = generate_random_parity_game(6 + (idx % 2), max_prio=3, out_degree=2, seed=9870 + idx)
        z_even, z_odd = solve_parity_game_zielonka(pg)
        mpg = reduce_parity_to_mpg(pg)
        sol = solve_mean_payoff_game(mpg)
        assert all(val != Fraction(0) for val in sol.values.values())
        mpg_even = {v for v, val in sol.values.items() if val > 0}
        mpg_odd = {v for v, val in sol.values.items() if val < 0}
        assert z_even == mpg_even and z_odd == mpg_odd
        assert certify_mpg_dual_all_vertices(mpg, sol.values, sol.sigma_max, sol.sigma_min)


def test_h088_grigoriev_sos2_barrier_width3_3xor() -> None:
    for n_vars in (6, 8, 10):
        clauses, eqs = generate_odd_charge_3xor_unsat(n_vars, seed=9880 + n_vars)
        assert solve_xor_gauss(eqs, n_vars) is None
        y_unif = uniform_pseudo_moments(n_vars)
        chk = verify_pseudo_moments_sa2_and_sos(clauses, n_vars, y_unif)
        assert chk["sa2_feasible"] is True
        assert chk["sos_psd"]["is_strictly_pd"] is True  # type: ignore[index]
        assert float(chk["sos_psd"]["min_eigenvalue"]) > 0.0  # type: ignore[index]


def test_h089_chvatal_gomory_blossom_cut_odd_cycles() -> None:
    res = run_h089_chvatal_gomory_blossom_cut()
    assert res["status"] == "confirmed"
    assert res["metrics"]["all_gaps_closed_to_1_0"] is True  # type: ignore[index]
    assert res["metrics"]["all_simplex_primal_dual_verified"] is True  # type: ignore[index]


def test_h090_logspace_ctds_soundness_and_no_overflow() -> None:
    # SAT check: verified witness, zero overflow
    cnf_sat = generate_random_3sat(20, ratio=3.5, seed=9901)
    assert solve_cdcl(cnf_sat, 20)[0] is not None
    sol, stats = solve_ctds_logspace(cnf_sat, 20, max_steps=1500, restarts=3, seed=9901)
    assert sol is not None and verify_solution(cnf_sat, sol)
    assert stats["overflows"] == 0

    # UNSAT soundness check: zero false positives, zero overflow even under unbounded log_a growth
    all8, n_all8 = generate_all8_cnf(3)
    sol_u, stats_u = solve_ctds_logspace(all8, n_all8, max_steps=400, restarts=1, seed=9902)
    assert sol_u is None
    assert stats_u["overflows"] == 0
    assert float(stats_u["max_log_weight_span"]) >= 0.0


def test_h091_embedded_torus_xor_extraction() -> None:
    # Odd-charge 3x4 embedded torus: root-level XOR extraction certifies UNSAT immediately
    cnf_u, nv_u, info_u = build_embedded_torus_tseitin_3sat(
        3, 4, n_extra_vars=24, n_random_clauses=50, odd_charge=True, seed=9910
    )
    assert info_u["n_split_xor_equations"] == 24
    sol_h, st_h = solve_hybrid_parity(cnf_u, nv_u)
    assert sol_h is None
    assert st_h["xor_equations_found"] == 24
    assert st_h["decided_by"] == "gf2_gauss_unsat"

    # Even-charge SAT control: must find verified SAT witness!
    cnf_s, nv_s, _ = build_embedded_torus_tseitin_3sat(
        3, 4, n_extra_vars=24, n_random_clauses=50, odd_charge=False, seed=9911
    )
    sol_s, _ = solve_hybrid_parity(cnf_s, nv_s)
    assert sol_s is not None and verify_solution(cnf_s, sol_s)


def test_h092_active_row_sa2_exact_parity() -> None:
    # Exact parity against full solve_sherali_adams_degree2 on canonical + random (2+p)-SAT
    k3_cnf, k3_n = generate_k3_2coloring_3var_cnf()
    php2_cnf, php2_n = generate_php(2)
    ts5_cnf, ts5_n = generate_tseitin_5_width3_cnf()
    rand_2sat = generate_random_2_plus_p_sat(8, ratio=2.0, p=0.0, seed=9920)
    rand_mix = generate_random_2_plus_p_sat(8, ratio=2.5, p=0.4, seed=9921)

    for cnf, nv in (
        (k3_cnf, k3_n),
        (php2_cnf, php2_n),
        (ts5_cnf, ts5_n),
        (rand_2sat, 8),
        (rand_mix, 8),
    ):
        _, full_res = solve_sherali_adams_degree2(cnf, nv)
        _, fast_res = solve_sa2_exact_active_row(cnf, nv)
        assert fast_res.feasible == full_res.feasible
        assert fast_res.certificate_verified is True


def test_wave07_json_artifact_integrity() -> None:
    json_path = Path(__file__).resolve().parents[1] / "data" / "campaign_100" / "wave_07.json"
    assert json_path.exists(), f"Missing {json_path}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_07"
    assert data["hypotheses_count"] == 10
    assert data["all_lp_sdp_certified"] is True
    assert data["all_games_dual_certified"] is True
    assert data["all_sat_witnesses_verified"] is True

    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i:03d}" for i in range(83, 93)]
    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        assert isinstance(h["verdict_explanation"], str) and len(h["verdict_explanation"]) > 20
