"""Fast automated verification & unit tests for Wave 14 (`H-153`..`H-162`).

Strictly budgeted to run in < 2.0 seconds total under `.venv/bin/pytest`.
Verifies exact mathematical invariants across all 10 Wave 14 tracks:
  - H-153: 2D Sperner boundary validation, odd panchromatic parity, 0-cycle PPAD walk
           (random vs. Theta(N^2) adversarial snake path)
  - H-154: Exact `Fraction` Lemke-Howson (0 regret on classic, random, AND degenerate
           |I| != |J| bimatrix games) & support-enumeration parity
  - H-155: Zero-sum minimax LP strong duality (gap <= 1e-9, unique value) vs. general-sum
           multi-equilibrium non-uniqueness & Wilson's Oddness Theorem
  - H-156: Exact brute-force Max-3SAT / Max-3XOR, deterministic >= 7/8 & >= 1/2
           conditional-expectation guarantees, and WalkSAT soundness
  - H-157: Goemans-Williamson SDP factorization `||V^T V - X||_F < 1e-6`, analytic >= 0.87856,
           and direct cut verification
  - H-158: 4SUM MITM O(N^2) vs. O(N^3)/O(N^4) YES/NO parity & exact (min, +) vs. FFT conv
  - H-159: Exact APSP BFS vs. 2-BFS on SETH diameter-3 traps & OMv online/batched parity
  - H-160: Exact unitary statevector Grover (`| ||psi||_2 - 1 | < 1e-12`, analytic formula
           match `< 1e-12`, and `verify_solution` on decoded witness)
  - H-161: Exact `np.linalg.eigh` Adiabatic Hamiltonian driver spectrum & 2-valley trap
           spectral gap collapse vs. easy funnel
  - H-162: Exhaustive Myhill-Nerode `F_0` fooling set, HyperLogLog, & Count-Min Sketch
           zero-underestimate invariant
  - Live JSON integrity of `data/campaign_200/wave_14.json`
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.lp_vs_ilp_sat import (
    make_complete_graph,
    make_cycle_graph,
)
from pnp_lab.case_studies.algebraic.wave07_convex_and_games import (
    solve_maxcut_gw_sdp,
    solve_maxcut_ilp_exact,
)
from pnp_lab.case_studies.algebraic.wave14_ppad_pcp_quantum import (
    benchmark_omv_online_vs_batched,
    build_transverse_driver_hamiltonian,
    compute_adiabatic_spectral_gap,
    construct_2valley_3sat_trap,
    construct_diameter3_trap,
    count_min_sketch_eval,
    count_satisfied_3sat,
    count_satisfied_3xor,
    evaluate_gw_hyperplane_rounding,
    exact_graph_diameter_apsp,
    exact_max_3sat_bruteforce,
    exact_max_3xor_bruteforce,
    find_unique_solution_3sat,
    follow_sperner_ppad_path,
    generate_random_3regular_graph,
    generate_random_bimatrix_game,
    generate_sperner_random_grid,
    generate_sperner_snake_grid,
    heuristic_2bfs_diameter,
    hyperloglog_estimate,
    min_plus_conv_exact_ref,
    min_plus_conv_vectorized,
    run_grover_statevector_exact,
    scan_all_panchromatic_triangles,
    solve_4sum_cubic_n3,
    solve_4sum_mitm_n2,
    solve_4sum_naive_n4,
    solve_lemke_howson_exact,
    solve_max_3sat_cond_exp,
    solve_max_3sat_walksat,
    solve_max_3xor_cond_exp,
    solve_max_3xor_walksat,
    solve_nash_support_enumeration_exact,
    solve_zero_sum_minimax_lp,
    standard_fft_conv,
    to_fraction_matrix,
    verify_f0_streaming_fooling_set,
    verify_nash_equilibrium_exact,
    verify_sperner_boundary,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_random_3sat,
    generate_random_3xorsat,
)
from pnp_lab.case_studies.sat3.solvers.matmul import count_matmul


def test_h153_sperner_ppad_random_and_snake() -> None:
    for N in (8, 16):
        rand_grid = generate_sperner_random_grid(N, seed=42 + N)
        assert verify_sperner_boundary(N, rand_grid)
        res_r = follow_sperner_ppad_path(N, rand_grid)
        pan_r = scan_all_panchromatic_triangles(N, rand_grid)
        assert res_r["verified_panchromatic"] and res_r["cycles_detected"] == 0
        assert res_r["panchromatic_triangle"] in pan_r
        assert len(pan_r) % 2 == 1  # Sperner odd-parity theorem

        snake_grid = generate_sperner_snake_grid(N)
        assert verify_sperner_boundary(N, snake_grid)
        res_s = follow_sperner_ppad_path(N, snake_grid)
        pan_s = scan_all_panchromatic_triangles(N, snake_grid)
        assert res_s["verified_panchromatic"] and res_s["cycles_detected"] == 0
        assert len(pan_s) == 1 and res_s["panchromatic_triangle"] == pan_s[0]
        assert float(res_s["fraction_visited"]) > 0.50


def test_h154_lemke_howson_exact_and_degenerate() -> None:
    # Battle of the Sexes: 3 exact equilibria
    A_bos = to_fraction_matrix([[3, 0], [0, 2]])
    B_bos = to_fraction_matrix([[2, 0], [0, 3]])
    se_bos = solve_nash_support_enumeration_exact(A_bos, B_bos)
    assert len(se_bos) == 3
    for init_lbl in range(4):
        lh = solve_lemke_howson_exact(A_bos, B_bos, initial_label=init_lbl)
        assert lh["exact_zero_regret"]
        assert verify_nash_equilibrium_exact(A_bos, B_bos, lh["p"], lh["q"])["verified"]

    # Rock-Paper-Scissors: unique (1/3, 1/3, 1/3)
    A_rps = to_fraction_matrix([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    B_rps = to_fraction_matrix([[0, 1, -1], [-1, 0, 1], [1, -1, 0]])
    lh_rps = solve_lemke_howson_exact(A_rps, B_rps, initial_label=0)
    assert lh_rps["p"] == [Fraction(1, 3)] * 3 and lh_rps["q"] == [Fraction(1, 3)] * 3

    # Generic 4x4 parity with support enumeration
    A4, B4 = generate_random_bimatrix_game(4, 4, seed=15401)
    lh4 = solve_lemke_howson_exact(A4, B4, initial_label=0)
    se4 = solve_nash_support_enumeration_exact(A4, B4)
    assert lh4["exact_zero_regret"]
    assert (tuple(lh4["p"]), tuple(lh4["q"])) in {(tuple(e["p"]), tuple(e["q"])) for e in se4}
    assert len(se4) % 2 == 1

    # Degenerate |I| != |J| game handled cleanly by lexicographic anti-cycling
    A_deg, B_deg = generate_random_bimatrix_game(3, 3, seed=15700, low=-15, high=15)
    lh_deg = solve_lemke_howson_exact(A_deg, B_deg, initial_label=0)
    assert lh_deg["exact_zero_regret"]


def test_h155_zerosum_minimax_duality_vs_generalsum() -> None:
    A_zs, B_zs = generate_random_bimatrix_game(4, 4, seed=15502, zero_sum=True)
    lp_info = solve_zero_sum_minimax_lp(A_zs)
    lh_zs = solve_lemke_howson_exact(A_zs, B_zs, initial_label=0)
    assert lp_info["verified"] and float(lp_info["minimax_gap"]) <= 1e-9
    assert abs(float(lp_info["v_row"]) - float(lh_zs["row_payoff"])) < 1e-9

    # General-sum game known to have >= 3 equilibria with differing social welfare
    A_gs, B_gs = generate_random_bimatrix_game(4, 4, seed=15552, zero_sum=False)
    se_gs = solve_nash_support_enumeration_exact(A_gs, B_gs)
    assert len(se_gs) >= 3 and len(se_gs) % 2 == 1
    welfares = {round(float(e["row_payoff"]) + float(e["col_payoff"]), 6) for e in se_gs}
    assert len(welfares) >= 2


def test_h156_pcp_cond_exp_guarantees_and_exact_opt() -> None:
    n = 10
    clauses = generate_random_3sat(n, ratio=10.0, seed=15601)
    opt_s, asgn_opt_s = exact_max_3sat_bruteforce(clauses, n)
    ce_s, asgn_ce_s = solve_max_3sat_cond_exp(clauses, n)
    ws_s, asgn_ws_s = solve_max_3sat_walksat(clauses, n, max_flips=100, seed=1)
    assert count_satisfied_3sat(clauses, asgn_opt_s) == opt_s
    assert count_satisfied_3sat(clauses, asgn_ce_s) == ce_s
    assert count_satisfied_3sat(clauses, asgn_ws_s) == ws_s
    assert ce_s >= math.ceil(0.875 * len(clauses)) and ce_s <= opt_s and ws_s <= opt_s

    eqs = generate_random_3xorsat(n, ratio=10.0, seed=15602, planted_sat=False)
    opt_x, asgn_opt_x = exact_max_3xor_bruteforce(eqs, n)
    ce_x, asgn_ce_x = solve_max_3xor_cond_exp(eqs, n)
    ws_x, asgn_ws_x = solve_max_3xor_walksat(eqs, n, max_flips=100, seed=2)
    assert count_satisfied_3xor(eqs, asgn_opt_x) == opt_x
    assert count_satisfied_3xor(eqs, asgn_ce_x) == ce_x
    assert count_satisfied_3xor(eqs, asgn_ws_x) == ws_x
    assert ce_x >= math.ceil(0.5 * len(eqs)) and ce_x <= opt_x and ws_x <= opt_x


def test_h157_gw_hyperplane_rounding_and_3regular() -> None:
    for name, nv, edges in [("C_5", *make_cycle_graph(5)), ("K_5", *make_complete_graph(5))]:
        opt, _ = solve_maxcut_ilp_exact(nv, edges)
        sdp = solve_maxcut_gw_sdp(nv, edges, max_iters=2000, tol=1e-7)
        assert sdp["certified"], name
        rnd = evaluate_gw_hyperplane_rounding(nv, edges, np.asarray(sdp["X_matrix"]), n_trials=50, seed=7)
        assert float(rnd["factor_recon_err"]) < 1e-6
        assert float(rnd["analytic_expected_cut"]) / float(sdp["sdp_primal_opt"]) >= 0.87856
        assert int(rnd["best_of_200_cut"]) <= opt

    n_r, ed_r = generate_random_3regular_graph(8, seed=157)
    deg = [0] * n_r
    for u, v in ed_r:
        deg[u] += 1
        deg[v] += 1
    assert all(d == 3 for d in deg) and len(ed_r) == 12


def test_h158_4sum_and_minplus_vs_fft() -> None:
    A = [4, 8, 12, 16, 20]
    B = [-4, 0, 4, 8, 12]
    C = [0, 4, 8, 12, 16]
    D_no = [1, 5, 9, 13, 17]
    assert solve_4sum_naive_n4(A, B, C, D_no) is None
    assert solve_4sum_cubic_n3(A, B, C, D_no) is None
    assert solve_4sum_mitm_n2(A, B, C, D_no) is None

    D_yes = [1, 5, 9, 13, -(20 + 12 + 16)]
    for solver in (solve_4sum_naive_n4, solve_4sum_cubic_n3, solve_4sum_mitm_n2):
        w = solver(A, B, C, D_yes)
        assert w is not None and A[w[0]] + B[w[1]] + C[w[2]] + D_yes[w[3]] == 0

    rng = np.random.default_rng(158)
    a = rng.integers(0, 50, size=32).astype(np.float64)
    b = rng.integers(0, 50, size=32).astype(np.float64)
    assert np.allclose(min_plus_conv_exact_ref(a, b), min_plus_conv_vectorized(a, b))
    assert np.allclose(standard_fft_conv(a, b), np.convolve(a, b), atol=1e-7)


def test_h159_diameter3_trap_and_omv_parity() -> None:
    n_t, ed_t = construct_diameter3_trap(k_core=10, k_decoys=10)
    assert exact_graph_diameter_apsp(n_t, ed_t) == 3
    assert heuristic_2bfs_diameter(n_t, ed_t, start=0) == 2

    omv = benchmark_omv_online_vs_batched(n=32, seed=159)
    assert omv["exact_parity"] is True


def test_h160_grover_unitarity_and_analytic_match() -> None:
    clauses, _, _ = find_unique_solution_3sat(8, ratio=4.5, seed_start=16800)
    res = run_grover_statevector_exact(clauses, 8)
    assert res["k_opt_queries"] == 12
    assert float(res["success_prob_sim"]) >= 0.999
    assert float(res["max_unitarity_err"]) < 1e-12
    assert float(res["max_analytic_err"]) < 1e-12
    assert res["peak_state_verified_sat"] is True


def test_h161_adiabatic_gap_collapse_small_n6() -> None:
    n = 6
    H_B = build_transverse_driver_hamiltonian(n)
    funnel_clauses = [(v, v, v) for v in range(1, n + 1)]
    trap_clauses = construct_2valley_3sat_trap(n)
    cnt, _ = count_matmul(trap_clauses, n)
    assert cnt == 1

    funnel_gap = compute_adiabatic_spectral_gap(funnel_clauses, n, H_B, n_grid=21)
    trap_gap = compute_adiabatic_spectral_gap(trap_clauses, n, H_B, n_grid=21)
    # Exact single-qubit transverse-field gap on uncoupled funnel is 1 / sqrt(2) ~= 0.7071
    assert abs(float(funnel_gap["delta_min_e1_e0"]) - math.sqrt(0.5)) < 1e-3
    assert float(trap_gap["delta_min_e1_e0"]) < 0.25 * float(funnel_gap["delta_min_e1_e0"])


def test_h162_streaming_fooling_set_hll_and_cms() -> None:
    lb = verify_f0_streaming_fooling_set(k_universe=6)
    assert lb["all_pairs_distinguished"] is True and lb["pairs_verified"] == 64 * 63 // 2

    rng = np.random.default_rng(162)
    base = np.arange(5000, dtype=np.uint64)
    stream = np.concatenate([base, rng.integers(0, 5000, size=15000, dtype=np.uint64)])
    hll = hyperloglog_estimate(stream, precision_p=8, seed=1)
    rel_err = abs(float(hll["estimate"]) - 5000.0) / 5000.0
    assert rel_err < 0.15

    zipf_s = rng.zipf(a=1.5, size=5000).astype(np.uint64)
    cms = count_min_sketch_eval(zipf_s, width_w=256, depth_d=4, seed=2)
    assert cms["no_underestimates_100pct"] is True


def test_wave14_json_artifact_integrity() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    json_path = repo_root / "data" / "campaign_200" / "wave_14.json"
    assert json_path.exists(), f"Missing {json_path}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_14"
    assert data["hypotheses_count"] == 10
    assert data["all_nash_exact_zero_regret"] is True
    assert data["all_sperner_verified"] is True
    assert data["all_quantum_unitary_verified"] is True
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(153, 163)]
    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) > 0
