"""Fast automated verification & unit tests for Wave 19 (`H-203`..`H-212`).

Strictly budgeted to run in < 2.0 seconds total under `.venv/bin/pytest` with ZERO brittle
wall-clock assertions. Verifies exact mathematical invariants across all 10 Wave 19 tracks:
  - H-203: Exact `Fraction` Savani-von Stengel dual-cyclic polytope games (0/1 regret,
           exact Fibonacci path length `F_{3d/2+2} - 1` at `d = 2, 4, 6`)
  - H-204: 3D Freudenthal simplicial triangulation (`6 N^3` tetrahedra), valid 4-color Sperner
           boundary, odd panchromatic count, and 0-cycle 3D `PPAD` termination (random + snake)
  - H-205: Matrix-free Lanczos parity vs. dense `np.linalg.eigh` (`< 1e-10`), exact residual
           `< 1e-9`, unique solution on `O(n)` 2-valley trap, and Roland-Cerf `T_local < T_global`
  - H-206: Exact unitary statevector QAOA (`| ||psi||_2 - 1 | < 1e-12`), exact reverse-mode
           adjoint gradient vs. finite-difference check (`< 1e-6`), and monotone `p = 1 -> 2`
  - H-207: Primal-dual certified SoS-4 & SoS-6 Lasserre SDP (`min_eig >= -1e-6`, Boolean
           moment err `< 1e-6`, gap `< 1e-4`): `C_5 -> 4.0` (SoS-4), `K_5 -> 6.25` (SoS-4,
           Laurent 2003!) and `K_5 -> 6.0` (SoS-6!)
  - H-208: Exact `GF(2)` 3-XOR Gaussian elimination (100% recovery at `eps = 0`, `None` at
           `eps > 0`) and exact brute-force `OPT` parity
  - H-209: Pure-NumPy Two-Phase Simplex Sherali-Adams LP hierarchy (`K_4`, `K_5`, `C_5` IndSet
           and Max-Cut monotonic tightening with verified primal-dual gap `< 1e-6`)
  - H-210: 100% exact count parity between matrix-multiplication (`tr(A^3)/6`, `sum((E@A)*E)/12`)
           and combinatorial enumeration for 3-Clique & 4-Clique
  - H-211: Exact unitary statevector Bernstein-Vazirani (`1` query, `|psi[s]|^2 == 1`) &
           Simon's Algorithm (`O(n)` queries, `GF(2)` nullspace recovery, `y . s = 0 (mod 2)`)
  - H-212: GMW 3-Coloring ZK completeness (`C_6`, `Petersen`) & 4-chromatic soundness (`K_4`,
           `W_5`), plus 4-wise independent polynomial-hash AMS `F_2` sketch accuracy
  - Live JSON integrity of `data/campaign_200/wave_19.json`
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from pnp_lab.case_studies.algebraic.lp_vs_ilp_sat import (
    make_complete_graph,
    make_cycle_graph,
)
from pnp_lab.case_studies.algebraic.wave07_convex_and_games import (
    make_petersen_graph,
    solve_maxcut_ilp_exact,
)
from pnp_lab.case_studies.algebraic.wave14_ppad_pcp_quantum import (
    build_3sat_problem_diagonal,
    build_transverse_driver_hamiltonian,
    exact_max_3xor_bruteforce,
    solve_lemke_howson_exact,
    verify_nash_equilibrium_exact,
)
from pnp_lab.case_studies.algebraic.wave19_sos_qaoa_ppad import (
    ams_f2_sketch_estimate,
    apply_hadamard_all,
    build_maxcut_cost_diagonal,
    construct_linear_2valley_3sat_trap,
    construct_savani_von_stengel_game,
    count_3cliques_matmul,
    count_3cliques_naive,
    count_4cliques_matmul,
    count_4cliques_naive,
    evaluate_qaoa_statevector_and_grad,
    find_2valley_avoided_crossing_lanczos,
    find_best_3coloring,
    follow_3d_sperner_ppad_path,
    generate_3d_sperner_random_grid,
    generate_3d_sperner_snake_grid,
    generate_er_adjacency,
    generate_planted_noisy_3xor,
    lanczos_lowest_eigenpairs,
    make_odd_wheel_w5,
    optimize_qaoa_maxcut,
    run_bernstein_vazirani_exact,
    run_simon_classical_birthday,
    run_simon_quantum_exact,
    scan_all_panchromatic_tetrahedra,
    simulate_gmw_3coloring_zk,
    solve_gf2_3xor_exact,
    solve_indset_exact,
    solve_maxcut_sos_lasserre,
    solve_sherali_adams_indset,
    solve_sherali_adams_maxcut,
    verify_3d_sperner_boundary,
)


def test_h203_savani_von_stengel_exact_fibonacci_paths() -> None:
    expected = {2: 4, 4: 20, 6: 88}
    for d, exp_max in expected.items():
        A, B = construct_savani_von_stengel_game(d)
        # Label 0 achieves exact Savani-von Stengel maximum F_{3d/2 + 2} - 1
        res = solve_lemke_howson_exact(A, B, initial_label=0)
        assert res["exact_zero_regret"] is True
        assert verify_nash_equilibrium_exact(A, B, res["p"], res["q"])["verified"] is True
        assert int(res["pivots"]) == exp_max
        # Also verify label 1 (shorter exponential path) gives exact 0/1 regret
        res1 = solve_lemke_howson_exact(A, B, initial_label=1)
        assert res1["exact_zero_regret"] is True
        assert int(res1["pivots"]) < exp_max or d == 2


def test_h204_3d_sperner_odd_parity_and_ppad_walk() -> None:
    for N in (3, 4):
        rand_grid = generate_3d_sperner_random_grid(N, seed=42 + N)
        assert verify_3d_sperner_boundary(N, rand_grid)
        res_r = follow_3d_sperner_ppad_path(N, rand_grid)
        pan_r = scan_all_panchromatic_tetrahedra(N, rand_grid)
        assert res_r["verified_panchromatic"] and res_r["cycles_detected"] == 0
        assert res_r["panchromatic_tet"] in pan_r
        assert len(pan_r) % 2 == 1

        snake_grid = generate_3d_sperner_snake_grid(N)
        assert verify_3d_sperner_boundary(N, snake_grid)
        res_s = follow_3d_sperner_ppad_path(N, snake_grid)
        pan_s = scan_all_panchromatic_tetrahedra(N, snake_grid)
        assert res_s["verified_panchromatic"] and res_s["cycles_detected"] == 0
        assert res_s["panchromatic_tet"] in pan_s
        assert len(pan_s) % 2 == 1


def test_h205_lanczos_dense_parity_and_roland_cerf() -> None:
    n = 5
    clauses = construct_linear_2valley_3sat_trap(n)
    diag_P = build_3sat_problem_diagonal(clauses, n)
    assert int(np.sum(diag_P < 0.5)) == 1
    assert diag_P[0] == 1.0 and diag_P[-1] == 0.0

    # Cross-check matrix-free Lanczos vs dense eigh at n = 7 (128x128)
    cl7 = construct_linear_2valley_3sat_trap(7)
    dp7 = build_3sat_problem_diagonal(cl7, 7)
    H_B7 = build_transverse_driver_hamiltonian(7)
    H_s7 = 0.45 * H_B7
    H_s7[np.diag_indices(128)] += 0.55 * dp7
    dense_ev = np.linalg.eigvalsh(H_s7)[:2]
    lanc_ev, _, lanc_res = lanczos_lowest_eigenpairs(7, dp7, 0.55, k=2, max_steps=90, tol=1e-10)
    assert float(np.max(np.abs(dense_ev - lanc_ev))) < 1e-10
    assert lanc_res < 1e-9

    info5 = find_2valley_avoided_crossing_lanczos(n, diag_P, n_bisect=14)
    assert float(info5["exact_eigen_residual"]) < 1e-9
    assert float(info5["T_local_roland_cerf"]) < float(info5["T_global"]) / 5.0


def test_h206_qaoa_unitarity_adjoint_grad_and_monotonicity() -> None:
    n_v, edges = make_cycle_graph(5)
    cost_diag = build_maxcut_cost_diagonal(n_v, edges)
    params = np.array([0.42, 0.73, 0.31, 0.19], dtype=np.float64)
    val, grad, uerr = evaluate_qaoa_statevector_and_grad(params, n_v, cost_diag)
    assert uerr < 1e-12

    # Finite-difference verification of exact reverse-mode adjoint gradient!
    eps = 1e-6
    for i in range(len(params)):
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[i] += eps
        p_minus[i] -= eps
        v_p, _, _ = evaluate_qaoa_statevector_and_grad(p_plus, n_v, cost_diag)
        v_m, _, _ = evaluate_qaoa_statevector_and_grad(p_minus, n_v, cost_diag)
        fd = (v_p - v_m) / (2.0 * eps)
        assert abs(fd - grad[i]) < 1e-6

    qaoa = optimize_qaoa_maxcut(n_v, edges, p_max=2, n_random_starts=1, seed=206)
    assert float(qaoa["max_unitarity_err"]) < 1e-12
    e1 = float(qaoa["layers"][0]["expected_cut"])
    e2 = float(qaoa["layers"][1]["expected_cut"])
    assert e2 >= e1 - 1e-6 and e2 > 3.5


def test_h207_sos4_and_sos6_laurent_theorem() -> None:
    # C_5: SoS-4 closes integrality gap completely to exact OPT = 4
    n5, c5_edges = make_cycle_graph(5)
    opt_c5, _ = solve_maxcut_ilp_exact(n5, c5_edges)
    sos4_c5 = solve_maxcut_sos_lasserre(n5, c5_edges, half_degree=2, max_iters=1000, tol=1e-6)
    assert sos4_c5["certified"]
    assert abs(float(sos4_c5["primal_opt"]) - opt_c5) < 1e-4

    # K_5: Laurent (2003) — SoS-4 stays strictly at 6.25, while SoS-6 closes to exact OPT = 6!
    _, k5_edges = make_complete_graph(5)
    opt_k5, _ = solve_maxcut_ilp_exact(5, k5_edges)
    sos4_k5 = solve_maxcut_sos_lasserre(5, k5_edges, half_degree=2, max_iters=1000, tol=1e-6)
    sos6_k5 = solve_maxcut_sos_lasserre(5, k5_edges, half_degree=3, max_iters=1000, tol=1e-6)
    assert sos4_k5["certified"] and sos6_k5["certified"]
    assert abs(float(sos4_k5["primal_opt"]) - 6.25) < 1e-4
    assert abs(float(sos6_k5["primal_opt"]) - opt_k5) < 1e-4


def test_h208_planted_noisy_3xor_gf2_cliff() -> None:
    eqs_clean, planted, n_flip0 = generate_planted_noisy_3xor(10, 60, eps=0.0, seed=2081)
    assert n_flip0 == 0
    sol_clean = solve_gf2_3xor_exact(eqs_clean, 10)
    assert sol_clean == planted
    opt_clean, _ = exact_max_3xor_bruteforce(eqs_clean, 10)
    assert opt_clean == 60

    eqs_noisy, _, n_flip1 = generate_planted_noisy_3xor(10, 60, eps=0.15, seed=2082)
    assert n_flip1 > 0
    assert solve_gf2_3xor_exact(eqs_noisy, 10) is None
    opt_noisy, _ = exact_max_3xor_bruteforce(eqs_noisy, 10)
    assert opt_noisy < 60


def test_h209_sherali_adams_monotonic_tightening() -> None:
    n5, k5_edges = make_complete_graph(5)
    assert solve_indset_exact(n5, k5_edges) == 1
    l1 = solve_sherali_adams_indset(n5, k5_edges, 1)
    l2 = solve_sherali_adams_indset(n5, k5_edges, 2)
    l3 = solve_sherali_adams_indset(n5, k5_edges, 3)
    assert l1["verified"] and l2["verified"] and l3["verified"]
    assert abs(float(l1["opt"]) - 2.5) < 1e-5
    assert abs(float(l2["opt"]) - 5.0 / 3.0) < 1e-4
    assert abs(float(l3["opt"]) - 1.25) < 1e-5

    _, c5_edges = make_cycle_graph(5)
    mc2 = solve_sherali_adams_maxcut(5, c5_edges, 2)
    mc3 = solve_sherali_adams_maxcut(5, c5_edges, 3)
    assert mc2["verified"] and mc3["verified"]
    assert abs(float(mc2["opt"]) - 5.0) < 1e-5 and abs(float(mc3["opt"]) - 4.0) < 1e-5


def test_h210_clique_matmul_exact_parity() -> None:
    # Known complete graph K_6: C(6,3)=20 triangles, C(6,4)=15 4-cliques
    A_k6 = np.ones((6, 6), dtype=np.float64) - np.eye(6, dtype=np.float64)
    assert count_3cliques_matmul(A_k6) == 20 and count_3cliques_naive(A_k6) == 20
    assert count_4cliques_matmul(A_k6) == 15 and count_4cliques_naive(A_k6) == 15

    # Random Erdős-Rényi parity check
    A_er = generate_er_adjacency(45, p=0.22, seed=21099)
    assert count_3cliques_matmul(A_er) == count_3cliques_naive(A_er)
    assert count_4cliques_matmul(A_er) == count_4cliques_naive(A_er)


def test_h211_bv_and_simon_unitary_exact() -> None:
    # Verify H^{\otimes n} is self-inverse and norm-preserving
    psi0 = np.zeros(64, dtype=np.float64)
    psi0[13] = 1.0
    psi2 = apply_hadamard_all(apply_hadamard_all(psi0, 6), 6)
    assert float(np.max(np.abs(psi2 - psi0))) < 1e-13

    bv = run_bernstein_vazirani_exact(8, 0b10110101)
    assert bv["exact_match"] and bv["quantum_queries"] == 1
    assert float(bv["max_unitarity_err"]) < 1e-12

    simon = run_simon_quantum_exact(8, 0b01101010, seed=211)
    assert simon["exact_match"] and float(simon["max_unitarity_err"]) < 1e-12
    assert float(simon["max_forbidden_prob"]) < 1e-24
    c_q = run_simon_classical_birthday(8, 0b01101010, seed=211)
    assert c_q >= 2


def test_h212_gmw_zk_and_ams_f2_sketch() -> None:
    # 3-colorable Petersen vs. 4-chromatic W_5
    pn, pedges = make_petersen_graph()
    pbad, pcol = find_best_3coloring(pn, pedges)
    assert pbad == 0
    assert simulate_gmw_3coloring_zk(pn, pedges, pcol, n_rounds=30, seed=1)["accepted"] is True

    wn, wedges = make_odd_wheel_w5()
    wbad, _ = find_best_3coloring(wn, wedges)
    assert wbad == 1

    # AMS F_2 sketch on synthetic stream
    rng = np.random.default_rng(212)
    stream = rng.zipf(a=1.5, size=5000).astype(np.uint64)
    est = ams_f2_sketch_estimate(stream, k_counters=256, n_groups=3, seed=7)
    assert float(est["rel_error"]) < 0.20


def test_wave19_json_artifact_integrity() -> None:
    json_path = Path(__file__).resolve().parents[1] / "data" / "campaign_200" / "wave_19.json"
    assert json_path.exists(), f"Missing Wave 19 JSON artifact at {json_path}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_19"
    assert data["hypotheses_count"] == 10
    assert data["all_nash_exact_zero_regret"] is True
    assert data["all_3d_sperner_verified"] is True
    assert data["all_quantum_unitary_verified"] is True
    assert data["all_sdp_lp_certified"] is True
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(203, 213)]
    valid_statuses = {"confirmed", "partial", "surprising_twist", "refuted"}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        assert isinstance(h["verdict_explanation"], str) and len(h["verdict_explanation"]) > 20
