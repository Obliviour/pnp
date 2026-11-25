"""Fast automated verification & unit tests for Wave 8 (H-093 .. H-102).

Designed to run in < 5 seconds under `.venv/bin/pytest`.
Tests exact mathematical invariants across:
- H-093: Williams (2005) k-SAT -> OV reduction parity vs. CDCL & 3-way OV solver parity
- H-094: Exact O(N^2) hash-set 3SUM vs. exact O(U log U) FFT convolution 3SUM + witness check
- H-095: Floyd-Warshall vs. Min-Plus Tropical vs. Seidel A^2 APSP & Negative-Triangle reductions
- H-096: Dense BLAS Tr(A^3)/6 vs. Sparse Chiba-Nishizeki O(m^{3/2}) triangle counting
- H-097: Exact Wagner-Fischer O(N^2) vs. Banded Ukkonen O(N*d) edit distance
- H-098: Bitmask exact-Z {-1,0,+1} flip-graph sparsity search invariant
- H-100: 3x3 commutator [A,B] = AB - BA trace-zero (9,9,8) tensor & evaluation
- H-102: Exact C_sparse == C_dense matrix equality for 3-SAT A @ B
- Wave 8 JSON artifact integrity & independent exact-Z verification of all saved champion schemes
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    analyze_scheme_collinearity,
    build_rect_matmul_tensor,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.algebraic.wave06_algebraic_and_int_lifting import (
    build_quaternion_mul_tensor,
    tensor_to_schoolbook,
)
from pnp_lab.case_studies.algebraic.wave08_finegrained_and_tensors import (
    INF_DIST,
    _hamilton_mul_int,
    _make_random_connected_graph,
    _mutate_string,
    bitmask_z_sparsity_search,
    build_3sat_matmul_inputs,
    build_commutator_3x3_tensor,
    count_triangles_dense_a3,
    count_triangles_exact_int_a3,
    count_triangles_sparse_chiba_nishizeki,
    edit_distance_ukkonen_banded,
    edit_distance_wagner_fischer,
    eval_3sat_sparse_fancy_vec,
    eval_3sat_sparse_row_loop,
    eval_commutator_3x3_tz_scheme,
    floyd_warshall_apsp,
    ksat_to_ov_williams,
    min_plus_matmul,
    min_plus_via_apsp,
    negative_triangle_bruteforce,
    negative_triangle_via_min_plus,
    reconstruct_sat_from_ov_pair,
    seidel_unweighted_apsp,
    solve_ov_naive_bitset,
    solve_ov_naive_coords,
    solve_ov_trie_pruned,
    three_sum_fft,
    three_sum_quadratic,
    tropical_squaring_apsp,
    tropical_strassen_counterexample,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.verifier import verify_solution


def test_h093_williams_ksat_to_ov_and_trie_parity() -> None:
    # Williams k-SAT -> OV parity vs CDCL on 8 instances spanning n=6..9
    for idx in range(8):
        n = 6 + (idx % 4)
        clauses = generate_random_3sat(n, ratio=4.26, seed=800 + idx * 13)
        cdcl_sol, _ = solve_cdcl(clauses, n)
        A_m, B_m, n_L, n_R = ksat_to_ov_williams(clauses, n)
        pair_bs, _ = solve_ov_naive_bitset(A_m, B_m, count_all=False)
        pair_tr, _ = solve_ov_trie_pruned(A_m, B_m, len(clauses), count_all=False)
        assert (pair_bs is not None) == (cdcl_sol is not None)
        assert (pair_tr is not None) == (cdcl_sol is not None)
        if pair_tr is not None:
            asgn = reconstruct_sat_from_ov_pair(pair_tr[0], pair_tr[1], n_L, n_R)
            assert verify_solution(clauses, asgn)

    # 3-way exact orthogonal-pair count parity across sparse & balanced vectors
    for p, d in ((0.1, 16), (0.5, 16), (0.1, 32), (0.5, 32)):
        rng = random.Random(810 + int(p * 100) + d)
        N = 64
        A_v = [[1 if rng.random() < p else 0 for _ in range(d)] for _ in range(N)]
        B_v = [[1 if rng.random() < p else 0 for _ in range(d)] for _ in range(N)]
        A_m = [sum(v[k] << k for k in range(d)) for v in A_v]
        B_m = [sum(v[k] << k for k in range(d)) for v in B_v]
        _, c1 = solve_ov_naive_coords(A_v, B_v, count_all=True)
        _, c2 = solve_ov_naive_bitset(A_m, B_m, count_all=True)
        _, c3 = solve_ov_trie_pruned(A_m, B_m, d, count_all=True)
        assert c1 == c2 == c3


def test_h094_three_sum_quadratic_vs_fft_exact_parity() -> None:
    # Boundary edge cases: 0+0=0 and U+U=2U
    assert three_sum_quadratic([0, 5], [0, 3], [0]) == (0, 0, 0)
    assert three_sum_fft([0, 5], [0, 3], [0], 10) == (0, 0, 0)
    assert three_sum_quadratic([10], [10], [20]) == (10, 10, 20)
    assert three_sum_fft([10], [10], [20], 10) == (10, 10, 20)
    assert three_sum_fft([2, 4], [6, 8], [1, 3, 5], 10) is None

    # 10 randomized mixed YES/NO instances
    for idx in range(10):
        rng = random.Random(820 + idx * 19)
        u = 250
        A = [2 * rng.randint(0, u // 2) for _ in range(35)]
        B = [2 * rng.randint(0, u // 2) for _ in range(35)]
        C = [2 * rng.randint(0, u - 1) + 1 for _ in range(35)]
        if idx % 2 == 1:
            C[0] = A[idx % len(A)] + B[(idx * 3) % len(B)]
        wq = three_sum_quadratic(A, B, C)
        wf = three_sum_fft(A, B, C, u)
        assert (wq is not None) == (wf is not None)
        if wf is not None:
            assert wf[0] in A and wf[1] in B and wf[2] in C and wf[0] + wf[1] == wf[2]


def test_h095_apsp_seidel_tropical_and_negtri_parity() -> None:
    for idx, n in enumerate((8, 10, 12, 15)):
        adj = _make_random_connected_graph(n, p=0.25, seed=830 + idx * 17)
        W = np.where(adj == 1, 1, INF_DIST).astype(np.int64)
        np.fill_diagonal(W, 0)
        d_fw = floyd_warshall_apsp(W)
        d_tr = tropical_squaring_apsp(W)
        d_sd = seidel_unweighted_apsp(adj)
        assert np.array_equal(d_fw, d_tr)
        assert np.array_equal(d_fw, d_sd)

    for idx in range(6):
        rng = np.random.default_rng(840 + idx * 11)
        n = 7 + idx
        A = rng.integers(-4, 12, size=(n, n), dtype=np.int64)
        B = rng.integers(-4, 12, size=(n, n), dtype=np.int64)
        C = rng.integers(-4, 12, size=(n, n), dtype=np.int64)
        assert negative_triangle_bruteforce(A, B, C) == negative_triangle_via_min_plus(A, B, C)
        assert np.array_equal(min_plus_matmul(A, B), min_plus_via_apsp(A, B))

    ce = tropical_strassen_counterexample()
    assert ce["scalar_non_cancellative_witness"]["information_destroyed"] is True
    assert ce["no_additive_inverse_witness"]["has_solution_in_Z_union_inf"] is False
    assert ce["strassen_subtraction_impossible"] is True


def test_h096_triangle_counting_dense_vs_chiba_nishizeki() -> None:
    # Complete graph K_10 has C(10, 3) = 120 triangles
    n_k = 10
    adj_k = np.ones((n_k, n_k), dtype=np.int64) - np.eye(n_k, dtype=np.int64)
    edges_k = [(u, v) for u in range(n_k) for v in range(u + 1, n_k)]
    assert count_triangles_dense_a3(adj_k.astype(np.float64)) == 120
    assert count_triangles_sparse_chiba_nishizeki(n_k, edges_k) == 120
    assert count_triangles_exact_int_a3(adj_k) == 120

    # Complete bipartite K_{5,5} has 0 triangles
    adj_b = np.zeros((10, 10), dtype=np.int64)
    edges_b = []
    for u in range(5):
        for v in range(5, 10):
            adj_b[u, v] = adj_b[v, u] = 1
            edges_b.append((u, v))
    assert count_triangles_dense_a3(adj_b.astype(np.float64)) == 0
    assert count_triangles_sparse_chiba_nishizeki(10, edges_b) == 0

    # Random graphs
    for p in (0.08, 0.45):
        rng = random.Random(850 + int(p * 100))
        n = 40
        adj = np.zeros((n, n), dtype=np.int64)
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < p:
                    adj[u, v] = adj[v, u] = 1
                    edges.append((u, v))
        c1 = count_triangles_dense_a3(adj.astype(np.float64))
        c2 = count_triangles_sparse_chiba_nishizeki(n, edges)
        c3 = count_triangles_exact_int_a3(adj)
        assert c1 == c2 == c3


def test_h097_edit_distance_wagner_fischer_vs_ukkonen_banded() -> None:
    edge_pairs = [
        ("", ""),
        ("", "ACGT"),
        ("ACGT", ""),
        ("ACGTACGT", "ACGTACGT"),
        ("AAAA", "TTTT"),
        ("kitten", "sitting"),
        ("ACGT" * 5, "TGCA" * 3),
    ]
    for s, t in edge_pairs:
        d_wf = edit_distance_wagner_fischer(s, t)
        d_uk, _ = edit_distance_ukkonen_banded(s, t)
        assert d_wf == d_uk

    for rate in (0.03, 0.45):
        for idx in range(5):
            rng = random.Random(860 + int(rate * 100) * 10 + idx)
            s = "".join(rng.choice("ACGT") for _ in range(80))
            t = _mutate_string(s, rate, rng)
            d_wf = edit_distance_wagner_fischer(s, t)
            d_uk, _ = edit_distance_ukkonen_banded(s, t)
            assert d_wf == d_uk


def test_h098_bitmask_z_sparsity_search_preserves_exact_z() -> None:
    T2 = build_rect_matmul_tensor(2, 2, 2)
    U0, V0, W0 = tensor_to_schoolbook(T2)
    res = bitmask_z_sparsity_search(U0, V0, W0, T2, steps=120, seed=870)
    assert res["verified_over_Z"] is True
    assert res["flips_evaluated"] > 0
    Ub, Vb, Wb = res["best_scheme"]
    assert verify_tensor_scheme(Ub, Vb, Wb, T2, p=None)
    assert int(np.max(np.abs(Ub))) <= 1
    assert int(np.max(np.abs(Vb))) <= 1
    assert int(np.max(np.abs(Wb))) <= 1


def test_h100_commutator_3x3_tensor_and_eval() -> None:
    T_tz = build_commutator_3x3_tensor(trace_zero=True)
    T_full = build_commutator_3x3_tensor(trace_zero=False)
    assert T_tz.shape == (9, 9, 8)
    assert T_full.shape == (9, 9, 9)
    assert int(np.count_nonzero(T_tz)) == 44
    assert int(np.count_nonzero(T_full)) == 48

    U0, V0, W0 = tensor_to_schoolbook(T_tz)
    assert verify_tensor_scheme(U0, V0, W0, T_tz, p=None)

    rng = np.random.default_rng(880)
    for _ in range(10):
        A = rng.integers(-50, 50, size=(3, 3), dtype=np.int64)
        B = rng.integers(-50, 50, size=(3, 3), dtype=np.int64)
        C = eval_commutator_3x3_tz_scheme(U0, V0, W0, A, B)
        assert np.array_equal(C, A @ B - B @ A)


def test_h102_3sat_sparse_gather_matches_dense_blas() -> None:
    for n in (8, 10):
        clauses = generate_random_3sat(n, ratio=4.26, seed=890 + n)
        A, B, clause_cols = build_3sat_matmul_inputs(clauses, n)
        C_dense = A @ B
        C_loop = eval_3sat_sparse_row_loop(B, clause_cols)
        C_vec = eval_3sat_sparse_fancy_vec(B, clause_cols)
        assert np.array_equal(C_dense, C_loop)
        assert np.array_equal(C_dense, C_vec)


def test_wave08_json_artifact_and_saved_schemes_verified_exact_z() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    json_path = repo_root / "data" / "campaign_100" / "wave_08.json"
    if not json_path.exists():
        pytest.skip("data/campaign_100/wave_08.json not yet generated")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_08"
    assert data["hypotheses_count"] == 10
    assert data["all_finegrained_parity_exact"] is True
    assert data["all_tensor_lifts_verified_over_Z"] is True

    by_id = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i:03d}" for i in range(93, 103)]
    assert list(by_id.keys()) == expected_ids

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        assert by_id[hid]["status"] in valid_statuses
        assert isinstance(by_id[hid]["metrics"], dict)

    # Independently verify H-098 saved exact-Z rank-23 <3,3,3> champion scheme
    T3 = build_rect_matmul_tensor(3, 3, 3)
    h98_s = by_id["H-098"]["metrics"]["champion_exact_Z_scheme"]
    U98 = np.array(h98_s["U"], dtype=np.int64)
    V98 = np.array(h98_s["V"], dtype=np.int64)
    W98 = np.array(h98_s["W"], dtype=np.int64)
    assert U98.shape == (23, 9)
    assert int(np.max(np.abs(U98))) <= 1 and int(np.max(np.abs(V98))) <= 1 and int(np.max(np.abs(W98))) <= 1
    assert verify_tensor_scheme(U98, V98, W98, T3, p=None)
    assert int(analyze_scheme_collinearity(U98, V98, W98, p=None)["total_flip_degree"]) > 0

    # Independently verify H-100 saved exact-Z 3x3 commutator (< 23 muls!) scheme
    T_comm3 = build_commutator_3x3_tensor(trace_zero=True)
    h100_s = by_id["H-100"]["metrics"]["champion_exact_Z_scheme"]
    U100 = np.array(h100_s["U"], dtype=np.int64)
    V100 = np.array(h100_s["V"], dtype=np.int64)
    W100 = np.array(h100_s["W"], dtype=np.int64)
    assert U100.shape[0] < 23
    assert int(np.max(np.abs(U100))) <= 1 and int(np.max(np.abs(V100))) <= 1 and int(np.max(np.abs(W100))) <= 1
    assert verify_tensor_scheme(U100, V100, W100, T_comm3, p=None)
    rng = np.random.default_rng(1008)
    for _ in range(10):
        A = rng.integers(-100, 100, size=(3, 3), dtype=np.int64)
        B = rng.integers(-100, 100, size=(3, 3), dtype=np.int64)
        assert np.array_equal(eval_commutator_3x3_tz_scheme(U100, V100, W100, A, B), A @ B - B @ A)

    # Independently verify H-101 saved exact-Z rank-9 quaternion scheme (if discovered)
    h101_s = by_id["H-101"]["metrics"]["discovered_rank9_exact_Z_scheme"]
    if h101_s is not None:
        TH = build_quaternion_mul_tensor()
        U101 = np.array(h101_s["U"], dtype=np.int64)
        V101 = np.array(h101_s["V"], dtype=np.int64)
        W101 = np.array(h101_s["W"], dtype=np.int64)
        assert U101.shape == (9, 4)
        assert int(np.max(np.abs(U101))) <= 1 and int(np.max(np.abs(V101))) <= 1 and int(np.max(np.abs(W101))) <= 1
        assert verify_tensor_scheme(U101, V101, W101, TH, p=None)
        for _ in range(10):
            a = rng.integers(-100, 100, size=4, dtype=np.int64)
            b = rng.integers(-100, 100, size=4, dtype=np.int64)
            assert np.array_equal(W101.T @ ((U101 @ a) * (V101 @ b)), _hamilton_mul_int(a.tolist(), b.tolist()))
