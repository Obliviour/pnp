"""Unit tests for Track 1 (Asymptotic Spectrum & Tripod) and Track 2 (Sunflowers & Monotone Escape)."""

from __future__ import annotations

import json
import math
import random

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.asymptotic_spectrum import (
    build_family379_distance2_tripod,
    build_matmul_tensor,
    build_unit_orthonormal_tripod,
    build_unit_tensor,
    build_w_tensor,
    certify_w_exact_rank_gt_2,
    flattening_ranks,
    normalized_mean_width_exact,
    normalized_mean_width_mc,
    reconstruct_from_cp,
    run_track1_experiments,
    strassen_2x2_cp_factors,
    tensor_direct_sum,
    tensor_flattenings,
    tensor_kronecker_product,
    verify_flattening_spectrum_axioms,
    w_border_rank2_approx,
    w_border_rank2_factors,
)
from pnp_lab.case_studies.algebraic.sunflower_monotone import (
    MonotoneGate,
    alwz_rao_bound,
    build_edge_parity_circuit,
    build_single_not_escape_circuit,
    build_sunflower_free_transversal_family,
    build_triangle_free_circuit,
    clique_truth_table,
    compare_sunflower_bounds,
    count_monotonicity_violations,
    dnf_to_monotone_circuit,
    erdos_rado_bound,
    eval_general_circuit,
    eval_monotone,
    eval_monotone_dnf,
    evaluate_plucking_error,
    exact_2_edges,
    find_monotonicity_violation,
    find_sunflower,
    fixed_petal_exponential_bound,
    has_k_clique,
    is_sunflower,
    k_clique_edge_sets,
    log_petal_exponential_bound,
    mask_to_assignment,
    razborov_pluck_step,
    run_track2_experiments,
    sunflower_core,
)


# ===========================================================================
# Track 1 Tests: Asymptotic Spectrum & Hilbert Mean-Width Tripod
# ===========================================================================


class TestTrack1HilbertTripod:
    def test_exact_mean_width_1_2_3_sites(self) -> None:
        # 1 site -> 0
        assert normalized_mean_width_exact([[1.0, -2.0, 3.0]]) == 0.0
        # 2 sites -> Euclidean distance
        assert math.isclose(
            normalized_mean_width_exact([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]),
            5.0,
            rel_tol=1e-12,
        )
        # 3 sites -> 0.5 * perimeter (3-4-5 right triangle -> perimeter 12 -> width 6)
        assert math.isclose(
            normalized_mean_width_exact([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]]),
            6.0,
            rel_tol=1e-12,
        )
        # Degenerate collinear 3 sites: [0, 2, 5] -> 0.5 * (2 + 3 + 5) = 5.0 == segment length!
        assert math.isclose(
            normalized_mean_width_exact([[0.0, 0.0], [2.0, 0.0], [5.0, 0.0]]),
            5.0,
            rel_tol=1e-12,
        )

    def test_monte_carlo_matches_exact_in_high_dimension(self) -> None:
        rng = np.random.default_rng(7)
        tri_5d = rng.normal(size=(3, 5))
        exact = normalized_mean_width_exact(tri_5d)
        mc = normalized_mean_width_mc(tri_5d, samples=60000, seed=123)
        assert abs(mc - exact) / exact < 0.02

    def test_orthonormal_unit_tripod_and_family379_nine_fourths(self) -> None:
        unit_t = build_unit_orthonormal_tripod()
        assert all(math.isclose(x, 1.0, rel_tol=1e-12) for x in unit_t.arm_lengths)
        assert all(math.isclose(d, math.sqrt(2.0), rel_tol=1e-12) for d in unit_t.pairwise_tip_distances)
        assert all(math.isclose(d2, 2.0, rel_tol=1e-12) for d2 in unit_t.squared_tip_distances)
        assert math.isclose(unit_t.triangle_perimeter, 3.0 * math.sqrt(2.0), rel_tol=1e-12)
        assert math.isclose(unit_t.normalized_mean_width, 1.5 * math.sqrt(2.0), rel_tol=1e-12)

        f379 = build_family379_distance2_tripod()
        assert all(math.isclose(d, 2.0, rel_tol=1e-12) for d in f379.pairwise_tip_distances)
        assert math.isclose(f379.triangle_perimeter, 6.0, rel_tol=1e-12)
        assert math.isclose(f379.normalized_mean_width, 3.0, rel_tol=1e-12)
        assert math.isclose(f379.shared_label_rate, 8.0 / 3.0, rel_tol=1e-12)
        assert math.isclose(f379.ratio_perimeter_to_rate, 9.0 / 4.0, rel_tol=1e-12)


class TestTrack1TensorsAndSpectrum:
    @pytest.mark.parametrize("r", [1, 2, 3, 4, 5])
    def test_unit_tensor_ranks_and_cp(self, r: int) -> None:
        t = build_unit_tensor(r)
        assert t.shape == (r, r, r)
        assert flattening_ranks(t) == (r, r, r)
        eye = np.eye(r, dtype=np.float64)
        assert np.array_equal(reconstruct_from_cp(eye, eye, eye), t)

    def test_matmul_2x2x2_tensor_and_strassen_rank7_cp(self) -> None:
        mm2 = build_matmul_tensor(2, 2, 2)
        assert mm2.shape == (4, 4, 4)
        m1, m2, m3 = tensor_flattenings(mm2)
        assert m1.shape == m2.shape == m3.shape == (4, 16)
        assert flattening_ranks(mm2) == (4, 4, 4)

        # Verify contraction equals exact matrix multiplication across 20 random pairs
        rng = np.random.default_rng(42)
        for _ in range(20):
            a = rng.integers(-10, 11, size=(2, 2)).astype(np.float64)
            b = rng.integers(-10, 11, size=(2, 2)).astype(np.float64)
            c_tensor = np.einsum("ijk,i,j->k", mm2, a.ravel(), b.ravel()).reshape(2, 2)
            assert np.allclose(c_tensor, a @ b, atol=1e-12)

        # Verify Strassen 7-term CP decomposition reproduces <2,2,2> with ZERO error
        u, v, w = strassen_2x2_cp_factors()
        assert u.shape == v.shape == w.shape == (7, 4)
        reconstructed = reconstruct_from_cp(u, v, w)
        assert np.array_equal(reconstructed, mm2)

    def test_w_tensor_border_rank_2_strictly_below_exact_rank_3(self) -> None:
        w = build_w_tensor()
        assert w.shape == (2, 2, 2)
        assert flattening_ranks(w) == (2, 2, 2)

        # Algebraic slice-pencil proof that R(W) = 3 > 2
        cert = certify_w_exact_rank_gt_2()
        assert cert["slice_0_invertible"] is True
        assert cert["is_nonzero"] is True
        assert cert["is_nilpotent_square_zero"] is True
        assert cert["non_diagonalizable_certificate"] is True
        assert cert["proved_exact_rank"] == 3

        # Explicit rank-2 border family W_eps -> W as eps -> 0
        prev_err = float("inf")
        for eps in [1e-1, 1e-2, 1e-4, 1e-6]:
            u, v, wf = w_border_rank2_factors(eps)
            assert u.shape == v.shape == wf.shape == (2, 2)
            approx, err = w_border_rank2_approx(eps)
            expected_err = math.sqrt(3.0 * (eps ** 2) + (eps ** 4))
            assert math.isclose(err, expected_err, rel_tol=1e-9)
            assert err < prev_err
            assert flattening_ranks(approx) == (2, 2, 2)
            prev_err = err
        assert prev_err < 2e-6

    def test_strassen_spectrum_semiring_axioms(self) -> None:
        axioms = verify_flattening_spectrum_axioms()
        assert axioms["additivity_verified"] is True
        assert axioms["multiplicativity_verified"] is True
        assert axioms["normalization_verified"] is True
        assert axioms["all_axioms_verified"] is True

        # Direct check on tensor_direct_sum and tensor_kronecker_product shapes
        u2 = build_unit_tensor(2)
        w = build_w_tensor()
        assert tensor_direct_sum(u2, w).shape == (4, 4, 4)
        assert tensor_kronecker_product(u2, w).shape == (4, 4, 4)

    def test_run_track1_experiments_json_serializable(self) -> None:
        res = run_track1_experiments(mc_samples=15000, seed=42)
        encoded = json.dumps(res)
        decoded = json.loads(encoded)
        assert decoded["track"] == "track1_asymptotic_spectrum"
        assert decoded["hilbert_mean_width"]["family379_distance2_tripod"]["omega_ratio_6_over_8_thirds"] == 2.25
        assert decoded["matmul_2x2_strassen_verification"]["exact_reconstruction"] is True
        assert decoded["w_tensor_border_vs_exact"]["strict_gap_border_lt_exact"] is True
        assert decoded["spectrum_semiring_axioms"]["all_axioms_verified"] is True


# ===========================================================================
# Track 2 Tests: Sunflowers, Razborov Monotone CLIQUE & NOT-Gate Escape
# ===========================================================================


class TestTrack2Sunflowers:
    def test_is_sunflower_and_core_exactness(self) -> None:
        # Classic 3-sunflower with core {0, 1}
        sf = [{0, 1, 2}, {0, 1, 3}, {0, 1, 4}]
        assert is_sunflower(sf)
        assert sunflower_core(sf) == frozenset({0, 1})

        # Empty-core (pairwise disjoint) 4-sunflower
        disjoint = [{0, 1}, {2, 3}, {4, 5}, {6, 7}]
        assert is_sunflower(disjoint)
        assert sunflower_core(disjoint) == frozenset()

        # Core equal to one petal is still a valid sunflower
        core_petal = [{0}, {0, 1}, {0, 2}]
        assert is_sunflower(core_petal)
        assert sunflower_core(core_petal) == frozenset({0})

        # Non-sunflower: cyclic pairwise overlaps without common core
        triangle_overlap = [{0, 1}, {1, 2}, {0, 2}]
        assert not is_sunflower(triangle_overlap)
        assert sunflower_core(triangle_overlap) is None

        # Duplicate sets and <2 sets are NOT sunflowers
        assert not is_sunflower([{0, 1}, {0, 1}])
        assert not is_sunflower([{0, 1}])
        assert not is_sunflower([])

    def test_find_sunflower_deterministic_and_complete(self) -> None:
        k5_tris = list(k_clique_edge_sets(5, 3))
        sf1 = find_sunflower(k5_tris, r_petals=3)
        sf2 = find_sunflower(list(reversed(k5_tris)), r_petals=3)
        assert sf1 is not None and sf2 is not None
        assert sf1 == sf2  # order-independent determinism
        assert len(sf1) == 3
        assert is_sunflower(sf1)
        assert len(sunflower_core(sf1) or frozenset()) == 1

        # K6 has both core-1 and disjoint 4-sunflowers
        sf_k6 = find_sunflower(k_clique_edge_sets(6, 3), r_petals=4)
        assert sf_k6 is not None and len(sf_k6) == 4 and is_sunflower(sf_k6)

        with pytest.raises(ValueError):
            find_sunflower(k5_tris, r_petals=1)

    @pytest.mark.parametrize("k,r", [(2, 3), (3, 3), (2, 4)])
    def test_sunflower_free_transversal_adversarial_families(self, k: int, r: int) -> None:
        fam = build_sunflower_free_transversal_family(k, r)
        assert len(fam) == (r - 1) ** k
        assert find_sunflower(fam, r_petals=r) is None

    def test_erdos_rado_guarantee_across_20_random_families(self) -> None:
        # For k=2, r=3: Erdos-Rado bound is 2! * 2^2 = 8, so ANY 9 distinct 2-sets MUST have a 3-sunflower!
        assert erdos_rado_bound(2, 3) == 8
        universe_pairs = [frozenset((i, j)) for i in range(10) for j in range(i + 1, 10)]
        rng = random.Random(2026)
        for _ in range(20):
            sample = rng.sample(universe_pairs, 9)
            sf = find_sunflower(sample, r_petals=3)
            assert sf is not None and len(sf) == 3 and is_sunflower(sf)

    def test_sunflower_bounds_comparison(self) -> None:
        assert erdos_rado_bound(3, 3) == 6 * 8
        assert erdos_rado_bound(10, 3) == math.factorial(10) * (2 ** 10)
        assert alwz_rao_bound(4, 3) > 0
        assert math.isclose(log_petal_exponential_bound(3, 3, constant_c=4.0), (4.0 * math.log(3.0)) ** 3)
        assert math.isclose(fixed_petal_exponential_bound(5, base_b=6.0), 6.0 ** 5)

        rows = compare_sunflower_bounds(ks=(2, 6, 10), r=3, c_log=4.0, b_r_fixed=6.0)
        assert len(rows) == 3
        # At k=10, factorial Erdos-Rado vastly exceeds pure exponential B_r^k
        assert rows[-1]["erdos_rado_k_fact"] > rows[-1]["openai_B_r_exponential"] * 50.0


class TestTrack2MonotoneCliqueAndNotEscape:
    @pytest.mark.parametrize("n_v", [4, 5])
    def test_clique_truth_table_monotone_circuit_parity(self, n_v: int) -> None:
        n_e = n_v * (n_v - 1) // 2
        triangles = k_clique_edge_sets(n_v, 3)
        assert len(triangles) == math.comb(n_v, 3)

        tt = clique_truth_table(n_v, 3)
        circuit = dnf_to_monotone_circuit(triangles, n_e)

        for mask in range(1 << n_e):
            assign = mask_to_assignment(mask, n_e)
            expected = tt[mask]
            assert eval_monotone_dnf(triangles, assign) == expected
            assert eval_monotone(circuit, assign) == expected
            if n_v == 4 or mask % 16 == 0:
                assert has_k_clique(n_v, assign, k=3) == expected

        # Exact monotonicity: ZERO violations on all single-edge additions
        assert find_monotonicity_violation(lambda x: eval_monotone(circuit, x), n_e) is None
        viols, total = count_monotonicity_violations(lambda x: eval_monotone(circuit, x), n_e)
        assert viols == 0
        assert total == n_e * (1 << (n_e - 1))

    def test_monotone_evaluator_rejects_not_gate(self) -> None:
        bad_circuit = [
            MonotoneGate(op="INPUT", var_index=0),
            MonotoneGate(op="NOT", inputs=(0,)),
        ]
        with pytest.raises(ValueError, match="non-monotone"):
            eval_monotone(bad_circuit, (True,))

    def test_razborov_plucking_zero_false_negatives_and_bounded_fp(self) -> None:
        # K5 3-CLIQUE: 10 triangles -> pluck 3-petal sunflower -> 8 clauses (7 triangles + 1 single edge core)
        k5_dnf = k_clique_edge_sets(5, 3)
        step = razborov_pluck_step(k5_dnf, r_petals=3)
        assert step.plucked is True
        assert len(step.petals) == 3
        assert is_sunflower(step.petals)
        assert step.core is not None and len(step.core) == 1
        assert len(step.before_dnf) == 10
        assert len(step.after_dnf) == 8

        # Plucked DNF stays 100% monotone
        assert find_monotonicity_violation(lambda x: eval_monotone_dnf(step.after_dnf, x), 10) is None

        # Exact error measurement: 0 false negatives, bounded false positives on sparse graphs
        err = evaluate_plucking_error(step.before_dnf, step.after_dnf, n_vertices=5, sparse_max_edges=2)
        assert err["false_negatives"] == 0
        assert err["sparse_graphs_false_positives"] > 0
        assert err["sparse_graphs_fp_rate"] < 0.25
        # On 2-colorings of K5 (32 total), the single plucked edge (u, v) crosses the cut in exactly half (16)
        assert err["bipartite_2colorings_total"] == 32
        assert err["bipartite_2colorings_false_positives"] == 16

    def test_not_gate_escape_explicit_monotonicity_violations(self) -> None:
        n_e = 6  # K4

        # 1. Single-NOT gadget: (e0 AND e1) AND NOT(e2)
        c_single = build_single_not_escape_circuit(n_e)
        w_single = find_monotonicity_violation(lambda x: eval_general_circuit(c_single, x), n_e)
        assert w_single is not None
        assert w_single["f_g1"] is True and w_single["f_g2"] is False
        assert (w_single["g1_mask"] & w_single["g2_mask"]) == w_single["g1_mask"]
        assert w_single["added_edge_index"] == 2

        # 2. Triangle-free = NOT(3-CLIQUE) on K4
        c_tf = build_triangle_free_circuit(4)
        w_tf = find_monotonicity_violation(lambda x: eval_general_circuit(c_tf, x), n_e)
        assert w_tf is not None
        assert w_tf["f_g1"] is True and w_tf["f_g2"] is False

        # 3. Exact-2-edges on K4
        w_ex2 = find_monotonicity_violation(exact_2_edges, n_e)
        assert w_ex2 is not None
        assert len(w_ex2["g1_edges"]) == 2 and len(w_ex2["g2_edges"]) == 3

        # 4. Edge parity (XOR) circuit matches sum(x) % 2 == 1 on all 64 inputs & breaks 50% of transitions
        c_par = build_edge_parity_circuit(n_e)
        for mask in range(1 << n_e):
            assign = mask_to_assignment(mask, n_e)
            assert eval_general_circuit(c_par, assign) == ((mask.bit_count() % 2) == 1)
        viols, total = count_monotonicity_violations(lambda x: eval_general_circuit(c_par, x), n_e)
        assert total == 192
        assert viols == 96

    def test_run_track2_experiments_json_serializable(self) -> None:
        res = run_track2_experiments()
        encoded = json.dumps(res)
        decoded = json.loads(encoded)
        assert decoded["track"] == "track2_sunflower_monotone"
        assert decoded["clique_monotone_verification"]["K_4"]["circuit_truth_table_parity"] is True
        assert decoded["clique_monotone_verification"]["K_5"]["circuit_truth_table_parity"] is True
        assert decoded["clique_monotone_verification"]["K_5"]["monotonicity_violation"] is None
        assert decoded["razborov_plucking"]["K5_r3"]["error_metrics"]["false_negatives"] == 0
        assert decoded["not_gate_escape"]["single_not_gadget"]["concrete_witness"] is not None
        assert decoded["not_gate_escape"]["edge_parity_XOR_K4"]["monotonicity_violations"] == 96
