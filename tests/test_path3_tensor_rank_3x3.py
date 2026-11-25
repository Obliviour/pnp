"""Tests for Path 3: Exact Bilinear Tensor Rank of <3, 3, 3> Matrix Multiplication."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.tensor_rank_3x3 import (
    _apply_plus_transition_gf2,
    als_cp_rank_probe,
    apply_bilinear_scheme,
    build_matmul_tensor,
    count_available_flips_gf2,
    flip_graph_search_gf2,
    get_laderman_3x3_scheme,
    get_schoolbook_scheme,
    get_strassen_2x2_scheme,
    gf2_masks_to_scheme,
    reduce_gf2_scheme,
    run_path3_tensor_rank_experiments,
    scheme_to_gf2_masks,
    verify_bilinear_scheme,
)


class TestExactTensorsAndCanonicalSchemes:
    def test_build_matmul_tensor_shapes_and_counts(self) -> None:
        T2 = build_matmul_tensor(2)
        assert T2.shape == (4, 4, 4)
        assert int(np.sum(T2)) == 8
        assert set(np.unique(T2).tolist()) == {0, 1}
        # C_{0,1} = A_{0,0}*B_{0,1} + A_{0,1}*B_{1,1} => (a=0,b=1,c=1) and (a=1,b=3,c=1)
        assert T2[0, 1, 1] == 1 and T2[1, 3, 1] == 1 and T2[0, 0, 1] == 0

        T3 = build_matmul_tensor(3)
        assert T3.shape == (9, 9, 9)
        assert int(np.sum(T3)) == 27
        assert set(np.unique(T3).tolist()) == {0, 1}
        # C_{2,1} = sum_j A_{2,j}*B_{j,1} => (6,1,7), (7,4,7), (8,7,7)
        assert T3[6, 1, 7] == 1 and T3[7, 4, 7] == 1 and T3[8, 7, 7] == 1

        with pytest.raises(ValueError):
            build_matmul_tensor(0)

    def test_schoolbook_and_strassen_2x2_schemes(self) -> None:
        for n in (2, 3):
            U, V, W = get_schoolbook_scheme(n)
            assert U.shape == (n ** 3, n * n)
            assert verify_bilinear_scheme(U, V, W, n=n, mod2=False)
            assert verify_bilinear_scheme(U, V, W, n=n, mod2=True)

        U_s, V_s, W_s = get_strassen_2x2_scheme()
        assert U_s.shape == (7, 4) and V_s.shape == (7, 4) and W_s.shape == (7, 4)
        assert set(np.unique(np.concatenate([U_s, V_s, W_s])).tolist()).issubset({-1, 0, 1})
        assert verify_bilinear_scheme(U_s, V_s, W_s, n=2, mod2=False, n_random_trials=20)
        assert verify_bilinear_scheme(U_s, V_s, W_s, n=2, mod2=True, n_random_trials=20)

    def test_laderman_1976_exact_23_scheme(self) -> None:
        U, V, W = get_laderman_3x3_scheme()
        assert U.shape == (23, 9) and V.shape == (23, 9) and W.shape == (23, 9)
        assert set(np.unique(np.concatenate([U, V, W])).tolist()).issubset({-1, 0, 1})

        # Zero error across all 729 entries of T_3
        T3 = build_matmul_tensor(3)
        rec = np.einsum("ra,rb,rc->abc", U, V, W)
        assert int(np.max(np.abs(rec - T3))) == 0

        # Exact verification over Z and GF(2) on 20 randomized 3x3 products
        assert verify_bilinear_scheme(U, V, W, n=3, mod2=False, n_random_trials=20)
        assert verify_bilinear_scheme(U, V, W, n=3, mod2=True, n_random_trials=20)

        # Structural fact: Laderman mod 2 is an isolated vertex (flip degree 0)
        lad_masks = scheme_to_gf2_masks(U, V, W)
        assert len(lad_masks) == 23
        assert count_available_flips_gf2(lad_masks) == 0

    def test_verifier_rejects_corrupted_or_malformed_schemes(self) -> None:
        U, V, W = get_laderman_3x3_scheme()
        W_bad = W.copy()
        W_bad[0, 0] ^= 1  # flip a single coefficient
        assert not verify_bilinear_scheme(U, V, W_bad, n=3, mod2=False)
        assert not verify_bilinear_scheme(U, V, W_bad, n=3, mod2=True)
        # Wrong shape
        assert not verify_bilinear_scheme(U[:22], V, W, n=3, mod2=False)
        assert not verify_bilinear_scheme(U, V, W, n=2, mod2=False)

        # Also check direct apply_bilinear_scheme parity
        rng = np.random.default_rng(123)
        A = rng.integers(-9, 10, size=(3, 3), dtype=np.int64)
        B = rng.integers(-9, 10, size=(3, 3), dtype=np.int64)
        assert np.array_equal(apply_bilinear_scheme(U, V, W, A, B, mod2=False), A @ B)


class TestEngineAGF2FlipGraph:
    def test_mask_roundtrip_and_reduction_invariants(self) -> None:
        U, V, W = get_strassen_2x2_scheme()
        masks = scheme_to_gf2_masks(U, V, W)
        U2, V2, W2 = gf2_masks_to_scheme(masks, n=2)
        assert verify_bilinear_scheme(U2, V2, W2, n=2, mod2=True)

        # Add a zero-factor term, a duplicate pair (cancels mod 2), and a 2-shared merge pair
        t0 = masks[0]
        augmented = list(masks) + [
            (0, 1, 1),                      # zero factor -> dropped
            (3, 5, 7),
            (3, 5, 7),                      # identical pair -> cancels (rank - 2)
            (t0[0], t0[1], 1),
            (t0[0], t0[1], 1),              # cancels cleanly
        ]
        reduced = reduce_gf2_scheme(augmented)
        assert len(reduced) == 7
        Ur, Vr, Wr = gf2_masks_to_scheme(reduced, n=2)
        assert verify_bilinear_scheme(Ur, Vr, Wr, n=2, mod2=True)

    def test_plus_transition_preserves_gf2_tensor_and_unlocks_flips(self) -> None:
        lad_masks = scheme_to_gf2_masks(*get_laderman_3x3_scheme())
        assert count_available_flips_gf2(lad_masks) == 0

        lifted, ok = _apply_plus_transition_gf2(lad_masks, random.Random(42), targeted=True)
        assert ok
        assert len(lifted) == 24
        assert count_available_flips_gf2(lifted) > 0
        U_l, V_l, W_l = gf2_masks_to_scheme(lifted, n=3)
        assert verify_bilinear_scheme(U_l, V_l, W_l, n=3, mod2=True)

    def test_autonomous_discovery_2x2_schoolbook_to_rank7(self) -> None:
        res = flip_graph_search_gf2(
            n=2,
            initial_scheme=get_schoolbook_scheme(2),
            max_steps=5000,
            target_rank=7,
            allow_plus_transitions=False,
            seed=42,
        )
        assert res.initial_rank == 8
        assert res.best_rank == 7
        assert res.verified_gf2 is True
        U, V, W = res.to_matrices()
        assert U.shape == (7, 4)
        assert verify_bilinear_scheme(U, V, W, n=2, mod2=True, n_random_trials=20)

    def test_autonomous_discovery_3x3_schoolbook_to_rank23(self) -> None:
        res = flip_graph_search_gf2(
            n=3,
            initial_scheme=get_schoolbook_scheme(3),
            max_steps=22000,
            target_rank=22,
            allow_plus_transitions=True,
            restart_patience=1200,
            plus_prob=0.2,
            seed=7,
        )
        assert res.initial_rank == 27
        assert res.best_rank <= 23
        assert res.best_flip_degree > 0  # non-Laderman connected rank-23 component!
        assert res.distinct_best_rank_schemes >= 100
        assert res.verified_gf2 is True
        U, V, W = res.to_matrices()
        assert U.shape == (res.best_rank, 9)
        assert verify_bilinear_scheme(U, V, W, n=3, mod2=True, n_random_trials=20)

    def test_laderman_pure_flip_isolation_and_plus_hunt(self) -> None:
        lad = get_laderman_3x3_scheme()
        pure = flip_graph_search_gf2(
            n=3,
            initial_scheme=lad,
            max_steps=1000,
            allow_plus_transitions=False,
            seed=42,
        )
        assert pure.initial_rank == 23
        assert pure.initial_flip_degree == 0
        assert pure.flips_applied == 0
        assert pure.best_rank == 23
        assert pure.verified_gf2 is True

        hunt = flip_graph_search_gf2(
            n=3,
            initial_scheme=lad,
            max_steps=5000,
            allow_plus_transitions=True,
            restart_patience=500,
            plus_prob=0.5,
            plus_cooldown=30,
            seed=2026,
        )
        assert hunt.plus_transitions_applied > 0
        assert hunt.flips_applied > 0
        assert hunt.best_rank <= 23
        assert hunt.verified_gf2 is True


class TestEngineBContinuousALS:
    def test_als_2x2_rank6_vs_rank7_separation(self) -> None:
        r6 = als_cp_rank_probe(
            n=2, rank=6, n_restarts=3, max_iter=300, reg=1e-9, tol=1e-6, seed=42
        )
        r7 = als_cp_rank_probe(
            n=2, rank=7, n_restarts=3, max_iter=600, reg=1e-9, tol=1e-6, seed=42
        )
        # Rank 6 is provably impossible (Hopcroft-Kerr 1971): Frobenius floor stays ~1.0
        assert r6.converged is False
        assert r6.best_frobenius_error > 0.5
        # Rank 7 (Strassen) converges cleanly near zero
        assert r7.converged is True
        assert r7.best_frobenius_error < 1e-5

    def test_als_3x3_perturbed_vs_truncated_laderman(self) -> None:
        lad = get_laderman_3x3_scheme()
        r23 = als_cp_rank_probe(
            n=3,
            rank=23,
            n_restarts=2,
            max_iter=300,
            reg=1e-9,
            tol=1e-6,
            seed=42,
            init_factors=lad,
            perturbation_std=0.15,
            init_mode="perturbed_laderman",
        )
        r22 = als_cp_rank_probe(
            n=3,
            rank=22,
            n_restarts=2,
            max_iter=260,
            reg=1e-9,
            tol=1e-6,
            seed=42,
            init_factors=(lad[0][:22], lad[1][:22], lad[2][:22]),
            perturbation_std=0.10,
            init_mode="truncated_laderman",
        )
        assert r23.converged is True
        assert r23.best_frobenius_error < 1e-5
        assert r22.converged is False
        assert r22.best_frobenius_error > 0.5


class TestPath3IntegratedExperimentSuite:
    def test_run_path3_experiments_json_serializable_and_fast(self) -> None:
        summary = run_path3_tensor_rank_experiments()
        # Must be cleanly JSON-serializable
        encoded = json.dumps(summary)
        assert len(encoded) > 200

        # Positive runtime recorded & fast (generous bound for contended VMs)
        assert 0.0 < summary["total_elapsed_ms"] < 20000.0

        # Exact schemes verified
        ex = summary["exact_schemes"]
        assert ex["tensor_2x2_ones"] == 8
        assert ex["tensor_3x3_ones"] == 27
        assert ex["strassen_2x2_verified_Z"] is True
        assert ex["laderman_3x3_verified_Z"] is True
        assert ex["laderman_3x3_verified_GF2"] is True
        assert ex["laderman_3x3_gf2_flip_degree"] == 0

        # Engine A & Engine B core assertions
        ea = summary["engine_a_gf2_flip_graph"]
        assert ea["matmul_2x2_schoolbook_to_strassen"]["best_rank"] == 7
        assert ea["matmul_2x2_schoolbook_to_strassen"]["verified_gf2"] is True
        assert ea["matmul_3x3_schoolbook_autonomous"]["best_rank"] <= 23
        assert ea["matmul_3x3_schoolbook_autonomous"]["verified_gf2"] is True
        assert ea["matmul_3x3_laderman_pure_flips"]["initial_flip_degree"] == 0

        eb = summary["engine_b_continuous_als"]
        assert eb["matmul_2x2_rank_6_random"]["best_frobenius_error"] > 0.5
        assert eb["matmul_2x2_rank_7_random"]["converged"] is True
        assert eb["matmul_3x3_rank_23_perturbed_laderman"]["converged"] is True
        assert eb["matmul_3x3_rank_22_truncated_laderman"]["best_frobenius_error"] > 0.5
