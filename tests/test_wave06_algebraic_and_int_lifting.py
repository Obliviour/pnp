"""Fast automated verification & unit tests for Wave 6 (H-073 .. H-082).

Designed to run in < 5 seconds under `.venv/bin/pytest`.
Tests exact mathematical invariants of:
- Division-free Berkowitz (1984) characteristic polynomial & determinant (Cayley-Hamilton + Bareiss/cofactor parity + zero-division guard + mod-2 permanent parity)
- Exact integer Gray-code Glynn vs. Gray-code Ryser vs. naive Ryser & permutation sum
- Exact symbolic Waring decompositions over Q (Fraction) & Catalecticant/Apolarity lower bound for x1*x2*x3
- Complex C, Quaternion H (exact Q rank-8 Howell-Lafon), and 2x2 Commutator [A,B] (exact Z rank-5) tensors
- GL_3^3 slice-rank signature invariance under non-monomial shears & exact-Z flip-graph walk validity
- Wave 6 JSON campaign artifact integrity (`data/campaign_100/wave_06.json`)
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.det_vs_perm import (
    permanent_naive,
    permanent_ryser,
)
from pnp_lab.case_studies.algebraic.tensor_rank_3x3 import (
    get_laderman_3x3_scheme,
    get_strassen_2x2_scheme,
)
from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    build_rect_matmul_tensor,
    run_c_fg2_search,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.algebraic.wave06_algebraic_and_int_lifting import (
    _NoDivRingInt,
    bareiss_det_exact,
    berkowitz_charpoly,
    berkowitz_det,
    build_commutator_2x2_tensor,
    build_complex_mul_tensor,
    build_quaternion_mul_tensor,
    catalecticant_apolarity_proof_x1x2x3,
    cofactor_det_exact,
    compute_slice_rank_signature,
    f3_to_signed_int,
    get_howell_lafon_quaternion_8mul_Q,
    permanent_glynn_gray,
    permanent_ryser_naive,
    tensor_to_schoolbook,
    verify_tensor_scheme_Q,
    verify_waring_decomposition_Q,
    walk_exact_z_flip_graph,
)
from pnp_lab.case_studies.sat3.wave04_clustering_and_lifting import sign_lift_gf2_scheme


def test_berkowitz_division_free_parity_and_cayley_hamilton() -> None:
    # 1. Verify strict no-division guard raises TypeError on / and //
    with pytest.raises(TypeError):
        _ = _NoDivRingInt(6) / _NoDivRingInt(2)
    with pytest.raises(TypeError):
        _ = _NoDivRingInt(6) // _NoDivRingInt(2)

    # 2. Zero-diagonal & singular edge cases over Z, F_2, F_3, F_5
    zero_diag = [
        [0, 1, 2, -1],
        [3, 0, -2, 1],
        [-1, 4, 0, 2],
        [2, -3, 1, 0],
    ]
    coeffs, det_bk, stats = berkowitz_charpoly(zero_diag, mod=None, enforce_nodiv_guard=True)
    assert stats["ring_divs"] == 0
    assert det_bk == bareiss_det_exact(zero_diag) == cofactor_det_exact(zero_diag)

    # Verify Cayley-Hamilton: p_A(A) == 0 matrix over exact Z!
    A = np.array(zero_diag, dtype=object)
    m = A.shape[0]
    poly_eval = np.zeros((m, m), dtype=object)
    A_pow = np.eye(m, dtype=object)
    for c in reversed(coeffs):
        poly_eval = poly_eval + c * A_pow
        A_pow = A_pow @ A
    assert np.all(poly_eval == 0)

    # 3. Randomized parity across m=1..7 and rings Z, F_2, F_3, F_5 + det == perm (mod 2)
    rng = np.random.default_rng(601)
    for m in range(1, 8):
        M = rng.integers(-5, 6, size=(m, m), dtype=np.int64)
        gt = bareiss_det_exact(M.tolist())
        assert berkowitz_det(M.tolist(), mod=None, enforce_nodiv_guard=True) == gt
        if m <= 5:
            assert gt == cofactor_det_exact(M.tolist())
        for p in (2, 3, 5):
            det_p = berkowitz_det(M.tolist(), mod=p, enforce_nodiv_guard=True)
            assert det_p == (gt % p)
            if p == 2:
                assert det_p == (permanent_ryser(M) % 2)


def test_glynn_gray_vs_ryser_exact_integer_parity() -> None:
    # Closed-form controls: J_m (m!), I_m (1), derangements J_m - I_m (!m)
    derangements = {1: 0, 2: 1, 3: 2, 4: 9, 5: 44, 6: 265}
    for m in range(1, 7):
        J = np.ones((m, m), dtype=np.int64)
        I = np.eye(m, dtype=np.int64)
        D = J - I
        assert permanent_glynn_gray(J) == math.factorial(m)
        assert permanent_glynn_gray(I) == 1
        assert permanent_glynn_gray(D) == derangements[m]
        assert permanent_ryser_naive(D) == derangements[m]

    # Empty 0x0 matrix
    assert permanent_glynn_gray(np.zeros((0, 0), dtype=np.int64)) == 1
    assert permanent_ryser_naive(np.zeros((0, 0), dtype=np.int64)) == 1

    # Random signed matrices m=3..9
    rng = np.random.default_rng(602)
    for m in range(3, 10):
        A = rng.integers(-6, 7, size=(m, m), dtype=np.int64)
        g = permanent_glynn_gray(A)
        r = permanent_ryser(A)
        rn = permanent_ryser_naive(A)
        assert g == r == rn
        if m <= 6:
            assert g == permanent_naive(A)


def test_waring_decompositions_and_apolarity_lower_bound() -> None:
    # Exact polarization for x1*x2*x3 (rank 4)
    w_xyz = [
        (Fraction(1, 24), [Fraction(1), Fraction(1), Fraction(1)]),
        (Fraction(-1, 24), [Fraction(1), Fraction(1), Fraction(-1)]),
        (Fraction(-1, 24), [Fraction(1), Fraction(-1), Fraction(1)]),
        (Fraction(-1, 24), [Fraction(-1), Fraction(1), Fraction(1)]),
    ]
    assert verify_waring_decomposition_Q(w_xyz, {(1, 1, 1): Fraction(1)}, degree=3)
    # Negative control: corrupt one weight -> must fail!
    w_bad = list(w_xyz)
    w_bad[0] = (Fraction(1, 12), w_xyz[0][1])
    assert not verify_waring_decomposition_Q(w_bad, {(1, 1, 1): Fraction(1)}, degree=3)

    # Exact Catalecticant + Apolarity proof that WaringRank_C(x1*x2*x3) >= 4
    proof = catalecticant_apolarity_proof_x1x2x3()
    assert proof["rank_C12_catalecticant"] == 3
    assert proof["rank_C21_catalecticant"] == 3
    assert proof["apolar_deg2_nullity"] == 3
    assert proof["kernel_is_exact_span_d1sq_d2sq_d3sq"] is True
    assert proof["waring_rank_lower_bound_proved"] == 4
    assert proof["apolarity_proof_valid"] is True


def test_complex_quaternion_and_commutator_tensors() -> None:
    # 1. Complex multiplication T_C: C99 compresses 4 -> 3 and lifts to exact Z
    TC = build_complex_mul_tensor()
    Uc, Vc, Wc = tensor_to_schoolbook(TC)
    assert verify_tensor_scheme(Uc, Vc, Wc, TC, p=None)
    r_c = run_c_fg2_search(Uc, Vc, Wc, TC, max_steps=3000, target_rank=3, allow_plus=True, seed=603)
    assert r_c.verified and r_c.best_rank == 3
    lift_c = sign_lift_gf2_scheme(r_c.U, r_c.V, r_c.W, TC)
    assert lift_c["z_liftable"] and lift_c["z_verified_exact"]

    # 2. Quaternion multiplication T_H: exact Howell-Lafon rank-8 verified over Q and 2*T_H over Z
    TH = build_quaternion_mul_tensor()
    Uh, Vh, Wh = tensor_to_schoolbook(TH)
    assert verify_tensor_scheme(Uh, Vh, Wh, TH, p=None)
    U8, V8, W8_Q = get_howell_lafon_quaternion_8mul_Q()
    assert verify_tensor_scheme_Q(U8.tolist(), V8.tolist(), W8_Q, TH)
    W8_x2 = np.array([[int(c * 2) for c in row] for row in W8_Q], dtype=np.int64)
    assert verify_tensor_scheme(U8, V8, W8_x2, 2 * TH, p=None)

    # 3. 2x2 Commutator [A, B] = AB - BA: C99 discovers exact rank-5 over Z!
    T_comm = build_commutator_2x2_tensor(trace_zero=False)
    Ucm, Vcm, Wcm = tensor_to_schoolbook(T_comm)
    assert Ucm.shape == (12, 4)
    assert verify_tensor_scheme(Ucm, Vcm, Wcm, T_comm, p=None)
    r_cm = run_c_fg2_search(Ucm, Vcm, Wcm, T_comm, max_steps=8000, target_rank=5, allow_plus=True, seed=604)
    assert r_cm.verified and r_cm.best_rank == 5
    lift_cm = sign_lift_gf2_scheme(r_cm.U, r_cm.V, r_cm.W, T_comm)
    assert lift_cm["z_liftable"] and lift_cm["z_verified_exact"]
    Uz, Vz, Wz = lift_cm["lifted_matrices"]
    assert verify_tensor_scheme(Uz, Vz, Wz, T_comm, p=None)
    rng = np.random.default_rng(605)
    for _ in range(10):
        A = rng.integers(-50, 50, size=(2, 2), dtype=np.int64)
        B = rng.integers(-50, 50, size=(2, 2), dtype=np.int64)
        C = (Wz.T @ ((Uz @ A.reshape(4)) * (Vz @ B.reshape(4)))).reshape(2, 2)
        assert np.array_equal(C, A @ B - B @ A)


def test_slice_rank_gl3_invariance_and_exact_z_walk() -> None:
    # 1. Verify slice-rank signature is invariant under a non-monomial GL_3(Z) shear P
    Ul, Vl, Wl = get_laderman_3x3_scheme()
    sig0 = compute_slice_rank_signature(Ul, Vl, Wl, p=None)
    P = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    P_inv = np.array([[1, -1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    # Apply (A, B, C) -> (P A, B, P C): transform U_r -> (P^{-T} U_r) and W_r -> (P W_r)
    Ul_t = np.array([(P_inv.T @ Ul[r].reshape(3, 3)).reshape(9) for r in range(23)], dtype=np.int64)
    Wl_t = np.array([(P @ Wl[r].reshape(3, 3)).reshape(9) for r in range(23)], dtype=np.int64)
    sig1 = compute_slice_rank_signature(Ul_t, Vl, Wl_t, p=None)
    assert sig0["ordered_rank_triples"] == sig1["ordered_rank_triples"]
    assert sig0["sorted_rank_triples"] == sig1["sorted_rank_triples"]

    # 2. Verify walk_exact_z_flip_graph preserves exact Z reconstruction on <2,2,2> schoolbook
    T2 = build_rect_matmul_tensor(2, 2, 2)
    Us0, Vs0, Ws0 = tensor_to_schoolbook(T2)
    walk = walk_exact_z_flip_graph(Us0, Vs0, Ws0, T2, steps=40, mode="random", seed=606)
    assert walk["all_verified_over_Z"] is True
    assert walk["distinct_count"] >= 2
    assert verify_tensor_scheme(*walk["best_scheme"], T2, p=None)


def test_wave06_json_artifact_integrity() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    json_path = repo_root / "data" / "campaign_100" / "wave_06.json"
    if not json_path.exists():
        pytest.skip("data/campaign_100/wave_06.json not yet generated")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_06"
    assert data["hypotheses_count"] == 10
    assert data["all_tensor_lifts_verified_over_Z"] is True
    assert data["all_det_perm_verified_exact"] is True

    by_id = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i:03d}" for i in range(73, 83)]
    assert list(by_id.keys()) == expected_ids

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        assert by_id[hid]["status"] in valid_statuses
        assert isinstance(by_id[hid]["metrics"], dict)

    # Independently verify the saved H-082 rank-5 exact-Z commutator scheme directly from JSON!
    h82_scheme = by_id["H-082"]["metrics"]["discovered_exact_Z_scheme"]
    U5 = np.array(h82_scheme["U"], dtype=np.int64)
    V5 = np.array(h82_scheme["V"], dtype=np.int64)
    W5 = np.array(h82_scheme["W"], dtype=np.int64)
    assert U5.shape == (5, 4)
    assert verify_tensor_scheme(U5, V5, W5, build_commutator_2x2_tensor(trace_zero=False), p=None)
