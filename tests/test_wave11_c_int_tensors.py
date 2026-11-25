"""Fast (< 2.0s) unit, parity, and live-artifact verification tests for Wave 11 (H-123 .. H-132)."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.tensor_rank_3x3 import (
    get_laderman_3x3_scheme,
    get_schoolbook_scheme,
)
from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    analyze_scheme_collinearity,
    build_rect_matmul_tensor,
    get_rect_schoolbook_scheme,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.algebraic.wave06_algebraic_and_int_lifting import (
    build_quaternion_mul_tensor,
    get_howell_lafon_quaternion_8mul_Q,
    tensor_to_schoolbook,
    verify_tensor_scheme_Q,
)
from pnp_lab.case_studies.algebraic.wave08_finegrained_and_tensors import (
    _hamilton_mul_int,
    build_commutator_3x3_tensor,
    eval_commutator_3x3_tz_scheme,
)
from pnp_lab.case_studies.algebraic.wave11_c_int_tensors import (
    build_octonion_mul_tensor,
    build_sym3_mul_tensor,
    c_fgz_degrees,
    compile_and_load_c_z_flipgraph,
    eval_octonion_mul_int,
    matrices_to_z_bitmasks,
    run_c_fg2x_search,
    run_c_fgpx_search,
    run_c_fgz_rank_search,
    run_c_fgz_sparsity_sa,
    sign_lift_general_target,
    solve_exact_rational_W,
    sym3_vec_to_mat,
    z_bitmasks_to_matrices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE11_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_11.json"


def test_c99_z_engine_compile_and_bitmask_roundtrip() -> None:
    lib = compile_and_load_c_z_flipgraph()
    assert lib is not None

    U, V, W = get_laderman_3x3_scheme()
    pu, nu, pv, nv, pw, nw = matrices_to_z_bitmasks(U, V, W)
    U2, V2, W2 = z_bitmasks_to_matrices(pu, nu, pv, nv, pw, nw, 9, 9, 9)
    assert np.array_equal(U, U2)
    assert np.array_equal(V, V2)
    assert np.array_equal(W, W2)

    coll_c, tern_c = c_fgz_degrees(U, V, W)
    coll_py = int(analyze_scheme_collinearity(U, V, W, p=None)["total_flip_degree"])
    assert coll_c == coll_py == 0
    assert tern_c == 0


def test_c99_exact_z_sa_and_rank_search_invariants() -> None:
    # 1. Exact-Z rank compression of <2,2,2> schoolbook 8 -> 7 (Strassen over exact Z!)
    T2 = build_rect_matmul_tensor(2, 2, 2)
    U0, V0, W0 = get_rect_schoolbook_scheme(2, 2, 2)
    rz = run_c_fgz_rank_search(
        U0, V0, W0, T2, max_steps=15000, target_rank=7, allow_plus=True,
        restart_patience=400, scan_interval=1, seed=1107,
    )
    assert rz.verified
    assert rz.best_rank == 7
    assert int(np.max(np.abs(rz.U))) <= 1
    assert int(np.max(np.abs(rz.V))) <= 1
    assert int(np.max(np.abs(rz.W))) <= 1

    # 2. Exact-Z SA with 1-plus/2-plus escapes preserves exact tensor over Z even from isolated Laderman
    T3 = build_rect_matmul_tensor(3, 3, 3)
    Ul, Vl, Wl = get_laderman_3x3_scheme()
    rs = run_c_fgz_sparsity_sa(
        Ul, Vl, Wl, T3, max_steps=1500, allow_plus=True, plus_patience=200, seed=1102
    )
    assert rs.verified
    assert rs.plus_applied > 0
    assert rs.best_rank <= 23
    assert verify_tensor_scheme(rs.U, rs.V, rs.W, T3, p=None)


def test_c99_extended_fg2x_and_fgpx_engines() -> None:
    # Extended GF(2) on <2,2,4> (16 -> 14) and <2,3,4> (d_v=12 > 9, 24 -> <= 20)
    T224 = build_rect_matmul_tensor(2, 2, 4)
    U0, V0, W0 = get_rect_schoolbook_scheme(2, 2, 4)
    r224 = run_c_fg2x_search(U0, V0, W0, T224, max_steps=15000, target_rank=14, allow_plus=False, seed=1103)
    assert r224.verified
    assert r224.best_rank == 14

    T234 = build_rect_matmul_tensor(2, 3, 4)
    U1, V1, W1 = get_rect_schoolbook_scheme(2, 3, 4)
    r234 = run_c_fg2x_search(U1, V1, W1, T234, max_steps=40000, target_rank=20, allow_plus=True, seed=1104)
    assert r234.verified
    assert r234.best_rank <= 21

    # Extended GF(3) on Quaternions (16 -> 8)
    TH = build_quaternion_mul_tensor()
    Uh, Vh, Wh = tensor_to_schoolbook(TH)
    r3 = run_c_fgpx_search(
        3, Uh, Vh, Wh, TH, max_steps=15000, target_rank=8, allow_plus=True,
        restart_patience=600, scan_interval=2, seed=132000,
    )
    assert r3.verified
    assert r3.best_rank == 8


def test_octonion_sym3_builders_and_exact_rational_w_lifter() -> None:
    # Octonion algebra axioms
    T_O = build_octonion_mul_tensor()
    assert T_O.shape == (8, 8, 8)
    assert int(np.count_nonzero(T_O)) == 64
    rng = np.random.default_rng(1106)
    for _ in range(5):
        x = rng.integers(-10, 10, size=8, dtype=np.int64)
        y = rng.integers(-10, 10, size=8, dtype=np.int64)
        xy = eval_octonion_mul_int(x, y, T_O)
        assert int(np.dot(xy, xy)) == int(np.dot(x, x)) * int(np.dot(y, y))
        assert np.array_equal(
            eval_octonion_mul_int(eval_octonion_mul_int(x, x, T_O), y, T_O),
            eval_octonion_mul_int(x, xy, T_O),
        )

    # Sym3 x Sym3 tensor
    T_sym = build_sym3_mul_tensor()
    assert T_sym.shape == (6, 6, 9)
    assert int(np.count_nonzero(T_sym)) == 27
    s1 = rng.integers(-20, 20, size=6, dtype=np.int64)
    s2 = rng.integers(-20, 20, size=6, dtype=np.int64)
    pred = np.einsum("ijk,i,j->k", T_sym, s1, s2).reshape(3, 3)
    assert np.array_equal(pred, sym3_vec_to_mat(s1) @ sym3_vec_to_mat(s2))

    # Exact rational W solve on Howell-Lafon U, V recovers denom=2 over Q
    TH = build_quaternion_mul_tensor()
    U_hl, V_hl, _ = get_howell_lafon_quaternion_8mul_Q()
    q_res = solve_exact_rational_W(U_hl, V_hl, TH)
    assert q_res is not None
    assert q_res["verified_Q"] is True
    assert q_res["lcm_denom"] == 2

    # General signed target sign-lifter handles signed -1 entries (Quaternion schoolbook)
    Uh, Vh, Wh = tensor_to_schoolbook(TH)
    lift = sign_lift_general_target(np.abs(Uh), np.abs(Vh), np.abs(Wh), TH)
    assert lift["z_liftable"] and lift["z_verified_exact"]


def test_wave11_json_artifact_schema_and_live_champion_verification() -> None:
    assert WAVE11_JSON.exists(), f"Missing generated artifact: {WAVE11_JSON}"
    data = json.loads(WAVE11_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 11
    assert data["hypotheses_count"] == 10
    hyps = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i}" for i in range(123, 133)]
    assert sorted(hyps.keys()) == sorted(expected_ids)

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        assert hyps[hid]["status"] in valid_statuses

    # H-123: Verify >= 50x speedup, >= 10M flips, and exact-Z <3,3,3> champion
    m123 = hyps["H-123"]["metrics"]
    assert m123["speedup_flips_per_sec_x"] >= 50.0
    assert m123["total_exact_Z_flips_evaluated"] >= 10_000_000
    c123 = m123["champion_exact_Z_scheme"]
    U, V, W = np.array(c123["U"]), np.array(c123["V"]), np.array(c123["W"])
    assert U.shape[0] == 23
    assert int(np.max(np.abs(U))) <= 1 and int(np.max(np.abs(V))) <= 1 and int(np.max(np.abs(W))) <= 1
    assert verify_tensor_scheme(U, V, W, build_rect_matmul_tensor(3, 3, 3), p=None)
    assert int(np.count_nonzero(U) + np.count_nonzero(V) + np.count_nonzero(W)) == c123["nnz"]
    assert c123["nnz"] < 150
    assert int(analyze_scheme_collinearity(U, V, W, p=None)["total_flip_degree"]) > 0

    # H-124: Verify >= 15M steps and honest barrier reporting
    m124 = hyps["H-124"]["metrics"]
    assert m124["f2_total_steps"] >= 15_000_000
    assert m124["all_restarts_verified"] is True

    # H-125 (<2,2,4>), H-126 (<2,3,4>), H-127 (<2,4,4>), H-128 (<3,3,4>) champions
    for hid, dims, max_r in (
        ("H-125", (2, 2, 4), 14),
        ("H-126", (2, 3, 4), 20),
        ("H-127", (2, 4, 4), 26),
        ("H-128", (3, 3, 4), 30),
    ):
        ch = hyps[hid]["metrics"]["champion_exact_Z_scheme"]
        assert ch is not None
        Uc, Vc, Wc = np.array(ch["U"]), np.array(ch["V"]), np.array(ch["W"])
        assert Uc.shape[0] == ch["rank"] <= max_r
        assert int(np.max(np.abs(Uc))) <= 1 and int(np.max(np.abs(Vc))) <= 1 and int(np.max(np.abs(Wc))) <= 1
        assert verify_tensor_scheme(Uc, Vc, Wc, build_rect_matmul_tensor(*dims), p=None)

    # H-129 (3x3 commutator) champion
    c129 = hyps["H-129"]["metrics"]["champion_exact_Z_scheme"]
    Uc, Vc, Wc = np.array(c129["U"]), np.array(c129["V"]), np.array(c129["W"])
    assert Uc.shape[0] == c129["rank"] <= 20
    assert verify_tensor_scheme(Uc, Vc, Wc, build_commutator_3x3_tensor(trace_zero=True), p=None)
    A = np.array([[1, -2, 3], [4, 0, -1], [-3, 2, 5]], dtype=np.int64)
    B = np.array([[2, 1, -4], [0, 3, 2], [1, -5, 1]], dtype=np.int64)
    assert np.array_equal(eval_commutator_3x3_tz_scheme(Uc, Vc, Wc, A, B), A @ B - B @ A)

    # H-130 (Octonions 8x8x8) champion
    c130 = hyps["H-130"]["metrics"]["champion_exact_Z_scheme"]
    Uo, Vo, Wo = np.array(c130["U"]), np.array(c130["V"]), np.array(c130["W"])
    assert Uo.shape[0] == c130["rank"] <= 33
    assert verify_tensor_scheme(Uo, Vo, Wo, build_octonion_mul_tensor(), p=None)

    # H-131 (Sym3 x Sym3) champion
    c131 = hyps["H-131"]["metrics"]["champion_exact_Z_scheme"]
    Us, Vs, Ws = np.array(c131["U"]), np.array(c131["V"]), np.array(c131["W"])
    assert Us.shape[0] == c131["rank"] <= 15
    assert verify_tensor_scheme(Us, Vs, Ws, build_sym3_mul_tensor(), p=None)

    # H-132 (Quaternion rank-8 1/2-scaled 2*T_H AND unit-Z T_H schemes!)
    c132 = hyps["H-132"]["metrics"]["discovered_rank8_half_Q_scheme"]
    assert c132 is not None and c132["rank"] == 8 and c132["W_denominator"] == 2
    Uq, Vq, Wq2 = np.array(c132["U"]), np.array(c132["V"]), np.array(c132["W_x2"])
    TH = build_quaternion_mul_tensor()
    assert verify_tensor_scheme(Uq, Vq, Wq2, 2 * TH, p=None)
    Wq_frac = [[Fraction(int(x), 2) for x in row] for row in Wq2]
    assert verify_tensor_scheme_Q(Uq.tolist(), Vq.tolist(), Wq_frac, TH)
    a_q = np.array([3, -5, 2, 7], dtype=np.int64)
    b_q = np.array([-4, 1, 6, -2], dtype=np.int64)
    assert np.array_equal(Wq2.T @ ((Uq @ a_q) * (Vq @ b_q)), 2 * _hamilton_mul_int(a_q.tolist(), b_q.tolist()))

    u132 = hyps["H-132"]["metrics"]["discovered_rank8_unit_Z_scheme"]
    assert u132 is not None and u132["rank"] == 8 and u132["W_denominator"] == 1
    Uu, Vu, Wu = np.array(u132["U"]), np.array(u132["V"]), np.array(u132["W"])
    assert int(np.max(np.abs(Uu))) <= 1 and int(np.max(np.abs(Vu))) <= 1 and int(np.max(np.abs(Wu))) <= 1
    assert verify_tensor_scheme(Uu, Vu, Wu, TH, p=None)
    assert np.array_equal(Wu.T @ ((Uu @ a_q) * (Vu @ b_q)), _hamilton_mul_int(a_q.tolist(), b_q.tolist()))
