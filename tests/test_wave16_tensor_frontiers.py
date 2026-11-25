"""Fast (< 2.0s) unit, algebraic-invariant, and live-artifact verification tests for Wave 16 (H-173 .. H-182)."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    analyze_scheme_collinearity,
    build_rect_matmul_tensor,
    get_rect_schoolbook_scheme,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.algebraic.wave06_algebraic_and_int_lifting import (
    tensor_to_schoolbook,
    verify_tensor_scheme_Q,
)
from pnp_lab.case_studies.algebraic.wave11_c_int_tensors import (
    build_octonion_mul_tensor,
    eval_octonion_mul_int,
    run_c_fg2x_search,
    sym3_vec_to_mat,
)
from pnp_lab.case_studies.algebraic.wave16_tensor_frontiers import (
    _f2_plus_one_python,
    _z_plus_one_python,
    build_jordan_3x3_tensor,
    build_skew3_mul_tensor,
    build_sl3_8x8x8_tensor,
    build_sym3_mat3_tensor,
    build_ut3_mul_tensor,
    matrix_rank_exact_Q,
    matrix_rank_mod_p,
    permute_matmul_cyclic,
    skew3_vec_to_mat,
    solve_tau_exact,
    stack_rect_m,
    stack_rect_n,
    stack_rect_p,
    transpose_matmul_scheme,
    ut3_vec_to_mat,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE16_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_16.json"


def test_wave16_tensor_builders_and_exact_linear_algebra() -> None:
    rng = np.random.default_rng(16001)

    # 1. Skew3 x Skew3: exact product parity + char-2 mode-3 flattening rank separation (Q=9, F3=9, F2=8)
    T_sk = build_skew3_mul_tensor()
    assert T_sk.shape == (3, 3, 9)
    M3_sk = T_sk.transpose(2, 0, 1).reshape(9, 9)
    assert matrix_rank_exact_Q(M3_sk) == 9
    assert matrix_rank_mod_p(M3_sk, 3) == 9
    assert matrix_rank_mod_p(M3_sk, 2) == 8
    for _ in range(5):
        a = rng.integers(-25, 25, size=3, dtype=np.int64)
        b = rng.integers(-25, 25, size=3, dtype=np.int64)
        pred = np.einsum("ijk,i,j->k", T_sk, a, b).reshape(3, 3)
        assert np.array_equal(pred, skew3_vec_to_mat(a) @ skew3_vec_to_mat(b))

    # 2. UT3 x UT3: exact product parity + 10 schoolbook terms
    T_ut = build_ut3_mul_tensor()
    assert T_ut.shape == (6, 6, 6)
    assert int(np.count_nonzero(T_ut)) == 10
    for _ in range(5):
        a = rng.integers(-25, 25, size=6, dtype=np.int64)
        b = rng.integers(-25, 25, size=6, dtype=np.int64)
        pred_v = np.einsum("ijk,i,j->k", T_ut, a, b)
        assert np.array_equal(ut3_vec_to_mat(pred_v), ut3_vec_to_mat(a) @ ut3_vec_to_mat(b))

    # 3. Sym3 x Mat3 and Jordan AB + BA
    T_sm = build_sym3_mat3_tensor()
    assert T_sm.shape == (6, 9, 9) and int(np.count_nonzero(T_sm)) == 27
    s = rng.integers(-20, 20, size=6, dtype=np.int64)
    B = rng.integers(-20, 20, size=(3, 3), dtype=np.int64)
    assert np.array_equal(
        np.einsum("ijk,i,j->k", T_sm, s, B.reshape(-1)).reshape(3, 3),
        sym3_vec_to_mat(s) @ B,
    )

    T_jor = build_jordan_3x3_tensor()
    assert T_jor.shape == (9, 9, 9)
    A = rng.integers(-20, 20, size=(3, 3), dtype=np.int64)
    assert np.array_equal(
        np.einsum("ijk,i,j->k", T_jor, A.reshape(-1), B.reshape(-1)).reshape(3, 3),
        A @ B + B @ A,
    )

    # 4. sl_3 8x8x8 Lie bracket skew-symmetry + Jacobi identity
    T_sl3 = build_sl3_8x8x8_tensor()
    assert T_sl3.shape == (8, 8, 8)
    assert np.array_equal(T_sl3, -T_sl3.transpose(1, 0, 2))
    x = rng.integers(-10, 10, size=8, dtype=np.int64)
    y = rng.integers(-10, 10, size=8, dtype=np.int64)
    z = rng.integers(-10, 10, size=8, dtype=np.int64)
    br = lambda u, v: np.einsum("ijk,i,j->k", T_sl3, u, v)
    assert np.all(br(x, br(y, z)) + br(y, br(z, x)) + br(z, br(x, y)) == 0)


def test_wave16_block_stacking_plus_moves_and_tau_solver() -> None:
    # Cyclic & transpose symmetries + stacking preserve exact tensor reconstruction
    U0, V0, W0 = get_rect_schoolbook_scheme(2, 3, 4)
    Uc, Vc, Wc = permute_matmul_cyclic(U0, V0, W0, 2, 3, 4)
    assert verify_tensor_scheme(Uc, Vc, Wc, build_rect_matmul_tensor(3, 4, 2), p=None)
    Ut, Vt, Wt = transpose_matmul_scheme(U0, V0, W0, 2, 3, 4)
    assert verify_tensor_scheme(Ut, Vt, Wt, build_rect_matmul_tensor(4, 3, 2), p=None)

    Ua, Va, Wa = get_rect_schoolbook_scheme(2, 2, 2)
    assert verify_tensor_scheme(*stack_rect_n(Ua, Va, Wa, 2, 2, 2, Ua, Va, Wa, 2), build_rect_matmul_tensor(4, 2, 2), p=None)
    assert verify_tensor_scheme(*stack_rect_m(Ua, Va, Wa, 2, 2, 2, Ua, Va, Wa, 2), build_rect_matmul_tensor(2, 4, 2), p=None)
    assert verify_tensor_scheme(*stack_rect_p(Ua, Va, Wa, 2, 2, 2, Ua, Va, Wa, 2), build_rect_matmul_tensor(2, 2, 4), p=None)

    # Python exact-Z and F_2 1-plus moves preserve exact tensor
    rng = np.random.default_rng(16002)
    T2 = build_rect_matmul_tensor(2, 2, 2)
    Uzp, Vzp, Wzp = _z_plus_one_python(Ua, Va, Wa, rng)
    assert verify_tensor_scheme(Uzp, Vzp, Wzp, T2, p=None)
    assert int(np.max(np.abs(Uzp))) <= 1 and int(np.max(np.abs(Vzp))) <= 1 and int(np.max(np.abs(Wzp))) <= 1
    Ufp, Vfp, Wfp = _f2_plus_one_python(Ua, Va, Wa, rng)
    assert verify_tensor_scheme(Ufp, Vfp, Wfp, T2, p=2)

    # Live small-budget C99 sanity: Skew3 x Skew3 compresses to 8 over F_2
    T_sk = build_skew3_mul_tensor()
    Usk, Vsk, Wsk = tensor_to_schoolbook(T_sk)
    r_sk = run_c_fg2x_search(Usk, Vsk, Wsk, T_sk, max_steps=6000, target_rank=8, allow_plus=True, seed=16003)
    assert r_sk.verified and r_sk.best_rank == 8

    # Exact Schönhage tau solver accuracy (< 1e-12 residual)
    assert abs(solve_tau_exact([8], 7) - math.log2(7.0)) < 1e-12
    tau_sch = solve_tau_exact([16, 9], 17)
    assert abs((16.0 ** (tau_sch / 3.0)) + (9.0 ** (tau_sch / 3.0)) - 17.0) < 1e-12
    assert 2.5479 < tau_sch < 2.5481


def test_wave16_json_artifact_schema_and_live_witness_verification() -> None:
    assert WAVE16_JSON.exists(), f"Missing generated artifact: {WAVE16_JSON}"
    data = json.loads(WAVE16_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 16
    assert data["campaign"] == "campaign_200"
    assert data["hypotheses_count"] == 10
    assert data["all_schemes_verified"] is True

    hyps = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i}" for i in range(173, 183)]
    assert sorted(hyps.keys()) == sorted(expected_ids)

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        assert hyps[hid]["status"] in valid_statuses
        assert "metrics" in hyps[hid] and "verdict_explanation" in hyps[hid]

    def _assert_unit_z(ch: dict, T: np.ndarray, max_rank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        U = np.array(ch["U"], dtype=np.int64)
        V = np.array(ch["V"], dtype=np.int64)
        W = np.array(ch["W"], dtype=np.int64)
        assert U.shape[0] == ch["rank"] <= max_rank
        assert int(np.max(np.abs(U))) <= 1
        assert int(np.max(np.abs(V))) <= 1
        assert int(np.max(np.abs(W))) <= 1
        assert verify_tensor_scheme(U, V, W, T, p=None)
        if "nnz" in ch:
            assert int(np.count_nonzero(U) + np.count_nonzero(V) + np.count_nonzero(W)) == ch["nnz"]
        return U, V, W

    # H-173: Octonions exact unit-Z witness beating Wave 11's 33 (<= 32) + Degen 8-square norm check
    T_O = build_octonion_mul_tensor()
    Uo, Vo, Wo = _assert_unit_z(hyps["H-173"]["metrics"]["champion_exact_Z_scheme"], T_O, max_rank=32)
    a8 = np.array([2, -3, 1, 4, -2, 5, -1, 3], dtype=np.int64)
    b8 = np.array([-1, 2, -4, 3, 1, -2, 6, -1], dtype=np.int64)
    p8 = Wo.T @ ((Uo @ a8) * (Vo @ b8))
    assert np.array_equal(p8, eval_octonion_mul_int(a8, b8, T_O))
    assert int(np.dot(p8, p8)) == int(np.dot(a8, a8)) * int(np.dot(b8, b8))

    # H-174: <3,3,4> exact unit-Z witness (<= 30)
    _assert_unit_z(hyps["H-174"]["metrics"]["champion_exact_Z_scheme"], build_rect_matmul_tensor(3, 3, 4), max_rank=30)

    # H-175: <3,3,3> connected exact unit-Z rank-23 sparsity witness (<= 147, deg_Z > 0)
    c175 = hyps["H-175"]["metrics"]["champion_exact_Z_scheme"]
    U3, V3, W3 = _assert_unit_z(c175, build_rect_matmul_tensor(3, 3, 3), max_rank=23)
    assert c175["nnz"] <= 147
    assert int(analyze_scheme_collinearity(U3, V3, W3, p=None)["total_flip_degree"]) > 0

    # H-176: <2,2,5> rank 18 and <2,2,6> rank 21 exact unit-Z witnesses
    _assert_unit_z(hyps["H-176"]["metrics"]["rect_225"]["champion_exact_Z_scheme"], build_rect_matmul_tensor(2, 2, 5), max_rank=18)
    _assert_unit_z(hyps["H-176"]["metrics"]["rect_226"]["champion_exact_Z_scheme"], build_rect_matmul_tensor(2, 2, 6), max_rank=21)

    # H-177: <3,4,4> exact unit-Z witness (<= 40, strictly beating schoolbook 48)
    _assert_unit_z(hyps["H-177"]["metrics"]["champion_exact_Z_scheme"], build_rect_matmul_tensor(3, 4, 4), max_rank=40)

    # H-178: sl_3 commutator char != 2 audit
    m178 = hyps["H-178"]["metrics"]
    assert m178["f3_restarts_total"] >= 20
    assert m178["f3_best_rank"] <= 20

    # H-179: Skew3 x Skew3 (Z=9, F_2=8) & UT3 x UT3 (provably tight 10)
    T_sk = build_skew3_mul_tensor()
    m179_sk = hyps["H-179"]["metrics"]["skew3_x_skew3"]
    assert m179_sk["char2_rank_separation_verified"] is True
    _assert_unit_z(m179_sk["champion_exact_Z_scheme"], T_sk, max_rank=9)
    f2_sk = m179_sk["champion_F2_rank8_scheme"]
    assert f2_sk["rank"] == 8
    assert verify_tensor_scheme(np.array(f2_sk["U"]), np.array(f2_sk["V"]), np.array(f2_sk["W"]), T_sk, p=2)

    m179_ut = hyps["H-179"]["metrics"]["ut3_x_ut3"]
    assert m179_ut["proven_exact_lower_bound_all_fields"] == 10
    assert m179_ut["provably_incompressible_tight"] is True
    _assert_unit_z(m179_ut["champion_exact_Z_scheme"], build_ut3_mul_tensor(), max_rank=10)

    # H-180: Sym3 x Mat3 (<= 20 over Z) & Jordan AB + BA (exact-Z unit + exact-Q <= 20!)
    _assert_unit_z(hyps["H-180"]["metrics"]["sym3_x_mat3"]["champion_exact_Z_scheme"], build_sym3_mat3_tensor(), max_rank=20)
    m180_j = hyps["H-180"]["metrics"]["jordan_3x3_AB_plus_BA"]
    assert m180_j["char2_collapse_to_commutator_verified"] is True
    T_jor = build_jordan_3x3_tensor()
    _assert_unit_z(m180_j["champion_exact_Z_unit_scheme"], T_jor, max_rank=30)
    jq = m180_j["champion_exact_Q_scheme"]
    assert jq is not None and jq["rank"] <= 20
    Uq, Vq, Wqs = np.array(jq["U"], dtype=np.int64), np.array(jq["V"], dtype=np.int64), np.array(jq["W_scaled"], dtype=np.int64)
    dq = int(jq["W_denominator"])
    assert verify_tensor_scheme(Uq, Vq, Wqs, dq * T_jor, p=None)
    W_frac = [[Fraction(int(x), dq) for x in row] for row in Wqs]
    assert verify_tensor_scheme_Q(Uq.tolist(), Vq.tolist(), W_frac, T_jor)

    # H-181: 5 tensors x 25 seeds lift-density benchmark
    m181 = hyps["H-181"]["metrics"]
    assert m181["seeds_per_tensor_per_method"] == 25
    assert set(m181["per_tensor"].keys()) == {"rect_222", "rect_223", "quaternions_H", "sym3_x_sym3", "rect_224"}
    assert m181["quaternion_f2_mod4_obstruction_confirmed"] is True

    # H-182: 11-scheme Strassen / Schönhage exponent audit
    m182 = hyps["H-182"]["metrics"]
    assert m182["schemes_audited_and_live_verified"] == 11
    assert len(m182["rectangular_schemes_beating_laderman"]) >= 4
    assert abs(m182["strassen_omega_log2_7"] - math.log2(7.0)) < 1e-6
    assert abs(m182["laderman_omega_log3_23"] - (math.log(23.0) / math.log(3.0))) < 1e-6
