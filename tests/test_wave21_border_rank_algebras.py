"""Fast (< 2.0s) unit, algebraic-invariant, symbolic border-rank, and live-artifact verification tests
for Wave 21 (H-223 .. H-232)."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    build_rect_matmul_tensor,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.algebraic.wave06_algebraic_and_int_lifting import (
    build_quaternion_mul_tensor,
    verify_tensor_scheme_Q,
)
from pnp_lab.case_studies.algebraic.wave11_c_int_tensors import (
    build_octonion_mul_tensor,
    eval_octonion_mul_int,
)
from pnp_lab.case_studies.algebraic.wave16_tensor_frontiers import (
    build_jordan_3x3_tensor,
    matrix_rank_exact_Q,
    matrix_rank_mod_p,
)
from pnp_lab.case_studies.algebraic.wave21_border_rank_algebras import (
    build_bini_2x2_corner_tensor,
    build_complex_2x2_matmul_tensor,
    build_direct_sum_tensor,
    build_embedded_strassen_ut4_scheme,
    build_f5_split_complex_2x2_rank14_scheme,
    build_jordan_2x2_tensor,
    build_poly_mul_tensor,
    build_schonhage_direct_sum_border_witness,
    build_skew4_mul_tensor,
    build_sym2_mul_tensor,
    build_toom_cook_exact_Q,
    build_ut4_mul_tensor,
    build_w3_tensor,
    canonical_z_scheme_sig,
    enumerate_exact_z_1hop_neighborhood,
    get_bini_corner_exact_border_witness,
    get_canonical_strassen_2x2_scheme,
    get_w3_exact_border_witness,
    skew4_vec_to_mat,
    sym2_vec_to_mat,
    ut4_vec_to_mat,
    verify_laurent_border_scheme,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE21_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_21.json"


def test_wave21_tensor_builders_and_exact_constructions() -> None:
    rng = np.random.default_rng(21001)

    # 1. UT4 x UT4 tensor & embedded Strassen rank-19 unit-Z scheme
    T_ut4 = build_ut4_mul_tensor()
    assert T_ut4.shape == (10, 10, 10) and int(np.count_nonzero(T_ut4)) == 20
    U19, V19, W19 = build_embedded_strassen_ut4_scheme()
    assert U19.shape == (19, 10)
    assert verify_tensor_scheme(U19, V19, W19, T_ut4, p=None)
    assert int(np.max(np.abs(U19))) <= 1 and int(np.max(np.abs(V19))) <= 1 and int(np.max(np.abs(W19))) <= 1
    for _ in range(5):
        a = rng.integers(-25, 25, size=10, dtype=np.int64)
        b = rng.integers(-25, 25, size=10, dtype=np.int64)
        pred = W19.T @ ((U19 @ a) * (V19 @ b))
        assert np.array_equal(ut4_vec_to_mat(pred), ut4_vec_to_mat(a) @ ut4_vec_to_mat(b))

    # 2. Skew4 x Skew4 char-2 mode-3 flattening separation (Q=16, F3=16, F2=15)
    T_sk4 = build_skew4_mul_tensor()
    assert T_sk4.shape == (6, 6, 16)
    M3 = T_sk4.transpose(2, 0, 1).reshape(16, 36)
    assert matrix_rank_exact_Q(M3) == 16
    assert matrix_rank_mod_p(M3, 3) == 16
    assert matrix_rank_mod_p(M3, 2) == 15
    a6 = rng.integers(-15, 15, size=6, dtype=np.int64)
    b6 = rng.integers(-15, 15, size=6, dtype=np.int64)
    assert np.array_equal(
        np.einsum("ijk,i,j->k", T_sk4, a6, b6).reshape(4, 4),
        skew4_vec_to_mat(a6) @ skew4_vec_to_mat(b6),
    )

    # 3. Sym2 x Sym2 & Jordan 2x2
    T_sym2 = build_sym2_mul_tensor()
    assert T_sym2.shape == (3, 3, 4) and int(np.count_nonzero(T_sym2)) == 8
    s1 = rng.integers(-20, 20, size=3, dtype=np.int64)
    s2 = rng.integers(-20, 20, size=3, dtype=np.int64)
    assert np.array_equal(
        np.einsum("ijk,i,j->k", T_sym2, s1, s2).reshape(2, 2),
        sym2_vec_to_mat(s1) @ sym2_vec_to_mat(s2),
    )

    T_jor2 = build_jordan_2x2_tensor()
    assert T_jor2.shape == (4, 4, 4)
    A2 = rng.integers(-20, 20, size=(2, 2), dtype=np.int64)
    B2 = rng.integers(-20, 20, size=(2, 2), dtype=np.int64)
    assert np.array_equal(
        np.einsum("ijk,i,j->k", T_jor2, A2.reshape(-1), B2.reshape(-1)).reshape(2, 2),
        A2 @ B2 + B2 @ A2,
    )

    # 4. Complex <2,2,2>_C & exact F_5 rank-14 splitting
    T2C = build_complex_2x2_matmul_tensor()
    assert T2C.shape == (8, 8, 8) and int(np.count_nonzero(T2C)) == 32
    U14, V14, W14 = build_f5_split_complex_2x2_rank14_scheme()
    assert U14.shape == (14, 8) and verify_tensor_scheme(U14, V14, W14, T2C, p=5)

    # 5. Exact Toom-Cook Q schemes for d=1..4
    for d in (1, 2, 3, 4):
        tc = build_toom_cook_exact_Q(d)
        assert tc["toom_cook_rank_Q"] == 2 * d + 1
        assert tc["verified_exact_Q"] is True
        assert tc["random_30x_passed"] == 30


def test_wave21_symbolic_laurent_border_verifier_and_geometry() -> None:
    # W_3 rank-2 exact symbolic border decomposition
    T_w3 = build_w3_tensor()
    Uw, Vw, Ww = get_w3_exact_border_witness()
    cert_w3 = verify_laurent_border_scheme(Uw, Vw, Ww, T_w3)
    assert cert_w3["verified_exact"] is True and cert_w3["border_rank"] == 2

    # Negative check: breaking eps^{-1} cancellation must fail verification
    Ww_bad = {-1: [[1, 0], [1, 0]], 0: [[0, 1], [0, 0]]}
    cert_bad = verify_laurent_border_scheme(Uw, Vw, Ww_bad, T_w3)
    assert cert_bad["verified_exact"] is False and cert_bad["neg_powers_identically_zero"] is False

    # Bini 2x2 corner (a12=0) unit-{-1,0,+1} rank-5 exact symbolic border decomposition
    T_bini = build_bini_2x2_corner_tensor()
    Ub, Vb, Wb = get_bini_corner_exact_border_witness()
    cert_bini = verify_laurent_border_scheme(Ub, Vb, Wb, T_bini)
    assert cert_bini["verified_exact"] is True and cert_bini["border_rank"] == 5

    # Schonhage strict border-rank sub-additivity witnesses: <2,1,3>+<1,2,1> (7<8) & <3,1,3>+<1,4,1> (10<13)
    T_s23, U_s23, V_s23, W_s23 = build_schonhage_direct_sum_border_witness(2, 3)
    assert verify_laurent_border_scheme(U_s23, V_s23, W_s23, T_s23)["verified_exact"] is True
    T_s33, U_s33, V_s33, W_s33 = build_schonhage_direct_sum_border_witness(3, 3)
    assert verify_laurent_border_scheme(U_s33, V_s33, W_s33, T_s33)["verified_exact"] is True

    # Canonical signature gauge invariance + Strassen 1-hop neighborhood check
    Us, Vs, Ws = get_canonical_strassen_2x2_scheme()
    T2 = build_rect_matmul_tensor(2, 2, 2)
    assert verify_tensor_scheme(Us, Vs, Ws, T2, p=None)
    # Row permutation + sign flip gauge leaves signature identical
    perm = [6, 2, 0, 5, 1, 4, 3]
    Us2, Vs2, Ws2 = Us[perm].copy(), Vs[perm].copy(), Ws[perm].copy()
    Us2[0] *= -1
    Ws2[0] *= -1
    Vs2[3] *= -1
    Ws2[3] *= -1
    assert canonical_z_scheme_sig(Us, Vs, Ws) == canonical_z_scheme_sig(Us2, Vs2, Ws2)
    nb = enumerate_exact_z_1hop_neighborhood(Us, Vs, Ws, T2)
    assert nb["total_valid_exact_Z_1hop_flips"] == 0


def test_wave21_json_artifact_schema_and_live_witness_verification() -> None:
    assert WAVE21_JSON.exists(), f"Missing generated artifact: {WAVE21_JSON}"
    data = json.loads(WAVE21_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 21
    assert data["campaign"] == "campaign_200"
    assert data["hypotheses_count"] == 10
    assert data["all_schemes_verified"] is True

    hyps = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i}" for i in range(223, 233)]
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
        assert int(np.max(np.abs(U))) <= 1 and int(np.max(np.abs(V))) <= 1 and int(np.max(np.abs(W))) <= 1
        assert verify_tensor_scheme(U, V, W, T, p=None)
        if "nnz" in ch:
            assert int(np.count_nonzero(U) + np.count_nonzero(V) + np.count_nonzero(W)) == ch["nnz"]
        return U, V, W

    def _assert_exact_q(ch: dict, T: np.ndarray, max_rank: int) -> None:
        U = np.array(ch["U"], dtype=np.int64)
        V = np.array(ch["V"], dtype=np.int64)
        Ws = np.array(ch["W_scaled"], dtype=np.int64)
        d = int(ch["W_denominator"])
        rm = ch.get("rational_mode", "W")
        assert U.shape[0] == ch["rank"] <= max_rank
        assert verify_tensor_scheme(U, V, Ws, d * T, p=None)
        if rm == "W":
            assert verify_tensor_scheme_Q(U.tolist(), V.tolist(), [[Fraction(int(x), d) for x in r] for r in Ws], T)
        elif rm == "U":
            assert verify_tensor_scheme_Q([[Fraction(int(x), d) for x in r] for r in U], V.tolist(), Ws.tolist(), T)
        else:
            assert verify_tensor_scheme_Q(U.tolist(), [[Fraction(int(x), d) for x in r] for r in V], Ws.tolist(), T)

    # H-223: Quaternions H rank-8 mining & Octonion O exact-Z witness + Degen 8-square norm
    m223 = hyps["H-223"]["metrics"]
    assert m223["quaternion_mining"]["restarts"] >= 60
    assert m223["quaternion_mining"]["distinct_unit_Z_rank8_schemes_found"] >= 1
    _assert_unit_z(m223["champion_unit_Z_quat8_scheme"], build_quaternion_mul_tensor(), max_rank=8)
    T_O = build_octonion_mul_tensor()
    Uo, Vo, Wo = _assert_unit_z(m223["champion_exact_Z_octonion_scheme"], T_O, max_rank=32)
    a8 = np.array([1, -2, 3, -1, 4, -3, 2, 1], dtype=np.int64)
    b8 = np.array([-2, 1, 2, 3, -1, 2, -4, 1], dtype=np.int64)
    p8 = Wo.T @ ((Uo @ a8) * (Vo @ b8))
    assert np.array_equal(p8, eval_octonion_mul_int(a8, b8, T_O))
    assert int(np.dot(p8, p8)) == int(np.dot(a8, a8)) * int(np.dot(b8, b8))

    # H-224: 3x3 Jordan AB + BA exact Q rank <= 19 witness
    m224 = hyps["H-224"]["metrics"]
    _assert_exact_q(m224["champion_exact_Q_scheme"], build_jordan_3x3_tensor(), max_rank=19)

    # H-225: UT4 x UT4 tight rank-19 theorem + exact unit-Z witness
    m225 = hyps["H-225"]["metrics"]
    assert m225["substitution_proof"]["proven_exact_lower_bound_all_fields"] == 19
    assert m225["provably_tight_19_all_fields"] is True
    _assert_unit_z(m225["champion_exact_Z_scheme"], build_ut4_mul_tensor(), max_rank=19)

    # H-226: Symbolic Laurent border-rank witnesses for W_3 (2 < 3) & Bini 2x2 corner (5 < 6)
    m226 = hyps["H-226"]["metrics"]
    lw_w3 = m226["w3_state"]["laurent_witness"]
    assert verify_laurent_border_scheme(
        {int(k): v for k, v in lw_w3["U_poly"].items()},
        {int(k): v for k, v in lw_w3["V_poly"].items()},
        {int(k): v for k, v in lw_w3["W_poly"].items()},
        build_w3_tensor(),
    )["verified_exact"] is True
    lw_bini = m226["bini_2x2_corner_a12_zero"]["laurent_witness"]
    assert verify_laurent_border_scheme(
        {int(k): v for k, v in lw_bini["U_poly"].items()},
        {int(k): v for k, v in lw_bini["V_poly"].items()},
        {int(k): v for k, v in lw_bini["W_poly"].items()},
        build_bini_2x2_corner_tensor(),
    )["verified_exact"] is True

    # H-227: Direct-sum additivity & Schonhage strict border sub-additivity
    m227 = hyps["H-227"]["metrics"]
    assert m227["schonhage_213_plus_121"]["strict_border_subadditivity_7_lt_8"] is True
    assert m227["schonhage_313_plus_141"]["strict_border_subadditivity_10_lt_13"] is True
    lw_s23 = m227["schonhage_213_plus_121"]["laurent_witness"]
    T_s23 = build_direct_sum_tensor(build_rect_matmul_tensor(2, 1, 3), build_rect_matmul_tensor(1, 2, 1))
    assert verify_laurent_border_scheme(
        {int(k): v for k, v in lw_s23["U_poly"].items()},
        {int(k): v for k, v in lw_s23["V_poly"].items()},
        {int(k): v for k, v in lw_s23["W_poly"].items()},
        T_s23,
    )["verified_exact"] is True

    # H-228: Skew4, Sym2, Jordan2 live witness verification
    m228 = hyps["H-228"]["metrics"]
    assert m228["skew4_x_skew4"]["char2_flattening_drop_16_to_15"] is True
    _assert_unit_z(m228["skew4_x_skew4"]["champion_exact_Z_scheme"], build_skew4_mul_tensor(), max_rank=36)
    _assert_exact_q(m228["sym2_x_sym2"]["champion_exact_Q_scheme"], build_sym2_mul_tensor(), max_rank=5)
    _assert_unit_z(m228["sym2_x_sym2"]["champion_exact_Z_unit_scheme"], build_sym2_mul_tensor(), max_rank=6)
    _assert_exact_q(m228["jordan_2x2_AB_plus_BA"]["champion_exact_Q_scheme"], build_jordan_2x2_tensor(), max_rank=6)

    # H-229: <2,2,2>_C exact-Z (<= 21) & exact F_5 rank-14 splitting witness
    m229 = hyps["H-229"]["metrics"]
    T2C = build_complex_2x2_matmul_tensor()
    _assert_unit_z(m229["champion_exact_Z_scheme"], T2C, max_rank=21)
    f5_ch = m229["champion_F5_rank14_splitting_scheme"]
    assert f5_ch["rank"] == 14
    assert verify_tensor_scheme(np.array(f5_ch["U"]), np.array(f5_ch["V"]), np.array(f5_ch["W"]), T2C, p=5)

    # H-230: Toom-Cook d=1..4 exact Q witnesses & Winograd field obstruction
    m230 = hyps["H-230"]["metrics"]
    assert m230["winograd_obstruction_matched_all_12_field_degree_pairs"] is True
    for d in (1, 2, 3, 4):
        tc = m230["per_degree"][f"d{d}"]["toom_cook_Q_witness"]
        T_pd = build_poly_mul_tensor(d)
        U_p, V_p, Ws_p = np.array(tc["U"], dtype=np.int64), np.array(tc["V"], dtype=np.int64), np.array(tc["W_scaled"], dtype=np.int64)
        dq = int(tc["W_denominator"])
        assert U_p.shape[0] == 2 * d + 1
        assert verify_tensor_scheme(U_p, V_p, Ws_p, dq * T_pd, p=None)

    # H-231: Symmetry & 1-hop flip-neighborhood geometry
    m231 = hyps["H-231"]["metrics"]
    assert m231["strassen_mode_balanced"] is True
    assert m231["laderman_exact_Z_isolated"] is True
    assert set(m231["schemes"].keys()) == {
        "strassen_222_7",
        "laderman_333_23_nnz153",
        "wave8_333_23_nnz150",
        "wave11_333_23_nnz147",
    }

    # H-232: 12-tensor cross-field rank spectrum audit
    m232 = hyps["H-232"]["metrics"]
    assert m232["tensors_audited_and_live_verified"] == 12
    assert m232["all_12_live_verified"] is True
    assert len(m232["class_i_RF2_lt_RQ_char2_collapse"]) >= 2
    assert len(m232["class_ii_RQ_lt_RF2_obstruction"]) >= 2
    assert len(m232["class_iii_field_invariant"]) >= 4
