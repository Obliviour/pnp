"""Fast (< 2.0s) unit, algebraic-invariant, symbolic Laurent border-rank, Winograd CRT,
and live-artifact verification tests for Wave 26 (H-273 .. H-282)."""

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
    verify_tensor_scheme_Q,
)
from pnp_lab.case_studies.algebraic.wave16_tensor_frontiers import (
    build_jordan_3x3_tensor,
    matrix_rank_exact_Q,
    matrix_rank_mod_p,
)
from pnp_lab.case_studies.algebraic.wave21_border_rank_algebras import (
    build_direct_sum_tensor,
    build_schonhage_direct_sum_border_witness,
    verify_laurent_border_scheme,
)
from pnp_lab.case_studies.algebraic.wave23_algebraic_circuits_gct import (
    build_det_or_perm_poly,
    exact_perm_int,
    lie_stabilizer_dimensions,
)
from pnp_lab.case_studies.algebraic.wave26_final_tensor_frontier import (
    build_cyclic_conv_tensor,
    build_embedded_ut5_rank34_scheme,
    build_perm3_16cube_waring_identity,
    build_sedenion_mul_tensor,
    build_skew_n_mul_tensor,
    build_ut5_mul_tensor,
    build_winograd_crt_cyclic_conv_Q,
    compute_exact_spd_eq1,
    eval_2x2_squaring_5mul,
    extract_ut5_residual_t21,
    solve_cw_1st_power_omega,
    ut5_vec_to_mat,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE26_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_26.json"


def test_wave26_builders_spd_waring_winograd_and_laurent() -> None:
    rng = np.random.default_rng(26001)

    # 1. UT5 x UT5 tensor, embedded Strassen rank-34, and 8x8x9 residual T_21
    T_ut5 = build_ut5_mul_tensor()
    assert T_ut5.shape == (15, 15, 15) and int(np.count_nonzero(T_ut5)) == 35
    U34, V34, W34 = build_embedded_ut5_rank34_scheme()
    assert U34.shape == (34, 15) and verify_tensor_scheme(U34, V34, W34, T_ut5, p=None)
    T21, a_act, b_act, c_act, clean_triples = extract_ut5_residual_t21()
    assert T21.shape == (8, 8, 9) and int(np.count_nonzero(T21)) == 21
    assert len(a_act) == 8 and len(b_act) == 8 and len(c_act) == 9 and len(clean_triples) == 14

    # 2. Universal Skew_n x Skew_n char-2 mode-3 flattening rank law (n = 2..6)
    for n in range(2, 7):
        T_sk = build_skew_n_mul_tensor(n)
        d = n * (n - 1) // 2
        assert T_sk.shape == (d, d, n * n)
        M3 = T_sk.transpose(2, 0, 1).reshape(n * n, d * d)
        rk_f3 = matrix_rank_mod_p(M3, 3)
        rk_f2 = matrix_rank_mod_p(M3, 2)
        if n == 2:
            assert rk_f3 == 1 and rk_f2 == 1
        else:
            assert rk_f3 == n * n and rk_f2 == n * n - 1
        diag_idx = [i * n + i for i in range(n)]
        assert np.array_equal(np.sum(T_sk[:, :, diag_idx], axis=2), -2 * np.eye(d, dtype=np.int64))

    # 3. Exact n=2, 3, 4 SPD_{1,=1} + Lie-stabilizer Rank-Nullity identity
    for n, exp_det, exp_perm in ((2, 10, 10), (3, 65, 77), (4, 226, 250)):
        N = n * n
        det_p = build_det_or_perm_poly(n, is_perm=False)
        perm_p = build_det_or_perm_poly(n, is_perm=True)
        sd_det = compute_exact_spd_eq1(det_p, N)
        sd_perm = compute_exact_spd_eq1(perm_p, N)
        st_det = lie_stabilizer_dimensions(det_p, N)
        st_perm = lie_stabilizer_dimensions(perm_p, N)
        assert sd_det["dim_spd_1_eq1"] == exp_det
        assert sd_perm["dim_spd_1_eq1"] == exp_perm
        assert sd_det["dim_spd_1_eq1"] + st_det["dim_strict_stab"] == N * N
        assert sd_perm["dim_spd_1_eq1"] + st_perm["dim_strict_stab"] == N * N

    # 4. Perm_3 16-cube Waring identity & 2x2 5-mul squaring
    w16 = build_perm3_16cube_waring_identity()
    assert len(w16) == 16
    for _ in range(10):
        M = rng.integers(-15, 15, size=(3, 3), dtype=np.int64)
        flat = [int(x) for x in M.reshape(-1)]
        val = sum(
            Fraction(t["coeff_96x"], 96) * (sum(c * x for c, x in zip(t["linear_form_9"], flat)) ** 3)
            for t in w16
        )
        assert val == Fraction(exact_perm_int(M.tolist()), 1)
    for _ in range(10):
        A2 = rng.integers(-50, 50, size=(2, 2), dtype=np.int64)
        assert np.array_equal(eval_2x2_squaring_5mul(A2), A2 @ A2)

    # 5. Schonhage <4,1,4> (+) <1,9,1> unit-Z border-17 + negative test + CW_6 omega
    T44, U44, V44, W44 = build_schonhage_direct_sum_border_witness(4, 4)
    cert44 = verify_laurent_border_scheme(U44, V44, W44, T44)
    assert cert44["verified_exact"] is True and cert44["border_rank"] == 17
    W44_bad = {-2: [[0] * 17 for _ in range(17)], 0: W44[0]}
    assert verify_laurent_border_scheme(U44, V44, W44_bad, T44)["verified_exact"] is False
    cw6 = solve_cw_1st_power_omega(6)
    assert cw6 is not None and abs(cw6["omega_bound"] - 2.387190) < 1e-5
    assert solve_cw_1st_power_omega(1) is None

    # 6. Winograd CRT C_3, C_4, C_5, C_6 hitting exact 2n - d(n) = (4, 5, 8, 8)
    for n, exp_r in ((3, 4), (4, 5), (5, 8), (6, 8)):
        crt = build_winograd_crt_cyclic_conv_Q(n)
        assert crt["rank"] == exp_r and crt["verified_exact_Q"] is True
        assert crt["random_30x_passed"] == 30


def test_wave26_sedenions_zero_divisors_and_json_live_witnesses() -> None:
    assert WAVE26_JSON.exists(), f"Missing generated artifact: {WAVE26_JSON}"
    data = json.loads(WAVE26_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 26
    assert data["campaign"] == "campaign_200"
    assert data["hypotheses_count"] == 10
    assert data["all_schemes_verified"] is True

    hyps = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i}" for i in range(273, 283)]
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

    # H-273: UT5 exact unit-Z witness (<= 32) & 7-step substitution lower bound 29
    m273 = hyps["H-273"]["metrics"]
    assert m273["substitution_proof"]["proven_exact_lower_bound_all_fields"] == 29
    T_ut5 = build_ut5_mul_tensor()
    Uu, Vu, Wu = _assert_unit_z(m273["champion_exact_Z_scheme"], T_ut5, max_rank=32)
    rng = np.random.default_rng(26002)
    a15 = rng.integers(-25, 25, size=15, dtype=np.int64)
    b15 = rng.integers(-25, 25, size=15, dtype=np.int64)
    assert np.array_equal(ut5_vec_to_mat(Wu.T @ ((Uu @ a15) * (Vu @ b15))), ut5_vec_to_mat(a15) @ ut5_vec_to_mat(b15))

    # H-274: Universal Skew_n char-2 flattening rank law
    m274 = hyps["H-274"]["metrics"]
    assert m274["universal_law_n_ge_3_verified"] is True
    assert m274["n2_degenerate_rank1_all_fields"] is True
    assert m274["dual_prime_all_agreed"] is True

    # H-275: 3x3 Jordan AB + BA pure-integer W_denom=1 witness
    m275 = hyps["H-275"]["metrics"]
    ch_d1 = m275["champion_pure_Z_denom1_scheme"]
    assert ch_d1 is not None and ch_d1["W_denominator"] == 1 and ch_d1["rank"] <= 23
    assert verify_tensor_scheme(
        np.array(ch_d1["U"], dtype=np.int64),
        np.array(ch_d1["V"], dtype=np.int64),
        np.array(ch_d1["W"], dtype=np.int64),
        build_jordan_3x3_tensor(),
        p=None,
    )

    # H-276: n=4 SPD_{1,=1} & GCT Lie-stabilizer unification
    m276 = hyps["H-276"]["metrics"]
    assert m276["all_rank_nullity_identities_exact"] is True
    assert m276["n4_250_minus_226_equals_30_minus_6_equals_24"] is True

    # H-277: Perm_3 16-cube Waring & Matrix Squaring advantage
    m277 = hyps["H-277"]["metrics"]
    assert m277["perm3_16cube_waring"]["symbolic_polynomial_identity_exact"] is True
    assert m277["perm3_16cube_waring"]["random_50x_exact_Fraction_passed"] == 50
    assert m277["matrix_squaring_2x2"]["scalar_muls"] == 5
    assert m277["matrix_squaring_2x2"]["random_50x_exact_int_passed"] == 50
    assert m277["matrix_squaring_3x3"]["scalar_muls"] == 19
    assert m277["matrix_squaring_3x3"]["random_50x_exact_Fraction_passed"] == 50

    # H-278: Schonhage <4,1,4> (+) <1,9,1> border-17 witness & CW_q optimum at q=6
    m278 = hyps["H-278"]["metrics"]
    s44 = m278["schonhage_414_plus_191"]
    assert s44["border_rank"] == 17 and s44["savings"] == 8
    assert s44["global_min_pair_in_2_to_7"] == [4, 4]
    assert abs(s44["tau_exact"] - 2.548000) < 1e-5
    lw = s44["laurent_witness"]
    T44 = build_direct_sum_tensor(build_rect_matmul_tensor(4, 1, 4), build_rect_matmul_tensor(1, 9, 1))
    assert verify_laurent_border_scheme(
        {int(k): v for k, v in lw["U_poly"].items()},
        {int(k): v for k, v in lw["V_poly"].items()},
        {int(k): v for k, v in lw["W_poly"].items()},
        T44,
    )["verified_exact"] is True
    assert m278["cw_1st_power_curve"]["optimal_q"] == 6
    assert abs(m278["cw_1st_power_curve"]["optimal_omega"] - 2.387190) < 1e-5

    # H-279: Rectangular <2,3,5>_25 & <2,2,7>_25 exact unit-Z witnesses
    m279 = hyps["H-279"]["metrics"]
    _assert_unit_z(m279["rect_235"]["champion_exact_Z_scheme"], build_rect_matmul_tensor(2, 3, 5), max_rank=25)
    _assert_unit_z(m279["rect_227"]["champion_exact_Z_scheme"], build_rect_matmul_tensor(2, 2, 7), max_rank=25)
    assert m279["rect_227"]["all_n2_to_n7_exact_ceil_7n_over_2"] is True

    # H-280: Sedenions zero-divisor + exact unit-Z rank-128 & F_2 collapse witnesses
    m280 = hyps["H-280"]["metrics"]
    T_S = build_sedenion_mul_tensor()
    zd_a = np.zeros(16, dtype=np.int64)
    zd_a[3] = 1
    zd_a[10] = 1
    zd_b = np.zeros(16, dtype=np.int64)
    zd_b[6] = 1
    zd_b[15] = -1
    assert np.all(np.einsum("ijk,i,j->k", T_S, zd_a, zd_b) == 0)
    assert m280["zero_divisor_e3_plus_e10_times_e6_minus_e15_exact_zero"] is True
    _assert_unit_z(m280["champion_exact_Z_128_scheme"], T_S, max_rank=128)
    f2_ch = m280["champion_F2_scheme"]
    assert f2_ch["rank"] <= 63
    assert verify_tensor_scheme(
        np.array(f2_ch["U"], dtype=np.int64),
        np.array(f2_ch["V"], dtype=np.int64),
        np.array(f2_ch["W"], dtype=np.int64),
        T_S,
        p=2,
    )

    # H-281: Winograd CRT C_3..C_6 exact Q witnesses
    m281 = hyps["H-281"]["metrics"]
    assert m281["all_4_hit_winograd_2n_minus_dn"] is True
    assert m281["c3_char3_inseparability_flip_F2_4_lt_F3_5"] is True
    assert m281["c4_char2_inseparability_flip_F3_5_lt_F2_8"] is True
    for n, exp_r in ((3, 4), (4, 5), (5, 8), (6, 8)):
        cw = m281["per_n"][f"C_{n}"]["winograd_Q_witness"]
        Uc = np.array(cw["U"], dtype=np.int64)
        Vc = np.array(cw["V"], dtype=np.int64)
        Wsc = np.array(cw["W_scaled"], dtype=np.int64)
        dc = int(cw["W_denominator"])
        T_cn = build_cyclic_conv_tensor(n)
        assert Uc.shape[0] == exp_r
        assert verify_tensor_scheme(Uc, Vc, Wsc, dc * T_cn, p=None)
        assert verify_tensor_scheme_Q(
            Uc.tolist(), Vc.tolist(), [[Fraction(int(x), dc) for x in r] for r in Wsc], T_cn
        )

    # H-282: Master Campaign 1+2 tensor catalog (>= 20 live-verified schemes, zero contradictions)
    m282 = hyps["H-282"]["metrics"]
    assert m282["total_schemes_live_verified"] >= 30
    assert m282["all_schemes_live_verified"] is True
    assert m282["zero_contradictions"] is True
    assert matrix_rank_exact_Q(build_skew_n_mul_tensor(3).transpose(2, 0, 1).reshape(9, 9)) == 9
