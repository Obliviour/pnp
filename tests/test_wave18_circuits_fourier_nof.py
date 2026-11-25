"""Fast (< 2.0s) verification suite for Wave 18 (H-193 .. H-202):
- H-193: GF(2) degree-<=2 ANF evaluation & n=12 non-symmetric K_11+x_11 beat over symmetric e_2 on MOD_3
- H-194: Dedekind D(4)=168 enumeration, verified n=4 & n=5 monotone DAG circuits & Markov's 2-NOT n=3 inverter
- H-195: Exact Pure-NumPy Simplex LP approximate degree (OR_n, PARITY_n) & full 2^n Minsky-Papert cross-check
- H-196: Kushilevitz's n=6 RP^2 function K_6 (deg=3, D=s=6, 16-sparse spectrum, XOR/AND lift ranks & UDISJ_6)
- H-197: Exact GF(2) Mobius ANF involution & Boura-Canteaut half-block degree cap / cube differential zeros on Feistel
- H-198: 3-party NOF BNS box^3 norm (O(N^4) vs brute-force) & additive Gowers U^3 on XOR_3 vs GIP_3
- H-199: Bonami-Beckner ||T_{1/sqrt(3)} f||_4 <= ||f||_2 & Borell Majority-is-Stablest stability checks
- H-200: Exhaustive 100% verification of Monotone Span Programs over GF(2), GF(3), GF(5), GF(7) + PG(2,q) obstruction
- H-201: Exact fractional block sensitivity fbs, Yao Minimax LP R_0(NAND_4)=3.0 < 4 & Snir NAND_8 speedup
- H-202: Razborov-Smolensky GF(2) subspace dimension witness (MOD_3 full doubling vs PARITY C(n-1, d) collapse)
- Integrity & schema verification of live-generated `data/campaign_200/wave_18.json`
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave13_comm_sensitivity_ac0 import (
    exact_boolean_measures,
    exact_rank_real,
    fwht_int64,
)
from pnp_lab.case_studies.algebraic.wave18_circuits_fourier_nof import (
    analyze_hypercontractivity_and_stability,
    build_extension_field_threshold_msp,
    build_kushilevitz_k6_truth_table,
    build_nof3_sign_tensor,
    build_st_conn_k4_msp,
    build_threshold_vandermonde_msp,
    chebyshev_design_matrix,
    enumerate_dedekind_n4,
    eval_quadratic_feistel_n10,
    evaluate_gf2_quad_anf,
    exact_approx_degree_or,
    exact_bns_box3_norm,
    exact_fbs,
    exact_gf2_anf_degree,
    exact_gowers_u3_norm,
    exact_snir_expected_queries_nand_tree,
    gf2_mobius_anf,
    prove_maj5_no_size5_msp_over_f2_f3,
    run_cube_differential_tests,
    smolensky_gf2_dimension_witness,
    solve_linf_approx_lp,
    solve_yao_minimax_lp_nand4,
    st_conn_k4_truth,
    verify_dag_circuit,
    verify_markov_2not_inverter_n3,
    verify_monotone_span_program,
    verify_n5_monotone_witnesses,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE18_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_18.json"


def test_h193_mod3_gf2_d2_n8_and_n12_nonsym_beat() -> None:
    # n=8: symmetric e_2 (K_8) hits exact 219/256
    edges_k8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    tt_e2_8 = evaluate_gf2_quad_anf(8, edges_k8, [], 0)
    mod3_8 = np.array([int(x.bit_count() % 3 == 0) for x in range(256)], dtype=np.int64)
    assert int(np.sum(tt_e2_8 == mod3_8)) == 219
    assert exact_gf2_anf_degree(tt_e2_8) == 2

    # n=12: symmetric e_2 hits 2938/4096, while non-symmetric K_11 ^ x_11 hits 3190/4096 (+252!)
    mod3_12 = np.array([int(x.bit_count() % 3 == 0) for x in range(4096)], dtype=np.int64)
    edges_k12 = [(i, j) for i in range(12) for j in range(i + 1, 12)]
    edges_k11 = [(i, j) for i in range(11) for j in range(i + 1, 11)]
    ag_sym12 = int(np.sum(evaluate_gf2_quad_anf(12, edges_k12, [], 0) == mod3_12))
    tt_k11_x11 = evaluate_gf2_quad_anf(12, edges_k11, [11], 0)
    ag_k11_x11 = int(np.sum(tt_k11_x11 == mod3_12))
    assert ag_sym12 == 2938
    assert ag_k11_x11 == 3190
    assert ag_k11_x11 - ag_sym12 == 252
    assert exact_gf2_anf_degree(tt_k11_x11) == 2


def test_h194_dedekind_n4_monotone_circuits_and_markov() -> None:
    X, mon_funcs = enumerate_dedekind_n4()
    assert len(mon_funcs) == 168

    # Verify T_2^4 (0xfee8) and T_3^4 (0xe880) 7-gate monotone circuits
    t2_4_gates = [
        ("OR", 0, 1),
        ("OR", 2, 3),
        ("AND", 0, 1),
        ("AND", 2, 3),
        ("AND", 4, 5),
        ("OR", 6, 7),
        ("OR", 8, 9),
    ]
    assert verify_dag_circuit(4, t2_4_gates, 0xFEE8, allow_not=False)
    assert not verify_dag_circuit(4, [("NOT", 0, -1)], 0xFFFF ^ X[0], allow_not=False)

    # Verify Markov's 2-NOT inverter for (~x0, ~x1, ~x2) on all 8 inputs
    mk = verify_markov_2not_inverter_n3()
    assert mk["not_gates_used"] == 2 and mk["verified_all_8_inputs"]

    # Verify n=5 monotone witnesses (MAJ_5 = 10 gates, T_2^5 = 10 gates)
    n5w = verify_n5_monotone_witnesses()
    assert n5w["MAJ_5_verified_all_32"] and n5w["T_2^5_verified_all_32"]


def test_h195_exact_lp_approx_degree_and_minsky_papert() -> None:
    # Exact OR_n degree scaling & strong LP duality
    r4 = exact_approx_degree_or(4, max_d=4)
    r16 = exact_approx_degree_or(16, max_d=6)
    assert r4["deg_13_01"] == 2 and r4["max_duality_gap"] < 1e-10
    assert r16["deg_13_01"] == 3 and r16["deg_13_pm1"] == 5 and r16["max_duality_gap"] < 1e-10

    # PARITY_6 at d=5 has exact eps = 0.5 (so deg_{1/3}(PARITY_6) = 6)
    f_par6 = np.array([float(k & 1) for k in range(7)], dtype=np.float64)
    sol_p6 = solve_linf_approx_lp(chebyshev_design_matrix(6, 5), f_par6)
    assert abs(sol_p6["eps"] - 0.5) < 1e-10 and sol_p6["duality_gap"] < 1e-10

    # Full 2^4 multivariate LP matches Minsky-Papert univariate LP to < 1e-12
    f_or4_full = np.array([0.0 if x == 0 else 1.0 for x in range(16)], dtype=np.float64)
    S_d2 = [s for s in range(16) if s.bit_count() <= 2]
    Phi_full = np.array(
        [[1.0 if ((x & s).bit_count() % 2 == 0) else -1.0 for s in S_d2] for x in range(16)],
        dtype=np.float64,
    )
    sol_full = solve_linf_approx_lp(Phi_full, f_or4_full)
    sol_sym = solve_linf_approx_lp(chebyshev_design_matrix(4, 2), np.array([0.0, 1.0, 1.0, 1.0, 1.0]))
    assert abs(sol_full["eps"] - sol_sym["eps"]) < 1e-12
    assert abs(sol_full["eps"] - (1.0 / 6.0)) < 1e-12


def test_h196_kushilevitz_k6_and_ranks() -> None:
    tt_k6 = build_kushilevitz_k6_truth_table()
    m = exact_boolean_measures(tt_k6, 6)
    assert m["deg"] == 3 and m["s"] == 6 and m["D"] == 6
    assert math.log(6) / math.log(3) > 1.63

    # Flat 16-term Fourier spectrum of 1 - 2*K_6
    ghat = fwht_int64(1 - 2 * np.array(tt_k6, dtype=np.int64))
    assert int(np.sum(ghat != 0)) == 16

    # Exact dual-prime ranks of 64x64 XOR-lift & AND-lift
    M_xor = np.array([[tt_k6[x ^ y] for y in range(64)] for x in range(64)], dtype=np.int64)
    M_and = np.array([[tt_k6[x & y] for y in range(64)] for x in range(64)], dtype=np.int64)
    assert exact_rank_real(M_xor) == (17, True)
    assert exact_rank_real(1 - 2 * M_xor) == (16, True)
    assert exact_rank_real(M_and) == (31, True)


def test_h197_mobius_anf_and_quadratic_feistel_cubes() -> None:
    rng = np.random.default_rng(777)
    raw = rng.integers(0, 2, size=64, dtype=np.int64)
    # Mobius transform is an exact involution over GF(2)
    assert np.array_equal(gf2_mobius_anf(gf2_mobius_anf(raw)), raw.astype(np.uint8))

    # 3-round and 4-round 10-bit quadratic Feistel obey Boura-Canteaut half-block caps (6 and 8)
    tt_r1 = eval_quadratic_feistel_n10(1, rng)
    tt_r3 = eval_quadratic_feistel_n10(3, rng)
    tt_r4 = eval_quadratic_feistel_n10(4, rng)
    assert exact_gf2_anf_degree(tt_r1) <= 2
    assert exact_gf2_anf_degree(tt_r3) <= 6
    assert exact_gf2_anf_degree(tt_r4) <= 8
    assert run_cube_differential_tests(tt_r1, 10, 3, 10, rng) == 0.0
    assert run_cube_differential_tests(tt_r3, 10, 7, 10, rng) == 0.0
    assert run_cube_differential_tests(tt_r4, 10, 9, 10, rng) == 0.0


def test_h198_nof3_bns_box3_and_gowers_u3() -> None:
    for n in (2, 3):
        F_xor = build_nof3_sign_tensor("XOR_3", n)
        F_gip = build_nof3_sign_tensor("GIP_3", n)
        assert abs(exact_bns_box3_norm(F_xor) - 1.0) < 1e-12
        assert abs(exact_bns_box3_norm(F_gip) - (3.0 / 4.0) ** (n / 8.0)) < 1e-12
    # Additive Gowers U^3 at n=2 (64 points)
    F_xor2 = build_nof3_sign_tensor("XOR_3", 2).reshape(-1)
    F_gip2 = build_nof3_sign_tensor("GIP_3", 2).reshape(-1)
    assert abs(exact_gowers_u3_norm(F_xor2) - 1.0) < 1e-12
    assert exact_gowers_u3_norm(F_gip2) < 0.80


def test_h199_bonami_beckner_and_borell() -> None:
    n = 8
    N = 1 << n
    xs = np.arange(N, dtype=np.int64)
    m_const = analyze_hypercontractivity_and_stability(np.ones(N, dtype=np.int64), n)
    m_dict = analyze_hypercontractivity_and_stability((xs & 1).astype(np.int64), n)
    m_maj7 = analyze_hypercontractivity_and_stability(
        np.array([int((x & 127).bit_count() >= 4) for x in range(N)], dtype=np.int64), n
    )
    m_par = analyze_hypercontractivity_and_stability(
        np.array([x.bit_count() & 1 for x in range(N)], dtype=np.int64), n
    )
    for m in (m_const, m_dict, m_maj7, m_par):
        assert m["bb_holds_pm1"] and m["bb_holds_01"]
    assert abs(m_const["bb_ratio_pm1"] - 1.0) < 1e-12
    assert abs(m_dict["stab_05"] - 0.5) < 1e-12
    assert m_dict["stab_05"] > m_maj7["stab_05"] > m_par["stab_05"]


def test_h200_monotone_span_programs_100pct_verified() -> None:
    # ST-CONN(K_4) exact size 6 over GF(2) and GF(3)
    for p in (2, 3):
        M, lbl, tgt = build_st_conn_k4_msp(p)
        v = verify_monotone_span_program(M, lbl, tgt, p, 6, st_conn_k4_truth)
        assert v["verified_100pct"] and v["rows_msp_size"] == 6

    # MAJ_5: size 5 over GF(5), size 10 over GF(2) (F_4 hyperoval), size 10 over GF(3) (F_9)
    maj5_fn = lambda x: int(x.bit_count() >= 3)
    M5, l5, t5 = build_threshold_vandermonde_msp(5, 3, 5)
    assert verify_monotone_span_program(M5, l5, t5, 5, 5, maj5_fn)["verified_100pct"]
    assert len(M5) == 5

    M2, l2, t2 = build_extension_field_threshold_msp(5, 3, 2, 2, [1, 1])
    assert verify_monotone_span_program(M2, l2, t2, 2, 5, maj5_fn)["verified_100pct"]
    assert len(M2) == 10

    M3, l3, t3 = build_extension_field_threshold_msp(5, 3, 3, 2, [2, 1])
    assert verify_monotone_span_program(M3, l3, t3, 3, 5, maj5_fn)["verified_100pct"]
    assert len(M3) == 10

    obs = prove_maj5_no_size5_msp_over_f2_f3()
    assert obs["obstruction_certified"]


def test_h201_fbs_yao_lp_nand4_and_snir_nand8() -> None:
    tt_nand4 = [int(((x & 3) == 3) or (((x >> 2) & 3) == 3)) for x in range(16)]
    assert abs(exact_fbs(tt_nand4, 4) - 2.0) < 1e-10

    yao = solve_yao_minimax_lp_nand4()
    assert yao["deterministic_D"] == 4
    assert abs(yao["exact_R0_yao_lp"] - 3.0) < 1e-9
    assert yao["duality_gap"] < 1e-10

    snir8 = exact_snir_expected_queries_nand_tree(3)
    assert snir8["n_leaves_D"] == 8
    assert abs(snir8["exact_worst_case_R0_uniform_recursive"] - 5.5) < 1e-9


def test_h202_smolensky_gf2_dimension_witness() -> None:
    rows6 = smolensky_gf2_dimension_witness(6, [1, 2, 3])
    rows8 = smolensky_gf2_dimension_witness(8, [1, 2, 3, 4])
    for r in rows6 + rows8:
        assert r["dim_W_MOD3"] > r["dim_W_PARITY"]
        assert r["added_dim_PARITY"] == math.comb(r["n"] - 1, r["d"])
    # Half-degree saturation check at n=8, d=4: 248/256 > 96%
    r84 = [r for r in rows8 if r["d"] == 4][0]
    assert r84["dim_W_MOD3"] == 248 and r84["dim_W_PARITY"] == 198


def test_wave18_json_schema_and_integrity() -> None:
    assert WAVE18_JSON.exists(), "data/campaign_200/wave_18.json must exist"
    data = json.loads(WAVE18_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_18"
    assert data["campaign"] == "campaign_200"
    assert data["hypothesis_range"] == "H-193 .. H-202"
    assert data["hypotheses_count"] == 10
    assert len(data["hypotheses"]) == 10
    assert len(data["spawned_questions"]) == 3

    expected_ids = [f"H-{i}" for i in range(193, 203)]
    assert [h["id"] for h in data["hypotheses"]] == expected_ids

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    counts: dict[str, int] = {}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        counts[h["status"]] = counts.get(h["status"], 0) + 1
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) > 0
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 30
        assert h["elapsed_s"] >= 0.0
    assert data["verdict_counts"] == counts
