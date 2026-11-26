"""Fast deterministic unit & artifact integrity tests for Wave 34 (`H-353`..`H-362`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave14_ppad_pcp_quantum import (
    build_3sat_problem_diagonal,
    solve_lemke_howson_exact,
    verify_nash_equilibrium_exact,
)
from pnp_lab.case_studies.algebraic.wave19_sos_qaoa_ppad import (
    construct_linear_2valley_3sat_trap,
)
from pnp_lab.case_studies.algebraic.wave23_algebraic_circuits_gct import (
    build_det_or_perm_poly,
    build_imm_2_n_poly,
)
from pnp_lab.case_studies.algebraic.wave24_crypto_ip_avgcase import (
    exact_bareiss_det_int,
    generate_lwe_instance,
)
from pnp_lab.case_studies.algebraic.wave34_gct_sos8_bkz_quantum import (
    GKR_PRIME,
    apsp_via_min_plus_squaring,
    build_dense_hamiltonian_components,
    build_layered_arithmetic_circuit,
    build_sn_terwilliger_blocks,
    compute_higher_shift_spd,
    construct_nonsquare_svs_embedded_game,
    construct_unit_vector_dual_cyclic_game,
    decode_lwe_kannan_bkz,
    detect_negative_triangle_bruteforce,
    detect_negative_triangle_via_min_plus,
    exact_bkz_reduce,
    exact_max_clique_number,
    find_max_psd_k_pseudocal,
    floyd_warshall_exact,
    generate_gnp_graph,
    goldreich_p5_degree4_xl,
    laurent_canonical_moments,
    min_plus_from_neg_triangle_oracle,
    min_plus_mul,
    run_gkr_protocol,
    run_qaoa_2valley,
    solve_kn_sos_symmetry_reduced,
    support_enumeration_exact,
    three_sum_bruteforce,
    three_sum_meet_in_middle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE34_JSON = REPO_ROOT / "data" / "campaign_3_depth" / "wave_34.json"
DEPTH_OPTION4_LEAN = REPO_ROOT / "lean" / "PnpLab" / "DepthOption4.lean"


def test_h353_gct_higher_shift_spd_exact() -> None:
    det4 = build_det_or_perm_poly(4, is_perm=False)
    perm4 = build_det_or_perm_poly(4, is_perm=True)
    imm24, n_imm = build_imm_2_n_poly(4)

    r_det = compute_higher_shift_spd(det4, 16)
    r_perm = compute_higher_shift_spd(perm4, 16)
    r_imm = compute_higher_shift_spd(imm24, n_imm)

    assert r_det["dual_prime_verified"] and r_perm["dual_prime_verified"] and r_imm["dual_prime_verified"]
    assert r_perm["spd_1_eq1"]["rank"] - r_det["spd_1_eq1"]["rank"] == 24
    assert r_det["spd_2_eq1"]["rank"] == 416 and r_perm["spd_2_eq1"]["rank"] == 512
    assert r_det["spd_1_eq2"]["rank"] == 1712 and r_perm["spd_1_eq2"]["rank"] == 2080
    assert r_perm["spd_1_eq2"]["syzygies"] == 96 == 16 * r_perm["spd_1_eq1"]["syzygies"]


def test_h354_k7_symmetry_reduced_sos_barrier() -> None:
    # Verify exact Laurent 48x integer blocks for K_7 SoS-6
    m7 = laurent_canonical_moments(7)
    blks = build_sn_terwilliger_blocks(7, 3)
    total_dim = sum(b["dim"] * b["multiplicity"] for b in blks)
    assert total_dim == 64

    r3 = solve_kn_sos_symmetry_reduced(7, 3, verify_full_matrix=True)
    r4 = solve_kn_sos_symmetry_reduced(7, 4, verify_full_matrix=True)
    assert abs(r3["primal_cut"] - 12.25) < 1e-6
    assert abs(r4["primal_cut"] - 12.0) < 1e-6
    assert r3["duality_gap"] < 1e-8 and r4["duality_gap"] < 1e-8
    assert r3["full_vs_block_spectrum_max_err"] < 1e-10
    assert r4["full_vs_block_spectrum_max_err"] < 1e-10
    assert m7[2] == -1 / 6 or str(m7[2]) == "-1/6"


def test_h355_sos4_planted_clique_pseudocal() -> None:
    A = generate_gnp_graph(16, 0.5, seed=35516)
    om, wit = exact_max_clique_number(A)
    assert om == len(wit) and om >= 3
    res_bhk = find_max_psd_k_pseudocal(A, mode="bhk16")
    res_mpw = find_max_psd_k_pseudocal(A, mode="mpw")
    assert res_bhk["min_eig"] >= -1e-9 and res_bhk["k_pseudo_pE_sum"] > 0.5
    assert res_mpw["min_eig"] >= -1e-9 and res_mpw["k_pseudo_pE_sum"] > 0.5


def test_h356_bkz_unimodular_exact() -> None:
    inst = generate_lwe_instance(n=6, m=12, q=101, sigma=1.0, seed=35601)
    for beta in (2, 4, 6):
        B_red, U, cert = exact_bkz_reduce(inst["basis"], beta=beta, max_tours=4)
        assert cert["unimodular_verified"] and cert["u_times_b_exact"]
        assert abs(exact_bareiss_det_int(U)) == 1
        dec = decode_lwe_kannan_bkz(inst, beta=beta, B_A_red=B_red)
        assert dec["unimodular_ok"] and dec["recovered"]


def test_h357_goldreich_d4_xl_exact() -> None:
    # Over-determined n=10, m=25 should recover exact x* and satisfy G(x_rec) == y
    res = goldreich_p5_degree4_xl(10, 25, seed=35701, include_syz_multiples=True)
    assert res["d4_recovered"] and res["d4_output_verified"]
    assert res["d4_linear_pivots"] == 10


def test_h358_nonstoq_hamiltonians_and_qaoa_unitarity() -> None:
    H_B, H_XX, H_YY = build_dense_hamiltonian_components(4)
    assert np.allclose(H_B, H_B.T) and np.allclose(H_XX, H_XX.T) and np.allclose(H_YY, H_YY.T)
    # Genuine non-stoquasticity: positive off-diagonal entries exist in H_XX and H_YY
    assert float(np.max(H_XX - np.diag(np.diag(H_XX)))) > 0.0
    assert float(np.max(H_YY - np.diag(np.diag(H_YY)))) > 0.0

    clauses = construct_linear_2valley_3sat_trap(6)
    diag_P = build_3sat_problem_diagonal(clauses, 6)
    q_stoq = run_qaoa_2valley(6, diag_P, p_layers=2, use_xx_mixer=False, seed=3581, n_restarts=2)
    q_xx = run_qaoa_2valley(6, diag_P, p_layers=2, use_xx_mixer=True, seed=3582, n_restarts=2)
    assert q_stoq["max_unitarity_err"] < 1e-12
    assert q_xx["max_unitarity_err"] < 1e-12


def test_h359_nonsquare_svs_and_unit_vector_exact() -> None:
    A_uv, B_uv = construct_unit_vector_dual_cyclic_game(3)
    res_uv = solve_lemke_howson_exact(A_uv, B_uv, initial_label=0)
    assert res_uv["exact_zero_regret"] and verify_nash_equilibrium_exact(A_uv, B_uv, res_uv["p"], res_uv["q"])["verified"]

    A_ns, B_ns = construct_nonsquare_svs_embedded_game(3, 2)
    enum_res = support_enumeration_exact(A_ns, B_ns, top_down=False, stop_at_first=False)
    assert len(enum_res["equilibria"]) == 1
    assert enum_res["equilibria"][0][0] == 2  # strictly intermediate support (2 < 3 rows, 2 < 6 cols)
    for lbl in range(9):
        r = solve_lemke_howson_exact(A_ns, B_ns, initial_label=lbl)
        assert r["exact_zero_regret"]
        assert verify_nash_equilibrium_exact(A_ns, B_ns, r["p"], r["q"])["verified"]


def test_h360_apsp_negtri_and_3sum_parity() -> None:
    rng = np.random.default_rng(36099)
    W = rng.integers(1, 30, size=(12, 12), dtype=np.int64)
    np.fill_diagonal(W, 0)
    D_fw, _ = floyd_warshall_exact(W)
    D_sq, _, _ = apsp_via_min_plus_squaring(W)
    assert np.array_equal(D_fw, D_sq)
    assert detect_negative_triangle_bruteforce(W)[0] == detect_negative_triangle_via_min_plus(W)[0] is False

    # Plant negative triangle
    W_neg = W.copy()
    np.fill_diagonal(W_neg, 50)
    W_neg[1, 4] = 3
    W_neg[4, 9] = 3
    W_neg[9, 1] = -8
    bf_has, wit = detect_negative_triangle_bruteforce(W_neg)
    mp_has, _ = detect_negative_triangle_via_min_plus(W_neg)
    assert bf_has is True and mp_has is True and wit is not None

    B = rng.integers(1, 30, size=(12, 12), dtype=np.int64)
    C_dir, _ = min_plus_mul(W, B)
    C_orc = min_plus_from_neg_triangle_oracle(W, B, lo=0, hi=60)
    assert np.array_equal(C_dir, C_orc)

    arr = [5, -12, 7, 19, -3, 11, -8, 22]
    assert three_sum_bruteforce(arr) == three_sum_meet_in_middle(arr) is True


def test_h361_gkr_layered_sumcheck_completeness_and_soundness() -> None:
    layers = build_layered_arithmetic_circuit(depth=3, k_bits=3, seed=36103)
    for trial in range(5):
        inputs = [(trial * 17 + j * 31 + 5) % GKR_PRIME for j in range(8)]
        res = run_gkr_protocol(layers, inputs, p=GKR_PRIME, seed=700 + trial)
        assert res["accepted"] is True

    rejected = 0
    for trial in range(25):
        inputs = [(trial * 13 + j * 19 + 3) % GKR_PRIME for j in range(8)]
        res = run_gkr_protocol(layers, inputs, p=GKR_PRIME, seed=800 + trial, cheat_output_delta=(trial % 100) + 1)
        if not res["accepted"]:
            rejected += 1
    assert rejected >= 24


def test_h362_lean_source_tcb_and_wave34_artifact() -> None:
    assert DEPTH_OPTION4_LEAN.exists()
    lean_text = DEPTH_OPTION4_LEAN.read_text(encoding="utf-8")
    # Strict TCB hygiene using hardened comment-stripping scanner
    import sys
    scripts_dir = str(DEPTH_OPTION4_LEAN.parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]
    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/DepthOption4.lean") == []
    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert not re.search(r"\bsorry\b", cleaned)
    assert not re.search(r"\badmit\b", cleaned)
    assert "native_decide" not in cleaned
    assert "#print axioms" not in cleaned
    for thm in (
        "k5_maxcut_opt_le_6",
        "k7_maxcut_opt_le_12",
        "k7_sos6_strict_gap_rat",
        "apsp_neg_triangle_iff",
        "tropical_square_monotone",
        "bkz_unimodular_det_inv_3x3",
    ):
        assert f"theorem {thm}" in lean_text

    assert WAVE34_JSON.exists()
    data = json.loads(WAVE34_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 34
    assert data["hypotheses_count"] == 10
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(353, 363)]
    h362 = data["hypotheses"][-1]
    assert h362["status"] == "confirmed"
    assert h362["metrics"]["zero_sorry"] is True
    assert h362["metrics"]["zero_classical_choice"] is True
