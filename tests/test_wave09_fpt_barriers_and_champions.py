"""Fast automated verification & unit tests for Wave 9 (H-103 .. H-112).

Designed to run in < 5 seconds under `.venv/bin/pytest`.
Independently verifies core algorithms, exact parity invariants, and all saved
exact-Z tensor schemes / certificates in `data/campaign_100/wave_09.json`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.sherali_adams_sos import (
    generate_all8_3cnf,
    generate_k3_2coloring_3var_cnf,
)
from pnp_lab.case_studies.algebraic.tensor_rank_3x3 import get_laderman_3x3_scheme
from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    build_rect_matmul_tensor,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.algebraic.wave06_algebraic_and_int_lifting import tensor_to_schoolbook
from pnp_lab.case_studies.algebraic.wave07_convex_and_games import (
    make_complete_graph,
    make_cycle_graph,
)
from pnp_lab.case_studies.algebraic.wave08_finegrained_and_tensors import (
    build_commutator_3x3_tensor,
    eval_commutator_3x3_tz_scheme,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.matmul import count_matmul, solve_matmul
from pnp_lab.case_studies.sat3.solvers.tensor_counter import count_tensor_network
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave09_fpt_barriers_and_champions import (
    build_conditional_parity_trap,
    build_jordan_3x3_tensor,
    buss_kernelize_vc,
    compute_overlap_multiplicity_stats,
    eval_bilinear_3x3_scheme,
    eval_luby_rackoff_feistel_8bit,
    fourier_degree_weights,
    generate_structured_hub_vc_graph,
    generate_topology_3sat,
    lift_jordan_off_to_full_z,
    solve_cdcl_xor,
    solve_ctds_logspace_rk23,
    solve_maxcut_gw_triangle_sdp,
    solve_sa2_admm_certified,
    solve_vc_bruteforce,
    solve_vc_fpt_branching,
    verify_vertex_cover,
    walsh_hadamard_spectrum,
)


def test_h103_buss_kernelization_and_fpt_vc_parity() -> None:
    # Exact parity vs brute force on 8 small random graphs (n=11, mixed YES/NO)
    for idx in range(8):
        rng = random.Random(9010 + idx * 13)
        n = 11
        edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.28]
        k = 4 + (idx % 3)
        bf = solve_vc_bruteforce(n, edges, k)
        fpt, _ = solve_vc_fpt_branching(n, edges, k)
        assert (bf is not None) == (fpt is not None)
        if fpt is not None:
            assert verify_vertex_cover(n, edges, fpt, k)

    # Structured hub graph (n=50, k=10): Buss shrinks >= 3x and cover is valid
    n, edges, _ = generate_structured_hub_vc_graph(50, 10, seed=9033)
    kern = buss_kernelize_vc(n, edges, 10)
    assert not kern["infeasible"]
    assert kern["active_initial"] / max(1, kern["kernel_vertices"]) >= 3.0
    sol, _ = solve_vc_fpt_branching(n, edges, 10)
    assert sol is not None and verify_vertex_cover(n, edges, sol, 10)


def test_h104_treewidth_topologies_exact_count_parity() -> None:
    ranks = {}
    for topo in ("chain_bw2", "grid_4x4", "banded_bw6", "random_3sat"):
        clauses = generate_topology_3sat(topo, n_vars=16, m_clauses=48, seed=9040)
        assert len(clauses) == 48
        c_tn, st = count_tensor_network(clauses, 16, max_rank=20)
        c_mm, _ = count_matmul(clauses, 16)
        assert c_tn == c_mm
        ranks[topo] = int(st["peak_rank"])
    assert ranks["chain_bw2"] < ranks["grid_4x4"] < ranks["random_3sat"]


def test_h105_in_search_cdcl_xor_parity_and_conditional_trap() -> None:
    # 12 random 3-SAT seeds parity against CDCL and Matmul
    for idx in range(12):
        n = 4 + (idx % 7)
        cnf = generate_random_3sat(n, ratio=4.26, seed=9050 + idx * 17)
        sol_x, _ = solve_cdcl_xor(cnf, n)
        sol_c, _ = solve_cdcl(cnf, n)
        sol_m, _ = solve_matmul(cnf, n)
        assert (sol_x is not None) == (sol_c is not None) == (sol_m is not None)
        if sol_x is not None:
            assert verify_solution(cnf, sol_x)

    # SAT conditional-parity control (Copy A odd UNSAT, Copy B even SAT)
    cnf_sat, n_sat = build_conditional_parity_trap(3, 4, odd_a=True, odd_b=False, seed=9055)
    sol_sat, _ = solve_cdcl_xor(cnf_sat, n_sat)
    assert sol_sat is not None and verify_solution(cnf_sat, sol_sat)

    # UNSAT conditional-parity trap refuted in <= 10 conflicts!
    cnf_unsat, n_unsat = build_conditional_parity_trap(3, 4, odd_a=True, odd_b=True, seed=9056)
    sol_u, st_u = solve_cdcl_xor(cnf_unsat, n_unsat)
    assert sol_u is None
    assert st_u["conflicts"] <= 10
    assert st_u["xor_conflicts"] >= 1


def test_h106_walsh_hadamard_parseval_and_feistel_bijection() -> None:
    # Constant-0 function -> W_0 = 1.0
    fw_const = fourier_degree_weights(walsh_hadamard_spectrum([0] * 256), 8)
    assert abs(fw_const["W_0"] - 1.0) < 1e-12

    # 8-bit XOR -> W_{<=2} = 0.0, W_8 = 1.0
    xor_bits = [x.bit_count() & 1 for x in range(256)]
    fw_xor = fourier_degree_weights(walsh_hadamard_spectrum(xor_bits), 8)
    assert abs(fw_xor["W_le_2"]) < 1e-12
    assert abs(fw_xor["W_max_deg"] - 1.0) < 1e-12

    # Reversible Luby-Rackoff Feistel is an exact bijection and balanced
    rng = random.Random(9060)
    tables = [[rng.randint(0, 15) for _ in range(16)] for _ in range(3)]
    bits, is_bij = eval_luby_rackoff_feistel_8bit(3, tables)
    assert is_bij and sum(bits) == 128
    spec = walsh_hadamard_spectrum(bits)
    assert abs(float(np.sum(spec * spec)) - 1.0) < 1e-11


def test_h107_gw_triangle_sdp_exact_certification() -> None:
    # C_5: GW+Triangle closes gap completely to exact OPT = 4.0
    c5_info = solve_maxcut_gw_triangle_sdp(*make_cycle_graph(5))
    assert c5_info["certified"]
    assert abs(c5_info["primal_opt"] - 4.0) < 1e-4
    assert c5_info["duality_gap"] < 1e-5

    # K_5: GW+Triangle hits certified 6.25 (beating Metric LP's 6.6667)
    k5_info = solve_maxcut_gw_triangle_sdp(*make_complete_graph(5))
    assert k5_info["certified"]
    assert abs(k5_info["primal_opt"] - 6.25) < 1e-4
    assert k5_info["duality_gap"] < 1e-5


def test_h108_adaptive_rk23_ctds_soundness() -> None:
    # Solves a small SAT instance cleanly with verified witness
    cnf_sat = generate_random_3sat(14, ratio=3.5, seed=9080)
    sol, st = solve_ctds_logspace_rk23(cnf_sat, 14, max_steps=600, restarts=2, seed=9081)
    assert st["overflows"] == 0
    assert sol is not None and verify_solution(cnf_sat, sol)

    # Never hallucinates SAT on UNSAT all8CNF
    cnf_unsat, n_u = generate_all8_3cnf()
    sol_u, st_u = solve_ctds_logspace_rk23(cnf_unsat, n_u, max_steps=120, restarts=1, seed=9082)
    assert sol_u is None and st_u["overflows"] == 0


def test_h110_jordan_3x3_tensor_and_diagonal_lift() -> None:
    T_full = build_jordan_3x3_tensor(off_diagonal_only=False)
    T_off = build_jordan_3x3_tensor(off_diagonal_only=True)
    assert T_full.shape == (9, 9, 9)
    assert int(np.count_nonzero(T_full)) == 51
    assert int(np.count_nonzero(T_off)) == 48
    assert T_full[0, 0, 0] == 2 and T_full[4, 4, 4] == 2 and T_full[8, 8, 8] == 2

    U_off, V_off, W_off = tensor_to_schoolbook(T_off)
    Uf, Vf, Wf = lift_jordan_off_to_full_z(U_off, V_off, W_off)
    assert verify_tensor_scheme(Uf, Vf, Wf, T_full, p=None)
    rng = np.random.default_rng(9100)
    for _ in range(5):
        A = rng.integers(-50, 50, size=(3, 3), dtype=np.int64)
        B = rng.integers(-50, 50, size=(3, 3), dtype=np.int64)
        assert np.array_equal(eval_bilinear_3x3_scheme(Uf, Vf, Wf, A, B), A @ B + B @ A)


def test_h111_sa2_admm_certified_soundness() -> None:
    # Pure width-3 UNSAT all8CNF fools SA-2 via uniform pseudo-moments
    cnf_a8, n_a8 = generate_all8_3cnf()
    res_a8 = solve_sa2_admm_certified(cnf_a8, n_a8)
    assert res_a8["certified"] and res_a8["feasible"] is True

    # Binary UNSAT K3 2-coloring is refuted with exact Farkas certificate
    cnf_k3, n_k3 = generate_k3_2coloring_3var_cnf()
    res_k3 = solve_sa2_admm_certified(cnf_k3, n_k3)
    assert res_k3["certified"] and res_k3["feasible"] is False


def test_h112_overlap_multiplicity_laderman() -> None:
    Ul, Vl, Wl = get_laderman_3x3_scheme()
    st = compute_overlap_multiplicity_stats(Ul, Vl, Wl)
    assert st["max_m"] == 3
    assert st["count_m_ge_3"] == 4
    assert st["count_m_ge_4"] == 0
    assert st["nnz"] == 153


def test_wave09_json_artifact_and_saved_champions_verified() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    json_path = repo_root / "data" / "campaign_100" / "wave_09.json"
    if not json_path.exists():
        pytest.skip("data/campaign_100/wave_09.json not yet generated")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_09"
    assert data["hypotheses_count"] == 10
    assert data["all_sat_and_vc_witnesses_verified"] is True
    assert data["all_sdp_lp_certificates_verified"] is True
    assert data["all_tensor_lifts_verified_over_Z"] is True

    by_id = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i:03d}" for i in range(103, 113)]
    assert list(by_id.keys()) == expected_ids

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        assert by_id[hid]["status"] in valid_statuses
        assert isinstance(by_id[hid]["metrics"], dict)

    rng = np.random.default_rng(9099)

    # Independently verify H-109 polished connected exact-Z rank-23 <3,3,3> champion
    T3 = build_rect_matmul_tensor(3, 3, 3)
    s109 = by_id["H-109"]["metrics"]["polished_champion_exact_Z_scheme"]
    U109 = np.array(s109["U"], dtype=np.int64)
    V109 = np.array(s109["V"], dtype=np.int64)
    W109 = np.array(s109["W"], dtype=np.int64)
    assert U109.shape == (23, 9)
    assert int(np.max(np.abs(U109))) <= 1 and int(np.max(np.abs(V109))) <= 1 and int(np.max(np.abs(W109))) <= 1
    assert verify_tensor_scheme(U109, V109, W109, T3, p=None)
    for _ in range(10):
        A = rng.integers(-100, 100, size=(3, 3), dtype=np.int64)
        B = rng.integers(-100, 100, size=(3, 3), dtype=np.int64)
        assert np.array_equal(eval_bilinear_3x3_scheme(U109, V109, W109, A, B), A @ B)

    # Independently verify H-110 saved 3x3 commutator exact-Z champion
    T_comm = build_commutator_3x3_tensor(trace_zero=True)
    s_comm = by_id["H-110"]["metrics"]["commutator_champion_scheme"]
    assert s_comm is not None
    Uc = np.array(s_comm["U"], dtype=np.int64)
    Vc = np.array(s_comm["V"], dtype=np.int64)
    Wc = np.array(s_comm["W"], dtype=np.int64)
    assert verify_tensor_scheme(Uc, Vc, Wc, T_comm, p=None)
    for _ in range(10):
        A = rng.integers(-100, 100, size=(3, 3), dtype=np.int64)
        B = rng.integers(-100, 100, size=(3, 3), dtype=np.int64)
        assert np.array_equal(eval_commutator_3x3_tz_scheme(Uc, Vc, Wc, A, B), A @ B - B @ A)

    # Independently verify H-110 saved 3x3 Jordan AB+BA exact-Z champion
    T_jord = build_jordan_3x3_tensor(off_diagonal_only=False)
    s_jord = by_id["H-110"]["metrics"]["jordan_champion_exact_Z_scheme"]
    assert s_jord is not None
    Uj = np.array(s_jord["U"], dtype=np.int64)
    Vj = np.array(s_jord["V"], dtype=np.int64)
    Wj = np.array(s_jord["W"], dtype=np.int64)
    assert verify_tensor_scheme(Uj, Vj, Wj, T_jord, p=None)
    for _ in range(10):
        A = rng.integers(-100, 100, size=(3, 3), dtype=np.int64)
        B = rng.integers(-100, 100, size=(3, 3), dtype=np.int64)
        assert np.array_equal(eval_bilinear_3x3_scheme(Uj, Vj, Wj, A, B), A @ B + B @ A)
