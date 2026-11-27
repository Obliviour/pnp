"""Fast deterministic unit & artifact integrity tests for Wave 35 (`H-363`..`H-372`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave35_bqp_crypto_lab import (
    CliffordTableau,
    apply_gate_statevector,
    attack_reducible_x12_plus_1_subfield,
    attack_ring_lwe_eval_hom,
    boson_sampling_full_distribution,
    compute_path_interference_metrics,
    ec_is_on_curve,
    ec_mul,
    exact_magic_state_stabilizer_decomposition,
    explicit_hadamard_matrix,
    factor_brent_pollard_rho,
    factor_quadratic_sieve,
    factor_trial_division,
    find_prime_order_secp_curve,
    find_smooth_supersingular_curve,
    generate_balanced_semiprime,
    generate_forrelated_pair,
    generate_random_clifford_circuit,
    generate_ring_lwe_instance,
    haar_random_unitary,
    pohlig_hellman_ecdlp,
    pollard_rho_ecdlp,
    ryser_permanent,
    shor_qft_factor_semiprime,
    simulate_clifford_plus_t_via_stabilizer_sum,
    simulate_forrelation_1query,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE35_JSON = REPO_ROOT / "data" / "campaign_4_strike" / "wave_35.json"
BQP_CRYPTO_LEAN = REPO_ROOT / "lean" / "PnpLab" / "BqpCryptoLab.lean"


def test_h363_forrelation_exact_unitary_and_separation() -> None:
    rng = np.random.default_rng(10363)
    for n in (4, 6):
        f_pos, g_pos = generate_forrelated_pair(n, rng)
        r_pos = simulate_forrelation_1query(f_pos, g_pos)
        assert r_pos["unitarity_err"] < 1e-12
        assert r_pos["amp_match_err"] < 1e-13
        assert r_pos["phi_exact"] > 0.55
        assert r_pos["prob_0"] > 0.30

        N = 1 << n
        f_neg = rng.choice(np.array([-1.0, 1.0]), size=N)
        g_neg = rng.choice(np.array([-1.0, 1.0]), size=N)
        r_neg = simulate_forrelation_1query(f_neg, g_neg)
        assert r_neg["unitarity_err"] < 1e-12
        assert r_neg["amp_match_err"] < 1e-13
        assert r_pos["prob_0"] > r_neg["prob_0"]


def test_h364_clifford_tableau_exact_parity_and_large_n() -> None:
    rng = np.random.default_rng(10364)
    for n in (4, 6):
        for _ in range(3):
            circ = generate_random_clifford_circuit(n, 3 * n, rng)
            tab = CliffordTableau(n)
            sv = np.zeros(1 << n, dtype=np.complex128)
            sv[0] = 1.0 + 0.0j
            for g, a, b in circ:
                if g == "H":
                    tab.h(a)
                elif g == "S":
                    tab.s(a)
                else:
                    assert b is not None
                    tab.cnot(a, b)
                sv = apply_gate_statevector(sv, n, g, a, b)
            p_tab = tab.exact_full_distribution()
            p_sv = np.abs(sv) ** 2
            assert float(np.max(np.abs(p_tab - p_sv))) < 1e-13

    # Verify fast polynomial tableau simulation on n = 40 qubits
    tab40 = CliffordTableau(40)
    for g, a, b in generate_random_clifford_circuit(40, 160, rng):
        if g == "H":
            tab40.h(a)
        elif g == "S":
            tab40.s(a)
        else:
            assert b is not None
            tab40.cnot(a, b)
    for q in range(40):
        out, prob = tab40.measure_z(q, rng=rng)
        assert out in (0, 1) and prob in (0.5, 1.0)


def test_h365_magic_state_stabilizer_rank_and_t_injection() -> None:
    expected_chi = {1: 2, 2: 2, 3: 3, 4: 4, 6: 6}
    for t, chi_exp in expected_chi.items():
        dec = exact_magic_state_stabilizer_decomposition(t)
        assert dec["chi"] == chi_exp
        assert dec["recon_err"] < 1e-12
        assert dec["max_tableau_parity_err"] < 1e-13

    # Verify Clifford+T stabilizer-sum matches direct complex128 statevector
    rng = np.random.default_rng(10365)
    n = 5
    circ = generate_random_clifford_circuit(n, 10, rng)
    circ = circ[:3] + [("T", 0, None)] + circ[3:6] + [("T", 2, None), ("T", 4, None)] + circ[6:] + [("T", 1, None)]
    sv_direct = np.zeros(1 << n, dtype=np.complex128)
    sv_direct[0] = 1.0 + 0.0j
    for g, a, b in circ:
        sv_direct = apply_gate_statevector(sv_direct, n, g, a, b)
    sv_sum, n_branches = simulate_clifford_plus_t_via_stabilizer_sum(n, circ)
    assert n_branches == 16
    assert float(np.linalg.norm(sv_sum - sv_direct)) < 1e-12


def test_h366_shor_qft_exact_factoring() -> None:
    for idx, N in enumerate((15, 21, 35, 55, 77)):
        res = shor_qft_factor_semiprime(N, seed=10366 + idx)
        assert res["verified_pq_eq_N"] is True
        assert res["p"] * res["q"] == N
        assert 1 < res["p"] < N and 1 < res["q"] < N
        assert res["norm_err"] < 1e-13


def test_h367_classical_factoring_exact_parity() -> None:
    rng = np.random.default_rng(10367)
    for bits in (20, 28):
        N, p_true, q_true = generate_balanced_semiprime(bits, rng)
        d_tr, _ = factor_trial_division(N)
        d_rho, _ = factor_brent_pollard_rho(N)
        d_qs, _ = factor_quadratic_sieve(N)
        for d in (d_tr, d_rho, d_qs):
            assert 1 < d < N and N % d == 0
            assert {d, N // d} == {p_true, q_true}


def test_h368_ring_lwe_reducible_collapse_vs_cyclotomic() -> None:
    # Reducible x^8 - 1 collapses 100% via x |-> 1 and x |-> -1
    inst_red = generate_ring_lwe_instance(n=8, k_samples=10, q=257, sigma=1.5, negacyclic=False, seed=10368)
    a1 = attack_ring_lwe_eval_hom(inst_red, root=1)
    am1 = attack_ring_lwe_eval_hom(inst_red, root=256)
    assert a1["recovered"] is True and am1["recovered"] is True

    # Non-power-of-2 x^12 + 1 folds cleanly mod (x^4 + 1)
    inst_12 = generate_ring_lwe_instance(n=12, k_samples=4, q=257, sigma=1.5, negacyclic=True, seed=10369)
    res_12 = attack_reducible_x12_plus_1_subfield(inst_12)
    assert res_12["homomorphism_exact"] is True
    assert res_12["lll_subfield_recovered"] is True
    assert res_12["unimodular_ok"] is True

    # Power-of-2 cyclotomic x^8 + 1 has large ELOS root-2 noise blowup (> q/2)
    inst_cyc = generate_ring_lwe_instance(n=8, k_samples=10, q=257, sigma=1.5, negacyclic=True, seed=10370)
    r2 = attack_ring_lwe_eval_hom(inst_cyc, root=2)
    assert r2["projected_noise_std"] > 257 / 2.0


def test_h369_ecdlp_pohlig_hellman_and_pollard_rho() -> None:
    # Smooth-order 24-bit curve -> exact Pohlig-Hellman recovery
    sc = find_smooth_supersingular_curve(24)
    k_s = 1234567 % (sc["order"] - 2) + 1
    Q_s = ec_mul(k_s, sc["G"], sc["a"], sc["p"])
    assert Q_s is not None and ec_is_on_curve(Q_s, sc["a"], sc["b"], sc["p"])
    k_s_rec = pohlig_hellman_ecdlp(sc["G"], Q_s, sc["order"], sc["factors"], sc["a"], sc["p"])
    assert k_s_rec == k_s and ec_mul(k_s_rec, sc["G"], sc["a"], sc["p"]) == Q_s

    # Prime-order 14-bit secp256k1-family curve -> exact Pollard rho recovery
    pc = find_prime_order_secp_curve(14)
    k_p = 4321 % (pc["order"] - 2) + 1
    Q_p = ec_mul(k_p, pc["G"], pc["a"], pc["p"])
    assert Q_p is not None and ec_is_on_curve(Q_p, pc["a"], pc["b"], pc["p"])
    k_p_rec, steps = pollard_rho_ecdlp(pc["G"], Q_p, pc["order"], pc["a"], pc["p"], seed=10369)
    assert k_p_rec == k_p and ec_mul(k_p_rec, pc["G"], pc["a"], pc["p"]) == Q_p
    assert steps > 0


def test_h370_boson_sampling_ryser_conservation_and_hom() -> None:
    # Exact Ryser checks
    assert abs(ryser_permanent(np.eye(4)) - 1.0) < 1e-13
    assert abs(ryser_permanent(np.ones((4, 4))) - 24.0) < 1e-12

    rng = np.random.default_rng(10370)
    U = haar_random_unitary(4, rng)
    res = boson_sampling_full_distribution(U, k=3)
    assert res["num_fock_outcomes"] == 20
    assert res["q_conservation_err"] < 1e-12
    assert res["c_conservation_err"] < 1e-12
    assert abs(res["full_bunch_ratio"] - 6.0) < 1e-10
    assert res["tvd_quantum_vs_classical"] > 0.10


def test_h371_interference_negativity_spectrum() -> None:
    N = 16
    P_perm = np.roll(np.eye(N, dtype=np.complex128), 3, axis=0)
    r_bpp = compute_path_interference_metrics([P_perm], "BPP_Perm")
    assert r_bpp["global_negativity_bits"] == 0.0
    assert r_bpp["tvd_quantum_vs_bpp_deinterfered"] == 0.0

    H4 = explicit_hadamard_matrix(4)
    U_bv = np.diag([(-1.0) ** ((x & 11).bit_count()) for x in range(N)]).astype(np.complex128)
    r_bv = compute_path_interference_metrics([H4, U_bv, H4], "BV")
    assert r_bv["global_negativity_bits"] > 3.5
    assert abs(r_bv["peak_outcome_prob"] - 1.0) < 1e-12
    assert abs(r_bv["tvd_quantum_vs_bpp_deinterfered"] - 15.0 / 16.0) < 1e-12


def test_h372_lean_source_tcb_and_wave35_artifact() -> None:
    assert BQP_CRYPTO_LEAN.exists()
    lean_text = BQP_CRYPTO_LEAN.read_text(encoding="utf-8")

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/BqpCryptoLab.lean") == []
    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert not re.search(r"\bsorry\b", cleaned)
    assert not re.search(r"\badmit\b", cleaned)
    assert "native_decide" not in cleaned
    assert "#print axioms" not in cleaned

    for thm in (
        "shor_factor_nontrivial_of_sq_mod",
        "clifford_h_x_conj",
        "clifford_h_z_conj",
        "clifford_cnot_xi_conj",
        "clifford_cnot_iz_conj",
        "ring_lwe_eval1_add_hom",
        "ring_lwe_eval1_mul_hom",
        "forrelation_n2_sum_identity",
        "forrelation_n2_fourier_symmetry",
    ):
        assert f"theorem {thm}" in lean_text

    assert WAVE35_JSON.exists()
    data = json.loads(WAVE35_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 35
    assert data["hypotheses_count"] == 10
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(363, 373)]
    for h in data["hypotheses"]:
        assert h["status"] == "confirmed", f"{h['id']} not confirmed: {h}"
    h372 = data["hypotheses"][-1]
    assert h372["metrics"]["zero_sorry"] is True
    assert h372["metrics"]["zero_classical_choice"] is True
    assert h372["metrics"]["zero_native_decide"] is True
    assert h372["metrics"]["zero_warnings"] is True
    assert math.isfinite(data["total_elapsed_s"])
