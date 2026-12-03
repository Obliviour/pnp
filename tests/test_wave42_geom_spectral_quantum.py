"""Fast deterministic unit & artifact integrity tests for Wave 42 (`H-433`..`H-442`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave42_geom_spectral_quantum import (
    REQUIRED_LEAN_THEOREMS,
    analyze_boolean_fourier,
    build_2valley_3sat_trap,
    build_easy_single_valley_3sat,
    build_glauber_symmetrized,
    build_hypercube_coboundary,
    build_integrable_1sat_diag,
    build_pauli_two_body_operator,
    build_transverse_field_hamiltonian,
    build_walksat_drift_field,
    compute_adiabatic_fubini_study_curve,
    compute_bipartite_entanglement,
    compute_fhs_berry_plaquettes,
    evaluate_cnf_energies,
    exact_gibbs_fisher_metrics,
    fwht_normalized,
    glauber_top2_eigs_lanczos,
    heat_kernel_spectral_dimension,
    hodge_decompose_1form,
    mask_to_assignment,
    oganesyan_huse_gap_ratio,
    solution_graph_laplacian_eigs,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_banded_3sat,
    generate_random_2sat,
    generate_random_3sat,
)
from pnp_lab.case_studies.sat3.verifier import verify_solution

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE42_JSON = REPO_ROOT / "data" / "campaign_5_geometry" / "wave_42.json"
LEAN_GEOM_SPECTRAL_FILE = REPO_ROOT / "lean" / "PnpLab" / "GeomSpectral.lean"


def test_h433_fwht_parseval_and_fourier_spectrum() -> None:
    # Exact Parseval & involution on a known Boolean function on Q_6
    rng = np.random.default_rng(42433)
    f = rng.integers(0, 2, size=1 << 6).astype(np.float64)
    f_hat = fwht_normalized(f)
    # Double FWHT recovers (1 / 2^n) * f
    f_rec = fwht_normalized(f_hat) * float(1 << 6)
    assert float(np.max(np.abs(f_rec - f))) < 1e-12

    res = analyze_boolean_fourier(f, n_vars=6, rho=0.8)
    assert res["parseval_err"] < 1e-13
    assert abs(sum(res["degree_profile"]) - 1.0) < 1e-12
    assert 0.0 < res["noise_stab_08_centered_norm"] <= 1.0

    # Dictator function f(x) = x_0 has exact mean degree 1.0 and centered Stab_0.8 = 0.8
    idx = np.arange(1 << 6, dtype=np.uint32)
    dictator = (idx & 1).astype(np.float64)
    dres = analyze_boolean_fourier(dictator, n_vars=6, rho=0.8)
    assert abs(dres["mean_fourier_degree"] - 1.0) < 1e-12
    assert abs(dres["noise_stab_08_centered_norm"] - 0.8) < 1e-12
    assert abs(dres["degree_profile"][0] - 1.0) < 1e-12


def test_h434_glauber_detailed_balance_and_lanczos_parity() -> None:
    n_vars = 6
    cnf = generate_random_3sat(n_vars, ratio=4.26, seed=42434)
    sat_mask, E = evaluate_cnf_energies(cnf, n_vars)
    S, perron_res = build_glauber_symmetrized(E, n_vars, beta=2.5)
    assert float(np.max(np.abs(S - S.T))) < 1e-14
    assert perron_res < 1e-13

    evals = np.linalg.eigvalsh(S)
    assert abs(float(evals[-1]) - 1.0) < 1e-12
    lam2_dense = float(evals[-2])
    lam2_lanczos, p_res, eig2_res = glauber_top2_eigs_lanczos(E, n_vars, beta=2.5, max_iter=50)
    assert p_res < 1e-13
    assert eig2_res < 1e-10
    assert abs(lam2_dense - lam2_lanczos) < 1e-11

    # Arrhenius check on 2-valley 3-SAT trap: beta=3.0 mixes much slower than beta=1.0
    trap = build_2valley_3sat_trap(6)
    sat_t, E_t = evaluate_cnf_energies(trap, 6)
    assert int(np.sum(sat_t)) == 1
    assert verify_solution(trap, mask_to_assignment(int(np.flatnonzero(sat_t)[0]), 6))
    S1, _ = build_glauber_symmetrized(E_t, 6, beta=1.0)
    S3, _ = build_glauber_symmetrized(E_t, 6, beta=3.0)
    gap1 = 1.0 - float(np.linalg.eigvalsh(S1)[-2])
    gap3 = 1.0 - float(np.linalg.eigvalsh(S3)[-2])
    assert gap3 < 0.05 * gap1


def test_h435_fubini_study_metric_avoided_crossing() -> None:
    easy = build_easy_single_valley_3sat(6)
    trap = build_2valley_3sat_trap(6)
    c_easy = compute_adiabatic_fubini_study_curve(easy, 6, n_grid=21)
    c_trap = compute_adiabatic_fubini_study_curve(trap, 6, n_grid=21)

    assert c_easy["fd_fidelity_rel_err_at_025"] < 1e-6
    assert c_trap["fd_fidelity_rel_err_at_025"] < 1e-6
    assert abs(c_trap["s_max_g"] - c_trap["s_min_gap"]) <= 0.005
    assert c_trap["max_g"] > 500.0 * c_easy["max_g"]
    assert c_trap["min_gap"] < 0.05 * c_easy["min_gap"]


def test_h436_fhs_berry_curvature_u1_gauge_invariance() -> None:
    n_vars = 4
    H0 = build_transverse_field_hamiltonian(n_vars).astype(np.complex128)
    trap = build_2valley_3sat_trap(n_vars)
    _, E = evaluate_cnf_energies(trap, n_vars)
    HP = np.diag(E.astype(np.complex128))
    H_re = build_pauli_two_body_operator(n_vars, 0, "X", 1, "X")
    H_im = (
        build_pauli_two_body_operator(n_vars, 0, "X", 1, "Y")
        + build_pauli_two_body_operator(n_vars, 0, "Y", 1, "X")
        + 0.5 * build_pauli_two_body_operator(n_vars, 0, "Z", 1, "Y")
    )
    assert float(np.max(np.abs(H_im - H_im.conj().T))) < 1e-14

    s_grid = np.linspace(0.2, 0.8, 7)
    phi_grid = np.linspace(0.0, 2.0 * math.pi, 7)
    states = np.zeros((7, 7, 1 << n_vars), dtype=np.complex128)
    for i, s in enumerate(s_grid):
        for j, phi in enumerate(phi_grid):
            H = (1.0 - s) * H0 + s * HP + 0.3 * s * (1.0 - s) * (
                math.cos(phi) * H_re + math.sin(phi) * H_im
            )
            _, evecs = np.linalg.eigh(H)
            states[i, j] = evecs[:, 0]

    F = compute_fhs_berry_plaquettes(states)
    assert float(np.max(np.abs(F))) > 1e-4

    rng = np.random.default_rng(42436)
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(7, 7)))
    F_scr = compute_fhs_berry_plaquettes(states * phases[:, :, None])
    diff = np.angle(np.exp(1j * (F_scr - F)))
    assert float(np.max(np.abs(diff))) < 1e-13


def test_h437_entanglement_area_law_vs_volume_law() -> None:
    # Product state |+>^{n} has zero entanglement (Schmidt rank 1, S_A = 0)
    prod = compute_bipartite_entanglement(np.ones(1 << 8, dtype=np.bool_), 8)
    assert prod["schmidt_rank"] == 1 and prod["entropy_bits"] < 1e-12

    # Banded 1D-chain 3-SAT (bandwidth=3) strictly obeys Area Law: rank <= 4, S_A <= 2.0
    banded = generate_banded_3sat(10, bandwidth=3, ratio=2.5, seed=42437)
    sat_b, _ = evaluate_cnf_energies(banded, 10)
    assert int(np.sum(sat_b)) >= 2
    eb = compute_bipartite_entanglement(sat_b, 10)
    assert eb["norm_err"] < 1e-13
    assert eb["schmidt_rank"] <= 4
    assert eb["entropy_bits"] <= 2.0 + 1e-9

    # Maximally entangled Bell-like identity support on 4+4 qubits has S_A = 4.0 bits
    bell_mask = np.zeros(1 << 8, dtype=np.bool_)
    for k in range(16):
        bell_mask[(k << 4) | k] = True
    ebell = compute_bipartite_entanglement(bell_mask, 8)
    assert ebell["schmidt_rank"] == 16
    assert abs(ebell["entropy_bits"] - 4.0) < 1e-12


def test_h438_discrete_hodge_chain_complex_and_curl() -> None:
    hodge = build_hypercube_coboundary(4)
    assert (hodge["n_v"], hodge["n_e"], hodge["n_f"]) == (16, 32, 24)
    assert hodge["d1_d0_err"] == 0.0
    assert hodge["orth_err"] < 1e-13
    assert hodge["dim_grad"] == 15
    assert hodge["dim_curl"] == 17
    assert hodge["dim_harmonic"] == 0

    cnf = generate_random_3sat(4, ratio=4.26, seed=42438)
    _, E = evaluate_cnf_energies(cnf, 4)
    dec_gd = hodge_decompose_1form(-(hodge["d0"] @ E.astype(np.float64)), hodge)
    assert abs(dec_gd["grad_frac"] - 1.0) < 1e-12
    assert dec_gd["curl_frac"] < 1e-24

    F_ws = build_walksat_drift_field(cnf, 4, hodge, noise_p=0.3)
    dec_ws = hodge_decompose_1form(F_ws, hodge)
    assert dec_ws["pythagoras_err"] < 1e-12
    assert dec_ws["curl_frac"] > 0.01


def test_h439_heat_kernel_exact_hypercube_and_dust() -> None:
    t_grid = np.geomspace(1e-2, 1e1, 20)
    # Full Q_6 analytical check: Z(t) = (1 + exp(-2t))^6
    eigs_q6, n_comp = solution_graph_laplacian_eigs(np.ones(1 << 6, dtype=np.bool_), 6)
    assert n_comp == 1
    Z, ds = heat_kernel_spectral_dimension(eigs_q6, t_grid)
    Z_exact = (1.0 + np.exp(-2.0 * t_grid)) ** 6
    assert float(np.max(np.abs(Z - Z_exact) / Z_exact)) < 1e-12
    assert float(np.max(ds)) > 3.0

    # Isolated 0D dust (two solutions at Hamming distance > 1): d_s(t) == 0 identically
    dust = np.zeros(1 << 6, dtype=np.bool_)
    dust[0] = True
    dust[(1 << 6) - 1] = True
    eigs_d, nc_d = solution_graph_laplacian_eigs(dust, 6)
    assert nc_d == 2
    Z_d, ds_d = heat_kernel_spectral_dimension(eigs_d, t_grid)
    assert float(np.max(np.abs(Z_d - 2.0))) < 1e-12
    assert float(np.max(np.abs(ds_d))) < 1e-14


def test_h440_rmt_oganesyan_huse_ratio() -> None:
    # Uniformly spaced picket-fence spectrum has r == 1.0
    picket = np.arange(100, dtype=np.float64)
    st_p = oganesyan_huse_gap_ratio(picket, bulk_trim=0.1)
    assert abs(st_p["mean_r"] - 1.0) < 1e-12

    # Uncoupled 1-SAT spectrum is well-formed with zero degeneracies
    H0 = build_transverse_field_hamiltonian(6)
    diag1 = build_integrable_1sat_diag(6, seed=42440)
    ev1 = np.linalg.eigvalsh(0.5 * H0 + 0.5 * np.diag(diag1))
    st1 = oganesyan_huse_gap_ratio(ev1, bulk_trim=0.2)
    assert st1["degen_frac"] == 0.0
    assert 0.15 < st1["mean_r"] < 0.65


def test_h441_gibbs_fisher_information_identities() -> None:
    # Constant energy has zero Fisher variance
    c0 = exact_gibbs_fisher_metrics(np.zeros(16, dtype=np.int32), beta=3.0)
    assert c0["fisher_info_var_E"] == 0.0 and c0["heat_capacity_Cv"] == 0.0
    assert abs(c0["s0_sat_bits"] - 4.0) < 1e-12

    # Two-level system (half E=0, half E=1): exact Var(E) = p(1-p) with p = 1/(1 + exp(-beta))
    two_lvl = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    beta = 2.0
    res = exact_gibbs_fisher_metrics(two_lvl, beta=beta)
    p = 1.0 / (1.0 + math.exp(-beta))
    expected_var = p * (1.0 - p)
    assert abs(res["fisher_info_var_E"] - expected_var) < 1e-12
    assert abs(res["heat_capacity_Cv"] - (beta * beta * expected_var)) < 1e-12


def test_h442_lean_tcb_hygiene_and_wave42_artifact() -> None:
    assert LEAN_GEOM_SPECTRAL_FILE.exists()
    lean_text = LEAN_GEOM_SPECTRAL_FILE.read_text(encoding="utf-8")

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/GeomSpectral.lean") == []
    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert not re.search(r"\bsorry\b|\bsorryAx\b|\badmit\b", cleaned)
    assert "native_decide" not in cleaned
    assert "#print axioms" not in cleaned

    for thm in REQUIRED_LEAN_THEOREMS:
        assert f"theorem {thm}" in cleaned, f"Missing Lean theorem {thm}"

    # Verify zero symbol collisions across ALL lean/PnpLab/*.lean files
    decl_re = re.compile(
        r"^\s*(?:protected\s+)?(?:theorem|def|abbrev|structure|inductive|lemma)\s+([A-Za-z0-9_']+)",
        re.MULTILINE,
    )
    my_syms = {m.group(1) for m in decl_re.finditer(cleaned)}
    for other in sorted((REPO_ROOT / "lean" / "PnpLab").glob("*.lean")):
        if other == LEAN_GEOM_SPECTRAL_FILE:
            continue
        other_clean = agent_gate.strip_lean_comments(other.read_text(encoding="utf-8"))
        other_syms = {m.group(1) for m in decl_re.finditer(other_clean)}
        assert my_syms.isdisjoint(other_syms), f"Collision with {other.name}: {my_syms & other_syms}"

    # Verify Wave 42 JSON artifact
    assert WAVE42_JSON.exists()
    data = json.loads(WAVE42_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 42
    assert data["campaign"] == "campaign_5_geometry"
    assert data["hypotheses_count"] == 10
    assert [h["id"] for h in data["hypotheses"]] == [f"H-{i}" for i in range(433, 443)]
    for h in data["hypotheses"]:
        for key in ("id", "title", "status", "elapsed_s", "claim", "verdict_summary", "metrics"):
            assert key in h, f"{h['id']} missing key {key}"
        assert h["status"] == "confirmed", f"{h['id']} status={h['status']}: {h['verdict_summary']}"
    h442 = data["hypotheses"][-1]["metrics"]
    assert h442["compile_ok"] is True
    assert h442["zero_sorry"] is True
    assert h442["zero_native_decide"] is True
    assert h442["zero_classical_choice"] is True
    assert h442["zero_warnings"] is True
    assert h442["public_theorems_count"] == len(REQUIRED_LEAN_THEOREMS)
    assert math.isfinite(data["total_elapsed_s"])
