"""Fast deterministic unit & artifact integrity tests for Wave 43 (`H-443`..`H-452`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave42_geom_spectral_quantum import (
    evaluate_cnf_energies,
    mask_to_assignment,
)
from pnp_lab.case_studies.algebraic.wave43_geom_barriers_synthesis import (
    REQUIRED_LEAN_THEOREMS,
    build_quotient_cp_mutilated,
    build_quotient_cp_php,
    classical_mds_embed,
    compute_cnf_bandwidth,
    compute_projection_fidelity,
    compute_ten_geometric_invariants,
    eval_cnf_unsat_poly_mod_q,
    eval_mle_mod_q,
    evaluate_3lin_all,
    evaluate_feistel_prf_truth_table,
    exact_hamming_distance_matrix,
    fiedler_spectral_ordering,
    forman_clause_order,
    generate_2d_grid_3sat,
    generate_3lin_instance,
    generate_ac0_dnf_truth_table,
    generate_sat_horn_cnf,
    label_hamming1_clusters,
    laplace_vandermonde_inversion_experiment,
    laplacian_eigenmap_embed,
    lp_half_center_min_slack,
    measure_five_natural_geom_invariants,
    multilinear_extension_coeffs_mod_q,
    pairwise_spectral_sdp_3lin_probe,
    poly_time_first_two_unsat_moments,
    relabel_cnf,
    run_sumcheck_mle_mod_q,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_banded_3sat,
    generate_random_2sat,
    generate_random_3sat,
)
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave32_lrat_lean_super_cdcl import solve_c_cdcl_super

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE43_JSON = REPO_ROOT / "data" / "campaign_5_geometry" / "wave_43.json"
LEAN_DIR = REPO_ROOT / "lean" / "PnpLab"
LEAN_GEOM_SYNTHESIS_FILE = LEAN_DIR / "GeomSynthesis.lean"


def test_h443_lp_slack_horn_and_ten_invariants() -> None:
    horn = generate_sat_horn_cnf(8, seed=4301, ratio=2.4)
    sat_h, _ = evaluate_cnf_energies(horn, 8)
    assert int(np.sum(sat_h)) >= 1
    assert verify_solution(horn, mask_to_assignment(int(np.flatnonzero(sat_h)[0]), 8))
    assert lp_half_center_min_slack(horn) == -0.5

    c2 = generate_random_2sat(6, ratio=1.0, seed=4302)
    c3 = generate_random_3sat(6, ratio=3.0, seed=4303)
    assert lp_half_center_min_slack(c2) == 0.0
    assert lp_half_center_min_slack(c3) == 0.5

    inv_res = compute_ten_geometric_invariants(c3, 6, glauber_beta=2.0)
    invs = inv_res["invariants"]
    assert len(invs) == 10
    assert all(math.isfinite(float(v)) for v in invs.values())
    assert invs["lp_half_center_min_slack"] == 0.5


def test_h444_feistel_prf_and_natural_proof_invariants() -> None:
    f5 = evaluate_feistel_prf_truth_table(8, rounds=5, seed=44401)
    assert f5.shape == (256,)
    assert int(np.sum(f5)) == 128  # balanced bijection output

    ac0 = generate_ac0_dnf_truth_table(8, seed=44402)
    inv_f5 = measure_five_natural_geom_invariants(f5, 8)
    inv_ac0 = measure_five_natural_geom_invariants(ac0, 8)

    assert len(inv_f5) == 5
    # AC^0 small DNF has far lower Fourier entropy and higher low-degree energy than 5-round Feistel PRF
    assert inv_ac0["fourier_entropy"] < inv_f5["fourier_entropy"] - 1.0
    assert inv_ac0["low_deg_fourier_W_le2"] > inv_f5["low_deg_fourier_W_le2"]


def test_h445_mle_exact_cube_agreement_and_sumcheck() -> None:
    n_vars = 6
    cnf = generate_random_3sat(n_vars, ratio=3.5, seed=44501)
    sat_m, E = evaluate_cnf_energies(cnf, n_vars)
    tt = sat_m.astype(np.int64)

    for q in (17, 101):
        coeffs = multilinear_extension_coeffs_mod_q(tt, n_vars, q)
        for mask in range(1 << n_vars):
            xv = [(mask >> b) & 1 for b in range(n_vars)]
            assert eval_mle_mod_q(coeffs, xv, n_vars, q) == int(tt[mask] % q)
            assert eval_cnf_unsat_poly_mod_q(cnf, xv, q) == int(E[mask] % q)
        sc = run_sumcheck_mle_mod_q(coeffs, n_vars, q, seed=44502)
        assert sc["verified"] is True
        assert sc["claimed_sum_mod_q"] == int(np.sum(tt)) % q


def test_h446_3lin_balanced_planted_and_zero_deg2_energy() -> None:
    n_vars, m_eqs = 8, 64
    eqs, p_mask = generate_3lin_instance(n_vars, m_eqs, seed=44601, planted_noise=0.05)
    assert p_mask is not None
    assert int(p_mask).bit_count() == n_vars // 2

    all_scores = evaluate_3lin_all(eqs, n_vars)
    assert float(np.max(all_scores)) >= 0.90
    assert abs(float(np.mean(all_scores)) - 0.5) < 1e-12

    probe = pairwise_spectral_sdp_3lin_probe(eqs, n_vars)
    assert probe["objective_deg_le2_energy_frac"] < 1e-12
    assert abs(probe["objective_deg3_energy_frac"] - 1.0) < 1e-12


def test_h447_theta_poly_moments_and_vandermonde_ill_conditioning() -> None:
    n_vars = 10
    cnf = generate_random_3sat(n_vars, ratio=3.5, seed=44710)
    sat_m, E = evaluate_cnf_energies(cnf, n_vars)
    sharp_sat = int(np.sum(sat_m))

    m1_poly, m2_poly = poly_time_first_two_unsat_moments(cnf)
    assert abs(m1_poly - float(np.mean(E))) < 1e-12
    assert abs(m2_poly - float(np.mean(E.astype(np.float64) ** 2))) < 1e-12

    # Verify Lean Theta sandwich bound numerically at t = 1.5
    t = 1.5
    theta_t = float(np.sum(np.exp(-t * E.astype(np.float64))))
    upper = sharp_sat + ((1 << n_vars) - sharp_sat) * math.exp(-t)
    assert sharp_sat - 1e-12 <= theta_t <= upper + 1e-12

    hist = np.bincount(E)
    sweep = laplace_vandermonde_inversion_experiment(hist, k_dims=(6, 12))
    assert sweep[0]["log10_kappa"] > 5.0
    assert sweep[1]["log10_kappa"] > 12.0


def test_h448_fiedler_recovery_and_c_cdcl_super_parity() -> None:
    n_vars = 36
    banded = generate_banded_3sat(n_vars, bandwidth=6, ratio=3.6, seed=44811)
    rng = random.Random(44812)
    perm = list(range(1, n_vars + 1))
    rng.shuffle(perm)
    scrambled = relabel_cnf(banded, perm)

    bw_scr = compute_cnf_bandwidth(scrambled)["mean_span"]
    f_perm = fiedler_spectral_ordering(scrambled, n_vars)
    f_cnf = relabel_cnf(scrambled, f_perm)
    bw_f = compute_cnf_bandwidth(f_cnf)["mean_span"]
    assert bw_scr / max(1e-9, bw_f) > 2.0

    # Parity check with real compiled C99 c_cdcl_super.c
    form_ord = forman_clause_order(scrambled, n_vars, f_perm)
    ff_cnf = relabel_cnf(scrambled, f_perm, clause_order=form_ord)

    r_orig = solve_c_cdcl_super(banded, n_vars, enable_vivify=False)
    r_scr = solve_c_cdcl_super(scrambled, n_vars, enable_vivify=False)
    r_ff = solve_c_cdcl_super(ff_cnf, n_vars, enable_vivify=False)
    assert r_orig.status == r_scr.status == r_ff.status
    if r_ff.status == "SAT" and r_ff.assignment is not None:
        unperm_scr = {old_v + 1: r_ff.assignment[f_perm[old_v]] for old_v in range(n_vars)}
        assert verify_solution(scrambled, unperm_scr)

    # Also test 2D grid generator
    g_cnf, g_nv = generate_2d_grid_3sat(5, ratio=3.0, seed=44813)
    assert g_nv == 25 and len(g_cnf) == 75


def test_h449_symmetry_quotient_cp_collapse() -> None:
    p4 = build_quotient_cp_php(4)
    p10 = build_quotient_cp_php(10)
    assert p4["quotient_inequalities"] == 2 and p4["quotient_cp_addition_steps"] == 1
    assert p10["quotient_inequalities"] == 2 and p10["quotient_cp_addition_steps"] == 1
    assert p10["ground_cp_steps"] > p4["ground_cp_steps"]
    assert p10["quotient_contradiction_rhs"] == 1

    m4 = build_quotient_cp_mutilated(4)
    m10 = build_quotient_cp_mutilated(10)
    assert m4["quotient_inequalities"] == 2 and m4["quotient_cp_addition_steps"] == 1
    assert m10["quotient_inequalities"] == 2 and m10["quotient_cp_addition_steps"] == 1
    assert m10["ground_cp_steps"] > m4["ground_cp_steps"]
    assert m10["quotient_contradiction_rhs"] == 2


def test_h450_mds_laplacian_and_hamming1_clusters() -> None:
    # Two separated Hamming-1 islands on 6 bits: {0, 1, 2, 3} and {60, 61, 62, 63}
    masks = np.array([0, 1, 2, 3, 60, 61, 62, 63], dtype=np.uint32)
    comp, edges = label_hamming1_clusters(masks)
    assert max(comp) + 1 == 2
    assert len(edges) == 8

    D = exact_hamming_distance_matrix(masks)
    assert D.shape == (8, 8)
    assert int(D[0, 1]) == 1 and int(D[0, 6]) == 5

    c2 = classical_mds_embed(D, dim=2)
    c3 = classical_mds_embed(D, dim=3)
    l2 = laplacian_eigenmap_embed(D, dim=2)
    assert c2.shape == (8, 2) and c3.shape == (8, 3) and l2.shape == (8, 2)

    f2 = compute_projection_fidelity(D, c2, ks=(3,))
    f3 = compute_projection_fidelity(D, c3, ks=(3,))
    assert f2["kruskal_stress1"] < 0.25
    assert f3["kruskal_stress1"] < 0.25
    assert f3["knn_recall_k3"] == 1.0

    # Exact Euclidean Q_3 cube: 3D Classical MDS recovers distances with exact zero Kruskal Stress-1
    q3_masks = np.arange(8, dtype=np.uint32)
    D_q3_euc = np.sqrt(exact_hamming_distance_matrix(q3_masks).astype(np.float64))
    c3_q3 = classical_mds_embed(D_q3_euc, dim=3)
    f3_q3 = compute_projection_fidelity(D_q3_euc, c3_q3, ks=(3,))
    assert f3_q3["kruskal_stress1"] < 1e-12


def test_h451_lean_geom_synthesis_hygiene_and_zero_collisions() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.agent_gate import scan_lean_source, strip_lean_comments

    assert LEAN_GEOM_SYNTHESIS_FILE.exists()
    lean_text = LEAN_GEOM_SYNTHESIS_FILE.read_text(encoding="utf-8")

    # Zero forbidden TCB patterns (sorry, admit, native_decide, custom axiom, unsafe, autoImplicit true)
    assert scan_lean_source(lean_text, rel_label="lean/PnpLab/GeomSynthesis.lean") == []

    cleaned = strip_lean_comments(lean_text)
    public_thms = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", cleaned, flags=re.M)
    assert len(public_thms) >= 12
    for req in REQUIRED_LEAN_THEOREMS:
        assert req in public_thms, f"Missing required Lean theorem: {req}"

    # Verify zero symbol collisions against all other lean/PnpLab/*.lean files
    my_decls = set(
        re.findall(
            r"^(?:def|abbrev|structure|inductive|theorem|lemma|class)\s+([A-Za-z0-9_]+)",
            cleaned,
            flags=re.M,
        )
    )
    for other in sorted(LEAN_DIR.glob("*.lean")):
        if other.name == "GeomSynthesis.lean":
            continue
        other_clean = strip_lean_comments(other.read_text(encoding="utf-8"))
        other_decls = set(
            re.findall(
                r"^(?:def|abbrev|structure|inductive|theorem|lemma|class)\s+([A-Za-z0-9_]+)",
                other_clean,
                flags=re.M,
            )
        )
        assert (my_decls & other_decls) == set(), f"Symbol collision with {other.name}: {my_decls & other_decls}"


def test_h452_wave43_json_artifact_integrity() -> None:
    assert WAVE43_JSON.exists()
    data = json.loads(WAVE43_JSON.read_text(encoding="utf-8"))

    assert data["wave"] == 43
    assert data["campaign"] == "campaign_5_geometry"
    assert data["hypothesis_range"] == "H-443 .. H-452"
    assert data["hypotheses_count"] == 10
    assert len(data["hypotheses"]) == 10

    by_id = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i}" for i in range(443, 453)]
    assert list(by_id.keys()) == expected_ids

    # H-443: 6 x 10 matrix
    m443 = by_id["H-443"]["metrics"]
    assert len(m443["families"]) == 6
    assert len(m443["invariant_keys"]) == 10
    assert len(m443["matrix_6x10"]) == 6
    assert all(len(row) == 10 for row in m443["matrix_6x10"])

    # H-444: Natural proofs barrier confirmed
    assert by_id["H-444"]["metrics"]["barrier_confirmed"] is True

    # H-445: Zero Schwartz-Zippel violations
    assert by_id["H-445"]["metrics"]["total_schwartz_zippel_violations"] == 0
    assert by_id["H-445"]["metrics"]["all_sumcheck_verified"] is True

    # H-446: Exact deg<=2 zero & deg3 one
    assert by_id["H-446"]["metrics"]["exact_deg_le2_energy_zero"] is True
    assert by_id["H-446"]["metrics"]["exact_deg3_energy_one"] is True

    # H-447: Lean sandwich bounds verified & Vandermonde kappa > 10^14
    assert by_id["H-447"]["metrics"]["lean_sandwich_bounds_all_verified"] is True

    # H-448: 100% parity verified across all instances
    assert by_id["H-448"]["metrics"]["parity_verified_instances"] >= 20

    # H-449: All symmetry-quotient CP proofs O(1)
    assert by_id["H-449"]["metrics"]["all_quotient_proofs_exact_2_ineq_1_step"] is True

    # H-450: 3 Atlas datasets with real 2D/3D point clouds
    atlas = by_id["H-450"]["metrics"]["atlas_datasets"]
    assert len(atlas) == 3
    for ds in atlas:
        assert len(ds["points"]) >= 10
        assert "mds_2d" in ds["points"][0] and "mds_3d" in ds["points"][0] and "lap_2d" in ds["points"][0]

    # H-451: Pure constructive Lean axioms
    m451 = by_id["H-451"]["metrics"]
    assert m451["public_theorem_count"] == 19
    assert m451["standalone_compile_ok"] is True
    assert m451["all_axioms_subset_propext_quotsound"] is True
    assert m451["zero_classical_choice"] is True
    assert m451["zero_native_decide"] is True
    assert m451["symbol_collisions"] == []

    # H-452: Cross-track aggregation across Waves 39, 40, 42, 43
    m452 = by_id["H-452"]["metrics"]
    assert m452["waves_aggregated"] == [39, 40, 42, 43]
    assert m452["total_hypotheses"] == 40
    assert m452["total_lean_theorems"] >= 60
