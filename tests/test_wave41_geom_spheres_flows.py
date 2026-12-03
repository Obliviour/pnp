"""Fast deterministic unit & artifact integrity tests for Wave 41 (`H-423`..`H-432`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave41_geom_spheres_flows import (
    REQUIRED_LEAN_THEOREMS,
    all_pairs_shortest_path,
    bipartite_normalized_svd,
    build_3sat_pairwise_projection_sdp,
    build_max2sat_sdp_cost,
    build_maxcut_cost,
    compile_3sat_arrays,
    compute_exact_hilbert_profile,
    ctds_check_solved_batch,
    ctds_integrate_batch_rk4,
    embed_euclidean_r2,
    embed_poincare_h2,
    evaluate_3sat_fourier_decomposition,
    evaluate_cnf_all_assignments,
    exact_emd_uniform_hamming,
    exact_hypercube_minimax_barrier,
    exact_maxcut_bruteforce,
    find_hamming1_clusters,
    gw_round_maxcut,
    hamming_geodesic_min_barrier,
    lbfgs_minimize_smooth_3sat,
    make_binary_tree_edges,
    min_degree_elimination_width,
    petersen_graph,
    poincare_dist_matrix,
    run_damped_bp_and_bethe_hessian,
    smooth_3sat_energy_grad_hess,
    solve_unit_diag_sdp_bm,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_banded_3sat,
    generate_random_2sat,
    generate_random_3sat,
)
from pnp_lab.case_studies.sat3.hard_instances import xor_equation_to_cnf
from pnp_lab.case_studies.sat3.verifier import verify_solution

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE41_JSON = REPO_ROOT / "data" / "campaign_5_geometry" / "wave_41.json"
LEAN_GEOM_SPHERES_FILE = REPO_ROOT / "lean" / "PnpLab" / "GeomSpheres.lean"


def test_h423_gw_sdp_exact_canonical_graphs() -> None:
    # Exact C_5 SDP = 5(5 + sqrt(5))/8 ~= 4.5225424859, exact Max-Cut = 4
    c5_edges = [(i, (i + 1) % 5) for i in range(5)]
    C5, const5 = build_maxcut_cost(5, c5_edges)
    sdp5 = solve_unit_diag_sdp_bm(C5, const5, rank=5, max_iters=1000, restarts=3, seed=4101)
    exact_c5 = 5.0 * (5.0 + math.sqrt(5.0)) / 8.0
    assert abs(sdp5["primal_obj"] - exact_c5) < 1e-5
    assert sdp5["duality_gap"] < 1e-4
    assert exact_maxcut_bruteforce(5, c5_edges) == 4
    gw5 = gw_round_maxcut(sdp5["V"], c5_edges, n_hyperplanes=200, seed=4102)
    assert gw5["best_cut"] == 4

    # Exact K_3 SDP = 9/4 = 2.25, exact Max-Cut = 2
    k3_edges = [(0, 1), (1, 2), (0, 2)]
    C3, const3 = build_maxcut_cost(3, k3_edges)
    sdp3 = solve_unit_diag_sdp_bm(C3, const3, rank=3, max_iters=600, restarts=2, seed=4103)
    assert abs(sdp3["primal_obj"] - 2.25) < 1e-5
    assert exact_maxcut_bruteforce(3, k3_edges) == 2

    # Petersen graph exact Max-Cut = 12, SDP = 12.5
    np_, ep = petersen_graph()
    assert exact_maxcut_bruteforce(np_, ep) == 12


def test_h424_3sat_fourier_decomposition_and_xor_pairwise_blindness() -> None:
    # Single 3-XOR equation encoded as 4 3-SAT clauses has identically ZERO pairwise SDP matrix!
    cnf_xor = xor_equation_to_cnf((1, 2, 3), 1)
    Cx, constx = build_3sat_pairwise_projection_sdp(cnf_xor, 3)
    assert float(np.max(np.abs(Cx))) < 1e-12
    assert abs(constx - 3.5) < 1e-12  # 4 * 7/8 = 3.5

    # Fourier decomposition matches exact clause satisfaction count on all 8 assignments
    cnf = generate_random_3sat(6, ratio=3.5, seed=4104)
    _, counts = evaluate_cnf_all_assignments(cnf, 6)
    for mask in range(1 << 6):
        dec = evaluate_3sat_fourier_decomposition(cnf, mask)
        assert abs(dec["exact_sat_count"] - float(counts[mask])) < 1e-10


def test_h425_smooth_3sat_analytic_grad_hess_finite_diff() -> None:
    n = 6
    cnf = generate_random_3sat(n, ratio=2.5, seed=4105)
    v_idx, signs = compile_3sat_arrays(cnf)
    rng = np.random.default_rng(4105)
    x = rng.uniform(0.15, 0.85, size=n)
    val, grad, H = smooth_3sat_energy_grad_hess(x, v_idx, signs, compute_hess=True)
    assert H is not None
    assert val >= 0.0
    assert np.allclose(H, H.T, atol=1e-12)

    # Finite-difference verification of exact analytic gradient and Hessian
    eps = 1e-6
    for i in range(n):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        vp, gp, _ = smooth_3sat_energy_grad_hess(xp, v_idx, signs, compute_hess=False)
        vm, gm, _ = smooth_3sat_energy_grad_hess(xm, v_idx, signs, compute_hess=False)
        assert abs(grad[i] - (vp - vm) / (2.0 * eps)) < 1e-6
        assert np.allclose(H[:, i], (gp - gm) / (2.0 * eps), atol=1e-5)

    # L-BFGS finds V=0 on easy SAT formula
    easy = [(1, 2, 3), (-1, 2, 4), (2, -3, 5)]
    vi_e, sg_e = compile_3sat_arrays(easy)
    xs, vs, gs = lbfgs_minimize_smooth_3sat(np.full(5, 0.5), vi_e, sg_e, max_iters=150)
    assert vs < 1e-8 and gs < 1e-4


def test_h426_ctds_rk4_solves_and_verifies_easy_sat() -> None:
    cnf = generate_random_3sat(8, ratio=2.0, seed=4106)
    v_idx, signs = compile_3sat_arrays(cnf)
    rng = np.random.default_rng(4106)
    s0 = rng.uniform(-0.8, 0.8, size=(12, 8))
    esc, bits, solved = ctds_integrate_batch_rk4(s0, v_idx, signs, dt=0.05, n_steps=160)
    assert bool(np.all(solved))
    assert float(np.max(esc)) <= 8.0
    for row in bits:
        assert verify_solution(cnf, {i + 1: bool(row[i]) for i in range(8)})


def test_h427_exact_hypercube_minimax_barrier_and_emd() -> None:
    # Exact 2-cluster 3-CNF on 3 vars matching Lean `gsphTwoClusterCNF`: solutions {000, 111}
    cnf = [
        (1, 2, -3),
        (1, -2, 3),
        (1, -2, -3),
        (-1, 2, 3),
        (-1, 2, -3),
        (-1, -2, 3),
    ]
    sat_mask, counts = evaluate_cnf_all_assignments(cnf, 3)
    sols = np.nonzero(sat_mask)[0]
    clusters = find_hamming1_clusters(sols, 3)
    assert len(clusters) == 2
    energy = (len(cnf) - counts).astype(np.int32)
    b_mm = exact_hypercube_minimax_barrier(energy, 3, clusters[0], clusters[1])
    d_geo, b_geo = hamming_geodesic_min_barrier(energy, clusters[0][0], clusters[1][0])
    assert b_mm == 1
    assert d_geo == 3 and b_geo == 1
    assert abs(exact_emd_uniform_hamming(clusters[0], clusters[1]) - 3.0) < 1e-12
    assert abs(exact_emd_uniform_hamming(clusters[0], clusters[0]) - 0.0) < 1e-12


def test_h428_bethe_hessian_tree_convexity() -> None:
    # On a tree-structured 2-SAT chain, exact Bethe Hessian MUST be strictly positive definite!
    chain_cnf = [(1, 2), (-2, 3), (3, -4), (4, 5), (-5, 6)]
    res = run_damped_bp_and_bethe_hessian(chain_cnf, 6, beta=2.0)
    assert res["converged"] is True
    assert res["lambda_min"] > 0.0
    assert res["n_neg_eigs"] == 0


def test_h429_poincare_metric_beats_euclidean_on_tree() -> None:
    n = 15
    edges = make_binary_tree_edges(n)
    D = all_pairs_shortest_path(n, edges)
    _, st_r2 = embed_euclidean_r2(D, n_iters=120)
    U, st_h2 = embed_poincare_h2(D, edges, n_iters=120)
    assert float(np.max(np.linalg.norm(U, axis=1))) < 1.0
    D_h = poincare_dist_matrix(U)
    assert np.allclose(D_h, D_h.T, atol=1e-10)
    assert st_h2["mean_rel_distortion"] < st_r2["mean_rel_distortion"]


def test_h430_exact_hilbert_dim_equals_sharp_sat() -> None:
    # Check both SAT and UNSAT instances match exact #SAT
    for seed in (4130, 4131, 4132):
        cnf = generate_random_3sat(6, ratio=3.5, seed=seed)
        prof = compute_exact_hilbert_profile(cnf, 6)
        assert prof["exact_match_sharp_sat"] is True
        assert prof["full_quotient_dim"] == prof["sharp_sat"]
    # Explicit 8-clause UNSAT 3-CNF on 3 vars -> dim = 0, unit in ideal at degree 3!
    full3 = [
        (s0 * 1, s1 * 2, s2 * 3)
        for s0 in (-1, 1)
        for s1 in (-1, 1)
        for s2 in (-1, 1)
    ]
    prof_u = compute_exact_hilbert_profile(full3, 3)
    assert prof_u["sharp_sat"] == 0
    assert prof_u["full_quotient_dim"] == 0
    assert prof_u["unit_collapse_degree"] == 3


def test_h431_spectral_gap_banded_vs_random() -> None:
    n = 36
    cnf_b = generate_banded_3sat(n, bandwidth=5, ratio=4.26, seed=4131)
    cnf_r = generate_random_3sat(n, ratio=4.26, seed=4131)
    sv_b = bipartite_normalized_svd(cnf_b, n)
    sv_r = bipartite_normalized_svd(cnf_r, n)
    assert abs(sv_b["sigma_1"] - 1.0) < 1e-6
    assert abs(sv_r["sigma_1"] - 1.0) < 1e-6
    assert sv_b["spectral_gap"] < sv_r["spectral_gap"]
    assert min_degree_elimination_width(cnf_b, n) < min_degree_elimination_width(cnf_r, n)


def test_h432_lean_tcb_hygiene_and_wave41_artifact() -> None:
    assert LEAN_GEOM_SPHERES_FILE.exists()
    lean_text = LEAN_GEOM_SPHERES_FILE.read_text(encoding="utf-8")

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/GeomSpheres.lean") == []
    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert not re.search(r"\bsorry\b|\bsorryAx\b|\badmit\b", cleaned)
    assert "native_decide" not in cleaned
    assert "#print axioms" not in cleaned

    for thm in REQUIRED_LEAN_THEOREMS:
        assert f"theorem {thm}" in cleaned, f"Missing Lean theorem {thm}"

    # Verify zero symbol collisions across ALL lean/PnpLab/*.lean
    decl_re = re.compile(
        r"^\s*(?:protected\s+)?(?:theorem|def|abbrev|structure|inductive|lemma)\s+([A-Za-z0-9_']+)",
        re.MULTILINE,
    )
    my_syms = set(m.group(1) for m in decl_re.finditer(cleaned))
    for other in sorted((REPO_ROOT / "lean" / "PnpLab").glob("*.lean")):
        if other == LEAN_GEOM_SPHERES_FILE:
            continue
        other_clean = agent_gate.strip_lean_comments(other.read_text(encoding="utf-8"))
        other_syms = set(m.group(1) for m in decl_re.finditer(other_clean))
        assert my_syms.isdisjoint(other_syms), f"Collision with {other.name}: {my_syms & other_syms}"

    # Verify Wave 41 JSON artifact
    assert WAVE41_JSON.exists()
    data = json.loads(WAVE41_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 41
    assert data["campaign"] == "campaign_5_geometry"
    assert data["hypotheses_count"] == 10
    assert [h["id"] for h in data["hypotheses"]] == [f"H-{i}" for i in range(423, 433)]
    for h in data["hypotheses"]:
        for key in ("id", "title", "status", "elapsed_s", "claim", "verdict_summary", "metrics"):
            assert key in h, f"{h['id']} missing key {key}"
        assert h["status"] == "confirmed", f"{h['id']} status={h['status']}: {h['verdict_summary']}"

    # Verify explicit 3D spherical vectors & 24x24 CTDS slices saved for visualization
    h423 = data["hypotheses"][0]["metrics"]
    assert "C_5" in h423["viz_spheres_3d"] and "K_4" in h423["viz_spheres_3d"]
    assert len(h423["viz_spheres_3d"]["C_5"]["vectors_s2"]) == 5
    h426 = data["hypotheses"][3]["metrics"]
    assert len(h426["slices_24x24"]["chaotic_alpha_4.26"]["escape_time_24x24"]) == 24
    assert len(h426["slices_24x24"]["chaotic_alpha_4.26"]["escape_time_24x24"][0]) == 24

    # Verify Lean certification metrics
    h432 = data["hypotheses"][-1]["metrics"]
    assert h432["compile_ok"] is True
    assert h432["zero_sorry"] is True
    assert h432["zero_native_decide"] is True
    assert h432["zero_classical_choice"] is True
    assert h432["zero_warnings"] is True
    assert h432["public_theorems_count"] == len(REQUIRED_LEAN_THEOREMS)
    assert math.isfinite(data["total_elapsed_s"])
