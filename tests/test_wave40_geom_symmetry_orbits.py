"""Fast deterministic unit & artifact integrity tests for Wave 40 (`H-413`..`H-422`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
"""

from __future__ import annotations

import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.det_vs_perm import permanent_ryser
from pnp_lab.case_studies.algebraic.wave40_geom_symmetry_orbits import (
    EXPECTED_LEAN_THEOREMS,
    analyze_dual_theta_poisson,
    analyze_wilson_loop_frustration,
    apply_z2_gauge,
    build_cfi_pair_on_k4,
    build_grotzsch_graph_edges,
    build_petersen_graph_edges,
    build_rook_4x4_graph,
    build_shatter_sbp_from_aut_generators,
    build_shrikhande_graph,
    build_solution_hamming1_graph,
    burnside_orbit_count_on_hypercube,
    chromatic_polynomial_exact,
    cnf_unsat_energy_vector,
    component_spectral_gap_and_cheeger,
    compute_cnf_automorphism_group,
    compute_lie_stabilizer_dim_full_gl_n2,
    compute_lie_stabilizer_dim_lr,
    count_acyclic_orientations_bruteforce,
    count_acyclic_orientations_dp,
    count_k4_cliques,
    eval_poly_int,
    exact_det_fraction,
    extract_3sat_signed_interaction_graph,
    find_colored_graph_isomorphism,
    generate_ramsey_k3_cnf,
    generate_tseitin_k4_cnf,
    grenet_det7_matrix_for_perm3,
    harmonic_irrep_degree_profile,
    run_1wl_distinguishes,
    run_2wl_distinguishes,
    xorsat_unsat_energy_vector,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_random_2sat,
    generate_random_3sat,
    generate_random_3xorsat,
)
from pnp_lab.case_studies.sat3.hard_instances import generate_php, generate_tseitin_cycle
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import solve_c_cdcl

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE40_JSON = REPO_ROOT / "data" / "campaign_5_geometry" / "wave_40.json"
GEOM_SYMMETRY_LEAN = REPO_ROOT / "lean" / "PnpLab" / "GeomSymmetry.lean"


def test_h413_automorphism_groups_and_burnside_orbits() -> None:
    php2, nv2 = generate_php(2)
    aut2 = compute_cnf_automorphism_group(php2, nv2)
    assert aut2["order"] == 12
    burn2 = burnside_orbit_count_on_hypercube(aut2["lit_generators"], nv2, aut2["order"])
    assert burn2["enumerated"] is True
    assert burn2["hypercube_orbits"] == 13

    php3, nv3 = generate_php(3)
    assert compute_cnf_automorphism_group(php3, nv3)["order"] == 144

    ram4, rnv4 = generate_ramsey_k3_cnf(4)
    assert compute_cnf_automorphism_group(ram4, rnv4)["order"] == 48

    tk4, tnv4 = generate_tseitin_k4_cnf()
    assert compute_cnf_automorphism_group(tk4, tnv4)["order"] == 192

    tc6, _, tcnv6 = generate_tseitin_cycle(6)
    assert compute_cnf_automorphism_group(tc6, tcnv6)["order"] == 24

    # Random 3-SAT at n=10, alpha=4.26 should be rigid (|Aut| = 1)
    rigid = sum(
        1
        for s in range(5)
        if compute_cnf_automorphism_group(
            generate_random_3sat(10, ratio=4.26, seed=94130 + s), 10
        )["order"]
        == 1
    )
    assert rigid >= 4


def test_h414_symmetry_fragility_and_shatter_sbp_soundness() -> None:
    php4, nv4 = generate_php(4)
    aut4 = compute_cnf_automorphism_group(php4, nv4)
    assert aut4["order"] == 2880

    # Adding 2 asymmetric weak clauses shatters symmetry sharply
    pert = list(php4) + [(1, -6, 11, -16), (-2, 7, -12, 20)]
    aut_pert = compute_cnf_automorphism_group(pert, nv4)
    assert aut_pert["order"] < aut4["order"]

    # Verify Shatter SBP preserves SAT on a symmetric SAT formula (Ramsey K_4 has R(3,3)=6 > 4 => SAT)
    ram4, rnv4 = generate_ramsey_k3_cnf(4)
    aut_r4 = compute_cnf_automorphism_group(ram4, rnv4)
    sbp, tot_nv = build_shatter_sbp_from_aut_generators(aut_r4["lit_generators"], rnv4)
    assert len(sbp) > 0
    res = solve_c_cdcl(ram4 + sbp, tot_nv)
    assert res.status == "SAT"


def test_h415_bn_harmonic_irrep_decomposition() -> None:
    n = 8
    cnf2 = generate_random_2sat(n, ratio=1.5, seed=94150)
    p2 = harmonic_irrep_degree_profile(cnf_unsat_energy_vector(cnf2, n), n)
    assert p2["parseval_err"] < 1e-11
    assert p2["non_dc_ratios"]["d3"] < 1e-14

    eqs = generate_random_3xorsat(n, ratio=1.0, seed=94150)
    px = harmonic_irrep_degree_profile(xorsat_unsat_energy_vector(eqs, n), n)
    assert px["parseval_err"] < 1e-11
    assert px["non_dc_ratios"]["d1"] < 1e-14
    assert px["non_dc_ratios"]["d2"] < 1e-14
    assert abs(px["non_dc_ratios"]["d3"] - 1.0) < 1e-13

    cnf3 = generate_random_3sat(n, ratio=4.26, seed=94150)
    p3 = harmonic_irrep_degree_profile(cnf_unsat_energy_vector(cnf3, n), n)
    assert p3["parseval_err"] < 1e-11
    assert p3["non_dc_ratios"]["d1"] > 0.15
    assert p3["non_dc_ratios"]["d2"] > 0.15
    assert p3["non_dc_ratios"]["d3"] > 0.05


def test_h416_discrete_poisson_and_macwilliams_identity() -> None:
    n = 8
    eqs = generate_random_3xorsat(n, ratio=0.6, seed=94160, planted_sat=True)
    ind_xor = (xorsat_unsat_energy_vector(eqs, n) == 0).astype(np.int64)
    rx = analyze_dual_theta_poisson(ind_xor, n, is_linear_code=True)
    assert rx["poisson_exact_err"] == 0.0
    assert rx["macwilliams_exact_err"] == 0.0
    assert rx["non_lattice_energy_fraction"] == 0.0
    assert rx["dual_support_inflation"] == 1.0

    # Nonlinear 3-SAT solution set smears across the dual cube
    cnf3 = generate_random_3sat(n, ratio=3.0, seed=94161)
    ind_sat = (cnf_unsat_energy_vector(cnf3, n) == 0).astype(np.int64)
    assert int(np.sum(ind_sat)) >= 4
    rs = analyze_dual_theta_poisson(ind_sat, n, is_linear_code=False)
    assert rs["dual_support_inflation"] > 2.0
    assert rs["non_lattice_energy_fraction"] > 0.25


def test_h417_wl_symmetry_wall_shrikhande_rook_and_cfi() -> None:
    shrik = build_shrikhande_graph()
    rook = build_rook_4x4_graph()
    assert run_1wl_distinguishes(shrik, rook)[0] is False
    assert run_2wl_distinguishes(shrik, rook)[0] is False
    assert find_colored_graph_isomorphism(shrik, rook, [0] * 16, [0] * 16) is None
    assert count_k4_cliques(shrik) == 0
    assert count_k4_cliques(rook) == 8

    cfi0, cfi1 = build_cfi_pair_on_k4()
    assert len(cfi0) == 28 and len(cfi1) == 28
    assert run_1wl_distinguishes(cfi0, cfi1)[0] is False
    assert run_2wl_distinguishes(cfi0, cfi1)[0] is False
    assert find_colored_graph_isomorphism(cfi0, cfi1, [0] * 28, [0] * 28) is None


def test_h418_gct_lie_stabilizers_and_grenet_det7_perm3() -> None:
    for n in (2, 3):
        d = compute_lie_stabilizer_dim_lr(n, "det")
        p = compute_lie_stabilizer_dim_lr(n, "perm")
        assert d["stab_dim_effective"] == 2 * n * n - 2
        assert p["stab_dim_effective"] == 2 * n - 2

    fd3 = compute_lie_stabilizer_dim_full_gl_n2(3, "det")
    fp3 = compute_lie_stabilizer_dim_full_gl_n2(3, "perm")
    assert fd3["stab_dim_gl_n2"] == 16
    assert fp3["stab_dim_gl_n2"] == 4

    # Exact Grenet Det_7 = Perm_3 verification
    rng = np.random.default_rng(94180)
    for _ in range(10):
        X = rng.integers(-4, 5, size=(3, 3), dtype=np.int64)
        M7 = grenet_det7_matrix_for_perm3(X)
        assert exact_det_fraction(M7.tolist()) == Fraction(permanent_ryser(X), 1)


def test_h419_solution_graph_spectral_gap_and_cheeger() -> None:
    # Full 3-cube Q_3 (all 8 vertices): normalized lambda_2 = 2/3, exact h = 1/3
    adj_q3, comps_q3 = build_solution_hamming1_graph(list(range(8)))
    assert len(comps_q3) == 1
    st = component_spectral_gap_and_cheeger(adj_q3, comps_q3[0])
    assert abs(st["lambda_2"] - (2.0 / 3.0)) < 1e-10
    assert abs(st["cheeger_h"] - (1.0 / 3.0)) < 1e-10
    assert st["cheeger_inequality_holds"] is True

    # Two-solution edge K_2: lambda_2 = 2.0, exact h = 1.0
    adj_k2, comps_k2 = build_solution_hamming1_graph([0, 1])
    st2 = component_spectral_gap_and_cheeger(adj_k2, comps_k2[0])
    assert abs(st2["lambda_2"] - 2.0) < 1e-10
    assert abs(st2["cheeger_h"] - 1.0) < 1e-10
    assert st2["cheeger_inequality_holds"] is True


def test_h420_z2_gauge_invariance_and_wilson_frustration() -> None:
    # Gauge-scrambled 6-cycle + chords ferromagnet => 0 frustrated loops
    edges = [(i, (i + 1) % 6, 1) for i in range(6)] + [(0, 3, 1), (1, 4, 1)]
    g1 = [1, -1, 1, -1, -1, 1]
    scrambled = apply_z2_gauge(edges, g1)
    r1 = analyze_wilson_loop_frustration(6, scrambled)
    assert r1["gauge_equivalent_to_ferromagnet"] is True
    assert r1["n_frustrated_loops"] == 0

    # Frustrated triangle (0,1,+1), (1,2,+1), (0,2,-1) => Wilson loop -1 invariant under ALL gauges
    frust = [(0, 1, 1), (1, 2, 1), (0, 2, -1)]
    rf0 = analyze_wilson_loop_frustration(3, frust)
    assert rf0["wilson_loops"] == [-1]
    for g in ([1, -1, 1], [-1, -1, 1], [-1, 1, -1]):
        rfg = analyze_wilson_loop_frustration(3, apply_z2_gauge(frust, g))
        assert rfg["wilson_loops"] == [-1]

    # 3-SAT signed interaction graph exhibits nonzero Wilson frustration
    cnf = generate_random_3sat(12, ratio=4.26, seed=94200)
    r_sat = analyze_wilson_loop_frustration(12, extract_3sat_signed_interaction_graph(cnf, 12))
    assert r_sat["n_frustrated_loops"] > 0


def test_h421_chromatic_poly_and_zaslavsky_chambers() -> None:
    # K_4: chi(k) = k(k-1)(k-2)(k-3), |chi(-1)| = 24 = 4!
    k4_e = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    chi_k4 = chromatic_polynomial_exact(4, k4_e)
    assert abs(eval_poly_int(chi_k4, -1)) == 24
    assert count_acyclic_orientations_bruteforce(4, k4_e) == 24
    assert count_acyclic_orientations_dp(4, k4_e) == 24

    # C_5: |chi(-1)| = 30
    c5_e = [(i, (i + 1) % 5) for i in range(5)]
    assert abs(eval_poly_int(chromatic_polynomial_exact(5, c5_e), -1)) == 30
    assert count_acyclic_orientations_bruteforce(5, c5_e) == 30

    # Petersen (10 verts, 15 edges) & Grotzsch (11 verts, 20 edges, chi(3)=0, chi(4)>0)
    pn, pe = build_petersen_graph_edges()
    assert abs(eval_poly_int(chromatic_polynomial_exact(pn, pe), -1)) == count_acyclic_orientations_dp(pn, pe)
    gn, ge = build_grotzsch_graph_edges()
    chi_g = chromatic_polynomial_exact(gn, ge)
    assert eval_poly_int(chi_g, 3) == 0
    assert eval_poly_int(chi_g, 4) > 0
    assert abs(eval_poly_int(chi_g, -1)) == count_acyclic_orientations_dp(gn, ge)


def test_h422_lean_tcb_hygiene_collisions_and_wave40_json() -> None:
    assert GEOM_SYMMETRY_LEAN.exists()
    lean_text = GEOM_SYMMETRY_LEAN.read_text(encoding="utf-8")

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/GeomSymmetry.lean") == []
    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert not re.search(r"\bsorry\b", cleaned)
    assert not re.search(r"\badmit\b", cleaned)
    assert "native_decide" not in cleaned
    assert "#print axioms" not in cleaned

    for thm in EXPECTED_LEAN_THEOREMS:
        assert f"theorem {thm}" in cleaned, f"Missing Lean theorem {thm}"

    # Verify zero symbol collisions against every other module in lean/PnpLab/
    decl_re = re.compile(
        r"(?m)^(?:def|abbrev|structure|inductive|theorem|lemma)\s+([A-Za-z0-9_']+)"
    )
    own_decls = set(decl_re.findall(cleaned))
    assert all(d.startswith("gs") or d.startswith("Gs") for d in own_decls)
    for lf in sorted((REPO_ROOT / "lean" / "PnpLab").glob("*.lean")):
        if lf.name == "GeomSymmetry.lean":
            continue
        other_clean = agent_gate.strip_lean_comments(lf.read_text(encoding="utf-8"))
        assert not (own_decls & set(decl_re.findall(other_clean))), (
            f"Symbol collision with {lf.name}"
        )

    # Verify wave_40.json schema & verdicts
    assert WAVE40_JSON.exists()
    data = json.loads(WAVE40_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 40
    assert data["campaign"] == "campaign_5_geometry"
    assert data["hypotheses_count"] == 10
    assert data["verdict_counts"].get("confirmed") == 10
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{k}" for k in range(413, 423)]
    for h in data["hypotheses"]:
        for key in ("id", "title", "status", "elapsed_s", "claim", "verdict_summary", "metrics"):
            assert key in h, f"Missing key {key} in {h['id']}"
        assert h["status"] == "confirmed"
        assert math.isfinite(float(h["elapsed_s"]))
