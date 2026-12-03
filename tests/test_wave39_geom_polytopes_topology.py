"""Fast deterministic unit & artifact integrity tests for Wave 39 (`H-403`..`H-412`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.det_vs_perm import permanent_ryser
from pnp_lab.case_studies.algebraic.wave39_geom_polytopes_topology import (
    REQUIRED_LEAN_THEOREMS,
    analyze_hamming1_clusters,
    build_correlation_subslack,
    build_cut_polytope_slack,
    build_k4_matching_slack,
    cg_resolution_round_on_cnf,
    cnf_factor_and_primal_graphs,
    cnf_to_linear_ineqs,
    compute_exact_f2_betti_clique_complex,
    compute_forman_ricci_stats,
    evaluate_cnf_all_assignments,
    exact_max_fooling_set,
    exact_rational_rank,
    find_min_ns_degree,
    generate_random_unsat_horn_sat,
    generate_tseitin_k4,
    maslov_smooth_eval_batch,
    min_clause_slack_at_half,
    php_exact_cg_clique_rounds,
    ryser_permanent_float,
    sinkhorn_scaling_and_capacity,
    solve_cnf_maxsat_lp,
    solve_linear_max_margin,
    tropical_eval_batch,
    unit_propagate_refutes,
)
from pnp_lab.case_studies.sat3.generator import generate_random_2sat, generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE39_JSON = REPO_ROOT / "data" / "campaign_5_geometry" / "wave_39.json"
LEAN_GEOM_FILE = REPO_ROOT / "lean" / "PnpLab" / "GeomPolytope.lean"


def test_h403_half_center_and_lp_separation() -> None:
    cnf3 = None
    counts3 = None
    for s in range(3901, 3950):
        cand = generate_random_3sat(8, ratio=6.5, seed=s)
        sat_m, cnts = evaluate_cnf_all_assignments(cand, 8)
        if not bool(np.any(sat_m)):
            cnf3 = cand
            counts3 = cnts
            break
    assert cnf3 is not None and counts3 is not None
    assert abs(min_clause_slack_at_half(cnf3) - 0.5) < 1e-12
    A3, b3 = cnf_to_linear_ineqs(cnf3, 8)
    m3 = solve_linear_max_margin(A3, b3, 8)
    assert m3["lp_feasible"] and m3["max_margin"] >= 0.5 - 1e-7
    assert int(np.max(counts3)) < len(cnf3)

    cnf2 = generate_random_2sat(8, ratio=2.5, seed=3902)
    assert abs(min_clause_slack_at_half(cnf2) - 0.0) < 1e-12

    horn = generate_random_unsat_horn_sat(8, ratio=3.0, seed=3903)
    assert unit_propagate_refutes(horn)
    assert min_clause_slack_at_half(horn) < 0.0
    lp_h = solve_cnf_maxsat_lp(horn, 8)
    assert not lp_h["lp_feasible"]


def test_h404_chvatal_gomory_php_and_3sat() -> None:
    for n_h, expected_rounds in ((3, 2), (4, 2), (5, 3)):
        traj = php_exact_cg_clique_rounds(n_h)
        assert traj[0]["feasible"] is True
        assert traj[-1]["feasible"] is False
        assert traj[-1]["round"] == expected_rounds

    # Explicit 8-clause UNSAT 3-CNF on 3 vars must collapse to empty clause via CG rounds
    full3 = {
        tuple(sorted((s0 * 1, s1 * 2, s2 * 3)))
        for s0 in (-1, 1)
        for s1 in (-1, 1)
        for s2 in (-1, 1)
    }
    cur = full3
    for _ in range(4):
        if () in cur:
            break
        cur, _ = cg_resolution_round_on_cnf(cur)
    assert () in cur


def test_h405_yannakakis_slack_and_fooling_set() -> None:
    S_match = build_k4_matching_slack()
    assert int(np.min(S_match)) == 0
    assert exact_rational_rank(S_match.tolist()) == 7

    S_cut4, n_f, n_v = build_cut_polytope_slack(4)
    assert (n_f, n_v) == (16, 8)
    assert int(np.min(S_cut4)) == 0
    r_cut4 = exact_rational_rank(S_cut4.tolist())
    fs_cut4, _ = exact_max_fooling_set(S_cut4)
    assert r_cut4 == 7
    assert fs_cut4 > r_cut4  # Strict separation rank_+(S) >= fs(S) > rank(S)!

    M_cor4 = build_correlation_subslack(4)
    assert int(np.min(M_cor4)) == 0
    assert exact_rational_rank(M_cor4.tolist()) == 11


def test_h406_tropical_and_maslov_convergence() -> None:
    n = 8
    cnf = generate_random_3sat(n, ratio=3.8, seed=3906)
    sat_mask, _ = evaluate_cnf_all_assignments(cnf, n)
    idx = np.arange(1 << n, dtype=np.uint32)
    X_cube = np.column_stack([((idx >> b) & 1).astype(np.float64) for b in range(n)])
    T_exact, _ = tropical_eval_batch(cnf, X_cube)
    assert np.array_equal(T_exact <= 1e-12, sat_mask)

    errs = []
    for beta in (1.0, 5.0, 20.0, 50.0):
        T_b = maslov_smooth_eval_batch(cnf, X_cube, beta)
        err = float(np.max(np.abs(T_b - T_exact)))
        assert err <= (math.log(3) + math.log(len(cnf))) / beta + 1e-9
        errs.append(err)
    assert errs[0] > errs[1] > errs[2] > errs[3]
    assert errs[-1] < 0.1


def test_h407_nullstellensatz_char2_collapse() -> None:
    ts_cnf, ts_n = generate_tseitin_k4()
    r2 = find_min_ns_degree(ts_cnf, ts_n, mod_p=2, max_degree=5)
    r1009 = find_min_ns_degree(ts_cnf, ts_n, mod_p=1009, max_degree=5)
    assert r2["certified"] and r2["d_NS"] == 3
    assert r1009["certified"] and r1009["d_NS"] == 5

    php2_cnf, php2_n = generate_php(2)
    fphp2_cnf = list(php2_cnf) + [(-(i * 2 + 1), -(i * 2 + 2)) for i in range(3)]
    assert find_min_ns_degree(fphp2_cnf, php2_n, mod_p=2, max_degree=4)["d_NS"] == 3
    assert find_min_ns_degree(php2_cnf, php2_n, mod_p=2, max_degree=4)["d_NS"] == 4


def test_h408_birkhoff_sinkhorn_gurvits_law() -> None:
    n = 6
    vdw = math.factorial(n) / (float(n) ** n)
    A_block = np.zeros((n, n), dtype=np.int64)
    for b in range(0, n, 2):
        A_block[b : b + 2, b : b + 2] = 1
    A_dense = np.ones((n, n), dtype=np.int64)

    for A, expected_ratio in ((np.eye(n, dtype=np.int64), 1.0), (A_block, 0.125), (A_dense, vdw)):
        perm = permanent_ryser(A)
        sk = sinkhorn_scaling_and_capacity(A)
        assert sk["converged"] and sk["B"] is not None
        ratio = float(perm) / sk["capacity"]
        perm_B = ryser_permanent_float(sk["B"])
        assert abs(ratio - perm_B) < 1e-10
        assert abs(ratio - expected_ratio) < 1e-9
        assert vdw - 1e-11 <= ratio <= 1.0 + 1e-11


def test_h409_hamming_cluster_and_backbone() -> None:
    # Two disconnected Hamming-1 clusters in {0,1}^6:
    # Cluster A: {000000, 000001, 000010} (size 3)
    # Cluster B: {011100, 011101} (size 2)
    # Bit 5 (MSB) is frozen to 0 across all 5 solutions => backbone = 1/6
    sols = np.array([0b000000, 0b000001, 0b000010, 0b011100, 0b011101], dtype=np.uint32)
    res = analyze_hamming1_clusters(sols, n_vars=6, rng=np.random.default_rng(3909))
    assert res["num_solutions"] == 5
    assert res["num_components"] == 2
    assert abs(res["giant_component_frac"] - 0.6) < 1e-12
    assert abs(res["backbone_frac"] - (1.0 / 6.0)) < 1e-12


def test_h410_exact_f2_simplicial_homology() -> None:
    # K_3 filled triangle: beta = (1, 0, 0)
    k3 = compute_exact_f2_betti_clique_complex(3, [(0, 1), (1, 2), (0, 2)])
    assert (k3["beta_0"], k3["beta_1"], k3["beta_2"]) == (1, 0, 0)
    assert k3["d1_d2_zero"] and k3["d2_d3_zero"] and k3["euler_poincare_match"]

    # Two disjoint C_4 loops: beta = (2, 2, 0)
    two_c4 = compute_exact_f2_betti_clique_complex(
        8, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)]
    )
    assert (two_c4["beta_0"], two_c4["beta_1"], two_c4["beta_2"]) == (2, 2, 0)

    # Hollow octahedron S^2: beta = (1, 0, 1)
    oct_e = [
        (i, j)
        for i in range(6)
        for j in range(i + 1, 6)
        if not ((i == 0 and j == 5) or (i == 1 and j == 4) or (i == 2 and j == 3))
    ]
    s2 = compute_exact_f2_betti_clique_complex(6, oct_e)
    assert (s2["beta_0"], s2["beta_1"], s2["beta_2"]) == (1, 0, 1)
    assert s2["d1_d2_zero"] and s2["d2_d3_zero"]


def test_h411_forman_ricci_curvature() -> None:
    # Complete graph K_5: every edge has F(e) = 4 - 4 - 4 + 3*3 = 5 (matches Lean theorem!)
    k5_edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    sk5 = compute_forman_ricci_stats(5, k5_edges)
    assert sk5["min_ricci"] == 5 and sk5["max_ricci"] == 5

    # Bipartite factor graph of 3-SAT is strictly triangle-free and strongly negatively curved
    cnf = generate_random_3sat(20, ratio=4.26, seed=3911)
    (nb, be), _ = cnf_factor_and_primal_graphs(cnf, 20)
    sb = compute_forman_ricci_stats(nb, be)
    assert sb["mean_triangles_per_edge"] == 0.0
    assert sb["mean_ricci"] < -5.0


def test_h412_lean_tcb_hygiene_and_wave39_artifact() -> None:
    assert LEAN_GEOM_FILE.exists()
    lean_text = LEAN_GEOM_FILE.read_text(encoding="utf-8")

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/GeomPolytope.lean") == []
    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert not re.search(r"\bsorry\b|\bsorryAx\b|\badmit\b", cleaned)
    assert "native_decide" not in cleaned
    assert "#print axioms" not in cleaned

    for thm in REQUIRED_LEAN_THEOREMS:
        assert f"theorem {thm}" in cleaned, f"Missing Lean theorem {thm}"

    # Verify zero symbol collisions across lean/PnpLab/*.lean
    decl_re = re.compile(
        r"^\s*(?:protected\s+)?(?:theorem|def|abbrev|structure|inductive|lemma)\s+([A-Za-z0-9_']+)",
        re.MULTILINE,
    )
    my_syms = set(m.group(1) for m in decl_re.finditer(cleaned))
    for other in sorted((REPO_ROOT / "lean" / "PnpLab").glob("*.lean")):
        if other == LEAN_GEOM_FILE:
            continue
        other_clean = agent_gate.strip_lean_comments(other.read_text(encoding="utf-8"))
        other_syms = set(m.group(1) for m in decl_re.finditer(other_clean))
        assert my_syms.isdisjoint(other_syms), f"Collision with {other.name}: {my_syms & other_syms}"

    # Verify Wave 39 JSON artifact
    assert WAVE39_JSON.exists()
    data = json.loads(WAVE39_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 39
    assert data["campaign"] == "campaign_5_geometry"
    assert data["hypotheses_count"] == 10
    assert [h["id"] for h in data["hypotheses"]] == [f"H-{i}" for i in range(403, 413)]
    for h in data["hypotheses"]:
        for key in ("id", "title", "status", "elapsed_s", "claim", "verdict_summary", "metrics"):
            assert key in h, f"{h['id']} missing key {key}"
        assert h["status"] == "confirmed", f"{h['id']} status={h['status']}: {h['verdict_summary']}"
    h412 = data["hypotheses"][-1]["metrics"]
    assert h412["compile_ok"] is True
    assert h412["zero_sorry"] is True
    assert h412["zero_native_decide"] is True
    assert h412["zero_classical_choice"] is True
    assert h412["zero_warnings"] is True
    assert h412["public_theorems_count"] == len(REQUIRED_LEAN_THEOREMS)
    assert math.isfinite(data["total_elapsed_s"])
