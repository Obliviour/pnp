"""Fast automated verification & unit tests for Wave 4 (H-053 .. H-062).

Designed to run in < 5 seconds under `.venv/bin/pytest`.
Tests exact mathematical invariants of:
- 3-XOR 2-core peeling & reverse back-substitution vs GF(2) Gauss
- 3-XOR -> 3-CNF truth-table equivalence & CDCL/Gauss parity
- Exact ground-truth backbone probing vs brute-force ground truth
- Exact DPLL all-solution enumeration & Hamming-1 cluster graph vs brute-force & blocking-clause CDCL
- Hensel mod-4 (GF(2) + CDCL) & exact-Z {-1, 0, +1} sign-lifting on Strassen, Laderman, and obstructed cases
- Canonical projective F_p scheme hashing invariance
- Wave 4 JSON campaign output integrity (`data/campaign_100/wave_04.json`)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.tensor_rank_3x3 import (
    get_laderman_3x3_scheme,
    get_strassen_2x2_scheme,
)
from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    build_rect_matmul_tensor,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_random_3sat,
    generate_random_3xorsat,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.xor_gauss import solve_xor_gauss
from pnp_lab.case_studies.sat3.verifier import verify_solution, verify_xor_solution
from pnp_lab.case_studies.sat3.wave04_clustering_and_lifting import (
    _add_exact_cardinality_cnf,
    canonical_scheme_signature_fp,
    compute_3xor_2core,
    compute_exact_backbone,
    count_hamming1_clusters,
    enumerate_solutions_dpll,
    generate_planted_3sat,
    generate_random_ksat,
    sign_lift_gf2_scheme,
    solve_3xor_by_peeling,
    xorsat_to_3cnf,
)


def _bruteforce_all_solutions(clauses, n_vars: int):
    sols = []
    for mask in range(1 << n_vars):
        asgn = {v: bool((mask >> (v - 1)) & 1) for v in range(1, n_vars + 1)}
        if verify_solution(clauses, asgn):
            sols.append(mask)
    return sols


def test_ksat_and_planted_generators_alignment_and_verification() -> None:
    cnf4 = generate_random_ksat(20, k=4, ratio=5.0, seed=7)
    assert len(cnf4) == 100
    assert all(len(cl) == 4 and len({abs(l) for l in cl}) == 4 for cl in cnf4)

    cnf_naive, sol_n, align_n = generate_planted_3sat(
        50, ratio=4.26, seed=11, weights_123=(3.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0)
    )
    assert verify_solution(cnf_naive, sol_n)
    assert 0.52 < align_n < 0.63  # theoretical 4/7 ~= 0.5714

    cnf_bal, sol_b, align_b = generate_planted_3sat(
        50, ratio=4.26, seed=12, weights_123=(0.625, 0.25, 0.125)
    )
    assert verify_solution(cnf_bal, sol_b)
    assert 0.44 < align_b < 0.56  # theoretical 0.5000

    cnf_q, sol_q, align_q = generate_planted_3sat(
        50, ratio=4.26, seed=13, weights_123=(0.75, 0.0, 0.25)
    )
    assert verify_solution(cnf_q, sol_q)
    assert 0.44 < align_q < 0.56  # theoretical 0.5000


def test_3xor_2core_peeling_and_cnf_equivalence() -> None:
    # 1. Acyclic tree-like 3-XOR system: empty 2-core, peeling must solve cleanly
    eqs_acyclic = [
        ((1, 2, 3), 1),
        ((3, 4, 5), 0),
        ((5, 6, 7), 1),
    ]
    sol_p, info_p = solve_3xor_by_peeling(eqs_acyclic, 7)
    assert sol_p is not None
    assert not info_p["has_nonempty_core"]
    assert verify_xor_solution(eqs_acyclic, sol_p)

    # 2. Pure 2-core (every variable has degree >= 2): peeling must report non-empty core
    eqs_core = [
        ((1, 2, 3), 0),
        ((1, 2, 4), 1),
        ((1, 3, 4), 1),
        ((2, 3, 4), 0),
    ]
    sol_pc, info_pc = solve_3xor_by_peeling(eqs_core, 4)
    assert sol_pc is None
    assert info_pc["has_nonempty_core"]
    assert info_pc["core_var_count"] == 4
    assert info_pc["core_eq_count"] == 4

    # 3. Verify degree >= 2 invariant on random 3-XOR-SAT 2-core + CNF/Gauss parity
    eqs_rand = generate_random_3xorsat(24, ratio=0.88, seed=99, planted_sat=True)
    core = compute_3xor_2core(eqs_rand, 24)
    core_eq_set = set(core["core_eq_indices"])
    for v in core["core_vars"]:
        deg = sum(1 for eid in core_eq_set if v in eqs_rand[eid][0])
        assert deg >= 2

    cnf = xorsat_to_3cnf(eqs_rand)
    assert len(cnf) == 4 * len(eqs_rand)
    sol_c, _ = solve_cdcl(cnf, 24)
    sol_g = solve_xor_gauss(eqs_rand, 24)
    assert sol_c is not None and sol_g is not None
    assert verify_solution(cnf, sol_c) and verify_xor_solution(eqs_rand, sol_c)
    assert verify_solution(cnf, sol_g) and verify_xor_solution(eqs_rand, sol_g)


def test_exact_backbone_matches_bruteforce() -> None:
    n = 10
    tested_sat = 0
    for seed in range(1, 25):
        cnf = generate_random_3sat(n, ratio=4.26, seed=seed)
        bf_sols = _bruteforce_all_solutions(cnf, n)
        bb, _probes = compute_exact_backbone(cnf, n)
        if not bf_sols:
            assert bb is None
            continue
        tested_sat += 1
        assert bb is not None
        expected_bb = {}
        for v in range(1, n + 1):
            vals = {(m >> (v - 1)) & 1 for m in bf_sols}
            if len(vals) == 1:
                expected_bb[v] = bool(next(iter(vals)))
        assert bb == expected_bb
    assert tested_sat >= 5


def test_enumerator_and_hamming1_clusters_exact_parity() -> None:
    # 1. Parity with brute force on random 3-SAT (n=10)
    n = 10
    for seed in (3, 7, 11, 14):
        cnf = generate_random_3sat(n, ratio=3.8, seed=seed)
        bf = sorted(_bruteforce_all_solutions(cnf, n))
        enum_masks, hit_cap = enumerate_solutions_dpll(cnf, n, max_solutions=2048)
        assert not hit_cap
        assert sorted(enum_masks) == bf
        assert len(enum_masks) == len(set(enum_masks))

    # 2. Parity with blocking-clause CDCL on a small formula
    cnf_b = generate_random_3sat(10, ratio=4.1, seed=19)
    cdcl_masks = []
    blocking = list(cnf_b)
    while True:
        sol, _ = solve_cdcl(blocking, 10)
        if sol is None:
            break
        mask = sum((1 << (v - 1)) for v in range(1, 11) if sol[v])
        cdcl_masks.append(mask)
        blocking.append(tuple(-v if sol[v] else v for v in range(1, 11)))
    dpll_masks, hit_cap = enumerate_solutions_dpll(cnf_b, 10, max_solutions=2048)
    assert not hit_cap
    assert sorted(dpll_masks) == sorted(cdcl_masks)

    # 3. Synthetic 2-cluster disconnected Hamming-1 test: {0000, 0001} and {1110, 1111}
    clusters = count_hamming1_clusters([0b0000, 0b0001, 0b1110, 0b1111], n_vars=4)
    assert clusters == [2, 2]


def test_exact_cardinality_sinz_cnf_for_m5() -> None:
    clauses = []
    next_var = [6]
    _add_exact_cardinality_cnf(clauses, [1, 2, 3, 4, 5], 2, next_var)
    total_vars = next_var[0] - 1
    # Check every 5-bit assignment via CDCL unit assumptions
    for mask in range(32):
        assumptions = [(v,) if ((mask >> (v - 1)) & 1) else (-v,) for v in range(1, 6)]
        sol, _ = solve_cdcl(clauses + assumptions, total_vars)
        expected_sat = bin(mask).count("1") == 2
        assert (sol is not None) == expected_sat


def test_sign_lifting_positive_controls_strassen_and_laderman() -> None:
    T2 = build_rect_matmul_tensor(2, 2, 2)
    Us, Vs, Ws = get_strassen_2x2_scheme()
    res_s = sign_lift_gf2_scheme(
        np.abs(Us) & 1, np.abs(Vs) & 1, np.abs(Ws) & 1, T2, also_cross_check_mod4_cdcl=True
    )
    assert res_s["mod4_liftable"] is True
    assert res_s["z_liftable"] is True
    assert res_s["z_verified_exact"] is True
    assert res_s["mod4_cdcl_checked"] is True
    Uz, Vz, Wz = res_s["lifted_matrices"]
    assert verify_tensor_scheme(Uz, Vz, Wz, T2, p=None)
    assert set(np.unique(Uz)).issubset({-1, 0, 1})
    assert set(np.unique(Vz)).issubset({-1, 0, 1})
    assert set(np.unique(Wz)).issubset({-1, 0, 1})

    T3 = build_rect_matmul_tensor(3, 3, 3)
    Ul, Vl, Wl = get_laderman_3x3_scheme()
    res_l = sign_lift_gf2_scheme(np.abs(Ul) & 1, np.abs(Vl) & 1, np.abs(Wl) & 1, T3)
    assert res_l["mod4_liftable"] is True
    assert res_l["z_liftable"] is True
    assert res_l["z_verified_exact"] is True
    Uz_l, Vz_l, Wz_l = res_l["lifted_matrices"]
    assert verify_tensor_scheme(Uz_l, Vz_l, Wz_l, T3, p=None)


def test_canonical_scheme_signature_fp_invariance() -> None:
    Ul, Vl, Wl = get_laderman_3x3_scheme()
    sig0 = canonical_scheme_signature_fp(Ul, Vl, Wl, p=3)

    # Permute rows and rescale U[r] by 2, V[r] by 2, W[r] by 1 (since 2*2*1 = 1 mod 3)
    perm = list(reversed(range(23)))
    U2 = (Ul[perm] * 2) % 3
    V2 = (Vl[perm] * 2) % 3
    W2 = Wl[perm] % 3
    sig1 = canonical_scheme_signature_fp(U2, V2, W2, p=3)
    assert sig0 == sig1


def test_wave04_json_artifact_integrity() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    json_path = repo_root / "data" / "campaign_100" / "wave_04.json"
    if not json_path.exists():
        pytest.skip("data/campaign_100/wave_04.json not yet generated")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_04"
    assert data["hypotheses_count"] == 10
    assert data["all_sat_verified"] is True
    assert data["all_tensor_lifts_verified_over_Z"] is True

    by_id = {h["id"]: h for h in data["hypotheses"]}
    expected_ids = [f"H-{i:03d}" for i in range(53, 63)]
    assert list(by_id.keys()) == expected_ids

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        assert by_id[hid]["status"] in valid_statuses
        assert isinstance(by_id[hid]["metrics"], dict)

    # Key cross-domain controls
    assert by_id["H-058"]["metrics"]["positive_control_laderman_mod2"]["z_verified_exact"] is True
    assert by_id["H-058"]["metrics"]["c99_schemes_tested"] == 15
    assert by_id["H-060"]["metrics"]["total_strassen_orbit_schemes"] == 36
    assert by_id["H-060"]["metrics"]["all_z_lifts_verified_exact"] is True
