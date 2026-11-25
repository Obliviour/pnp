"""Fast (< 2.0s) unit, parity, tamper-rejection, and artifact-integrity test suite for Wave 27 (H-283..H-292)."""

from __future__ import annotations

import json
from pathlib import Path

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php, generate_tseitin_3regular
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave03_proof_complexity import generate_gt_cnf
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import (
    generate_ramsey_34_cnf,
    ramsey_edge_var,
    solve_c_cdcl,
)
from pnp_lab.case_studies.sat3.wave17_c_cdcl_xor_bva import trim_resolution_proof
from pnp_lab.case_studies.sat3.wave22_proof_complexity_zoo import (
    audit_dag_tree_and_regularity,
)
from pnp_lab.case_studies.sat3.wave27_final_sat_frontier import (
    _generate_horn_instance,
    _generate_random_2qbf,
    _generate_random_ksat,
    _generate_structured_2qbf,
    _permute_cnf_vars,
    brute_force_maxsat,
    brute_force_sharp_sat,
    build_and_verify_pc_gf2_tseitin_proof,
    construct_paley_17_assignment,
    count_sharp_sat_dpll,
    encode_amo_pairwise,
    encode_amo_sinz,
    extract_8_sat_features,
    extract_vdw_3color,
    generate_banded_3sat,
    generate_disconnected_3sat,
    generate_pebbling_or2_pyramid,
    generate_ramsey_43_cnf,
    generate_ramsey_44_cnf,
    generate_tseitin_kn,
    generate_vdw_3color_cnf,
    portfolio_select_solver,
    solve_2qbf_cegar,
    solve_2qbf_exhaustive,
    solve_cdcl_configurable,
    solve_cube_and_conquer,
    solve_fu_malik_maxsat,
    solve_horn_linear,
    solve_regular_resolution,
    solve_veripb_or_bva,
    verify_2qbf_true_strategies,
    verify_cube_partition,
    verify_half_integral_lp_feasibility,
    verify_ramsey_44_coloring,
    verify_vdw_3color,
)


def test_h283_cube_partition_verifier_and_cnc_php4() -> None:
    """Verify cube partition soundness checks (positive + tamper) and CnC UNSAT on PHP_4."""
    ok, _ = verify_cube_partition([(1, 2), (1, -2), (-1,)])
    assert ok is True
    # Incomplete partition (missing (-1, -2))
    bad1, _ = verify_cube_partition([(1, 2), (1, -2), (-1, 2)])
    assert bad1 is False
    # Overlapping cubes
    bad2, _ = verify_cube_partition([(1,), (2,)])
    assert bad2 is False
    # Contradictory cube
    bad3, _ = verify_cube_partition([(1, -1)])
    assert bad3 is False

    c_php4, nv_php4 = generate_php(4)
    cnc = solve_cube_and_conquer(c_php4, nv_php4, depth=2, log_proof_on_cubes=True)
    assert cnc["status"] == "UNSAT"
    assert cnc["partition_verified"] is True
    assert cnc["cubes_unsat"] == cnc["n_cubes"]
    assert cnc["cubes_proof_verified"] == cnc["n_cubes"]


def test_h284_paley17_and_k18_two_cube_reduction() -> None:
    """Verify Paley-17 (positive + tamper rejection) and both R(3,4)/R(4,3) K_9 UNSAT proofs."""
    c17, _ = generate_ramsey_44_cnf(17)
    paley = construct_paley_17_assignment()
    assert verify_solution(c17, paley)
    sem = verify_ramsey_44_coloring(17, paley)
    assert sem["valid"] is True
    assert sem["red_edges"] == 68 and sem["blue_edges"] == 68
    assert sem["red_deg_min"] == 8 and sem["red_deg_max"] == 8

    # Tamper: force a monochromatic red K_4 on {0,1,2,3}
    tampered = dict(paley)
    for u in range(4):
        for v in range(u + 1, 4):
            tampered[ramsey_edge_var(u, v, 17)] = True
    assert verify_solution(c17, tampered) is False
    assert verify_ramsey_44_coloring(17, tampered)["valid"] is False

    # Both K_9 pigeonhole cubes refute with verified Resolution proofs
    c_r34, nv9 = generate_ramsey_34_cnf(9, encoding="s_star_lex")
    r1 = solve_c_cdcl(c_r34, nv9, log_proof=True, verify_proof=True)
    assert r1.status == "UNSAT" and r1.proof_verified is True

    c_r43, nv9_2 = generate_ramsey_43_cnf(9, encoding="s_star_lex")
    r2 = solve_c_cdcl(c_r43, nv9_2, log_proof=True, verify_proof=True)
    assert r2.status == "UNSAT" and r2.proof_verified is True


def test_h285_vdw_3color_verifier_and_w333_boundary() -> None:
    """Verify 3-color VdW SAT witness (n=26), tamper rejection, and UNSAT boundary (n=27)."""
    c26, nv26 = generate_vdw_3color_cnf(26, k_ap=3, sym_break=True)
    r26 = solve_c_cdcl(c26, nv26)
    assert r26.status == "SAT" and r26.assignment is not None
    col26 = extract_vdw_3color(r26.assignment, 26)
    assert verify_vdw_3color(col26, 26, k_ap=3) is True

    # Tamper: plant monochromatic 3-AP at (1, 3, 5)
    bad = dict(col26)
    bad[1] = bad[3] = bad[5] = 0
    assert verify_vdw_3color(bad, 26, k_ap=3) is False

    c27, nv27 = generate_vdw_3color_cnf(27, k_ap=3, sym_break=True)
    r27 = solve_c_cdcl(c27, nv27)
    assert r27.status == "UNSAT"


def test_h286_forced_regular_resolution_zero_irregularity() -> None:
    """Verify Forced-Regular Resolution emits machine-checked proofs with strictly 0 irregular steps."""
    c_gt4, nv_gt4, _ = generate_gt_cnf(4)
    c_peb3, nv_peb3 = generate_pebbling_or2_pyramid(3)
    for clauses, n_vars in ((c_gt4, nv_gt4), (c_peb3, nv_peb3)):
        res = solve_regular_resolution(clauses, n_vars, max_nodes=20_000, enable_regular_dag_reuse=True)
        assert res["status"] == "UNSAT" and res["trace"] is not None
        trimmed, _ = trim_resolution_proof(clauses, res["trace"])
        assert verify_resolution_trace(clauses, trimmed)
        audit = audit_dag_tree_and_regularity(clauses, trimmed)
        assert audit["is_regular"] is True
        assert audit["irregular_steps"] == 0


def test_h287_tseitin_half_integral_lp_and_pc_gf2() -> None:
    """Verify x_e=1/2 LP feasibility and exact degree-1 PC/GF(2) refutation on Tseitin K_4 & K_6."""
    for k in (4, 6):
        clauses, eqs, n_vars = generate_tseitin_kn(k)
        lp = verify_half_integral_lp_feasibility(clauses, n_vars)
        assert lp["all_lp_inequalities_satisfied"] is True
        assert lp["pure_lp_contradiction"] is False
        pc = build_and_verify_pc_gf2_tseitin_proof(eqs, n_vars)
        assert pc["pc_verified"] is True
        assert pc["pc_degree"] == 1
        assert pc["pc_linear_comb_steps"] == k - 1


def test_h288_sharp_sat_exact_parity_including_unit_propagation() -> None:
    """Verify #SAT component-caching DPLL matches brute force exactly (including forced-unit edge cases)."""
    # Explicit unit-propagation edge case: x1=T forces x2=T; x3 is free -> exactly 2 models
    unit_cnf = [(1,), (-1, 2)]
    assert brute_force_sharp_sat(unit_cnf, 3) == 2
    assert count_sharp_sat_dpll(unit_cnf, 3, use_components=True, use_cache=True)["count"] == 2
    assert count_sharp_sat_dpll(unit_cnf, 3, use_components=False, use_cache=False)["count"] == 2

    # Random, banded, and disconnected exact parity
    c_rand = generate_random_3sat(12, ratio=3.5, seed=77)
    c_band, _ = generate_banded_3sat(12, band_width=4, clauses_per_var=2.8, seed=78)
    c_disc, _, _ = generate_disconnected_3sat(2, 6, ratio=2.8, seed=79)
    for cl in (c_rand, c_band, c_disc):
        gt = brute_force_sharp_sat(cl, 12)
        rc = count_sharp_sat_dpll(cl, 12, use_components=True, use_cache=True)
        ru = count_sharp_sat_dpll(cl, 12, use_components=False, use_cache=False)
        assert rc["count"] == gt
        assert ru["count"] == gt


def test_h289_fu_malik_maxsat_and_amo_encodings() -> None:
    """Verify pairwise/Sinz AtMostOne encodings and exact Fu-Malik MaxSAT OPT parity vs. brute force."""
    # Exact AtMostOne(x1..x5) has 1 + 5 = 6 satisfying assignments over x1..x5
    lits = [1, 2, 3, 4, 5]
    pw = encode_amo_pairwise(lits)
    assert brute_force_sharp_sat(pw, 5) == 6
    sinz, next_v = encode_amo_sinz(lits, 6)
    # Every assignment to x1..x5 with weight <= 1 extends to at least 1 valid aux assignment; weight >= 2 to 0
    valid_x = 0
    for bits in range(1 << 5):
        units = [(i + 1 if ((bits >> i) & 1) else -(i + 1)) for i in range(5)]
        r = solve_c_cdcl(sinz + [(u,) for u in units], next_v - 1)
        if r.status == "SAT":
            valid_x += 1
            assert bin(bits).count("1") <= 1
        else:
            assert bin(bits).count("1") >= 2
    assert valid_x == 6

    # Fu-Malik exact OPT parity on over-constrained Max-2-SAT and partial Max-3-SAT
    soft2 = _generate_random_ksat(10, 50, k=2, seed=42)
    bf2, _ = brute_force_maxsat([], soft2, 10)
    fm2 = solve_fu_malik_maxsat([], soft2, 10)
    assert fm2["status"] == "OPTIMAL" and fm2["opt_satisfied"] == bf2

    hard3 = [(1, 2), (-1, -2)]
    soft3 = _generate_random_ksat(10, 55, k=3, seed=43)
    bf3, _ = brute_force_maxsat(hard3, soft3, 10)
    fm3 = solve_fu_malik_maxsat(hard3, soft3, 10)
    assert fm3["status"] == "OPTIMAL" and fm3["opt_satisfied"] == bf3
    assert fm3["assignment"] is not None and verify_solution(hard3, fm3["assignment"])

    # HARD_UNSAT handling
    fm_unsat = solve_fu_malik_maxsat([(1,), (-1,)], [(2,)], 2)
    assert fm_unsat["status"] == "HARD_UNSAT"


def test_h290_2qbf_cegar_exact_parity() -> None:
    """Verify 2-QBF CEGAR matches exhaustive 2^{|X|} truth value & verifies certificates on TRUE & FALSE."""
    for make_true in (True, False):
        cl, xs, ys = _generate_structured_2qbf(6, 6, make_true=make_true, seed=123)
        gt = solve_2qbf_exhaustive(cl, xs, ys)
        cg = solve_2qbf_cegar(cl, xs, ys)
        assert cg["truth"] == gt["truth"] == make_true
        if make_true:
            assert verify_2qbf_true_strategies(cl, xs, cg["witness_strategies"])
        else:
            assert cg["counterexample_x"] is not None
            assert cg["counterexample_proof_verified"] is True

    cl_r, xs_r, ys_r = _generate_random_2qbf(5, 6, 18, seed=321)
    assert solve_2qbf_cegar(cl_r, xs_r, ys_r)["truth"] == solve_2qbf_exhaustive(cl_r, xs_r, ys_r)["truth"]


def test_h291_configurable_cdcl_parity() -> None:
    """Verify all restart & phase-saving CDCL configurations match c_cdcl.c on SAT and UNSAT."""
    c_sat = generate_random_3sat(30, ratio=3.8, seed=55)
    c_unsat, nv_u = generate_php(4)
    for rpol in ("none", "luby_32", "luby_100"):
        for psave in (True, False):
            rs = solve_cdcl_configurable(c_sat, 30, restart_policy=rpol, phase_saving=psave)
            assert rs["status"] == "SAT" and rs["assignment"] is not None
            assert verify_solution(c_sat, rs["assignment"])
            ru = solve_cdcl_configurable(c_unsat, nv_u, restart_policy=rpol, phase_saving=psave)
            assert ru["status"] == "UNSAT"


def test_h292_portfolio_features_solvers_and_routing() -> None:
    """Verify Horn solver, permuted-PHP VeriPB proof verification, and 8-feature portfolio routing."""
    # Horn SAT, UNSAT, UNSUPPORTED
    st_s, ans_s = solve_horn_linear(_generate_horn_instance(20, 40, False, seed=1), 20)
    assert st_s == "SAT" and ans_s is not None
    st_u, _ = solve_horn_linear(_generate_horn_instance(20, 40, True, seed=2), 20)
    assert st_u == "UNSAT"
    st_un, _ = solve_horn_linear([(1, 2)], 2)
    assert st_un == "UNSUPPORTED"

    # Permuted PHP_5 certified by remapped VeriPB proof!
    c_php5, nv5 = generate_php(5)
    c_php5_perm = _permute_cnf_vars(c_php5, nv5, seed=99)
    st_p, _, veripb_used = solve_veripb_or_bva(c_php5_perm, nv5)
    assert st_p == "UNSAT" and veripb_used is True

    # Routing check across all 6 structural families
    c_2s = _generate_random_ksat(40, 40, k=2, seed=10)
    c_horn = _generate_horn_instance(40, 100, False, seed=11)
    c_tsei, _, nv_t = generate_tseitin_3regular(12, seed=12)
    c_r_sat = generate_random_3sat(50, ratio=4.1, seed=13)
    c_r_unsat = generate_random_3sat(50, ratio=4.6, seed=14)

    assert portfolio_select_solver(extract_8_sat_features(c_2s, 40)) == "two_sat"
    assert portfolio_select_solver(extract_8_sat_features(c_horn, 40)) == "horn_up"
    assert portfolio_select_solver(extract_8_sat_features(c_tsei, nv_t)) == "c_cdcl_xor"
    assert portfolio_select_solver(extract_8_sat_features(c_php5_perm, nv5)) == "veripb_bva"
    assert portfolio_select_solver(extract_8_sat_features(c_r_sat, 50)) == "walksat"
    assert portfolio_select_solver(extract_8_sat_features(c_r_unsat, 50)) == "c_cdcl"


def test_wave27_json_artifact_integrity() -> None:
    """Verify `data/campaign_200/wave_27.json` exists, has all 10 hypotheses H-283..H-292, and valid verdicts."""
    json_path = Path(__file__).resolve().parents[1] / "data" / "campaign_200" / "wave_27.json"
    assert json_path.exists(), "data/campaign_200/wave_27.json must exist"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["wave"] == "wave_27"
    assert data["hypotheses_count"] == 10
    assert data["all_certificates_machine_verified"] is True

    hyps = data["hypotheses"]
    expected_ids = [f"H-{i}" for i in range(283, 293)]
    assert [h["id"] for h in hyps] == expected_ids

    valid_statuses = {"confirmed", "partial", "surprising_twist", "refuted"}
    by_id = {h["id"]: h for h in hyps}
    for hid, h in by_id.items():
        assert h["status"] in valid_statuses, f"Invalid status for {hid}: {h['status']}"
        assert isinstance(h["metrics"], dict) and h["metrics"]
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 20

    # Key certified scientific invariants
    assert by_id["H-283"]["metrics"]["all_cube_partitions_verified"] is True
    assert by_id["H-283"]["metrics"]["fully_certified_unsat_benchmarks"] == 4
    assert by_id["H-284"]["metrics"]["paley17_cnf_verified"] is True
    assert by_id["H-284"]["metrics"]["k18_two_cube_pigeonhole"]["cube1_k9_r34_proof_verified"] is True
    assert by_id["H-284"]["metrics"]["k18_two_cube_pigeonhole"]["cube2_k9_r43_proof_verified"] is True
    assert by_id["H-285"]["metrics"]["w3_333_n27_unsat"]["s3_lex_proof_verified"] is True
    assert by_id["H-285"]["metrics"]["w2_39_n77_unsat"]["mirror38_proof_verified"] is True
    assert by_id["H-286"]["metrics"]["all_regular_proofs_verified_0_irregular"] is True
    assert by_id["H-287"]["metrics"]["all_half_integral_lp_feasible"] is True
    assert by_id["H-287"]["metrics"]["all_pc_gf2_proofs_verified"] is True
    assert by_id["H-288"]["metrics"]["parity_instances_exact"] == 20
    assert by_id["H-289"]["metrics"]["exact_opt_matches"] == 15
    assert by_id["H-290"]["metrics"]["exact_parity"] == 20
    assert by_id["H-291"]["metrics"]["parity_ok"] == by_id["H-291"]["metrics"]["parity_checked"]
    assert by_id["H-292"]["metrics"]["exact_parity_verified"] == 60
    assert by_id["H-292"]["metrics"]["beats_all_6_standalone_par2"] is True
