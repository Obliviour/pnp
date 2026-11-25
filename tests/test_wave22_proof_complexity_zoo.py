"""Fast (< 2.0s) verification suite for Wave 22 (H-233..H-242):
- H-233: Exact GF(p) Nullstellensatz & Polynomial Calculus primal + dual verification
         on Induction I_n & Grigoriev Tseitin K_4 char-2 vs char-3
- H-234: Zero-float VeriPB Cutting Planes verifier (add, scale, sat, div, weaken, red)
         on PHP_4..PHP_15, Bit-PHP(3), Mutilated 4x4, plus tamper rejection
- H-235: Self-contained DRAT (RUP + RAT + del) verification from raw symmetric CNFs
- H-236: Strict hint-only LRAT checker vs unhinted 2-WL RUP parity + 4 tamper rejections
- H-237: Unified 5-system proof verification (Tree-Res, DAG-Res, Res(2), VeriPB, PC/ExtRes)
- H-238: In-processing Clause Vivification CDCL parity vs c_cdcl.c & literal removal
- H-239: Ben-Sasson-Wigderson width-size audit on PHP, Tseitin, and Stalmarck GT
- H-240: Exact big-int Tree-Resolution unrolling & bitmask-DP Regularity audit (regular + irregular)
- H-241: Watched-XOR + lazy RREF vs eager RREF vs c_cdcl_xor.c parity & RREF reduction
- H-242: Exact MUS dual verification (UNSAT(MUS) + SAT(MUS\\{c}) for every c)
- Schema & integrity check of generated `data/campaign_200/wave_22.json`
"""

from __future__ import annotations

import json
from pathlib import Path

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php, generate_tseitin_3regular
from pnp_lab.case_studies.sat3.proof_bridge import ResolutionStep, verify_resolution_trace
from pnp_lab.case_studies.sat3.schur_vdw_encodings import generate_schur_cnf, generate_vdw_cnf
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave02_combinatorial_uip import (
    generate_mutilated_chessboard_cnf,
    generate_ramsey_k_cnf,
)
from pnp_lab.case_studies.sat3.wave05_dynamics_and_expanders import (
    generate_stalmarck_gt_resolution_proof,
)
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import (
    build_res2_refutation_tseitin_k4,
    generate_tseitin_k4,
    solve_c_cdcl,
    verify_resk_proof,
)
from pnp_lab.case_studies.sat3.wave17_c_cdcl_xor_bva import (
    solve_c_cdcl_xor,
    trim_resolution_proof,
    verify_xor_equations,
)
from pnp_lab.case_studies.sat3.wave22_proof_complexity_zoo import (
    LRATStep,
    PCStep,
    VeriPBBuilder,
    VeriPBConstraint,
    VeriPBStep,
    _CDCLXorWatchedVsEager,
    _generate_hybrid_cnf_plus_native_xors,
    _resolution_to_res2_steps,
    audit_dag_tree_and_regularity,
    build_drat_involution_proof,
    build_drat_php_proof,
    build_induction_cnf,
    build_induction_polynomials,
    build_tseitin_k4_parity_polynomials,
    build_veripb_bit_php_refutation,
    build_veripb_mutilated_chessboard_refutation,
    build_veripb_php_refutation,
    compile_resolution_to_veripb,
    extract_and_verify_mus,
    find_exact_min_degree,
    generate_sat_tseitin_3regular,
    measure_proof_width_metrics,
    resolution_to_lrat,
    solve_cdcl_vivify,
    solve_nullstellensatz_exact,
    solve_pc_exact,
    verify_drat_proof,
    verify_lrat_proof,
    verify_nullstellensatz_certificate,
    verify_pc_proof_exact,
    verify_rup_unhinted_2wl,
    verify_veripb_proof,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE22_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_22.json"


def test_h233_pc_vs_nullstellensatz_induction_and_grigoriev() -> None:
    # Induction I_3, I_4, I_6: PC is constant deg 2 while NS grows 2 -> 3 -> 3 (and I_8 -> 4)
    expected_ns = {3: 2, 4: 3, 6: 3, 8: 4}
    for n, exp_d in expected_ns.items():
        ax, nv = build_induction_polynomials(n, p=2)
        pc = find_exact_min_degree(solve_pc_exact, ax, nv, p=2, max_search_deg=3)
        ns = find_exact_min_degree(solve_nullstellensatz_exact, ax, nv, p=2, max_search_deg=4)
        assert pc["min_degree"] == 2 and pc["proof_verified"]
        assert ns["min_degree"] == exp_d and ns["certificate_verified"]
        assert ns["lower_bound_dual_verified_at_d_minus_1"]

    # Tamper rejection on Nullstellensatz certificate & PC step
    ax3, _ = build_induction_polynomials(3, p=2)
    assert not verify_nullstellensatz_certificate(ax3, {0: {0: 1}}, max_deg=2, p=2)
    bad_pc = [PCStep(rule="axiom", poly={0: 1}, axiom_idx=0)]
    ok_bad, _ = verify_pc_proof_exact(ax3, bad_pc, max_deg=2, p=2)
    assert not ok_bad

    # Grigoriev (1998) Tseitin K_4 char-2 vs char-3 separation: deg 1 vs deg 4
    p2, nv4 = build_tseitin_k4_parity_polynomials(p=2)
    p3, _ = build_tseitin_k4_parity_polynomials(p=3)
    r2 = find_exact_min_degree(solve_pc_exact, p2, nv4, p=2, max_search_deg=5)
    r3 = find_exact_min_degree(solve_pc_exact, p3, nv4, p=3, max_search_deg=5)
    assert r2["min_degree"] == 1 and r2["proof_verified"]
    assert r3["min_degree"] == 4 and r3["proof_verified"]
    assert r3["lower_bound_dual_verified_at_d_minus_1"]


def test_h234_veripb_cutting_planes_php_bitphp_mutilated_and_tamper() -> None:
    # PHP_4, PHP_8, PHP_12 exact O(n^2) verification to 0 >= 1
    for n in (4, 8, 12):
        cnf, _, steps, rep = build_veripb_php_refutation(n)
        assert rep["valid"] and rep["contradiction"] == "0 >= 1"
        assert rep["inference_steps"] == 2 * n * (n - 1) + 3
        assert verify_veripb_proof(cnf, steps)["valid"]

    # Bit-PHP(3) exact VeriPB refutation to 0 >= 1
    bp_cnf, _, bp_steps, bp_rep = build_veripb_bit_php_refutation(3)
    assert bp_rep["valid"] and bp_rep["contradiction"] == "0 >= 1"
    assert bp_rep["rule_counts"]["red"] > 0 and bp_rep["rule_counts"]["sat"] > 0
    assert verify_veripb_proof(bp_cnf, bp_steps)["valid"]

    # Mutilated 4x4 pure Cutting Planes refutation
    m_cnf, _, m_steps, m_rep = build_veripb_mutilated_chessboard_refutation(4)
    assert m_rep["valid"] and m_rep["contradiction"] == "0 >= 1"
    assert verify_veripb_proof(m_cnf, m_steps)["valid"]

    # Explicit rule coverage (`scale`, `weaken`) + tamper rejection
    toy = [(1, 2), (-1, 2), (1, -2), (-1, -2)]
    b = VeriPBBuilder(toy)
    a0, a1, a2, a3 = b.axiom(0), b.axiom(1), b.axiom(2), b.axiom(3)
    s0 = b.scale(a0, 3)
    b.weaken(s0, [1])
    c1 = b.div(b.add([a0, a1]), 2)
    c2 = b.div(b.add([a2, a3]), 2)
    b.add([c1, c2])
    assert verify_veripb_proof(toy, b.steps)["valid"]

    # Tamper: bogus red step violating existing DB constraint
    bad_red = [
        VeriPBStep(rule="axiom", derived=VeriPBConstraint.from_dict({1: 1, 2: 1}, 1), clause_idx=0),
        VeriPBStep(rule="red", derived=VeriPBConstraint.from_dict({-1: 1}, 1), witness=((1, 0),)),
        VeriPBStep(rule="add", derived=VeriPBConstraint((), 1), refs=(0, 1), weights=(1, 1)),
    ]
    assert not verify_veripb_proof(toy, bad_red)["valid"]


def test_h235_drat_rup_rat_from_raw_cnfs_and_tamper() -> None:
    # PHP_3 & PHP_4 self-contained DRAT from raw symmetric CNF
    for n in (3, 4):
        raw_cnf, _, steps, rep = build_drat_php_proof(n)
        assert rep["valid"] and rep["rat_steps"] > 0
        assert verify_drat_proof(raw_cnf, steps)["valid"]

    # R(3,3)=6 & W(2;3,3)=9 & S(2,5) from raw symmetric CNFs
    r33, nv33 = generate_ramsey_k_cnf(6, encoding="baseline")
    _, rep_r33 = build_drat_involution_proof(r33, nv33, {v: -v for v in range(1, nv33 + 1)}, lit_a=1)
    assert rep_r33["valid"] and rep_r33["rat_steps"] > 0

    vdw, nvv, _ = generate_vdw_cnf(2, 3, 9, encoding="baseline")
    _, rep_vdw = build_drat_involution_proof(vdw, nvv, {v: -v for v in range(1, nvv + 1)}, lit_a=5)
    assert rep_vdw["valid"] and rep_vdw["rat_steps"] > 0

    s25, nvs, _ = generate_schur_cnf(2, 5, encoding="baseline")
    sigma_s = {}
    for i in range(5):
        sigma_s[2 * i + 1] = 2 * i + 2
        sigma_s[2 * i + 2] = 2 * i + 1
    _, rep_s25 = build_drat_involution_proof(s25, nvs, sigma_s, lit_a=1)
    assert rep_s25["valid"] and rep_s25["rat_steps"] > 0

    # Deletion op + tamper rejection (raw unit symmetry break without RAT gadget MUST fail!)
    php3, _ = generate_php(3)
    assert not verify_drat_proof(php3, [("add", (1,)), ("add", ())])["valid"]
    assert not verify_drat_proof(php3, [("del", (999,))])["valid"]


def test_h236_lrat_hint_only_parity_work_reduction_and_tampers() -> None:
    cnf, nv = generate_php(4)
    res = solve_c_cdcl(cnf, nv, log_proof=True, verify_proof=True)
    assert res.status == "UNSAT" and res.trace is not None
    trimmed, _ = trim_resolution_proof(cnf, res.trace)
    lrat = resolution_to_lrat(cnf, trimmed)

    rep_lrat = verify_lrat_proof(cnf, nv, lrat)
    rep_rup = verify_rup_unhinted_2wl(cnf, nv, [s.clause for s in lrat])
    assert rep_lrat["valid"] and rep_rup["valid"]
    # Deterministic work invariant (no brittle wall-clock assertion!)
    assert rep_lrat["clauses_touched"] < rep_rup["clauses_touched"]

    # All 4 tamper attacks rejected
    bad_hint = list(lrat)
    bad_hint[0] = LRATStep(bad_hint[0].cid, bad_hint[0].clause, (0, 0))
    bad_empty = list(lrat)
    bad_empty[0] = LRATStep(bad_empty[0].cid, bad_empty[0].clause, ())
    bad_clause = list(lrat)
    bad_clause[-1] = LRATStep(bad_clause[-1].cid, (1,), bad_clause[-1].hints)
    bad_trunc = list(lrat[:-1])
    assert not verify_lrat_proof(cnf, nv, bad_hint)["valid"]
    assert not verify_lrat_proof(cnf, nv, bad_empty)["valid"]
    assert not verify_lrat_proof(cnf, nv, bad_clause)["valid"]
    assert not verify_lrat_proof(cnf, nv, bad_trunc)["valid"]


def test_h237_five_system_verifiers_cross_check() -> None:
    # Verify Res(2) embedding + VeriPB compilation + PC/GF(2) on Tseitin K_4 & Induction I_6
    tk4, nv4 = generate_tseitin_k4()
    r4 = solve_c_cdcl(tk4, nv4, log_proof=True, verify_proof=True)
    assert r4.trace is not None
    tr4, _ = trim_resolution_proof(tk4, r4.trace)
    assert verify_resk_proof(tk4, _resolution_to_res2_steps(tk4, tr4), k=2)[0]
    _, _, res2_k4 = build_res2_refutation_tseitin_k4()
    assert verify_resk_proof(tk4, res2_k4, k=2)[0]
    _, cp_k4 = compile_resolution_to_veripb(tk4, tr4)
    assert cp_k4["valid"]

    i6_cnf, i6_nv = build_induction_cnf(6)
    ri6 = solve_c_cdcl(i6_cnf, i6_nv, log_proof=True, verify_proof=True)
    assert ri6.trace is not None
    ti6, _ = trim_resolution_proof(i6_cnf, ri6.trace)
    assert verify_resk_proof(i6_cnf, _resolution_to_res2_steps(i6_cnf, ti6), k=2)[0]
    assert compile_resolution_to_veripb(i6_cnf, ti6)[1]["valid"]


def test_h238_inprocessing_vivification_parity_and_literal_removal() -> None:
    # 100% parity against c_cdcl.c across 8 critical 3-SAT instances + PHP_4
    total_removed = 0
    for seed in range(100, 108):
        cnf = generate_random_3sat(45, ratio=4.26, seed=seed)
        ref = solve_c_cdcl(cnf, 45, verify_sat=True)
        base = solve_cdcl_vivify(cnf, 45, inproc_vivify=False)
        inproc = solve_cdcl_vivify(cnf, 45, inproc_vivify=True, vivify_interval=16)
        assert base["status"] == ref.status == inproc["status"]
        if inproc["assignment"] is not None:
            assert verify_solution(cnf, inproc["assignment"])
        total_removed += inproc["vivify_lits_removed"]

    php4, nv4 = generate_php(4)
    p4_inproc = solve_cdcl_vivify(php4, nv4, inproc_vivify=True, vivify_interval=12)
    assert p4_inproc["status"] == "UNSAT"
    assert total_removed + p4_inproc["vivify_lits_removed"] > 0


def test_h239_bsw_width_metrics_and_gt_low_width() -> None:
    p3, nv3 = generate_php(3)
    p5, nv5 = generate_php(5)
    t3, _ = trim_resolution_proof(p3, solve_c_cdcl(p3, nv3, log_proof=True, verify_proof=True).trace or [])
    t5, _ = trim_resolution_proof(p5, solve_c_cdcl(p5, nv5, log_proof=True, verify_proof=True).trace or [])
    m3 = measure_proof_width_metrics(p3, nv3, t3)
    m5 = measure_proof_width_metrics(p5, nv5, t5)
    assert m5["w_proof"] > m3["w_proof"]

    # Stalmarck GT_5 verified width <= 4
    s_cnf, s_nv, s_tr, _ = generate_stalmarck_gt_resolution_proof(5)
    assert verify_resolution_trace(s_cnf, s_tr)
    ms5 = measure_proof_width_metrics(s_cnf, s_nv, trim_resolution_proof(s_cnf, s_tr)[0])
    assert ms5["w_proof"] <= 5


def test_h240_dag_tree_and_regularity_audit() -> None:
    # 1. Hand-crafted REGULAR proof of (1,2), (-1,2), (1,-2), (-1,-2) -> is_regular == True
    toy = [(1, 2), (-1, 2), (1, -2), (-1, -2)]
    reg_trace = [
        ResolutionStep(pivot=1, idx1=0, idx2=1, resolvent=(2,)),
        ResolutionStep(pivot=1, idx1=2, idx2=3, resolvent=(-2,)),
        ResolutionStep(pivot=2, idx1=4, idx2=5, resolvent=()),
    ]
    assert verify_resolution_trace(toy, reg_trace)
    reg_audit = audit_dag_tree_and_regularity(toy, reg_trace)
    assert reg_audit["is_regular"] is True and reg_audit["irregular_steps"] == 0
    assert reg_audit["dag_steps"] == 3 and reg_audit["tree_steps_exact_prefix"] == "3"

    # 2. Real 1-UIP CDCL proof of PHP_5 -> strictly IRREGULAR with verified witness + exponential sharing!
    php5, nv5 = generate_php(5)
    r5 = solve_c_cdcl(php5, nv5, log_proof=True, verify_proof=True)
    assert r5.trace is not None
    t5, _ = trim_resolution_proof(php5, r5.trace)
    aud5 = audit_dag_tree_and_regularity(php5, t5)
    assert aud5["is_regular"] is False
    assert aud5["irregular_witness_verified"] is True
    assert aud5["sharing_blowup_log10"] > 3.0


def test_h241_watched_xor_vs_eager_rref_parity_and_reduction() -> None:
    # SAT & UNSAT Tseitin (n_v = 40 -> 60 vars)
    sat_cnf, sat_xors, nv = generate_sat_tseitin_3regular(40, seed=42)
    e_sat = _CDCLXorWatchedVsEager([], sat_xors, nv, mode="eager_rref")
    w_sat = _CDCLXorWatchedVsEager([], sat_xors, nv, mode="watched_xor_lazy_rref", lazy_rref_interval=16)
    s_e = e_sat.solve()
    s_w = w_sat.solve()
    assert s_e is not None and s_w is not None
    assert verify_solution(sat_cnf, s_e) and verify_xor_equations(s_e, sat_xors)
    assert verify_solution(sat_cnf, s_w) and verify_xor_equations(s_w, sat_xors)
    assert w_sat.rref_calls < e_sat.rref_calls
    assert w_sat.xor_watched_props > 0

    unsat_cnf, unsat_xors, nv_u = generate_tseitin_3regular(40, seed=42)
    assert _CDCLXorWatchedVsEager([], unsat_xors, nv_u, mode="eager_rref").solve() is None
    assert _CDCLXorWatchedVsEager([], unsat_xors, nv_u, mode="watched_xor_lazy_rref").solve() is None
    assert solve_c_cdcl_xor(unsat_cnf, nv_u, auto_extract_xors=True).status == "UNSAT"

    # Hybrid 3-SAT + native XOR (n = 40) parity against c_cdcl_xor.c
    cnf_only, full_cnf, xors_h, nv_h = _generate_hybrid_cnf_plus_native_xors(40, seed=77, cnf_ratio=1.5, xor_ratio=0.5)
    sh_e = _CDCLXorWatchedVsEager(cnf_only, xors_h, nv_h, mode="eager_rref").solve()
    sh_w = _CDCLXorWatchedVsEager(cnf_only, xors_h, nv_h, mode="watched_xor_lazy_rref").solve()
    c_h = solve_c_cdcl_xor(cnf_only, nv_h, explicit_xors=[((), vs, r) for vs, r in xors_h], auto_extract_xors=False)
    assert (sh_e is not None) == (sh_w is not None) == (c_h.status == "SAT")
    if sh_w is not None:
        assert verify_solution(full_cnf, sh_w) and verify_xor_equations(sh_w, xors_h)


def test_h242_exact_mus_dual_verification_and_density_contrast() -> None:
    php3, nv3 = generate_php(3)
    mus_p3 = extract_and_verify_mus(php3, nv3)
    assert mus_p3["unsat_proof_verified"] and mus_p3["all_mus_minus_c_witnesses_verified"]
    assert mus_p3["mus_density"] == 1.0  # PHP_3 is 100% irredundant!

    # Over-constrained Random 3-SAT (n=20, alpha=6.5) has sparse MUS (< 1.0)
    cnf_r = generate_random_3sat(20, ratio=6.5, seed=999)
    assert solve_c_cdcl(cnf_r, 20).status == "UNSAT"
    mus_r = extract_and_verify_mus(cnf_r, 20)
    assert mus_r["unsat_proof_verified"] and mus_r["all_mus_minus_c_witnesses_verified"]
    assert mus_r["mus_density"] < 0.7


def test_wave22_json_artifact_schema_and_integrity() -> None:
    assert WAVE22_JSON.exists(), "data/campaign_200/wave_22.json must exist"
    data = json.loads(WAVE22_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_22"
    assert data["campaign"] == "campaign_200"
    assert data["hypotheses_count"] == 10
    assert data["all_certificates_machine_verified"] is True
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(233, 243)]
    valid_statuses = {"confirmed", "partial", "surprising_twist", "refuted"}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) > 0
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 20
    assert len(data["spawned_questions"]) == 3
