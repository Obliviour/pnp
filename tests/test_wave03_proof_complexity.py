"""Fast automated verification suite for Wave 3 (`H-043`..`H-052`).

Targets < 5 seconds total runtime under `.venv/bin/pytest` while strictly verifying:
  - Instrumented proof-logging CDCL parity at `restart_base=64` and LBD tracking.
  - Zero-float Cutting Planes checkerboard proofs (`H-043`) + exact `2N^2 - 4N + 3` formula
    + tamper rejection.
  - Exact Resolution-to-Cutting-Planes p-simulation compiler (`compile_resolution_to_cp`).
  - `GT_n` (`H-046`) and `Bit-PHP(k)` (`H-047`) UNSAT proofs + independent SAT semantic verifiers.
  - `Res(XOR)` GF(2) refutation verifier (`H-048`) + tamper & CNF-mismatch rejection.
  - Exact dynamic Polynomial Calculus (`H-049`) degree separation (`GF(2)` vs `GF(3)`/`GF(5)`)
    + independent `verify_pc_proof` tamper & degree-overflow rejection.
  - Unified 3-way verified proof-length matrix (`H-050`).
  - LBD vs. backward-pruned core analysis (`H-051`).
  - Full integrity & live-vs-JSON consistency audit for `data/campaign_100/wave_03.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

from pnp_lab.case_studies.sat3.cdcl_proof_logger import (
    generate_grotzsch_3coloring,
    solve_cdcl_with_proof,
)
from pnp_lab.case_studies.sat3.cutting_planes import (
    CPStep,
    PBConstraint,
    verify_cp_proof_detailed,
)
from pnp_lab.case_studies.sat3.hard_instances import (
    generate_php,
    generate_tseitin_cycle,
)
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave03_proof_complexity import (
    PCStep,
    XorProofStep,
    _analyze_lbd_core,
    compile_resolution_to_cp,
    generate_bit_php_cnf,
    generate_gt_cnf,
    generate_tseitin_circulant,
    generate_tseitin_prism,
    refute_mutilated_chessboard_cp,
    refute_tseitin_xor_res,
    run_h049_polynomial_calculus_degree,
    run_h050_unified_proof_matrix,
    solve_cdcl_instrumented,
    solve_pc_degree,
    verify_bit_php_assignment,
    verify_gt_total_order,
    verify_pc_proof,
    verify_xor_assignment,
    verify_xor_proof,
    xor_indicator_polynomial,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE03_JSON = REPO_ROOT / "data" / "campaign_100" / "wave_03.json"


def test_instrumented_cdcl_matches_baseline_at_luby64() -> None:
    """Instrumented CDCL at restart_base=64 matches solve_cdcl_with_proof identically."""
    for cnf, nv in (generate_php(4), generate_grotzsch_3coloring(break_symmetry=False)):
        sol0, tr0, st0 = solve_cdcl_with_proof(cnf, nv, verify_proof=True)
        sol1, tr1, st1, events = solve_cdcl_instrumented(cnf, nv, restart_base=64, verify_proof=True)
        assert sol0 is None and sol1 is None
        assert tr0 is not None and tr1 is not None
        assert st0["conflicts"] == st1["conflicts"]
        assert st0["resolution_steps"] == st1["resolution_steps"]
        assert len(events) > 0
        assert all(ev["lbd"] >= 1 and ev["width"] >= 1 for ev in events)


def test_h043_mutilated_chessboard_cp_and_tamper_rejection() -> None:
    """Zero-float CP refutes 4x4..12x12 Mutilated Chessboards in 2N^2 - 4N + 3 inferences."""
    for n in (4, 6, 8, 12):
        clauses, _, steps, rep, meta = refute_mutilated_chessboard_cp(n)
        assert rep.valid is True
        assert meta["contradiction"] == "0 >= 2"
        assert rep.inference_steps == 2 * n * n - 4 * n + 3
        if n == 12:
            assert float(meta["total_ms"]) < 200.0

    # Tamper test: forging `0 >= 2` with bogus add refs must be rejected
    clauses4, _, steps4, _, _ = refute_mutilated_chessboard_cp(4)
    tampered = list(steps4[:-1]) + [
        CPStep(rule="add", derived=PBConstraint({}, 2), refs=(0,))
    ]
    assert verify_cp_proof_detailed(clauses4, tampered).valid is False


def test_compile_resolution_to_cp_soundness() -> None:
    """Exact Resolution-to-CP p-simulation produces verified zero-float CP proofs."""
    for clauses, nv in (generate_php(3), generate_gt_cnf(4)[:2]):
        sol, trace, _ = solve_cdcl_with_proof(clauses, nv, verify_proof=True)
        assert sol is None and trace is not None
        cp_steps, rep = compile_resolution_to_cp(clauses, trace)
        assert rep.valid is True
        assert len(cp_steps) > 0
        assert rep.contradiction is not None and rep.contradiction.is_contradiction()


def test_h046_gt_encoder_and_sat_control() -> None:
    """GT_4 and GT_5 are UNSAT with verified traces; dropping min(0) yields a valid total order."""
    for n in (4, 5):
        clauses, nv, _ = generate_gt_cnf(n, drop_min_for_0=False)
        sol, trace, _ = solve_cdcl_with_proof(clauses, nv, verify_proof=True)
        assert sol is None and trace is not None
        assert verify_resolution_trace(clauses, trace) is True

    c_sat, nv_sat, vmap = generate_gt_cnf(5, drop_min_for_0=True)
    sol_sat, _, _ = solve_cdcl_with_proof(c_sat, nv_sat, verify_proof=True)
    assert sol_sat is not None
    assert verify_solution(c_sat, sol_sat) is True
    assert verify_gt_total_order(sol_sat, 5, vmap) is True
    # Negative check: all-False assignment is not a total order
    assert verify_gt_total_order({}, 5, vmap) is False


def test_h047_bit_php_encoder_and_sat_control() -> None:
    """Bit-PHP(2) is UNSAT with verified trace; 2^k pigeons into 2^k holes is SAT & verified."""
    c2, nv2 = generate_bit_php_cnf(2)
    assert nv2 == 10 and len(c2) == 40
    sol2, tr2, _ = solve_cdcl_with_proof(c2, nv2, verify_proof=True)
    assert sol2 is None and tr2 is not None and verify_resolution_trace(c2, tr2) is True

    for k in (2, 3):
        m = 1 << k
        cs, nvs = generate_bit_php_cnf(k, n_pigeons=m)
        sols, _, _ = solve_cdcl_with_proof(cs, nvs, verify_proof=True)
        assert sols is not None and verify_solution(cs, sols) is True
        assert verify_bit_php_assignment(sols, k, m) is True
        # Negative check: all-False gives every pigeon hole 0 -> invalid
        assert verify_bit_php_assignment({}, k, m) is False


def test_h048_res_xor_verifier_and_tamper_rejection() -> None:
    """Res(XOR) verifies odd-charge 3-regular & cycle Tseitin in n-1 steps and rejects tampering."""
    for gen_fn, n in (
        (generate_tseitin_prism, 6),
        (generate_tseitin_prism, 10),
        (generate_tseitin_circulant, 8),
    ):
        clauses, eqs, _ = gen_fn(n, odd_charge=True)
        steps, rep = refute_tseitin_xor_res(clauses, eqs)
        assert rep.valid is True
        assert rep.cnf_consistent is True
        assert rep.xor_add_steps == n - 1
        assert steps[-1].derived == ((), 1)

        # Tamper test 1: corrupt final RHS to 0 -> rejected (no 0 = 1)
        bad_rhs = list(steps[:-1]) + [
            XorProofStep(rule="xor_add", derived=((), 0), refs=steps[-1].refs)
        ]
        assert verify_xor_proof(eqs, bad_rhs, clauses=clauses).valid is False

        # Tamper test 2: drop a clause from CNF -> cnf_consistent rejected
        assert verify_xor_proof(eqs, steps, clauses=clauses[1:]).valid is False

    # Cycle C_6 check
    c6, eq6, _ = generate_tseitin_cycle(6)
    _, rep6 = refute_tseitin_xor_res(c6, eq6)
    assert rep6.valid is True and rep6.xor_add_steps == 5

    # SAT control: even-charge Prism_6
    cs, eqs_s, nvs = generate_tseitin_prism(6, odd_charge=False)
    sols, _, _ = solve_cdcl_with_proof(cs, nvs, verify_proof=True)
    assert sols is not None and verify_solution(cs, sols) is True
    assert verify_xor_assignment(sols, eqs_s) is True


def test_h049_polynomial_calculus_degree_separation_and_verifier() -> None:
    """PC separates GF(2) deg 1 vs GF(3)/GF(5) deg 4 on Tseitin(K_4), PHP_2 deg >= 2 everywhere."""
    res = run_h049_polynomial_calculus_degree()
    assert res["id"] == "H-049"
    assert res["verdict"] == "confirmed"
    s = res["metrics"]["summary_min_degrees"]
    assert s["tseitin_k4_GF2"] == 1
    assert s["tseitin_k4_GF3"] >= 3
    assert s["tseitin_k4_GF5"] >= 3
    assert all(d >= 2 for d in s["php2_cnf"].values())
    assert all(d >= 2 for d in s["php2_functional"].values())
    assert res["metrics"]["sat_controls_non_refutable"] is True

    # Tamper & degree-overflow rejection tests on verify_pc_proof
    k4_inc = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (3, 5, 6)]
    axioms = [xor_indicator_polynomial(vs, c) for vs, c in zip(k4_inc, (1, 0, 0, 0))]
    ok, proof, _ = solve_pc_degree(axioms, 6, prime=2, max_deg=1)
    assert ok is True and proof is not None
    assert verify_pc_proof(axioms, 6, 2, 1, proof) is True

    # Forging 1 = 0 directly from a single axiom must be rejected
    forged = [PCStep(rule="lincomb", derived=(((), 1),), refs=(0,), coeffs=(1,))]
    assert verify_pc_proof(axioms, 6, 2, 1, forged) is False

    # Illegal mul_var at max_deg=1 (parent already has deg 1 == max_deg) must be rejected
    illegal_mul = [
        proof[0],
        PCStep(rule="mul_var", derived=proof[0].derived, parent=0, var=1),
    ]
    assert verify_pc_proof(axioms, 6, 2, 1, illegal_mul) is False


def test_h050_unified_matrix_live() -> None:
    """Unified 3-way verified proof matrix runs live with 100% verified entries."""
    res = run_h050_unified_proof_matrix()
    assert res["id"] == "H-050"
    assert res["verdict"] == "confirmed"
    m = res["metrics"]
    assert m["sat_control_cc544_verified"] is True
    assert m["all_matrix_entries_verified"] is True
    assert m["php5_res_over_cp_x"] > 20.0
    assert m["matrix"]["PHP_5"]["cutting_planes"]["inference_steps"] == 43
    assert m["matrix"]["Tseitin_C6"]["res_xor_bonus"]["xor_add_steps"] == 5


def test_h051_lbd_core_small_instances() -> None:
    """LBD-vs-core analyzer runs cleanly on PHP_4 and Grotzsch M_4 under B=64 and B=4."""
    for name, (cnf, nv) in (
        ("PHP_4", generate_php(4)),
        ("Grotzsch M_4", generate_grotzsch_3coloring(break_symmetry=False)),
    ):
        for b in (64, 4):
            row = _analyze_lbd_core(name, cnf, nv, restart_base=b)
            assert row["pruned_verified"] is True
            total_b = sum(int(v["total_learned"]) for v in row["buckets"].values())
            assert total_b == row["unique_learned_clauses"]


def test_wave03_json_artifact_integrity() -> None:
    """Verify data/campaign_100/wave_03.json contains all 10 verified hypotheses H-043..H-052."""
    assert WAVE03_JSON.exists(), f"Missing {WAVE03_JSON}"
    data = json.loads(WAVE03_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 3
    assert data["hypotheses_count"] == 10
    assert data["all_sat_verified"] is True
    assert data["all_unsat_proofs_verified"] is True
    assert len(data["spawned_wave5_questions"]) >= 3

    expected_ids = [f"H-{i:03d}" for i in range(43, 53)]
    hyps = data["hypotheses"]
    assert list(hyps.keys()) == expected_ids

    valid_verdicts = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        entry = hyps[hid]
        assert entry["id"] == hid
        assert entry["verdict"] in valid_verdicts
        assert isinstance(entry["summary"], str) and len(entry["summary"]) > 20
        assert isinstance(entry["metrics"], dict) and len(entry["metrics"]) > 0

    # Cross-check deterministic metrics against live ground truth
    assert hyps["H-043"]["metrics"]["cp_exact_quadratic_2n2_minus_4n_plus_3"] is True
    assert hyps["H-043"]["metrics"]["cp_scaling"][-1]["cp_inference_steps"] == 243
    assert hyps["H-049"]["metrics"]["summary_min_degrees"]["tseitin_k4_GF2"] == 1
    assert hyps["H-049"]["metrics"]["summary_min_degrees"]["tseitin_k4_GF3"] == 4
    assert hyps["H-050"]["metrics"]["all_matrix_entries_verified"] is True
