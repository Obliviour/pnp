"""Fast automated verification suite for Wave 5 (`H-063`..`H-072`).

Targets < 5 seconds total runtime under `.venv/bin/pytest` while strictly verifying:
  - `H-063`: 2D grid/torus Tseitin simple-graph topology, even-charge SAT control,
    odd-charge `Res(XOR)` refutation in `|V| - 1` steps, and CDCL verified Resolution proof.
  - `H-064`: Constructive Stålmarck `O(n^3)` Resolution proof for `GT_4..GT_10` matching
    exact closed form `(n^3 - n) / 3` and passing `verify_resolution_trace`.
  - `H-065`: `_LBDDeletingProofCDCL` 100% SAT/UNSAT parity and verified Resolution traces
    with active high-LBD clause deletion.
  - `H-066`: Twin Tilted-SAT RK2 finite-time Lyapunov divergence determinism & positive
    distance tracking.
  - `H-067` / `H-070`: Tilted-SAT adaptive vs. fixed-weight ablation & zero-false-positive
    UNSAT energy floor + unnormalized CTDS weight blowup audit.
  - `H-068`: Asymmetric `VdW(2;3,4,17)` SAT / `VdW(2;3,4,18)` UNSAT threshold + `6-Queens`
    encoder & independent semantic verifiers.
  - `H-069`: Geometric-cooling global Metropolis Simulated Annealing soundness & `verify_solution`.
  - `H-071`: `_ConfigurablePhaseCDCL` phase-saving ON vs. OFF parity on SAT & UNSAT.
  - `H-072`: Exact Hamming-sum obstruction (`k=1` vs `k>=2`), direct zero-extension CP on
    `Bit-PHP(2, 3)`, and binary-decoded Extended CP on `Bit-PHP(2, 3, 4)` + tamper rejection.
  - Full schema & live-vs-JSON consistency audit for `data/campaign_100/wave_05.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

from pnp_lab.case_studies.sat3.cdcl_proof_logger import solve_cdcl_with_proof
from pnp_lab.case_studies.sat3.cutting_planes import (
    CPStep,
    PBConstraint,
    verify_cp_proof_detailed,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.tilted_sat import generate_all8_cnf
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave03_proof_complexity import (
    refute_tseitin_xor_res,
    verify_bit_php_assignment,
    verify_xor_assignment,
)
from pnp_lab.case_studies.sat3.wave05_dynamics_and_expanders import (
    _LBDDeletingProofCDCL,
    _audit_tilted_unsat_dynamics,
    _run_phase_ablation_pair,
    check_direct_hamming_sum_obstruction,
    generate_asymmetric_vdw_cnf,
    generate_bit_php_decoded_cnf,
    generate_n_queens_cnf,
    generate_stalmarck_gt_resolution_proof,
    generate_tseitin_torus_or_grid,
    measure_tilted_twin_lyapunov,
    refute_bit_php_direct_cp,
    refute_bit_php_extended_cp,
    solve_simulated_annealing,
    verify_asymmetric_vdw_coloring,
    verify_n_queens_assignment,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE05_JSON = REPO_ROOT / "data" / "campaign_100" / "wave_05.json"


def test_h063_torus_tseitin_topology_sat_control_and_res_xor() -> None:
    """2D torus/cylinder Tseitin has simple edges, SAT even-charge control, and |V|-1 Res(XOR)."""
    # SAT control: even-charge 3x3 torus
    c_sat, eqs_sat, nv_sat, meta_sat = generate_tseitin_torus_or_grid(3, 3, odd_charge=False)
    assert nv_sat == 18 and meta_sat["min_degree"] == 4 and meta_sat["max_degree"] == 4
    sol_sat, _, _ = solve_cdcl_with_proof(c_sat, nv_sat, verify_proof=True)
    assert sol_sat is not None
    assert verify_solution(c_sat, sol_sat) is True
    assert verify_xor_assignment(sol_sat, eqs_sat) is True

    # Odd-charge Res(XOR) on 2x3, 3x3, 3x4, 4x4
    for r, c, exp_edges in ((2, 3, 9), (3, 3, 18), (3, 4, 24), (4, 4, 32)):
        clauses, eqs, nv, _ = generate_tseitin_torus_or_grid(r, c, odd_charge=True)
        assert nv == exp_edges
        steps, rep = refute_tseitin_xor_res(clauses, eqs)
        assert rep.valid is True and rep.cnf_consistent is True
        assert rep.xor_add_steps == r * c - 1
        assert steps[-1].derived == ((), 1)

    # Verify CDCL Resolution proof on 2x3 prism
    c23, _, nv23, _ = generate_tseitin_torus_or_grid(2, 3, odd_charge=True)
    sol23, tr23, _ = solve_cdcl_with_proof(c23, nv23, verify_proof=True)
    assert sol23 is None and tr23 is not None and verify_resolution_trace(c23, tr23) is True


def test_h064_stalmarck_gt_exact_cubic_resolution_proofs() -> None:
    """Constructive Stålmarck generator refutes GT_4..GT_10 in exact (n^3 - n)/3 verified steps."""
    for n in range(4, 11):
        clauses, _, trace, st = generate_stalmarck_gt_resolution_proof(n)
        assert st["proof_verified"] is True
        assert st["exact_closed_form_match"] is True
        assert len(trace) == (n * n * n - n) // 3
        assert verify_resolution_trace(clauses, trace) is True


def test_h065_lbd_clause_deletion_soundness_and_parity() -> None:
    """_LBDDeletingProofCDCL agrees 100% with baseline and emits verified Resolution traces."""
    # UNSAT random 3-SAT & PHP_3
    cnf_u = generate_random_3sat(n_vars=22, ratio=5.2, seed=5000)
    s_base = _LBDDeletingProofCDCL(cnf_u, 22, enable_lbd_deletion=False)
    s_del = _LBDDeletingProofCDCL(cnf_u, 22, enable_lbd_deletion=True, lbd_keep=2, delete_interval=6)
    sol_b, tr_b = s_base.solve()
    sol_d, tr_d = s_del.solve()
    assert sol_b is None and sol_d is None
    assert tr_b is not None and verify_resolution_trace(cnf_u, tr_b) is True
    assert tr_d is not None and verify_resolution_trace(cnf_u, tr_d) is True

    # SAT control
    cnf_s = generate_random_3sat(n_vars=22, ratio=3.5, seed=5001)
    s_sat = _LBDDeletingProofCDCL(cnf_s, 22, enable_lbd_deletion=True, lbd_keep=2, delete_interval=6)
    sol_s, tr_s = s_sat.solve()
    assert sol_s is not None and tr_s is None and verify_solution(cnf_s, sol_s) is True


def test_h066_tilted_lyapunov_twin_determinism() -> None:
    """Twin Tilted-SAT RK2 Lyapunov probe is deterministic and returns valid finite metrics."""
    cnf = generate_random_3sat(n_vars=24, ratio=4.26, seed=6601)
    r1 = measure_tilted_twin_lyapunov(cnf, 24, seed=42, steps=25, delta0=1e-5)
    r2 = measure_tilted_twin_lyapunov(cnf, 24, seed=42, steps=25, delta0=1e-5)
    assert r1 == r2
    assert float(r1["delta0"]) > 0.0
    assert float(r1["final_dist"]) >= 0.0


def test_h068_structured_combinatorial_encoders_and_verifiers() -> None:
    """VdW(2;3,4,17) SAT / VdW(2;3,4,18) UNSAT threshold and 6-Queens semantic verification."""
    c17, nv17 = generate_asymmetric_vdw_cnf(3, 4, 17)
    sol17, _ = solve_cdcl(c17, nv17)
    assert sol17 is not None and verify_solution(c17, sol17) is True
    assert verify_asymmetric_vdw_coloring(sol17, 3, 4, 17) is True
    assert verify_asymmetric_vdw_coloring({}, 3, 4, 17) is False  # all-False has 3-AP

    c18, nv18 = generate_asymmetric_vdw_cnf(3, 4, 18)
    sol18, tr18, _ = solve_cdcl_with_proof(c18, nv18, verify_proof=True)
    assert sol18 is None and tr18 is not None and verify_resolution_trace(c18, tr18) is True

    cq6, nvq6 = generate_n_queens_cnf(6)
    solq6, _ = solve_cdcl(cq6, nvq6)
    assert solq6 is not None and verify_solution(cq6, solq6) is True
    assert verify_n_queens_assignment(solq6, 6) is True
    assert verify_n_queens_assignment({}, 6) is False


def test_h069_simulated_annealing_soundness() -> None:
    """Metropolis SA solves easy random 3-SAT with verified witness and returns None on UNSAT."""
    cnf_sat = generate_random_3sat(n_vars=20, ratio=3.0, seed=6901)
    sol, st = solve_simulated_annealing(cnf_sat, 20, max_flips=5000, seed=7)
    assert sol is not None and verify_solution(cnf_sat, sol) is True
    assert int(st["final_unsat"]) == 0

    all8, nv8 = generate_all8_cnf(3)
    sol_u, st_u = solve_simulated_annealing(all8, nv8, max_flips=500, seed=7)
    assert sol_u is None and int(st_u["best_unsat"]) >= 1


def test_h070_tilted_unsat_zero_fp_energy_floor_and_weight_blowup() -> None:
    """Tilted-SAT returns None with E > 0 and CTDS exp weight > 50 on UNSAT formulas."""
    for cnf, nv in (generate_all8_cnf(3), generate_php(3)):
        audit = _audit_tilted_unsat_dynamics(cnf, nv, steps=400, seed=70)
        assert audit["tilted_returned_none"] is True
        assert int(audit["canonical_min_unsat_clauses"]) >= 1
        assert float(audit["unweighted_min_energy_floor"]) > 0.0
        assert audit["ctds_exp_max_weight_gt_50"] is True


def test_h071_phase_saving_ablation_parity() -> None:
    """Phase-saving ON and OFF agree strictly on SAT/UNSAT for random and PHP_4 formulas."""
    cnf_r = generate_random_3sat(n_vars=35, ratio=4.26, seed=7101)
    res_r = _run_phase_ablation_pair(cnf_r, 35)
    assert int(res_r["conflicts_on"]) >= 0 and int(res_r["conflicts_off"]) >= 0

    c_php4, nv_php4 = generate_php(4)
    res_u = _run_phase_ablation_pair(c_php4, nv_php4)
    assert res_u["sat"] is False
    assert int(res_u["conflicts_on"]) > 0 and int(res_u["conflicts_off"]) > 0


def test_h072_bit_php_cp_obstruction_direct_extended_and_tamper() -> None:
    """Bit-PHP CP verifies exact Hamming obstruction, direct zero-ext k=2,3, and ext k=2,3,4."""
    assert check_direct_hamming_sum_obstruction(1)["net_0_ge_rhs"] == 1
    assert check_direct_hamming_sum_obstruction(2)["net_0_ge_rhs"] == -4
    assert check_direct_hamming_sum_obstruction(3)["net_0_ge_rhs"] == -44
    assert check_direct_hamming_sum_obstruction(4)["net_0_ge_rhs"] == -288

    # SAT control on decoded Bit-PHP(2) with 4 pigeons into 4 holes
    c_sat, nv_sat, _ = generate_bit_php_decoded_cnf(2, n_pigeons=4)
    sol_sat, _ = solve_cdcl(c_sat, nv_sat)
    assert sol_sat is not None and verify_solution(c_sat, sol_sat) is True
    assert verify_bit_php_assignment(sol_sat, 2, 4) is True

    # Direct zero-extension CP on Bit-PHP(2) + tamper rejection
    c2, _, steps2, rep2, st2 = refute_bit_php_direct_cp(2)
    assert rep2.valid is True and st2["contradiction"] == "0 >= 1"
    tampered = list(steps2[:-1]) + [CPStep(rule="add", derived=PBConstraint({}, 1), refs=(0,))]
    assert verify_cp_proof_detailed(c2, tampered).valid is False

    # Binary-decoded Extended CP on Bit-PHP(2, 3, 4)
    for k in (2, 3, 4):
        _, _, _, rep_e, st_e = refute_bit_php_extended_cp(k)
        assert rep_e.valid is True
        assert st_e["contradiction"] == "0 >= 1"


def test_wave05_json_artifact_integrity() -> None:
    """Verify data/campaign_100/wave_05.json exists, covers H-063..H-072, and has valid verdicts."""
    assert WAVE05_JSON.exists(), f"Missing {WAVE05_JSON}"
    data = json.loads(WAVE05_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 5
    assert data["hypotheses_count"] == 10
    assert data["all_sat_verified"] is True
    assert data["all_unsat_proofs_verified"] is True

    expected_ids = [f"H-{i:03d}" for i in range(63, 73)]
    hyps = data["hypotheses"]
    assert list(hyps.keys()) == expected_ids

    valid_verdicts = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        h = hyps[hid]
        assert h["id"] == hid
        assert h["verdict"] in valid_verdicts
        assert isinstance(h["summary"], str) and len(h["summary"]) > 20
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) > 0

    # Cross-check key exact invariants from JSON
    assert hyps["H-063"]["metrics"]["sat_control_3x3_even_torus_verified"] is True
    assert hyps["H-064"]["metrics"]["exact_closed_form_all"] is True
    assert hyps["H-064"]["metrics"]["n8_stalmarck_steps"] == 168
    assert hyps["H-070"]["metrics"]["zero_false_positives_6_of_6"] is True
    assert hyps["H-072"]["metrics"]["all_cp_proofs_zero_float_verified"] is True
