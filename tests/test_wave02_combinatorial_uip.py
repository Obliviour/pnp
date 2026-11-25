"""Fast automated verification suite for Wave 2 (`H-033`..`H-042`).

Targets < 5 seconds total runtime under `.venv/bin/pytest` while enforcing:
  - Exact combinatorial encoder soundness & semantic SAT/UNSAT verification.
  - Exhaustive truth-table exactness of `encode_at_most_one_commander`.
  - Exact backward-reachable Resolution proof pruning (`verify_resolution_trace`).
  - Live-vs-JSON consistency audit for `data/campaign_100/wave_02.json`.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from pnp_lab.case_studies.sat3.cdcl_proof_logger import solve_cdcl_with_proof
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave02_combinatorial_uip import (
    encode_at_most_one_commander,
    generate_asym_vdw_cnf,
    generate_mols_cnf,
    generate_mutilated_chessboard_cnf,
    generate_nqueens_cnf,
    generate_ramsey_k_cnf,
    prune_resolution_trace,
    run_h033_ramsey_r33,
    run_h034_asymmetric_vdw_3_4,
    run_h035_vdw3_frontier_and_asym_3_5,
    run_h036_mutilated_chessboard,
    run_h037_nqueens_and_toroidal,
    run_h038_mols3,
    run_h040_amo_width3_tradeoff,
    run_h041_proof_dead_step_pruning,
    verify_asym_vdw_coloring,
    verify_domino_tiling,
    verify_mols_solution,
    verify_nqueens_solution,
    verify_ramsey_coloring,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE02_JSON = REPO_ROOT / "data" / "campaign_100" / "wave_02.json"


def test_commander_amo_exact_truth_tables() -> None:
    """Exhaustively verify Commander AMO matches `sum(x_i) <= 1` for k = 1..5."""
    for k in range(1, 6):
        lits = list(range(1, k + 1))
        amo_clauses, next_v = encode_at_most_one_commander(lits, next_var_id=k + 1, group_size=2)
        n_vars = next_v - 1
        for bits in itertools.product((0, 1), repeat=k):
            units = [((i + 1) if b else -(i + 1),) for i, b in enumerate(bits)]
            sol, _ = solve_cdcl(amo_clauses + units, n_vars)
            expected_sat = sum(bits) <= 1
            assert (sol is not None) == expected_sat
            if sol is not None:
                assert verify_solution(amo_clauses + units, sol)


def test_h033_ramsey_r33_verified() -> None:
    """Verify R(3,3)=6 UNSAT proof compression >= 4x and K_5 SAT preservation."""
    res = run_h033_ramsey_r33()
    assert res["id"] == "H-033"
    assert res["verdict"] == "confirmed"
    m = res["metrics"]
    assert m["star_1edge_lex_compression_x"] >= 4.0
    assert m["k6_unsat"]["baseline"]["proof_verified"] is True
    assert m["k6_unsat"]["star_1edge_lex"]["proof_verified"] is True
    assert m["k5_sat_control"]["star_1edge_lex"]["semantic_verified"] is True

    # Double-check semantic verifier rejects monochromatic triangle
    all_red = {v: True for v in range(1, 11)}
    assert verify_ramsey_coloring(all_red, 5) is False


def test_h034_asymmetric_vdw_3_4_and_z2_asymmetry() -> None:
    """Verify W(2;3,4)=18 UNSAT, n=17 SAT equisatisfiability under reflection, and Z_2 break."""
    res = run_h034_asymmetric_vdw_3_4()
    assert res["id"] == "H-034"
    assert res["verdict"] == "surprising_twist"
    m = res["metrics"]
    assert m["uip_selected_pair"] == [9, 10]
    assert m["n17_sat_equisatisfiability"]["all_8_mirror_pairs_sat_verified"] is True
    assert m["n17_sat_equisatisfiability"]["single_var_midpoint_pin_sat"]["x9_False"] is False

    # Semantic verifier rejects monochromatic 3-AP in False
    cnf17, nv17 = generate_asym_vdw_cnf(3, 4, 17)
    sol, _, _ = solve_cdcl_with_proof(cnf17, nv17, verify_proof=True)
    assert sol is not None and verify_solution(cnf17, sol)
    assert verify_asym_vdw_coloring(sol, 3, 4, 17) is True
    assert verify_asym_vdw_coloring({i: False for i in range(1, 18)}, 3, 4, 17) is False


def test_h036_mutilated_chessboard_parity_wall() -> None:
    """Verify 4x4 & 6x6 mutilated chessboard UNSAT proofs, Sinz overhead, and SAT control."""
    res = run_h036_mutilated_chessboard()
    assert res["id"] == "H-036"
    assert res["verdict"] == "confirmed"
    m = res["metrics"]
    assert m["sat_control_4x4_adjacent_removed"]["pairwise"]["semantic_verified"] is True
    assert m["sat_control_4x4_adjacent_removed"]["sinz"]["semantic_verified"] is True
    assert m["pairwise_4x4_to_6x6_growth_x"] >= 10.0
    assert m["boards"]["6x6"]["pairwise"]["proof_verified"] is True
    assert m["boards"]["6x6"]["sinz"]["proof_verified"] is True
    # Sinz hurts proof steps on 6x6
    assert m["boards"]["6x6"]["sinz"]["resolution_steps"] > m["boards"]["6x6"]["pairwise"]["resolution_steps"]

    # Reject invalid empty tiling semantically
    _, _, v2e, _ = generate_mutilated_chessboard_cnf(4, removed={(0, 0), (0, 1)})
    assert verify_domino_tiling({}, 4, v2e, {(0, 0), (0, 1)}) is False


def test_h037_nqueens_and_toroidal6_refutation() -> None:
    """Verify N-Queens N=3..8, Toroidal 5-Queens SAT, and Toroidal 6-Queens UNSAT refutation."""
    res = run_h037_nqueens_and_toroidal()
    assert res["id"] == "H-037"
    assert res["verdict"] == "refuted"
    m = res["metrics"]
    assert m["toroidal"]["toroidal_5"]["pairwise_sym"]["semantic_verified"] is True
    assert m["toroidal"]["toroidal_6"]["pairwise_base"]["proof_verified"] is True
    assert m["toroidal"]["toroidal_6"]["pairwise_sym"]["proof_verified"] is True
    assert m["toroidal_6_pairwise_step_compression_x"] < 10.0

    # Verify N=5 toroidal queen checker rejects diagonal wrap-around collision
    bad = {1: True, 8: True, 15: True, 17: True, 24: True}  # (0,0), (1,2), (2,4), (3,1), (4,3) is actually valid; test (0,0)+(1,1)
    assert verify_nqueens_solution({1: True, 7: True, 13: True, 19: True, 25: True}, 5, toroidal=True) is False
    assert verify_nqueens_solution(bad, 5, toroidal=True) is True


def test_h038_mols3_unsat_and_mols2_sat() -> None:
    """Verify 3-MOLS(3) UNSAT >= 5x canonicalization compression and 2-MOLS(3) SAT."""
    res = run_h038_mols3()
    assert res["id"] == "H-038"
    assert res["verdict"] == "confirmed"
    m = res["metrics"]
    assert m["sq0_canon_compression_x"] >= 5.0
    assert m["full_canon_compression_x"] >= 50.0
    assert m["mols3_unsat"]["none"]["proof_verified"] is True
    assert m["mols3_unsat"]["sq0"]["proof_verified"] is True
    assert m["mols2_sat_control"]["full"]["semantic_verified"] is True

    # Semantic verifier rejects empty assignment
    cnf2, nv2 = generate_mols_cnf(2, 3, canon="full")
    sol2, _, _ = solve_cdcl_with_proof(cnf2, nv2, verify_proof=True)
    assert sol2 is not None and verify_mols_solution(sol2, 2, 3) is True
    assert verify_mols_solution({}, 2, 3) is False


def test_prune_resolution_trace_soundness() -> None:
    """Verify exact backward-reachable core pruning preserves verify_resolution_trace."""
    for cnf, nv in (generate_php(4), generate_ramsey_k_cnf(6, "baseline")):
        sol, trace, _ = solve_cdcl_with_proof(cnf, nv, verify_proof=True)
        assert sol is None and trace is not None
        pruned, stats = prune_resolution_trace(cnf, trace)
        assert stats["pruned_verified"] is True
        assert verify_resolution_trace(cnf, pruned) is True
        assert len(pruned) <= len(trace)
        assert stats["dead_steps"] == len(trace) - len(pruned)


def test_wave02_json_artifact_integrity() -> None:
    """Verify data/campaign_100/wave_02.json contains all 10 verified hypotheses H-033..H-042."""
    assert WAVE02_JSON.exists(), f"Missing {WAVE02_JSON}"
    data = json.loads(WAVE02_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 2
    assert data["hypotheses_count"] == 10
    assert data["all_sat_verified"] is True
    assert data["all_unsat_proofs_verified"] is True

    expected_ids = [f"H-{i:03d}" for i in range(33, 43)]
    hyps = data["hypotheses"]
    assert list(hyps.keys()) == expected_ids

    valid_verdicts = {"confirmed", "refuted", "partial", "surprising_twist"}
    for hid in expected_ids:
        entry = hyps[hid]
        assert entry["id"] == hid
        assert entry["verdict"] in valid_verdicts
        assert isinstance(entry["summary"], str) and len(entry["summary"]) > 20
        assert isinstance(entry["metrics"], dict)

    # Spot-check exact verified proof & SAT flags for hypotheses not re-run above
    assert hyps["H-035"]["metrics"]["vdw2_3_5_22_uip_mirror_result"]["proof_verified"] is True
    assert hyps["H-035"]["metrics"]["vdw2_3_5_21_sat_control"]["mirror_broken"]["semantic_verified"] is True
    assert hyps["H-039"]["verdict"] == "refuted"
    assert len(hyps["H-039"]["metrics"]["top_losses"]) >= 1
    assert hyps["H-040"]["verdict"] == "confirmed"
    assert hyps["H-040"]["metrics"]["sinz_hurts_count"] == 4
    assert hyps["H-041"]["verdict"] == "refuted"
    assert hyps["H-041"]["metrics"]["all_pruned_verified"] is True
    assert hyps["H-042"]["metrics"]["vdw_35"]["sat_control_n33_verified"] is True
    assert hyps["H-042"]["metrics"]["schur_14_stabilizer_loop"]["sat_control_n13_verified"] is True
    assert hyps["H-042"]["metrics"]["schur_14_lex_up_loop"]["sat_control_n13_lex_up_verified"] is True


def test_h035_h040_h041_live() -> None:
    """Live verification of H-035, H-040, and H-041."""
    r35 = run_h035_vdw3_frontier_and_asym_3_5()
    assert r35["verdict"] == "refuted"
    assert r35["metrics"]["vdw2_3_5_22_uip_mirror_result"]["proof_verified"] is True
    assert all(row["both_semantically_verified"] for row in r35["metrics"]["vdw3_frontier_14_18"])

    r40 = run_h040_amo_width3_tradeoff()
    assert r40["verdict"] == "confirmed"
    assert r40["metrics"]["sinz_hurts_count"] == 4

    r41 = run_h041_proof_dead_step_pruning()
    assert r41["verdict"] == "refuted"
    assert r41["metrics"]["all_pruned_verified"] is True
    assert r41["metrics"]["hard_mean_dead_ratio"] < 0.10

