"""Automated verification suite for Wave 29 (H-303..H-312): Cross-Domain Grand
Unification Benchmark, Meta-Analysis & Reproducibility Audit.

Designed to execute strictly in < 2.0s with zero brittle wall-clock assertions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave29_grand_unification import (
    ALLOWED_VERDICTS,
    DEFAULT_OUTPUT_PATH,
    fit_exponential_ols,
    run_h303_cross_paradigm_live_benchmark,
    run_h304_exponential_wall_scaling_laws,
    run_h305_field_characteristic_atlas,
    run_h306_structure_exploitation_atlas,
    run_h307_double_hierarchy_monotonicity,
    run_h308_quantum_separation_atlas,
    run_h309_epistemic_calibration_audit,
    run_h310_lean_tcb_audit,
    run_h311_witness_reproducibility_battery,
    run_h312_open_frontier_roadmap,
    verify_exact_int_tensor_scheme,
    verify_exact_laurent_witness,
    verify_grenet_7x7_symbolic_det,
    verify_maj5_b2_circuit,
)


def _load_wave29() -> dict:
    assert DEFAULT_OUTPUT_PATH.exists(), f"Missing {DEFAULT_OUTPUT_PATH}"
    return json.loads(DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8"))


def _get_hyp(data: dict, hid: str) -> dict:
    for h in data["hypotheses"]:
        if h["id"] == hid:
            return h
    raise KeyError(hid)


# ---------------------------------------------------------------------------
# 1. Artifact Schema & Zero-NaN Integrity
# ---------------------------------------------------------------------------


def test_wave29_json_schema_and_completeness() -> None:
    data = _load_wave29()
    assert data["wave"] == 29
    assert data["campaign"] == "campaign_200"
    assert data["hypothesis_range"] == "H-303..H-312"
    assert data["hypotheses_count"] == 10
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(303, 313)]
    for h in data["hypotheses"]:
        assert h["status"] in ALLOWED_VERDICTS
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) > 0
        assert isinstance(h["verdict_explanation"], str) and len(h["verdict_explanation"]) > 10

    # Ensure no NaN/Inf leaked anywhere into JSON
    raw_txt = DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8")
    assert "NaN" not in raw_txt and "Infinity" not in raw_txt


# ---------------------------------------------------------------------------
# 2. Pure Mathematical Helper Unit Tests (Including Negative Tamper Checks)
# ---------------------------------------------------------------------------


def test_ols_exponential_fit_exact() -> None:
    xs = [2, 4, 6, 8, 10]
    ys = [3.0 * (2.5 ** x) for x in xs]
    fit = fit_exponential_ols(xs, ys)
    assert math.isclose(fit["base_c"], 2.5, rel_tol=1e-5)
    assert math.isclose(fit["r_squared"], 1.0, abs_tol=1e-6)
    assert math.isclose(fit["gamma_bits_per_unit"], math.log2(2.5), rel_tol=1e-5)


def test_exact_tensor_and_laurent_verifiers_catch_tampering() -> None:
    # 1x1x1 identity tensor
    t = np.array([[[1]]], dtype=np.int64)
    ok = verify_exact_int_tensor_scheme([[1]], [[1]], [[1]], t, scale=1)
    assert ok["exact_match"] is True
    bad = verify_exact_int_tensor_scheme([[1]], [[1]], [[-1]], t, scale=1)
    assert bad["exact_match"] is False and bad["max_abs_err"] == 2

    # Laurent witness with nonzero eps^-1 pole must be rejected
    bad_lw = {
        "U_poly": {"0": [[1]]},
        "V_poly": {"0": [[1]]},
        "W_poly": {"-1": [[1]], "0": [[1]]},
    }
    res_lw = verify_exact_laurent_witness(bad_lw, t)
    assert res_lw["all_negative_degrees_vanish"] is False
    assert res_lw["exact_match"] is False


def test_grenet_and_maj5_verifiers_catch_tampering() -> None:
    # Tampered 7x7 Grenet matrix (zeroing a row gives det=0 != Perm_3)
    zero_mat = [["0"] * 7 for _ in range(7)]
    res_g = verify_grenet_7x7_symbolic_det(zero_mat)
    assert res_g["exact_match_perm3"] is False

    # Wrong 1-gate circuit cannot compute MAJ_5
    bad_circ = [{"wire": 5, "op": "XOR", "in1": 0, "in2": 1}]
    res_c = verify_maj5_b2_circuit(bad_circ)
    assert res_c["exact_match"] is False and res_c["inputs_matched"] < 32


# ---------------------------------------------------------------------------
# 3. Live & Audited Verification of All 10 Hypotheses (H-303..H-312)
# ---------------------------------------------------------------------------


def test_h303_cross_paradigm_live_parity() -> None:
    res = run_h303_cross_paradigm_live_benchmark()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["paradigms_benchmarked"] == 7
    assert m["shared_instances_exact_parity"] == m["shared_instances_total"]
    assert m["sat_witnesses_verified"] == m["sat_witnesses_total"] > 0
    assert m["sharp_sat_count_matches"] == len(m["random_3sat_rows"])
    for row in m["tseitin_rows"]:
        assert row["c_cdcl_xor_conflicts"] == 0
        assert row["pc_gf2_degree"] == 1
        assert row["pc_gf2_verified"] is True
        assert row["all_3_paradigms_unsat_verified"] is True
    assert m["php5_comparison"]["all_3_paradigms_unsat_verified"] is True
    assert m["php5_comparison"]["veripb_inference_steps"] == 43


def test_h304_five_exponential_walls() -> None:
    res = run_h304_exponential_wall_scaling_laws()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["domains_audited"] == 5
    assert m["all_strictly_exponential_r2_ge_090"] is True
    assert m["min_r_squared"] > 0.95
    assert m["min_base_c"] > 1.03


def test_h305_ten_field_characteristic_separations() -> None:
    res = run_h305_field_characteristic_atlas()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["total_phenomena"] == 10
    assert m["verified_phenomena"] == 10
    assert m["consistency_rate"] == 1.0


def test_h306_eight_structure_leverage_domains() -> None:
    res = run_h306_structure_exploitation_atlas()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["domains_audited"] == 8
    assert m["all_verified"] is True
    assert m["all_multiplier_ge_4x"] is True


def test_h307_double_hierarchy_monotonicity() -> None:
    res = run_h307_double_hierarchy_monotonicity()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["convex_monotonicity_inversions"] == 0
    assert m["laurent_k5_sos4_625_to_sos6_600_verified"] is True
    assert m["proof_h237_cells_verified"] == 30
    assert m["proof_h237_tree_ge_dag_all_6"] is True
    assert all(m["proof_h237_separations"].values())


def test_h308_quantum_separation_atlas() -> None:
    res = run_h308_quantum_separation_atlas()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["all_unitary_lt_1e12"] is True
    assert m["max_unitarity_err"] < 1e-12
    assert m["structured_speedups"]["bernstein_vazirani"]["exact_100pct"] is True
    assert m["structured_speedups"]["simon_period_finding"]["monotonically_diverges"] is True
    assert m["unstructured_limits"]["adiabatic_lanczos_roland_cerf"]["still_exponential_despite_roland_cerf"] is True


def test_h309_epistemic_calibration_audit() -> None:
    res = run_h309_epistemic_calibration_audit()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["unique_ids"] is True
    assert m["contiguous_ids"] is True
    assert m["all_valid_verdict_labels"] is True
    assert m["total_hypotheses_audited"] >= 292
    assert 0.20 <= m["epistemic_friction_rate"] <= 0.60
    assert sum(v["total"] for v in m["by_research_arc"].values()) == m["total_hypotheses_audited"]
    assert sum(v["total"] for v in m["by_campaign"].values()) == m["total_hypotheses_audited"]


def test_h310_lean_tcb_hygiene_and_saved_kernel_audit() -> None:
    # Fast live static scan across all 15 Lean modules (< 0.1s)
    res_static = run_h310_lean_tcb_audit(run_live_audit_lean=False)
    ms = res_static["metrics"]
    assert res_static["status"] == "confirmed"
    assert ms["modules_scanned"] >= 15
    assert ms["exported_theorems_total"] >= 160
    assert ms["basic_lean_sha256_matches_frozen"] is True
    assert ms["auto_implicit_disabled"] is True
    assert ms["tcb_errors_count"] == 0

    # Verify saved Wave 29 JSON also recorded the live `lake env lean PnpLab/Audit.lean` run
    saved_h310 = _get_hyp(_load_wave29(), "H-310")["metrics"]
    assert saved_h310["live_audit_lean_ran"] is True
    assert saved_h310["live_audited_theorems_count"] >= 140
    assert saved_h310["live_classical_choice_count"] == 0
    assert saved_h310["live_disallowed_axioms"] == []


def test_h311_twelve_flagship_witnesses_live_reverified() -> None:
    res = run_h311_witness_reproducibility_battery()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["total_witnesses"] == 12
    assert m["verified_witnesses"] == 12
    assert m["all_12_exact_verified"] is True
    for w in m["witnesses"]:
        assert w["verified"] is True, f"Witness failed: {w['witness']}"


def test_h312_open_frontier_roadmap() -> None:
    res = run_h312_open_frontier_roadmap()
    m = res["metrics"]
    assert res["status"] == "confirmed"
    assert m["frontiers_ranked"] == 10
    assert m["all_anchored_to_saved_jsons"] is True
    ranks = [f["rank"] for f in m["frontiers"]]
    assert ranks == list(range(1, 11))
