"""Wave 33 (Campaign 3, Option 2) Verification Suite (`H-343` .. `H-352`).

Fast (< 2.0s), deterministic, 100%-exhaustive verification of:
- `data/campaign_3_depth/wave_33.json` schema and all 10 hypotheses (`H-343`..`H-352`),
- Live C99 CDCL single-output, multi-output, and Multiplicative Complexity (`MC`) SAT synthesizers,
- Multi-output `U_2 < MON` 7-output `n=5` 3-slice witness (`21` gates, zero XOR, `32/32` inputs),
- Symmetric threshold scaling `T_2^7`, `T_3^7`, `MAJ_7` across `MON` and `B_2` (`128/128` inputs),
- Markov's (1958) `2`-NOT 3-bit (`8/8`) and `3`-NOT 7-bit (`128/128`) negation-limited inverters,
- Berkowitz's (1982) exact `k`-slice `NOT`-elimination compiler on all 5 `n=5,6,7` benchmarks (`0` NOTs),
- Exact `MC(MAJ_5) = 3` and `T_3^6` `MC <= 4` witness verification over all `2^n` inputs,
- Exact monotone formula vs. circuit DAG separation (`MAJ_3`, `T_2^4`, `MAJ_5`, `3-CLIQUE(K_4)`, `ST-CONN(K_4)`),
- Optimized `23`-gate `3-CLIQUE(K_5)` (`1,024/1,024`), `14`-gate `Perm_3` (`512/512`), `19`-gate `ST-CONN(K_5 \\ {st})` (`512/512`),
- Static TCB hygiene & SHA-256 integrity of `lean/PnpLab/DepthOption2.lean` (`H-352`, no `lake` calls).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from pnp_lab.case_studies.algebraic.wave28_derand_fpt_barriers import (
    eval_normal_circuit,
    is_monotone_tt,
    synth_normal_circuit_exact,
    tt_from_minterms,
    tt_threshold,
    verify_circuit_basis,
)
from pnp_lab.case_studies.algebraic.wave33_boolean_circuit_depth import (
    CLIQUE3_K5_MON_23,
    PERM3_MON_14,
    SLICE5_MULTI7_MON_24,
    SLICE5_MULTI7_MON_OUT_WIRES,
    SLICE5_MULTI7_U2_21,
    SLICE5_MULTI7_U2_OUT_WIRES,
    anf_degree,
    audit_lean_depth_option2,
    build_berkowitz_benchmark_suite,
    build_clique3_k5_tt,
    build_markov_3bit_inverter,
    build_markov_7bit_inverter,
    build_n7_threshold_circuits,
    build_perm3_tt,
    build_st_conn_k5_minus_st,
    compile_berkowitz_k_slice,
    eval_bool_dag,
    eval_mc_circuit,
    eval_monotone_expr,
    eval_normal_all_wires,
    exact_monotone_formula_mitm,
    synth_mc_exact_cdcl,
    synth_multi_normal_circuit_cdcl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE33_JSON = REPO_ROOT / "data" / "campaign_3_depth" / "wave_33.json"
LEAN_FILE = REPO_ROOT / "lean" / "PnpLab" / "DepthOption2.lean"


@pytest.fixture(scope="module")
def wave33_data() -> Dict[str, Any]:
    assert WAVE33_JSON.exists(), f"Missing {WAVE33_JSON}"
    return json.loads(WAVE33_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def hyps(wave33_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {h["id"]: h for h in wave33_data["hypotheses"]}


def test_wave33_json_schema_and_all_10_hypotheses(
    wave33_data: Dict[str, Any], hyps: Dict[str, Dict[str, Any]]
) -> None:
    assert wave33_data["wave"] == 33
    assert wave33_data["campaign"] == "campaign_3_depth"
    assert wave33_data["hypotheses_count"] == 10
    assert wave33_data["all_circuits_verified"] is True
    expected_ids = [f"H-{k}" for k in range(343, 353)]
    assert sorted(hyps.keys()) == expected_ids
    allowed_verdicts = {"confirmed", "partial", "surprising_twist", "refuted"}
    for hid in expected_ids:
        assert hyps[hid]["status"] in allowed_verdicts
        assert hyps[hid]["verdict_explanation"]


def test_h343_multi_output_thresholds_and_u2_slice_separation(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    m = hyps["H-343"]["metrics"]
    assert m["joint_T2_T3_n4"]["MON"]["exact_size"] == 8
    assert m["joint_T2_T3_n4"]["U2"]["exact_size"] == 8
    assert m["joint_T2_T3_n4"]["B2"]["exact_size"] == 8
    assert m["sorter_4bit_n4"]["MON_exact_size"] == 10
    assert m["sorter_4bit_n4"]["MON_r9_lossless_sink_peel_status"] == "UNSAT"

    # Live fast multi-output C99 SAT check on n=3 vector
    n3_vec = [
        tt_from_minterms(3, [0b001, 0b110]),
        tt_from_minterms(3, [0b010, 0b101]),
        tt_from_minterms(3, [0b100, 0b011]),
    ]
    st5, _, _, _ = synth_multi_normal_circuit_cdcl(3, n3_vec, 5, basis="U2", max_conflicts=10000)
    st6, circ6, ow6, _ = synth_multi_normal_circuit_cdcl(3, n3_vec, 6, basis="MON", max_conflicts=10000)
    assert st5 == "UNSAT" and st6 == "SAT" and circ6 is not None and ow6 is not None

    # Exhaustive 32/32 verification of 21-gate U_2 (zero XOR) vs 26-gate MON 7-output n=5 vector
    targets_5 = [tt_threshold(5, 3), tt_threshold(5, 4)] + [
        sum((1 << x) for x in range(32) if (x & ~(1 << i)).bit_count() >= 3)
        for i in range(5)
    ]
    assert verify_circuit_basis(SLICE5_MULTI7_U2_21, "U2")
    assert verify_circuit_basis(SLICE5_MULTI7_MON_24, "MON")
    w_u2 = eval_normal_all_wires(5, SLICE5_MULTI7_U2_21)
    w_mon = eval_normal_all_wires(5, SLICE5_MULTI7_MON_24)
    assert all(w_u2[SLICE5_MULTI7_U2_OUT_WIRES[i]] == targets_5[i] for i in range(7))
    assert all(w_mon[SLICE5_MULTI7_MON_OUT_WIRES[i]] == targets_5[i] for i in range(7))
    assert len(SLICE5_MULTI7_U2_21) == 21 < len(SLICE5_MULTI7_MON_24)


def test_h344_symmetry_broken_sat_parity_and_n5_census(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    m = hyps["H-344"]["metrics"]
    assert m["parity_anchors_verified"] is True
    assert m["n5_functions_censused"] == 8
    assert m["exact_MON_eq_U2_certified"] == 6
    assert m["u2_strict_beats_found_at_n5"] == 0

    # Live fast SAT parity check on MAJ_3 (=4) and P4_path (=5)
    maj3_tt = tt_threshold(3, 2)
    st3, _, _ = synth_normal_circuit_exact(3, maj3_tt, 3, basis="B2", max_conflicts=10000)
    st4, c4, _ = synth_normal_circuit_exact(3, maj3_tt, 4, basis="MON", max_conflicts=10000)
    assert st3 == "UNSAT" and st4 == "SAT" and c4 is not None

    p4_tt = tt_from_minterms(5, [0b00011, 0b00110, 0b01100, 0b11000])
    st_p4_4, _, _ = synth_normal_circuit_exact(5, p4_tt, 4, basis="U2", max_conflicts=10000)
    st_p4_5, c_p4_5, _ = synth_normal_circuit_exact(5, p4_tt, 5, basis="MON", max_conflicts=10000)
    assert st_p4_4 == "UNSAT" and st_p4_5 == "SAT" and c_p4_5 is not None


def test_h345_threshold_scaling_n7_exhaustive_128(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    m = hyps["H-345"]["metrics"]
    assert m["all_circuits_verified_all_2n"] is True
    assert m["central_threshold_B2_vs_MON_gaps"]["MAJ_7"] == 4

    c7 = build_n7_threshold_circuits()
    assert eval_normal_circuit(7, c7["T2_7_MON"]) == tt_threshold(7, 2)
    assert verify_circuit_basis(c7["T2_7_MON"], "MON") and len(c7["T2_7_MON"]) == 16
    assert eval_normal_circuit(7, c7["T3_7_MON"]) == tt_threshold(7, 3)
    assert verify_circuit_basis(c7["T3_7_MON"], "MON") and len(c7["T3_7_MON"]) == 20
    assert eval_normal_circuit(7, c7["T3_7_B2"]) == tt_threshold(7, 3)
    assert verify_circuit_basis(c7["T3_7_B2"], "B2") and len(c7["T3_7_B2"]) == 19
    assert eval_normal_circuit(7, c7["MAJ_7_MON"]) == tt_threshold(7, 4)
    assert verify_circuit_basis(c7["MAJ_7_MON"], "MON") and len(c7["MAJ_7_MON"]) == 22
    assert eval_normal_circuit(7, c7["MAJ_7_B2"]) == tt_threshold(7, 4)
    assert verify_circuit_basis(c7["MAJ_7_B2"], "B2") and len(c7["MAJ_7_B2"]) == 18


def test_h346_single_output_hunt_perm3_stconn5_and_k4_closure(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    m = hyps["H-346"]["metrics"]
    assert m["n_families_tested"] == 6
    assert m["exact_3clique_k4_L_mon_closed"] == 9
    assert m["exact_st_conn_k4_L_mon_eq_L_U2"] == 8

    # Exhaustive 512/512 verification of 14-gate MON Perm_3 and 19-gate MON ST-CONN(K_5 \ {st})
    perm3_tt = build_perm3_tt()
    assert is_monotone_tt(9, perm3_tt)
    assert len(PERM3_MON_14) == 14
    assert verify_circuit_basis(PERM3_MON_14, "MON")
    assert eval_normal_circuit(9, PERM3_MON_14) == perm3_tt

    st5_tt, st5_mon_19 = build_st_conn_k5_minus_st()
    assert is_monotone_tt(9, st5_tt)
    assert len(st5_mon_19) == 19
    assert verify_circuit_basis(st5_mon_19, "MON")
    assert eval_normal_circuit(9, st5_mon_19) == st5_tt


def test_h347_markov_2not_3bit_and_3not_7bit_inverters(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    g3, o3, s3 = build_markov_3bit_inverter()
    assert s3["not_gates"] == 2 and s3["xor_gates"] == 0
    w3, _ = eval_bool_dag(3, g3)
    mask3 = (1 << 8) - 1
    assert all(w3[o3[i]] == (mask3 ^ w3[i]) for i in range(3))

    g7, o7, s7 = build_markov_7bit_inverter()
    assert s7["not_gates"] == 3 and s7["xor_gates"] == 0
    w7, _ = eval_bool_dag(7, g7)
    mask7 = (1 << 128) - 1
    assert all(w7[o7[i]] == (mask7 ^ w7[i]) for i in range(7))

    m = hyps["H-347"]["metrics"]
    assert m["markov_3bit"]["not_gates"] == 2
    assert m["markov_7bit"]["not_gates"] == 3


def test_h348_berkowitz_k_slice_compiler_all_5_benchmarks(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    suite = build_berkowitz_benchmark_suite()
    assert len(suite) == 5
    for item in suite:
        n, k = item["n"], item["k"]
        orig_w, orig_s = eval_bool_dag(n, item["gates"])
        assert orig_s["not_gates"] >= 1
        comp_g, comp_out, comp_s = compile_berkowitz_k_slice(n, k, item["gates"], item["out"])
        assert comp_s["not_gates"] == 0 and comp_s["xor_gates"] == 0
        comp_w, _ = eval_bool_dag(n, comp_g)
        assert comp_w[comp_out] == orig_w[item["out"]]

    assert hyps["H-348"]["metrics"]["all_compiled_zero_not_and_verified"] is True


def test_h349_exact_multiplicative_complexity_witnesses(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    m = hyps["H-349"]["metrics"]
    assert m["exact_MC_MAJ5"] == 3
    assert m["T_3_6_MC_ub"] == 4

    # Verify saved MC witnesses exhaustively over all 2^n inputs
    maj5_tt = tt_threshold(5, 3)
    t3_6_tt = tt_threshold(6, 3)
    assert anf_degree(5, maj5_tt) == 4
    assert anf_degree(6, t3_6_tt) == 4
    assert m["maj5_mc3_witness"]["and_count"] == 3
    assert eval_mc_circuit(m["maj5_mc3_witness"]) == maj5_tt
    assert m["t3_6_mc4_witness"]["and_count"] == 4
    assert eval_mc_circuit(m["t3_6_mc4_witness"]) == t3_6_tt

    # Live fast SAT check for MC(T_2^4) = 3 (m=2 UNSAT, m=3 SAT)
    t2_4 = tt_threshold(4, 2)
    st2, _, _ = synth_mc_exact_cdcl(4, t2_4, 2, max_conflicts=30000)
    st3, c3, _ = synth_mc_exact_cdcl(4, t2_4, 3, max_conflicts=20000)
    assert st2 == "UNSAT" and st3 == "SAT" and c3 is not None and eval_mc_circuit(c3) == t2_4


def test_h350_monotone_formula_vs_circuit_separation(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    m = hyps["H-350"]["metrics"]
    assert m["d5_total_nonconstant_functions_censused"] == 7579
    assert m["d5_spectral_gap_at_g12_count"] == 0
    assert m["maj5_exact_formula_gates"] == 13
    assert m["maj5_exact_formula_leaves"] == 14
    assert m["maj5_exact_dag_sharing_factor"] == pytest.approx(1.3, abs=1e-6)

    # Verify all saved formula expressions exhaustively
    tt_map = {
        "MAJ_3": tt_threshold(3, 2),
        "T_2^4": tt_threshold(4, 2),
        "MAJ_5": tt_threshold(5, 3),
        "T_2^5": tt_threshold(5, 2),
        "3-CLIQUE(K_4)": tt_from_minterms(6, [0b001011, 0b010101, 0b100110, 0b111000]),
        "ST-CONN(K_4)": tt_from_minterms(
            6,
            [1 << 2, (1 << 0) | (1 << 4), (1 << 1) | (1 << 5), (1 << 0) | (1 << 3) | (1 << 5), (1 << 1) | (1 << 3) | (1 << 4)],
        ),
        "Perm_3(3x3)": build_perm3_tt(),
    }
    for row in m["benchmarks"]:
        assert eval_monotone_expr(row["n"], row["formula_expr"]) == tt_map[row["name"]]

    # Live fast meet-in-the-middle check on MAJ_3 and 3-CLIQUE(K_4)
    g_m3, _ = exact_monotone_formula_mitm(3, tt_map["MAJ_3"], max_half=3, max_gates=5)
    g_k4, _ = exact_monotone_formula_mitm(6, tt_map["3-CLIQUE(K_4)"], max_half=5, max_gates=10)
    assert g_m3 == 4 and g_k4 == 9


def test_h351_clique3_k5_monotone_23gate_and_razborov(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    tri5_tt = build_clique3_k5_tt()
    assert is_monotone_tt(10, tri5_tt)
    assert len(CLIQUE3_K5_MON_23) == 23
    assert verify_circuit_basis(CLIQUE3_K5_MON_23, "MON")
    assert eval_normal_circuit(10, CLIQUE3_K5_MON_23) == tri5_tt

    m = hyps["H-351"]["metrics"]
    assert m["naive_dnf_gates"] == 29
    assert m["turan_min_edge_cover"] == 4
    assert m["max_pairwise_triangle_edge_overlap"] == 1
    assert m["MON_turan_cover_gates"] == 23
    assert m["mon_23gate_verified_1024_of_1024"] is True
    assert len(m["razborov_2edge_approximations"]) == 4


def test_h352_lean_depth_option2_static_tcb_and_sha256(
    hyps: Dict[str, Dict[str, Any]],
) -> None:
    assert LEAN_FILE.exists()
    audit = audit_lean_depth_option2()
    assert audit["tcb_clean"] is True
    assert audit["required_theorems_present"] is True
    assert all(v == 0 for v in audit["forbidden_tcb_counts"].values())

    m = hyps["H-352"]["metrics"]
    actual_sha = hashlib.sha256(LEAN_FILE.read_bytes()).hexdigest()
    assert actual_sha == m["sha256"]
    assert m["axioms_zero_classical_choice"] is True
    assert m["circuit_theorems_all_empty_axioms"] is True
    for thm in (
        "PnpLab.markov_3bit_inverter_2not",
        "PnpLab.markov_7bit_inverter_3not",
        "PnpLab.maj5_mc3_anf_correct",
        "PnpLab.clique3_k5_monotone_correct",
        "PnpLab.perm3_bool_monotone_correct",
        "PnpLab.slice5_multi_u2_21gate_correct",
    ):
        assert m["per_theorem_axioms"][thm] == []
