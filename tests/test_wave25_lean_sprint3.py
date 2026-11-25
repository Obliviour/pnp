"""Fast (< 2.0s) verification tests for Wave 25 (Arc E — Lean 4.14.0 Sprint #3, H-263..H-272).

Validates (without invoking `lake env lean`):
  1. `lean/PnpLab/Campaign2Part3.lean` passes `agent_gate.scan_lean_source` with zero
     forbidden TCB constructs, zero stray `#print axioms`, and declares all 19 exported
     non-private theorems.
  2. Exact verbatim source cross-verification of Lean encodings against `wave_21.json` and
     `wave_23.json`:
     - H-263: Grenet 7x7 `{0, 1, x_ij}` matrix (18 nonzeros, 0 minus signs) + 50x Laplace det = Perm_3
     - H-264: UT4 x UT4 rank-19 unit-{-1,0,+1} scheme (`nnz = 72`) + 50x exact-Z trials
     - H-265 & H-266: Zero-float integer Laurent border witnesses (`W_3` rank 2, Bini 2x2 corner
       rank 5, Schonhage `<2,1,3> (+) <1,2,1>` rank 7) + 50x exact pole-vanishing & eps^0 trials
     - H-267: Sym2 rank-5 (`2*T`) and Complex `<2,2,2>_C` over `F_5` rank-14 verbatim matches + 50x trials
     - H-268: Fischer 4-cube Waring (`24 xyz`) and Glynn 4-term `Perm_3` 50x integer trials
     - H-269: MAJ_5 9-gate `B_2` circuit (6 XOR + 2 OR + 1 AND) verbatim match + exhaustive 32/32 check
     - H-270..H-272: DRAT (`RUP` + `RAT`), `VeriPB` saturation/division, LFKN Sum-Check (`n=0..5`),
       and `NP` search-to-decision self-reducibility sanity checks.
  3. `data/campaign_200/wave_25.json` matches `Campaign2Part3.lean`'s exact SHA-256,
     contains all 10 hypotheses `H-263`..`H-272` confirmed, and certifies all 19 exported
     theorems depend strictly on `{propext, Quot.sound}` (ZERO `Classical.choice`, ZERO `sorry`).
"""

from __future__ import annotations

import hashlib
import json
import re

from pnp_lab.case_studies.algebraic.wave25_lean_sprint3 import (
    CAMPAIGN2_PART3_LEAN_FILE,
    CONSTRUCTIVE_ALLOWED_AXIOMS,
    EXPORTED_THEOREMS,
    WAVE_21_JSON,
    WAVE_23_JSON,
    WAVE_25_JSON,
    scan_tcb_hygiene,
    verify_drat_veripb_sumcheck_py,
    verify_fischer_and_glynn_py,
    verify_laurent_border_witnesses_py,
    verify_lean_complex_f5_matches_wave21,
    verify_lean_grenet7_matches_wave23,
    verify_lean_maj5_matches_wave23,
    verify_lean_sym2_matches_wave21,
    verify_lean_ut4_matches_wave21,
)


def test_campaign2_part3_tcb_hygiene_and_exports() -> None:
    assert CAMPAIGN2_PART3_LEAN_FILE.exists()
    source = CAMPAIGN2_PART3_LEAN_FILE.read_text(encoding="utf-8")

    # Zero forbidden TCB patterns (sorry, sorryAx, admit, native_decide, axiom, unsafe, autoImplicit true, ...)
    assert scan_tcb_hygiene(source) == []

    # File itself must stay clean without embedded `#print axioms`
    assert "#print axioms" not in source

    # Every one of the 19 exported theorems must be declared as a non-private theorem
    for _, full_name in EXPORTED_THEOREMS:
        short_name = full_name.split(".", 1)[1]
        assert re.search(rf"(?m)^theorem {re.escape(short_name)}\b", source), (
            f"Missing exported theorem declaration `{short_name}` in Campaign2Part3.lean"
        )


def test_lean_encodings_match_wave21_and_wave23_ground_truth() -> None:
    source = CAMPAIGN2_PART3_LEAN_FILE.read_text(encoding="utf-8")
    w21 = json.loads(WAVE_21_JSON.read_text(encoding="utf-8"))
    w23 = json.loads(WAVE_23_JSON.read_text(encoding="utf-8"))
    by21 = {h["id"]: h["metrics"] for h in w21["hypotheses"]}
    by23 = {h["id"]: h["metrics"] for h in w23["hypotheses"]}

    # H-263: Grenet 7x7 Perm_3
    c263 = verify_lean_grenet7_matches_wave23(source, by23["H-246"], trials=50)
    assert c263["matrix_dim"] == 7
    assert c263["nonzero_entries"] == 18
    assert c263["zero_minus_signs"] is True

    # H-264: UT4 rank-19 (nnz=72)
    c264 = verify_lean_ut4_matches_wave21(
        source, by21["H-225"]["champion_exact_Z_scheme"], trials=50
    )
    assert c264["rank"] == 19
    assert c264["nnz"] == 72

    # H-265 & H-266: Zero-float Laurent border witnesses (W_3, Bini, Schonhage)
    c265_266 = verify_laurent_border_witnesses_py(
        source,
        by21["H-226"]["w3_state"]["laurent_witness"],
        by21["H-226"]["bini_2x2_corner_a12_zero"]["laurent_witness"],
        by21["H-227"]["schonhage_213_plus_121"]["laurent_witness"],
        trials=50,
    )
    assert c265_266["w3_border_rank"] == 2
    assert c265_266["bini_border_rank"] == 5
    assert c265_266["schonhage_border_rank"] == 7
    assert c265_266["all_negative_eps_poles_zero"] is True

    # H-267: Sym2 rank-5 & Complex 2x2 F_5 rank-14
    c267_sym2 = verify_lean_sym2_matches_wave21(
        source, by21["H-228"]["sym2_x_sym2"]["champion_exact_Q_scheme"], trials=50
    )
    assert c267_sym2["rank"] == 5
    assert c267_sym2["w_denominator"] == 2

    c267_f5 = verify_lean_complex_f5_matches_wave21(
        source, by21["H-229"]["champion_F5_rank14_splitting_scheme"], trials=50
    )
    assert c267_f5["rank"] == 14
    assert c267_f5["modulus"] == 5

    # H-269: MAJ_5 9-gate B_2 circuit
    c269 = verify_lean_maj5_matches_wave23(
        source, by23["H-252"]["n5_MAJ5"]["b2_9gate_circuit"]
    )
    assert c269["gate_count"] == 9
    assert c269["op_counts"] == {"XOR": 6, "OR": 2, "AND": 1}
    assert c269["exhaustive_32_of_32_verified"] is True


def test_algebraic_drat_veripb_sumcheck_python_sanity() -> None:
    assert verify_fischer_and_glynn_py(trials=50)
    res = verify_drat_veripb_sumcheck_py()
    assert res["drat_rup_rat_sanity_verified"] is True
    assert res["veripb_sat_div_sanity_verified"] is True
    assert res["sumcheck_and_np_self_red_verified"] is True


def test_wave25_json_schema_axioms_and_sha256() -> None:
    assert WAVE_25_JSON.exists()
    data = json.loads(WAVE_25_JSON.read_text(encoding="utf-8"))

    assert data["wave"] == "wave_25"
    assert data["campaign"] == "campaign_200"
    assert data["hypothesis_range"] == "H-263..H-272"
    assert data["hypotheses_count"] == 10
    assert data["verdict_counts"] == {"confirmed": 10}
    assert data["tcb_scan_errors"] == []
    assert data["full_compile_zero_warnings"] is True
    assert data["all_theorems_constructive_zero_choice"] is True
    assert data["all_python_lean_cross_verified"] is True

    # Verify Campaign2Part3.lean SHA-256 matches the compiled artifact recorded in wave_25.json
    actual_sha = hashlib.sha256(CAMPAIGN2_PART3_LEAN_FILE.read_bytes()).hexdigest()
    assert data["lean_file_sha256"] == actual_sha

    # Verify all 10 hypothesis IDs H-263..H-272 exist and are confirmed
    expected_ids = [f"H-{i}" for i in range(263, 273)]
    assert [h["id"] for h in data["hypotheses"]] == expected_ids
    assert all(h["status"] == "confirmed" for h in data["hypotheses"])

    # Verify all 19 exported theorems passed `#print axioms` with ZERO Classical.choice
    audit = data["axiom_audit"]
    assert audit["audited_count"] == len(EXPORTED_THEOREMS) == 19
    assert audit["missing_theorems"] == []
    assert audit["disallowed_axioms"] == {}
    assert audit["zero_classical_choice"] is True
    assert audit["all_purely_constructive"] is True
    for _, thm in EXPORTED_THEOREMS:
        assert thm in audit["axioms_by_theorem"]
        axs = set(audit["axioms_by_theorem"][thm])
        assert axs.issubset(CONSTRUCTIVE_ALLOWED_AXIOMS), (
            f"{thm} used disallowed axioms: {axs}"
        )
    assert audit["axioms_by_theorem"]["PnpLab.maj5_b2_9gate_correct"] == []
