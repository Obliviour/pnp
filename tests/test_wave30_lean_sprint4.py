"""Fast (< 2.0s) verification tests for Wave 30 (Arc E — Lean 4.14.0 Sprint #4 GRAND FINALE, H-313..H-322).

Validates (without invoking `lake env lean`):
  1. `lean/PnpLab/Campaign2Part4.lean` passes `agent_gate.scan_lean_source` with zero
     forbidden TCB constructs, zero stray `#print axioms`, and declares all 20 exported
     non-private theorems.
  2. Exact verbatim source cross-verification of Lean encodings against `wave_26.json` and
     `c_cdcl.c` + backward-BFS trimmed Resolution proofs:
     - H-313: Schonhage `<4,1,4> (+) <1,9,1>` border-17 Laurent witness (`17 < 25`, `tau = 2.5480`)
     - H-314: UT5 x UT5 rank-32 unit-`{-1, 0, +1}` scheme (`nnz = 161`, 35 -> 32 muls)
     - H-315: `Perm_3` 16-cube `{±1}` Waring identity (`96 * Perm_3`) & 5-mul `2x2` squaring
     - H-316: Winograd CRT cyclic convolutions `C_3` (4 muls, denom 3) & `C_4` (5 muls, denom 4)
     - H-317..H-321: `Skew_n` trace evenness, LLL unimodularity, Blelloch carry 64/64 associativity,
       BLR completeness & `Bent_4` 120/256 rejection, QBF2 & MaxSAT core UB, BGS pigeonhole & Max-Cut
     - H-322: 16D Cayley-Dickson Sedenion zero-divisor `(e_3 + e_10)*(e_6 - e_15) = 0`,
       `Tseitin(K_4)` UNSAT (32 steps), and `Bit-PHP(2)` UNSAT (137 steps across 6 chunks).
  3. `data/campaign_200/wave_30.json` matches `Campaign2Part4.lean`'s exact SHA-256,
     contains all 10 hypotheses `H-313`..`H-322` confirmed, and certifies all 20 exported
     theorems depend strictly on `{propext, Quot.sound}` (ZERO `Classical.choice`, ZERO `sorry`).
"""

from __future__ import annotations

import hashlib
import json
import re

from pnp_lab.case_studies.algebraic.wave30_lean_sprint4 import (
    CAMPAIGN2_PART4_LEAN_FILE,
    CONSTRUCTIVE_ALLOWED_AXIOMS,
    EXPORTED_THEOREMS,
    WAVE_26_JSON,
    WAVE_30_JSON,
    scan_tcb_hygiene,
    verify_h317_to_h321_python_sanity,
    verify_h322_sedenion_and_unsat_traces,
    verify_lean_schonhage414_matches_wave26,
    verify_lean_ut5_matches_wave26,
    verify_lean_waring16_and_sq5_matches_wave26,
    verify_lean_winograd_matches_wave26,
)


def test_campaign2_part4_tcb_hygiene_and_exports() -> None:
    assert CAMPAIGN2_PART4_LEAN_FILE.exists()
    source = CAMPAIGN2_PART4_LEAN_FILE.read_text(encoding="utf-8")

    # Zero forbidden TCB patterns (sorry, sorryAx, admit, native_decide, axiom, unsafe, autoImplicit true, ...)
    assert scan_tcb_hygiene(source) == []

    # File itself must stay clean without embedded `#print axioms`
    assert "#print axioms" not in source

    # Every one of the 20 exported theorems must be declared as a non-private theorem
    for _, full_name in EXPORTED_THEOREMS:
        short_name = full_name.split(".", 1)[1]
        assert re.search(rf"(?m)^theorem {re.escape(short_name)}\b", source), (
            f"Missing exported theorem declaration `{short_name}` in Campaign2Part4.lean"
        )


def test_lean_encodings_match_wave26_and_ccdcl_ground_truth() -> None:
    source = CAMPAIGN2_PART4_LEAN_FILE.read_text(encoding="utf-8")
    w26 = json.loads(WAVE_26_JSON.read_text(encoding="utf-8"))
    by26 = {h["id"]: h["metrics"] for h in w26["hypotheses"]}

    # H-313: Schonhage <4,1,4> (+) <1,9,1> border-17
    c313 = verify_lean_schonhage414_matches_wave26(
        source, by26["H-278"]["schonhage_414_plus_191"], trials=50
    )
    assert c313["border_rank"] == 17
    assert c313["savings"] == 8
    assert c313["all_negative_eps_poles_zero"] is True

    # H-314: UT5 x UT5 rank-32 (nnz = 161)
    c314 = verify_lean_ut5_matches_wave26(
        source, by26["H-273"]["champion_exact_Z_scheme"], trials=50
    )
    assert c314["rank"] == 32
    assert c314["nnz"] == 161
    assert c314["products_matched"] == 32
    assert c314["outputs_matched"] == 15

    # H-315: Perm_3 16-cube Waring & 2x2 Matrix Squaring (5 muls)
    c315 = verify_lean_waring16_and_sq5_matches_wave26(source, by26["H-277"], trials=50)
    assert c315["waring_num_cubes"] == 16
    assert c315["waring_scale"] == 96
    assert c315["mat2_sq_muls"] == 5

    # H-316: Winograd C_3 (4 muls) & C_4 (5 muls)
    c316 = verify_lean_winograd_matches_wave26(source, by26["H-281"]["per_n"], trials=50)
    assert c316["c3_rank"] == 4
    assert c316["c4_rank"] == 5

    # H-322: Sedenion zero-divisor + Tseitin(K_4) & Bit-PHP(2) traces
    c322 = verify_h322_sedenion_and_unsat_traces(source)
    assert c322["sedenion_zero_divisor_verified"] is True
    assert c322["tseitin_k4"]["trimmed_steps"] == 32
    assert c322["bit_php2"]["trimmed_steps"] == 137


def test_universal_theorems_h317_to_h321_python_sanity() -> None:
    res = verify_h317_to_h321_python_sanity()
    assert res["skew_n_trace_even_n1_to_8_verified"] is True
    assert res["lll_50x_unimodular_verified"] is True
    assert res["blelloch_carry_64_of_64_assoc"] is True
    assert res["bent4_blr_rejects"] == 120
    assert res["qbf2_and_maxsat_core_verified"] is True
    assert res["bgs_and_maxcut_avg_verified"] is True


def test_wave30_json_schema_axioms_and_sha256() -> None:
    assert WAVE_30_JSON.exists()
    data = json.loads(WAVE_30_JSON.read_text(encoding="utf-8"))

    assert data["wave"] == "wave_30"
    assert data["campaign"] == "campaign_200"
    assert data["hypothesis_range"] == "H-313..H-322"
    assert data["hypotheses_count"] == 10
    assert data["verdict_counts"] == {"confirmed": 10}
    assert data["tcb_scan_errors"] == []
    assert data["full_compile_zero_warnings"] is True
    assert data["all_theorems_constructive_zero_choice"] is True
    assert data["all_python_lean_cross_verified"] is True

    # Verify Campaign2Part4.lean SHA-256 matches the compiled artifact recorded in wave_30.json
    actual_sha = hashlib.sha256(CAMPAIGN2_PART4_LEAN_FILE.read_bytes()).hexdigest()
    assert data["lean_file_sha256"] == actual_sha

    # Verify all 10 hypothesis IDs H-313..H-322 exist and are confirmed
    expected_ids = [f"H-{i}" for i in range(313, 323)]
    assert [h["id"] for h in data["hypotheses"]] == expected_ids
    assert all(h["status"] == "confirmed" for h in data["hypotheses"])

    # Verify all 20 exported theorems passed `#print axioms` with ZERO Classical.choice
    audit = data["axiom_audit"]
    assert audit["audited_count"] == len(EXPORTED_THEOREMS) == 20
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

    # Zero-axiom pure kernel theorems
    for zero_ax_thm in (
        "PnpLab.blelloch_carry_assoc",
        "PnpLab.bent4_blr_reject_eq_120",
        "PnpLab.qbf2_counterexample_sound",
        "PnpLab.qbf2_strategy_sound",
        "PnpLab.sedenion_zero_divisor",
    ):
        assert audit["axioms_by_theorem"][zero_ax_thm] == []
