"""Fast (< 2.0s) verification tests for Wave 15 (Arc E — Lean 4.14.0 Sprint #1, H-163..H-172).

Validates (without invoking `lake env lean`):
  1. `lean/PnpLab/Campaign2Part1.lean` passes `agent_gate.scan_lean_source` with zero
     forbidden TCB constructs, zero stray `#print axioms`, and declares all 21 exported
     non-private theorems.
  2. All 4 bilinear schemes encoded in `Campaign2Part1.lean` (`quatFast8Unit`,
     `connected147Mul3`, `sym3Fast15`, `comm3Fast20`) match `data/campaign_200/wave_11.json`
     verbatim and pass 50x exact integer arithmetic checks over Z.
  3. Python cross-checks for Huang's `A_n^2 = n I` (`n = 0..5`) and Wave 13 `H-148`'s
     `MOD_3` vs `e_2` resonance (`219/256` at `n = 8`, `54/64 > 50/64` at `n = 6`).
  4. All 4 UNSAT CNFs + reverse-indexed traces (`ramseyK6`, `vdw339`, `mutilated4`, `gt5`)
     match live Python generators verbatim and pass forward + reverse trace verification.
  5. `data/campaign_200/wave_15.json` matches `Campaign2Part1.lean`'s exact SHA-256,
     contains all 10 hypotheses `H-163`..`H-172` confirmed, and certifies all 21 exported
     theorems depend strictly on `{propext, Quot.sound}` (ZERO `Classical.choice`, ZERO `sorry`).
"""

from __future__ import annotations

import hashlib
import json
import re

from pnp_lab.case_studies.algebraic.wave15_lean_sprint1 import (
    CAMPAIGN2_LEAN_FILE,
    CONSTRUCTIVE_ALLOWED_AXIOMS,
    EXPORTED_THEOREMS,
    WAVE_11_JSON,
    WAVE_15_JSON,
    scan_tcb_hygiene,
    verify_huang_python_sanity,
    verify_lean_bilinear_matches_scheme,
    verify_lean_cnf_and_rev_trace,
    verify_mod3_e2_python_sanity,
    verify_scheme_over_Z_comm3,
    verify_scheme_over_Z_mat3,
    verify_scheme_over_Z_quat,
    verify_scheme_over_Z_sym3,
)
from pnp_lab.case_studies.sat3.proof_bridge import produce_resolution_refutation
from pnp_lab.case_studies.sat3.wave02_combinatorial_uip import (
    generate_asym_vdw_cnf,
    generate_mutilated_chessboard_cnf,
    generate_ramsey_k_cnf,
)
from pnp_lab.case_studies.sat3.wave05_dynamics_and_expanders import (
    generate_stalmarck_gt_resolution_proof,
)


def test_campaign2_part1_tcb_hygiene_and_exports() -> None:
    assert CAMPAIGN2_LEAN_FILE.exists()
    source = CAMPAIGN2_LEAN_FILE.read_text(encoding="utf-8")

    # Zero forbidden TCB patterns (sorry, axiom, native_decide, unsafe, autoImplicit true, ...)
    assert scan_tcb_hygiene(source) == []

    # File itself must stay clean without embedded `#print axioms`
    assert "#print axioms" not in source

    # Every one of the 21 exported theorems must be declared as a non-private theorem
    for _, full_name in EXPORTED_THEOREMS:
        short_name = full_name.split(".", 1)[1]
        assert re.search(rf"(?m)^theorem {re.escape(short_name)}\b", source), (
            f"Missing exported theorem declaration `{short_name}` in Campaign2Part1.lean"
        )


def test_lean_bilinear_schemes_match_wave11_ground_truth() -> None:
    source = CAMPAIGN2_LEAN_FILE.read_text(encoding="utf-8")
    w11 = json.loads(WAVE_11_JSON.read_text(encoding="utf-8"))

    def get_h(hid: str) -> dict:
        return next(h for h in w11["hypotheses"] if h["id"] == hid)

    a9 = ["A.a11", "A.a12", "A.a13", "A.a21", "A.a22", "A.a23", "A.a31", "A.a32", "A.a33"]
    b9 = ["B.a11", "B.a12", "B.a13", "B.a21", "B.a22", "B.a23", "B.a31", "B.a32", "B.a33"]
    c9 = ["a11", "a12", "a13", "a21", "a22", "a23", "a31", "a32", "a33"]

    # H-163: Wave 11 H-132 unit-integer rank-8 Hamilton quaternions (denom=1, nnz=54)
    h132_scheme = get_h("H-132")["metrics"]["discovered_rank8_unit_Z_scheme"]
    c163 = verify_lean_bilinear_matches_scheme(
        source,
        "quatFast8Unit",
        h132_scheme,
        ["p.w", "p.x", "p.y", "p.z"],
        ["q.w", "q.x", "q.y", "q.z"],
        ["w", "x", "y", "z"],
    )
    assert c163["rank"] == 8
    assert c163["nnz"] == 54
    assert verify_scheme_over_Z_quat(h132_scheme, trials=50)

    # H-164: Wave 11 H-123 nnz=147 connected rank-23 3x3 scheme
    h123_scheme = get_h("H-123")["metrics"]["champion_exact_Z_scheme"]
    c164 = verify_lean_bilinear_matches_scheme(
        source,
        "connected147Mul3",
        h123_scheme,
        a9,
        b9,
        c9,
    )
    assert c164["rank"] == 23
    assert c164["nnz"] == 147
    assert verify_scheme_over_Z_mat3(h123_scheme, trials=50)

    # H-165: Wave 11 H-131 exact rank-15 Sym3 x Sym3 (nnz=108)
    h131_scheme = get_h("H-131")["metrics"]["champion_exact_Z_scheme"]
    c165 = verify_lean_bilinear_matches_scheme(
        source,
        "sym3Fast15",
        h131_scheme,
        ["S.s11", "S.s22", "S.s33", "S.s12", "S.s13", "S.s23"],
        ["T.s11", "T.s22", "T.s33", "T.s12", "T.s13", "T.s23"],
        c9,
    )
    assert c165["rank"] == 15
    assert c165["nnz"] == 108
    assert verify_scheme_over_Z_sym3(h131_scheme, trials=50)

    # H-166: Wave 11 H-129 exact rank-20 3x3 commutator (sl_3, nnz=187)
    h129_scheme = get_h("H-129")["metrics"]["champion_exact_Z_scheme"]
    c166 = verify_lean_bilinear_matches_scheme(
        source,
        "comm3Fast20",
        h129_scheme,
        a9,
        b9,
        c9[:8],
        use_let_c_outputs=True,
    )
    assert c166["rank"] == 20
    assert c166["nnz"] == 187
    assert verify_scheme_over_Z_comm3(h129_scheme, trials=50)


def test_huang_and_mod3_python_sanity() -> None:
    assert verify_huang_python_sanity(max_n=5)
    mod3 = verify_mod3_e2_python_sanity()
    assert mod3["layers_3_to_6_exact_resonance"] is True
    assert mod3["n8_e2_agree_count"] == 219
    assert mod3["n6_nonsym_agree_count"] == 54
    assert mod3["n6_sym_max_agree_count"] == 50


def test_lean_unsat_traces_match_python_ground_truth() -> None:
    source = CAMPAIGN2_LEAN_FILE.read_text(encoding="utf-8")

    # H-172a: Ramsey K_6 (15 vars, 40 clauses, 71 steps)
    r6_cnf, r6_n = generate_ramsey_k_cnf(6, encoding="baseline")
    r6_tr = produce_resolution_refutation(r6_cnf, r6_n)
    assert r6_tr is not None
    c_r6 = verify_lean_cnf_and_rev_trace(
        source, "ramseyK6CNF", "ramseyK6RevTrace", r6_cnf, r6_tr
    )
    assert r6_n == 15
    assert c_r6["n_clauses"] == 40
    assert c_r6["n_steps"] == 71

    # H-172b: Van der Waerden W(2; 3, 3) = 9 (9 vars, 32 clauses, 52 steps)
    vdw_cnf, vdw_n = generate_asym_vdw_cnf(3, 3, 9)
    vdw_tr = produce_resolution_refutation(vdw_cnf, vdw_n)
    assert vdw_tr is not None
    c_vdw = verify_lean_cnf_and_rev_trace(
        source, "vdw339CNF", "vdw339RevTrace", vdw_cnf, vdw_tr
    )
    assert vdw_n == 9
    assert c_vdw["n_clauses"] == 32
    assert c_vdw["n_steps"] == 52

    # H-172c: Mutilated 4x4 Chessboard (20 vars, 56 clauses, 34 steps)
    mut_cnf, mut_n, _, _ = generate_mutilated_chessboard_cnf(4)
    mut_tr = produce_resolution_refutation(mut_cnf, mut_n)
    assert mut_tr is not None
    c_mut = verify_lean_cnf_and_rev_trace(
        source, "mutilated4CNF", "mutilated4RevTrace", mut_cnf, mut_tr
    )
    assert mut_n == 20
    assert c_mut["n_clauses"] == 56
    assert c_mut["n_steps"] == 34

    # H-172d: Stålmarck GT_5 (20 vars, 85 clauses, 40 steps)
    gt5_cnf, gt5_n, gt5_tr, _ = generate_stalmarck_gt_resolution_proof(5)
    c_gt5 = verify_lean_cnf_and_rev_trace(
        source, "gt5CNF", "gt5RevTrace", gt5_cnf, gt5_tr
    )
    assert gt5_n == 20
    assert c_gt5["n_clauses"] == 85
    assert c_gt5["n_steps"] == 40


def test_wave15_json_schema_axioms_and_sha256() -> None:
    assert WAVE_15_JSON.exists()
    data = json.loads(WAVE_15_JSON.read_text(encoding="utf-8"))

    assert data["wave"] == "wave_15"
    assert data["campaign"] == "campaign_200"
    assert data["hypothesis_range"] == "H-163..H-172"
    assert data["hypotheses_count"] == 10
    assert data["verdict_counts"] == {"confirmed": 10}
    assert data["tcb_scan_errors"] == []
    assert data["full_compile_zero_warnings"] is True
    assert data["all_theorems_constructive_zero_choice"] is True
    assert data["all_python_lean_cross_verified"] is True

    # Verify Campaign2Part1.lean SHA-256 matches the compiled artifact recorded in wave_15.json
    actual_sha = hashlib.sha256(CAMPAIGN2_LEAN_FILE.read_bytes()).hexdigest()
    assert data["lean_file_sha256"] == actual_sha

    # Verify all 10 hypothesis IDs H-163..H-172 exist and are confirmed
    expected_ids = [f"H-{i}" for i in range(163, 173)]
    assert [h["id"] for h in data["hypotheses"]] == expected_ids
    assert all(h["status"] == "confirmed" for h in data["hypotheses"])

    # Verify all 21 exported theorems passed `#print axioms` with ZERO Classical.choice
    audit = data["axiom_audit"]
    assert audit["audited_count"] == len(EXPORTED_THEOREMS) == 21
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
