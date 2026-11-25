"""Fast (< 2.0s) verification tests for Wave 20 (Arc E — Lean 4.14.0 Sprint #2, H-213..H-222).

Validates (without invoking `lake env lean`):
  1. `lean/PnpLab/Campaign2Part2.lean` passes `agent_gate.scan_lean_source` with zero
     forbidden TCB constructs, zero stray `#print axioms`, and declares all 19 exported
     non-private theorems.
  2. All 4 bilinear schemes encoded in `Campaign2Part2.lean` (`rect224Fast14`,
     `sym3Mat3Fast18`, `jordan3Fast19Scaled`, `skew3Fast8Mod2`) match `wave_11.json` /
     `wave_16.json` verbatim and pass exact integer / exhaustive GF(2) cross-checks.
  3. Python cross-checks for 2x2 Cayley-Hamilton, division-free Berkowitz 3x3 det,
     Bernstein-Vazirani Walsh-Hadamard orthogonality (`n = 0..5`), Graph Handshaking Lemma,
     and Tropical `(min, +)` non-cancellativity & distributivity.
  4. Both chunked UNSAT CNFs + cores + reverse-indexed traces (`vdw3418`, `schur314Sym`)
     match live Python generators + H-190 backward-BFS trimming verbatim and pass forward +
     reverse trace verification.
  5. `data/campaign_200/wave_20.json` matches `Campaign2Part2.lean`'s exact SHA-256,
     contains all 10 hypotheses `H-213`..`H-222` confirmed, and certifies all 19 exported
     theorems depend strictly on `{propext, Quot.sound}` (ZERO `Classical.choice`, ZERO `sorry`).
"""

from __future__ import annotations

import hashlib
import json
import re

from pnp_lab.case_studies.algebraic.wave20_lean_sprint2 import (
    CAMPAIGN2_PART2_LEAN_FILE,
    CONSTRUCTIVE_ALLOWED_AXIOMS,
    EXPORTED_THEOREMS,
    WAVE_11_JSON,
    WAVE_16_JSON,
    WAVE_20_JSON,
    scan_tcb_hygiene,
    verify_bv_walsh_py,
    verify_cayley_hamilton_and_berkowitz_py,
    verify_handshaking_and_tropical_py,
    verify_lean_chunked_unsat_matches_python,
    verify_lean_jordan3_matches_scheme,
    verify_lean_skew3_mod2_matches_scheme,
    verify_lean_unit_bilinear_matches_scheme,
    verify_scheme_over_Z_jordan3_scaled,
    verify_scheme_over_Z_rect224,
    verify_scheme_over_Z_sym3_mat3,
    verify_skew3_char2_exhaustive_py,
)
from pnp_lab.case_studies.sat3.proof_bridge import produce_resolution_refutation
from pnp_lab.case_studies.sat3.schur_vdw_encodings import generate_schur_cnf
from pnp_lab.case_studies.sat3.wave02_combinatorial_uip import generate_asym_vdw_cnf
from pnp_lab.case_studies.sat3.wave17_c_cdcl_xor_bva import (
    solve_c_cdcl,
    trim_resolution_proof,
)


def test_campaign2_part2_tcb_hygiene_and_exports() -> None:
    assert CAMPAIGN2_PART2_LEAN_FILE.exists()
    source = CAMPAIGN2_PART2_LEAN_FILE.read_text(encoding="utf-8")

    # Zero forbidden TCB patterns (sorry, axiom, native_decide, unsafe, autoImplicit true, ...)
    assert scan_tcb_hygiene(source) == []

    # File itself must stay clean without embedded `#print axioms`
    assert "#print axioms" not in source

    # Every one of the 19 exported theorems must be declared as a non-private theorem
    for _, full_name in EXPORTED_THEOREMS:
        short_name = full_name.split(".", 1)[1]
        assert re.search(rf"(?m)^theorem {re.escape(short_name)}\b", source), (
            f"Missing exported theorem declaration `{short_name}` in Campaign2Part2.lean"
        )


def test_lean_bilinear_schemes_match_wave11_and_wave16_ground_truth() -> None:
    source = CAMPAIGN2_PART2_LEAN_FILE.read_text(encoding="utf-8")
    w11 = json.loads(WAVE_11_JSON.read_text(encoding="utf-8"))
    w16 = json.loads(WAVE_16_JSON.read_text(encoding="utf-8"))

    # H-213: Wave 11 H-125 exact rank-14 <2,2,4> (nnz=82)
    h125_scheme = next(h for h in w11["hypotheses"] if h["id"] == "H-125")["metrics"][
        "champion_exact_Z_scheme"
    ]
    c213 = verify_lean_unit_bilinear_matches_scheme(
        source,
        "rect224Fast14",
        h125_scheme,
        ["A.a11", "A.a12", "A.a21", "A.a22"],
        ["B.b11", "B.b12", "B.b13", "B.b14", "B.b21", "B.b22", "B.b23", "B.b24"],
        ["b11", "b12", "b13", "b14", "b21", "b22", "b23", "b24"],
    )
    assert c213["rank"] == 14
    assert c213["nnz"] == 82
    assert verify_scheme_over_Z_rect224(h125_scheme, trials=50)

    # H-214: Wave 16 H-180 exact rank-18 Sym3 x Mat3 (nnz=96)
    h180_metrics = next(h for h in w16["hypotheses"] if h["id"] == "H-180")["metrics"]
    h180_sym3 = h180_metrics["sym3_x_mat3"]["champion_exact_Z_scheme"]
    c214 = verify_lean_unit_bilinear_matches_scheme(
        source,
        "sym3Mat3Fast18",
        h180_sym3,
        ["S.s11", "S.s22", "S.s33", "S.s12", "S.s13", "S.s23"],
        ["B.a11", "B.a12", "B.a13", "B.a21", "B.a22", "B.a23", "B.a31", "B.a32", "B.a33"],
        ["a11", "a12", "a13", "a21", "a22", "a23", "a31", "a32", "a33"],
    )
    assert c214["rank"] == 18
    assert c214["nnz"] == 96
    assert verify_scheme_over_Z_sym3_mat3(h180_sym3, trials=50)

    # H-215: Wave 16 H-180 exact-Q rank-19 Jordan 3x3 (denom=4, nnz=297)
    h180_jordan = h180_metrics["jordan_3x3_AB_plus_BA"]["champion_exact_Q_scheme"]
    c215 = verify_lean_jordan3_matches_scheme(source, "jordan3Fast19Scaled", h180_jordan)
    assert c215["rank"] == 19
    assert c215["w_denominator"] == 4
    assert c215["nnz"] == 297
    assert verify_scheme_over_Z_jordan3_scaled(h180_jordan, trials=50)

    # H-216: Wave 16 H-179 exact GF(2) rank-8 Skew3 x Skew3
    h179_skew3 = next(h for h in w16["hypotheses"] if h["id"] == "H-179")["metrics"][
        "skew3_x_skew3"
    ]["champion_F2_rank8_scheme"]
    c216 = verify_lean_skew3_mod2_matches_scheme(source, "skew3Fast8Mod2", h179_skew3)
    assert c216["rank"] == 8
    assert verify_skew3_char2_exhaustive_py(h179_skew3)


def test_algebraic_walsh_handshaking_python_sanity() -> None:
    assert verify_cayley_hamilton_and_berkowitz_py(trials=50)
    assert verify_bv_walsh_py(max_n=5)
    assert verify_handshaking_and_tropical_py(trials=40)


def test_lean_unsat_traces_match_python_ground_truth() -> None:
    source = CAMPAIGN2_PART2_LEAN_FILE.read_text(encoding="utf-8")

    # H-222a: Van der Waerden W(2; 3, 4) = 18 (18 vars, 117 clauses, 78 core, 155 steps)
    vdw_cnf, vdw_n = generate_asym_vdw_cnf(3, 4, 18)
    vdw_raw = solve_c_cdcl(vdw_cnf, vdw_n, log_proof=True).trace
    assert vdw_raw is not None
    vdw_trimmed, _ = trim_resolution_proof(vdw_cnf, vdw_raw)
    c_vdw = verify_lean_chunked_unsat_matches_python(
        source, "vdw3418", vdw_cnf, vdw_trimmed
    )
    assert vdw_n == 18
    assert c_vdw["n_clauses_full"] == 117
    assert c_vdw["n_clauses_core"] == 78
    assert c_vdw["n_steps"] == 155

    # H-222b: Schur(3, 14) with S_3 color-lex symmetry breaking (42 vars, 219 clauses, 77 core, 247 steps)
    schur_cnf, schur_n, _ = generate_schur_cnf(3, 14, encoding="sym_broken")
    schur_raw = produce_resolution_refutation(schur_cnf, schur_n)
    assert schur_raw is not None
    schur_trimmed, _ = trim_resolution_proof(schur_cnf, schur_raw)
    c_schur = verify_lean_chunked_unsat_matches_python(
        source, "schur314Sym", schur_cnf, schur_trimmed
    )
    assert schur_n == 42
    assert c_schur["n_clauses_full"] == 219
    assert c_schur["n_clauses_core"] == 77
    assert c_schur["n_steps"] == 247


def test_wave20_json_schema_axioms_and_sha256() -> None:
    assert WAVE_20_JSON.exists()
    data = json.loads(WAVE_20_JSON.read_text(encoding="utf-8"))

    assert data["wave"] == "wave_20"
    assert data["campaign"] == "campaign_200"
    assert data["hypothesis_range"] == "H-213..H-222"
    assert data["hypotheses_count"] == 10
    assert data["verdict_counts"] == {"confirmed": 10}
    assert data["tcb_scan_errors"] == []
    assert data["full_compile_zero_warnings"] is True
    assert data["all_theorems_constructive_zero_choice"] is True
    assert data["all_python_lean_cross_verified"] is True

    # Verify Campaign2Part2.lean SHA-256 matches the compiled artifact recorded in wave_20.json
    actual_sha = hashlib.sha256(CAMPAIGN2_PART2_LEAN_FILE.read_bytes()).hexdigest()
    assert data["lean_file_sha256"] == actual_sha

    # Verify all 10 hypothesis IDs H-213..H-222 exist and are confirmed
    expected_ids = [f"H-{i}" for i in range(213, 223)]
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
