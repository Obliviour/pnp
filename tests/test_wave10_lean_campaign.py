"""Fast (< 5s) verification tests for Wave 10 Grand Finale (`H-113`..`H-122`).

Validates:
  1. `lean/PnpLab/CampaignTheorems.lean` passes `agent_gate.scan_lean_source` with zero
     forbidden TCB constructs and zero stray `#print axioms` commands.
  2. Every bilinear scheme encoded in `CampaignTheorems.lean` (`comm2Fast5`, `mulQuatFast9`,
     `mul3Connected150`) matches Wave 6 (`H-082`) and Wave 8 (`H-101`, `H-098`) JSON ground
     truth verbatim and passes 50x exact integer arithmetic checks over Z.
  3. Every UNSAT CNF + reverse-indexed trace (`gt4CNF`/`gt4RevTrace`,
     `schur25CNF`/`schur25RevTrace`, `php3CNF`/`php3RevTrace`) matches live Python generators
     and passes forward + reverse resolution trace verification.
  4. `data/campaign_100/wave_10.json` is consistent with `CampaignTheorems.lean`'s SHA-256,
     contains all 10 hypotheses `H-113`..`H-122`, and certifies all 20 exported theorems
     depend strictly on `{propext, Quot.sound}` (ZERO `Classical.choice`, ZERO `sorry`).
"""

from __future__ import annotations

import hashlib
import json
import re

from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import produce_resolution_refutation
from pnp_lab.case_studies.sat3.schur_vdw_encodings import generate_schur_cnf
from pnp_lab.case_studies.sat3.wave05_dynamics_and_expanders import (
    generate_stalmarck_gt_resolution_proof,
)
from pnp_lab.case_studies.sat3.wave10_lean_campaign import (
    CAMPAIGN_LEAN_FILE,
    CONSTRUCTIVE_ALLOWED_AXIOMS,
    EXPORTED_THEOREMS,
    WAVE_06_JSON,
    WAVE_08_JSON,
    WAVE_10_JSON,
    scan_tcb_hygiene,
    verify_lean_bilinear_matches_scheme,
    verify_lean_cnf_and_rev_trace,
    verify_scheme_over_Z_comm2,
    verify_scheme_over_Z_mat3,
    verify_scheme_over_Z_quat,
)


def test_campaign_lean_tcb_hygiene_and_exports() -> None:
    assert CAMPAIGN_LEAN_FILE.exists()
    source = CAMPAIGN_LEAN_FILE.read_text(encoding="utf-8")

    # Zero forbidden TCB patterns (sorry, axiom, native_decide, unsafe, autoImplicit true, ...)
    assert scan_tcb_hygiene(source) == []

    # File itself must stay clean without embedded `#print axioms`
    assert "#print axioms" not in source

    # Every one of the 20 exported theorems must be declared as a non-private theorem
    for _, full_name in EXPORTED_THEOREMS:
        short_name = full_name.split(".", 1)[1]
        assert re.search(rf"(?m)^theorem {re.escape(short_name)}\b", source), (
            f"Missing exported theorem declaration `{short_name}` in CampaignTheorems.lean"
        )


def test_lean_bilinear_schemes_match_wave6_and_wave8_ground_truth() -> None:
    source = CAMPAIGN_LEAN_FILE.read_text(encoding="utf-8")
    w6 = json.loads(WAVE_06_JSON.read_text(encoding="utf-8"))
    w8 = json.loads(WAVE_08_JSON.read_text(encoding="utf-8"))

    # H-113: Wave 6 H-082 5-mul 2x2 commutator
    h082_scheme = next(h for h in w6["hypotheses"] if h["id"] == "H-082")["metrics"][
        "discovered_exact_Z_scheme"
    ]
    c113 = verify_lean_bilinear_matches_scheme(
        source,
        "comm2Fast5",
        h082_scheme,
        ["A.a11", "A.a12", "A.a21", "A.a22"],
        ["B.a11", "B.a12", "B.a21", "B.a22"],
        ["a11", "a12", "a21", "a22"],
    )
    assert c113["rank"] == 5
    assert c113["nnz"] == 32
    assert verify_scheme_over_Z_comm2(h082_scheme, trials=50)

    # H-114: Wave 8 H-101 9-mul integer Hamilton quaternions
    h101_scheme = next(h for h in w8["hypotheses"] if h["id"] == "H-101")["metrics"][
        "discovered_rank9_exact_Z_scheme"
    ]
    c114 = verify_lean_bilinear_matches_scheme(
        source,
        "mulQuatFast9",
        h101_scheme,
        ["p.w", "p.x", "p.y", "p.z"],
        ["q.w", "q.x", "q.y", "q.z"],
        ["w", "x", "y", "z"],
    )
    assert c114["rank"] == 9
    assert c114["nnz"] == 58
    assert verify_scheme_over_Z_quat(h101_scheme, trials=50)

    # H-115: Wave 8 H-098 nnz=150 connected rank-23 3x3 scheme
    h098_scheme = next(h for h in w8["hypotheses"] if h["id"] == "H-098")["metrics"][
        "champion_exact_Z_scheme"
    ]
    c115 = verify_lean_bilinear_matches_scheme(
        source,
        "mul3Connected150",
        h098_scheme,
        ["A.a11", "A.a12", "A.a13", "A.a21", "A.a22", "A.a23", "A.a31", "A.a32", "A.a33"],
        ["B.a11", "B.a12", "B.a13", "B.a21", "B.a22", "B.a23", "B.a31", "B.a32", "B.a33"],
        ["a11", "a12", "a13", "a21", "a22", "a23", "a31", "a32", "a33"],
    )
    assert c115["rank"] == 23
    assert c115["nnz"] == 150
    assert verify_scheme_over_Z_mat3(h098_scheme, trials=50)


def test_lean_unsat_traces_match_python_ground_truth() -> None:
    source = CAMPAIGN_LEAN_FILE.read_text(encoding="utf-8")

    # H-121a: Stålmarck GT_4 (12 vars, 40 clauses, 20 steps)
    gt4_cnf, gt4_n, gt4_trace, _ = generate_stalmarck_gt_resolution_proof(4)
    c_gt4 = verify_lean_cnf_and_rev_trace(source, "gt4CNF", "gt4RevTrace", gt4_cnf, gt4_trace)
    assert gt4_n == 12
    assert c_gt4["n_clauses"] == 40
    assert c_gt4["n_steps"] == 20

    # H-121b: Schur(2, 5) baseline (10 vars, 17 clauses, 18 steps)
    schur_cnf, schur_n, _ = generate_schur_cnf(2, 5, encoding="baseline")
    schur_trace = produce_resolution_refutation(schur_cnf, schur_n)
    assert schur_trace is not None
    c_schur = verify_lean_cnf_and_rev_trace(
        source, "schur25CNF", "schur25RevTrace", schur_cnf, schur_trace
    )
    assert schur_n == 10
    assert c_schur["n_clauses"] == 17
    assert c_schur["n_steps"] == 18

    # H-122: PHP_3 (12 vars, 22 clauses, 40 steps)
    php3_cnf, php3_n = generate_php(3)
    php3_trace = produce_resolution_refutation(php3_cnf, php3_n)
    assert php3_trace is not None
    c_php3 = verify_lean_cnf_and_rev_trace(
        source, "php3CNF", "php3RevTrace", php3_cnf, php3_trace
    )
    assert php3_n == 12
    assert c_php3["n_clauses"] == 22
    assert c_php3["n_steps"] == 40


def test_wave10_json_schema_axioms_and_sha256() -> None:
    assert WAVE_10_JSON.exists()
    data = json.loads(WAVE_10_JSON.read_text(encoding="utf-8"))

    assert data["wave"] == "wave_10"
    assert data["hypothesis_range"] == "H-113..H-122"
    assert data["hypotheses_count"] == 10
    assert data["verdict_counts"] == {"confirmed": 10}
    assert data["tcb_scan_errors"] == []
    assert data["full_compile_zero_warnings"] is True
    assert data["all_theorems_constructive_zero_choice"] is True
    assert data["all_python_lean_cross_verified"] is True

    # Verify CampaignTheorems.lean SHA-256 matches the compiled artifact recorded in wave_10.json
    actual_sha = hashlib.sha256(CAMPAIGN_LEAN_FILE.read_bytes()).hexdigest()
    assert data["lean_file_sha256"] == actual_sha

    # Verify all 10 hypothesis IDs H-113..H-122 exist and are confirmed
    expected_ids = [f"H-{i}" for i in range(113, 123)]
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
        assert axs.issubset(CONSTRUCTIVE_ALLOWED_AXIOMS), f"{thm} used disallowed axioms: {axs}"
