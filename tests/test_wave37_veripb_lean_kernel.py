"""Fast deterministic unit & artifact integrity tests for Wave 37 (`H-383`..`H-392`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
Always uses `agent_gate.scan_lean_source` and `agent_gate.strip_lean_comments` for Lean TCB hygiene.
"""

from __future__ import annotations

import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

from pnp_lab.case_studies.sat3.wave32_lrat_lean_super_cdcl import (
    generate_php,
    generate_ramsey_34_cnf,
    solve_c_cdcl_super,
    verify_lrat_with_deletions,
    verify_ramsey_coloring_exact,
    verify_solution,
)
from pnp_lab.case_studies.sat3.wave37_veripb_lean_kernel import (
    EXPORTED_VERIPB_THEOREMS,
    VpbConstraint,
    VpbProofStep,
    build_mutilated_veripb_proof,
    build_php_veripb_proof,
    check_lean_symbol_collisions,
    export_opb,
    export_pbp,
    generate_mutilated_chessboard_cnf,
    verify_veripb_proof,
    vpb_add,
    vpb_clause_to_con,
    vpb_div,
    vpb_sat,
    vpb_scale,
    vpb_weaken,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE37_JSON = REPO_ROOT / "data" / "campaign_4_strike" / "wave_37.json"
VERIPB_LEAN = REPO_ROOT / "lean" / "PnpLab" / "VeriPBCert.lean"


def test_h383_veripb_rules_and_tamper_rejection() -> None:
    # Exercise all 6 normalized VeriPB rules: add, scale, div, sat, weaken, del
    c1 = vpb_clause_to_con((1, 2))   # x0 + x1 >= 1
    c2 = vpb_clause_to_con((-1, 2))  # ~x0 + x1 >= 1
    s12 = vpb_add(c1, c2)            # 2 x1 >= 1 (x0 + ~x0 cancelled)
    assert s12.terms == {1: (True, 2)} and s12.deg == 1

    d12 = vpb_div(2, s12)            # x1 >= 1
    assert d12.terms == {1: (True, 1)} and d12.deg == 1

    sc = vpb_scale(3, d12)           # 3 x1 >= 3
    assert sc.terms == {1: (True, 3)} and sc.deg == 3

    c_over = VpbConstraint(terms={0: (True, 5), 1: (False, 2)}, deg=3)
    sat_c = vpb_sat(c_over)
    assert sat_c.terms == {0: (True, 3), 1: (False, 2)} and sat_c.deg == 3

    wk = vpb_weaken(0, c_over)
    assert wk.terms == {1: (False, 2)} and wk.deg == 0

    # Complete refutation + tamper rejection
    cnf = [(1, 2), (-1, 2), (1, -2), (-1, -2)]
    steps = [
        VpbProofStep("add", 4, (0, 1)),
        VpbProofStep("div", 5, (4, 2)),
        VpbProofStep("add", 6, (2, 3)),
        VpbProofStep("div", 7, (6, 2)),
        VpbProofStep("del", -1, ((4, 6),)),
        VpbProofStep("add", 8, (5, 7)),
    ]
    rep = verify_veripb_proof(cnf, steps)
    assert rep["valid"] is True
    assert rep["contradiction_deg"] == 1

    # Tamper: reuse deleted ID 4
    bad_steps = steps + [VpbProofStep("add", 9, (4, 5))]
    assert verify_veripb_proof(cnf, bad_steps)["valid"] is False
    # Tamper: div by zero
    bad_div = list(steps)
    bad_div[1] = VpbProofStep("div", 5, (4, 0))
    assert verify_veripb_proof(cnf, bad_div)["valid"] is False


def test_h384_h385_h386_h387_php_veripb_proofs_and_exports() -> None:
    expected_counts = {
        6: (42, 133),
        10: (110, 561),
        20: (420, 4221),
    }
    for n, (exp_vars, exp_clauses) in expected_counts.items():
        clauses, n_vars, steps = build_php_veripb_proof(n)
        assert n_vars == exp_vars
        assert len(clauses) == exp_clauses
        rep = verify_veripb_proof(clauses, steps)
        assert rep["valid"] is True
        assert rep["contradiction_deg"] == 1
        opb = export_opb(clauses, n_vars)
        pbp = export_pbp(steps, len(clauses), rep["contradiction_cid"])
        assert f"#variable= {exp_vars} #constraint= {exp_clauses}" in opb
        assert "pseudo-Boolean proof version 2.0" in pbp
        assert "conclusion UNSAT :" in pbp


def test_h388_h389_mutilated_chessboard_counts_and_cp_proofs() -> None:
    expected = {
        4: (14, 20, 56),
        6: (34, 56, 172),
        8: (62, 108, 344),
    }
    for m, (exp_sq, exp_vars, exp_cls) in expected.items():
        inst, steps = build_mutilated_veripb_proof(m)
        assert inst["n_squares"] == exp_sq
        assert inst["n_vars"] == exp_vars
        assert inst["n_clauses"] == exp_cls
        assert inst["n_black"] - inst["n_white"] == 2
        rep = verify_veripb_proof(inst["clauses"], steps)
        assert rep["valid"] is True
        assert rep["contradiction_deg"] == 2


def test_h390_ramsey_r34_k8_sat_and_k9_blue6_lrat() -> None:
    # K_8 lower bound witness (R(3, 4) > 8)
    cnf8, vars8 = generate_ramsey_34_cnf(8, encoding="naive")
    assert vars8 == 28 and len(cnf8) == 56 + 70
    r8 = solve_c_cdcl_super(cnf8, vars8, rand_seed=42)
    assert r8.status == "SAT" and r8.assignment is not None
    assert verify_solution(cnf8, r8.assignment) is True
    adj8 = [[0] * 8 for _ in range(8)]
    idx = 1
    for u in range(8):
        for v in range(u + 1, 8):
            if r8.assignment.get(idx, False):
                adj8[u][v] = adj8[v][u] = 1
            idx += 1
    chk = verify_ramsey_coloring_exact(adj8, 8, 3, 4)
    assert chk["valid"] is True and chk["red_kr_count"] == 0 and chk["blue_ks_count"] == 0

    # K_9 naive counts (36 vars, 210 clauses) & blue6 LRAT certificate
    cnf9_naive, vars9 = generate_ramsey_34_cnf(9, encoding="naive")
    assert vars9 == 36 and len(cnf9_naive) == 210
    cnf9_sym, _ = generate_ramsey_34_cnf(9, encoding="s_star_lex")
    cnf9_blue6 = list(cnf9_sym) + [(-3,)]
    assert len(cnf9_blue6) == 218
    r9 = solve_c_cdcl_super(
        cnf9_blue6, vars9, log_lrat=True, trim_lrat=True, emit_deletions=True, rand_seed=0
    )
    assert r9.status == "UNSAT"
    lrat_rep = verify_lrat_with_deletions(cnf9_blue6, r9.lrat_steps)
    assert lrat_rep["valid"] is True


def test_h391_lp_relaxation_and_div_sat_cuts() -> None:
    for n in (2, 4, 6, 10):
        clauses, n_vars = generate_php(n)
        x_frac = {v: Fraction(1, n) for v in range(n_vars)}
        assert all(vpb_clause_to_con(cl).holds_fractional(x_frac) for cl in clauses)
        _, _, steps = build_php_veripb_proof(n)
        assert verify_veripb_proof(clauses, steps, allow_div=False)["valid"] is False
        assert verify_veripb_proof(clauses, steps, allow_div=True)["valid"] is True

    # Concrete fractional-cut witnesses matching Lean theorems
    c_div = VpbConstraint(terms={0: (True, 2), 1: (True, 2), 2: (True, 2)}, deg=3)
    x_half = {0: Fraction(1, 2), 1: Fraction(1, 2), 2: Fraction(1, 2)}
    assert c_div.holds_fractional(x_half) is True
    assert vpb_div(2, c_div).holds_fractional(x_half) is False

    c_sat = VpbConstraint(terms={0: (True, 3), 1: (True, 3)}, deg=2)
    x_third = {0: Fraction(1, 3), 1: Fraction(1, 3)}
    assert c_sat.holds_fractional(x_third) is True
    assert vpb_sat(c_sat).holds_fractional(x_third) is False


def test_h392_lean_tcb_hygiene_collisions_and_wave37_artifact() -> None:
    assert VERIPB_LEAN.exists()
    lean_text = VERIPB_LEAN.read_text(encoding="utf-8")

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/VeriPBCert.lean") == []
    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert not re.search(r"\bsorry\b", cleaned)
    assert not re.search(r"\badmit\b", cleaned)
    assert "native_decide" not in cleaned
    assert "#print axioms" not in cleaned

    for full_thm in EXPORTED_VERIPB_THEOREMS:
        short_name = full_thm.split(".", 1)[1]
        assert f"theorem {short_name}" in cleaned, f"Missing theorem {short_name} in VeriPBCert.lean"

    coll = check_lean_symbol_collisions(VERIPB_LEAN)
    assert coll["zero_symbol_collisions"] is True, f"Symbol collisions found: {coll['collisions']}"
    assert coll["sibling_modules_scanned"] >= 20

    assert WAVE37_JSON.exists()
    data = json.loads(WAVE37_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == 37
    assert data["campaign"] == "campaign_4_strike"
    assert data["hypotheses_count"] == 10
    assert [h["id"] for h in data["hypotheses"]] == [f"H-{i}" for i in range(383, 393)]
    for h in data["hypotheses"]:
        assert h["status"] == "confirmed", f"{h['id']} not confirmed: {h}"
        for k in ("id", "title", "domain", "status", "claim", "verdict_summary", "conclusion", "metrics"):
            assert k in h, f"Missing key {k} in {h['id']}"

    h392 = data["hypotheses"][-1]["metrics"]
    assert h392["build_exit_code"] == 0
    assert h392["zero_sorry"] is True
    assert h392["zero_admit"] is True
    assert h392["zero_native_decide"] is True
    assert h392["zero_classical_choice"] is True
    assert h392["zero_of_reduce_bool"] is True
    assert h392["zero_custom_axioms"] is True
    assert h392["zero_warnings"] is True
    assert h392["zero_symbol_collisions"] is True
    assert h392["axiom_audit_passed"] is True
    assert set(h392["all_axioms_used"]).issubset({"propext", "Quot.sound"})
    assert math.isfinite(data["total_elapsed_s"])
