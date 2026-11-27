"""Fast deterministic unit & artifact integrity tests for Wave 38 (`H-393`..`H-402`).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocess calls; zero brittle timing checks.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import (
    generate_asym_vdw_cnf,
    generate_schur_cnf,
)
from pnp_lab.case_studies.sat3.wave22_proof_complexity_zoo import generate_bit_php_cnf
from pnp_lab.case_studies.sat3.wave32_lrat_lean_super_cdcl import (
    solve_c_cdcl_super,
    verify_lrat_with_deletions,
    verify_vdw_coloring,
)
from pnp_lab.case_studies.sat3.wave38_schur160_and_synthesis import (
    _extract_all_top_symbols,
    add_lex_leq_cnf,
    build_palindromic_schur_cnf,
    build_ramsey_r36_degree_branch_cnf,
    build_schur_hypergraph,
    count_pruned_clique_nodes,
    count_schur_triples_exact,
    pack_witness_base,
    run_breakout_tabu,
    verify_veripb_red_exhaustively,
    verify_weak_schur_exact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE35_JSON = REPO_ROOT / "data" / "campaign_4_strike" / "wave_35.json"
WAVE36_JSON = REPO_ROOT / "data" / "campaign_4_strike" / "wave_36.json"
WAVE38_JSON = REPO_ROOT / "data" / "campaign_4_strike" / "wave_38.json"
LEAN_SRC_DIR = REPO_ROOT / "lean" / "PnpLab"
SCHUR160_LEAN = LEAN_SRC_DIR / "Schur160Cert.lean"


def _load_wave38() -> dict:
    assert WAVE38_JSON.exists(), "Missing data/campaign_4_strike/wave_38.json"
    return json.loads(WAVE38_JSON.read_text(encoding="utf-8"))


def _hyp(data: dict, hid: str) -> dict:
    for h in data["hypotheses"]:
        if h["id"] == hid:
            return h
    raise KeyError(hid)


def test_h393_schur_s5_160_exact_witness_and_161_obstruction() -> None:
    data = _load_wave38()
    h393 = _hyp(data, "H-393")
    assert h393["status"] == "confirmed"
    col_str = h393["metrics"]["coloring_str"]
    assert len(col_str) == 160
    s5_160 = [int(ch) for ch in col_str]

    chk = count_schur_triples_exact([0] + s5_160, 160, 5)
    assert chk["valid"] is True
    assert chk["total_triples"] == 6400
    assert chk["bad_triples"] == 0
    assert all(s5_160[x - 1] == s5_160[160 - x] for x in range(1, 161))

    # Verify exact 3 | (n+1) palindromic obstruction live (n=14 -> 5+5=10=15-5) & check n=161 LRAT record
    cl14_pal, nv14_pal = build_palindromic_schur_cnf(14, 3)
    assert solve_c_cdcl_super(cl14_pal, nv14_pal).status == "UNSAT"
    assert h393["metrics"]["n161_probe"]["palindromic_status"] == "UNSAT"
    assert h393["metrics"]["n161_probe"]["palindromic_lrat_verified"] is True


def test_h394_schur_s4_44_and_lean_packed_parity() -> None:
    data = _load_wave38()
    s5_160 = [int(ch) for ch in _hyp(data, "H-393")["metrics"]["coloring_str"]]
    s4_44 = [int(ch) for ch in _hyp(data, "H-394")["metrics"]["s4_44_coloring_str"]]
    assert len(s4_44) == 44

    chk44 = count_schur_triples_exact([0] + s4_44, 44, 4)
    assert chk44["valid"] is True and chk44["total_triples"] == 484 and chk44["bad_triples"] == 0

    cl44, _, _ = generate_schur_cnf(4, 44, encoding="baseline")
    asgn44 = {(x - 1) * 4 + c + 1: (s4_44[x - 1] == c) for x in range(1, 45) for c in range(4)}
    assert verify_solution(cl44, asgn44) is True

    lean_text = SCHUR160_LEAN.read_text(encoding="utf-8")
    assert str(pack_witness_base(s5_160, 8)) in lean_text
    assert str(pack_witness_base(s4_44, 8)) in lean_text


def test_h395_ramsey_r36_k17_exact_and_lean_row_masks() -> None:
    # Parse all 17 exact row masks straight out of Schur160Cert.lean and independently certify
    # symmetry, 0/680 red K_3, and 0/12,376 blue K_6!
    lean_text = SCHUR160_LEAN.read_text(encoding="utf-8")
    row_masks = {}
    for u_s, m_s in re.findall(r"^\s*\|\s*(\d+)\s*=>\s*(\d+)\s*$", lean_text, re.MULTILINE):
        u_i = int(u_s)
        if u_i < 17 and u_i not in row_masks:
            row_masks[u_i] = int(m_s)
    assert len(row_masks) == 17

    adj17 = [[(row_masks[u] >> v) & 1 for v in range(17)] for u in range(17)]
    assert all(adj17[u][v] == adj17[v][u] for u in range(17) for v in range(17))
    assert all(adj17[u][u] == 0 for u in range(17))

    pruned_r3 = count_pruned_clique_nodes(lambda u, v: adj17[u][v] == 1, 17, 3)
    pruned_b6 = count_pruned_clique_nodes(lambda u, v: adj17[u][v] == 0, 17, 6)
    assert 0 < pruned_r3 < 680
    assert 0 < pruned_b6 < 12376

    data = _load_wave38()
    h395 = _hyp(data, "H-395")["metrics"]
    assert h395["red_k3_found"] == 0 and h395["blue_k6_found"] == 0
    assert h395["pruned_b6_search_nodes"] == pruned_b6


def test_h396_veripb_red_exhaustive_witness_soundness() -> None:
    php2_cl, php2_nv = generate_php(2)
    rep_php = verify_veripb_red_exhaustively(php2_cl, php2_nv, (-1, 3), [2, 3, 0, 1, 4, 5])
    assert rep_php["red_valid"] is True and rep_php["assignments_checked"] == 64

    sat_bit_cl = [
        (1, 3, 2, 4),
        (-1, -3, 2, 4),
        (1, 3, -2, -4),
        (-1, -3, -2, -4),
    ]
    rep_sat = verify_veripb_red_exhaustively(sat_bit_cl, 4, (-1, 3), [2, 3, 0, 1])
    assert rep_sat["red_valid"] is True
    assert rep_sat["sat_f_falsify_c"] == 4
    assert rep_sat["witness_fixes"] == 4


def test_h397_bit_php_lex_leader_collapse_and_lrat() -> None:
    # Bit-PHP(2) and Bit-PHP(3) with VeriPB-red lex-leader -> fast UNSAT + verified LRAT
    for k in (2, 3):
        cl, nv = generate_bit_php_cnf(k)
        n_pigeons = (1 << k) + 1
        cl_sb = list(cl)
        vid = nv + 1
        for p in range(n_pigeons - 1):
            vid = add_lex_leq_cnf(
                cl_sb,
                vid,
                [p * k + b + 1 for b in range(k)],
                [(p + 1) * k + b + 1 for b in range(k)],
            )
        r_sb = solve_c_cdcl_super(
            cl_sb, vid - 1, log_lrat=True, trim_lrat=True, emit_deletions=True, rand_seed=1
        )
        assert r_sb.status == "UNSAT" and r_sb.lrat_steps is not None
        assert verify_lrat_with_deletions(cl_sb, r_sb.lrat_steps)["valid"] is True

    # SAT sanity control: 4 pigeons into 4 holes with lex-leader must remain SAT
    sat_cl = []
    for p1 in range(4):
        for p2 in range(p1 + 1, 4):
            for h in range(4):
                lits = []
                for b in range(2):
                    bit = (h >> b) & 1
                    v1, v2 = p1 * 2 + b + 1, p2 * 2 + b + 1
                    lits.extend([-v1 if bit else v1, -v2 if bit else v2])
                sat_cl.append(tuple(lits))
    vid_s = 9
    for p in range(3):
        vid_s = add_lex_leq_cnf(sat_cl, vid_s, [p * 2 + 1, p * 2 + 2], [(p + 1) * 2 + 1, (p + 1) * 2 + 2])
    r_sat = solve_c_cdcl_super(sat_cl, vid_s - 1, rand_seed=1)
    assert r_sat.status == "SAT"


def test_h398_vdw_witnesses_and_lean_parity() -> None:
    data = _load_wave38()
    h398 = _hyp(data, "H-398")
    lean_text = SCHUR160_LEAN.read_text(encoding="utf-8")

    # Verify all 4 VdW witnesses (AP-free + CNF + Lean packed Nat parity)
    all_vdw = {
        **h398["metrics"]["cdcl_certified_witnesses"],
        **h398["metrics"]["frontier_extremal_witnesses"],
    }
    assert set(all_vdw.keys()) == {"W(2;4,6)>72", "W(2;3,10)>96", "W(2;4,7)>108", "W(2;3,11)>113"}
    for entry in all_vdw.values():
        k1, k2, n = entry["k1"], entry["k2"], entry["n"]
        col = [int(ch) for ch in entry["bitstr"]]
        assert len(col) == n
        assert verify_vdw_coloring([0] + col, k1, k2, n) is True
        cl, _ = generate_asym_vdw_cnf(k1, k2, n)
        assert verify_solution(cl, {i + 1: bool(col[i]) for i in range(n)}) is True
        assert str(pack_witness_base(col, 2)) in lean_text


def test_h399_ramsey_r36_k18_branch_d5_live_lrat_and_k17_sanity() -> None:
    # Fast live test of Double-Lex canonical degree-split CNF builder on K_12 (d_R=4 -> SAT!)
    cl12, nv12, em12 = build_ramsey_r36_degree_branch_cnf(12, 4, add_double_lex=True)
    r12 = solve_c_cdcl_super(cl12, nv12, rand_seed=1, restart_base=32)
    assert r12.status == "SAT" and r12.assignment is not None
    adj12 = [[0] * 12 for _ in range(12)]
    for (u, v), vid in em12.items():
        if r12.assignment[vid]:
            adj12[u][v] = adj12[v][u] = 1
    assert count_pruned_clique_nodes(lambda u, v: adj12[u][v] == 1, 12, 3) > 0
    assert count_pruned_clique_nodes(lambda u, v: adj12[u][v] == 0, 12, 6) > 0

    data = _load_wave38()
    h399 = _hyp(data, "H-399")["metrics"]
    assert h399["ramsey_r36_eq_18_certified"] is True
    assert h399["k17_double_lex_sat_sanity"]["status"] == "SAT"
    assert h399["k17_double_lex_sat_sanity"]["valid_r36_coloring"] is True
    for base in ("R(3,4)=9", "R(3,5)=14_dR4"):
        assert h399["base_lemmas"][base]["status"] == "UNSAT"
        assert h399["base_lemmas"][base]["lrat_verified"] is True
    for br in ("d_R=4", "d_R=5"):
        assert h399["k18_branches"][br]["status"] == "UNSAT"
        assert h399["k18_branches"][br]["lrat_verified"] is True
        assert h399["k18_branches"][br]["tamper_all_rejected"] is True


def test_h400_weak_schur_ws4_66_live_and_ws5_196_verified() -> None:
    # Live WS(4) = 66 discovery via Breakout Tabu (~15 ms)
    nv66, ed66 = build_schur_hypergraph(66, palindrome=False, weak=True)
    bt66 = run_breakout_tabu(
        nv66, 4, ed66, max_steps=100000, tabu_min=3, tabu_span=6, smooth_prob_inv=200, seeds=(1,), seed_salt=17
    )
    assert bt66["solved"] is True
    chk66 = verify_weak_schur_exact([0] + bt66["coloring"], 66, 4)
    assert chk66["valid"] is True and chk66["total_triples"] == 1056

    # Independent verification of WS(5) = 196 witness from artifact + Lean packed parity
    data = _load_wave38()
    ws5_str = _hyp(data, "H-400")["metrics"]["ws5_196"]["coloring_str"]
    ws5 = [int(ch) for ch in ws5_str]
    assert len(ws5) == 196
    chk196 = verify_weak_schur_exact([0] + ws5, 196, 5)
    assert chk196["valid"] is True and chk196["total_triples"] == 9506 and chk196["bad_triples"] == 0

    lean_text = SCHUR160_LEAN.read_text(encoding="utf-8")
    assert str(pack_witness_base(bt66["coloring"], 8)) in lean_text
    assert str(pack_witness_base(ws5, 8)) in lean_text


def test_h401_lean_tcb_hygiene_collisions_and_axioms() -> None:
    assert SCHUR160_LEAN.exists()
    lean_text = SCHUR160_LEAN.read_text(encoding="utf-8")

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/Schur160Cert.lean") == []
    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert not re.search(r"\bsorry\b", cleaned)
    assert not re.search(r"\badmit\b", cleaned)
    assert "native_decide" not in cleaned
    assert "#print axioms" not in cleaned

    # Zero top-level symbol collisions across all other Lean modules
    own_syms = set(_extract_all_top_symbols(lean_text))
    for lf in sorted(LEAN_SRC_DIR.glob("*.lean")):
        if lf.name == "Schur160Cert.lean":
            continue
        other_syms = set(_extract_all_top_symbols(lf.read_text(encoding="utf-8")))
        assert own_syms.isdisjoint(other_syms), f"Collision with {lf.name}: {own_syms & other_syms}"

    required_theorems = (
        "schur5_160_range",
        "schur5_160_sumfree",
        "schur5_160_palindromic",
        "schur4_44_range",
        "schur4_44_sumfree",
        "ramsey_r36_k17_symm",
        "ramsey_r36_k17_no_red_k3",
        "ramsey_r36_k17_no_blue_k6",
        "ramsey_r36_k17_valid",
        "vdw_4_6_72_valid",
        "vdw_3_10_96_valid",
        "vdw_4_7_108_valid",
        "vdw_3_11_113_valid",
        "weak_schur4_66_valid",
        "weak_schur5_196_valid",
        "w38_red_equisat",
        "w38_red_chain_equisat",
        "w38_red_refutation_unsat",
        "w38_pb_red_equisat",
        "w38_symm_swap_red",
        "w38_php_swap_red_valid",
        "w38_bit_php_swap_red_valid",
        "w38_pigeonhole_fin",
        "w38_bit_php_no_injective",
        "w38_bit_php_unsat",
        "w38_bit_php2_unsat",
        "w38_bit_php3_unsat",
    )
    for thm in required_theorems:
        assert f"theorem {thm}" in lean_text

    data = _load_wave38()
    h401 = _hyp(data, "H-401")["metrics"]
    assert h401["standalone_compile_exit_code"] == 0
    assert h401["zero_warnings"] is True
    assert h401["zero_classical_choice"] is True
    assert h401["zero_native_decide"] is True
    assert h401["zero_symbol_collisions"] is True
    for thm_fq, axs in h401["axioms_audit"].items():
        assert set(axs) <= {"propext", "Quot.sound"}, f"Disallowed axiom on {thm_fq}: {axs}"


def test_h402_wave38_artifact_schema_and_cross_track_synthesis() -> None:
    data = _load_wave38()
    assert data["wave"] == 38
    assert data["campaign"] == "campaign_4_strike"
    assert data["hypotheses_count"] == 10
    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(393, 403)]
    for h in data["hypotheses"]:
        assert h["status"] == "confirmed"

    h402 = _hyp(data, "H-402")["metrics"]
    assert h402["waves_synthesized"] == [35, 36, 38]
    assert h402["total_hypotheses_synthesized"] == 30
    digests = h402["artifact_sha256_digests"]
    assert digests["data/campaign_4_strike/wave_35.json"] == hashlib.sha256(WAVE35_JSON.read_bytes()).hexdigest()
    assert digests["data/campaign_4_strike/wave_36.json"] == hashlib.sha256(WAVE36_JSON.read_bytes()).hexdigest()
    assert digests["lean/PnpLab/Schur160Cert.lean"] == hashlib.sha256(SCHUR160_LEAN.read_bytes()).hexdigest()
