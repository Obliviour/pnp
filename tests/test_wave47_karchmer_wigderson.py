"""Fast deterministic unit & artifact integrity tests for Wave 47 (H-503 .. H-512).

Strictly < 2.0s total runtime; zero `lake`/`lean` subprocesses; zero flaky timing checks.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from pnp_lab.case_studies.algebraic.wave47_karchmer_wigderson import (
    FRONTIER_ID,
    HYPOTHESIS_IDS,
    VALID_DOMAINS,
    VALID_STATUSES,
    WAVE_NUMBER,
    DeMorganFormula,
    build_canonical_functions,
    build_composed_comm_matrix,
    build_extension_field_threshold_msp,
    build_gadget_matrix,
    build_hamming1_matrix,
    build_maj3_msp_f2,
    build_maj3_msp_f3,
    build_odd_factor_k4_msp_f3,
    build_odd_factor_msp_f2,
    build_parity_formula,
    build_parity_nonmonotone_sp_f2,
    build_st_conn_msp,
    classical_khrapchenko,
    complete_graph_edges,
    dual_msp,
    exact_d1_fast,
    exact_dt_depth,
    exact_kw_depth_certified,
    exact_monotone_formula_size,
    exact_monotone_size_depth_pareto,
    exact_rank_real,
    formula_to_kw_protocol,
    in_rowspan_mod_p,
    k33_edges,
    koutsoupias_spectral_bound,
    kw_protocol_to_formula,
    minterms_and_maxterms,
    razborov_rank_measure,
    split_ones_zeros,
    verify_kw_protocol,
    verify_msp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE47_JSON = REPO_ROOT / "data" / "campaign_7_frontier" / "wave_47.json"
KG_YAML = REPO_ROOT / "wiki" / "graph" / "knowledge_graph.yaml"
LEAN_DIR = REPO_ROOT / "lean" / "PnpLab"
LEAN_KW_FILE = LEAN_DIR / "KarchmerWigderson.lean"

REQUIRED_LEAN_THEOREMS = [
    "c7kw_mon_eval_monotone",
    "c7kw_mon_leaves_le_pow_depth",
    "c7kw_proto_leaves_le_pow_depth",
    "c7kw_proto_implies_monotone",
    "c7kw_formula_to_proto_sound",
    "c7kw_formula_to_proto_depth",
    "c7kw_formula_to_proto_leaves",
    "c7kw_proto_to_formula_sound",
    "c7kw_proto_to_formula_depth",
    "c7kw_proto_to_formula_leaves",
    "c7kw_kw_depth_iff_formula_depth",
    "c7kw_kw_leaves_iff_formula_leaves",
    "c7kw_gen_kw_depth_iff_formula_depth",
    "c7kw_maj3_kw_depth_le_three",
    "c7kw_maj3_kw_depth_ge_three",
    "c7kw_khrapchenko_general",
    "c7kw_msp_monotone",
    "c7kw_msp_farkas_dual_sound",
    "c7kw_maj3_f2_no_size4_msp",
]


def test_module_contract_exports() -> None:
    assert WAVE_NUMBER == 47
    assert FRONTIER_ID == "F1-karchmer-wigderson"
    assert HYPOTHESIS_IDS == [f"H-{i}" for i in range(503, 513)]


def test_kw_bijection_roundtrip_and_exact_depth_size() -> None:
    funcs = build_canonical_functions()

    # Exact KW^+ depth + full bidirectional round-trip on MAJ_3, ST-CONN(K_4), ASYM_CHAIN_5
    for name, expected_d in (("MAJ_3", 3), ("ST-CONN(K_4)", 4), ("ASYM_CHAIN_5", 3)):
        n, tt = funcs[name]
        ones, zeros = split_ones_zeros(tt)
        a_min, b_max = minterms_and_maxterms(tt, n)
        d, f, p = exact_kw_depth_certified(n, a_min, b_max, monotone=True, max_d=5)
        assert d == expected_d
        assert f is not None and p is not None
        p_full = formula_to_kw_protocol(f, ones, zeros)
        f_rt = kw_protocol_to_formula(p_full)
        p_rt = formula_to_kw_protocol(f_rt, ones, zeros)
        assert [f.eval_int(x) for x in range(1 << n)] == tt
        assert [f_rt.eval_int(x) for x in range(1 << n)] == tt
        assert f.depth() == p_full.depth() == f_rt.depth() == p_rt.depth() == expected_d
        assert f.leaves() == p_full.leaves() == f_rt.leaves() == p_rt.leaves()
        assert verify_kw_protocol(p_full, ones, zeros, monotone=True)
        for x in ones:
            for y in zeros:
                assert p_full.run(x, y) == p_rt.run(x, y)

    # Non-monotone PARITY_4 exact depth = 4 and leaves = 16
    p4_f = build_parity_formula([0, 1, 2, 3])
    p4_tt = funcs["PARITY_4"][1]
    p4_ones, p4_zeros = split_ones_zeros(p4_tt)
    p4_proto = formula_to_kw_protocol(p4_f, p4_ones, p4_zeros)
    p4_rt = kw_protocol_to_formula(p4_proto)
    assert p4_f.depth() == p4_proto.depth() == p4_rt.depth() == 4
    assert p4_f.leaves() == p4_proto.leaves() == p4_rt.leaves() == 16
    assert verify_kw_protocol(p4_proto, p4_ones, p4_zeros, monotone=False)

    # Fast exact certification that KW^+(MAJ_5) > 4 (no depth-4 monotone formula exists)
    m5_a, m5_b = minterms_and_maxterms(funcs["MAJ_5"][1], 5)
    d_m5_le4, f_m5_le4, _ = exact_kw_depth_certified(5, m5_a, m5_b, monotone=True, max_d=4)
    assert d_m5_le4 == -1 and f_m5_le4 is None

    # Exact leaf-size & (size, depth)-Pareto DP: ASYM_CHAIN_5 has L^+ = 5 requiring depth >= 4,
    # whereas optimal depth 3 requires exact minimum 6 leaves (not 7).
    ac_tt = funcs["ASYM_CHAIN_5"][1]
    ac_a, ac_b = minterms_and_maxterms(ac_tt, 5)
    l_asym, f_asym = exact_monotone_formula_size(5, ac_a, ac_b, max_leaves=8)
    assert l_asym == 5 and f_asym is not None
    assert f_asym.depth() == 4
    assert [f_asym.eval_int(x) for x in range(32)] == ac_tt

    sd_asym = exact_monotone_size_depth_pareto(5, ac_a, ac_b, max_leaves=8, target_depth=3)
    assert sd_asym["exact_min_leaves_L_plus"] == 5
    assert sd_asym["exact_min_depth_at_L_plus"] == 4
    assert sd_asym["exact_min_leaves_at_target_depth"] == 6
    assert sd_asym["target_depth_witness"] is not None
    assert sd_asym["target_depth_witness"].depth() == 3
    assert sd_asym["target_depth_witness"].leaves() == 6
    assert [sd_asym["target_depth_witness"].eval_int(x) for x in range(32)] == ac_tt

    # Verify explicit 6-leaf depth-3 monotone formula (x_0 | x_1) & ((x_0 | x_2) | (x_3 & x_4))
    v = [DeMorganFormula("VAR", var=i) for i in range(5)]
    f_explicit = DeMorganFormula(
        "AND",
        left=DeMorganFormula("OR", left=v[0], right=v[1]),
        right=DeMorganFormula(
            "OR",
            left=DeMorganFormula("OR", left=v[0], right=v[2]),
            right=DeMorganFormula("AND", left=v[3], right=v[4]),
        ),
    )
    assert f_explicit.depth() == 3
    assert f_explicit.leaves() == 6
    assert f_explicit.is_monotone()
    assert [f_explicit.eval_int(x) for x in range(32)] == ac_tt


def test_msp_field_separation_duality_and_parity_sp() -> None:
    funcs = build_canonical_functions()
    e_k4 = complete_graph_edges(4)

    # Basic rowspan oracle sanity
    assert in_rowspan_mod_p([[1, 1, 0], [0, 1, 1]], [1, 0, 1], 2) is True
    assert in_rowspan_mod_p([[1, 1, 0], [0, 1, 1]], [1, 0, 1], 3) is False

    # MAJ_3: F_3 size 3 < F_2 size 5
    M3, L3, t3 = build_maj3_msp_f3()
    M2, L2, t2 = build_maj3_msp_f2()
    assert len(M3) == 3 and verify_msp(M3, L3, t3, 3, 3, funcs["MAJ_3"][1]) == (True, 0)
    assert len(M2) == 5 and verify_msp(M2, L2, t2, 2, 3, funcs["MAJ_3"][1]) == (True, 0)

    # ODD-FACTOR(K_4): F_2 size 6 < F_3 size 8
    M_of2, L_of2, t_of2 = build_odd_factor_msp_f2(4, e_k4)
    M_of3, L_of3, t_of3 = build_odd_factor_k4_msp_f3()
    assert len(M_of2) == 6 and verify_msp(M_of2, L_of2, t_of2, 2, 6, funcs["ODD-FACTOR(K_4)"][1]) == (True, 0)
    assert len(M_of3) == 8 and verify_msp(M_of3, L_of3, t_of3, 3, 6, funcs["ODD-FACTOR(K_4)"][1]) == (True, 0)

    # Constructive dual_msp(ODD-FACTOR(K_4)) + opposite-edge involution -> size-6 F_2-MSP for CLIQUE(4,3)!
    M_c4_f2, L_c4_raw, t_c4_f2 = dual_msp(M_of2, L_of2, t_of2, 2)
    assert len(M_c4_f2) == 6
    assert verify_msp(M_c4_f2, [5 - v for v in L_c4_raw], t_c4_f2, 2, 6, funcs["CLIQUE(4,3)"][1]) == (True, 0)

    # ST-CONN(K_4) size 6 over both F_2 and F_3
    for p in (2, 3):
        Ms, Ls, ts = build_st_conn_msp(4, e_k4, 0, 3, p)
        assert len(Ms) == 6 and verify_msp(Ms, Ls, ts, p, 6, funcs["ST-CONN(K_4)"][1]) == (True, 0)

    # Non-monotone linear SP_{F2}(PARITY_n) = 2n for n = 2, 4, 6
    for n in (2, 4, 6):
        tt = [x.bit_count() & 1 for x in range(1 << n)]
        Mp, Lp, pols, tp = build_parity_nonmonotone_sp_f2(n)
        assert len(Mp) == 2 * n
        assert verify_msp(Mp, Lp, tp, 2, n, tt, polarities=pols) == (True, 0)

    # Input validation in build_extension_field_threshold_msp rejects invalid/ragged parameter tuples
    with pytest.raises(ValueError):
        build_extension_field_threshold_msp(5, 2, 2, 2, [1, 1])
    with pytest.raises(ValueError):
        build_extension_field_threshold_msp(6, 3, 2, 2, [1, 1])


def test_gadget_lifting_koutsoupias_and_razborov_rank() -> None:
    funcs = build_canonical_functions()

    # Decision-tree depth & Raz-McKenzie lifting / XOR_2 collapse
    assert exact_dt_depth(funcs["PARITY_3"][1], 3) == 3
    assert exact_dt_depth(funcs["MUX_3"][1], 3) == 2

    G_xor, _, _ = build_gadget_matrix("XOR_2")
    G_ind2, _, _ = build_gadget_matrix("IND_2")
    M_par3_xor = build_composed_comm_matrix(funcs["PARITY_3"][1], 3, G_xor)
    assert exact_rank_real(M_par3_xor) == 2
    assert exact_d1_fast(M_par3_xor) == 1  # catastrophic O(1) collapse!

    M_par4_ind2 = build_composed_comm_matrix(funcs["PARITY_4"][1], 4, G_ind2)
    assert exact_rank_real(M_par4_ind2) == 16
    assert exact_d1_fast(M_par4_ind2) == 4  # clean linear lifting!

    M_mux3_ind2 = build_composed_comm_matrix(funcs["MUX_3"][1], 3, G_ind2)
    assert exact_rank_real(M_mux3_ind2) == 6
    assert exact_d1_fast(M_mux3_ind2) == 3  # adaptive D^dt=2 -> +1 interactive reply overhead!

    # Soundness regression 1: exact_d1_fast tight max_d must NEVER return a false positive
    G_and2, _, _ = build_gadget_matrix("AND_2")
    M_maj3_and2 = build_composed_comm_matrix(funcs["MAJ_3"][1], 3, G_and2)
    assert exact_d1_fast(M_maj3_and2, max_d=6) == 3
    assert exact_d1_fast(M_maj3_and2, max_d=2) == -1

    # Soundness regression 2: 16x16 matrix with rank_R = 7 and true D_1 = 3 must NEVER overestimate to 4
    M16 = np.zeros((16, 16), dtype=np.int64)
    for row_i in range(12):
        for blk in range(4):
            M16[row_i, blk * 4 : (blk + 1) * 4] = (row_i >> blk) & 1
    for blk in range(4):
        for c_off in range(4):
            for r_off in range(4):
                M16[12 + r_off, blk * 4 + c_off] = 1 if r_off == c_off else 0
    assert exact_rank_real(M16) == 7
    d1_m16 = exact_d1_fast(M16, max_d=6)
    assert d1_m16 in (-1, 3) and d1_m16 != 4

    # Generalized Khrapchenko (Koutsoupias) vs classical Khrapchenko on ASYM_CHAIN_5 & PARITY_4
    kh_asym = classical_khrapchenko(funcs["ASYM_CHAIN_5"][1], 5)
    kout_asym = koutsoupias_spectral_bound(funcs["ASYM_CHAIN_5"][1], 5)
    assert kout_asym > 2.5 * kh_asym
    assert abs(kout_asym - 5.0) < 1e-6

    kout_p4 = koutsoupias_spectral_bound(funcs["PARITY_4"][1], 4)
    assert abs(kout_p4 - 16.0) < 1e-6

    # Razborov rank certifies exact MSP optimality on ODD-FACTOR(K_{3,3}) (9.0 == mSP_F2) and MAJ_3 (3.0 == mSP_F3)
    n9, tt9 = funcs["ODD-FACTOR(K_{3,3})"]
    M_k33, L_k33, t_k33 = build_odd_factor_msp_f2(6, k33_edges())
    assert len(M_k33) == 9 and verify_msp(M_k33, L_k33, t_k33, 2, n9, tt9) == (True, 0)
    a9, b9 = minterms_and_maxterms(tt9, n9)
    Q9 = build_hamming1_matrix(a9, b9, n9).astype(np.int64)
    assert abs(razborov_rank_measure(Q9, a9, b9, n9, 2, monotone=True) - 9.0) < 1e-9

    a3, b3 = minterms_and_maxterms(funcs["MAJ_3"][1], 3)
    C3 = np.array([[(x & (~y)).bit_count() % 3 for y in b3] for x in a3], dtype=np.int64)
    assert abs(razborov_rank_measure(C3, a3, b3, 3, 3, monotone=True) - 3.0) < 1e-9
    assert abs(razborov_rank_measure(C3, a3, b3, 3, 3, monotone=False, combine_nonmon_coord=True) - 1.5) < 1e-9


def test_wave47_json_schema_kg_nodes_and_verdicts() -> None:
    assert WAVE47_JSON.exists(), f"Missing {WAVE47_JSON}"
    payload = json.loads(WAVE47_JSON.read_text(encoding="utf-8"))

    assert payload["wave"] == 47
    assert payload["frontier_id"] == "F1-karchmer-wigderson"
    assert payload["count"] == 10
    assert len(payload["hypotheses"]) == 10

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    kg_data = yaml.load(KG_YAML.read_text(encoding="utf-8"), Loader=loader)
    valid_kg_ids = {node["id"] for node in kg_data["nodes"]}

    required_keys = {
        "id",
        "wave",
        "date",
        "title",
        "domain",
        "hypothesis",
        "oracle",
        "status",
        "outcome_summary",
        "metrics",
        "revisited_nodes",
        "elapsed_ms",
    }
    ids = [h["id"] for h in payload["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(503, 513)]

    by_id = {h["id"]: h for h in payload["hypotheses"]}
    for h in payload["hypotheses"]:
        assert required_keys.issubset(h.keys())
        assert h["wave"] == 47
        assert h["date"] == "2026-12-25"
        assert h["domain"] in VALID_DOMAINS
        assert h["status"] in VALID_STATUSES
        assert isinstance(h["revisited_nodes"], list) and len(h["revisited_nodes"]) >= 1
        for nid in h["revisited_nodes"]:
            assert nid in valid_kg_ids, f"Invalid KG node id in {h['id']}: {nid}"
        assert math.isfinite(float(h["elapsed_ms"])) and float(h["elapsed_ms"]) >= 0.0

    # Key verified scientific findings across H-503..H-512
    assert by_id["H-503"]["status"] == "confirmed"
    assert by_id["H-503"]["metrics"]["maj5_exact_kw_plus_depth"] == 5
    assert by_id["H-504"]["status"] == "refuted"
    assert by_id["H-504"]["metrics"]["any_nonmonotone_depth_saving"] is False
    assert by_id["H-504"]["metrics"]["asym_chain_5_size_depth_tradeoff"] is True
    asym_row = by_id["H-504"]["metrics"]["per_function"]["ASYM_CHAIN_5"]
    assert asym_row["exact_min_leaves_L_plus"] == 5
    assert asym_row["exact_min_depth_at_L_plus"] == 4
    assert asym_row["exact_min_leaves_at_D_plus"] == 6
    assert by_id["H-504"]["metrics"]["per_function"]["T_2_4"]["exact_min_depth_at_L_plus"] == 3
    assert by_id["H-504"]["metrics"]["per_function"]["MAJ3_OR_AND2"]["exact_min_depth_at_L_plus"] == 3
    assert by_id["H-505"]["status"] == "surprising_twist"
    assert by_id["H-505"]["metrics"]["two_way_field_separation"] is True
    assert by_id["H-506"]["status"] == "surprising_twist"
    assert by_id["H-506"]["metrics"]["CLIQUE(4,3)"]["msp_f2_size"] == 6
    assert by_id["H-507"]["status"] == "confirmed"
    assert by_id["H-507"]["metrics"]["k33_exact_optimality_certified"] is True
    assert by_id["H-507"]["metrics"]["hierarchy_violations"] == 0
    assert by_id["H-508"]["status"] == "refuted"
    assert by_id["H-508"]["metrics"]["parity_xor2_o1_collapse"] is True
    assert by_id["H-509"]["status"] == "confirmed"
    assert by_id["H-509"]["metrics"]["all_depth_additive"] is True
    assert by_id["H-509"]["metrics"]["all_kout_multiplicative"] is True
    assert by_id["H-510"]["status"] == "refuted"
    assert by_id["H-510"]["metrics"]["max_ratio"] > 4.0
    assert by_id["H-511"]["status"] == "confirmed"
    assert by_id["H-511"]["metrics"]["all_parity_sp_verified"] is True
    assert by_id["H-512"]["status"] == "confirmed"
    assert by_id["H-512"]["metrics"]["inequality_violations"] == 0


def test_lean_karchmer_wigderson_hygiene_and_zero_collisions() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.agent_gate import scan_lean_source, strip_lean_comments

    assert LEAN_KW_FILE.exists(), f"Missing {LEAN_KW_FILE}"
    lean_text = LEAN_KW_FILE.read_text(encoding="utf-8")

    # Zero forbidden TCB patterns (sorry, admit, native_decide, custom axiom, unsafe, autoImplicit true)
    assert scan_lean_source(lean_text, rel_label="lean/PnpLab/KarchmerWigderson.lean") == []

    cleaned = strip_lean_comments(lean_text)
    assert "#print axioms" not in cleaned
    assert "#print axioms" not in lean_text

    public_thms = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", cleaned, flags=re.M)
    assert len(public_thms) >= 12
    for req in REQUIRED_LEAN_THEOREMS:
        assert req in public_thms, f"Missing required Lean theorem: {req}"

    # Strictest union regex matching Waves 37-43 (both raw & comment-stripped, including private)
    strict_re = re.compile(
        r"^\s*(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
        r"(?:theorem|lemma|def|abbrev|structure|inductive|class|axiom)\s+([A-Za-z_][A-Za-z0-9_']*)",
        flags=re.M,
    )
    my_syms = set(strict_re.findall(lean_text)) | set(strict_re.findall(cleaned))
    assert len(my_syms) >= 19
    for sym in my_syms:
        assert sym.startswith(("c7kw_", "C7KW")), f"Unprefixed Lean symbol: {sym}"

    for other in sorted(LEAN_DIR.glob("*.lean")):
        if other.name == "KarchmerWigderson.lean":
            continue
        other_text = other.read_text(encoding="utf-8")
        other_syms = set(strict_re.findall(other_text))
        assert my_syms.isdisjoint(other_syms), (
            f"Lean symbol collision with {other.name}: {my_syms & other_syms}"
        )
