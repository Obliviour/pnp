"""Wave 36 (Campaign 4 Deep Strike, Track 2) Verification Suite (`H-373` .. `H-382`).

Fast (< 2.0s), deterministic, zero-float exact verification of:
- All 10 hypotheses `H-373` .. `H-382` in `data/campaign_4_strike/wave_36.json`,
- Every saved exact-Z, exact-Q (Fraction), and F_2 champion witness (`<3,3,3>`, `Zorn`, `UT5`,
  `2x2`/`3x3` Jordan, `UT6`, `so_3`, `so_4`, `Sym3` Jordan, `<3,3,4>`, `<2,2,2>`, `adj3_polar`),
- Live zero-float `UT6` unimodular substitution LB certificate (`>= 39`) and Schönhage `(5, 5)`
  exact `Z[eps, eps^{-1}]` Laurent border-rank verifier (`26 < 41`, saving 15 muls),
- Static Lean 4 TCB hygiene via `agent_gate.scan_lean_source` + SHA-256 + `#print axioms` audit
  of `lean/PnpLab/TensorDeepStrike.lean` (no `lake` subprocess calls in pytest).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    build_rect_matmul_tensor,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.algebraic.wave06_algebraic_and_int_lifting import (
    verify_tensor_scheme_Q,
)
from pnp_lab.case_studies.algebraic.wave16_tensor_frontiers import (
    build_jordan_3x3_tensor,
)
from pnp_lab.case_studies.algebraic.wave21_border_rank_algebras import (
    build_jordan_2x2_tensor,
)
from pnp_lab.case_studies.algebraic.wave26_final_tensor_frontier import (
    build_ut5_mul_tensor,
)
from pnp_lab.case_studies.algebraic.wave31_tensor_depth_sprint import (
    build_zorn_split_octonion_tensor,
    v2_int,
    verify_substitution_certificate,
)
from pnp_lab.case_studies.algebraic.wave36_tensor_deep_strike import (
    build_adj3_polar_tensor,
    build_cross3_tensor,
    build_so4_bracket_tensor,
    build_sym3_jordan_tensor,
    build_ut6_mul_tensor,
    verify_schonhage_laurent_exact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE36_JSON = REPO_ROOT / "data" / "campaign_4_strike" / "wave_36.json"
LEAN_FILE = REPO_ROOT / "lean" / "PnpLab" / "TensorDeepStrike.lean"
AGENT_GATE_PY = REPO_ROOT / "scripts" / "agent_gate.py"


def _load_agent_gate():
    spec = importlib.util.spec_from_file_location("pnp_agent_gate_w36", AGENT_GATE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def wave36_data() -> Dict[str, Any]:
    assert WAVE36_JSON.exists(), f"Missing {WAVE36_JSON}"
    return json.loads(WAVE36_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def hyps(wave36_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {h["id"]: h for h in wave36_data["hypotheses"]}


def _arr(scheme: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array(scheme["U"], dtype=np.int64),
        np.array(scheme["V"], dtype=np.int64),
        np.array(scheme["W"], dtype=np.int64),
    )


def _nnz3(U: np.ndarray, V: np.ndarray, W: np.ndarray) -> int:
    return int(np.count_nonzero(U) + np.count_nonzero(V) + np.count_nonzero(W))


def _max_abs3(U: np.ndarray, V: np.ndarray, W: np.ndarray) -> int:
    return max(int(np.max(np.abs(U))), int(np.max(np.abs(V))), int(np.max(np.abs(W))))


def test_wave36_json_schema_and_all_10_hypotheses(
    wave36_data: Dict[str, Any], hyps: Dict[str, Dict[str, Any]]
) -> None:
    assert wave36_data["wave"] == 36
    assert wave36_data["campaign"] == "campaign_4_strike"
    assert wave36_data["hypotheses_count"] == 10
    expected_ids = [f"H-{k}" for k in range(373, 383)]
    assert sorted(hyps.keys()) == expected_ids
    allowed_verdicts = {"confirmed", "partial", "surprising_twist", "refuted"}
    for hid in expected_ids:
        assert hyps[hid]["status"] in allowed_verdicts
        assert hyps[hid]["verdict_explanation"]


def test_h373_mat333_unit_z_rank23_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-373"]["metrics"]
    U, V, W = _arr(m["champion_exact_Z_scheme"])
    assert U.shape == (23, 9) and V.shape == (23, 9) and W.shape == (23, 9)
    assert _max_abs3(U, V, W) <= 1
    assert verify_tensor_scheme(U, V, W, build_rect_matmul_tensor(3, 3, 3), p=None)
    assert _nnz3(U, V, W) == m["best_nnz"] <= 141
    assert m["best_deg_collinear"] > 0


def test_h374_zorn_rank22_nnz150_and_f2_rank21_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-374"]["metrics"]
    TZ = build_zorn_split_octonion_tensor()
    U, V, W = _arr(m["champion_exact_Z_scheme"])
    assert U.shape == (m["best_exact_Z_rank"], 8)
    assert U.shape[0] <= 22
    assert _max_abs3(U, V, W) <= 1
    assert verify_tensor_scheme(U, V, W, TZ, p=None)
    assert _nnz3(U, V, W) == m["best_exact_Z_nnz"] == 150 < 154

    Uf, Vf, Wf = _arr(m["champion_f2_scheme"])
    assert Uf.shape[0] == m["f2_best_rank"] <= 21
    assert verify_tensor_scheme(Uf % 2, Vf % 2, Wf % 2, TZ, p=2)


def test_h375_ut5_champion_and_koszul_dominance(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-375"]["metrics"]
    U, V, W = _arr(m["champion_exact_Z_scheme"])
    assert U.shape == (m["ut5_best_exact_Z_rank"], 15)
    assert U.shape[0] <= 32
    assert _max_abs3(U, V, W) <= 1
    assert verify_tensor_scheme(U, V, W, build_ut5_mul_tensor(), p=None)
    assert _nnz3(U, V, W) == m["ut5_best_exact_Z_nnz"] <= 146
    assert m["t21_proven_lb"] == 15
    assert m["ut5_proven_lb"] == 29
    assert max(v["lb"] for v in m["t21_koszul_K1"].values()) < m["t21_proven_lb"]
    assert max(v["lb"] for v in m["t21_koszul_K2"].values()) < m["t21_proven_lb"]


def test_h376_jordan_mod2_commutator_identity_and_quarter_wall(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-376"]["metrics"]
    assert hyps["H-376"]["status"] == "confirmed"
    assert m["quarter_denominator_wall_intact"] is True

    # Live mod-2 exact identity AB + BA === [A, B] (mod 2) for 2x2 and 3x3
    T_j2 = build_jordan_2x2_tensor()
    T_m2 = build_rect_matmul_tensor(2, 2, 2)
    T_c2 = T_m2 - T_m2.transpose(1, 0, 2)
    assert np.array_equal(T_j2 % 2, T_c2 % 2)
    T_j3 = build_jordan_3x3_tensor()
    T_m3 = build_rect_matmul_tensor(3, 3, 3)
    T_c3 = T_m3 - T_m3.transpose(1, 0, 2)
    assert np.array_equal(T_j3 % 2, T_c3 % 2)

    # Exact Fraction verification of saved 2x2 R=6 Q-witness
    w = m["jordan2_r6_sample_witness"]
    assert w["rank"] == 6
    denom = int(w["denom"])
    assert v2_int(denom) >= 2
    rmode = w["rational_mode"]
    Uq = [[Fraction(x, denom if rmode == "U" else 1) for x in row] for row in w["U"]]
    Vq = [[Fraction(x, denom if rmode == "V" else 1) for x in row] for row in w["V"]]
    Wq = [[Fraction(x, denom if rmode == "W" else 1) for x in row] for row in w["W"]]
    assert verify_tensor_scheme_Q(Uq, Vq, Wq, T_j2)
    assert m["jordan2_r6_nonsymmetric_UV_count"] >= 1
    assert m["jordan3_le22_nonsymmetric_UV_count"] >= 1


def test_h377_ut6_first_compression_and_live_substitution_lb(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-377"]["metrics"]
    T_ut6 = build_ut6_mul_tensor()
    assert T_ut6.shape == (21, 21, 21)

    # Live exact verification of unimodular substitution LB >= 39 over ALL fields!
    ver = verify_substitution_certificate(T_ut6, m["ut6_substitution_certificate"])
    assert ver["valid"] is True
    assert ver["proven_lower_bound_all_fields"] == 39
    assert m["ut6_intermediate_exact_332_verified"] is True

    # Exact verification of compressed UT6 unit-Z scheme (52 < 56!)
    U, V, W = _arr(m["champion_exact_Z_scheme"])
    assert U.shape == (m["ut6_best_exact_Z_rank"], 21)
    assert U.shape[0] <= 52 < 56
    assert _max_abs3(U, V, W) <= 1
    assert verify_tensor_scheme(U, V, W, T_ut6, p=None)
    assert _nnz3(U, V, W) == m["ut6_best_exact_Z_nnz"]

    curve = m["ut_n_compression_curve"]
    assert [c["n"] for c in curve] == [3, 4, 5, 6]
    assert [c["savings_sb_minus_R"] for c in curve] == [0, 1, 3, 56 - U.shape[0]]


def test_h378_schonhage_parametric_laurent_55_live_exact(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-378"]["metrics"]
    assert hyps["H-378"]["status"] == "confirmed"
    assert m["all_witnesses_verified_exact"] is True
    assert m["m5_p5_border_rank"] == 26
    assert m["m5_p5_schoolbook"] == 41
    assert m["m5_p5_saved"] == 15

    # Live exact integer verification of (3,3), (4,4), (4,5), (5,5) with ZERO negative poles!
    for m_dim, p_dim, exp_br, exp_save in ((3, 3, 10, 3), (4, 4, 17, 8), (4, 5, 21, 11), (5, 5, 26, 15)):
        res = verify_schonhage_laurent_exact(m_dim, p_dim)
        assert res["verified_exact"] is True
        assert res["neg_powers_identically_zero"] is True
        assert res["eps0_matches_target_identically"] is True
        assert res["border_rank"] == exp_br
        assert res["multiplications_saved"] == exp_save
        assert res["max_abs_coeff"] <= 1


def test_h379_so3_so4_2adic_splitting_and_sym3_jordan_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-379"]["metrics"]
    assert hyps["H-379"]["status"] == "surprising_twist"

    # 1. so_3 exact unit-Z rank 5
    U3, V3, W3 = _arr(m["so3"]["champion_exact_Z_scheme"])
    assert U3.shape == (5, 3) and _max_abs3(U3, V3, W3) <= 1
    assert verify_tensor_scheme(U3, V3, W3, build_cross3_tensor(), p=None)
    assert _nnz3(U3, V3, W3) == m["so3"]["exact_Z_nnz"] == 24

    # 2. so_4: 2 * [A, B] exact unit-Z rank 10 AND pure-Z denom=1 rank <= 14
    T_so4 = build_so4_bracket_tensor()
    U4s, V4s, W4s = _arr(m["so4"]["champion_scaled2_rank10_scheme"])
    assert U4s.shape == (10, 6) and _max_abs3(U4s, V4s, W4s) <= 1
    assert verify_tensor_scheme(U4s, V4s, W4s, 2 * T_so4, p=None)

    U4z, V4z, W4z = _arr(m["so4"]["champion_pure_Z_scheme"])
    assert U4z.shape[0] == m["so4"]["pure_Z_denom1_best_rank"] <= 14
    assert verify_tensor_scheme(U4z, V4z, W4z, T_so4, p=None)
    assert m["so4"]["F3_best_rank"] == 10 and m["so4"]["F2_best_rank"] > 10

    # 3. Sym3 Jordan exact denom=1 rank 13 (slashing schoolbook 27 -> 13!)
    T_sym3 = build_sym3_jordan_tensor()
    Uy, Vy, Wy = _arr(m["sym3_jordan"]["champion_exact_Z_scheme"])
    assert Uy.shape == (13, 6) and V3.shape[1] == 3
    assert verify_tensor_scheme(Uy, Vy, Wy, T_sym3, p=None)
    assert _nnz3(Uy, Vy, Wy) == m["sym3_jordan"]["exact_Z_denom1_nnz"] == 75


def test_h380_rect_334_exact_z_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-380"]["metrics"]
    U, V, W = _arr(m["champion_exact_Z_scheme"])
    assert U.shape == (m["best_exact_Z_rank"], 9) and V.shape[1] == 12 and W.shape[1] == 12
    assert _max_abs3(U, V, W) <= 1
    assert verify_tensor_scheme(U, V, W, build_rect_matmul_tensor(3, 3, 4), p=None)
    assert _nnz3(U, V, W) == m["best_exact_Z_nnz"] <= 204


def test_h381_mat222_strassen_floor_and_adj3_polar_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-381"]["metrics"]
    assert hyps["H-381"]["status"] == "confirmed"
    c = m["mat222_census"]
    assert c["schemes_mined"] == 100
    assert c["sub_36_count"] == 0
    assert c["strassen_nnz36_floor_sharp"] is True
    U2, V2, W2 = _arr(c["champion_nnz36_scheme"])
    assert U2.shape == (7, 4) and _max_abs3(U2, V2, W2) <= 1
    assert _nnz3(U2, V2, W2) == 36
    assert verify_tensor_scheme(U2, V2, W2, build_rect_matmul_tensor(2, 2, 2), p=None)

    adj = m["adj3_polar"]
    Ua, Va, Wa = _arr(adj["champion_exact_Z_scheme"])
    assert Ua.shape == (adj["exact_Z_best_rank"], 9)
    assert Ua.shape[0] <= 26 < 36
    assert _max_abs3(Ua, Va, Wa) <= 1
    assert verify_tensor_scheme(Ua, Va, Wa, build_adj3_polar_tensor(), p=None)
    assert _nnz3(Ua, Va, Wa) == adj["exact_Z_best_nnz"]


def test_h382_lean_tensor_deep_strike_tcb_hygiene_and_audit(hyps: Dict[str, Dict[str, Any]]) -> None:
    assert LEAN_FILE.exists(), f"Missing {LEAN_FILE}"
    raw_bytes = LEAN_FILE.read_bytes()
    text = raw_bytes.decode("utf-8")

    # Official repo TCB hygiene scan via scripts/agent_gate.py (zero sorry, admit, axiom, native_decide, etc.)
    gate = _load_agent_gate()
    tcb_errors = gate.scan_lean_source(text, "lean/PnpLab/TensorDeepStrike.lean")
    assert tcb_errors == [], f"TCB violations: {tcb_errors}"
    assert "#print axioms" not in gate.strip_lean_comments(text)
    assert "Classical.choice" not in gate.strip_lean_comments(text)

    m = hyps["H-382"]["metrics"]
    assert hyps["H-382"]["status"] == "confirmed"
    assert hashlib.sha256(raw_bytes).hexdigest() == m["module_sha256"]
    assert m["standalone_compile_exit_code"] == 0
    assert m["warnings_count"] == 0
    assert m["zero_sorry"] is True
    assert m["zero_classical_choice"] is True
    assert m["zero_native_decide"] is True
    assert m["zero_custom_axioms"] is True

    required_theorems = [
        "PnpLab.mat222_int_rank_ge_6",
        "PnpLab.mat222_scaled_int_rank_ge_7",
        "PnpLab.mat222_int_rank_ge_7",
        "PnpLab.ut4_int_rank_ge_18",
        "PnpLab.ut4_int_rank_ge_19",
        "PnpLab.cross3_int_rank_ge_5",
        "PnpLab.cross3_fast5_correct",
        "PnpLab.cross3_fast5_scheme_correct",
        "PnpLab.so4_scaled2_fast10_correct",
        "PnpLab.sym3_jordan_fast13_correct",
        "PnpLab.zorn_octonion_fast22_nnz150_correct",
    ]
    allowed_axioms = {"propext", "Quot.sound"}
    for full_name in required_theorems:
        assert full_name in m["exported_theorems"], f"Missing exported theorem {full_name}"
        short = full_name.split(".")[-1]
        assert f"theorem {short}" in text, f"Missing theorem {short} in {LEAN_FILE}"
        assert full_name in m["axiom_audit"], f"Missing axiom audit entry for {full_name}"
        assert set(m["axiom_audit"][full_name]).issubset(allowed_axioms), (
            f"Unexpected axioms for {full_name}: {m['axiom_audit'][full_name]}"
        )
