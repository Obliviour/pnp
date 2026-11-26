"""Wave 31 (Campaign 3, Option 1) Verification Suite (`H-323` .. `H-332`).

Fast (< 2.0s), deterministic, zero-float exact verification of:
- C99 2-plus tunnel flip-graph engine (`c_z_tunnel_flipgraph.c`: fg2t, fgzt, fgzk, fgpt),
- Every saved exact-Z and F_p champion witness in `data/campaign_3_depth/wave_31.json`,
- Live Peirce GL_8(F_p) Zorn-to-Octonion isomorphism pullbacks for p = 3, 5, 7 at rank 22,
- Independent zero-float symbolic substitution lower-bound certificate engine (`H-331`),
- Static TCB hygiene & SHA-256 integrity of `lean/PnpLab/DepthOption1.lean` (`H-332`, no `lake` calls).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    build_rect_matmul_tensor,
    get_rect_schoolbook_scheme,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.algebraic.wave11_c_int_tensors import (
    build_octonion_mul_tensor,
)
from pnp_lab.case_studies.algebraic.wave16_tensor_frontiers import (
    build_jordan_3x3_tensor,
)
from pnp_lab.case_studies.algebraic.wave26_final_tensor_frontier import (
    build_ut5_mul_tensor,
)
from pnp_lab.case_studies.algebraic.wave31_tensor_depth_sprint import (
    build_substitution_certificates,
    build_zorn_split_octonion_tensor,
    compile_and_load_c_tunnel_flipgraph,
    exact_int_det,
    find_octonion_zorn_isomorphism_mod_p,
    run_c_fg2t_tunnel,
    run_c_fgpt_tunnel,
    run_c_fgzk_tunnel,
    run_c_fgzt_tunnel_rank,
    v2_int,
    verify_substitution_certificate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE31_JSON = REPO_ROOT / "data" / "campaign_3_depth" / "wave_31.json"
LEAN_FILE = REPO_ROOT / "lean" / "PnpLab" / "DepthOption1.lean"
C_SRC_FILE = (
    REPO_ROOT / "src" / "pnp_lab" / "case_studies" / "algebraic" / "c_z_tunnel_flipgraph.c"
)


@pytest.fixture(scope="module")
def wave31_data() -> Dict[str, Any]:
    assert WAVE31_JSON.exists(), f"Missing {WAVE31_JSON}"
    return json.loads(WAVE31_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def hyps(wave31_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {h["id"]: h for h in wave31_data["hypotheses"]}


def _arr(scheme: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array(scheme["U"], dtype=np.int64),
        np.array(scheme["V"], dtype=np.int64),
        np.array(scheme["W"], dtype=np.int64),
    )


def test_wave31_json_schema_and_all_10_hypotheses(
    wave31_data: Dict[str, Any], hyps: Dict[str, Dict[str, Any]]
) -> None:
    assert wave31_data["wave"] == 31
    assert wave31_data["hypotheses_count"] == 10
    expected_ids = [f"H-{k}" for k in range(323, 333)]
    assert sorted(hyps.keys()) == expected_ids
    allowed_verdicts = {"confirmed", "partial", "surprising_twist", "refuted"}
    for hid in expected_ids:
        assert hyps[hid]["status"] in allowed_verdicts
        assert hyps[hid]["verdict_explanation"]


def test_c99_tunnel_engine_all_four_backends_on_2x2_matmul() -> None:
    assert C_SRC_FILE.exists()
    compile_and_load_c_tunnel_flipgraph()
    T2 = build_rect_matmul_tensor(2, 2, 2)
    U8, V8, W8 = get_rect_schoolbook_scheme(2, 2, 2)

    r2 = run_c_fg2t_tunnel(U8 % 2, V8 % 2, W8 % 2, T2, max_steps=6000, target_rank=7, seed=42)
    assert r2.verified and r2.best_rank == 7

    rz = run_c_fgzt_tunnel_rank(
        U8, V8, W8, T2, max_steps=12000, target_rank=7, sparsity_tournament=1, seed=43
    )
    assert rz.verified and rz.best_rank == 7

    rzk = run_c_fgzk_tunnel(
        U8, V8, W8, T2, max_ku=2, max_kv=2, max_kw=2, max_steps=8000, target_rank=7, sparsity_tournament=1, seed=44
    )
    assert rzk.verified and rzk.best_rank == 7

    rp = run_c_fgpt_tunnel(3, U8 % 3, V8 % 3, W8 % 3, T2, max_steps=16000, target_rank=7, seed=45)
    assert rp.verified and rp.best_rank == 7


def test_h323_ut5_champion_exact_z_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-323"]["metrics"]
    U, V, W = _arr(m["champion_exact_Z_scheme"])
    T_ut5 = build_ut5_mul_tensor()
    assert U.shape == (32, 15) and V.shape == (32, 15) and W.shape == (32, 15)
    assert verify_tensor_scheme(U, V, W, T_ut5, p=None)
    nnz = int(np.count_nonzero(U) + np.count_nonzero(V) + np.count_nonzero(W))
    assert nnz == m["best_ut5_exact_Z_nnz"] < 161
    assert max(int(np.max(np.abs(U))), int(np.max(np.abs(V))), int(np.max(np.abs(W)))) <= 1


def test_h324_jordan3_denom_wall_and_jordan2_shift(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-324"]["metrics"]
    assert v2_int(1) == 0 and v2_int(2) == 1 and v2_int(4) == 2 and v2_int(8) == 3
    j2 = m["jordan2_analysis"]
    assert j2["unit_Z_K1_best_rank"] == 8
    assert j2["bounded_Z_K2_best_rank"] == 7
    U, V, W = _arr(m["champion_pure_Z_denom1_scheme"])
    T_jor3 = build_jordan_3x3_tensor()
    assert U.shape[0] == m["best_pure_Z_denom1_rank"] <= 23
    assert verify_tensor_scheme(U, V, W, T_jor3, p=None)


def test_h325_h326_rect_334_and_344_exact_z_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    # H-325 <3,3,4> exact unit-Z rank-30 nnz=204 (< 225!)
    m325 = hyps["H-325"]["metrics"]
    U, V, W = _arr(m325["champion_exact_Z_scheme"])
    assert U.shape == (m325["best_exact_Z_rank"], 9)
    assert verify_tensor_scheme(U, V, W, build_rect_matmul_tensor(3, 3, 4), p=None)
    nnz = int(np.count_nonzero(U) + np.count_nonzero(V) + np.count_nonzero(W))
    assert nnz == m325["best_exact_Z_nnz"] < 225

    # H-326 <3,4,4> exact unit-Z
    m326 = hyps["H-326"]["metrics"]
    U4, V4, W4 = _arr(m326["champion_exact_Z_scheme"])
    assert U4.shape == (m326["best_exact_Z_rank"], 12)
    assert verify_tensor_scheme(U4, V4, W4, build_rect_matmul_tensor(3, 4, 4), p=None)


def test_h327_sub147_nnz141_3x3_champion_exact_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-327"]["metrics"]
    assert hyps["H-327"]["status"] == "confirmed"
    U, V, W = _arr(m["champion_exact_Z_scheme"])
    assert U.shape == (23, 9) and V.shape == (23, 9) and W.shape == (23, 9)
    assert max(int(np.max(np.abs(U))), int(np.max(np.abs(V))), int(np.max(np.abs(W)))) <= 1
    assert verify_tensor_scheme(U, V, W, build_rect_matmul_tensor(3, 3, 3), p=None)
    nnz = int(np.count_nonzero(U) + np.count_nonzero(V) + np.count_nonzero(W))
    assert nnz == m["best_nnz"] == 141
    assert m["best_deg_collinear"] > 0


def test_h328_laderman_island_2plus_bridge_separation(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-328"]["metrics"]
    assert hyps["H-328"]["status"] == "confirmed"
    assert m["distinct_rank23_schemes_sampled"] >= 30
    assert m["laderman_mod2_initial_deg"] == 0
    assert m["laderman_2plus_bridge"]["escaped_connected_pos_deg"] > 0
    assert m["laderman_escaped_into_connected_component"] is True


def test_h329_new_rectangular_frontiers_245_and_335_verified(hyps: Dict[str, Dict[str, Any]]) -> None:
    m245 = hyps["H-329"]["metrics"]["rect_245"]
    U1, V1, W1 = _arr(m245["champion_exact_Z_scheme"])
    assert U1.shape == (33, 8) and V1.shape == (33, 20) and W1.shape == (33, 10)
    assert max(int(np.max(np.abs(U1))), int(np.max(np.abs(V1))), int(np.max(np.abs(W1)))) <= 1
    assert verify_tensor_scheme(U1, V1, W1, build_rect_matmul_tensor(2, 4, 5), p=None)

    m335 = hyps["H-329"]["metrics"]["rect_335"]
    U2, V2, W2 = _arr(m335["champion_exact_Z_scheme"])
    assert U2.shape == (m335["best_exact_Z_rank"], 9)
    assert verify_tensor_scheme(U2, V2, W2, build_rect_matmul_tensor(3, 3, 5), p=None)


def test_h330_zorn_rank22_and_live_octonion_fp_pullbacks(hyps: Dict[str, Dict[str, Any]]) -> None:
    m = hyps["H-330"]["metrics"]
    Uz, Vz, Wz = _arr(m["champion_zorn_exact_unitZ_scheme"])
    TZ = build_zorn_split_octonion_tensor()
    TO = build_octonion_mul_tensor()

    # Exact unit-{-1,0,+1} Zorn(Z) rank-22 witness verified over Z!
    assert Uz.shape == (22, 8) and Vz.shape == (22, 8) and Wz.shape == (22, 8)
    assert max(int(np.max(np.abs(Uz))), int(np.max(np.abs(Vz))), int(np.max(np.abs(Wz)))) <= 1
    assert verify_tensor_scheme(Uz, Vz, Wz, TZ, p=None)

    # Live Peirce GL_8(F_p) pullback verifies Octonions O at rank 22 over F_3, F_5, F_7!
    for p in (3, 5, 7):
        M, Minv = find_octonion_zorn_isomorphism_mod_p(p)
        Uo = (Uz @ Minv.T) % p
        Vo = (Vz @ Minv.T) % p
        Wo = (Wz @ M) % p
        assert verify_tensor_scheme(Uo, Vo, Wo, TO, p=p)
        assert m["zorn_finite_field_spectrum"][f"F_{p}"]["best_rank"] <= 22

    # Definite Octonion champion also verified over Z
    Ud, Vd, Wd = _arr(m["champion_exact_Z_scheme"])
    assert verify_tensor_scheme(Ud, Vd, Wd, TO, p=None)


def test_h331_symbolic_substitution_certificate_engine_and_tamper_rejection() -> None:
    assert exact_int_det([[1, 2], [3, 5]]) == -1
    certs = build_substitution_certificates()
    assert len(certs) == 6
    for name, spec in certs.items():
        ver = verify_substitution_certificate(spec["tensor"], spec["cert"])
        assert ver["valid"], f"Certificate {name} failed: {ver}"
        assert ver["proven_lower_bound_all_fields"] == spec["expected_lb"]

    # Negative check: tampering with Bini's isolation set Z must be rejected!
    bad_bini = json.loads(json.dumps(certs["Bini_3x4x4"]["cert"]))
    bad_bini["steps"][0]["Z"] = [1]
    bad_ver = verify_substitution_certificate(certs["Bini_3x4x4"]["tensor"], bad_bini)
    assert not bad_ver["valid"]


def test_h332_lean_depth_option1_static_tcb_hygiene_and_sha(hyps: Dict[str, Dict[str, Any]]) -> None:
    assert LEAN_FILE.exists(), f"Missing {LEAN_FILE}"
    raw_bytes = LEAN_FILE.read_bytes()
    text = raw_bytes.decode("utf-8")

    # Zero forbidden TCB tokens (strip comments first to avoid false matches in docstrings)
    code_only = re.sub(r"/-.*?-/", "", text, flags=re.S)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    for forbidden in (
        r"\bsorry\b",
        r"\badmit\b",
        r"\bnative_decide\b",
        r"\baxiom\b",
        r"\bunsafe\b",
        r"@\[implemented_by",
        r"@\[extern",
        r"#print\s+axioms",
        r"Classical\.choice",
    ):
        assert re.search(forbidden, code_only) is None, f"Forbidden token {forbidden} in {LEAN_FILE}"

    m = hyps["H-332"]["metrics"]
    assert hyps["H-332"]["status"] == "confirmed"
    assert hashlib.sha256(raw_bytes).hexdigest() == m["module_sha256"]
    assert m["standalone_compile_exit_code"] == 0
    assert m["warnings_count"] == 0
    assert m["zero_classical_choice"] is True

    for full_name in m["exported_theorems"]:
        short = full_name.split(".")[-1]
        assert f"theorem {short}" in text, f"Missing theorem {short} in {LEAN_FILE}"
        assert m["axiom_audit"][full_name] == ["propext", "Quot.sound"]
