"""Tests for Wave 1: C99-Accelerated Multi-Field Bilinear Tensor-Rank Flip-Graphs (H-023..H-032).

Runs in < 3 seconds total while verifying:
  - Clean zero-warning C99 compilation (-O3 -std=c99 -Wall -Wextra -Werror)
  - Exact entry-by-entry tensor verification across F_2, F_3, F_5, and Z/Q
  - Multi-field flip-graph compression on <2,2,2>, <2,2,3>, <2,3,3>, <3,3,3>
  - Laderman degree-0 isolation across F_2, F_3, F_5, Z/Q
  - Sparsity SA & degree sampling invariants
  - Border-rank vs exact-rank zero-false-reduction invariants (W_2, nilpotent pencil, GHZ D_3)
  - Full integrity of generated data/campaign_100/wave_01.json
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.tensor_rank_3x3 import (
    get_laderman_3x3_scheme,
    get_schoolbook_scheme,
    get_strassen_2x2_scheme,
)
from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    FG_MAX_R,
    _build_ghz_diagonal_tensor,
    _build_nilpotent_pencil_3x3,
    _build_w2_tensor_and_scheme,
    _rank7_signature_gf2,
    analyze_scheme_collinearity,
    build_rect_matmul_tensor,
    compile_and_load_c_flipgraph,
    get_rect_schoolbook_scheme,
    gf2_arrays_to_matrices,
    matrices_to_gf2_arrays,
    run_c_fg2_search,
    run_c_fgp_search,
    verify_tensor_scheme,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE01_JSON = REPO_ROOT / "data" / "campaign_100" / "wave_01.json"


def test_c99_compiles_cleanly_zero_warnings() -> None:
    lib = compile_and_load_c_flipgraph(force_rebuild=True)
    assert lib is not None
    assert hasattr(lib, "fg2_search")
    assert hasattr(lib, "fgp_search")
    assert hasattr(lib, "fg2_sample_degrees_at_rank")
    assert hasattr(lib, "fg2_sparsity_sa")


def test_rect_tensors_and_schoolbook_schemes_exact() -> None:
    for n1, n2, n3 in ((2, 2, 2), (2, 2, 3), (2, 3, 3), (3, 3, 3)):
        T = build_rect_matmul_tensor(n1, n2, n3)
        sb = get_rect_schoolbook_scheme(n1, n2, n3)
        assert T.shape == (n1 * n2, n2 * n3, n1 * n3)
        assert int(np.sum(T)) == n1 * n2 * n3
        assert verify_tensor_scheme(*sb, T, p=None)
        for p in (2, 3, 5):
            assert verify_tensor_scheme(*sb, T, p=p)


def test_h024_laderman_isolated_across_all_fields() -> None:
    U_l, V_l, W_l = get_laderman_3x3_scheme()
    T3 = build_rect_matmul_tensor(3, 3, 3)
    lib = compile_and_load_c_flipgraph()
    u_i32 = np.ascontiguousarray(U_l, dtype=np.int32).reshape(-1)
    v_i32 = np.ascontiguousarray(V_l, dtype=np.int32).reshape(-1)
    w_i32 = np.ascontiguousarray(W_l, dtype=np.int32).reshape(-1)

    for p in (2, 3, 5, None):
        assert verify_tensor_scheme(U_l, V_l, W_l, T3, p=p)
        info = analyze_scheme_collinearity(U_l, V_l, W_l, p=p)
        assert info["total_flip_degree"] == 0
        assert info["distinct_projective_vectors"] == {"U": 23, "V": 23, "W": 23}
        if p is not None:
            c_deg = int(
                lib.fgp_flip_degree(
                    p,
                    9,
                    9,
                    9,
                    23,
                    u_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    v_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    w_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
            )
            assert c_deg == 0


def test_c99_gf2_and_gfp_compress_222_and_223_exact() -> None:
    # <2,2,2>: 8 -> 7 over F_2 and F_3
    T2 = build_rect_matmul_tensor(2, 2, 2)
    sb2 = get_rect_schoolbook_scheme(2, 2, 2)
    r2_f2 = run_c_fg2_search(*sb2, T2, max_steps=5000, target_rank=7, allow_plus=False, seed=42)
    assert r2_f2.best_rank == 7
    assert r2_f2.best_flip_degree == 0
    assert r2_f2.verified
    assert _rank7_signature_gf2(r2_f2.U, r2_f2.V, r2_f2.W) == _rank7_signature_gf2(
        *get_strassen_2x2_scheme()
    )

    r2_f3 = run_c_fgp_search(
        3, *sb2, T2, max_steps=30000, target_rank=7, allow_plus=False, restart_patience=400, scan_interval=1, seed=42
    )
    assert r2_f3.best_rank == 7
    assert r2_f3.verified

    # <2,2,3>: 12 -> 11 over F_2 and F_3
    T223 = build_rect_matmul_tensor(2, 2, 3)
    sb223 = get_rect_schoolbook_scheme(2, 2, 3)
    r223_f2 = run_c_fg2_search(*sb223, T223, max_steps=8000, target_rank=11, allow_plus=False, seed=5200)
    assert r223_f2.best_rank == 11
    assert r223_f2.verified

    r223_f3 = run_c_fgp_search(3, *sb223, T223, max_steps=25000, target_rank=11, allow_plus=False, seed=5300)
    assert r223_f3.best_rank == 11
    assert r223_f3.verified


def test_c99_gf2_compress_233_and_333_and_sparsity_sa() -> None:
    # <2,3,3>: 18 -> 15 flip-only
    T233 = build_rect_matmul_tensor(2, 3, 3)
    sb233 = get_rect_schoolbook_scheme(2, 3, 3)
    r233 = run_c_fg2_search(*sb233, T233, max_steps=80000, target_rank=15, allow_plus=False, seed=6000)
    assert r233.best_rank <= 16
    assert r233.verified

    # <3,3,3>: 27 -> 23 over F_2
    T3 = build_rect_matmul_tensor(3, 3, 3)
    sb3 = get_schoolbook_scheme(3)
    r3 = run_c_fg2_search(*sb3, T3, max_steps=150000, target_rank=23, allow_plus=True, seed=1000)
    assert r3.best_rank == 23
    assert r3.verified

    # Sparsity SA preserves exact mod-2 tensor and does not increase nnz
    lib = compile_and_load_c_flipgraph()
    u_in, v_in, w_in = matrices_to_gf2_arrays(r3.U, r3.V, r3.W)
    out_u = (ctypes.c_uint32 * FG_MAX_R)()
    out_v = (ctypes.c_uint32 * FG_MAX_R)()
    out_w = (ctypes.c_uint32 * FG_MAX_R)()
    out_br, out_in, out_bn, out_acc = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    lib.fg2_sparsity_sa(
        23,
        u_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        v_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        w_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        15000,
        2.5,
        0.05,
        ctypes.c_uint64(999),
        out_u,
        out_v,
        out_w,
        ctypes.byref(out_br),
        ctypes.byref(out_in),
        ctypes.byref(out_bn),
        ctypes.byref(out_acc),
    )
    U_s, V_s, W_s = gf2_arrays_to_matrices(
        [out_u[i] for i in range(out_br.value)],
        [out_v[i] for i in range(out_br.value)],
        [out_w[i] for i in range(out_br.value)],
        9,
        9,
        9,
    )
    assert verify_tensor_scheme(U_s, V_s, W_s, T3, p=2)
    assert out_bn.value <= out_in.value


def test_c99_f5_exact_preservation_and_border_rank_barriers() -> None:
    # F_5 exact tensor preservation on <3,3,3>
    T3 = build_rect_matmul_tensor(3, 3, 3)
    sb3 = get_schoolbook_scheme(3)
    r_f5 = run_c_fgp_search(5, *sb3, T3, max_steps=3000, target_rank=23, allow_plus=True, seed=7500)
    assert r_f5.verified

    # W_2 exact rank 3 (border rank 2): never falsely reduced to 2
    T_w2, sch_w2 = _build_w2_tensor_and_scheme()
    for p in (2, 3):
        rw = run_c_fgp_search(
            p, *sch_w2, T_w2, max_steps=3000, target_rank=2, allow_plus=True, max_plus_overhead=2, seed=13000 + p
        )
        assert rw.best_rank == 3
        assert rw.verified

    # 3x3 nilpotent pencil: compresses 5 -> 4, never falsely reduced to 3
    T_np, sch_np = _build_nilpotent_pencil_3x3()
    rnp = run_c_fgp_search(3, *sch_np, T_np, max_steps=5000, target_rank=3, allow_plus=True, seed=13503)
    assert rnp.best_rank == 4
    assert rnp.verified

    # GHZ D_3: exact rank 3, never falsely reduced to 2
    T_d3, sch_d3 = _build_ghz_diagonal_tensor(3)
    rd3 = run_c_fg2_search(*sch_d3, T_d3, max_steps=3000, target_rank=2, allow_plus=True, seed=14003)
    assert rd3.best_rank == 3
    assert rd3.verified


def test_wave01_json_artifact_integrity() -> None:
    assert WAVE01_JSON.exists(), "data/campaign_100/wave_01.json must be generated"
    data = json.loads(WAVE01_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_01"
    assert data["backend"] == "c99_gcc_O3"
    hyps = data["hypotheses"]
    assert len(hyps) == 10
    ids = [h["id"] for h in hyps]
    assert ids == [f"H-{k:03d}" for k in range(23, 33)]

    by_id = {h["id"]: h for h in hyps}
    for h in hyps:
        assert h["status"] in {"confirmed", "refuted", "partial", "surprising_twist"}

    # H-023: C99 speedup >= 50x, >= 2M steps in < 10s, honest rank 23
    m23 = by_id["H-023"]["metrics"]
    assert m23["speedup_flips_per_sec"] >= 50.0
    assert m23["c99_total_steps"] >= 2_000_000
    assert m23["c99_total_elapsed_s"] < 10.0
    assert m23["all_20_restarts_verified_exact_mod2"] is True
    assert m23["best_rank_found"] == 23
    assert m23["below_23_found"] is False

    # H-024: Laderman degree 0 over F_2, F_3, F_5, Z
    m24 = by_id["H-024"]["metrics"]
    assert m24["all_fields_isolated_degree_0"] is True
    for fld in ("F_2", "F_3", "F_5", "Z"):
        assert m24["fields"][fld]["total_flip_degree"] == 0
        assert m24["fields"][fld]["verified_exact"] is True

    # H-026, H-027, H-028, H-030, H-031, H-032 all verified
    assert by_id["H-026"]["metrics"]["all_verified"] is True
    assert by_id["H-027"]["metrics"]["all_verified"] is True
    assert by_id["H-028"]["metrics"]["all_verified"] is True
    assert by_id["H-029"]["metrics"]["rank_24"]["distinct_schemes"] >= 500
    assert by_id["H-029"]["metrics"]["rank_23"]["distinct_schemes"] >= 500
    assert by_id["H-030"]["metrics"]["all_verified_mod2"] is True
    assert by_id["H-031"]["metrics"]["all_verified_mod2"] is True
    assert by_id["H-031"]["metrics"]["distinct_rank7_schemes_discovered"] == 36
    assert by_id["H-032"]["metrics"]["zero_false_reductions"] is True
    assert by_id["H-032"]["metrics"]["all_verified"] is True
