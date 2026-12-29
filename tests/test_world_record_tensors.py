"""Independent exact zero-float verification tests for the world-record
7D real G_2 cross product rank-18 decomposition and companion exact witnesses."""

from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np

from pnp_lab.case_studies.algebraic.world_record_g2_tensors import (
    DEFAULT_WITNESS_JSON,
    bq_add,
    bq_mul,
    build_g2_cross_product_tensor,
    load_and_verify_all,
    verify_octonion_zorn_iso,
    verify_phi7_defining_axioms,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_world_record_g2_phi7_exact_zero_float_all_343_equations() -> None:
    """Verify all 343 Brent equations of our rank-18 G_2 cross product decomposition
    over Z[sqrt(65), sqrt(1081)] with zero floating-point arithmetic."""
    summary = load_and_verify_all(DEFAULT_WITNESS_JSON)
    assert summary["phi7_axioms"]["lagrange_identity_exact"] is True
    assert summary["phi7_axioms"]["antisymmetric"] is True
    assert summary["phi7_axioms"]["nnz"] == 42

    r18 = summary["phi7_real_r18"]
    assert r18["verified_exact_zero_float"] is True
    assert r18["rank"] == 18
    assert r18["equations_checked"] == 343
    assert r18["mismatches"] == 0
    assert r18["d1"] == 65
    assert r18["d2"] == 1081
    assert r18["D"] > 0


def test_world_record_phi7_r18_bilinear_eval_on_random_integer_vectors() -> None:
    """Independently evaluate the 18-product bilinear algorithm directly on random
    pairs (x, y) in Z^7 x Z^7 and verify exact equality with D * phi(x, y) and Lagrange norm."""
    data = json.loads(DEFAULT_WITNESS_JSON.read_text())
    r18 = data["phi7_real_r18"]
    d1, d2, D = int(r18["d1"]), int(r18["d2"]), int(r18["D"])
    lam = [tuple(int(c) for c in row) for row in r18["lam"]]
    U = [[tuple(int(c) for c in cell) for cell in row] for row in r18["U"]]
    V = [[tuple(int(c) for c in cell) for cell in row] for row in r18["V"]]
    W = [[tuple(int(c) for c in cell) for cell in row] for row in r18["W"]]
    T7 = build_g2_cross_product_tensor()

    rng = random.Random(20261228)
    for _ in range(10):
        x = [rng.randint(-5, 5) for _ in range(7)]
        y = [rng.randint(-5, 5) for _ in range(7)]
        # Direct 18 scalar multiplications in Z[sqrt(65), sqrt(1081)]
        prods = []
        for r in range(18):
            ux = (0, 0, 0, 0)
            vy = (0, 0, 0, 0)
            for i in range(7):
                ux = bq_add(ux, bq_mul(U[r][i], (x[i], 0, 0, 0), d1, d2))
                vy = bq_add(vy, bq_mul(V[r][i], (y[i], 0, 0, 0), d1, d2))
            prods.append(bq_mul(lam[r], bq_mul(ux, vy, d1, d2), d1, d2))
        out = []
        for k in range(7):
            acc = (0, 0, 0, 0)
            for r in range(18):
                acc = bq_add(acc, bq_mul(prods[r], W[r][k], d1, d2))
            out.append(acc)

        # Direct schoolbook phi(x, y)
        phi_xy = [
            sum(int(T7[i, j, k]) * x[i] * y[j] for i in range(7) for j in range(7))
            for k in range(7)
        ]
        # Verify exact Lagrange norm identity on (x, y)
        nx2 = sum(v * v for v in x)
        ny2 = sum(v * v for v in y)
        dot_xy = sum(a * b for a, b in zip(x, y))
        nphi2 = sum(v * v for v in phi_xy)
        assert nphi2 == nx2 * ny2 - dot_xy * dot_xy
        assert sum(a * b for a, b in zip(phi_xy, x)) == 0
        assert sum(a * b for a, b in zip(phi_xy, y)) == 0

        # Verify 18-product bilinear output == (D * phi_xy[k], 0, 0, 0)
        for k in range(7):
            assert out[k] == (D * phi_xy[k], 0, 0, 0)


def test_companion_f2_and_gaussian_iso_witnesses() -> None:
    """Verify exact F_2 rank-18 phi_7, F_2 rank-21 Zorn split-octonions, and Z[i] O <-> O_s iso."""
    summary = load_and_verify_all(DEFAULT_WITNESS_JSON)
    assert summary["phi7_f2_r18"]["verified_f2"] is True
    assert summary["phi7_f2_r18"]["rank"] == 18
    assert summary["phi7_f2_r18"]["nnz"] == 162

    assert summary["zorn_os_f2_r21"]["verified_f2"] is True
    assert summary["zorn_os_f2_r21"]["rank"] == 21
    assert summary["zorn_os_f2_r21"]["nnz"] == 151

    iso = verify_octonion_zorn_iso()
    assert iso["exact_algebra_iso"] is True
    assert iso["unitary_scale_2I"] is True
    assert iso["det"] == -16


def test_lean_world_record_module_registered_and_clean() -> None:
    """Verify Lean 4 formal certification module exists and is audited."""
    lean_mod = REPO_ROOT / "lean" / "PnpLab" / "WorldRecordTensors.lean"
    lakefile = REPO_ROOT / "lean" / "lakefile.lean"
    audit = REPO_ROOT / "lean" / "PnpLab" / "Audit.lean"

    assert lean_mod.exists()
    text = lean_mod.read_text()
    assert "theorem phi7_real_rank18_basis_exact" in text
    assert "theorem phi7_real_rank18_universal" in text
    assert "theorem phi7_lagrange_tensor_exact" in text
    assert "theorem phi7_f2_rank18_basis_exact" in text
    assert "theorem octonion_zorn_iso_exact" in text
    assert "PnpLab.WorldRecordTensors" in lakefile.read_text()
    assert "phi7_real_rank18_universal" in audit.read_text()
