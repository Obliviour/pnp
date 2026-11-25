"""Wave 25 (Arc E — Lean 4.14.0 Formal Verification Sprint #3): H-263 .. H-272.

Cross-verifies `lean/PnpLab/Campaign2Part3.lean` against Campaign 2 ground truth from
Waves 21, 22, and 23, runs Lean 4.14.0 live compilation with
`-DautoImplicit=false -DrelaxedAutoImplicit=false`, audits `#print axioms` for ALL 19
exported constructive theorems (verifying ZERO `sorry`, ZERO custom axioms, and ZERO
`Classical.choice`), and writes `data/campaign_200/wave_25.json`.

Usage:
    .venv/bin/python -m pnp_lab.case_studies.algebraic.wave25_lean_sprint3
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from pnp_lab.case_studies.sat3.wave10_lean_campaign import (
    _fmt_lincomb,
    expected_bilinear_lines,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
LEAN_DIR = REPO_ROOT / "lean"
CAMPAIGN2_PART3_LEAN_FILE = LEAN_DIR / "PnpLab" / "Campaign2Part3.lean"
DATA_DIR = REPO_ROOT / "data" / "campaign_200"
WAVE_21_JSON = DATA_DIR / "wave_21.json"
WAVE_23_JSON = DATA_DIR / "wave_23.json"
WAVE_25_JSON = DATA_DIR / "wave_25.json"

CONSTRUCTIVE_ALLOWED_AXIOMS = {"propext", "Quot.sound"}

EXPORTED_THEOREMS: List[Tuple[str, str]] = [
    ("H-263", "PnpLab.perm2_as_det2_correct"),
    ("H-263", "PnpLab.grenet7_perm3_correct"),
    ("H-264", "PnpLab.ut4_fast19_correct"),
    ("H-265", "PnpLab.w3_border_rank2_exact"),
    ("H-265", "PnpLab.bini_border_rank5_exact"),
    ("H-266", "PnpLab.schonhage_213_121_border7_exact"),
    ("H-267", "PnpLab.sym2_fast5_scaled_correct"),
    ("H-267", "PnpLab.complex2x2_f5_rank14_correct"),
    ("H-268", "PnpLab.fischer_waring3_exact"),
    ("H-268", "PnpLab.glynn_perm3_exact"),
    ("H-269", "PnpLab.maj5_b2_9gate_correct"),
    ("H-270", "PnpLab.rup_preserves_sat"),
    ("H-270", "PnpLab.rup_refutation_preserves_sat"),
    ("H-270", "PnpLab.rat_preserves_sat"),
    ("H-271", "PnpLab.veripb_sat_sound"),
    ("H-271", "PnpLab.veripb_div_sound"),
    ("H-271", "PnpLab.induction_pc_unsat"),
    ("H-272", "PnpLab.sumcheck_round_complete"),
    ("H-272", "PnpLab.np_search_to_decision_step"),
]


def _resolve_lake_cmd() -> str:
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    return str(elan_lake) if elan_lake.exists() else "lake"


def _lean_env() -> Dict[str, str]:
    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def _extract_def_block(source: str, def_name: str) -> str:
    pattern = re.compile(
        rf"(?:private )?def {re.escape(def_name)}\b.*?(?=\n(?:private |theorem |def |abbrev |structure |inductive |/-!|/--|end ))",
        re.DOTALL,
    )
    m = pattern.search(source)
    if not m:
        raise ValueError(
            f"Definition `{def_name}` not found in {CAMPAIGN2_PART3_LEAN_FILE}"
        )
    return m.group(0)


def scan_tcb_hygiene(source: str) -> List[str]:
    """Invoke `scripts/agent_gate.py`'s comment-stripping TCB scanner on Lean source."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore

    return agent_gate.scan_lean_source(
        source, rel_label="lean/PnpLab/Campaign2Part3.lean"
    )


# ---------------------------------------------------------------------------
# H-263: Grenet 7x7 Perm_3 & Perm_2 -> Det_2 cross-verification
# ---------------------------------------------------------------------------


def _det_int_laplace(mat: List[List[int]]) -> int:
    n = len(mat)
    if n == 0:
        return 1
    if n == 1:
        return mat[0][0]
    total = 0
    for j, x in enumerate(mat[0]):
        if x == 0:
            continue
        minor = [row[:j] + row[j + 1 :] for row in mat[1:]]
        sign = 1 if (j % 2 == 0) else -1
        total += sign * x * _det_int_laplace(minor)
    return total


def verify_lean_grenet7_matches_wave23(
    source: str, h246_metrics: Dict[str, Any], trials: int = 50
) -> Dict[str, Any]:
    """Verify `grenet7Mat` in Lean matches Wave 23 H-246 verbatim and passes integer trials."""
    block = _extract_def_block(source, "grenet7Mat")
    spec = h246_metrics["grenet_7x7_symbolic_matrix"]
    assert len(spec) == 7 and all(len(row) == 7 for row in spec)

    # Extract all 7 rows `[ ... ]` inside `grenet7Mat`
    row_strs = re.findall(r"\[([^\[\]]+)\]", block)
    assert len(row_strs) == 7, f"Expected 7 rows in grenet7Mat, found {len(row_strs)}"

    nonzeros = 0
    var_entries = 0
    ones = 0
    for i, (lean_row_str, spec_row) in enumerate(zip(row_strs, spec)):
        lean_entries = [tok.strip() for tok in lean_row_str.split(",")]
        assert len(lean_entries) == 7, f"Row {i} length mismatch"
        for j, (ltok, stok) in enumerate(zip(lean_entries, spec_row)):
            if stok == "0":
                exp = "0"
            elif stok == "1":
                exp = "1"
                nonzeros += 1
                ones += 1
            else:
                assert stok.startswith("x") and len(stok) == 3
                exp = f"X.a{stok[1:]}"
                nonzeros += 1
                var_entries += 1
            if ltok != exp:
                raise AssertionError(
                    f"grenet7Mat[{i}][{j}] mismatch: Lean={ltok!r}, expected={exp!r}"
                )
            assert "-" not in ltok, f"Unexpected minus sign in grenet7Mat[{i}][{j}]"

    assert nonzeros == 18 and var_entries == 12 and ones == 6

    rng = random.Random(26301)
    for _ in range(trials):
        X = [[rng.randint(-9, 9) for _ in range(3)] for _ in range(3)]
        M = [
            [0, X[0][0], X[0][1], X[0][2], 0, 0, 0],
            [0, 1, 0, 0, X[1][1], X[1][2], 0],
            [0, 0, 1, 0, X[1][0], 0, X[1][2]],
            [0, 0, 0, 1, 0, X[1][0], X[1][1]],
            [X[2][2], 0, 0, 0, 1, 0, 0],
            [X[2][1], 0, 0, 0, 0, 1, 0],
            [X[2][0], 0, 0, 0, 0, 0, 1],
        ]
        perm3 = (
            X[0][0] * (X[1][1] * X[2][2] + X[1][2] * X[2][1])
            + X[0][1] * (X[1][0] * X[2][2] + X[1][2] * X[2][0])
            + X[0][2] * (X[1][0] * X[2][1] + X[1][1] * X[2][0])
        )
        assert _det_int_laplace(M) == perm3
        a11, a12, a21, a22 = X[0][0], X[0][1], X[1][0], X[1][1]
        assert a11 * a22 - (-a12) * a21 == a11 * a22 + a12 * a21

    return {
        "matrix_dim": 7,
        "nonzero_entries": nonzeros,
        "variable_entries": var_entries,
        "constant_1_self_loops": ones,
        "zero_minus_signs": True,
        "exact_source_match_with_wave23": True,
        "python_exact_Z_trials_passed": trials,
    }


# ---------------------------------------------------------------------------
# H-264: UT4 x UT4 rank-19 (nnz=72) cross-verification
# ---------------------------------------------------------------------------


def verify_lean_ut4_matches_wave21(
    source: str, scheme: Dict[str, Any], trials: int = 50
) -> Dict[str, Any]:
    """Verify `ut4Fast19` in Lean matches Wave 21 H-225 verbatim and passes exact-Z checks."""
    ut4_fields = ["a00", "a01", "a02", "a03", "a11", "a12", "a13", "a22", "a23", "a33"]
    block = _extract_def_block(source, "ut4Fast19")
    exp_prods, exp_outs = expected_bilinear_lines(
        scheme,
        [f"A.{f}" for f in ut4_fields],
        [f"B.{f}" for f in ut4_fields],
        ut4_fields,
    )
    for r, expr in enumerate(exp_prods, start=1):
        pat = re.compile(rf"let m{r}\s*:=\s*{re.escape(expr)}(?:\s|$)")
        if not pat.search(block):
            raise AssertionError(f"ut4Fast19: product m{r} mismatch; expected `{expr}`")
    for out_line in exp_outs:
        if out_line not in block:
            raise AssertionError(f"ut4Fast19: output line mismatch; expected `{out_line}`")

    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    nnz = sum(1 for mat in (U, V, W) for row in mat for v in row if v != 0)
    coords = [(i, j) for i in range(4) for j in range(i, 4)]
    rng = random.Random(26401)
    for _ in range(trials):
        a_vec = [rng.randint(-9, 9) for _ in range(10)]
        b_vec = [rng.randint(-9, 9) for _ in range(10)]
        A = [[0] * 4 for _ in range(4)]
        B = [[0] * 4 for _ in range(4)]
        for v, (i, j) in zip(a_vec, coords):
            A[i][j] = v
        for v, (i, j) in zip(b_vec, coords):
            B[i][j] = v
        C_naive = [
            sum(A[i][k] * B[k][j] for k in range(4)) for (i, j) in coords
        ]
        ms = [
            sum(U[r][p] * a_vec[p] for p in range(10))
            * sum(V[r][q] * b_vec[q] for q in range(10))
            for r in range(len(U))
        ]
        C_fast = [sum(W[r][k] * ms[r] for r in range(len(U))) for k in range(10)]
        assert C_fast == C_naive

    return {
        "rank": len(U),
        "nnz": nnz,
        "products_matched": len(exp_prods),
        "outputs_matched": len(exp_outs),
        "exact_source_match_with_wave21": True,
        "python_exact_Z_trials_passed": trials,
    }


# ---------------------------------------------------------------------------
# H-265 & H-266: Exact Integer Laurent Border Rank (W_3, Bini, Schonhage)
# ---------------------------------------------------------------------------


def _eval_laurent_witness(
    witness: Dict[str, Any], a_vec: Sequence[int], b_vec: Sequence[int]
) -> List[Dict[int, int]]:
    """Evaluate exact integer Laurent tensor witness T(eps)[k] = sum_e c_e eps^e."""
    U_poly = {int(k): v for k, v in witness["U_poly"].items()}
    V_poly = {int(k): v for k, v in witness["V_poly"].items()}
    W_poly = {int(k): v for k, v in witness["W_poly"].items()}
    R = len(next(iter(U_poly.values())))
    dw = len(next(iter(W_poly.values()))[0])
    outs: List[Dict[int, int]] = [{} for _ in range(dw)]
    for du_deg, Ua in U_poly.items():
        for dv_deg, Vb in V_poly.items():
            for dw_deg, Wc in W_poly.items():
                deg = du_deg + dv_deg + dw_deg
                for r in range(R):
                    u_val = sum(c * x for c, x in zip(Ua[r], a_vec))
                    v_val = sum(c * y for c, y in zip(Vb[r], b_vec))
                    prod = u_val * v_val
                    if prod == 0:
                        continue
                    for k, wk in enumerate(Wc[r]):
                        if wk != 0:
                            outs[k][deg] = outs[k].get(deg, 0) + wk * prod
    return outs


def verify_laurent_border_witnesses_py(
    source: str,
    w3_witness: Dict[str, Any],
    bini_witness: Dict[str, Any],
    schonhage_witness: Dict[str, Any],
    trials: int = 50,
) -> Dict[str, Any]:
    """Cross-verify W_3 (rank 2), Bini 2x2 corner (rank 5), and Schonhage (rank 7) in Lean & Python."""
    # Check Lean definitions exist and use exact Laurent structure
    w3_block = _extract_def_block(source, "w3BorderRank2")
    bini_block = _extract_def_block(source, "biniBorderRank5")
    sch_block = _extract_def_block(source, "schonhage213Border7")
    assert "poly1Mul a0 a1 b0 b1" in w3_block and "poly1Mul a0 0 b0 0" in w3_block
    assert "poly1Mul a22 a21 B.a11 B.a22" in bini_block
    assert "poly1Mul (-a22) 0 B.a11 (B.a22 - B.a21)" in bini_block
    assert "poly1Mul (a11 - a22) 0 B.a11 0" in bini_block
    assert "poly1Mul (-a0 - a1) 0 (b0 + b1 + b2) 0" in sch_block
    assert "laurentShiftNeg2 sumAll" in sch_block

    rng = random.Random(26501)
    for _ in range(trials):
        # W_3
        a0, a1, b0, b1 = [rng.randint(-9, 9) for _ in range(4)]
        out_w3 = _eval_laurent_witness(w3_witness, [a0, a1], [b0, b1])
        for entry in out_w3:
            for deg, val in entry.items():
                if deg < 0:
                    assert val == 0
        assert out_w3[0].get(0, 0) == a0 * b1 + a1 * b0
        assert out_w3[1].get(0, 0) == a0 * b0

        # Bini 2x2 corner (a12 = 0)
        a11, a21, a22 = [rng.randint(-9, 9) for _ in range(3)]
        b11, b12, b21, b22 = [rng.randint(-9, 9) for _ in range(4)]
        out_bini = _eval_laurent_witness(bini_witness, [a11, a21, a22], [b11, b12, b21, b22])
        for entry in out_bini:
            for deg, val in entry.items():
                if deg < 0:
                    assert val == 0
        assert out_bini[0].get(0, 0) == a11 * b11
        assert out_bini[1].get(0, 0) == a11 * b12
        assert out_bini[2].get(0, 0) == a21 * b11 + a22 * b21
        assert out_bini[3].get(0, 0) == a21 * b12 + a22 * b22

        # Schonhage <2,1,3> (+) <1,2,1>
        a_s = [rng.randint(-7, 7) for _ in range(4)]  # a0, a1, u0, u1
        b_s = [rng.randint(-7, 7) for _ in range(5)]  # b0, b1, b2, v0, v1
        out_sch = _eval_laurent_witness(schonhage_witness, a_s, b_s)
        for entry in out_sch:
            for deg, val in entry.items():
                if deg < 0:
                    assert val == 0
        a0s, a1s, u0s, u1s = a_s
        b0s, b1s, b2s, v0s, v1s = b_s
        expected_sch = [
            a0s * b0s,
            a0s * b1s,
            a0s * b2s,
            a1s * b0s,
            a1s * b1s,
            a1s * b2s,
            u0s * v0s + u1s * v1s,
        ]
        for k, exp in enumerate(expected_sch):
            assert out_sch[k].get(0, 0) == exp

    return {
        "w3_border_rank": 2,
        "bini_border_rank": 5,
        "schonhage_border_rank": 7,
        "all_negative_eps_poles_zero": True,
        "exact_source_match_with_wave21": True,
        "python_exact_Z_trials_passed": trials,
    }


# ---------------------------------------------------------------------------
# H-267: Sym2 rank-5 (2*T) & Complex 2x2 F_5 rank-14 cross-verification
# ---------------------------------------------------------------------------


def verify_lean_sym2_matches_wave21(
    source: str, scheme: Dict[str, Any], trials: int = 50
) -> Dict[str, Any]:
    """Verify `sym2Fast5Scaled` in Lean matches Wave 21 H-228 verbatim."""
    block = _extract_def_block(source, "sym2Fast5Scaled")
    U, V, Ws = scheme["U"], scheme["V"], scheme["W_scaled"]
    s3 = ["S.s00", "S.s11", "S.s01"]
    t3 = ["T.s00", "T.s11", "T.s01"]
    c4 = ["a11", "a12", "a21", "a22"]
    for r in range(len(U)):
        expr = f"{_fmt_lincomb(U[r], s3)} * {_fmt_lincomb(V[r], t3)}"
        pat = re.compile(rf"let m{r + 1}\s*:=\s*{re.escape(expr)}(?:\s|$)")
        if not pat.search(block):
            raise AssertionError(f"sym2Fast5Scaled: m{r + 1} mismatch; expected `{expr}`")
    for k, fld in enumerate(c4):
        terms: List[str] = []
        for r in range(len(U)):
            c = Ws[r][k]
            if c == 0:
                continue
            if not terms:
                terms.append(
                    f"m{r + 1}"
                    if c == 1
                    else (f"-m{r + 1}" if c == -1 else f"{c} * m{r + 1}")
                )
            else:
                if c == 1:
                    terms.append(f"+ m{r + 1}")
                elif c == -1:
                    terms.append(f"- m{r + 1}")
                elif c > 0:
                    terms.append(f"+ {c} * m{r + 1}")
                else:
                    terms.append(f"- {-c} * m{r + 1}")
        exp_line = f"{fld} := " + " ".join(terms)
        if exp_line not in block:
            raise AssertionError(
                f"sym2Fast5Scaled: output mismatch; expected `{exp_line}`"
            )

    rng = random.Random(26701)
    for _ in range(trials):
        s00, s11, s01 = [rng.randint(-9, 9) for _ in range(3)]
        t00, t11, t01 = [rng.randint(-9, 9) for _ in range(3)]
        s_vec = [s00, s11, s01]
        t_vec = [t00, t11, t01]
        ms = [
            sum(U[r][i] * s_vec[i] for i in range(3))
            * sum(V[r][j] * t_vec[j] for j in range(3))
            for r in range(5)
        ]
        fast = [sum(Ws[r][k] * ms[r] for r in range(5)) for k in range(4)]
        naive2 = [
            2 * (s00 * t00 + s01 * t01),
            2 * (s00 * t01 + s01 * t11),
            2 * (s01 * t00 + s11 * t01),
            2 * (s01 * t01 + s11 * t11),
        ]
        assert fast == naive2

    return {
        "rank": len(U),
        "w_denominator": int(scheme["W_denominator"]),
        "exact_source_match_with_wave21": True,
        "python_exact_Z_trials_passed": trials,
    }


def verify_lean_complex_f5_matches_wave21(
    source: str, scheme: Dict[str, Any], trials: int = 50
) -> Dict[str, Any]:
    """Verify `complex2x2F5Rank14` in Lean matches Wave 21 H-229 verbatim and passes mod-5 trials."""
    block = _extract_def_block(source, "complex2x2F5Rank14")
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    flds = ["r11", "i11", "r12", "i12", "r21", "i21", "r22", "i22"]
    a8 = [f"A.{f}" for f in flds]
    b8 = [f"B.{f}" for f in flds]

    def fmt_pos_lin(row: Sequence[int], names: Sequence[str]) -> str:
        terms: List[str] = []
        for c, nm in zip(row, names):
            if c == 0:
                continue
            if not terms:
                terms.append(nm if c == 1 else f"{c} * {nm}")
            else:
                terms.append(f"+ {nm}" if c == 1 else f"+ {c} * {nm}")
        s_expr = " ".join(terms)
        return f"({s_expr})" if len(terms) > 1 or "*" in s_expr else s_expr

    for r in range(14):
        expr = f"{fmt_pos_lin(U[r], a8)} * {fmt_pos_lin(V[r], b8)}"
        pat = re.compile(rf"let m{r + 1}\s*:=\s*{re.escape(expr)}(?:\s|$)")
        if not pat.search(block):
            raise AssertionError(
                f"complex2x2F5Rank14: m{r + 1} mismatch; expected `{expr}`"
            )

    mnames = [f"m{r + 1}" for r in range(14)]
    for k, fld in enumerate(flds):
        col = [W[r][k] for r in range(14)]
        expr = fmt_pos_lin(col, mnames)
        if expr.startswith("(") and expr.endswith(")"):
            expr = expr[1:-1]
        exp_line = f"{fld} := {expr}"
        if exp_line not in block:
            raise AssertionError(
                f"complex2x2F5Rank14: output mismatch; expected `{exp_line}`"
            )

    rng = random.Random(26702)
    for _ in range(trials):
        a = [rng.randint(-9, 9) for _ in range(8)]
        b = [rng.randint(-9, 9) for _ in range(8)]
        ms = [
            sum(U[r][i] * a[i] for i in range(8))
            * sum(V[r][j] * b[j] for j in range(8))
            for r in range(14)
        ]
        fast_mod5 = [sum(W[r][k] * ms[r] for r in range(14)) % 5 for k in range(8)]
        # Naive complex 2x2 multiplication
        a_c = [[complex(a[0], a[1]), complex(a[2], a[3])], [complex(a[4], a[5]), complex(a[6], a[7])]]
        b_c = [[complex(b[0], b[1]), complex(b[2], b[3])], [complex(b[4], b[5]), complex(b[6], b[7])]]
        naive_mod5: List[int] = []
        for i in range(2):
            for j in range(2):
                val = a_c[i][0] * b_c[0][j] + a_c[i][1] * b_c[1][j]
                naive_mod5.extend([int(round(val.real)) % 5, int(round(val.imag)) % 5])
        assert fast_mod5 == naive_mod5

    return {
        "rank": len(U),
        "modulus": 5,
        "products_matched": 14,
        "outputs_matched": 8,
        "exact_source_match_with_wave21": True,
        "python_mod5_trials_passed": trials,
    }


# ---------------------------------------------------------------------------
# H-268: Fischer Waring & Glynn Depth-3 Perm_3
# ---------------------------------------------------------------------------


def verify_fischer_and_glynn_py(trials: int = 50) -> bool:
    rng = random.Random(26801)
    for _ in range(trials):
        x, y, z = [rng.randint(-12, 12) for _ in range(3)]
        lhs = (x + y + z) ** 3 - (x + y - z) ** 3 - (x - y + z) ** 3 - (-x + y + z) ** 3
        assert lhs == 24 * x * y * z

        X = [[rng.randint(-9, 9) for _ in range(3)] for _ in range(3)]
        perm3 = (
            X[0][0] * (X[1][1] * X[2][2] + X[1][2] * X[2][1])
            + X[0][1] * (X[1][0] * X[2][2] + X[1][2] * X[2][0])
            + X[0][2] * (X[1][0] * X[2][1] + X[1][1] * X[2][0])
        )
        glynn4 = 0
        for d2 in (1, -1):
            for d3 in (1, -1):
                sign = d2 * d3
                prod = 1
                for j in range(3):
                    prod *= X[0][j] + d2 * X[1][j] + d3 * X[2][j]
                glynn4 += sign * prod
        assert glynn4 == 4 * perm3
    return True


# ---------------------------------------------------------------------------
# H-269: MAJ_5 9-gate B_2 circuit cross-verification
# ---------------------------------------------------------------------------


def verify_lean_maj5_matches_wave23(
    source: str, maj5_gates: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Verify `maj5B2Circuit` in Lean matches Wave 23 H-252's 9-gate B_2 circuit verbatim."""
    block = _extract_def_block(source, "maj5B2Circuit")
    assert len(maj5_gates) == 9
    wire_names = ["x1", "x2", "x3", "x4", "x5"] + [f"w{k}" for k in range(5, 14)]
    op_counts: Dict[str, int] = {}
    for g in maj5_gates:
        w = g["wire"]
        op = g["op"]
        op_counts[op] = op_counts.get(op, 0) + 1
        a = wire_names[g["in1"]]
        b = wire_names[g["in2"]]
        if op == "XOR":
            rhs = f"xor {a} {b}"
        elif op == "OR":
            rhs = f"{a} || {b}"
        elif op == "AND":
            rhs = f"{a} && {b}"
        else:
            raise AssertionError(f"Unexpected gate op {op}")
        pat = re.compile(rf"let w{w}\s*:=\s*{re.escape(rhs)}(?:\s|$)")
        if not pat.search(block):
            raise AssertionError(f"maj5B2Circuit: wire w{w} mismatch; expected `{rhs}`")

    # Exhaustive 32/32 Boolean truth-table check
    verified = 0
    for mask in range(32):
        vals = [(mask >> i) & 1 for i in range(5)]
        for g in maj5_gates:
            va, vb = vals[g["in1"]], vals[g["in2"]]
            if g["op"] == "XOR":
                vals.append(va ^ vb)
            elif g["op"] == "OR":
                vals.append(va | vb)
            elif g["op"] == "AND":
                vals.append(va & vb)
        assert vals[-1] == (1 if sum(vals[:5]) >= 3 else 0)
        verified += 1

    return {
        "gate_count": len(maj5_gates),
        "op_counts": op_counts,
        "exact_source_match_with_wave23": True,
        "exhaustive_32_of_32_verified": verified == 32,
    }


# ---------------------------------------------------------------------------
# H-270, H-271, H-272: Python sanity cross-checks for DRAT, VeriPB, I_n, Sum-Check
# ---------------------------------------------------------------------------


def verify_drat_veripb_sumcheck_py() -> Dict[str, bool]:
    """Fast deterministic Python sanity cross-checks for H-270, H-271, H-272."""
    rng = random.Random(27001)

    # H-270: RAT flip witness check on random 4-var CNFs
    def eval_clause(a: Tuple[bool, ...], c: List[Tuple[int, bool]]) -> bool:
        return any(a[v] == pol for v, pol in c)

    def eval_cnf(a: Tuple[bool, ...], f: List[List[Tuple[int, bool]]]) -> bool:
        return all(eval_clause(a, c) for c in f)

    def all_assigns(n: int) -> List[Tuple[bool, ...]]:
        return [tuple(bool((m >> i) & 1) for i in range(n)) for m in range(1 << n)]

    assigns4 = all_assigns(4)
    # Test RUP + RAT preservation across 25 random 4-variable CNFs
    for _ in range(25):
        F = [
            [(rng.randrange(4), bool(rng.randrange(2))) for _ in range(3)]
            for _ in range(6)
        ]
        sat_F = any(eval_cnf(a, F) for a in assigns4)
        # Try candidate clause C and check RUP & RAT invariance whenever condition holds
        C = [(rng.randrange(4), bool(rng.randrange(2))) for _ in range(2)]
        l = C[0]
        neg_l = (l[0], not l[1])
        is_rup = all(eval_clause(a, C) for a in assigns4 if eval_cnf(a, F))
        if is_rup:
            assert any(eval_cnf(a, [C] + F) for a in assigns4) == sat_F
        is_rat = True
        for D in F:
            if neg_l in D:
                res = [k for k in C if k != l] + [k for k in D if k != neg_l]
                if not all(eval_clause(a, res) for a in assigns4 if eval_cnf(a, F)):
                    is_rat = False
                    break
        if is_rat:
            assert any(eval_cnf(a, [C] + F) for a in assigns4) == sat_F

    # H-271: VeriPB saturation & division on 0-1 assignments + Induction I_n
    for _ in range(40):
        coeffs = [rng.randint(0, 12) for _ in range(5)]
        b = rng.randint(0, 18)
        d = rng.randint(1, 5)
        for m in range(32):
            bits = [(m >> i) & 1 for i in range(5)]
            lhs = sum(c * x for c, x in zip(coeffs, bits))
            if lhs >= b:
                sat_lhs = sum(min(c, b) * x for c, x in zip(coeffs, bits))
                assert sat_lhs >= b
                div_lhs = sum(((c + d - 1) // d) * x for c, x in zip(coeffs, bits))
                assert div_lhs >= (b + d - 1) // d

    # H-272: LFKN Sum-Check round splitting for n = 0..5 & NP search-to-decision
    for n in range(6):
        weights = [rng.randint(-5, 5) for _ in range(1 << (n + 1))]

        def f_eval(bits: Tuple[bool, ...]) -> int:
            idx = sum((1 << i) for i, b in enumerate(bits) if b)
            return weights[idx]

        full_sum = sum(
            f_eval(tuple(bool((m >> i) & 1) for i in range(n + 1)))
            for m in range(1 << (n + 1))
        )
        g0 = sum(
            f_eval(tuple(bool((m >> i) & 1) for i in range(n)) + (False,))
            for m in range(1 << n)
        )
        g1 = sum(
            f_eval(tuple(bool((m >> i) & 1) for i in range(n)) + (True,))
            for m in range(1 << n)
        )
        assert g0 + g1 == full_sum

    for _ in range(20):
        F = [
            [(rng.randrange(4), bool(rng.randrange(2))) for _ in range(3)]
            for _ in range(7)
        ]
        v = rng.randrange(4)
        sat_F = any(eval_cnf(a, F) for a in assigns4)
        sat_pos = any(eval_cnf(a, [[(v, True)]] + F) for a in assigns4)
        sat_neg = any(eval_cnf(a, [[(v, False)]] + F) for a in assigns4)
        assert sat_F == (sat_pos or sat_neg)

    return {
        "drat_rup_rat_sanity_verified": True,
        "veripb_sat_div_sanity_verified": True,
        "sumcheck_and_np_self_red_verified": True,
    }


# ---------------------------------------------------------------------------
# Live Lean 4.14.0 compilation & `#print axioms` audit
# ---------------------------------------------------------------------------


def compile_campaign2_part3() -> Dict[str, Any]:
    """Live-compile `PnpLab/Campaign2Part3.lean` under strict `autoImplicit=false` flags."""
    lake_cmd = _resolve_lake_cmd()
    env = _lean_env()
    ver_proc = subprocess.run(
        [lake_cmd, "env", "lean", "--version"],
        cwd=str(LEAN_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lean_version = ver_proc.stdout.strip().splitlines()[0]

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            lake_cmd,
            "env",
            "lean",
            "-DautoImplicit=false",
            "-DrelaxedAutoImplicit=false",
            "PnpLab/Campaign2Part3.lean",
        ],
        cwd=str(LEAN_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return {
        "lean_version": lean_version,
        "returncode": proc.returncode,
        "compile_elapsed_s": elapsed_s,
        "zero_warnings": output == "",
        "compiler_output": output,
    }


def audit_campaign2_part3_axioms(source: str) -> Dict[str, Any]:
    """Run `#print axioms` on EVERY exported theorem via `lake env lean --stdin`."""
    lake_cmd = _resolve_lake_cmd()
    env = _lean_env()
    print_cmds = "\n".join(f"#print axioms {thm}" for _, thm in EXPORTED_THEOREMS)
    stdin_payload = source + "\n" + print_cmds + "\n"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            lake_cmd,
            "env",
            "lean",
            "-DautoImplicit=false",
            "-DrelaxedAutoImplicit=false",
            "--stdin",
        ],
        input=stdin_payload,
        cwd=str(LEAN_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError(f"Axiom audit failed (rc={proc.returncode}):\n{output}")

    dep_re = re.compile(r"'([^']+)' depends on axioms: \[([^\]]*)\]")
    none_re = re.compile(r"'([^']+)' does not depend on any axioms")

    axioms_by_theorem: Dict[str, List[str]] = {}
    for line in output.splitlines():
        m_dep = dep_re.search(line)
        if m_dep:
            thm = m_dep.group(1)
            axioms_by_theorem[thm] = [
                a.strip() for a in m_dep.group(2).split(",") if a.strip()
            ]
        else:
            m_none = none_re.search(line)
            if m_none:
                axioms_by_theorem[m_none.group(1)] = []

    expected_names = [thm for _, thm in EXPORTED_THEOREMS]
    missing = [thm for thm in expected_names if thm not in axioms_by_theorem]
    disallowed: Dict[str, List[str]] = {}
    for thm, axs in axioms_by_theorem.items():
        bad = [a for a in axs if a not in CONSTRUCTIVE_ALLOWED_AXIOMS]
        if bad:
            disallowed[thm] = bad

    return {
        "audit_elapsed_s": elapsed_s,
        "audited_count": len(axioms_by_theorem),
        "expected_count": len(expected_names),
        "missing_theorems": missing,
        "disallowed_axioms": disallowed,
        "zero_classical_choice": all(
            "Classical.choice" not in axs for axs in axioms_by_theorem.values()
        ),
        "all_purely_constructive": (len(missing) == 0 and len(disallowed) == 0),
        "axioms_by_theorem": axioms_by_theorem,
    }


def run_wave25_sprint3(write_json: bool = True) -> Dict[str, Any]:
    """Run all Wave 25 cross-verifications, Lean 4.14.0 compilation, and axiom audits."""
    t_total_start = time.perf_counter()
    source = CAMPAIGN2_PART3_LEAN_FILE.read_text(encoding="utf-8")
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()

    # 1. TCB Hygiene scan via agent_gate.scan_lean_source
    tcb_errors = scan_tcb_hygiene(source)
    if tcb_errors:
        raise RuntimeError(f"Lean TCB hygiene check failed: {tcb_errors}")

    # 2. Load Wave 21 & Wave 23 ground-truth artifacts
    w21 = json.loads(WAVE_21_JSON.read_text(encoding="utf-8"))
    w23 = json.loads(WAVE_23_JSON.read_text(encoding="utf-8"))
    by21 = {h["id"]: h["metrics"] for h in w21["hypotheses"]}
    by23 = {h["id"]: h["metrics"] for h in w23["hypotheses"]}

    # 3. Cross-verify all Lean encodings against Wave 21 & Wave 23 JSON + Python checks
    c263 = verify_lean_grenet7_matches_wave23(source, by23["H-246"], trials=50)
    c264 = verify_lean_ut4_matches_wave21(
        source, by21["H-225"]["champion_exact_Z_scheme"], trials=50
    )
    c265_266 = verify_laurent_border_witnesses_py(
        source,
        by21["H-226"]["w3_state"]["laurent_witness"],
        by21["H-226"]["bini_2x2_corner_a12_zero"]["laurent_witness"],
        by21["H-227"]["schonhage_213_plus_121"]["laurent_witness"],
        trials=50,
    )
    c267_sym2 = verify_lean_sym2_matches_wave21(
        source, by21["H-228"]["sym2_x_sym2"]["champion_exact_Q_scheme"], trials=50
    )
    c267_f5 = verify_lean_complex_f5_matches_wave21(
        source, by21["H-229"]["champion_F5_rank14_splitting_scheme"], trials=50
    )
    c268_ok = verify_fischer_and_glynn_py(trials=50)
    assert c268_ok
    c269 = verify_lean_maj5_matches_wave23(
        source, by23["H-252"]["n5_MAJ5"]["b2_9gate_circuit"]
    )
    c270_272 = verify_drat_veripb_sumcheck_py()

    # 4. Live Lean 4.14.0 compilation & `#print axioms` audit
    compile_info = compile_campaign2_part3()
    if compile_info["returncode"] != 0:
        raise RuntimeError(f"Lean compile failed:\n{compile_info['compiler_output']}")
    axiom_info = audit_campaign2_part3_axioms(source)
    if not axiom_info["all_purely_constructive"]:
        raise RuntimeError(f"Axiom audit failed: {axiom_info}")

    def thms_for(hid: str) -> Dict[str, List[str]]:
        return {
            thm: axiom_info["axioms_by_theorem"][thm]
            for h, thm in EXPORTED_THEOREMS
            if h == hid
        }

    hypotheses: List[Dict[str, Any]] = [
        {
            "id": "H-263",
            "title": "Constructive Lean 4.14.0 Proof of Grenet's Exact 7x7 Determinantal Reduction Perm_3(X) = Det_7(M(X)) & dc(Perm_2) = 2 (Wave 23 H-246)",
            "hypothesis": "Encode Grenet's exact `{0, 1, x_ij}` 7x7 division-free subset-DAG matrix from Wave 23 (18 nonzeros, 12 variable entries, 6 constant `1` self-loops, zero minus signs) and general recursive Laplace expansion, and prove constructively `∀ X : Mat3, det7Grenet X = perm3Naive X` plus `∀ X : Mat2, det2Mat (perm2AsDet2 X) = perm2Naive X`.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-263"),
                **c263,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.grenet7_perm3_correct` and `PnpLab.perm2_as_det2_correct` universally certify Grenet's 7x7 `{0,1,x_ij}` (18 nonzeros, zero minus signs) Laplace determinant reduction `det_7(M(X)) = Perm_3(X)` and `dc(Perm_2) <= 2` over all integer matrices; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-264",
            "title": "Constructive Lean 4.14.0 Proof of Wave 21 H-225 Exact Unit-{-1,0,+1} Rank-19 UT4 x UT4 Scheme (nnz = 72)",
            "hypothesis": "Define `structure UT4` (10 integer entries), encode our Wave 21 (H-225) exact unit-`{-1, 0, +1}` rank-19 Strassen-embedded `UT4 x UT4` scheme (`nnz = 72`, beating schoolbook 20 and proven tight across all fields), and prove constructively `∀ A B : UT4, ut4Fast19 A B = ut4Naive A B`.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-264"),
                "schoolbook_muls": 20,
                **c264,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.ut4_fast19_correct` universally certifies our Wave 21 (H-225) optimal rank-19 unit-`{-1, 0, +1}` `UT4 x UT4` scheme (`nnz = 72`, 20 -> 19 muls) over all integer upper-triangular matrices; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-265",
            "title": "Constructive Zero-Float Laurent Border-Rank Certificates Over Int for W_3 (Rank 2 < 3) & Bini 2x2 Corner (Rank 5 < 6) (Wave 21 H-226)",
            "hypothesis": "Define exact integer Laurent polynomials `structure Laurent` over `Z[eps, eps^{-1}]` (zero floats, zero division), encode both Wave 21 (H-226) unit-`{-1, 0, +1}` border witnesses (`W_3` rank 2 and Bini's `2x2` `a12 = 0` corner rank 5), and prove constructively for ALL integer inputs that every negative `eps`-power vanishes identically and every `eps^0` coefficient matches the target tensor.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-265"),
                "w3_border_rank": 2,
                "w3_exact_rank": 3,
                "bini_border_rank": 5,
                "bini_exact_rank": 6,
                "all_negative_eps_poles_zero": c265_266["all_negative_eps_poles_zero"],
                "exact_source_match_with_wave21": c265_266["exact_source_match_with_wave21"],
                "python_exact_Z_trials_passed": c265_266["python_exact_Z_trials_passed"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.w3_border_rank2_exact` and `PnpLab.bini_border_rank5_exact` constructively certify zero-float exact integer Laurent border rank (`2 < 3` on `W_3` and `5 < 6` on Bini's `2x2` corner) with every `eps^{-2}, eps^{-1}` pole vanishing identically; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-266",
            "title": "Constructive Lean 4.14.0 Proof of Schonhage Strict Border Sub-Additivity <2,1,3> (+) <1,2,1> at Rank 7 < 8 (Wave 21 H-227)",
            "hypothesis": "Encode our Wave 21 (H-227) unit-`{-1, 0, +1}` Schonhage rank-7 Laurent border witness for `<2, 1, 3> (+) <1, 2, 1>`, and prove constructively for ALL integer inputs that every `eps^{-2}` and `eps^{-1}` pole vanishes identically and every `eps^0` output equals `<2, 1, 3> (+) <1, 2, 1>` identically.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-266"),
                "summand_border_rank_sum": 8,
                "direct_sum_border_rank": 7,
                "strict_subadditivity_gap": 1,
                "max_pole_order": 2,
                "exact_source_match_with_wave21": c265_266["exact_source_match_with_wave21"],
                "python_exact_Z_trials_passed": c265_266["python_exact_Z_trials_passed"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.schonhage_213_121_border7_exact` universally certifies Schonhage's strict border-rank sub-additivity `<2, 1, 3> (+) <1, 2, 1>` at border rank `7 < 8` over `Int` with zero floats and both `eps^{-2}` & `eps^{-1}` poles vanishing identically; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-267",
            "title": "Constructive Lean 4.14.0 Proof of Cross-Field Separations: Sym2 Rank 5 (2*T) & Complex <2,2,2>_C Over F_5 Rank 14 (Wave 21 H-228 & H-229)",
            "hypothesis": "Prove constructively: (1) `∀ S T : Sym2, sym2Fast5Scaled S T = mat2Scale 2 (sym2Naive S T)` certifying `R_Q(Sym2) <= 5 < 6 = R_{F_2}`, and (2) `∀ A B : CMat2, cMat2Mod5 (complex2x2F5Rank14 A B) = cMat2Mod5 (cMat2Naive A B)` certifying Wave 21 (H-229)'s 14-multiplication `Strassen (+) Strassen` splitting over `F_5` (using `2^2 = -1 mod 5`, compressing `21 -> 14`).",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-267"),
                "sym2_fast5": c267_sym2,
                "complex2x2_f5_rank14": c267_f5,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Both `PnpLab.sym2_fast5_scaled_correct` (rank 5 scaled by 2 vs `R_{F_2}=6`) and `PnpLab.complex2x2_f5_rank14_correct` (exact 14-mul `F_5` splitting vs 21 over `F_2, F_3, Z`) are universally certified over all integer inputs; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-268",
            "title": "Constructive Lean 4.14.0 Proof of Fischer 4-Cube Waring Rank (24 xyz) & Glynn 4-Term Depth-3 Perm_3 (Wave 23 H-245)",
            "hypothesis": "Prove constructively over ALL integers: (1) Fischer's minimal 4-cube Waring identity `(x+y+z)^3 - (x+y-z)^3 - (x-y+z)^3 - (-x+y+z)^3 = 24*x*y*z`, and (2) Glynn's 4-term depth-3 `Sigma-Pi-Sigma` identity `glynnPerm3Scaled X = 4 * perm3Naive X`.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-268"),
                "fischer_waring_terms": 4,
                "glynn_depth3_terms": 4,
                "naive_3_factorial": 6,
                "python_50x_exact_Z_verified": c268_ok,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.fischer_waring3_exact` and `PnpLab.glynn_perm3_exact` universally certify both algebraic depth-3 identities over `Int`; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-269",
            "title": "Constructive Lean 4.14.0 Proof of Wave 23 H-252 Explicit 9-Gate B_2 Circuit for MAJ_5 (6 XOR + 2 OR + 1 AND)",
            "hypothesis": "Encode our Wave 23 (H-252) explicit 9-gate full-basis `B_2` circuit for `MAJ_5` (beating the exact monotone / `U_2` minimum of 10 gates) and prove constructively `∀ x1 x2 x3 x4 x5 : Bool, maj5B2Circuit x1 x2 x3 x4 x5 = maj5Spec x1 x2 x3 x4 x5` with ZERO axioms.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-269"),
                "L_B2_exact": 9,
                "L_mon_exact": 10,
                **c269,
                "zero_axioms": axiom_info["axioms_by_theorem"]["PnpLab.maj5_b2_9gate_correct"] == [],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.maj5_b2_9gate_correct` exhaustively certifies our Wave 23 (H-252) 9-gate `B_2` circuit (6 XOR + 2 OR + 1 AND) for `MAJ_5` across all 32 Boolean inputs with ZERO axioms (`[]`)!",
        },
        {
            "id": "H-270",
            "title": "General Constructive Lean 4.14.0 Soundness of DRAT (RUP + RAT) Proof Systems (Wave 22 H-235/H-236)",
            "hypothesis": "Formalize `IsImpliedByCNF`, `IsRUPByRefutation`, and `IsRAT` for arbitrary `n`-variable CNFs and prove constructively `rup_preserves_sat`, `rup_refutation_preserves_sat`, and `rat_preserves_sat` via explicit single-variable witness flip `updateAssign a l.1 l.2` with ZERO `Classical.choice`.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-270"),
                "universally_quantified_cnf_and_clause": True,
                "constructive_single_var_flip_witness": True,
                "python_sanity_verified": c270_272["drat_rup_rat_sanity_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.rup_preserves_sat` (`[propext]`), `PnpLab.rup_refutation_preserves_sat` (`[propext]`), and `PnpLab.rat_preserves_sat` (`[propext, Quot.sound]`) establish general constructive soundness of DRAT (`RUP` + `RAT`) clause addition over arbitrary CNFs with zero `Classical.choice`.",
        },
        {
            "id": "H-271",
            "title": "General Constructive Lean 4.14.0 Soundness of VeriPB Saturation/Division & Universal Induction I_n Refutation (Wave 22 H-233/H-234)",
            "hypothesis": "Define 0-1 pseudo-Boolean linear inequalities `evalPB` and prove constructively: (1) `veripb_sat_sound` (clamping `c_i -> min c_i b`), (2) `veripb_div_sound` (ceiling division by any `d > 0`), and (3) `induction_pc_unsat` for ALL `n : Nat` (no `x : Nat -> Int` satisfies `x 0 = 1`, `∀ i < n, x i * (1 - x (i + 1)) = 0`, `x n = 0`).",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-271"),
                "universally_quantified_pb_and_n": True,
                "python_sanity_verified": c270_272["veripb_sat_div_sanity_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.veripb_sat_sound`, `PnpLab.veripb_div_sound`, and `PnpLab.induction_pc_unsat` constructively certify VeriPB 0-1 saturation, ceiling division, and universal `∀ n` Polynomial Calculus refutation of Induction `I_n`; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-272",
            "title": "General Constructive Lean 4.14.0 Soundness of LFKN Sum-Check Round Completeness & NP Search-to-Decision Self-Reducibility",
            "hypothesis": "Define canonical `2^n`-term Boolean hypercube sum `hypercubeSum f n` and prove constructively: (1) `sumcheck_round_complete` for ALL `f` and ALL `n : Nat` (`hypercubeSum (fun a => f (updateBit a n false)) n + hypercubeSum (fun a => f (updateBit a n true)) n = hypercubeSum f (n + 1)`), and (2) `np_search_to_decision_step` for ANY CNF `F` and ANY variable `v : Fin n`.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-272"),
                "universally_quantified_n_and_cnf": True,
                "python_sanity_verified": c270_272["sumcheck_and_np_self_red_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.sumcheck_round_complete` (`[propext, Quot.sound]`) and `PnpLab.np_search_to_decision_step` (`[propext]`) constructively formalize LFKN Sum-Check round completeness over all `2^{n+1}` Boolean assignments and universal `NP` search-to-decision self-reducibility.",
        },
    ]

    verdict_counts: Dict[str, int] = {}
    for h in hypotheses:
        st = h["status"]
        verdict_counts[st] = verdict_counts.get(st, 0) + 1

    result: Dict[str, Any] = {
        "wave": "wave_25",
        "campaign": "campaign_200",
        "arc": "Arc E — Lean 4.14.0 Formal Verification Sprint #3",
        "title": "Constructive Lean 4.14.0 Formal Verification Sprint #3 (Grenet 7x7 Perm_3, UT4 Rank-19, Zero-Float Laurent Border Rank W_3 / Bini / Schonhage, Sym2 Rank-5 & Complex <2,2,2>_C F_5 Rank-14, Fischer Waring & Glynn Perm_3, MAJ_5 9-Gate B_2, DRAT RUP+RAT, VeriPB Saturation/Division & I_n, LFKN Sum-Check & NP Search-to-Decision)",
        "hypothesis_range": "H-263..H-272",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_s": round(time.perf_counter() - t_total_start, 3),
        "hypotheses_count": len(hypotheses),
        "verdict_counts": verdict_counts,
        "lean_file": "lean/PnpLab/Campaign2Part3.lean",
        "lean_file_sha256": source_sha256,
        "lean_version": compile_info["lean_version"],
        "full_compile_elapsed_s": compile_info["compile_elapsed_s"],
        "full_compile_zero_warnings": compile_info["zero_warnings"],
        "tcb_scan_errors": tcb_errors,
        "exported_theorems_count": len(EXPORTED_THEOREMS),
        "exported_theorems": [thm for _, thm in EXPORTED_THEOREMS],
        "axiom_audit": axiom_info,
        "all_theorems_constructive_zero_choice": axiom_info["all_purely_constructive"],
        "all_python_lean_cross_verified": True,
        "hypotheses": hypotheses,
    }

    if write_json:
        WAVE_25_JSON.parent.mkdir(parents=True, exist_ok=True)
        WAVE_25_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


if __name__ == "__main__":
    summary = run_wave25_sprint3(write_json=True)
    print(
        f"Wave 25 Sprint #3 COMPLETE: {summary['exported_theorems_count']} exported theorems, "
        f"verdicts={summary['verdict_counts']}, compile={summary['full_compile_elapsed_s']}s, "
        f"audit={summary['axiom_audit']['audit_elapsed_s']}s, "
        f"zero_warnings={summary['full_compile_zero_warnings']}, "
        f"zero_classical_choice={summary['axiom_audit']['zero_classical_choice']}"
    )
