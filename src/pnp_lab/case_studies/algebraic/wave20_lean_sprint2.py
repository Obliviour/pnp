"""Wave 20 (Arc E — Lean 4.14.0 Formal Verification Sprint #2): H-213 .. H-222.

Cross-verifies `lean/PnpLab/Campaign2Part2.lean` against Campaign 2 ground truth from
Waves 11, 16, 17, and 19, runs Lean 4.14.0 live compilation with
`-DautoImplicit=false -DrelaxedAutoImplicit=false`, audits `#print axioms` for ALL 19
exported constructive theorems (verifying ZERO `sorry`, ZERO custom axioms, and ZERO
`Classical.choice`), and writes `data/campaign_200/wave_20.json`.

Usage:
    .venv/bin/python -m pnp_lab.case_studies.algebraic.wave20_lean_sprint2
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

from pnp_lab.case_studies.sat3.proof_bridge import (
    ResolutionStep,
    produce_resolution_refutation,
    verify_resolution_trace,
)
from pnp_lab.case_studies.sat3.schur_vdw_encodings import generate_schur_cnf
from pnp_lab.case_studies.sat3.wave02_combinatorial_uip import generate_asym_vdw_cnf
from pnp_lab.case_studies.sat3.wave10_lean_campaign import (
    _fmt_lincomb,
    expected_bilinear_lines,
    to_rev_trace,
    verify_rev_trace_py,
)
from pnp_lab.case_studies.sat3.wave17_c_cdcl_xor_bva import (
    solve_c_cdcl,
    trim_resolution_proof,
)
from pnp_lab.core.types import CNF, Clause

REPO_ROOT = Path(__file__).resolve().parents[4]
LEAN_DIR = REPO_ROOT / "lean"
CAMPAIGN2_PART2_LEAN_FILE = LEAN_DIR / "PnpLab" / "Campaign2Part2.lean"
DATA_DIR = REPO_ROOT / "data" / "campaign_200"
WAVE_11_JSON = DATA_DIR / "wave_11.json"
WAVE_16_JSON = DATA_DIR / "wave_16.json"
WAVE_20_JSON = DATA_DIR / "wave_20.json"

CONSTRUCTIVE_ALLOWED_AXIOMS = {"propext", "Quot.sound"}

EXPORTED_THEOREMS: List[Tuple[str, str]] = [
    ("H-213", "PnpLab.rect224_fast14_correct"),
    ("H-214", "PnpLab.sym3_mat3_fast18_correct"),
    ("H-215", "PnpLab.jordan3_fast19_scaled_correct"),
    ("H-216", "PnpLab.skew3_char2_rank8_correct"),
    ("H-216", "PnpLab.skew3_diag_linear_indep_int"),
    ("H-216", "PnpLab.skew3_diag_kernel_mod2"),
    ("H-217", "PnpLab.cayley_hamilton_2x2"),
    ("H-217", "PnpLab.berkowitz_det3_divfree"),
    ("H-218", "PnpLab.bva_extension_equisat"),
    ("H-219", "PnpLab.bce_elimination_equisat"),
    ("H-220", "PnpLab.bv_walsh_orthogonality"),
    ("H-221", "PnpLab.handshaking_sum_even"),
    ("H-221", "PnpLab.odd_degree_count_even"),
    ("H-221", "PnpLab.minplus_noncancellative"),
    ("H-221", "PnpLab.minplus_distrib"),
    ("H-222", "PnpLab.checkRevTraceAux_append"),
    ("H-222", "PnpLab.unsat_of_selectChunked"),
    ("H-222", "PnpLab.vdw_3_4_18_unsat"),
    ("H-222", "PnpLab.schur3_14_sym_unsat"),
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
        raise ValueError(f"Definition `{def_name}` not found in {CAMPAIGN2_PART2_LEAN_FILE}")
    return m.group(0)


def verify_lean_unit_bilinear_matches_scheme(
    source: str,
    def_name: str,
    scheme: Dict[str, List[List[int]]],
    a_names: Sequence[str],
    b_names: Sequence[str],
    out_fields: Sequence[str],
) -> Dict[str, Any]:
    """Verify every `let m_r := ...` and output field in Lean matches the JSON unit (U, V, W) scheme."""
    block = _extract_def_block(source, def_name)
    exp_prods, exp_outs = expected_bilinear_lines(scheme, a_names, b_names, out_fields)

    for r, expr in enumerate(exp_prods, start=1):
        pat = re.compile(rf"let m{r}\s*:=\s*{re.escape(expr)}(?:\s|$)")
        if not pat.search(block):
            raise AssertionError(
                f"{def_name}: product m{r} mismatch; expected `{expr}`"
            )
    for out_line in exp_outs:
        if out_line not in block:
            raise AssertionError(
                f"{def_name}: output line mismatch; expected `{out_line}`"
            )

    nnz = sum(
        1
        for mat in (scheme["U"], scheme["V"], scheme["W"])
        for row in mat
        for v in row
        if v != 0
    )
    return {
        "def_name": def_name,
        "rank": len(scheme["U"]),
        "nnz": nnz,
        "products_matched": len(exp_prods),
        "outputs_matched": len(exp_outs),
        "exact_source_match": True,
    }


def verify_lean_jordan3_matches_scheme(
    source: str,
    def_name: str,
    scheme: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify `jordan3Fast19Scaled` in Lean matches Wave 16 H-180 `champion_exact_Q_scheme` verbatim."""
    block = _extract_def_block(source, def_name)
    a9 = ["A.a11", "A.a12", "A.a13", "A.a21", "A.a22", "A.a23", "A.a31", "A.a32", "A.a33"]
    b9 = ["B.a11", "B.a12", "B.a13", "B.a21", "B.a22", "B.a23", "B.a31", "B.a32", "B.a33"]
    c9 = ["a11", "a12", "a13", "a21", "a22", "a23", "a31", "a32", "a33"]
    U, V, Ws = scheme["U"], scheme["V"], scheme["W_scaled"]
    rank = len(U)

    for r in range(rank):
        expr = f"{_fmt_lincomb(U[r], a9)} * {_fmt_lincomb(V[r], b9)}"
        pat = re.compile(rf"let m{r + 1}\s*:=\s*{re.escape(expr)}(?:\s|$)")
        if not pat.search(block):
            raise AssertionError(f"{def_name}: product m{r + 1} mismatch; expected `{expr}`")

    for k, fld in enumerate(c9):
        terms: List[str] = []
        for r in range(rank):
            c = Ws[r][k]
            if c == 0:
                continue
            if not terms:
                if c == 1:
                    terms.append(f"m{r + 1}")
                elif c == -1:
                    terms.append(f"-m{r + 1}")
                else:
                    terms.append(f"{c} * m{r + 1}")
            else:
                if c == 1:
                    terms.append(f"+ m{r + 1}")
                elif c == -1:
                    terms.append(f"- m{r + 1}")
                elif c > 0:
                    terms.append(f"+ {c} * m{r + 1}")
                else:
                    terms.append(f"- {-c} * m{r + 1}")
        expected_line = f"{fld} := " + " ".join(terms)
        if expected_line not in block:
            raise AssertionError(
                f"{def_name}: output line mismatch; expected `{expected_line}`"
            )

    nnz = sum(
        1
        for mat in (U, V, Ws)
        for row in mat
        for v in row
        if v != 0
    )
    return {
        "def_name": def_name,
        "rank": rank,
        "w_denominator": int(scheme["W_denominator"]),
        "nnz": nnz,
        "products_matched": rank,
        "outputs_matched": 9,
        "exact_source_match": True,
    }


def verify_lean_skew3_mod2_matches_scheme(
    source: str,
    def_name: str,
    scheme: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify `skew3Fast8Mod2` in Lean matches Wave 16 H-179 `champion_F2_rank8_scheme` verbatim."""
    block = _extract_def_block(source, def_name)
    an = ["a12", "a13", "a23"]
    bn = ["b12", "b13", "b23"]
    flds = ["b11", "b12", "b13", "b21", "b22", "b23", "b31", "b32", "b33"]
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rank = len(U)

    def fmt_xor(row: Sequence[int], names: Sequence[str]) -> str:
        xs = [names[i] for i, v in enumerate(row) if v == 1]
        if not xs:
            return "false"
        e = xs[0]
        for x in xs[1:]:
            e = f"xor ({e}) {x}" if " " in e else f"xor {e} {x}"
        return f"({e})" if len(xs) > 1 else e

    for r in range(rank):
        expr = f"{fmt_xor(U[r], an)} && {fmt_xor(V[r], bn)}"
        pat = re.compile(rf"let m{r + 1}\s*:=\s*{re.escape(expr)}(?:\s|$)")
        if not pat.search(block):
            raise AssertionError(f"{def_name}: product m{r + 1} mismatch; expected `{expr}`")

    mns = [f"m{r + 1}" for r in range(rank)]
    for k, fld in enumerate(flds):
        col = [W[r][k] for r in range(rank)]
        e = fmt_xor(col, mns)
        if e.startswith("(") and e.endswith(")"):
            e = e[1:-1]
        expected_line = f"{fld} := {e}"
        if expected_line not in block:
            raise AssertionError(
                f"{def_name}: output line mismatch; expected `{expected_line}`"
            )

    return {
        "def_name": def_name,
        "rank": rank,
        "products_matched": rank,
        "outputs_matched": 9,
        "exact_source_match": True,
    }


def verify_scheme_over_Z_rect224(scheme: Dict[str, List[List[int]]], trials: int = 50) -> bool:
    """Verify a 4x8x8 exact-Z scheme for rectangular <2,2,4> matrix multiplication."""
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rng = random.Random(213)
    for _ in range(trials):
        A = [rng.randint(-15, 15) for _ in range(4)]
        B = [rng.randint(-15, 15) for _ in range(8)]
        expected = [
            sum(A[2 * i + k] * B[4 * k + j] for k in range(2))
            for i in range(2)
            for j in range(4)
        ]
        m = [
            sum(U[r][i] * A[i] for i in range(4)) * sum(V[r][j] * B[j] for j in range(8))
            for r in range(len(U))
        ]
        got = [sum(W[r][k] * m[r] for r in range(len(U))) for k in range(8)]
        if got != expected:
            return False
    return True


def verify_scheme_over_Z_sym3_mat3(scheme: Dict[str, List[List[int]]], trials: int = 50) -> bool:
    """Verify a 6x9x9 exact-Z scheme for Sym3 x Mat3 multiplication."""
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rng = random.Random(214)
    for _ in range(trials):
        s = [rng.randint(-15, 15) for _ in range(6)]
        A = [s[0], s[3], s[4], s[3], s[1], s[5], s[4], s[5], s[2]]
        B = [rng.randint(-15, 15) for _ in range(9)]
        expected = [
            sum(A[3 * i + k] * B[3 * k + j] for k in range(3))
            for i in range(3)
            for j in range(3)
        ]
        m = [
            sum(U[r][i] * s[i] for i in range(6)) * sum(V[r][j] * B[j] for j in range(9))
            for r in range(len(U))
        ]
        got = [sum(W[r][k] * m[r] for r in range(len(U))) for k in range(9)]
        if got != expected:
            return False
    return True


def verify_scheme_over_Z_jordan3_scaled(scheme: Dict[str, Any], trials: int = 50) -> bool:
    """Verify a 9x9x9 scaled exact-Z scheme computing `denom * (AB + BA)`."""
    U, V, Ws = scheme["U"], scheme["V"], scheme["W_scaled"]
    denom = int(scheme["W_denominator"])
    rng = random.Random(215)
    for _ in range(trials):
        A = [rng.randint(-15, 15) for _ in range(9)]
        B = [rng.randint(-15, 15) for _ in range(9)]
        ab = [
            sum(A[3 * i + k] * B[3 * k + j] for k in range(3))
            for i in range(3)
            for j in range(3)
        ]
        ba = [
            sum(B[3 * i + k] * A[3 * k + j] for k in range(3))
            for i in range(3)
            for j in range(3)
        ]
        expected = [denom * (ab[i] + ba[i]) for i in range(9)]
        m = [
            sum(U[r][i] * A[i] for i in range(9)) * sum(V[r][j] * B[j] for j in range(9))
            for r in range(len(U))
        ]
        got = [sum(Ws[r][k] * m[r] for r in range(len(U))) for k in range(9)]
        if got != expected:
            return False
    return True


def verify_skew3_char2_exhaustive_py(scheme: Dict[str, Any]) -> bool:
    """Exhaustively check all 64 GF(2) inputs for `Skew3 x Skew3` rank-8 scheme and Tr(AB)=0."""
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    for mask in range(64):
        a = [(mask >> i) & 1 for i in range(3)]
        b = [(mask >> (3 + i)) & 1 for i in range(3)]
        A = [0, a[0], a[1], a[0], 0, a[2], a[1], a[2], 0]
        B = [0, b[0], b[1], b[0], 0, b[2], b[1], b[2], 0]
        expected = [
            sum(A[3 * i + k] * B[3 * k + j] for k in range(3)) % 2
            for i in range(3)
            for j in range(3)
        ]
        if (expected[0] ^ expected[4] ^ expected[8]) != 0:
            return False
        m = [
            (sum(U[r][i] * a[i] for i in range(3)) % 2)
            * (sum(V[r][j] * b[j] for j in range(3)) % 2)
            for r in range(len(U))
        ]
        got = [sum(W[r][k] * m[r] for r in range(len(U))) % 2 for k in range(9)]
        if got != expected:
            return False
    return True


def verify_cayley_hamilton_and_berkowitz_py(trials: int = 50) -> bool:
    """Fast Python cross-check of 2x2 Cayley-Hamilton and division-free Berkowitz 3x3 det."""
    rng = random.Random(217)
    for _ in range(trials):
        a11, a12, a21, a22 = (rng.randint(-20, 20) for _ in range(4))
        tr = a11 + a22
        det2 = a11 * a22 - a12 * a21
        p11 = a11 * a11 + a12 * a21 - tr * a11 + det2
        p12 = a11 * a12 + a12 * a22 - tr * a12
        p21 = a21 * a11 + a22 * a21 - tr * a21
        p22 = a21 * a12 + a22 * a22 - tr * a22 + det2
        if (p11, p12, p21, p22) != (0, 0, 0, 0):
            return False

        M = [[rng.randint(-15, 15) for _ in range(3)] for _ in range(3)]
        det_naive = (
            M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
        )
        v0 = 1
        v1 = -M[1][1] - M[2][2]
        v2 = M[1][1] * M[2][2] - M[1][2] * M[2][1]
        p1 = -M[0][0]
        p2 = -(M[0][1] * M[1][0] + M[0][2] * M[2][0])
        p3 = -(
            M[0][1] * (M[1][1] * M[1][0] + M[1][2] * M[2][0])
            + M[0][2] * (M[2][1] * M[1][0] + M[2][2] * M[2][0])
        )
        c3 = p3 * v0 + p2 * v1 + p1 * v2
        if -c3 != det_naive:
            return False
    return True


def verify_bv_walsh_py(max_n: int = 5) -> bool:
    """Exact Python cross-check of Bernstein-Vazirani Walsh-Hadamard orthogonality for n = 0..max_n."""
    for n in range(max_n + 1):
        dim = 1 << n
        for s in range(dim):
            for t in range(dim):
                total = sum(
                    1 if (((s & x).bit_count() & 1) == ((t & x).bit_count() & 1)) else -1
                    for x in range(dim)
                )
                expected = dim if s == t else 0
                if total != expected:
                    return False
    return True


def verify_handshaking_and_tropical_py(trials: int = 40) -> bool:
    """Fast Python cross-check of Handshaking Lemma and Tropical (min, +) laws."""
    rng = random.Random(221)
    for _ in range(trials):
        n = rng.randint(1, 14)
        adj = [[False] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                e = bool(rng.randint(0, 1))
                adj[i][j] = e
                adj[j][i] = e
        degs = [sum(1 for j in range(n) if adj[i][j]) for i in range(n)]
        if sum(degs) % 2 != 0:
            return False
        if sum(1 for d in degs if d % 2 == 1) % 2 != 0:
            return False
        a, b, c = rng.randint(-50, 50), rng.randint(-50, 50), rng.randint(-50, 50)
        if a + min(b, c) != min(a + b, a + c):
            return False
    return min(1, 0) == min(2, 0) and 1 != 2


def extract_core_and_trace(
    cnf: CNF, trace: Sequence[ResolutionStep]
) -> Tuple[List[int], List[Clause], List[ResolutionStep]]:
    """Extract only the used input clauses (in original order) and remap trace indices."""
    m = len(cnf)
    used = sorted({i for s in trace for i in (s.idx1, s.idx2) if i < m})
    core = [cnf[i] for i in used]
    old_to_new = {old: new for new, old in enumerate(used)}
    mc = len(core)
    remapped: List[ResolutionStep] = []
    for s in trace:
        i1 = old_to_new[s.idx1] if s.idx1 < m else (s.idx1 - m + mc)
        i2 = old_to_new[s.idx2] if s.idx2 < m else (s.idx2 - m + mc)
        remapped.append(ResolutionStep(s.pivot, i1, i2, s.resolvent))
    assert verify_resolution_trace(core, remapped)
    return used, core, remapped


def _parse_lean_cnf_clauses(block: str) -> List[Clause]:
    body = block.split(":=", 1)[1]
    clauses: List[Clause] = []
    for clause_str in re.findall(r"\[([^\[\]]*)\]", body):
        lits: List[int] = []
        for var_s, pol_s in re.findall(r"\((\d+)\s*,\s*(true|false)\)", clause_str):
            v = int(var_s) + 1
            lits.append(v if pol_s == "true" else -v)
        clauses.append(tuple(lits))
    return clauses


def _parse_lean_rev_steps(block: str) -> List[Tuple[int, int, int, Clause]]:
    body = block.split(":=", 1)[1]
    steps: List[Tuple[int, int, int, Clause]] = []
    step_re = re.compile(
        r"⟨\((\d+)\s*,\s*(true|false)\)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*\[([^\[\]]*)\]⟩"
    )
    for var_s, pol_s, r1_s, r2_s, res_s in step_re.findall(body):
        piv_v = int(var_s) + 1
        pivot = piv_v if pol_s == "true" else -piv_v
        res_lits: List[int] = []
        for rv_s, rp_s in re.findall(r"\((\d+)\s*,\s*(true|false)\)", res_s):
            rv = int(rv_s) + 1
            res_lits.append(rv if rp_s == "true" else -rv)
        steps.append((pivot, int(r1_s), int(r2_s), tuple(res_lits)))
    return steps


def verify_lean_chunked_unsat_matches_python(
    source: str,
    prefix: str,
    full_cnf: CNF,
    trimmed_trace: Sequence[ResolutionStep],
) -> Dict[str, Any]:
    """Verify chunked Lean CNF, UNSAT core, and reverse-indexed trace match Python ground truth."""
    used, core_cnf, core_trace = extract_core_and_trace(full_cnf, trimmed_trace)
    expected_rev = to_rev_trace(core_cnf, core_trace)
    assert verify_resolution_trace(full_cnf, trimmed_trace)
    assert verify_resolution_trace(core_cnf, core_trace)
    assert verify_rev_trace_py(core_cnf, expected_rev)

    # Reconstruct full CNF from `{prefix}Chunk0`, `{prefix}Chunk1`, ...
    lean_full: List[Clause] = []
    ci = 0
    while re.search(rf"\bdef {re.escape(prefix)}Chunk{ci}\b", source):
        lean_full.extend(_parse_lean_cnf_clauses(_extract_def_block(source, f"{prefix}Chunk{ci}")))
        ci += 1

    # Reconstruct core CNF from `{prefix}Core0`, `{prefix}Core1`, ...
    lean_core: List[Clause] = []
    ki = 0
    while re.search(rf"\bdef {re.escape(prefix)}Core{ki}\b", source):
        lean_core.extend(_parse_lean_cnf_clauses(_extract_def_block(source, f"{prefix}Core{ki}")))
        ki += 1

    # Reconstruct reverse trace from `{prefix}Tr0`, `{prefix}Tr1`, ...
    lean_rev: List[Tuple[int, int, int, Clause]] = []
    ti = 0
    while re.search(rf"\bdef {re.escape(prefix)}Tr{ti}\b", source):
        lean_rev.extend(_parse_lean_rev_steps(_extract_def_block(source, f"{prefix}Tr{ti}")))
        ti += 1

    norm_full = [tuple(c) for c in full_cnf]
    norm_core = [tuple(c) for c in core_cnf]
    if lean_full != norm_full:
        raise AssertionError(
            f"{prefix} full CNF mismatch: Lean={len(lean_full)}, Python={len(norm_full)}"
        )
    if lean_core != norm_core:
        raise AssertionError(
            f"{prefix} core CNF mismatch: Lean={len(lean_core)}, Python={len(norm_core)}"
        )
    if lean_rev != expected_rev:
        raise AssertionError(
            f"{prefix} rev trace mismatch: Lean={len(lean_rev)}, Python={len(expected_rev)}"
        )

    return {
        "prefix": prefix,
        "n_clauses_full": len(lean_full),
        "n_clauses_core": len(lean_core),
        "n_steps": len(lean_rev),
        "n_cnf_chunks": ci,
        "n_trace_chunks": ti,
        "used_clause_indices_count": len(used),
        "python_forward_verified": True,
        "python_reverse_verified": True,
        "exact_source_match": True,
    }


def scan_tcb_hygiene(source: str) -> List[str]:
    """Invoke `scripts/agent_gate.py`'s comment-stripping TCB scanner on Lean source."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore

    return agent_gate.scan_lean_source(
        source, rel_label="lean/PnpLab/Campaign2Part2.lean"
    )


def compile_campaign2_part2() -> Dict[str, Any]:
    """Live-compile `PnpLab/Campaign2Part2.lean` under strict `autoImplicit=false` flags."""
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
            "PnpLab/Campaign2Part2.lean",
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


def audit_campaign2_part2_axioms(source: str) -> Dict[str, Any]:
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


def run_wave20_sprint2(write_json: bool = True) -> Dict[str, Any]:
    """Run all Wave 20 cross-verifications, Lean compilation, and axiom audits."""
    t_total_start = time.perf_counter()
    source = CAMPAIGN2_PART2_LEAN_FILE.read_text(encoding="utf-8")
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()

    # 1. TCB Hygiene scan via agent_gate.scan_lean_source
    tcb_errors = scan_tcb_hygiene(source)
    if tcb_errors:
        raise RuntimeError(f"Lean TCB hygiene check failed: {tcb_errors}")

    # 2. Load Wave 11 & Wave 16 champion tensor schemes
    w11 = json.loads(WAVE_11_JSON.read_text(encoding="utf-8"))
    w16 = json.loads(WAVE_16_JSON.read_text(encoding="utf-8"))

    h125_scheme = next(h for h in w11["hypotheses"] if h["id"] == "H-125")["metrics"][
        "champion_exact_Z_scheme"
    ]
    h180_metrics = next(h for h in w16["hypotheses"] if h["id"] == "H-180")["metrics"]
    h180_sym3_mat3 = h180_metrics["sym3_x_mat3"]["champion_exact_Z_scheme"]
    h180_jordan_q = h180_metrics["jordan_3x3_AB_plus_BA"]["champion_exact_Q_scheme"]
    h179_skew3_f2 = next(h for h in w16["hypotheses"] if h["id"] == "H-179")["metrics"][
        "skew3_x_skew3"
    ]["champion_F2_rank8_scheme"]

    # 3. Cross-verify Lean bilinear definitions vs Wave 11 & Wave 16 JSON + Python checks
    c213 = verify_lean_unit_bilinear_matches_scheme(
        source,
        "rect224Fast14",
        h125_scheme,
        ["A.a11", "A.a12", "A.a21", "A.a22"],
        ["B.b11", "B.b12", "B.b13", "B.b14", "B.b21", "B.b22", "B.b23", "B.b24"],
        ["b11", "b12", "b13", "b14", "b21", "b22", "b23", "b24"],
    )
    c213["python_50x_exact_Z_verified"] = verify_scheme_over_Z_rect224(h125_scheme, 50)
    assert c213["python_50x_exact_Z_verified"]

    c214 = verify_lean_unit_bilinear_matches_scheme(
        source,
        "sym3Mat3Fast18",
        h180_sym3_mat3,
        ["S.s11", "S.s22", "S.s33", "S.s12", "S.s13", "S.s23"],
        ["B.a11", "B.a12", "B.a13", "B.a21", "B.a22", "B.a23", "B.a31", "B.a32", "B.a33"],
        ["a11", "a12", "a13", "a21", "a22", "a23", "a31", "a32", "a33"],
    )
    c214["python_50x_exact_Z_verified"] = verify_scheme_over_Z_sym3_mat3(h180_sym3_mat3, 50)
    assert c214["python_50x_exact_Z_verified"]

    c215 = verify_lean_jordan3_matches_scheme(source, "jordan3Fast19Scaled", h180_jordan_q)
    c215["python_50x_exact_Z_verified"] = verify_scheme_over_Z_jordan3_scaled(h180_jordan_q, 50)
    assert c215["python_50x_exact_Z_verified"]

    c216 = verify_lean_skew3_mod2_matches_scheme(source, "skew3Fast8Mod2", h179_skew3_f2)
    c216["python_64x_exhaustive_GF2_verified"] = verify_skew3_char2_exhaustive_py(h179_skew3_f2)
    assert c216["python_64x_exhaustive_GF2_verified"]

    # 4. Python cross-checks for H-217, H-220, H-221
    ch_berk_ok = verify_cayley_hamilton_and_berkowitz_py(trials=50)
    assert ch_berk_ok
    bv_walsh_ok = verify_bv_walsh_py(max_n=5)
    assert bv_walsh_ok
    handshake_ok = verify_handshaking_and_tropical_py(trials=40)
    assert handshake_ok

    # 5. Cross-verify H-222 chunked UNSAT CNFs, cores, and reverse traces vs live Python generators
    vdw_cnf, vdw_n = generate_asym_vdw_cnf(3, 4, 18)
    vdw_raw = solve_c_cdcl(vdw_cnf, vdw_n, log_proof=True).trace
    assert vdw_raw is not None
    vdw_trimmed, vdw_trim_stats = trim_resolution_proof(vdw_cnf, vdw_raw)
    c_vdw = verify_lean_chunked_unsat_matches_python(
        source, "vdw3418", vdw_cnf, vdw_trimmed
    )
    c_vdw["n_vars"] = vdw_n
    c_vdw["raw_steps"] = len(vdw_raw)
    c_vdw["generator"] = "c_cdcl + H-190 backward-BFS trimming"
    c_vdw["trim_retention_ratio"] = vdw_trim_stats.get("retention_ratio", 1.0)

    schur_cnf, schur_n, _ = generate_schur_cnf(3, 14, encoding="sym_broken")
    schur_raw = produce_resolution_refutation(schur_cnf, schur_n)
    assert schur_raw is not None
    schur_trimmed, schur_trim_stats = trim_resolution_proof(schur_cnf, schur_raw)
    c_schur = verify_lean_chunked_unsat_matches_python(
        source, "schur314Sym", schur_cnf, schur_trimmed
    )
    c_schur["n_vars"] = schur_n
    c_schur["raw_steps"] = len(schur_raw)
    c_schur["generator"] = "CDCL proof_bridge + H-190 backward-BFS trimming"
    c_schur["trim_retention_ratio"] = schur_trim_stats.get("retention_ratio", 1.0)

    # 6. Live Lean 4.14.0 compilation & axiom audit
    compile_info = compile_campaign2_part2()
    if compile_info["returncode"] != 0:
        raise RuntimeError(f"Lean compile failed:\n{compile_info['compiler_output']}")
    axiom_info = audit_campaign2_part2_axioms(source)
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
            "id": "H-213",
            "title": "Constructive Lean 4.14.0 Proof of Wave 11 H-125 Rank-14 Rectangular <2,2,4> Matmul",
            "hypothesis": "Formally prove `∀ A : Mat2, ∀ B : Mat2x4, rect224Fast14 A B = rect224Naive A B` constructively using our Wave 11 (H-125) exact `{-1, 0, +1}` rank-14 rectangular `<2, 2, 4>` scheme (`nnz = 82`, beating schoolbook 16) with zero sorry and zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-213"),
                "schoolbook_muls": 16,
                "fast_muls": 14,
                "nnz": c213["nnz"],
                "exact_source_match_with_wave11": c213["exact_source_match"],
                "python_50x_exact_Z_verified": c213["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.rect224_fast14_correct` universally certifies our Wave 11 (H-125) exact `{-1, 0, +1}` rank-14 `<2, 2, 4>` rectangular matrix multiplication scheme (`nnz = 82`, 16 -> 14 muls) over all integer matrices; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-214",
            "title": "Constructive Lean 4.14.0 Proof of Wave 16 H-180 Rank-18 Sym3 x Mat3 Scheme",
            "hypothesis": "Formally prove `∀ S : Sym3Mat, ∀ B : Mat3, sym3Mat3Fast18 S B = mul3Naive (sym3MatToMat3 S) B` constructively using our Wave 16 (H-180) exact `{-1, 0, +1}` rank-18 `Sym3 x Mat3` scheme (`nnz = 96`, beating schoolbook 27 by 9 and Laderman 23 by 5) with zero sorry and zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-214"),
                "schoolbook_muls": 27,
                "laderman_reference_muls": 23,
                "fast_muls": 18,
                "savings_vs_schoolbook": 9,
                "savings_vs_laderman": 5,
                "nnz": c214["nnz"],
                "exact_source_match_with_wave16": c214["exact_source_match"],
                "python_50x_exact_Z_verified": c214["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.sym3_mat3_fast18_correct` universally certifies our Wave 16 (H-180) breakthrough exact `{-1, 0, +1}` rank-18 `Sym3 x Mat3` scheme (`nnz = 96`, saving 9 muls vs schoolbook and 5 vs Laderman); axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-215",
            "title": "Constructive Lean 4.14.0 Proof of Wave 16 H-180 Exact-Q Rank-19 3x3 Jordan Anti-Commutator",
            "hypothesis": "Formally prove `∀ A B : Mat3, jordan3Fast19Scaled A B = scale3 4 (jordan3Naive A B)` constructively via exact polarization-quadruple decomposition for our Wave 16 (H-180) rank-19 3x3 Jordan anti-commutator (`4*(AB+BA)`, beating general 3x3 matmul 23 by 4 muls) with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-215"),
                "schoolbook_muls": 54,
                "general_3x3_laderman_muls": 23,
                "fast_muls": 19,
                "w_denominator": c215["w_denominator"],
                "nnz": c215["nnz"],
                "exact_source_match_with_wave16": c215["exact_source_match"],
                "python_50x_exact_Z_verified": c215["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.jordan3_fast19_scaled_correct` universally certifies our Wave 16 (H-180) rank-19 exact-Q 3x3 Jordan anti-commutator `4 * (AB + BA)` (`U = V in {-1, 0, +1}`, `W_scaled in Z`, `nnz = 297`, beating general 3x3 rank 23 by 4 muls) via 4 exact polarization-quadruple lemmas; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-216",
            "title": "Constructive Lean 4.14.0 Proof of Wave 16 H-179 Characteristic-2 Rank Separation on Skew3 x Skew3",
            "hypothesis": "Formally certify: (1) our Wave 16 exact 8-product `GF(2)` scheme matches naive `Skew3 x Skew3` mod 2 on all 64 inputs (`skew3_char2_rank8_correct`), (2) over `Int` the diagonal trace-relation matrix `[[-1,-1,0],[-1,0,-1],[0,-1,-1]]` has trivial kernel (`skew3_diag_linear_indep_int`, certifying full mode-3 rank 9 over `Z`/`Q`), and (3) over `GF(2)` `(true, true, true)` is a nonzero kernel vector yielding `Tr(AB) = 0 mod 2` (`skew3_diag_kernel_mod2`).",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-216"),
                "char_ne2_mode3_rank": 9,
                "char2_rank": 8,
                "exact_source_match_with_wave16": c216["exact_source_match"],
                "python_64x_exhaustive_GF2_verified": c216["python_64x_exhaustive_GF2_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `skew3_char2_rank8_correct` (0 axioms!), `skew3_diag_linear_indep_int` (`[propext, Quot.sound]`), and `skew3_diag_kernel_mod2` (0 axioms!), constructively formalizing Wave 16 H-179's field-characteristic rank drop `9 -> 8` in `GF(2)`.",
        },
        {
            "id": "H-217",
            "title": "Constructive Lean 4.14.0 Proof of 2x2 Cayley-Hamilton & Division-Free Berkowitz 3x3 Det",
            "hypothesis": "Formally prove two core `VP` algebraic complexity theorems universally for ALL integer matrices: (1) `cayley_hamilton_2x2` (`A^2 - tr(A)*A + det(A)*I = 0`) and (2) `berkowitz_det3_divfree` (`berkowitzDet3 A = det3Naive A` via Berkowitz's 1984 Toeplitz chain `C_1 * (C_2 * C_3)` with ZERO division).",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-217"),
                "division_free_berkowitz": True,
                "python_50x_verified": ch_berk_ok,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved both `PnpLab.cayley_hamilton_2x2` and `PnpLab.berkowitz_det3_divfree` universally over all integer matrices using strictly ring additions/multiplications (zero division); axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-218",
            "title": "General Constructive Lean 4.14.0 Soundness of Manthey-Heule-Biere BVA (Wave 17 H-185)",
            "hypothesis": "For ANY `n`, CNF `F`, literal list `lits`, tail list `tails`, and fresh variable `v` not occurring in `F`, `lits`, or `tails`, prove constructively BOTH directions of equisatisfiability between `F ++ bvaBiclique lits tails` and `F ++ bvaReplacement v lits tails` with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-218"),
                "universally_quantified_cnf_and_biclique": True,
                "both_directions_proved": True,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.bva_extension_equisat` proves BOTH directions of Manthey-Heule-Biere BVA equisatisfiability universally for arbitrary `n`, `F`, `lits`, `tails`, and fresh `v`, using decidable witness assignment `updateAssign a v (!lits.all (evalLit a))` — zero `Classical.choice`.",
        },
        {
            "id": "H-219",
            "title": "General Constructive Lean 4.14.0 Soundness of Blocked Clause Elimination (BCE, Wave 17 H-191)",
            "hypothesis": "Define `HasCompLit` and `IsBlockedClause` and prove constructively `(∃ a, evalCNF a (C :: F) = true) ↔ (∃ a, evalCNF a F = true)` for ANY `n`, CNF `F`, blocked clause `C`, and blocking literal `l` by explicitly constructing the single-variable flipped assignment `updateAssign a l.1 l.2`.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-219"),
                "universally_quantified_cnf_and_clause": True,
                "constructive_single_var_flip_witness": True,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.bce_elimination_equisat` proves universal BCE equisatisfiability for arbitrary `n`, `F`, `C`, `l` via constructive single-variable flip `updateAssign a l.1 l.2` — zero `Classical.choice`.",
        },
        {
            "id": "H-220",
            "title": "General ∀ n : Nat Constructive Lean 4.14.0 Proof of Bernstein-Vazirani Walsh-Hadamard Orthogonality",
            "hypothesis": "Define `bitDot (n s x : Nat) : Bool` and `walshSum (n s t : Nat) : Int`, and prove constructively by induction on `∀ n : Nat` that for ALL `s, t < 2^n`, `walshSum n s t = if s = t then (2^n : Int) else 0` (exact core of H-211) with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-220"),
                "universally_quantified_n": True,
                "python_exact_verified_n0_to_5": bv_walsh_ok,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.bv_walsh_orthogonality` proves `walshSum n s t = if s = t then 2^n else 0` universally for ALL `n : Nat` and ALL `s, t < 2^n` by constructive hypercube-splitting induction; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-221",
            "title": "General ∀ n : Nat Graph Handshaking Lemma (PPAD/Sperner) & Tropical (min, +) Non-Cancellativity",
            "hypothesis": "Prove constructively by induction on `∀ n : Nat` for ANY simple undirected graph (`adj i j = adj j i`, `adj i i = false`) both `handshaking_sum_even` (`sumDeg adj n % 2 = 0`) and `odd_degree_count_even` (`countOddDeg adj n % 2 = 0`), plus Tropical `(min, +)` `minplus_noncancellative` and `minplus_distrib`.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-221"),
                "universally_quantified_n_and_graph": True,
                "python_40x_verified": handshake_ok,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved universal `handshaking_sum_even`, `odd_degree_count_even`, `minplus_noncancellative` (0 axioms!), and `minplus_distrib` constructively; axioms strictly `⊆ {propext, Quot.sound}`.",
        },
        {
            "id": "H-222",
            "title": "Live Lean 4.14.0 Kernel UNSAT Certification of W(2; 3, 4) = 18 & Schur(3, 14) (S_3-Sym)",
            "hypothesis": "Generate compact backward-BFS trimmed Resolution refutations for Van der Waerden `W(2; 3, 4) = 18` (18 vars, 117 clauses, 155 steps via `c_cdcl` + H-190 trimming) and `Schur(3, 14)` with `S_3` symmetry breaking (42 vars, 219 clauses, 247 trimmed steps), and kernel-certify both full UNSAT theorems via `checkRevTrace_sound` + `by decide` with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-222"),
                "vdw_3_4_18": c_vdw,
                "schur3_14_sym": c_schur,
                "zero_classical_choice": True,
            },
            "verdict_explanation": f"CONFIRMED: Both full combinatorial UNSAT theorems compiled and kernel-verified via `checkRevTrace_sound` + chunked `by decide` + `unsat_of_selectChunked` with axioms `[propext, Quot.sound]`: `vdw_3_4_18_unsat` (18 vars, {c_vdw['n_clauses_full']} clauses, {c_vdw['n_clauses_core']} core, {c_vdw['n_steps']} steps) and `schur3_14_sym_unsat` (42 vars, {c_schur['n_clauses_full']} clauses, {c_schur['n_clauses_core']} core, {c_schur['n_steps']} steps).",
        },
    ]

    verdict_counts: Dict[str, int] = {}
    for h in hypotheses:
        st = h["status"]
        verdict_counts[st] = verdict_counts.get(st, 0) + 1

    result: Dict[str, Any] = {
        "wave": "wave_20",
        "campaign": "campaign_200",
        "arc": "Arc E — Lean 4.14.0 Formal Verification Sprint #2",
        "title": "Constructive Lean 4.14.0 Formal Verification Sprint #2 (<2,2,4> Rank-14, Sym3xMat3 Rank-18, Jordan 3x3 Rank-19, Skew3 GF(2) Rank Separation, Cayley-Hamilton & Division-Free Berkowitz 3x3 Det, BVA & BCE Equisat, Bernstein-Vazirani Walsh Orthogonality, Handshaking & Tropical, W(2;3,4)=18 & Schur(3,14) UNSAT)",
        "hypothesis_range": "H-213..H-222",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_s": round(time.perf_counter() - t_total_start, 3),
        "hypotheses_count": len(hypotheses),
        "verdict_counts": verdict_counts,
        "lean_file": "lean/PnpLab/Campaign2Part2.lean",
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
        WAVE_20_JSON.parent.mkdir(parents=True, exist_ok=True)
        WAVE_20_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


if __name__ == "__main__":
    summary = run_wave20_sprint2(write_json=True)
    print(
        f"Wave 20 Sprint #2 COMPLETE: {summary['exported_theorems_count']} exported theorems, "
        f"verdicts={summary['verdict_counts']}, compile={summary['full_compile_elapsed_s']}s, "
        f"zero_warnings={summary['full_compile_zero_warnings']}, "
        f"zero_classical_choice={summary['axiom_audit']['zero_classical_choice']}"
    )
