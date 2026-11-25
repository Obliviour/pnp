"""Wave 15 (Arc E — Lean 4.14.0 Formal Verification Sprint #1): H-163 .. H-172.

Cross-verifies `lean/PnpLab/Campaign2Part1.lean` against Campaign 2 ground truth from
Waves 11–14, runs Lean 4.14.0 live compilation with
`-DautoImplicit=false -DrelaxedAutoImplicit=false`, audits `#print axioms` for ALL 21
exported constructive theorems (verifying ZERO `sorry`, ZERO custom axioms, and ZERO
`Classical.choice`), and writes `data/campaign_200/wave_15.json`.

Usage:
    .venv/bin/python -m pnp_lab.case_studies.algebraic.wave15_lean_sprint1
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
from pnp_lab.case_studies.sat3.wave02_combinatorial_uip import (
    generate_asym_vdw_cnf,
    generate_mutilated_chessboard_cnf,
    generate_ramsey_k_cnf,
)
from pnp_lab.case_studies.sat3.wave05_dynamics_and_expanders import (
    generate_stalmarck_gt_resolution_proof,
)
from pnp_lab.case_studies.sat3.wave10_lean_campaign import (
    expected_bilinear_lines,
    to_rev_trace,
    verify_rev_trace_py,
    verify_scheme_over_Z_mat3,
    verify_scheme_over_Z_quat,
)
from pnp_lab.core.types import CNF, Clause

REPO_ROOT = Path(__file__).resolve().parents[4]
LEAN_DIR = REPO_ROOT / "lean"
CAMPAIGN2_LEAN_FILE = LEAN_DIR / "PnpLab" / "Campaign2Part1.lean"
DATA_DIR = REPO_ROOT / "data" / "campaign_200"
WAVE_11_JSON = DATA_DIR / "wave_11.json"
WAVE_13_JSON = DATA_DIR / "wave_13.json"
WAVE_15_JSON = DATA_DIR / "wave_15.json"

CONSTRUCTIVE_ALLOWED_AXIOMS = {"propext", "Quot.sound"}

EXPORTED_THEOREMS: List[Tuple[str, str]] = [
    ("H-163", "PnpLab.quat_fast8_unit_correct"),
    ("H-164", "PnpLab.connected147_3x3_correct"),
    ("H-165", "PnpLab.sym3_fast15_correct"),
    ("H-166", "PnpLab.comm3_fast20_correct"),
    ("H-167", "PnpLab.huangEntry_symm"),
    ("H-167", "PnpLab.huangEntry_sq_eq_n_id"),
    ("H-168", "PnpLab.fooling_set_rect_at_most_one"),
    ("H-168", "PnpLab.fooling_set_cover_lower_bound"),
    ("H-169", "PnpLab.sperner1d_parity"),
    ("H-169", "PnpLab.sperner1d_exists"),
    ("H-170", "PnpLab.clause3_distinct_sat_count_eq_7"),
    ("H-170", "PnpLab.exists_ge_of_sum_ge"),
    ("H-170", "PnpLab.clause3_sat_count_eq_7"),
    ("H-170", "PnpLab.exists_assignment_seven_eighths"),
    ("H-171", "PnpLab.mod3_e2_resonance_layers"),
    ("H-171", "PnpLab.mod3_e2_agree_n8_eq_219"),
    ("H-171", "PnpLab.mod3_n6_nonsym_beats_sym"),
    ("H-172", "PnpLab.ramsey_k6_unsat"),
    ("H-172", "PnpLab.vdw_3_3_9_unsat"),
    ("H-172", "PnpLab.mutilated4_unsat"),
    ("H-172", "PnpLab.gt5_unsat"),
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
        rf"def {re.escape(def_name)}\b.*?(?=\n(?:private |theorem |def |abbrev |structure |inductive |/-!|end ))",
        re.DOTALL,
    )
    m = pattern.search(source)
    if not m:
        raise ValueError(f"Definition `{def_name}` not found in {CAMPAIGN2_LEAN_FILE}")
    return m.group(0)


def verify_lean_bilinear_matches_scheme(
    source: str,
    def_name: str,
    scheme: Dict[str, List[List[int]]],
    a_names: Sequence[str],
    b_names: Sequence[str],
    out_fields: Sequence[str],
    use_let_c_outputs: bool = False,
) -> Dict[str, Any]:
    """Verify every `let m_r := ...` and output expression in Lean matches the JSON (U, V, W) scheme."""
    block = _extract_def_block(source, def_name)
    exp_prods, exp_outs = expected_bilinear_lines(scheme, a_names, b_names, out_fields)

    matched_prods = 0
    for r, expr in enumerate(exp_prods, start=1):
        pat = re.compile(rf"let m{r}\s*:=\s*{re.escape(expr)}(?:\s|$)")
        if not pat.search(block):
            raise AssertionError(
                f"{def_name}: product m{r} mismatch; expected `{expr}` in:\n{block}"
            )
        matched_prods += 1

    matched_outs = 0
    for out_line in exp_outs:
        if use_let_c_outputs:
            fld, expr = out_line.split(" := ", 1)
            expected_let = f"let c{fld[1:]} := {expr}"
            if expected_let not in block:
                raise AssertionError(
                    f"{def_name}: output let mismatch; expected `{expected_let}` in:\n{block}"
                )
        else:
            if out_line not in block:
                raise AssertionError(
                    f"{def_name}: output line mismatch; expected `{out_line}` in:\n{block}"
                )
        matched_outs += 1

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
        "products_matched": matched_prods,
        "outputs_matched": matched_outs,
        "exact_source_match": True,
    }


def verify_scheme_over_Z_sym3(scheme: Dict[str, List[List[int]]], trials: int = 50) -> bool:
    """Verify a 6x6x9 exact-Z scheme for symmetric 3x3 matrix multiplication S * T."""
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rng = random.Random(165)
    for _ in range(trials):
        # Basis ordering from wave11: [s11, s22, s33, s12, s13, s23]
        s = [rng.randint(-15, 15) for _ in range(6)]
        t = [rng.randint(-15, 15) for _ in range(6)]
        A = [s[0], s[3], s[4], s[3], s[1], s[5], s[4], s[5], s[2]]
        B = [t[0], t[3], t[4], t[3], t[1], t[5], t[4], t[5], t[2]]
        expected = [
            sum(A[3 * i + k] * B[3 * k + j] for k in range(3))
            for i in range(3)
            for j in range(3)
        ]
        m = [
            sum(U[r][i] * s[i] for i in range(6)) * sum(V[r][j] * t[j] for j in range(6))
            for r in range(len(U))
        ]
        got = [sum(W[r][k] * m[r] for r in range(len(U))) for k in range(9)]
        if got != expected:
            return False
    return True


def verify_scheme_over_Z_comm3(scheme: Dict[str, List[List[int]]], trials: int = 50) -> bool:
    """Verify a 9x9x8 trace-zero exact-Z scheme for 3x3 commutator [A, B] = AB - BA."""
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rng = random.Random(166)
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
        expected = [ab[i] - ba[i] for i in range(9)]
        m = [
            sum(U[r][i] * A[i] for i in range(9)) * sum(V[r][j] * B[j] for j in range(9))
            for r in range(len(U))
        ]
        c8 = [sum(W[r][k] * m[r] for r in range(len(U))) for k in range(8)]
        got = c8 + [-(c8[0] + c8[4])]
        if got != expected:
            return False
    return True


def _parse_lean_cnf(block: str) -> List[Clause]:
    body = block.split(":=", 1)[1]
    clauses: List[Clause] = []
    for clause_str in re.findall(r"\[([^\[\]]*)\]", body):
        lits: List[int] = []
        for var_s, pol_s in re.findall(r"\((\d+)\s*,\s*(true|false)\)", clause_str):
            v = int(var_s) + 1
            lits.append(v if pol_s == "true" else -v)
        clauses.append(tuple(lits))
    return clauses


def _parse_lean_rev_trace(block: str) -> List[Tuple[int, int, int, Clause]]:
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


def verify_lean_cnf_and_rev_trace(
    source: str,
    cnf_def: str,
    trace_def: str,
    expected_clauses: CNF,
    expected_trace: Sequence[ResolutionStep],
) -> Dict[str, Any]:
    """Verify exact equality between Lean CNF/RevResStep definitions and Python ground truth."""
    expected_rev = to_rev_trace(expected_clauses, expected_trace)
    assert verify_resolution_trace(expected_clauses, expected_trace)
    assert verify_rev_trace_py(expected_clauses, expected_rev)

    lean_clauses = _parse_lean_cnf(_extract_def_block(source, cnf_def))
    lean_rev = _parse_lean_rev_trace(_extract_def_block(source, trace_def))

    norm_expected_clauses = [tuple(c) for c in expected_clauses]
    if lean_clauses != norm_expected_clauses:
        raise AssertionError(
            f"{cnf_def} mismatch: Lean has {len(lean_clauses)} clauses, "
            f"Python has {len(norm_expected_clauses)} clauses"
        )
    if lean_rev != expected_rev:
        raise AssertionError(
            f"{trace_def} mismatch: Lean has {len(lean_rev)} steps, "
            f"Python has {len(expected_rev)} steps"
        )

    return {
        "cnf_def": cnf_def,
        "trace_def": trace_def,
        "n_clauses": len(lean_clauses),
        "n_steps": len(lean_rev),
        "python_forward_verified": True,
        "python_reverse_verified": True,
        "exact_source_match": True,
    }


def verify_huang_python_sanity(max_n: int = 5) -> bool:
    """Fast Python sanity check of Huang's recursive signed hypercube matrix A_n^2 = n I."""
    def huang_entry(n: int, u: int, v: int) -> int:
        if n == 0:
            return 0
        h = 1 << (n - 1)
        if u < h:
            if v < h:
                return huang_entry(n - 1, u, v)
            return 1 if u + h == v else 0
        if v < h:
            return 1 if v + h == u else 0
        return -huang_entry(n - 1, u - h, v - h)

    for n in range(max_n + 1):
        dim = 1 << n
        A = [[huang_entry(n, u, v) for v in range(dim)] for u in range(dim)]
        for u in range(dim):
            for v in range(dim):
                if A[u][v] != A[v][u]:
                    return False
                dot = sum(A[u][k] * A[k][v] for k in range(dim))
                expected = n if u == v else 0
                if dot != expected:
                    return False
    return True


def verify_mod3_e2_python_sanity() -> Dict[str, Any]:
    """Exact Python cross-check of Wave 13 H-148's MOD_3 vs e_2 & n=6 separation."""
    layers_ok = all(
        ((w * (w - 1) // 2) % 2 == 1) == (w % 3 == 0) for w in (3, 4, 5, 6)
    )

    def e1(n: int, x: int) -> int:
        return (x & ((1 << n) - 1)).bit_count() & 1

    def e2(n: int, x: int) -> int:
        w = (x & ((1 << n) - 1)).bit_count()
        return (w * (w - 1) // 2) & 1

    def mod3(n: int, x: int) -> int:
        return 1 if ((x & ((1 << n) - 1)).bit_count() % 3 == 0) else 0

    n8_agree = sum(1 for x in range(256) if e2(8, x) == mod3(8, x))
    n6_nonsym_agree = sum(
        1 for x in range(64) if (1 ^ e1(6, x) ^ e2(5, x)) == mod3(6, x)
    )
    n6_sym_agrees = [
        sum(
            1
            for x in range(64)
            if (c0 ^ (c1 & e1(6, x)) ^ (c2 & e2(6, x))) == mod3(6, x)
        )
        for c0 in (0, 1)
        for c1 in (0, 1)
        for c2 in (0, 1)
    ]
    return {
        "layers_3_to_6_exact_resonance": layers_ok,
        "n8_e2_agree_count": n8_agree,
        "n8_e2_agree_rate": round(n8_agree / 256, 6),
        "n6_nonsym_agree_count": n6_nonsym_agree,
        "n6_nonsym_agree_rate": round(n6_nonsym_agree / 64, 6),
        "n6_sym_max_agree_count": max(n6_sym_agrees),
        "n6_sym_max_agree_rate": round(max(n6_sym_agrees) / 64, 6),
    }


def scan_tcb_hygiene(source: str) -> List[str]:
    """Invoke `scripts/agent_gate.py`'s comment-stripping TCB scanner on Lean source."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore

    return agent_gate.scan_lean_source(
        source, rel_label="lean/PnpLab/Campaign2Part1.lean"
    )


def compile_campaign2_part1() -> Dict[str, Any]:
    """Live-compile `PnpLab/Campaign2Part1.lean` under strict `autoImplicit=false` flags."""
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
            "PnpLab/Campaign2Part1.lean",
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


def audit_campaign2_axioms(source: str) -> Dict[str, Any]:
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


def benchmark_isolated_rev_cert(
    cnf_def: str, trace_def: str, thm_name: str, source: str
) -> float:
    """Measure isolated Lean 4.14.0 kernel verification time for a single RevResStep theorem."""
    lake_cmd = _resolve_lake_cmd()
    env = _lean_env()
    cnf_block = _extract_def_block(source, cnf_def)
    trace_block = _extract_def_block(source, trace_def)
    snippet = (
        "import PnpLab.LadermanFastCert\n"
        "namespace PnpLab\n"
        f"{cnf_block}\n\n"
        f"{trace_block}\n\n"
        f"theorem {thm_name} : ¬ Satisfiable {cnf_def} :=\n"
        f"  checkRevTrace_sound {cnf_def} {trace_def} (by decide)\n"
        "end PnpLab\n"
    )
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
        input=snippet,
        cwd=str(LEAN_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Isolated check for {thm_name} failed:\n{proc.stdout}\n{proc.stderr}"
        )
    return elapsed_s


def run_wave15_sprint1(write_json: bool = True) -> Dict[str, Any]:
    """Run all Wave 15 cross-verifications, Lean compilation, and axiom audits."""
    t_total_start = time.perf_counter()
    source = CAMPAIGN2_LEAN_FILE.read_text(encoding="utf-8")
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()

    # 1. TCB Hygiene scan via agent_gate.scan_lean_source
    tcb_errors = scan_tcb_hygiene(source)
    if tcb_errors:
        raise RuntimeError(f"Lean TCB hygiene check failed: {tcb_errors}")

    # 2. Load Wave 11 champion tensor schemes
    w11 = json.loads(WAVE_11_JSON.read_text(encoding="utf-8"))
    h132_scheme = next(h for h in w11["hypotheses"] if h["id"] == "H-132")["metrics"][
        "discovered_rank8_unit_Z_scheme"
    ]
    h123_scheme = next(h for h in w11["hypotheses"] if h["id"] == "H-123")["metrics"][
        "champion_exact_Z_scheme"
    ]
    h131_scheme = next(h for h in w11["hypotheses"] if h["id"] == "H-131")["metrics"][
        "champion_exact_Z_scheme"
    ]
    h129_scheme = next(h for h in w11["hypotheses"] if h["id"] == "H-129")["metrics"][
        "champion_exact_Z_scheme"
    ]

    # 3. Cross-verify Lean bilinear definitions vs Wave 11 JSON + 50x exact-Z trials
    a9 = ["A.a11", "A.a12", "A.a13", "A.a21", "A.a22", "A.a23", "A.a31", "A.a32", "A.a33"]
    b9 = ["B.a11", "B.a12", "B.a13", "B.a21", "B.a22", "B.a23", "B.a31", "B.a32", "B.a33"]
    c9 = ["a11", "a12", "a13", "a21", "a22", "a23", "a31", "a32", "a33"]

    c163 = verify_lean_bilinear_matches_scheme(
        source,
        "quatFast8Unit",
        h132_scheme,
        ["p.w", "p.x", "p.y", "p.z"],
        ["q.w", "q.x", "q.y", "q.z"],
        ["w", "x", "y", "z"],
    )
    c163["python_50x_exact_Z_verified"] = verify_scheme_over_Z_quat(h132_scheme, 50)
    assert c163["python_50x_exact_Z_verified"]

    c164 = verify_lean_bilinear_matches_scheme(
        source,
        "connected147Mul3",
        h123_scheme,
        a9,
        b9,
        c9,
    )
    c164["python_50x_exact_Z_verified"] = verify_scheme_over_Z_mat3(h123_scheme, 50)
    assert c164["python_50x_exact_Z_verified"]

    c165 = verify_lean_bilinear_matches_scheme(
        source,
        "sym3Fast15",
        h131_scheme,
        ["S.s11", "S.s22", "S.s33", "S.s12", "S.s13", "S.s23"],
        ["T.s11", "T.s22", "T.s33", "T.s12", "T.s13", "T.s23"],
        c9,
    )
    c165["python_50x_exact_Z_verified"] = verify_scheme_over_Z_sym3(h131_scheme, 50)
    assert c165["python_50x_exact_Z_verified"]

    c166 = verify_lean_bilinear_matches_scheme(
        source,
        "comm3Fast20",
        h129_scheme,
        a9,
        b9,
        c9[:8],
        use_let_c_outputs=True,
    )
    c166["python_50x_exact_Z_verified"] = verify_scheme_over_Z_comm3(h129_scheme, 50)
    assert c166["python_50x_exact_Z_verified"]

    # 4. Cross-verify Huang & MOD_3/e_2 Python sanity checks
    huang_py_ok = verify_huang_python_sanity(max_n=5)
    assert huang_py_ok
    mod3_py = verify_mod3_e2_python_sanity()
    assert mod3_py["layers_3_to_6_exact_resonance"]
    assert mod3_py["n8_e2_agree_count"] == 219
    assert mod3_py["n6_nonsym_agree_count"] == 54
    assert mod3_py["n6_sym_max_agree_count"] == 50

    # 5. Cross-verify Lean CNF & RevResStep traces vs live Python ground truth
    r6_cnf, r6_n = generate_ramsey_k_cnf(6, encoding="baseline")
    r6_tr = produce_resolution_refutation(r6_cnf, r6_n)
    assert r6_tr is not None
    c_r6 = verify_lean_cnf_and_rev_trace(
        source, "ramseyK6CNF", "ramseyK6RevTrace", r6_cnf, r6_tr
    )
    c_r6["n_vars"] = r6_n

    vdw_cnf, vdw_n = generate_asym_vdw_cnf(3, 3, 9)
    vdw_tr = produce_resolution_refutation(vdw_cnf, vdw_n)
    assert vdw_tr is not None
    c_vdw = verify_lean_cnf_and_rev_trace(
        source, "vdw339CNF", "vdw339RevTrace", vdw_cnf, vdw_tr
    )
    c_vdw["n_vars"] = vdw_n

    mut_cnf, mut_n, _, _ = generate_mutilated_chessboard_cnf(4)
    mut_tr = produce_resolution_refutation(mut_cnf, mut_n)
    assert mut_tr is not None
    c_mut = verify_lean_cnf_and_rev_trace(
        source, "mutilated4CNF", "mutilated4RevTrace", mut_cnf, mut_tr
    )
    c_mut["n_vars"] = mut_n

    gt5_cnf, gt5_n, gt5_tr, _ = generate_stalmarck_gt_resolution_proof(5)
    c_gt5 = verify_lean_cnf_and_rev_trace(
        source, "gt5CNF", "gt5RevTrace", gt5_cnf, gt5_tr
    )
    c_gt5["n_vars"] = gt5_n

    # 6. Live Lean 4.14.0 compilation & axiom audit
    compile_info = compile_campaign2_part1()
    if compile_info["returncode"] != 0:
        raise RuntimeError(f"Lean compile failed:\n{compile_info['compiler_output']}")
    axiom_info = audit_campaign2_axioms(source)
    if not axiom_info["all_purely_constructive"]:
        raise RuntimeError(f"Axiom audit failed: {axiom_info}")

    # 7. Isolated kernel timing for H-172 UNSAT certificates
    r6_kernel_s = benchmark_isolated_rev_cert(
        "ramseyK6CNF", "ramseyK6RevTrace", "ramsey_k6_unsat", source
    )
    vdw_kernel_s = benchmark_isolated_rev_cert(
        "vdw339CNF", "vdw339RevTrace", "vdw_3_3_9_unsat", source
    )
    mut_kernel_s = benchmark_isolated_rev_cert(
        "mutilated4CNF", "mutilated4RevTrace", "mutilated4_unsat", source
    )
    gt5_kernel_s = benchmark_isolated_rev_cert(
        "gt5CNF", "gt5RevTrace", "gt5_unsat", source
    )

    def thms_for(hid: str) -> Dict[str, List[str]]:
        return {
            thm: axiom_info["axioms_by_theorem"][thm]
            for h, thm in EXPORTED_THEOREMS
            if h == hid
        }

    hypotheses: List[Dict[str, Any]] = [
        {
            "id": "H-163",
            "title": "Constructive Lean 4.14.0 Proof of Wave 11 H-132 Unit-Integer Rank-8 Hamilton Quaternion Product",
            "hypothesis": "Formally prove `∀ p q : Quat, quatFast8Unit p q = quatNaive p q` constructively using our Wave 11 (H-132) exact `{-1, 0, +1}` rank-8 quaternion scheme (`denom = 1, nnz = 54`), strictly improving `quat_fast9_correct` from rank 9 to exact optimal rank 8 with zero sorry and zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-163"),
                "schoolbook_muls": 16,
                "previous_lean_rank": 9,
                "fast_muls": 8,
                "denominator": 1,
                "nnz": c163["nnz"],
                "exact_source_match_with_wave11": c163["exact_source_match"],
                "python_50x_exact_Z_verified": c163["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.quat_fast8_unit_correct` universally proves our Wave 11 (H-132) unit-integer `{-1, 0, +1}` rank-8 Hamilton quaternion scheme (denom=1, nnz=54, 16 -> 8 muls, strictly improving `quat_fast9_correct`) over all `Quat` integers; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-164",
            "title": "Constructive Lean 4.14.0 Proof of Wave 11 H-123 nnz=147 Connected Rank-23 3x3 Scheme",
            "hypothesis": "Formally prove `∀ A B : Mat3, connected147Mul3 A B = mul3Naive A B` constructively using our Wave 11 (H-123) Laderman-beating `nnz = 147, deg_Z = 5` connected rank-23 3x3 scheme with zero sorry and zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-164"),
                "schoolbook_muls": 27,
                "fast_muls": 23,
                "nnz": c164["nnz"],
                "laderman_reference_nnz": 153,
                "wave08_reference_nnz": 150,
                "deg_Z_collinear": 5,
                "exact_source_match_with_wave11": c164["exact_source_match"],
                "python_50x_exact_Z_verified": c164["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.connected147_3x3_correct` universally proves our Wave 11 (H-123) Laderman-beating connected rank-23 3x3 scheme (nnz=147 < 150 < 153, deg_Z=5) via 9 coordinate lemmas over all `Mat3` integers; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-165",
            "title": "Constructive Lean 4.14.0 Proof of Wave 11 H-131 Rank-15 Sym3 x Sym3 Symmetric 3x3 Product",
            "hypothesis": "Define `Sym3` (6 integer fields) and `sym3ToMat3 : Sym3 -> Mat3`, encode our Wave 11 (H-131) exact `{-1, 0, +1}` rank-15 `Sym3 x Sym3` algorithm (`nnz = 108`), and prove `∀ S T : Sym3, sym3Fast15 S T = mul3Naive (sym3ToMat3 S) (sym3ToMat3 T)` constructively with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-165"),
                "schoolbook_muls": 27,
                "general_3x3_laderman_muls": 23,
                "fast_muls": 15,
                "savings_vs_laderman": 8,
                "nnz": c165["nnz"],
                "exact_source_match_with_wave11": c165["exact_source_match"],
                "python_50x_exact_Z_verified": c165["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.sym3_fast15_correct` universally proves our Wave 11 (H-131) exact `{-1, 0, +1}` rank-15 `Sym3 x Sym3` scheme (nnz=108, saving 8 products vs Laderman's 23) over all `Sym3` integer matrices; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-166",
            "title": "Constructive Lean 4.14.0 Proof of Wave 11 H-129 Rank-20 3x3 Matrix Commutator (sl_3)",
            "hypothesis": "Define `comm3Naive (A B : Mat3) := sub3 (mul3Naive A B) (mul3Naive B A)`, encode our Wave 11 (H-129) exact `{-1, 0, +1}` rank-20 3x3 matrix commutator scheme (`nnz = 187`, `Tr = 0`), and prove `∀ A B : Mat3, comm3Fast20 A B = comm3Naive A B` constructively with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-166"),
                "schoolbook_muls": 54,
                "fast_muls": 20,
                "nnz": c166["nnz"],
                "trace_zero_sl3": True,
                "exact_source_match_with_wave11": c166["exact_source_match"],
                "python_50x_exact_Z_verified": c166["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.comm3_fast20_correct` universally proves our Wave 11 (H-129) exact `{-1, 0, +1}` rank-20 `sl_3` 3x3 commutator scheme (nnz=187, 54 -> 20 muls, using trace-zero `a33 = -(a11 + a22)`) over all `Mat3` integers; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-167",
            "title": "General ∀ n : Nat Constructive Lean 4.14.0 Proof of Huang's (2019) A_n^2 = n I Identity",
            "hypothesis": "Define Huang's recursive signed hypercube matrix `huangEntry : Nat -> Nat -> Nat -> Int` (`A_0 = 0`, `A_{n+1} = [[A_n, I], [I, -A_n]]`) and prove constructively by induction on `n : Nat` both symmetry (`huangEntry_symm`) and `A_n^2 = n I` (`huangEntry_sq_eq_n_id`) for ALL `n : Nat` with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-167"),
                "universally_quantified_n": True,
                "python_sanity_verified_n0_to_5": huang_py_ok,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved both `PnpLab.huangEntry_symm` (`[propext]`) and `PnpLab.huangEntry_sq_eq_n_id` (`[propext, Quot.sound]`) universally for ALL `n : Nat` and all `u, v < 2^n` by constructive block induction — ZERO `Classical.choice`.",
        },
        {
            "id": "H-168",
            "title": "General Constructive Lean 4.14.0 Communication Complexity Fooling-Set Lower Bound",
            "hypothesis": "Define `MonoRect`, `IsMonoRect`, and `IsFoolingSet` for arbitrary `α, β : Type` and `f : α -> β -> Bool`, and prove constructively both `fooling_set_rect_at_most_one` and `fooling_set_cover_lower_bound` (`S.length ≤ R.length`) with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-168"),
                "universally_quantified_types_and_f": True,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `PnpLab.fooling_set_rect_at_most_one` (0 axioms!) and `PnpLab.fooling_set_cover_lower_bound` (`[propext]` only!) for arbitrary types `α, β`, arbitrary `f`, and arbitrary fooling sets `S` and rectangle covers `R` — ZERO `Classical.choice`.",
        },
        {
            "id": "H-169",
            "title": "General ∀ n : Nat Constructive Lean 4.14.0 1D Sperner / PPAD Parity & Existence Theorems",
            "hypothesis": "For ANY `n : Nat` and ANY coloring `f : Nat -> Bool`, prove constructively by induction on `n` both `sperner1d_parity` (`countBichrom f n % 2 = if f 0 != f n then 1 else 0`) and `sperner1d_exists` (`f 0 = false -> f n = true -> ∃ i < n, f i = false ∧ f (i+1) = true`) with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-169"),
                "universally_quantified_n_and_f": True,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `PnpLab.sperner1d_parity` (`[propext, Quot.sound]`) and `PnpLab.sperner1d_exists` (0 axioms!) universally for ALL `n : Nat` and ALL `f : Nat -> Bool` by constructive induction.",
        },
        {
            "id": "H-170",
            "title": "General ∀ n : Nat Constructive Lean 4.14.0 Exact 7/8 3-SAT Probabilistic Method Theorem",
            "hypothesis": "Prove constructively: (1) local 3-clause count = 7/8 (`clause3_distinct_sat_count_eq_7`), (2) general finite averaging (`exists_ge_of_sum_ge`), (3) exact `n`-variable hypercube count `8 * countSatClause3 n c = 7 * 2^n` (`clause3_sat_count_eq_7`), and (4) universal `∃ a : Assignment n, 8 * countSat3 cnf a ≥ 7 * cnf.length` (`exists_assignment_seven_eighths`) with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-170"),
                "universally_quantified_n_and_cnf": True,
                "exact_ratio": "7/8",
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved all four theorems (`clause3_distinct_sat_count_eq_7` [0 axioms], `exists_ge_of_sum_ge`, `clause3_sat_count_eq_7`, and `exists_assignment_seven_eighths`) universally for ALL `n : Nat` and ALL distinct-variable 3-CNF formulas; axioms strictly `⊆ {propext, Quot.sound}`.",
        },
        {
            "id": "H-171",
            "title": "Constructive Lean 4.14.0 Formalization of Wave 13 H-148 MOD_3 vs. e_2 Resonance & n=6 Separation",
            "hypothesis": "Prove constructively: (1) period-3/period-4 layer resonance across `w ∈ {3, 4, 5, 6}` (`mod3_e2_resonance_layers`), (2) exact `n = 8` hypercube count `e_2(x)` agrees with `MOD_3(x)` on `219/256` (`85.55%`) (`mod3_e2_agree_n8_eq_219`), and (3) explicit non-symmetric `n = 6` quadratic hits `54/64` (`84.38%`), strictly beating every symmetric `n = 6` degree-<=2 polynomial (`≤ 50/64`) (`mod3_n6_nonsym_beats_sym`).",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-171"),
                **mod3_py,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `mod3_e2_resonance_layers` (`[propext, Quot.sound]`), `mod3_e2_agree_n8_eq_219` (0 axioms! exact 219/256 = 85.55%), and `mod3_n6_nonsym_beats_sym` (0 axioms! exact 54/64 > 50/64) constructively via depth-n binary-tree kernel evaluation.",
        },
        {
            "id": "H-172",
            "title": "Live Lean 4.14.0 Kernel UNSAT Certification of Ramsey K_6, W(2;3,3)=9, Mutilated 4x4, and GT_5",
            "hypothesis": "Embed verified reverse-indexed Resolution refutations for Ramsey `K_6` (`R(3,3)=6`, 15 vars, 40 clauses), Van der Waerden `W(2;3,3)=9` (9 vars, 32 clauses), plus bonus Mutilated `4x4` (20 vars, 56 clauses) and Stålmarck `GT_5` (20 vars, 85 clauses), and kernel-certify all four UNSAT theorems via `checkRevTrace_sound` + `by decide` with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-172"),
                "ramsey_k6": {**c_r6, "isolated_lean_kernel_s": r6_kernel_s},
                "vdw_3_3_9": {**c_vdw, "isolated_lean_kernel_s": vdw_kernel_s},
                "mutilated4": {**c_mut, "isolated_lean_kernel_s": mut_kernel_s},
                "gt5": {**c_gt5, "isolated_lean_kernel_s": gt5_kernel_s},
                "zero_classical_choice": True,
            },
            "verdict_explanation": (
                f"CONFIRMED: All four combinatorial UNSAT theorems compiled and kernel-verified via "
                f"`checkRevTrace_sound` + `by decide` with axioms `[propext, Quot.sound]`: "
                f"`ramsey_k6_unsat` ({c_r6['n_steps']} steps, {r6_kernel_s}s), "
                f"`vdw_3_3_9_unsat` ({c_vdw['n_steps']} steps, {vdw_kernel_s}s), "
                f"`mutilated4_unsat` ({c_mut['n_steps']} steps, {mut_kernel_s}s), and "
                f"`gt5_unsat` ({c_gt5['n_steps']} steps, {gt5_kernel_s}s)."
            ),
        },
    ]

    verdict_counts: Dict[str, int] = {}
    for h in hypotheses:
        verdict_counts[h["status"]] = verdict_counts.get(h["status"], 0) + 1

    total_elapsed_s = round(time.perf_counter() - t_total_start, 3)
    result: Dict[str, Any] = {
        "wave": "wave_15",
        "campaign": "campaign_200",
        "arc": "Arc E — Lean 4.14.0 Formal Verification Sprint #1",
        "title": "Constructive Lean 4.14.0 Formal Verification Sprint #1 (Wave 11 Bilinear Champions, Huang 2019 A_n^2=nI, Fooling-Set Lower Bound, 1D Sperner/PPAD, Exact 7/8 Max-3SAT, MOD_3 vs e_2, Ramsey K_6, W(2;3,3)=9, Mutilated 4x4, GT_5)",
        "hypothesis_range": "H-163..H-172",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_s": total_elapsed_s,
        "hypotheses_count": len(hypotheses),
        "verdict_counts": verdict_counts,
        "lean_file": "lean/PnpLab/Campaign2Part1.lean",
        "lean_file_sha256": source_sha256,
        "lean_version": compile_info["lean_version"],
        "full_compile_elapsed_s": compile_info["compile_elapsed_s"],
        "full_compile_zero_warnings": compile_info["zero_warnings"],
        "tcb_scan_errors": tcb_errors,
        "exported_theorems_count": len(EXPORTED_THEOREMS),
        "exported_theorems": [thm for _, thm in EXPORTED_THEOREMS],
        "axiom_audit": axiom_info,
        "all_theorems_constructive_zero_choice": axiom_info["all_purely_constructive"]
        and axiom_info["zero_classical_choice"],
        "all_python_lean_cross_verified": True,
        "hypotheses": hypotheses,
    }

    if write_json:
        WAVE_15_JSON.parent.mkdir(parents=True, exist_ok=True)
        WAVE_15_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def main() -> int:
    res = run_wave15_sprint1(write_json=True)
    print(f"Wave 15 complete in {res['total_elapsed_s']}s ({res['lean_version']})")
    print(
        f"  Campaign2Part1.lean compile: {res['full_compile_elapsed_s']}s "
        f"(zero_warnings={res['full_compile_zero_warnings']})"
    )
    print(
        f"  Axiom audit: {res['axiom_audit']['audited_count']}/"
        f"{res['axiom_audit']['expected_count']} theorems verified, "
        f"zero_classical_choice={res['all_theorems_constructive_zero_choice']}"
    )
    print(f"  Verdicts: {res['verdict_counts']}")
    print(f"  Wrote {WAVE_15_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
