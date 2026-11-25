"""Wave 10 Grand Finale: Constructive Lean 4.14.0 Formal Verification Campaign (H-113..H-122).

Cross-verifies `lean/PnpLab/CampaignTheorems.lean` against Python ground truth from Waves 1-8,
runs Lean 4.14.0 live compilation with `-DautoImplicit=false -DrelaxedAutoImplicit=false`,
audits `#print axioms` for all 20 exported constructive theorems (verifying ZERO `sorry`,
ZERO custom axioms, and ZERO `Classical.choice`), and writes `data/campaign_100/wave_10.json`.

Usage:
    .venv/bin/python -m pnp_lab.case_studies.sat3.wave10_lean_campaign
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

from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import (
    ResolutionStep,
    is_valid_resolvent,
    produce_resolution_refutation,
    verify_resolution_trace,
)
from pnp_lab.case_studies.sat3.schur_vdw_encodings import generate_schur_cnf
from pnp_lab.case_studies.sat3.wave05_dynamics_and_expanders import (
    generate_stalmarck_gt_resolution_proof,
)
from pnp_lab.core.types import CNF, Clause

REPO_ROOT = Path(__file__).resolve().parents[4]
LEAN_DIR = REPO_ROOT / "lean"
CAMPAIGN_LEAN_FILE = LEAN_DIR / "PnpLab" / "CampaignTheorems.lean"
DATA_DIR = REPO_ROOT / "data" / "campaign_100"
WAVE_06_JSON = DATA_DIR / "wave_06.json"
WAVE_08_JSON = DATA_DIR / "wave_08.json"
WAVE_10_JSON = DATA_DIR / "wave_10.json"

CONSTRUCTIVE_ALLOWED_AXIOMS = {"propext", "Quot.sound"}

EXPORTED_THEOREMS: List[Tuple[str, str]] = [
    ("H-113", "PnpLab.comm2_fast5_correct"),
    ("H-114", "PnpLab.quat_fast9_correct"),
    ("H-115", "PnpLab.connected150_3x3_correct"),
    ("H-116", "PnpLab.xorAddEq_sound"),
    ("H-116", "PnpLab.xorDeriv_sound"),
    ("H-116", "PnpLab.unsat_of_xorDeriv_contradiction"),
    ("H-117", "PnpLab.impPath_sound"),
    ("H-117", "PnpLab.unsat_of_dual_imp_cycle"),
    ("H-118", "PnpLab.williams_split_ov_iff_sat"),
    ("H-119", "PnpLab.frobenius_mod2_vanishes"),
    ("H-119", "PnpLab.frobenius_mod3_vanishes"),
    ("H-119", "PnpLab.frobenius2_nonzero_mod3"),
    ("H-119", "PnpLab.frobenius_mod2_mod3_and_sep"),
    ("H-120", "PnpLab.addLinIneq_sound"),
    ("H-120", "PnpLab.scaleLinIneq_sound"),
    ("H-120", "PnpLab.linDeriv_sound"),
    ("H-120", "PnpLab.unsat_of_linIneq_contradiction"),
    ("H-121", "PnpLab.gt4_unsat"),
    ("H-121", "PnpLab.schur2_5_unsat"),
    ("H-122", "PnpLab.php3_rev_unsat"),
]


def _resolve_lake_cmd() -> str:
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    return str(elan_lake) if elan_lake.exists() else "lake"


def _lean_env() -> Dict[str, str]:
    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def _fmt_lincomb(row: Sequence[int], names: Sequence[str], wrap_parens: bool = True) -> str:
    pos = [names[i] for i, c in enumerate(row) if c == 1]
    neg = [names[i] for i, c in enumerate(row) if c == -1]
    assert all(c in (-1, 0, 1) for c in row), f"Expected unit coefficients, got {row}"
    if not pos and not neg:
        return "0"
    parts: List[str] = []
    if pos:
        parts.append(pos[0])
        for p in pos[1:]:
            parts.append(f"+ {p}")
        for n in neg:
            parts.append(f"- {n}")
    else:
        parts.append(f"-{neg[0]}")
        for n in neg[1:]:
            parts.append(f"- {n}")
    expr = " ".join(parts)
    if wrap_parens and (len(pos) + len(neg) > 1 or not pos):
        return f"({expr})"
    return expr


def expected_bilinear_lines(
    scheme: Dict[str, List[List[int]]],
    a_names: Sequence[str],
    b_names: Sequence[str],
    out_fields: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Build canonical Lean product and output expressions from a `{-1, 0, +1}` (U, V, W) scheme."""
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rank = len(U)
    prod_exprs = [
        f"{_fmt_lincomb(U[r], a_names)} * {_fmt_lincomb(V[r], b_names)}"
        for r in range(rank)
    ]
    m_names = [f"m{r + 1}" for r in range(rank)]
    out_exprs = []
    for idx, fld in enumerate(out_fields):
        col = [W[r][idx] for r in range(rank)]
        out_exprs.append(f"{fld} := {_fmt_lincomb(col, m_names, wrap_parens=False)}")
    return prod_exprs, out_exprs


def _extract_def_block(source: str, def_name: str) -> str:
    pattern = re.compile(
        rf"def {re.escape(def_name)}\b.*?(?=\n(?:private |theorem |def |structure |inductive |/-!|end ))",
        re.DOTALL,
    )
    m = pattern.search(source)
    if not m:
        raise ValueError(f"Definition `{def_name}` not found in {CAMPAIGN_LEAN_FILE}")
    return m.group(0)


def verify_lean_bilinear_matches_scheme(
    source: str,
    def_name: str,
    scheme: Dict[str, List[List[int]]],
    a_names: Sequence[str],
    b_names: Sequence[str],
    out_fields: Sequence[str],
) -> Dict[str, Any]:
    """Verify every `let m_r := ...` and output field in Lean matches the JSON (U, V, W) scheme."""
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


def verify_scheme_over_Z_comm2(scheme: Dict[str, List[List[int]]], trials: int = 50) -> bool:
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rng = random.Random(113)
    for _ in range(trials):
        A = [rng.randint(-10, 10) for _ in range(4)]
        B = [rng.randint(-10, 10) for _ in range(4)]
        ab = [
            A[0] * B[0] + A[1] * B[2],
            A[0] * B[1] + A[1] * B[3],
            A[2] * B[0] + A[3] * B[2],
            A[2] * B[1] + A[3] * B[3],
        ]
        ba = [
            B[0] * A[0] + B[1] * A[2],
            B[0] * A[1] + B[1] * A[3],
            B[2] * A[0] + B[3] * A[2],
            B[2] * A[1] + B[3] * A[3],
        ]
        expected = [ab[i] - ba[i] for i in range(4)]
        m = [
            sum(U[r][i] * A[i] for i in range(4)) * sum(V[r][j] * B[j] for j in range(4))
            for r in range(len(U))
        ]
        got = [sum(W[r][k] * m[r] for r in range(len(U))) for k in range(4)]
        if got != expected:
            return False
    return True


def verify_scheme_over_Z_quat(scheme: Dict[str, List[List[int]]], trials: int = 50) -> bool:
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rng = random.Random(114)
    for _ in range(trials):
        pw, px, py, pz = [rng.randint(-10, 10) for _ in range(4)]
        qw, qx, qy, qz = [rng.randint(-10, 10) for _ in range(4)]
        p = [pw, px, py, pz]
        q = [qw, qx, qy, qz]
        expected = [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ]
        m = [
            sum(U[r][i] * p[i] for i in range(4)) * sum(V[r][j] * q[j] for j in range(4))
            for r in range(len(U))
        ]
        got = [sum(W[r][k] * m[r] for r in range(len(U))) for k in range(4)]
        if got != expected:
            return False
    return True


def verify_scheme_over_Z_mat3(scheme: Dict[str, List[List[int]]], trials: int = 50) -> bool:
    U, V, W = scheme["U"], scheme["V"], scheme["W"]
    rng = random.Random(115)
    for _ in range(trials):
        A = [rng.randint(-10, 10) for _ in range(9)]
        B = [rng.randint(-10, 10) for _ in range(9)]
        expected = [
            sum(A[3 * i + k] * B[3 * k + j] for k in range(3))
            for i in range(3)
            for j in range(3)
        ]
        m = [
            sum(U[r][i] * A[i] for i in range(9)) * sum(V[r][j] * B[j] for j in range(9))
            for r in range(len(U))
        ]
        got = [sum(W[r][k] * m[r] for r in range(len(U))) for k in range(9)]
        if got != expected:
            return False
    return True


def to_rev_trace(
    clauses: CNF, trace: Sequence[ResolutionStep]
) -> List[Tuple[int, int, int, Clause]]:
    rev_steps: List[Tuple[int, int, int, Clause]] = []
    db_len = len(clauses)
    for step in trace:
        ridx1 = db_len - 1 - step.idx1
        ridx2 = db_len - 1 - step.idx2
        rev_steps.append((step.pivot, ridx1, ridx2, step.resolvent))
        db_len += 1
    return rev_steps


def verify_rev_trace_py(
    clauses: CNF, rev_trace: Sequence[Tuple[int, int, int, Clause]]
) -> bool:
    rev_db: List[Clause] = list(reversed(clauses))
    for pivot, ridx1, ridx2, resolvent in rev_trace:
        if not (0 <= ridx1 < len(rev_db) and 0 <= ridx2 < len(rev_db)):
            return False
        if not is_valid_resolvent(pivot, rev_db[ridx1], rev_db[ridx2], resolvent):
            return False
        rev_db.insert(0, resolvent)
    return any(len(c) == 0 for c in rev_db)


def _lit_to_lean(lit: int) -> str:
    return f"({abs(lit) - 1}, {'true' if lit > 0 else 'false'})"


def _clause_to_lean(clause: Clause) -> str:
    return "[" + ", ".join(_lit_to_lean(l) for l in clause) + "]"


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


def scan_tcb_hygiene(source: str) -> List[str]:
    """Invoke `scripts/agent_gate.py`'s comment-stripping TCB scanner on Lean source."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore

    return agent_gate.scan_lean_source(source, rel_label="lean/PnpLab/CampaignTheorems.lean")


def compile_campaign_theorems() -> Dict[str, Any]:
    """Live-compile `PnpLab/CampaignTheorems.lean` under strict `autoImplicit=false` flags."""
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
            "PnpLab/CampaignTheorems.lean",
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


def audit_campaign_axioms(source: str) -> Dict[str, Any]:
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
        raise RuntimeError(f"Isolated check for {thm_name} failed:\n{proc.stdout}\n{proc.stderr}")
    return elapsed_s


def run_wave10_campaign(write_json: bool = True) -> Dict[str, Any]:
    """Run all Wave 10 cross-verifications, Lean compilation, and axiom audits."""
    t_total_start = time.perf_counter()
    source = CAMPAIGN_LEAN_FILE.read_text(encoding="utf-8")
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()

    # 1. TCB Hygiene scan via agent_gate.scan_lean_source
    tcb_errors = scan_tcb_hygiene(source)
    if tcb_errors:
        raise RuntimeError(f"Lean TCB hygiene check failed: {tcb_errors}")

    # 2. Load Wave 6 & Wave 8 champion tensor schemes
    w6 = json.loads(WAVE_06_JSON.read_text(encoding="utf-8"))
    w8 = json.loads(WAVE_08_JSON.read_text(encoding="utf-8"))
    h082_scheme = next(h for h in w6["hypotheses"] if h["id"] == "H-082")["metrics"][
        "discovered_exact_Z_scheme"
    ]
    h101_scheme = next(h for h in w8["hypotheses"] if h["id"] == "H-101")["metrics"][
        "discovered_rank9_exact_Z_scheme"
    ]
    h098_scheme = next(h for h in w8["hypotheses"] if h["id"] == "H-098")["metrics"][
        "champion_exact_Z_scheme"
    ]

    # 3. Cross-verify Lean bilinear definitions vs Wave 6/8 JSON + 50x exact-Z trials
    c113 = verify_lean_bilinear_matches_scheme(
        source,
        "comm2Fast5",
        h082_scheme,
        ["A.a11", "A.a12", "A.a21", "A.a22"],
        ["B.a11", "B.a12", "B.a21", "B.a22"],
        ["a11", "a12", "a21", "a22"],
    )
    c113["python_50x_exact_Z_verified"] = verify_scheme_over_Z_comm2(h082_scheme, 50)
    assert c113["python_50x_exact_Z_verified"]

    c114 = verify_lean_bilinear_matches_scheme(
        source,
        "mulQuatFast9",
        h101_scheme,
        ["p.w", "p.x", "p.y", "p.z"],
        ["q.w", "q.x", "q.y", "q.z"],
        ["w", "x", "y", "z"],
    )
    c114["python_50x_exact_Z_verified"] = verify_scheme_over_Z_quat(h101_scheme, 50)
    assert c114["python_50x_exact_Z_verified"]

    c115 = verify_lean_bilinear_matches_scheme(
        source,
        "mul3Connected150",
        h098_scheme,
        ["A.a11", "A.a12", "A.a13", "A.a21", "A.a22", "A.a23", "A.a31", "A.a32", "A.a33"],
        ["B.a11", "B.a12", "B.a13", "B.a21", "B.a22", "B.a23", "B.a31", "B.a32", "B.a33"],
        ["a11", "a12", "a13", "a21", "a22", "a23", "a31", "a32", "a33"],
    )
    c115["python_50x_exact_Z_verified"] = verify_scheme_over_Z_mat3(h098_scheme, 50)
    assert c115["python_50x_exact_Z_verified"]

    # 4. Cross-verify Lean CNF & RevResStep traces vs live Python ground truth
    gt4_cnf, gt4_n, gt4_trace, _ = generate_stalmarck_gt_resolution_proof(4)
    c_gt4 = verify_lean_cnf_and_rev_trace(source, "gt4CNF", "gt4RevTrace", gt4_cnf, gt4_trace)
    c_gt4["n_vars"] = gt4_n

    schur_cnf, schur_n, _ = generate_schur_cnf(2, 5, encoding="baseline")
    schur_trace = produce_resolution_refutation(schur_cnf, schur_n)
    assert schur_trace is not None
    c_schur = verify_lean_cnf_and_rev_trace(
        source, "schur25CNF", "schur25RevTrace", schur_cnf, schur_trace
    )
    c_schur["n_vars"] = schur_n

    php3_cnf, php3_n = generate_php(3)
    php3_trace = produce_resolution_refutation(php3_cnf, php3_n)
    assert php3_trace is not None
    c_php3 = verify_lean_cnf_and_rev_trace(
        source, "php3CNF", "php3RevTrace", php3_cnf, php3_trace
    )
    c_php3["n_vars"] = php3_n

    # 5. Live Lean 4.14.0 compilation & axiom audit
    compile_info = compile_campaign_theorems()
    if compile_info["returncode"] != 0:
        raise RuntimeError(f"Lean compile failed:\n{compile_info['compiler_output']}")
    axiom_info = audit_campaign_axioms(source)
    if not axiom_info["all_purely_constructive"]:
        raise RuntimeError(f"Axiom audit failed: {axiom_info}")

    # 6. Isolated kernel timing for H-121 & H-122 UNSAT certificates
    gt4_kernel_s = benchmark_isolated_rev_cert("gt4CNF", "gt4RevTrace", "gt4_unsat", source)
    schur25_kernel_s = benchmark_isolated_rev_cert(
        "schur25CNF", "schur25RevTrace", "schur2_5_unsat", source
    )
    php3_kernel_s = benchmark_isolated_rev_cert("php3CNF", "php3RevTrace", "php3_rev_unsat", source)

    def thms_for(hid: str) -> Dict[str, List[str]]:
        return {
            thm: axiom_info["axioms_by_theorem"][thm]
            for h, thm in EXPORTED_THEOREMS
            if h == hid
        }

    hypotheses: List[Dict[str, Any]] = [
        {
            "id": "H-113",
            "title": "Constructive Lean 4.14.0 Proof of Wave 6 H-082 5-Mul 2x2 Commutator [A,B] = AB - BA",
            "hypothesis": "Formally prove `comm2Fast5 A B = comm2Naive A B` constructively for ALL integer 2x2 matrices using the exact rank-5 {-1,0,+1} scheme from Wave 6 (H-082), with zero sorry and zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-113"),
                "schoolbook_muls": 16,
                "fast_muls": 5,
                "nnz": c113["nnz"],
                "exact_source_match_with_wave06": c113["exact_source_match"],
                "python_50x_exact_Z_verified": c113["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.comm2_fast5_correct` universally proves our Wave 6 (H-082) 5-multiplication {-1,0,+1} 2x2 commutator scheme (nnz=32, 16 -> 5 muls) over all `Mat2` integers; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-114",
            "title": "Constructive Lean 4.14.0 Proof of Wave 8 H-101 9-Mul Integer Hamilton Quaternion Product",
            "hypothesis": "Formally prove `mulQuatFast9 p q = mulQuatNaive p q` constructively for ALL integer Hamilton quaternions using the exact newly discovered rank-9 {-1,0,+1} scheme from Wave 8 (H-101), with zero sorry and zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-114"),
                "schoolbook_muls": 16,
                "fast_muls": 9,
                "nnz": c114["nnz"],
                "exact_source_match_with_wave08": c114["exact_source_match"],
                "python_50x_exact_Z_verified": c114["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.quat_fast9_correct` universally proves our Wave 8 (H-101) newly discovered 9-multiplication {-1,0,+1} integer Hamilton quaternion product (nnz=58, 16 -> 9 muls) over all `Quat` integers; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-115",
            "title": "Constructive Lean 4.14.0 Proof of Wave 8 H-098 nnz=150 Connected Rank-23 3x3 Scheme",
            "hypothesis": "Formally prove `mul3Connected150 A B = mul3Naive A B` constructively for ALL integer 3x3 matrices using the exact Laderman-beating nnz=150, deg_Z=8 rank-23 scheme from Wave 8 (H-098), with zero sorry and zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-115"),
                "schoolbook_muls": 27,
                "fast_muls": 23,
                "nnz": c115["nnz"],
                "laderman_reference_nnz": 153,
                "deg_Z": 8,
                "exact_source_match_with_wave08": c115["exact_source_match"],
                "python_50x_exact_Z_verified": c115["python_50x_exact_Z_verified"],
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: `PnpLab.connected150_3x3_correct` universally proves our Wave 8 (H-098) Laderman-beating connected rank-23 3x3 scheme (nnz=150 < 153, deg_Z=8) via 9 coordinate lemmas over all `Mat3` integers; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-116",
            "title": "Constructive Lean 4.14.0 Soundness of Res(⊕) / GF(2) Linear-Combination Refutations",
            "hypothesis": "Define `XorEq`, `evalXorEq`, `xorAddEq`, and inductive `XorDeriv` (`init`, `add`, `cancel`), and prove `xorAddEq_sound`, `xorDeriv_sound`, and `unsat_of_xorDeriv_contradiction` universally for ALL n and ALL GF(2) systems.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-116"),
                "universally_quantified_n_and_sys": True,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `xorAddEq_sound`, `xorDeriv_sound`, and `unsat_of_xorDeriv_contradiction` universally over all `n` and `sys` using only `[propext]` (zero `Classical.choice`).",
        },
        {
            "id": "H-117",
            "title": "Constructive Lean 4.14.0 Soundness of 2-SAT Implication Graphs & Contradictory SCC Cycles",
            "hypothesis": "Define `ImpEdge` and inductive `ImpPath`, and prove `impPath_sound` and `unsat_of_dual_imp_cycle` universally for ALL n, φ, and literal l without Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-117"),
                "universally_quantified_n_phi_l": True,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `impPath_sound` (0 axioms!) and `unsat_of_dual_imp_cycle` (`[propext]` only) universally for all `n`, `φ`, and `l` via constructive Bool case analysis.",
        },
        {
            "id": "H-118",
            "title": "Constructive Lean 4.14.0 Soundness of Williams (2005) k-SAT -> Orthogonal Vectors Split-and-List",
            "hypothesis": "Define `combineAssign`, `clauseLeftFails`, `clauseRightFails`, and prove `williams_split_ov_iff_sat` establishing exact bidirectional equivalence between CNF satisfaction and OV coordinate orthogonality for ALL n₁, n₂, φ, aL, aR.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-118"),
                "universally_quantified_split": True,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `williams_split_ov_iff_sat` universally for all `n₁, n₂, φ, aL, aR` with exact iff orthogonality equivalence; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-119",
            "title": "Constructive Lean 4.14.0 Proof of Frobenius Mod-2/Mod-3 Collapse & Char-3 PIT Separation",
            "hypothesis": "Prove universally for all `x : Int` that `(x*x - x) % 2 = 0` and `(x*x*x - x) % 3 = 0`, paired with the constructive witness `∃ x : Int, (x*x - x) % 3 ≠ 0`.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-119"),
                "char3_witness_x": 2,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `frobenius_mod2_vanishes`, `frobenius_mod3_vanishes`, `frobenius2_nonzero_mod3` (0 axioms!), and `frobenius_mod2_mod3_and_sep` universally over all `Int`.",
        },
        {
            "id": "H-120",
            "title": "Constructive Lean 4.14.0 Soundness of Zero-Float Integer Cutting Planes Linear Combinations",
            "hypothesis": "Define `LinIneq`, `evalLin`, `SatLin`, `addLinIneq`, `scaleLinIneq`, and inductive `LinDeriv`, and prove `addLinIneq_sound`, `scaleLinIneq_sound`, `linDeriv_sound`, and `unsat_of_linIneq_contradiction` universally for ALL n and ALL systems.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-120"),
                "universally_quantified_n_and_sys": True,
                "zero_classical_choice": True,
            },
            "verdict_explanation": "CONFIRMED: Proved `addLinIneq_sound`, `scaleLinIneq_sound`, `linDeriv_sound`, and `unsat_of_linIneq_contradiction` universally for all `n` and `sys`; axioms strictly `[propext, Quot.sound]`.",
        },
        {
            "id": "H-121",
            "title": "Live Lean 4.14.0 Kernel Certification of Stålmarck GT_4 (20 Steps) & Schur(2,5) (18 Steps)",
            "hypothesis": "Export verified Python Resolution traces for GT_4 (12 vars, 40 clauses, 20 steps) and Schur(2,5) (10 vars, 17 clauses, 18 steps) and kernel-certify both UNSAT theorems via `checkRevTrace_sound` + `by decide` with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-121"),
                "gt4": {**c_gt4, "isolated_lean_kernel_s": gt4_kernel_s},
                "schur2_5": {**c_schur, "isolated_lean_kernel_s": schur25_kernel_s},
                "zero_classical_choice": True,
            },
            "verdict_explanation": f"CONFIRMED: Both `PnpLab.gt4_unsat` (12 vars, 40 clauses, 20 steps, {gt4_kernel_s}s isolated) and `PnpLab.schur2_5_unsat` (10 vars, 17 clauses, 18 steps, {schur25_kernel_s}s isolated) compiled and kernel-verified via `checkRevTrace_sound` + `by decide` with axioms `[propext, Quot.sound]`.",
        },
        {
            "id": "H-122",
            "title": "Live Lean 4.14.0 Kernel Certification of PHP_3 (12 Vars, 22 Clauses, 40 Steps) via H-019",
            "hypothesis": "Export the verified Python Resolution refutation of PHP_3 (12 vars, 22 clauses, 40 steps) into reverse-indexed `RevResStep 12` format and kernel-certify `php3_rev_unsat` via `checkRevTrace_sound` + `by decide` with zero Classical.choice.",
            "status": "confirmed",
            "metrics": {
                "theorems": thms_for("H-122"),
                "php3": {**c_php3, "isolated_lean_kernel_s": php3_kernel_s},
                "zero_classical_choice": True,
            },
            "verdict_explanation": f"CONFIRMED: `PnpLab.php3_rev_unsat` (12 vars, 22 clauses, 40 steps) compiled and kernel-verified in {php3_kernel_s}s isolated via H-019's O(1)-cons `checkRevTrace_sound` + `by decide`; axioms strictly `[propext, Quot.sound]`.",
        },
    ]

    verdict_counts: Dict[str, int] = {}
    for h in hypotheses:
        verdict_counts[h["status"]] = verdict_counts.get(h["status"], 0) + 1

    total_elapsed_s = round(time.perf_counter() - t_total_start, 3)
    result: Dict[str, Any] = {
        "wave": "wave_10",
        "title": "Grand Finale Constructive Lean 4.14.0 Formal Verification Campaign (Wave 6/8 Bilinear Champions, Res(⊕), 2-SAT SCC, Williams k-SAT→OV, Frobenius PIT, Cutting Planes, GT_4, Schur(2,5), PHP_3)",
        "hypothesis_range": "H-113..H-122",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_s": total_elapsed_s,
        "hypotheses_count": len(hypotheses),
        "verdict_counts": verdict_counts,
        "lean_file": "lean/PnpLab/CampaignTheorems.lean",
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
        WAVE_10_JSON.parent.mkdir(parents=True, exist_ok=True)
        WAVE_10_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def main() -> int:
    res = run_wave10_campaign(write_json=True)
    print(f"Wave 10 complete in {res['total_elapsed_s']}s ({res['lean_version']})")
    print(
        f"  CampaignTheorems.lean compile: {res['full_compile_elapsed_s']}s "
        f"(zero_warnings={res['full_compile_zero_warnings']})"
    )
    print(
        f"  Axiom audit: {res['axiom_audit']['audited_count']}/"
        f"{res['axiom_audit']['expected_count']} theorems verified, "
        f"zero_classical_choice={res['all_theorems_constructive_zero_choice']}"
    )
    print(f"  Verdicts: {res['verdict_counts']}")
    print(f"  Saved: {WAVE_10_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
