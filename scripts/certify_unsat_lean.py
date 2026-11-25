#!/usr/bin/env python3
"""End-to-End Python -> Lean 4 Verified UNSAT Certificate Bridge (`scripts/certify_unsat_lean.py`).

Demonstrates Hypothesis H-006 live:
1. Generates classic UNSAT benchmarks in Python (`PHP_2`, `PHP_3`, `K3` 2-Coloring, and a
   random UNSAT 3-SAT formula).
2. Produces binary Resolution refutation traces using `produce_resolution_refutation`.
3. Emits a clean Lean 4 module (`lean/PnpLab/CertifiedPHP2.lean` or a temp file) invoking
   `PnpLab.ProofCert.checkTrace_sound ... (by decide)`.
4. Runs Lean 4.14.0 (`lake env lean`) to kernel-verify every generated proof!
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import (
    emit_lean_certificate,
    produce_resolution_refutation,
    verify_resolution_trace,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


def _lean_env() -> dict[str, str]:
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def find_lake_binary() -> str | None:
    """Locate `lake` via `~/.elan/bin` or `PATH`."""
    return shutil.which("lake", path=_lean_env().get("PATH", ""))


def ensure_lean_built(timeout_s: int = 300) -> str:
    """Ensure `PnpLab.ProofCert` `.olean` exists before calling `lake env lean`."""
    lake_cmd = find_lake_binary()
    if lake_cmd is None:
        raise FileNotFoundError(
            "`lake` (Lean 4) not found on PATH or ~/.elan/bin; install elan/Lean 4.14.0 first."
        )
    required_olean = LEAN_DIR / ".lake" / "build" / "lib" / "PnpLab" / "ProofCert.olean"
    if not required_olean.exists():
        proc = subprocess.run(
            [lake_cmd, "build"],
            cwd=str(LEAN_DIR),
            env=_lean_env(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"`lake build` failed before Lean certification (rc={proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
    return lake_cmd


def certify_formula(
    name: str,
    clauses: list[tuple[int, ...]],
    n_vars: int,
    output_path: Path | None = None,
    run_lean: bool = True,
) -> dict[str, object]:
    t0 = time.perf_counter()
    trace = produce_resolution_refutation(clauses, n_vars)
    py_ms = (time.perf_counter() - t0) * 1000.0
    if trace is None:
        raise RuntimeError(f"Formula {name} is SAT; expected UNSAT!")
    assert verify_resolution_trace(clauses, trace), f"Python self-check failed for {name}"

    lean_code = emit_lean_certificate(name=name, clauses=clauses, n_vars=n_vars, trace=trace)
    lean_verified = False
    lean_ms = 0.0
    axioms_line = ""

    if output_path is not None:
        output_path.write_text(lean_code, encoding="utf-8")
        target = output_path
        cleanup = False
    else:
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".lean", prefix=f"cert_{name}_", delete=False, encoding="utf-8"
        )
        tmp.write(lean_code)
        tmp.close()
        target = Path(tmp.name)
        cleanup = True

    try:
        if run_lean:
            lake_cmd = ensure_lean_built()
            t1 = time.perf_counter()
            proc = subprocess.run(
                [
                    lake_cmd,
                    "env",
                    "lean",
                    "-DautoImplicit=false",
                    "-DrelaxedAutoImplicit=false",
                    str(target),
                ],
                cwd=str(LEAN_DIR),
                env=_lean_env(),
                capture_output=True,
                text=True,
                timeout=60,
            )
            lean_ms = (time.perf_counter() - t1) * 1000.0
            lean_verified = proc.returncode == 0
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            for line in combined.splitlines():
                if "depends on axioms" in line or "does not depend on any axioms" in line:
                    axioms_line = line.strip()
            if not lean_verified:
                raise RuntimeError(f"Lean verification failed for {name}:\n{combined}")
            if "sorryAx" in axioms_line:
                raise RuntimeError(f"Lean certificate for {name} depended on sorryAx: {axioms_line}")
    finally:
        if cleanup and target.exists():
            target.unlink()

    return {
        "name": name,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "trace_steps": len(trace),
        "py_ms": round(py_ms, 3),
        "lean_verified": lean_verified,
        "lean_ms": round(lean_ms, 1),
        "axioms": axioms_line,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Python -> Lean 4 UNSAT Certificate Bridge")
    parser.add_argument(
        "--emit-php2",
        action="store_true",
        help="Write verified PHP_2 certificate to lean/PnpLab/CertifiedPHP2.lean",
    )
    args = parser.parse_args()

    # 1. PHP_2 (3 pigeons, 2 holes: 6 vars, 9 clauses)
    php2_cnf, php2_n = generate_php(2)
    # 2. K3 2-Coloring (3 vertices, 3 edges -> 6 binary clauses)
    k3_2col_cnf = [(1, 2), (-1, -2), (2, 3), (-2, -3), (1, 3), (-1, -3)]
    # 3. Random UNSAT 3-SAT (n=8, alpha=6.0)
    rand_cnf = None
    for seed in range(100):
        cand = generate_random_3sat(n_vars=8, ratio=6.0, seed=seed)
        if produce_resolution_refutation(cand, 8) is not None:
            rand_cnf = cand
            break
    assert rand_cnf is not None

    # 4. PHP_3 (4 pigeons, 3 holes: 12 vars, 22 clauses) — Python-verified + Lean-tested
    php3_cnf, php3_n = generate_php(3)

    jobs = [
        ("k3TwoCol", k3_2col_cnf, 3, None),
        (
            "php2",
            php2_cnf,
            php2_n,
            (LEAN_DIR / "PnpLab" / "CertifiedPHP2.lean") if args.emit_php2 else None,
        ),
        ("rand3Sat8", rand_cnf, 8, None),
        ("php3", php3_cnf, php3_n, None),
    ]

    print("=" * 72)
    print("  PYTHON -> LEAN 4.14.0 END-TO-END UNSAT CERTIFICATE BRIDGE (H-006)")
    print("=" * 72)
    for name, cnf, n_vars, out_path in jobs:
        res = certify_formula(name, cnf, n_vars, output_path=out_path, run_lean=True)
        print(
            f"  [PASS] {res['name']:10s} | n={res['n_vars']:2d} m={res['n_clauses']:2d} "
            f"| steps={res['trace_steps']:3d} | py={res['py_ms']:6.2f}ms "
            f"| lean={res['lean_ms']:6.1f}ms | {res['axioms']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
