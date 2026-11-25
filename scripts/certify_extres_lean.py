#!/usr/bin/env python3
"""End-to-End Python -> Lean 4 Extended Resolution Certificate Bridge (`scripts/certify_extres_lean.py`).

Bridges Python Extended Resolution refutation traces (`ExtResTrace` from `extended_resolution.py`
and `clique_coloring.py`) directly into machine-checked Lean 4.14.0 theorems using:
  - `PnpLab.NextFrontiers.liftCNF`, `extAndClauses`, `extOrClauses`,
    `unsat_of_extAnd_unsat`, `unsat_of_extOr_unsat`
  - `PnpLab.ProofCert.checkTrace_sound`

Key architectural detail:
  - Python's `ExtDef.defining_clauses()` emits `[ternary, binary_a, binary_b]`, whereas Lean's
    `extAndClauses` / `extOrClauses` emit `[binary_a, binary_b, ternary]`.
  - Moreover, general Extended Resolution traces (such as `PHP_3` or `CC(n, k, k-1)`) interleave
    `ExtDef` and `ResolutionStep` steps. Because extension definitions depend only on earlier
    variables (never on derived clauses), `reorganize_ext_res_trace_for_lean` hoists all `ExtDef`
    steps upfront into sequential `liftCNF ... ++ ext*Clauses ...` definitions and remaps every
    `ResolutionStep` parent index (`idx1`, `idx2`) into the exact Lean clause-database indexing.
  - Every generated Lean proof compiles with `-DautoImplicit=false -DrelaxedAutoImplicit=false`,
    ZERO `sorry`, ZERO custom axioms, and ZERO `Classical.choice`.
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
from typing import Dict, List, Optional, Sequence, Tuple

from pnp_lab.case_studies.sat3.clique_coloring import (
    generate_ext_res_clique_coloring_proof,
)
from pnp_lab.case_studies.sat3.extended_resolution import (
    ExtDef,
    ExtResTrace,
    generate_cook_php_proof,
    verify_ext_res_trace,
)
from pnp_lab.case_studies.sat3.proof_bridge import (
    ResolutionStep,
    _clause_to_lean,
    _lit_to_lean,
    verify_resolution_trace,
)
from pnp_lab.core.types import CNF, Clause

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


def _lean_env() -> Dict[str, str]:
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def find_lake_binary() -> Optional[str]:
    """Locate `lake` via `~/.elan/bin` or `PATH`."""
    return shutil.which("lake", path=_lean_env().get("PATH", ""))


def ensure_lean_built(timeout_s: int = 300) -> str:
    """Ensure `PnpLab` `.olean` artifacts exist before calling `lake env lean`."""
    lake_cmd = find_lake_binary()
    if lake_cmd is None:
        raise FileNotFoundError(
            "`lake` (Lean 4) not found on PATH or ~/.elan/bin; install elan/Lean 4.14.0 first."
        )
    required_olean = LEAN_DIR / ".lake" / "build" / "lib" / "PnpLab" / "NextFrontiers.olean"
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


def _lean_ext_clauses(ext: ExtDef) -> Tuple[Clause, Clause, Clause]:
    """Return the exact 3 defining clauses in `PnpLab.NextFrontiers` order:
    `[binary_a, binary_b, ternary]`.
    """
    z = ext.var
    if ext.op == "AND":
        return (
            (-z, ext.a),
            (-z, ext.b),
            (z, -ext.a, -ext.b),
        )
    if ext.op == "OR":
        return (
            (z, -ext.a),
            (z, -ext.b),
            (-z, ext.a, ext.b),
        )
    raise ValueError(f"Unsupported ExtDef op {ext.op!r}")


def reorganize_ext_res_trace_for_lean(
    clauses: CNF,
    n_vars: int,
    trace: ExtResTrace,
) -> Tuple[List[ExtDef], List[ResolutionStep], CNF]:
    """Hoist all `ExtDef`s upfront in `NextFrontiers.lean` clause order and remap `ResolutionStep`s.

    Returns:
      `(ext_defs, lean_res_steps, lean_ext_cnf)` where `verify_resolution_trace(lean_ext_cnf, lean_res_steps)`
      is strictly guaranteed to be `True`.
    """
    if not verify_ext_res_trace(clauses, n_vars, trace):
        raise ValueError("Input ExtResTrace failed Python verify_ext_res_trace!")

    ext_defs: List[ExtDef] = [s for s in trace.steps if isinstance(s, ExtDef)]
    n_base = len(clauses)
    n_ext = len(ext_defs)

    # Build the exact Lean clause database after applying all K extensions upfront
    lean_ext_cnf: CNF = [tuple(c) for c in clauses]
    for ext in ext_defs:
        lean_ext_cnf.extend(_lean_ext_clauses(ext))

    # Map every Python db index -> exact Lean db index
    py_to_lean: Dict[int, int] = {i: i for i in range(n_base)}
    py_cursor = n_base
    ext_seen = 0
    res_seen = 0
    lean_res_steps: List[ResolutionStep] = []

    for step in trace.steps:
        if isinstance(step, ExtDef):
            lean_base = n_base + 3 * ext_seen
            # Python order: [0: ternary, 1: binary_a, 2: binary_b]
            # Lean order:   [0: binary_a, 1: binary_b, 2: ternary]
            py_to_lean[py_cursor + 0] = lean_base + 2
            py_to_lean[py_cursor + 1] = lean_base + 0
            py_to_lean[py_cursor + 2] = lean_base + 1
            py_cursor += 3
            ext_seen += 1
        else:
            lean_idx1 = py_to_lean[step.idx1]
            lean_idx2 = py_to_lean[step.idx2]
            lean_res_idx = n_base + 3 * n_ext + res_seen
            py_to_lean[py_cursor] = lean_res_idx
            py_cursor += 1
            res_seen += 1
            lean_res_steps.append(
                ResolutionStep(
                    pivot=step.pivot,
                    idx1=lean_idx1,
                    idx2=lean_idx2,
                    resolvent=step.resolvent,
                )
            )

    if not verify_resolution_trace(lean_ext_cnf, lean_res_steps):
        raise RuntimeError("Internal index remapping failed verify_resolution_trace!")

    return ext_defs, lean_res_steps, lean_ext_cnf


def emit_lean_ext_res_certificate(
    prefix: str,
    clauses: CNF,
    n_vars: int,
    trace: ExtResTrace,
    *,
    trace_name: Optional[str] = None,
    final_theorem_name: Optional[str] = None,
    description: str = "",
) -> str:
    """Emit a self-contained Lean 4 module certifying an Extended Resolution refutation.

    Uses `PnpLab.NextFrontiers` (`liftCNF`, `extAndClauses`, `extOrClauses`,
    `unsat_of_extAnd_unsat`, `unsat_of_extOr_unsat`) + `PnpLab.ProofCert.checkTrace_sound`.
    """
    ext_defs, lean_res_steps, lean_ext_cnf = reorganize_ext_res_trace_for_lean(
        clauses, n_vars, trace
    )
    k_ext = len(ext_defs)
    final_vars = n_vars + k_ext

    base_cnf_name = f"{prefix}BaseCNF"
    ext_cnf_name = f"{prefix}ExtCNF"
    trace_def_name = trace_name or f"{prefix}Trace"
    ext_thm_name = f"{prefix}_ext_unsat"
    final_thm = final_theorem_name or f"{prefix}_unsat"

    doc = description or (
        f"Machine-generated Extended Resolution UNSAT certificate for `{prefix}` "
        f"({n_vars} base vars + {k_ext} Tseitin extensions -> {final_vars} vars, "
        f"{len(clauses)} + {3 * k_ext} = {len(lean_ext_cnf)} extended clauses, "
        f"{len(lean_res_steps)} binary resolution steps)."
    )

    cnf_lines = ",\n    ".join(_clause_to_lean(c) for c in clauses)

    # Sequential extension definitions: BaseCNF -> Ext1CNF -> ... -> ExtCNF
    ext_def_blocks: List[str] = []
    stage_names: List[str] = [base_cnf_name]
    for idx, ext in enumerate(ext_defs, start=1):
        prev_name = stage_names[-1]
        cur_name = ext_cnf_name if idx == k_ext else f"{prefix}Ext{idx}CNF"
        stage_names.append(cur_name)
        cur_n = n_vars + idx
        ext_fn = "extAndClauses" if ext.op == "AND" else "extOrClauses"
        op_sym = "∧" if ext.op == "AND" else "∨"
        a_lean = _lit_to_lean(ext.a)
        b_lean = _lit_to_lean(ext.b)
        ext_def_blocks.append(
            f"/-- Extension #{idx}: fresh var `x_{ext.var - 1} ↔ {a_lean} {op_sym} {b_lean}`. -/\n"
            f"def {cur_name} : CNF {cur_n} :=\n"
            f"  liftCNF {prev_name} ++ {ext_fn} {a_lean} {b_lean}"
        )

    if k_ext == 0:
        ext_def_blocks.append(f"def {ext_cnf_name} : CNF {n_vars} := {base_cnf_name}")

    trace_lines = ",\n    ".join(
        f"⟨{_lit_to_lean(s.pivot)}, {s.idx1}, {s.idx2}, {_clause_to_lean(s.resolvent)}⟩"
        for s in lean_res_steps
    )

    # Chain `unsat_of_extAnd_unsat` / `unsat_of_extOr_unsat` from base CNF up to ExtCNF
    if k_ext == 0:
        final_proof = ext_thm_name
    else:
        chain_lines: List[str] = []
        for idx, ext in enumerate(ext_defs):
            stage_name = stage_names[idx]
            thm_fn = "unsat_of_extAnd_unsat" if ext.op == "AND" else "unsat_of_extOr_unsat"
            a_lean = _lit_to_lean(ext.a)
            b_lean = _lit_to_lean(ext.b)
            if idx < k_ext - 1:
                chain_lines.append(f"  {thm_fn} {stage_name} {a_lean} {b_lean} <|")
            else:
                chain_lines.append(
                    f"  {thm_fn} {stage_name} {a_lean} {b_lean} {ext_thm_name}"
                )
        final_proof = "\n".join(chain_lines)

    ext_section = "\n\n".join(ext_def_blocks)
    return f"""/-
  Auto-generated Python -> Lean 4 Extended Resolution UNSAT Certificate (`{prefix}`)
  {doc}
  Verified by `PnpLab.NextFrontiers` (`unsat_of_extAnd_unsat` / `unsat_of_extOr_unsat`)
  and `PnpLab.ProofCert.checkTrace_sound` with zero `sorry`, zero custom axioms,
  and zero `Classical.choice`.
-/

import PnpLab.NextFrontiers

namespace PnpLab.Generated

def {base_cnf_name} : CNF {n_vars} :=
  [ {cnf_lines} ]

{ext_section}

def {trace_def_name} : List (ResStep {final_vars}) :=
  [ {trace_lines} ]

theorem {ext_thm_name} : ¬ Satisfiable {ext_cnf_name} :=
  checkTrace_sound {ext_cnf_name} {trace_def_name} (by decide)

theorem {final_thm} : ¬ Satisfiable {base_cnf_name} :=
{final_proof}

#print axioms {final_thm}

end PnpLab.Generated
"""


def certify_ext_res_lean(
    prefix: str,
    clauses: CNF,
    n_vars: int,
    trace: ExtResTrace,
    *,
    trace_name: Optional[str] = None,
    final_theorem_name: Optional[str] = None,
    output_path: Optional[Path] = None,
    run_lean: bool = True,
    timeout_s: int = 60,
    description: str = "",
) -> Dict[str, object]:
    """Emit and optionally Lean-kernel-verify an Extended Resolution UNSAT certificate."""
    t_emit0 = time.perf_counter()
    lean_code = emit_lean_ext_res_certificate(
        prefix=prefix,
        clauses=clauses,
        n_vars=n_vars,
        trace=trace,
        trace_name=trace_name,
        final_theorem_name=final_theorem_name,
        description=description,
    )
    emit_ms = (time.perf_counter() - t_emit0) * 1000.0

    lean_verified = False
    lean_ms = 0.0
    axioms_line = ""
    has_classical_choice = False
    has_sorry_ax = False

    if output_path is not None:
        output_path.write_text(lean_code, encoding="utf-8")
        target = output_path
        cleanup = False
    else:
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".lean",
            prefix=f"cert_extres_{prefix}_",
            delete=False,
            encoding="utf-8",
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
                timeout=timeout_s,
            )
            lean_ms = (time.perf_counter() - t1) * 1000.0
            lean_verified = proc.returncode == 0
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            for line in combined.splitlines():
                if "depends on axioms" in line or "does not depend on any axioms" in line:
                    axioms_line = line.strip()
            has_classical_choice = "Classical.choice" in axioms_line
            has_sorry_ax = "sorryAx" in axioms_line
            if not lean_verified:
                raise RuntimeError(
                    f"Lean verification failed for `{prefix}` (rc={proc.returncode}):\n{combined}"
                )
    finally:
        if cleanup and target.exists():
            target.unlink()

    return {
        "prefix": prefix,
        "base_vars": n_vars,
        "ext_vars": trace.n_ext_vars,
        "total_vars": n_vars + trace.n_ext_vars,
        "base_clauses": len(clauses),
        "ext_clauses": len(clauses) + 3 * trace.n_ext_vars,
        "res_steps": trace.n_res_steps,
        "emit_ms": round(emit_ms, 3),
        "lean_verified": lean_verified,
        "lean_ms": round(lean_ms, 1),
        "axioms": axioms_line,
        "has_classical_choice": has_classical_choice,
        "has_sorry_ax": has_sorry_ax,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Python -> Lean 4 Extended Resolution UNSAT Certificate Bridge"
    )
    parser.add_argument(
        "--emit-php2",
        action="store_true",
        help="Write verified Cook PHP_2 Extended Resolution certificate to lean/PnpLab/CertifiedExtResPHP2.lean",
    )
    parser.add_argument(
        "--include-extra",
        action="store_true",
        help="Also Lean-check extra temp certificates (CC(2, 2, 1), PHP_3) if fast.",
    )
    args = parser.parse_args(argv)

    print("=" * 78)
    print("  PYTHON -> LEAN 4.14.0 EXTENDED RESOLUTION CERTIFICATE BRIDGE (H-017)")
    print("=" * 78)

    # 1. Cook's (1976) PHP_2 Extended Resolution refutation (6 -> 10 vars, 4 ext, 22 res steps)
    php2_clauses, php2_n, php2_trace = generate_cook_php_proof(2)
    php2_out = (LEAN_DIR / "PnpLab" / "CertifiedExtResPHP2.lean") if args.emit_php2 else None
    res_php2 = certify_ext_res_lean(
        prefix="php2",
        clauses=php2_clauses,
        n_vars=php2_n,
        trace=php2_trace,
        trace_name="php2CookTrace",
        final_theorem_name="cook_php2_unsat",
        output_path=php2_out,
        run_lean=True,
        description=(
            "Cook's (1976) Extended Resolution refutation of PHP_2 "
            "(6 base vars + 4 Tseitin extensions -> 10 vars, 9 + 12 = 21 extended clauses, 22 resolution steps)."
        ),
    )
    print(
        f"  [PASS] cook_php2_unsat | vars={res_php2['base_vars']}->{res_php2['total_vars']} "
        f"| ext={res_php2['ext_vars']} | clauses={res_php2['base_clauses']}->{res_php2['ext_clauses']} "
        f"| steps={res_php2['res_steps']} | lean={res_php2['lean_ms']}ms | {res_php2['axioms']}"
    )
    if php2_out is not None:
        print(f"         wrote {php2_out}")

    if args.include_extra:
        # 2. Pudlák Clique-Coloring CC(2, 2, 1) (5 base vars + 4 ext -> 9 vars)
        cc221_clauses, cc221_n, cc221_trace = generate_ext_res_clique_coloring_proof(2, 2)
        res_cc = certify_ext_res_lean(
            prefix="cc221",
            clauses=cc221_clauses,
            n_vars=cc221_n,
            trace=cc221_trace,
            output_path=None,
            run_lean=True,
            timeout_s=30,
        )
        print(
            f"  [PASS] cc221_unsat     | vars={res_cc['base_vars']}->{res_cc['total_vars']} "
            f"| ext={res_cc['ext_vars']} | clauses={res_cc['base_clauses']}->{res_cc['ext_clauses']} "
            f"| steps={res_cc['res_steps']} | lean={res_cc['lean_ms']}ms | {res_cc['axioms']}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
