"""Tests for Hypothesis H-017: Pudlák (1997) Clique-Coloring `CC(n, k, c)` & ExtRes -> Lean 4 Bridge."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pnp_lab.case_studies.sat3.clique_coloring import (
    generate_clique_coloring,
    generate_ext_res_clique_coloring_proof,
    run_h017_clique_coloring_experiments,
)
from pnp_lab.case_studies.sat3.extended_resolution import (
    ExtDef,
    ExtResTrace,
    generate_cook_php_proof,
    verify_ext_res_trace,
)
from pnp_lab.case_studies.sat3.proof_bridge import (
    ResolutionStep,
    verify_resolution_trace,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.verifier import verify_solution

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
LEAN_DIR = REPO_ROOT / "lean"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from certify_extres_lean import (  # noqa: E402
    _lean_env,
    certify_ext_res_lean,
    emit_lean_ext_res_certificate,
    ensure_lean_built,
    reorganize_ext_res_trace_for_lean,
)


# ===========================================================================
# Part 1: Pudlák (1997) Clique-Coloring `CC(n, k, c)` & Extended Resolution
# ===========================================================================


@pytest.mark.parametrize(
    "n,k,c",
    [
        (2, 2, 1),
        (3, 3, 2),
        (4, 3, 2),
        (4, 3, 3),
        (5, 4, 3),
        (6, 4, 3),
        (7, 5, 4),
    ],
)
def test_clique_coloring_formula_dimensions_and_bounds(n: int, k: int, c: int) -> None:
    clauses, n_vars, meta = generate_clique_coloring(n, k, c)

    expected_vars = (n * (n - 1)) // 2 + k * n + n * c
    expected_clauses = (
        k
        + (k * (k - 1) // 2) * n
        + (k * (k - 1) // 2) * n * (n - 1)
        + n
        + (n * (n - 1) // 2) * c
    )
    assert n_vars == expected_vars
    assert len(clauses) == expected_clauses
    assert meta["n_vars"] == expected_vars
    assert meta["n_clauses"] == expected_clauses

    for clause in clauses:
        assert len(clause) >= 1
        assert len(set(clause)) == len(clause)
        for lit in clause:
            assert lit != 0 and 1 <= abs(lit) <= n_vars


def test_clique_coloring_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        generate_clique_coloring(0, 2, 1)
    with pytest.raises(ValueError):
        generate_clique_coloring(3, 0, 1)
    with pytest.raises(ValueError):
        generate_clique_coloring(3, 2, 0)
    with pytest.raises(ValueError):
        generate_ext_res_clique_coloring_proof(3, 1)
    with pytest.raises(ValueError):
        generate_ext_res_clique_coloring_proof(0, 2)


@pytest.mark.parametrize("n,k", [(3, 3), (4, 3), (5, 4), (6, 5)])
def test_clique_coloring_sat_control_group_passes_verifier(n: int, k: int) -> None:
    """Control group `CC(n, k, k)` MUST be SAT and pass O(m) `verify_solution` + semantic decoding."""
    clauses, n_vars, meta = generate_clique_coloring(n, k, k)
    sol, _ = solve_cdcl(clauses, n_vars)
    assert sol is not None
    assert verify_solution(clauses, sol)

    # Decode semantic witness: k distinct clique vertices forming a K_k and proper k-coloring
    e_vars = meta["e_vars"]
    q_vars = meta["q_vars"]
    r_vars = meta["r_vars"]

    clique_members = []
    for i in range(k):
        chosen = [u for u in range(n) if sol[q_vars[(i, u)]]]
        assert len(chosen) >= 1
        clique_members.append(chosen[0])
    assert len(set(clique_members)) == k

    for i in range(k):
        for j in range(i + 1, k):
            u, v = sorted((clique_members[i], clique_members[j]))
            assert sol[e_vars[(u, v)]] is True

    colors = {}
    for u in range(n):
        c_list = [a for a in range(k) if sol[r_vars[(u, a)]]]
        assert len(c_list) >= 1
        colors[u] = c_list[0]
    for u in range(n):
        for v in range(u + 1, n):
            if sol[e_vars[(u, v)]]:
                assert colors[u] != colors[v]


@pytest.mark.parametrize(
    "n,k",
    [
        (2, 2),
        (3, 2),
        (3, 3),
        (4, 3),
        (5, 3),
        (5, 4),
        (6, 4),
        (7, 5),
    ],
)
def test_ext_res_clique_coloring_proof_verified_and_exact_ext_var_law(n: int, k: int) -> None:
    """Every `CC(n, k, k-1)` Extended Resolution proof must pass strict `verify_ext_res_trace`."""
    clauses, n_vars, trace = generate_ext_res_clique_coloring_proof(n, k)
    assert verify_ext_res_trace(clauses, n_vars, trace) is True

    # Exact closed-form Tseitin extension variable count:
    #   bilinear m(i, u, a):       k * (k - 1) * n
    #   OR-chain s(i, a, u):       k * (k - 1) * (n - 1)
    #   Cook PHP_{k-1} extensions: (2/3) * (k - 2) * (k - 1) * k
    expected_ext = k * (k - 1) * (2 * n - 1) + (2 * (k - 2) * (k - 1) * k) // 3
    assert trace.n_ext_vars == expected_ext
    assert trace.n_input_vars == n_vars
    assert trace.n_total_clauses == len(clauses) + 3 * trace.n_ext_vars + trace.n_res_steps


@pytest.mark.parametrize("n,k", [(2, 2), (3, 3), (4, 3), (5, 3), (5, 4), (6, 4)])
def test_clique_coloring_unsat_parity_with_cdcl(n: int, k: int) -> None:
    clauses, n_vars, trace = generate_ext_res_clique_coloring_proof(n, k)
    assert verify_ext_res_trace(clauses, n_vars, trace) is True
    sol, _ = solve_cdcl(clauses, n_vars)
    assert sol is None


def test_ext_res_clique_coloring_tampering_rejected() -> None:
    """Adversarial check: any tampering with extension definitions or resolvents MUST fail verification."""
    clauses, n_vars, trace = generate_ext_res_clique_coloring_proof(4, 3)
    assert verify_ext_res_trace(clauses, n_vars, trace) is True

    # 1. Truncate final empty-clause step
    truncated = ExtResTrace(
        steps=trace.steps[:-1],
        n_input_vars=trace.n_input_vars,
        n_ext_vars=trace.n_ext_vars,
        n_res_steps=trace.n_res_steps - 1,
        n_total_clauses=trace.n_total_clauses - 1,
    )
    assert verify_ext_res_trace(clauses, n_vars, truncated) is False

    # 2. Flip first ExtDef from AND to OR
    first_ext_idx = next(i for i, s in enumerate(trace.steps) if isinstance(s, ExtDef))
    orig_ext = trace.steps[first_ext_idx]
    assert isinstance(orig_ext, ExtDef)
    bad_ext = ExtDef(
        var=orig_ext.var,
        op="OR" if orig_ext.op == "AND" else "AND",
        a=orig_ext.a,
        b=orig_ext.b,
    )
    bad_steps = list(trace.steps)
    bad_steps[first_ext_idx] = bad_ext
    assert (
        verify_ext_res_trace(
            clauses,
            n_vars,
            ExtResTrace(
                steps=tuple(bad_steps),
                n_input_vars=trace.n_input_vars,
                n_ext_vars=trace.n_ext_vars,
                n_res_steps=trace.n_res_steps,
                n_total_clauses=trace.n_total_clauses,
            ),
        )
        is False
    )

    # 3. Smuggle an extra literal into a ResolutionStep
    first_res_idx = next(i for i, s in enumerate(trace.steps) if isinstance(s, ResolutionStep))
    orig_res = trace.steps[first_res_idx]
    assert isinstance(orig_res, ResolutionStep)
    bad_res = ResolutionStep(
        pivot=orig_res.pivot,
        idx1=orig_res.idx1,
        idx2=orig_res.idx2,
        resolvent=orig_res.resolvent + (1,) if 1 not in orig_res.resolvent else orig_res.resolvent + (-1,),
    )
    bad_steps2 = list(trace.steps)
    bad_steps2[first_res_idx] = bad_res
    assert (
        verify_ext_res_trace(
            clauses,
            n_vars,
            ExtResTrace(
                steps=tuple(bad_steps2),
                n_input_vars=trace.n_input_vars,
                n_ext_vars=trace.n_ext_vars,
                n_res_steps=trace.n_res_steps,
                n_total_clauses=trace.n_total_clauses,
            ),
        )
        is False
    )


def test_run_h017_clique_coloring_experiments_summary() -> None:
    summary = run_h017_clique_coloring_experiments()
    # Must be strictly JSON-serializable
    encoded = json.dumps(summary)
    assert len(encoded) > 100

    assert summary["all_unsat_verified"] is True
    assert summary["all_sat_controls_verified"] is True

    unsat_rows = summary["unsat_benchmarks"]
    assert isinstance(unsat_rows, list) and len(unsat_rows) == 5
    names = [r["instance"] for r in unsat_rows]
    assert names == [
        "CC(4, 3, 2)",
        "CC(5, 3, 2)",
        "CC(5, 4, 3)",
        "CC(6, 4, 3)",
        "CC(7, 5, 4)",
    ]
    # CDCL conflicts should grow dramatically from CC(4,3,2) to CC(6,4,3)
    by_name = {r["instance"]: r for r in unsat_rows}
    assert by_name["CC(6, 4, 3)"]["cdcl_conflicts"] > by_name["CC(4, 3, 2)"]["cdcl_conflicts"] * 20
    assert by_name["CC(7, 5, 4)"]["ext_res_verified"] is True


# ===========================================================================
# Part 2: Python -> Lean 4 Extended Resolution Certificate Bridge
# ===========================================================================


@pytest.mark.parametrize(
    "builder",
    [
        lambda: generate_cook_php_proof(2),
        lambda: generate_cook_php_proof(3),
        lambda: generate_cook_php_proof(4),
        lambda: generate_ext_res_clique_coloring_proof(2, 2),
        lambda: generate_ext_res_clique_coloring_proof(3, 3),
        lambda: generate_ext_res_clique_coloring_proof(4, 3),
    ],
)
def test_reorganize_ext_res_trace_for_lean_handles_interleaved_traces(builder) -> None:
    """Hoisting all ExtDefs upfront + remapping Lean clause order must preserve 100% soundness."""
    clauses, n_vars, trace = builder()
    ext_defs, lean_res_steps, lean_ext_cnf = reorganize_ext_res_trace_for_lean(
        clauses, n_vars, trace
    )
    assert len(ext_defs) == trace.n_ext_vars
    assert len(lean_res_steps) == trace.n_res_steps
    assert len(lean_ext_cnf) == len(clauses) + 3 * trace.n_ext_vars
    assert verify_resolution_trace(lean_ext_cnf, lean_res_steps) is True


def test_certified_extres_php2_lean_file_hygiene_and_kernel_check() -> None:
    """`lean/PnpLab/CertifiedExtResPHP2.lean` must compile with zero sorry & zero Classical.choice."""
    lean_file = LEAN_DIR / "PnpLab" / "CertifiedExtResPHP2.lean"
    assert lean_file.exists(), "Run `scripts/certify_extres_lean.py --emit-php2` first"

    src = lean_file.read_text(encoding="utf-8")
    import re
    cleaned = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    cleaned = re.sub(r"--[^\n]*", "", cleaned)
    for forbidden in ("sorry", "admit", "axiom ", "unsafe ", "@[implemented_by", "@[extern"):
        assert forbidden not in cleaned, f"Forbidden TCB token {forbidden!r} found in {lean_file}"

    for expected_ident in (
        "def php2BaseCNF : CNF 6",
        "def php2ExtCNF : CNF 10",
        "def php2CookTrace : List (ResStep 10)",
        "theorem php2_ext_unsat : ¬ Satisfiable php2ExtCNF",
        "theorem cook_php2_unsat : ¬ Satisfiable php2BaseCNF",
        "unsat_of_extAnd_unsat",
        "unsat_of_extOr_unsat",
        "checkTrace_sound",
    ):
        assert expected_ident in src

    # Live Lean 4 kernel verification with strict autoImplicit flags
    lake_cmd = ensure_lean_built()
    proc = subprocess.run(
        [
            lake_cmd,
            "env",
            "lean",
            "-DautoImplicit=false",
            "-DrelaxedAutoImplicit=false",
            "PnpLab/CertifiedExtResPHP2.lean",
        ],
        cwd=str(LEAN_DIR),
        env=_lean_env(),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"Lean kernel check failed:\n{proc.stdout}\n{proc.stderr}"
    combined = proc.stdout + "\n" + proc.stderr
    assert "PnpLab.Generated.cook_php2_unsat" in combined
    assert "Classical.choice" not in combined
    assert "sorryAx" not in combined


def test_certify_ext_res_lean_live_cc221_temp() -> None:
    """End-to-end live Lean 4 kernel check of Pudlák's `CC(2, 2, 1)` Extended Resolution proof."""
    clauses, n_vars, trace = generate_ext_res_clique_coloring_proof(2, 2)
    res = certify_ext_res_lean(
        prefix="cc221",
        clauses=clauses,
        n_vars=n_vars,
        trace=trace,
        output_path=None,
        run_lean=True,
        timeout_s=90,
    )
    assert res["lean_verified"] is True
    assert res["has_classical_choice"] is False
    assert res["has_sorry_ax"] is False
    assert res["base_vars"] == 7
    assert res["ext_vars"] == 6
    assert res["total_vars"] == 13
    assert res["res_steps"] == 34

    # Also verify emission helper produces valid Lean text containing all expected defs
    code = emit_lean_ext_res_certificate("cc221", clauses, n_vars, trace)
    assert "theorem cc221_unsat : ¬ Satisfiable cc221BaseCNF" in code
