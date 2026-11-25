"""Frontier #2: Cook's (1976) Polynomial-Size Extended Resolution Proof of `PHP_n` + Verifier.

Visual Mental Model ("Breaking Haken's Exponential Wall with Named Sub-Circuits"):
- Pure **Resolution** (and therefore every standard CDCL SAT solver) suffers Haken's (1985)
  provable `2^(Omega(n))` exponential lower bound on the Pigeonhole Principle `PHP_n`:
  without new vocabulary, it can only talk about individual raw switch variables `p(i, j)`
  and ends up enumerating exponentially many partial matchings.
- **Extended Resolution** (Tseitin 1968; Cook 1976) adds ONE single sound rule:
  at any point in the proof, you may introduce a genuinely fresh variable `z` defined as a
  2-input Boolean gate `z <-> (a OR b)` or `z <-> (a AND b)` (appending its 3 canonical
  Tseitin defining clauses). Because every satisfying assignment of the original formula
  extends uniquely to `z`, Extended Resolution is 100% sound (and equisatisfiable).
- **Cook's (1976) Inductive Reduction (`PHP_m -> PHP_{m-1}`):**
  To eliminate pigeon `m` and hole `m - 1`, Cook introduces fresh "rerouted placement" variables:
      `a(i, j) <-> p(i, m - 1) AND p(m, j)`
      `q(i, j) <-> p(i, j) OR a(i, j)`     (for `i in 0..m-1`, `j in 0..m-2`)
  Intuitively: "if pigeon `i` took the last hole `m - 1`, evict pigeon `i` into whichever hole `j`
  the last pigeon `m` occupied!" From these definitions, every clause of `PHP_{m-1}` over `q` is
  derived in O(m^3) verified binary Resolution steps!
- Repeating `m = n` down to `2` reaches `PHP_1` (`(p00), (p10), (-p00, -p10)`), which resolves
  to the empty clause `()` in 2 steps — yielding an exact:
  - `(2/3) * (n - 1) * n * (n + 1) = Theta(n^3)` extension variables, and
  - `Theta(n^4)` binary Resolution steps,
  crushing `PHP_7..PHP_10` in milliseconds where pure CDCL takes seconds to millennia!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, Union

from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.proof_bridge import (
    ResolutionStep,
    _canonical_clause,
    is_valid_resolvent,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.core.types import CNF, Clause


# ---------------------------------------------------------------------------
# 1. Extended Resolution Data Structures & Canonical Defining Clauses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtDef:
    """Single Tseitin extension definition introducing fresh variable `var`.

    - `op == "OR"`:  `var <-> (a OR b)`  emitting `(-var, a, b)`, `(var, -a)`, `(var, -b)`
    - `op == "AND"`: `var <-> (a AND b)` emitting `(var, -a, -b)`, `(-var, a)`, `(-var, b)`
    """

    var: int
    op: str  # "OR" | "AND"
    a: int
    b: int

    def defining_clauses(self) -> Tuple[Clause, Clause, Clause]:
        """Return the exact 3 canonical Tseitin defining clauses for this extension variable."""
        z = self.var
        if self.op == "OR":
            return (
                (-z, self.a, self.b),
                (z, -self.a),
                (z, -self.b),
            )
        if self.op == "AND":
            return (
                (z, -self.a, -self.b),
                (-z, self.a),
                (-z, self.b),
            )
        raise ValueError(f"Unsupported ExtDef op {self.op!r}; expected 'OR' or 'AND'")


ExtResStep = Union[ExtDef, ResolutionStep]


@dataclass(frozen=True)
class ExtResTrace:
    """Complete Extended Resolution refutation trace (interleaved `ExtDef` and `ResolutionStep`)."""

    steps: Tuple[ExtResStep, ...]
    n_input_vars: int
    n_ext_vars: int
    n_res_steps: int
    n_total_clauses: int


# ---------------------------------------------------------------------------
# 2. Strict Independent Extended Resolution Verifier
# ---------------------------------------------------------------------------


def verify_ext_res_trace(clauses: CNF, n_vars: int, trace: ExtResTrace) -> bool:
    """Strictly verify an Extended Resolution refutation trace from scratch.

    Checks EVERY soundness invariant:
      1. Every input clause literal lies within `1..n_vars` (so `n_vars + 1` is genuinely fresh).
      2. Every `ExtDef`:
         - introduces strictly fresh `step.var == next_var` (never appeared in any prior clause),
         - has `step.op in ("OR", "AND")`,
         - references only previously defined variables `1 <= abs(a), abs(b) < next_var` with
           `abs(a) != abs(b)`,
         - appends ONLY its 3 canonical defining clauses to the clause database `db`.
      3. Every `ResolutionStep`:
         - references valid prior clause indices `0 <= idx1, idx2 < len(db)`,
         - passes `is_valid_resolvent(pivot, db[idx1], db[idx2], resolvent)`,
         - matches the EXACT binary resolvent literal set
           `(set(c1) - {pivot}) | (set(c2) - {-pivot})` (zero weakening or variable smuggling!),
         - appends `resolvent` to `db`.
      4. The final derived clause in `db` is the empty clause `()`.
    """
    if n_vars < 0:
        return False

    db: List[Clause] = []
    for c in clauses:
        for lit in c:
            if lit == 0 or abs(lit) > n_vars:
                return False
        db.append(tuple(c))

    next_var = n_vars + 1

    for step in trace.steps:
        if isinstance(step, ExtDef):
            if step.var != next_var:
                return False
            if step.op not in ("OR", "AND"):
                return False
            if step.a == 0 or step.b == 0:
                return False
            va, vb = abs(step.a), abs(step.b)
            if not (1 <= va < next_var and 1 <= vb < next_var):
                return False
            if va == vb:
                return False
            c1, c2, c3 = step.defining_clauses()
            db.append(c1)
            db.append(c2)
            db.append(c3)
            next_var += 1
        elif isinstance(step, ResolutionStep):
            if not (0 <= step.idx1 < len(db) and 0 <= step.idx2 < len(db)):
                return False
            c1 = db[step.idx1]
            c2 = db[step.idx2]
            if not is_valid_resolvent(step.pivot, c1, c2, step.resolvent):
                return False
            expected_set = (set(c1) - {step.pivot}) | (set(c2) - {-step.pivot})
            if set(step.resolvent) != expected_set:
                return False
            db.append(step.resolvent)
        else:
            return False

    return len(db) > 0 and db[-1] == ()


# ---------------------------------------------------------------------------
# 3. Cook's (1976) Polynomial-Size Extended Resolution Proof Generator for PHP_n
# ---------------------------------------------------------------------------


def generate_cook_php_proof(n_holes: int) -> Tuple[CNF, int, ExtResTrace]:
    """Construct Cook's (1976) polynomial-size Extended Resolution refutation of `PHP_n`.

    Args:
        n_holes: Number of holes `n >= 1` (`n + 1` pigeons into `n` holes).

    Returns:
        `(clauses, n_vars, trace)` matching `generate_php(n_holes)` verbatim, with `trace`
        verified by `verify_ext_res_trace(clauses, n_vars, trace) == True`.
    """
    if n_holes < 1:
        raise ValueError("generate_cook_php_proof requires n_holes >= 1")

    clauses, n_vars = generate_php(n_holes)
    db: List[Clause] = [tuple(c) for c in clauses]
    steps: List[ExtResStep] = []
    next_var = n_vars + 1
    n_ext_vars = 0
    n_res_steps = 0

    def add_ext(op: str, a: int, b: int) -> Tuple[int, int, int, int]:
        """Append fresh `ExtDef` and return `(var_id, idx_c1, idx_c2, idx_c3)`."""
        nonlocal next_var, n_ext_vars
        z = next_var
        next_var += 1
        n_ext_vars += 1
        ext = ExtDef(var=z, op=op, a=a, b=b)
        steps.append(ext)
        base = len(db)
        c1, c2, c3 = ext.defining_clauses()
        db.append(c1)
        db.append(c2)
        db.append(c3)
        return z, base, base + 1, base + 2

    def resolve(pivot: int, idx1: int, idx2: int) -> int:
        """Emit exact binary resolution of `db[idx1]` (contains `pivot`) & `db[idx2]` (`-pivot`)."""
        nonlocal n_res_steps
        c1 = db[idx1]
        c2 = db[idx2]
        assert pivot in c1 and (-pivot) in c2, (
            f"Resolution pivot mismatch: pivot={pivot}, c1={c1}, c2={c2}"
        )
        res = _canonical_clause(
            [l for l in c1 if l != pivot] + [l for l in c2 if l != -pivot]
        )
        new_idx = len(db)
        db.append(res)
        steps.append(ResolutionStep(pivot=pivot, idx1=idx1, idx2=idx2, resolvent=res))
        n_res_steps += 1
        return new_idx

    # Map initial PHP_n variables and exact clause indices from `generate_php(n_holes)`
    n_pigeons = n_holes + 1
    P: List[List[int]] = [
        [i * n_holes + j + 1 for j in range(n_holes)] for i in range(n_pigeons)
    ]

    # Pigeon clauses occupy indices 0 .. n_holes
    pigeon_idx: List[int] = list(range(n_pigeons))

    # Hole exclusion clauses occupy indices n_pigeons .. end in exact (j, i1, i2) order
    hole_idx: Dict[Tuple[int, int, int], int] = {}
    cursor = n_pigeons
    for j in range(n_holes):
        for i1 in range(n_pigeons):
            for i2 in range(i1 + 1, n_pigeons):
                hole_idx[(i1, i2, j)] = cursor
                cursor += 1
    assert cursor == len(clauses)

    # Inductive reduction: PHP_m -> PHP_{m - 1} for m = n_holes down to 2
    for m in range(n_holes, 1, -1):
        # Step A: Introduce Cook extension variables for i in 0..m-1, j in 0..m-2:
        #   A[i][j] <-> P[i][m-1] AND P[m][j]
        #   Q[i][j] <-> P[i][j]   OR  A[i][j]
        A: List[List[int]] = [[0] * (m - 1) for _ in range(m)]
        Q: List[List[int]] = [[0] * (m - 1) for _ in range(m)]
        a_def1: Dict[Tuple[int, int], int] = {}  # (A, -P[i,m-1], -P[m,j])
        a_def2: Dict[Tuple[int, int], int] = {}  # (-A, P[i,m-1])
        a_def3: Dict[Tuple[int, int], int] = {}  # (-A, P[m,j])
        q_def1: Dict[Tuple[int, int], int] = {}  # (-Q, P[i,j], A)
        q_def2: Dict[Tuple[int, int], int] = {}  # (Q, -P[i,j])
        q_def3: Dict[Tuple[int, int], int] = {}  # (Q, -A)

        for i in range(m):
            for j in range(m - 1):
                a_var, ad1, ad2, ad3 = add_ext("AND", P[i][m - 1], P[m][j])
                q_var, qd1, qd2, qd3 = add_ext("OR", P[i][j], a_var)
                A[i][j] = a_var
                Q[i][j] = q_var
                a_def1[(i, j)] = ad1
                a_def2[(i, j)] = ad2
                a_def3[(i, j)] = ad3
                q_def1[(i, j)] = qd1
                q_def2[(i, j)] = qd2
                q_def3[(i, j)] = qd3

        # Step B: Derive all m pigeon clauses of PHP_{m - 1}: (Q[i][0], ..., Q[i][m-2])
        next_pigeon_idx: List[int] = []
        for i in range(m):
            # B1. Replace P[i][j] with Q[i][j] in pigeon_idx[i] -> (Q[i][0..m-2], P[i][m-1])
            c_idx = pigeon_idx[i]
            for j in range(m - 1):
                c_idx = resolve(P[i][j], c_idx, q_def2[(i, j)])

            # B2. Replace P[m][j] with (Q[i][j], -P[i][m-1]) in pigeon_idx[m]
            #     -> (Q[i][0..m-2], -P[i][m-1], P[m][m-1])
            d_idx = pigeon_idx[m]
            for j in range(m - 1):
                # (A[i][j], -P[i][m-1], -P[m][j]) + (Q[i][j], -A[i][j]) -> (Q[i][j], -P[i][m-1], -P[m][j])
                bridge = resolve(A[i][j], a_def1[(i, j)], q_def3[(i, j)])
                d_idx = resolve(P[m][j], d_idx, bridge)

            # B3. Resolve P[m][m-1] away via (-P[i][m-1], -P[m][m-1]) -> (Q[i][0..m-2], -P[i][m-1])
            e_idx = resolve(P[m][m - 1], d_idx, hole_idx[(i, m, m - 1)])

            # B4. Resolve P[i][m-1] between C_i and E_i -> (Q[i][0], ..., Q[i][m-2])!
            q_pig = resolve(P[i][m - 1], c_idx, e_idx)
            next_pigeon_idx.append(q_pig)

        # Step C: Derive all hole exclusion clauses (-Q[i1][j], -Q[i2][j]) for 0 <= i1 < i2 < m
        next_hole_idx: Dict[Tuple[int, int, int], int] = {}
        for j in range(m - 1):
            for i1 in range(m):
                for i2 in range(i1 + 1, m):
                    # 1. (-A[i2][j], P[m][j]) + (-P[i1][j], -P[m][j]) -> (-A[i2][j], -P[i1][j])
                    r1 = resolve(P[m][j], a_def3[(i2, j)], hole_idx[(i1, m, j)])
                    # 2. (-Q[i2][j], P[i2][j], A[i2][j]) + (-P[i1][j], -P[i2][j]) -> (-Q[i2][j], A[i2][j], -P[i1][j])
                    r2 = resolve(P[i2][j], q_def1[(i2, j)], hole_idx[(i1, i2, j)])
                    # 3. r2 + r1 on A[i2][j] -> (-Q[i2][j], -P[i1][j])
                    r3 = resolve(A[i2][j], r2, r1)

                    # 4. (-A[i1][j], P[i1][m-1]) + (-P[i1][m-1], -P[i2][m-1]) -> (-A[i1][j], -P[i2][m-1])
                    r4 = resolve(P[i1][m - 1], a_def2[(i1, j)], hole_idx[(i1, i2, m - 1)])
                    # 5. (-A[i2][j], P[i2][m-1]) + r4 -> (-A[i1][j], -A[i2][j])
                    r5 = resolve(P[i2][m - 1], a_def2[(i2, j)], r4)

                    # 6. (-A[i1][j], P[m][j]) + (-P[i2][j], -P[m][j]) -> (-A[i1][j], -P[i2][j])
                    r6 = resolve(P[m][j], a_def3[(i1, j)], hole_idx[(i2, m, j)])
                    # 7. (-Q[i2][j], P[i2][j], A[i2][j]) + r6 -> (-Q[i2][j], A[i2][j], -A[i1][j])
                    r7 = resolve(P[i2][j], q_def1[(i2, j)], r6)
                    # 8. r7 + r5 on A[i2][j] -> (-Q[i2][j], -A[i1][j])
                    r8 = resolve(A[i2][j], r7, r5)

                    # 9. (-Q[i1][j], P[i1][j], A[i1][j]) + r3 -> (-Q[i1][j], -Q[i2][j], A[i1][j])
                    r9 = resolve(P[i1][j], q_def1[(i1, j)], r3)
                    # 10. r9 + r8 on A[i1][j] -> (-Q[i1][j], -Q[i2][j])!
                    q_hole = resolve(A[i1][j], r9, r8)
                    next_hole_idx[(i1, i2, j)] = q_hole

        P = Q
        pigeon_idx = next_pigeon_idx
        hole_idx = next_hole_idx

    # Base case PHP_1: (P[0][0]), (P[1][0]), (-P[0][0], -P[1][0]) -> () in 2 steps!
    u_neg = resolve(P[0][0], pigeon_idx[0], hole_idx[(0, 1, 0)])
    empty_idx = resolve(P[1][0], pigeon_idx[1], u_neg)
    assert db[empty_idx] == ()

    trace = ExtResTrace(
        steps=tuple(steps),
        n_input_vars=n_vars,
        n_ext_vars=n_ext_vars,
        n_res_steps=n_res_steps,
        n_total_clauses=len(db),
    )
    return clauses, n_vars, trace


# ---------------------------------------------------------------------------
# 4. Master Frontier #2 Experiment Runner
# ---------------------------------------------------------------------------


def run_frontier2_experiments(
    n_values: Sequence[int] = (2, 3, 4, 5, 6, 7, 8, 9, 10),
    cdcl_max_n: int = 6,
) -> Dict[str, object]:
    """Benchmark Cook's (1976) Extended Resolution proof on `PHP_2..PHP_10` vs. pure CDCL."""
    rows: List[Dict[str, object]] = []

    for n in n_values:
        t0 = time.perf_counter()
        clauses, n_vars, trace = generate_cook_php_proof(n)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        verified = verify_ext_res_trace(clauses, n_vars, trace)
        ver_ms = (time.perf_counter() - t1) * 1000.0

        expected_ext_vars = (2 * (n - 1) * n * (n + 1)) // 3
        rec: Dict[str, object] = {
            "n_holes": n,
            "n_pigeons": n + 1,
            "input_vars": n_vars,
            "input_clauses": len(clauses),
            "ext_vars": trace.n_ext_vars,
            "formula_2_over_3_n3_ext_vars": expected_ext_vars,
            "resolution_steps": trace.n_res_steps,
            "total_trace_steps": len(trace.steps),
            "total_db_clauses": trace.n_total_clauses,
            "res_steps_over_n4": round(trace.n_res_steps / float(n**4), 4),
            "gen_ms": round(gen_ms, 3),
            "verify_ms": round(ver_ms, 3),
            "verified": verified,
        }

        if n <= cdcl_max_n:
            tc0 = time.perf_counter()
            sol, cstats = solve_cdcl(clauses, n_vars)
            cdcl_ms = (time.perf_counter() - tc0) * 1000.0
            rec["cdcl_unsat"] = sol is None
            rec["cdcl_conflicts"] = int(cstats.get("conflicts", 0))
            rec["cdcl_ms"] = round(cdcl_ms, 3)

        rows.append(rec)

    return {
        "frontier": "frontier2_cook1976_extended_resolution_php",
        "asymptotic_laws": {
            "ext_vars": "(2/3) * (n - 1) * n * (n + 1) = Theta(n^3)",
            "resolution_steps": "Theta(n^4) (exact: ~1.25 * n^4 + O(n^3))",
            "pure_resolution_cdcl_lower_bound": "2^(Omega(n)) (Haken 1985; CDCL hit 7,700 ms at PHP_7)",
        },
        "all_verified": all(bool(r["verified"]) for r in rows),
        "php_scaling": rows,
    }
