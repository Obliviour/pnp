"""Python -> Lean 4 Verified UNSAT Resolution Proof Bridge (`proof_bridge.py`).

Closes Hypothesis H-006:
- Produces concrete, sound binary Resolution refutation traces from Python for UNSAT
  CNF formulas (such as Pigeonhole Principle `PHP_2`, `PHP_3`, `K3` 2-Coloring, and
  random UNSAT 3-SAT formulas).
- Verifies every step locally using exact mirror logic of `PnpLab.ProofCert.isResolvent`.
- Emits clean, readable Lean 4 source files importing `PnpLab.ProofCert` whose UNSAT
  theorem is kernel-checked by Lean 4.14.0 via `checkTrace_sound ... (by decide)`.

Visual Mental Model ("Auditable Receipts for UNSAT"):
- A SAT solution has an O(m) receipt: the switch setting itself (`verify_solution`).
- An UNSAT claim has NO switch setting! Instead, its receipt is a sequence of binary
  Resolution steps starting from the input clauses and deriving the empty clause `[]`.
- Our Lean 4 checker (`PnpLab/ProofCert.lean`) mathematically guarantees: if the Lean
  kernel accepts `checkTrace phi trace = true`, then NO assignment can satisfy `phi`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from pnp_lab.core.types import CNF, Clause

# A literal in Lean 4 `PnpLab.Basic` is `(var : Fin n, polarity : Bool)`,
# corresponding to 1-indexed Python literal `lit > 0 -> (lit-1, true)`, `lit < 0 -> (-lit-1, false)`.


@dataclass(frozen=True)
class ResolutionStep:
    """Single binary resolution step matching `PnpLab.ProofCert.ResStep`."""

    pivot: int  # 1-indexed signed literal appearing in clause[idx1] (and -pivot in clause[idx2])
    idx1: int
    idx2: int
    resolvent: Clause


def _canonical_clause(lits: Sequence[int]) -> Clause:
    """Deduplicate literals and sort deterministically by (abs(l), l < 0)."""
    seen = set()
    out: List[int] = []
    for lit in lits:
        if lit not in seen:
            seen.add(lit)
            out.append(lit)
    out.sort(key=lambda x: (abs(x), x < 0))
    return tuple(out)


def is_valid_resolvent(pivot: int, c1: Clause, c2: Clause, resolvent: Clause) -> bool:
    """Exact Python mirror of `PnpLab.ProofCert.isResolvent`."""
    if pivot not in c1 or (-pivot) not in c2:
        return False
    r_set = set(resolvent)
    if not all(x == pivot or x in r_set for x in c1):
        return False
    if not all(x == -pivot or x in r_set for x in c2):
        return False
    return True


def verify_resolution_trace(clauses: CNF, trace: Sequence[ResolutionStep]) -> bool:
    """Exact Python mirror of `PnpLab.ProofCert.checkTrace`."""
    db: List[Clause] = list(clauses)
    for step in trace:
        if not (0 <= step.idx1 < len(db) and 0 <= step.idx2 < len(db)):
            return False
        if not is_valid_resolvent(step.pivot, db[step.idx1], db[step.idx2], step.resolvent):
            return False
        db.append(step.resolvent)
    return any(len(c) == 0 for c in db)


def produce_resolution_refutation(
    clauses: CNF, n_vars: int
) -> Optional[List[ResolutionStep]]:
    """Produce a binary Resolution refutation trace for an UNSAT CNF, or None if SAT.

    Algorithm (Proof-Logging DPLL):
    - Maintains a global clause database `db` initialized with `clauses` plus a deduplicating
      index map `clause_to_idx` so reused clauses keep proofs compact.
    - Every recursive call under partial assignment `assign` returns either:
        - `None` (a satisfying assignment exists -> formula is SAT), or
        - an integer `idx` pointing to a clause `db[idx]` falsified by `assign`!
    - Base case: an existing clause `db[i]` is already falsified -> return `i`.
    - Unit propagation: if clause `db[u]` has a single unassigned literal `lit`, recurse with
      `assign[lit] = True`. If the recursive call returns `child_idx`:
        - if `-lit` is NOT in `db[child_idx]`, `db[child_idx]` is already falsified without
          using `lit` -> return `child_idx` directly!
        - otherwise, resolve `db[u]` (contains `lit`) and `db[child_idx]` (contains `-lit`)
          on pivot `lit`!
    - Branching: pick an unassigned variable `v`, recurse on `v = True` (`idx_pos`) and
      `v = False` (`idx_neg`), then resolve `db[idx_neg]` (contains `+v`) and `db[idx_pos]`
      (contains `-v`) on pivot `+v` whenever both depend on `v`!
    - By induction, the root (`assign = {}`) returns an index of `()` (the empty clause).
    """
    db: List[Clause] = [tuple(c) for c in clauses]
    trace: List[ResolutionStep] = []
    clause_index: Dict[Clause, int] = {}
    for idx, c in enumerate(db):
        canon = _canonical_clause(c)
        if canon not in clause_index:
            clause_index[canon] = idx

    # Immediate empty clause check
    for idx, c in enumerate(db):
        if len(c) == 0:
            return []

    def add_resolvent(pivot: int, idx1: int, idx2: int) -> int:
        c1 = db[idx1]
        c2 = db[idx2]
        assert pivot in c1 and (-pivot) in c2, (
            f"Invalid resolution pivot {pivot} for {c1} and {c2}"
        )
        res = _canonical_clause(
            [l for l in c1 if l != pivot] + [l for l in c2 if l != -pivot]
        )
        if res in clause_index:
            return clause_index[res]
        new_idx = len(db)
        db.append(res)
        trace.append(ResolutionStep(pivot=pivot, idx1=idx1, idx2=idx2, resolvent=res))
        clause_index[res] = new_idx
        return new_idx

    def solve(assign: Dict[int, bool]) -> Optional[int]:
        # 1. Check for falsified clause or unit clause among original clauses
        unit_clause: Optional[Tuple[int, int]] = None  # (clause_idx, forced_lit)
        all_satisfied = True

        for idx in range(len(clauses)):
            c = db[idx]
            sat = False
            unassigned: List[int] = []
            for lit in c:
                v = abs(lit)
                if v in assign:
                    val = assign[v] if lit > 0 else (not assign[v])
                    if val:
                        sat = True
                        break
                else:
                    unassigned.append(lit)
            if sat:
                continue
            all_satisfied = False
            if len(unassigned) == 0:
                return idx  # Falsified clause found!
            if len(unassigned) == 1 and unit_clause is None:
                unit_clause = (idx, unassigned[0])

        if all_satisfied:
            return None  # Formula is SAT!

        # 2. Unit propagation with exact resolution back-chaining
        if unit_clause is not None:
            u_idx, lit = unit_clause
            v = abs(lit)
            assign[v] = lit > 0
            child_idx = solve(assign)
            del assign[v]
            if child_idx is None:
                return None
            if (-lit) not in db[child_idx]:
                return child_idx
            return add_resolvent(lit, u_idx, child_idx)

        # 3. Pick first unassigned variable appearing in an unsatisfied clause (MOMS-lite)
        chosen_var: Optional[int] = None
        for idx in range(len(clauses)):
            c = db[idx]
            sat = False
            cand: Optional[int] = None
            for lit in c:
                v = abs(lit)
                if v in assign:
                    if assign[v] if lit > 0 else (not assign[v]):
                        sat = True
                        break
                elif cand is None:
                    cand = v
            if not sat and cand is not None:
                chosen_var = cand
                break

        if chosen_var is None:
            return None

        # Branch v = True (falsified clause from this branch may contain -v)
        assign[chosen_var] = True
        idx_pos = solve(assign)
        del assign[chosen_var]
        if idx_pos is None:
            return None
        if (-chosen_var) not in db[idx_pos]:
            return idx_pos

        # Branch v = False (falsified clause from this branch may contain +v)
        assign[chosen_var] = False
        idx_neg = solve(assign)
        del assign[chosen_var]
        if idx_neg is None:
            return None
        if chosen_var not in db[idx_neg]:
            return idx_neg

        return add_resolvent(chosen_var, idx_neg, idx_pos)

    root_idx = solve({})
    if root_idx is None:
        return None
    assert db[root_idx] == (), f"Expected empty clause at root, got {db[root_idx]}"
    assert verify_resolution_trace(clauses, trace), "Internal trace self-check failed!"
    return trace


def _lit_to_lean(lit: int) -> str:
    var_idx = abs(lit) - 1
    pol = "true" if lit > 0 else "false"
    return f"({var_idx}, {pol})"


def _clause_to_lean(clause: Clause) -> str:
    return "[" + ", ".join(_lit_to_lean(l) for l in clause) + "]"


def emit_lean_certificate(
    name: str,
    clauses: CNF,
    n_vars: int,
    trace: Sequence[ResolutionStep],
    description: str = "",
) -> str:
    """Emit a self-contained Lean 4 file importing `PnpLab.ProofCert` that proves UNSAT via `by decide`."""
    cnf_lines = ",\n    ".join(_clause_to_lean(c) for c in clauses)
    trace_lines = ",\n    ".join(
        f"⟨{_lit_to_lean(s.pivot)}, {s.idx1}, {s.idx2}, {_clause_to_lean(s.resolvent)}⟩"
        for s in trace
    )
    doc = description or f"Machine-generated UNSAT certificate for `{name}` ({n_vars} vars, {len(clauses)} clauses, {len(trace)} steps)."
    return f"""/-
  Auto-generated Python -> Lean 4 UNSAT Certificate (`{name}`)
  {doc}
  Verified by `PnpLab.ProofCert.checkTrace_sound` with zero `sorry` and zero `Classical.choice`.
-/

import PnpLab.ProofCert

namespace PnpLab.Generated

def {name}CNF : CNF {n_vars} :=
  [ {cnf_lines} ]

def {name}Trace : List (ResStep {n_vars}) :=
  [ {trace_lines} ]

theorem {name}_unsat : ¬ Satisfiable {name}CNF :=
  checkTrace_sound {name}CNF {name}Trace (by decide)

#print axioms {name}_unsat

end PnpLab.Generated
"""
