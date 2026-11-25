"""Prototype Root-Level GF(2) Preprocessor + CDCL Fallback (CryptoMiniSat-inspired).

Visual Mental Model ("Giving the Detective a Linear-Algebra Magnifying Glass"):
- Pure CDCL operates inside the Resolution proof system and blows up exponentially on parity
  constraints encoded in CNF (like Tseitin formulas or cryptographic XOR chains).
- Unlike full in-search `CDCL(⊕)` (which interleaves Gaussian elimination at every decision level),
  this lightweight prototype performs a **1-shot root-level GF(2) preprocessing pass**: it scans
  the CNF for canonical 2-variable (2-clause) and 3-variable (4-clause) XOR parity blocks, extracts
  them into a GF(2) linear system, and applies O(n^3) Gaussian elimination (`solve_xor_gauss`):
    1. If the extracted XOR subsystem is algebraically inconsistent (`0 = 1`), the entire CNF
       is certified UNSAT in polynomial time — bypassing the Resolution wall on pure/embedded XORs!
    2. If consistent and no non-XOR clauses remain, the GF(2) solution immediately solves the
       formula in polynomial time.
    3. Otherwise, the full formula is delegated to `solve_cdcl`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.xor_gauss import XorEquation, solve_xor_gauss
from pnp_lab.core.types import Assignment, CNF


def extract_xor_groups(clauses: CNF) -> Tuple[List[XorEquation], CNF]:
    """Detect canonical 2-var (2-clause) and 3-var (4-clause) XOR blocks encoded in CNF.

    A canonical k-variable XOR equation `XOR_{v in S} x_v = rhs (mod 2)` is represented in
    CNF by all `2^(k - 1)` sign patterns over `S` having:
      - EVEN number of negative literals if `rhs == 1`
      - ODD number of negative literals if `rhs == 0`

    Returns:
        `(xor_equations, remaining_clauses)` where `remaining_clauses` contains every clause
        not part of a detected canonical XOR block.
    """
    # Map (sorted_vars, neg_parity) -> {sign_pattern: [clause_indices]}
    groups: Dict[Tuple[Tuple[int, ...], int], Dict[Tuple[int, ...], List[int]]] = (
        defaultdict(lambda: defaultdict(list))
    )

    for idx, raw_c in enumerate(clauses):
        seen: Set[int] = set()
        tautology = False
        dedup: List[int] = []
        for lit in raw_c:
            if -lit in seen:
                tautology = True
                break
            if lit not in seen:
                seen.add(lit)
                dedup.append(lit)
        if tautology:
            continue
        k = len(dedup)
        if k not in (2, 3):
            continue
        dedup.sort(key=abs)
        vars_key = tuple(abs(lit) for lit in dedup)
        signs = tuple(1 if lit > 0 else -1 for lit in dedup)
        neg_parity = sum(1 for s in signs if s < 0) & 1
        groups[(vars_key, neg_parity)][signs].append(idx)

    xor_equations: List[XorEquation] = []
    consumed_indices: Set[int] = set()

    for (vars_key, neg_parity), pattern_map in groups.items():
        expected_patterns = 1 << (len(vars_key) - 1)  # 2 for 2-var, 4 for 3-var
        if len(pattern_map) == expected_patterns:
            rhs = 1 if neg_parity == 0 else 0
            xor_equations.append((vars_key, rhs))
            for idx_list in pattern_map.values():
                consumed_indices.update(idx_list)

    remaining_clauses: CNF = [
        cl for idx, cl in enumerate(clauses) if idx not in consumed_indices
    ]
    return xor_equations, remaining_clauses


def solve_hybrid_parity(
    clauses: CNF,
    n_vars: int,
) -> Tuple[Optional[Assignment], Dict[str, object]]:
    """Prototype `CDCL(⊕)` solver combining GF(2) XOR extraction with CDCL fallback.

    Returns:
        `(assignment_or_None, telemetry_dict)`
    """
    xor_eqs, remaining_clauses = extract_xor_groups(clauses)
    stats: Dict[str, object] = {
        "xor_equations_found": len(xor_eqs),
        "remaining_clauses": len(remaining_clauses),
        "decided_by": "",
        "cdcl_stats": None,
    }

    if xor_eqs:
        xor_sol = solve_xor_gauss(xor_eqs, n_vars)
        if xor_sol is None:
            stats["decided_by"] = "gf2_gauss_unsat"
            return None, stats
        if not remaining_clauses:
            stats["decided_by"] = "gf2_gauss_sat"
            return xor_sol, stats

    sol, cdcl_stats = solve_cdcl(clauses, n_vars)
    stats["decided_by"] = "cdcl"
    stats["cdcl_stats"] = cdcl_stats
    return sol, stats
