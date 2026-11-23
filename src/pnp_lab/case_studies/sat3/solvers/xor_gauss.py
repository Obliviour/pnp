"""Case Study 2 (P-Side Control): O(n^3) 3-XOR-SAT Solver via GF(2) Gaussian Elimination.

Demonstrates why replacing inclusive OR with XOR parity transforms an NP-Complete
problem into polynomial-time linear algebra over the finite field GF(2).
Uses Python big-int bitmasks for fast row XOR elimination.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from pnp_lab.core.types import Assignment

XorEquation = Tuple[Tuple[int, ...], int]


def solve_xor_gauss(equations: List[XorEquation], n_vars: int) -> Optional[Assignment]:
    """Solve a system of linear equations over GF(2) in polynomial time O(m * n^2 / word_size).

    Each equation is ((v1, v2, ...), rhs) with 1-indexed variables and rhs in {0, 1}.
    Returns a satisfying Assignment if consistent, or None if UNSAT.
    """
    # Represent each augmented row as a bitmask:
    # bit (v - 1) is coefficient of x_v; bit n_vars is the RHS parity bit.
    rows: List[int] = []
    rhs_bit = 1 << n_vars
    for vars_in_eq, rhs in equations:
        mask = rhs_bit if (rhs & 1) else 0
        for v in vars_in_eq:
            mask ^= 1 << (v - 1)
        rows.append(mask)

    pivot_row_for_col: List[int] = [-1] * n_vars
    r = 0
    m = len(rows)

    # Reduced Row Echelon Form (RREF) over GF(2)
    for col in range(n_vars):
        col_bit = 1 << col
        pivot = -1
        for i in range(r, m):
            if rows[i] & col_bit:
                pivot = i
                break
        if pivot == -1:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        pivot_mask = rows[r]
        for i in range(m):
            if i != r and (rows[i] & col_bit):
                rows[i] ^= pivot_mask
        pivot_row_for_col[col] = r
        r += 1
        if r == m:
            break

    # Check consistency: 0 = 1 row means UNSAT
    for i in range(r, m):
        if rows[i] == rhs_bit:
            return None

    # Free variables default to False (0); pivot variables read directly from RHS bit
    assignment: Assignment = {v: False for v in range(1, n_vars + 1)}
    for col in range(n_vars):
        pr = pivot_row_for_col[col]
        if pr != -1:
            assignment[col + 1] = bool(rows[pr] & rhs_bit)

    return assignment
