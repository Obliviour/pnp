"""METHOD 1: All-Lines Brute-Force Matmul Solver — A_(m x 2n) @ B_(2n x 2^n) = C_(m x 2^n).

Demonstrates empirically why simultaneous parallel evaluation of all assignments
hits an O(2^n) RAM explosion wall around n > 20.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from pnp_lab.core.types import Assignment, CNF


def _build_and_multiply(clauses: CNF, n_vars: int) -> Tuple[np.ndarray, float]:
    """Construct A (m x 2n) and B (2n x 2^n) and compute C = A @ B."""
    n_clauses = len(clauses)
    n_lines = 1 << n_vars  # 2^n candidate assignments

    # Matrix A: (n_clauses, 2 * n_vars)
    # Columns 2*(v-1) and 2*(v-1)+1 represent +x_v and -x_v
    A = np.zeros((n_clauses, 2 * n_vars), dtype=np.float32)
    for row, clause in enumerate(clauses):
        for lit in clause:
            col = 2 * (abs(lit) - 1) + (0 if lit > 0 else 1)
            A[row, col] = 1.0

    # Matrix B: (2 * n_vars, 2^n) — every possible True/False line as a column
    all_states = np.arange(n_lines, dtype=np.uint32)
    B = np.empty((2 * n_vars, n_lines), dtype=np.float32)
    for v in range(n_vars):
        bits = ((all_states >> v) & 1).astype(np.float32)
        B[2 * v] = bits            # +x_v
        B[2 * v + 1] = 1.0 - bits  # -x_v

    # C = A @ B -> each cell counts how many literals in that clause are satisfied
    C = A @ B
    mem_mb = (A.nbytes + B.nbytes + C.nbytes) / (1024 ** 2)
    return C, mem_mb


def solve_matmul(clauses: CNF, n_vars: int) -> Tuple[Optional[Assignment], float]:
    """Solve k-SAT via dense matrix multiplication over all 2^n assignments.

    Returns:
        (assignment_or_None, peak_tensor_memory_mb)
    """
    if n_vars == 0:
        return ({} if len(clauses) == 0 else None), 0.0
    if len(clauses) == 0:
        return {v: False for v in range(1, n_vars + 1)}, 0.0

    C, mem_mb = _build_and_multiply(clauses, n_vars)

    # Cancel any column containing a 0; keep columns where every clause is >= 1
    valid_cols = np.where(np.all(C >= 0.5, axis=0))[0]
    if len(valid_cols) == 0:
        return None, mem_mb

    winner = int(valid_cols[0])
    assignment: Assignment = {v + 1: bool((winner >> v) & 1) for v in range(n_vars)}
    return assignment, mem_mb


def count_matmul(clauses: CNF, n_vars: int) -> Tuple[int, float]:
    """Exact #k-SAT model count via All-Lines Matmul (ground truth for small n)."""
    if len(clauses) == 0:
        return 1 << n_vars, 0.0
    C, mem_mb = _build_and_multiply(clauses, n_vars)
    count = int(np.sum(np.all(C >= 0.5, axis=0)))
    return count, mem_mb
