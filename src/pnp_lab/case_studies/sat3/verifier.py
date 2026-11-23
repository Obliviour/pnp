"""O(m) polynomial-time NP verifiers — the mandatory truth check for all solvers."""

from __future__ import annotations

from typing import Dict, List, Tuple

from pnp_lab.core.types import Assignment, CNF


def verify_solution(clauses: CNF, assignment: Assignment) -> bool:
    """The O(m) NP verifier for k-SAT: checks every clause has at least one True literal."""
    for clause in clauses:
        if not any(
            assignment[abs(lit)] if lit > 0 else not assignment[abs(lit)]
            for lit in clause
        ):
            return False
    return True


def verify_xor_solution(
    equations: List[Tuple[Tuple[int, ...], int]],
    assignment: Assignment,
) -> bool:
    """Verify a Boolean assignment against a system of XOR equations over GF(2)."""
    for vars_in_eq, rhs in equations:
        parity = 0
        for v in vars_in_eq:
            parity ^= 1 if assignment[v] else 0
        if parity != (rhs & 1):
            return False
    return True


def extract_coloring_from_sat(n_vertices: int, assignment: Assignment) -> Dict[int, int]:
    """Decode a 3-SAT assignment produced by `reduce_3coloring_to_3sat` into vertex colors."""
    coloring: Dict[int, int] = {}
    for v in range(n_vertices):
        colors = [c for c in range(3) if assignment[3 * v + c + 1]]
        if len(colors) != 1:
            raise ValueError(f"Vertex {v} has invalid color assignment: {colors}")
        coloring[v] = colors[0]
    return coloring


def verify_coloring(
    n_vertices: int,
    edges: List[Tuple[int, int]],
    coloring: Dict[int, int],
    k: int = 3,
) -> bool:
    """Verify a k-coloring certificate in O(|V| + |E|) time."""
    if len(coloring) != n_vertices:
        return False
    for v in range(n_vertices):
        if v not in coloring or not (0 <= coloring[v] < k):
            return False
    for u, v in edges:
        if coloring[u] == coloring[v]:
            return False
    return True
