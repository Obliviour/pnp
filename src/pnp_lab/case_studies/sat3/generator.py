"""Standardized generators for 3-SAT, 2-SAT, 3-XOR-SAT, and 3-Coloring -> 3-SAT reductions."""

from __future__ import annotations

import random
from typing import List, Tuple

from pnp_lab.core.types import CNF, Clause

Edge = Tuple[int, int]
XorEquation = Tuple[Tuple[int, ...], int]  # (1-indexed variable tuple, rhs parity in {0, 1})


def generate_random_3sat(n_vars: int, ratio: float = 4.26, seed: int = 42) -> CNF:
    """Generate a random 3-SAT formula.

    Positive int k = variable x_k is True; negative int -k = NOT x_k.
    At alpha = ratio ~= 4.26, random 3-SAT sits at its sharpest SAT/UNSAT phase transition.
    """
    if n_vars < 3:
        raise ValueError("generate_random_3sat requires n_vars >= 3")
    rng = random.Random(seed)
    n_clauses = int(round(n_vars * ratio))
    clauses: CNF = []
    for _ in range(n_clauses):
        vars_in_clause = rng.sample(range(1, n_vars + 1), 3)
        clause: Clause = tuple(v if rng.random() < 0.5 else -v for v in vars_in_clause)
        clauses.append(clause)
    return clauses


def generate_random_2sat(n_vars: int, ratio: float = 1.0, seed: int = 42) -> CNF:
    """Generate a random 2-SAT formula (phase transition near alpha = 1.0)."""
    if n_vars < 2:
        raise ValueError("generate_random_2sat requires n_vars >= 2")
    rng = random.Random(seed)
    n_clauses = int(round(n_vars * ratio))
    clauses: CNF = []
    for _ in range(n_clauses):
        vars_in_clause = rng.sample(range(1, n_vars + 1), 2)
        clause: Clause = tuple(v if rng.random() < 0.5 else -v for v in vars_in_clause)
        clauses.append(clause)
    return clauses


def generate_random_3xorsat(
    n_vars: int,
    ratio: float = 0.9,
    seed: int = 42,
    planted_sat: bool = False,
) -> List[XorEquation]:
    """Generate a random 3-XOR-SAT system over GF(2).

    Each equation is ((v1, v2, v3), rhs) meaning x_{v1} XOR x_{v2} XOR x_{v3} = rhs (mod 2).
    """
    if n_vars < 3:
        raise ValueError("generate_random_3xorsat requires n_vars >= 3")
    rng = random.Random(seed)
    n_eqs = int(round(n_vars * ratio))
    planted = {v: rng.randint(0, 1) for v in range(1, n_vars + 1)} if planted_sat else None
    equations: List[XorEquation] = []
    for _ in range(n_eqs):
        vs = tuple(sorted(rng.sample(range(1, n_vars + 1), 3)))
        if planted is not None:
            rhs = (planted[vs[0]] ^ planted[vs[1]] ^ planted[vs[2]]) & 1
        else:
            rhs = rng.randint(0, 1)
        equations.append((vs, rhs))
    return equations


def reduce_3coloring_to_3sat(n_vertices: int, edges: List[Edge]) -> Tuple[CNF, int]:
    """Polynomial-time Karp reduction: Graph 3-Coloring -> 3-SAT.

    For each vertex v in 0..n_vertices-1 and color c in {0, 1, 2}:
      variable id(v, c) = 3 * v + c + 1  (1-indexed)

    Clauses (all of width <= 3, padded to exact 3-SAT form):
      1. At least one color per vertex: (x_{v,0} OR x_{v,1} OR x_{v,2})
      2. At most one color per vertex:  (NOT x_{v,c1} OR NOT x_{v,c2}) for c1 < c2
      3. Adjacent vertices differ:      (NOT x_{u,c} OR NOT x_{v,c}) for each edge (u, v) and color c

    Returns:
        (clauses, total_vars)
    """
    if n_vertices < 1:
        raise ValueError("n_vertices must be >= 1")

    def var_id(v: int, c: int) -> int:
        return 3 * v + c + 1

    clauses: CNF = []
    for v in range(n_vertices):
        # At least one color
        clauses.append((var_id(v, 0), var_id(v, 1), var_id(v, 2)))
        # At most one color (2-literal clauses are valid <=3-CNF; pad duplicate lit for strict 3-CNF)
        for c1 in range(3):
            for c2 in range(c1 + 1, 3):
                clauses.append((-var_id(v, c1), -var_id(v, c2), -var_id(v, c2)))

    for u, v in edges:
        if u == v:
            # Self-loop makes graph uncolorable: add contradictory unit clauses
            clauses.append((var_id(u, 0), var_id(u, 0), var_id(u, 0)))
            clauses.append((-var_id(u, 0), -var_id(u, 0), -var_id(u, 0)))
            continue
        for c in range(3):
            clauses.append((-var_id(u, c), -var_id(v, c), -var_id(v, c)))

    return clauses, 3 * n_vertices


def generate_banded_3sat(
    n_vars: int,
    bandwidth: int = 8,
    ratio: float = 3.2,
    seed: int = 42,
) -> CNF:
    """Generate a structured 3-SAT formula where each clause stays inside a local variable window.

    Models hardware circuits, grids, and spatial constraints with bounded treewidth <= bandwidth,
    highlighting when Tensor-Network Contraction (#3-SAT) beats All-Lines Matmul by orders of magnitude.
    """
    if n_vars < 3 or bandwidth < 3:
        raise ValueError("generate_banded_3sat requires n_vars >= 3 and bandwidth >= 3")
    bw = min(bandwidth, n_vars)
    rng = random.Random(seed)
    n_clauses = int(round(n_vars * ratio))
    clauses: CNF = []
    for _ in range(n_clauses):
        start = rng.randint(1, n_vars - bw + 1)
        vars_in_clause = rng.sample(range(start, start + bw), 3)
        clause: Clause = tuple(v if rng.random() < 0.5 else -v for v in vars_in_clause)
        clauses.append(clause)
    return clauses
