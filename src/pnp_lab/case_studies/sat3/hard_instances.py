"""Proof Complexity Hard Instances: Pigeonhole Principle (PHP_n) & Tseitin Parity Formulas.

Visual Mental Model ("The Resolution Wall"):
- Modern CDCL SAT solvers are mathematically equivalent to the *Resolution* proof system.
- Two classic UNSAT families expose provable exponential lower bounds for Resolution/CDCL:
  1. **Pigeonhole Principle (`PHP_n`)**: Placing `n + 1` pigeons into `n` holes is trivially
     impossible by counting, yet Haken (1985) proved every Resolution refutation requires
     exponential size 2^(Omega(n)).
  2. **Tseitin Formulas on 3-Regular Graphs**: Assign a mod-2 parity charge to every vertex so
     that the sum of charges is odd. Summing all vertex equations mod 2 gives `0 = 1` (each
     edge variable appears twice!), so GF(2) Gaussian elimination refutes it in O(n^3) time —
     yet Urquhart (1987) proved pure Resolution/CDCL requires 2^(Omega(n)) steps on expanders!
"""

from __future__ import annotations

import itertools
import random
from typing import Dict, List, Set, Tuple

from pnp_lab.core.types import CNF, Clause

XorEquation = Tuple[Tuple[int, ...], int]


def xor_equation_to_cnf(vars_in_eq: Tuple[int, ...], rhs: int) -> CNF:
    """Encode `XOR_{v in vars_in_eq} x_v = rhs (mod 2)` into exact canonical CNF clauses.

    For k distinct variables, emits 2^(k - 1) clauses of length k forbidding every truth
    assignment whose XOR parity disagrees with `rhs & 1`:
      - rhs == 1: forbidden assignments have an EVEN count of 1s -> EVEN count of negative literals.
      - rhs == 0: forbidden assignments have an ODD count of 1s  -> ODD count of negative literals.
    """
    if not vars_in_eq:
        return [()] if (rhs & 1) else []
    target_rhs = rhs & 1
    forbidden_parity = 1 - target_rhs
    clauses: CNF = []
    for bits in itertools.product((0, 1), repeat=len(vars_in_eq)):
        if (sum(bits) & 1) == forbidden_parity:
            clause: Clause = tuple(
                -v if bit == 1 else v for v, bit in zip(vars_in_eq, bits)
            )
            clauses.append(clause)
    return clauses


def generate_php(n_holes: int) -> Tuple[CNF, int]:
    """Generate the Pigeonhole Principle formula PHP_n (`n_holes + 1` pigeons into `n_holes` holes).

    Variable encoding (1-indexed):
        p(i, j) = i * n_holes + j + 1
        for pigeon i in 0..n_holes and hole j in 0..n_holes - 1.

    Clauses:
        1. At-least-one hole per pigeon (n_holes + 1 clauses of width n_holes).
        2. At-most-one pigeon per hole (n_holes * C(n_holes + 1, 2) binary clauses).

    Always UNSAT; provably exponential for Resolution / CDCL.
    Returns `(clauses, n_vars)`.
    """
    if n_holes < 1:
        raise ValueError("generate_php requires n_holes >= 1")

    n_pigeons = n_holes + 1
    n_vars = n_pigeons * n_holes

    def var_id(pigeon: int, hole: int) -> int:
        return pigeon * n_holes + hole + 1

    clauses: CNF = []
    # Every pigeon must occupy at least one hole
    for i in range(n_pigeons):
        clauses.append(tuple(var_id(i, j) for j in range(n_holes)))

    # No two distinct pigeons may share the same hole
    for j in range(n_holes):
        for i1 in range(n_pigeons):
            for i2 in range(i1 + 1, n_pigeons):
                clauses.append((-var_id(i1, j), -var_id(i2, j)))

    return clauses, n_vars


def generate_tseitin_cycle(
    n_vertices: int,
) -> Tuple[CNF, List[XorEquation], int]:
    """Generate an UNSAT Tseitin odd-charge parity formula on the cycle graph C_n.

    Each edge e_i = (i, (i + 1) mod n) corresponds to a 1-indexed Boolean variable x_{i+1}.
    Vertex 0 receives charge 1 and all other vertices receive charge 0, so the sum of charges
    is odd (1 mod 2) while each edge variable appears in exactly two vertex equations -> UNSAT.

    Returns:
        `(clauses, xor_equations, n_vars)`
    """
    if n_vertices < 3:
        raise ValueError("generate_tseitin_cycle requires n_vertices >= 3")

    n_vars = n_vertices
    equations: List[XorEquation] = []
    clauses: CNF = []

    for v in range(n_vertices):
        e_prev = ((v - 1) % n_vertices) + 1
        e_next = v + 1
        incident = tuple(sorted((e_prev, e_next)))
        charge = 1 if v == 0 else 0
        equations.append((incident, charge))
        clauses.extend(xor_equation_to_cnf(incident, charge))

    return clauses, equations, n_vars


def _build_connected_3regular_edges(
    n_vertices: int,
    rng: random.Random,
) -> List[Tuple[int, int]]:
    """Construct a connected simple 3-regular graph on even `n_vertices >= 6`.

    Starts with a random Hamiltonian cycle (guarantees connectivity and degree 2 everywhere)
    and adds a random perfect matching of non-cycle chords so every vertex reaches degree 3.
    """
    perm = list(range(n_vertices))
    rng.shuffle(perm)

    forbidden: Dict[int, Set[int]] = {v: {v} for v in range(n_vertices)}
    cycle_edges: List[Tuple[int, int]] = []
    for idx in range(n_vertices):
        u = perm[idx]
        v = perm[(idx + 1) % n_vertices]
        a, b = (u, v) if u < v else (v, u)
        cycle_edges.append((a, b))
        forbidden[u].add(v)
        forbidden[v].add(u)

    # Find a random perfect matching disjoint from `forbidden` via randomized backtracking.
    unmatched = list(range(n_vertices))
    rng.shuffle(unmatched)
    used = [False] * n_vertices
    chords: List[Tuple[int, int]] = []

    def backtrack(remaining: int) -> bool:
        if remaining == 0:
            return True
        # Pick the most constrained unmatched vertex to avoid dead ends cleanly
        u = -1
        best_deg = n_vertices + 1
        best_cands: List[int] = []
        for cand_u in unmatched:
            if used[cand_u]:
                continue
            cands = [
                v for v in unmatched if not used[v] and v not in forbidden[cand_u]
            ]
            if not cands:
                return False
            if len(cands) < best_deg:
                best_deg = len(cands)
                u = cand_u
                best_cands = cands
        rng.shuffle(best_cands)
        used[u] = True
        for v in best_cands:
            used[v] = True
            a, b = (u, v) if u < v else (v, u)
            chords.append((a, b))
            if backtrack(remaining - 2):
                return True
            chords.pop()
            used[v] = False
        used[u] = False
        return False

    ok = backtrack(n_vertices)
    if not ok:
        raise RuntimeError(f"Failed to construct 3-regular chord matching for n={n_vertices}")

    return sorted(cycle_edges + chords)


def generate_tseitin_3regular(
    n_vertices: int,
    seed: int = 42,
) -> Tuple[CNF, List[XorEquation], int]:
    """Generate an UNSAT Tseitin parity formula on a connected random 3-regular graph.

    Requires even `n_vertices >= 6`. Produces `3 * n_vertices // 2` edge variables and
    `n_vertices` 3-literal XOR equations (4 clauses each, `4 * n_vertices` CNF clauses total).
    Vertex charges are randomized subject to odd total parity, guaranteeing UNSAT:
      - Pure CDCL / Resolution suffers exponential blowup as `n_vertices` grows.
      - GF(2) Gaussian elimination (`solve_xor_gauss` / `solve_hybrid_parity`) refutes it in O(n^3).

    Returns:
        `(clauses, xor_equations, n_vars)`
    """
    if n_vertices < 6 or (n_vertices % 2) != 0:
        raise ValueError("generate_tseitin_3regular requires even n_vertices >= 6")

    rng = random.Random(seed)
    edges = _build_connected_3regular_edges(n_vertices, rng)
    n_vars = len(edges)  # 3 * n_vertices // 2

    incident_vars: List[List[int]] = [[] for _ in range(n_vertices)]
    for edge_idx, (u, v) in enumerate(edges, start=1):
        incident_vars[u].append(edge_idx)
        incident_vars[v].append(edge_idx)

    # Randomized vertex charges with guaranteed odd sum -> always UNSAT
    charges = [rng.randint(0, 1) for _ in range(n_vertices)]
    if (sum(charges) & 1) == 0:
        charges[0] ^= 1

    equations: List[XorEquation] = []
    clauses: CNF = []
    for v in range(n_vertices):
        vs = tuple(sorted(incident_vars[v]))
        rhs = charges[v]
        equations.append((vs, rhs))
        clauses.extend(xor_equation_to_cnf(vs, rhs))

    return clauses, equations, n_vars
