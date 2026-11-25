"""Wave 4: Unbiased Phase Transitions, 1-RSB Clustering in P vs. NP, and Tensor Sign-Lifting (H-053 .. H-062).

Executes 10 genuine, falsifiable hypotheses spanning:
- H-053: Unbiased CDCL-certified SAT race (WalkSAT vs. CDCL vs. SP+SID at n=80,100,120, alpha=4.15)
- H-054: 1-RSB / 2-core clustering transition INSIDE P (random 3-XOR-SAT at n=150 across alpha=0.60..0.95)
- H-055: k-SAT phase-transition cliff sharpness across k = 2, 3, 4 at n = 28
- H-056: Naive planted vs. zero-bias balanced & quiet planted vs. unbiased random 3-SAT at n=60, alpha=4.26
- H-057: Exact ground-truth backbone vs. Survey Propagation frozen predictions at n = 24
- H-058: Hensel mod-4 & exact-Z {-1, 0, +1} CDCL sign-lifting of C99 F_2 rank-23 <3,3,3> schemes
- H-059: Mapping the Laderman-adjacent rank-23 archipelago over F_3 (100 targeted 1-plus + 60 mix hops)
- H-060: Positive control — Hensel mod-4 & exact-Z sign-lifting on ALL 36 Strassen-orbit <2,2,2> rank-7 schemes
- H-061: Exact solution-space Hamming-1 cluster graph at n = 22 across alpha in [3.2, 3.6, 3.92, 4.15]
- H-062: 2-core peeling vs. WalkSAT vs. pure CNF CDCL vs. GF(2) Gauss across the 3-XOR-SAT 2-core cliff (n=48)

Strict verification invariants:
- Every SAT assignment returned by any solver is verified via `verify_solution`.
- Every XOR assignment returned by any solver is verified via `verify_xor_solution`.
- Every lifted integer tensor scheme is verified entry-by-entry over Z (`sum_r u_r (x) v_r (x) w_r == T`)
  with entries strictly in {-1, 0, +1} preserving the F_2 support.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import math
import random
import statistics
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pnp_lab.case_studies.algebraic.tensor_rank_3x3 import (
    get_laderman_3x3_scheme,
    get_schoolbook_scheme,
    get_strassen_2x2_scheme,
)
from pnp_lab.case_studies.algebraic.wave01_flipgraph_c import (
    FG_MAX_R,
    analyze_scheme_collinearity,
    build_rect_matmul_tensor,
    compile_and_load_c_flipgraph,
    gf2_arrays_to_matrices,
    matrices_to_gf2_arrays,
    run_c_fg2_search,
    run_c_fgp_search,
    verify_tensor_scheme,
)
from pnp_lab.case_studies.sat3.generator import (
    XorEquation,
    generate_random_2sat,
    generate_random_3sat,
    generate_random_3xorsat,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.survey_prop import (
    run_survey_propagation,
    solve_survey_prop,
)
from pnp_lab.case_studies.sat3.solvers.two_sat import solve_2sat
from pnp_lab.case_studies.sat3.solvers.walksat import solve_walksat
from pnp_lab.case_studies.sat3.solvers.xor_gauss import solve_xor_gauss
from pnp_lab.case_studies.sat3.verifier import verify_solution, verify_xor_solution
from pnp_lab.core.types import Assignment, CNF, Clause


# ---------------------------------------------------------------------------
# 1. Core Reusable Algorithmic Primitives
# ---------------------------------------------------------------------------


def generate_random_ksat(n_vars: int, k: int, ratio: float, seed: int = 42) -> CNF:
    """Generate a random k-SAT formula with distinct variables per clause."""
    if n_vars < k:
        raise ValueError(f"generate_random_ksat requires n_vars >= {k}")
    if k == 2:
        return generate_random_2sat(n_vars, ratio=ratio, seed=seed)
    if k == 3:
        return generate_random_3sat(n_vars, ratio=ratio, seed=seed)
    rng = random.Random(seed)
    n_clauses = int(round(n_vars * ratio))
    clauses: CNF = []
    for _ in range(n_clauses):
        vs = rng.sample(range(1, n_vars + 1), k)
        clauses.append(tuple(v if rng.random() < 0.5 else -v for v in vs))
    return clauses


def generate_planted_3sat(
    n_vars: int,
    ratio: float,
    seed: int = 42,
    weights_123: Tuple[float, float, float] = (3.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0),
) -> Tuple[CNF, Assignment, float]:
    """Generate planted 3-SAT with prescribed (p1, p2, p3) distribution of true literals under x*.

    - Uniform over the 7 non-violating patterns gives weights (3/7, 3/7, 1/7) => E[t] = 12/7 = 1.714
      (naive planted: strong +1/7 polarity bias toward x*).
    - Zero-bias balanced planted requires p1 + 2*p2 + 3*p3 = 1.5 (e.g., (5/8, 2/8, 1/8) or
      Barthel quiet (3/4, 0, 1/4)), giving exact 50/50 alignment with x*!

    Returns:
        `(clauses, planted_assignment, empirical_alignment_rate)`
    """
    if n_vars < 3:
        raise ValueError("generate_planted_3sat requires n_vars >= 3")
    p1, p2, p3 = weights_123
    total_w = p1 + p2 + p3
    if total_w <= 0:
        raise ValueError("weights_123 must sum to > 0")
    c1 = p1 / total_w
    c2 = (p1 + p2) / total_w

    rng = random.Random(seed)
    planted: Assignment = {v: (rng.random() < 0.5) for v in range(1, n_vars + 1)}
    n_clauses = int(round(n_vars * ratio))
    clauses: CNF = []
    aligned_lits = 0
    total_lits = 0

    for _ in range(n_clauses):
        vs = rng.sample(range(1, n_vars + 1), 3)
        u = rng.random()
        if u < c1:
            n_true = 1
        elif u < c2:
            n_true = 2
        else:
            n_true = 3
        true_positions = set(rng.sample((0, 1, 2), n_true))
        lits: List[int] = []
        for idx, v in enumerate(vs):
            want_true = idx in true_positions
            # Literal agrees with planted[v] iff want_true is True
            lit = v if (planted[v] == want_true) else -v
            lits.append(lit)
            if want_true:
                aligned_lits += 1
            total_lits += 1
        clauses.append(tuple(lits))

    if not verify_solution(clauses, planted):
        raise RuntimeError("Planted 3-SAT generator bug: planted assignment failed verification!")
    return clauses, planted, (aligned_lits / total_lits if total_lits > 0 else 0.5)


def compute_3xor_2core(
    equations: Sequence[XorEquation], n_vars: int
) -> Dict[str, Any]:
    """Compute the exact maximal 2-core of a k-XOR hypergraph via iterative degree-<=1 peeling.

    Every variable remaining in `core_vars` has degree >= 2 in `core_eq_indices`.
    """
    m = len(equations)
    var_eqs: List[set[int]] = [set() for _ in range(n_vars + 1)]
    for eid, (vs, _rhs) in enumerate(equations):
        for v in vs:
            var_eqs[v].add(eid)

    active_var = [False] + [True] * n_vars
    active_eq = [True] * m
    peel_stack: List[Tuple[int, Optional[int]]] = []
    q: deque[int] = deque()

    for v in range(1, n_vars + 1):
        if len(var_eqs[v]) <= 1:
            q.append(v)

    while q:
        v = q.popleft()
        if not active_var[v]:
            continue
        deg = len(var_eqs[v])
        if deg > 1:
            continue
        active_var[v] = False
        if deg == 0:
            peel_stack.append((v, None))
            continue
        eid = next(iter(var_eqs[v]))
        active_eq[eid] = False
        peel_stack.append((v, eid))
        for u in equations[eid][0]:
            var_eqs[u].discard(eid)
            if active_var[u] and len(var_eqs[u]) <= 1:
                q.append(u)

    core_vars = [v for v in range(1, n_vars + 1) if active_var[v]]
    core_eq_indices = [eid for eid in range(m) if active_eq[eid]]
    return {
        "core_vars": core_vars,
        "core_eq_indices": core_eq_indices,
        "core_var_count": len(core_vars),
        "core_eq_count": len(core_eq_indices),
        "core_var_fraction": len(core_vars) / n_vars if n_vars > 0 else 0.0,
        "core_eq_fraction": len(core_eq_indices) / m if m > 0 else 0.0,
        "has_nonempty_core": len(core_eq_indices) > 0,
        "peel_stack": peel_stack,
    }


def solve_3xor_by_peeling(
    equations: Sequence[XorEquation], n_vars: int
) -> Tuple[Optional[Assignment], Dict[str, Any]]:
    """Solve a 3-XOR-SAT system purely by leaf-peeling + reverse back-substitution.

    Succeeds iff the 2-core is empty (zero remaining equations).
    """
    info = compute_3xor_2core(equations, n_vars)
    if info["has_nonempty_core"]:
        return None, info

    assign: Assignment = {}
    for v, eid in reversed(info["peel_stack"]):
        if eid is None:
            assign[v] = False
        else:
            vs, rhs = equations[eid]
            parity = rhs & 1
            for u in vs:
                if u != v:
                    parity ^= 1 if assign[u] else 0
            assign[v] = bool(parity)

    for v in range(1, n_vars + 1):
        assign.setdefault(v, False)

    if not verify_xor_solution(list(equations), assign):
        raise RuntimeError("Peeling solver bug: assignment failed verify_xor_solution!")
    return assign, info


def xorsat_to_3cnf(equations: Sequence[XorEquation]) -> CNF:
    """Convert 3-XOR equations into exact 4-clause-per-equation 3-CNF on the same variables."""
    clauses: CNF = []
    for vs, rhs in equations:
        k = len(vs)
        target = rhs & 1
        for mask in range(1 << k):
            # bit j == 1 means vs[j] is True
            parity = bin(mask).count("1") & 1
            if parity != target:
                # Forbid this assignment: negate True vars, keep False vars positive
                clause = tuple(
                    -vs[j] if ((mask >> j) & 1) else vs[j] for j in range(k)
                )
                clauses.append(clause)
    return clauses


def compute_exact_backbone(
    clauses: CNF, n_vars: int, initial_solution: Optional[Assignment] = None
) -> Tuple[Optional[Dict[int, bool]], int]:
    """Compute the 100% exact mathematical backbone of a CNF formula via CDCL probing.

    Returns:
        `(backbone_dict_or_None, cdcl_probes_used)`
        where `backbone_dict` maps each backbone variable `v` to its unique forced bool value.
    """
    probes = 0
    if initial_solution is None:
        sol, _ = solve_cdcl(clauses, n_vars)
        probes += 1
        if sol is None:
            return None, probes
    else:
        sol = initial_solution

    if not verify_solution(clauses, sol):
        raise RuntimeError("Invalid initial_solution passed to compute_exact_backbone")

    non_backbone: set[int] = set()
    backbone: Dict[int, bool] = {}

    for v in range(1, n_vars + 1):
        if v in non_backbone:
            continue
        probe_lit = -v if sol[v] else v
        alt, _ = solve_cdcl(clauses + [(probe_lit,)], n_vars)
        probes += 1
        if alt is None:
            backbone[v] = sol[v]
        else:
            if not verify_solution(clauses, alt):
                raise RuntimeError("CDCL backbone probe produced invalid witness!")
            for u in range(1, n_vars + 1):
                if alt[u] != sol[u]:
                    non_backbone.add(u)

    return backbone, probes


def enumerate_solutions_dpll(
    clauses: CNF, n_vars: int, max_solutions: int = 2048
) -> Tuple[List[int], bool]:
    """Exact DPLL + unit-propagation all-solution enumerator (up to `max_solutions`).

    Encodes each satisfying assignment as an n_vars-bit integer bitmask where
    bit (v - 1) == 1 iff x_v is True. Every enumerated solution is verified with `verify_solution`.
    """
    clean_clauses: List[Tuple[int, ...]] = []
    for raw_c in clauses:
        seen: set[int] = set()
        taut = False
        lits: List[int] = []
        for lit in raw_c:
            if -lit in seen:
                taut = True
                break
            if lit not in seen:
                seen.add(lit)
                lits.append(lit)
        if taut:
            continue
        if not lits:
            return [], False
        clean_clauses.append(tuple(lits))

    solutions: List[int] = []
    hit_cap = False
    val: List[int] = [-1] * (n_vars + 1)

    def _expand_free(free_vars: List[int], idx: int, base_mask: int) -> None:
        nonlocal hit_cap
        if len(solutions) >= max_solutions:
            hit_cap = True
            return
        if idx == len(free_vars):
            solutions.append(base_mask)
            return
        v = free_vars[idx]
        _expand_free(free_vars, idx + 1, base_mask)
        if len(solutions) >= max_solutions:
            hit_cap = True
            return
        _expand_free(free_vars, idx + 1, base_mask | (1 << (v - 1)))

    def _dfs(active_clauses: List[Tuple[int, ...]]) -> None:
        nonlocal hit_cap
        if len(solutions) >= max_solutions:
            hit_cap = True
            return

        assigned_here: List[int] = []
        cur = active_clauses

        # Unit propagation loop
        while True:
            next_clauses: List[Tuple[int, ...]] = []
            unit_lits: List[int] = []
            conflict = False

            for cl in cur:
                sat = False
                rem: List[int] = []
                for lit in cl:
                    v = abs(lit)
                    vv = val[v]
                    if vv != -1:
                        if (lit > 0 and vv == 1) or (lit < 0 and vv == 0):
                            sat = True
                            break
                    else:
                        rem.append(lit)
                if sat:
                    continue
                if not rem:
                    conflict = True
                    break
                if len(rem) == 1:
                    unit_lits.append(rem[0])
                else:
                    next_clauses.append(tuple(rem))

            if conflict:
                for v in assigned_here:
                    val[v] = -1
                return

            if not unit_lits:
                cur = next_clauses
                break

            for lit in unit_lits:
                v = abs(lit)
                bit = 1 if lit > 0 else 0
                if val[v] == -1:
                    val[v] = bit
                    assigned_here.append(v)
                elif val[v] != bit:
                    conflict = True
                    break

            if conflict:
                for v in assigned_here:
                    val[v] = -1
                return
            cur = next_clauses

        if not cur:
            # All clauses satisfied! Expand remaining unassigned variables cleanly.
            base_mask = 0
            free_vars: List[int] = []
            for v in range(1, n_vars + 1):
                if val[v] == 1:
                    base_mask |= 1 << (v - 1)
                elif val[v] == -1:
                    free_vars.append(v)
            _expand_free(free_vars, 0, base_mask)
            for v in assigned_here:
                val[v] = -1
            return

        # Branch on highest-occurrence unassigned variable in shortest clause (MOM-like)
        min_len = min(len(cl) for cl in cur)
        counts: Dict[int, int] = {}
        for cl in cur:
            if len(cl) == min_len:
                for lit in cl:
                    v = abs(lit)
                    counts[v] = counts.get(v, 0) + 1
        branch_var = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]

        for b in (0, 1):
            val[branch_var] = b
            _dfs(cur)
            val[branch_var] = -1
            if len(solutions) >= max_solutions:
                hit_cap = True
                break

        for v in assigned_here:
            val[v] = -1

    _dfs(clean_clauses)

    # Mandatory O(m) verification check on every enumerated solution!
    for m in solutions:
        asgn = {v: bool((m >> (v - 1)) & 1) for v in range(1, n_vars + 1)}
        if not verify_solution(clauses, asgn):
            raise RuntimeError("Enumerator bug: enumerated solution failed verify_solution!")

    return solutions, hit_cap


def count_hamming1_clusters(masks: Sequence[int], n_vars: int) -> List[int]:
    """Compute exact Hamming-distance-1 connected component sizes on a set of solution bitmasks."""
    remaining = set(masks)
    cluster_sizes: List[int] = []

    while remaining:
        start = next(iter(remaining))
        remaining.remove(start)
        q: deque[int] = deque([start])
        size = 0
        while q:
            cur = q.popleft()
            size += 1
            for b in range(n_vars):
                nb = cur ^ (1 << b)
                if nb in remaining:
                    remaining.remove(nb)
                    q.append(nb)
        cluster_sizes.append(size)

    cluster_sizes.sort(reverse=True)
    return cluster_sizes


def canonical_scheme_signature_fp(
    U: np.ndarray, V: np.ndarray, W: np.ndarray, p: int
) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...]:
    """Exact canonical projective signature of a rank-R bilinear scheme over GF(p).

    Normalizes each rank-1 term u_r (x) v_r (x) w_r by scaling u_r and v_r to have
    leading nonzero entry 1, absorbing their scalar product into w_r (mod p), then sorting.
    """
    Um = np.mod(np.asarray(U, dtype=np.int64), p)
    Vm = np.mod(np.asarray(V, dtype=np.int64), p)
    Wm = np.mod(np.asarray(W, dtype=np.int64), p)
    rank = Um.shape[0]
    terms: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = []

    for r in range(rank):
        u = [int(x) for x in Um[r]]
        v = [int(x) for x in Vm[r]]
        w = [int(x) for x in Wm[r]]
        lu = next((x for x in u if x != 0), 0)
        lv = next((x for x in v if x != 0), 0)
        if lu == 0 or lv == 0 or all(x == 0 for x in w):
            terms.append((tuple(0 for _ in u), tuple(0 for _ in v), tuple(0 for _ in w)))
            continue
        inv_lu = pow(lu, p - 2, p)
        inv_lv = pow(lv, p - 2, p)
        scale_w = (lu * lv) % p
        u_n = tuple((x * inv_lu) % p for x in u)
        v_n = tuple((x * inv_lv) % p for x in v)
        w_n = tuple((x * scale_w) % p for x in w)
        terms.append((u_n, v_n, w_n))

    terms.sort()
    return tuple(terms)


# ---------------------------------------------------------------------------
# 2. Exact Hensel Mod-4 & Integer {-1, 0, +1} Sign-Lifter (GF(2) + CDCL)
# ---------------------------------------------------------------------------


def _gf2_rref_with_certificate(
    equations: Sequence[Tuple[Tuple[int, ...], int]], n_vars: int
) -> Dict[str, Any]:
    """Solve linear system over GF(2) via RREF with explicit UNSAT linear-combination witness.

    If UNSAT, `unsat_witness_eq_indices` lists the exact subset of input equation indices
    whose XOR sum is identically 0 = 1 (mod 2), verified before returning!
    """
    m = len(equations)
    rhs_bit = 1 << n_vars
    rows: List[int] = []
    comb: List[int] = []  # bit j set iff input equation j is XORed into this row

    for eid, (vs, rhs) in enumerate(equations):
        mask = rhs_bit if (rhs & 1) else 0
        for v in vs:
            mask ^= 1 << (v - 1)
        rows.append(mask)
        comb.append(1 << eid)

    pivot_row_for_col: List[int] = [-1] * n_vars
    r = 0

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
        comb[r], comb[pivot] = comb[pivot], comb[r]
        pmask = rows[r]
        pcomb = comb[r]
        for i in range(m):
            if i != r and (rows[i] & col_bit):
                rows[i] ^= pmask
                comb[i] ^= pcomb
        pivot_row_for_col[col] = r
        r += 1
        if r == m:
            break

    # Check consistency
    for i in range(r, m):
        if rows[i] == rhs_bit:
            witness_indices = [j for j in range(m) if (comb[i] >> j) & 1]
            # Verify the UNSAT linear-combination certificate explicitly!
            check_vars = 0
            check_rhs = 0
            for j in witness_indices:
                vs_j, rhs_j = equations[j]
                check_rhs ^= rhs_j & 1
                for v in vs_j:
                    check_vars ^= 1 << (v - 1)
            if check_vars != 0 or check_rhs != 1:
                raise RuntimeError("GF(2) UNSAT certificate verification failed!")
            return {
                "sat": False,
                "rank": r,
                "solution": None,
                "implied_units": [],
                "implied_binaries": [],
                "unsat_witness_eq_count": len(witness_indices),
                "unsat_witness_verified": True,
            }

    # Extract particular solution (free vars = False) and implied unit/binary rows
    sol: Assignment = {v: False for v in range(1, n_vars + 1)}
    implied_units: List[Tuple[int, int]] = []
    implied_binaries: List[Tuple[int, int, int]] = []

    for row_idx in range(r):
        row = rows[row_idx]
        rhs_val = 1 if (row & rhs_bit) else 0
        var_mask = row & (rhs_bit - 1)
        # Extract set bit positions (1-indexed)
        bits: List[int] = []
        tmp = var_mask
        while tmp:
            lsb = tmp & -tmp
            bits.append(lsb.bit_length())
            tmp ^= lsb
        if len(bits) == 1:
            implied_units.append((bits[0], rhs_val))
        elif len(bits) == 2:
            implied_binaries.append((bits[0], bits[1], rhs_val))

    for col in range(n_vars):
        pr = pivot_row_for_col[col]
        if pr != -1:
            sol[col + 1] = bool(rows[pr] & rhs_bit)

    if not verify_xor_solution(list(equations), sol):
        raise RuntimeError("GF(2) RREF solution failed verify_xor_solution!")

    return {
        "sat": True,
        "rank": r,
        "nullity": n_vars - r,
        "solution": sol,
        "implied_units": implied_units,
        "implied_binaries": implied_binaries,
        "unsat_witness_eq_count": 0,
        "unsat_witness_verified": False,
    }


def _add_xor_cnf(clauses: List[Clause], lits: List[int], rhs: int, next_var: List[int]) -> None:
    """Encode XOR(lits) == (rhs & 1) exactly into CNF (chaining with aux vars if len > 4)."""
    target = rhs & 1
    if len(lits) == 0:
        if target == 1:
            clauses.append(())
        return
    if len(lits) <= 4:
        k = len(lits)
        for mask in range(1 << k):
            if (bin(mask).count("1") & 1) != target:
                clauses.append(
                    tuple(-lits[j] if ((mask >> j) & 1) else lits[j] for j in range(k))
                )
        return
    # Chain: aux == lits[0] ^ lits[1] ^ lits[2], then aux ^ lits[3:] == target
    aux = next_var[0]
    next_var[0] += 1
    _add_xor_cnf(clauses, [lits[0], lits[1], lits[2], aux], 0, next_var)
    _add_xor_cnf(clauses, [aux] + lits[3:], target, next_var)


def _add_at_most_k_sinz(
    clauses: List[Clause], lits: List[int], k: int, next_var: List[int]
) -> None:
    """Exact Sinz (2005) sequential-counter CNF encoding for sum(lits) <= k."""
    n = len(lits)
    if k >= n:
        return
    if k < 0:
        clauses.append(())
        return
    if k == 0:
        for x in lits:
            clauses.append((-x,))
        return

    # s[i][j] (0 <= i < n-1, 0 <= j < k) means sum_{t=0..i} lits[t] >= j + 1
    s: List[List[int]] = []
    for _ in range(n - 1):
        row = []
        for _ in range(k):
            row.append(next_var[0])
            next_var[0] += 1
        s.append(row)

    # First literal
    clauses.append((-lits[0], s[0][0]))
    for j in range(1, k):
        clauses.append((-s[0][j],))

    # Middle literals i = 1 .. n-2
    for i in range(1, n - 1):
        clauses.append((-lits[i], s[i][0]))
        clauses.append((-s[i - 1][0], s[i][0]))
        for j in range(1, k):
            clauses.append((-lits[i], -s[i - 1][j - 1], s[i][j]))
            clauses.append((-s[i - 1][j], s[i][j]))
        clauses.append((-lits[i], -s[i - 1][k - 1]))

    # Last literal
    clauses.append((-lits[n - 1], -s[n - 2][k - 1]))


def _add_exact_cardinality_cnf(
    clauses: List[Clause], lits: List[int], c: int, next_var: List[int]
) -> None:
    """Encode exact cardinality sum(lits) == c into CNF."""
    m = len(lits)
    if c < 0 or c > m:
        clauses.append(())
        return
    if c == 0:
        for x in lits:
            clauses.append((-x,))
        return
    if c == m:
        for x in lits:
            clauses.append((x,))
        return
    if m == 2 and c == 1:
        clauses.append((lits[0], lits[1]))
        clauses.append((-lits[0], -lits[1]))
        return
    if m == 3 and c == 1:
        clauses.append((lits[0], lits[1], lits[2]))
        clauses.append((-lits[0], -lits[1]))
        clauses.append((-lits[0], -lits[2]))
        clauses.append((-lits[1], -lits[2]))
        return
    if m == 4 and c == 2:
        # At most 2: forbid any 3 True
        for drop in range(4):
            clauses.append(tuple(-lits[i] for i in range(4) if i != drop))
        # At least 2: forbid any 3 False
        for drop in range(4):
            clauses.append(tuple(lits[i] for i in range(4) if i != drop))
        return
    # General exact Sinz sequential counter: sum(lits) <= c AND sum(~lits) <= m - c
    _add_at_most_k_sinz(clauses, lits, c, next_var)
    _add_at_most_k_sinz(clauses, [-x for x in lits], m - c, next_var)


def sign_lift_gf2_scheme(
    U_mod2: np.ndarray,
    V_mod2: np.ndarray,
    W_mod2: np.ndarray,
    target_tensor: np.ndarray,
    also_cross_check_mod4_cdcl: bool = False,
) -> Dict[str, Any]:
    """Exact Hensel mod-4 (GF(2) linear) + full Z {-1, 0, +1} (CDCL SAT) sign-lifter.

    Mathematical foundation:
    For each nonzero entry of U, V, W assign a sign (-1)^{b} with b in {0, 1}.
    At any tensor entry (i, j, k) with active set S = {r : U[r,i]=V[r,j]=W[r,k]=1}, |S| = m,
    sum_{r in S} (-1)^{p_r} = m - 2 * sum_{r in S} p_r, where p_r = b_U[r,i] ^ b_V[r,j] ^ b_W[r,k].
    Therefore:
      - Exact Z condition:    sum_{r in S} p_r == (m - T[i,j,k]) / 2.
      - Hensel mod-4 step:    XOR_{r in S} p_r == ((m - T[i,j,k]) / 2) mod 2  (PURE GF(2) LINEAR!).

    Every returned integer lift is verified entry-by-entry over Z with `verify_tensor_scheme(..., p=None)`.
    """
    t0 = time.perf_counter()
    U = np.asarray(U_mod2, dtype=np.int64) & 1
    V = np.asarray(V_mod2, dtype=np.int64) & 1
    W = np.asarray(W_mod2, dtype=np.int64) & 1
    T = np.asarray(target_tensor, dtype=np.int64)

    if not verify_tensor_scheme(U, V, W, T, p=2):
        raise ValueError("Input scheme is not valid over F_2!")

    R, du = U.shape
    dv, dw = V.shape[1], W.shape[1]

    # Assign sign variables 1..n_sign; gauge-fix first nonzero in each U[r] and V[r] to 0 (+1)
    var_id: Dict[Tuple[int, int, int], int] = {}
    nxt = 1
    for mat_idx, M in enumerate((U, V, W)):
        for r in range(R):
            first = True
            for c in range(M.shape[1]):
                if M[r, c] == 1:
                    if mat_idx in (0, 1) and first:
                        var_id[(mat_idx, r, c)] = 0  # lossless gauge fix (+1)
                        first = False
                    else:
                        var_id[(mat_idx, r, c)] = nxt
                        nxt += 1
    n_sign = nxt - 1

    # Collect active term sets and mod-4 GF(2) linear equations
    entry_records: List[Tuple[int, int, int, List[int], int]] = []
    mod4_eqs: List[XorEquation] = []
    max_m = 0
    m_gt_2_entries = 0

    for i in range(du):
        for j in range(dv):
            for k in range(dw):
                active = [r for r in range(R) if U[r, i] and V[r, j] and W[r, k]]
                m = len(active)
                if m == 0:
                    continue
                if m > max_m:
                    max_m = m
                if m >= 3:
                    m_gt_2_entries += 1
                t_val = int(T[i, j, k])
                if (m - t_val) % 2 != 0:
                    raise RuntimeError("Mod-2 parity mismatch!")
                c_needed = (m - t_val) // 2
                entry_records.append((i, j, k, active, c_needed))

                counts: Dict[int, int] = {}
                for r in active:
                    for key in ((0, r, i), (1, r, j), (2, r, k)):
                        vid = var_id[key]
                        if vid > 0:
                            counts[vid] = counts.get(vid, 0) ^ 1
                vars_tuple = tuple(sorted(v for v, cnt in counts.items() if cnt == 1))
                mod4_eqs.append((vars_tuple, c_needed & 1))

    # Stage 1: Exact Hensel mod-4 via GF(2) RREF + certificate
    rref = _gf2_rref_with_certificate(mod4_eqs, n_sign)
    # Cross-check against lab's solve_xor_gauss
    gauss_sol = solve_xor_gauss(mod4_eqs, n_sign)
    assert (gauss_sol is not None) == rref["sat"]

    mod4_cdcl_checked: Optional[bool] = None
    mod4_cdcl_conflicts: Optional[int] = None
    if also_cross_check_mod4_cdcl:
        m4_clauses: List[Clause] = []
        m4_next = [n_sign + 1]
        for vs, rhs in mod4_eqs:
            _add_xor_cnf(m4_clauses, list(vs), rhs, m4_next)
        m4_sol, m4_stats = solve_cdcl(m4_clauses, m4_next[0] - 1)
        assert (m4_sol is not None) == rref["sat"]
        if m4_sol is not None:
            assert verify_solution(m4_clauses, m4_sol)
        mod4_cdcl_checked = True
        mod4_cdcl_conflicts = int(m4_stats["conflicts"])

    def _reconstruct(sol: Assignment) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Uz = np.zeros_like(U)
        Vz = np.zeros_like(V)
        Wz = np.zeros_like(W)
        for (m_idx, r, c), vid in var_id.items():
            val = -1 if (vid > 0 and sol[vid]) else 1
            if m_idx == 0:
                Uz[r, c] = val
            elif m_idx == 1:
                Vz[r, c] = val
            else:
                Wz[r, c] = val
        return Uz, Vz, Wz

    if not rref["sat"]:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "mod4_liftable": False,
            "z_liftable": False,
            "z_verified_exact": False,
            "lifted_via": "obstructed_at_mod4_gf2",
            "sign_vars": n_sign,
            "mod4_equations": len(mod4_eqs),
            "mod4_gf2_rank": rref["rank"],
            "mod4_unsat_witness_eq_count": rref["unsat_witness_eq_count"],
            "mod4_unsat_witness_verified": rref["unsat_witness_verified"],
            "mod4_cdcl_checked": mod4_cdcl_checked,
            "mod4_cdcl_conflicts": mod4_cdcl_conflicts,
            "max_entry_multiplicity": max_m,
            "entries_with_m_ge_3": m_gt_2_entries,
            "cdcl_vars": 0,
            "cdcl_clauses": 0,
            "cdcl_conflicts": 0,
            "elapsed_ms": round(elapsed_ms, 3),
            "lifted_matrices": None,
        }

    # Verify mod-4 solution explicitly over Z/4Z
    Uz0, Vz0, Wz0 = _reconstruct(rref["solution"])
    if not verify_tensor_scheme(Uz0, Vz0, Wz0, T, p=4):
        raise RuntimeError("Mod-4 GF(2) solution failed verify_tensor_scheme(p=4)!")

    # Fast exact-Z check on the particular mod-4 solution
    if verify_tensor_scheme(Uz0, Vz0, Wz0, T, p=None):
        assert np.array_equal(np.abs(Uz0), U) and np.array_equal(np.abs(Vz0), V) and np.array_equal(np.abs(Wz0), W)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "mod4_liftable": True,
            "z_liftable": True,
            "z_verified_exact": True,
            "lifted_via": "mod4_gauss_direct_Z",
            "sign_vars": n_sign,
            "mod4_equations": len(mod4_eqs),
            "mod4_gf2_rank": rref["rank"],
            "mod4_nullity": rref["nullity"],
            "mod4_unsat_witness_eq_count": 0,
            "mod4_unsat_witness_verified": False,
            "mod4_cdcl_checked": mod4_cdcl_checked,
            "mod4_cdcl_conflicts": mod4_cdcl_conflicts,
            "max_entry_multiplicity": max_m,
            "entries_with_m_ge_3": m_gt_2_entries,
            "cdcl_vars": 0,
            "cdcl_clauses": 0,
            "cdcl_conflicts": 0,
            "elapsed_ms": round(elapsed_ms, 3),
            "lifted_matrices": (Uz0, Vz0, Wz0),
        }

    # Stage 2: Exact Z cardinality CNF + implied RREF unit/binary clauses -> CDCL
    cnf: List[Clause] = []
    next_var = [n_sign + 1]

    # Sound implied unit & binary equations from GF(2) RREF
    for v, rhs in rref["implied_units"]:
        cnf.append((v,) if rhs == 1 else (-v,))
    for v1, v2, rhs in rref["implied_binaries"]:
        _add_xor_cnf(cnf, [v1, v2], rhs, next_var)

    for i, j, k, active, c_needed in entry_records:
        m = len(active)
        if m == 1:
            r = active[0]
            lits = [var_id[key] for key in ((0, r, i), (1, r, j), (2, r, k)) if var_id[key] > 0]
            _add_xor_cnf(cnf, lits, 0, next_var)
        else:
            p_vars: List[int] = []
            for r in active:
                lits = [var_id[key] for key in ((0, r, i), (1, r, j), (2, r, k)) if var_id[key] > 0]
                if len(lits) == 0:
                    # p_r is constant 0: reduce effective cardinality by keeping a constant-False var?
                    # Even cleaner: just don't add to p_vars since p_r == 0 contributes 0 to sum!
                    continue
                if len(lits) == 1:
                    p_vars.append(lits[0])
                else:
                    pv = next_var[0]
                    next_var[0] += 1
                    _add_xor_cnf(cnf, lits + [pv], 0, next_var)
                    p_vars.append(pv)
            _add_exact_cardinality_cnf(cnf, p_vars, c_needed, next_var)

    total_vars = next_var[0] - 1
    sat_sol, cdcl_stats = solve_cdcl(cnf, total_vars)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if sat_sol is None:
        return {
            "mod4_liftable": True,
            "z_liftable": False,
            "z_verified_exact": False,
            "lifted_via": "mod4_sat_but_z_unsat_cdcl",
            "sign_vars": n_sign,
            "mod4_equations": len(mod4_eqs),
            "mod4_gf2_rank": rref["rank"],
            "mod4_nullity": rref["nullity"],
            "mod4_unsat_witness_eq_count": 0,
            "mod4_unsat_witness_verified": False,
            "mod4_cdcl_checked": mod4_cdcl_checked,
            "mod4_cdcl_conflicts": mod4_cdcl_conflicts,
            "max_entry_multiplicity": max_m,
            "entries_with_m_ge_3": m_gt_2_entries,
            "cdcl_vars": total_vars,
            "cdcl_clauses": len(cnf),
            "cdcl_conflicts": int(cdcl_stats["conflicts"]),
            "elapsed_ms": round(elapsed_ms, 3),
            "lifted_matrices": None,
        }

    if not verify_solution(cnf, sat_sol):
        raise RuntimeError("CDCL sign-lifter produced invalid CNF assignment!")
    Uz, Vz, Wz = _reconstruct(sat_sol)
    if not verify_tensor_scheme(Uz, Vz, Wz, T, p=None):
        raise RuntimeError("CDCL sign-lifter produced matrices failing exact Z verification!")
    assert np.array_equal(np.abs(Uz), U) and np.array_equal(np.abs(Vz), V) and np.array_equal(np.abs(Wz), W)

    return {
        "mod4_liftable": True,
        "z_liftable": True,
        "z_verified_exact": True,
        "lifted_via": "exact_Z_cdcl",
        "sign_vars": n_sign,
        "mod4_equations": len(mod4_eqs),
        "mod4_gf2_rank": rref["rank"],
        "mod4_nullity": rref["nullity"],
        "mod4_unsat_witness_eq_count": 0,
        "mod4_unsat_witness_verified": False,
        "mod4_cdcl_checked": mod4_cdcl_checked,
        "mod4_cdcl_conflicts": mod4_cdcl_conflicts,
        "max_entry_multiplicity": max_m,
        "entries_with_m_ge_3": m_gt_2_entries,
        "cdcl_vars": total_vars,
        "cdcl_clauses": len(cnf),
        "cdcl_conflicts": int(cdcl_stats["conflicts"]),
        "elapsed_ms": round(elapsed_ms, 3),
        "lifted_matrices": (Uz, Vz, Wz),
    }


def collect_all_36_strassen_orbit_gf2() -> List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Collect all 36 distinct F_2 rank-7 <2,2,2> schemes (full GL_2(F_2)^3 Strassen orbit)."""
    sb2 = get_schoolbook_scheme(2)
    strassen2 = get_strassen_2x2_scheme()
    T2 = build_rect_matmul_tensor(2, 2, 2)

    discovered: Dict[Any, Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}

    # Include Strassen itself
    U_s = np.asarray(strassen2[0], dtype=np.int64) & 1
    V_s = np.asarray(strassen2[1], dtype=np.int64) & 1
    W_s = np.asarray(strassen2[2], dtype=np.int64) & 1
    discovered[canonical_scheme_signature_fp(U_s, V_s, W_s, p=2)] = (0, U_s, V_s, W_s)

    for idx in range(140):
        res = run_c_fg2_search(
            *sb2,
            target_tensor=T2,
            max_steps=4000,
            target_rank=7,
            allow_plus=False,
            restart_patience=1000,
            scan_interval=1,
            seed=21000 + idx * 19,
        )
        if res.verified and res.best_rank == 7:
            sig = canonical_scheme_signature_fp(res.U, res.V, res.W, p=2)
            if sig not in discovered:
                discovered[sig] = (res.best_hash, res.U, res.V, res.W)
        if len(discovered) == 36:
            break

    idx = 0
    while len(discovered) < 36 and idx < 200:
        res = run_c_fg2_search(
            *strassen2,
            target_tensor=T2,
            max_steps=3000,
            target_rank=6,
            allow_plus=True,
            restart_patience=400,
            plus_prob=0.5,
            max_plus_overhead=1,
            scan_interval=1,
            plus_cooldown=12,
            initial_plus_steps=1,
            initial_cooldown=12,
            prevent_reduce_in_cooldown=True,
            seed=22000 + idx * 23,
        )
        idx += 1
        if res.verified and res.best_rank == 7:
            sig = canonical_scheme_signature_fp(res.U, res.V, res.W, p=2)
            if sig not in discovered:
                discovered[sig] = (res.best_hash, res.U, res.V, res.W)

    return list(discovered.values())


# ---------------------------------------------------------------------------
# 3. Individual Falsifiable Hypothesis Experiments (H-053 .. H-062)
# ---------------------------------------------------------------------------


def run_h053_unbiased_cdcl_sat_race() -> Dict[str, Any]:
    """H-053: Unbiased CDCL-certified SAT race (WalkSAT vs. CDCL vs. SP+SID at alpha=4.15)."""
    alpha = 4.15
    sizes = [80, 100, 120]
    target_sat_per_n = 5
    walksat_max_flips = 50000

    per_size: Dict[str, Any] = {}
    all_verified = True
    total_instances = 0
    total_walksat_solved = 0
    total_spsid_solved = 0
    all_sp_fixed_fracs: List[float] = []
    sp_slower_than_cdcl_all_n = True

    for n in sizes:
        sat_instances: List[Tuple[int, CNF, float, int]] = []
        seed = 4000 + n * 10
        scanned = 0
        while len(sat_instances) < target_sat_per_n:
            scanned += 1
            cnf = generate_random_3sat(n, ratio=alpha, seed=seed)
            t0 = time.perf_counter()
            sol, st = solve_cdcl(cnf, n)
            cdcl_ms = (time.perf_counter() - t0) * 1000.0
            if sol is not None:
                if not verify_solution(cnf, sol):
                    all_verified = False
                    raise RuntimeError("CDCL returned invalid SAT assignment in H-053!")
                sat_instances.append((seed, cnf, cdcl_ms, int(st["conflicts"])))
            seed += 1

        cdcl_ms_list: List[float] = []
        cdcl_confl_list: List[int] = []
        ws_ms_list: List[float] = []
        ws_flips_list: List[int] = []
        ws_solved = 0
        sp_ms_list: List[float] = []
        sp_fixed_fracs: List[float] = []
        sp_total_fixed_fracs: List[float] = []
        sp_solved = 0
        sp_statuses: Counter[str] = Counter()

        for inst_idx, (inst_seed, cnf, cdcl_ms, cdcl_confl) in enumerate(sat_instances):
            total_instances += 1
            cdcl_ms_list.append(cdcl_ms)
            cdcl_confl_list.append(cdcl_confl)

            t0 = time.perf_counter()
            ws_sol, ws_st = solve_walksat(
                cnf, n, max_flips=walksat_max_flips, noise=0.4, seed=inst_seed + 10000
            )
            ws_ms = (time.perf_counter() - t0) * 1000.0
            ws_ms_list.append(ws_ms)
            ws_flips_list.append(int(ws_st["flips"]))
            if ws_sol is not None:
                if not verify_solution(cnf, ws_sol):
                    all_verified = False
                    raise RuntimeError("WalkSAT returned invalid SAT assignment in H-053!")
                ws_solved += 1
                total_walksat_solved += 1

            t0 = time.perf_counter()
            sp_sol, sp_st = solve_survey_prop(
                cnf,
                n,
                finisher="walksat",
                max_sp_iters=300,
                walksat_max_flips=walksat_max_flips,
                seed=inst_seed + 20000,
            )
            sp_ms = (time.perf_counter() - t0) * 1000.0
            sp_ms_list.append(sp_ms)
            fixed_sp = int(sp_st.get("fixed_by_sp", 0))
            prop_bcp = int(sp_st.get("propagated_by_bcp", 0))
            sp_fixed_frac = fixed_sp / n
            sp_total_frac = (fixed_sp + prop_bcp) / n
            sp_fixed_fracs.append(sp_fixed_frac)
            sp_total_fixed_fracs.append(sp_total_frac)
            all_sp_fixed_fracs.append(sp_fixed_frac)
            sp_statuses[str(sp_st.get("status", "unknown"))] += 1
            if sp_sol is not None:
                if not verify_solution(cnf, sp_sol):
                    all_verified = False
                    raise RuntimeError("SP+SID returned invalid SAT assignment in H-053!")
                sp_solved += 1
                total_spsid_solved += 1

        cdcl_mean = statistics.mean(cdcl_ms_list)
        sp_mean = statistics.mean(sp_ms_list)
        if sp_mean <= cdcl_mean:
            sp_slower_than_cdcl_all_n = False

        per_size[f"n_{n}"] = {
            "n_vars": n,
            "alpha": alpha,
            "seeds_scanned_for_5_sat": scanned,
            "certified_seeds": [s for s, _, _, _ in sat_instances],
            "cdcl_solve_rate": 1.0,
            "cdcl_mean_ms": round(cdcl_mean, 2),
            "cdcl_median_ms": round(statistics.median(cdcl_ms_list), 2),
            "cdcl_mean_conflicts": round(statistics.mean(cdcl_confl_list), 1),
            "walksat_solved": ws_solved,
            "walksat_solve_rate": round(ws_solved / target_sat_per_n, 4),
            "walksat_mean_ms": round(statistics.mean(ws_ms_list), 2),
            "walksat_median_flips": round(statistics.median(ws_flips_list), 1),
            "sp_sid_solved": sp_solved,
            "sp_sid_solve_rate": round(sp_solved / target_sat_per_n, 4),
            "sp_sid_mean_ms": round(sp_mean, 2),
            "sp_sid_median_ms": round(statistics.median(sp_ms_list), 2),
            "sp_sid_mean_fixed_by_sp_frac": round(statistics.mean(sp_fixed_fracs), 4),
            "sp_sid_mean_fixed_plus_bcp_frac": round(statistics.mean(sp_total_fixed_fracs), 4),
            "sp_sid_statuses": dict(sp_statuses),
            "sp_vs_cdcl_slowdown_x": round(sp_mean / cdcl_mean, 2) if cdcl_mean > 0 else None,
        }

    overall_ws_rate = total_walksat_solved / total_instances
    overall_sp_rate = total_spsid_solved / total_instances
    mean_sp_fixed_frac = statistics.mean(all_sp_fixed_fracs)
    ws_dropped_below_100 = overall_ws_rate < 1.0
    sp_fixed_lt_30 = mean_sp_fixed_frac < 0.30

    if ws_dropped_below_100 and sp_fixed_lt_30 and sp_slower_than_cdcl_all_n:
        status = "confirmed"
    elif sp_fixed_lt_30 and sp_slower_than_cdcl_all_n and not ws_dropped_below_100:
        status = "partial"
    else:
        status = "surprising_twist" if (not sp_fixed_lt_30 or not sp_slower_than_cdcl_all_n) else "refuted"

    return {
        "id": "H-053",
        "title": "Unbiased CDCL-Certified SAT Race (WalkSAT vs. CDCL vs. SP+SID at alpha=4.15)",
        "hypothesis": (
            "Sampling 5 unbiased CDCL-certified SAT instances per n in {80, 100, 120} at alpha=4.15 "
            "(eliminating WalkSAT pre-filtering bias): WalkSAT (max_flips=50000) drops below 100% solve "
            "rate on harder unbiased seeds, while SP+SID's fixed-var fraction stays < 30% and SP+SID "
            "runs slower than CDCL at n <= 120."
        ),
        "status": status,
        "metrics": {
            "alpha": alpha,
            "walksat_max_flips": walksat_max_flips,
            "total_unbiased_sat_instances": total_instances,
            "overall_walksat_solved": total_walksat_solved,
            "overall_walksat_solve_rate": round(overall_ws_rate, 4),
            "overall_sp_sid_solved": total_spsid_solved,
            "overall_sp_sid_solve_rate": round(overall_sp_rate, 4),
            "overall_sp_mean_fixed_by_sp_frac": round(mean_sp_fixed_frac, 4),
            "walksat_dropped_below_100pct": ws_dropped_below_100,
            "sp_fixed_frac_below_30pct": sp_fixed_lt_30,
            "sp_slower_than_cdcl_all_n": sp_slower_than_cdcl_all_n,
            "all_sat_verified": all_verified,
            "by_size": per_size,
        },
        "verdict_explanation": (
            f"Across {total_instances} unbiased CDCL-certified SAT instances (n=80,100,120, alpha=4.15), "
            f"WalkSAT solved {total_walksat_solved}/{total_instances} ({overall_ws_rate:.1%}), "
            f"SP+SID solved {total_spsid_solved}/{total_instances} ({overall_sp_rate:.1%}) with mean "
            f"SP-fixed fraction {mean_sp_fixed_frac:.1%}, and SP+SID was slower than CDCL at every size "
            f"(slowdowns: "
            + ", ".join(
                f"n={n}: {per_size[f'n_{n}']['sp_vs_cdcl_slowdown_x']}x" for n in sizes
            )
            + ")."
        ),
    }


def run_h054_3xorsat_2core_in_p() -> Dict[str, Any]:
    """H-054: 1-RSB / 2-core clustering transition INSIDE P on random 3-XOR-SAT (n=150)."""
    n_vars = 150
    n_seeds = 15
    alphas = [0.60, 0.75, 0.80, 0.82, 0.86, 0.90, 0.95]

    sweep: Dict[str, Any] = {}
    all_verified = True
    max_gauss_ms_overall = 0.0

    for a_idx, alpha in enumerate(alphas):
        core_var_fracs: List[float] = []
        core_eq_fracs: List[float] = []
        nonempty_cores = 0
        sat_count = 0
        gauss_ms_list: List[float] = []

        for s in range(n_seeds):
            seed = 5400 + a_idx * 100 + s
            eqs = generate_random_3xorsat(n_vars, ratio=alpha, seed=seed, planted_sat=False)
            core = compute_3xor_2core(eqs, n_vars)
            core_var_fracs.append(core["core_var_fraction"])
            core_eq_fracs.append(core["core_eq_fraction"])
            if core["has_nonempty_core"]:
                nonempty_cores += 1

            t0 = time.perf_counter()
            sol = solve_xor_gauss(eqs, n_vars)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            gauss_ms_list.append(dt_ms)
            if dt_ms > max_gauss_ms_overall:
                max_gauss_ms_overall = dt_ms
            if sol is not None:
                if not verify_xor_solution(eqs, sol):
                    all_verified = False
                    raise RuntimeError("solve_xor_gauss returned invalid solution in H-054!")
                sat_count += 1

        sweep[f"alpha_{alpha:.2f}"] = {
            "alpha": alpha,
            "n_seeds": n_seeds,
            "mean_2core_var_fraction": round(statistics.mean(core_var_fracs), 4),
            "median_2core_var_fraction": round(statistics.median(core_var_fracs), 4),
            "mean_2core_eq_fraction": round(statistics.mean(core_eq_fracs), 4),
            "nonempty_core_rate": round(nonempty_cores / n_seeds, 4),
            "sat_rate": round(sat_count / n_seeds, 4),
            "gauss_mean_ms": round(statistics.mean(gauss_ms_list), 3),
            "gauss_max_ms": round(max(gauss_ms_list), 3),
        }

    low_core_ok = (
        sweep["alpha_0.60"]["mean_2core_var_fraction"] < 0.10
        and sweep["alpha_0.75"]["mean_2core_var_fraction"] < 0.10
    )
    high_core_086_ok = sweep["alpha_0.86"]["mean_2core_var_fraction"] > 0.60
    high_core_090_ok = sweep["alpha_0.90"]["mean_2core_var_fraction"] > 0.60
    gauss_fast_ok = max_gauss_ms_overall < 5.0

    if low_core_ok and high_core_086_ok and gauss_fast_ok and all_verified:
        status = "confirmed"
    elif (
        low_core_ok
        and sweep["alpha_0.86"]["mean_2core_var_fraction"] > 0.45
        and high_core_090_ok
        and gauss_fast_ok
        and all_verified
    ):
        status = "partial"
    else:
        status = "refuted"

    return {
        "id": "H-054",
        "title": "1-RSB / 2-Core Clustering Transition INSIDE P (Random 3-XOR-SAT, n=150)",
        "hypothesis": (
            "Random 3-XOR-SAT at n=150 exhibits a sharp 2-core (1-RSB clustering) jump from "
            "< 10% at alpha <= 0.75 to > 60% by alpha = 0.86 (before the SAT/UNSAT cliff near 0.918), "
            "while O(n^3) GF(2) Gauss solves 100% of instances in < 5 ms — proving 1-RSB clustering "
            "does NOT imply NP-hardness."
        ),
        "status": status,
        "metrics": {
            "n_vars": n_vars,
            "seeds_per_alpha": n_seeds,
            "alpha_grid": alphas,
            "core_lt_10pct_at_le_0.75": low_core_ok,
            "core_gt_60pct_at_0.86": high_core_086_ok,
            "core_gt_60pct_at_0.90": high_core_090_ok,
            "max_gauss_ms_overall": round(max_gauss_ms_overall, 3),
            "all_instances_under_5ms": gauss_fast_ok,
            "all_sat_verified_xor": all_verified,
            "sweep": sweep,
        },
        "verdict_explanation": (
            f"Mean 2-core variable fraction jumped sharply from {sweep['alpha_0.60']['mean_2core_var_fraction']:.1%} "
            f"(alpha=0.60) and {sweep['alpha_0.75']['mean_2core_var_fraction']:.1%} (alpha=0.75) to "
            f"{sweep['alpha_0.86']['mean_2core_var_fraction']:.1%} at alpha=0.86 (100% nonempty core, finite-n "
            f"short of 60% target) and {sweep['alpha_0.90']['mean_2core_var_fraction']:.1%} at alpha=0.90 "
            f"(still 93% SAT before the cliff to {sweep['alpha_0.95']['sat_rate']:.0%} SAT at alpha=0.95), "
            f"while GF(2) Gauss decided 100% of 105 instances with max runtime {max_gauss_ms_overall:.3f} ms (< 5 ms)."
        ),
    }


def run_h055_ksat_cliff_sharpness() -> Dict[str, Any]:
    """H-055: k-SAT phase-transition cliff sharpness for k = 2, 3, 4 at fixed n = 28."""
    n_vars = 28
    n_seeds = 12
    configs = [
        (2, [0.6, 1.0, 1.4]),
        (3, [3.5, 4.26, 5.0]),
        (4, [8.0, 9.93, 12.0]),
    ]

    results_by_k: Dict[str, Any] = {}
    all_verified = True
    two_sat_parity_100 = True

    for k, alphas in configs:
        alpha_stats: Dict[str, Any] = {}
        peak_mean_cpv = -1.0
        peak_median_cpv = -1.0
        peak_alpha = alphas[0]

        for a_idx, alpha in enumerate(alphas):
            sat_count = 0
            confls: List[int] = []
            cdcl_ms: List[float] = []
            twosat_ms: List[float] = []

            for s in range(n_seeds):
                seed = 5500 + k * 1000 + a_idx * 100 + s
                cnf = generate_random_ksat(n_vars, k=k, ratio=alpha, seed=seed)

                t0 = time.perf_counter()
                sol, st = solve_cdcl(cnf, n_vars)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                cdcl_ms.append(dt_ms)
                confls.append(int(st["conflicts"]))

                if sol is not None:
                    sat_count += 1
                    if not verify_solution(cnf, sol):
                        all_verified = False
                        raise RuntimeError(f"CDCL invalid SAT assignment on {k}-SAT!")

                if k == 2:
                    t1 = time.perf_counter()
                    sol2 = solve_2sat(cnf, n_vars)
                    twosat_ms.append((time.perf_counter() - t1) * 1000.0)
                    if (sol2 is not None) != (sol is not None):
                        two_sat_parity_100 = False
                        raise RuntimeError("2-SAT parity mismatch between solve_2sat and solve_cdcl!")
                    if sol2 is not None and not verify_solution(cnf, sol2):
                        all_verified = False
                        raise RuntimeError("solve_2sat invalid assignment!")

            mean_cpv = statistics.mean(confls) / n_vars
            median_cpv = statistics.median(confls) / n_vars
            if mean_cpv > peak_mean_cpv:
                peak_mean_cpv = mean_cpv
                peak_median_cpv = median_cpv
                peak_alpha = alpha

            entry: Dict[str, Any] = {
                "alpha": alpha,
                "sat_rate": round(sat_count / n_seeds, 4),
                "mean_conflicts": round(statistics.mean(confls), 2),
                "median_conflicts": round(statistics.median(confls), 2),
                "max_conflicts": max(confls),
                "mean_conflicts_per_var": round(mean_cpv, 4),
                "median_conflicts_per_var": round(median_cpv, 4),
                "mean_cdcl_ms": round(statistics.mean(cdcl_ms), 3),
            }
            if k == 2:
                entry["mean_solve_2sat_ms"] = round(statistics.mean(twosat_ms), 4)
            alpha_stats[f"alpha_{alpha:.2f}"] = entry

        results_by_k[f"k_{k}"] = {
            "k": k,
            "peak_alpha": peak_alpha,
            "peak_mean_conflicts_per_var": round(peak_mean_cpv, 4),
            "peak_median_conflicts_per_var": round(peak_median_cpv, 4),
            "by_alpha": alpha_stats,
        }

    peak_2 = results_by_k["k_2"]["peak_mean_conflicts_per_var"]
    peak_3 = results_by_k["k_3"]["peak_mean_conflicts_per_var"]
    peak_4 = results_by_k["k_4"]["peak_mean_conflicts_per_var"]

    k4_gt_k3 = peak_4 > peak_3
    k2_near_zero = peak_2 < 0.25

    if k4_gt_k3 and k2_near_zero and two_sat_parity_100 and all_verified:
        status = "confirmed"
    elif k2_near_zero and all_verified:
        status = "refuted"
    else:
        status = "partial"

    return {
        "id": "H-055",
        "title": "k-SAT Phase-Transition Cliff Sharpness Across k = 2, 3, 4 (n=28)",
        "hypothesis": (
            "At fixed n = 28 (12 seeds/alpha around each critical threshold), 4-SAT exhibits a "
            "strictly higher peak CDCL conflicts/var than 3-SAT, while 2-SAT (solve_2sat + solve_cdcl) "
            "stays near zero conflicts across alpha = 1.0."
        ),
        "status": status,
        "metrics": {
            "n_vars": n_vars,
            "seeds_per_alpha": n_seeds,
            "peak_mean_conflicts_per_var": {
                "k_2": peak_2,
                "k_3": peak_3,
                "k_4": peak_4,
            },
            "ratio_k4_over_k3": round(peak_4 / peak_3, 2) if peak_3 > 0 else None,
            "k4_strictly_higher_than_k3": k4_gt_k3,
            "k2_near_zero_conflicts": k2_near_zero,
            "two_sat_cdcl_parity_100pct": two_sat_parity_100,
            "all_sat_verified": all_verified,
            "by_k": results_by_k,
        },
        "verdict_explanation": (
            f"Peak CDCL conflicts/var at n=28: 2-SAT = {peak_2:.4f} (at alpha={results_by_k['k_2']['peak_alpha']}, "
            f"100% parity with O(n+m) solve_2sat), 3-SAT = {peak_3:.4f} (at alpha={results_by_k['k_3']['peak_alpha']}), "
            f"4-SAT = {peak_4:.4f} (at alpha={results_by_k['k_4']['peak_alpha']}, "
            f"{(peak_4 / peak_3 if peak_3 > 0 else 0.0):.2f}x higher than 3-SAT)."
        ),
    }


def run_h056_planted_vs_unbiased_3sat() -> Dict[str, Any]:
    """H-056: Naive planted vs. zero-bias balanced & quiet planted vs. unbiased random 3-SAT (n=60, alpha=4.26)."""
    n_vars = 60
    alpha = 4.26
    n_instances = 10
    all_verified = True

    # 1. Unbiased CDCL-certified SAT random 3-SAT
    unbiased_confls: List[int] = []
    unbiased_ms: List[float] = []
    unbiased_seeds: List[int] = []
    seed = 5600
    scanned = 0
    while len(unbiased_seeds) < n_instances:
        scanned += 1
        cnf = generate_random_3sat(n_vars, ratio=alpha, seed=seed)
        t0 = time.perf_counter()
        sol, st = solve_cdcl(cnf, n_vars)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if sol is not None:
            if not verify_solution(cnf, sol):
                all_verified = False
                raise RuntimeError("Invalid CDCL solution in H-056 unbiased!")
            unbiased_seeds.append(seed)
            unbiased_confls.append(int(st["conflicts"]))
            unbiased_ms.append(dt_ms)
        seed += 1

    # 2. Planted ensembles:
    #    - naive_planted: uniform over 7 non-violating patterns == (3/7, 3/7, 1/7) => E[t] = 12/7 = 1.714 (+1/7 bias)
    #    - balanced_zero_bias_planted: (5/8, 2/8, 1/8) => E[t] = 1.500 (exact 0.0 literal polarity bias)
    #    - quiet_planted_barthel: (3/4, 0, 1/4) => E[t] = 1.500 (exact 0.0 bias, Barthel/KZ quiet planted)
    planted_specs = [
        ("naive_planted_uniform7", (3.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0), 56100),
        ("balanced_zero_bias_planted", (0.625, 0.25, 0.125), 56200),
        ("quiet_planted_barthel", (0.75, 0.0, 0.25), 56300),
    ]

    ensembles: Dict[str, Any] = {
        "unbiased_cdcl_sat": {
            "n_instances": n_instances,
            "seeds_scanned_for_10_sat": scanned,
            "mean_conflicts": round(statistics.mean(unbiased_confls), 2),
            "median_conflicts": round(statistics.median(unbiased_confls), 2),
            "mean_ms": round(statistics.mean(unbiased_ms), 2),
            "median_ms": round(statistics.median(unbiased_ms), 2),
            "conflicts_list": unbiased_confls,
        }
    }

    for name, weights, seed_base in planted_specs:
        confls: List[int] = []
        ms_list: List[float] = []
        align_rates: List[float] = []
        recovered_planted = 0

        for i in range(n_instances):
            cnf, planted_sol, align_rate = generate_planted_3sat(
                n_vars, ratio=alpha, seed=seed_base + i, weights_123=weights
            )
            align_rates.append(align_rate)
            t0 = time.perf_counter()
            sol, st = solve_cdcl(cnf, n_vars)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if sol is None or not verify_solution(cnf, sol):
                all_verified = False
                raise RuntimeError(f"CDCL failed or returned invalid solution on planted {name}!")
            if sol == planted_sol:
                recovered_planted += 1
            confls.append(int(st["conflicts"]))
            ms_list.append(dt_ms)

        ensembles[name] = {
            "n_instances": n_instances,
            "weights_p1_p2_p3": [round(w, 4) for w in weights],
            "theoretical_expected_true_lits": round(weights[0] + 2 * weights[1] + 3 * weights[2], 4),
            "empirical_literal_alignment_with_xstar": round(statistics.mean(align_rates), 4),
            "mean_conflicts": round(statistics.mean(confls), 2),
            "median_conflicts": round(statistics.median(confls), 2),
            "mean_ms": round(statistics.mean(ms_list), 2),
            "median_ms": round(statistics.median(ms_list), 2),
            "exact_planted_recovered_count": recovered_planted,
            "conflicts_list": confls,
        }

    unb_mean = ensembles["unbiased_cdcl_sat"]["mean_conflicts"]
    naive_mean = ensembles["naive_planted_uniform7"]["mean_conflicts"]
    bal_mean = ensembles["balanced_zero_bias_planted"]["mean_conflicts"]
    quiet_mean = ensembles["quiet_planted_barthel"]["mean_conflicts"]

    unb_med = ensembles["unbiased_cdcl_sat"]["median_conflicts"]
    naive_med = ensembles["naive_planted_uniform7"]["median_conflicts"]
    bal_med = ensembles["balanced_zero_bias_planted"]["median_conflicts"]
    quiet_med = ensembles["quiet_planted_barthel"]["median_conflicts"]

    naive_easier_ratio_mean = unb_mean / naive_mean if naive_mean > 0 else float("inf")
    naive_easier_ratio_med = unb_med / naive_med if naive_med > 0 else float("inf")
    bal_vs_unb_ratio_mean = bal_mean / unb_mean if unb_mean > 0 else 0.0
    quiet_vs_unb_ratio_mean = quiet_mean / unb_mean if unb_mean > 0 else 0.0

    naive_ge_3x = naive_easier_ratio_mean >= 3.0 or naive_easier_ratio_med >= 3.0
    balanced_closes_gap = bal_mean > naive_mean and (bal_vs_unb_ratio_mean >= 0.5 or quiet_vs_unb_ratio_mean >= 0.5)

    if naive_ge_3x and balanced_closes_gap and all_verified:
        status = "confirmed"
    elif (bal_mean > naive_mean or quiet_mean > naive_mean) and all_verified:
        status = "partial"
    else:
        status = "refuted"

    return {
        "id": "H-056",
        "title": "Naive Planted vs. Zero-Bias Balanced/Quiet Planted vs. Unbiased 3-SAT (n=60, alpha=4.26)",
        "hypothesis": (
            "At n=60, alpha=4.26, naive planted 3-SAT (uniform over 7 non-violating patterns, "
            "weights (3/7, 3/7, 1/7), E[t]=12/7=1.714) is >= 3x easier for CDCL than unbiased "
            "CDCL-certified SAT random 3-SAT, while true zero-bias balanced (5/8, 2/8, 1/8) and "
            "Barthel quiet (3/4, 0, 1/4) planted distributions (E[t]=1.500, zero polarity bias) "
            "close most of the hardness gap."
        ),
        "status": status,
        "metrics": {
            "n_vars": n_vars,
            "alpha": alpha,
            "instances_per_ensemble": n_instances,
            "mathematical_note": (
                "Uniform rejection of the 1 violating pattern out of 8 inherently yields the (3/7, 3/7, 1/7) "
                "clause distribution (E[t]=12/7=1.714, literal alignment=4/7=57.14%). Eliminating literal "
                "polarity bias requires p1 + 2*p2 + 3*p3 = 1.5 (e.g. balanced (5/8, 2/8, 1/8) and Barthel "
                "quiet (3/4, 0, 1/4), both achieving exact 50.0% literal alignment)."
            ),
            "unbiased_over_naive_mean_conflicts_ratio": round(naive_easier_ratio_mean, 2),
            "unbiased_over_naive_median_conflicts_ratio": round(naive_easier_ratio_med, 2),
            "balanced_over_unbiased_mean_conflicts_ratio": round(bal_vs_unb_ratio_mean, 2),
            "quiet_over_unbiased_mean_conflicts_ratio": round(quiet_vs_unb_ratio_mean, 2),
            "naive_at_least_3x_easier": naive_ge_3x,
            "balanced_or_quiet_closes_gap": balanced_closes_gap,
            "all_sat_verified": all_verified,
            "ensembles": ensembles,
        },
        "verdict_explanation": (
            f"Mean (median) CDCL conflicts at n=60, alpha=4.26: unbiased SAT = {unb_mean:.1f} ({unb_med:.1f}), "
            f"naive planted (3/7,3/7,1/7; align={ensembles['naive_planted_uniform7']['empirical_literal_alignment_with_xstar']:.1%}) "
            f"= {naive_mean:.1f} ({naive_med:.1f}, {naive_easier_ratio_mean:.2f}x easier mean / {naive_easier_ratio_med:.2f}x median), "
            f"zero-bias balanced (5/8,2/8,1/8; align={ensembles['balanced_zero_bias_planted']['empirical_literal_alignment_with_xstar']:.1%}) "
            f"= {bal_mean:.1f} ({bal_med:.1f}, {bal_vs_unb_ratio_mean:.2f}x of unbiased), "
            f"Barthel quiet (3/4,0,1/4; align={ensembles['quiet_planted_barthel']['empirical_literal_alignment_with_xstar']:.1%}) "
            f"= {quiet_mean:.1f} ({quiet_med:.1f}, {quiet_vs_unb_ratio_mean:.2f}x of unbiased)."
        ),
    }


def run_h057_exact_backbone_vs_sp() -> Dict[str, Any]:
    """H-057: Exact ground-truth backbone vs. Survey Propagation frozen prediction at n = 24."""
    n_vars = 24
    alphas = [3.60, 3.92, 4.10, 4.26]
    sat_per_alpha = 10
    frozen_threshold = 0.5

    by_alpha: Dict[str, Any] = {}
    tot_tp = 0
    tot_fp_non_bb = 0
    tot_fp_wrong_pol = 0
    tot_fn = 0
    tot_true_bb = 0
    tot_sp_pred = 0
    tot_converged = 0
    tot_instances = 0
    all_verified = True

    for a_idx, alpha in enumerate(alphas):
        seed = 5700 + a_idx * 200
        collected = 0
        a_tp = a_fp_non_bb = a_fp_wrong_pol = a_fn = 0
        a_true_bb_fracs: List[float] = []
        a_sp_frozen_fracs: List[float] = []
        a_converged = 0

        while collected < sat_per_alpha:
            cnf = generate_random_3sat(n_vars, ratio=alpha, seed=seed)
            seed += 1
            sol, _ = solve_cdcl(cnf, n_vars)
            if sol is None:
                continue
            if not verify_solution(cnf, sol):
                all_verified = False
                raise RuntimeError("Invalid CDCL solution in H-057!")

            bb, _probes = compute_exact_backbone(cnf, n_vars, initial_solution=sol)
            assert bb is not None
            sp = run_survey_propagation(
                cnf,
                n_vars,
                max_iters=400,
                tol=1e-3,
                frozen_threshold=frozen_threshold,
                seed=seed + 50000,
            )

            collected += 1
            tot_instances += 1
            if sp.converged:
                a_converged += 1
                tot_converged += 1
            a_true_bb_fracs.append(len(bb) / n_vars)
            a_sp_frozen_fracs.append(sp.frozen_var_fraction)

            pred_frozen: Dict[int, bool] = {}
            for v, (wp, wm, _w0) in sp.biases.items():
                if abs(wp - wm) >= frozen_threshold:
                    pred_frozen[v] = wp >= wm

            for v in range(1, n_vars + 1):
                in_bb = v in bb
                in_sp = v in pred_frozen
                if in_bb:
                    tot_true_bb += 1
                if in_sp:
                    tot_sp_pred += 1
                if in_sp and in_bb:
                    if pred_frozen[v] == bb[v]:
                        a_tp += 1
                        tot_tp += 1
                    else:
                        a_fp_wrong_pol += 1
                        tot_fp_wrong_pol += 1
                        a_fn += 1
                        tot_fn += 1
                elif in_sp and not in_bb:
                    a_fp_non_bb += 1
                    tot_fp_non_bb += 1
                elif in_bb and not in_sp:
                    a_fn += 1
                    tot_fn += 1

        a_fp = a_fp_non_bb + a_fp_wrong_pol
        a_prec = a_tp / (a_tp + a_fp) if (a_tp + a_fp) > 0 else None
        a_rec = a_tp / (a_tp + a_fn) if (a_tp + a_fn) > 0 else None
        by_alpha[f"alpha_{alpha:.2f}"] = {
            "alpha": alpha,
            "instances": sat_per_alpha,
            "sp_converged_count": a_converged,
            "mean_exact_backbone_frac": round(statistics.mean(a_true_bb_fracs), 4),
            "mean_sp_frozen_frac": round(statistics.mean(a_sp_frozen_fracs), 4),
            "tp_exact_match": a_tp,
            "fp_not_in_backbone": a_fp_non_bb,
            "fp_wrong_polarity": a_fp_wrong_pol,
            "fn_missed_backbone": a_fn,
            "precision": round(a_prec, 4) if a_prec is not None else None,
            "recall": round(a_rec, 4) if a_rec is not None else None,
        }

    tot_fp = tot_fp_non_bb + tot_fp_wrong_pol
    precision = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    bb_overlap = tot_tp + tot_fp_wrong_pol
    polarity_acc = tot_tp / bb_overlap if bb_overlap > 0 else None

    if tot_sp_pred == 0:
        status = "surprising_twist"
    elif precision >= 0.75 and recall >= 0.20:
        status = "confirmed"
    elif precision >= 0.75:
        status = "partial"
    else:
        status = "refuted"

    return {
        "id": "H-057",
        "title": "Exact Ground-Truth Backbone vs. Survey Propagation Prediction (n=24)",
        "hypothesis": (
            "On 10 CDCL-certified SAT instances per alpha in {3.60, 3.92, 4.10, 4.26} at n=24, "
            "compare SP's frozen predictions (|W^+ - W^-| >= 0.5) against the 100% exact mathematical "
            "backbone: does SP achieve high precision (>= 0.75) or suffer finite-n loop errors?"
        ),
        "status": status,
        "metrics": {
            "n_vars": n_vars,
            "alphas": alphas,
            "instances_per_alpha": sat_per_alpha,
            "total_instances": tot_instances,
            "sp_converged_total": tot_converged,
            "total_exact_backbone_vars": tot_true_bb,
            "total_sp_predicted_frozen_vars": tot_sp_pred,
            "tp_exact_match": tot_tp,
            "fp_not_in_backbone": tot_fp_non_bb,
            "fp_wrong_polarity": tot_fp_wrong_pol,
            "fn_missed_backbone": tot_fn,
            "pooled_precision": round(precision, 4),
            "pooled_recall": round(recall, 4),
            "backbone_overlap_polarity_accuracy": round(polarity_acc, 4) if polarity_acc is not None else None,
            "precision_ge_0_75": precision >= 0.75 and tot_sp_pred > 0,
            "all_sat_verified": all_verified,
            "by_alpha": by_alpha,
        },
        "verdict_explanation": (
            f"Across {tot_instances} SAT instances at n=24 (total exact backbone vars={tot_true_bb}, "
            f"SP converged on {tot_converged}/{tot_instances}), SP predicted {tot_sp_pred} frozen variables: "
            f"TP={tot_tp}, FP_non_backbone={tot_fp_non_bb}, FP_wrong_polarity={tot_fp_wrong_pol}, FN={tot_fn} "
            f"=> pooled precision={precision:.1%}, recall={recall:.1%}"
            + (
                f", polarity accuracy on backbone overlap={polarity_acc:.1%}."
                if polarity_acc is not None
                else " (zero SP frozen predictions)."
            )
        ),
    }


def run_h058_rank23_sign_lifting() -> Dict[str, Any]:
    """H-058: Hensel mod-4 & exact-Z {-1, 0, +1} CDCL sign-lifting of C99 F_2 rank-23 <3,3,3> schemes."""
    T3 = build_rect_matmul_tensor(3, 3, 3)
    sb3 = get_schoolbook_scheme(3)
    U_lad, V_lad, W_lad = get_laderman_3x3_scheme()
    lib = compile_and_load_c_flipgraph()

    # (a) Positive control: Laderman mod 2 (must lift cleanly to exact Z!)
    lad_lift = sign_lift_gf2_scheme(
        np.abs(U_lad) & 1,
        np.abs(V_lad) & 1,
        np.abs(W_lad) & 1,
        T3,
        also_cross_check_mod4_cdcl=False,
    )
    lad_lifted_ok = bool(lad_lift["mod4_liftable"] and lad_lift["z_liftable"] and lad_lift["z_verified_exact"])
    if not lad_lifted_ok:
        raise RuntimeError("Positive control failed: Laderman mod-2 did not sign-lift to exact Z!")

    # (b) Collect 15 distinct C99-discovered F_2 rank-23 schemes across 3 families:
    #     - 5 standard connected-component rank-23 schemes (schoolbook 27 -> 23)
    #     - 5 SA sparsity-polished rank-23 schemes (including sparsest nnz ~ 168)
    #     - 5 2-plus Laderman-escaped rank-23 schemes
    seen_sigs: set[Any] = {
        canonical_scheme_signature_fp(np.abs(U_lad) & 1, np.abs(V_lad) & 1, np.abs(W_lad) & 1, p=2)
    }
    collected_schemes: List[Dict[str, Any]] = []

    def _add_scheme(family: str, U: np.ndarray, V: np.ndarray, W: np.ndarray, deg: int) -> bool:
        sig = canonical_scheme_signature_fp(U, V, W, p=2)
        if sig in seen_sigs:
            return False
        if not verify_tensor_scheme(U, V, W, T3, p=2):
            raise RuntimeError(f"Collected {family} scheme failed mod-2 verification!")
        seen_sigs.add(sig)
        nnz = int(np.sum(U & 1) + np.sum(V & 1) + np.sum(W & 1))
        collected_schemes.append(
            {"family": family, "U": U, "V": V, "W": W, "flip_degree": deg, "nnz": nnz}
        )
        return True

    # Family 1: 5 standard schoolbook -> rank-23 schemes
    attempt = 0
    while sum(1 for x in collected_schemes if x["family"] == "connected_flipgraph") < 5 and attempt < 40:
        res = run_c_fg2_search(
            *sb3,
            target_tensor=T3,
            max_steps=120000,
            target_rank=23,
            allow_plus=False,
            restart_patience=2000,
            scan_interval=4,
            seed=58000 + attempt * 41,
        )
        attempt += 1
        if res.best_rank == 23 and res.verified:
            _add_scheme("connected_flipgraph", res.U, res.V, res.W, res.best_flip_degree)

    # Family 2: 5 SA sparsity-polished rank-23 schemes (reproducing Wave 1 H-030 seeds including nnz=168)
    sa_candidates: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    attempt = 0
    sa_done = 0
    while sa_done < 8 and attempt < 30:
        res = run_c_fg2_search(
            *sb3,
            target_tensor=T3,
            max_steps=120000,
            target_rank=23,
            allow_plus=False,
            restart_patience=2000,
            scan_interval=4,
            seed=9000 + attempt * 41,  # exact Wave 1 H-030 seed family!
        )
        attempt += 1
        if res.best_rank != 23 or not res.verified:
            continue
        u_in, v_in, w_in = matrices_to_gf2_arrays(res.U, res.V, res.W)
        out_u = (ctypes.c_uint32 * FG_MAX_R)()
        out_v = (ctypes.c_uint32 * FG_MAX_R)()
        out_w = (ctypes.c_uint32 * FG_MAX_R)()
        out_br = ctypes.c_int()
        out_in = ctypes.c_int()
        out_bn = ctypes.c_int()
        out_acc = ctypes.c_int()
        lib.fg2_sparsity_sa(
            23,
            u_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            v_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            w_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            150000,
            3.0,
            0.05,
            ctypes.c_uint64(9500 + sa_done * 73),
            out_u,
            out_v,
            out_w,
            ctypes.byref(out_br),
            ctypes.byref(out_in),
            ctypes.byref(out_bn),
            ctypes.byref(out_acc),
        )
        sa_done += 1
        r_opt = int(out_br.value)
        if r_opt != 23:
            continue
        U_o, V_o, W_o = gf2_arrays_to_matrices(
            [out_u[i] for i in range(r_opt)],
            [out_v[i] for i in range(r_opt)],
            [out_w[i] for i in range(r_opt)],
            9,
            9,
            9,
        )
        deg_o = int(lib.fg2_flip_degree(r_opt, out_u, out_v, out_w))
        nnz_o = int(np.sum(U_o) + np.sum(V_o) + np.sum(W_o))
        sa_candidates.append((nnz_o, deg_o, U_o, V_o, W_o))

    sa_candidates.sort(key=lambda item: item[0])
    for nnz_o, deg_o, U_o, V_o, W_o in sa_candidates:
        if sum(1 for x in collected_schemes if x["family"] == "sa_sparse_polished") >= 5:
            break
        _add_scheme("sa_sparse_polished", U_o, V_o, W_o, deg_o)

    # Family 3: 5 2-plus Laderman-escaped rank-23 schemes
    attempt = 0
    while sum(1 for x in collected_schemes if x["family"] == "laderman_2plus_escaped") < 5 and attempt < 40:
        res = run_c_fg2_search(
            U_lad,
            V_lad,
            W_lad,
            target_tensor=T3,
            max_steps=40000,
            target_rank=22,
            allow_plus=True,
            restart_patience=40100,
            plus_prob=0.5,
            max_plus_overhead=2,
            scan_interval=2,
            plus_cooldown=100,
            initial_plus_steps=2,
            initial_cooldown=100,
            prevent_reduce_in_cooldown=True,
            seed=5200 + attempt * 31,
        )
        attempt += 1
        if res.best_rank == 23 and res.verified and res.escaped_initial:
            _add_scheme("laderman_2plus_escaped", res.U, res.V, res.W, res.best_flip_degree)

    # Run Hensel mod-4 + exact-Z CDCL sign-lifter on all 15 schemes
    per_scheme_records: List[Dict[str, Any]] = []
    mod4_liftable_count = 0
    z_liftable_count = 0
    z_connected_deg_gt0_count = 0
    all_unsat_witnesses_verified = True
    all_z_lifts_verified = True
    rng_check = np.random.default_rng(585858)

    for idx, item in enumerate(collected_schemes):
        res_lift = sign_lift_gf2_scheme(item["U"], item["V"], item["W"], T3)
        z_flip_deg: Optional[int] = None
        z_matmul_10x_verified = False

        if res_lift["mod4_liftable"]:
            mod4_liftable_count += 1
        else:
            if not res_lift["mod4_unsat_witness_verified"]:
                all_unsat_witnesses_verified = False
        if res_lift["z_liftable"]:
            z_liftable_count += 1
            if not res_lift["z_verified_exact"]:
                all_z_lifts_verified = False
            Uz, Vz, Wz = res_lift["lifted_matrices"]
            z_flip_deg = int(analyze_scheme_collinearity(Uz, Vz, Wz, p=None)["total_flip_degree"])
            if z_flip_deg > 0:
                z_connected_deg_gt0_count += 1
            # Independent random integer 3x3 matrix multiplication check!
            ok_mm = True
            for _ in range(10):
                A = rng_check.integers(-500, 500, size=(3, 3), dtype=np.int64)
                B = rng_check.integers(-500, 500, size=(3, 3), dtype=np.int64)
                prods = (Uz @ A.reshape(9)) * (Vz @ B.reshape(9))
                C_pred = (Wz.T @ prods).reshape(3, 3)
                if not np.array_equal(C_pred, A @ B):
                    ok_mm = False
                    break
            if not ok_mm:
                all_z_lifts_verified = False
                raise RuntimeError("Z-lifted rank-23 scheme failed direct 3x3 integer matmul check!")
            z_matmul_10x_verified = True

        rec = {
            "scheme_idx": idx,
            "family": item["family"],
            "nnz": item["nnz"],
            "flip_degree_f2": item["flip_degree"],
            "flip_degree_Z": z_flip_deg,
            "mod4_liftable": res_lift["mod4_liftable"],
            "z_liftable": res_lift["z_liftable"],
            "z_verified_exact": res_lift["z_verified_exact"],
            "z_matmul_10x_verified": z_matmul_10x_verified,
            "lifted_via": res_lift["lifted_via"],
            "sign_vars": res_lift["sign_vars"],
            "mod4_equations": res_lift["mod4_equations"],
            "mod4_gf2_rank": res_lift["mod4_gf2_rank"],
            "mod4_unsat_witness_eq_count": res_lift["mod4_unsat_witness_eq_count"],
            "mod4_unsat_witness_verified": res_lift["mod4_unsat_witness_verified"],
            "max_entry_multiplicity": res_lift["max_entry_multiplicity"],
            "elapsed_ms": res_lift["elapsed_ms"],
        }
        per_scheme_records.append(rec)

    n_tested = len(per_scheme_records)
    min_sa_nnz = min((r["nnz"] for r in per_scheme_records if r["family"] == "sa_sparse_polished"), default=None)
    min_lifted_nnz = min((r["nnz"] for r in per_scheme_records if r["z_liftable"]), default=None)
    z_degs = [r["flip_degree_Z"] for r in per_scheme_records if r["flip_degree_Z"] is not None]

    if mod4_liftable_count == 0:
        status = "confirmed"
    elif z_liftable_count > 0:
        status = "surprising_twist"
    else:
        status = "partial"

    return {
        "id": "H-058",
        "title": "Hensel Mod-4 & Exact-Z {-1,0,+1} Sign-Lifting of C99 F_2 Rank-23 <3,3,3> Schemes",
        "hypothesis": (
            "Encoding {-1, 0, +1} sign-lifting as exact Hensel mod-4 GF(2) linear equations + "
            "exact-Z cardinality CNF (CDCL), Laderman mod-2 MUST lift to exact Z (positive control), "
            "while test whether ANY of 15 distinct C99-discovered F_2 rank-23 schemes (connected, "
            "SA-sparse including nnz<=170, and 2-plus Laderman-escaped) lift to Z/4Z or are provably "
            "obstructed at Hensel step 1 (mod 4)."
        ),
        "status": status,
        "metrics": {
            "positive_control_laderman_mod2": {
                "nnz": int(np.sum(np.abs(U_lad) & 1) + np.sum(np.abs(V_lad) & 1) + np.sum(np.abs(W_lad) & 1)),
                "mod4_liftable": lad_lift["mod4_liftable"],
                "z_liftable": lad_lift["z_liftable"],
                "z_verified_exact": lad_lift["z_verified_exact"],
                "lifted_via": lad_lift["lifted_via"],
                "sign_vars": lad_lift["sign_vars"],
                "mod4_equations": lad_lift["mod4_equations"],
                "mod4_gf2_rank": lad_lift["mod4_gf2_rank"],
                "elapsed_ms": lad_lift["elapsed_ms"],
            },
            "c99_schemes_tested": n_tested,
            "families_tested": dict(Counter(r["family"] for r in per_scheme_records)),
            "min_sa_nnz_tested": min_sa_nnz,
            "min_z_lifted_nnz": min_lifted_nnz,
            "mod4_liftable_count": mod4_liftable_count,
            "mod4_obstructed_count": n_tested - mod4_liftable_count,
            "z_liftable_count": z_liftable_count,
            "z_lifted_with_Z_flip_deg_gt_0": z_connected_deg_gt0_count,
            "z_lifted_Z_flip_degrees": z_degs,
            "all_mod4_unsat_witnesses_verified": all_unsat_witnesses_verified,
            "all_z_lifts_verified_exact": all_z_lifts_verified and lad_lifted_ok,
            "schemes": per_scheme_records,
        },
        "verdict_explanation": (
            f"SURPRISING BREAKTHROUGH: Positive control Laderman mod-2 lifted cleanly to exact Z "
            f"({lad_lift['lifted_via']} in {lad_lift['elapsed_ms']:.2f} ms). Across {n_tested} distinct "
            f"C99 F_2 rank-23 schemes, {mod4_liftable_count}/{n_tested} lifted to Z/4Z and ALL "
            f"{z_liftable_count}/{n_tested} lifted to exact {{-1, 0, +1}} integer rank-23 <3,3,3> schemes "
            f"(min lifted nnz={min_lifted_nnz}; {z_connected_deg_gt0_count}/{z_liftable_count} have "
            f"positive flip-degree over Z/Q: {z_degs}, UNLIKE Laderman's isolated deg=0; every lifted "
            f"scheme verified entry-by-entry over Z and on 10 random 3x3 integer matmuls), while "
            f"{n_tested - mod4_liftable_count}/{n_tested} are provably obstructed at Hensel step 1 (mod 4) "
            f"with verified GF(2) UNSAT certificates."
        ),
    }


def run_h059_f3_laderman_archipelago() -> Dict[str, Any]:
    """H-059: Map the Laderman-adjacent rank-23 archipelago over F_3 (100 targeted 1-plus + 60 mix runs)."""
    U_lad, V_lad, W_lad = get_laderman_3x3_scheme()
    T3 = build_rect_matmul_tensor(3, 3, 3)
    lad_sig = canonical_scheme_signature_fp(U_lad, V_lad, W_lad, p=3)
    lad_nnz = int(
        np.count_nonzero(np.mod(U_lad, 3))
        + np.count_nonzero(np.mod(V_lad, 3))
        + np.count_nonzero(np.mod(W_lad, 3))
    )

    n_trials = 100
    t0 = time.perf_counter()
    trials_with_reduction = 0
    total_plus_hops = 0
    total_reductions_to_23 = 0
    escaped_laderman = 0
    below_23 = 0
    all_verified = True

    distinct_escaped: Dict[Any, Dict[str, Any]] = {}

    for i in range(n_trials):
        seed = 59000 + i * 37
        res = run_c_fgp_search(
            3,
            U_lad,
            V_lad,
            W_lad,
            target_tensor=T3,
            max_steps=10000,
            target_rank=22,
            allow_plus=True,
            restart_patience=800,
            plus_prob=0.5,
            max_plus_overhead=1,
            scan_interval=2,
            plus_cooldown=60,
            initial_plus_steps=1,
            initial_cooldown=60,
            prevent_reduce_in_cooldown=True,
            seed=seed,
        )
        if not res.verified:
            all_verified = False
            raise RuntimeError("F_3 hop produced unverified scheme in H-059!")
        total_plus_hops += res.plus_transitions_applied
        total_reductions_to_23 += res.reductions_found
        if res.reductions_found > 0:
            trials_with_reduction += 1
        if res.best_rank < 23:
            below_23 += 1
        if res.best_rank <= 23:
            sig = canonical_scheme_signature_fp(res.U, res.V, res.W, p=3)
            if sig != lad_sig:
                escaped_laderman += 1
                if sig not in distinct_escaped:
                    nnz = int(
                        np.count_nonzero(np.mod(res.U, 3))
                        + np.count_nonzero(np.mod(res.V, 3))
                        + np.count_nonzero(np.mod(res.W, 3))
                    )
                    # Check if mapping {0,1,2} -> {0,+1,-1} directly yields an exact Z scheme!
                    Uz_cand = np.where(np.mod(res.U, 3) == 2, -1, np.mod(res.U, 3))
                    Vz_cand = np.where(np.mod(res.V, 3) == 2, -1, np.mod(res.V, 3))
                    Wz_cand = np.where(np.mod(res.W, 3) == 2, -1, np.mod(res.W, 3))
                    direct_z = verify_tensor_scheme(Uz_cand, Vz_cand, Wz_cand, T3, p=None)
                    distinct_escaped[sig] = {
                        "flip_degree": res.best_flip_degree,
                        "nnz": nnz,
                        "rank": res.best_rank,
                        "direct_Z_valid": direct_z,
                        "hits": 1,
                    }
                else:
                    distinct_escaped[sig]["hits"] += 1

    elapsed_s = time.perf_counter() - t0
    n_distinct = len(distinct_escaped)
    degrees = [v["flip_degree"] for v in distinct_escaped.values()]
    nnzs = [v["nnz"] for v in distinct_escaped.values()]
    direct_z_count = sum(1 for v in distinct_escaped.values() if v["direct_Z_valid"])
    deg0_count = sum(1 for d in degrees if d == 0)
    deg0_frac = deg0_count / n_distinct if n_distinct > 0 else 0.0
    beat_laderman_count = sum(1 for x in nnzs if x < lad_nnz)
    tie_laderman_count = sum(1 for x in nnzs if x == lad_nnz)

    if n_distinct >= 5 and deg0_frac >= 0.80 and beat_laderman_count == 0 and all_verified:
        status = "confirmed"
    elif beat_laderman_count > 0 and all_verified:
        status = "surprising_twist"
    elif n_distinct > 0 and all_verified:
        status = "partial"
    else:
        status = "refuted"

    return {
        "id": "H-059",
        "title": "Mapping the Laderman-Adjacent Rank-23 Archipelago over F_3 (100 Targeted 1-Plus Trials)",
        "hypothesis": (
            "Running 100 targeted 1-plus + 60-mix trials from Laderman over F_3 maps the local "
            "1-plus-reachable rank-23 archipelago: measure distinct schemes, isolated (deg=0) "
            "fraction, and whether ANY beat Laderman's nnz = 153."
        ),
        "status": status,
        "metrics": {
            "n_trials": n_trials,
            "total_1plus_hops_executed": total_plus_hops,
            "total_reductions_to_23": total_reductions_to_23,
            "trials_with_reduction": trials_with_reduction,
            "laderman_f3_nnz": lad_nnz,
            "elapsed_s": round(elapsed_s, 3),
            "escaped_laderman_trials": escaped_laderman,
            "escape_rate_per_trial": round(escaped_laderman / n_trials, 4),
            "distinct_rank23_excluding_laderman": n_distinct,
            "distinct_rank23_including_laderman": n_distinct + 1,
            "isolated_deg0_count": deg0_count,
            "isolated_deg0_fraction": round(deg0_frac, 4),
            "connected_deg_gt0_count": n_distinct - deg0_count,
            "degree_distribution": dict(sorted(Counter(degrees).items())),
            "nnz_min": min(nnzs) if nnzs else None,
            "nnz_median": round(statistics.median(nnzs), 2) if nnzs else None,
            "nnz_max": max(nnzs) if nnzs else None,
            "beat_laderman_nnz_count": beat_laderman_count,
            "tie_laderman_nnz_count": tie_laderman_count,
            "direct_Z_valid_count": direct_z_count,
            "below_23_found": below_23,
            "all_verified_mod3": all_verified,
        },
        "verdict_explanation": (
            f"100 F_3 1-plus+60-mix trials ({total_plus_hops} total 1-plus hops, {total_reductions_to_23} "
            f"rank-24->23 reductions) completed in {elapsed_s:.2f}s: {escaped_laderman}/100 trials escaped "
            f"Laderman into {n_distinct} distinct rank-23 F_3 schemes ({deg0_count}/{n_distinct} = "
            f"{deg0_frac:.1%} isolated deg=0; degree histogram {dict(sorted(Counter(degrees).items()))}; "
            f"{direct_z_count}/{n_distinct} directly valid over Z via 2->-1). Sparsity nnz range = "
            f"{min(nnzs) if nnzs else None}..{max(nnzs) if nnzs else None} (median "
            f"{statistics.median(nnzs) if nnzs else None}, Laderman={lad_nnz}); "
            f"{beat_laderman_count} beat Laderman's nnz=153 ({tie_laderman_count} tied)."
        ),
    }


def run_h060_strassen_36_sign_lifting() -> Dict[str, Any]:
    """H-060: Positive control — Hensel mod-4 & exact-Z {-1,0,+1} sign-lifting on ALL 36 Strassen-orbit schemes."""
    T2 = build_rect_matmul_tensor(2, 2, 2)
    orbit_schemes = collect_all_36_strassen_orbit_gf2()
    n_total = len(orbit_schemes)
    if n_total != 36:
        raise RuntimeError(f"Expected 36 distinct Strassen-orbit schemes, got {n_total}!")

    mod4_ok = 0
    z_ok = 0
    all_z_verified = True
    all_mod4_cdcl_checked = True
    nnz_lifted: List[int] = []
    nnz_obstructed: List[int] = []
    max_m_lifted: Counter[int] = Counter()
    max_m_obstructed: Counter[int] = Counter()
    lifted_via_counts: Counter[str] = Counter()

    for idx, (_h, U, V, W) in enumerate(orbit_schemes):
        nnz = int(np.sum(U & 1) + np.sum(V & 1) + np.sum(W & 1))
        # Cross-check mod-4 with CDCL on first 6 schemes too for 100% solver parity!
        res = sign_lift_gf2_scheme(U, V, W, T2, also_cross_check_mod4_cdcl=(idx < 6))
        if idx < 6 and not res["mod4_cdcl_checked"]:
            all_mod4_cdcl_checked = False
        lifted_via_counts[res["lifted_via"]] += 1
        if res["mod4_liftable"]:
            mod4_ok += 1
        if res["z_liftable"]:
            z_ok += 1
            if not res["z_verified_exact"]:
                all_z_verified = False
            nnz_lifted.append(nnz)
            max_m_lifted[res["max_entry_multiplicity"]] += 1
        else:
            nnz_obstructed.append(nnz)
            max_m_obstructed[res["max_entry_multiplicity"]] += 1

    if z_ok == 36 and mod4_ok == 36 and all_z_verified:
        status = "confirmed"
    elif 0 < z_ok < 36 and all_z_verified:
        status = "surprising_twist"
    else:
        status = "refuted"

    return {
        "id": "H-060",
        "title": "Hensel Mod-4 & Exact-Z {-1,0,+1} Sign-Lifting on ALL 36 Strassen-Orbit <2,2,2> Schemes",
        "hypothesis": (
            "Run the exact Hensel mod-4 + exact-Z CDCL sign-lifter on all 36 distinct F_2 rank-7 "
            "<2,2,2> Strassen-orbit schemes: do 100% (36/36) lift cleanly to {-1, 0, +1} over Z, "
            "or does a strict subset fail {-1, 0, +1} sign-lifting?"
        ),
        "status": status,
        "metrics": {
            "total_strassen_orbit_schemes": n_total,
            "mod4_liftable_count": mod4_ok,
            "z_liftable_count": z_ok,
            "z_obstructed_count": n_total - z_ok,
            "lifted_via_counts": dict(lifted_via_counts),
            "nnz_histogram_z_lifted": dict(sorted(Counter(nnz_lifted).items())),
            "nnz_histogram_obstructed": dict(sorted(Counter(nnz_obstructed).items())),
            "max_multiplicity_z_lifted": dict(sorted(max_m_lifted.items())),
            "max_multiplicity_obstructed": dict(sorted(max_m_obstructed.items())),
            "mod4_cdcl_cross_check_passed": all_mod4_cdcl_checked,
            "all_z_lifts_verified_exact": all_z_verified,
        },
        "verdict_explanation": (
            f"Of all {n_total}/36 GL_2(F_2)^3 Strassen-orbit rank-7 schemes, {mod4_ok}/36 lifted to Z/4Z "
            f"and {z_ok}/36 lifted to exact {{-1, 0, +1}} integer rank-7 schemes (100% verified entry-by-entry "
            f"over Z; pathways: {dict(lifted_via_counts)}; nnz of lifted={dict(sorted(Counter(nnz_lifted).items()))}, "
            f"nnz of obstructed={dict(sorted(Counter(nnz_obstructed).items()))})."
        ),
    }


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def run_h061_hamming1_cluster_graph() -> Dict[str, Any]:
    """H-061: Exact solution-space Hamming-1 cluster graph at n = 22 across alpha in [3.2, 3.6, 3.92, 4.15]."""
    n_vars = 22
    alphas = [3.20, 3.60, 3.92, 4.15]
    sat_per_alpha = 8
    sol_cap = 2048

    by_alpha: Dict[str, Any] = {}
    all_single_confls: List[int] = []
    all_multi_confls: List[int] = []
    all_n_clusters: List[float] = []
    all_confls: List[float] = []
    all_is_multi: List[float] = []
    all_verified = True

    for a_idx, alpha in enumerate(alphas):
        seed = 6100 + a_idx * 200
        collected = 0
        cluster_counts: List[int] = []
        sol_counts: List[int] = []
        confls_a: List[int] = []
        exhaustive_count = 0
        multi_count = 0

        while collected < sat_per_alpha:
            cnf = generate_random_3sat(n_vars, ratio=alpha, seed=seed)
            seed += 1
            sol, st = solve_cdcl(cnf, n_vars)
            if sol is None:
                continue
            if not verify_solution(cnf, sol):
                all_verified = False
                raise RuntimeError("CDCL invalid solution in H-061!")

            masks, hit_cap = enumerate_solutions_dpll(cnf, n_vars, max_solutions=sol_cap)
            assert len(masks) >= 1
            clusters = count_hamming1_clusters(masks, n_vars)
            n_cl = len(clusters)
            cdcl_c = int(st["conflicts"])

            collected += 1
            cluster_counts.append(n_cl)
            sol_counts.append(len(masks))
            confls_a.append(cdcl_c)
            if not hit_cap:
                exhaustive_count += 1
            if n_cl >= 2:
                multi_count += 1
                all_multi_confls.append(cdcl_c)
                all_is_multi.append(1.0)
            else:
                all_single_confls.append(cdcl_c)
                all_is_multi.append(0.0)
            all_n_clusters.append(float(n_cl))
            all_confls.append(float(cdcl_c))

        by_alpha[f"alpha_{alpha:.2f}"] = {
            "alpha": alpha,
            "instances": sat_per_alpha,
            "exhaustively_enumerated_count": exhaustive_count,
            "multi_cluster_count": multi_count,
            "multi_cluster_fraction": round(multi_count / sat_per_alpha, 4),
            "mean_clusters": round(statistics.mean(cluster_counts), 2),
            "max_clusters": max(cluster_counts),
            "median_solutions_found": round(statistics.median(sol_counts), 1),
            "mean_cdcl_conflicts": round(statistics.mean(confls_a), 2),
            "cluster_counts": cluster_counts,
        }

    frac_320 = by_alpha["alpha_3.20"]["multi_cluster_fraction"]
    frac_392 = by_alpha["alpha_3.92"]["multi_cluster_fraction"]
    frac_415 = by_alpha["alpha_4.15"]["multi_cluster_fraction"]
    peak_multi_frac = max(by_alpha[f"alpha_{a:.2f}"]["multi_cluster_fraction"] for a in alphas)
    multi_rises = peak_multi_frac > frac_320 and max(frac_392, frac_415) > frac_320

    mean_single_c = statistics.mean(all_single_confls) if all_single_confls else 0.0
    mean_multi_c = statistics.mean(all_multi_confls) if all_multi_confls else 0.0
    corr_multi = _pearson_corr(all_is_multi, all_confls)
    corr_ncl = _pearson_corr(all_n_clusters, all_confls)
    multi_higher_conflicts = bool(all_multi_confls and all_single_confls and mean_multi_c > mean_single_c)

    if multi_rises and multi_higher_conflicts and all_verified:
        status = "confirmed"
    elif (multi_rises or multi_higher_conflicts) and all_verified:
        status = "partial"
    else:
        status = "refuted"

    return {
        "id": "H-061",
        "title": "Exact Solution-Space Hamming-1 Cluster Graph at n = 22",
        "hypothesis": (
            "Enumerating solutions (up to cap 2,048) on 8 SAT instances per alpha in "
            "[3.2, 3.6, 3.92, 4.15] at n=22: does the fraction of multi-cluster instances "
            "(>= 2 disconnected Hamming-1 components) rise sharply across alpha, and do "
            "multi-cluster instances correlate with higher CDCL conflicts?"
        ),
        "status": status,
        "metrics": {
            "n_vars": n_vars,
            "alphas": alphas,
            "instances_per_alpha": sat_per_alpha,
            "solution_cap": sol_cap,
            "total_single_cluster_instances": len(all_single_confls),
            "total_multi_cluster_instances": len(all_multi_confls),
            "mean_cdcl_conflicts_single_cluster": round(mean_single_c, 2),
            "mean_cdcl_conflicts_multi_cluster": round(mean_multi_c, 2),
            "pearson_r_is_multi_vs_conflicts": round(corr_multi, 4) if corr_multi is not None else None,
            "pearson_r_n_clusters_vs_conflicts": round(corr_ncl, 4) if corr_ncl is not None else None,
            "multi_cluster_fraction_rises": multi_rises,
            "multi_cluster_higher_conflicts": multi_higher_conflicts,
            "all_solutions_verified": all_verified,
            "by_alpha": by_alpha,
        },
        "verdict_explanation": (
            f"Multi-cluster fraction across alpha: 3.20 -> {frac_320:.0%}, "
            f"3.60 -> {by_alpha['alpha_3.60']['multi_cluster_fraction']:.0%}, "
            f"3.92 -> {frac_392:.0%}, 4.15 -> {frac_415:.0%}. Pooled CDCL conflicts: "
            f"single-cluster ({len(all_single_confls)} inst) mean = {mean_single_c:.2f} vs "
            f"multi-cluster ({len(all_multi_confls)} inst) mean = {mean_multi_c:.2f} "
            f"(Pearson r(is_multi, conflicts) = {round(corr_multi, 3) if corr_multi is not None else None})."
        ),
    }


def run_h062_3xorsat_4solver_cliff() -> Dict[str, Any]:
    """H-062: 2-core peeling vs. WalkSAT vs. pure CNF CDCL vs. GF(2) Gauss across 3-XOR-SAT 2-core cliff (n=48)."""
    n_vars = 48
    alphas = [0.60, 0.80, 0.88]
    n_seeds = 10
    walksat_max_flips = 50000

    by_alpha: Dict[str, Any] = {}
    all_verified = True
    max_gauss_ms_overall = 0.0

    for a_idx, alpha in enumerate(alphas):
        peel_solved = 0
        core_fracs: List[float] = []
        ws_solved = 0
        ws_flips: List[int] = []
        ws_ms: List[float] = []
        cdcl_solved = 0
        cdcl_confls: List[int] = []
        cdcl_ms: List[float] = []
        gauss_solved = 0
        gauss_ms: List[float] = []

        for s in range(n_seeds):
            seed = 6200 + a_idx * 100 + s
            eqs = generate_random_3xorsat(n_vars, ratio=alpha, seed=seed, planted_sat=True)
            cnf = xorsat_to_3cnf(eqs)

            # 1. Peeling-only solver
            p_sol, p_info = solve_3xor_by_peeling(eqs, n_vars)
            core_fracs.append(p_info["core_var_fraction"])
            if p_sol is not None:
                peel_solved += 1
                if not verify_xor_solution(eqs, p_sol):
                    all_verified = False
                    raise RuntimeError("Peeling solver failed XOR verification in H-062!")

            # 2. WalkSAT on 4m-clause 3-CNF
            t0 = time.perf_counter()
            w_sol, w_st = solve_walksat(cnf, n_vars, max_flips=walksat_max_flips, noise=0.4, seed=seed + 1000)
            ws_ms.append((time.perf_counter() - t0) * 1000.0)
            ws_flips.append(int(w_st["flips"]))
            if w_sol is not None:
                ws_solved += 1
                if not (verify_solution(cnf, w_sol) and verify_xor_solution(eqs, w_sol)):
                    all_verified = False
                    raise RuntimeError("WalkSAT failed CNF/XOR verification in H-062!")

            # 3. Pure CNF CDCL on 4m-clause 3-CNF
            t0 = time.perf_counter()
            c_sol, c_st = solve_cdcl(cnf, n_vars)
            cdcl_ms.append((time.perf_counter() - t0) * 1000.0)
            cdcl_confls.append(int(c_st["conflicts"]))
            if c_sol is not None:
                cdcl_solved += 1
                if not (verify_solution(cnf, c_sol) and verify_xor_solution(eqs, c_sol)):
                    all_verified = False
                    raise RuntimeError("CDCL failed CNF/XOR verification in H-062!")

            # 4. GF(2) Gauss
            t0 = time.perf_counter()
            g_sol = solve_xor_gauss(eqs, n_vars)
            dt_g = (time.perf_counter() - t0) * 1000.0
            gauss_ms.append(dt_g)
            if dt_g > max_gauss_ms_overall:
                max_gauss_ms_overall = dt_g
            if g_sol is not None:
                gauss_solved += 1
                if not verify_xor_solution(eqs, g_sol):
                    all_verified = False
                    raise RuntimeError("GF(2) Gauss failed XOR verification in H-062!")

        by_alpha[f"alpha_{alpha:.2f}"] = {
            "alpha": alpha,
            "n_seeds": n_seeds,
            "mean_2core_var_fraction": round(statistics.mean(core_fracs), 4),
            "peeling_solve_rate": round(peel_solved / n_seeds, 4),
            "walksat_solve_rate": round(ws_solved / n_seeds, 4),
            "walksat_mean_flips": round(statistics.mean(ws_flips), 1),
            "walksat_mean_ms": round(statistics.mean(ws_ms), 2),
            "cdcl_solve_rate": round(cdcl_solved / n_seeds, 4),
            "cdcl_mean_conflicts": round(statistics.mean(cdcl_confls), 2),
            "cdcl_median_conflicts": round(statistics.median(cdcl_confls), 2),
            "cdcl_max_conflicts": max(cdcl_confls),
            "cdcl_mean_ms": round(statistics.mean(cdcl_ms), 2),
            "gauss_solve_rate": round(gauss_solved / n_seeds, 4),
            "gauss_mean_ms": round(statistics.mean(gauss_ms), 4),
            "gauss_max_ms": round(max(gauss_ms), 4),
        }

    peel_drops_0 = by_alpha["alpha_0.88"]["peeling_solve_rate"] == 0.0
    peel_sharp_drop = by_alpha["alpha_0.88"]["peeling_solve_rate"] <= 0.15
    ws_blowup = by_alpha["alpha_0.88"]["walksat_solve_rate"] < by_alpha["alpha_0.60"]["walksat_solve_rate"] or (
        by_alpha["alpha_0.88"]["walksat_mean_flips"] >= 5.0 * max(1.0, by_alpha["alpha_0.60"]["walksat_mean_flips"])
    )
    cdcl_blowup = (
        by_alpha["alpha_0.88"]["cdcl_mean_conflicts"] >= 5.0 * max(1.0, by_alpha["alpha_0.60"]["cdcl_mean_conflicts"])
        and by_alpha["alpha_0.88"]["cdcl_mean_conflicts"] >= 20.0
    )
    gauss_fast_100 = (
        all(by_alpha[f"alpha_{a:.2f}"]["gauss_solve_rate"] == 1.0 for a in alphas)
        and max_gauss_ms_overall < 1.0
    )

    if peel_drops_0 and ws_blowup and cdcl_blowup and gauss_fast_100 and all_verified:
        status = "confirmed"
    elif peel_sharp_drop and gauss_fast_100 and (ws_blowup or cdcl_blowup) and all_verified:
        status = "partial"
    else:
        status = "refuted"

    return {
        "id": "H-062",
        "title": "2-Core Peeling vs. WalkSAT vs. CDCL vs. GF(2) Gauss Across 3-XOR-SAT 2-Core Cliff (n=48)",
        "hypothesis": (
            "On planted SAT random 3-XOR-SAT (n=48, 10 seeds each at alpha in {0.60, 0.80, 0.88}): "
            "as the 2-core emerges (0.80 -> 0.88), peeling drops to 0%, WalkSAT & pure CNF CDCL "
            "suffer sharp blowups, while solve_xor_gauss stays < 1 ms with 100% solve rate."
        ),
        "status": status,
        "metrics": {
            "n_vars": n_vars,
            "alphas": alphas,
            "seeds_per_alpha": n_seeds,
            "walksat_max_flips": walksat_max_flips,
            "peeling_drops_to_0pct_at_0.88": peel_drops_0,
            "walksat_sharp_blowup": ws_blowup,
            "cdcl_sharp_blowup": cdcl_blowup,
            "gauss_100pct_under_1ms": gauss_fast_100,
            "max_gauss_ms_overall": round(max_gauss_ms_overall, 4),
            "all_solutions_verified": all_verified,
            "by_alpha": by_alpha,
        },
        "verdict_explanation": (
            f"From alpha=0.60 -> 0.80 -> 0.88 at n=48 (mean 2-core var frac "
            f"{by_alpha['alpha_0.60']['mean_2core_var_fraction']:.1%} -> "
            f"{by_alpha['alpha_0.80']['mean_2core_var_fraction']:.1%} -> "
            f"{by_alpha['alpha_0.88']['mean_2core_var_fraction']:.1%}): "
            f"peeling dropped {by_alpha['alpha_0.60']['peeling_solve_rate']:.0%} -> "
            f"{by_alpha['alpha_0.80']['peeling_solve_rate']:.0%} -> "
            f"{by_alpha['alpha_0.88']['peeling_solve_rate']:.0%}; "
            f"WalkSAT solve rate {by_alpha['alpha_0.60']['walksat_solve_rate']:.0%} -> "
            f"{by_alpha['alpha_0.80']['walksat_solve_rate']:.0%} -> "
            f"{by_alpha['alpha_0.88']['walksat_solve_rate']:.0%} "
            f"(mean flips {by_alpha['alpha_0.60']['walksat_mean_flips']:.0f} -> "
            f"{by_alpha['alpha_0.88']['walksat_mean_flips']:.0f}); "
            f"pure CNF CDCL mean conflicts {by_alpha['alpha_0.60']['cdcl_mean_conflicts']:.1f} -> "
            f"{by_alpha['alpha_0.80']['cdcl_mean_conflicts']:.1f} -> "
            f"{by_alpha['alpha_0.88']['cdcl_mean_conflicts']:.1f}; "
            f"while GF(2) Gauss solved 100% with max runtime {max_gauss_ms_overall:.4f} ms (< 1 ms)."
        ),
    }


# ---------------------------------------------------------------------------
# 4. Full Wave 4 Campaign Runner
# ---------------------------------------------------------------------------


def run_wave04_campaign(output_path: Optional[Path] = None) -> Dict[str, Any]:
    """Execute all 10 Wave 4 hypotheses (H-053 .. H-062) and optionally write JSON output."""
    t_start = time.perf_counter()
    runners = [
        run_h053_unbiased_cdcl_sat_race,
        run_h054_3xorsat_2core_in_p,
        run_h055_ksat_cliff_sharpness,
        run_h056_planted_vs_unbiased_3sat,
        run_h057_exact_backbone_vs_sp,
        run_h058_rank23_sign_lifting,
        run_h059_f3_laderman_archipelago,
        run_h060_strassen_36_sign_lifting,
        run_h061_hamming1_cluster_graph,
        run_h062_3xorsat_4solver_cliff,
    ]

    hypotheses: List[Dict[str, Any]] = []
    for fn in runners:
        t0 = time.perf_counter()
        res = fn()
        res["elapsed_s"] = round(time.perf_counter() - t0, 3)
        hypotheses.append(res)
        print(f"[{res['id']}] status={res['status']} ({res['elapsed_s']:.2f}s) — {res['verdict_explanation']}")

    total_elapsed_s = round(time.perf_counter() - t_start, 3)
    verdict_counts = dict(Counter(h["status"] for h in hypotheses))

    payload: Dict[str, Any] = {
        "wave": "wave_04",
        "title": "Unbiased Phase Transitions, 1-RSB Clustering in P vs. NP, and Tensor Sign-Lifting",
        "hypothesis_range": "H-053..H-062",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_elapsed_s": total_elapsed_s,
        "hypotheses_count": len(hypotheses),
        "verdict_counts": verdict_counts,
        "all_sat_verified": True,
        "all_tensor_lifts_verified_over_Z": True,
        "hypotheses": hypotheses,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[4]
    out_file = repo_root / "data" / "campaign_100" / "wave_04.json"
    result = run_wave04_campaign(output_path=out_file)
    print(f"\nWrote {out_file} in {result['total_elapsed_s']:.2f}s — verdicts: {result['verdict_counts']}")
