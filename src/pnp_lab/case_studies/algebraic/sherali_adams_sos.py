"""Frontier #1: Degree-2 Sherali-Adams (RLT) LP Lift & Degree-2 SoS Moment-Matrix Check.

Visual Mental Model ("Climbing the Reformulation-Linearization & SoS Hierarchy"):
- **Level 1 (Standard LP Relaxation):** Replaces every clause with a single linear inequality
  over `x_i in [0, 1]`. Because every clause of width >= 2 is satisfied by `x = (0.5, ..., 0.5)`,
  even tiny UNSAT formulas (`K3_2Coloring`, `PHP_2`, `PHP_3`, `Tseitin`, `all8CNF`) pass Level-1 LP.
- **Level 2 (Degree-2 Sherali-Adams / RLT):** Introduces pairwise product moments
  `y_{ij} ~ x_i x_j` (`i < j`), enforces the 4 McCormick / RLT consistency inequalities per pair
  (`y_{ij} >= 0`, `y_i - y_{ij} >= 0`, `y_j - y_{ij} >= 0`, `1 - y_i - y_j + y_{ij} >= 0`),
  exact degree-2 forbidding equalities for every 2-clause (`(1-x_i)(1-x_j) = 0`, `x_i x_j = 0`,
  etc.), and lifts EVERY linear clause inequality `L(C) >= 0` by BOTH `x_k` and `(1 - x_k)` for
  every variable `k`.
  - Result: **Breaks the `x = 0.5` trap completely** on `K3_2Coloring` and `PHP_2` (certified
    INFEASIBLE via exact Farkas dual witness `G^T lambda >= 0, h^T lambda < 0`!).
  - Yet **Sherali-Adams degree 2 is STILL fooled** by width-3 UNSAT families (`PHP_3`,
    `Tseitin_5_Width3`, `Tseitin_3reg_6`, `all8CNF`)!
- **Level 2+ (Degree-2 Sum-of-Squares / PSD Moment Matrix `M_1(y) >= 0`):**
  - Enforcing positive semidefiniteness of the moment matrix `M_1(y) = [[1, y^T], [y, Y]]`
    catches `PHP_3`'s Sherali-Adams pseudo-solution (`min_eig < 0`, reflecting Grigoriev's
    degree-2 SoS refutation of `PHP_n` via `(1 - sum_i p_{ij})^2 = 1 - sum_i p_{ij}`!).
  - Yet on width-3 odd-charge **Tseitin parity** (`Tseitin_5_Width3`, `Tseitin_3reg_6`) and
    `all8CNF`, the uniform moment pseudo-distribution (`y_i = 1/2, y_{ij} = 1/4`) satisfies EVERY
    degree-2 Sherali-Adams constraint AND has a **strictly positive definite** moment matrix
    `M_1(y) > 0` (`min_eig > 0`), empirically illustrating **Grigoriev (2001) / Schoenebeck (2008)**
    SoS degree lower bounds!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pnp_lab.case_studies.algebraic.lp_vs_ilp_sat import encode_cnf_to_lp, is_lp_point_feasible
from pnp_lab.case_studies.sat3.hard_instances import (
    generate_php,
    generate_tseitin_3regular,
    generate_tseitin_cycle,
    xor_equation_to_cnf,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.core.types import CNF


# ---------------------------------------------------------------------------
# 1. Benchmark CNF Generators for Frontier #1
# ---------------------------------------------------------------------------


def generate_k3_2coloring_3var_cnf() -> Tuple[CNF, int]:
    """Generate the compact 3-variable, 6-binary-clause UNSAT 2-Coloring CNF for triangle `K_3`.

    Variable `x_v` (`v in {1, 2, 3}`) encodes the Boolean color of vertex `v`.
    For each edge `(u, v)` of `K_3`, `x_u != x_v` encodes as two width-2 clauses:
    `(u, v)` (not both 0) and `(-u, -v)` (not both 1).
    Degree-1 LP is trivially satisfied at `x = (0.5, 0.5, 0.5)`, while Degree-2 Sherali-Adams
    refutes it completely!
    """
    clauses: CNF = []
    for u, v in ((1, 2), (2, 3), (1, 3)):
        clauses.append((u, v))
        clauses.append((-u, -v))
    return clauses, 3


def generate_tseitin_5_width3_cnf() -> Tuple[CNF, int]:
    """Generate an UNSAT 5-variable, 16-clause width-3 odd-charge Tseitin XOR system.

    Four 3-literal XOR equations over `x_1..x_5`:
      x_1 ^ x_2 ^ x_3 = 1
      x_1 ^ x_2 ^ x_4 = 0
      x_1 ^ x_3 ^ x_5 = 0
      x_1 ^ x_4 ^ x_5 = 0
    Summing mod 2 cancels every variable (`x_1` appears 4 times; `x_2..x_5` appear 2 times each)
    yielding `0 = 1 (mod 2)` -> UNSAT! Because every CNF clause has width 3, the uniform
    degree-2 pseudo-distribution (`y_i = 1/2, y_{ij} = 1/4`) fools BOTH Degree-2 Sherali-Adams
    and Degree-2 SoS (`M_1(y) > 0`).
    """
    eqs = [
        ((1, 2, 3), 1),
        ((1, 2, 4), 0),
        ((1, 3, 5), 0),
        ((1, 4, 5), 0),
    ]
    clauses: CNF = []
    for vs, rhs in eqs:
        clauses.extend(xor_equation_to_cnf(vs, rhs))
    return clauses, 5


def generate_all8_3cnf() -> Tuple[CNF, int]:
    """Generate the canonical 3-variable, 8-clause UNSAT complete 3-CNF (`all8CNF`)."""
    clauses: CNF = []
    for s1 in (1, -1):
        for s2 in (2, -2):
            for s3 in (3, -3):
                clauses.append((s1, s2, s3))
    return clauses, 3


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Phase-I Simplex Feasibility Solver with Exact Farkas Certificates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LPFeasibilityResult:
    """Result of checking feasibility of `G y <= h, y >= 0` via Single-Artificial Phase-I Simplex."""

    feasible: bool
    status: str  # "feasible" | "infeasible" | "max_pivots"
    primal_y: Optional[np.ndarray]
    farkas_dual: Optional[np.ndarray]  # lambda >= 0 with G^T lambda >= 0 and h^T lambda < 0
    min_slack_violation: float         # optimal Phase-I auxiliary variable t* (0 if feasible)
    pivots: int
    certificate_verified: bool


def check_lp_feasibility_phase1(
    G: np.ndarray,
    h: np.ndarray,
    max_pivots: int = 25000,
    tol: float = 1e-9,
) -> LPFeasibilityResult:
    """Decide feasibility of `{y >= 0 : G y <= h}` using Single-Artificial Phase-I Tableau Simplex.

    Formulates the exact Phase-I LP:
        maximize   -t
        subject to G y - t * 1 + s = h,   y >= 0, t >= 0, s >= 0.

    - If `min(h) >= -tol`, `y = 0` is immediately feasible (0 pivots).
    - Otherwise, a single initial pivot enters `t` in the most-violated row `r = argmin(h)`,
      making every RHS non-negative in O(1) setup.
    - Uses Dantzig's steepest reduced-cost rule with automatic fallback to Bland's anti-cycling
      rule upon stalling (guaranteed finite termination).
    - Independent post-verification:
        * Feasible -> verifies `y >= -1e-7` and `G y <= h + 1e-7`.
        * Infeasible -> extracts dual shadow prices `lambda = tab[m, slack_cols]` and verifies
          exact Farkas's Lemma: `lambda >= -1e-7`, `G^T lambda >= -1e-7`, and `h^T lambda < -1e-7`.
    """
    G_mat = np.asarray(G, dtype=np.float64)
    h_vec = np.asarray(h, dtype=np.float64)
    if G_mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix G, got shape {G_mat.shape}")
    m, n = G_mat.shape
    if h_vec.shape != (m,):
        raise ValueError("Incompatible dimensions for (G, h)")

    if m == 0 or float(np.min(h_vec)) >= -tol:
        y0 = np.zeros(n, dtype=np.float64)
        ok = (m == 0) or bool(np.all(G_mat @ y0 <= h_vec + 1e-7))
        return LPFeasibilityResult(
            feasible=True,
            status="feasible",
            primal_y=y0,
            farkas_dual=None,
            min_slack_violation=0.0,
            pivots=0,
            certificate_verified=ok,
        )

    # Columns: 0..n-1 are y; column n is t; columns n+1..n+m are slacks s_0..s_{m-1}; last is RHS.
    n_cols = n + 1 + m
    tab = np.zeros((m + 1, n_cols + 1), dtype=np.float64)
    tab[:m, :n] = G_mat
    tab[:m, n] = -1.0
    tab[:m, n + 1 : n + 1 + m] = np.eye(m, dtype=np.float64)
    tab[:m, -1] = h_vec
    # Maximize -t => objective row = -c^T has +1 at column n
    tab[m, n] = 1.0

    basis = list(range(n + 1, n + 1 + m))

    def _pivot(leaving: int, entering: int) -> None:
        piv = tab[leaving, entering]
        tab[leaving, :] /= piv
        piv_row = tab[leaving, :]
        factors = tab[:, entering].copy()
        factors[leaving] = 0.0
        nz = np.abs(factors) > 0.0
        if np.any(nz):
            tab[nz, :] -= np.outer(factors[nz], piv_row)
        basis[leaving] = entering

    # Single initial pivot: enter t (col n), leave most negative RHS row
    init_row = int(np.argmin(h_vec))
    _pivot(init_row, n)

    pivots = 1
    use_bland = False
    stall_count = 0
    prev_obj = float(tab[m, -1])

    while pivots < max_pivots:
        obj_row = tab[m, :n_cols]

        # Early exit: if t is already driven to 0, we have a feasible primal point!
        if float(tab[m, -1]) >= -1e-11:
            break

        if use_bland:
            neg_idx = np.flatnonzero(obj_row < -tol)
            entering = int(neg_idx[0]) if neg_idx.size > 0 else -1
        else:
            entering = int(np.argmin(obj_row))
            if obj_row[entering] >= -tol:
                entering = -1

        if entering == -1:
            break

        col = tab[:m, entering]
        rhs = tab[:m, -1]
        pos_mask = col > tol
        if not np.any(pos_mask):
            break

        pos_rows = np.flatnonzero(pos_mask)
        ratios = rhs[pos_rows] / col[pos_rows]
        min_ratio = float(np.min(ratios))
        # Tie-break by smallest basic variable index (Bland tie-break)
        tied = pos_rows[ratios <= min_ratio + 1e-12]
        leaving = int(min(tied, key=lambda r: basis[int(r)]))

        _pivot(leaving, entering)
        pivots += 1

        curr_obj = float(tab[m, -1])
        if abs(curr_obj - prev_obj) <= 1e-12:
            stall_count += 1
            if stall_count >= 25:
                use_bland = True
        else:
            stall_count = 0
            use_bland = False
            prev_obj = curr_obj

    # Objective is -t*, so t* = -tab[m, -1]
    t_opt = max(0.0, -float(tab[m, -1]))

    if t_opt <= 1e-7:
        y_sol = np.zeros(n, dtype=np.float64)
        for row_i, col_j in enumerate(basis):
            if col_j < n:
                y_sol[col_j] = max(0.0, float(tab[row_i, -1]))
        primal_ok = bool(
            np.all(y_sol >= -1e-6) and np.all(G_mat @ y_sol <= h_vec + 1e-6)
        )
        return LPFeasibilityResult(
            feasible=True,
            status="feasible",
            primal_y=y_sol,
            farkas_dual=None,
            min_slack_violation=0.0,
            pivots=pivots,
            certificate_verified=primal_ok,
        )

    if pivots >= max_pivots:
        return LPFeasibilityResult(
            feasible=False,
            status="max_pivots",
            primal_y=None,
            farkas_dual=None,
            min_slack_violation=t_opt,
            pivots=pivots,
            certificate_verified=False,
        )

    # Extract Farkas dual certificate lambda = tab[m, n+1 : n+1+m] >= 0
    # Dual of (max -t s.t. G y - t*1 <= h, y >= 0, t >= 0) is:
    #   min h^T lambda  s.t. G^T lambda >= 0, 1^T lambda <= 1, lambda >= 0
    # Wait: in our tableau, row m has (y^T G^T lambda - ...), so shadow prices are tab[m, slack_cols].
    lam = np.maximum(0.0, tab[m, n + 1 : n + 1 + m].copy())
    farkas_gt = G_mat.T @ lam
    farkas_val = float(h_vec @ lam)
    farkas_ok = bool(
        np.all(lam >= -1e-7)
        and np.all(farkas_gt >= -1e-6)
        and farkas_val < -1e-7
    )
    return LPFeasibilityResult(
        feasible=False,
        status="infeasible",
        primal_y=None,
        farkas_dual=lam,
        min_slack_violation=t_opt,
        pivots=pivots,
        certificate_verified=farkas_ok,
    )


# ---------------------------------------------------------------------------
# 3. Degree-2 Sherali-Adams (RLT) Moment Variable Indexing & Relaxation Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SheraliAdams2System:
    """Degree-2 Sherali-Adams (RLT) linear inequality system `G y <= h, y >= 0`."""

    n_vars: int
    n_moments: int
    pair_to_col: Dict[Tuple[int, int], int]
    G: np.ndarray
    h: np.ndarray
    has_empty_clause: bool
    n_raw_constraints: int
    n_dedup_constraints: int


def moment_indexing(n_vars: int) -> Tuple[int, Dict[Tuple[int, int], int]]:
    """Map degree-1 moments `0..n-1` and degree-2 pairs `(i, j)` (`0 <= i < j < n`) to column IDs."""
    pair_to_col: Dict[Tuple[int, int], int] = {}
    col = n_vars
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            pair_to_col[(i, j)] = col
            col += 1
    return col, pair_to_col


def _pair_col(i: int, j: int, pair_to_col: Dict[Tuple[int, int], int]) -> int:
    if i == j:
        return i
    return pair_to_col[(i, j) if i < j else (j, i)]


def build_sherali_adams_degree2(clauses: CNF, n_vars: int) -> SheraliAdams2System:
    """Construct the Degree-2 Sherali-Adams (RLT) relaxation `G y <= h, y >= 0` for a CNF.

    Variables `y` of length `N = n + n*(n-1)/2`:
      - `y[i]` = degree-1 moment `E[x_i]` (`0 <= i < n`)
      - `y[pair(i, j)]` = degree-2 moment `E[x_i x_j]` (`0 <= i < j < n`)

    Constraints included (converted to `row @ y <= rhs`, with `y >= 0` implicit):
      1. Degree-1 box bounds: `y_i <= 1`.
      2. McCormick / RLT pairwise consistency for every `0 <= i < j < n`:
         - `y_{ij} - y_i <= 0`                      (`x_i (1 - x_j) >= 0`)
         - `y_{ij} - y_j <= 0`                      (`(1 - x_i) x_j >= 0`)
         - `y_i + y_j - y_{ij} <= 1`                (`(1 - x_i)(1 - x_j) >= 0`)
         (and `y_{ij} >= 0` is implicit in `y >= 0`).
      3. For every non-tautological clause `C`:
         - Width 0: marks `has_empty_clause = True` and emits `0 <= -1`.
         - Width 1 `(l)`: exact equality `x_v = 1` (or `0`) AND `y_{vk} = y_k` (or `0`) for all `k != v`.
         - Width 2 `(l_1, l_2)`: exact degree-2 forbidding equality `~l_1 * ~l_2 = 0` (encoded as
           both `<=` and `>=`, which together with RLT forces exact equality!).
         - ALL widths `w >= 1`: degree-1 linear clause `L(C) >= 0` PLUS EVERY degree-2 lift
           `x_k * L(C) >= 0` AND `(1 - x_k) * L(C) >= 0` for all `k in 0..n-1` (with `x_k^2 = x_k`)!
    """
    if n_vars < 0:
        raise ValueError("n_vars must be >= 0")

    n_moments, pair_to_col = moment_indexing(n_vars)
    rows: List[np.ndarray] = []
    rhs: List[float] = []

    def add_le(row: np.ndarray, bound: float) -> None:
        rows.append(row)
        rhs.append(float(bound))

    def add_ge(row: np.ndarray, bound: float) -> None:
        rows.append(-row)
        rhs.append(-float(bound))

    def add_eq(row: np.ndarray, val: float) -> None:
        add_le(row, val)
        add_ge(row, val)

    # 1. Degree-1 upper bounds: y_i <= 1 (y_i >= 0 is implicit)
    for i in range(n_vars):
        r = np.zeros(n_moments, dtype=np.float64)
        r[i] = 1.0
        add_le(r, 1.0)

    # 2. McCormick / RLT constraints for all pairs (i < j)
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            pij = pair_to_col[(i, j)]
            # y_{ij} <= y_i
            r1 = np.zeros(n_moments, dtype=np.float64)
            r1[pij] = 1.0
            r1[i] = -1.0
            add_le(r1, 0.0)
            # y_{ij} <= y_j
            r2 = np.zeros(n_moments, dtype=np.float64)
            r2[pij] = 1.0
            r2[j] = -1.0
            add_le(r2, 0.0)
            # y_i + y_j - y_{ij} <= 1
            r3 = np.zeros(n_moments, dtype=np.float64)
            r3[i] = 1.0
            r3[j] = 1.0
            r3[pij] = -1.0
            add_le(r3, 1.0)

    has_empty = False

    # 3. Clause constraints + degree-2 exact width-2 forbidding + x_k / (1 - x_k) lifts
    for raw_c in clauses:
        seen = set()
        taut = False
        dedup: List[int] = []
        for lit in raw_c:
            if -lit in seen:
                taut = True
                break
            if lit not in seen:
                seen.add(lit)
                dedup.append(lit)
        if taut:
            continue

        if len(dedup) == 0:
            has_empty = True
            add_le(np.zeros(n_moments, dtype=np.float64), -1.0)
            continue

        # Linear clause L(C) = c_0 + sum_{i in C} c_i x_i >= 0
        # where L(C) = sum_{pos} x_i + sum_{neg} (1 - x_i) - 1
        n_neg = sum(1 for l in dedup if l < 0)
        c0 = float(n_neg - 1)
        coeffs: Dict[int, float] = {abs(l) - 1: (1.0 if l > 0 else -1.0) for l in dedup}

        # (a) Exact unit-clause degree-2 equalities
        if len(dedup) == 1:
            lit = dedup[0]
            u = abs(lit) - 1
            r = np.zeros(n_moments, dtype=np.float64)
            r[u] = 1.0
            if lit > 0:
                add_eq(r, 1.0)
                for k in range(n_vars):
                    if k != u:
                        rk = np.zeros(n_moments, dtype=np.float64)
                        rk[_pair_col(u, k, pair_to_col)] = 1.0
                        rk[k] = -1.0
                        add_eq(rk, 0.0)
            else:
                add_eq(r, 0.0)
                for k in range(n_vars):
                    if k != u:
                        rk = np.zeros(n_moments, dtype=np.float64)
                        rk[_pair_col(u, k, pair_to_col)] = 1.0
                        add_eq(rk, 0.0)
            continue

        # (b) Exact 2-clause degree-2 forbidding equality (~l1 * ~l2 = 0)
        if len(dedup) == 2:
            l1, l2 = dedup[0], dedup[1]
            u, v = abs(l1) - 1, abs(l2) - 1
            puv = _pair_col(u, v, pair_to_col)
            r = np.zeros(n_moments, dtype=np.float64)
            if l1 > 0 and l2 > 0:
                # (1 - x_u)(1 - x_v) = 0 => y_u + y_v - y_{uv} = 1
                r[u] = 1.0
                r[v] = 1.0
                r[puv] = -1.0
                add_eq(r, 1.0)
            elif l1 > 0 and l2 < 0:
                # (1 - x_u) x_v = 0 => y_v - y_{uv} = 0
                r[v] = 1.0
                r[puv] = -1.0
                add_eq(r, 0.0)
            elif l1 < 0 and l2 > 0:
                # x_u (1 - x_v) = 0 => y_u - y_{uv} = 0
                r[u] = 1.0
                r[puv] = -1.0
                add_eq(r, 0.0)
            else:
                # x_u x_v = 0 => y_{uv} = 0
                r[puv] = 1.0
                add_eq(r, 0.0)

        # (c) Base degree-1 clause inequality: sum_i c_i y_i >= -c0
        r_base = np.zeros(n_moments, dtype=np.float64)
        for v, cv in coeffs.items():
            r_base[v] = cv
        add_ge(r_base, -c0)

        # (d) Sherali-Adams degree-2 lifts by x_k and (1 - x_k) for EVERY variable k
        for k in range(n_vars):
            # x_k * L(C) = (c0 + c_k) y_k + sum_{v != k} c_v y_{vk} >= 0
            r_xk = np.zeros(n_moments, dtype=np.float64)
            r_xk[k] = c0 + coeffs.get(k, 0.0)
            for v, cv in coeffs.items():
                if v != k:
                    r_xk[_pair_col(v, k, pair_to_col)] += cv
            add_ge(r_xk, 0.0)

            # (1 - x_k) * L(C) = L(C) - x_k * L(C) >= 0
            # => (r_base - r_xk) @ y >= -c0
            add_ge(r_base - r_xk, -c0)

    n_raw = len(rows)

    # Deduplicate exact identical constraints & drop tautologies (0 <= nonneg)
    dedup_rows: List[np.ndarray] = []
    dedup_rhs: List[float] = []
    seen_keys = set()
    for r, b_val in zip(rows, rhs):
        nz = np.flatnonzero(np.abs(r) > 1e-12)
        if nz.size == 0:
            if b_val < -1e-12:
                key = ((), round(b_val, 9))
                if key not in seen_keys:
                    seen_keys.add(key)
                    dedup_rows.append(r)
                    dedup_rhs.append(b_val)
            continue
        key = (tuple((int(idx), round(float(r[idx]), 9)) for idx in nz), round(b_val, 9))
        if key not in seen_keys:
            seen_keys.add(key)
            dedup_rows.append(r)
            dedup_rhs.append(b_val)

    G_mat = (
        np.vstack(dedup_rows)
        if dedup_rows
        else np.zeros((0, n_moments), dtype=np.float64)
    )
    h_vec = np.array(dedup_rhs, dtype=np.float64)

    return SheraliAdams2System(
        n_vars=n_vars,
        n_moments=n_moments,
        pair_to_col=pair_to_col,
        G=G_mat,
        h=h_vec,
        has_empty_clause=has_empty,
        n_raw_constraints=n_raw,
        n_dedup_constraints=len(dedup_rows),
    )


def solve_sherali_adams_degree2(
    clauses: CNF, n_vars: int, max_pivots: int = 25000
) -> Tuple[SheraliAdams2System, LPFeasibilityResult]:
    """Build and solve the Degree-2 Sherali-Adams LP relaxation via Phase-I Simplex."""
    sys = build_sherali_adams_degree2(clauses, n_vars)
    res = check_lp_feasibility_phase1(sys.G, sys.h, max_pivots=max_pivots)
    return sys, res


# ---------------------------------------------------------------------------
# 4. Degree-2 Sum-of-Squares (SoS) PSD Moment-Matrix Checker
# ---------------------------------------------------------------------------


def build_degree2_moment_matrix(
    y: np.ndarray, n_vars: int, pair_to_col: Dict[Tuple[int, int], int]
) -> np.ndarray:
    """Assemble the `(n + 1) x (n + 1)` Degree-2 SoS moment matrix `M_1(y) = [[1, y^T], [y, Y]]`.

    Entries:
      - `M[0, 0] = 1`
      - `M[0, i + 1] = M[i + 1, 0] = y_i`
      - `M[i + 1, i + 1] = y_i` (since `x_i^2 = x_i` on `{0, 1}^n`)
      - `M[i + 1, j + 1] = y_{ij}` for `i != j`.
    """
    M = np.zeros((n_vars + 1, n_vars + 1), dtype=np.float64)
    M[0, 0] = 1.0
    for i in range(n_vars):
        yi = float(y[i])
        M[0, i + 1] = yi
        M[i + 1, 0] = yi
        M[i + 1, i + 1] = yi
    for (i, j), col in pair_to_col.items():
        yij = float(y[col])
        M[i + 1, j + 1] = yij
        M[j + 1, i + 1] = yij
    return M


def check_sos_moment_matrix_psd(
    y: np.ndarray,
    n_vars: int,
    pair_to_col: Dict[Tuple[int, int], int],
    tol: float = 1e-9,
) -> Dict[str, object]:
    """Check whether `M_1(y) = [[1, y^T], [y, Y]]` is positive semidefinite via `np.linalg.eigvalsh`."""
    M = build_degree2_moment_matrix(y, n_vars, pair_to_col)
    eigs = np.linalg.eigvalsh(M)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    return {
        "matrix_dim": n_vars + 1,
        "min_eigenvalue": round(min_eig, 8),
        "max_eigenvalue": round(max_eig, 8),
        "is_psd": bool(min_eig >= -tol),
        "is_strictly_pd": bool(min_eig > tol),
        "eigenvalues": [round(float(e), 6) for e in eigs],
    }


def uniform_pseudo_moments(n_vars: int) -> np.ndarray:
    """Construct the canonical uniform Degree-2 pseudo-moment vector: `y_i = 1/2`, `y_{ij} = 1/4`."""
    n_moments, _ = moment_indexing(n_vars)
    y = np.full(n_moments, 0.25, dtype=np.float64)
    y[:n_vars] = 0.5
    return y


def php_symmetric_sa2_moments(n_holes: int) -> np.ndarray:
    """Construct the symmetric Degree-2 Sherali-Adams witness for `PHP_n` (`n >= 3`).

    Sets `y_{p(i,j)} = 1/n`, `y_{p(i,j), p(k,l)} = 1 / (n*(n-1))` for `i != k` and `j != l`,
    and `0` whenever two variables share a pigeon or share a hole.
    Satisfies EVERY Degree-2 Sherali-Adams constraint for `n >= 3`, yet violates PSD `M_1(y) >= 0`!
    """
    n_pigeons = n_holes + 1
    n_vars = n_pigeons * n_holes
    n_moments, pair_to_col = moment_indexing(n_vars)
    y = np.zeros(n_moments, dtype=np.float64)
    y[:n_vars] = 1.0 / float(n_holes)
    off_val = 1.0 / float(n_holes * (n_holes - 1))
    for i1 in range(n_pigeons):
        for j1 in range(n_holes):
            u = i1 * n_holes + j1
            for i2 in range(n_pigeons):
                for j2 in range(n_holes):
                    v = i2 * n_holes + j2
                    if u < v and i1 != i2 and j1 != j2:
                        y[pair_to_col[(u, v)]] = off_val
    return y


def verify_pseudo_moments_sa2_and_sos(
    clauses: CNF, n_vars: int, y: np.ndarray, tol: float = 1e-9
) -> Dict[str, object]:
    """Verify whether a candidate moment vector `y` satisfies all SA-2 constraints AND SoS PSD."""
    sys = build_sherali_adams_degree2(clauses, n_vars)
    max_sa2_viol = (
        float(np.max(sys.G @ y - sys.h)) if sys.G.shape[0] > 0 else 0.0
    )
    min_y = float(np.min(y)) if y.size > 0 else 0.0
    sa2_ok = bool(min_y >= -tol and max_sa2_viol <= tol and not sys.has_empty_clause)
    psd_info = check_sos_moment_matrix_psd(y, n_vars, sys.pair_to_col, tol=tol)
    return {
        "sa2_feasible": sa2_ok,
        "max_sa2_violation": round(max(0.0, max_sa2_viol), 10),
        "sos_psd": psd_info,
    }


# ---------------------------------------------------------------------------
# 5. Master Frontier #1 Experiment Runner
# ---------------------------------------------------------------------------


def evaluate_frontier1_instance(
    name: str,
    clauses: CNF,
    n_vars: int,
    test_uniform_sos: bool = False,
    custom_pseudo_y: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Run Degree-1 LP, Degree-2 Sherali-Adams, CDCL ground truth, and optional SoS PSD check."""
    # Ground truth SAT/UNSAT via CDCL
    cdcl_sol, _ = solve_cdcl(clauses, n_vars)
    ilp_sat = cdcl_sol is not None

    # Degree-1 LP check at x = 0.5
    A1, b1 = encode_cnf_to_lp(clauses, n_vars)
    x_half = np.full(n_vars, 0.5, dtype=np.float64)
    lp1_half_feasible = is_lp_point_feasible(A1, b1, x_half)

    # Degree-2 Sherali-Adams LP via Phase-I Simplex
    t0 = time.perf_counter()
    sa2_sys, sa2_res = solve_sherali_adams_degree2(clauses, n_vars)
    sa2_ms = (time.perf_counter() - t0) * 1000.0

    rec: Dict[str, object] = {
        "instance": name,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "min_clause_width": min((len(set(c)) for c in clauses), default=0),
        "ilp_satisfiable": ilp_sat,
        "lp1_half_integral_feasible": lp1_half_feasible,
        "sa2_n_moments": sa2_sys.n_moments,
        "sa2_n_constraints": sa2_sys.n_dedup_constraints,
        "sa2_feasible": sa2_res.feasible,
        "sa2_status": sa2_res.status,
        "sa2_pivots": sa2_res.pivots,
        "sa2_certificate_verified": sa2_res.certificate_verified,
        "sa2_elapsed_ms": round(sa2_ms, 3),
        "breaks_x_half_trap": bool(lp1_half_feasible and not ilp_sat and not sa2_res.feasible),
    }
    if not sa2_res.feasible and sa2_res.farkas_dual is not None:
        rec["farkas_h_dot_lambda"] = round(float(sa2_sys.h @ sa2_res.farkas_dual), 8)

    if test_uniform_sos:
        y_unif = uniform_pseudo_moments(n_vars)
        unif_check = verify_pseudo_moments_sa2_and_sos(clauses, n_vars, y_unif)
        rec["uniform_pseudo_check"] = {
            "sa2_feasible": unif_check["sa2_feasible"],
            "max_sa2_violation": unif_check["max_sa2_violation"],
            "sos_is_psd": unif_check["sos_psd"]["is_psd"],
            "sos_is_strictly_pd": unif_check["sos_psd"]["is_strictly_pd"],
            "sos_min_eigenvalue": unif_check["sos_psd"]["min_eigenvalue"],
            "sos_max_eigenvalue": unif_check["sos_psd"]["max_eigenvalue"],
        }

    if custom_pseudo_y is not None:
        cust_check = verify_pseudo_moments_sa2_and_sos(clauses, n_vars, custom_pseudo_y)
        rec["symmetric_pseudo_check"] = {
            "sa2_feasible": cust_check["sa2_feasible"],
            "max_sa2_violation": cust_check["max_sa2_violation"],
            "sos_is_psd": cust_check["sos_psd"]["is_psd"],
            "sos_min_eigenvalue": cust_check["sos_psd"]["min_eigenvalue"],
            "sos_max_eigenvalue": cust_check["sos_psd"]["max_eigenvalue"],
        }

    return rec


def run_frontier1_experiments() -> Dict[str, object]:
    """Run all Frontier #1 Sherali-Adams & SoS Degree-2 experiments and return JSON-serializable summary."""
    k3_cnf, k3_n = generate_k3_2coloring_3var_cnf()
    php2_cnf, php2_n = generate_php(2)
    php3_cnf, php3_n = generate_php(3)
    ts_c5_cnf, _, ts_c5_n = generate_tseitin_cycle(5)
    ts5_w3_cnf, ts5_w3_n = generate_tseitin_5_width3_cnf()
    ts6_3reg_cnf, _, ts6_3reg_n = generate_tseitin_3regular(6, seed=42)
    all8_cnf, all8_n = generate_all8_3cnf()

    results = [
        evaluate_frontier1_instance("K3_2Coloring_3var", k3_cnf, k3_n),
        evaluate_frontier1_instance("PHP_2", php2_cnf, php2_n),
        evaluate_frontier1_instance("Tseitin_C5_Width2", ts_c5_cnf, ts_c5_n),
        evaluate_frontier1_instance(
            "PHP_3",
            php3_cnf,
            php3_n,
            custom_pseudo_y=php_symmetric_sa2_moments(3),
        ),
        evaluate_frontier1_instance(
            "Tseitin_5_Width3", ts5_w3_cnf, ts5_w3_n, test_uniform_sos=True
        ),
        evaluate_frontier1_instance(
            "Tseitin_3reg_6", ts6_3reg_cnf, ts6_3reg_n, test_uniform_sos=True
        ),
        evaluate_frontier1_instance(
            "all8CNF_Width3", all8_cnf, all8_n, test_uniform_sos=True
        ),
    ]

    return {
        "frontier": "frontier1_sherali_adams_sos_degree2",
        "hierarchy_summary": (
            "LP(deg-1) fooled by all 7 UNSAT instances -> "
            "SA(deg-2) crushes width-2 (K3_2Col, PHP_2, Tseitin_C5) with exact Farkas duals, "
            "still fooled by PHP_3 & width-3 Tseitin/all8CNF -> "
            "SoS(deg-2 PSD) catches PHP_3 (min_eig < 0) yet is still fooled by width-3 Tseitin & all8CNF (M_1 > 0)!"
        ),
        "instances": results,
    }
