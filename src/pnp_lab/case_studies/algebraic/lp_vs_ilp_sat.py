"""Track 5: Linear Programming (P) vs. 0/1 Integer Linear Programming (NP-Complete),
Half-Integral LP Trap, Vertex Cover Integrality Gaps & Klee-Minty Polytope Diameter.

Visual Mental Model ("The Razor-Thin Boundary Between P and NP-Complete"):
- **Linear Programming (LP)** asks for real-valued switches `x_i in [0, 1]` satisfying linear
  inequalities `A x >= b`. Khachiyan (1979) and Karmarkar (1984) proved LP sits in **P**
  (weakly polynomial), while Smale's 9th problem — whether LP admits a *strongly polynomial*
  algorithm (claimed by OpenAI Family 380 alongside a separate claimed disproof of the polynomial
  Hirsch conjecture, *Superpolynomial graph diameter of simple polytopes*, both unreviewed) —
  remains open pending independent verification!
- **0/1 Integer Linear Programming (0/1 ILP)** adds a single integrality requirement:
  `x_i in {0, 1}` instead of `x_i in [0, 1]`. Instantly, the problem leaps from **P** to
  **NP-Complete** (Karp 1972)!
- This module demonstrates three sharp mathematical witnesses of that cliff:
  1. **The Half-Integral LP Trap on CNF / 3-SAT:** Encoding every clause `OR_j l_j` as
     `sum_{pos} x_v + sum_{neg} (1 - x_v) >= 1` allows `x = (0.5, ..., 0.5)` to satisfy EVERY
     clause of width >= 2 (`1.0 >= 1` for 2-SAT, `1.5 >= 1` for 3-SAT) — achieving 100%
     fractional satisfaction even on provably UNSAT formulas (`PHP_3`, `PHP_5`, `K_3`
     2-Coloring, random UNSAT 3-SAT at `alpha = 6.0`)!
  2. **Vertex Cover LP vs. 0/1 ILP Integrality Gap:** Solved cleanly via our self-contained
     exact Tableau Simplex LP solver (certified via Strong LP Duality: zero primal-dual gap!).
     On bipartite graphs (`C_4`), total unimodularity gives gap `1.0`; on odd cycles (`C_3`,
     `C_5`, `C_7`) gap is `(n+1)/n`; on cliques (`K_4`, `K_5`, `K_6`), LP puts `x_v = 0.5`
     (`opt = n/2`) while 0/1 ILP needs `n - 1` vertices, approaching the tight `2x` gap!
  3. **Klee-Minty Deformed Cube (`d = 3..8`):** Directly illustrates OpenAI Family 380's
     simplex vs. polytope-diameter frontier: a `d`-dimensional simple polytope combinatorially
     isomorphic to the `d`-cube (Hirsch graph diameter `= d`, shortest edge path from origin to
     optimum `= 1`), yet Dantzig's largest-coefficient simplex pivot rule visits all `2^d`
     vertices in exactly `2^d - 1` exponential pivots!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.core.types import CNF

Edge = Tuple[int, int]


# ---------------------------------------------------------------------------
# 1. Self-Contained Pure-NumPy Tableau Simplex LP Solver (Zero SciPy Needed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimplexResult:
    """Result of solving `max c^T x` subject to `A x <= b, x >= 0` (with `b >= 0`)."""

    status: str  # "optimal" | "unbounded" | "max_pivots"
    optimal_value: float
    primal_x: np.ndarray
    dual_y: np.ndarray  # optimal dual multipliers (shadow prices) for `A x <= b`
    pivots: int
    visited_vertices: Optional[List[Tuple[float, ...]]] = None


def solve_standard_max_lp_simplex(
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    pivot_rule: str = "bland",
    max_pivots: int = 100000,
    record_path: bool = False,
    tol: float = 1e-10,
) -> SimplexResult:
    """Solve `max c^T x` subject to `A x <= b`, `x >= 0` (assuming `b >= 0`) via Tableau Simplex.

    Args:
        c: Objective vector of shape `(n,)`.
        A: Constraint matrix of shape `(m, n)`.
        b: Non-negative RHS vector of shape `(m,)`.
        pivot_rule: `"dantzig"` (largest positive reduced cost) or `"bland"` (smallest index,
            anti-cycling guarantee).
        max_pivots: Safety upper bound on pivot steps.
        record_path: If True, record every visited primal vertex `x` along the simplex path.
        tol: Numerical tolerance for optimality and pivot positivity.

    Returns:
        `SimplexResult` containing optimal primal `x`, exact dual shadow prices `y`, and pivot count.
    """
    c_vec = np.asarray(c, dtype=np.float64)
    A_mat = np.asarray(A, dtype=np.float64)
    b_vec = np.asarray(b, dtype=np.float64)

    if A_mat.ndim != 2:
        raise ValueError(f"Expected 2D constraint matrix A, got shape {A_mat.shape}")
    m, n = A_mat.shape
    if c_vec.shape != (n,) or b_vec.shape != (m,):
        raise ValueError("Incompatible dimensions for (c, A, b)")
    if np.any(b_vec < -tol):
        raise ValueError("solve_standard_max_lp_simplex requires b >= 0 (origin feasible)")
    if pivot_rule not in ("dantzig", "bland"):
        raise ValueError(f"Unknown pivot_rule {pivot_rule!r}; expected 'dantzig' or 'bland'")

    # Tableau shape (m + 1, n + m + 1):
    #   rows 0..m-1: [ A | I_m | b ]
    #   row m:       [ -c^T | 0 | 0 ]   (so negative entry in row m => positive reduced cost!)
    tab = np.zeros((m + 1, n + m + 1), dtype=np.float64)
    tab[:m, :n] = A_mat
    tab[:m, n : n + m] = np.eye(m, dtype=np.float64)
    tab[:m, -1] = b_vec
    tab[m, :n] = -c_vec

    basis = list(range(n, n + m))
    path: Optional[List[Tuple[float, ...]]] = [] if record_path else None

    def _extract_x() -> np.ndarray:
        x = np.zeros(n, dtype=np.float64)
        for row_i, col_j in enumerate(basis):
            if col_j < n:
                x[col_j] = tab[row_i, -1]
        return x

    if path is not None:
        path.append(tuple(float(v) for v in _extract_x()))

    pivots = 0
    while pivots < max_pivots:
        obj_row = tab[m, :-1]

        # Choose entering column (reduced cost = -obj_row[j] > tol)
        entering = -1
        if pivot_rule == "bland":
            for j in range(n + m):
                if obj_row[j] < -tol:
                    entering = j
                    break
        else:  # Dantzig's largest-coefficient rule
            min_val = -tol
            for j in range(n + m):
                if obj_row[j] < min_val:
                    min_val = obj_row[j]
                    entering = j

        if entering == -1:
            primal_x = _extract_x()
            dual_y = tab[m, n : n + m].copy()
            return SimplexResult(
                status="optimal",
                optimal_value=float(tab[m, -1]),
                primal_x=primal_x,
                dual_y=dual_y,
                pivots=pivots,
                visited_vertices=path,
            )

        # Minimum ratio test for leaving row
        col = tab[:m, entering]
        rhs = tab[:m, -1]
        leaving = -1
        best_ratio = float("inf")
        for i in range(m):
            if col[i] > tol:
                ratio = rhs[i] / col[i]
                if ratio < best_ratio - tol:
                    best_ratio = ratio
                    leaving = i
                elif abs(ratio - best_ratio) <= tol and leaving != -1:
                    # Bland's tie-breaking by smallest basic variable index
                    if basis[i] < basis[leaving]:
                        leaving = i

        if leaving == -1:
            return SimplexResult(
                status="unbounded",
                optimal_value=float("inf"),
                primal_x=_extract_x(),
                dual_y=tab[m, n : n + m].copy(),
                pivots=pivots,
                visited_vertices=path,
            )

        # Pivot on (leaving, entering)
        pivot_val = tab[leaving, entering]
        tab[leaving, :] /= pivot_val
        for i in range(m + 1):
            if i != leaving:
                factor = tab[i, entering]
                if abs(factor) > 0.0:
                    tab[i, :] -= factor * tab[leaving, :]

        basis[leaving] = entering
        pivots += 1
        if path is not None:
            path.append(tuple(float(v) for v in _extract_x()))

    return SimplexResult(
        status="max_pivots",
        optimal_value=float(tab[m, -1]),
        primal_x=_extract_x(),
        dual_y=tab[m, n : n + m].copy(),
        pivots=pivots,
        visited_vertices=path,
    )


# ---------------------------------------------------------------------------
# 2. CNF -> Linear Program Encoding & Half-Integral LP Trap
# ---------------------------------------------------------------------------


def encode_cnf_to_lp(clauses: CNF, n_vars: int) -> Tuple[np.ndarray, np.ndarray]:
    """Encode a CNF formula as linear inequalities `A x >= b` over `x in [0, 1]^n_vars`.

    For each non-tautological clause `C = (l_1 OR ... OR l_k)` with positive literals `P` and
    negative literals `N`:
        `sum_{v in P} x_v + sum_{v in N} (1 - x_v) >= 1`
    which rearranges to:
        `sum_{v in P} x_v - sum_{v in N} x_v >= 1 - |N|`.

    An empty clause encodes as `0 >= 1` (LP-infeasible).
    """
    if n_vars < 0:
        raise ValueError("n_vars must be >= 0")

    rows: List[np.ndarray] = []
    rhs: List[float] = []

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

        row = np.zeros(n_vars, dtype=np.float64)
        n_neg = 0
        for lit in dedup:
            v = abs(lit) - 1
            if lit > 0:
                row[v] = 1.0
            else:
                row[v] = -1.0
                n_neg += 1
        rows.append(row)
        rhs.append(1.0 - float(n_neg))

    if not rows:
        return np.zeros((0, n_vars), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.vstack(rows), np.array(rhs, dtype=np.float64)


def is_lp_point_feasible(
    A: np.ndarray, b: np.ndarray, x: np.ndarray, tol: float = 1e-9
) -> bool:
    """Return True iff `0 <= x <= 1` and `A @ x >= b - tol`."""
    x_arr = np.asarray(x, dtype=np.float64)
    if np.any(x_arr < -tol) or np.any(x_arr > 1.0 + tol):
        return False
    if A.shape[0] == 0:
        return True
    return bool(np.all(A @ x_arr >= b - tol))


def exact_maxsat_ilp_opt(clauses: CNF, n_vars: int) -> int:
    """Compute exact 0/1 ILP MAX-SAT optimum (max satisfied clauses) via vectorized NumPy (`n <= 18`)."""
    if n_vars > 18:
        raise ValueError(f"exact_maxsat_ilp_opt limited to n_vars <= 18 (got {n_vars})")
    if not clauses:
        return 0
    n_states = 1 << n_vars
    idx = np.arange(n_states, dtype=np.uint32)
    sat_counts = np.zeros(n_states, dtype=np.int32)
    for cl in clauses:
        if not cl:
            continue
        cl_sat = np.zeros(n_states, dtype=bool)
        for lit in cl:
            bit = (idx >> (abs(lit) - 1)) & 1
            cl_sat |= (bit == 1) if lit > 0 else (bit == 0)
        sat_counts += cl_sat
    return int(np.max(sat_counts))


def generate_k3_2coloring_cnf() -> Tuple[CNF, int]:
    """Generate the provably UNSAT 2-Coloring CNF for triangle `K_3` (6 vars, 12 width-2 clauses)."""
    # Variable (v, c) = 2*v + c + 1 for v in {0, 1, 2}, c in {0, 1}
    def vid(v: int, c: int) -> int:
        return 2 * v + c + 1

    clauses: CNF = []
    # Every vertex has at least one of the 2 colors (width-2 clauses!)
    for v in range(3):
        clauses.append((vid(v, 0), vid(v, 1)))
        clauses.append((-vid(v, 0), -vid(v, 1)))
    # Adjacent vertices cannot share a color (width-2 clauses!)
    for u, v in ((0, 1), (1, 2), (0, 2)):
        for c in (0, 1):
            clauses.append((-vid(u, c), -vid(v, c)))
    return clauses, 6


def evaluate_half_integral_lp_trap(
    name: str,
    clauses: CNF,
    n_vars: int,
    compute_exact_maxsat: bool = True,
) -> Dict[str, object]:
    """Empirically verify the Half-Integral LP Trap (`x_i = 0.5`) against true 0/1 ILP SAT/UNSAT."""
    A, b = encode_cnf_to_lp(clauses, n_vars)
    x_half = np.full(n_vars, 0.5, dtype=np.float64)
    slacks = (A @ x_half - b) if A.shape[0] > 0 else np.array([0.0])
    min_slack = float(np.min(slacks))
    lp_half_feasible = is_lp_point_feasible(A, b, x_half)

    # Exact fractional MAX-SAT score at x = 0.5: min(1, clause_lhs)
    # Since LHS_a = sum_{pos} x_v + sum_{neg}(1 - x_v) = (A @ x)_a + |neg_a| = (A @ x - b)_a + 1
    lp_clause_vals = np.minimum(1.0, slacks + 1.0)
    lp_maxsat_score = float(np.sum(lp_clause_vals))

    sol, _stats = solve_cdcl(clauses, n_vars)
    ilp_sat = sol is not None

    min_clause_width = min((len(set(c)) for c in clauses), default=0)

    result: Dict[str, object] = {
        "instance": name,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "min_clause_width": min_clause_width,
        "lp_half_integral_feasible": lp_half_feasible,
        "lp_min_slack_at_half": round(min_slack, 6),
        "lp_fractional_clauses_satisfied": round(lp_maxsat_score, 4),
        "ilp_satisfiable": ilp_sat,
        "half_integral_trap_triggered": bool(lp_half_feasible and not ilp_sat),
    }

    if compute_exact_maxsat and n_vars <= 16:
        ilp_max = exact_maxsat_ilp_opt(clauses, n_vars)
        result["ilp_exact_maxsat"] = ilp_max
        result["unsat_clauses_at_ilp_opt"] = len(clauses) - ilp_max
        result["maxsat_lp_vs_ilp_ratio"] = round(lp_maxsat_score / max(1, ilp_max), 6)

    return result


# ---------------------------------------------------------------------------
# 3. Vertex Cover LP vs. 0/1 ILP Integrality Gap Analyzer
# ---------------------------------------------------------------------------


def make_cycle_graph(n: int) -> Tuple[int, List[Edge]]:
    """Return `(n, edges)` for the cycle graph `C_n`."""
    if n < 3:
        raise ValueError("Cycle graph requires n >= 3")
    return n, [(i, (i + 1) % n) for i in range(n)]


def make_complete_graph(n: int) -> Tuple[int, List[Edge]]:
    """Return `(n, edges)` for the complete graph `K_n`."""
    if n < 2:
        raise ValueError("Complete graph requires n >= 2")
    return n, [(i, j) for i in range(n) for j in range(i + 1, n)]


def solve_vertex_cover_lp_simplex(
    n_vertices: int, edges: Sequence[Edge]
) -> Dict[str, object]:
    """Solve Minimum Fractional Vertex Cover LP exactly via Strong Duality + Tableau Simplex.

    Primal LP (Vertex Cover):
        min  sum_{v in V} x_v
        s.t. x_u + x_v >= 1  for all (u, v) in E,   x_v >= 0.

    Dual LP (Maximum Fractional Matching — origin feasible, no Phase I required!):
        max  sum_{e in E} y_e
        s.t. sum_{e incident to v} y_e <= 1  for all v in V,   y_e >= 0.

    By Strong LP Duality, the optimal dual objective equals the optimal primal objective, and
    the simplex shadow prices `dual_y` of the Dual LP are the exact optimal primal Vertex Cover `x*`!
    """
    m_edges = len(edges)
    if m_edges == 0:
        return {
            "lp_opt": 0.0,
            "primal_x": [0.0] * n_vertices,
            "dual_edge_packing": [],
            "duality_gap": 0.0,
            "primal_feasible": True,
            "dual_feasible": True,
            "simplex_pivots": 0,
        }

    # Build vertex-edge incidence matrix B of shape (n_vertices, m_edges)
    B = np.zeros((n_vertices, m_edges), dtype=np.float64)
    for e_idx, (u, v) in enumerate(edges):
        B[u, e_idx] = 1.0
        B[v, e_idx] = 1.0

    c_dual = np.ones(m_edges, dtype=np.float64)
    b_dual = np.ones(n_vertices, dtype=np.float64)

    res = solve_standard_max_lp_simplex(c_dual, B, b_dual, pivot_rule="bland")
    assert res.status == "optimal", f"Unexpected Simplex status: {res.status}"

    y_edge = res.primal_x       # optimal fractional matching
    x_vertex = res.dual_y       # optimal fractional vertex cover!

    primal_obj = float(np.sum(x_vertex))
    dual_obj = float(np.sum(y_edge))
    duality_gap = abs(primal_obj - dual_obj)

    primal_ok = bool(
        np.all(x_vertex >= -1e-9)
        and all(x_vertex[u] + x_vertex[v] >= 1.0 - 1e-9 for u, v in edges)
    )
    dual_ok = bool(np.all(y_edge >= -1e-9) and np.all(B @ y_edge <= 1.0 + 1e-9))

    return {
        "lp_opt": round(primal_obj, 6),
        "primal_x": [round(float(v), 6) for v in x_vertex],
        "dual_edge_packing": [round(float(v), 6) for v in y_edge],
        "duality_gap": duality_gap,
        "primal_feasible": primal_ok,
        "dual_feasible": dual_ok,
        "simplex_pivots": res.pivots,
    }


def solve_vertex_cover_ilp_exact(n_vertices: int, edges: Sequence[Edge]) -> Tuple[int, List[int]]:
    """Solve exact 0/1 ILP Minimum Vertex Cover by exhaustive search (`n_vertices <= 18`)."""
    if n_vertices > 18:
        raise ValueError(f"solve_vertex_cover_ilp_exact limited to n <= 18 (got {n_vertices})")
    best_size = n_vertices + 1
    best_cover: List[int] = []
    for mask in range(1 << n_vertices):
        pop = mask.bit_count()
        if pop >= best_size:
            continue
        ok = True
        for u, v in edges:
            if not (((mask >> u) & 1) or ((mask >> v) & 1)):
                ok = False
                break
        if ok:
            best_size = pop
            best_cover = [v for v in range(n_vertices) if (mask >> v) & 1]
    return best_size, best_cover


def analyze_vertex_cover_gap(
    name: str, n_vertices: int, edges: Sequence[Edge]
) -> Dict[str, object]:
    """Compare Vertex Cover LP optimum vs. exact 0/1 ILP optimum and report the integrality gap."""
    lp_info = solve_vertex_cover_lp_simplex(n_vertices, edges)
    ilp_opt, ilp_cover = solve_vertex_cover_ilp_exact(n_vertices, edges)
    lp_opt = float(lp_info["lp_opt"])
    gap = (ilp_opt / lp_opt) if lp_opt > 0.0 else 1.0
    return {
        "graph": name,
        "n_vertices": n_vertices,
        "n_edges": len(edges),
        "lp_opt": lp_opt,
        "ilp_opt": ilp_opt,
        "integrality_gap": round(gap, 6),
        "duality_gap": float(lp_info["duality_gap"]),
        "primal_feasible": bool(lp_info["primal_feasible"]),
        "dual_feasible": bool(lp_info["dual_feasible"]),
        "simplex_pivots": int(lp_info["simplex_pivots"]),
        "ilp_witness_cover": ilp_cover,
    }


# ---------------------------------------------------------------------------
# 4. Klee-Minty Cube Simplex Pivot vs. Hirsch Polytope Diameter (d = 3..8)
# ---------------------------------------------------------------------------


def build_klee_minty_lp(
    d: int, base: float = 3.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct the `d`-dimensional Klee-Minty deformed cube LP (Chvátal / Klee-Minty form).

        maximize   sum_{j=1}^d  base^(d - j) * x_j
        subject to 2 * sum_{k=1}^{i-1} base^(i - k) * x_k + x_i <= (base^2)^(i - 1)   (i = 1..d)
                   x_1, ..., x_d >= 0

    With `base = 3.0`, all entries stay well within exact float64 precision for `d <= 12`
    (`9^7 = 4,782,969` at `d = 8`). Combinatorially isomorphic to the `d`-hypercube `[0, 1]^d`
    (exact graph diameter = `d`, optimal vertex `(0, ..., 0, (base^2)^(d-1))` is 1 single edge
    from the origin!), yet Dantzig's largest-coefficient pivot rule visits all `2^d` vertices
    in exactly `2^d - 1` pivots!
    """
    if d < 1:
        raise ValueError("Klee-Minty dimension d must be >= 1")
    if base <= 2.0:
        raise ValueError("Klee-Minty base must be > 2.0 for strict Dantzig worst-case path")

    c = np.array([base ** (d - 1 - j) for j in range(d)], dtype=np.float64)
    A = np.zeros((d, d), dtype=np.float64)
    b = np.zeros(d, dtype=np.float64)

    for i in range(d):
        for k in range(i):
            A[i, k] = 2.0 * (base ** (i - k))
        A[i, i] = 1.0
        b[i] = (base ** 2) ** i

    return c, A, b


def run_klee_minty_demo(d: int, base: float = 3.0) -> Dict[str, object]:
    """Run Dantzig vs. Bland Simplex on the `d`-dimensional Klee-Minty cube and compare to Hirsch diameter."""
    c, A, b = build_klee_minty_lp(d, base=base)
    dantzig_res = solve_standard_max_lp_simplex(
        c, A, b, pivot_rule="dantzig", max_pivots=(1 << (d + 2)), record_path=(d <= 4)
    )
    bland_res = solve_standard_max_lp_simplex(
        c, A, b, pivot_rule="bland", max_pivots=(1 << (d + 2)), record_path=False
    )

    expected_opt = float((base ** 2) ** (d - 1))
    expected_dantzig_pivots = (1 << d) - 1

    # Verify optimal vertex is (0, ..., 0, expected_opt)
    expected_vertex = np.zeros(d, dtype=np.float64)
    expected_vertex[-1] = expected_opt

    out: Dict[str, object] = {
        "dimension_d": d,
        "num_vertices_2_pow_d": 1 << d,
        "hirsch_graph_diameter": d,
        "shortest_edge_path_origin_to_opt": 1,
        "dantzig_simplex_pivots": dantzig_res.pivots,
        "expected_worst_case_2_pow_d_minus_1": expected_dantzig_pivots,
        "hit_exact_exponential_bound": dantzig_res.pivots == expected_dantzig_pivots,
        "bland_simplex_pivots": bland_res.pivots,
        "optimal_value": round(dantzig_res.optimal_value, 4),
        "expected_optimal_value": expected_opt,
        "vertex_matches_exact_optimum": bool(
            np.allclose(dantzig_res.primal_x, expected_vertex, atol=1e-6)
        ),
        "pivot_blowup_over_diameter": round(dantzig_res.pivots / d, 2),
    }
    if d <= 4 and dantzig_res.visited_vertices is not None:
        out["sample_visited_vertices"] = [
            [round(v, 2) for v in pt] for pt in dantzig_res.visited_vertices
        ]
    return out


# ---------------------------------------------------------------------------
# 5. Master Track 5 Experiment Runner
# ---------------------------------------------------------------------------


def run_track5_experiments() -> Dict[str, object]:
    """Run all Track 5 experiments and return a clean JSON-serializable summary dict."""
    # A. Half-Integral LP Trap on provably UNSAT formulas
    php3_cnf, php3_n = generate_php(3)
    php5_cnf, php5_n = generate_php(5)
    k3_cnf, k3_n = generate_k3_2coloring_cnf()

    # Find a guaranteed UNSAT random 3-SAT instance at alpha = 6.0, n = 14
    rand_unsat_seed = 42
    rand_unsat_cnf = generate_random_3sat(14, ratio=6.0, seed=rand_unsat_seed)
    while solve_cdcl(rand_unsat_cnf, 14)[0] is not None:
        rand_unsat_seed += 1
        rand_unsat_cnf = generate_random_3sat(14, ratio=6.0, seed=rand_unsat_seed)

    half_integral_trap = [
        evaluate_half_integral_lp_trap("K3_2Coloring", k3_cnf, k3_n, compute_exact_maxsat=True),
        evaluate_half_integral_lp_trap("PHP_3", php3_cnf, php3_n, compute_exact_maxsat=True),
        evaluate_half_integral_lp_trap("PHP_5", php5_cnf, php5_n, compute_exact_maxsat=False),
        evaluate_half_integral_lp_trap(
            f"Random_3SAT_n14_alpha6.0_seed{rand_unsat_seed}",
            rand_unsat_cnf,
            14,
            compute_exact_maxsat=True,
        ),
    ]

    # B. Vertex Cover LP vs. 0/1 ILP Integrality Gaps
    vc_graphs: List[Tuple[str, int, List[Edge]]] = [
        ("C4_bipartite_control", *make_cycle_graph(4)),
        ("C3_odd_cycle", *make_cycle_graph(3)),
        ("C5_odd_cycle", *make_cycle_graph(5)),
        ("C7_odd_cycle", *make_cycle_graph(7)),
        ("K4_clique", *make_complete_graph(4)),
        ("K5_clique", *make_complete_graph(5)),
        ("K6_clique", *make_complete_graph(6)),
    ]
    vertex_cover_gaps = [
        analyze_vertex_cover_gap(name, n_v, edges) for name, n_v, edges in vc_graphs
    ]

    # C. Klee-Minty Cube Simplex Pivot vs. Hirsch Diameter (d = 3..8)
    klee_minty = [run_klee_minty_demo(d, base=3.0) for d in range(3, 9)]

    return {
        "track": "track5_lp_vs_ilp_sat",
        "half_integral_lp_trap": half_integral_trap,
        "vertex_cover_integrality_gaps": vertex_cover_gaps,
        "klee_minty_simplex_vs_diameter": klee_minty,
    }
