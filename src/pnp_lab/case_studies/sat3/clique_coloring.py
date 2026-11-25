"""Hypothesis H-017: Pudlák (1997) Clique-Coloring `CC(n, k, c)` & Polynomial Extended Resolution Proof.

Visual Mental Model ("Breaking Cutting Planes' Exponential Wall with Bilinear Sub-Circuits"):
- The Clique-Coloring formula `CC(n, k, c)` asserts that an `n`-vertex graph simultaneously:
    1. Contains a `k`-clique (`k` distinct vertices `q(i, u)` with all pairwise edges `e(u, v)` present), AND
    2. Is properly `c`-colorable (`r(u, a)` assigns every vertex a color with no monochromatic edge).
- Control group (`c = k`): **SAT** (take any `K_k` subgraph and color its `k` vertices with distinct colors).
- Pigeonhole contradiction (`c = k - 1`, `n >= k >= 2`): **UNSAT**!
- **Proof-Complexity Separation (Pudlák 1997; Cook 1976):**
    - Pure **Resolution** (and therefore every standard CDCL SAT solver) requires exponential size.
    - **Cutting Planes** (even though CP easily crushes `PHP_n` in polynomial size!) ALSO requires
      exponential size `2^(Omega((n / log n)^(1/3)))` on `CC(n, k, k - 1)` (Pudlák 1997, via
      monotone real-circuit interpolation)!
    - **Extended Resolution** shatters the barrier in polynomial size by introducing bilinear
      Tseitin composite variables:
          `m(i, u, a) <-> q(i, u) AND r(u, a)`          ("clique slot i sits on vertex u with color a")
          `p(i, a)    <-> OR_{u=0}^{n-1} m(i, u, a)`    ("clique slot i receives color a")
      deriving EVERY clause of `PHP_{k-1}` over the `p(i, a)` variables via verified binary
      Resolution steps, and then chaining Cook's (1976) polynomial Extended Resolution refutation
      of `PHP_{k-1}` to derive the empty clause `()`!
"""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

from pnp_lab.case_studies.sat3.extended_resolution import (
    ExtDef,
    ExtResStep,
    ExtResTrace,
    generate_cook_php_proof,
    verify_ext_res_trace,
)
from pnp_lab.case_studies.sat3.proof_bridge import ResolutionStep, _canonical_clause
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.core.types import CNF, Clause


# ---------------------------------------------------------------------------
# 1. Pudlák (1997) Clique-Coloring CNF Generator `CC(n, k, c)`
# ---------------------------------------------------------------------------


def generate_clique_coloring(
    n_vertices: int,
    k_clique: int,
    c_colors: int,
) -> Tuple[CNF, int, Dict[str, object]]:
    """Generate the Pudlák (1997) Clique-Coloring CNF formula `CC(n, k, c)`.

    Variables (1-indexed):
      - `e(u, v)` for `0 <= u < v < n_vertices`        (edge between vertices u and v)
      - `q(i, u)` for `0 <= i < k_clique`, `0 <= u < n` (vertex u is the i-th clique member)
      - `r(u, a)` for `0 <= u < n`, `0 <= a < c_colors` (vertex u receives color a)

    Clauses:
      1. Clique existence:     `(q(i, 0), ..., q(i, n - 1))` for `i in 0..k-1`
      2. Clique distinctness:  `(-q(i, u), -q(j, u))` for `0 <= i < j < k`, `u in 0..n-1`
      3. Clique edges exist:   `(-q(i, u), -q(j, v), e(min(u, v), max(u, v)))`
                               for `0 <= i < j < k`, `u != v`
      4. Color existence:      `(r(u, 0), ..., r(u, c - 1))` for `u in 0..n-1`
      5. Proper coloring:      `(-e(u, v), -r(u, a), -r(v, a))`
                               for `0 <= u < v < n`, `a in 0..c-1`

    Returns:
      `(clauses, n_vars, metadata)` where `metadata` stores variable maps (`e_vars`, `q_vars`,
      `r_vars`) and exact clause-index lookup tables for each clause family.
    """
    if n_vertices < 1 or k_clique < 1 or c_colors < 1:
        raise ValueError(
            "generate_clique_coloring requires n_vertices >= 1, k_clique >= 1, c_colors >= 1"
        )

    next_var = 1
    e_vars: Dict[Tuple[int, int], int] = {}
    for u in range(n_vertices):
        for v in range(u + 1, n_vertices):
            e_vars[(u, v)] = next_var
            next_var += 1

    q_vars: Dict[Tuple[int, int], int] = {}
    for i in range(k_clique):
        for u in range(n_vertices):
            q_vars[(i, u)] = next_var
            next_var += 1

    r_vars: Dict[Tuple[int, int], int] = {}
    for u in range(n_vertices):
        for a in range(c_colors):
            r_vars[(u, a)] = next_var
            next_var += 1

    n_vars = next_var - 1
    clauses: CNF = []

    # 1. Every clique slot i chooses at least one vertex
    clique_exists_idx: List[int] = []
    for i in range(k_clique):
        clique_exists_idx.append(len(clauses))
        clauses.append(tuple(q_vars[(i, u)] for u in range(n_vertices)))

    # 2. Distinctness of clique members
    clique_distinct_idx: Dict[Tuple[int, int, int], int] = {}
    for i in range(k_clique):
        for j in range(i + 1, k_clique):
            for u in range(n_vertices):
                clique_distinct_idx[(i, j, u)] = len(clauses)
                clauses.append((-q_vars[(i, u)], -q_vars[(j, u)]))

    # 3. Clique edges exist
    clique_edge_idx: Dict[Tuple[int, int, int, int], int] = {}
    for i in range(k_clique):
        for j in range(i + 1, k_clique):
            for u in range(n_vertices):
                for v in range(n_vertices):
                    if u == v:
                        continue
                    u0, v0 = (u, v) if u < v else (v, u)
                    clique_edge_idx[(i, j, u, v)] = len(clauses)
                    clauses.append((-q_vars[(i, u)], -q_vars[(j, v)], e_vars[(u0, v0)]))

    # 4. Every vertex has at least one color
    color_exists_idx: List[int] = []
    for u in range(n_vertices):
        color_exists_idx.append(len(clauses))
        clauses.append(tuple(r_vars[(u, a)] for a in range(c_colors)))

    # 5. Proper coloring: adjacent vertices cannot share a color
    proper_color_idx: Dict[Tuple[int, int, int], int] = {}
    for u in range(n_vertices):
        for v in range(u + 1, n_vertices):
            for a in range(c_colors):
                proper_color_idx[(u, v, a)] = len(clauses)
                clauses.append((-e_vars[(u, v)], -r_vars[(u, a)], -r_vars[(v, a)]))

    meta: Dict[str, object] = {
        "n_vertices": n_vertices,
        "k_clique": k_clique,
        "c_colors": c_colors,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "e_vars": e_vars,
        "q_vars": q_vars,
        "r_vars": r_vars,
        "clause_indices": {
            "clique_exists": clique_exists_idx,
            "clique_distinct": clique_distinct_idx,
            "clique_edge": clique_edge_idx,
            "color_exists": color_exists_idx,
            "proper_color": proper_color_idx,
        },
    }
    return clauses, n_vars, meta


# ---------------------------------------------------------------------------
# 2. Polynomial-Size Extended Resolution Refutation of `CC(n, k, k - 1)`
# ---------------------------------------------------------------------------


def generate_ext_res_clique_coloring_proof(
    n_vertices: int,
    k_clique: int,
) -> Tuple[CNF, int, ExtResTrace]:
    """Construct a polynomial-size Extended Resolution refutation of `CC(n, k, k - 1)`.

    Proof architecture:
      1. Introduce bilinear AND-extensions `m(i, u, a) <-> q(i, u) AND r(u, a)` for
         `i in 0..k-1`, `u in 0..n-1`, `a in 0..k-2`.
      2. Introduce binary OR-chain extensions `s(i, a, u) <-> s(i, a, u - 1) OR m(i, u, a)`
         with `s(i, a, 0) = m(i, 0, a)` and `p(i, a) = s(i, a, n - 1)`.
      3. Derive every pigeon-at-least-one clause `(p(i, 0), ..., p(i, k - 2))` via binary
         Resolution from `clique_exists[i]`, `color_exists[u]`, and the `m`/`p` definitions.
      4. Derive every hole-at-most-one clause `(-p(i, a), -p(j, a))` for `i < j` by proving
         `(-m(i, u, a), -m(j, v, a))` for all pairs `(u, v)` (via `clique_distinct` when
         `u == v`, and via `clique_edge` + `proper_color` when `u != v`) and folding across
         both OR-chains.
      5. Chain Cook's (1976) Extended Resolution refutation of `PHP_{k - 1}` over the
         derived `p(i, a)` clauses to reach the empty clause `()`.

    Returns:
      `(clauses, n_vars, trace)` with `verify_ext_res_trace(clauses, n_vars, trace) == True`.
    """
    if k_clique < 2:
        raise ValueError("generate_ext_res_clique_coloring_proof requires k_clique >= 2")
    if n_vertices < 1:
        raise ValueError("generate_ext_res_clique_coloring_proof requires n_vertices >= 1")

    c_colors = k_clique - 1
    clauses, n_vars, meta = generate_clique_coloring(n_vertices, k_clique, c_colors)

    e_vars: Dict[Tuple[int, int], int] = meta["e_vars"]  # type: ignore[assignment]
    q_vars: Dict[Tuple[int, int], int] = meta["q_vars"]  # type: ignore[assignment]
    r_vars: Dict[Tuple[int, int], int] = meta["r_vars"]  # type: ignore[assignment]
    c_idx: Dict[str, object] = meta["clause_indices"]  # type: ignore[assignment]
    clique_exists_idx: List[int] = c_idx["clique_exists"]  # type: ignore[assignment]
    clique_distinct_idx: Dict[Tuple[int, int, int], int] = c_idx["clique_distinct"]  # type: ignore[assignment]
    clique_edge_idx: Dict[Tuple[int, int, int, int], int] = c_idx["clique_edge"]  # type: ignore[assignment]
    color_exists_idx: List[int] = c_idx["color_exists"]  # type: ignore[assignment]
    proper_color_idx: Dict[Tuple[int, int, int], int] = c_idx["proper_color"]  # type: ignore[assignment]

    db: List[Clause] = [tuple(c) for c in clauses]
    steps: List[ExtResStep] = []
    next_var = n_vars + 1
    n_ext_vars = 0
    n_res_steps = 0

    def add_ext(op: str, a: int, b: int) -> Tuple[int, int, int, int]:
        """Append fresh Tseitin `ExtDef` and return `(var_id, idx_c1, idx_c2, idx_c3)`."""
        nonlocal next_var, n_ext_vars
        z = next_var
        next_var += 1
        n_ext_vars += 1
        ext = ExtDef(var=z, op=op, a=a, b=b)
        steps.append(ext)
        base = len(db)
        c1, c2, c3 = ext.defining_clauses()
        db.append(c1)
        db.append(c2)
        db.append(c3)
        return z, base, base + 1, base + 2

    def resolve(pivot: int, idx1: int, idx2: int) -> int:
        """Emit exact binary resolution of `db[idx1]` (contains `pivot`) & `db[idx2]` (`-pivot`)."""
        nonlocal n_res_steps
        c1 = db[idx1]
        c2 = db[idx2]
        assert pivot in c1 and (-pivot) in c2, (
            f"Resolution pivot mismatch: pivot={pivot}, c1={c1}, c2={c2}"
        )
        res = _canonical_clause(
            [l for l in c1 if l != pivot] + [l for l in c2 if l != -pivot]
        )
        new_idx = len(db)
        db.append(res)
        steps.append(ResolutionStep(pivot=pivot, idx1=idx1, idx2=idx2, resolvent=res))
        n_res_steps += 1
        return new_idx

    # -----------------------------------------------------------------------
    # Phase 1: Bilinear Tseitin extensions m(i, u, a) and OR-chain p(i, a)
    # -----------------------------------------------------------------------
    m_var: Dict[Tuple[int, int, int], int] = {}
    m_def1: Dict[Tuple[int, int, int], int] = {}  # (m, -q, -r)
    m_def2: Dict[Tuple[int, int, int], int] = {}  # (-m, q)
    m_def3: Dict[Tuple[int, int, int], int] = {}  # (-m, r)

    for i in range(k_clique):
        for u in range(n_vertices):
            for a in range(c_colors):
                mv, d1, d2, d3 = add_ext("AND", q_vars[(i, u)], r_vars[(u, a)])
                m_var[(i, u, a)] = mv
                m_def1[(i, u, a)] = d1
                m_def2[(i, u, a)] = d2
                m_def3[(i, u, a)] = d3

    s_var: Dict[Tuple[int, int, int], int] = {}
    s_def1: Dict[Tuple[int, int, int], int] = {}  # (-s_u, s_{u-1}, m_u)
    s_def2: Dict[Tuple[int, int, int], int] = {}  # (s_u, -s_{u-1})
    s_def3: Dict[Tuple[int, int, int], int] = {}  # (s_u, -m_u)
    p_var: Dict[Tuple[int, int], int] = {}

    for i in range(k_clique):
        for a in range(c_colors):
            s_var[(i, a, 0)] = m_var[(i, 0, a)]
            for u in range(1, n_vertices):
                sv, d1, d2, d3 = add_ext("OR", s_var[(i, a, u - 1)], m_var[(i, u, a)])
                s_var[(i, a, u)] = sv
                s_def1[(i, a, u)] = d1
                s_def2[(i, a, u)] = d2
                s_def3[(i, a, u)] = d3
            p_var[(i, a)] = s_var[(i, a, n_vertices - 1)]

    # -----------------------------------------------------------------------
    # Phase 2: Derive PHP_{k-1} pigeon clauses (p(i, 0), ..., p(i, c - 1))
    # -----------------------------------------------------------------------
    # First derive upward implication clauses (-m(i, u, a), p(i, a)) when n_vertices >= 2.
    m_implies_p: Dict[Tuple[int, int, int], int] = {}
    if n_vertices >= 2:
        for i in range(k_clique):
            for a in range(c_colors):
                # Chain (p(i, a), -s(i, a, u)) downward from u = n - 2 down to 0
                s_implies_p: Dict[int, int] = {}
                s_implies_p[n_vertices - 2] = s_def2[(i, a, n_vertices - 1)]
                for u in range(n_vertices - 3, -1, -1):
                    s_implies_p[u] = resolve(
                        s_var[(i, a, u + 1)],
                        s_def2[(i, a, u + 1)],
                        s_implies_p[u + 1],
                    )
                # u = 0: s(i, a, 0) == m(i, 0, a)
                m_implies_p[(i, 0, a)] = s_implies_p[0]
                # 1 <= u <= n - 2: resolve (s_u, -m_u) with (p, -s_u)
                for u in range(1, n_vertices - 1):
                    m_implies_p[(i, u, a)] = resolve(
                        s_var[(i, a, u)],
                        s_def3[(i, a, u)],
                        s_implies_p[u],
                    )
                # u = n - 1: (p(i, a), -m(i, n - 1, a)) is directly s_def3[(i, a, n - 1)]
                m_implies_p[(i, n_vertices - 1, a)] = s_def3[(i, a, n_vertices - 1)]

    pigeon_idx: List[int] = []
    for i in range(k_clique):
        # For each vertex u, derive (-q(i, u), p(i, 0), ..., p(i, c - 1))
        q_implies_some_p: List[int] = []
        for u in range(n_vertices):
            cur = color_exists_idx[u]  # (r(u, 0), ..., r(u, c - 1))
            for a in range(c_colors):
                if n_vertices >= 2:
                    # (m, -q, -r) + (p, -m) -> (-q, -r, p)
                    bridge = resolve(
                        m_var[(i, u, a)],
                        m_def1[(i, u, a)],
                        m_implies_p[(i, u, a)],
                    )
                else:
                    # n == 1: p(i, a) == m(i, 0, a), so m_def1 is already (p, -q, -r)
                    bridge = m_def1[(i, u, a)]
                cur = resolve(r_vars[(u, a)], cur, bridge)
            q_implies_some_p.append(cur)

        # Eliminate q(i, 0) .. q(i, n - 1) from clique_exists[i] -> (p(i, 0), ..., p(i, c - 1))
        pig_cur = clique_exists_idx[i]
        for u in range(n_vertices):
            pig_cur = resolve(q_vars[(i, u)], pig_cur, q_implies_some_p[u])
        pigeon_idx.append(pig_cur)

    # -----------------------------------------------------------------------
    # Phase 3: Derive PHP_{k-1} hole exclusion clauses (-p(i, a), -p(j, a))
    # -----------------------------------------------------------------------
    hole_idx: Dict[Tuple[int, int, int], int] = {}
    for a in range(c_colors):
        for i in range(k_clique):
            for j in range(i + 1, k_clique):
                # Step 3A + 3B: For each u in 0..n-1, derive (-m(i, u, a), -p(j, a))
                u_vs_pj: List[int] = []
                for u in range(n_vertices):
                    pair_excl: List[int] = []
                    for v in range(n_vertices):
                        if u == v:
                            # (-m(i, u, a), q(i, u)) + (-q(i, u), -q(j, u)) -> (-m(i, u, a), -q(j, u))
                            t1 = resolve(
                                q_vars[(i, u)],
                                m_def2[(i, u, a)],
                                clique_distinct_idx[(i, j, u)],
                            )
                            # (-m(j, u, a), q(j, u)) + t1 -> (-m(i, u, a), -m(j, u, a))
                            t2 = resolve(q_vars[(j, u)], m_def2[(j, u, a)], t1)
                            pair_excl.append(t2)
                        else:
                            u0, v0 = (u, v) if u < v else (v, u)
                            # (-q(i,u), -q(j,v), e(u0,v0)) + (-e(u0,v0), -r(u0,a), -r(v0,a))
                            # -> (-q(i,u), -q(j,v), -r(u,a), -r(v,a))
                            t1 = resolve(
                                e_vars[(u0, v0)],
                                clique_edge_idx[(i, j, u, v)],
                                proper_color_idx[(u0, v0, a)],
                            )
                            # Collapse q(i, u), r(u, a), q(j, v), r(v, a) via m_def2 / m_def3
                            t2 = resolve(q_vars[(i, u)], m_def2[(i, u, a)], t1)
                            t3 = resolve(r_vars[(u, a)], m_def3[(i, u, a)], t2)
                            t4 = resolve(q_vars[(j, v)], m_def2[(j, v, a)], t3)
                            t5 = resolve(r_vars[(v, a)], m_def3[(j, v, a)], t4)
                            pair_excl.append(t5)

                    # Fold v = 0..n-1 across s(j, a, v) OR-chain -> (-m(i, u, a), -p(j, a))
                    cur_v = pair_excl[0]
                    for v in range(1, n_vertices):
                        r1 = resolve(s_var[(j, a, v - 1)], s_def1[(j, a, v)], cur_v)
                        cur_v = resolve(m_var[(j, v, a)], r1, pair_excl[v])
                    u_vs_pj.append(cur_v)

                # Step 3C: Fold u = 0..n-1 across s(i, a, u) OR-chain -> (-p(i, a), -p(j, a))
                cur_u = u_vs_pj[0]
                for u in range(1, n_vertices):
                    r1 = resolve(s_var[(i, a, u - 1)], s_def1[(i, a, u)], cur_u)
                    cur_u = resolve(m_var[(i, u, a)], r1, u_vs_pj[u])
                hole_idx[(i, j, a)] = cur_u

    # -----------------------------------------------------------------------
    # Phase 4: Chain Cook's (1976) PHP_{k-1} Extended Resolution Refutation
    # -----------------------------------------------------------------------
    php_clauses, php_n_vars, php_trace = generate_cook_php_proof(c_colors)

    # Map PHP_{k-1} variables 1..k*c -> p_var[(i, a)]
    var_map: Dict[int, int] = {}
    for i in range(k_clique):
        for a in range(c_colors):
            var_map[i * c_colors + a + 1] = p_var[(i, a)]
    assert len(var_map) == php_n_vars

    def map_lit(lit: int) -> int:
        return var_map[lit] if lit > 0 else -var_map[-lit]

    # Map initial PHP_{k-1} clause indices to our derived pigeon/hole clauses
    clause_map: List[int] = list(pigeon_idx)
    for a in range(c_colors):
        for i1 in range(k_clique):
            for i2 in range(i1 + 1, k_clique):
                clause_map.append(hole_idx[(i1, i2, a)])
    assert len(clause_map) == len(php_clauses)

    # Replay every step of Cook's PHP_{k-1} trace in our database
    for step in php_trace.steps:
        if isinstance(step, ExtDef):
            z, d1, d2, d3 = add_ext(step.op, map_lit(step.a), map_lit(step.b))
            var_map[step.var] = z
            clause_map.extend((d1, d2, d3))
        else:
            new_idx = resolve(
                map_lit(step.pivot),
                clause_map[step.idx1],
                clause_map[step.idx2],
            )
            clause_map.append(new_idx)

    assert db[-1] == (), f"Expected empty clause at end of CC proof, got {db[-1]}"

    trace = ExtResTrace(
        steps=tuple(steps),
        n_input_vars=n_vars,
        n_ext_vars=n_ext_vars,
        n_res_steps=n_res_steps,
        n_total_clauses=len(db),
    )
    return clauses, n_vars, trace


# ---------------------------------------------------------------------------
# 3. H-017 Benchmark Runner: Extended Resolution vs. CDCL + SAT Control Group
# ---------------------------------------------------------------------------


def run_h017_clique_coloring_experiments(
    unsat_specs: Sequence[Tuple[int, int]] = (
        (4, 3),
        (5, 3),
        (5, 4),
        (6, 4),
        (7, 5),
    ),
    sat_control_specs: Sequence[Tuple[int, int]] = (
        (4, 3),
        (5, 4),
    ),
    cdcl_max_k: int = 4,
) -> Dict[str, object]:
    """Benchmark Pudlák's `CC(n, k, k-1)` under Extended Resolution vs. pure CDCL, plus SAT controls."""
    unsat_rows: List[Dict[str, object]] = []

    for n_vertices, k_clique in unsat_specs:
        c_colors = k_clique - 1
        t0 = time.perf_counter()
        clauses, n_vars, trace = generate_ext_res_clique_coloring_proof(n_vertices, k_clique)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        verified = verify_ext_res_trace(clauses, n_vars, trace)
        ver_ms = (time.perf_counter() - t1) * 1000.0

        rec: Dict[str, object] = {
            "instance": f"CC({n_vertices}, {k_clique}, {c_colors})",
            "n_vertices": n_vertices,
            "k_clique": k_clique,
            "c_colors": c_colors,
            "input_vars": n_vars,
            "input_clauses": len(clauses),
            "ext_vars": trace.n_ext_vars,
            "resolution_steps": trace.n_res_steps,
            "total_trace_steps": len(trace.steps),
            "total_db_clauses": trace.n_total_clauses,
            "ext_res_gen_ms": round(gen_ms, 3),
            "ext_res_verify_ms": round(ver_ms, 3),
            "ext_res_verified": verified,
        }

        if k_clique <= cdcl_max_k:
            tc0 = time.perf_counter()
            sol, cstats = solve_cdcl(clauses, n_vars)
            cdcl_ms = (time.perf_counter() - tc0) * 1000.0
            rec["cdcl_unsat"] = sol is None
            rec["cdcl_conflicts"] = int(cstats.get("conflicts", 0))
            rec["cdcl_decisions"] = int(cstats.get("decisions", 0))
            rec["cdcl_ms"] = round(cdcl_ms, 3)

        unsat_rows.append(rec)

    sat_rows: List[Dict[str, object]] = []
    for n_vertices, k_clique in sat_control_specs:
        clauses, n_vars, _ = generate_clique_coloring(n_vertices, k_clique, k_clique)
        ts0 = time.perf_counter()
        sol, cstats = solve_cdcl(clauses, n_vars)
        cdcl_ms = (time.perf_counter() - ts0) * 1000.0
        sat_verified = sol is not None and verify_solution(clauses, sol)
        sat_rows.append(
            {
                "instance": f"CC({n_vertices}, {k_clique}, {k_clique})",
                "n_vertices": n_vertices,
                "k_clique": k_clique,
                "c_colors": k_clique,
                "input_vars": n_vars,
                "input_clauses": len(clauses),
                "cdcl_sat": sol is not None,
                "verifier_passed": sat_verified,
                "cdcl_conflicts": int(cstats.get("conflicts", 0)),
                "cdcl_ms": round(cdcl_ms, 3),
            }
        )

    return {
        "hypothesis": "H-017_pudlak1997_clique_coloring_ext_res",
        "proof_complexity_hierarchy": {
            "pure_resolution_cdcl": "2^(Omega(k)) exponential lower bound on CC(n, k, k-1)",
            "cutting_planes": "2^(Omega((n / log n)^(1/3))) exponential lower bound (Pudlak 1997)",
            "extended_resolution": "O(n^2 * k^3 + k^4) polynomial-size verified refutation via bilinear Tseitin reduction to PHP_{k-1}",
        },
        "all_unsat_verified": all(bool(r["ext_res_verified"]) for r in unsat_rows),
        "all_sat_controls_verified": all(bool(r["verifier_passed"]) for r in sat_rows),
        "unsat_benchmarks": unsat_rows,
        "sat_controls": sat_rows,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_h017_clique_coloring_experiments(), indent=2))
