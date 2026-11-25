"""Comprehensive unit, parity, and invariant tests for the exploration modules.

Covers:
1. Proof Complexity Hard Instances (`hard_instances.py`): PHP_n, Tseitin cycle & 3-regular.
2. Randomized Local Search (`walksat.py`): SAT witness verification & UNSAT incompleteness.
3. Hybrid Parity-CDCL (`hybrid_parity.py`): XOR block extraction, O(n^3) GF(2) Tseitin
   refutation, pure-XOR SAT, mixed formulas, and 50-seed parity vs. Matmul & DPLL.
4. Algebraic VP vs. VNP (`det_vs_perm.py`): Determinant, Ryser vs. naive Permanent parity,
   Godsil-Gutman Monte Carlo estimator, Schwartz-Zippel PIT, and characteristic-2 collapse.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic import (
    determinant_exact,
    permanent_godsil_gutman_mc,
    permanent_naive,
    permanent_ryser,
    schwartz_zippel_pit,
    verify_det_eq_perm_mod2,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_random_3sat,
    generate_random_3xorsat,
)
from pnp_lab.case_studies.sat3.hard_instances import (
    generate_php,
    generate_tseitin_3regular,
    generate_tseitin_cycle,
    xor_equation_to_cnf,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
from pnp_lab.case_studies.sat3.solvers.hybrid_parity import (
    extract_xor_groups,
    solve_hybrid_parity,
)
from pnp_lab.case_studies.sat3.solvers.matmul import solve_matmul
from pnp_lab.case_studies.sat3.solvers.walksat import solve_walksat
from pnp_lab.case_studies.sat3.solvers.xor_gauss import solve_xor_gauss
from pnp_lab.case_studies.sat3.verifier import verify_solution, verify_xor_solution


# ---------------------------------------------------------------------------
# 1. Hard Instances: Pigeonhole Principle (PHP_n) & Tseitin Parity Formulas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_holes", [1, 2, 3, 4])
def test_php_structure_and_unsat(n_holes: int) -> None:
    clauses, n_vars = generate_php(n_holes)
    n_pigeons = n_holes + 1
    assert n_vars == n_pigeons * n_holes
    expected_clauses = n_pigeons + n_holes * (n_pigeons * (n_pigeons - 1) // 2)
    assert len(clauses) == expected_clauses

    sol_cdcl, _ = solve_cdcl(clauses, n_vars)
    assert sol_cdcl is None, f"PHP_{n_holes} must be UNSAT"
    if n_holes <= 3:
        sol_mm, _ = solve_matmul(clauses, n_vars)
        assert sol_mm is None


def test_php_invalid_n() -> None:
    with pytest.raises(ValueError):
        generate_php(0)


@pytest.mark.parametrize("n_vertices", [3, 5, 8])
def test_tseitin_cycle_structure_and_unsat(n_vertices: int) -> None:
    clauses, equations, n_vars = generate_tseitin_cycle(n_vertices)
    assert n_vars == n_vertices
    assert len(equations) == n_vertices
    assert len(clauses) == 2 * n_vertices
    # Sum of charges must be odd -> UNSAT
    assert sum(rhs for _, rhs in equations) % 2 == 1
    # Every edge variable appears in exactly 2 vertex equations
    counts = {v: 0 for v in range(1, n_vars + 1)}
    for vs, _ in equations:
        assert len(vs) == 2
        for v in vs:
            counts[v] += 1
    assert all(c == 2 for c in counts.values())

    assert solve_xor_gauss(equations, n_vars) is None
    sol_cdcl, _ = solve_cdcl(clauses, n_vars)
    assert sol_cdcl is None


@pytest.mark.parametrize("n_vertices", [6, 8, 10, 12])
def test_tseitin_3regular_structure_and_unsat(n_vertices: int) -> None:
    clauses, equations, n_vars = generate_tseitin_3regular(n_vertices, seed=42 + n_vertices)
    assert n_vars == 3 * n_vertices // 2
    assert len(equations) == n_vertices
    assert len(clauses) == 4 * n_vertices
    assert sum(rhs for _, rhs in equations) % 2 == 1

    # Every vertex has degree 3 and every edge variable appears in exactly 2 equations
    counts = {v: 0 for v in range(1, n_vars + 1)}
    for vs, _ in equations:
        assert len(vs) == 3
        assert len(set(vs)) == 3
        for v in vs:
            counts[v] += 1
    assert all(c == 2 for c in counts.values())

    # Exact CNF <-> XOR equivalence check on n=6 (2^9 = 512 assignments)
    if n_vertices == 6:
        # Remove one vertex equation to get a satisfiable system and check every truth table row
        sub_eqs = equations[:-1]
        sub_clauses = clauses[:-4]
        for bits in itertools.product((False, True), repeat=n_vars):
            asgn = {i + 1: bits[i] for i in range(n_vars)}
            assert verify_solution(sub_clauses, asgn) == verify_xor_solution(sub_eqs, asgn)

    assert solve_xor_gauss(equations, n_vars) is None
    sol_cdcl, _ = solve_cdcl(clauses, n_vars)
    assert sol_cdcl is None


def test_tseitin_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        generate_tseitin_cycle(2)
    with pytest.raises(ValueError):
        generate_tseitin_3regular(4)
    with pytest.raises(ValueError):
        generate_tseitin_3regular(7)


# ---------------------------------------------------------------------------
# 2. WalkSAT Randomized Local Search
# ---------------------------------------------------------------------------


def test_walksat_solves_satisfiable_random_3sat_and_verifies() -> None:
    solved = 0
    for seed in range(10):
        clauses = generate_random_3sat(n_vars=20, ratio=3.2, seed=500 + seed)
        sol_ws, stats = solve_walksat(clauses, 20, max_flips=10000, noise=0.4, seed=seed)
        if sol_ws is not None:
            assert verify_solution(clauses, sol_ws)
            assert stats["unsat_clauses_end"] == 0
            assert stats["flips"] >= 0
            solved += 1
    # At alpha=3.2 (well below threshold), WalkSAT should solve almost all/all instances
    assert solved >= 9


def test_walksat_cannot_satisfy_unsat_formula() -> None:
    clauses, n_vars = generate_php(3)
    sol, stats = solve_walksat(clauses, n_vars, max_flips=2000, noise=0.4, seed=42)
    assert sol is None
    assert stats["flips"] == 2000
    assert stats["unsat_clauses_end"] >= 1


def test_walksat_edge_cases() -> None:
    # Empty CNF -> trivially SAT
    sol, stats = solve_walksat([], 3)
    assert sol is not None and len(sol) == 3 and stats["unsat_clauses_end"] == 0

    # Empty clause -> immediately UNSAT
    sol_e, stats_e = solve_walksat([()], 2)
    assert sol_e is None and stats_e["flips"] == 0 and stats_e["unsat_clauses_end"] == 1

    # Pure tautology -> SAT
    sol_t, stats_t = solve_walksat([(1, -1, 2)], 2)
    assert sol_t is not None and verify_solution([(1, -1, 2)], sol_t)
    assert stats_t["unsat_clauses_end"] == 0


# ---------------------------------------------------------------------------
# 3. Hybrid Parity-CDCL (`CDCL(⊕)`)
# ---------------------------------------------------------------------------


def test_extract_xor_groups_on_tseitin_and_mixed() -> None:
    # 2-var XORs (cycle)
    cyc_clauses, cyc_eqs, _ = generate_tseitin_cycle(6)
    extracted_cyc, rem_cyc = extract_xor_groups(cyc_clauses)
    assert len(rem_cyc) == 0
    assert set(extracted_cyc) == set(cyc_eqs)

    # 3-var XORs (3-regular)
    reg_clauses, reg_eqs, _ = generate_tseitin_3regular(10, seed=7)
    extracted_reg, rem_reg = extract_xor_groups(reg_clauses)
    assert len(rem_reg) == 0
    assert set(extracted_reg) == set(reg_eqs)

    # Mixed: XOR block + extra non-XOR clauses
    extra = [(1, 2, 4), (-2, 5, 6)]
    ext_mix, rem_mix = extract_xor_groups(reg_clauses + extra)
    assert set(ext_mix) == set(reg_eqs)
    assert rem_mix == extra


def test_hybrid_parity_instant_gf2_unsat_on_tseitin() -> None:
    clauses, _eqs, n_vars = generate_tseitin_3regular(16, seed=99)
    sol, stats = solve_hybrid_parity(clauses, n_vars)
    assert sol is None
    assert stats["decided_by"] == "gf2_gauss_unsat"
    assert stats["xor_equations_found"] == 16
    assert stats["cdcl_stats"] is None


def test_hybrid_parity_solves_pure_sat_xor_in_cnf() -> None:
    eqs = generate_random_3xorsat(n_vars=25, ratio=0.8, seed=123, planted_sat=True)
    cnf = []
    for vs, rhs in eqs:
        cnf.extend(xor_equation_to_cnf(vs, rhs))
    sol, stats = solve_hybrid_parity(cnf, 25)
    assert sol is not None
    assert stats["decided_by"] == "gf2_gauss_sat"
    assert verify_solution(cnf, sol)
    assert verify_xor_solution(eqs, sol)


def test_hybrid_parity_mixed_sat_and_unsat() -> None:
    # Consistent XOR block x1 ^ x2 ^ x3 = 1 plus extra constraint x1=1, x2=1 -> forces x3=1
    cnf = xor_equation_to_cnf((1, 2, 3), 1) + [(1,), (2,)]
    sol, stats = solve_hybrid_parity(cnf, 3)
    assert sol is not None
    assert stats["decided_by"] == "cdcl"
    assert verify_solution(cnf, sol)
    assert sol[1] is True and sol[2] is True and sol[3] is True

    # Inconsistent XOR subsystem + extra clauses -> instant GF(2) UNSAT
    cnf_unsat = xor_equation_to_cnf((1, 2, 3), 1) + xor_equation_to_cnf((1, 2, 3), 0) + [(1, 4)]
    sol_u, stats_u = solve_hybrid_parity(cnf_unsat, 4)
    assert sol_u is None
    assert stats_u["decided_by"] == "gf2_gauss_unsat"


@pytest.mark.parametrize("seed_idx", range(50))
def test_hybrid_parity_50_seed_parity_with_matmul_and_dpll(seed_idx: int) -> None:
    """AGENTS.md Invariant #2: 100% parity with solve_matmul and solve_backtracking across 50 seeds."""
    n_vars = 4 + (seed_idx % 11)  # n = 4..14
    ratio = 4.26 if seed_idx % 3 != 0 else (3.5 if seed_idx % 2 == 0 else 5.0)
    clauses = generate_random_3sat(n_vars=n_vars, ratio=ratio, seed=300 + seed_idx)

    sol_mm, _ = solve_matmul(clauses, n_vars)
    sol_bt, _ = solve_backtracking(clauses, n_vars)
    sol_hyb, _ = solve_hybrid_parity(clauses, n_vars)

    assert (sol_hyb is not None) == (sol_mm is not None)
    assert (sol_hyb is not None) == (sol_bt is not None)
    if sol_hyb is not None:
        assert verify_solution(clauses, sol_hyb)


# ---------------------------------------------------------------------------
# 4. Algebraic Complexity: VP vs. VNP (Determinant vs. Permanent) & PIT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 6, 7])
def test_permanent_ryser_matches_naive_and_closed_forms(n: int) -> None:
    eye = np.eye(n, dtype=np.int64)
    ones = np.ones((n, n), dtype=np.int64)

    assert permanent_ryser(eye) == 1
    assert permanent_naive(eye) == 1
    assert permanent_ryser(ones) == math.factorial(n)
    assert permanent_naive(ones) == math.factorial(n)
    assert pytest.approx(determinant_exact(eye), abs=1e-9) == 1.0
    if n >= 2:
        assert pytest.approx(determinant_exact(ones), abs=1e-9) == 0.0

    # Random signed integer matrices parity between Ryser and Naive
    rng = np.random.default_rng(700 + n)
    for _ in range(3):
        mat = rng.integers(-3, 4, size=(n, n))
        assert permanent_ryser(mat) == permanent_naive(mat)


def test_permanent_ryser_n8_parity_with_naive() -> None:
    rng = np.random.default_rng(888)
    mat = rng.integers(0, 3, size=(8, 8))
    assert permanent_ryser(mat) == permanent_naive(mat)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_det_eq_perm_mod2_characteristic_2_collapse(n: int) -> None:
    rng = np.random.default_rng(900 + n)
    for _ in range(4):
        mat = rng.integers(-2, 3, size=(n, n))
        assert verify_det_eq_perm_mod2(mat) is True


def test_godsil_gutman_mc_unbiased_and_validation() -> None:
    # For a small 4x4 non-negative matrix, 5000 samples should estimate perm closely
    mat = np.array(
        [
            [1, 1, 0, 1],
            [1, 0, 1, 1],
            [0, 1, 1, 1],
            [1, 1, 1, 0],
        ],
        dtype=np.int64,
    )
    exact = permanent_ryser(mat)
    assert exact == 9
    est = permanent_godsil_gutman_mc(mat, samples=5000, seed=42)
    assert abs(est - exact) / exact < 0.15

    # Rejects negative entries
    with pytest.raises(ValueError):
        permanent_godsil_gutman_mc(np.array([[1, -1], [1, 1]]))


def test_schwartz_zippel_pit_identical_and_non_identical() -> None:
    # 1-arg polynomial callables: (x0 + x1 + x2)^2 vs expanded form
    def poly_factored(xs):
        return (xs[0] + xs[1] + xs[2]) ** 2

    def poly_expanded(xs):
        x, y, z = xs
        return x * x + y * y + z * z + 2 * x * y + 2 * x * z + 2 * y * z

    def poly_wrong(xs):
        x, y, z = xs
        return x * x + y * y + z * z + 2 * x * y + 2 * x * z + 3 * y * z

    assert schwartz_zippel_pit(poly_factored, poly_expanded, n_vars=3, degree=2, trials=20) is True
    assert schwartz_zippel_pit(poly_factored, poly_wrong, n_vars=3, degree=2, trials=20) is False

    # 2-arg modular polynomial callables: det(2x2) == a*d - b*c
    def det2_a(xs, p):
        return (xs[0] * xs[3] - xs[1] * xs[2]) % p

    def det2_b(xs, p):
        return ((xs[0] + xs[1]) * xs[3] - xs[1] * (xs[2] + xs[3])) % p

    def perm2(xs, p):
        return (xs[0] * xs[3] + xs[1] * xs[2]) % p

    assert schwartz_zippel_pit(det2_a, det2_b, n_vars=4, degree=2, trials=15) is True
    assert schwartz_zippel_pit(det2_a, perm2, n_vars=4, degree=2, trials=15) is False
