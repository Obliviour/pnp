"""Automated correctness & cross-solver parity test suite.

Covers:
- Milestone 1 acceptance criteria: 50 randomized 3-SAT seeds (n = 4..14) confirming exact
  parity between `solve_matmul` and `solve_backtracking`, with mandatory O(m) `verify_solution`.
- Exact #3-SAT model counting sanity checks (`count_matmul`).
- Case Study 2: 2-SAT (Tarjan/Kosaraju SCC) parity vs. DPLL and 3-XOR-SAT GF(2) solver tests.
- Case Study 3: 3-Coloring -> 3-SAT polynomial-time reduction tests (K3 SAT, K4 UNSAT, Petersen graph SAT).
"""

from __future__ import annotations

import pytest

from pnp_lab.case_studies.sat3.generator import (
    generate_banded_3sat,
    generate_random_2sat,
    generate_random_3sat,
    generate_random_3xorsat,
    reduce_3coloring_to_3sat,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
from pnp_lab.case_studies.sat3.solvers.matmul import count_matmul, solve_matmul
from pnp_lab.case_studies.sat3.solvers.tensor_counter import count_tensor_network
from pnp_lab.case_studies.sat3.solvers.two_sat import solve_2sat
from pnp_lab.case_studies.sat3.solvers.xor_gauss import solve_xor_gauss
from pnp_lab.case_studies.sat3.verifier import (
    extract_coloring_from_sat,
    verify_coloring,
    verify_solution,
    verify_xor_solution,
)
from pnp_lab.core.types import CASE_STUDY_REGISTRY


@pytest.mark.parametrize("seed_idx", range(50))
def test_3sat_matmul_dpll_cdcl_parity_50_seeds(seed_idx: int) -> None:
    """Milestone 1 & 2 gate: 50 randomized instances (n=4..14) with Matmul == DPLL == CDCL parity."""
    n_vars = 4 + (seed_idx % 11)  # cycles across n = 4..14
    ratio = 4.26 if seed_idx % 3 != 0 else (3.5 if seed_idx % 2 == 0 else 5.0)
    clauses = generate_random_3sat(n_vars=n_vars, ratio=ratio, seed=100 + seed_idx)

    sol_mm, mem_mb = solve_matmul(clauses, n_vars)
    sol_bt, nodes = solve_backtracking(clauses, n_vars)
    sol_cdcl, cdcl_stats = solve_cdcl(clauses, n_vars)

    assert mem_mb >= 0.0
    assert nodes >= 1
    assert cdcl_stats["decisions"] >= 0
    assert (sol_mm is not None) == (sol_bt is not None), (
        f"Matmul/DPLL parity mismatch on seed={seed_idx}, n={n_vars}"
    )
    assert (sol_cdcl is not None) == (sol_bt is not None), (
        f"CDCL/DPLL parity mismatch on seed={seed_idx}, n={n_vars}"
    )

    if sol_mm is not None:
        assert verify_solution(clauses, sol_mm), "Matmul solution failed O(m) verifier"
    if sol_bt is not None:
        assert verify_solution(clauses, sol_bt), "DPLL solution failed O(m) verifier"
    if sol_cdcl is not None:
        assert verify_solution(clauses, sol_cdcl), "CDCL solution failed O(m) verifier"


def test_cdcl_scales_to_n100_at_critical_threshold() -> None:
    """Milestone 2 acceptance gate: solve n=100 random 3-SAT at alpha=4.26 cleanly under 2.0s."""
    import time

    clauses = generate_random_3sat(n_vars=100, ratio=4.26, seed=100)
    t0 = time.perf_counter()
    sol, stats = solve_cdcl(clauses, 100)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"CDCL exceeded 2.0s budget at n=100: {elapsed:.3f}s"
    if sol is not None:
        assert verify_solution(clauses, sol)
    assert stats["propagations"] > 0


@pytest.mark.parametrize("seed_idx", range(30))
def test_tensor_counter_exact_parity_with_matmul(seed_idx: int) -> None:
    """Milestone 3 gate: Tensor-Network #3-SAT matches brute-force count_matmul 100% on 30 seeds."""
    n_vars = 4 + (seed_idx % 9)  # n = 4..12
    ratio = 3.6 if seed_idx % 2 == 0 else 4.26
    clauses = generate_random_3sat(n_vars=n_vars, ratio=ratio, seed=200 + seed_idx)

    expected_count, _ = count_matmul(clauses, n_vars)
    tensor_count, tstats = count_tensor_network(clauses, n_vars)
    assert tensor_count == expected_count, (
        f"#3-SAT count mismatch on seed={seed_idx}, n={n_vars}: {tensor_count} != {expected_count}"
    )
    assert tstats["peak_mem_mb"] < 50.0


def test_tensor_counter_structured_n30_under_500mb() -> None:
    """Milestone 3 acceptance gate: exact #3-SAT at n=30 well below 500 MB (vs ~512 GB Matmul)."""
    clauses = generate_banded_3sat(n_vars=30, bandwidth=8, ratio=3.2, seed=30)
    count, stats = count_tensor_network(clauses, n_vars=30)
    assert count >= 0
    assert stats["peak_mem_mb"] < 500.0
    # Cross-check satisfiability consistency with CDCL!
    sol_cdcl, _ = solve_cdcl(clauses, 30)
    assert (count > 0) == (sol_cdcl is not None)
    if sol_cdcl is not None:
        assert verify_solution(clauses, sol_cdcl)


def test_sharp_3sat_model_counting_exactness() -> None:
    """Verify exact #3-SAT model counts on known formulas for both Matmul and Tensor Network."""
    # Single 3-clause on 3 variables eliminates exactly 1 of 8 assignments -> 7 solutions
    clauses = [(1, 2, 3)]
    count_mm, _ = count_matmul(clauses, n_vars=3)
    count_tn, _ = count_tensor_network(clauses, n_vars=3)
    assert count_mm == 7
    assert count_tn == 7

    # Contradictory clauses -> 0 solutions
    unsat = [(1, 1, 1), (-1, -1, -1)]
    count_unsat_mm, _ = count_matmul(unsat, n_vars=3)
    count_unsat_tn, _ = count_tensor_network(unsat, n_vars=3)
    assert count_unsat_mm == 0
    assert count_unsat_tn == 0


@pytest.mark.parametrize("seed", range(20))
def test_2sat_scc_parity_with_dpll(seed: int) -> None:
    """Case Study 2: linear-time 2-SAT solver agrees with DPLL on 20 random instances."""
    n_vars = 6 + (seed % 7)
    clauses = generate_random_2sat(n_vars=n_vars, ratio=1.1, seed=500 + seed)

    sol_2sat = solve_2sat(clauses, n_vars)
    sol_dpll, _ = solve_backtracking(clauses, n_vars)

    assert (sol_2sat is not None) == (sol_dpll is not None)
    if sol_2sat is not None:
        assert verify_solution(clauses, sol_2sat)


def test_3xorsat_gf2_gaussian_elimination() -> None:
    """Case Study 2: GF(2) Gaussian elimination solves large planted systems and catches UNSAT."""
    # Large planted SAT instance (n=150 — impossible for brute force, milliseconds for GF(2))
    eqs = generate_random_3xorsat(n_vars=150, ratio=0.95, seed=77, planted_sat=True)
    sol = solve_xor_gauss(eqs, n_vars=150)
    assert sol is not None
    assert verify_xor_solution(eqs, sol)

    # Explicit contradiction: x1 ^ x2 ^ x3 = 0 AND x1 ^ x2 ^ x3 = 1
    unsat_eqs = [((1, 2, 3), 0), ((1, 2, 3), 1)]
    assert solve_xor_gauss(unsat_eqs, n_vars=3) is None


def test_3coloring_to_3sat_reduction() -> None:
    """Case Study 3: K3 is 3-colorable (SAT), K4 is not 3-colorable (UNSAT), cycle C5 is 3-colorable."""
    # K3 (triangle) -> 3-colorable
    k3_edges = [(0, 1), (1, 2), (0, 2)]
    clauses_k3, vars_k3 = reduce_3coloring_to_3sat(3, k3_edges)
    sol_k3, _ = solve_cdcl(clauses_k3, vars_k3)
    assert sol_k3 is not None and verify_solution(clauses_k3, sol_k3)
    coloring_k3 = extract_coloring_from_sat(3, sol_k3)
    assert verify_coloring(3, k3_edges, coloring_k3, k=3)

    # K4 (complete graph on 4 vertices) -> chromatic number 4 -> UNSAT for 3-Coloring
    k4_edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    clauses_k4, vars_k4 = reduce_3coloring_to_3sat(4, k4_edges)
    sol_k4, _ = solve_cdcl(clauses_k4, vars_k4)
    assert sol_k4 is None

    # Odd cycle C5 -> not 2-colorable, but IS 3-colorable
    c5_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    clauses_c5, vars_c5 = reduce_3coloring_to_3sat(5, c5_edges)
    sol_c5, _ = solve_cdcl(clauses_c5, vars_c5)
    assert sol_c5 is not None and verify_solution(clauses_c5, sol_c5)
    coloring_c5 = extract_coloring_from_sat(5, sol_c5)
    assert verify_coloring(5, c5_edges, coloring_c5, k=3)


def test_case_study_registry_completeness() -> None:
    """Verify the P vs. NP main area defines all 6 core case studies cleanly."""
    ids = [cs.id for cs in CASE_STUDY_REGISTRY]
    assert len(ids) == 6
    assert "cs01-3sat" in ids
    assert "cs05-np-hard-beyond-np" in ids
    assert "cs06-eth-lean-frontier" in ids
