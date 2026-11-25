"""Tests for Matrix Multiplication Exponent (omega=9/4), Strassen Tensor Rank & Python->Lean Proof Bridge."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.matmul_exponent import (
    analyze_all_lines_3sat_rectangular_floor,
    compare_exponents_summary,
    is_free_rectangular_regime,
    naive_matmul_counted,
    openai_lower_bound_gates,
    rectangular_omega,
    strassen_matmul,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php, generate_tseitin_cycle
from pnp_lab.case_studies.sat3.proof_bridge import (
    emit_lean_certificate,
    produce_resolution_refutation,
    verify_resolution_trace,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl


class TestStrassenAndOmega:
    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    def test_strassen_exact_parity_and_rank7_counts(self, k: int) -> None:
        n = 1 << k
        rng = np.random.default_rng(100 + k)
        A = rng.integers(-12, 13, size=(n, n), dtype=np.int64)
        B = rng.integers(-12, 13, size=(n, n), dtype=np.int64)

        C_strassen, s_stats = strassen_matmul(A, B)
        C_naive, n_stats = naive_matmul_counted(A, B)

        assert np.array_equal(C_strassen, C_naive)
        assert np.array_equal(C_strassen, A @ B)
        assert s_stats.scalar_muls == 7 ** k
        assert n_stats.scalar_muls == 8 ** k
        assert s_stats.scalar_muls < n_stats.scalar_muls

    def test_rectangular_omega_special_cases(self) -> None:
        # Exact square exponent: omega(1, 1, 1) = 9/4 = 2.25
        assert math.isclose(rectangular_omega(1.0, 1.0, 1.0), 2.25, rel_tol=1e-12)
        # Dual exponent alpha = 1/2: free regime for t <= 0.5, strictly > 2 for t > 0.5
        for t in [0.0, 0.1, 0.25, 0.5]:
            assert math.isclose(rectangular_omega(1.0, 1.0, t), 2.0, rel_tol=1e-12)
            assert is_free_rectangular_regime(1.0, 1.0, t)
        for t in [0.51, 0.75, 1.0]:
            assert rectangular_omega(1.0, 1.0, t) > 2.0
            assert not is_free_rectangular_regime(1.0, 1.0, t)
        # Exact analytical value at (1, 1, 3/4): 2 + (1/2)^2 / 3 = 2 + 1/12
        assert math.isclose(rectangular_omega(1.0, 1.0, 0.75), 2.0 + 1.0 / 12.0, rel_tol=1e-12)
        # Symmetry under arbitrary permutation of (a, b, c)
        w1 = rectangular_omega(1.2, 0.8, 0.6)
        assert math.isclose(w1, rectangular_omega(0.6, 1.2, 0.8), rel_tol=1e-12)
        assert math.isclose(w1, rectangular_omega(0.8, 0.6, 1.2), rel_tol=1e-12)

    def test_all_lines_3sat_pinned_at_output_floor(self) -> None:
        # Universal: All-Lines 3-SAT Matmul can NEVER beat the m * 2^n output floor
        for n in [12, 18, 30, 45, 60, 100]:
            res = analyze_all_lines_3sat_rectangular_floor(n)
            assert res["rectangular_omega"] >= res["trivial_output_exponent"] - 1e-6
        # Dense asymptotic rectangular formula (`omega(a,b,c)`) shows a positive excess
        # ((1+a)b > a) for n <= 45 and crosses into the free regime (omega == 1 + a) at n = 46!
        assert analyze_all_lines_3sat_rectangular_floor(12)["free_regime"] == 0.0
        assert analyze_all_lines_3sat_rectangular_floor(45)["free_regime"] == 0.0
        assert analyze_all_lines_3sat_rectangular_floor(46)["free_regime"] == 1.0
        assert analyze_all_lines_3sat_rectangular_floor(60)["free_regime"] == 1.0
        assert math.isclose(
            analyze_all_lines_3sat_rectangular_floor(60)["rectangular_omega"],
            analyze_all_lines_3sat_rectangular_floor(60)["trivial_output_exponent"],
            abs_tol=1e-6,
        )

    def test_openai_concrete_floor_and_summary(self) -> None:
        assert openai_lower_bound_gates(1000) == math.ceil((1000 ** 2.25) / 2.0)
        summary = compare_exponents_summary(1000)
        assert len(summary) == 5
        assert summary[3]["omega"] == 2.25


class TestResolutionProofBridge:
    def test_php2_and_php3_certified_unsat(self) -> None:
        for holes in [2, 3]:
            cnf, n_vars = generate_php(holes)
            trace = produce_resolution_refutation(cnf, n_vars)
            assert trace is not None and len(trace) > 0
            assert verify_resolution_trace(cnf, trace)
            lean_src = emit_lean_certificate(f"php{holes}", cnf, n_vars, trace)
            assert "import PnpLab.ProofCert" in lean_src
            assert "checkTrace_sound" in lean_src

    def test_k3_2coloring_and_tseitin_certified_unsat(self) -> None:
        k3_cnf = [(1, 2), (-1, -2), (2, 3), (-2, -3), (1, 3), (-1, -3)]
        trace = produce_resolution_refutation(k3_cnf, 3)
        assert trace is not None and verify_resolution_trace(k3_cnf, trace)

        ts_cnf, _, ts_n = generate_tseitin_cycle(5)
        ts_trace = produce_resolution_refutation(ts_cnf, ts_n)
        assert ts_trace is not None and verify_resolution_trace(ts_cnf, ts_trace)

    @pytest.mark.parametrize("seed", list(range(30)))
    def test_30_seed_parity_against_cdcl(self, seed: int) -> None:
        n_vars = 5 + (seed % 4)  # n in 5..8
        cnf = generate_random_3sat(n_vars=n_vars, ratio=4.5, seed=500 + seed)
        assignment, _ = solve_cdcl(cnf, n_vars)
        trace = produce_resolution_refutation(cnf, n_vars)
        if assignment is not None:
            assert trace is None
        else:
            assert trace is not None
            assert verify_resolution_trace(cnf, trace)
