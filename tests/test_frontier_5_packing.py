"""Comprehensive pytest suite for Frontier #5 (18-Square Packing Inspired):
- Frontier #5A: Continuous Tilted-Angle SAT Solver (`tilted_sat.py`)
- Frontier #5B: Probe-Net Cutting Planes Proof Checker & O(n^2) PHP_n Refuter (`cutting_planes.py`)
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from pnp_lab.case_studies.algebraic.lp_vs_ilp_sat import (
    encode_cnf_to_lp,
    generate_k3_2coloring_cnf,
    is_lp_point_feasible,
)
from pnp_lab.case_studies.sat3.cutting_planes import (
    CPProofBuilder,
    CPStep,
    PBConstraint,
    ceil_div,
    clause_to_pb,
    generate_k3_2coloring_compact,
    refute_k3_2col_cutting_planes,
    refute_k3_2col_onehot_cutting_planes,
    refute_php_cutting_planes,
    run_frontier5b_experiments,
    verify_cp_proof,
    verify_cp_proof_detailed,
)
from pnp_lab.case_studies.sat3.generator import (
    generate_random_3sat,
    reduce_3coloring_to_3sat,
)
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
from pnp_lab.case_studies.sat3.solvers.matmul import solve_matmul
from pnp_lab.case_studies.sat3.solvers.tilted_sat import (
    _compile_cnf,
    _eval_energy_and_grad,
    compute_tilted_energy,
    evaluate_tilted_midpoint_contrast,
    generate_all8_cnf,
    run_frontier5a_experiments,
    solve_tilted_sat,
)
from pnp_lab.case_studies.sat3.verifier import verify_solution


# ===========================================================================
# Frontier #5A Tests: Continuous Tilted-Angle SAT Solver
# ===========================================================================


def test_tilted_analytic_gradient_matches_finite_differences() -> None:
    """Verify exact analytic gradient dE/dtheta against central finite differences on 3-CNF & mixed k-CNF."""
    formulas = [
        (generate_random_3sat(8, ratio=4.0, seed=123), 8),
        ([(1,), (-2, 3), (1, -3, 4), (-1, 2, -4, 5), (2, -3, 5)], 5),
    ]
    rng = np.random.default_rng(77)
    eps = 1e-6

    for clauses, n_vars in formulas:
        compiled = _compile_cnf(clauses, n_vars)
        theta = np.zeros(n_vars + 1, dtype=np.float64)
        theta[1:] = rng.uniform(0.2, math.pi - 0.2, size=n_vars)
        weights = rng.uniform(0.5, 3.5, size=compiled.n_clauses)

        _, _, grad = _eval_energy_and_grad(compiled, theta, weights)
        assert grad[0] == 0.0

        for v in range(1, n_vars + 1):
            t_plus = theta.copy()
            t_minus = theta.copy()
            t_plus[v] += eps
            t_minus[v] -= eps
            _, e_plus, _ = _eval_energy_and_grad(compiled, t_plus, weights)
            _, e_minus, _ = _eval_energy_and_grad(compiled, t_minus, weights)
            fd = (e_plus - e_minus) / (2.0 * eps)
            assert math.isclose(grad[v], fd, rel_tol=1e-6, abs_tol=1e-7), (
                f"Gradient mismatch on x_{v}: analytic={grad[v]} vs fd={fd}"
            )


def test_tilted_escapes_lp_half_integral_trap_at_midpoint() -> None:
    """At theta = pi/2 (s = 0.5), every 3-SAT clause has K_c = 1/8 > 0, whereas LP sees 0 violation."""
    all8_cnf, all8_n = generate_all8_cnf(3)
    # LP half-integral trap: x = (0.5, 0.5, 0.5) is 100% LP-feasible on UNSAT all8CNF!
    A, b = encode_cnf_to_lp(all8_cnf, all8_n)
    assert is_lp_point_feasible(A, b, np.full(all8_n, 0.5))

    # Tilted-Angle SAT: midpoint theta = pi/2 has strictly positive energy K_c = 1/8, E = 1.0!
    contrast = evaluate_tilted_midpoint_contrast(all8_cnf, all8_n)
    assert contrast["escapes_half_integral_trap"] is True
    assert math.isclose(float(contrast["midpoint_min_clause_energy"]), 0.125, abs_tol=1e-12)
    assert math.isclose(float(contrast["midpoint_total_energy"]), 1.0, abs_tol=1e-12)

    # Zero-energy theorem: E(theta, w) = 0 iff snapped assignment is SAT
    sat_cnf = [(1, 2, 3), (-1, 2, -3), (1, -2, 3)]
    sol, _ = solve_cdcl(sat_cnf, 3)
    assert sol is not None
    theta_sat = [math.pi if sol[v] else 0.0 for v in range(1, 4)]
    k_sat, e_sat = compute_tilted_energy(sat_cnf, theta_sat)
    assert math.isclose(e_sat, 0.0, abs_tol=1e-15)
    assert np.allclose(k_sat, 0.0, atol=1e-15)

    # Violated corner has strictly positive energy >= 1.0
    theta_unsat = [0.0, 0.0, 0.0]  # falsifies (1, 2, 3)
    _, e_unsat = compute_tilted_energy(sat_cnf, theta_unsat)
    assert math.isclose(e_unsat, 1.0, abs_tol=1e-12)


def test_tilted_sat_edge_cases_and_integrators() -> None:
    # Empty formula -> SAT
    sol, stats = solve_tilted_sat([], 4)
    assert sol is not None and verify_solution([], sol)
    assert stats["status"] == "sat_empty_formula"

    # Tautology-only formula -> SAT
    taut_cnf = [(1, -1, 2), (3, -3)]
    sol, stats = solve_tilted_sat(taut_cnf, 3)
    assert sol is not None and verify_solution(taut_cnf, sol)
    assert stats["status"] == "sat_tautology_only"

    # Empty clause -> immediate UNSAT
    sol, stats = solve_tilted_sat([()], 2)
    assert sol is None and stats["status"] == "unsat_empty_clause"

    # Both integrators solve padded 3-coloring reduction (C_4 is 3-colorable -> SAT)
    c4_edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    c4_cnf, c4_n = reduce_3coloring_to_3sat(4, c4_edges)
    for integ in ("rk2_momentum", "momentum"):
        sol, _ = solve_tilted_sat(c4_cnf, c4_n, max_steps=3000, restarts=4, integrator=integ, seed=11)
        assert sol is not None and verify_solution(c4_cnf, sol)

    # Validation errors
    with pytest.raises(ValueError):
        solve_tilted_sat([], -1)
    with pytest.raises(ValueError):
        solve_tilted_sat([], 3, integrator="unknown")


def test_tilted_sat_50_seed_truth_and_parity_vs_matmul_and_dpll() -> None:
    """Mandatory 50-seed parity test (n = 4..14):
    - Every returned witness passes `verify_solution`.
    - Zero false positives on UNSAT instances (agrees 100% with Matmul & DPLL on UNSAT).
    - Achieves 100% SAT parity with Matmul & DPLL across all 50 seeds (n = 4..14).
    """
    sat_count = 0
    unsat_count = 0
    for idx in range(50):
        n_vars = 4 + (idx % 11)  # n = 4..14
        cnf = generate_random_3sat(n_vars, ratio=4.26, seed=3000 + idx)
        sol_mm, _ = solve_matmul(cnf, n_vars)
        sol_dpll, _ = solve_backtracking(cnf, n_vars)
        assert (sol_mm is not None) == (sol_dpll is not None)

        sol_t, _ = solve_tilted_sat(cnf, n_vars, max_steps=4000, restarts=6, seed=idx + 101)
        if sol_mm is None:
            unsat_count += 1
            assert sol_t is None, f"Tilted-SAT hallucinated SAT on UNSAT seed {3000 + idx}"
        else:
            sat_count += 1
            assert sol_t is not None, f"Tilted-SAT missed SAT instance on seed {3000 + idx}"
            assert verify_solution(cnf, sol_t), f"Tilted-SAT failed verifier on seed {3000 + idx}"

    assert sat_count >= 10 and unsat_count >= 10 and (sat_count + unsat_count == 50)


def test_tilted_sat_never_false_sat_on_unsat_benchmarks() -> None:
    """RP vs. coNP asymmetry: Tilted-SAT never returns a false witness on UNSAT families."""
    php2_cnf, php2_n = generate_php(2)
    php3_cnf, php3_n = generate_php(3)
    all8_cnf, all8_n = generate_all8_cnf(3)
    k3_cnf, k3_n = generate_k3_2coloring_compact()

    for name, cnf, nv in (
        ("PHP_2", php2_cnf, php2_n),
        ("PHP_3", php3_cnf, php3_n),
        ("all8CNF", all8_cnf, all8_n),
        ("K3_2Col", k3_cnf, k3_n),
    ):
        sol, stats = solve_tilted_sat(cnf, nv, max_steps=800, restarts=3, seed=55)
        assert sol is None, f"Tilted-SAT returned false SAT on {name}"
        assert int(stats["min_unsat_clauses"]) >= 1


def test_tilted_sat_solves_medium_and_large_random_3sat() -> None:
    """Verify Tilted-SAT solves confirmed SAT random 3-SAT at n=50 (alpha=4.10) and n=80 (alpha=3.5)."""
    for n_vars, alpha, start_seed in ((50, 4.10, 6100), (80, 3.5, 6200)):
        found_sat = False
        for s in range(start_seed, start_seed + 15):
            cnf = generate_random_3sat(n_vars, ratio=alpha, seed=s)
            cdcl_sol, _ = solve_cdcl(cnf, n_vars)
            if cdcl_sol is None:
                continue
            sol_t, _ = solve_tilted_sat(cnf, n_vars, max_steps=5000, restarts=5, seed=s + 7)
            assert sol_t is not None and verify_solution(cnf, sol_t)
            found_sat = True
            break
        assert found_sat


def test_frontier5a_experiment_runner_json_serializable() -> None:
    summary = run_frontier5a_experiments(n_values=(30,), alphas=(3.5, 4.26), instances_per_cell=2)
    encoded = json.dumps(summary)
    decoded = json.loads(encoded)
    assert decoded["frontier"] == "5A_tilted_angle_continuous_sat"
    assert len(decoded["sat_benchmark_grid"]) == 2
    assert len(decoded["unsat_soundness_audit"]) == 2
    for row in decoded["unsat_soundness_audit"]:
        assert row["tilted_sat_returned_sat"] is False


# ===========================================================================
# Frontier #5B Tests: Probe-Net Cutting Planes Verifier & Refuters
# ===========================================================================


def test_ceil_div_and_pb_constraint_exact_integer_hygiene() -> None:
    # Exact zero-float ceiling division across all signs
    assert ceil_div(3, 2) == 2
    assert ceil_div(4, 2) == 2
    assert ceil_div(-3, 2) == -1
    assert ceil_div(-4, 2) == -2
    assert ceil_div(-1, 2) == 0
    assert ceil_div(0, 5) == 0
    assert ceil_div(1, 5) == 1
    assert ceil_div(-39, 20) == -1  # PHP_20 final CG cut: ceil(-(2*20 - 1)/20) = -1!

    # Zero-float strictness: reject floats and bools
    with pytest.raises(TypeError):
        ceil_div(3.0, 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ceil_div(True, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ceil_div(3, 0)
    with pytest.raises(TypeError):
        PBConstraint({1: 1.0}, 1)  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        PBConstraint({1: 1}, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PBConstraint({0: 1}, 1)

    # Zero coefficients are canonicalized out
    c = PBConstraint({1: 0, 2: -3, 3: 0}, -2)
    assert c.coeffs == {2: -3}
    assert c.pretty() == "-3*x2 >= -2"
    assert PBConstraint({}, 1).is_contradiction()
    assert not PBConstraint({}, 0).is_contradiction()
    assert PBConstraint({}, 0).is_trivially_true()


def test_clause_to_pb_exhaustive_truth_table_equivalence() -> None:
    """Every CNF clause must be 100% equivalent to its PBConstraint across all 2^3 assignments."""
    test_clauses = [
        (1,),
        (-2,),
        (1, 2),
        (-1, -2),
        (1, -2, 3),
        (-1, -2, -3),
        (1, 1, -2),       # duplicate literal
        (1, -1, 2),       # tautology
        (),               # empty clause
    ]
    for cl in test_clauses:
        pb = clause_to_pb(cl)
        for bits in itertools.product((False, True), repeat=3):
            asgn = {1: bits[0], 2: bits[1], 3: bits[2]}
            assert pb.is_satisfied(asgn) == verify_solution([cl], asgn), (
                f"PB mismatch for clause {cl} ({pb.pretty()}) on {asgn}"
            )


def test_cp_verifier_all_rules_including_mul_and_weaken_div() -> None:
    """Exercise all 4 Cutting Planes rules: axiom (clause + bool bounds), add, mul, and weaken+div."""
    # Simple UNSAT 2-variable CNF: (1, 2), (1, -2), (-1, 2), (-1, -2)
    # Wait: test weaken_and_div specifically on:
    #   (1, 2):   x1 + x2 >= 1
    #   (-1, 2): -x1 + x2 >= 0
    #   (-2,):   -x2 >= 0
    # Add (1,2) + (-1,2) -> 2*x2 >= 1; mul by 2 -> 4*x2 >= 2; add (-2,) -> 3*x2 >= 2;
    # weaken_and_div by 2 adds x2 >= 0 -> 4*x2 >= 2 -> div 2 -> 2*x2 >= 1 -> div 2 -> x2 >= 1;
    # add (-2,) (-x2 >= 0) -> 0 >= 1!
    cnf = [(1, 2), (-1, 2), (-2,)]
    b = CPProofBuilder(cnf)
    l0 = b.axiom_clause(0)     # x1 + x2 >= 1
    l1 = b.axiom_clause(1)     # -x1 + x2 >= 0
    l2 = b.axiom_clause(2)     # -x2 >= 0
    s0 = b.add((l0, l1))       # 2*x2 >= 1
    s1 = b.mul(s0, 2)          # 4*x2 >= 2
    s2 = b.add((s1, l2))       # 3*x2 >= 2 (not divisible by 2!)
    s3 = b.weaken_and_div(s2, 2)  # adds x2 >= 0 -> 4*x2 >= 2 -> div 2 -> 2*x2 >= 1
    s4 = b.div(s3, 2)          # x2 >= ceil(1/2) = 1
    b.add((s4, l2))            # 0 >= 1

    report = verify_cp_proof_detailed(cnf, b.steps)
    assert report.valid, f"Expected valid CP proof, got error: {report.error}"
    assert report.mul_steps == 1
    assert report.div_steps == 2
    assert report.contradiction == PBConstraint({}, 1)

    # Also test upper bound axiom (-x_v >= -1) explicitly:
    # From (1,) -> x1 >= 1 and (-1,) -> -x1 >= 0, adding upper bound (-x1 >= -1) and (x1 >= 1) gives 0 >= 0 (sound)
    # and adding (x1 >= 1) + (-x1 >= 0) gives 0 >= 1!
    cnf_u = [(1,), (-1,)]
    bu = CPProofBuilder(cnf_u)
    u0 = bu.axiom_clause(0)
    u1 = bu.axiom_clause(1)
    ub = bu.axiom_upper(1)  # -x1 >= -1
    bu.add((u0, ub))        # 0 >= 0 (sound intermediate line)
    bu.add((u0, u1))        # 0 >= 1
    assert verify_cp_proof(cnf_u, bu.steps)


def test_cp_verifier_rejects_adversarial_tampering() -> None:
    """A sound proof checker MUST reject every invalid Cut, rounding cheat, or missing contradiction."""
    cnf, _, valid_steps, _ = refute_k3_2col_cutting_planes()
    assert verify_cp_proof(cnf, valid_steps)

    # 1. Missing contradiction (truncate final step)
    rep_trunc = verify_cp_proof_detailed(cnf, valid_steps[:-1])
    assert not rep_trunc.valid

    # 2. Tampered CG rounding: claim ceil(3/2) == 3 instead of 2
    bad_round = list(valid_steps)
    # Line 4 is `div` of `2*x1 + 2*x2 + 2*x3 >= 3` by 2
    assert bad_round[4].rule == "div"
    bad_round[4] = CPStep(
        rule="div",
        derived=PBConstraint({1: 1, 2: 1, 3: 1}, 3),
        refs=bad_round[4].refs,
        divisor=2,
    )
    assert not verify_cp_proof(cnf, bad_round)

    # 3. Non-divisible division cut (trying to divide x1 + x2 >= 1 by 2 without weakening!)
    bad_div = [
        CPStep(rule="axiom", derived=PBConstraint({1: 1, 2: 1}, 1), clause_idx=0),
        CPStep(rule="div", derived=PBConstraint({1: 0, 2: 0}, 1), refs=(0,), divisor=2),
    ]
    rep_div = verify_cp_proof_detailed(cnf, bad_div)
    assert not rep_div.valid
    assert "not divisible" in (rep_div.error or "")

    # 4. Negative weight in `add`
    bad_weight = [
        CPStep(rule="axiom", derived=PBConstraint({1: 1, 2: 1}, 1), clause_idx=0),
        CPStep(rule="add", derived=PBConstraint({}, 1), refs=(0, 0), weights=(1, -1)),
    ]
    assert not verify_cp_proof(cnf, bad_weight)

    # 5. Forward / self-reference in `add`
    bad_ref = [
        CPStep(rule="axiom", derived=PBConstraint({1: 1, 2: 1}, 1), clause_idx=0),
        CPStep(rule="add", derived=PBConstraint({}, 1), refs=(0, 1)),
    ]
    assert not verify_cp_proof(cnf, bad_ref)

    # 6. Fake axiom pretending clause 0 is `0 >= 1`
    fake_ax = [
        CPStep(rule="axiom", derived=PBConstraint({}, 1), clause_idx=0),
    ]
    assert not verify_cp_proof(cnf, fake_ax)

    # 7. Non-positive mul factor
    bad_mul = [
        CPStep(rule="axiom", derived=PBConstraint({1: 1, 2: 1}, 1), clause_idx=0),
        CPStep(rule="mul", derived=PBConstraint({}, 0), refs=(0,), factor=0),
    ]
    assert not verify_cp_proof(cnf, bad_mul)


def test_k3_2coloring_cutting_planes_refutations() -> None:
    """Verify both compact (3-var) and one-hot (6-var) K3 2-Coloring CP refutations."""
    cnf_c, nv_c, steps_c, stats_c = refute_k3_2col_cutting_planes()
    assert nv_c == 3 and len(cnf_c) == 6
    assert stats_c["verified"] is True
    assert stats_c["cg_div_cuts"] == 2
    assert stats_c["pos_cut"] == "x1 + x2 + x3 >= 2"
    assert stats_c["neg_cut"] == "-x1 - x2 - x3 >= -1"
    assert stats_c["contradiction"] == "0 >= 1"
    assert verify_cp_proof(cnf_c, steps_c)
    # Cross-check UNSAT against exact Matmul
    sol_mm, _ = solve_matmul(cnf_c, nv_c)
    assert sol_mm is None

    # One-hot 6-var encoding matches Track 5's `generate_k3_2coloring_cnf`
    cnf_oh, nv_oh, steps_oh, stats_oh = refute_k3_2col_onehot_cutting_planes()
    track5_cnf, track5_n = generate_k3_2coloring_cnf()
    assert nv_oh == track5_n == 6
    assert cnf_oh == track5_cnf
    assert stats_oh["verified"] is True
    assert stats_oh["cg_div_cuts"] == 2
    assert verify_cp_proof(track5_cnf, steps_oh)


@pytest.mark.parametrize("n_holes", [1, 2, 3, 5, 7, 10, 15, 20])
def test_php_cutting_planes_o_n_squared_crushes_php_up_to_20(n_holes: int) -> None:
    """Verify exact O(n^2)-inference-step Cutting Planes refutation for PHP_1 .. PHP_20!"""
    clauses, n_vars, steps, stats = refute_php_cutting_planes(n_holes)
    n_pigeons = n_holes + 1

    assert n_vars == n_pigeons * n_holes
    assert len(clauses) == n_pigeons + n_holes * (n_pigeons * (n_pigeons - 1) // 2)
    assert stats["verified"] is True
    assert stats["contradiction"] == "0 >= 1"
    assert verify_cp_proof(clauses, steps)

    # Exact closed-form O(n^2) complexity checks
    expected_cuts = n_holes * (n_holes - 1)
    assert stats["cg_div_cuts"] == expected_cuts
    if n_holes >= 2:
        assert stats["inference_steps"] == 2 * n_holes * (n_holes - 1) + 3
    else:
        assert stats["inference_steps"] == 2

    if n_holes == 20:
        assert n_vars == 420
        assert len(clauses) == 4221
        assert stats["inference_steps"] == 763
        assert stats["cg_div_cuts"] == 380
        assert float(stats["total_ms"]) < 2000.0


def test_frontier5b_experiment_runner_json_serializable() -> None:
    summary = run_frontier5b_experiments(php_sizes=(2, 3, 5, 7, 10, 15, 20), cdcl_max_n=5)
    encoded = json.dumps(summary)
    decoded = json.loads(encoded)
    assert decoded["frontier"] == "5B_probe_net_cutting_planes"
    assert len(decoded["php_scaling"]) == 7
    assert all(row["verified"] is True for row in decoded["php_scaling"])
    assert decoded["k3_2coloring_compact"]["verified"] is True
    assert decoded["k3_2coloring_onehot"]["verified"] is True
