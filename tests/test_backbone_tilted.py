"""Comprehensive pytest suite for the Backbone-Tilted Hybrid SAT Solver (`backbone_tilted.py`).

Tests the 18-Square-Packing-inspired Jammed Skeleton vs. Floating Rattlers hybrid:
- Step 1: Survey Propagation skeleton/rattler classification & bounds.
- Step 2: Backbone-biased tilted-angle initialization & differential mobility geometry.
- 30-seed randomized parity vs. exact CDCL (`n = 6..12`, `alpha = 4.26`) with 100% `verify_solution`.
- Strict UNSAT soundness (`0` false SATs on `PHP_2`, `PHP_3`, `all8CNF`) for both soft & two-stage modes.
- Medium/clustered SAT solving (`n = 50, 80`) and JSON-serializable benchmark runner.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.solvers.backbone_tilted import (
    classify_backbone_skeleton,
    compute_backbone_mobility,
    initialize_backbone_tilted_angles,
    run_backbone_tilted_experiments,
    solve_backbone_tilted,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.tilted_sat import generate_all8_cnf
from pnp_lab.case_studies.sat3.verifier import verify_solution


def test_classify_backbone_skeleton_partition_and_unit_forcing() -> None:
    """SP classification partitions 1..n_vars disjointly and detects unit-forced skeleton vars."""
    # Unit clauses force x1 = True (+1.0 bias) and x2 = False (-1.0 bias); x3 is unconstrained (rattler)
    unit_cnf = [(1,), (-2,), (1, -2, 3)]
    cls = classify_backbone_skeleton(unit_cnf, n_vars=3, sp_max_iters=30, bias_threshold=0.25, seed=7)

    assert cls.n_vars == 3
    assert set(cls.skeleton_vars) | set(cls.rattler_vars) == {1, 2, 3}
    assert set(cls.skeleton_vars).isdisjoint(cls.rattler_vars)
    assert math.isclose(cls.skeleton_fraction + cls.rattler_fraction, 1.0, abs_tol=1e-12)
    assert 1 in cls.skeleton_vars and cls.cavity_bias[1] > 0.9
    assert 2 in cls.skeleton_vars and cls.cavity_bias[2] < -0.9
    assert 3 in cls.rattler_vars and abs(cls.cavity_bias[3]) < 0.25
    assert cls.paramagnetic_w0[3] > 0.7

    # Random 3-SAT partition invariants
    cnf = generate_random_3sat(50, ratio=4.15, seed=901)
    cls_rand = classify_backbone_skeleton(cnf, n_vars=50, sp_max_iters=50, bias_threshold=0.25, seed=11)
    assert len(cls_rand.skeleton_vars) + len(cls_rand.rattler_vars) == 50
    assert math.isclose(cls_rand.skeleton_fraction + cls_rand.rattler_fraction, 1.0, abs_tol=1e-12)
    for v in range(1, 51):
        assert -1.0 - 1e-12 <= cls_rand.cavity_bias[v] <= 1.0 + 1e-12
        assert 0.0 - 1e-12 <= cls_rand.paramagnetic_w0[v] <= 1.0 + 1e-12
        assert bool(cls_rand.is_skeleton[v]) == (abs(cls_rand.cavity_bias[v]) >= 0.25)


def test_initialize_backbone_tilted_angles_and_mobility_geometry() -> None:
    """Verify exact tilted-angle initialization formula and skeleton-vs-rattler mobility."""
    # 1-indexed arrays: x1 strongly True, x2 strongly False, x3 floating rattler, x4 moderate skeleton
    cavity_bias = np.array([0.0, 0.9, -0.8, 0.05, 0.4], dtype=np.float64)
    is_skeleton = np.array([False, True, True, False, True], dtype=bool)
    tilt_eps = 0.06
    bias_strength = 0.85
    half_pi = 0.5 * math.pi
    span = half_pi - tilt_eps

    # Zero-jitter exact check
    theta_exact = initialize_backbone_tilted_angles(
        cavity_bias,
        is_skeleton,
        bias_strength=bias_strength,
        tilt_eps=tilt_eps,
        skeleton_init_jitter=0.0,
        rattler_init_jitter=0.0,
        rng=None,
    )
    assert theta_exact[0] == 0.0
    assert math.isclose(theta_exact[1], half_pi + bias_strength * 0.9 * span, abs_tol=1e-12)
    assert math.isclose(theta_exact[2], half_pi - bias_strength * 0.8 * span, abs_tol=1e-12)
    assert math.isclose(theta_exact[3], half_pi, abs_tol=1e-12)  # rattler centered at pi/2
    assert math.isclose(theta_exact[4], half_pi + bias_strength * 0.4 * span, abs_tol=1e-12)

    # Jittered check stays strictly inside [tilt_eps, pi - tilt_eps]
    rng = np.random.default_rng(123)
    theta_jit = initialize_backbone_tilted_angles(
        cavity_bias,
        is_skeleton,
        bias_strength=bias_strength,
        tilt_eps=tilt_eps,
        skeleton_init_jitter=0.05,
        rattler_init_jitter=0.30,
        rng=rng,
    )
    assert np.all(theta_jit[1:] >= tilt_eps)
    assert np.all(theta_jit[1:] <= math.pi - tilt_eps)
    assert theta_jit[1] > half_pi  # positive skeleton tilted toward pi (True)
    assert theta_jit[2] < half_pi  # negative skeleton tilted toward 0 (False)
    assert abs(theta_jit[3] - half_pi) <= 0.30 + 1e-12

    # Mobility: rattlers get full 1.0, jammed skeleton gets damped mobility strictly decreasing in |b_i|
    mob = compute_backbone_mobility(cavity_bias, is_skeleton, skeleton_mobility=0.60)
    assert mob[0] == 0.0
    assert math.isclose(mob[3], 1.0, abs_tol=1e-12)  # rattler has full mobility
    assert 0.60 <= mob[1] < mob[2] < mob[4] < 1.0


def test_backbone_tilted_edge_cases_determinism_and_validation() -> None:
    """Handle empty, tautology-only, empty-clause CNFs, determinism, and parameter validation."""
    sol, st = solve_backbone_tilted([], 4)
    assert sol is not None and verify_solution([], sol)
    assert st["status"] == "sat_empty_formula"

    taut = [(1, -1, 2), (3, -3)]
    sol, st = solve_backbone_tilted(taut, 3)
    assert sol is not None and verify_solution(taut, sol)
    assert st["status"] == "sat_tautology_only"

    sol, st = solve_backbone_tilted([()], 2)
    assert sol is None and st["status"] == "unsat_empty_clause"

    # Determinism check
    cnf = generate_random_3sat(25, ratio=4.0, seed=555)
    sol_a, st_a = solve_backbone_tilted(cnf, 25, max_steps=2000, restarts=3, seed=77)
    sol_b, st_b = solve_backbone_tilted(cnf, 25, max_steps=2000, restarts=3, seed=77)
    assert sol_a == sol_b and st_a["steps"] == st_b["steps"]
    if sol_a is not None:
        assert verify_solution(cnf, sol_a)

    # Validation errors
    with pytest.raises(ValueError):
        solve_backbone_tilted([], -1)
    with pytest.raises(ValueError):
        solve_backbone_tilted([], 3, bias_threshold=1.5)
    with pytest.raises(ValueError):
        solve_backbone_tilted([], 3, skeleton_mobility=0.0)
    with pytest.raises(ValueError):
        solve_backbone_tilted([], 3, tilt_eps=0.9)


def test_backbone_tilted_precomputed_classification_equivalence() -> None:
    """Passing a precomputed BackboneClassification yields identical solution/steps and includes SP time."""
    cnf = generate_random_3sat(40, ratio=4.15, seed=777)
    sol_direct, st_direct = solve_backbone_tilted(
        cnf, 40, sp_max_iters=45, max_steps=1500, restarts=3, seed=31
    )
    cls = classify_backbone_skeleton(cnf, 40, sp_max_iters=45, seed=31)
    sol_pre, st_pre = solve_backbone_tilted(
        cnf,
        40,
        sp_max_iters=45,
        max_steps=1500,
        restarts=3,
        seed=31,
        precomputed_classification=cls,
    )
    assert sol_direct == sol_pre
    assert st_direct["steps"] == st_pre["steps"]
    assert float(st_pre["elapsed_ms"]) >= cls.sp_elapsed_ms
    if sol_pre is not None:
        assert verify_solution(cnf, sol_pre)


def test_backbone_tilted_30_seed_parity_vs_cdcl() -> None:
    """30-seed randomized parity vs. exact CDCL (`n = 6..12`, `alpha = 4.26`):
    - 0 false SATs on every UNSAT instance (for both soft and two-stage modes).
    - 100% SAT parity with `solve_cdcl` and 100% `verify_solution` certification.
    """
    sat_count = 0
    unsat_count = 0

    for idx in range(30):
        n_vars = 6 + (idx % 7)  # n = 6..12
        cnf = generate_random_3sat(n_vars, ratio=4.26, seed=4200 + idx)
        sol_cdcl, _ = solve_cdcl(cnf, n_vars)

        sol_soft, _ = solve_backbone_tilted(
            cnf,
            n_vars,
            sp_max_iters=45,
            two_stage=False,
            max_steps=1500,
            restarts=4,
            seed=idx + 101,
        )
        sol_two, _ = solve_backbone_tilted(
            cnf,
            n_vars,
            sp_max_iters=45,
            two_stage=True,
            max_steps=1500,
            restarts=4,
            seed=idx + 101,
        )

        if sol_cdcl is None:
            unsat_count += 1
            assert sol_soft is None, f"Backbone-Tilted (soft) false SAT on seed {4200 + idx}"
            assert sol_two is None, f"Backbone-Tilted (two-stage) false SAT on seed {4200 + idx}"
        else:
            sat_count += 1
            assert verify_solution(cnf, sol_cdcl)
            assert sol_soft is not None, f"Backbone-Tilted (soft) missed SAT on seed {4200 + idx}"
            assert verify_solution(cnf, sol_soft), f"Soft witness failed verifier on seed {4200 + idx}"
            assert sol_two is not None, f"Backbone-Tilted (two-stage) missed SAT on seed {4200 + idx}"
            assert verify_solution(cnf, sol_two), f"Two-stage witness failed verifier on seed {4200 + idx}"

    assert sat_count >= 5 and unsat_count >= 5 and (sat_count + unsat_count == 30)


def test_backbone_tilted_never_false_sat_on_unsat_benchmarks() -> None:
    """Zero false SATs on canonical UNSAT benchmarks (`PHP_2`, `PHP_3`, `all8CNF`)."""
    php2_cnf, php2_n = generate_php(2)
    php3_cnf, php3_n = generate_php(3)
    all8_cnf, all8_n = generate_all8_cnf(3)

    for name, cnf, nv in (("PHP_2", php2_cnf, php2_n), ("PHP_3", php3_cnf, php3_n), ("all8CNF", all8_cnf, all8_n)):
        for two_stage in (False, True):
            sol, st = solve_backbone_tilted(
                cnf,
                nv,
                sp_max_iters=50,
                two_stage=two_stage,
                max_steps=800,
                restarts=3,
                seed=99,
            )
            assert sol is None, f"Backbone-Tilted (two_stage={two_stage}) returned false SAT on {name}"
            assert int(st["min_unsat_clauses"]) >= 1


def test_backbone_tilted_solves_clustered_random_3sat() -> None:
    """Verify Backbone-Tilted solves confirmed SAT random 3-SAT at n=50 and n=80 (alpha=4.10)."""
    for n_vars, alpha, start_seed in ((50, 4.10, 7100), (80, 4.10, 7200)):
        found_sat = False
        for s in range(start_seed, start_seed + 15):
            cnf = generate_random_3sat(n_vars, ratio=alpha, seed=s)
            cdcl_sol, _ = solve_cdcl(cnf, n_vars)
            if cdcl_sol is None:
                continue
            sol_soft, st_soft = solve_backbone_tilted(
                cnf,
                n_vars,
                sp_max_iters=50,
                two_stage=False,
                max_steps=5500,
                restarts=5,
                seed=s + 17,
            )
            assert sol_soft is not None and verify_solution(cnf, sol_soft)
            assert 0.0 <= float(st_soft["skeleton_fraction"]) <= 1.0
            assert 0.0 <= float(st_soft["rattler_fraction"]) <= 1.0

            sol_two, _ = solve_backbone_tilted(
                cnf,
                n_vars,
                sp_max_iters=50,
                two_stage=True,
                max_steps=5500,
                restarts=5,
                seed=s + 17,
            )
            assert sol_two is not None and verify_solution(cnf, sol_two)
            found_sat = True
            break
        assert found_sat


def test_run_backbone_tilted_experiments_json_serializable() -> None:
    """Smoke-test the experiment runner for JSON serializability and zero UNSAT false positives."""
    summary = run_backbone_tilted_experiments(
        n_values=(50,),
        alphas=(3.92, 4.10),
        instances_per_cell=2,
    )
    decoded = json.loads(json.dumps(summary))
    assert decoded["experiment"] == "backbone_tilted_hybrid_sat"
    assert len(decoded["sat_benchmark_grid"]) == 2
    assert len(decoded["unsat_soundness_audit"]) == 2
    for row in decoded["unsat_soundness_audit"]:
        assert row["backbone_tilted_returned_sat"] is False
        assert row["backbone_two_stage_returned_sat"] is False
        assert row["tilted_sat_returned_sat"] is False
