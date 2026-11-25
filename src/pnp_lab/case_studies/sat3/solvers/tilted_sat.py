"""Frontier #5A: Continuous Tilted-Angle SAT Solver with Adaptive Lagrange Clause Weights.

Inspired by the Nov 2026 18-Square Packing breakthrough (tilting 6 unit squares into
irrational orientations to escape axis-aligned deadlocks, coupled with exact zero-float
verification):

Visual Mental Model ("Tilted Squares -> Tilted Switches"):
- Every Boolean variable `x_i` (1-indexed) is lifted to a continuous tilt angle
  `theta_i in [0, pi]`:
    - `theta_i = 0`  <-> False  (`s_i = sin^2(0) = 0`)
    - `theta_i = pi` <-> True   (`s_i = sin^2(pi/2) = 1`)
    - Soft truth value: `s_i = sin^2(theta_i / 2) = (1 - cos(theta_i)) / 2 in [0, 1]`.
- Unsatisfied literal cost:
    - Positive literal `+x_i`: `u(+x_i) = 1 - s_i = cos^2(theta_i / 2)`
    - Negative literal `-x_i`: `u(-x_i) = s_i     = sin^2(theta_i / 2)`
- Smooth clause violation energy:
    - `K_c(theta) = prod_{l in c} u(l) in [0, 1]`
    - Total weighted energy: `E(theta, w) = sum_c w_c * K_c(theta)`
- **Contrast with LP's Half-Integral Trap (`x = 0.5`):**
    - In the standard CNF -> LP relaxation, `x_i = 0.5` satisfies EVERY clause of width >= 2
      (`1.5 >= 1` for 3-SAT), achieving 100% fractional feasibility even on UNSAT formulas.
    - In Tilted-Angle SAT, at the midpoint `theta_i = pi / 2` (`s_i = 0.5`), EVERY 3-SAT
      clause has strictly positive energy `K_c = (1/2)^3 = 1/8 > 0`, so `E(pi/2, 1) = m / 8 > 0`.
    - For strictly positive weights `w_c > 0`, `E(theta, w) = 0` **if and only if** snapping
      `theta_i > pi / 2` yields a genuine satisfying Boolean assignment!
- **Dynamics (CTDS-inspired RK2 + Momentum + Adaptive Clause Weights):**
    - Exact analytic gradient:
          `d u(+x_i) / d theta_i = -0.5 * sin(theta_i)`
          `d u(-x_i) / d theta_i = +0.5 * sin(theta_i)`
    - Angles are kept slightly tilted away from dead-zone poles (`[tilt_eps, pi - tilt_eps]`)
      so `sin(theta_i) >= sin(tilt_eps) > 0` everywhere and frustrated clauses can always exert
      torque.
    - Adaptive Lagrange clause weights `w_c <- w_c + beta * K_c(theta)` (with mean normalization)
      amplify frustrated clauses so the continuous trajectory tilts out of local minima.
    - Periodic Boolean snapping (`theta > pi / 2`) is checked immediately; **every** returned
      witness is certified by the exact `O(m)` verifier `verify_solution(clauses, assignment)`
      (zero floating-point illusions; strictly never hallucinates SAT on UNSAT formulas!).
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.walksat import solve_walksat
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.core.types import Assignment, CNF


@dataclass(frozen=True)
class _CompiledCNF:
    """Vectorized NumPy representation of a deduplicated, tautology-free CNF formula."""

    n_vars: int
    n_clauses: int
    max_width: int
    var_idx: np.ndarray     # shape (m, k_max), int32; 0 denotes padded dummy slot
    v_idx_flat: np.ndarray  # flattened view of var_idx for fast np.bincount
    lit_sign: np.ndarray    # shape (m, k_max), int8; +1 for +x, -1 for -x, 0 for dummy
    is_pos: np.ndarray      # shape (m, k_max), bool; True for +x literals
    neg_sign_f: np.ndarray  # shape (m, k_max), float64; -1 for +x, +1 for -x, 0 for dummy
    valid_mask: np.ndarray  # shape (m, k_max), bool; True for real literals
    all_valid: bool
    has_empty_clause: bool


def _compile_cnf(clauses: CNF, n_vars: int) -> _CompiledCNF:
    """Deduplicate literals, drop tautologies, detect empty clauses, and pack into arrays."""
    clean: List[Tuple[int, ...]] = []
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
        if not dedup:
            empty_i32 = np.zeros((0, 0), dtype=np.int32)
            empty_i8 = np.zeros((0, 0), dtype=np.int8)
            empty_bool = np.zeros((0, 0), dtype=bool)
            empty_f64 = np.zeros((0, 0), dtype=np.float64)
            return _CompiledCNF(
                n_vars=n_vars,
                n_clauses=0,
                max_width=0,
                var_idx=empty_i32,
                v_idx_flat=empty_i32.ravel(),
                lit_sign=empty_i8,
                is_pos=empty_bool,
                neg_sign_f=empty_f64,
                valid_mask=empty_bool,
                all_valid=True,
                has_empty_clause=True,
            )
        clean.append(tuple(dedup))

    m = len(clean)
    if m == 0:
        empty_i32 = np.zeros((0, 0), dtype=np.int32)
        empty_i8 = np.zeros((0, 0), dtype=np.int8)
        empty_bool = np.zeros((0, 0), dtype=bool)
        empty_f64 = np.zeros((0, 0), dtype=np.float64)
        return _CompiledCNF(
            n_vars=n_vars,
            n_clauses=0,
            max_width=0,
            var_idx=empty_i32,
            v_idx_flat=empty_i32.ravel(),
            lit_sign=empty_i8,
            is_pos=empty_bool,
            neg_sign_f=empty_f64,
            valid_mask=empty_bool,
            all_valid=True,
            has_empty_clause=False,
        )

    k_max = max(len(c) for c in clean)
    var_idx = np.zeros((m, k_max), dtype=np.int32)
    lit_sign = np.zeros((m, k_max), dtype=np.int8)
    valid_mask = np.zeros((m, k_max), dtype=bool)

    for cid, cl in enumerate(clean):
        for j, lit in enumerate(cl):
            v = abs(lit)
            if v < 1 or v > n_vars:
                raise ValueError(f"Literal {lit} references variable out of range 1..{n_vars}")
            var_idx[cid, j] = v
            lit_sign[cid, j] = 1 if lit > 0 else -1
            valid_mask[cid, j] = True

    is_pos = lit_sign > 0
    neg_sign_f = np.where(valid_mask, -lit_sign.astype(np.float64), 0.0)
    return _CompiledCNF(
        n_vars=n_vars,
        n_clauses=m,
        max_width=k_max,
        var_idx=var_idx,
        v_idx_flat=var_idx.ravel(),
        lit_sign=lit_sign,
        is_pos=is_pos,
        neg_sign_f=neg_sign_f,
        valid_mask=valid_mask,
        all_valid=bool(np.all(valid_mask)),
        has_empty_clause=False,
    )


def _eval_energy_and_grad(
    compiled: _CompiledCNF,
    theta_padded: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute per-clause energies `K_c(theta)`, total `E(theta, w)`, and exact `dE/dtheta`.

    `theta_padded` has shape `(n_vars + 1,)`, where index 0 is unused dummy padding and
    indices `1..n_vars` hold angles `theta_1..theta_n in [0, pi]`.
    """
    half = 0.5 * theta_padded
    sin_h = np.sin(half)
    cos_h = np.cos(half)
    s_val = sin_h * sin_h  # sin^2(theta / 2) = u(-x)
    c_val = cos_h * cos_h  # cos^2(theta / 2) = u(+x)
    sin_theta = 2.0 * sin_h * cos_h  # exact identity sin(theta) = 2*sin(theta/2)*cos(theta/2)

    v_idx = compiled.var_idx
    # u(l) = cos^2(theta/2) if l > 0, sin^2(theta/2) if l < 0, 1.0 for padded dummy slots
    u = np.where(compiled.is_pos, c_val[v_idx], s_val[v_idx])
    if not compiled.all_valid:
        u = np.where(compiled.valid_mask, u, 1.0)

    k_max = compiled.max_width
    if k_max == 3:
        u0 = u[:, 0]
        u1 = u[:, 1]
        u2 = u[:, 2]
        p0 = u1 * u2
        p1 = u0 * u2
        p2 = u0 * u1
        k_energy = u0 * p0
        prod_except = np.empty_like(u)
        prod_except[:, 0] = p0
        prod_except[:, 1] = p1
        prod_except[:, 2] = p2
    elif k_max == 2:
        k_energy = u[:, 0] * u[:, 1]
        prod_except = np.empty_like(u)
        prod_except[:, 0] = u[:, 1]
        prod_except[:, 1] = u[:, 0]
    elif k_max == 1:
        k_energy = u[:, 0].copy()
        prod_except = np.ones_like(u)
    else:
        prefix = np.ones_like(u)
        for j in range(1, k_max):
            prefix[:, j] = prefix[:, j - 1] * u[:, j - 1]
        suffix = np.ones_like(u)
        for j in range(k_max - 2, -1, -1):
            suffix[:, j] = suffix[:, j + 1] * u[:, j + 1]
        prod_except = prefix * suffix
        k_energy = prefix[:, -1] * u[:, -1]

    total_energy = float(np.dot(weights, k_energy))

    # dE / ds_v contribution for each literal slot: (-sign) * w_c * prod_{l' != l} u(l')
    # Then dE / dtheta_v = 0.5 * sin(theta_v) * (dE / ds_v)
    contrib = compiled.neg_sign_f * (weights[:, None] * prod_except)
    grad_s = np.bincount(
        compiled.v_idx_flat,
        weights=contrib.ravel(),
        minlength=compiled.n_vars + 1,
    )
    grad_s[0] = 0.0
    grad_theta = 0.5 * sin_theta * grad_s
    grad_theta[0] = 0.0
    return k_energy, total_energy, grad_theta


def _count_snapped_unsat(compiled: _CompiledCNF, theta_padded: np.ndarray) -> Tuple[int, np.ndarray]:
    """Snap `theta > pi/2` to Boolean bits and count unsatisfied compiled clauses."""
    bits = theta_padded > (0.5 * math.pi)
    lit_vals = bits[compiled.var_idx]
    lit_sat = np.where(compiled.is_pos, lit_vals, ~lit_vals)
    if not compiled.all_valid:
        lit_sat = compiled.valid_mask & lit_sat
    clause_sat = np.any(lit_sat, axis=1)
    unsat = int(compiled.n_clauses - np.count_nonzero(clause_sat))
    return unsat, bits


def compute_tilted_energy(
    clauses: CNF,
    theta: Sequence[float],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, float]:
    """Compute exact per-clause energies `K_c(theta)` and total `E(theta, w)` for 1-indexed `theta`.

    `theta` is a length-`n_vars` sequence of angles in `[0, pi]` where `theta[v - 1]` is `theta_v`.
    """
    n_vars = len(theta)
    compiled = _compile_cnf(clauses, n_vars)
    if compiled.has_empty_clause:
        return np.array([1.0], dtype=np.float64), float("inf")
    if compiled.n_clauses == 0:
        return np.zeros((0,), dtype=np.float64), 0.0

    theta_padded = np.zeros(n_vars + 1, dtype=np.float64)
    theta_padded[1:] = np.asarray(theta, dtype=np.float64)
    if weights is None:
        w = np.ones(compiled.n_clauses, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (compiled.n_clauses,):
            raise ValueError(
                f"Expected weights of length {compiled.n_clauses}, got shape {w.shape}"
            )
    k_energy, total_energy, _ = _eval_energy_and_grad(compiled, theta_padded, w)
    return k_energy, total_energy


def evaluate_tilted_midpoint_contrast(clauses: CNF, n_vars: int) -> Dict[str, object]:
    """Quantify the theoretical contrast between LP's `x = 0.5` trap and Tilted-Angle SAT.

    At `theta_i = pi / 2` (`s_i = 0.5`), every width-k clause has `K_c = 2^{-k} > 0`
    (`K_c = 1/8 = 0.125` for 3-SAT), so `E(pi/2, 1) > 0` strictly rejects the fractional
    midpoint — unlike LP where `x = 0.5` satisfies 100% of width >= 2 clauses.
    """
    theta_mid = np.full(n_vars, 0.5 * math.pi, dtype=np.float64)
    k_mid, e_mid = compute_tilted_energy(clauses, theta_mid)
    min_k = float(np.min(k_mid)) if len(k_mid) > 0 else 0.0
    max_k = float(np.max(k_mid)) if len(k_mid) > 0 else 0.0
    return {
        "n_vars": n_vars,
        "n_clauses": len(k_mid),
        "midpoint_theta": 0.5 * math.pi,
        "midpoint_soft_truth": 0.5,
        "midpoint_total_energy": float(e_mid),
        "midpoint_min_clause_energy": min_k,
        "midpoint_max_clause_energy": max_k,
        "escapes_half_integral_trap": bool(len(k_mid) == 0 or min_k > 0.0),
    }


def solve_tilted_sat(
    clauses: CNF,
    n_vars: int,
    max_steps: int = 12000,
    restarts: int = 8,
    lr: float = 0.45,
    momentum: float = 0.72,
    beta: float = 0.35,
    tilt_eps: float = 0.06,
    integrator: str = "rk2_momentum",
    snap_interval: int = 4,
    stall_window: int = 180,
    perturb_sigma: float = 0.28,
    seed: int = 42,
) -> Tuple[Optional[Assignment], Dict[str, object]]:
    """Solve k-SAT via continuous Tilted-Angle dynamics with adaptive Lagrange clause weights.

    Args:
        clauses: CNF formula (1-indexed signed integer literals).
        n_vars: Number of Boolean variables (`1..n_vars`).
        max_steps: Maximum total continuous integration steps across all restarts.
        restarts: Maximum number of random tilted restarts (total trajectories = `restarts + 1`).
        lr: Step size (`eta`) for angle integration.
        momentum: Velocity damping factor in `[0, 1)`.
        beta: Adaptive Lagrange weight amplification rate (`w_c <- w_c + beta * K_c(theta)`).
        tilt_eps: Boundary tilt margin in `(0, pi/4)` keeping `theta in [tilt_eps, pi - tilt_eps]`
            so `sin(theta_i)` never vanishes at poles `0` or `pi`.
        integrator: `"rk2_momentum"` (midpoint RK2 gradient + momentum) or `"momentum"`.
        snap_interval: Check snapped Boolean assignment `theta > pi/2` every `snap_interval` steps.
        stall_window: Steps without improvement in snapped unsat count before applying a small
            tilted Gaussian perturbation to escape local minima.
        perturb_sigma: Standard deviation (radians) of Gaussian stall perturbation.
        seed: PRNG seed for deterministic reproducibility.

    Returns:
        `(assignment_or_None, stats)`. Every returned non-None assignment is guaranteed to pass
        `verify_solution(clauses, assignment)`.
    """
    if n_vars < 0:
        raise ValueError("n_vars must be >= 0")
    if max_steps < 0:
        raise ValueError("max_steps must be >= 0")
    if restarts < 0:
        raise ValueError("restarts must be >= 0")
    if not (0.0 < tilt_eps < 0.25 * math.pi):
        raise ValueError("tilt_eps must lie in (0, pi/4)")
    if integrator not in ("rk2_momentum", "momentum"):
        raise ValueError(f"Unknown integrator {integrator!r}; expected 'rk2_momentum' or 'momentum'")

    t0 = time.perf_counter()

    if not clauses:
        asgn: Assignment = {v: False for v in range(1, n_vars + 1)}
        assert verify_solution(clauses, asgn)
        return asgn, {
            "status": "sat_empty_formula",
            "steps": 0,
            "restarts_used": 0,
            "perturbations": 0,
            "final_energy": 0.0,
            "min_unsat_clauses": 0,
            "midpoint_energy": 0.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    compiled = _compile_cnf(clauses, n_vars)
    if compiled.has_empty_clause:
        return None, {
            "status": "unsat_empty_clause",
            "steps": 0,
            "restarts_used": 0,
            "perturbations": 0,
            "final_energy": float("inf"),
            "min_unsat_clauses": 1,
            "midpoint_energy": float("inf"),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    if compiled.n_clauses == 0:
        asgn = {v: False for v in range(1, n_vars + 1)}
        assert verify_solution(clauses, asgn)
        return asgn, {
            "status": "sat_tautology_only",
            "steps": 0,
            "restarts_used": 0,
            "perturbations": 0,
            "final_energy": 0.0,
            "min_unsat_clauses": 0,
            "midpoint_energy": 0.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    # Reference midpoint energy (for reporting contrast with LP's x = 0.5 trap)
    theta_mid = np.full(n_vars + 1, 0.5 * math.pi, dtype=np.float64)
    theta_mid[0] = 0.0
    _, midpoint_energy, _ = _eval_energy_and_grad(
        compiled, theta_mid, np.ones(compiled.n_clauses, dtype=np.float64)
    )

    rng = np.random.default_rng(seed)
    lo = tilt_eps
    hi = math.pi - tilt_eps
    n_trajectories = restarts + 1
    steps_per_traj = max(1, max_steps // n_trajectories) if max_steps > 0 else 0

    total_steps = 0
    restarts_used = 0
    perturbations = 0
    global_min_unsat = compiled.n_clauses
    last_energy = midpoint_energy

    def _try_build_verified(bits: np.ndarray) -> Optional[Assignment]:
        cand: Assignment = {v: bool(bits[v]) for v in range(1, n_vars + 1)}
        if verify_solution(clauses, cand):
            return cand
        return None

    for traj_idx in range(n_trajectories):
        if total_steps >= max_steps:
            break
        if traj_idx > 0:
            restarts_used += 1

        # Initialize tilted angles away from the symmetric pi/2 ridge
        theta = np.zeros(n_vars + 1, dtype=np.float64)
        theta[1:] = rng.uniform(lo + 0.1, hi - 0.1, size=n_vars)
        vel = np.zeros(n_vars + 1, dtype=np.float64)
        weights = np.ones(compiled.n_clauses, dtype=np.float64)

        # Check initial snapped state
        unsat_now, bits = _count_snapped_unsat(compiled, theta)
        if unsat_now < global_min_unsat:
            global_min_unsat = unsat_now
        if unsat_now == 0:
            verified = _try_build_verified(bits)
            if verified is not None:
                return verified, {
                    "status": "sat_verified",
                    "steps": total_steps,
                    "restarts_used": restarts_used,
                    "perturbations": perturbations,
                    "final_energy": 0.0,
                    "min_unsat_clauses": 0,
                    "midpoint_energy": round(midpoint_energy, 6),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                }

        traj_best_unsat = unsat_now
        steps_since_improve = 0
        budget_this_traj = (
            max_steps - total_steps
            if traj_idx == n_trajectories - 1
            else min(steps_per_traj, max_steps - total_steps)
        )

        for local_step in range(1, budget_this_traj + 1):
            k_energy, total_energy, grad1 = _eval_energy_and_grad(compiled, theta, weights)
            last_energy = total_energy

            if integrator == "rk2_momentum":
                # Midpoint RK2 lookahead gradient: captures curvature around tilted saddles
                theta_mid_step = np.clip(theta - 0.5 * lr * grad1, lo, hi)
                theta_mid_step[0] = 0.0
                k_mid, _, grad2 = _eval_energy_and_grad(compiled, theta_mid_step, weights)
                eff_grad = grad2
                eff_k = 0.5 * (k_energy + k_mid)
            else:
                eff_grad = grad1
                eff_k = k_energy

            # Gradient clipping per coordinate prevents step blowup under sharp weights
            grad_norm = float(np.max(np.abs(eff_grad)))
            step_scale = lr / max(1.0, grad_norm)

            vel = momentum * vel - step_scale * eff_grad
            vel[0] = 0.0
            theta = np.clip(theta + vel, lo, hi)
            theta[0] = 0.0

            # Adaptive Lagrange clause weights: w_c <- w_c + beta * K_c(theta)
            # Mean-normalize so relative clause pressure grows without diverging step size
            weights = weights + beta * eff_k
            mean_w = float(np.mean(weights))
            if mean_w > 1e-12:
                weights *= 1.0 / mean_w
            # Cap extreme weight ratio to keep RK2 numerically smooth
            np.clip(weights, 0.05, 64.0, out=weights)

            total_steps += 1

            # Periodic snapping check (plus check whenever unweighted energy gets small)
            if (local_step % snap_interval == 0) or (total_energy < 0.25):
                unsat_now, bits = _count_snapped_unsat(compiled, theta)
                if unsat_now < global_min_unsat:
                    global_min_unsat = unsat_now
                if unsat_now == 0:
                    verified = _try_build_verified(bits)
                    if verified is not None:
                        return verified, {
                            "status": "sat_verified",
                            "steps": total_steps,
                            "restarts_used": restarts_used,
                            "perturbations": perturbations,
                            "final_energy": round(total_energy, 6),
                            "min_unsat_clauses": 0,
                            "midpoint_energy": round(midpoint_energy, 6),
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                        }
                if unsat_now < traj_best_unsat:
                    traj_best_unsat = unsat_now
                    steps_since_improve = 0
                else:
                    steps_since_improve += snap_interval

                # Small tilted Gaussian perturbation if trajectory stalls in a local basin
                if stall_window > 0 and steps_since_improve >= stall_window:
                    noise = rng.normal(0.0, perturb_sigma, size=n_vars)
                    theta[1:] = np.clip(theta[1:] + noise, lo, hi)
                    vel *= 0.25
                    # Mildly relax weights toward uniform while preserving top frustrated clauses
                    weights = 0.7 * weights + 0.3
                    steps_since_improve = 0
                    perturbations += 1

        # Final snap check at end of trajectory
        unsat_now, bits = _count_snapped_unsat(compiled, theta)
        if unsat_now < global_min_unsat:
            global_min_unsat = unsat_now
        if unsat_now == 0:
            verified = _try_build_verified(bits)
            if verified is not None:
                return verified, {
                    "status": "sat_verified",
                    "steps": total_steps,
                    "restarts_used": restarts_used,
                    "perturbations": perturbations,
                    "final_energy": round(last_energy, 6),
                    "min_unsat_clauses": 0,
                    "midpoint_energy": round(midpoint_energy, 6),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                }

    return None, {
        "status": "not_found",
        "steps": total_steps,
        "restarts_used": restarts_used,
        "perturbations": perturbations,
        "final_energy": round(last_energy, 6),
        "min_unsat_clauses": global_min_unsat,
        "midpoint_energy": round(midpoint_energy, 6),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def generate_all8_cnf(n_vars: int = 3) -> Tuple[CNF, int]:
    """Generate the canonical UNSAT all-8 3-CNF on 3 variables (all 2^3 clauses)."""
    if n_vars < 3:
        raise ValueError("generate_all8_cnf requires n_vars >= 3")
    clauses: CNF = []
    for signs in itertools.product((1, -1), repeat=3):
        clauses.append((signs[0] * 1, signs[1] * 2, signs[2] * 3))
    return clauses, n_vars


def run_frontier5a_experiments(
    n_values: Sequence[int] = (30, 50, 80),
    alphas: Sequence[float] = (3.5, 3.92, 4.10, 4.26),
    instances_per_cell: int = 4,
    base_seed: int = 5100,
) -> Dict[str, object]:
    """Run Frontier #5A benchmark: Tilted-SAT vs. WalkSAT vs. CDCL on confirmed SAT 3-SAT,
    plus strict UNSAT zero-false-positive audit on `PHP_3` and `all8CNF`.

    Designed to complete in well under 15 seconds while returning exact measured metrics.
    """
    t_all = time.perf_counter()
    sat_grid: List[Dict[str, object]] = []

    for n_vars in n_values:
        for alpha in alphas:
            # Find `instances_per_cell` confirmed SAT instances via exact CDCL
            sat_instances: List[Tuple[int, CNF, float, int]] = []
            probe_seed = base_seed + n_vars * 100 + int(round(alpha * 100))
            attempts = 0
            while len(sat_instances) < instances_per_cell and attempts < 80:
                cnf = generate_random_3sat(n_vars, ratio=alpha, seed=probe_seed + attempts)
                t0 = time.perf_counter()
                sol_cdcl, cdcl_stats = solve_cdcl(cnf, n_vars)
                cdcl_ms = (time.perf_counter() - t0) * 1000.0
                if sol_cdcl is not None:
                    assert verify_solution(cnf, sol_cdcl)
                    sat_instances.append((probe_seed + attempts, cnf, cdcl_ms, int(cdcl_stats["conflicts"])))
                attempts += 1

            tilted_solved = 0
            tilted_times: List[float] = []
            tilted_steps: List[int] = []
            walksat_solved = 0
            walksat_times: List[float] = []
            walksat_flips: List[int] = []
            cdcl_times = [x[2] for x in sat_instances]
            cdcl_conflicts = [x[3] for x in sat_instances]

            # Scale budgets moderately with n while keeping total benchmark fast (< 15s)
            tilted_budget = 3500 if n_vars <= 30 else (5000 if n_vars <= 50 else 7000)
            tilted_restarts = 4 if n_vars <= 50 else 5
            walksat_budget = 15000 if n_vars <= 50 else 30000

            for inst_seed, cnf, _, _ in sat_instances:
                t1 = time.perf_counter()
                sol_t, t_stats = solve_tilted_sat(
                    cnf,
                    n_vars,
                    max_steps=tilted_budget,
                    restarts=tilted_restarts,
                    seed=inst_seed + 17,
                )
                t_ms = (time.perf_counter() - t1) * 1000.0
                tilted_times.append(t_ms)
                tilted_steps.append(int(t_stats["steps"]))
                if sol_t is not None:
                    assert verify_solution(cnf, sol_t)
                    tilted_solved += 1

                t2 = time.perf_counter()
                sol_w, w_stats = solve_walksat(
                    cnf,
                    n_vars,
                    max_flips=walksat_budget,
                    noise=0.4,
                    seed=inst_seed + 17,
                )
                w_ms = (time.perf_counter() - t2) * 1000.0
                walksat_times.append(w_ms)
                walksat_flips.append(int(w_stats["flips"]))
                if sol_w is not None:
                    assert verify_solution(cnf, sol_w)
                    walksat_solved += 1

            n_inst = len(sat_instances)
            sat_grid.append(
                {
                    "n_vars": n_vars,
                    "alpha": alpha,
                    "n_clauses": int(round(n_vars * alpha)),
                    "instances": n_inst,
                    "tilted_sat_solved": tilted_solved,
                    "tilted_sat_rate": round(tilted_solved / n_inst, 4) if n_inst else 0.0,
                    "tilted_sat_mean_ms": round(float(np.mean(tilted_times)), 3) if n_inst else 0.0,
                    "tilted_sat_mean_steps": round(float(np.mean(tilted_steps)), 1) if n_inst else 0.0,
                    "walksat_solved": walksat_solved,
                    "walksat_rate": round(walksat_solved / n_inst, 4) if n_inst else 0.0,
                    "walksat_mean_ms": round(float(np.mean(walksat_times)), 3) if n_inst else 0.0,
                    "walksat_mean_flips": round(float(np.mean(walksat_flips)), 1) if n_inst else 0.0,
                    "cdcl_mean_ms": round(float(np.mean(cdcl_times)), 3) if n_inst else 0.0,
                    "cdcl_mean_conflicts": round(float(np.mean(cdcl_conflicts)), 1) if n_inst else 0.0,
                }
            )

    # UNSAT soundness audit (RP vs. coNP asymmetry: zero false positives!)
    php3_cnf, php3_n = generate_php(3)
    all8_cnf, all8_n = generate_all8_cnf(3)
    unsat_checks: List[Dict[str, object]] = []
    for name, cnf, nv in (("PHP_3", php3_cnf, php3_n), ("all8CNF", all8_cnf, all8_n)):
        midpoint = evaluate_tilted_midpoint_contrast(cnf, nv)
        sol_t, t_stats = solve_tilted_sat(cnf, nv, max_steps=1200, restarts=3, seed=99)
        sol_w, w_stats = solve_walksat(cnf, nv, max_flips=4000, seed=99)
        assert sol_t is None, f"Tilted-SAT returned false SAT on {name}!"
        assert sol_w is None, f"WalkSAT returned false SAT on {name}!"
        unsat_checks.append(
            {
                "name": name,
                "n_vars": nv,
                "n_clauses": len(cnf),
                "tilted_sat_returned_sat": sol_t is not None,
                "walksat_returned_sat": sol_w is not None,
                "tilted_min_unsat_clauses": int(t_stats["min_unsat_clauses"]),
                "tilted_final_energy": float(t_stats["final_energy"]),
                "midpoint_total_energy": float(midpoint["midpoint_total_energy"]),
                "midpoint_min_clause_energy": float(midpoint["midpoint_min_clause_energy"]),
            }
        )

    return {
        "frontier": "5A_tilted_angle_continuous_sat",
        "sat_benchmark_grid": sat_grid,
        "unsat_soundness_audit": unsat_checks,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
    }


__all__ = [
    "compute_tilted_energy",
    "evaluate_tilted_midpoint_contrast",
    "generate_all8_cnf",
    "run_frontier5a_experiments",
    "solve_tilted_sat",
]
