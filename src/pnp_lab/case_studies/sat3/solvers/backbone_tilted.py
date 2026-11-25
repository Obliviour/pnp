"""Backbone-Tilted Hybrid SAT Solver ("18-Square Packing: Jammed Skeleton vs. Floating Rattlers").

Inspired by the Nov 2026 18-Square Packing breakthrough (`r/mathmemes/1y1eoza`), where ~12 unit
squares lock into a rigid *jammed skeleton* while 4–6 *floating rattler* squares slide freely in
pockets, this hybrid combines 1-RSB Survey Propagation with Continuous Tilted-Angle SAT:

1. **Step 1 — Skeleton Detection via Survey Propagation (`classify_backbone_skeleton`):**
   Run a lightweight burst of asynchronous Survey Propagation (`run_survey_propagation`, e.g.
   40–60 iterations) to estimate each variable's cavity bias `b_i = W_i^+ - W_i^- in [-1, 1]`
   and paramagnetic freedom `W_i^0 in [0, 1]`.
   - **Jammed Skeleton:** `|b_i| >= bias_threshold` (cluster-polarized variables).
   - **Floating Rattlers:** `|b_i| < bias_threshold` (free/weakly polarized variables).

2. **Step 2 — Backbone-Biased Tilted-Angle Initialization & Differential Mobility:**
   - Initialize jammed skeleton angles tilted toward their SP cavity polarity:
         `theta_i = pi/2 + bias_strength * b_i * (pi/2 - tilt_eps)`  (+ tiny jitter)
     while keeping floating rattler angles centered near `pi/2` with full mobility (`1.0`).
   - Assign skeleton variables damped mobility (`skeleton_mobility < 1.0`, interpolated by `|b_i|`)
     so rattlers rapidly adjust inside their pockets while frustrated Lagrange clause weights can
     still smoothly yield/flip mispredicted skeleton angles.
   - If the biased basin stalls, fall back to unbiased uniform tilted restarts so finite-size SP
     errors never permanently trap the solver.
   - Optionally enable a **two-stage variant** (`two_stage=True`): when SP converges with strong
     polarities, tentatively fix the top `k` most-frozen skeleton variables, simplify with BCP,
     and run biased RK2 tilting on the reduced residual — falling back seamlessly to Stage 2 on
     the full formula if Stage 1 hits a contradiction or stalls.
   - **Invariant #1 (`verify_solution`):** Every returned SAT witness is strictly verified by the
     exact `O(m)` Boolean verifier `verify_solution(clauses, assignment)` (zero false SATs).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.survey_prop import (
    _preprocess_clauses,
    _simplify_and_bcp,
    run_survey_propagation,
)
from pnp_lab.case_studies.sat3.solvers.tilted_sat import (
    _CompiledCNF,
    _compile_cnf,
    _count_snapped_unsat,
    _eval_energy_and_grad,
    generate_all8_cnf,
    solve_tilted_sat,
)
from pnp_lab.case_studies.sat3.solvers.walksat import solve_walksat
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.core.types import Assignment, CNF


@dataclass(frozen=True)
class BackboneClassification:
    """Partition of Boolean variables into Jammed Skeleton vs. Floating Rattlers via SP."""

    n_vars: int
    sp_converged: bool
    sp_iterations: int
    sp_max_eta: float
    sp_mean_eta: float
    sp_contradiction: bool
    sp_elapsed_ms: float
    bias_threshold: float
    # 1-indexed arrays of shape (n_vars + 1,) with index 0 unused:
    cavity_bias: np.ndarray        # b_i = W_i^+ - W_i^- in [-1, 1]
    paramagnetic_w0: np.ndarray    # W_i^0 in [0, 1]
    is_skeleton: np.ndarray        # bool mask: |b_i| >= bias_threshold
    skeleton_vars: Tuple[int, ...]
    rattler_vars: Tuple[int, ...]
    skeleton_fraction: float
    rattler_fraction: float


def classify_backbone_skeleton(
    clauses: CNF,
    n_vars: int,
    sp_max_iters: int = 50,
    sp_tol: float = 1e-3,
    bias_threshold: float = 0.25,
    sp_damping: float = 0.0,
    seed: int = 42,
) -> BackboneClassification:
    """Step 1: Run a lightweight SP burst and classify Jammed Skeleton vs. Floating Rattlers.

    Args:
        clauses: CNF formula (1-indexed signed literals).
        n_vars: Number of variables (`1..n_vars`).
        sp_max_iters: Maximum asynchronous Survey Propagation sweeps (typically 40–60).
        sp_tol: Convergence tolerance on `max |eta_new - eta_old|`.
        bias_threshold: Cutoff on `|b_i| = |W_i^+ - W_i^-|` separating skeleton from rattlers.
        sp_damping: Optional SP message damping in `[0, 1)`.
        seed: PRNG seed for SP sweep order and initialization.

    Returns:
        `BackboneClassification` containing per-variable cavity biases `b_i`, paramagnetic
        freedoms `W_i^0`, and skeleton/rattler partition.
    """
    if n_vars < 0:
        raise ValueError("n_vars must be >= 0")
    if sp_max_iters < 0:
        raise ValueError("sp_max_iters must be >= 0")
    if not (0.0 <= bias_threshold <= 1.0):
        raise ValueError("bias_threshold must lie in [0.0, 1.0]")

    t0 = time.perf_counter()
    sp_res = run_survey_propagation(
        clauses,
        n_vars,
        max_iters=sp_max_iters,
        tol=sp_tol,
        damping=sp_damping,
        seed=seed,
        frozen_threshold=bias_threshold,
    )
    sp_ms = (time.perf_counter() - t0) * 1000.0

    cavity_bias = np.zeros(n_vars + 1, dtype=np.float64)
    paramagnetic_w0 = np.ones(n_vars + 1, dtype=np.float64)
    paramagnetic_w0[0] = 0.0
    is_skeleton = np.zeros(n_vars + 1, dtype=bool)

    skeleton_list: List[int] = []
    rattler_list: List[int] = []

    for v in range(1, n_vars + 1):
        w_pos, w_neg, w_zero = sp_res.biases.get(v, (0.0, 0.0, 1.0))
        b_i = float(w_pos - w_neg)
        cavity_bias[v] = b_i
        paramagnetic_w0[v] = float(w_zero)
        if abs(b_i) >= bias_threshold:
            is_skeleton[v] = True
            skeleton_list.append(v)
        else:
            rattler_list.append(v)

    if n_vars > 0:
        sk_frac = len(skeleton_list) / n_vars
        rt_frac = len(rattler_list) / n_vars
    else:
        sk_frac = 0.0
        rt_frac = 0.0

    return BackboneClassification(
        n_vars=n_vars,
        sp_converged=sp_res.converged,
        sp_iterations=sp_res.iterations,
        sp_max_eta=sp_res.max_eta,
        sp_mean_eta=sp_res.mean_eta,
        sp_contradiction=sp_res.contradiction_detected,
        sp_elapsed_ms=round(sp_ms, 4),
        bias_threshold=bias_threshold,
        cavity_bias=cavity_bias,
        paramagnetic_w0=paramagnetic_w0,
        is_skeleton=is_skeleton,
        skeleton_vars=tuple(skeleton_list),
        rattler_vars=tuple(rattler_list),
        skeleton_fraction=sk_frac,
        rattler_fraction=rt_frac,
    )


def compute_backbone_mobility(
    cavity_bias: np.ndarray,
    is_skeleton: np.ndarray,
    skeleton_mobility: float = 0.65,
) -> np.ndarray:
    """Compute per-variable RK2 mobility weights (1-indexed, index 0 = 0.0).

    - Floating rattlers (`~is_skeleton`) receive full mobility `1.0`.
    - Jammed skeleton variables receive damped mobility interpolated smoothly by `|b_i|`:
      `m_i = skeleton_mobility + (1 - skeleton_mobility) * (1 - |b_i|) in [skeleton_mobility, 1]`.
    """
    if not (0.0 < skeleton_mobility <= 1.0):
        raise ValueError("skeleton_mobility must lie in (0.0, 1.0]")
    mobility = np.ones_like(cavity_bias, dtype=np.float64)
    mobility[0] = 0.0
    abs_b = np.clip(np.abs(cavity_bias), 0.0, 1.0)
    sk_mob = skeleton_mobility + (1.0 - skeleton_mobility) * (1.0 - abs_b)
    mobility[1:] = np.where(is_skeleton[1:], sk_mob[1:], 1.0)
    return mobility


def initialize_backbone_tilted_angles(
    cavity_bias: np.ndarray,
    is_skeleton: np.ndarray,
    bias_strength: float = 0.85,
    tilt_eps: float = 0.06,
    skeleton_init_jitter: float = 0.06,
    rattler_init_jitter: float = 0.35,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Step 2 initialization: tilt jammed skeleton toward SP polarity, center rattlers near pi/2.

    For jammed skeleton variables (`is_skeleton[i] == True`):
        `theta_i = pi/2 + bias_strength * b_i * (pi/2 - tilt_eps) + N(0, skeleton_init_jitter)`
    For floating rattlers (`is_skeleton[i] == False`):
        `theta_i = pi/2 + Uniform(-rattler_init_jitter, rattler_init_jitter)`
    All angles `1..n_vars` are clipped to `[tilt_eps, pi - tilt_eps]`; index 0 is 0.0.
    """
    if not (0.0 <= bias_strength <= 1.0):
        raise ValueError("bias_strength must lie in [0.0, 1.0]")
    if not (0.0 < tilt_eps < 0.25 * math.pi):
        raise ValueError("tilt_eps must lie in (0, pi/4)")

    n_vars = len(cavity_bias) - 1
    lo = tilt_eps
    hi = math.pi - tilt_eps
    half_pi = 0.5 * math.pi
    span = half_pi - tilt_eps

    theta = np.zeros(n_vars + 1, dtype=np.float64)
    if n_vars == 0:
        return theta

    sk_base = half_pi + bias_strength * cavity_bias[1:] * span
    rt_base = np.full(n_vars, half_pi, dtype=np.float64)

    if rng is not None:
        if skeleton_init_jitter > 0.0:
            sk_base = sk_base + rng.normal(0.0, skeleton_init_jitter, size=n_vars)
        if rattler_init_jitter > 0.0:
            rt_base = rt_base + rng.uniform(-rattler_init_jitter, rattler_init_jitter, size=n_vars)

    theta[1:] = np.where(is_skeleton[1:], sk_base, rt_base)
    theta[1:] = np.clip(theta[1:], lo, hi)
    theta[0] = 0.0
    return theta


def _run_tilted_rk2_core(
    compiled: _CompiledCNF,
    original_clauses: CNF,
    n_vars_orig: int,
    cavity_bias: np.ndarray,
    is_skeleton: np.ndarray,
    *,
    max_steps: int,
    restarts: int,
    bias_strength: float,
    skeleton_mobility: float,
    lr: float,
    momentum: float,
    beta: float,
    tilt_eps: float,
    snap_interval: int,
    stall_window: int,
    perturb_sigma: float,
    rng: np.random.Generator,
    fixed_map: Optional[Dict[int, bool]] = None,
    new_to_old: Optional[Dict[int, int]] = None,
) -> Tuple[Optional[Assignment], Dict[str, object]]:
    """Run backbone-biased RK2 Tilted-SAT trajectories with unbiased fallback restarts.

    Supports both full-formula execution (`fixed_map=None`) and reduced-residual execution
    (`fixed_map` + `new_to_old`), always checking `verify_solution(original_clauses, full)`
    before returning any SAT assignment.
    """
    n_active = compiled.n_vars
    lo = tilt_eps
    hi = math.pi - tilt_eps
    n_trajectories = restarts + 1
    steps_per_traj = max(1, max_steps // n_trajectories) if max_steps > 0 else 0
    has_skeleton = bool(np.any(is_skeleton[1:])) if n_active > 0 else False

    base_mobility = compute_backbone_mobility(
        cavity_bias, is_skeleton, skeleton_mobility=skeleton_mobility
    )
    uniform_mobility = np.ones(n_active + 1, dtype=np.float64)
    uniform_mobility[0] = 0.0

    total_steps = 0
    restarts_used = 0
    fallback_restarts_used = 0
    perturbations = 0
    global_min_unsat = compiled.n_clauses
    last_energy = float(compiled.n_clauses) * 0.125

    def _lift_and_verify(bits: np.ndarray) -> Optional[Assignment]:
        if fixed_map is None or new_to_old is None:
            cand: Assignment = {v: bool(bits[v]) for v in range(1, n_vars_orig + 1)}
        else:
            cand = {v: fixed_map.get(v, False) for v in range(1, n_vars_orig + 1)}
            for new_v, orig_v in new_to_old.items():
                cand[orig_v] = bool(bits[new_v])
        if verify_solution(original_clauses, cand):
            return cand
        return None

    for traj_idx in range(n_trajectories):
        if total_steps >= max_steps:
            break
        if traj_idx > 0:
            restarts_used += 1

        # Trajectory schedule:
        #   - traj 0 (if skeleton detected): full SP-biased tilt + differential mobility
        #   - traj 1 (if skeleton detected): softer SP-biased tilt (neighboring cluster probe)
        #   - traj >= 2 (or paramagnetic formula with no skeleton): unbiased uniform fallback
        if has_skeleton and traj_idx == 0:
            theta = initialize_backbone_tilted_angles(
                cavity_bias,
                is_skeleton,
                bias_strength=bias_strength,
                tilt_eps=tilt_eps,
                skeleton_init_jitter=0.06,
                rattler_init_jitter=0.35,
                rng=rng,
            )
            mobility = base_mobility
        elif has_skeleton and traj_idx == 1:
            theta = initialize_backbone_tilted_angles(
                cavity_bias,
                is_skeleton,
                bias_strength=0.65 * bias_strength,
                tilt_eps=tilt_eps,
                skeleton_init_jitter=0.22,
                rattler_init_jitter=0.50,
                rng=rng,
            )
            mobility = 0.5 * (base_mobility + uniform_mobility)
            mobility[0] = 0.0
        else:
            if has_skeleton and traj_idx >= 2:
                fallback_restarts_used += 1
            theta = np.zeros(n_active + 1, dtype=np.float64)
            theta[1:] = rng.uniform(lo + 0.1, hi - 0.1, size=n_active)
            mobility = uniform_mobility

        vel = np.zeros(n_active + 1, dtype=np.float64)
        weights = np.ones(compiled.n_clauses, dtype=np.float64)

        unsat_now, bits = _count_snapped_unsat(compiled, theta)
        if unsat_now < global_min_unsat:
            global_min_unsat = unsat_now
        if unsat_now == 0:
            verified = _lift_and_verify(bits)
            if verified is not None:
                return verified, {
                    "steps": total_steps,
                    "restarts_used": restarts_used,
                    "fallback_restarts_used": fallback_restarts_used,
                    "perturbations": perturbations,
                    "final_energy": 0.0,
                    "min_unsat_clauses": 0,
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

            # Midpoint RK2 lookahead weighted by differential mobility (rattlers = 1.0)
            theta_mid_step = np.clip(theta - 0.5 * lr * mobility * grad1, lo, hi)
            theta_mid_step[0] = 0.0
            k_mid, _, grad2 = _eval_energy_and_grad(compiled, theta_mid_step, weights)
            eff_grad = mobility * grad2
            eff_k = 0.5 * (k_energy + k_mid)

            grad_norm = float(np.max(np.abs(eff_grad)))
            step_scale = lr / max(1.0, grad_norm)

            vel = momentum * vel - step_scale * eff_grad
            vel[0] = 0.0
            theta = np.clip(theta + vel, lo, hi)
            theta[0] = 0.0

            # Adaptive Lagrange clause weights
            weights = weights + beta * eff_k
            mean_w = float(np.mean(weights))
            if mean_w > 1e-12:
                weights *= 1.0 / mean_w
            np.clip(weights, 0.05, 64.0, out=weights)

            total_steps += 1

            if (local_step % snap_interval == 0) or (total_energy < 0.25):
                unsat_now, bits = _count_snapped_unsat(compiled, theta)
                if unsat_now < global_min_unsat:
                    global_min_unsat = unsat_now
                if unsat_now == 0:
                    verified = _lift_and_verify(bits)
                    if verified is not None:
                        return verified, {
                            "steps": total_steps,
                            "restarts_used": restarts_used,
                            "fallback_restarts_used": fallback_restarts_used,
                            "perturbations": perturbations,
                            "final_energy": round(total_energy, 6),
                            "min_unsat_clauses": 0,
                        }

                if unsat_now < traj_best_unsat:
                    traj_best_unsat = unsat_now
                    steps_since_improve = 0
                else:
                    steps_since_improve += snap_interval

                if stall_window > 0 and steps_since_improve >= stall_window:
                    # Rattlers get full kick; jammed skeleton gets proportionally gentler kick
                    noise = rng.normal(0.0, perturb_sigma, size=n_active) * mobility[1:]
                    theta[1:] = np.clip(theta[1:] + noise, lo, hi)
                    vel *= 0.25
                    weights = 0.7 * weights + 0.3
                    steps_since_improve = 0
                    perturbations += 1

        # Final snap check at end of trajectory
        unsat_now, bits = _count_snapped_unsat(compiled, theta)
        if unsat_now < global_min_unsat:
            global_min_unsat = unsat_now
        if unsat_now == 0:
            verified = _lift_and_verify(bits)
            if verified is not None:
                return verified, {
                    "steps": total_steps,
                    "restarts_used": restarts_used,
                    "fallback_restarts_used": fallback_restarts_used,
                    "perturbations": perturbations,
                    "final_energy": round(last_energy, 6),
                    "min_unsat_clauses": 0,
                }

    return None, {
        "steps": total_steps,
        "restarts_used": restarts_used,
        "fallback_restarts_used": fallback_restarts_used,
        "perturbations": perturbations,
        "final_energy": round(last_energy, 6),
        "min_unsat_clauses": global_min_unsat,
    }


def solve_backbone_tilted(
    clauses: CNF,
    n_vars: int,
    *,
    sp_max_iters: int = 50,
    sp_tol: float = 1e-3,
    sp_damping: float = 0.0,
    bias_threshold: float = 0.25,
    bias_strength: float = 0.85,
    skeleton_mobility: float = 0.65,
    two_stage: bool = False,
    two_stage_fix_fraction: float = 0.12,
    two_stage_min_bias: float = 0.65,
    max_steps: int = 12000,
    restarts: int = 8,
    lr: float = 0.45,
    momentum: float = 0.72,
    beta: float = 0.35,
    tilt_eps: float = 0.06,
    snap_interval: int = 4,
    stall_window: int = 180,
    perturb_sigma: float = 0.28,
    seed: int = 42,
    precomputed_classification: Optional[BackboneClassification] = None,
) -> Tuple[Optional[Assignment], Dict[str, object]]:
    """Solve k-SAT with the Backbone-Tilted Hybrid (SP Skeleton Detection + Tilted RK2).

    Args:
        clauses: CNF formula (1-indexed signed literals).
        n_vars: Number of Boolean variables (`1..n_vars`).
        sp_max_iters: Lightweight Survey Propagation sweep budget (default 50).
        sp_tol: SP convergence tolerance.
        sp_damping: Optional SP message damping in `[0, 1)`.
        bias_threshold: Cutoff on `|W_i^+ - W_i^-|` defining Jammed Skeleton vs. Rattlers.
        bias_strength: Tilt strength in `[0, 1]` toward SP cavity polarity at initialization.
        skeleton_mobility: Base RK2 mobility in `(0, 1]` for jammed skeleton variables
            (floating rattlers always keep full mobility `1.0`).
        two_stage: If True and SP converges with strong polarities, first try fixing the top
            `two_stage_fix_fraction` most-frozen skeleton variables (`|b_i| >= two_stage_min_bias`)
            + BCP + residual biased tilting, falling back to full-system biased tilting on
            contradiction or stall.
        two_stage_fix_fraction: Fraction of variables tentatively fixed in Stage 1.
        two_stage_min_bias: Minimum `|b_i|` required to tentatively fix a variable in Stage 1.
        max_steps: Maximum total RK2 integration steps across all stages/restarts.
        restarts: Number of restarts in full-system tilting (total trajectories = `restarts + 1`).
        lr, momentum, beta, tilt_eps, snap_interval, stall_window, perturb_sigma:
            Continuous Tilted-Angle RK2 hyperparameters (matched to `solve_tilted_sat`).
        seed: Deterministic PRNG seed.
        precomputed_classification: Optional precomputed `BackboneClassification` from Step 1
            (used when racing soft vs. two-stage variants on the same formula; its `sp_elapsed_ms`
            is still added honestly to reported `elapsed_ms`).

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
    if not (0.0 <= bias_threshold <= 1.0):
        raise ValueError("bias_threshold must lie in [0.0, 1.0]")
    if not (0.0 <= bias_strength <= 1.0):
        raise ValueError("bias_strength must lie in [0.0, 1.0]")
    if not (0.0 < skeleton_mobility <= 1.0):
        raise ValueError("skeleton_mobility must lie in (0.0, 1.0]")
    if not (0.0 < tilt_eps < 0.25 * math.pi):
        raise ValueError("tilt_eps must lie in (0, pi/4)")

    t_total = time.perf_counter()
    used_precomputed_sp = precomputed_classification is not None

    def _base_stats(
        status: str,
        *,
        cls: Optional[BackboneClassification] = None,
        steps: int = 0,
        restarts_used: int = 0,
        fallback_restarts_used: int = 0,
        perturbations: int = 0,
        final_energy: float = 0.0,
        min_unsat_clauses: int = 0,
        rk2_ms: float = 0.0,
        two_stage_attempted: bool = False,
        two_stage_fixed_vars: int = 0,
        two_stage_bcp_propagated: int = 0,
        two_stage_contradiction: bool = False,
        stage_solved: str = "none",
    ) -> Dict[str, object]:
        wall_ms = (time.perf_counter() - t_total) * 1000.0
        if used_precomputed_sp and cls is not None:
            wall_ms += cls.sp_elapsed_ms
        return {
            "status": status,
            "steps": steps,
            "sp_iterations": cls.sp_iterations if cls is not None else 0,
            "sp_converged": cls.sp_converged if cls is not None else False,
            "sp_max_eta": round(cls.sp_max_eta, 6) if cls is not None else 0.0,
            "sp_elapsed_ms": cls.sp_elapsed_ms if cls is not None else 0.0,
            "rk2_elapsed_ms": round(rk2_ms, 4),
            "elapsed_ms": round(wall_ms, 4),
            "skeleton_count": len(cls.skeleton_vars) if cls is not None else 0,
            "rattler_count": len(cls.rattler_vars) if cls is not None else n_vars,
            "skeleton_fraction": round(cls.skeleton_fraction, 6) if cls is not None else 0.0,
            "rattler_fraction": (
                round(cls.rattler_fraction, 6)
                if cls is not None
                else (1.0 if n_vars > 0 else 0.0)
            ),
            "restarts_used": restarts_used,
            "fallback_restarts_used": fallback_restarts_used,
            "perturbations": perturbations,
            "final_energy": final_energy,
            "min_unsat_clauses": min_unsat_clauses,
            "two_stage_attempted": two_stage_attempted,
            "two_stage_fixed_vars": two_stage_fixed_vars,
            "two_stage_bcp_propagated": two_stage_bcp_propagated,
            "two_stage_contradiction": two_stage_contradiction,
            "stage_solved": stage_solved,
        }

    if not clauses:
        asgn: Assignment = {v: False for v in range(1, n_vars + 1)}
        assert verify_solution(clauses, asgn)
        return asgn, _base_stats("sat_empty_formula", stage_solved="trivial")

    compiled = _compile_cnf(clauses, n_vars)
    if compiled.has_empty_clause:
        return None, _base_stats(
            "unsat_empty_clause",
            final_energy=float("inf"),
            min_unsat_clauses=1,
        )

    if compiled.n_clauses == 0:
        asgn = {v: False for v in range(1, n_vars + 1)}
        assert verify_solution(clauses, asgn)
        return asgn, _base_stats("sat_tautology_only", stage_solved="trivial")

    # Step 1: Lightweight Survey Propagation skeleton/rattler classification
    if precomputed_classification is not None:
        if precomputed_classification.n_vars != n_vars:
            raise ValueError(
                f"precomputed_classification.n_vars={precomputed_classification.n_vars} != {n_vars}"
            )
        cls = precomputed_classification
    else:
        cls = classify_backbone_skeleton(
            clauses,
            n_vars,
            sp_max_iters=sp_max_iters,
            sp_tol=sp_tol,
            bias_threshold=bias_threshold,
            sp_damping=sp_damping,
            seed=seed,
        )

    rng = np.random.default_rng(seed + 1009)
    t_rk2 = time.perf_counter()

    stage1_steps = 0
    stage1_restarts = 0
    stage1_fallbacks = 0
    stage1_perturbs = 0
    two_stage_attempted = False
    two_stage_fixed_vars = 0
    two_stage_bcp_propagated = 0
    two_stage_contradiction = False

    # Optional Stage 1 (Two-Stage Skeleton Fixing):
    # Only engage if SP converged cleanly without contradiction and detected strong polarities.
    if (
        two_stage
        and cls.sp_converged
        and not cls.sp_contradiction
        and cls.sp_max_eta >= 0.10
        and len(cls.skeleton_vars) > 0
    ):
        strong = [
            (abs(float(cls.cavity_bias[v])), v, bool(cls.cavity_bias[v] > 0.0))
            for v in cls.skeleton_vars
            if abs(float(cls.cavity_bias[v])) >= two_stage_min_bias
        ]
        strong.sort(key=lambda item: (-item[0], item[1]))
        if strong:
            two_stage_attempted = True
            k_fix = min(len(strong), max(1, int(round(two_stage_fix_fraction * n_vars))))
            fixed_init = {v: pol for _, v, pol in strong[:k_fix]}
            two_stage_fixed_vars = len(fixed_init)

            clean_clauses, _ = _preprocess_clauses(clauses)
            residual, fixed_after_bcp, bcp_cnt = _simplify_and_bcp(clean_clauses, fixed_init)
            two_stage_bcp_propagated = bcp_cnt

            if residual is None:
                two_stage_contradiction = True
            elif not residual:
                cand = {v: fixed_after_bcp.get(v, False) for v in range(1, n_vars + 1)}
                if verify_solution(clauses, cand):
                    rk2_ms = (time.perf_counter() - t_rk2) * 1000.0
                    return cand, _base_stats(
                        "sat_verified",
                        cls=cls,
                        steps=0,
                        rk2_ms=rk2_ms,
                        two_stage_attempted=True,
                        two_stage_fixed_vars=two_stage_fixed_vars,
                        two_stage_bcp_propagated=two_stage_bcp_propagated,
                        stage_solved="two_stage_bcp",
                    )
            else:
                # Remap residual variables cleanly to 1..k_rem and carry over SP biases
                active_vars = sorted({abs(lit) for cl in residual for lit in cl})
                old_to_new = {v: idx + 1 for idx, v in enumerate(active_vars)}
                new_to_old = {idx + 1: v for idx, v in enumerate(active_vars)}
                remapped: CNF = [
                    tuple(old_to_new[abs(lit)] if lit > 0 else -old_to_new[abs(lit)] for lit in cl)
                    for cl in residual
                ]
                k_rem = len(active_vars)
                res_compiled = _compile_cnf(remapped, k_rem)
                res_bias = np.zeros(k_rem + 1, dtype=np.float64)
                res_is_sk = np.zeros(k_rem + 1, dtype=bool)
                for new_v, orig_v in new_to_old.items():
                    res_bias[new_v] = cls.cavity_bias[orig_v]
                    res_is_sk[new_v] = cls.is_skeleton[orig_v]

                stage1_budget = max(1, int(0.45 * max_steps)) if max_steps > 0 else 0
                stage1_restarts_budget = max(1, restarts // 2) if restarts > 0 else 0

                sol_s1, st_s1 = _run_tilted_rk2_core(
                    res_compiled,
                    clauses,
                    n_vars,
                    res_bias,
                    res_is_sk,
                    max_steps=stage1_budget,
                    restarts=stage1_restarts_budget,
                    bias_strength=bias_strength,
                    skeleton_mobility=skeleton_mobility,
                    lr=lr,
                    momentum=momentum,
                    beta=beta,
                    tilt_eps=tilt_eps,
                    snap_interval=snap_interval,
                    stall_window=stall_window,
                    perturb_sigma=perturb_sigma,
                    rng=rng,
                    fixed_map=fixed_after_bcp,
                    new_to_old=new_to_old,
                )
                stage1_steps = int(st_s1["steps"])
                stage1_restarts = int(st_s1["restarts_used"])
                stage1_fallbacks = int(st_s1["fallback_restarts_used"])
                stage1_perturbs = int(st_s1["perturbations"])
                if sol_s1 is not None:
                    rk2_ms = (time.perf_counter() - t_rk2) * 1000.0
                    return sol_s1, _base_stats(
                        "sat_verified",
                        cls=cls,
                        steps=stage1_steps,
                        restarts_used=stage1_restarts,
                        fallback_restarts_used=stage1_fallbacks,
                        perturbations=stage1_perturbs,
                        final_energy=float(st_s1["final_energy"]),
                        min_unsat_clauses=0,
                        rk2_ms=rk2_ms,
                        two_stage_attempted=True,
                        two_stage_fixed_vars=two_stage_fixed_vars,
                        two_stage_bcp_propagated=two_stage_bcp_propagated,
                        stage_solved="two_stage_residual",
                    )

    # Step 2 (Primary full-system biased RK2 tilting with unbiased fallback restarts)
    remaining_steps = max(0, max_steps - stage1_steps)
    sol, core_stats = _run_tilted_rk2_core(
        compiled,
        clauses,
        n_vars,
        cls.cavity_bias,
        cls.is_skeleton,
        max_steps=remaining_steps,
        restarts=restarts,
        bias_strength=bias_strength,
        skeleton_mobility=skeleton_mobility,
        lr=lr,
        momentum=momentum,
        beta=beta,
        tilt_eps=tilt_eps,
        snap_interval=snap_interval,
        stall_window=stall_window,
        perturb_sigma=perturb_sigma,
        rng=rng,
    )
    rk2_ms = (time.perf_counter() - t_rk2) * 1000.0

    total_steps = stage1_steps + int(core_stats["steps"])
    total_restarts = stage1_restarts + int(core_stats["restarts_used"])
    total_fallbacks = stage1_fallbacks + int(core_stats["fallback_restarts_used"])
    total_perturbs = stage1_perturbs + int(core_stats["perturbations"])

    if sol is not None:
        # Invariant #1 defense-in-depth check
        if not verify_solution(clauses, sol):
            raise RuntimeError("Internal bug: Backbone-Tilted solver produced invalid witness!")
        stage_tag = (
            "full_fallback_after_two_stage"
            if two_stage_attempted
            else ("full_fallback_unbiased" if total_fallbacks > 0 else "full_biased_rk2")
        )
        return sol, _base_stats(
            "sat_verified",
            cls=cls,
            steps=total_steps,
            restarts_used=total_restarts,
            fallback_restarts_used=total_fallbacks,
            perturbations=total_perturbs,
            final_energy=float(core_stats["final_energy"]),
            min_unsat_clauses=0,
            rk2_ms=rk2_ms,
            two_stage_attempted=two_stage_attempted,
            two_stage_fixed_vars=two_stage_fixed_vars,
            two_stage_bcp_propagated=two_stage_bcp_propagated,
            two_stage_contradiction=two_stage_contradiction,
            stage_solved=stage_tag,
        )

    return None, _base_stats(
        "not_found",
        cls=cls,
        steps=total_steps,
        restarts_used=total_restarts,
        fallback_restarts_used=total_fallbacks,
        perturbations=total_perturbs,
        final_energy=float(core_stats["final_energy"]),
        min_unsat_clauses=int(core_stats["min_unsat_clauses"]),
        rk2_ms=rk2_ms,
        two_stage_attempted=two_stage_attempted,
        two_stage_fixed_vars=two_stage_fixed_vars,
        two_stage_bcp_propagated=two_stage_bcp_propagated,
        two_stage_contradiction=two_stage_contradiction,
        stage_solved="none",
    )


def run_backbone_tilted_experiments(
    n_values: Sequence[int] = (50, 80, 100),
    alphas: Sequence[float] = (3.92, 4.10, 4.20),
    instances_per_cell: int = 3,
    base_seed: int = 8100,
    sp_max_iters: int = 45,
    bias_threshold: float = 0.25,
) -> Dict[str, object]:
    """Honest head-to-head race: Backbone-Tilted (soft & two-stage) vs. pure Tilted-SAT,
    WalkSAT, and CDCL on confirmed SAT random 3-SAT at `n in (50, 80, 100)` across
    `alpha in (3.92, 4.10, 4.20)`, plus zero-false-SAT UNSAT audit on `PHP_3` and `all8CNF`.

    Designed to finish under 15–20 seconds while reporting exact, unvarnished metrics.
    """
    t_all = time.perf_counter()
    sat_grid: List[Dict[str, object]] = []

    for n_vars in n_values:
        # Matched step budgets for fair comparison between pure Tilted-SAT and Backbone-Tilted
        tilted_budget = 2400 if n_vars <= 50 else (3200 if n_vars <= 80 else 4000)
        tilted_restarts = 4
        walksat_budget = 15000 if n_vars <= 50 else (25000 if n_vars <= 80 else 40000)

        for alpha in alphas:
            # Discover `instances_per_cell` confirmed SAT formulas via exact CDCL
            sat_instances: List[Tuple[int, CNF, float, int]] = []
            probe_seed = base_seed + n_vars * 100 + int(round(alpha * 100))
            attempts = 0
            while len(sat_instances) < instances_per_cell and attempts < 60:
                cnf = generate_random_3sat(n_vars, ratio=alpha, seed=probe_seed + attempts)
                t0 = time.perf_counter()
                sol_cdcl, cdcl_stats = solve_cdcl(cnf, n_vars)
                cdcl_ms = (time.perf_counter() - t0) * 1000.0
                if sol_cdcl is not None:
                    assert verify_solution(cnf, sol_cdcl)
                    sat_instances.append(
                        (probe_seed + attempts, cnf, cdcl_ms, int(cdcl_stats["conflicts"]))
                    )
                attempts += 1

            bt_solved = 0
            bt_times: List[float] = []
            bt_rk2_times: List[float] = []
            bt_sp_times: List[float] = []
            bt_steps: List[int] = []
            bt_sk_fracs: List[float] = []
            bt_rt_fracs: List[float] = []
            bt_sp_conv = 0

            bt2_solved = 0
            bt2_times: List[float] = []
            bt2_steps: List[int] = []
            bt2_stage1_wins = 0

            pure_solved = 0
            pure_times: List[float] = []
            pure_steps: List[int] = []

            ws_solved = 0
            ws_times: List[float] = []
            ws_flips: List[int] = []

            cdcl_times = [x[2] for x in sat_instances]
            cdcl_conflicts = [x[3] for x in sat_instances]

            for inst_seed, cnf, _, _ in sat_instances:
                run_seed = inst_seed + 17

                # Step 1 SP classification computed once per instance; its exact sp_elapsed_ms
                # is included honestly in BOTH soft and two-stage elapsed_ms timings.
                cls = classify_backbone_skeleton(
                    cnf,
                    n_vars,
                    sp_max_iters=sp_max_iters,
                    bias_threshold=bias_threshold,
                    seed=run_seed,
                )

                # 1. Backbone-Tilted (soft biased initialization + differential mobility)
                sol_bt, st_bt = solve_backbone_tilted(
                    cnf,
                    n_vars,
                    sp_max_iters=sp_max_iters,
                    bias_threshold=bias_threshold,
                    two_stage=False,
                    max_steps=tilted_budget,
                    restarts=tilted_restarts,
                    seed=run_seed,
                    precomputed_classification=cls,
                )
                bt_times.append(float(st_bt["elapsed_ms"]))
                bt_rk2_times.append(float(st_bt["rk2_elapsed_ms"]))
                bt_sp_times.append(float(st_bt["sp_elapsed_ms"]))
                bt_steps.append(int(st_bt["steps"]))
                bt_sk_fracs.append(float(st_bt["skeleton_fraction"]))
                bt_rt_fracs.append(float(st_bt["rattler_fraction"]))
                if bool(st_bt["sp_converged"]):
                    bt_sp_conv += 1
                if sol_bt is not None:
                    assert verify_solution(cnf, sol_bt)
                    bt_solved += 1

                # 2. Backbone-Tilted (two-stage variant: tentative frozen fixing + residual RK2)
                sol_bt2, st_bt2 = solve_backbone_tilted(
                    cnf,
                    n_vars,
                    sp_max_iters=sp_max_iters,
                    bias_threshold=bias_threshold,
                    two_stage=True,
                    max_steps=tilted_budget,
                    restarts=tilted_restarts,
                    seed=run_seed,
                    precomputed_classification=cls,
                )
                bt2_times.append(float(st_bt2["elapsed_ms"]))
                bt2_steps.append(int(st_bt2["steps"]))
                if sol_bt2 is not None:
                    assert verify_solution(cnf, sol_bt2)
                    bt2_solved += 1
                    if str(st_bt2["stage_solved"]).startswith("two_stage"):
                        bt2_stage1_wins += 1

                # 3. Pure Tilted-SAT (matched budget & restarts)
                t3 = time.perf_counter()
                sol_p, st_p = solve_tilted_sat(
                    cnf,
                    n_vars,
                    max_steps=tilted_budget,
                    restarts=tilted_restarts,
                    seed=run_seed,
                )
                p_ms = (time.perf_counter() - t3) * 1000.0
                pure_times.append(p_ms)
                pure_steps.append(int(st_p["steps"]))
                if sol_p is not None:
                    assert verify_solution(cnf, sol_p)
                    pure_solved += 1

                # 4. WalkSAT
                t4 = time.perf_counter()
                sol_w, st_w = solve_walksat(
                    cnf,
                    n_vars,
                    max_flips=walksat_budget,
                    noise=0.4,
                    seed=run_seed,
                )
                w_ms = (time.perf_counter() - t4) * 1000.0
                ws_times.append(w_ms)
                ws_flips.append(int(st_w["flips"]))
                if sol_w is not None:
                    assert verify_solution(cnf, sol_w)
                    ws_solved += 1

            n_inst = len(sat_instances)
            mean_pure_steps = float(np.mean(pure_steps)) if n_inst else 0.0
            mean_bt_steps = float(np.mean(bt_steps)) if n_inst else 0.0
            step_ratio = (
                round(mean_bt_steps / mean_pure_steps, 4) if mean_pure_steps > 0.0 else 1.0
            )

            sat_grid.append(
                {
                    "n_vars": n_vars,
                    "alpha": alpha,
                    "n_clauses": int(round(n_vars * alpha)),
                    "instances": n_inst,
                    "mean_skeleton_fraction": round(float(np.mean(bt_sk_fracs)), 4) if n_inst else 0.0,
                    "mean_rattler_fraction": round(float(np.mean(bt_rt_fracs)), 4) if n_inst else 0.0,
                    "sp_converged_rate": round(bt_sp_conv / n_inst, 4) if n_inst else 0.0,
                    "mean_sp_ms": round(float(np.mean(bt_sp_times)), 3) if n_inst else 0.0,
                    "backbone_tilted_solved": bt_solved,
                    "backbone_tilted_rate": round(bt_solved / n_inst, 4) if n_inst else 0.0,
                    "backbone_tilted_mean_ms": round(float(np.mean(bt_times)), 3) if n_inst else 0.0,
                    "backbone_tilted_mean_rk2_ms": round(float(np.mean(bt_rk2_times)), 3) if n_inst else 0.0,
                    "backbone_tilted_mean_steps": round(mean_bt_steps, 1),
                    "backbone_two_stage_solved": bt2_solved,
                    "backbone_two_stage_rate": round(bt2_solved / n_inst, 4) if n_inst else 0.0,
                    "backbone_two_stage_mean_ms": round(float(np.mean(bt2_times)), 3) if n_inst else 0.0,
                    "backbone_two_stage_mean_steps": round(float(np.mean(bt2_steps)), 1) if n_inst else 0.0,
                    "backbone_two_stage_stage1_wins": bt2_stage1_wins,
                    "tilted_sat_solved": pure_solved,
                    "tilted_sat_rate": round(pure_solved / n_inst, 4) if n_inst else 0.0,
                    "tilted_sat_mean_ms": round(float(np.mean(pure_times)), 3) if n_inst else 0.0,
                    "tilted_sat_mean_steps": round(mean_pure_steps, 1),
                    "rk2_step_ratio_bt_over_pure": step_ratio,
                    "walksat_solved": ws_solved,
                    "walksat_rate": round(ws_solved / n_inst, 4) if n_inst else 0.0,
                    "walksat_mean_ms": round(float(np.mean(ws_times)), 3) if n_inst else 0.0,
                    "walksat_mean_flips": round(float(np.mean(ws_flips)), 1) if n_inst else 0.0,
                    "cdcl_mean_ms": round(float(np.mean(cdcl_times)), 3) if n_inst else 0.0,
                    "cdcl_mean_conflicts": round(float(np.mean(cdcl_conflicts)), 1) if n_inst else 0.0,
                }
            )

    # Strict UNSAT soundness audit: 0 false SATs on PHP_3 and all8CNF
    php3_cnf, php3_n = generate_php(3)
    all8_cnf, all8_n = generate_all8_cnf(3)
    unsat_checks: List[Dict[str, object]] = []
    for name, cnf, nv in (("PHP_3", php3_cnf, php3_n), ("all8CNF", all8_cnf, all8_n)):
        sol_bt, st_bt = solve_backbone_tilted(
            cnf, nv, sp_max_iters=sp_max_iters, two_stage=False, max_steps=1000, restarts=3, seed=99
        )
        sol_bt2, st_bt2 = solve_backbone_tilted(
            cnf, nv, sp_max_iters=sp_max_iters, two_stage=True, max_steps=1000, restarts=3, seed=99
        )
        sol_p, st_p = solve_tilted_sat(cnf, nv, max_steps=1000, restarts=3, seed=99)
        assert sol_bt is None, f"Backbone-Tilted (soft) returned false SAT on {name}!"
        assert sol_bt2 is None, f"Backbone-Tilted (two-stage) returned false SAT on {name}!"
        assert sol_p is None, f"Pure Tilted-SAT returned false SAT on {name}!"
        unsat_checks.append(
            {
                "name": name,
                "n_vars": nv,
                "n_clauses": len(cnf),
                "backbone_tilted_returned_sat": sol_bt is not None,
                "backbone_two_stage_returned_sat": sol_bt2 is not None,
                "tilted_sat_returned_sat": sol_p is not None,
                "backbone_min_unsat_clauses": int(st_bt["min_unsat_clauses"]),
                "backbone_skeleton_fraction": float(st_bt["skeleton_fraction"]),
                "pure_min_unsat_clauses": int(st_p["min_unsat_clauses"]),
            }
        )

    return {
        "experiment": "backbone_tilted_hybrid_sat",
        "sp_max_iters": sp_max_iters,
        "bias_threshold": bias_threshold,
        "sat_benchmark_grid": sat_grid,
        "unsat_soundness_audit": unsat_checks,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
    }


__all__ = [
    "BackboneClassification",
    "classify_backbone_skeleton",
    "compute_backbone_mobility",
    "initialize_backbone_tilted_angles",
    "run_backbone_tilted_experiments",
    "solve_backbone_tilted",
]
