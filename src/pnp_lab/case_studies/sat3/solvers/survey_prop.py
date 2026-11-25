"""Track 3: 1-RSB Survey Propagation (SP) & Survey-Inspired Decimation (SID) for 3-SAT.

Visual Mental Model ("Cluster Weather Forecasts on the Factor Graph"):
- Belief Propagation (BP) averages over all solutions assuming they live in a single connected
  cloud (Replica Symmetric / RS phase, alpha < ~3.92). Near the 3-SAT phase transition
  (alpha_d ~= 3.92 .. alpha_s ~= 4.26), the solution space shatters into exponentially many
  disconnected clusters separated by high Hamming barriers (1-Step Replica Symmetry Breaking / 1-RSB).
- Survey Propagation (Mézard, Parisi, Zecchina 2002; Braunstein, Mézard, Zecchina 2005) sends
  probability distributions *over clusters* along edges of the variable-clause factor graph:
    * `eta[a -> i]` in [0, 1]: probability over clusters that clause `a` sends a *warning*
      forcing variable `i` to take the polarity satisfying `a`.
    * Cavity biases `(W_i^+, W_i^-, W_i^0)`: fraction of clusters in which variable `i` is
      frozen True (`+`), frozen False (`-`), or unfrozen / free (`0`).
- **Survey-Inspired Decimation (SID):**
    1. Run SP until surveys converge.
    2. If non-trivial surveys exist (`max_eta > trivial_tol`), fix the most polarized variable
       `argmax_i |W_i^+ - W_i^-|` to its preferred truth value, simplify + unit-propagate,
       and repeat.
    3. Once surveys collapse to the trivial paramagnetic fixed point (`eta ~= 0`), the
       shattered backbone has been pinned and the residual formula is handed to WalkSAT (or CDCL).
    4. Every returned SAT assignment is strictly checked with the O(m) `verify_solution` oracle.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.walksat import solve_walksat
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.core.types import Assignment, CNF, Clause


@dataclass(frozen=True)
class SPResult:
    """Output of a single Survey Propagation message-passing run on a CNF formula."""

    converged: bool
    iterations: int
    max_diff: float
    max_eta: float
    mean_eta: float
    nontrivial_edge_fraction: float
    frozen_var_fraction: float
    contradiction_detected: bool
    # Variable biases keyed by 1-indexed variable id: (W_pos, W_neg, W_zero)
    biases: Dict[int, Tuple[float, float, float]]


def _preprocess_clauses(clauses: CNF) -> Tuple[List[Clause], bool]:
    """Deduplicate literals per clause, discard tautologies, and detect empty clauses."""
    clean: List[Clause] = []
    for raw_c in clauses:
        seen = set()
        taut = False
        lits: List[int] = []
        for lit in raw_c:
            if -lit in seen:
                taut = True
                break
            if lit not in seen:
                seen.add(lit)
                lits.append(lit)
        if taut:
            continue
        if not lits:
            return [], True
        clean.append(tuple(lits))
    return clean, False


def run_survey_propagation(
    clauses: CNF,
    n_vars: int,
    max_iters: int = 400,
    tol: float = 1e-3,
    damping: float = 0.0,
    seed: int = 42,
    nontrivial_threshold: float = 0.05,
    frozen_threshold: float = 0.5,
) -> SPResult:
    """Run asynchronous Survey Propagation (BMZ 2005) on a CNF factor graph.

    Args:
        clauses: CNF formula (1-indexed signed literals).
        n_vars: Number of variables (1..n_vars).
        max_iters: Maximum full sweeps over all clauses.
        tol: Convergence threshold on `max |eta_new - eta_old|`.
        damping: Optional damping weight in [0, 1); 0.0 is standard asynchronous BMZ update.
        seed: Random seed for survey initialization and sweep order.
        nontrivial_threshold: Threshold above which an edge survey `eta_{a->i}` is non-trivial.
        frozen_threshold: Threshold on `|W_i^+ - W_i^-|` to count a variable as backbone-frozen.

    Returns:
        `SPResult` with convergence diagnostics and per-variable biases `(W^+, W^-, W^0)`.
    """
    if n_vars < 0:
        raise ValueError("n_vars must be >= 0")
    if not (0.0 <= damping < 1.0):
        raise ValueError("damping must be in [0.0, 1.0)")

    clean, has_empty = _preprocess_clauses(clauses)
    if has_empty:
        return SPResult(
            converged=False,
            iterations=0,
            max_diff=0.0,
            max_eta=1.0,
            mean_eta=1.0,
            nontrivial_edge_fraction=1.0,
            frozen_var_fraction=0.0,
            contradiction_detected=True,
            biases={v: (0.0, 0.0, 1.0) for v in range(1, n_vars + 1)},
        )

    if not clean or n_vars == 0:
        return SPResult(
            converged=True,
            iterations=0,
            max_diff=0.0,
            max_eta=0.0,
            mean_eta=0.0,
            nontrivial_edge_fraction=0.0,
            frozen_var_fraction=0.0,
            contradiction_detected=False,
            biases={v: (0.0, 0.0, 1.0) for v in range(1, n_vars + 1)},
        )

    rng = random.Random(seed)
    n_clauses = len(clean)

    # Build factor-graph edge arrays for fast O(1) indexed access.
    # Each edge e connects clause `edge_clause[e]` to variable `edge_var[e]` with sign +1 or -1.
    clause_edges: List[List[int]] = [[] for _ in range(n_clauses)]
    pos_edges: List[List[int]] = [[] for _ in range(n_vars + 1)]
    neg_edges: List[List[int]] = [[] for _ in range(n_vars + 1)]
    edge_var: List[int] = []
    edge_sign: List[int] = []

    for cid, cl in enumerate(clean):
        for lit in cl:
            eid = len(edge_var)
            v = abs(lit)
            s = 1 if lit > 0 else -1
            edge_var.append(v)
            edge_sign.append(s)
            clause_edges[cid].append(eid)
            if s > 0:
                pos_edges[v].append(eid)
            else:
                neg_edges[v].append(eid)

    n_edges = len(edge_var)
    # Initialize surveys randomly in (0, 1), with unit clauses pinned to 1.0.
    eta: List[float] = [rng.random() for _ in range(n_edges)]
    for cid, eids in enumerate(clause_edges):
        if len(eids) == 1:
            eta[eids[0]] = 1.0

    # Maintain per-variable products P_pos[v] = prod_{b in V^+(v)} (1 - eta_{b->v})
    # computed accurately on demand per cavity to avoid floating-point zero-division issues.
    def _cavity_unsat_prob(v: int, excl_eid: int, sign_in_a: int) -> Tuple[float, bool]:
        """Compute Pi^u_{v->a} / (Pi^u + Pi^s + Pi^0) for edge `excl_eid`."""
        # Same-sign clauses (excluding current edge) vs. opposite-sign clauses.
        same_list = pos_edges[v] if sign_in_a > 0 else neg_edges[v]
        opp_list = neg_edges[v] if sign_in_a > 0 else pos_edges[v]

        prod_same = 1.0
        for e in same_list:
            if e != excl_eid:
                prod_same *= 1.0 - eta[e]

        prod_opp = 1.0
        for e in opp_list:
            prod_opp *= 1.0 - eta[e]

        pi_u = (1.0 - prod_opp) * prod_same
        pi_s = (1.0 - prod_same) * prod_opp
        pi_0 = prod_same * prod_opp
        denom = pi_u + pi_s + pi_0
        if denom <= 1e-15:
            return 0.5, True
        return pi_u / denom, False

    clause_order = list(range(n_clauses))
    converged = False
    max_diff = 0.0
    iters_done = 0
    contradiction = False

    for it in range(1, max_iters + 1):
        iters_done = it
        rng.shuffle(clause_order)
        max_diff = 0.0
        contradiction = False

        for cid in clause_order:
            eids = clause_edges[cid]
            k = len(eids)
            if k == 1:
                old = eta[eids[0]]
                eta[eids[0]] = 1.0
                diff = abs(1.0 - old)
                if diff > max_diff:
                    max_diff = diff
                continue

            # Precompute cavity unsatisfaction probabilities q_j for each literal j in clause cid
            q_vals: List[float] = []
            for eid in eids:
                q_j, contra = _cavity_unsat_prob(edge_var[eid], eid, edge_sign[eid])
                if contra:
                    contradiction = True
                q_vals.append(q_j)

            # Update eta_{cid -> i} = prod_{j != i} q_j
            for idx_i, eid_i in enumerate(eids):
                new_eta = 1.0
                for idx_j, q_j in enumerate(q_vals):
                    if idx_j != idx_i:
                        new_eta *= q_j
                old_eta = eta[eid_i]
                if damping > 0.0:
                    updated = damping * old_eta + (1.0 - damping) * new_eta
                else:
                    updated = new_eta
                diff = abs(updated - old_eta)
                if diff > max_diff:
                    max_diff = diff
                eta[eid_i] = updated

        if max_diff < tol:
            converged = True
            break

    # Compute final variable marginal cavity biases (W_i^+, W_i^-, W_i^0)
    biases: Dict[int, Tuple[float, float, float]] = {}
    frozen_count = 0
    active_vars = 0

    for v in range(1, n_vars + 1):
        if not pos_edges[v] and not neg_edges[v]:
            biases[v] = (0.0, 0.0, 1.0)
            continue
        active_vars += 1
        p_pos = 1.0
        for e in pos_edges[v]:
            p_pos *= 1.0 - eta[e]
        p_neg = 1.0
        for e in neg_edges[v]:
            p_neg *= 1.0 - eta[e]

        pi_pos = (1.0 - p_pos) * p_neg
        pi_neg = (1.0 - p_neg) * p_pos
        pi_zero = p_pos * p_neg
        z = pi_pos + pi_neg + pi_zero
        if z <= 1e-15:
            contradiction = True
            biases[v] = (0.5, 0.5, 0.0)
        else:
            w_pos = pi_pos / z
            w_neg = pi_neg / z
            w_zero = pi_zero / z
            biases[v] = (w_pos, w_neg, w_zero)
            if abs(w_pos - w_neg) >= frozen_threshold:
                frozen_count += 1

    max_eta = max(eta) if eta else 0.0
    mean_eta = sum(eta) / len(eta) if eta else 0.0
    nontrivial_edges = sum(1 for val in eta if val >= nontrivial_threshold)
    nontrivial_frac = nontrivial_edges / len(eta) if eta else 0.0
    frozen_frac = frozen_count / active_vars if active_vars > 0 else 0.0

    return SPResult(
        converged=converged,
        iterations=iters_done,
        max_diff=max_diff,
        max_eta=max_eta,
        mean_eta=mean_eta,
        nontrivial_edge_fraction=nontrivial_frac,
        frozen_var_fraction=frozen_frac,
        contradiction_detected=contradiction,
        biases=biases,
    )


def _simplify_and_bcp(
    clauses: List[Clause],
    fixed: Dict[int, bool],
) -> Tuple[Optional[List[Clause]], Dict[int, bool], int]:
    """Simplify CNF under `fixed` and run full unit propagation (BCP).

    Returns:
        `(residual_clauses_or_None, updated_fixed, propagated_count)`
        where `residual_clauses_or_None is None` signals a contradiction.
    """
    assign = dict(fixed)
    propagated = 0
    current = list(clauses)

    while True:
        next_clauses: List[Clause] = []
        unit_lits: List[int] = []

        for cl in current:
            sat = False
            rem: List[int] = []
            for lit in cl:
                v = abs(lit)
                if v in assign:
                    val = assign[v] if lit > 0 else (not assign[v])
                    if val:
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return None, assign, propagated
            if len(rem) == 1:
                unit_lits.append(rem[0])
            else:
                next_clauses.append(tuple(rem))

        if not unit_lits:
            return next_clauses, assign, propagated

        # Apply newly discovered unit literals
        for lit in unit_lits:
            v = abs(lit)
            val = lit > 0
            if v in assign:
                if assign[v] != val:
                    return None, assign, propagated
            else:
                assign[v] = val
                propagated += 1
        current = next_clauses


def _finish_residual(
    residual: List[Clause],
    fixed: Dict[int, bool],
    n_vars: int,
    finisher: str,
    walksat_max_flips: int,
    seed: int,
) -> Tuple[Optional[Assignment], Dict[str, object]]:
    """Solve simplified residual CNF with `walksat` or `cdcl`, remapping back to 1..n_vars."""
    if not residual:
        full = {v: fixed.get(v, False) for v in range(1, n_vars + 1)}
        return full, {"finisher_used": "none_all_satisfied", "residual_vars": 0, "residual_clauses": 0}

    # Compact active variables to 1..k for clean solver invocation
    active_vars = sorted({abs(lit) for cl in residual for lit in cl})
    old_to_new = {v: idx + 1 for idx, v in enumerate(active_vars)}
    remapped: CNF = [
        tuple(old_to_new[abs(lit)] if lit > 0 else -old_to_new[abs(lit)] for lit in cl)
        for cl in residual
    ]
    k = len(active_vars)

    if finisher == "walksat":
        sub_sol, sub_stats = solve_walksat(
            remapped, k, max_flips=walksat_max_flips, noise=0.45, seed=seed
        )
    elif finisher == "cdcl":
        sub_sol, sub_stats = solve_cdcl(remapped, k)
    else:
        raise ValueError(f"Unknown finisher {finisher!r}; expected 'walksat' or 'cdcl'")

    if sub_sol is None:
        return None, {
            "finisher_used": finisher,
            "residual_vars": k,
            "residual_clauses": len(residual),
            "finisher_stats": sub_stats,
        }

    full = {v: fixed.get(v, False) for v in range(1, n_vars + 1)}
    for orig_v, new_v in old_to_new.items():
        full[orig_v] = sub_sol[new_v]
    return full, {
        "finisher_used": finisher,
        "residual_vars": k,
        "residual_clauses": len(residual),
        "finisher_stats": sub_stats,
    }


def solve_survey_prop(
    clauses: CNF,
    n_vars: int,
    finisher: str = "walksat",
    max_sp_iters: int = 300,
    sp_tol: float = 1e-3,
    trivial_tol: float = 0.01,
    fix_fraction: float = 0.01,
    walksat_max_flips: int = 50000,
    seed: int = 42,
) -> Tuple[Optional[Assignment], Dict[str, object]]:
    """Solve 3-SAT via Survey-Inspired Decimation (SID) + residual finisher (`walksat` or `cdcl`).

    Every returned SAT assignment is strictly checked by `verify_solution(clauses, assignment)`.
    If SP decimation hits a contradiction (which can happen on UNSAT formulas or unlucky decimation
    paths near alpha_s), returns `(None, stats)` honestly without hiding the failure.

    Returns:
        `(assignment_or_None, stats_dict)`
    """
    if n_vars < 0:
        raise ValueError("n_vars must be >= 0")

    clean, has_empty = _preprocess_clauses(clauses)
    if has_empty:
        return None, {
            "decimation_steps": 0,
            "fixed_by_sp": 0,
            "propagated_by_bcp": 0,
            "sp_rounds": 0,
            "sp_nonconverged": 0,
            "status": "unsat_empty_clause",
        }
    if not clean:
        sol = {v: False for v in range(1, n_vars + 1)}
        assert verify_solution(clauses, sol)
        return sol, {
            "decimation_steps": 0,
            "fixed_by_sp": 0,
            "propagated_by_bcp": 0,
            "sp_rounds": 0,
            "sp_nonconverged": 0,
            "status": "sat_trivial",
        }

    residual, fixed, bcp_count = _simplify_and_bcp(clean, {})
    if residual is None:
        return None, {
            "decimation_steps": 0,
            "fixed_by_sp": 0,
            "propagated_by_bcp": bcp_count,
            "sp_rounds": 0,
            "sp_nonconverged": 0,
            "status": "unsat_at_initial_bcp",
        }

    decimation_steps = 0
    fixed_by_sp = 0
    sp_rounds = 0
    sp_nonconverged = 0
    initial_max_eta = 0.0
    initial_nontrivial_frac = 0.0
    initial_frozen_frac = 0.0

    while residual:
        # Remap active variables for clean SP call
        active_vars = sorted({abs(lit) for cl in residual for lit in cl})
        old_to_new = {v: idx + 1 for idx, v in enumerate(active_vars)}
        new_to_old = {idx + 1: v for idx, v in enumerate(active_vars)}
        remapped: CNF = [
            tuple(old_to_new[abs(lit)] if lit > 0 else -old_to_new[abs(lit)] for lit in cl)
            for cl in residual
        ]

        sp = run_survey_propagation(
            remapped,
            len(active_vars),
            max_iters=max_sp_iters,
            tol=sp_tol,
            seed=seed + sp_rounds * 17,
        )
        sp_rounds += 1
        if sp_rounds == 1:
            initial_max_eta = sp.max_eta
            initial_nontrivial_frac = sp.nontrivial_edge_fraction
            initial_frozen_frac = sp.frozen_var_fraction

        if not sp.converged:
            sp_nonconverged += 1
            break

        # If surveys have dropped to the trivial paramagnetic fixed point, hand off to finisher!
        if sp.max_eta < trivial_tol:
            break

        # Rank active variables by polarization |W^+ - W^-|
        scored: List[Tuple[float, int, bool]] = []
        for new_v, (w_pos, w_neg, _w_zero) in sp.biases.items():
            pol = abs(w_pos - w_neg)
            preferred = w_pos >= w_neg
            scored.append((pol, new_to_old[new_v], preferred))
        scored.sort(key=lambda item: (-item[0], item[1]))

        if not scored or scored[0][0] < trivial_tol:
            break

        # Fix the top batch (at least 1 variable)
        n_fix = max(1, int(math.floor(len(active_vars) * fix_fraction)))
        for pol, orig_v, preferred in scored[:n_fix]:
            if pol < trivial_tol and fixed_by_sp > 0:
                break
            fixed[orig_v] = preferred
            fixed_by_sp += 1

        decimation_steps += 1
        residual, fixed, step_bcp = _simplify_and_bcp(residual, fixed)
        bcp_count += step_bcp
        if residual is None:
            return None, {
                "decimation_steps": decimation_steps,
                "fixed_by_sp": fixed_by_sp,
                "propagated_by_bcp": bcp_count,
                "sp_rounds": sp_rounds,
                "sp_nonconverged": sp_nonconverged,
                "initial_max_eta": round(initial_max_eta, 6),
                "initial_nontrivial_frac": round(initial_nontrivial_frac, 6),
                "initial_frozen_frac": round(initial_frozen_frac, 6),
                "status": "decimation_contradiction",
            }

    # Residual is now either empty or paramagnetic (or SP stopped converging): call finisher
    sol, fin_info = _finish_residual(
        residual, fixed, n_vars, finisher, walksat_max_flips, seed + 999
    )

    if sol is not None:
        # Non-negotiable Invariant 1: verify every returned SAT assignment with O(m) verifier!
        if not verify_solution(clauses, sol):
            raise RuntimeError("Internal bug: SP+finisher produced an invalid SAT assignment!")

    return sol, {
        "decimation_steps": decimation_steps,
        "fixed_by_sp": fixed_by_sp,
        "propagated_by_bcp": bcp_count,
        "sp_rounds": sp_rounds,
        "sp_nonconverged": sp_nonconverged,
        "initial_max_eta": round(initial_max_eta, 6),
        "initial_nontrivial_frac": round(initial_nontrivial_frac, 6),
        "initial_frozen_frac": round(initial_frozen_frac, 6),
        "status": "sat" if sol is not None else "finisher_failed",
        **fin_info,
    }


def run_track3_experiments() -> Dict[str, object]:
    """Run Track 3 empirical benchmarks:

    1. **1-RSB Clustering / Backbone Freezing Sweep** across
       `alpha in {3.2, 3.6, 3.92, 4.10, 4.20, 4.26}` at `n = 100` (5 seeds per alpha),
       measuring SP convergence, non-trivial survey fraction, mean survey `eta`, and
       frozen-variable fraction (`|W^+ - W^-| >= 0.5`).
    2. **Solver Race (SP+Decimation vs. WalkSAT vs. CDCL)** on WalkSAT-confirmed SAT
       random 3-SAT instances at `n in {80, 120, 160}` near `alpha = 4.15`.

    Important methodological caveats:
      - Pre-filtering SAT candidates via `solve_walksat(..., max_flips=80000)` introduces
        selection bias toward WalkSAT-solvable instances.
      - At small `n <= 160`, our pure-Python SP+SID fixes only a modest fraction of variables
        (e.g., ~13.7/160 = 8.5% at `n=160`) before delegating to WalkSAT, and its Python
        message-passing overhead is slower in wall-clock time than both WalkSAT and CDCL
        (SP's classical advantage emerges at much larger `n >= 10^3..10^5` in compiled C/C++).
    """
    alphas = [3.2, 3.6, 3.92, 4.10, 4.20, 4.26]
    sweep_n = 100
    sweep_seeds = [101, 102, 103, 104, 105]
    clustering_sweep: List[Dict[str, object]] = []

    for alpha in alphas:
        conv_count = 0
        mean_etas: List[float] = []
        max_etas: List[float] = []
        nontriv_fracs: List[float] = []
        frozen_fracs: List[float] = []
        iters_list: List[int] = []

        for s in sweep_seeds:
            cnf = generate_random_3sat(sweep_n, ratio=alpha, seed=s)
            res = run_survey_propagation(cnf, sweep_n, max_iters=350, tol=1e-3, seed=s + 7)
            if res.converged:
                conv_count += 1
            mean_etas.append(res.mean_eta)
            max_etas.append(res.max_eta)
            nontriv_fracs.append(res.nontrivial_edge_fraction)
            frozen_fracs.append(res.frozen_var_fraction)
            iters_list.append(res.iterations)

        k = len(sweep_seeds)
        clustering_sweep.append(
            {
                "n_vars": sweep_n,
                "alpha": alpha,
                "trials": k,
                "converged_count": conv_count,
                "avg_iterations": round(sum(iters_list) / k, 2),
                "avg_mean_eta": round(sum(mean_etas) / k, 5),
                "avg_max_eta": round(sum(max_etas) / k, 5),
                "avg_nontrivial_edge_fraction": round(sum(nontriv_fracs) / k, 5),
                "avg_frozen_var_fraction": round(sum(frozen_fracs) / k, 5),
            }
        )

    # Race SP+SID vs WalkSAT vs CDCL on SAT instances at n = 80, 120, 160 (alpha = 4.15)
    race_configs = [
        (80, 4.15, 3),
        (120, 4.15, 3),
        (160, 4.15, 3),
    ]
    solver_race: List[Dict[str, object]] = []

    for n_vars, alpha, target_sat in race_configs:
        found_instances: List[Tuple[int, CNF, float, Dict[str, int]]] = []
        cand_seed = 500
        while len(found_instances) < target_sat and cand_seed < 540:
            cnf = generate_random_3sat(n_vars, ratio=alpha, seed=cand_seed)
            t0 = time.perf_counter()
            ws_probe, _ = solve_walksat(cnf, n_vars, max_flips=80000, noise=0.45, seed=cand_seed)
            if ws_probe is not None and verify_solution(cnf, ws_probe):
                # Measure CDCL cleanly on this confirmed SAT instance
                t_c0 = time.perf_counter()
                cdcl_sol, cdcl_stats = solve_cdcl(cnf, n_vars)
                cdcl_ms = (time.perf_counter() - t_c0) * 1000.0
                assert cdcl_sol is not None and verify_solution(cnf, cdcl_sol)
                found_instances.append((cand_seed, cnf, cdcl_ms, cdcl_stats))
            cand_seed += 1

        sp_solved = 0
        ws_solved = 0
        cdcl_solved = len(found_instances)
        sp_times: List[float] = []
        ws_times: List[float] = []
        cdcl_times: List[float] = []
        sp_fixed_counts: List[int] = []
        ws_flips: List[int] = []
        cdcl_conflicts: List[int] = []

        for inst_seed, cnf, cdcl_ms, cdcl_stats in found_instances:
            cdcl_times.append(cdcl_ms)
            cdcl_conflicts.append(int(cdcl_stats["conflicts"]))

            # WalkSAT
            t_w0 = time.perf_counter()
            ws_sol, ws_stats = solve_walksat(cnf, n_vars, max_flips=80000, noise=0.45, seed=inst_seed + 1)
            ws_ms = (time.perf_counter() - t_w0) * 1000.0
            ws_times.append(ws_ms)
            ws_flips.append(int(ws_stats["flips"]))
            if ws_sol is not None:
                assert verify_solution(cnf, ws_sol)
                ws_solved += 1

            # SP + SID + WalkSAT finisher
            t_s0 = time.perf_counter()
            sp_sol, sp_stats = solve_survey_prop(
                cnf,
                n_vars,
                finisher="walksat",
                max_sp_iters=250,
                sp_tol=1e-3,
                trivial_tol=0.01,
                fix_fraction=0.02,
                walksat_max_flips=80000,
                seed=inst_seed + 2,
            )
            sp_ms = (time.perf_counter() - t_s0) * 1000.0
            sp_times.append(sp_ms)
            sp_fixed_counts.append(int(sp_stats["fixed_by_sp"]))
            if sp_sol is not None:
                assert verify_solution(cnf, sp_sol)
                sp_solved += 1

        cnt = max(1, len(found_instances))
        solver_race.append(
            {
                "n_vars": n_vars,
                "alpha": alpha,
                "sat_instances": len(found_instances),
                "sp_sid_solved": sp_solved,
                "sp_sid_avg_ms": round(sum(sp_times) / cnt, 2),
                "sp_sid_avg_fixed_vars": round(sum(sp_fixed_counts) / cnt, 2),
                "walksat_solved": ws_solved,
                "walksat_avg_ms": round(sum(ws_times) / cnt, 2),
                "walksat_avg_flips": round(sum(ws_flips) / cnt, 1),
                "cdcl_solved": cdcl_solved,
                "cdcl_avg_ms": round(sum(cdcl_times) / cnt, 2),
                "cdcl_avg_conflicts": round(sum(cdcl_conflicts) / cnt, 1),
            }
        )

    return {
        "track": "track3_survey_propagation",
        "clustering_sweep": clustering_sweep,
        "solver_race": solver_race,
    }
