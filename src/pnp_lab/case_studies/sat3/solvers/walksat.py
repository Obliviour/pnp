"""Randomized Local Search SAT Solver (WalkSAT / Schöning-inspired).

Visual Mental Model ("The Blindfolded Climber with Random Jitter"):
- Instead of building a systematic decision tree like DPLL/CDCL, WalkSAT starts from a random
  switch configuration and repeatedly picks a locked padlock (unsatisfied clause):
    1. If flipping some switch in that padlock unlocks it without breaking any currently
       satisfied padlock (`break_count == 0`), take that free greedy move immediately.
    2. Otherwise, with probability `noise`, flip a random switch in the padlock to escape
       local minima; else flip the switch with the smallest `break_count`.
- **Complexity Insight (RP vs. coNP asymmetry):** WalkSAT is an *incomplete* randomized
  solver: when a random 3-SAT formula is SAT (even well into the under-constrained or near-
  threshold regime), WalkSAT often discovers a verifiable witness fast — but it can NEVER
  certify UNSAT!
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from pnp_lab.core.types import Assignment, CNF


def solve_walksat(
    clauses: CNF,
    n_vars: int,
    max_flips: int = 20000,
    noise: float = 0.4,
    seed: int = 42,
) -> Tuple[Optional[Assignment], Dict[str, int]]:
    """Solve k-SAT via randomized WalkSAT local search.

    Args:
        clauses: CNF formula (1-indexed literals).
        n_vars: Number of Boolean variables (1..n_vars).
        max_flips: Maximum total variable flips before giving up.
        noise: Random-walk probability when no zero-break move exists (0 <= noise <= 1).
        seed: PRNG seed for reproducibility.

    Returns:
        `(assignment_or_None, stats)` where `stats` contains:
            - `flips`: total variable flips performed
            - `restarts`: number of random assignment restarts
            - `unsat_clauses_end`: number of unsatisfied clauses upon termination (0 iff SAT)
    """
    if n_vars < 0:
        raise ValueError("n_vars must be >= 0")
    if max_flips < 0:
        raise ValueError("max_flips must be >= 0")
    if not (0.0 <= noise <= 1.0):
        raise ValueError("noise must be in [0.0, 1.0]")

    if not clauses:
        return {v: False for v in range(1, n_vars + 1)}, {
            "flips": 0,
            "restarts": 0,
            "unsat_clauses_end": 0,
        }

    # Preprocess clauses: deduplicate literals, discard tautologies, detect empty clause.
    clean_clauses: List[Tuple[int, ...]] = []
    clause_vars: List[Tuple[int, ...]] = []
    pos_occ: List[List[int]] = [[] for _ in range(n_vars + 1)]
    neg_occ: List[List[int]] = [[] for _ in range(n_vars + 1)]

    for raw_c in clauses:
        seen = set()
        tautology = False
        dedup: List[int] = []
        for lit in raw_c:
            if -lit in seen:
                tautology = True
                break
            if lit not in seen:
                seen.add(lit)
                dedup.append(lit)
        if tautology:
            continue
        if not dedup:
            return None, {"flips": 0, "restarts": 0, "unsat_clauses_end": 1}
        cid = len(clean_clauses)
        clean_clauses.append(tuple(dedup))
        clause_vars.append(tuple(abs(l) for l in dedup))
        for lit in dedup:
            if lit > 0:
                pos_occ[lit].append(cid)
            else:
                neg_occ[-lit].append(cid)

    if not clean_clauses:
        return {v: False for v in range(1, n_vars + 1)}, {
            "flips": 0,
            "restarts": 0,
            "unsat_clauses_end": 0,
        }

    n_clauses = len(clean_clauses)
    rng = random.Random(seed)
    restart_interval = max(1000, n_vars * 80)

    val: List[bool] = [False] * (n_vars + 1)
    sat_count: List[int] = [0] * n_clauses
    unsat_list: List[int] = []
    unsat_pos: List[int] = [-1] * n_clauses

    def init_random_state() -> None:
        unsat_list.clear()
        for v in range(1, n_vars + 1):
            val[v] = rng.random() < 0.5
        for cid, cl in enumerate(clean_clauses):
            sc = 0
            for lit in cl:
                if (lit > 0 and val[lit]) or (lit < 0 and not val[-lit]):
                    sc += 1
            sat_count[cid] = sc
            if sc == 0:
                unsat_pos[cid] = len(unsat_list)
                unsat_list.append(cid)
            else:
                unsat_pos[cid] = -1

    def remove_unsat(cid: int) -> None:
        pos = unsat_pos[cid]
        if pos != -1:
            last = unsat_list.pop()
            if pos < len(unsat_list):
                unsat_list[pos] = last
                unsat_pos[last] = pos
            unsat_pos[cid] = -1

    def add_unsat(cid: int) -> None:
        if unsat_pos[cid] == -1:
            unsat_pos[cid] = len(unsat_list)
            unsat_list.append(cid)

    def flip_var(v: int) -> None:
        # Clauses currently made True by v lose 1 true literal; opposite clauses gain 1
        if val[v]:
            lose_list, gain_list = pos_occ[v], neg_occ[v]
            val[v] = False
        else:
            lose_list, gain_list = neg_occ[v], pos_occ[v]
            val[v] = True

        for cid in lose_list:
            sc = sat_count[cid] - 1
            sat_count[cid] = sc
            if sc == 0:
                add_unsat(cid)
        for cid in gain_list:
            sc = sat_count[cid]
            sat_count[cid] = sc + 1
            if sc == 0:
                remove_unsat(cid)

    def compute_break_count(v: int) -> int:
        # Number of currently satisfied clauses that become unsatisfied if v is flipped
        lose_list = pos_occ[v] if val[v] else neg_occ[v]
        brk = 0
        for cid in lose_list:
            if sat_count[cid] == 1:
                brk += 1
        return brk

    init_random_state()
    flips = 0
    restarts = 0
    flips_since_restart = 0

    while flips < max_flips:
        if not unsat_list:
            return {v: val[v] for v in range(1, n_vars + 1)}, {
                "flips": flips,
                "restarts": restarts,
                "unsat_clauses_end": 0,
            }

        cid = unsat_list[rng.randrange(len(unsat_list))]
        c_vars = clause_vars[cid]

        zero_break: List[int] = []
        min_break = n_clauses + 1
        best_vars: List[int] = []

        for v in c_vars:
            brk = compute_break_count(v)
            if brk == 0:
                zero_break.append(v)
            if brk < min_break:
                min_break = brk
                best_vars = [v]
            elif brk == min_break:
                best_vars.append(v)

        if zero_break:
            chosen = zero_break[rng.randrange(len(zero_break))]
        elif rng.random() < noise:
            chosen = c_vars[rng.randrange(len(c_vars))]
        else:
            chosen = best_vars[rng.randrange(len(best_vars))]

        flip_var(chosen)
        flips += 1
        flips_since_restart += 1

        if not unsat_list:
            return {v: val[v] for v in range(1, n_vars + 1)}, {
                "flips": flips,
                "restarts": restarts,
                "unsat_clauses_end": 0,
            }

        if flips_since_restart >= restart_interval and flips < max_flips:
            init_random_state()
            restarts += 1
            flips_since_restart = 0

    if not unsat_list:
        return {v: val[v] for v in range(1, n_vars + 1)}, {
            "flips": flips,
            "restarts": restarts,
            "unsat_clauses_end": 0,
        }

    return None, {
        "flips": flips,
        "restarts": restarts,
        "unsat_clauses_end": len(unsat_list),
    }
