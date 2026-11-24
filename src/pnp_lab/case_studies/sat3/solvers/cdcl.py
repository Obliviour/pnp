"""Milestone 2 (CS-01): Conflict-Driven Clause Learning (CDCL) SAT Solver.

Visual Mental Model ("The Detective with a Notebook"):
- Basic DPLL guesses a switch, hits a locked padlock, and blindly undoes its last guess.
- CDCL builds an *implication graph* tracking why each switch was flipped. When a padlock
  locks (conflict), CDCL traces the root cause back to the First Unique Implication Point
  (1-UIP), writes a new "never make this mistake again" learned clause into its notebook,
  non-chronologically *backjumps* straight to the decision level that caused the bug, and
  uses 2-Watched Literals + VSIDS activity scores + Luby restarts to stay fast.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from pnp_lab.core.types import Assignment, CNF


@dataclass
class CDCLStats:
    decisions: int = 0
    propagations: int = 0
    conflicts: int = 0
    learned_clauses: int = 0
    backjumps: int = 0
    restarts: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "decisions": self.decisions,
            "propagations": self.propagations,
            "conflicts": self.conflicts,
            "learned_clauses": self.learned_clauses,
            "backjumps": self.backjumps,
            "restarts": self.restarts,
        }


def _luby(i: int) -> int:
    """1-indexed Luby restart sequence: 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, ..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


class _CDCLSolver:
    def __init__(self, clauses: CNF, n_vars: int, max_learned: int = 12000) -> None:
        self.n_vars = n_vars
        self.max_learned = max_learned
        self.stats = CDCLStats()

        # Internal literal encoding: var v in 1..n_vars
        #   +v -> 2*(v-1)
        #   -v -> 2*(v-1) + 1
        # Negation of literal `l` is simply `l ^ 1`; variable index (0-based) is `l >> 1`.
        self.clauses: List[List[int]] = []
        self.watches: List[List[int]] = [[] for _ in range(2 * n_vars)]

        # Assignment state: -1 = unassigned, 0 = False, 1 = True
        self.value: List[int] = [-1] * n_vars
        self.saved_phase: List[int] = [1] * n_vars
        self.level: List[int] = [-1] * n_vars
        self.reason: List[int] = [-1] * n_vars  # clause index or -1 if decision
        self.trail: List[int] = []              # assigned literals in chronological order
        self.trail_lim: List[int] = []          # trail index where each decision level starts
        self.qhead: int = 0                     # propagation queue pointer into trail

        # VSIDS activity heuristic
        self.activity: List[float] = [0.0] * n_vars
        self.var_inc: float = 1.0
        self.var_decay: float = 0.95

        self.unsat_at_init = False
        self._load_clauses(clauses)

    @staticmethod
    def _encode_lit(lit: int) -> int:
        v = abs(lit) - 1
        return (v << 1) if lit > 0 else ((v << 1) | 1)

    def _lit_val(self, lit: int) -> int:
        """Return 1 if lit is True, 0 if False, -1 if unassigned."""
        v = self.value[lit >> 1]
        if v == -1:
            return -1
        return v if (lit & 1) == 0 else (1 - v)

    def _bump_var(self, var_idx: int) -> None:
        self.activity[var_idx] += self.var_inc
        if self.activity[var_idx] > 1e100:
            for i in range(self.n_vars):
                self.activity[i] *= 1e-100
            self.var_inc *= 1e-100

    def _decay_activities(self) -> None:
        self.var_inc /= self.var_decay

    def _enqueue(self, lit: int, reason_cid: int) -> bool:
        """Assign literal True on current decision level. Returns False on immediate conflict."""
        val = self._lit_val(lit)
        if val != -1:
            return val == 1
        var_idx = lit >> 1
        polarity = 1 if (lit & 1) == 0 else 0
        self.value[var_idx] = polarity
        self.saved_phase[var_idx] = polarity
        self.level[var_idx] = len(self.trail_lim)
        self.reason[var_idx] = reason_cid
        self.trail.append(lit)
        return True

    def _load_clauses(self, raw_clauses: CNF) -> None:
        for raw_c in raw_clauses:
            seen = set()
            tautology = False
            enc: List[int] = []
            for lit in raw_c:
                el = self._encode_lit(lit)
                if (el ^ 1) in seen:
                    tautology = True
                    break
                if el not in seen:
                    seen.add(el)
                    enc.append(el)
            if tautology:
                continue
            if len(enc) == 0:
                self.unsat_at_init = True
                return
            for el in enc:
                self.activity[el >> 1] += 1.0
            if len(enc) == 1:
                if not self._enqueue(enc[0], -1):
                    self.unsat_at_init = True
                    return
            else:
                cid = len(self.clauses)
                self.clauses.append(enc)
                self.watches[enc[0] ^ 1].append(cid)
                self.watches[enc[1] ^ 1].append(cid)

    def _propagate(self) -> int:
        """2-Watched-Literal Boolean Constraint Propagation (BCP).

        Returns index of conflicting clause, or -1 if no conflict.
        """
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            self.stats.propagations += 1

            # Clauses watching `p` (meaning they contain `~p`, which just became False)
            watch_list = self.watches[p]
            false_lit = p ^ 1
            i = 0
            while i < len(watch_list):
                cid = watch_list[i]
                clause = self.clauses[cid]

                # Ensure false_lit sits at clause[1]
                if clause[0] == false_lit:
                    clause[0], clause[1] = clause[1], clause[0]

                # If the other watched literal clause[0] is already True, clause is satisfied
                first = clause[0]
                if self._lit_val(first) == 1:
                    i += 1
                    continue

                # Search for a replacement non-False literal in clause[2:]
                found_replacement = False
                for k in range(2, len(clause)):
                    if self._lit_val(clause[k]) != 0:
                        clause[1], clause[k] = clause[k], clause[1]
                        self.watches[clause[1] ^ 1].append(cid)
                        # Remove cid from current watch_list via swap-pop
                        watch_list[i] = watch_list[-1]
                        watch_list.pop()
                        found_replacement = True
                        break

                if found_replacement:
                    continue

                # No replacement: clause is either unit (force clause[0]) or conflict
                if self._lit_val(first) == 0:
                    return cid
                self._enqueue(first, cid)
                i += 1
        return -1

    def _analyze_conflict(self, confl_cid: int) -> Tuple[List[int], int]:
        """1-UIP Conflict Analysis: derive an asserting learned clause and backjump level."""
        curr_level = len(self.trail_lim)
        seen = [False] * self.n_vars
        learned: List[int] = [0]  # slot 0 reserved for the 1-UIP asserting literal
        counter = 0               # number of literals at curr_level still to resolve
        trail_idx = len(self.trail) - 1
        p = -1
        cid = confl_cid

        while True:
            clause = self.clauses[cid]
            start_idx = 0 if p == -1 else 1
            for q in clause[start_idx:]:
                v = q >> 1
                if not seen[v] and self.level[v] > 0:
                    seen[v] = True
                    self._bump_var(v)
                    if self.level[v] == curr_level:
                        counter += 1
                    else:
                        learned.append(q)

            # Walk backward on trail to find the most recently assigned seen literal
            while not seen[self.trail[trail_idx] >> 1]:
                trail_idx -= 1
            p = self.trail[trail_idx]
            trail_idx -= 1
            v = p >> 1
            seen[v] = False
            counter -= 1
            if counter == 0:
                break
            cid = self.reason[v]

        # Negation of the 1-UIP literal is the asserting literal at slot 0
        learned[0] = p ^ 1

        # Compute backjump level = max level among learned[1:], and place it at slot 1 for watches
        if len(learned) == 1:
            backjump_level = 0
        else:
            best_idx = 1
            backjump_level = self.level[learned[1] >> 1]
            for idx in range(2, len(learned)):
                lvl = self.level[learned[idx] >> 1]
                if lvl > backjump_level:
                    backjump_level = lvl
                    best_idx = idx
            learned[1], learned[best_idx] = learned[best_idx], learned[1]

        return learned, backjump_level

    def _backjump(self, target_level: int) -> None:
        if len(self.trail_lim) <= target_level:
            return
        cut = self.trail_lim[target_level]
        while len(self.trail) > cut:
            lit = self.trail.pop()
            v = lit >> 1
            self.value[v] = -1
            self.level[v] = -1
            self.reason[v] = -1
        del self.trail_lim[target_level:]
        self.qhead = len(self.trail)

    def _pick_branch_literal(self) -> int:
        """VSIDS selection with saved phase polarity."""
        best_var = -1
        best_act = -1.0
        for v in range(self.n_vars):
            if self.value[v] == -1 and self.activity[v] > best_act:
                best_act = self.activity[v]
                best_var = v
        if best_var == -1:
            return -1
        pol = self.saved_phase[best_var]
        return (best_var << 1) if pol == 1 else ((best_var << 1) | 1)

    def solve(self) -> Optional[Assignment]:
        if self.unsat_at_init:
            return None
        if self.n_vars == 0:
            return {}

        restart_idx = 1
        restart_base = 64
        conflicts_since_restart = 0
        conflict_limit = restart_base * _luby(restart_idx)

        while True:
            confl = self._propagate()
            if confl != -1:
                self.stats.conflicts += 1
                conflicts_since_restart += 1
                curr_level = len(self.trail_lim)
                if curr_level == 0:
                    return None  # Conflict at root level => UNSAT

                learned, bj_level = self._analyze_conflict(confl)
                if bj_level < curr_level - 1:
                    self.stats.backjumps += 1
                self._backjump(bj_level)

                if len(learned) == 1:
                    self._enqueue(learned[0], -1)
                else:
                    cid = len(self.clauses)
                    self.clauses.append(learned)
                    self.watches[learned[0] ^ 1].append(cid)
                    self.watches[learned[1] ^ 1].append(cid)
                    self._enqueue(learned[0], cid)
                self.stats.learned_clauses += 1
                self._decay_activities()

                if conflicts_since_restart >= conflict_limit:
                    self._backjump(0)
                    self.stats.restarts += 1
                    restart_idx += 1
                    conflicts_since_restart = 0
                    conflict_limit = restart_base * _luby(restart_idx)
            else:
                next_lit = self._pick_branch_literal()
                if next_lit == -1:
                    # Every variable assigned with zero conflicts => SAT!
                    return {v + 1: bool(self.value[v]) for v in range(self.n_vars)}
                self.trail_lim.append(len(self.trail))
                self.stats.decisions += 1
                self._enqueue(next_lit, -1)


def solve_cdcl(clauses: CNF, n_vars: int) -> Tuple[Optional[Assignment], Dict[str, int]]:
    """Solve k-SAT using CDCL (2-watched literals, 1-UIP learning, VSIDS, Luby restarts).

    Returns:
        (assignment_or_None, telemetry_stats_dict)
    """
    solver = _CDCLSolver(clauses, n_vars)
    solution = solver.solve()
    return solution, solver.stats.to_dict()
