"""METHOD 2: Basic DPLL Backtracking with Unit Propagation.

Avoids the O(2^n) RAM wall of All-Lines Matmul by exploring the decision tree
depth-first in O(n) stack space while forcing unit clauses immediately.
"""

from __future__ import annotations

from typing import Optional, Tuple

from pnp_lab.core.types import Assignment, CNF


def solve_backtracking(clauses: CNF, n_vars: int) -> Tuple[Optional[Assignment], int]:
    """Solve k-SAT using DPLL backtracking with unit propagation.

    Returns:
        (assignment_or_None, nodes_visited)
    """
    nodes_visited = 0

    def propagate(assignment: Assignment) -> Optional[Assignment]:
        """Force any variable that is the last surviving literal in a clause."""
        assignment = dict(assignment)
        changed = True
        while changed:
            changed = False
            for clause in clauses:
                satisfied = False
                unassigned = []
                for lit in clause:
                    var = abs(lit)
                    if var not in assignment:
                        unassigned.append(lit)
                    else:
                        val = assignment[var] if lit > 0 else not assignment[var]
                        if val:
                            satisfied = True
                            break
                if satisfied:
                    continue
                if len(unassigned) == 0:
                    return None  # Conflict: all literals are False
                if len(unassigned) == 1:
                    # Unit clause: only one way to keep this clause alive
                    forced = unassigned[0]
                    assignment[abs(forced)] = forced > 0
                    changed = True
        return assignment

    def search(assignment: Assignment) -> Optional[Assignment]:
        nonlocal nodes_visited
        nodes_visited += 1

        propagated = propagate(assignment)
        if propagated is None:
            return None  # Dead end -> backtrack

        if len(propagated) == n_vars:
            return propagated  # All variables assigned with zero conflicts

        # Pick next unassigned variable and branch
        next_var = next(v for v in range(1, n_vars + 1) if v not in propagated)
        for guess in (True, False):
            branch_assignment = dict(propagated)
            branch_assignment[next_var] = guess
            result = search(branch_assignment)
            if result is not None:
                return result
        return None

    solution = search({})
    return solution, nodes_visited
