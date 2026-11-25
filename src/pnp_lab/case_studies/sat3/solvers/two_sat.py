"""Case Study 2 (P-Side Control): O(n + m) 2-SAT Solver via Iterative Kosaraju Strongly Connected Components.

Every 2-clause (a OR b) is equivalent to two forced implications: (NOT a => b) and (NOT b => a).
No conditional branching is required: a formula is SAT iff no variable x_i shares an SCC with NOT x_i.
"""

from __future__ import annotations

from typing import List, Optional

from pnp_lab.core.types import Assignment, CNF


def _lit_to_node(lit: int) -> int:
    """Map literal +k -> 2*(k-1), -k -> 2*(k-1)+1."""
    v = abs(lit) - 1
    return 2 * v if lit > 0 else 2 * v + 1


def solve_2sat(clauses: CNF, n_vars: int) -> Optional[Assignment]:
    """Decide 2-SAT in linear time O(n + m) using iterative Kosaraju SCC on the implication graph."""
    n_nodes = 2 * n_vars
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    rev: List[List[int]] = [[] for _ in range(n_nodes)]

    for clause in clauses:
        if len(clause) == 0:
            return None
        if len(clause) == 1:
            a = b = clause[0]
        elif len(clause) == 2:
            a, b = clause
        else:
            raise ValueError(f"solve_2sat only accepts clauses of width <= 2, got width {len(clause)}")

        na, nb = _lit_to_node(-a), _lit_to_node(-b)
        pa, pb = _lit_to_node(a), _lit_to_node(b)
        # (a OR b) <=> (~a -> b) AND (~b -> a)
        adj[na].append(pb)
        rev[pb].append(na)
        adj[nb].append(pa)
        rev[pa].append(nb)

    # Iterative Kosaraju's algorithm (avoids Python recursion limit for large n)
    visited = [False] * n_nodes
    order: List[int] = []
    for start in range(n_nodes):
        if visited[start]:
            continue
        stack = [(start, 0)]
        visited[start] = True
        while stack:
            node, idx = stack[-1]
            if idx < len(adj[node]):
                stack[-1] = (node, idx + 1)
                nxt = adj[node][idx]
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append((nxt, 0))
            else:
                stack.pop()
                order.append(node)

    comp = [-1] * n_nodes
    cid = 0
    for start in reversed(order):
        if comp[start] != -1:
            continue
        stack_rev = [start]
        comp[start] = cid
        while stack_rev:
            node = stack_rev.pop()
            for nxt in rev[node]:
                if comp[nxt] == -1:
                    comp[nxt] = cid
                    stack_rev.append(nxt)
        cid += 1

    assignment: Assignment = {}
    for v in range(n_vars):
        pos_comp = comp[2 * v]
        neg_comp = comp[2 * v + 1]
        if pos_comp == neg_comp:
            return None
        # In Kosaraju topological order, higher component id lies later in implication DAG -> set True
        assignment[v + 1] = pos_comp > neg_comp

    return assignment
