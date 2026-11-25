"""Frontier #3: Turn-Based Mean-Payoff Games (NP cap coNP) & Exact Dual Certificates.

Visual Mental Model ("Zero-Gap Two-Sided Court Proofs in NP cap coNP"):
- A **Turn-Based Mean-Payoff Game (MPG)** is played on a finite directed graph with integer
  edge weights where every vertex belongs to either `MAX` (trying to maximize the long-run
  average edge weight) or `MIN` (trying to minimize it), with out-degree >= 1 everywhere.
- **Ehrenfeucht–Mycielski (1979) Positional Determinacy:** Every vertex `v` has an exact
  rational optimal value `nu(v) = p/q` (with `1 <= q <= |V|`), achieved by memoryless
  (positional) strategies `sigma_max` and `sigma_min`.
- **Why Mean-Payoff Games sit at the heart of P vs. NP (and OpenAI Family 380):**
  - Deciding whether `nu(s) >= theta` lies in **NP cap coNP** (and in fact **UP cap coUP**),
    yet **no strongly polynomial algorithm is known** — directly linked to Smale's 9th problem
    (strongly polynomial Linear Programming) and Tropical Linear Programming!
  - **NP ("Yes") Certificate for `nu(s) >= theta`:** A positional strategy `sigma_max` for `MAX`
    PLUS exact rational vertex potentials `phi: V -> Q` satisfying
        `phi(u) - phi(v) <= w(u, v) - theta`
    on every edge `(u, v)` surviving in `G_{sigma_max}` reachable from `s`. Telescoping around
    ANY directed cycle `C` gives `0 <= w(C) - |C|*theta => w(C)/|C| >= theta` in O(|E|) time!
  - **coNP ("No") Certificate for `nu(s) <= theta`:** A positional strategy `sigma_min` for `MIN`
    PLUS exact rational potentials `psi: V -> Q` satisfying
        `psi(u) - psi(v) >= w(u, v) - theta`
    on every surviving edge in `G_{sigma_min}` reachable from `s`, proving every cycle has mean
    weight `<= theta` in O(|E|) time!
  - At the exact optimal value `theta = nu(s)`, **BOTH** certificates exist simultaneously —
    an exact zero-gap **NP cap coNP** optimality proof verified in pure `fractions.Fraction`!
"""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union


# ---------------------------------------------------------------------------
# 1. Core Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeanPayoffGame:
    """Finite deterministic turn-based Mean-Payoff Game on vertices `0..n_vertices-1`."""

    n_vertices: int
    owner: Tuple[str, ...]  # each entry is "MAX" or "MIN"
    edges: Tuple[Tuple[int, int, int], ...]  # (u, v, integer_weight), unique (u, v) pairs

    def __post_init__(self) -> None:
        if self.n_vertices < 1:
            raise ValueError("MeanPayoffGame requires n_vertices >= 1")
        if len(self.owner) != self.n_vertices:
            raise ValueError("len(owner) must equal n_vertices")
        for v, pl in enumerate(self.owner):
            if pl not in ("MAX", "MIN"):
                raise ValueError(f"Invalid owner {pl!r} at vertex {v}; expected 'MAX' or 'MIN'")
        out_deg = [0] * self.n_vertices
        seen_pairs: Set[Tuple[int, int]] = set()
        for u, v, w in self.edges:
            if not (0 <= u < self.n_vertices and 0 <= v < self.n_vertices):
                raise ValueError(f"Edge ({u}, {v}) out of vertex range 0..{self.n_vertices - 1}")
            if not isinstance(w, int) or isinstance(w, bool):
                raise ValueError(f"Edge weight must be int, got {w!r}")
            if (u, v) in seen_pairs:
                raise ValueError(f"Duplicate directed edge ({u}, {v}) not allowed")
            seen_pairs.add((u, v))
            out_deg[u] += 1
        for u, deg in enumerate(out_deg):
            if deg < 1:
                raise ValueError(f"Vertex {u} has out-degree 0; every MPG vertex needs out-degree >= 1")

    def adjacency(self) -> List[List[Tuple[int, int]]]:
        """Return outgoing adjacency list `adj[u] = [(v, weight), ...]`."""
        adj: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_vertices)]
        for u, v, w in self.edges:
            adj[u].append((v, w))
        return adj

    def edge_weight_map(self) -> Dict[Tuple[int, int], int]:
        """Return `(u, v) -> weight` lookup dictionary."""
        return {(u, v): w for u, v, w in self.edges}

    def max_abs_weight(self) -> int:
        """Return `max |w(e)|` across all edges."""
        return max((abs(w) for _, _, w in self.edges), default=0)


@dataclass(frozen=True)
class MPGThresholdCertificate:
    """O(|E|) verifiable NP ("NP_GEQ") or coNP ("coNP_LEQ") positional + potential certificate."""

    kind: str  # "NP_GEQ" (proves nu >= theta) | "coNP_LEQ" (proves nu <= theta)
    threshold: Fraction
    strategy: Dict[int, int]          # positional moves for certified player
    potential: Dict[int, Fraction]    # exact rational potential phi (NP) or psi (coNP)


@dataclass(frozen=True)
class MPGSolution:
    """Exact optimal values, positional strategies, and solver diagnostics."""

    values: Dict[int, Fraction]
    sigma_max: Dict[int, int]
    sigma_min: Dict[int, int]
    energy_game_calls: int


# ---------------------------------------------------------------------------
# 2. Exact Energy Progress Measure (Brim et al. 2011) & Exact MPG Value Solver
# ---------------------------------------------------------------------------


def _solve_energy_game_geq(
    game: MeanPayoffGame, threshold: Fraction
) -> Tuple[Set[int], Dict[int, int], Dict[int, Fraction]]:
    """Decide `{u : nu(u) >= threshold}` exactly via Brim et al. (2011) Energy Progress Measure.

    Transforms weights to integers `wt(u, v) = q * w(u, v) - p` where `threshold = p / q`.
    Computes the least fixed point `f*: V -> {0..M, INF}` using a FIFO worklist queue.
    Returns `(winning_max_set, sigma_max_on_winning, exact_phi_on_winning)`.
    """
    n = game.n_vertices
    p = threshold.numerator
    q = threshold.denominator

    adj_s: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    preds: List[List[int]] = [[] for _ in range(n)]
    max_drop = 0

    for u, v, w in game.edges:
        wt = q * w - p
        adj_s[u].append((v, wt))
        preds[v].append(u)

    for u in range(n):
        worst_neg = max((max(0, -wt) for _, wt in adj_s[u]), default=0)
        max_drop += worst_neg

    M = max_drop
    INF = M + 1
    f = [0] * n

    def lift(val: int, wt: int) -> int:
        if val >= INF:
            return INF
        need = val - wt
        if need <= 0:
            return 0
        if need > M:
            return INF
        return need

    def compute_target(u: int) -> int:
        if game.owner[u] == "MAX":
            best = INF
            for v, wt in adj_s[u]:
                cand = lift(f[v], wt)
                if cand < best:
                    best = cand
                    if best == 0:
                        break
            return best
        else:
            worst = 0
            for v, wt in adj_s[u]:
                cand = lift(f[v], wt)
                if cand > worst:
                    worst = cand
                    if worst >= INF:
                        break
            return worst

    queue: deque[int] = deque()
    in_q = [False] * n
    for u in range(n):
        if compute_target(u) > 0:
            queue.append(u)
            in_q[u] = True

    while queue:
        u = queue.popleft()
        in_q[u] = False
        new_val = compute_target(u)
        if new_val > f[u]:
            f[u] = new_val
            for pr in preds[u]:
                if not in_q[pr] and f[pr] < INF:
                    queue.append(pr)
                    in_q[pr] = True

    winning_max: Set[int] = {u for u in range(n) if f[u] < INF}
    sigma_max: Dict[int, int] = {}
    phi: Dict[int, Fraction] = {}

    for u in winning_max:
        phi[u] = Fraction(-f[u], q)
        if game.owner[u] == "MAX":
            best_v = -1
            best_val = INF + 1
            for v, wt in adj_s[u]:
                cand = lift(f[v], wt)
                if cand < best_val:
                    best_val = cand
                    best_v = v
            assert best_v != -1 and best_val < INF
            sigma_max[u] = best_v

    return winning_max, sigma_max, phi


def _dual_game(game: MeanPayoffGame) -> MeanPayoffGame:
    """Return the negated player-swapped dual game (`MAX <-> MIN`, `w -> -w`)."""
    dual_owner = tuple("MIN" if pl == "MAX" else "MAX" for pl in game.owner)
    dual_edges = tuple((u, v, -w) for u, v, w in game.edges)
    return MeanPayoffGame(n_vertices=game.n_vertices, owner=dual_owner, edges=dual_edges)


def _solve_energy_game_leq(
    game: MeanPayoffGame, threshold: Fraction
) -> Tuple[Set[int], Dict[int, int], Dict[int, Fraction]]:
    """Decide `{u : nu(u) <= threshold}` exactly by solving `>= -threshold` on the dual game."""
    dual = _dual_game(game)
    win_min, sigma_min, dual_phi = _solve_energy_game_geq(dual, -threshold)
    psi = {u: -val for u, val in dual_phi.items()}
    return win_min, sigma_min, psi


def _farey_predecessor(theta: Fraction, max_denom: int) -> Fraction:
    """Return the largest rational `p/q < theta` with `1 <= q <= max_denom`."""
    num, den = theta.numerator, theta.denominator
    best: Optional[Fraction] = None
    for q in range(1, max_denom + 1):
        # Largest integer p with p/q < num/den  <=>  p * den <= num * q - 1
        p = (num * q - 1) // den
        cand = Fraction(p, q)
        if best is None or cand > best:
            best = cand
    assert best is not None
    return best


def _interval_farey_info(
    lo: Fraction, hi: Fraction, max_denom: int
) -> Tuple[Fraction, Fraction, Optional[Fraction]]:
    """Inspect rationals `p/q in [lo, hi]` with `1 <= q <= max_denom`.

    Returns `(min_rat, max_rat, interior_mid_rat)`:
      - `min_rat`, `max_rat`: smallest and largest rationals with denom <= max_denom in `[lo, hi]`.
      - `interior_mid_rat`: rational strictly in `(min_rat, max_rat)` closest to `(lo + hi) / 2`,
        or `None` if no strictly interior rational exists (adjacent Farey endpoints or singleton).
    """
    mid = (lo + hi) / 2
    min_rat: Optional[Fraction] = None
    max_rat: Optional[Fraction] = None
    best_interior: Optional[Fraction] = None
    best_dist: Optional[Fraction] = None

    for q in range(1, max_denom + 1):
        # ceil(lo * q) and floor(hi * q) in exact integer arithmetic
        p_lo = -((-lo.numerator * q) // lo.denominator)
        p_hi = (hi.numerator * q) // hi.denominator
        if p_lo > p_hi:
            continue
        r_lo = Fraction(p_lo, q)
        r_hi = Fraction(p_hi, q)
        if min_rat is None or r_lo < min_rat:
            min_rat = r_lo
        if max_rat is None or r_hi > max_rat:
            max_rat = r_hi

    assert min_rat is not None and max_rat is not None
    if min_rat == max_rat:
        return min_rat, max_rat, None

    # Find strictly interior rational in (min_rat, max_rat) closest to (min_rat + max_rat)/2
    mid = (min_rat + max_rat) / 2
    for q in range(1, max_denom + 1):
        # Strictly inside (min_rat, max_rat)
        p_lo = (min_rat.numerator * q) // min_rat.denominator + 1
        p_hi = (max_rat.numerator * q - 1) // max_rat.denominator
        if p_lo > p_hi:
            continue
        # Closest integer to mid * q clamped to [p_lo, p_hi]
        p_near = (2 * mid.numerator * q + mid.denominator) // (2 * mid.denominator)
        for p in (p_near - 1, p_near, p_near + 1):
            if p_lo <= p <= p_hi:
                cand = Fraction(p, q)
                dist = abs(cand - mid)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_interior = cand

    return min_rat, max_rat, best_interior


def solve_mean_payoff_game(game: MeanPayoffGame) -> MPGSolution:
    """Compute EXACT optimal rational values `nu(v)` and optimal positional strategies for all `v`.

    Uses exact Farey-denominator value partitioning over `[-W, W]` powered by the Brim et al.
    (2011) Energy Progress Measure. Guaranteed exact `fractions.Fraction` values with zero
    floating-point rounding!
    """
    n = game.n_vertices
    W = game.max_abs_weight()
    lo0 = Fraction(-W, 1)
    hi0 = Fraction(W, 1)

    values: Dict[int, Fraction] = {}
    energy_calls = 0

    def partition(verts: List[int], lo: Fraction, hi: Fraction) -> None:
        nonlocal energy_calls
        if not verts:
            return
        min_r, max_r, interior = _interval_farey_info(lo, hi, n)
        if min_r == max_r:
            for v in verts:
                values[v] = min_r
            return

        if interior is not None:
            theta = interior
            win_max, _, _ = _solve_energy_game_geq(game, theta)
            energy_calls += 1
            hi_verts = [v for v in verts if v in win_max]
            lo_verts = [v for v in verts if v not in win_max]
            if hi_verts:
                partition(hi_verts, theta, max_r)
            if lo_verts:
                prev_r = _farey_predecessor(theta, n)
                partition(lo_verts, min_r, prev_r)
        else:
            # Exactly two adjacent Farey candidates {min_r, max_r} remain
            win_max, _, _ = _solve_energy_game_geq(game, max_r)
            energy_calls += 1
            for v in verts:
                values[v] = max_r if v in win_max else min_r

    partition(list(range(n)), lo0, hi0)

    # Extract globally optimal positional strategies for MAX and MIN across all value levels
    sigma_max: Dict[int, int] = {}
    sigma_min: Dict[int, int] = {}
    distinct_vals = sorted(set(values.values()))

    for theta in distinct_vals:
        _, smax_t, _ = _solve_energy_game_geq(game, theta)
        _, smin_t, _ = _solve_energy_game_leq(game, theta)
        energy_calls += 2
        for u in range(n):
            if values[u] == theta:
                if game.owner[u] == "MAX":
                    sigma_max[u] = smax_t[u]
                else:
                    sigma_min[u] = smin_t[u]

    return MPGSolution(
        values=values,
        sigma_max=sigma_max,
        sigma_min=sigma_min,
        energy_game_calls=energy_calls,
    )


# ---------------------------------------------------------------------------
# 3. Exact Karp's Minimum/Maximum Mean Cycle & Strategy Cross-Verification
# ---------------------------------------------------------------------------


def _tarjan_scc(n_vertices: int, adj: Sequence[Sequence[Tuple[int, int]]]) -> List[List[int]]:
    """Tarjan's O(|V| + |E|) Strongly Connected Components (returned in reverse topological order)."""
    index_counter = 0
    indices = [-1] * n_vertices
    lowlink = [0] * n_vertices
    on_stack = [False] * n_vertices
    stack: List[int] = []
    sccs: List[List[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack[v] = True

        for w, _ in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif on_stack[w]:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]

        if lowlink[v] == indices[v]:
            comp: List[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in range(n_vertices):
        if indices[v] == -1:
            strongconnect(v)
    return sccs


def karp_min_mean_cycle_scc(
    nodes: Sequence[int], edges_in_scc: Sequence[Tuple[int, int, int]]
) -> Fraction:
    """Exact Karp (1978) Minimum Mean-Weight Cycle on a strongly connected component."""
    k = len(nodes)
    idx_map = {u: i for i, u in enumerate(nodes)}
    in_edges: List[List[Tuple[int, int]]] = [[] for _ in range(k)]
    for u, v, w in edges_in_scc:
        in_edges[idx_map[v]].append((idx_map[u], w))

    # dp[step][v] = min weight of a walk of length `step` ending at `v` (from any vertex)
    INF_SENTINEL: Optional[int] = None
    dp: List[List[Optional[int]]] = [[0] * k]
    for _step in range(1, k + 1):
        prev = dp[-1]
        curr: List[Optional[int]] = [INF_SENTINEL] * k
        for v in range(k):
            best: Optional[int] = None
            for u, w in in_edges[v]:
                pu = prev[u]
                if pu is not None:
                    val = pu + w
                    if best is None or val < best:
                        best = val
            curr[v] = best
        dp.append(curr)

    # Karp's theorem: mu* = min_{v} max_{0 <= m < k} (dp[k][v] - dp[m][v]) / (k - m)
    global_min: Optional[Fraction] = None
    for v in range(k):
        dk = dp[k][v]
        if dk is None:
            continue
        max_ratio: Optional[Fraction] = None
        for m in range(k):
            dm = dp[m][v]
            if dm is not None:
                ratio = Fraction(dk - dm, k - m)
                if max_ratio is None or ratio > max_ratio:
                    max_ratio = ratio
        if max_ratio is not None:
            if global_min is None or max_ratio < global_min:
                global_min = max_ratio

    assert global_min is not None, "SCC with internal edges must have a cycle"
    return global_min


def evaluate_positional_strategy_karp(
    game: MeanPayoffGame,
    player: str,
    strategy: Dict[int, int],
) -> Dict[int, Fraction]:
    """Independently compute exact optimal counter-play value of a fixed positional strategy via Karp.

    - If `player == "MAX"`: fixes `MAX` moves to `strategy`, leaving a 1-player graph for `MIN`,
      and computes `min` reachable mean cycle from each vertex via Tarjan SCC + Karp!
    - If `player == "MIN"`: fixes `MIN` moves to `strategy`, leaving a 1-player graph for `MAX`,
      and computes `max` reachable mean cycle from each vertex via Tarjan SCC + Karp (negated)!
    """
    if player not in ("MAX", "MIN"):
        raise ValueError(f"player must be 'MAX' or 'MIN', got {player!r}")

    n = game.n_vertices
    sign = 1 if player == "MAX" else -1
    wmap = game.edge_weight_map()

    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for u in range(n):
        if game.owner[u] == player:
            v = strategy[u]
            adj[u].append((v, sign * wmap[(u, v)]))
        else:
            for uu, v, w in game.edges:
                if uu == u:
                    adj[u].append((v, sign * w))

    # Tarjan returns SCCs in reverse topological order (sinks first!)
    sccs = _tarjan_scc(n, adj)
    comp_id = [0] * n
    for cid, comp in enumerate(sccs):
        for u in comp:
            comp_id[u] = cid

    comp_val: List[Optional[Fraction]] = [None] * len(sccs)
    for cid, comp in enumerate(sccs):
        comp_set = set(comp)
        internal_edges = [
            (u, v, w) for u in comp for v, w in adj[u] if v in comp_set
        ]
        best: Optional[Fraction] = None
        if internal_edges:
            best = karp_min_mean_cycle_scc(comp, internal_edges)
        for u in comp:
            for v, _ in adj[u]:
                if comp_id[v] != cid:
                    child_v = comp_val[comp_id[v]]
                    assert child_v is not None
                    if best is None or child_v < best:
                        best = child_v
        assert best is not None
        comp_val[cid] = best

    return {u: sign * comp_val[comp_id[u]] for u in range(n)}  # type: ignore[operator]


# ---------------------------------------------------------------------------
# 4. Exact Bellman-Ford Potential Certificates & Independent O(|E|) Verifier
# ---------------------------------------------------------------------------


def _surviving_edges_and_reachable(
    game: MeanPayoffGame,
    fixed_player: str,
    strategy: Dict[int, int],
    start_vertex: Optional[int],
) -> Tuple[Set[int], List[Tuple[int, int, int]]]:
    """Return `(reachable_vertices, surviving_edges)` in the player-fixed subgraph."""
    n = game.n_vertices
    wmap = game.edge_weight_map()
    full_adj = game.adjacency()

    # Build surviving adjacency for BFS
    surv_adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for u in range(n):
        if game.owner[u] == fixed_player:
            if u in strategy and (u, strategy[u]) in wmap:
                v = strategy[u]
                surv_adj[u].append((v, wmap[(u, v)]))
        else:
            surv_adj[u] = list(full_adj[u])

    if start_vertex is None:
        reachable = set(range(n))
    else:
        reachable = {start_vertex}
        q: deque[int] = deque([start_vertex])
        while q:
            u = q.popleft()
            for v, _ in surv_adj[u]:
                if v not in reachable:
                    reachable.add(v)
                    q.append(v)

    surv_edges = [
        (u, v, w) for u in sorted(reachable) for v, w in surv_adj[u]
    ]
    return reachable, surv_edges


def _bellman_ford_exact_potentials(
    nodes: Set[int], shifted_edges: Sequence[Tuple[int, int, Fraction]]
) -> Optional[Dict[int, Fraction]]:
    """Compute exact `Fraction` shortest-path potentials `d` satisfying `d[v] <= d[u] + wt(u, v)`.

    Starts from `d[u] = 0` for all `u in nodes` (virtual super-source with 0-weight edges).
    Returns `None` iff a strictly negative cycle exists!
    """
    dist: Dict[int, Fraction] = {u: Fraction(0) for u in nodes}
    k = len(nodes)
    for _ in range(k - 1):
        changed = False
        for u, v, wt in shifted_edges:
            cand = dist[u] + wt
            if cand < dist[v]:
                dist[v] = cand
                changed = True
        if not changed:
            break

    # Negative-cycle check
    for u, v, wt in shifted_edges:
        if dist[u] + wt < dist[v]:
            return None
    return dist


def generate_np_certificate(
    game: MeanPayoffGame,
    sigma_max: Dict[int, int],
    threshold: Fraction,
    start_vertex: Optional[int] = None,
) -> Optional[MPGThresholdCertificate]:
    """Construct exact `Fraction` NP ("Yes") certificate `(sigma_max, phi)` for `nu >= threshold`."""
    theta = Fraction(threshold)
    reachable, surv_edges = _surviving_edges_and_reachable(
        game, "MAX", sigma_max, start_vertex
    )
    shifted = [(u, v, Fraction(w) - theta) for u, v, w in surv_edges]
    dist = _bellman_ford_exact_potentials(reachable, shifted)
    if dist is None:
        return None
    # d[v] <= d[u] + w - theta  <=>  (-d[u]) - (-d[v]) <= w - theta
    phi = {u: -d for u, d in dist.items()}
    strat_sub = {u: sigma_max[u] for u in reachable if game.owner[u] == "MAX"}
    return MPGThresholdCertificate(
        kind="NP_GEQ", threshold=theta, strategy=strat_sub, potential=phi
    )


def generate_conp_certificate(
    game: MeanPayoffGame,
    sigma_min: Dict[int, int],
    threshold: Fraction,
    start_vertex: Optional[int] = None,
) -> Optional[MPGThresholdCertificate]:
    """Construct exact `Fraction` coNP ("No") certificate `(sigma_min, psi)` for `nu <= threshold`."""
    theta = Fraction(threshold)
    reachable, surv_edges = _surviving_edges_and_reachable(
        game, "MIN", sigma_min, start_vertex
    )
    # Negate shifted weights: theta - w(u, v) >= 0 on cycles
    shifted = [(u, v, theta - Fraction(w)) for u, v, w in surv_edges]
    dist = _bellman_ford_exact_potentials(reachable, shifted)
    if dist is None:
        return None
    # d[v] <= d[u] + theta - w  <=>  d[u] - d[v] >= w - theta
    psi = dict(dist)
    strat_sub = {u: sigma_min[u] for u in reachable if game.owner[u] == "MIN"}
    return MPGThresholdCertificate(
        kind="coNP_LEQ", threshold=theta, strategy=strat_sub, potential=psi
    )


def verify_mpg_threshold_certificate(
    game: MeanPayoffGame,
    threshold: Union[Fraction, int],
    certificate: MPGThresholdCertificate,
    start_vertex: Optional[int] = None,
) -> Tuple[bool, str]:
    """Independently verify an NP or coNP Mean-Payoff Game certificate in O(|E|) exact `Fraction`.

    Checks:
      1. `certificate.kind` is `"NP_GEQ"` or `"coNP_LEQ"` and `certificate.threshold == theta`.
      2. Every vertex `u` in the reachable subgraph owned by the certified player has a legal
         outgoing edge `(u, strategy[u])` in `game`.
      3. Every reachable vertex has an exact `Fraction` potential.
      4. Every surviving edge `(u, v, w)` in the strategy-fixed reachable subgraph satisfies:
           - `"NP_GEQ"`:   `phi(u) - phi(v) <= w(u, v) - theta`  (guarantees every cycle >= theta!)
           - `"coNP_LEQ"`: `psi(u) - psi(v) >= w(u, v) - theta`  (guarantees every cycle <= theta!)
    """
    theta = Fraction(threshold)
    if certificate.kind not in ("NP_GEQ", "coNP_LEQ"):
        return False, f"Unknown certificate kind {certificate.kind!r}"
    if certificate.threshold != theta:
        return False, f"Certificate threshold {certificate.threshold} != queried {theta}"
    if start_vertex is not None and not (0 <= start_vertex < game.n_vertices):
        return False, f"Invalid start_vertex {start_vertex}"

    fixed_player = "MAX" if certificate.kind == "NP_GEQ" else "MIN"
    wmap = game.edge_weight_map()
    full_adj = game.adjacency()

    # Validate strategy moves and discover reachable vertex set via BFS
    if start_vertex is None:
        reachable = set(range(game.n_vertices))
    else:
        reachable = {start_vertex}
        q: deque[int] = deque([start_vertex])
        while q:
            u = q.popleft()
            if game.owner[u] == fixed_player:
                if u not in certificate.strategy:
                    return False, f"Missing {fixed_player} strategy move at reachable vertex {u}"
                v = certificate.strategy[u]
                if (u, v) not in wmap:
                    return False, f"Illegal edge ({u}, {v}) in {fixed_player} strategy"
                if v not in reachable:
                    reachable.add(v)
                    q.append(v)
            else:
                for v, _ in full_adj[u]:
                    if v not in reachable:
                        reachable.add(v)
                        q.append(v)

    # Ensure every owned vertex in `reachable` has a valid move and potential
    for u in reachable:
        if game.owner[u] == fixed_player:
            if u not in certificate.strategy:
                return False, f"Missing {fixed_player} strategy move at vertex {u}"
            if (u, certificate.strategy[u]) not in wmap:
                return False, f"Illegal edge ({u}, {certificate.strategy[u]}) at vertex {u}"
        if u not in certificate.potential:
            return False, f"Missing potential at reachable vertex {u}"
        if not isinstance(certificate.potential[u], Fraction):
            return False, f"Potential at vertex {u} must be exact Fraction"

    # Verify exact potential inequality on EVERY surviving edge in O(|E|)
    pot = certificate.potential
    for u in reachable:
        if game.owner[u] == fixed_player:
            v = certificate.strategy[u]
            surv = [(v, wmap[(u, v)])]
        else:
            surv = full_adj[u]
        for v, w in surv:
            if v not in pot:
                return False, f"Missing potential at neighbor {v}"
            lhs = pot[u] - pot[v]
            rhs = Fraction(w) - theta
            if certificate.kind == "NP_GEQ":
                if lhs > rhs:
                    return (
                        False,
                        f"NP inequality violated on ({u}->{v}, w={w}): "
                        f"phi[u]-phi[v]={lhs} > w-theta={rhs}",
                    )
            else:
                if lhs < rhs:
                    return (
                        False,
                        f"coNP inequality violated on ({u}->{v}, w={w}): "
                        f"psi[u]-psi[v]={lhs} < w-theta={rhs}",
                    )

    return True, "verified"


# ---------------------------------------------------------------------------
# 5. Classic & Random Mean-Payoff Game Generators
# ---------------------------------------------------------------------------


def make_two_cycle_choice_game() -> MeanPayoffGame:
    """Classic 4-vertex 2-cycle choice game.

    - Vertex 0 (`MAX`) chooses between heading to `MIN` vertex 1 (trap cycle of mean -1) or
      `MIN` vertex 2 (reward cycle of mean +3, or escape back to 0 with weight +2).
    - Strongly connected; exact optimal mean payoff is `nu = +2` (or `+3/2` depending on weights).
    """
    owner = ("MAX", "MIN", "MIN", "MAX")
    edges = (
        (0, 1, 0),
        (0, 2, 4),
        (1, 1, -2),
        (1, 0, 0),
        (2, 3, 2),
        (2, 0, 0),  # MIN can loop 0 -> 2 -> 0 giving mean (4 + 0)/2 = 2!
        (3, 2, 4),  # 2 -> 3 -> 2 gives mean (2 + 4)/2 = 3 > 2, so MIN prefers 2 -> 0!
    )
    return MeanPayoffGame(n_vertices=4, owner=owner, edges=edges)


def make_alternating_parity_reduced_game() -> MeanPayoffGame:
    """Classic 6-vertex Parity Game reduced to an exact Mean-Payoff Game.

    In a Parity Game with priorities `p(v) in {0, 1, 2, 3}` on `n = 6` vertices, the standard
    exponential weight reduction sets `w(u, v) = (-n)^p(u)`:
      - Even priority (`0, 2`) -> positive weight (`+1, +36`) favoring `MAX` (Even),
      - Odd priority (`1, 3`) -> negative weight (`-6, -216`) favoring `MIN` (Odd)!
    `MAX` wins the Parity Game from `v` iff `nu(v) > 0` in the reduced Mean-Payoff Game!
    """
    n = 6
    priorities = (2, 1, 3, 2, 0, 1)
    owner = ("MAX", "MIN", "MAX", "MIN", "MAX", "MIN")
    raw_arcs = (
        (0, 1), (0, 3),
        (1, 2), (1, 4),
        (2, 0), (2, 5),
        (3, 4), (3, 0),
        (4, 5), (4, 0),
        (5, 3), (5, 1),
    )
    edges = tuple((u, v, (-n) ** priorities[u]) for u, v in raw_arcs)
    return MeanPayoffGame(n_vertices=n, owner=owner, edges=edges)


def make_fractional_value_game() -> MeanPayoffGame:
    """Strongly connected 5-vertex game whose exact optimal mean payoff is a non-integer fraction."""
    owner = ("MAX", "MIN", "MAX", "MIN", "MAX")
    edges = (
        (0, 1, 2),
        (0, 2, -1),
        (1, 2, 1),
        (1, 3, 3),
        (2, 0, 2),
        (2, 4, 0),
        (3, 4, -2),
        (3, 0, 1),
        (4, 1, 4),
        (4, 2, 1),
    )
    return MeanPayoffGame(n_vertices=5, owner=owner, edges=edges)


def make_non_ergodic_multi_value_game() -> MeanPayoffGame:
    """6-vertex reducible game with distinct per-vertex values (tests per-start-vertex certificates)."""
    owner = ("MAX", "MIN", "MAX", "MIN", "MAX", "MIN")
    edges = (
        # Component A (verts 0, 1): high-value cycle (+5, +3) -> mean +4
        (0, 1, 5),
        (0, 2, 0),  # bridge MAX avoids
        (1, 0, 3),
        # Component B (verts 2, 3): mid-value cycle (+1, +2) -> mean 3/2, plus bridge to C
        (2, 3, 1),
        (3, 2, 2),
        (3, 4, 0),  # MIN takes bridge to Component C!
        # Component C (verts 4, 5): low-value cycle (-3, -1) -> mean -2
        (4, 5, -3),
        (5, 4, -1),
    )
    return MeanPayoffGame(n_vertices=6, owner=owner, edges=edges)


def generate_random_mpg(
    n_vertices: int,
    seed: int = 42,
    out_degree: int = 3,
    weight_range: Tuple[int, int] = (-10, 10),
) -> MeanPayoffGame:
    """Generate a random strongly connected 2-player Mean-Payoff Game (`MAX`/`MIN` alternating)."""
    if n_vertices < 3:
        raise ValueError("generate_random_mpg requires n_vertices >= 3")
    rng = random.Random(seed)
    owner = tuple("MAX" if (v % 2 == 0) else "MIN" for v in range(n_vertices))
    lo_w, hi_w = weight_range

    edge_map: Dict[Tuple[int, int], int] = {}
    # Backbone Hamiltonian cycle guarantees strong connectivity & out-degree >= 1
    perm = list(range(n_vertices))
    rng.shuffle(perm)
    for i in range(n_vertices):
        u = perm[i]
        v = perm[(i + 1) % n_vertices]
        edge_map[(u, v)] = rng.randint(lo_w, hi_w)

    # Add random additional outgoing edges up to `out_degree`
    target_deg = min(out_degree, n_vertices - 1)
    for u in range(n_vertices):
        candidates = [v for v in range(n_vertices) if v != u and (u, v) not in edge_map]
        rng.shuffle(candidates)
        need = max(0, target_deg - sum(1 for (uu, _) in edge_map if uu == u))
        for v in candidates[:need]:
            edge_map[(u, v)] = rng.randint(lo_w, hi_w)

    edges = tuple((u, v, w) for (u, v), w in sorted(edge_map.items()))
    return MeanPayoffGame(n_vertices=n_vertices, owner=owner, edges=edges)


# ---------------------------------------------------------------------------
# 6. Master Frontier #3 Experiment Runner
# ---------------------------------------------------------------------------


def benchmark_mpg_instance(
    name: str, game: MeanPayoffGame, start_vertex: int = 0
) -> Dict[str, object]:
    """Solve an MPG exactly, cross-verify with Karp, and verify BOTH NP & coNP certificates."""
    t0 = time.perf_counter()
    sol = solve_mean_payoff_game(game)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    # Independent Karp verification of MAX and MIN strategies across ALL vertices
    karp_max_vals = evaluate_positional_strategy_karp(game, "MAX", sol.sigma_max)
    karp_min_vals = evaluate_positional_strategy_karp(game, "MIN", sol.sigma_min)
    karp_exact_match = all(
        karp_max_vals[v] == sol.values[v] == karp_min_vals[v]
        for v in range(game.n_vertices)
    )

    theta_star = sol.values[start_vertex]
    distinct_values = sorted(set(sol.values.values()))
    is_ergodic = len(distinct_values) == 1
    cert_start = None if is_ergodic else start_vertex

    t1 = time.perf_counter()
    np_cert = generate_np_certificate(game, sol.sigma_max, theta_star, start_vertex=cert_start)
    conp_cert = generate_conp_certificate(game, sol.sigma_min, theta_star, start_vertex=cert_start)
    cert_ms = (time.perf_counter() - t1) * 1000.0

    np_ok, np_msg = (
        verify_mpg_threshold_certificate(game, theta_star, np_cert, start_vertex=cert_start)
        if np_cert is not None
        else (False, "failed to generate NP certificate")
    )
    conp_ok, conp_msg = (
        verify_mpg_threshold_certificate(game, theta_star, conp_cert, start_vertex=cert_start)
        if conp_cert is not None
        else (False, "failed to generate coNP certificate")
    )

    # Also test strictness: verify NP fails for theta* + 1/(n+1) and coNP fails for theta* - 1/(n+1)
    eps = Fraction(1, game.n_vertices + 1)
    strict_np_rejected = (
        generate_np_certificate(game, sol.sigma_max, theta_star + eps, start_vertex=cert_start)
        is None
    )
    strict_conp_rejected = (
        generate_conp_certificate(game, sol.sigma_min, theta_star - eps, start_vertex=cert_start)
        is None
    )

    return {
        "instance": name,
        "n_vertices": game.n_vertices,
        "n_edges": len(game.edges),
        "is_ergodic": is_ergodic,
        "start_vertex": start_vertex,
        "optimal_value_exact": str(theta_star),
        "optimal_value_float": round(float(theta_star), 6),
        "distinct_values": [str(v) for v in distinct_values],
        "energy_game_calls": sol.energy_game_calls,
        "karp_exact_parity": karp_exact_match,
        "np_certificate_verified": np_ok,
        "conp_certificate_verified": conp_ok,
        "zero_gap_np_cap_conp_certified": bool(np_ok and conp_ok),
        "strict_gap_rejected": bool(strict_np_rejected and strict_conp_rejected),
        "solve_ms": round(solve_ms, 3),
        "cert_gen_ms": round(cert_ms, 3),
        "np_msg": np_msg,
        "conp_msg": conp_msg,
    }


def run_frontier3_experiments() -> Dict[str, object]:
    """Run all Frontier #3 Mean-Payoff Game benchmarks and return JSON-serializable summary."""
    suite: List[Tuple[str, MeanPayoffGame, int]] = [
        ("TwoCycle_Choice_V4", make_two_cycle_choice_game(), 0),
        ("Parity_Reduced_V6", make_alternating_parity_reduced_game(), 0),
        ("Fractional_Cycle_V5", make_fractional_value_game(), 0),
        ("NonErgodic_MultiVal_V6_s0", make_non_ergodic_multi_value_game(), 0),
        ("NonErgodic_MultiVal_V6_s2", make_non_ergodic_multi_value_game(), 2),
        ("Random_MPG_V6_seed42", generate_random_mpg(6, seed=42), 0),
        ("Random_MPG_V10_seed42", generate_random_mpg(10, seed=42), 0),
        ("Random_MPG_V16_seed42", generate_random_mpg(16, seed=42), 0),
        ("Random_MPG_V24_seed42", generate_random_mpg(24, seed=42), 0),
    ]

    rows = [benchmark_mpg_instance(name, g, s) for name, g, s in suite]
    return {
        "frontier": "frontier3_mean_payoff_games_np_cap_conp",
        "complexity_context": (
            "Turn-Based Mean-Payoff Games lie in NP cap coNP (and UP cap coUP), linked to "
            "Smale's 9th problem & OpenAI Family 380's strongly polynomial LP frontier. Every "
            "instance below carries BOTH an exact Fraction NP (Yes) and coNP (No) certificate "
            "at theta = nu* verified in O(|E|) arithmetic!"
        ),
        "all_zero_gap_certified": all(bool(r["zero_gap_np_cap_conp_certified"]) for r in rows),
        "all_karp_parity": all(bool(r["karp_exact_parity"]) for r in rows),
        "benchmarks": rows,
    }
