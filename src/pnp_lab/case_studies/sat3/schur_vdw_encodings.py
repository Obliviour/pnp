"""Path 1: Proof-Guided CNF Encoding Discovery on Schur & Van der Waerden Numbers.

Visual Mental Model ("Profiling the Court Transcript to Redesign the Padlocks"):
- Rather than guessing ad-hoc encodings, we first run an instrumented 1-UIP CDCL conflict
  profiler (`profile_conflict_bottlenecks`) on the baseline combinatorial CNF.
- During conflict analysis, CDCL resolves away peripheral propagated literals (the *pivots*)
  to expose the root-cause decision variables (the *1-UIP learned clause* and *persisting
  resolvent* literals).
- On **Schur Numbers** `S(k)` (color `{1..n}` with `k` colors avoiding monochromatic
  `a + b = c`):
    - The profiler automatically identifies the small-multiple core `{1, 2, 3, 4, 5}` as the
      #1 conflict bottleneck.
    - `"sym_broken"` adds exact-one (AMO) + valid `S_k` lexicographic first-use symmetry
      breaking (`1 -> color 0`, `m` cannot use color `c >= m`, and `c >= 2` requires some
      earlier `j < m` with color `c - 1`).
    - `"proof_guided"` combines `S_k` symmetry breaking + AMO + level-0 unit-projected
      binary Schur exclusions + 2-step unit-propagation conflict exclusions (`(-l1, -l2)`)
      probed strictly across the profiler's top bottleneck integers. Every added clause is
      100% logically implied by `sym_broken`, preserving equisatisfiability on all `(k, n)`.
- On **Van der Waerden Numbers** `W(2; k, k)` (2-color `{1..n}` avoiding monochromatic
  `k`-term arithmetic progressions):
    - The profiler automatically discovers that the central core (and for `k = 4`, the
      1/3 & 2/3 max-AP-degree mirror pair `(13, 23)` around midpoint `18` at `n = 35`)
      dominates learned 1-UIP clauses — while edge element `1` sits in less than half as
      many arithmetic progressions (11 vs. 26–28 at `n = 35`).
    - `"sym_broken"` applies standard edge color-flip breaking (`x_1 = True`).
    - `"center_pin"` isolates pure center-pinned color-flip breaking (`x_{ceil(n/2)} = True`).
    - `"proof_guided"` uses the conflict profile to apply center-pinned color-flip breaking
      (`x_{ceil(n/2)} = True`) plus (when `n` is odd and the top mirror pair has high
      conflict weight) exact stabilizer-safe reflection breaking `(-x_a, x_{n+1-a})` on the
      profiler's #1 bottleneck mirror pair.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from pnp_lab.case_studies.sat3.cdcl_proof_logger import (
    _ProofLoggingCDCL,
    _luby,
    solve_cdcl_with_proof,
)
from pnp_lab.case_studies.sat3.proof_bridge import verify_resolution_trace
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.tilted_sat import solve_tilted_sat
from pnp_lab.case_studies.sat3.solvers.walksat import solve_walksat
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.core.types import Assignment, CNF, Clause


# ---------------------------------------------------------------------------
# 1. Automated Proof-Guided Conflict Bottleneck Profiler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConflictProfile:
    """Telemetry from profiling 1-UIP learned clauses and Resolution pivots."""

    n_vars: int
    satisfiable: Optional[bool]  # None if stopped early at max_conflicts
    conflicts: int
    decisions: int
    resolution_steps: int
    uip_var_counts: Dict[int, int]
    pivot_var_counts: Dict[int, int]
    resolvent_var_counts: Dict[int, int]
    uip_entity_counts: Dict[int, int]
    pivot_entity_counts: Dict[int, int]
    resolvent_entity_counts: Dict[int, int]
    top_entities: List[Tuple[int, int, int, int]]  # (entity, uip, resolvent, pivot)
    elapsed_ms: float


class _InstrumentedProfilerCDCL(_ProofLoggingCDCL):
    """Subclass of `_ProofLoggingCDCL` recording learned 1-UIP clauses & optional conflict cap."""

    def __init__(
        self,
        clauses: CNF,
        n_vars: int,
        max_conflicts: Optional[int] = None,
    ) -> None:
        super().__init__(clauses, n_vars)
        self.max_conflicts = max_conflicts
        self.learned_uip_clauses: List[Clause] = []
        self.stopped_early: bool = False

    def _analyze_conflict_and_log(self, confl_pidx: int) -> Tuple[List[int], int, int]:
        learned, bj_level, learned_pidx = super()._analyze_conflict_and_log(confl_pidx)
        self.learned_uip_clauses.append(self.proof_db[learned_pidx])
        return learned, bj_level, learned_pidx

    def solve_bounded(self) -> Optional[bool]:
        """Run 1-UIP CDCL up to `max_conflicts` (None = run to completion)."""
        if self.has_empty_input:
            return False
        if self.init_conflict_pidx != -1:
            self._resolve_level0_literals(self.init_conflict_pidx)
            return False
        if self.n_vars == 0:
            return True

        restart_idx = 1
        restart_base = 64
        conflicts_since_restart = 0
        conflict_limit = restart_base * _luby(restart_idx)

        while True:
            confl = self._propagate()
            if confl != -1:
                self.stats.conflicts += 1
                conflicts_since_restart += 1
                confl_pidx = self.clause_pidx[confl]
                curr_level = len(self.trail_lim)

                if curr_level == 0:
                    self._resolve_level0_literals(confl_pidx)
                    return False

                learned, bj_level, learned_pidx = self._analyze_conflict_and_log(confl_pidx)
                if len(learned) == 0:
                    return False

                if self.max_conflicts is not None and self.stats.conflicts >= self.max_conflicts:
                    self.stopped_early = True
                    return None

                if bj_level < curr_level - 1:
                    self.stats.backjumps += 1
                self._backjump(bj_level)

                if len(learned) == 1:
                    ok = self._enqueue(learned[0], reason_cid=-1, reason_pidx=learned_pidx)
                    if not ok:
                        self._resolve_level0_literals(learned_pidx)
                        return False
                else:
                    cid = len(self.clauses)
                    self.clauses.append(learned)
                    self.clause_pidx.append(learned_pidx)
                    self.watches[learned[0] ^ 1].append(cid)
                    self.watches[learned[1] ^ 1].append(cid)
                    self._enqueue(learned[0], reason_cid=cid, reason_pidx=learned_pidx)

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
                    return True
                self.trail_lim.append(len(self.trail))
                self.stats.decisions += 1
                self._enqueue(next_lit, reason_cid=-1, reason_pidx=-1)


def profile_conflict_bottlenecks(
    clauses: CNF,
    n_vars: int,
    var_to_entity: Optional[Callable[[int], int]] = None,
    max_conflicts: Optional[int] = None,
) -> ConflictProfile:
    """Instrument 1-UIP CDCL to identify which variables/entities dominate conflicts & proofs.

    Records three complementary participation signals:
      - `uip_*_counts`: occurrences in learned 1-UIP conflict clauses (root-cause backbone).
      - `resolvent_*_counts`: occurrences across all intermediate & final Resolution resolvents.
      - `pivot_*_counts`: occurrences as binary Resolution pivots (propagation frontier).

    Entities are ranked primarily by 1-UIP learned-clause participation, breaking ties by
    total resolvent participation, pivot frequency, and entity index.
    """
    if n_vars < 0:
        raise ValueError("n_vars must be >= 0")

    entity_fn = var_to_entity if var_to_entity is not None else (lambda v: v)
    t0 = time.perf_counter()
    profiler = _InstrumentedProfilerCDCL(clauses, n_vars, max_conflicts=max_conflicts)
    sat_status = profiler.solve_bounded()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    uip_var: Counter[int] = Counter()
    for clause in profiler.learned_uip_clauses:
        for lit in clause:
            uip_var[abs(lit)] += 1

    pivot_var: Counter[int] = Counter()
    resolvent_var: Counter[int] = Counter()
    for step in profiler.trace:
        pivot_var[abs(step.pivot)] += 1
        for lit in step.resolvent:
            resolvent_var[abs(lit)] += 1

    uip_ent: Counter[int] = Counter()
    pivot_ent: Counter[int] = Counter()
    resolvent_ent: Counter[int] = Counter()
    all_entities: Set[int] = set()
    for v in range(1, n_vars + 1):
        ent = entity_fn(v)
        all_entities.add(ent)
        if v in uip_var:
            uip_ent[ent] += uip_var[v]
        if v in pivot_var:
            pivot_ent[ent] += pivot_var[v]
        if v in resolvent_var:
            resolvent_ent[ent] += resolvent_var[v]

    ranked = sorted(
        (
            (ent, uip_ent[ent], resolvent_ent[ent], pivot_ent[ent])
            for ent in all_entities
        ),
        key=lambda row: (-row[1], -row[2], -row[3], row[0]),
    )

    return ConflictProfile(
        n_vars=n_vars,
        satisfiable=sat_status,
        conflicts=profiler.stats.conflicts,
        decisions=profiler.stats.decisions,
        resolution_steps=profiler.stats.resolution_steps,
        uip_var_counts=dict(uip_var),
        pivot_var_counts=dict(pivot_var),
        resolvent_var_counts=dict(resolvent_var),
        uip_entity_counts=dict(uip_ent),
        pivot_entity_counts=dict(pivot_ent),
        resolvent_entity_counts=dict(resolvent_ent),
        top_entities=ranked,
        elapsed_ms=round(elapsed_ms, 4),
    )


# ---------------------------------------------------------------------------
# 2. Pure Unit-Propagation Probe (Soundness-Preserving Implied Clause Engine)
# ---------------------------------------------------------------------------


def _unit_propagate_probe(
    clauses: Sequence[Clause],
    assumptions: Sequence[int],
) -> Tuple[bool, Set[int]]:
    """Run pure unit propagation from `assumptions`.

    Returns:
        `(conflict_derived, forced_literals)`.
        By soundness of binary resolution, if `conflict_derived` is True for `[l1, l2]`,
        then `clauses |= (-l1 OR -l2)` holds unconditionally for every satisfying assignment.
    """
    val: Set[int] = set()
    for lit in assumptions:
        if -lit in val:
            return True, val
        val.add(lit)

    changed = True
    while changed:
        changed = False
        for clause in clauses:
            sat = False
            unassigned_lit = 0
            n_unassigned = 0
            for lit in clause:
                if lit in val:
                    sat = True
                    break
                if -lit not in val:
                    n_unassigned += 1
                    unassigned_lit = lit
                    if n_unassigned > 1:
                        break
            if sat:
                continue
            if n_unassigned == 0:
                return True, val
            if n_unassigned == 1:
                val.add(unassigned_lit)
                changed = True
    return False, val


# ---------------------------------------------------------------------------
# 3. Schur Number Exact CNF Encodings & Semantic Verifiers
# ---------------------------------------------------------------------------


def schur_var(i: int, c: int, k_colors: int) -> int:
    """1-indexed Boolean variable `x_{i, c}` for integer `i in 1..n_max`, color `c in 0..k-1`."""
    return (i - 1) * k_colors + c + 1


def extract_schur_coloring(
    assignment: Assignment,
    k_colors: int,
    n_max: int,
) -> Dict[int, int]:
    """Decode a satisfying assignment of a Schur CNF into `{i: color}` (`1 <= i <= n_max`)."""
    coloring: Dict[int, int] = {}
    for i in range(1, n_max + 1):
        true_colors = [c for c in range(k_colors) if assignment.get(schur_var(i, c, k_colors), False)]
        if not true_colors:
            raise ValueError(f"Integer {i} has no assigned color in Schur assignment")
        coloring[i] = true_colors[0]
    return coloring


def verify_schur_coloring(
    coloring: Dict[int, int],
    k_colors: int,
    n_max: int,
) -> bool:
    """Independent semantic verifier: checks `{1..n_max}` has no monochromatic `(a, b, a+b)`."""
    if len(coloring) != n_max:
        return False
    for i in range(1, n_max + 1):
        if i not in coloring or not (0 <= coloring[i] < k_colors):
            return False
    for a in range(1, n_max + 1):
        ca = coloring[a]
        for b in range(a, n_max - a + 1):
            if coloring[b] == ca and coloring[a + b] == ca:
                return False
    return True


def _build_schur_baseline(k_colors: int, n_max: int) -> Tuple[CNF, int]:
    """Construct baseline ALO + forbidden monochromatic Schur triple clauses."""
    clauses: CNF = []
    for i in range(1, n_max + 1):
        clauses.append(tuple(schur_var(i, c, k_colors) for c in range(k_colors)))

    n_triples = 0
    for a in range(1, n_max + 1):
        for b in range(a, n_max - a + 1):
            n_triples += 1
            s = a + b
            for c in range(k_colors):
                if a == b:
                    clauses.append((-schur_var(a, c, k_colors), -schur_var(s, c, k_colors)))
                else:
                    clauses.append(
                        (
                            -schur_var(a, c, k_colors),
                            -schur_var(b, c, k_colors),
                            -schur_var(s, c, k_colors),
                        )
                    )
    return clauses, n_triples


def _build_schur_sym_broken(k_colors: int, n_max: int) -> Tuple[CNF, int]:
    """Construct equisatisfiable `S_k` first-use symmetry-broken + AMO Schur CNF."""
    clauses, n_triples = _build_schur_baseline(k_colors, n_max)

    # Pairwise At-Most-One (AMO) color per integer so every model is an exact coloring
    for i in range(1, n_max + 1):
        for c1 in range(k_colors):
            for c2 in range(c1 + 1, k_colors):
                clauses.append((-schur_var(i, c1, k_colors), -schur_var(i, c2, k_colors)))

    # S_k lexicographic first-use symmetry breaking:
    #   1) 1 -> color 0
    #   2) integer m <= k cannot use any color c >= m (colors 0..c-1 must appear earlier)
    #   3) for c >= 2 and m > c, integer m can use color c only if some j in [c, m-1] used c-1
    clauses.append((schur_var(1, 0, k_colors),))
    for m in range(1, min(n_max, k_colors) + 1):
        for c in range(m, k_colors):
            clauses.append((-schur_var(m, c, k_colors),))
    for c in range(2, k_colors):
        for m in range(c + 1, n_max + 1):
            clauses.append(
                (-schur_var(m, c, k_colors),)
                + tuple(schur_var(j, c - 1, k_colors) for j in range(c, m))
            )

    return clauses, n_triples


def generate_schur_cnf(
    k_colors: int,
    n_max: int,
    encoding: str = "baseline",
) -> Tuple[CNF, int, Dict[str, object]]:
    """Generate an exact CNF encoding for the Schur Number problem `S(k_colors) >= n_max`.

    Known exact Schur thresholds:
      - `S(2) = 4` (`n=4` SAT, `n=5` UNSAT)
      - `S(3) = 13` (`n=13` SAT, `n=14` UNSAT)
      - `S(4) = 44` (`n=44` SAT, `n=45` UNSAT)

    Supported equisatisfiable encodings:
      - `"baseline"`: ALO + forbidden monochromatic Schur triples `(a, b, a+b)`.
      - `"sym_broken"`: `"baseline"` + pairwise AMO + valid `S_k` first-use symmetry breaking.
      - `"proof_guided"`: Profiles `"baseline"` with `profile_conflict_bottlenecks` to identify
        top bottleneck integers, then augments `"sym_broken"` with:
          (i) level-0 forced units (e.g., `2 -> 1`, `4 != 1`),
          (ii) 1-step binary Schur projections for forced integer-color pairs (`a -> c` implies
               `(-x_{b,c}, -x_{a+b,c})` and `(-x_{2a,c})`), and
          (iii) 2-step UP-conflict binary exclusions `(-x_{i,c1}, -x_{j,c2})` discovered over
                the profiler's top bottleneck integers.
    """
    if k_colors < 1:
        raise ValueError("k_colors must be >= 1")
    if n_max < 1:
        raise ValueError("n_max must be >= 1")
    if encoding not in ("baseline", "sym_broken", "proof_guided"):
        raise ValueError(
            f"Unknown Schur encoding {encoding!r}; expected 'baseline', 'sym_broken', or 'proof_guided'"
        )

    n_vars = n_max * k_colors
    if encoding == "baseline":
        clauses, n_triples = _build_schur_baseline(k_colors, n_max)
        meta: Dict[str, object] = {
            "family": "schur",
            "k_colors": k_colors,
            "n_max": n_max,
            "encoding": encoding,
            "n_vars": n_vars,
            "n_clauses": len(clauses),
            "n_schur_triples": n_triples,
        }
        return clauses, n_vars, meta

    if encoding == "sym_broken":
        clauses, n_triples = _build_schur_sym_broken(k_colors, n_max)
        meta = {
            "family": "schur",
            "k_colors": k_colors,
            "n_max": n_max,
            "encoding": encoding,
            "n_vars": n_vars,
            "n_clauses": len(clauses),
            "n_schur_triples": n_triples,
        }
        return clauses, n_vars, meta

    # encoding == "proof_guided"
    base_clauses, _ = _build_schur_baseline(k_colors, n_max)
    profile = profile_conflict_bottlenecks(
        base_clauses,
        n_vars,
        var_to_entity=lambda v: (v - 1) // k_colors + 1,
        max_conflicts=80,
    )

    core_budget = min(n_max, 6)
    if profile.conflicts > 0:
        core_integers = [row[0] for row in profile.top_entities[:core_budget]]
    else:
        core_integers = list(range(1, core_budget + 1))

    clauses, n_triples = _build_schur_sym_broken(k_colors, n_max)
    existing_sets: Set[frozenset[int]] = {frozenset(c) for c in clauses}

    # Step 1: Collect level-0 forced literals under pure UP and add explicit forced units
    # plus 1-step binary Schur projections for every forced positive assignment x_{a, c} = True.
    _, forced_lits = _unit_propagate_probe(clauses, [])
    added_units: List[Clause] = []
    added_projections: List[Clause] = []

    for lit in sorted(forced_lits):
        u_clause: Clause = (lit,)
        key = frozenset(u_clause)
        if key not in existing_sets:
            existing_sets.add(key)
            added_units.append(u_clause)

    for lit in sorted(forced_lits):
        if lit <= 0:
            continue
        a = (lit - 1) // k_colors + 1
        c = (lit - 1) % k_colors
        if 2 * a <= n_max:
            u_double: Clause = (-schur_var(2 * a, c, k_colors),)
            key = frozenset(u_double)
            if key not in existing_sets:
                existing_sets.add(key)
                added_units.append(u_double)
        for b in range(1, n_max - a + 1):
            if b == a:
                continue
            proj: Clause = (-schur_var(b, c, k_colors), -schur_var(a + b, c, k_colors))
            key = frozenset(proj)
            if key not in existing_sets:
                existing_sets.add(key)
                added_projections.append(proj)

    # Step 2: 2-step UP-conflict core-pair exclusions strictly among profiler's top bottleneck
    # integers (every added clause (-l1, -l2) is 100% logically implied by sym_broken!).
    sym_plus_l0 = clauses + added_units + added_projections
    core_pos_lits: List[int] = []
    for i in sorted(core_integers):
        for c in range(k_colors):
            lit = schur_var(i, c, k_colors)
            if lit not in forced_lits and -lit not in forced_lits:
                core_pos_lits.append(lit)

    added_pair_exclusions: List[Clause] = []
    for idx1 in range(len(core_pos_lits)):
        l1 = core_pos_lits[idx1]
        int1 = (l1 - 1) // k_colors + 1
        for idx2 in range(idx1 + 1, len(core_pos_lits)):
            l2 = core_pos_lits[idx2]
            int2 = (l2 - 1) // k_colors + 1
            if int1 == int2:
                continue
            cand: Clause = (-l1, -l2)
            key = frozenset(cand)
            if key in existing_sets:
                continue
            confl, _ = _unit_propagate_probe(sym_plus_l0, [l1, l2])
            if confl:
                existing_sets.add(key)
                added_pair_exclusions.append(cand)

    final_clauses = sym_plus_l0 + added_pair_exclusions
    meta = {
        "family": "schur",
        "k_colors": k_colors,
        "n_max": n_max,
        "encoding": encoding,
        "n_vars": n_vars,
        "n_clauses": len(final_clauses),
        "n_schur_triples": n_triples,
        "profiler_conflicts": profile.conflicts,
        "profiler_top_integers": core_integers,
        "added_forced_units": len(added_units),
        "added_binary_projections": len(added_projections),
        "added_pair_exclusions": len(added_pair_exclusions),
    }
    return final_clauses, n_vars, meta


# ---------------------------------------------------------------------------
# 4. Van der Waerden Exact CNF Encodings & Semantic Verifiers
# ---------------------------------------------------------------------------


def compute_vdw_ap_degrees(k_ap: int, n_max: int) -> Dict[int, int]:
    """Count how many `k_ap`-term arithmetic progressions in `{1..n_max}` contain each integer."""
    if k_ap < 2 or n_max < 1:
        raise ValueError("k_ap must be >= 2 and n_max must be >= 1")
    deg: Dict[int, int] = {i: 0 for i in range(1, n_max + 1)}
    max_d = (n_max - 1) // (k_ap - 1)
    for d in range(1, max_d + 1):
        for a in range(1, n_max - (k_ap - 1) * d + 1):
            for j in range(k_ap):
                deg[a + j * d] += 1
    return deg


def extract_vdw_coloring(
    assignment: Assignment,
    r_colors: int,
    n_max: int,
) -> Dict[int, int]:
    """Decode a satisfying assignment of a VdW CNF into `{i: color}` (`1 <= i <= n_max`)."""
    if r_colors == 2:
        return {i: (1 if assignment.get(i, False) else 0) for i in range(1, n_max + 1)}

    coloring: Dict[int, int] = {}
    for i in range(1, n_max + 1):
        true_colors = [
            c for c in range(r_colors) if assignment.get((i - 1) * r_colors + c + 1, False)
        ]
        if not true_colors:
            raise ValueError(f"Integer {i} has no assigned color in {r_colors}-color VdW assignment")
        coloring[i] = true_colors[0]
    return coloring


def verify_vdw_coloring(
    coloring: Dict[int, int],
    r_colors: int,
    k_ap: int,
    n_max: int,
) -> bool:
    """Independent semantic verifier: checks `{1..n_max}` has no monochromatic `k_ap`-AP."""
    if len(coloring) != n_max:
        return False
    for i in range(1, n_max + 1):
        if i not in coloring or not (0 <= coloring[i] < r_colors):
            return False
    max_d = (n_max - 1) // (k_ap - 1)
    for d in range(1, max_d + 1):
        for a in range(1, n_max - (k_ap - 1) * d + 1):
            c0 = coloring[a]
            if all(coloring[a + j * d] == c0 for j in range(1, k_ap)):
                return False
    return True


def _build_vdw2_baseline(k_ap: int, n_max: int) -> Tuple[CNF, int]:
    """Construct standard 2-color Van der Waerden CNF (1 Boolean variable per integer)."""
    clauses: CNF = []
    n_aps = 0
    max_d = (n_max - 1) // (k_ap - 1)
    for d in range(1, max_d + 1):
        for a in range(1, n_max - (k_ap - 1) * d + 1):
            ap = tuple(a + j * d for j in range(k_ap))
            clauses.append(ap)
            clauses.append(tuple(-x for x in ap))
            n_aps += 1
    return clauses, n_aps


def generate_vdw_cnf(
    r_colors: int,
    k_ap: int,
    n_max: int,
    encoding: str = "baseline",
) -> Tuple[CNF, int, Dict[str, object]]:
    """Generate an exact CNF encoding for the Van der Waerden number `W(r_colors; k_ap, ..., k_ap)`.

    Known exact 2-color thresholds:
      - `W(2; 3, 3) = 9`  (`n=8` SAT, `n=9` UNSAT)
      - `W(2; 4, 4) = 35` (`n=34` SAT, `n=35` UNSAT)

    Supported equisatisfiable encodings (for `r_colors == 2`):
      - `"baseline"`: Positive & negative `k_ap`-AP clauses on variables `x_1 .. x_{n_max}`.
      - `"sym_broken"`: Edge color-flip symmetry breaking (`x_1 = True`).
      - `"center_pin"`: Pure center-pinned color-flip symmetry breaking (`x_{ceil(n/2)} = True`),
        isolating the edge-pin vs. center-pin hypothesis cleanly.
      - `"proof_guided"`: Runs `profile_conflict_bottlenecks` on `"baseline"` to locate the
        high-conflict central core, pins the reflection-invariant center anchor
        `x_{ceil(n/2)} = True`, and (when `n_max` is odd and the profiler's #1 mirror pair
        `(a, n_max + 1 - a)` carries substantial conflict weight >= 10) adds the exact
        stabilizer-safe reflection-breaking clause `(-x_a, x_{n_max + 1 - a})`.
    """
    if r_colors < 2:
        raise ValueError("r_colors must be >= 2")
    if k_ap < 2:
        raise ValueError("k_ap must be >= 2")
    if n_max < 1:
        raise ValueError("n_max must be >= 1")
    if encoding not in ("baseline", "sym_broken", "center_pin", "proof_guided"):
        raise ValueError(
            f"Unknown VdW encoding {encoding!r}; expected 'baseline', 'sym_broken', 'center_pin', or 'proof_guided'"
        )

    if r_colors > 2:
        # General r-color one-hot encoding (`var(i, c) = (i - 1) * r_colors + c + 1`)
        n_vars = n_max * r_colors
        clauses: CNF = []
        for i in range(1, n_max + 1):
            clauses.append(tuple((i - 1) * r_colors + c + 1 for c in range(r_colors)))
        n_aps = 0
        max_d = (n_max - 1) // (k_ap - 1)
        for d in range(1, max_d + 1):
            for a in range(1, n_max - (k_ap - 1) * d + 1):
                n_aps += 1
                for c in range(r_colors):
                    clauses.append(tuple(-((a + j * d - 1) * r_colors + c + 1) for j in range(k_ap)))
        if encoding != "baseline":
            anchor = 1 if encoding == "sym_broken" else (n_max + 1) // 2
            clauses.append(((anchor - 1) * r_colors + 1,))
            for c in range(1, r_colors):
                clauses.append((-((anchor - 1) * r_colors + c + 1),))
        return clauses, n_vars, {
            "family": "vdw",
            "r_colors": r_colors,
            "k_ap": k_ap,
            "n_max": n_max,
            "encoding": encoding,
            "n_vars": n_vars,
            "n_clauses": len(clauses),
            "n_arithmetic_progressions": n_aps,
        }

    # Primary 2-color compact encoding: single Boolean var x_i per integer i in 1..n_max
    n_vars = n_max
    base_clauses, n_aps = _build_vdw2_baseline(k_ap, n_max)
    ap_degrees = compute_vdw_ap_degrees(k_ap, n_max)
    center = (n_max + 1) // 2

    if encoding == "baseline":
        return base_clauses, n_vars, {
            "family": "vdw",
            "r_colors": 2,
            "k_ap": k_ap,
            "n_max": n_max,
            "encoding": encoding,
            "n_vars": n_vars,
            "n_clauses": len(base_clauses),
            "n_arithmetic_progressions": n_aps,
            "edge_ap_degree": ap_degrees[1],
            "center_ap_degree": ap_degrees[center],
            "max_ap_degree": max(ap_degrees.values()),
        }

    if encoding == "sym_broken":
        clauses = list(base_clauses) + [(1,)]
        return clauses, n_vars, {
            "family": "vdw",
            "r_colors": 2,
            "k_ap": k_ap,
            "n_max": n_max,
            "encoding": encoding,
            "n_vars": n_vars,
            "n_clauses": len(clauses),
            "n_arithmetic_progressions": n_aps,
            "pinned_var": 1,
            "pinned_ap_degree": ap_degrees[1],
        }

    if encoding == "center_pin":
        clauses = list(base_clauses) + [(center,)]
        return clauses, n_vars, {
            "family": "vdw",
            "r_colors": 2,
            "k_ap": k_ap,
            "n_max": n_max,
            "encoding": encoding,
            "n_vars": n_vars,
            "n_clauses": len(clauses),
            "n_arithmetic_progressions": n_aps,
            "pinned_var": center,
            "pinned_ap_degree": ap_degrees[center],
        }

    # encoding == "proof_guided"
    profile = profile_conflict_bottlenecks(base_clauses, n_vars, max_conflicts=80)
    top_ints = [row[0] for row in profile.top_entities[: min(n_max, 10)]]

    # Pin the reflection-invariant center anchor inside the central high-conflict plateau
    clauses = list(base_clauses) + [(center,)]
    reflection_pair: Optional[Tuple[int, int]] = None

    # When n_max is odd, `center` is fixed under reflection R(i) = n_max + 1 - i, so
    # the stabilizer of `x_center = True` is {id, R}. Breaking R on the single highest-conflict
    # mirror pair (a, n_max + 1 - a) via `(-x_a, x_{n_max + 1 - a})` is 100% equisatisfiable!
    if n_max % 2 == 1 and n_max >= 5:
        mirror_candidates: List[Tuple[int, int, int, int]] = []
        for a in range(1, center):
            b = n_max + 1 - a
            uip_sum = profile.uip_entity_counts.get(a, 0) + profile.uip_entity_counts.get(b, 0)
            res_sum = (
                profile.resolvent_entity_counts.get(a, 0)
                + profile.resolvent_entity_counts.get(b, 0)
            )
            mirror_candidates.append((uip_sum, res_sum, a, b))
        mirror_candidates.sort(key=lambda row: (-row[0], -row[1], abs(row[2] - center)))
        if mirror_candidates and mirror_candidates[0][0] >= 10:
            _, _, a_star, b_star = mirror_candidates[0]
            clauses.append((-a_star, b_star))
            reflection_pair = (a_star, b_star)

    return clauses, n_vars, {
        "family": "vdw",
        "r_colors": 2,
        "k_ap": k_ap,
        "n_max": n_max,
        "encoding": encoding,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "n_arithmetic_progressions": n_aps,
        "pinned_var": center,
        "pinned_ap_degree": ap_degrees[center],
        "edge_ap_degree": ap_degrees[1],
        "max_ap_degree": max(ap_degrees.values()),
        "max_ap_degree_positions": [
            i for i in range(1, n_max + 1) if ap_degrees[i] == max(ap_degrees.values())
        ],
        "profiler_conflicts": profile.conflicts,
        "profiler_top_integers": top_ints,
        "reflection_break_pair": reflection_pair,
    }


# ---------------------------------------------------------------------------
# 5. Head-to-Head Benchmark Harness
# ---------------------------------------------------------------------------


def _eval_cdcl_instance(
    clauses: CNF,
    n_vars: int,
    expected_sat: bool,
    semantic_check: Callable[[Assignment], bool],
) -> Dict[str, object]:
    """Run both `solve_cdcl_with_proof` (verified) and `solve_cdcl` (parity) with exact timing."""
    t0 = time.perf_counter()
    sol, trace, pstats = solve_cdcl_with_proof(clauses, n_vars, verify_proof=True)
    proof_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sol_fast, fstats = solve_cdcl(clauses, n_vars)
    fast_ms = (time.perf_counter() - t1) * 1000.0

    is_sat = sol is not None
    if is_sat != expected_sat:
        raise RuntimeError(f"Expected sat={expected_sat}, got sat={is_sat}")
    if (sol_fast is not None) != is_sat:
        raise RuntimeError("Cross-solver parity mismatch between solve_cdcl and solve_cdcl_with_proof")

    proof_verified = False
    semantic_verified = False
    if is_sat:
        assert sol is not None and sol_fast is not None
        if not verify_solution(clauses, sol) or not verify_solution(clauses, sol_fast):
            raise RuntimeError("SAT witness failed O(m) verify_solution!")
        if not semantic_check(sol) or not semantic_check(sol_fast):
            raise RuntimeError("SAT witness failed independent semantic combinatorial check!")
        semantic_verified = True
    else:
        assert trace is not None
        proof_verified = verify_resolution_trace(clauses, trace)
        if not proof_verified:
            raise RuntimeError("UNSAT Resolution proof failed verify_resolution_trace!")

    return {
        "satisfiable": is_sat,
        "n_vars": n_vars,
        "n_clauses": len(clauses),
        "conflicts": pstats["conflicts"],
        "decisions": pstats["decisions"],
        "propagations": pstats["propagations"],
        "learned_clauses": pstats["learned_clauses"],
        "resolution_steps": pstats["resolution_steps"],
        "proof_cdcl_ms": round(proof_ms, 3),
        "fast_cdcl_conflicts": fstats["conflicts"],
        "fast_cdcl_decisions": fstats["decisions"],
        "fast_cdcl_ms": round(fast_ms, 3),
        "proof_verified": proof_verified,
        "semantic_verified": semantic_verified,
    }


def run_path1_schur_vdw_experiments() -> Dict[str, object]:
    """Run the full Path 1 head-to-head benchmark across Schur & Van der Waerden instances.

    Covers:
      - Automated conflict-bottleneck profiling on `Schur(3, 14)` and `VdW(2; 4, 4, 35)`.
      - Exact CDCL + verified Resolution proof comparison across encodings on:
          * `Schur(2, 4)` (SAT) & `Schur(2, 5)` (UNSAT)
          * `Schur(3, 13)` (SAT) & `Schur(3, 14)` (UNSAT)
          * `VdW(2; 3, 3, 8)` (SAT) & `VdW(2; 3, 3, 9)` (UNSAT)
          * `VdW(2; 4, 4, 34)` (SAT) & `VdW(2; 4, 4, 35)` (UNSAT)
            (evaluating `baseline`, `sym_broken` [edge `x_1=T`], `center_pin` [pure
            `x_{ceil(n/2)}=T`], and `proof_guided` [center + profiler mirror reflection]!)
      - Incomplete / continuous local-search benchmark (`WalkSAT` & `Tilted-SAT`) on the two
        largest critical SAT thresholds `Schur(3, 13)` and `VdW(2; 4, 4, 34)`.
    """
    t_all = time.perf_counter()

    # 1. Automated Conflict-Bottleneck Profiles
    s3_14_base, s3_14_nv, _ = generate_schur_cnf(3, 14, "baseline")
    schur_profile = profile_conflict_bottlenecks(
        s3_14_base, s3_14_nv, var_to_entity=lambda v: (v - 1) // 3 + 1
    )

    vdw35_base, vdw35_nv, vdw35_meta = generate_vdw_cnf(2, 4, 35, "baseline")
    vdw_profile = profile_conflict_bottlenecks(vdw35_base, vdw35_nv)
    vdw35_degrees = compute_vdw_ap_degrees(4, 35)

    # 2. Schur Encoding Benchmarks
    schur_cases = [
        ("Schur(2, 4)", 2, 4, True),
        ("Schur(2, 5)", 2, 5, False),
        ("Schur(3, 13)", 3, 13, True),
        ("Schur(3, 14)", 3, 14, False),
    ]
    schur_results: Dict[str, Dict[str, object]] = {}
    for label, k_c, n_m, exp_sat in schur_cases:
        schur_results[label] = {}
        for enc in ("baseline", "sym_broken", "proof_guided"):
            t_gen = time.perf_counter()
            clauses, nv, meta = generate_schur_cnf(k_c, n_m, encoding=enc)
            gen_ms = (time.perf_counter() - t_gen) * 1000.0
            res = _eval_cdcl_instance(
                clauses,
                nv,
                expected_sat=exp_sat,
                semantic_check=lambda asgn, kk=k_c, nn=n_m: verify_schur_coloring(
                    extract_schur_coloring(asgn, kk, nn), kk, nn
                ),
            )
            res["gen_ms"] = round(gen_ms, 3)
            res["meta"] = meta
            schur_results[label][enc] = res

    # 3. Van der Waerden Encoding Benchmarks (all 4 variants so edge vs center is isolated!)
    vdw_cases = [
        ("VdW(2; 3, 3, 8)", 2, 3, 8, True),
        ("VdW(2; 3, 3, 9)", 2, 3, 9, False),
        ("VdW(2; 4, 4, 34)", 2, 4, 34, True),
        ("VdW(2; 4, 4, 35)", 2, 4, 35, False),
    ]
    vdw_results: Dict[str, Dict[str, object]] = {}
    for label, r_c, k_ap, n_m, exp_sat in vdw_cases:
        vdw_results[label] = {}
        for enc in ("baseline", "sym_broken", "center_pin", "proof_guided"):
            t_gen = time.perf_counter()
            clauses, nv, meta = generate_vdw_cnf(r_c, k_ap, n_m, encoding=enc)
            gen_ms = (time.perf_counter() - t_gen) * 1000.0
            res = _eval_cdcl_instance(
                clauses,
                nv,
                expected_sat=exp_sat,
                semantic_check=lambda asgn, rr=r_c, kk=k_ap, nn=n_m: verify_vdw_coloring(
                    extract_vdw_coloring(asgn, rr, nn), rr, kk, nn
                ),
            )
            res["gen_ms"] = round(gen_ms, 3)
            res["meta"] = meta
            vdw_results[label][enc] = res

    # 4. WalkSAT & Tilted-SAT on Critical SAT Thresholds: Schur(3, 13) & VdW(2; 4, 4, 34)
    local_search_results: Dict[str, Dict[str, object]] = {}

    s13_base, s13_nv, _ = generate_schur_cnf(3, 13, "baseline")
    t0 = time.perf_counter()
    ws_s13, ws_s13_stats = solve_walksat(s13_base, s13_nv, max_flips=20000, seed=42)
    ws_s13_ms = (time.perf_counter() - t0) * 1000.0
    assert ws_s13 is not None and verify_solution(s13_base, ws_s13)
    assert verify_schur_coloring(extract_schur_coloring(ws_s13, 3, 13), 3, 13)

    t0 = time.perf_counter()
    ts_s13, ts_s13_stats = solve_tilted_sat(s13_base, s13_nv, max_steps=6000, restarts=6, seed=42)
    ts_s13_ms = (time.perf_counter() - t0) * 1000.0
    assert ts_s13 is not None and verify_solution(s13_base, ts_s13)
    assert verify_schur_coloring(extract_schur_coloring(ts_s13, 3, 13), 3, 13)

    local_search_results["Schur(3, 13) [baseline]"] = {
        "walksat": {
            "solved": True,
            "flips": ws_s13_stats["flips"],
            "restarts": ws_s13_stats["restarts"],
            "elapsed_ms": round(ws_s13_ms, 3),
        },
        "tilted_sat": {
            "solved": True,
            "steps": ts_s13_stats["steps"],
            "restarts_used": ts_s13_stats["restarts_used"],
            "elapsed_ms": round(ts_s13_ms, 3),
        },
    }

    v34_base, v34_nv, _ = generate_vdw_cnf(2, 4, 34, "baseline")
    t0 = time.perf_counter()
    ws_v34, ws_v34_stats = solve_walksat(v34_base, v34_nv, max_flips=20000, seed=42)
    ws_v34_ms = (time.perf_counter() - t0) * 1000.0
    assert ws_v34 is not None and verify_solution(v34_base, ws_v34)
    assert verify_vdw_coloring(extract_vdw_coloring(ws_v34, 2, 34), 2, 4, 34)

    t0 = time.perf_counter()
    ts_v34, ts_v34_stats = solve_tilted_sat(v34_base, v34_nv, max_steps=6000, restarts=6, seed=42)
    ts_v34_ms = (time.perf_counter() - t0) * 1000.0
    assert ts_v34 is not None and verify_solution(v34_base, ts_v34)
    assert verify_vdw_coloring(extract_vdw_coloring(ts_v34, 2, 34), 2, 4, 34)

    local_search_results["VdW(2; 4, 4, 34) [baseline]"] = {
        "walksat": {
            "solved": True,
            "flips": ws_v34_stats["flips"],
            "restarts": ws_v34_stats["restarts"],
            "elapsed_ms": round(ws_v34_ms, 3),
        },
        "tilted_sat": {
            "solved": True,
            "steps": ts_v34_stats["steps"],
            "restarts_used": ts_v34_stats["restarts_used"],
            "elapsed_ms": round(ts_v34_ms, 3),
        },
    }

    total_ms = (time.perf_counter() - t_all) * 1000.0
    return {
        "total_elapsed_ms": round(total_ms, 3),
        "profiles": {
            "Schur(3, 14)": {
                "conflicts": schur_profile.conflicts,
                "resolution_steps": schur_profile.resolution_steps,
                "top_6_uip_integers": schur_profile.top_entities[:6],
                "elapsed_ms": schur_profile.elapsed_ms,
            },
            "VdW(2; 4, 4, 35)": {
                "conflicts": vdw_profile.conflicts,
                "resolution_steps": vdw_profile.resolution_steps,
                "top_10_uip_integers": vdw_profile.top_entities[:10],
                "edge_ap_degree": vdw35_degrees[1],
                "center_ap_degree": vdw35_degrees[18],
                "max_ap_degree": vdw35_meta["max_ap_degree"],
                "max_ap_degree_positions": [
                    i for i in range(1, 36) if vdw35_degrees[i] == vdw35_meta["max_ap_degree"]
                ],
                "elapsed_ms": vdw_profile.elapsed_ms,
            },
        },
        "schur": schur_results,
        "vdw": vdw_results,
        "local_search": local_search_results,
    }


def _print_summary(report: Dict[str, object]) -> None:
    print(f"=== Path 1: Proof-Guided Schur & VdW Experiments ({report['total_elapsed_ms']:.1f} ms) ===\n")

    profiles = report["profiles"]
    assert isinstance(profiles, dict)
    print("[1] Automated Conflict-Bottleneck Profiler Discoveries:")
    s_prof = profiles["Schur(3, 14)"]
    print(
        f"  Schur(3, 14) baseline (confl={s_prof['conflicts']}, res={s_prof['resolution_steps']}):"
    )
    print(f"    Top 6 integers (int, UIP, resolvent, pivot): {s_prof['top_6_uip_integers']}")

    v_prof = profiles["VdW(2; 4, 4, 35)"]
    print(
        f"  VdW(2; 4, 4, 35) baseline (confl={v_prof['conflicts']}, res={v_prof['resolution_steps']}):"
    )
    print(f"    Top 10 integers (int, UIP, resolvent, pivot): {v_prof['top_10_uip_integers']}")
    print(
        f"    AP degrees: edge(1)={v_prof['edge_ap_degree']}, center(18)={v_prof['center_ap_degree']}, "
        f"max={v_prof['max_ap_degree']} at {v_prof['max_ap_degree_positions']}\n"
    )

    print("[2] Schur Numbers Head-to-Head (CDCL + Verified Binary Resolution):")
    print(
        f"{'Instance':<14} {'Encoding':<13} {'SAT':<5} {'Clauses':>7} {'Confl':>6} "
        f"{'Dec':>5} {'ResSteps':>8} {'ProofMS':>8} {'FastMS':>7}"
    )
    for label, enc_map in report["schur"].items():  # type: ignore[union-attr]
        for enc, row in enc_map.items():
            print(
                f"{label:<14} {enc:<13} {str(row['satisfiable']):<5} {row['n_clauses']:>7} "
                f"{row['conflicts']:>6} {row['decisions']:>5} {row['resolution_steps']:>8} "
                f"{row['proof_cdcl_ms']:>8.2f} {row['fast_cdcl_ms']:>7.2f}"
            )
    print()

    print("[3] Van der Waerden Numbers Head-to-Head (CDCL + Verified Binary Resolution):")
    print(
        f"{'Instance':<17} {'Encoding':<13} {'SAT':<5} {'Clauses':>7} {'Confl':>6} "
        f"{'Dec':>5} {'ResSteps':>8} {'ProofMS':>8} {'FastMS':>7}"
    )
    for label, enc_map in report["vdw"].items():  # type: ignore[union-attr]
        for enc, row in enc_map.items():
            print(
                f"{label:<17} {enc:<13} {str(row['satisfiable']):<5} {row['n_clauses']:>7} "
                f"{row['conflicts']:>6} {row['decisions']:>5} {row['resolution_steps']:>8} "
                f"{row['proof_cdcl_ms']:>8.2f} {row['fast_cdcl_ms']:>7.2f}"
            )
    print()

    print("[4] WalkSAT & Tilted-SAT on Critical SAT Thresholds:")
    for label, ls in report["local_search"].items():  # type: ignore[union-attr]
        ws = ls["walksat"]
        ts = ls["tilted_sat"]
        print(
            f"  {label:<28} | WalkSAT: solved={ws['solved']} flips={ws['flips']} ({ws['elapsed_ms']:.2f} ms) "
            f"| Tilted-SAT: solved={ts['solved']} steps={ts['steps']} ({ts['elapsed_ms']:.2f} ms)"
        )


if __name__ == "__main__":
    _print_summary(run_path1_schur_vdw_experiments())
