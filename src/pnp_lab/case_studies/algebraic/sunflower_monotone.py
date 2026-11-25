"""Track 2: Sunflower Extractor + Razborov Monotone CLIQUE Approximation vs. NOT-Gate Escape.

Visual Mental Model ("Plucking Petals vs. The Single-NOT Escape"):
- An **r-sunflower** is a collection of `r` distinct sets `S_1, ..., S_r` that all share
  the exact same pairwise intersection `C` (the **core**), while their remaining parts
  `P_i = S_i \\ C` (the **petals**) are pairwise disjoint.
- **Erdos-Rado Sunflower Lemma (1960):** Any family of more than `k! * (r - 1)^k` sets of
  size `<= k` MUST contain an `r`-sunflower. Breakthroughs by Alweiss-Lovett-Wu-Zhang (2019)
  and Rao (2020) slashed the bound to `(C * r * log(k * r))^k`, and OpenAI's Nov 24, 2026
  Family 379 preprint (*An exponential bound for sunflowers*, currently `disputed` /
  unreviewed) claims a pure fixed-petal exponential bound `B_r^k` with NO `k`-dependence
  in the base.
- **Razborov's 1985 Monotone Circuit Lower Bound for k-CLIQUE:**
  Monotone circuits contain only `AND` and `OR` gates (no `NOT`). Adding an edge `0 -> 1`
  can NEVER flip a monotone circuit from `True` to `False`. Razborov approximates each
  monotone gate by a small monotone DNF and **plucks** any `r`-petal sunflower of clauses,
  replacing all `r` petals with their smaller common core `C`:
    - **0 false negatives** (since `C subset S_i`, every YES-instance stays `True`).
    - **Bounded false positives** on sparse graphs and `(k-1)`-partite NO-instances.
- **The NOT-Gate Escape & Natural Proofs Barrier (Razborov-Rudich 1997):**
  Introducing even ONE `NOT` gate allows algebraic cancellation (`G_1 subset G_2` with
  `f(G_1) = 1` yet `f(G_2) = 0`), destroying Razborov's one-sided plucking invariant.
  Indeed, Tardos (1988) showed a monotone graph function with exponential monotone circuit
  size that sits inside polynomial time **P** using non-monotone `NOT` gates, and Razborov-
  Rudich proved that any "natural" (large + constructive) general circuit lower bound would
  break cryptographic Pseudorandom Functions (PRFs).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 1. Exact Sunflower Checker, Deterministic Extractor & Bound Comparisons
# ---------------------------------------------------------------------------


def _canonical_set_key(s: frozenset) -> Tuple[int, Tuple[str, ...]]:
    """Deterministic sort key for arbitrary hashable frozensets."""
    try:
        return (len(s), tuple(f"{x:012d}" if isinstance(x, int) else repr(x) for x in sorted(s)))
    except TypeError:
        return (len(s), tuple(sorted(repr(x) for x in s)))


def _normalize_family(family: Iterable[Iterable[T]]) -> List[frozenset[T]]:
    """Convert an iterable of sets into a deduplicated, deterministically sorted list."""
    unique = {frozenset(item) for item in family}
    return sorted(unique, key=_canonical_set_key)


def sunflower_core(petals: Sequence[Iterable[T]]) -> Optional[frozenset[T]]:
    """Return the common core `C` iff `petals` is an exact sunflower (`len >= 2`), else `None`.

    A sequence of `r >= 2` sets `S_1, ..., S_r` is a sunflower with core `C` iff:
      1. All `r` sets are distinct, and
      2. For every `i != j`, `S_i & S_j == C` (equivalently `C = intersection(S_i)` and
         the petal tips `S_i - C` are pairwise disjoint).
    """
    norm = [frozenset(p) for p in petals]
    if len(norm) < 2:
        return None
    if len(set(norm)) != len(norm):
        return None

    core = norm[0]
    for s in norm[1:]:
        core = core & s

    seen_tip_elems = set()
    for s in norm:
        tip = s - core
        if not seen_tip_elems.isdisjoint(tip):
            return None
        seen_tip_elems.update(tip)
    return core


def is_sunflower(petals: Sequence[Iterable[T]]) -> bool:
    """Return `True` iff `petals` forms an exact sunflower of `r >= 2` distinct sets."""
    return sunflower_core(petals) is not None


def find_sunflower(
    family: Iterable[Iterable[T]],
    r_petals: int,
) -> Optional[Tuple[frozenset[T], ...]]:
    """Deterministically find an exact `r_petals`-sunflower inside `family`, or `None`.

    Completeness proof:
    Any `r`-sunflower (`r >= 2`) has a unique core `C = S_1 & S_2` that MUST appear as
    a pairwise intersection of two distinct sets in `family`. We enumerate all distinct
    candidate cores in deterministic order (largest core first, breaking ties canonically),
    filter to `bucket = {S in family : C subseteq S}`, and run exact bitmask backtracking
    to find `r_petals` sets whose tips `S - C` are pairwise disjoint.
    """
    if r_petals < 2:
        raise ValueError(f"r_petals must be >= 2, got {r_petals}")

    sets = _normalize_family(family)
    n = len(sets)
    if n < r_petals:
        return None

    # Enumerate all candidate cores from pairwise intersections (complete for r >= 2)
    candidate_cores = {sets[i] & sets[j] for i in range(n) for j in range(i + 1, n)}
    ordered_cores = sorted(
        candidate_cores,
        key=lambda c: (-len(c), _canonical_set_key(c)),
    )

    for core in ordered_cores:
        bucket = [s for s in sets if core.issubset(s)]
        if len(bucket) < r_petals:
            continue

        # Map tip elements to contiguous bit indices for O(1) arbitrary-precision mask checks
        elem_to_bit: Dict[object, int] = {}
        tip_masks: List[int] = []
        for s in bucket:
            mask = 0
            for elem in s - core:
                bit = elem_to_bit.get(elem)
                if bit is None:
                    bit = len(elem_to_bit)
                    elem_to_bit[elem] = bit
                mask |= 1 << bit
            tip_masks.append(mask)

        chosen_indices: List[int] = []
        bucket_len = len(bucket)

        def _backtrack(start_idx: int, used_mask: int) -> bool:
            needed = r_petals - len(chosen_indices)
            if needed == 0:
                return True
            if bucket_len - start_idx < needed:
                return False
            for idx in range(start_idx, bucket_len - needed + 1):
                tmask = tip_masks[idx]
                if (used_mask & tmask) == 0:
                    chosen_indices.append(idx)
                    if _backtrack(idx + 1, used_mask | tmask):
                        return True
                    chosen_indices.pop()
            return False

        if _backtrack(0, 0):
            return tuple(bucket[i] for i in chosen_indices)

    return None


def build_sunflower_free_transversal_family(k: int, r_petals: int) -> List[frozenset[int]]:
    """Construct the classical `(r - 1)^k` k-uniform family containing NO r-sunflower.

    Partitions `k * (r - 1)` elements into `k` disjoint blocks of size `r - 1` and takes
    all `(r - 1)^k` transversals picking one element per block. By the pigeonhole principle,
    any `r` transversals must share at least one coordinate in some block while disagreeing
    in that same block across other pairs, so no `r`-sunflower can exist.
    """
    if k < 1 or r_petals < 2:
        raise ValueError(f"Expected k >= 1 and r_petals >= 2, got k={k}, r={r_petals}")
    blocks = [
        [block_idx * (r_petals - 1) + offset for offset in range(r_petals - 1)]
        for block_idx in range(k)
    ]
    return [frozenset(choice) for choice in itertools.product(*blocks)]


def erdos_rado_bound(k: int, r: int) -> int:
    """Classical Erdos-Rado (1960) sunflower lemma bound: `k! * (r - 1)^k`.

    Any k-uniform family of size `> erdos_rado_bound(k, r)` is guaranteed to contain
    an `r`-petal sunflower.
    """
    if k < 1 or r < 2:
        raise ValueError(f"Expected k >= 1 and r >= 2, got k={k}, r={r}")
    return math.factorial(k) * ((r - 1) ** k)


def alwz_rao_bound(k: int, r: int, constant_c: float = 10.0) -> float:
    """Modern ALWZ (2019) / Rao (2020) sunflower bound form: `(C * r * log(k * r))^k`."""
    if k < 1 or r < 2:
        raise ValueError(f"Expected k >= 1 and r >= 2, got k={k}, r={r}")
    return (constant_c * r * math.log(max(k * r, 2))) ** k


def log_petal_exponential_bound(k: int, r: int, constant_c: float = 4.0) -> float:
    """DEPRECATED / INVALID FOR LARGE r: `(C * ln(r))^k` is NOT a valid sunflower upper bound.

    For `constant_c = 4.0` and all `r >= 11`, `4 * ln(r) < r - 1`, violating the `(r - 1)^k`
    transversal lower bound constructed in `build_sunflower_free_transversal_family`.
    Kept only for backwards test compatibility; use `conjectured_linear_petal_bound` (`(C * r)^k`)
    for the actual Erdős–Rado Sunflower Conjecture form.
    """
    if k < 1 or r < 2:
        raise ValueError(f"Expected k >= 1 and r >= 2, got k={k}, r={r}")
    return (constant_c * math.log(r)) ** k


def conjectured_linear_petal_bound(k: int, r: int, constant_c: float = 4.0) -> float:
    """Actual Erdős–Rado (1960) Sunflower Conjecture form: `(C * r)^k` (linear in `r`, always >= `(r-1)^k`)."""
    if k < 1 or r < 2:
        raise ValueError(f"Expected k >= 1 and r >= 2, got k={k}, r={r}")
    return (constant_c * r) ** k


def fixed_petal_exponential_bound(k: int, base_b: float) -> float:
    """Illustrative fixed-petal exponential form `B_r^k` (e.g., OpenAI Family 379's unreviewed Nov 24 claim).

    Note: `base_b` is a caller-supplied illustrative toy constant (e.g., `6.0` or `9.0`), NOT the
    ineffective / large constant from OpenAI's manuscript (`log B_r = O((log r)^4 (log log 2r)^(5/2))`).
    """
    if k < 1 or base_b <= 0.0:
        raise ValueError(f"Expected k >= 1 and base_b > 0, got k={k}, base_b={base_b}")
    return float(base_b) ** k


def compare_sunflower_bounds(
    ks: Sequence[int] = (2, 3, 4, 6, 8, 10),
    r: int = 3,
    c_log: float = 4.0,
    b_r_fixed: float = 6.0,
) -> List[Dict[str, object]]:
    """Compare classical factorial Erdos-Rado against ALWZ/Rao, `(C*r)^k`, and illustrative toy `B_r^k`.

    Warning: When `b_r_fixed = 3 * (r - 1)` (e.g., `6.0` for `r=3`, `9.0` for `r=4`), `(r - 1)^k`
    cancels identically in `erdos_rado / B_r^k = k! / 3^k`, so any crossover at `k = 6` is an
    artifact of the toy multiplier `3`, NOT a property of OpenAI's actual constant `B_r`.
    """
    rows: List[Dict[str, object]] = []
    for k in ks:
        er = erdos_rado_bound(k, r)
        alwz = alwz_rao_bound(k, r, constant_c=4.0)
        lin_r_exp = conjectured_linear_petal_bound(k, r, constant_c=c_log)
        log_r_exp = log_petal_exponential_bound(k, r, constant_c=c_log)
        fixed_exp = fixed_petal_exponential_bound(k, base_b=b_r_fixed)
        rows.append(
            {
                "k": k,
                "r": r,
                "lower_bound_transversal": (r - 1) ** k,
                "erdos_rado_k_fact": er,
                "alwz_rao_c4": round(alwz, 2),
                "conjectured_linear_r_exponential": round(lin_r_exp, 2),
                "log_r_exponential_invalid_large_r": round(log_r_exp, 2),
                "log_r_exponential": round(log_r_exp, 2),
                "illustrative_toy_B_r_exponential": round(fixed_exp, 2),
                "openai_B_r_exponential": round(fixed_exp, 2),
                "ratio_er_over_B_r": round(er / fixed_exp, 4),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 2. Small-Graph k-CLIQUE & Monotone Circuit / DNF Evaluator
# ---------------------------------------------------------------------------


def graph_edges(n_vertices: int) -> Tuple[Tuple[int, int], ...]:
    """Canonical lexicographic list of all `C(n, 2)` undirected edges on `{0, ..., n-1}`."""
    if n_vertices < 2:
        raise ValueError(f"n_vertices must be >= 2, got {n_vertices}")
    return tuple((u, v) for u in range(n_vertices) for v in range(u + 1, n_vertices))


def k_clique_edge_sets(n_vertices: int, k: int) -> Tuple[frozenset[int], ...]:
    """Return the exact `C(n, k)` minimal edge-index sets forming every k-clique on K_n."""
    if k < 2 or k > n_vertices:
        raise ValueError(f"Expected 2 <= k <= n_vertices, got k={k}, n={n_vertices}")
    edges = graph_edges(n_vertices)
    edge_to_idx = {e: idx for idx, e in enumerate(edges)}
    cliques: List[frozenset[int]] = []
    for verts in itertools.combinations(range(n_vertices), k):
        clique_edges = frozenset(
            edge_to_idx[(u, v)] for u, v in itertools.combinations(verts, 2)
        )
        cliques.append(clique_edges)
    return tuple(cliques)


def mask_to_assignment(mask: int, n_vars: int) -> Tuple[bool, ...]:
    """Decode an integer bitmask into a length-`n_vars` Boolean tuple."""
    return tuple(bool((mask >> i) & 1) for i in range(n_vars))


def assignment_to_mask(assignment: Sequence[bool]) -> int:
    """Encode a Boolean tuple into an integer bitmask."""
    mask = 0
    for i, val in enumerate(assignment):
        if val:
            mask |= 1 << i
    return mask


def eval_monotone_dnf(dnf: Sequence[frozenset[int]], assignment: Sequence[bool]) -> bool:
    """Evaluate a monotone DNF `OR_{S in dnf} AND_{i in S} x_i` on a Boolean assignment.

    Note: An empty clause `frozenset()` evaluates to `True` (empty AND = True);
    an empty DNF `()` evaluates to `False` (empty OR = False).
    """
    for clause in dnf:
        if all(assignment[var_idx] for var_idx in clause):
            return True
    return False


def has_k_clique(n_vertices: int, edge_assignment: Sequence[bool], k: int = 3) -> bool:
    """Decide `k-CLIQUE` directly via vertex combinations on an undirected graph on `n_vertices`."""
    edges = graph_edges(n_vertices)
    if len(edge_assignment) != len(edges):
        raise ValueError(f"Expected {len(edges)} edge bits, got {len(edge_assignment)}")
    adj = [[False] * n_vertices for _ in range(n_vertices)]
    for (u, v), present in zip(edges, edge_assignment):
        if present:
            adj[u][v] = True
            adj[v][u] = True
    for verts in itertools.combinations(range(n_vertices), k):
        if all(adj[u][v] for u, v in itertools.combinations(verts, 2)):
            return True
    return False


def clique_truth_table(n_vertices: int, k: int = 3) -> List[bool]:
    """Compute the exact truth table of `k-CLIQUE` across all `2^C(n,2)` graphs on `n_vertices`."""
    n_edges = n_vertices * (n_vertices - 1) // 2
    if n_edges > 15:
        raise ValueError(f"Truth table size 2^{n_edges} too large for exhaustive enumeration")
    cliques = k_clique_edge_sets(n_vertices, k)
    clique_masks = [sum(1 << idx for idx in c) for c in cliques]
    table: List[bool] = []
    for mask in range(1 << n_edges):
        table.append(any((mask & cm) == cm for cm in clique_masks))
    return table


@dataclass(frozen=True)
class MonotoneGate:
    """Single gate in a straight-line monotone Boolean circuit (NO NOT gates allowed).

    Supported `op` values:
      - `"INPUT"`: reads `assignment[var_index]`
      - `"CONST"`: outputs `bool(const_val)`
      - `"AND"`:   conjunction of referenced earlier gate indices `inputs`
      - `"OR"`:    disjunction of referenced earlier gate indices `inputs`
    """

    op: str
    inputs: Tuple[int, ...] = ()
    var_index: Optional[int] = None
    const_val: Optional[bool] = None


def eval_monotone(
    gates: Sequence[MonotoneGate],
    assignment: Sequence[bool],
    output_idx: int = -1,
) -> bool:
    """Evaluate a straight-line monotone Boolean circuit strictly enforcing zero `NOT` gates."""
    if not gates:
        raise ValueError("Circuit must contain at least one gate")
    values: List[bool] = []
    for idx, gate in enumerate(gates):
        op = gate.op.upper()
        if op == "INPUT":
            if gate.var_index is None or not (0 <= gate.var_index < len(assignment)):
                raise ValueError(f"Invalid INPUT var_index {gate.var_index} at gate {idx}")
            values.append(bool(assignment[gate.var_index]))
        elif op == "CONST":
            if gate.const_val is None:
                raise ValueError(f"CONST gate {idx} requires const_val")
            values.append(bool(gate.const_val))
        elif op in ("AND", "OR"):
            for inp in gate.inputs:
                if inp < 0 or inp >= idx:
                    raise ValueError(f"Gate {idx} references non-preceding gate {inp}")
            if op == "AND":
                values.append(all(values[i] for i in gate.inputs))
            else:
                values.append(any(values[i] for i in gate.inputs))
        else:
            raise ValueError(
                f"Gate {idx} uses forbidden non-monotone op {gate.op!r} in MonotoneGate circuit"
            )
    return values[output_idx]


def dnf_to_monotone_circuit(
    dnf: Sequence[frozenset[int]],
    n_vars: int,
) -> List[MonotoneGate]:
    """Compile a monotone DNF into a straight-line list of `MonotoneGate` objects."""
    gates: List[MonotoneGate] = [MonotoneGate(op="INPUT", var_index=i) for i in range(n_vars)]
    if not dnf:
        gates.append(MonotoneGate(op="CONST", const_val=False))
        return gates

    clause_gate_ids: List[int] = []
    for clause in dnf:
        if not clause:
            gates.append(MonotoneGate(op="CONST", const_val=True))
            clause_gate_ids.append(len(gates) - 1)
        else:
            sorted_vars = tuple(sorted(clause))
            if len(sorted_vars) == 1:
                clause_gate_ids.append(sorted_vars[0])
            else:
                gates.append(MonotoneGate(op="AND", inputs=sorted_vars))
                clause_gate_ids.append(len(gates) - 1)

    if len(clause_gate_ids) == 1:
        # Ensure output gate is the final gate
        if clause_gate_ids[0] != len(gates) - 1:
            gates.append(MonotoneGate(op="OR", inputs=(clause_gate_ids[0],)))
    else:
        gates.append(MonotoneGate(op="OR", inputs=tuple(clause_gate_ids)))
    return gates


def find_monotonicity_violation(
    fn: Callable[[Tuple[bool, ...]], bool],
    n_vars: int,
) -> Optional[Dict[str, object]]:
    """Exhaustively search all `n_vars * 2^(n_vars-1)` single-bit 0->1 flips for a violation.

    Returns `None` iff `fn` is 100% monotone (`f(G1) => f(G2)` whenever `G1 subset G2`).
    Otherwise returns a concrete witness dict with `g1_mask`, `g2_mask`, `added_edge_index`.
    """
    if n_vars < 1 or n_vars > 14:
        raise ValueError(f"Expected 1 <= n_vars <= 14 for exhaustive check, got {n_vars}")
    table = [bool(fn(mask_to_assignment(mask, n_vars))) for mask in range(1 << n_vars)]
    for mask in range(1 << n_vars):
        if not table[mask]:
            continue
        for bit in range(n_vars):
            if (mask & (1 << bit)) == 0:
                sup = mask | (1 << bit)
                if not table[sup]:
                    return {
                        "g1_mask": mask,
                        "g2_mask": sup,
                        "g1_edges": [i for i in range(n_vars) if (mask >> i) & 1],
                        "g2_edges": [i for i in range(n_vars) if (sup >> i) & 1],
                        "added_edge_index": bit,
                        "f_g1": True,
                        "f_g2": False,
                    }
    return None


def count_monotonicity_violations(
    fn: Callable[[Tuple[bool, ...]], bool],
    n_vars: int,
) -> Tuple[int, int]:
    """Return `(violation_count, total_single_edge_additions)` across all `2^n_vars` graphs."""
    table = [bool(fn(mask_to_assignment(mask, n_vars))) for mask in range(1 << n_vars)]
    violations = 0
    total_transitions = 0
    for mask in range(1 << n_vars):
        for bit in range(n_vars):
            if (mask & (1 << bit)) == 0:
                total_transitions += 1
                if table[mask] and not table[mask | (1 << bit)]:
                    violations += 1
    return violations, total_transitions


# ---------------------------------------------------------------------------
# 3. Razborov Sunflower Plucking Step & Bounded Error Measurement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PluckStepResult:
    """Outcome of a single Razborov sunflower plucking step on a monotone DNF."""

    plucked: bool
    petals: Tuple[frozenset[int], ...]
    core: Optional[frozenset[int]]
    before_dnf: Tuple[frozenset[int], ...]
    after_dnf: Tuple[frozenset[int], ...]
    absorbed_extra_clauses: int


def _minimize_monotone_dnf(clauses: Iterable[frozenset[int]]) -> Tuple[frozenset[int], ...]:
    """Remove duplicate and absorbed supersets (since `C OR (C AND T) == C`)."""
    ordered = sorted({frozenset(c) for c in clauses}, key=_canonical_set_key)
    minimal: List[frozenset[int]] = []
    for c in ordered:
        if not any(prev.issubset(c) for prev in minimal):
            minimal.append(c)
    return tuple(minimal)


def razborov_pluck_step(
    dnf: Sequence[frozenset[int]],
    r_petals: int,
) -> PluckStepResult:
    """Perform ONE Razborov sunflower plucking step on a monotone DNF.

    Finds an `r_petals`-sunflower `{S_1, ..., S_r}` with core `C`, replaces those `r`
    petals with their common core `C`, and absorbs any remaining clauses that are
    supersets of `C`.
    """
    before = _minimize_monotone_dnf(dnf)
    petals = find_sunflower(before, r_petals=r_petals)
    if petals is None:
        return PluckStepResult(
            plucked=False,
            petals=(),
            core=None,
            before_dnf=before,
            after_dnf=before,
            absorbed_extra_clauses=0,
        )

    core = sunflower_core(petals)
    assert core is not None
    petal_set = set(petals)
    remaining = [c for c in before if c not in petal_set]
    absorbed = sum(1 for c in remaining if core.issubset(c))
    after = _minimize_monotone_dnf([*remaining, core])
    return PluckStepResult(
        plucked=True,
        petals=petals,
        core=core,
        before_dnf=before,
        after_dnf=after,
        absorbed_extra_clauses=absorbed,
    )


def evaluate_plucking_error(
    original_dnf: Sequence[frozenset[int]],
    plucked_dnf: Sequence[frozenset[int]],
    n_vertices: int,
    sparse_max_edges: int = 2,
) -> Dict[str, object]:
    """Measure exact one-sided approximation error of a Razborov plucking step on K_n.

    Evaluates both DNFs across:
      1. All `2^C(n,2)` graphs (verifying `false_negatives == 0` identically!)
      2. Sparse graphs (`|E(G)| <= sparse_max_edges`)
      3. Complete bipartite 2-colorings (Razborov's triangle-free NO-instance distribution)
    """
    edges = graph_edges(n_vertices)
    n_edges = len(edges)
    orig_masks = [sum(1 << i for i in c) for c in original_dnf]
    plucked_masks = [sum(1 << i for i in c) for c in plucked_dnf]

    def _eval_mask(masks: List[int], gmask: int) -> bool:
        return any((gmask & cm) == cm for cm in masks)

    total_graphs = 1 << n_edges
    all_fn = 0
    all_fp = 0
    all_neg = 0

    sparse_total = 0
    sparse_fp = 0

    for gmask in range(total_graphs):
        orig_val = _eval_mask(orig_masks, gmask)
        plucked_val = _eval_mask(plucked_masks, gmask)
        if orig_val and not plucked_val:
            all_fn += 1
        if not orig_val:
            all_neg += 1
            if plucked_val:
                all_fp += 1
        if gmask.bit_count() <= sparse_max_edges:
            sparse_total += 1
            if (not orig_val) and plucked_val:
                sparse_fp += 1

    # Razborov's triangle-free NO-instance test distribution: all 2^n vertex 2-colorings
    bipartite_total = 1 << n_vertices
    bipartite_fp = 0
    for color_mask in range(bipartite_total):
        gmask = 0
        for e_idx, (u, v) in enumerate(edges):
            if ((color_mask >> u) & 1) != ((color_mask >> v) & 1):
                gmask |= 1 << e_idx
        orig_val = _eval_mask(orig_masks, gmask)
        plucked_val = _eval_mask(plucked_masks, gmask)
        if (not orig_val) and plucked_val:
            bipartite_fp += 1

    return {
        "n_vertices": n_vertices,
        "n_edges": n_edges,
        "total_graphs": total_graphs,
        "false_negatives": all_fn,
        "all_graphs_false_positives": all_fp,
        "all_graphs_no_instances": all_neg,
        "all_graphs_fp_rate_on_no": round(all_fp / max(all_neg, 1), 6),
        "sparse_max_edges": sparse_max_edges,
        "sparse_graphs_total": sparse_total,
        "sparse_graphs_false_positives": sparse_fp,
        "sparse_graphs_fp_rate": round(sparse_fp / max(sparse_total, 1), 6),
        "bipartite_2colorings_total": bipartite_total,
        "bipartite_2colorings_false_positives": bipartite_fp,
        "bipartite_2colorings_fp_rate": round(bipartite_fp / bipartite_total, 6),
    }


# ---------------------------------------------------------------------------
# 4. Non-Monotone Cancellation & Single-NOT Escape (Natural Proofs Barrier)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeneralGate:
    """Gate in a general Boolean circuit permitting `NOT` gates (non-monotone escape)."""

    op: str
    inputs: Tuple[int, ...] = ()
    var_index: Optional[int] = None
    const_val: Optional[bool] = None


def eval_general_circuit(
    gates: Sequence[GeneralGate],
    assignment: Sequence[bool],
    output_idx: int = -1,
) -> bool:
    """Evaluate a straight-line general Boolean circuit (`INPUT`, `CONST`, `AND`, `OR`, `NOT`)."""
    if not gates:
        raise ValueError("Circuit must contain at least one gate")
    values: List[bool] = []
    for idx, gate in enumerate(gates):
        op = gate.op.upper()
        if op == "INPUT":
            if gate.var_index is None or not (0 <= gate.var_index < len(assignment)):
                raise ValueError(f"Invalid INPUT var_index {gate.var_index} at gate {idx}")
            values.append(bool(assignment[gate.var_index]))
        elif op == "CONST":
            if gate.const_val is None:
                raise ValueError(f"CONST gate {idx} requires const_val")
            values.append(bool(gate.const_val))
        elif op == "NOT":
            if len(gate.inputs) != 1 or not (0 <= gate.inputs[0] < idx):
                raise ValueError(f"NOT gate {idx} requires exactly 1 preceding input")
            values.append(not values[gate.inputs[0]])
        elif op in ("AND", "OR"):
            for inp in gate.inputs:
                if inp < 0 or inp >= idx:
                    raise ValueError(f"Gate {idx} references non-preceding gate {inp}")
            if op == "AND":
                values.append(all(values[i] for i in gate.inputs))
            else:
                values.append(any(values[i] for i in gate.inputs))
        else:
            raise ValueError(f"Unknown gate op {gate.op!r} at gate {idx}")
    return values[output_idx]


def build_single_not_escape_circuit(n_vars: int = 6) -> List[GeneralGate]:
    """Explicit circuit with ONLY ONE `NOT` gate: `f(G) = (e0 AND e1) AND NOT(e2)`.

    Breaks monotonicity on `G1 = {e0, e1} subset G2 = {e0, e1, e2}` (`f(G1)=1, f(G2)=0`).
    """
    if n_vars < 3:
        raise ValueError("Requires at least 3 variables")
    gates: List[GeneralGate] = [GeneralGate(op="INPUT", var_index=i) for i in range(n_vars)]
    not_e2 = len(gates)
    gates.append(GeneralGate(op="NOT", inputs=(2,)))
    gates.append(GeneralGate(op="AND", inputs=(0, 1, not_e2)))
    return gates


def build_triangle_free_circuit(n_vertices: int = 4) -> List[GeneralGate]:
    """Non-monotone `TRIANGLE-FREE = NOT(3-CLIQUE)` circuit using a single output `NOT` gate."""
    n_edges = n_vertices * (n_vertices - 1) // 2
    monotone_gates = dnf_to_monotone_circuit(k_clique_edge_sets(n_vertices, 3), n_edges)
    general_gates = [
        GeneralGate(
            op=g.op, inputs=g.inputs, var_index=g.var_index, const_val=g.const_val
        )
        for g in monotone_gates
    ]
    general_gates.append(GeneralGate(op="NOT", inputs=(len(general_gates) - 1,)))
    return general_gates


def build_edge_parity_circuit(n_vars: int = 6) -> List[GeneralGate]:
    """Polynomial-size non-monotone XOR/parity circuit over all `n_vars` edges.

    Implements `a XOR b = (a OR b) AND NOT(a AND b)` iteratively (`4*(n_vars - 1)` gates).
    Demonstrates maximal non-monotone cancellation: 50% of all single-edge additions flip
    the circuit output from `1` to `0`!
    """
    if n_vars < 1:
        raise ValueError("n_vars must be >= 1")
    gates: List[GeneralGate] = [GeneralGate(op="INPUT", var_index=i) for i in range(n_vars)]
    acc = 0
    for i in range(1, n_vars):
        or_id = len(gates)
        gates.append(GeneralGate(op="OR", inputs=(acc, i)))
        and_id = len(gates)
        gates.append(GeneralGate(op="AND", inputs=(acc, i)))
        nand_id = len(gates)
        gates.append(GeneralGate(op="NOT", inputs=(and_id,)))
        xor_id = len(gates)
        gates.append(GeneralGate(op="AND", inputs=(or_id, nand_id)))
        acc = xor_id
    return gates


def exact_2_edges(assignment: Sequence[bool]) -> bool:
    """Non-monotone graph property: True iff the graph has EXACTLY 2 edges."""
    return sum(1 for x in assignment if x) == 2


# ---------------------------------------------------------------------------
# 5. Structured Track 2 Experiment Runner
# ---------------------------------------------------------------------------


def run_track2_experiments() -> Dict[str, object]:
    """Run all Track 2 Sunflower & Monotone Circuit vs. NOT-Gate Escape experiments.

    Returns a clean JSON-serializable summary dict with exact measured metrics.
    """
    # 1. Sunflower bounds comparison (Erdos-Rado vs. ALWZ/Rao vs. (C*log r)^k vs. B_r^k)
    bounds_r3 = compare_sunflower_bounds(ks=(2, 3, 4, 6, 8, 10), r=3, c_log=4.0, b_r_fixed=6.0)
    bounds_r4 = compare_sunflower_bounds(ks=(2, 3, 4, 6, 8, 10), r=4, c_log=4.0, b_r_fixed=9.0)

    # 2. Deterministic sunflower extractor tests
    k5_triangles = k_clique_edge_sets(5, 3)  # C(5,3) = 10 triangles
    k6_triangles = k_clique_edge_sets(6, 3)  # C(6,3) = 20 triangles
    sf_k5_r3 = find_sunflower(k5_triangles, r_petals=3)
    sf_k6_r4 = find_sunflower(k6_triangles, r_petals=4)
    adv_free = build_sunflower_free_transversal_family(k=3, r_petals=3)  # 2^3 = 8 sets
    sf_adv = find_sunflower(adv_free, r_petals=3)

    # 3. Small-graph 3-CLIQUE truth tables & monotone circuit verification (K4 & K5)
    clique_checks: Dict[str, Dict[str, object]] = {}
    for n_v in (4, 5):
        n_e = n_v * (n_v - 1) // 2
        triangles = k_clique_edge_sets(n_v, 3)
        tt = clique_truth_table(n_v, 3)
        circuit = dnf_to_monotone_circuit(triangles, n_e)
        circuit_parity = all(
            eval_monotone(circuit, mask_to_assignment(m, n_e)) == tt[m]
            for m in range(1 << n_e)
        )
        violation = find_monotonicity_violation(
            lambda x, c=circuit: eval_monotone(c, x), n_e
        )
        clique_checks[f"K_{n_v}"] = {
            "n_vertices": n_v,
            "n_edges": n_e,
            "total_graphs": 1 << n_e,
            "yes_instances": sum(tt),
            "no_instances": len(tt) - sum(tt),
            "exact_monotone_dnf_clauses": len(triangles),
            "binom_n_3": math.comb(n_v, 3),
            "monotone_circuit_gates": len(circuit),
            "circuit_truth_table_parity": circuit_parity,
            "monotonicity_violation": violation,
        }

    # 4. Razborov sunflower plucking on K4 (r=2) and K5 (r=3)
    pluck_k4 = razborov_pluck_step(k_clique_edge_sets(4, 3), r_petals=2)
    pluck_k4_err = evaluate_plucking_error(
        pluck_k4.before_dnf, pluck_k4.after_dnf, n_vertices=4, sparse_max_edges=2
    )
    pluck_k5 = razborov_pluck_step(k_clique_edge_sets(5, 3), r_petals=3)
    pluck_k5_err = evaluate_plucking_error(
        pluck_k5.before_dnf, pluck_k5.after_dnf, n_vertices=5, sparse_max_edges=2
    )

    # 5. Non-monotone cancellation / NOT-gate escape on K4 (6 edge variables)
    n_e_k4 = 6
    single_not_c = build_single_not_escape_circuit(n_e_k4)
    tri_free_c = build_triangle_free_circuit(4)
    parity_c = build_edge_parity_circuit(n_e_k4)

    escape_cases = [
        ("single_not_gadget", lambda x: eval_general_circuit(single_not_c, x), len(single_not_c), 1),
        ("triangle_free_K4", lambda x: eval_general_circuit(tri_free_c, x), len(tri_free_c), 1),
        ("exact_2_edges_K4", exact_2_edges, None, None),
        (
            "edge_parity_XOR_K4",
            lambda x: eval_general_circuit(parity_c, x),
            len(parity_c),
            sum(1 for g in parity_c if g.op == "NOT"),
        ),
    ]
    escape_summary: Dict[str, Dict[str, object]] = {}
    for name, fn, gate_cnt, not_cnt in escape_cases:
        witness = find_monotonicity_violation(fn, n_e_k4)
        viol_cnt, total_trans = count_monotonicity_violations(fn, n_e_k4)
        escape_summary[name] = {
            "total_gates": gate_cnt,
            "not_gates": not_cnt,
            "monotonicity_violations": viol_cnt,
            "total_0_to_1_transitions": total_trans,
            "violation_fraction": round(viol_cnt / total_trans, 6),
            "concrete_witness": witness,
        }

    return {
        "track": "track2_sunflower_monotone",
        "sunflower_bounds_comparison": {
            "r_3": bounds_r3,
            "r_4": bounds_r4,
        },
        "sunflower_extraction": {
            "K5_triangles_r3_found": sf_k5_r3 is not None,
            "K5_triangles_r3_core": sorted(sunflower_core(sf_k5_r3)) if sf_k5_r3 else None,
            "K5_triangles_r3_petals": [sorted(p) for p in sf_k5_r3] if sf_k5_r3 else None,
            "K6_triangles_r4_found": sf_k6_r4 is not None,
            "K6_triangles_r4_core": sorted(sunflower_core(sf_k6_r4)) if sf_k6_r4 else None,
            "adversarial_transversal_k3_r3_size": len(adv_free),
            "adversarial_transversal_r3_found": sf_adv is not None,
        },
        "clique_monotone_verification": clique_checks,
        "razborov_plucking": {
            "K4_r2": {
                "plucked": pluck_k4.plucked,
                "before_clauses": len(pluck_k4.before_dnf),
                "after_clauses": len(pluck_k4.after_dnf),
                "core_edges": sorted(pluck_k4.core) if pluck_k4.core is not None else None,
                "core_size": len(pluck_k4.core) if pluck_k4.core is not None else None,
                "error_metrics": pluck_k4_err,
            },
            "K5_r3": {
                "plucked": pluck_k5.plucked,
                "before_clauses": len(pluck_k5.before_dnf),
                "after_clauses": len(pluck_k5.after_dnf),
                "core_edges": sorted(pluck_k5.core) if pluck_k5.core is not None else None,
                "core_size": len(pluck_k5.core) if pluck_k5.core is not None else None,
                "error_metrics": pluck_k5_err,
            },
        },
        "not_gate_escape": escape_summary,
    }
