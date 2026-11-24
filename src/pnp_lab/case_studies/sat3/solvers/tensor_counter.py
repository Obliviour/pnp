"""Milestone 3 (CS-04): Exact #3-SAT Model Counter via Tensor-Network Contraction.

Visual Mental Model ("Contracting Local Cubes Instead of a Giant 2^n Spreadsheet"):
- All-Lines Matmul allocates a giant B_(2n x 2^n) matrix all at once (OOM past n=20).
- Tensor-Network Contraction turns each clause into a tiny 2x2x2 truth-table cube
  (seven 1s and one 0 at the forbidden switch setting), then eliminates variables one by
  one in greedy min-fill / min-degree order: multiply all cubes touching variable x_v and
  immediately sum out axis x_v!
- Peak memory scales as O(2^treewidth) instead of O(2^n), letting structured formulas
  with n >= 30 be counted *exactly* in < 1 MB RAM instead of ~512 GB.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from pnp_lab.core.types import CNF


@dataclass
class TensorCountStats:
    exact_count: int
    peak_rank: int       # maximum number of open legs on any intermediate tensor (induced width)
    peak_mem_mb: float   # peak tensor memory footprint in MB
    contractions: int    # number of variable-elimination contraction steps

    def to_dict(self) -> Dict[str, object]:
        return {
            "exact_count": self.exact_count,
            "peak_rank": self.peak_rank,
            "peak_mem_mb": round(self.peak_mem_mb, 4),
            "contractions": self.contractions,
        }


def _clause_to_tensor(clause: Tuple[int, ...], dtype) -> Tuple[Tuple[int, ...], np.ndarray]:
    """Convert a clause into a local Boolean tensor over its distinct sorted variables.

    Axis value 0 = variable False, 1 = variable True.
    Returns (sorted_var_tuple, tensor_array). If clause is a tautology, returns ((), array(1)).
    If clause is empty, returns ((), array(0)).
    """
    if len(clause) == 0:
        return (), np.array(0, dtype=dtype)

    lit_polarities: Dict[int, Set[bool]] = {}
    for lit in clause:
        v = abs(lit)
        lit_polarities.setdefault(v, set()).add(lit > 0)

    # Tautology (contains both +x and -x) -> always satisfied (factor 1)
    for pols in lit_polarities.values():
        if len(pols) == 2:
            return (), np.array(1, dtype=dtype)

    vars_sorted = tuple(sorted(lit_polarities.keys()))
    k = len(vars_sorted)
    tensor = np.ones((2,) * k, dtype=dtype)

    # The single forbidden configuration makes every literal in the clause False
    forbidden_idx = tuple(0 if next(iter(lit_polarities[v])) else 1 for v in vars_sorted)
    tensor[forbidden_idx] = 0
    return vars_sorted, tensor


def _multiply_tensors(
    t1_vars: Tuple[int, ...],
    t1: np.ndarray,
    t2_vars: Tuple[int, ...],
    t2: np.ndarray,
) -> Tuple[Tuple[int, ...], np.ndarray]:
    """Multiply two tensors with arbitrary overlapping variable axes using broadcasting."""
    if not t1_vars:
        return t2_vars, t2 * t1
    if not t2_vars:
        return t1_vars, t1 * t2

    union_vars = tuple(sorted(set(t1_vars) | set(t2_vars)))
    var_to_pos = {v: i for i, v in enumerate(union_vars)}
    ndim = len(union_vars)

    # Reshape t1 into aligned broadcast shape
    # Note: both t1_vars and t2_vars are already sorted, so relative axis order is preserved!
    shape1 = [1] * ndim
    for v in t1_vars:
        shape1[var_to_pos[v]] = 2
    shape2 = [1] * ndim
    for v in t2_vars:
        shape2[var_to_pos[v]] = 2

    out = t1.reshape(shape1) * t2.reshape(shape2)
    return union_vars, out


def count_tensor_network(
    clauses: CNF,
    n_vars: int,
    max_rank: int = 24,
) -> Tuple[int, Dict[str, object]]:
    """Compute the EXACT number of satisfying assignments (#k-SAT) via tensor contraction.

    Args:
        clauses: CNF formula over variables 1..n_vars.
        n_vars: Total number of Boolean variables.
        max_rank: Safety ceiling on intermediate tensor rank (2^24 * 8 bytes = 128 MB)
                  to prevent accidental OOM on dense high-treewidth formulas.

    Returns:
        (exact_solution_count, telemetry_stats_dict)
    """
    # Use int64 up to n=60 (2^60 < 2^63-1), Python object ints for larger n to avoid overflow
    dtype = np.int64 if n_vars <= 60 else object

    # 1. Build local clause tensors and immediately merge identical-scope clauses
    scope_map: Dict[Tuple[int, ...], np.ndarray] = {}
    scalar_factor = 1
    active_vars: Set[int] = set()

    for clause in clauses:
        vtuple, arr = _clause_to_tensor(clause, dtype)
        if not vtuple:
            if int(arr) == 0:
                return 0, TensorCountStats(0, 0, 0.0, 0).to_dict()
            continue
        active_vars.update(vtuple)
        if vtuple in scope_map:
            scope_map[vtuple] = scope_map[vtuple] * arr
            if not np.any(scope_map[vtuple]):
                return 0, TensorCountStats(0, 0, 0.0, 0).to_dict()
        else:
            scope_map[vtuple] = arr

    # Variables that never appear in any clause simply double the count each
    free_vars = n_vars - len(active_vars)
    tensors: List[Tuple[Tuple[int, ...], np.ndarray]] = list(scope_map.items())

    peak_rank = max((len(vs) for vs, _ in tensors), default=0)
    peak_bytes = sum(arr.nbytes for _, arr in tensors)
    contractions = 0

    # 2. Variable elimination loop using greedy min-union-rank ordering
    remaining_vars: Set[int] = set(active_vars)
    while remaining_vars:
        # Pick variable whose bucket union has the smallest rank (minimizes peak tensor size)
        best_var = -1
        best_union_size = 10**9
        best_bucket_len = 10**9
        for v in remaining_vars:
            union_set: Set[int] = set()
            bucket_cnt = 0
            for vs, _ in tensors:
                if v in vs:
                    union_set.update(vs)
                    bucket_cnt += 1
            usz = len(union_set)
            if (usz, bucket_cnt, v) < (best_union_size, best_bucket_len, best_var):
                best_union_size = usz
                best_bucket_len = bucket_cnt
                best_var = v

        if best_union_size > max_rank:
            raise MemoryError(
                f"Contraction rank {best_union_size} exceeds safety cap max_rank={max_rank} "
                f"(would require ~{(1 << best_union_size) * 8 / (1024 ** 2):.1f} MB)."
            )

        # Partition tensors into those touching best_var (bucket) vs. untouched
        bucket: List[Tuple[Tuple[int, ...], np.ndarray]] = []
        next_tensors: List[Tuple[Tuple[int, ...], np.ndarray]] = []
        for item in tensors:
            if best_var in item[0]:
                bucket.append(item)
            else:
                next_tensors.append(item)

        # Sort bucket smallest-first before multiplying
        bucket.sort(key=lambda x: len(x[0]))
        cur_vars, cur_arr = bucket[0]
        for nxt_vars, nxt_arr in bucket[1:]:
            cur_vars, cur_arr = _multiply_tensors(cur_vars, cur_arr, nxt_vars, nxt_arr)
            if len(cur_vars) > peak_rank:
                peak_rank = len(cur_vars)
            cur_bytes = cur_arr.nbytes + sum(a.nbytes for _, a in next_tensors)
            if cur_bytes > peak_bytes:
                peak_bytes = cur_bytes

        # Sum out best_var (contract its index leg)
        elim_axis = cur_vars.index(best_var)
        reduced_arr = cur_arr.sum(axis=elim_axis)
        reduced_vars = cur_vars[:elim_axis] + cur_vars[elim_axis + 1 :]
        contractions += 1
        remaining_vars.remove(best_var)

        if not reduced_vars:
            val = int(reduced_arr)
            if val == 0:
                return 0, TensorCountStats(
                    0, peak_rank, peak_bytes / (1024 ** 2), contractions
                ).to_dict()
            scalar_factor *= val
        else:
            if not np.any(reduced_arr):
                return 0, TensorCountStats(
                    0, peak_rank, peak_bytes / (1024 ** 2), contractions
                ).to_dict()
            next_tensors.append((reduced_vars, reduced_arr))

        tensors = next_tensors

    # Multiply any remaining scalars and unconstrained variable factor 2^free_vars
    total = scalar_factor
    for _, arr in tensors:
        total *= int(arr)
    total *= 1 << free_vars

    stats = TensorCountStats(
        exact_count=int(total),
        peak_rank=peak_rank,
        peak_mem_mb=peak_bytes / (1024 ** 2),
        contractions=contractions,
    )
    return int(total), stats.to_dict()
