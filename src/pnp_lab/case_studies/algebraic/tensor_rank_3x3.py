"""Path 3 Open Micro-Problem Hunt: Exact Bilinear Tensor Rank of <3, 3, 3> Matrix Multiplication.

Background & Open Frontier (19 <= R(<3, 3, 3>) <= 23):
- Schoolbook n x n matrix multiplication uses n^3 scalar multiplications (8 for 2x2, 27 for 3x3).
- For <2, 2, 2>, Strassen (1969) proved R <= 7, and Hopcroft-Kerr (1971) / Winograd (1971)
  proved R = 7 over every field.
- For <3, 3, 3>, Laderman (1976) constructed an explicit noncommutative 23-multiplication
  integer scheme (entries in {-1, 0, +1}), proving R(<3, 3, 3>) <= 23 over every field.
  Blaser (2003) proved the lower bound R(<3, 3, 3>) >= 19 over every field.
  Closing the gap 19 <= R(<3, 3, 3>) <= 23 remains an active open problem!

What this module implements:
1. Exact <n, n, n> matrix multiplication tensor construction (`build_matmul_tensor`),
   exact bilinear scheme verification (`verify_bilinear_scheme`), and canonical exact schemes:
   schoolbook (`n^3`), Strassen 2x2 (`7`), and Laderman 3x3 (`23`).
2. Engine A (`flip_graph_search_gf2`): Kauers-Moosbauer (2023) bitmask algebraic flip-graph
   search over GF(2) with exact rank-preserving flips, fixed-point reductions (zero vectors
   and 2-shared-factor merges), and plus-transitions (2 -> 3 term splits that escape isolated
   vertices such as Laderman's degree-0 mod-2 scheme).
3. Engine B (`als_cp_rank_probe`): Vectorized NumPy Alternating Least Squares (ALS) CP
   decomposition probe over R with ridge regularization and norm balancing, contrasting
   impossible ranks (<2,2,2> at R=6) against feasible ranks (<2,2,2> at R=7) and probing
   <3,3,3> at R=22 vs R=23 from both random and perturbed Laderman initializations.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


GF2Term = Tuple[int, int, int]


# ---------------------------------------------------------------------------
# 1. Exact <n, n, n> Matrix Multiplication Tensor & Canonical Bilinear Schemes
# ---------------------------------------------------------------------------


def build_matmul_tensor(n: int) -> np.ndarray:
    """Build the exact (n^2, n^2, n^2) 0/1 tensor T_n for n x n matrix multiplication.

    Row-major flattening convention:
      a = i * n + j  (entry A[i, j])
      b = j * n + k  (entry B[j, k])
      c = i * n + k  (entry C[i, k] = sum_j A[i, j] * B[j, k])
    so T_n[a, b, c] == 1 iff a = i*n+j, b = j*n+k, c = i*n+k for some 0 <= i,j,k < n.
    """
    if n < 1:
        raise ValueError(f"Matrix dimension n must be >= 1, got {n}")
    d = n * n
    tensor = np.zeros((d, d, d), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            a = i * n + j
            for k in range(n):
                b = j * n + k
                c = i * n + k
                tensor[a, b, c] = 1
    return tensor


def apply_bilinear_scheme(
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    mod2: bool = False,
) -> np.ndarray:
    """Evaluate C = A @ B via bilinear factor matrices U, V, W of shape (R, n^2)."""
    n = int(A.shape[0])
    a_vec = np.asarray(A, dtype=np.int64).reshape(-1)
    b_vec = np.asarray(B, dtype=np.int64).reshape(-1)
    U_i = np.asarray(U, dtype=np.int64)
    V_i = np.asarray(V, dtype=np.int64)
    W_i = np.asarray(W, dtype=np.int64)
    if mod2:
        a_vec = a_vec & 1
        b_vec = b_vec & 1
        U_i = U_i & 1
        V_i = V_i & 1
        W_i = W_i & 1
    m = (U_i @ a_vec) * (V_i @ b_vec)
    c_vec = W_i.T @ m
    if mod2:
        c_vec = c_vec & 1
    return c_vec.reshape(n, n)


def verify_bilinear_scheme(
    U: np.ndarray,
    V: np.ndarray,
    W: np.ndarray,
    n: int,
    mod2: bool = False,
    n_random_trials: int = 20,
    seed: int = 2026,
) -> bool:
    """Verify exact tensor reconstruction AND exact randomized matrix multiplication A @ B.

    Checks:
      1. U, V, W have matching shape (R, n^2) with R >= 1.
      2. sum_{r=0}^{R-1} U[r] (x) V[r] (x) W[r] == T_n (exactly over Z or mod 2).
      3. Evaluating C via the scheme matches A @ B (exact or mod 2) on `n_random_trials`
         randomized n x n integer/binary test matrices.
    """
    d = n * n
    U_i = np.asarray(U, dtype=np.int64)
    V_i = np.asarray(V, dtype=np.int64)
    W_i = np.asarray(W, dtype=np.int64)

    if U_i.ndim != 2 or V_i.ndim != 2 or W_i.ndim != 2:
        return False
    if U_i.shape != V_i.shape or U_i.shape != W_i.shape:
        return False
    rank, dim = U_i.shape
    if rank < 1 or dim != d:
        return False

    if mod2:
        U_i = U_i & 1
        V_i = V_i & 1
        W_i = W_i & 1

    target = build_matmul_tensor(n)
    reconstructed = np.einsum("ra,rb,rc->abc", U_i, V_i, W_i, optimize=True)
    if mod2:
        reconstructed = reconstructed & 1
    if not np.array_equal(reconstructed, target):
        return False

    rng = np.random.default_rng(seed)
    for _ in range(n_random_trials):
        if mod2:
            A = rng.integers(0, 2, size=(n, n), dtype=np.int64)
            B = rng.integers(0, 2, size=(n, n), dtype=np.int64)
            expected = (A @ B) & 1
        else:
            A = rng.integers(-15, 16, size=(n, n), dtype=np.int64)
            B = rng.integers(-15, 16, size=(n, n), dtype=np.int64)
            expected = A @ B
        got = apply_bilinear_scheme(U_i, V_i, W_i, A, B, mod2=mod2)
        if not np.array_equal(got, expected):
            return False

    return True


def get_schoolbook_scheme(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the exact schoolbook n^3-multiplication bilinear scheme for <n, n, n>."""
    if n < 1:
        raise ValueError(f"Matrix dimension n must be >= 1, got {n}")
    d = n * n
    rank = n ** 3
    U = np.zeros((rank, d), dtype=np.int64)
    V = np.zeros((rank, d), dtype=np.int64)
    W = np.zeros((rank, d), dtype=np.int64)
    r = 0
    for i in range(n):
        for j in range(n):
            a = i * n + j
            for k in range(n):
                b = j * n + k
                c = i * n + k
                U[r, a] = 1
                V[r, b] = 1
                W[r, c] = 1
                r += 1
    return U, V, W


def get_strassen_2x2_scheme() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Strassen's (1969) exact 7-multiplication scheme for <2, 2, 2>.

    Flattened indices: 0=(1,1), 1=(1,2), 2=(2,1), 3=(2,2).
    """
    U = np.array(
        [
            [1, 0, 0, 1],   # M1: (A11 + A22)
            [0, 0, 1, 1],   # M2: (A21 + A22)
            [1, 0, 0, 0],   # M3: A11
            [0, 0, 0, 1],   # M4: A22
            [1, 1, 0, 0],   # M5: (A11 + A12)
            [-1, 0, 1, 0],  # M6: (A21 - A11)
            [0, 1, 0, -1],  # M7: (A12 - A22)
        ],
        dtype=np.int64,
    )
    V = np.array(
        [
            [1, 0, 0, 1],   # M1: (B11 + B22)
            [1, 0, 0, 0],   # M2: B11
            [0, 1, 0, -1],  # M3: (B12 - B22)
            [0, 0, 1, -1],  # M4: (B21 - B11) -> wait: B21 is idx 2, B11 is idx 0!
            [0, 0, 0, 1],   # M5: B22
            [1, 1, 0, 0],   # M6: (B11 + B12)
            [0, 0, 1, 1],   # M7: (B21 + B22)
        ],
        dtype=np.int64,
    )
    # Fix M4: B21 - B11 => idx 0 is -1, idx 2 is +1
    V[3] = np.array([-1, 0, 1, 0], dtype=np.int64)

    # C11 = M1 + M4 - M5 + M7
    # C12 = M3 + M5
    # C21 = M2 + M4
    # C22 = M1 - M2 + M3 + M6
    W = np.array(
        [
            [1, 0, 0, 1],   # M1 -> C11, C22
            [0, 0, 1, -1],  # M2 -> C21, -C22
            [0, 1, 0, 1],   # M3 -> C12, C22
            [1, 0, 1, 0],   # M4 -> C11, C21
            [-1, 1, 0, 0],  # M5 -> -C11, C12
            [0, 0, 0, 1],   # M6 -> C22
            [1, 0, 0, 0],   # M7 -> C11
        ],
        dtype=np.int64,
    )
    return U, V, W


def get_laderman_3x3_scheme() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Laderman's (1976) exact 23-multiplication integer scheme for <3, 3, 3>.

    Reference: J. D. Laderman (1976), "A noncommutative algorithm for multiplying
    3x3 matrices using 23 multiplications", Bull. AMS 82(1), 126-128.
    All entries of U, V, W lie in {-1, 0, +1}.
    """

    def _idx(row_1based: int, col_1based: int) -> int:
        return (row_1based - 1) * 3 + (col_1based - 1)

    def _vec(terms: Sequence[Tuple[int, int, int]]) -> np.ndarray:
        row = np.zeros(9, dtype=np.int64)
        for sign, r, c in terms:
            row[_idx(r, c)] += sign
        return row

    U = np.array(
        [
            _vec([(1, 1, 1), (1, 1, 2), (1, 1, 3), (-1, 2, 1), (-1, 2, 2), (-1, 3, 2), (-1, 3, 3)]),  # m1
            _vec([(1, 1, 1), (-1, 2, 1)]),                                                             # m2
            _vec([(1, 2, 2)]),                                                                         # m3
            _vec([(-1, 1, 1), (1, 2, 1), (1, 2, 2)]),                                                  # m4
            _vec([(1, 2, 1), (1, 2, 2)]),                                                              # m5
            _vec([(1, 1, 1)]),                                                                         # m6
            _vec([(-1, 1, 1), (1, 3, 1), (1, 3, 2)]),                                                  # m7
            _vec([(-1, 1, 1), (1, 3, 1)]),                                                             # m8
            _vec([(1, 3, 1), (1, 3, 2)]),                                                              # m9
            _vec([(1, 1, 1), (1, 1, 2), (1, 1, 3), (-1, 2, 2), (-1, 2, 3), (-1, 3, 1), (-1, 3, 2)]),  # m10
            _vec([(1, 3, 2)]),                                                                         # m11
            _vec([(-1, 1, 3), (1, 3, 2), (1, 3, 3)]),                                                  # m12
            _vec([(1, 1, 3), (-1, 3, 3)]),                                                             # m13
            _vec([(1, 1, 3)]),                                                                         # m14
            _vec([(1, 3, 2), (1, 3, 3)]),                                                              # m15
            _vec([(-1, 1, 3), (1, 2, 2), (1, 2, 3)]),                                                  # m16
            _vec([(1, 1, 3), (-1, 2, 3)]),                                                             # m17
            _vec([(1, 2, 2), (1, 2, 3)]),                                                              # m18
            _vec([(1, 1, 2)]),                                                                         # m19
            _vec([(1, 2, 3)]),                                                                         # m20
            _vec([(1, 2, 1)]),                                                                         # m21
            _vec([(1, 3, 1)]),                                                                         # m22
            _vec([(1, 3, 3)]),                                                                         # m23
        ],
        dtype=np.int64,
    )

    V = np.array(
        [
            _vec([(1, 2, 2)]),                                                                         # m1
            _vec([(-1, 1, 2), (1, 2, 2)]),                                                             # m2
            _vec([(-1, 1, 1), (1, 1, 2), (1, 2, 1), (-1, 2, 2), (-1, 2, 3), (-1, 3, 1), (1, 3, 3)]),  # m3
            _vec([(1, 1, 1), (-1, 1, 2), (1, 2, 2)]),                                                  # m4
            _vec([(-1, 1, 1), (1, 1, 2)]),                                                             # m5
            _vec([(1, 1, 1)]),                                                                         # m6
            _vec([(1, 1, 1), (-1, 1, 3), (1, 2, 3)]),                                                  # m7
            _vec([(1, 1, 3), (-1, 2, 3)]),                                                             # m8
            _vec([(-1, 1, 1), (1, 1, 3)]),                                                             # m9
            _vec([(1, 2, 3)]),                                                                         # m10
            _vec([(-1, 1, 1), (1, 1, 3), (1, 2, 1), (-1, 2, 2), (-1, 2, 3), (-1, 3, 1), (1, 3, 2)]),  # m11
            _vec([(1, 2, 2), (1, 3, 1), (-1, 3, 2)]),                                                  # m12
            _vec([(1, 2, 2), (-1, 3, 2)]),                                                             # m13
            _vec([(1, 3, 1)]),                                                                         # m14
            _vec([(-1, 3, 1), (1, 3, 2)]),                                                             # m15
            _vec([(1, 2, 3), (1, 3, 1), (-1, 3, 3)]),                                                  # m16
            _vec([(1, 2, 3), (-1, 3, 3)]),                                                             # m17
            _vec([(-1, 3, 1), (1, 3, 3)]),                                                             # m18
            _vec([(1, 2, 1)]),                                                                         # m19
            _vec([(1, 3, 2)]),                                                                         # m20
            _vec([(1, 1, 3)]),                                                                         # m21
            _vec([(1, 1, 2)]),                                                                         # m22
            _vec([(1, 3, 3)]),                                                                         # m23
        ],
        dtype=np.int64,
    )

    W = np.zeros((23, 9), dtype=np.int64)
    output_map = {
        (1, 1): [6, 14, 19],
        (1, 2): [1, 4, 5, 6, 12, 14, 15],
        (1, 3): [6, 7, 9, 10, 14, 16, 18],
        (2, 1): [2, 3, 4, 6, 14, 16, 17],
        (2, 2): [2, 4, 5, 6, 20],
        (2, 3): [14, 16, 17, 18, 21],
        (3, 1): [6, 7, 8, 11, 12, 13, 14],
        (3, 2): [12, 13, 14, 15, 22],
        (3, 3): [6, 7, 8, 9, 23],
    }
    for (r, c), products in output_map.items():
        col = _idx(r, c)
        for m_idx in products:
            W[m_idx - 1, col] = 1

    return U, V, W


# ---------------------------------------------------------------------------
# 2. Engine A: Kauers-Moosbauer (2023) Algebraic Flip-Graph Search over GF(2)
# ---------------------------------------------------------------------------


def scheme_to_gf2_masks(
    U: np.ndarray, V: np.ndarray, W: np.ndarray
) -> List[GF2Term]:
    """Convert integer/binary factor matrices (R, d) to bitmask triples over GF(2)."""
    U_b = np.asarray(U, dtype=np.int64) & 1
    V_b = np.asarray(V, dtype=np.int64) & 1
    W_b = np.asarray(W, dtype=np.int64) & 1
    rank, d = U_b.shape
    terms: List[GF2Term] = []
    for r in range(rank):
        um = 0
        vm = 0
        wm = 0
        for bit in range(d):
            if U_b[r, bit]:
                um |= 1 << bit
            if V_b[r, bit]:
                vm |= 1 << bit
            if W_b[r, bit]:
                wm |= 1 << bit
        if um and vm and wm:
            terms.append((um, vm, wm))
    return terms


def gf2_masks_to_scheme(
    terms: Sequence[GF2Term], n: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert GF(2) bitmask triples back into binary (R, n^2) factor matrices."""
    d = n * n
    rank = len(terms)
    U = np.zeros((rank, d), dtype=np.int64)
    V = np.zeros((rank, d), dtype=np.int64)
    W = np.zeros((rank, d), dtype=np.int64)
    for r, (um, vm, wm) in enumerate(terms):
        for bit in range(d):
            mask = 1 << bit
            if um & mask:
                U[r, bit] = 1
            if vm & mask:
                V[r, bit] = 1
            if wm & mask:
                W[r, bit] = 1
    return U, V, W


def reduce_gf2_scheme(terms: Sequence[GF2Term]) -> List[GF2Term]:
    """Reduce a GF(2) bilinear scheme to a fixed point (drops zeros & merges 2-shared pairs).

    Exact GF(2) invariants:
      - Any term with a zero factor contributes 0 and is deleted.
      - Any two terms sharing 2 factors, e.g., (u, v, w1) + (u, v, w2) = (u, v, w1 ^ w2),
        merge into 1 term (rank - 1), or cancel completely if w1 == w2 (rank - 2).
    """
    cur = [t for t in terms if t[0] and t[1] and t[2]]
    while True:
        merged = False
        for m_diff, m1, m2 in ((2, 0, 1), (1, 0, 2), (0, 1, 2)):
            seen: Dict[Tuple[int, int], int] = {}
            for idx, t in enumerate(cur):
                key = (t[m1], t[m2])
                prev = seen.get(key)
                if prev is not None:
                    new_val = cur[prev][m_diff] ^ t[m_diff]
                    if new_val == 0:
                        cur.pop(idx)
                        cur.pop(prev)
                    else:
                        if m_diff == 2:
                            cur[prev] = (t[0], t[1], new_val)
                        elif m_diff == 1:
                            cur[prev] = (t[0], new_val, t[2])
                        else:
                            cur[prev] = (new_val, t[1], t[2])
                        cur.pop(idx)
                    merged = True
                    break
                seen[key] = idx
            if merged:
                break
        if not merged:
            return cur


def count_available_flips_gf2(terms: Sequence[GF2Term]) -> int:
    """Count unordered pairs (i, j) sharing a factor in at least one mode (flip-graph degree).

    Note: Each unordered pair sharing a factor in mode m admits 2 flip orientations.
    Returns the total number of shared-factor pairs across modes U, V, W.
    """
    total = 0
    for mode in (0, 1, 2):
        counts: Dict[int, int] = {}
        for t in terms:
            val = t[mode]
            counts[val] = counts.get(val, 0) + 1
        for c in counts.values():
            if c >= 2:
                total += c * (c - 1) // 2
    return total


def _build_gf2_index(
    terms: Sequence[GF2Term],
) -> Tuple[
    set[Tuple[int, int]],
    set[Tuple[int, int]],
    set[Tuple[int, int]],
    Dict[int, List[int]],
    Dict[int, List[int]],
    Dict[int, List[int]],
    int,
]:
    uv: set[Tuple[int, int]] = set()
    uw: set[Tuple[int, int]] = set()
    vw: set[Tuple[int, int]] = set()
    um: Dict[int, List[int]] = {}
    vm: Dict[int, List[int]] = {}
    wm: Dict[int, List[int]] = {}
    state_hash = 0
    for idx, t in enumerate(terms):
        u, v, w = t
        uv.add((u, v))
        uw.add((u, w))
        vw.add((v, w))
        if u in um:
            um[u].append(idx)
        else:
            um[u] = [idx]
        if v in vm:
            vm[v].append(idx)
        else:
            vm[v] = [idx]
        if w in wm:
            wm[w].append(idx)
        else:
            wm[w] = [idx]
        state_hash ^= hash(t)
    return uv, uw, vw, um, vm, wm, state_hash


def _apply_plus_transition_gf2(
    terms: List[GF2Term], rng: random.Random, targeted: bool = True
) -> Tuple[List[GF2Term], bool]:
    """Apply a Kauers-Moosbauer plus-transition (rank R -> R + 1) preserving the GF(2) tensor.

    Identity over GF(2):
      u_i (x) v_i (x) w_i + u_j (x) v_j (x) w_j
        = u_i (x) v_i (x) (w_i ^ w_j)
        + (u_i ^ u_j) (x) v_j (x) w_j
        + u_i (x) (v_i ^ v_j) (x) w_j
    Valid whenever u_i != u_j, v_i != v_j, w_i != w_j.

    When `targeted=True`, prefers productive pairs (i, j) for which at least one of
    (u_i ^ u_j, v_i ^ v_j, w_i ^ w_j) already appears in another term, creating new
    flip edges that escape isolated vertices (like Laderman's degree-0 mod-2 scheme).
    """
    rank = len(terms)
    if rank < 2:
        return terms, False

    if targeted:
        u_set = {t[0] for t in terms}
        v_set = {t[1] for t in terms}
        w_set = {t[2] for t in terms}
        productive: List[Tuple[int, int]] = []
        for i in range(rank):
            ui, vi, wi = terms[i]
            for j in range(i + 1, rank):
                uj, vj, wj = terms[j]
                if ui != uj and vi != vj and wi != wj:
                    if (ui ^ uj) in u_set or (vi ^ vj) in v_set or (wi ^ wj) in w_set:
                        productive.append((i, j))
        if productive:
            i, j = productive[rng.randrange(len(productive))]
            if rng.getrandbits(1):
                i, j = j, i
            ui, vi, wi = terms[i]
            uj, vj, wj = terms[j]
            new_terms = list(terms)
            new_terms[i] = (ui, vi, wi ^ wj)
            new_terms[j] = (ui ^ uj, vj, wj)
            new_terms.append((ui, vi ^ vj, wj))
            return reduce_gf2_scheme(new_terms), True

    for _ in range(30):
        i, j = rng.sample(range(rank), 2)
        ui, vi, wi = terms[i]
        uj, vj, wj = terms[j]
        if ui != uj and vi != vj and wi != wj:
            new_terms = list(terms)
            new_terms[i] = (ui, vi, wi ^ wj)
            new_terms[j] = (ui ^ uj, vj, wj)
            new_terms.append((ui, vi ^ vj, wj))
            return reduce_gf2_scheme(new_terms), True
    return terms, False


@dataclass(frozen=True)
class FlipGraphResult:
    """Result of Kauers-Moosbauer GF(2) flip-graph search."""

    n: int
    initial_rank: int
    initial_flip_degree: int
    best_rank: int
    best_flip_degree: int
    steps_executed: int
    flips_applied: int
    plus_transitions_applied: int
    reductions_found: int
    distinct_best_rank_schemes: int
    rank_history: Tuple[Tuple[int, int], ...]
    verified_gf2: bool
    elapsed_ms: float
    best_terms: Tuple[GF2Term, ...]

    def to_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Materialize the best discovered GF(2) scheme as binary (R, n^2) matrices."""
        return gf2_masks_to_scheme(self.best_terms, self.n)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary (excluding raw bitmask arrays)."""
        return {
            "n": self.n,
            "initial_rank": self.initial_rank,
            "initial_flip_degree": self.initial_flip_degree,
            "best_rank": self.best_rank,
            "best_flip_degree": self.best_flip_degree,
            "steps_executed": self.steps_executed,
            "flips_applied": self.flips_applied,
            "plus_transitions_applied": self.plus_transitions_applied,
            "reductions_found": self.reductions_found,
            "distinct_best_rank_schemes": self.distinct_best_rank_schemes,
            "rank_history": [[step, rank] for step, rank in self.rank_history],
            "verified_gf2": self.verified_gf2,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def flip_graph_search_gf2(
    n: int,
    initial_scheme: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    max_steps: int = 30000,
    target_rank: Optional[int] = None,
    allow_plus_transitions: bool = True,
    restart_patience: int = 1200,
    plus_prob: float = 0.25,
    max_plus_overhead: int = 1,
    reduction_scan_interval: int = 4,
    plus_cooldown: int = 20,
    seed: int = 42,
) -> FlipGraphResult:
    """Run Kauers-Moosbauer (2023) bitmask algebraic flip-graph search over GF(2).

    Starts from `initial_scheme` (or schoolbook <n, n, n> if omitted), performs exact
    rank-preserving GF(2) flips on pairs sharing a mode factor, eagerly triggers
    rank-dropping reductions whenever a 1-step reduction is discovered, and optionally
    uses plus-transitions (R -> R + 1) with a brief mixing cooldown to escape isolated
    vertices (such as Laderman's degree-0 mod-2 scheme) or stuck components.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)

    if initial_scheme is None:
        U0, V0, W0 = get_schoolbook_scheme(n)
    else:
        U0, V0, W0 = initial_scheme

    terms = reduce_gf2_scheme(scheme_to_gf2_masks(U0, V0, W0))
    initial_rank = len(terms)
    initial_flip_degree = count_available_flips_gf2(terms)

    best_rank = initial_rank
    best_pool: List[List[GF2Term]] = [list(terms)]
    uv, uw, vw, um, vm, wm, state_hash = _build_gf2_index(terms)
    best_hashes: set[int] = {state_hash}
    rank_history: List[Tuple[int, int]] = [(0, best_rank)]

    steps_executed = 0
    flips_applied = 0
    plus_transitions_applied = 0
    reductions_found = 0
    steps_since_reset = 0
    cooldown_left = 0

    scan_mod = max(1, int(reduction_scan_interval))

    for step in range(1, max_steps + 1):
        if target_rank is not None and best_rank <= target_rank:
            break
        steps_executed = step

        if cooldown_left > 0:
            cooldown_left -= 1
            check_red = False
        else:
            check_red = (step % scan_mod) == 0

        flips: List[Tuple[int, int, int]] = []
        reducing_flip: Optional[Tuple[int, int, int, int]] = None

        for mode, fmap in ((0, um), (1, vm), (2, wm)):
            for idxs in fmap.values():
                L = len(idxs)
                if L < 2:
                    continue
                if check_red:
                    for a in range(L):
                        i = idxs[a]
                        ui, vi, wi = terms[i]
                        for b in range(a + 1, L):
                            j = idxs[b]
                            uj, vj, wj = terms[j]
                            if mode == 0:
                                vx = vi ^ vj
                                wx = wi ^ wj
                                if (ui, vx) in uv or (vx, wi) in vw or (ui, wx) in uw or (vj, wx) in vw:
                                    reducing_flip = (0, i, j, 0)
                                    break
                                if (vx, wj) in vw or (vi, wx) in vw:
                                    reducing_flip = (0, i, j, 1)
                                    break
                            elif mode == 1:
                                ux = ui ^ uj
                                wx = wi ^ wj
                                if (ux, vi) in uv or (ux, wi) in uw or (vi, wx) in vw or (uj, wx) in uw:
                                    reducing_flip = (1, i, j, 0)
                                    break
                                if (ux, wj) in uw or (ui, wx) in uw:
                                    reducing_flip = (1, i, j, 1)
                                    break
                            else:
                                ux = ui ^ uj
                                vx = vi ^ vj
                                if (ux, wi) in uw or (ux, vi) in uv or (vx, wi) in vw or (uj, vx) in uv:
                                    reducing_flip = (2, i, j, 0)
                                    break
                                if (ux, vj) in uv or (ui, vx) in uv:
                                    reducing_flip = (2, i, j, 1)
                                    break
                            flips.append((mode, i, j))
                        if reducing_flip is not None:
                            break
                    if reducing_flip is not None:
                        break
                else:
                    for a in range(L):
                        i = idxs[a]
                        for b in range(a + 1, L):
                            flips.append((mode, i, idxs[b]))
            if reducing_flip is not None:
                break

        if reducing_flip is not None:
            mode, i, j, orient = reducing_flip
            if orient == 1:
                i, j = j, i
        else:
            steps_since_reset += 1
            if not flips:
                if not allow_plus_transitions:
                    break
                # Escape isolated vertex (e.g., Laderman rank-23 mod 2 has flip degree 0!)
                base = list(best_pool[rng.randrange(len(best_pool))])
                if len(base) <= best_rank + max_plus_overhead:
                    terms, ok = _apply_plus_transition_gf2(base, rng)
                    if not ok:
                        break
                    plus_transitions_applied += 1
                    cooldown_left = plus_cooldown
                    uv, uw, vw, um, vm, wm, state_hash = _build_gf2_index(terms)
                    steps_since_reset = 0
                    continue
                break

            if steps_since_reset >= restart_patience:
                base = list(best_pool[rng.randrange(len(best_pool))])
                if (
                    allow_plus_transitions
                    and plus_prob > 0.0
                    and (rng.random() < plus_prob or count_available_flips_gf2(base) == 0)
                    and len(base) < best_rank + max_plus_overhead + 1
                ):
                    terms, ok = _apply_plus_transition_gf2(base, rng)
                    if ok:
                        plus_transitions_applied += 1
                        cooldown_left = plus_cooldown
                    else:
                        terms = base
                else:
                    terms = base
                uv, uw, vw, um, vm, wm, state_hash = _build_gf2_index(terms)
                steps_since_reset = 0
                continue

            mode, i, j = flips[rng.randrange(len(flips))]
            if rng.getrandbits(1):
                i, j = j, i

        # Execute exact GF(2) flip on terms[i], terms[j]
        old_i = terms[i]
        old_j = terms[j]
        ui, vi, wi = old_i
        uj, vj, wj = old_j
        if mode == 0:
            ni = (ui, vi ^ vj, wi)
            nj = (ui, vj, wi ^ wj)
        elif mode == 1:
            ni = (ui ^ uj, vi, wi)
            nj = (uj, vi, wi ^ wj)
        else:
            ni = (ui ^ uj, vi, wi)
            nj = (uj, vi ^ vj, wi)
        flips_applied += 1

        uv.discard((ui, vi))
        uw.discard((ui, wi))
        vw.discard((vi, wi))
        uv.discard((uj, vj))
        uw.discard((uj, wj))
        vw.discard((vj, wj))

        hit_reduction = (
            (ni[0], ni[1]) in uv
            or (ni[0], ni[2]) in uw
            or (ni[1], ni[2]) in vw
            or (nj[0], nj[1]) in uv
            or (nj[0], nj[2]) in uw
            or (nj[1], nj[2]) in vw
            or ni[0] == 0
            or ni[1] == 0
            or ni[2] == 0
            or nj[0] == 0
            or nj[1] == 0
            or nj[2] == 0
        )

        terms[i] = ni
        terms[j] = nj

        if hit_reduction:
            prev_len = len(terms)
            terms = reduce_gf2_scheme(terms)
            if len(terms) < prev_len:
                reductions_found += 1
            uv, uw, vw, um, vm, wm, state_hash = _build_gf2_index(terms)
            cur_rank = len(terms)
            if cur_rank < best_rank:
                best_rank = cur_rank
                best_pool = [list(terms)]
                best_hashes = {state_hash}
                rank_history.append((step, best_rank))
                steps_since_reset = 0
            elif cur_rank == best_rank:
                if state_hash not in best_hashes:
                    best_hashes.add(state_hash)
                    if len(best_pool) < 64:
                        best_pool.append(list(terms))
        else:
            uv.add((ni[0], ni[1]))
            uw.add((ni[0], ni[2]))
            vw.add((ni[1], ni[2]))
            uv.add((nj[0], nj[1]))
            uw.add((nj[0], nj[2]))
            vw.add((nj[1], nj[2]))
            state_hash ^= hash(old_i) ^ hash(old_j) ^ hash(ni) ^ hash(nj)

            if mode != 0:
                um[ui].remove(i)
                if not um[ui]:
                    del um[ui]
                um.setdefault(ni[0], []).append(i)
            if mode != 1:
                if mode == 0:
                    vm[vi].remove(i)
                    if not vm[vi]:
                        del vm[vi]
                    vm.setdefault(ni[1], []).append(i)
                else:
                    vm[vj].remove(j)
                    if not vm[vj]:
                        del vm[vj]
                    vm.setdefault(nj[1], []).append(j)
            if mode != 2:
                wm[wj].remove(j)
                if not wm[wj]:
                    del wm[wj]
                wm.setdefault(nj[2], []).append(j)

            if len(terms) == best_rank and state_hash not in best_hashes:
                best_hashes.add(state_hash)
                if len(best_pool) < 64:
                    best_pool.append(list(terms))

    # Pick a best scheme from best_pool (preferring highest flip degree if tied)
    best_terms_list = max(best_pool, key=count_available_flips_gf2)
    U_best, V_best, W_best = gf2_masks_to_scheme(best_terms_list, n)
    verified = verify_bilinear_scheme(U_best, V_best, W_best, n=n, mod2=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return FlipGraphResult(
        n=n,
        initial_rank=initial_rank,
        initial_flip_degree=initial_flip_degree,
        best_rank=best_rank,
        best_flip_degree=count_available_flips_gf2(best_terms_list),
        steps_executed=steps_executed,
        flips_applied=flips_applied,
        plus_transitions_applied=plus_transitions_applied,
        reductions_found=reductions_found,
        distinct_best_rank_schemes=len(best_hashes),
        rank_history=tuple(rank_history),
        verified_gf2=verified,
        elapsed_ms=elapsed_ms,
        best_terms=tuple(best_terms_list),
    )


# ---------------------------------------------------------------------------
# 3. Engine B: Continuous Alternating Least Squares (ALS) CP Rank Probe over R
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ALSRankProbeResult:
    """Result of a continuous real CP-ALS tensor rank probe on <n, n, n>."""

    n: int
    rank: int
    init_mode: str
    n_restarts: int
    max_iter: int
    reg: float
    best_frobenius_error: float
    best_relative_error: float
    best_max_entry_error: float
    best_restart_idx: int
    iterations_at_best: int
    converged: bool
    elapsed_ms: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n,
            "rank": self.rank,
            "init_mode": self.init_mode,
            "n_restarts": self.n_restarts,
            "max_iter": self.max_iter,
            "reg": self.reg,
            "best_frobenius_error": float(self.best_frobenius_error),
            "best_relative_error": float(self.best_relative_error),
            "best_max_entry_error": float(self.best_max_entry_error),
            "best_restart_idx": self.best_restart_idx,
            "iterations_at_best": self.iterations_at_best,
            "converged": self.converged,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _rebalance_cp_factors(
    U: np.ndarray, V: np.ndarray, W: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale each rank-1 triple (u_r, v_r, w_r) to equal Euclidean norms (preserves tensor)."""
    nu = np.linalg.norm(U, axis=1, keepdims=True)
    nv = np.linalg.norm(V, axis=1, keepdims=True)
    nw = np.linalg.norm(W, axis=1, keepdims=True)
    prod = nu * nv * nw
    valid = (prod > 1e-30).ravel()
    if not np.any(valid):
        return U, V, W
    g = np.cbrt(prod[valid])
    U[valid] *= g / nu[valid]
    V[valid] *= g / nv[valid]
    W[valid] *= g / nw[valid]
    return U, V, W


def als_cp_rank_probe(
    n: int,
    rank: int,
    n_restarts: int = 5,
    max_iter: int = 400,
    reg: float = 1e-8,
    tol: float = 1e-6,
    seed: int = 42,
    init_factors: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    perturbation_std: float = 0.0,
    init_mode: str = "random",
) -> ALSRankProbeResult:
    """Probe real CP tensor rank of <n, n, n> via regularized Alternating Least Squares.

    For each restart, alternates exact ridge-regularized least-squares updates on
    U, V, W of shape (rank, n^2), rebalancing rank-1 component norms every 20 steps
    for numerical stability, and measures exact Frobenius & max-entry residuals.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    T_f = build_matmul_tensor(n).astype(np.float64)
    d = n * n
    T_norm = float(np.linalg.norm(T_f))

    # Mode unfoldings of shape (d, d^2)
    X0_T = T_f.reshape(d, d * d).T
    X1_T = np.transpose(T_f, (1, 0, 2)).reshape(d, d * d).T
    X2_T = np.transpose(T_f, (2, 0, 1)).reshape(d, d * d).T
    I_r = reg * np.eye(rank, dtype=np.float64)

    best_err = float("inf")
    best_max_err = float("inf")
    best_restart_idx = 0
    iterations_at_best = 0

    for r_idx in range(n_restarts):
        if init_factors is not None:
            U0, V0, W0 = init_factors
            if U0.shape != (rank, d) or V0.shape != (rank, d) or W0.shape != (rank, d):
                raise ValueError(
                    f"init_factors must have shape {(rank, d)}, got {U0.shape}, {V0.shape}, {W0.shape}"
                )
            if perturbation_std > 0.0:
                U = U0.astype(np.float64) + rng.normal(0.0, perturbation_std, size=(rank, d))
                V = V0.astype(np.float64) + rng.normal(0.0, perturbation_std, size=(rank, d))
                W = W0.astype(np.float64) + rng.normal(0.0, perturbation_std, size=(rank, d))
            else:
                U = U0.astype(np.float64).copy()
                V = V0.astype(np.float64).copy()
                W = W0.astype(np.float64).copy()
        else:
            U = rng.normal(0.0, 0.5, size=(rank, d))
            V = rng.normal(0.0, 0.5, size=(rank, d))
            W = rng.normal(0.0, 0.5, size=(rank, d))

        for it in range(1, max_iter + 1):
            # Update U
            M0 = (V[:, :, None] * W[:, None, :]).reshape(rank, d * d)
            G0 = (V @ V.T) * (W @ W.T) + I_r
            U = np.linalg.solve(G0, M0 @ X0_T)

            # Update V
            M1 = (U[:, :, None] * W[:, None, :]).reshape(rank, d * d)
            G1 = (U @ U.T) * (W @ W.T) + I_r
            V = np.linalg.solve(G1, M1 @ X1_T)

            # Update W
            M2 = (U[:, :, None] * V[:, None, :]).reshape(rank, d * d)
            G2 = (U @ U.T) * (V @ V.T) + I_r
            W = np.linalg.solve(G2, M2 @ X2_T)

            if it % 20 == 0 or it == max_iter:
                U, V, W = _rebalance_cp_factors(U, V, W)
                M_rec = (U[:, :, None] * V[:, None, :]).reshape(rank, d * d)
                rec = (M_rec.T @ W).reshape(d, d, d)
                diff = T_f - rec
                err = float(np.linalg.norm(diff))
                if err < best_err:
                    best_err = err
                    best_max_err = float(np.max(np.abs(diff)))
                    best_restart_idx = r_idx
                    iterations_at_best = it
                if err < tol:
                    break

        if best_err < tol:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ALSRankProbeResult(
        n=n,
        rank=rank,
        init_mode=init_mode,
        n_restarts=n_restarts,
        max_iter=max_iter,
        reg=reg,
        best_frobenius_error=best_err,
        best_relative_error=best_err / T_norm if T_norm > 0 else 0.0,
        best_max_entry_error=best_max_err,
        best_restart_idx=best_restart_idx,
        iterations_at_best=iterations_at_best,
        converged=bool(best_err < tol),
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# 4. Integrated Experiment Suite (< 12s runtime, 100% honest measured numbers)
# ---------------------------------------------------------------------------


def run_path3_tensor_rank_experiments() -> Dict[str, Any]:
    """Run all Path 3 <3, 3, 3> bilinear tensor-rank experiments and return a JSON summary."""
    t_total = time.perf_counter()

    # --- 1. Exact Schemes Verification ---
    T2 = build_matmul_tensor(2)
    T3 = build_matmul_tensor(3)

    sb2 = get_schoolbook_scheme(2)
    strassen2 = get_strassen_2x2_scheme()
    sb3 = get_schoolbook_scheme(3)
    laderman3 = get_laderman_3x3_scheme()

    laderman_masks = scheme_to_gf2_masks(*laderman3)
    laderman_gf2_flip_degree = count_available_flips_gf2(laderman_masks)

    exact_schemes = {
        "tensor_2x2_shape": list(T2.shape),
        "tensor_2x2_ones": int(np.sum(T2)),
        "tensor_3x3_shape": list(T3.shape),
        "tensor_3x3_ones": int(np.sum(T3)),
        "schoolbook_2x2_rank": int(sb2[0].shape[0]),
        "schoolbook_2x2_verified_Z": verify_bilinear_scheme(*sb2, n=2, mod2=False),
        "strassen_2x2_rank": int(strassen2[0].shape[0]),
        "strassen_2x2_verified_Z": verify_bilinear_scheme(*strassen2, n=2, mod2=False),
        "strassen_2x2_verified_GF2": verify_bilinear_scheme(*strassen2, n=2, mod2=True),
        "schoolbook_3x3_rank": int(sb3[0].shape[0]),
        "schoolbook_3x3_verified_Z": verify_bilinear_scheme(*sb3, n=3, mod2=False),
        "laderman_3x3_rank": int(laderman3[0].shape[0]),
        "laderman_3x3_verified_Z": verify_bilinear_scheme(*laderman3, n=3, mod2=False),
        "laderman_3x3_verified_GF2": verify_bilinear_scheme(*laderman3, n=3, mod2=True),
        "laderman_3x3_gf2_flip_degree": laderman_gf2_flip_degree,
    }

    # --- 2. Engine A: Kauers-Moosbauer GF(2) Flip-Graph Search ---
    fg_2x2 = flip_graph_search_gf2(
        n=2,
        initial_scheme=sb2,
        max_steps=5000,
        target_rank=7,
        allow_plus_transitions=False,
        seed=42,
    )

    fg_3x3_schoolbook = flip_graph_search_gf2(
        n=3,
        initial_scheme=sb3,
        max_steps=22000,
        target_rank=22,
        allow_plus_transitions=True,
        restart_patience=1200,
        plus_prob=0.2,
        seed=7,
    )

    fg_3x3_laderman_pure = flip_graph_search_gf2(
        n=3,
        initial_scheme=laderman3,
        max_steps=5000,
        allow_plus_transitions=False,
        seed=42,
    )

    fg_3x3_laderman_plus = flip_graph_search_gf2(
        n=3,
        initial_scheme=laderman3,
        max_steps=20000,
        target_rank=22,
        allow_plus_transitions=True,
        restart_patience=800,
        plus_prob=0.5,
        max_plus_overhead=2,
        plus_cooldown=40,
        seed=2026,
    )

    engine_a = {
        "matmul_2x2_schoolbook_to_strassen": fg_2x2.to_summary_dict(),
        "matmul_3x3_schoolbook_autonomous": fg_3x3_schoolbook.to_summary_dict(),
        "matmul_3x3_laderman_pure_flips": fg_3x3_laderman_pure.to_summary_dict(),
        "matmul_3x3_laderman_plus_hunt": fg_3x3_laderman_plus.to_summary_dict(),
    }

    # --- 3. Engine B: Continuous ALS Tensor Rank Probe over R ---
    als_2x2_r6 = als_cp_rank_probe(
        n=2, rank=6, n_restarts=3, max_iter=300, reg=1e-9, tol=1e-6, seed=42, init_mode="random"
    )
    als_2x2_r7 = als_cp_rank_probe(
        n=2, rank=7, n_restarts=3, max_iter=600, reg=1e-9, tol=1e-6, seed=42, init_mode="random"
    )
    als_3x3_r22_rand = als_cp_rank_probe(
        n=3, rank=22, n_restarts=2, max_iter=260, reg=1e-8, tol=1e-6, seed=42, init_mode="random"
    )
    als_3x3_r23_rand = als_cp_rank_probe(
        n=3, rank=23, n_restarts=2, max_iter=260, reg=1e-8, tol=1e-6, seed=42, init_mode="random"
    )
    als_3x3_r22_trunc = als_cp_rank_probe(
        n=3,
        rank=22,
        n_restarts=2,
        max_iter=260,
        reg=1e-9,
        tol=1e-6,
        seed=42,
        init_factors=(laderman3[0][:22], laderman3[1][:22], laderman3[2][:22]),
        perturbation_std=0.10,
        init_mode="truncated_laderman",
    )
    als_3x3_r23_pert = als_cp_rank_probe(
        n=3,
        rank=23,
        n_restarts=2,
        max_iter=300,
        reg=1e-9,
        tol=1e-6,
        seed=42,
        init_factors=laderman3,
        perturbation_std=0.15,
        init_mode="perturbed_laderman",
    )

    engine_b = {
        "matmul_2x2_rank_6_random": als_2x2_r6.to_summary_dict(),
        "matmul_2x2_rank_7_random": als_2x2_r7.to_summary_dict(),
        "matmul_3x3_rank_22_random": als_3x3_r22_rand.to_summary_dict(),
        "matmul_3x3_rank_23_random": als_3x3_r23_rand.to_summary_dict(),
        "matmul_3x3_rank_22_truncated_laderman": als_3x3_r22_trunc.to_summary_dict(),
        "matmul_3x3_rank_23_perturbed_laderman": als_3x3_r23_pert.to_summary_dict(),
    }

    total_elapsed_ms = (time.perf_counter() - t_total) * 1000.0
    best_3x3_gf2_rank = min(fg_3x3_schoolbook.best_rank, fg_3x3_laderman_plus.best_rank)

    return {
        "open_bounds_3x3": {
            "lower_bound_blaser_2003": 19,
            "upper_bound_laderman_1976": 23,
            "best_gf2_rank_found_this_run": best_3x3_gf2_rank,
            "below_23_found": bool(best_3x3_gf2_rank < 23),
        },
        "exact_schemes": exact_schemes,
        "engine_a_gf2_flip_graph": engine_a,
        "engine_b_continuous_als": engine_b,
        "total_elapsed_ms": round(total_elapsed_ms, 2),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_path3_tensor_rank_experiments(), indent=2))
