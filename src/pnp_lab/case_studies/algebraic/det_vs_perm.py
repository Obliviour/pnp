"""Algebraic Complexity Frontier: VP vs. VNP (Determinant vs. Permanent) & Randomized PIT.

Visual Mental Model ("The Single Minus Sign Separating P from #P"):
- The **Determinant** `det(A) = sum_{sigma} sgn(sigma) * prod_i A[i, sigma(i)]` sits in **VP**
  (and **P**): alternating signs create cancellation symmetries that allow Gaussian elimination
  to compute `det(A)` in O(n^3) time.
- The **Permanent** `perm(A) = sum_{sigma} prod_i A[i, sigma(i)]` drops only the `sgn(sigma)`
  sign factor — yet Valiant (1979) proved it is **VNP-Complete** and **#P-Complete** even on
  0/1 matrices! The fastest known exact algorithm (Ryser's inclusion-exclusion formula) still
  takes exponential O(n * 2^n) time.
- Over characteristic 2 (GF(2)), `-1 == +1 (mod 2)`, so `det(A) == perm(A) (mod 2)` and the
  entire hardness chasm collapses into polynomial time!
- **Randomness (Monte Carlo & PIT):**
  - Godsil-Gutman uses random ±1 signs so `E[det(B)^2] = perm(A)` (unbiased, but variance
    explodes exponentially in n).
  - Schwartz-Zippel Polynomial Identity Testing (PIT) decides whether two algebraic circuits
    compute the same polynomial in **coRP** time via random finite-field evaluation.
"""

from __future__ import annotations

import inspect
import itertools
import math
import random
from typing import Callable, Tuple

import numpy as np


def _validate_square_matrix(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected a square 2D matrix, got shape {arr.shape}")
    return arr


def determinant_exact(matrix: np.ndarray) -> float:
    """Compute matrix determinant via O(n^3) LU / Gaussian elimination (VP / P)."""
    arr = _validate_square_matrix(matrix)
    if arr.shape[0] == 0:
        return 1.0
    return float(np.linalg.det(arr.astype(np.float64, copy=False)))


def permanent_ryser(matrix: np.ndarray) -> int:
    """Compute exact matrix permanent via Ryser's Gray-code formula in O(n * 2^n) (VNP / #P).

    Uses arbitrary-precision Python integers to avoid float64/int64 overflow.
    Formula:
        perm(A) = (-1)^n * sum_{S != empty} (-1)^|S| * prod_{i=0}^{n-1} (sum_{j in S} A[i, j])
    """
    arr = _validate_square_matrix(matrix)
    n = arr.shape[0]
    if n == 0:
        return 1

    cols = [[int(arr[i, j]) for i in range(n)] for j in range(n)]
    row_sums = [0] * n
    total = 0
    prev_gray = 0
    sign = 1  # (-1)^|S| starts at +1 for |S|=0 and flips every Gray step

    for k in range(1, 1 << n):
        gray = k ^ (k >> 1)
        diff = gray ^ prev_gray
        col_idx = diff.bit_length() - 1
        col = cols[col_idx]
        if gray & diff:
            for i in range(n):
                row_sums[i] += col[i]
        else:
            for i in range(n):
                row_sums[i] -= col[i]
        sign = -sign
        total += sign * math.prod(row_sums)
        prev_gray = gray

    return total if (n % 2 == 0) else -total


def permanent_naive(matrix: np.ndarray) -> int:
    """Compute exact matrix permanent via naive O(n * n!) permutation sum (for n <= 8 parity)."""
    arr = _validate_square_matrix(matrix)
    n = arr.shape[0]
    if n > 10:
        raise ValueError(f"permanent_naive is limited to n <= 10 (got n={n})")
    if n == 0:
        return 1

    int_mat = [[int(arr[i, j]) for j in range(n)] for i in range(n)]
    total = 0
    for perm in itertools.permutations(range(n)):
        prod = 1
        for i, j in enumerate(perm):
            prod *= int_mat[i][j]
            if prod == 0:
                break
        total += prod
    return total


def permanent_godsil_gutman_mc(
    matrix: np.ndarray,
    samples: int = 2000,
    seed: int = 42,
) -> float:
    """Godsil-Gutman (1981) randomized Monte Carlo estimator for non-negative matrices.

    Constructs random matrices B_ij = r_ij * sqrt(A_ij) with i.i.d. r_ij in {-1, +1}.
    Since E[r_ij] = 0 and E[r_ij^2] = 1, cross terms vanish and E[det(B)^2] = perm(A).
    Although unbiased, the estimator's relative variance grows exponentially in n!
    """
    arr = _validate_square_matrix(matrix).astype(np.float64, copy=False)
    if samples < 1:
        raise ValueError("samples must be >= 1")
    if np.any(arr < 0):
        raise ValueError("permanent_godsil_gutman_mc requires non-negative matrix entries")
    n = arr.shape[0]
    if n == 0:
        return 1.0

    sqrt_a = np.sqrt(arr)
    rng = np.random.default_rng(seed)

    # Process in bounded chunks to keep peak memory small even for large sample counts
    batch_size = min(samples, 2000)
    sum_det_sq = 0.0
    remaining = samples
    while remaining > 0:
        b = min(batch_size, remaining)
        signs = rng.integers(0, 2, size=(b, n, n), dtype=np.int8) * 2 - 1
        mats = signs * sqrt_a
        dets = np.linalg.det(mats)
        sum_det_sq += float(np.sum(dets * dets))
        remaining -= b

    return sum_det_sq / samples


def _eval_poly(
    poly: Callable[..., int],
    point: Tuple[int, ...],
    field_p: int,
) -> int:
    """Evaluate a polynomial callable supporting either `poly(point)` or `poly(point, field_p)`."""
    params = inspect.signature(poly).parameters
    positional = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
    if not has_varargs and len(positional) >= 2:
        return int(poly(point, field_p)) % field_p
    return int(poly(point)) % field_p


def schwartz_zippel_pit(
    poly_a: Callable[..., int],
    poly_b: Callable[..., int],
    n_vars: int,
    degree: int,
    trials: int = 20,
    field_p: int = 1000003,
    seed: int = 42,
) -> bool:
    """Randomized Polynomial Identity Testing (PIT) over F_p via Schwartz-Zippel Lemma.

    Evaluates `poly_a` and `poly_b` at `trials` uniformly random points in `(F_p)^n_vars`.
    - Returns `False` immediately if any point yields `poly_a(x) != poly_b(x) (mod p)`
      (100% certain witness of non-identity).
    - Returns `True` if all trials agree (false-positive error <= (degree / field_p)^trials).
    """
    if n_vars < 1:
        raise ValueError("n_vars must be >= 1")
    if degree < 0:
        raise ValueError("degree must be >= 0")
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if field_p <= max(degree, 1):
        raise ValueError(f"field_p ({field_p}) must exceed degree ({degree}) and 1")

    rng = random.Random(seed)
    for _ in range(trials):
        point = tuple(rng.randrange(field_p) for _ in range(n_vars))
        val_a = _eval_poly(poly_a, point, field_p)
        val_b = _eval_poly(poly_b, point, field_p)
        if val_a != val_b:
            return False
    return True


def verify_det_eq_perm_mod2(matrix: np.ndarray) -> bool:
    """Verify `round(det(A)) % 2 == perm(A) % 2` on an integer matrix.

    Illustrates the characteristic-2 collapse: since `-1 == +1 (mod 2)`, Permanent collapses
    into Determinant over GF(2), moving from #P-Complete into polynomial time P!
    """
    arr = _validate_square_matrix(matrix)
    det_val = determinant_exact(arr)
    perm_val = permanent_ryser(arr)
    return (int(round(det_val)) % 2) == (perm_val % 2)
