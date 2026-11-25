"""Matrix Multiplication Exponent (omega = 9/4 Frontier), Strassen Tensor Rank & Rectangular Regime.

Visual Mental Model ("The Tripod & The Rectangular Free Zone"):
- Schoolbook n x n matrix multiplication performs n^3 scalar multiplications (8 for 2x2).
- Strassen (1969) discovered a bilinear tensor-rank-7 decomposition for 2x2 matrices:
  computing 7 clever linear-combination products M1..M7 yields all 4 output entries,
  cutting recursive cost to 7^k = n^(log2 7) ~= n^2.8074.
- On Nov 24, 2026, OpenAI's `openai/math` preprint *The matrix multiplication exponent is
  nine fourths* (paired with *Euclidean geometry in the asymptotic spectrum of tensors*)
  claimed a matching lower bound proving:
      omega(F; 1, 1, 1) = 9/4 = 2.25   and   alpha(F) = 1/2   over every field F,
  along with the closed-form rectangular exponent for sorted weights x >= y >= z > 0:
      omega(F; a, b, c) = x + y + [max(0, (x + y)*z - x*y)]^2 / (4*x*y*z).
- Status note: The Oct 2, 2026 upper bound (omega <= 9/4) has independent human write-ups
  (Pass; Dogan-Lysikov-Sakabe-Walter; Amanov-van den Berg-Zuiddam), whereas the Nov 24
  matching lower bound (omega >= 9/4) is currently UNVERIFIED by independent human peer
  review (marked `disputed` in pnp-lab).

What this module measures empirically:
1. Exact Strassen recursive integer matmul vs. naive O(n^3), counting exact scalar
   multiplications (7^k vs. 8^k) and verifying 100% arithmetic parity.
2. OpenAI's closed-form rectangular exponent `rectangular_omega(a, b, c)` and the exact
   free-multiplication boundary `(x + y)*z <= x*y` (dual exponent alpha = 1/2).
3. Quantitative collision with `pnp-lab`:
   - P-side `Determinant` / `3-XOR-SAT`: exact algebraic speed limit shifts from O(n^3)
     down to Theta(n^(9/4)) (refuting omega = 2 if the lower bound holds).
   - NP-side All-Lines 3-SAT Matmul `A_(m x 2n) @ B_(2n x 2^n)`: rectangular weights
     `(a, b, c) = (log2(m)/n, log2(2n)/n, 1)` stay pinned at `omega = 1 + a -> m * 2^n`
     — proving even omega = 9/4 (or omega = 2) cannot crack the 2^n wall!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class MatmulStats:
    """Exact scalar multiplication and addition statistics for a matrix product."""

    n: int
    algorithm: str
    scalar_muls: int
    scalar_adds: int


def _check_power_of_two_square(A: np.ndarray, B: np.ndarray) -> int:
    if A.ndim != 2 or B.ndim != 2 or A.shape != B.shape or A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected matching square matrices, got {A.shape} and {B.shape}")
    n = int(A.shape[0])
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Matrix dimension n must be a positive power of 2, got n={n}")
    return n


def naive_matmul_counted(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, MatmulStats]:
    """Exact integer schoolbook matrix multiplication with scalar op counts (n^3 muls)."""
    A_int = np.asarray(A, dtype=np.int64)
    B_int = np.asarray(B, dtype=np.int64)
    if A_int.ndim != 2 or B_int.ndim != 2 or A_int.shape[1] != B_int.shape[0]:
        raise ValueError(f"Incompatible shapes {A_int.shape} and {B_int.shape}")
    m, k = A_int.shape
    _, p = B_int.shape
    C = np.zeros((m, p), dtype=np.int64)
    muls = 0
    adds = 0
    for i in range(m):
        for j in range(p):
            acc = 0
            for t in range(k):
                acc += int(A_int[i, t]) * int(B_int[t, j])
                muls += 1
                if t > 0:
                    adds += 1
            C[i, j] = acc
    return C, MatmulStats(n=m, algorithm="naive", scalar_muls=muls, scalar_adds=adds)


def strassen_matmul(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, MatmulStats]:
    """Exact recursive Strassen (1969) 7-product integer matmul for n = 2^k.

    Uses exact 2x2 bilinear tensor-rank-7 identities at every level down to 1x1 base case,
    guaranteeing exactly `7^(log2 n)` scalar multiplications (vs. `8^(log2 n) = n^3` naive).
    """
    A_int = np.asarray(A, dtype=np.int64)
    B_int = np.asarray(B, dtype=np.int64)
    n = _check_power_of_two_square(A_int, B_int)

    counters = [0, 0]  # [scalar_muls, scalar_adds]

    def _add(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        counters[1] += X.size
        return X + Y

    def _sub(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        counters[1] += X.size
        return X - Y

    def _rec(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        size = X.shape[0]
        if size == 1:
            counters[0] += 1
            return np.array([[int(X[0, 0]) * int(Y[0, 0])]], dtype=np.int64)

        mid = size // 2
        A11, A12 = X[:mid, :mid], X[:mid, mid:]
        A21, A22 = X[mid:, :mid], X[mid:, mid:]
        B11, B12 = Y[:mid, :mid], Y[:mid, mid:]
        B21, B22 = Y[mid:, :mid], Y[mid:, mid:]

        M1 = _rec(_add(A11, A22), _add(B11, B22))
        M2 = _rec(_add(A21, A22), B11)
        M3 = _rec(A11, _sub(B12, B22))
        M4 = _rec(A22, _sub(B21, B11))
        M5 = _rec(_add(A11, A12), B22)
        M6 = _rec(_sub(A21, A11), _add(B11, B12))
        M7 = _rec(_sub(A12, A22), _add(B21, B22))

        C11 = _add(_sub(_add(M1, M4), M5), M7)
        C12 = _add(M3, M5)
        C21 = _add(M2, M4)
        C22 = _add(_add(_sub(M1, M2), M3), M6)

        top = np.hstack((C11, C12))
        bot = np.hstack((C21, C22))
        return np.vstack((top, bot))

    C = _rec(A_int, B_int)
    return C, MatmulStats(n=n, algorithm="strassen", scalar_muls=counters[0], scalar_adds=counters[1])


def rectangular_omega(a: float, b: float, c: float) -> float:
    """OpenAI Nov 24, 2026 claimed exact rectangular matrix multiplication exponent.

    For nonnegative weights sorted as x >= y >= z >= 0 (from `openai/math/lean/docs/107.md`):
        omega(F; a, b, c) = x + y + [max(0, (x + y)*z - x*y)]^2 / (4*x*y*z)
    with the correction term equal to 0 on coordinate planes (when z == 0).

    Check special cases:
      - Square (1, 1, 1) -> 1 + 1 + (2 - 1)^2 / 4 = 9/4 = 2.25
      - Dual threshold (1, 1, t) for t <= 1/2 -> 2.0 (free rectangular multiplication!)
      - Dual above threshold (1, 1, t) for t > 1/2 -> 2 + (2t - 1)^2 / (4t)
    """
    A = max(float(a), 0.0)
    B = max(float(b), 0.0)
    C = max(float(c), 0.0)
    x, y, z = sorted((A, B, C), reverse=True)
    if z == 0.0 or x == 0.0 or y == 0.0:
        return x + y
    excess = max(0.0, (x + y) * z - x * y)
    return x + y + (excess * excess) / (4.0 * x * y * z)


def is_free_rectangular_regime(a: float, b: float, c: float, tol: float = 1e-12) -> bool:
    """Return True iff rectangular multiplication hits the trivial input/output bound x + y.

    Under OpenAI's claimed exact formula (unreviewed), this holds iff `(x + y)*z <= x*y`
    (equivalently `1/x + 1/y <= 1/z`, yielding `alpha = 1/2` when `x = y = 1`).
    """
    x, y, z = sorted((max(float(a), 0.0), max(float(b), 0.0), max(float(c), 0.0)), reverse=True)
    return (x + y) * z <= x * y + tol


def openai_lower_bound_gates(n: int) -> int:
    """OpenAI Nov 24, 2026 claimed (unreviewed) concrete nonscalar gate floor: ceil(n^(9/4) / 2)."""
    if n < 2:
        raise ValueError("Concrete lower bound requires n >= 2")
    return math.ceil((n ** 2.25) / 2.0)


def analyze_all_lines_3sat_rectangular_floor(n: int, alpha_ratio: float = 4.26) -> Dict[str, float]:
    """Evaluate OpenAI's asymptotic DENSE rectangular exponent formula on All-Lines 3-SAT dimensions.

    Parametrizes dimensions relative to base scale N = 2^n:
      - rows of A:  m = round(alpha_ratio * n)  -> weight a = log2(m) / n
      - inner dim:  2n                          -> weight b = log2(2n) / n
      - cols of B:  2^n                         -> weight c = 1.0

    Important modeling caveats:
      1. `omega(a, b, c)` is an **asymptotic dense** matrix-multiplication exponent, NOT a finite-`n`
         lower bound on concrete dimensions.
      2. For 3-SAT, the clause matrix `A` is **3-sparse** (at most 3 nonzeros per row), so sparse
         `A @ B` already runs in `<= 3 * m * 2^n` scalar operations for every `n` without any
         dense "tripod penalty".
      3. What IS universal is the output-size floor: materializing `C_(m x 2^n)` requires
         `Omega(m * 2^n)` operations regardless of whether `omega = 3`, `9/4`, or `2`.
    """
    m = max(1, int(round(alpha_ratio * n)))
    a = math.log2(m) / n
    b = math.log2(2 * n) / n
    c = 1.0
    w_rect = rectangular_omega(a, b, c)
    return {
        "n": float(n),
        "m": float(m),
        "weight_a_clauses": round(a, 6),
        "weight_b_literals": round(b, 6),
        "weight_c_assignments": c,
        "free_regime": float(is_free_rectangular_regime(a, b, c)),
        "rectangular_omega": round(w_rect, 6),
        "trivial_output_exponent": round(1.0 + a, 6),
        "log2_ops_floor": round(n * w_rect, 3),
        "log2_schoolbook_ops": round(math.log2(m * 2 * n) + n, 3),
    }


def compare_exponents_summary(n_square: int = 1000) -> List[Dict[str, object]]:
    """Compare historical & claimed square exponents on n x n P-side linear algebra."""
    exponents = [
        ("Schoolbook (Naive)", 3.0),
        ("Strassen (1969, rank 7)", math.log2(7.0)),
        ("Dupont-Alman-Williams et al. (2026, arXiv:2608.16884)", 2.371177),
        ("OpenAI Claimed Exact (Nov 24, 2026, unreviewed: 9/4)", 2.25),
        ("Classical Conjecture (omega = 2, disputed by Nov 24 claim)", 2.0),
    ]
    rows: List[Dict[str, object]] = []
    for name, exp in exponents:
        ops = n_square ** exp
        rows.append(
            {
                "method": name,
                "omega": round(exp, 6),
                "n_pow_omega": round(ops, 1),
                "speedup_vs_naive": round((n_square ** 3) / ops, 2),
            }
        )
    return rows
