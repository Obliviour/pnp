"""Track 1: Toy Strassen Asymptotic Spectrum & Hilbert Mean-Width Tripod Lab.

Visual Mental Model ("The Tripod in Hilbert Space & The Border-Rank Cliff"):
- OpenAI's Nov 24, 2026 Family 379 parent manuscript (*Euclidean geometry in the
  asymptotic spectrum of tensors*, currently `disputed` / unreviewed) embeds
  tensor indices as sites in a real Hilbert space and assigns a bit shared among
  a finite set of sites `S` a geometric cost equal to the **normalized mean width**
  of `conv(S)`:
    - 1 site `{p1}`:          `w({p1}) = 0`
    - 2 sites `{p1, p2}`:     `w({p1, p2}) = ||p1 - p2||_2`
    - 3 sites `{p1, p2, p3}`: `w({p1, p2, p3}) = 0.5 * (||p1-p2|| + ||p2-p3|| + ||p3-p1||)`
      (exact identity in EVERY dimension d >= 2, because for any 3 scalars a, b, c,
       `max(a,b,c) - min(a,b,c) = 0.5 * (|a-b| + |b-c| + |c-a|)`!).
- For the square matrix multiplication tripod with 3 tips at pairwise distance 2
  (triangle perimeter `6`, normalized mean width `3`), dividing perimeter `6` by
  shared-label rate `8/3` yields `6 / (8/3) = 9/4 = 2.25` (equivalently `3 / (4/3)`).
- Meanwhile, in classical **Strassen Asymptotic Spectrum** theory (`Delta(T)`), the
  three **mode-flattening ranks** `(r1, r2, r3)` are canonical spectral points:
  additive under direct sum (`T1 + T2`), multiplicative under Kronecker product
  (`T1 x T2`), and normalized on unit tensors (`<r> -> r`).
- Flattening ranks alone only prove `R(<2,2,2>) >= 4` (`omega >= 2`), whereas
  Strassen's explicit 7-term decomposition proves `R(<2,2,2>) <= 7` (`omega <= log2 7`).
- Finally, the 2x2x2 **W-state tensor** `W = e_100 + e_010 + e_001` cleanly separates
  exact tensor rank from border rank:
      flattening ranks = (2, 2, 2),   border rank = 2   <   exact tensor rank = 3!
  This finite 2x2x2 witness is the concrete geometric reason why algebraic closure
  `VPBar` differs from `VP`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TripodGeometry:
    """Geometric summary of a 3-arm tripod embedding in Hilbert space."""

    name: str
    origin: Tuple[float, ...]
    tips: Tuple[Tuple[float, ...], ...]
    arm_lengths: Tuple[float, ...]
    pairwise_tip_distances: Tuple[float, ...]
    squared_tip_distances: Tuple[float, ...]
    triangle_perimeter: float
    normalized_mean_width: float
    shared_label_rate: float
    ratio_perimeter_to_rate: float


@dataclass(frozen=True)
class TensorRankProfile:
    """Rank and spectral summary for a concrete 3-tensor."""

    name: str
    shape: Tuple[int, int, int]
    flattening_ranks: Tuple[int, int, int]
    flattening_lower_bound: int
    exact_rank: int
    border_rank: int
    asymptotic_rank: float
    implied_exponent_lower: float
    implied_exponent_upper: float
    notes: str


# ---------------------------------------------------------------------------
# 1. Hilbert-Space Site Embeddings & Normalized Mean Width (Family 379)
# ---------------------------------------------------------------------------


def _as_point_matrix(sites: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert a sequence of Hilbert-space site coordinates into a 2D float64 array."""
    pts = np.asarray(sites, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D array of site vectors, got shape {pts.shape}")
    return pts


def normalized_mean_width_exact(sites: Sequence[Sequence[float]]) -> float:
    """Exact Family 379 normalized mean width for 1, 2, or 3 sites in Hilbert space.

    Normalized so a unit line segment `[0, e_1]` has mean width `1.0`:
      - 1 site:  `0.0`
      - 2 sites: `||p1 - p2||_2`
      - 3 sites: `0.5 * (||p1 - p2||_2 + ||p2 - p3||_2 + ||p3 - p1||_2)`

    Mathematical proof of the 3-site formula in arbitrary dimension `d >= 2`:
    For any direction `u`, `max_i <u, p_i> - min_i <u, p_i> = 0.5 * sum_{i<j} |<u, p_i - p_j>|`.
    Taking expectation over a standard Gaussian `g ~ N(0, I_d)` and dividing by
    `E[|<g, e_1>|] = sqrt(2 / pi)` yields the exact half-perimeter formula.
    """
    pts = _as_point_matrix(sites)
    k = pts.shape[0]
    if k == 1:
        return 0.0
    if k == 2:
        return float(np.linalg.norm(pts[0] - pts[1]))
    if k == 3:
        d12 = float(np.linalg.norm(pts[0] - pts[1]))
        d23 = float(np.linalg.norm(pts[1] - pts[2]))
        d31 = float(np.linalg.norm(pts[2] - pts[0]))
        return 0.5 * (d12 + d23 + d31)
    raise ValueError(
        f"Closed-form exact formula supports 1, 2, or 3 sites (got {k}); "
        "use `normalized_mean_width_mc` for k >= 4."
    )


def normalized_mean_width_mc(
    sites: Sequence[Sequence[float]],
    samples: int = 50000,
    seed: int = 42,
) -> float:
    """Monte Carlo estimate of normalized mean width for any finite site set in R^d.

    Computes `E_g[max_i <g, p_i> - min_i <g, p_i>] / sqrt(2 / pi)` where `g ~ N(0, I_d)`.
    Because `E[|<g, v>|] = sqrt(2 / pi) * ||v||_2`, this normalization agrees identically
    with `||p1 - p2||_2` for 2 sites and half-perimeter for 3 sites in ANY dimension `d`.
    """
    pts = _as_point_matrix(sites)
    if samples < 1:
        raise ValueError("samples must be >= 1")
    if pts.shape[0] == 1:
        return 0.0

    d = pts.shape[1]
    rng = np.random.default_rng(seed)
    unit_scale = math.sqrt(2.0 / math.pi)

    batch_size = min(samples, 20000)
    total_width = 0.0
    remaining = samples
    while remaining > 0:
        b = min(batch_size, remaining)
        g = rng.standard_normal(size=(b, d))
        proj = g @ pts.T  # shape (b, k)
        widths = np.max(proj, axis=1) - np.min(proj, axis=1)
        total_width += float(np.sum(widths))
        remaining -= b

    return (total_width / samples) / unit_scale


def build_unit_orthonormal_tripod() -> TripodGeometry:
    """Construct the 3-arm orthonormal unit tripod: origin 0 + basis tips e1, e2, e3 in R^3.

    Properties:
      - Arm lengths `||e_i - 0||_2 = 1.0`.
      - Squared pairwise tip distances `||e_i - e_j||_2^2 = 2.0` (exact isometric
        embedding of the 3-arm unit tree metric into squared Euclidean distance `L_2^2`).
      - Euclidean tip distances `||e_i - e_j||_2 = sqrt(2) ~= 1.414214`.
      - Triangle perimeter `3 * sqrt(2) ~= 4.242641`; normalized mean width `1.5 * sqrt(2)`.
    """
    origin = np.zeros(3, dtype=np.float64)
    tips = np.eye(3, dtype=np.float64)
    arm_lengths = tuple(float(np.linalg.norm(tips[i] - origin)) for i in range(3))
    pairs = [(0, 1), (1, 2), (2, 0)]
    dists = tuple(float(np.linalg.norm(tips[i] - tips[j])) for i, j in pairs)
    sq_dists = tuple(float(np.sum((tips[i] - tips[j]) ** 2)) for i, j in pairs)
    perimeter = float(sum(dists))
    mean_width = normalized_mean_width_exact(tips)
    rate = 8.0 / 3.0
    return TripodGeometry(
        name="orthonormal_unit_tripod",
        origin=tuple(float(x) for x in origin),
        tips=tuple(tuple(float(x) for x in row) for row in tips),
        arm_lengths=arm_lengths,
        pairwise_tip_distances=dists,
        squared_tip_distances=sq_dists,
        triangle_perimeter=perimeter,
        normalized_mean_width=mean_width,
        shared_label_rate=rate,
        ratio_perimeter_to_rate=perimeter / rate,
    )


def build_family379_distance2_tripod() -> TripodGeometry:
    """Construct a Euclidean equilateral-triangle proxy for Family 379's distance-2 tripod tips.

    IMPORTANT GEOMETRIC DISTINCTION:
      - In OpenAI's Family 379 manuscript, a 3-arm unit tripod (origin at distance 1 from each tip
        with pairwise tip distance 2) is a **non-Euclidean CAT(0) metric tree** — it CANNOT embed
        isometrically in Euclidean/Hilbert space (where Euclidean mean width of any triangle gives
        perimeter / mean_width = 2, never 9/4).
      - Here we place the 3 tips at `sqrt(2) * e_1, sqrt(2) * e_2, sqrt(2) * e_3` in R^3 strictly
        as a Euclidean triangle proxy matching ONLY the pairwise tip distances (`||t_i - t_j||_2 = 2`,
        triangle perimeter `6.0`, Euclidean normalized mean width `3.0`), at the cost of Euclidean
        arm length `sqrt(2) != 1`.
      - The ratio `6 / (8/3) = 9/4 = 2.25` uses the manuscript's hardcoded non-Euclidean CAT(0)
        shared-label rate `8/3` rather than deriving `9/4` from Euclidean geometry alone.
    """
    origin = np.zeros(3, dtype=np.float64)
    tips = math.sqrt(2.0) * np.eye(3, dtype=np.float64)
    arm_lengths = tuple(float(np.linalg.norm(tips[i] - origin)) for i in range(3))
    pairs = [(0, 1), (1, 2), (2, 0)]
    dists = tuple(float(np.linalg.norm(tips[i] - tips[j])) for i, j in pairs)
    sq_dists = tuple(float(np.sum((tips[i] - tips[j]) ** 2)) for i, j in pairs)
    perimeter = float(sum(dists))
    mean_width = normalized_mean_width_exact(tips)
    rate = 8.0 / 3.0
    return TripodGeometry(
        name="family379_distance2_tripod",
        origin=tuple(float(x) for x in origin),
        tips=tuple(tuple(float(x) for x in row) for row in tips),
        arm_lengths=arm_lengths,
        pairwise_tip_distances=dists,
        squared_tip_distances=sq_dists,
        triangle_perimeter=perimeter,
        normalized_mean_width=mean_width,
        shared_label_rate=rate,
        ratio_perimeter_to_rate=perimeter / rate,
    )


# ---------------------------------------------------------------------------
# 2. 3-Tensor Operations, Flattening Ranks & Strassen Spectrum Semiring Axioms
# ---------------------------------------------------------------------------


def tensor_flattenings(tensor: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the three matrix unfoldings `(M1, M2, M3)` of a 3-tensor `(d1, d2, d3)`.

    - `M1` has shape `(d1, d2 * d3)` (mode-1 rows)
    - `M2` has shape `(d2, d1 * d3)` (mode-2 rows)
    - `M3` has shape `(d3, d1 * d2)` (mode-3 rows)
    """
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D tensor, got shape {arr.shape}")
    d1, d2, d3 = arr.shape
    m1 = arr.reshape(d1, d2 * d3)
    m2 = np.transpose(arr, (1, 0, 2)).reshape(d2, d1 * d3)
    m3 = np.transpose(arr, (2, 0, 1)).reshape(d3, d1 * d2)
    return m1, m2, m3


def flattening_ranks(tensor: np.ndarray, tol: float = 1e-10) -> Tuple[int, int, int]:
    """Compute exact SVD matrix ranks `(r1, r2, r3)` of all 3 mode unfoldings.

    Every flattening rank is a lower bound on border rank, asymptotic rank, and exact
    tensor rank: `max(r1, r2, r3) <= R_asymptotic(T) <= R_border(T) <= R(T)`.
    """
    m1, m2, m3 = tensor_flattenings(tensor)
    return (
        int(np.linalg.matrix_rank(m1, tol=tol)),
        int(np.linalg.matrix_rank(m2, tol=tol)),
        int(np.linalg.matrix_rank(m3, tol=tol)),
    )


def tensor_direct_sum(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Strassen direct sum `T1 (+) T2` placing `T1` and `T2` in disjoint diagonal blocks."""
    a = np.asarray(t1, dtype=np.float64)
    b = np.asarray(t2, dtype=np.float64)
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError("Both inputs must be 3-tensors")
    out = np.zeros(
        (a.shape[0] + b.shape[0], a.shape[1] + b.shape[1], a.shape[2] + b.shape[2]),
        dtype=np.float64,
    )
    out[: a.shape[0], : a.shape[1], : a.shape[2]] = a
    out[a.shape[0] :, a.shape[1] :, a.shape[2] :] = b
    return out


def tensor_kronecker_product(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Strassen Kronecker product `T1 (x) T2` with shape `(a1*a2, b1*b2, c1*c2)`."""
    a = np.asarray(t1, dtype=np.float64)
    b = np.asarray(t2, dtype=np.float64)
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError("Both inputs must be 3-tensors")
    prod = np.einsum("ijk,lmn->iljmkn", a, b)
    return prod.reshape(a.shape[0] * b.shape[0], a.shape[1] * b.shape[1], a.shape[2] * b.shape[2])


def reconstruct_from_cp(
    u_factors: np.ndarray,
    v_factors: np.ndarray,
    w_factors: np.ndarray,
) -> np.ndarray:
    """Reconstruct a 3-tensor `sum_{l=0}^{R-1} u_l (x) v_l (x) w_l` from rank-R CP factors.

    Factor arrays have shapes `(R, d1)`, `(R, d2)`, and `(R, d3)`.
    """
    u = np.asarray(u_factors, dtype=np.float64)
    v = np.asarray(v_factors, dtype=np.float64)
    w = np.asarray(w_factors, dtype=np.float64)
    if not (u.ndim == v.ndim == w.ndim == 2 and u.shape[0] == v.shape[0] == w.shape[0]):
        raise ValueError(f"Incompatible CP factor shapes: {u.shape}, {v.shape}, {w.shape}")
    return np.einsum("ri,rj,rk->ijk", u, v, w)


# ---------------------------------------------------------------------------
# 3. Canonical Concrete 3-Tensors: Unit <r>, Matmul <2,2,2>, and W-state
# ---------------------------------------------------------------------------


def build_unit_tensor(r: int) -> np.ndarray:
    """Build the identity diagonal unit tensor `<r>` of shape `(r, r, r)`.

    `<r> = sum_{i=0}^{r-1} e_i (x) e_i (x) e_i`.
    Satisfies `flattening_ranks = (r, r, r)`, `R(<r>) = R_border(<r>) = R_asym(<r>) = r`.
    """
    if r < 1:
        raise ValueError(f"Unit tensor rank r must be >= 1, got {r}")
    t = np.zeros((r, r, r), dtype=np.float64)
    idx = np.arange(r)
    t[idx, idx, idx] = 1.0
    return t


def build_matmul_tensor(n: int, m: int, p: int) -> np.ndarray:
    """Build the exact matrix multiplication 3-tensor `<n, m, p>` of shape `(n*m, m*p, n*p)`.

    Contracting `T` with flattened `A` (`n x m`) and `B` (`m x p`) yields flattened `C = A @ B`:
        `C[i, k] = sum_{j=0}^{m-1} A[i, j] * B[j, k]`
    so `T[i*m + j, j*p + k, i*p + k] = 1`.
    """
    if min(n, m, p) < 1:
        raise ValueError(f"Matmul dimensions must be >= 1, got {(n, m, p)}")
    t = np.zeros((n * m, m * p, n * p), dtype=np.float64)
    for i in range(n):
        for j in range(m):
            for k in range(p):
                t[i * m + j, j * p + k, i * p + k] = 1.0
    return t


def strassen_2x2_cp_factors() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact rank-7 CP decomposition of the 2x2 matrix multiplication tensor `<2, 2, 2>`.

    Row ordering for 2x2 matrices is row-major: `[11, 12, 21, 22]`.
    The 7 Strassen products `M1..M7`:
      M1 = (A11 + A22)(B11 + B22)
      M2 = (A21 + A22)(B11)
      M3 = (A11)(B12 - B22)
      M4 = (A22)(B21 - B11)
      M5 = (A11 + A12)(B22)
      M6 = (A21 - A11)(B11 + B12)
      M7 = (A12 - A22)(B21 + B22)
    Output combinations:
      C11 = M1 + M4 - M5 + M7
      C12 = M3 + M5
      C21 = M2 + M4
      C22 = M1 - M2 + M3 + M6
    """
    u = np.array(
        [
            [1, 0, 0, 1],   # M1: A11 + A22
            [0, 0, 1, 1],   # M2: A21 + A22
            [1, 0, 0, 0],   # M3: A11
            [0, 0, 0, 1],   # M4: A22
            [1, 1, 0, 0],   # M5: A11 + A12
            [-1, 0, 1, 0],  # M6: A21 - A11
            [0, 1, 0, -1],  # M7: A12 - A22
        ],
        dtype=np.float64,
    )
    v = np.array(
        [
            [1, 0, 0, 1],   # M1: B11 + B22
            [1, 0, 0, 0],   # M2: B11
            [0, 1, 0, -1],  # M3: B12 - B22
            [-1, 0, 1, 0],  # M4: B21 - B11
            [0, 0, 0, 1],   # M5: B22
            [1, 1, 0, 0],   # M6: B11 + B12
            [0, 0, 1, 1],   # M7: B21 + B22
        ],
        dtype=np.float64,
    )
    w = np.array(
        [
            [1, 0, 0, 1],   # M1 -> C11 + C22
            [0, 0, 1, -1],  # M2 -> C21 - C22
            [0, 1, 0, 1],   # M3 -> C12 + C22
            [1, 0, 1, 0],   # M4 -> C11 + C21
            [-1, 1, 0, 0],  # M5 -> -C11 + C12
            [0, 0, 0, 1],   # M6 -> C22
            [1, 0, 0, 0],   # M7 -> C11
        ],
        dtype=np.float64,
    )
    return u, v, w


def build_w_tensor() -> np.ndarray:
    """Build the 2x2x2 W-state tensor `W = e_100 + e_010 + e_001`.

    - Flattening ranks: `(2, 2, 2)`
    - Exact tensor rank: `3` (provably > 2 via non-diagonalizable slice pencil)
    - Border rank: `2` (explicit limit of rank-2 tensors `W_eps -> W` as `eps -> 0`)
    - Asymptotic rank: `2` (pinned between flattening rank 2 and border rank 2)
    """
    w = np.zeros((2, 2, 2), dtype=np.float64)
    w[1, 0, 0] = 1.0
    w[0, 1, 0] = 1.0
    w[0, 0, 1] = 1.0
    return w


def w_border_rank2_factors(eps: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Explicit rank-2 CP factors for `W_eps = (1/eps) * ((e0 + eps*e1)^(x3) - e0^(x3))`.

    For every `eps != 0`:
      - `W_eps` is a sum of EXACTLY 2 rank-1 tensors (`rank(W_eps) <= 2`).
      - `W_eps = W + eps*(e_110 + e_101 + e_011) + eps^2 * e_111`.
      - `||W_eps - W||_F = sqrt(3 * eps^2 + eps^4) -> 0` as `eps -> 0`.
    """
    if eps == 0.0:
        raise ValueError("eps must be nonzero for the rank-2 border approximation")
    scale = 1.0 / float(eps)
    u = np.array([[1.0, float(eps)], [1.0, 0.0]], dtype=np.float64)
    v = np.array([[1.0, float(eps)], [1.0, 0.0]], dtype=np.float64)
    w = np.array([[scale, scale * float(eps)], [-scale, 0.0]], dtype=np.float64)
    return u, v, w


def w_border_rank2_approx(eps: float) -> Tuple[np.ndarray, float]:
    """Return `(W_eps, frobenius_error)` for the explicit rank-2 border approximation of W."""
    u, v, w = w_border_rank2_factors(eps)
    approx = reconstruct_from_cp(u, v, w)
    exact = build_w_tensor()
    err = float(np.linalg.norm(approx - exact))
    return approx, err


def certify_w_exact_rank_gt_2() -> Dict[str, object]:
    """Algebraic slice-pencil certificate proving `R(W) > 2` (hence `R(W) = 3` exactly).

    Proof:
    Write the two mode-1 slices of `W`:
      `S0 = W[0, :, :] = [[0, 1], [1, 0]]` (invertible, `det = -1`)
      `S1 = W[1, :, :] = [[1, 0], [0, 0]]` (rank 1)
    Any rank-2 tensor `sum_{l=1}^2 a_l (x) b_l (x) c_l` whose first slice `S0` is
    invertible must satisfy `S0^{-1} S1` being diagonalizable over the algebraic closure
    (because both `S0` and `S1` are simultaneously diagonalized by the invertible
    bases `[b_1, b_2]` and `[c_1, c_2]`).
    Here `J = S0^{-1} S1 = [[0, 0], [1, 0]]` is a non-zero nilpotent Jordan block
    (`J != 0` yet `J^2 = 0`), which is NOT diagonalizable over ANY field!
    Hence `R(W) >= 3`, and the 3-term definition gives `R(W) = 3` exactly.
    """
    w = build_w_tensor()
    s0 = w[0, :, :]
    s1 = w[1, :, :]
    det_s0 = float(np.linalg.det(s0))
    j_mat = np.linalg.solve(s0, s1)
    j_sq = j_mat @ j_mat
    is_nonzero = bool(np.linalg.norm(j_mat) > 1e-12)
    is_nilpotent = bool(np.linalg.norm(j_sq) < 1e-12)
    return {
        "slice_0_det": round(det_s0, 6),
        "slice_0_invertible": abs(det_s0) > 1e-12,
        "pencil_matrix_S0inv_S1": j_mat.tolist(),
        "is_nonzero": is_nonzero,
        "is_nilpotent_square_zero": is_nilpotent,
        "non_diagonalizable_certificate": bool(abs(det_s0) > 1e-12 and is_nonzero and is_nilpotent),
        "proved_exact_rank": 3,
    }


def verify_flattening_spectrum_axioms() -> Dict[str, object]:
    """Empirically verify Strassen's asymptotic spectrum semiring axioms for flattenings.

    Checks on `<2>`, `<3>`, `W`, and `<2, 2, 2>`:
      1. Additivity under direct sum: `rank_i(T1 (+) T2) == rank_i(T1) + rank_i(T2)`
      2. Multiplicativity under Kronecker product: `rank_i(T1 (x) T2) == rank_i(T1) * rank_i(T2)`
      3. Normalization on unit tensors: `rank_i(<r>) == r`
    """
    u2 = build_unit_tensor(2)
    u3 = build_unit_tensor(3)
    w = build_w_tensor()
    mm2 = build_matmul_tensor(2, 2, 2)

    r_u2 = flattening_ranks(u2)
    r_u3 = flattening_ranks(u3)
    r_w = flattening_ranks(w)
    r_mm2 = flattening_ranks(mm2)

    # Direct sum: W (+) <3>
    r_sum_w_u3 = flattening_ranks(tensor_direct_sum(w, u3))
    additivity_ok = r_sum_w_u3 == tuple(a + b for a, b in zip(r_w, r_u3))

    # Kronecker product: W (x) <2> and <2,2,2> (x) W
    r_prod_w_u2 = flattening_ranks(tensor_kronecker_product(w, u2))
    r_prod_mm2_w = flattening_ranks(tensor_kronecker_product(mm2, w))
    multiplicativity_ok = (
        r_prod_w_u2 == tuple(a * b for a, b in zip(r_w, r_u2))
        and r_prod_mm2_w == tuple(a * b for a, b in zip(r_mm2, r_w))
    )

    normalization_ok = (r_u2 == (2, 2, 2)) and (r_u3 == (3, 3, 3))

    return {
        "unit_2_ranks": list(r_u2),
        "unit_3_ranks": list(r_u3),
        "w_plus_unit3_ranks": list(r_sum_w_u3),
        "w_kron_unit2_ranks": list(r_prod_w_u2),
        "mm2_kron_w_ranks": list(r_prod_mm2_w),
        "additivity_verified": additivity_ok,
        "multiplicativity_verified": multiplicativity_ok,
        "normalization_verified": normalization_ok,
        "all_axioms_verified": bool(additivity_ok and multiplicativity_ok and normalization_ok),
    }


# ---------------------------------------------------------------------------
# 4. Structured Track 1 Experiment Runner
# ---------------------------------------------------------------------------


def run_track1_experiments(mc_samples: int = 40000, seed: int = 42) -> Dict[str, object]:
    """Run all Track 1 Asymptotic Spectrum & Hilbert Mean-Width experiments.

    Returns a clean JSON-serializable summary dict with exact measured metrics.
    """
    # 1. Hilbert mean-width validation (2-site segment, 3-site triangle, tripods)
    seg_pts = [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]  # length 5.0
    tri_pts = [[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]]  # 3-4-5 right triangle, half-perim = 6.0
    seg_exact = normalized_mean_width_exact(seg_pts)
    seg_mc = normalized_mean_width_mc(seg_pts, samples=mc_samples, seed=seed)
    tri_exact = normalized_mean_width_exact(tri_pts)
    tri_mc = normalized_mean_width_mc(tri_pts, samples=mc_samples, seed=seed + 1)

    unit_tripod = build_unit_orthonormal_tripod()
    f379_tripod = build_family379_distance2_tripod()
    f379_mc = normalized_mean_width_mc(f379_tripod.tips, samples=mc_samples, seed=seed + 2)
    unit_4site_mc = normalized_mean_width_mc(
        [unit_tripod.origin, *unit_tripod.tips], samples=mc_samples, seed=seed + 3
    )

    # 2. Concrete 3-tensors: <r>, <2,2,2>, W
    unit_4 = build_unit_tensor(4)
    r_unit4 = flattening_ranks(unit_4)

    mm2 = build_matmul_tensor(2, 2, 2)
    r_mm2 = flattening_ranks(mm2)
    su, sv, sw = strassen_2x2_cp_factors()
    mm2_strassen = reconstruct_from_cp(su, sv, sw)
    strassen_max_err = float(np.max(np.abs(mm2 - mm2_strassen)))

    w_tensor = build_w_tensor()
    r_w = flattening_ranks(w_tensor)
    w_cert = certify_w_exact_rank_gt_2()
    border_decay: List[Dict[str, float]] = []
    for eps in [1e-1, 1e-2, 1e-3, 1e-4, 1e-6]:
        _, err = w_border_rank2_approx(eps)
        theoretical = math.sqrt(3.0 * (eps ** 2) + (eps ** 4))
        border_decay.append(
            {
                "eps": eps,
                "frobenius_error": err,
                "theoretical_error": theoretical,
                "relative_diff": abs(err - theoretical) / theoretical,
            }
        )

    spectrum_axioms = verify_flattening_spectrum_axioms()

    profiles = [
        TensorRankProfile(
            name="unit_<4>",
            shape=unit_4.shape,
            flattening_ranks=r_unit4,
            flattening_lower_bound=max(r_unit4),
            exact_rank=4,
            border_rank=4,
            asymptotic_rank=4.0,
            implied_exponent_lower=1.0,
            implied_exponent_upper=1.0,
            notes="Diagonal identity tensor <r>: all rank notions coincide at r.",
        ),
        TensorRankProfile(
            name="matmul_<2,2,2>",
            shape=mm2.shape,
            flattening_ranks=r_mm2,
            flattening_lower_bound=max(r_mm2),
            exact_rank=7,
            border_rank=7,
            asymptotic_rank=2.0 ** 2.25,
            implied_exponent_lower=math.log2(max(r_mm2)),
            implied_exponent_upper=math.log2(7.0),
            notes=(
                "Flattenings prove only R >= 4 (omega >= 2.0); Strassen proves R <= 7 "
                "(omega <= log2 7 ~= 2.8074); Family 379 claims asymptotic rank 2^(9/4) ~= 4.7568."
            ),
        ),
        TensorRankProfile(
            name="w_state_2x2x2",
            shape=w_tensor.shape,
            flattening_ranks=r_w,
            flattening_lower_bound=max(r_w),
            exact_rank=3,
            border_rank=2,
            asymptotic_rank=2.0,
            implied_exponent_lower=1.0,
            implied_exponent_upper=math.log2(3.0),
            notes=(
                "Concrete border-rank separation: border_rank = 2 < exact_rank = 3 "
                "(mirrors why VPBar != VP requires closure handling in algebraic complexity)."
            ),
        ),
    ]

    return {
        "track": "track1_asymptotic_spectrum",
        "hilbert_mean_width": {
            "segment_3_4_5": {
                "exact": round(seg_exact, 6),
                "mc_estimate": round(seg_mc, 6),
                "mc_rel_error": round(abs(seg_mc - seg_exact) / seg_exact, 6),
            },
            "triangle_3_4_5": {
                "exact_half_perimeter": round(tri_exact, 6),
                "mc_estimate": round(tri_mc, 6),
                "mc_rel_error": round(abs(tri_mc - tri_exact) / tri_exact, 6),
            },
            "orthonormal_unit_tripod": {
                "arm_lengths": list(unit_tripod.arm_lengths),
                "pairwise_tip_distances": [round(d, 6) for d in unit_tripod.pairwise_tip_distances],
                "squared_tip_distances": [round(d, 6) for d in unit_tripod.squared_tip_distances],
                "triangle_perimeter": round(unit_tripod.triangle_perimeter, 6),
                "normalized_mean_width_tips": round(unit_tripod.normalized_mean_width, 6),
                "mc_mean_width_4sites_with_origin": round(unit_4site_mc, 6),
            },
            "family379_distance2_tripod": {
                "pairwise_tip_distances": [round(d, 6) for d in f379_tripod.pairwise_tip_distances],
                "triangle_perimeter": round(f379_tripod.triangle_perimeter, 6),
                "normalized_mean_width": round(f379_tripod.normalized_mean_width, 6),
                "mc_mean_width": round(f379_mc, 6),
                "shared_label_rate": round(f379_tripod.shared_label_rate, 6),
                "omega_ratio_6_over_8_thirds": round(f379_tripod.ratio_perimeter_to_rate, 6),
            },
        },
        "tensor_catalog": [
            {
                "name": p.name,
                "shape": list(p.shape),
                "flattening_ranks": list(p.flattening_ranks),
                "flattening_lower_bound": p.flattening_lower_bound,
                "exact_rank": p.exact_rank,
                "border_rank": p.border_rank,
                "asymptotic_rank": round(p.asymptotic_rank, 6),
                "implied_exponent_lower": round(p.implied_exponent_lower, 6),
                "implied_exponent_upper": round(p.implied_exponent_upper, 6),
                "notes": p.notes,
            }
            for p in profiles
        ],
        "matmul_2x2_strassen_verification": {
            "cp_rank": 7,
            "max_abs_reconstruction_error": strassen_max_err,
            "exact_reconstruction": strassen_max_err == 0.0,
            "log2_7": round(math.log2(7.0), 6),
            "flattening_bound_log2_4": 2.0,
            "family379_claimed_omega": 2.25,
        },
        "w_tensor_border_vs_exact": {
            "flattening_ranks": list(r_w),
            "exact_rank_certificate": w_cert,
            "border_rank2_decay": border_decay,
            "strict_gap_border_lt_exact": True,
        },
        "spectrum_semiring_axioms": spectrum_axioms,
    }
