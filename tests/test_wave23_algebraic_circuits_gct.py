"""Fast (< 2.0s) verification suite for Wave 23 (H-243 .. H-252):
- H-243: Unshifted partial derivatives dim(d^{<=k} f) — Det_n == Perm_n = C(n,k)^2 & Waring collapse
- H-244: Shifted partial derivatives dim(x^{<=ell} * d^{=k} f) — Kayal-GKKS barrier & Perm_3 > Det_3 at k=1
- H-245: Fischer minimal Waring identities (4 cubes, 8 4th powers), Catalecticant ranks & Glynn 2^{n-1} formula
- H-246: Grenet's exact division-free 7x7 reduction det_7(M(X)) == Perm_3(X) & dc(Perm_2) = 2
- H-247: Mignon-Ressayre exact Hessian rank n^2 at Perm_n singular point X_0 & 2m on Det_m rank-(m-1) points
- H-248: Nisan non-commutative ABP exact Hankel ranks (IMM=2, Palindrome=2^k, ncDet=ncPerm=C(n,k))
- H-249: Strassen truncated power-series division elimination & Newton-Girard det(I - tX) over Q
- H-250: GCT Lie-algebra stabilizer dimensions Stab(Det_n) vs. Stab(Perm_n) for n=2,3,4
- H-251: Deterministic Klivans-Spielman Kronecker PIT (nonzero, adversarial collision, & 10 zero identities)
- H-252: Exact B_2 vs. monotone circuit verification (T_2^4 r=5 UNSAT / r=7 SAT & optimal 9-gate B_2 MAJ_5)
- Integrity & schema verification of live-generated `data/campaign_200/wave_23.json`
"""

from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from pathlib import Path

from pnp_lab.case_studies.algebraic.wave23_algebraic_circuits_gct import (
    GRENET_7X7_SPEC,
    MAJ5_OPTIMAL_9GATE_B2,
    MAJ5_OPTIMAL_10GATE_MON,
    P1,
    P2,
    build_depth3_sps_poly_n9_deg3,
    build_det_or_perm_poly,
    build_elem_sym_poly,
    build_grenet_7x7_matrix,
    build_imm_2_n_poly,
    build_klivans_spielman_primes,
    build_nc_det_or_perm,
    build_nc_imm_2_n,
    build_nc_palindrome,
    build_nontrivial_zero_identities,
    build_nw_3_3_poly,
    build_perm2_det2_matrix,
    build_waring_power_poly,
    catalecticant_matrix_rank,
    compute_partial_derivative_dims,
    compute_spd_dim,
    direct_det_I_minus_tX_coeffs,
    eval_normal_b2_circuit,
    eval_waring_sum_fraction,
    exact_det_int,
    exact_hessian_det_at_matrix,
    exact_hessian_perm_at_point,
    exact_perm_int,
    fischer_monomial_waring_identity,
    glynn_permanent_exact,
    klivans_spielman_pit,
    lie_stabilizer_dimensions,
    nc_hankel_rank_profile,
    newton_girard_det_I_minus_tX,
    poly_eval_mod_p,
    sparse_rank_mod_p,
    strassen_truncated_series_3var,
    symbolic_det_grenet_7x7,
    synth_normal_circuit_cdcl,
    verify_known_stabilizer_generators,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE23_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_23.json"


def test_h243_unshifted_partial_derivatives_det_perm_and_waring() -> None:
    for n, expected_eq in [
        (2, [1, 4, 1]),
        (3, [1, 9, 9, 1]),
        (4, [1, 16, 36, 16, 1]),
    ]:
        d_res = compute_partial_derivative_dims(build_det_or_perm_poly(n, False), n * n, n)
        p_res = compute_partial_derivative_dims(build_det_or_perm_poly(n, True), n * n, n)
        assert d_res["dim_exact_order"] == expected_eq
        assert p_res["dim_exact_order"] == expected_eq
        assert d_res["dim_le_order"] == p_res["dim_le_order"]

    w3 = compute_partial_derivative_dims(build_waring_power_poly(4, 3), 4, 3)
    assert w3["dim_exact_order"] == [1, 1, 1, 1]
    assert w3["dim_le_order"] == [1, 2, 3, 4]

    e3 = compute_partial_derivative_dims(build_elem_sym_poly(6, 3), 6, 3)
    assert e3["dim_exact_order"] == [1, 6, 6, 1]

    imm23, nv = build_imm_2_n_poly(3)
    assert nv == 8
    assert compute_partial_derivative_dims(imm23, nv, 3)["dim_exact_order"] == [1, 8, 8, 1]


def test_h244_shifted_partial_derivatives_det3_vs_perm3_and_sps() -> None:
    det3 = build_det_or_perm_poly(3, False)
    perm3 = build_det_or_perm_poly(3, True)
    nw33 = build_nw_3_3_poly()
    sps1 = build_depth3_sps_poly_n9_deg3(1, seed=2311)

    d_11 = compute_spd_dim(det3, 9, 1, 1)
    p_11 = compute_spd_dim(perm3, 9, 1, 1)
    assert d_11["total_spd_dim"] == 74 and d_11["dim_by_shift_deg"] == {"0": 9, "1": 65}
    assert p_11["total_spd_dim"] == 86 and p_11["dim_by_shift_deg"] == {"0": 9, "1": 77}
    assert p_11["total_spd_dim"] - d_11["total_spd_dim"] == 12

    # At (k=2, ell=1), d^{=2}(Det_3) == d^{=2}(Perm_3) == Span{x_{ij}} => identical SPD = 54
    assert compute_spd_dim(det3, 9, 2, 1)["total_spd_dim"] == 54
    assert compute_spd_dim(perm3, 9, 2, 1)["total_spd_dim"] == 54

    # Massive separation over depth-3 Sigma-Pi-Sigma at (k=1, ell=1)
    assert compute_spd_dim(nw33, 9, 1, 1)["total_spd_dim"] == 84
    assert compute_spd_dim(sps1, 9, 1, 1)["total_spd_dim"] < 35


def test_h245_waring_catalecticant_and_glynn_exact() -> None:
    rng = random.Random(1245)
    t3 = fischer_monomial_waring_identity(3)
    t4 = fischer_monomial_waring_identity(4)
    assert len(t3) == 4 and len(t4) == 8
    for _ in range(25):
        x3 = [rng.randint(-5, 5) for _ in range(3)]
        assert eval_waring_sum_fraction(t3, x3, 3) == Fraction(math.prod(x3), 1)
        x4 = [rng.randint(-5, 5) for _ in range(4)]
        assert eval_waring_sum_fraction(t4, x4, 4) == Fraction(math.prod(x4), 1)

    assert catalecticant_matrix_rank(build_det_or_perm_poly(3, False), 1)["catalecticant_rank"] == 9
    assert catalecticant_matrix_rank(build_det_or_perm_poly(3, True), 1)["catalecticant_rank"] == 9
    assert catalecticant_matrix_rank(build_det_or_perm_poly(4, False), 2)["catalecticant_rank"] == 36
    assert catalecticant_matrix_rank(build_det_or_perm_poly(4, True), 2)["catalecticant_rank"] == 36

    for n in (3, 4, 5, 6):
        mat = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)]
        g_val, n_terms = glynn_permanent_exact(mat)
        assert n_terms == (1 << (n - 1))
        assert g_val == exact_perm_int(mat)


def test_h246_grenet_7x7_exact_symbolic_and_integer() -> None:
    # Exact symbolic polynomial identity det_7(M(X)) == Perm_3(X) over Z[x11..x33]
    assert symbolic_det_grenet_7x7() == build_det_or_perm_poly(3, is_perm=True)
    # Zero minus signs, strictly {0, 1, x_{ij}}
    allowed = {"0", "1"} | {f"x{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)}
    assert len(GRENET_7X7_SPEC) == 7 and all(len(r) == 7 for r in GRENET_7X7_SPEC)
    assert all(tok in allowed for r in GRENET_7X7_SPEC for tok in r)

    rng = random.Random(1246)
    for _ in range(30):
        x3 = [[rng.randint(-12, 12) for _ in range(3)] for _ in range(3)]
        assert exact_det_int(build_grenet_7x7_matrix(x3)) == exact_perm_int(x3)
    for _ in range(30):
        x2 = [[rng.randint(-12, 12) for _ in range(2)] for _ in range(2)]
        assert exact_det_int(build_perm2_det2_matrix(x2)) == exact_perm_int(x2)


def test_h247_mignon_ressayre_hessian_ranks() -> None:
    for n in (2, 3, 4):
        x0 = [[1] * n for _ in range(n)]
        x0[0][0] = 1 - n
        assert exact_perm_int(x0) == 0
        flat = [v for row in x0 for v in row]
        r1 = sparse_rank_mod_p(exact_hessian_perm_at_point(n, flat, P1), P1)
        r2 = sparse_rank_mod_p(exact_hessian_perm_at_point(n, flat, P2), P2)
        assert r1 == r2 == n * n

    # Exact 2m Hessian rank on rank-(m-1) singular matrices of Det_m
    for m in (2, 3, 4, 5):
        diag_sing = [[1 if (i == j and i < m - 1) else 0 for j in range(m)] for i in range(m)]
        assert exact_det_int(diag_sing) == 0
        r1 = sparse_rank_mod_p(exact_hessian_det_at_matrix(diag_sing, P1), P1)
        r2 = sparse_rank_mod_p(exact_hessian_det_at_matrix(diag_sing, P2), P2)
        assert r1 == r2 == 2 * m


def test_h248_nisan_nc_abp_hankel_ranks() -> None:
    for n in (2, 3, 4):
        assert nc_hankel_rank_profile(build_nc_imm_2_n(n), n)["hankel_ranks"] == (
            [1] + [2] * (n - 1) + [1]
        )
        expected_binom = [math.comb(n, k) for k in range(n + 1)]
        p_det = nc_hankel_rank_profile(build_nc_det_or_perm(n, False), n)
        p_perm = nc_hankel_rank_profile(build_nc_det_or_perm(n, True), n)
        assert p_det["hankel_ranks"] == expected_binom
        assert p_perm["hankel_ranks"] == expected_binom
        assert p_det["total_abp_width"] == (1 << n)

    for k in (1, 2, 3, 4):
        prof = nc_hankel_rank_profile(build_nc_palindrome(k), 2 * k)
        assert prof["hankel_ranks"][k] == (1 << k)


def test_h249_strassen_division_elimination_and_newton_girard() -> None:
    ser = strassen_truncated_series_3var(max_d=5)
    assert ser["all_symbolic_identities_exact"] and ser["all_20_fraction_exact"]

    rng = random.Random(1249)
    for n in (2, 3, 4):
        for _ in range(5):
            mat = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(n)]
            ng, gates = newton_girard_det_I_minus_tX(mat)
            assert gates["var_divisions"] == 0
            assert ng == direct_det_I_minus_tX_coeffs(mat)
            assert ((-1) ** n) * ng[n] == Fraction(exact_det_int(mat), 1)


def test_h250_gct_lie_stabilizer_dimensions() -> None:
    expected = {
        2: (6, 7, 6, 7),
        3: (16, 17, 4, 5),
        4: (30, 31, 6, 7),
    }
    for n, (ds, dp, ps, pp) in expected.items():
        d_res = lie_stabilizer_dimensions(build_det_or_perm_poly(n, False), n * n)
        p_res = lie_stabilizer_dimensions(build_det_or_perm_poly(n, True), n * n)
        assert (d_res["dim_strict_stab"], d_res["dim_projective_stab"]) == (ds, dp)
        assert (p_res["dim_strict_stab"], p_res["dim_projective_stab"]) == (ps, pp)
        gen = verify_known_stabilizer_generators(n)
        assert gen["sl_offdiag_annihilates_Det"] is True
        assert gen["sl_offdiag_annihilates_Perm"] is False
        assert gen["diag_torus_annihilates_Det"] is True
        assert gen["diag_torus_annihilates_Perm"] is True


def test_h251_klivans_spielman_deterministic_pit() -> None:
    p6 = build_klivans_spielman_primes(6, 4, 8)
    p8 = build_klivans_spielman_primes(8, 4, 8)
    assert len(p6) == 22 and p6[-1] == 79
    assert len(p8) == 27 and p8[-1] == 103

    # Adversarial r=2,3 collision polynomial x_2 - x_0 caught deterministically at prime r=5
    adv = {(2,): 1, (0,): -1}
    is_zero, _q, wit = klivans_spielman_pit(
        lambda pt: poly_eval_mod_p(adv, pt, P1), 6, 4, p6, P1
    )
    assert is_zero is False and wit is not None and wit["prime_r"] == 5

    # Verify a representative subset of nontrivial zero identities (det2 mult & Strassen C00)
    identities = build_nontrivial_zero_identities()
    assert len(identities) == 10
    for item in (identities[0], identities[1], identities[3], identities[8]):
        primes = p6 if item["n"] == 6 else p8
        iz, _q, _w = klivans_spielman_pit(item["fn"], item["n"], 4, primes, P1)
        assert iz is True


def test_h252_b2_threshold_t24_and_maj5_exact() -> None:
    t2_4 = sum((1 << i) for i in range(16) if i.bit_count() >= 2)
    # Fast exact CDCL check: r=5 UNSAT (< 0.05s) and r=7 SAT (< 0.05s)
    st5, c5, _ = synth_normal_circuit_cdcl(4, t2_4, 5, basis="B2", symmetric_inputs=True)
    assert st5 == "UNSAT" and c5 is None
    st7, c7, _ = synth_normal_circuit_cdcl(4, t2_4, 7, basis="B2", symmetric_inputs=True)
    assert st7 == "SAT" and c7 is not None and eval_normal_b2_circuit(4, c7) == t2_4

    # Verify exact 9-gate B_2 circuit and 10-gate monotone circuit for MAJ_5 across all 32 inputs
    maj5 = sum((1 << i) for i in range(32) if i.bit_count() >= 3)
    assert len(MAJ5_OPTIMAL_9GATE_B2) == 9
    assert eval_normal_b2_circuit(5, MAJ5_OPTIMAL_9GATE_B2) == maj5
    assert len(MAJ5_OPTIMAL_10GATE_MON) == 10
    assert eval_normal_b2_circuit(5, MAJ5_OPTIMAL_10GATE_MON) == maj5
    # Verify multiplicative complexity == 3 (6 XOR + 3 non-XOR)
    non_xor = sum(1 for _, _, bits in MAJ5_OPTIMAL_9GATE_B2 if bits != (1, 1, 0))
    assert non_xor == 3


def test_wave23_json_schema_and_integrity() -> None:
    assert WAVE23_JSON.exists(), "data/campaign_200/wave_23.json must exist"
    data = json.loads(WAVE23_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_23"
    assert data["campaign"] == "campaign_200"
    assert data["hypothesis_range"] == "H-243 .. H-252"
    assert data["hypotheses_count"] == 10
    assert len(data["hypotheses"]) == 10
    assert len(data["spawned_questions"]) == 3

    expected_ids = [f"H-{i}" for i in range(243, 253)]
    assert [h["id"] for h in data["hypotheses"]] == expected_ids

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    counts: dict[str, int] = {}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        counts[h["status"]] = counts.get(h["status"], 0) + 1
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) > 0
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 30
        assert h["elapsed_s"] >= 0.0
    assert data["verdict_counts"] == counts

    # Verify Lean-ready Grenet 7x7 matrix is saved in H-246
    h246 = [h for h in data["hypotheses"] if h["id"] == "H-246"][0]
    assert h246["metrics"]["grenet_7x7_symbolic_matrix"] == GRENET_7X7_SPEC

    # Verify H-252 D(4)=168 exhaustive certification and MAJ_5 9 < 10 threshold in JSON
    h252 = [h for h in data["hypotheses"] if h["id"] == "H-252"][0]
    assert h252["metrics"]["n4_exhaustive_D4_168"]["certified_L_B2_eq_L_mon_funcs"] == 168
    assert h252["metrics"]["n4_exhaustive_D4_168"]["strict_beats_at_n4"] == 0
    assert h252["metrics"]["n5_MAJ5"]["L_B2_exact"] == 9
    assert h252["metrics"]["n5_MAJ5"]["L_U2_exact"] == 10
    assert h252["metrics"]["n5_MAJ5"]["L_mon_exact"] == 10
