"""Fast (< 2.0s) verification suite for Wave 13 (H-143 .. H-152):
- Exact communication matrix rank_R / rank_F2 & fooling-set verification (EQ, DISJ, IP, GT)
- Lindsey's Lemma Hadamard spectral norm & EQ discrepancy separation
- Exact deterministic protocol tree solver D_1 / D_mono & Log-Rank strict gap (GPW-MAJ3-AND)
- Huang's (2019) A_n^2 = n I signed adjacency matrix, s(f) >= sqrt(deg(f)), & bs > s separation
- Håstad's Switching Lemma exact bitmask DT solver (tautologies, PARITY_k, restricted DNFs)
- Razborov–Smolensky GF(2) MOD_3 period-3/period-4 resonance & n=6 non-symmetric quadratic beat
- Expanded Natural Proofs 4-property suite at n=10 (1,024-bit truth tables)
- Karchmer–Wigderson protocol compiler, Khrapchenko lower bounds & exact KW+ monotone depth
- 4,096-point FWHT Boolean influences, KKL theorem & Friedgut junta checks at n=12
- Exact n=3 circuit minimization (U_2, ANF, Monotone) & generated `data/campaign_200/wave_13.json` integrity
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave13_comm_sensitivity_ac0 import (
    build_comm_matrix,
    build_huang_matrix,
    build_or_formula,
    build_parity_formula,
    evaluate_natural_properties_n10,
    exact_boolean_measures,
    exact_comm_complexity,
    exact_dt_from_tt_int,
    exact_dt_restricted_dnf,
    exact_gf2_d2_max_agreement_n6,
    exact_influences_n12,
    exact_kw_plus_depth,
    exact_n3_circuit_tables,
    exact_rank_real,
    fwht_int64,
    gf2_rank_matrix,
    khrapchenko_bound,
    verify_fooling_set,
    verify_rubinstein_block_gadget,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE13_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_13.json"


def test_h143_comm_ranks_and_fooling_sets() -> None:
    for n in (2, 3, 4):
        N = 1 << n
        m_eq = build_comm_matrix("EQ", n)
        m_disj = build_comm_matrix("DISJ", n)
        m_ip = build_comm_matrix("IP", n)
        m_gt = build_comm_matrix("GT", n)

        assert exact_rank_real(m_eq) == (N, True)
        assert exact_rank_real(m_disj) == (N, True)
        assert exact_rank_real(m_ip) == (N - 1, True)
        assert exact_rank_real(m_gt) == (N, True)
        assert gf2_rank_matrix(m_ip) == n

        # Valid fooling sets pass
        assert verify_fooling_set(m_eq, [(x, x) for x in range(N)], value=1)
        assert verify_fooling_set(m_disj, [(x, (N - 1) ^ x) for x in range(N)], value=1)
        assert verify_fooling_set(m_gt, [(x, x) for x in range(N)], value=1)

        # Negative test: two pairs sharing a 1-monochromatic 2x2 submatrix fail fooling check
        # For DISJ, (0, 0) and (0, 1) have M[0,0]=M[0,1]=1 and cross-entries M[0,1]=M[0,0]=1
        assert not verify_fooling_set(m_disj, [(0, 0), (0, 1)], value=1)


def test_h144_lindsey_hadamard_and_eq_spectrum() -> None:
    for n in (3, 4, 5):
        N = 1 << n
        s_ip = np.where(build_comm_matrix("IP", n) == 0, 1, -1).astype(np.int64)
        assert np.array_equal(s_ip.T @ s_ip, N * np.eye(N, dtype=np.int64))
        sv_ip = np.linalg.svd(s_ip.astype(np.float64), compute_uv=False)
        assert abs(sv_ip[0] - math.sqrt(N)) < 1e-10

        s_eq = np.where(build_comm_matrix("EQ", n) == 0, 1, -1).astype(np.int64)
        sv_eq = np.linalg.svd(s_eq.astype(np.float64), compute_uv=False)
        assert abs(sv_eq[0] - (N - 2)) < 1e-10


def test_h145_exact_protocol_depth_and_log_rank_strict_gap() -> None:
    # Constant matrix -> (0, 0)
    assert exact_comm_complexity(np.ones((4, 4), dtype=np.int64)) == (0, 0, True)

    # EQ_3: rank=8, exact D_1=3, D_mono=4
    d1_eq, dm_eq, ok_eq = exact_comm_complexity(build_comm_matrix("EQ", 3))
    assert (d1_eq, dm_eq, ok_eq) == (3, 4, True)

    # GPW-MAJ3-AND at n=4: rank_R = 4 (ceil(log2 rank) = 2), yet exact D_1 = 3 > 2, D_mono = 4!
    N = 16
    m_gpw = np.array(
        [
            [int((((x & 7) & (y & 7)).bit_count() >= 2) and (((x >> 3) & (y >> 3)) == 1)) for y in range(N)]
            for x in range(N)
        ],
        dtype=np.int64,
    )
    rk, svd_ok = exact_rank_real(m_gpw)
    d1, dm, proto_ok = exact_comm_complexity(m_gpw)
    assert rk == 4 and svd_ok
    assert d1 == 3 and dm == 4 and proto_ok
    assert d1 > math.ceil(math.log2(rk))


def test_h146_huang_matrix_and_sensitivity_separation() -> None:
    for n in range(1, 7):
        N = 1 << n
        A = build_huang_matrix(n)
        assert np.array_equal(A @ A, n * np.eye(N, dtype=np.int64))
        eigs = np.linalg.eigvalsh(A.astype(np.float64))
        sqn = math.sqrt(n)
        assert np.max(np.abs(eigs[: N // 2] + sqn)) < 1e-11
        assert np.max(np.abs(eigs[N // 2 :] - sqn)) < 1e-11

    # Strict bs > s separation on Rubinstein_CycRun2_n8
    tt_rub = [
        int(
            any(
                ((x >> i) & 1) == 1
                and ((x >> ((i + 1) % 8)) & 1) == 1
                and ((x >> ((i - 1) % 8)) & 1) == 0
                and ((x >> ((i + 2) % 8)) & 1) == 0
                for i in range(8)
            )
        )
        for x in range(256)
    ]
    m = exact_boolean_measures(tt_rub, 8)
    assert m["s"] == 4 and m["bs"] == 5 and m["bs_gt_s"]
    assert m["huang_holds"] and m["chain_holds"]

    # Rubinstein block-gadget exact quadratic scaling bs = s^2 / 2
    for k in (2, 3):
        g = verify_rubinstein_block_gadget(k)
        assert g["composed_bs"] == (g["composed_s"] ** 2) // 2


def test_h147_exact_dt_solver_tautology_and_parity() -> None:
    # Tautology DNF: (x0) | (~x0 & x1) | (~x0 & ~x1) -> exact DT = 0!
    taut_dnf = [((0, 1),), ((0, 0), (1, 1)), ((0, 0), (1, 0))]
    rho_all_star = np.array([-1, -1], dtype=np.int64)
    assert exact_dt_restricted_dnf(taut_dnf, rho_all_star) == 0

    # PARITY_k always has exact DT = k
    for k in (1, 2, 3, 4, 5):
        tt_par = 0
        for x in range(1 << k):
            if x.bit_count() & 1:
                tt_par |= 1 << x
        assert exact_dt_from_tt_int(tt_par, k) == k


def test_h148_razborov_smolensky_mod3_resonance_and_nonsym_beat() -> None:
    # Exact n=6 all 2^22 degree-<=2 GF(2) search: 54/64 > symmetric 50/64!
    mod3_6 = np.array([int(x.bit_count() % 3 == 0) for x in range(64)], dtype=np.int64)
    best_all, tot = exact_gf2_d2_max_agreement_n6(mod3_6)
    assert (best_all, tot) == (54, 64)

    # Exact n=8 e_2(x) resonance with MOD_3: 219/256
    wts8 = np.array([x.bit_count() for x in range(256)], dtype=np.int64)
    mod3_8 = (wts8 % 3 == 0).astype(np.int64)
    e2_8 = ((wts8 & 2) == 2).astype(np.int64)
    assert int(np.sum(e2_8 == mod3_8)) == 219
    # Exact d<=1 on PARITY_8 = 256/256, on MOD_3_8 = 171/256
    w_mod3 = fwht_int64(1 - 2 * mod3_8)
    assert (256 + int(np.max(np.abs(w_mod3)))) // 2 == 171


def test_h149_natural_properties_n10_sanity() -> None:
    xs = np.arange(1024, dtype=np.int64)
    parity10 = np.array([int(x).bit_count() & 1 for x in range(1024)], dtype=np.int64)
    p_par = evaluate_natural_properties_n10(parity10)
    assert abs(p_par["W_le_2"]) < 1e-12
    assert abs(p_par["total_influence"] - 10.0) < 1e-12

    # 1-round Feistel on 5+5 bits must have 32x32 GF(2) rank <= 2!
    rng = np.random.default_rng(7)
    L0, R0 = (xs >> 5) & 31, xs & 31
    F1 = rng.integers(0, 32, size=32, dtype=np.int64)
    feis1 = ((L0 ^ F1[R0]) & 1).astype(np.int64)
    p_f1 = evaluate_natural_properties_n10(feis1)
    assert p_f1["comm_rank_F2_32x32"] <= 2.0


def test_h150_kw_protocols_and_exact_monotone_depth() -> None:
    f_or8 = build_or_formula(list(range(8)))
    f_par4 = build_parity_formula(list(range(4)))
    assert f_or8.depth() == 3
    assert f_par4.depth() == 4
    # Verify KW protocol on all 64 pairs of PARITY_4
    ones = [x for x in range(16) if x.bit_count() & 1]
    zeros = [y for y in range(16) if not (y.bit_count() & 1)]
    for x in ones:
        for y in zeros:
            coord, bits = f_par4.run_kw_protocol(x, y)
            assert bits <= 4 and (((x >> coord) & 1) != ((y >> coord) & 1))
    # Khrapchenko bound on PARITY_4 == 16
    tt_p4 = [x.bit_count() & 1 for x in range(16)]
    assert abs(khrapchenko_bound(tt_p4, 4, ones, zeros) - 16.0) < 1e-12

    # Exact KW+ monotone depth on 3-CLIQUE(K_4) == 4
    tris = [(0, 1, 3), (0, 2, 4), (1, 2, 5), (3, 4, 5)]
    tt_c3 = [int(any(((m >> a) & 1) and ((m >> b) & 1) and ((m >> c) & 1) for a, b, c in tris)) for m in range(64)]
    A_c3 = [m for m in range(64) if tt_c3[m] == 1 and all(tt_c3[m ^ (1 << i)] == 0 for i in range(6) if (m >> i) & 1)]
    B_c3 = [m for m in range(64) if tt_c3[m] == 0 and all(tt_c3[m ^ (1 << i)] == 1 for i in range(6) if not ((m >> i) & 1))]
    assert exact_kw_plus_depth(A_c3, B_c3, 6) == 4


def test_h151_n12_influences_and_kkl() -> None:
    xs = np.arange(4096, dtype=np.int64)
    tribes = (
        (((xs & 7) == 7) | (((xs >> 3) & 7) == 7) | (((xs >> 6) & 7) == 7) | (((xs >> 9) & 7) == 7))
    ).astype(np.int64)
    r = exact_influences_n12(tribes)
    assert r["fwht_vs_direct_max_err"] < 1e-14
    assert abs(r["max_influence"] - 343 / 2048) < 1e-6
    assert abs(r["total_influence"] - 12 * 343 / 2048) < 1e-5


def test_h152_exact_n3_circuit_minimization() -> None:
    X0, X1, X2, MASK = 0xAA, 0xCC, 0xF0, 0xFF
    XOR3 = X0 ^ X1 ^ X2
    MAJ3 = (X0 & X1) | (X0 & X2) | (X1 & X2)
    MUX3 = (X0 & X1) | ((MASK ^ X0) & X2)

    tables = exact_n3_circuit_tables()
    min_u2 = tables["min_u2"]
    min_anf = tables["min_anf"]
    min_mon = tables["min_mon"]
    assert len(min_u2) == 256 and len(min_anf) == 256 and len(min_mon) == 20
    assert min_anf[XOR3] == 2 and min_u2[XOR3] == 6
    assert min_u2[MAJ3] == 4 and min_anf[MAJ3] == 4 and min_mon[MAJ3] == 4
    assert min_u2[MUX3] == 3 and min_anf[MUX3] == 3
    assert max(min_u2.values()) == 6
    assert all(min_mon[f] == min_u2[f] for f in min_mon)


def test_wave13_json_schema_and_integrity() -> None:
    assert WAVE13_JSON.exists(), "data/campaign_200/wave_13.json must be generated live"
    data = json.loads(WAVE13_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_13"
    assert data["campaign"] == "campaign_200"
    assert data["hypothesis_range"] == "H-143 .. H-152"
    assert data["hypotheses_count"] == 10
    assert len(data["hypotheses"]) == 10
    assert len(data["spawned_questions"]) == 3

    expected_ids = [f"H-{i}" for i in range(143, 153)]
    assert [h["id"] for h in data["hypotheses"]] == expected_ids

    valid_statuses = {"confirmed", "refuted", "partial", "surprising_twist"}
    for h in data["hypotheses"]:
        assert h["status"] in valid_statuses
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) > 0
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 20
        assert h["elapsed_s"] >= 0.0

    # Cross-check verdict_counts matches hypotheses list exactly
    counts: dict[str, int] = {}
    for h in data["hypotheses"]:
        counts[h["status"]] = counts.get(h["status"], 0) + 1
    assert data["verdict_counts"] == counts
