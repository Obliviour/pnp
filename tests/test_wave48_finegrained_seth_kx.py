"""Wave 48 (F2-fine-grained-seth-ov, H-513..H-522) fast deterministic test suite.

Covers all 7 Milestone M2 verification pillars (strictly < 2.0s, zero lake/lean subprocesses):
  1. Module interface contract (WAVE_NUMBER, FRONTIER_ID, HYPOTHESIS_IDS, run_wave signature)
  2. Pillar A: Planted k-XOR & k-SUM in AC^0 (GF(2) verify_xor_solution, exact dual distance, Kikuchi)
  3. Pillar B: Higher-arity r-OV <-> c-SAT (r=2,3,4) bidirectional parity, #SAT==#r-OV, verify_solution
  4. Pillar C: Roditty-VW OV -> Diameter (2-vs-3) & ABW15 OV -> LCS bit-parallel/DP + round-trip witness
  5. Pillar D: Patrascu 3SUM -> Conv3SUM -> Zero-Triangle & Williams-Williams APSP equivalence triangle
  6. Saved data/campaign_7_frontier/wave_48.json schema, KG node IDs, valid enums & numeric invariants
  7. Static Lean 4.14.0 TCB hygiene, c7fg_/C7FG prefixing & superset raw+cleaned cross-file zero collisions
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import random
import re
import sys

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pnp_lab.case_studies.algebraic.wave48_finegrained_seth_kx import (
    DEFAULT_OUT_JSON,
    FRONTIER_ID,
    HYPOTHESIS_IDS,
    REQUIRED_LEAN_THEOREMS,
    WAVE_NUMBER,
    almost_linear_hash,
    brute_force_count_sat,
    check_metricity_exact,
    conv3sum_to_zero_triangle_solve,
    decode_rov_from_sat,
    exact_dual_distance,
    exact_graph_diameter,
    extract_ov_witness_from_lcs_alignment,
    floyd_warshall_exact,
    generate_planted_ksum_mod_q,
    generate_planted_kxor,
    generate_random_csat,
    is_subsequence,
    kikuchi_spectral_stat,
    ksat_to_rov,
    lcs_dp_with_traceback,
    lcs_length_bitparallel,
    metricity_via_negtri,
    min_plus_matmul_exact,
    min_plus_via_negtri_oracle,
    negtri_to_metricity,
    negtri_witness_oracle,
    ov_to_diameter_graph,
    ov_to_lcs_strings,
    reconstruct_sat_from_rov,
    rov_to_sat,
    run_wave,
    solve_conv3sum_direct,
    solve_rov_exact,
    three_sum_via_conv3sum_zero_triangle,
    two_bfs_diameter_estimate,
)
from pnp_lab.case_studies.sat3.solvers.cdcl import solve_cdcl
from pnp_lab.case_studies.sat3.solvers.xor_gauss import solve_xor_gauss
from pnp_lab.case_studies.sat3.verifier import verify_solution, verify_xor_solution
from scripts.agent_gate import scan_lean_source, strip_lean_comments


# ---------------------------------------------------------------------------
# 1. Module Interface Contract
# ---------------------------------------------------------------------------


def test_wave48_module_interface_contract() -> None:
    assert WAVE_NUMBER == 48
    assert FRONTIER_ID == "F2-fine-grained-seth-ov"
    assert HYPOTHESIS_IDS == [f"H-{i}" for i in range(513, 523)]
    assert len(REQUIRED_LEAN_THEOREMS) >= 12
    assert all(t.startswith("c7fg_") for t in REQUIRED_LEAN_THEOREMS)
    assert callable(run_wave)

    sig = inspect.signature(run_wave)
    assert "output_path" in sig.parameters
    assert sig.parameters["output_path"].default is None


# ---------------------------------------------------------------------------
# 2. Pillar A — Planted k-XOR & k-SUM in AC^0
# ---------------------------------------------------------------------------


def test_planted_kxor_ksum_oracles() -> None:
    # Noiseless planted 3-XOR and 4-XOR exact recovery & verification
    for k in (3, 4):
        eqs, secret, flips = generate_planted_kxor(n_vars=10, m=24, k=k, noise_eta=0.0, seed=100 + k)
        assert flips == 0
        assert verify_xor_solution(eqs, secret) is True
        sol = solve_xor_gauss(eqs, 10)
        assert sol is not None
        assert verify_xor_solution(eqs, sol) is True

    # Noisy planted 3-XOR creates genuine flips and breaks exact GF(2) consistency on overdetermined systems
    eqs_noisy, secret_n, flips_n = generate_planted_kxor(n_vars=10, m=40, k=3, noise_eta=0.25, seed=202)
    assert flips_n > 0
    assert verify_xor_solution(eqs_noisy, secret_n) is False
    assert solve_xor_gauss(eqs_noisy, 10) is None

    # Exact dual distance d^perp(H) on a planted 3-clause 4-XOR even cover equals 3
    even_cover_4xor = [(1, 2, 3, 4), (1, 2, 5, 6), (3, 4, 5, 6), (1, 3, 5, 7)]
    rank, dperp, hist = exact_dual_distance(even_cover_4xor, n_vars=7)
    assert rank == 3
    assert dperp == 3
    assert hist[1] == 0 and hist[2] == 0 and hist[3] == 1

    # Kikuchi spectral stat returns finite scalar for both k=3 and k=4
    for k in (3, 4):
        eqs_k, _, _ = generate_planted_kxor(n_vars=8, m=32, k=k, noise_eta=0.0, seed=300 + k)
        lam = kikuchi_spectral_stat(eqs_k, 8, k)
        assert math.isfinite(lam) and lam > 0.0

    # Planted k-SUM mod q verification
    scopes, sec_q, rhs_q = generate_planted_ksum_mod_q(n_vars=10, m=12, k=3, q=251, seed=404)
    for sc, target in zip(scopes, rhs_q):
        assert sum(int(sec_q[v]) for v in sc) % 251 == int(target)

    # Error handling guards
    with pytest.raises(ValueError):
        generate_planted_kxor(n_vars=5, m=10, k=1)
    with pytest.raises(ValueError):
        kikuchi_spectral_stat(eqs_noisy, 10, k=5)


# ---------------------------------------------------------------------------
# 3. Pillar B — Higher-Arity r-OV <-> c-SAT Parity & Witness Verification
# ---------------------------------------------------------------------------


def test_ksat_to_kov_parity_and_witness() -> None:
    # Forward parity + exact #SAT == #r-OV across r in {2, 3, 4} and c in {3, 4}
    for c_width, ratio in ((3, 4.26), (4, 9.8)):
        for r in (2, 3, 4):
            for seed in (700, 701, 702):
                clauses = generate_random_csat(n_vars=8, c_width=c_width, ratio=ratio, seed=seed + c_width * 10)
                cdcl_sol, _ = solve_cdcl(clauses, 8)
                exact_cnt = brute_force_count_sat(clauses, 8)
                sets_masks, blocks = ksat_to_rov(clauses, 8, r)
                wit, cnt, _ = solve_rov_exact(sets_masks, count_all=True)
                assert (wit is not None) == (cdcl_sol is not None)
                assert cnt == exact_cnt
                if wit is not None:
                    asgn = reconstruct_sat_from_rov(wit, blocks)
                    assert verify_solution(clauses, asgn) is True

    # Reverse r-OV -> CNF compact encoding parity on planted YES and guaranteed NO instances
    for r in (2, 3, 4):
        d = 6
        # YES: all-zero vector in set 0 guarantees orthogonality
        yes_sets = [[0, 0x3F, 0x2A]] + [[0x3F, 0x15, 0x2A] for _ in range(r - 1)]
        cnf_y, nv_y, sel_y = rov_to_sat(yes_sets, d)
        sol_y, _ = solve_cdcl(cnf_y, nv_y)
        assert sol_y is not None
        assert verify_solution(cnf_y, sol_y) is True
        dec = decode_rov_from_sat(sol_y, sel_y)
        acc = (1 << d) - 1
        for ell, idx in enumerate(dec):
            acc &= yes_sets[ell][idx]
        assert acc == 0

        # NO: all-ones vectors in every set
        no_sets = [[0x3F, 0x3F] for _ in range(r)]
        cnf_n, nv_n, _ = rov_to_sat(no_sets, d)
        sol_n, _ = solve_cdcl(cnf_n, nv_n)
        assert sol_n is None

    # Empty-set parity between dedup=False and dedup=True across r in {2, 3, 4}
    empty_cases = [
        [[0], []],
        [[], [0]],
        [[0], [1], []],
        [[1], [0], []],
        [[0], [0], [0], []],
    ]
    for sets_empty in empty_cases:
        for count_all in (False, True):
            assert solve_rov_exact(sets_empty, count_all=count_all, dedup=False) == (None, 0, 0)
            assert solve_rov_exact(sets_empty, count_all=count_all, dedup=True) == (None, 0, 0)

    # Duplicated-mask count_all=False parity between dedup=True and dedup=False
    assert solve_rov_exact([[1, 1], [2, 2]], count_all=False, dedup=False) == ((0, 0), 1, 1)
    assert solve_rov_exact([[1, 1], [2, 2]], count_all=False, dedup=True) == ((0, 0), 1, 1)
    assert solve_rov_exact([[1, 1], [2, 2]], count_all=True, dedup=True)[1] == 4
    sets_r3_dup = [[0b110, 0b110], [0b101, 0b101], [0b011, 0b011]]
    assert solve_rov_exact(sets_r3_dup, count_all=False, dedup=False) == ((0, 0, 0), 1, 2)
    assert solve_rov_exact(sets_r3_dup, count_all=False, dedup=True) == ((0, 0, 0), 1, 2)
    assert solve_rov_exact(sets_r3_dup, count_all=True, dedup=True)[1] == 8
    rng_dup = random.Random(4801)
    for r_dup in (2, 3, 4):
        for _ in range(8):
            sets_rand = [[rng_dup.randrange(1, 16) for _ in range(4)] for _ in range(r_dup)]
            for ca in (False, True):
                w_raw, c_raw, _ = solve_rov_exact(sets_rand, count_all=ca, dedup=False)
                w_ded, c_ded, _ = solve_rov_exact(sets_rand, count_all=ca, dedup=True)
                assert (w_raw is not None) == (w_ded is not None)
                assert c_raw == c_ded

    # Invalid parameter & out-of-range literal guards
    with pytest.raises(ValueError):
        ksat_to_rov([(1, 2, 3)], n_vars=4, r=1)
    with pytest.raises(ValueError):
        ksat_to_rov([(1, 99)], n_vars=4, r=2)
    with pytest.raises(ValueError):
        ksat_to_rov([(0, 1)], n_vars=4, r=2)
    with pytest.raises(ValueError):
        ksat_to_rov([(-5, 2)], n_vars=4, r=2)


# ---------------------------------------------------------------------------
# 4. Pillar C — OV -> Graph Diameter (2-vs-3) & OV -> LCS Reductions
# ---------------------------------------------------------------------------


def test_ov_to_diameter_and_lcs_reductions() -> None:
    d = 4
    # YES OV instance (pair (1, 2) is orthogonal: 0b0101 & 0b1010 == 0)
    A_yes = [0b1111, 0b0101, 0b1101]
    B_yes = [0b1111, 0b0111, 0b1010]
    # NO OV instance (every pair shares bit 0)
    A_no = [0b1111, 0b0101, 0b1001]
    B_no = [0b0001, 0b0111, 0b1011]

    # OV -> Diameter (2 vs 3)
    adj_y, meta_y = ov_to_diameter_graph(A_yes, B_yes, d)
    diam_y, (u, v) = exact_graph_diameter(adj_y)
    assert diam_y == 3
    ai, bj = (u, v - meta_y["off_B"]) if u < meta_y["nA"] else (v, u - meta_y["off_B"])
    assert (A_yes[ai] & B_yes[bj]) == 0

    adj_n, _ = ov_to_diameter_graph(A_no, B_no, d)
    diam_n, _ = exact_graph_diameter(adj_n)
    assert diam_n == 2

    # 2-BFS trap verification on single-OV graph planted away from index 0
    all_ones = (1 << 8) - 1
    A_trap = [all_ones] * 10
    B_trap = [all_ones] * 10
    A_trap[7] = 0b00001111
    B_trap[6] = 0b11110000
    adj_t, meta_t = ov_to_diameter_graph(A_trap, B_trap, 8)
    assert exact_graph_diameter(adj_t)[0] == 3
    assert two_bfs_diameter_estimate(adj_t, meta_t["hub_x"]) == 2

    # OV -> LCS (bit-parallel == DP + round-trip witness verification on N=2, d=3)
    A_lcs_y = [0b111, 0b010]
    B_lcs_y = [0b111, 0b101]
    A_lcs_n = [0b111, 0b011]
    B_lcs_n = [0b001, 0b101]
    sa_y, sb_y, thr_y, _ = ov_to_lcs_strings(A_lcs_y, B_lcs_y, 3)
    bp_y = lcs_length_bitparallel(sa_y, sb_y)
    dp_y, sub_y, pairs_y = lcs_dp_with_traceback(sa_y, sb_y)
    assert bp_y == dp_y and bp_y >= thr_y
    assert len(sub_y) == dp_y and is_subsequence(sub_y, sa_y) and is_subsequence(sub_y, sb_y)
    dec_ov = extract_ov_witness_from_lcs_alignment(A_lcs_y, B_lcs_y, 3, pairs_y, sa_y, sb_y)
    assert dec_ov is not None and (A_lcs_y[dec_ov[0]] & B_lcs_y[dec_ov[1]]) == 0

    sa_n, sb_n, thr_n, _ = ov_to_lcs_strings(A_lcs_n, B_lcs_n, 3)
    bp_n = lcs_length_bitparallel(sa_n, sb_n)
    assert bp_n < thr_n


# ---------------------------------------------------------------------------
# 5. Pillar D — 3SUM -> Conv3SUM -> Zero-Triangle & APSP Equivalence Triangle
# ---------------------------------------------------------------------------


def test_3sum_chain_and_apsp_equivalence() -> None:
    # Conv3SUM <-> Zero-Triangle YES and NO
    A = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    B = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    C_no = [999] * 17
    assert solve_conv3sum_direct(A, B, C_no) is None
    assert conv3sum_to_zero_triangle_solve(A, B, C_no, block_ell=3)[0] is None

    C_yes = list(C_no)
    C_yes[4 + 7] = A[4] + B[7]
    wit_c, _ = conv3sum_to_zero_triangle_solve(A, B, C_yes, block_ell=3)
    assert wit_c is not None
    assert A[wit_c[0]] + B[wit_c[1]] == C_yes[wit_c[0] + wit_c[1]]

    # Almost-additive hash invariant & end-to-end 3SUM recovery
    prime_p = 1_000_000_007
    R = 11
    for seed_s in (1234567, 89101112, 314159265):
        ha = almost_linear_hash(12345, R, seed_s, prime_p)
        hb = almost_linear_hash(67890, R, seed_s, prime_p)
        hc = almost_linear_hash(12345 + 67890, R, seed_s, prime_p)
        assert (hc - ha - hb) % R in (0, 1)

    A3 = [101, 205, 309, 412, 517, 623]
    B3 = [1001, 2003, 3007, 4009, 5011, 6013]
    C3 = [99999, 88888, 77777, 66666, 309 + 4009, 55555]
    wit3, _ = three_sum_via_conv3sum_zero_triangle(A3, B3, C3, R=6, L=4, n_hashes=4, seed=99)
    assert wit3 is not None and wit3[0] + wit3[1] == wit3[2]

    # Complete APSP triangle: oracle-only reverse Min-Plus -> Negative-Triangle
    rng = np.random.default_rng(777)
    M1 = rng.integers(-15, 16, size=(6, 6), dtype=np.int64)
    M2 = rng.integers(-15, 16, size=(6, 6), dtype=np.int64)
    C_direct = min_plus_matmul_exact(M1, M2)
    C_via_nt, calls = min_plus_via_negtri_oracle(M1, M2)
    assert np.array_equal(C_direct, C_via_nt)
    assert calls > 0

    # Bidirectional Negative-Triangle <-> Metricity
    pos_A = np.full((4, 4), 5, dtype=np.int64)
    pos_B = np.full((4, 4), 5, dtype=np.int64)
    pos_C = np.full((4, 4), 5, dtype=np.int64)
    D_met, _, _ = negtri_to_metricity(pos_A, pos_B, pos_C)
    assert check_metricity_exact(D_met)[0] is True
    assert metricity_via_negtri(D_met)[0] is True

    neg_A = pos_A.copy()
    neg_A[1, 2] = -20
    D_non, _, _ = negtri_to_metricity(neg_A, pos_B, pos_C)
    is_m, viol = check_metricity_exact(D_non)
    assert is_m is False and viol is not None
    assert metricity_via_negtri(D_non)[0] is False
    assert negtri_witness_oracle(neg_A, pos_B, pos_C) is not None

    # APSP Floyd-Warshall exact triangle inequality satisfaction
    W = np.array([[0, 10, 3], [10, 0, 2], [3, 2, 0]], dtype=np.int64)
    D_fw = floyd_warshall_exact(W)
    assert int(D_fw[0, 1]) == 5
    assert check_metricity_exact(D_fw)[0] is True

    # Guard & malformed-input parity checks
    with pytest.raises(ValueError):
        conv3sum_to_zero_triangle_solve([1, 2, 3], [1, 2], [2, 3, 4, 5, 6], block_ell=2)
    with pytest.raises(ValueError):
        conv3sum_to_zero_triangle_solve([1, 2, 3], [1, 2, 3], [2, 3, 4, 5], block_ell=2)
    with pytest.raises(ValueError):
        conv3sum_to_zero_triangle_solve([1, 2, 3], [1, 2, 3], [], block_ell=2)
    for bad_D in (
        np.array([[1, 2], [2, 0]], dtype=np.int64),  # nonzero diagonal
        np.array([[0, 1], [2, 0]], dtype=np.int64),  # non-symmetric
        np.array([0, 0], dtype=np.int64),  # 1D all-zero
        np.zeros(4, dtype=np.int64),  # 1D all-zero length 4
        np.zeros((2, 2, 2), dtype=np.int64),  # 3D array
        np.array(0, dtype=np.int64),  # 0D scalar array
        np.zeros((2, 3), dtype=np.int64),  # non-square 2D
    ):
        assert check_metricity_exact(bad_D) == (False, None)
        assert metricity_via_negtri(bad_D) == (False, None)
    empty_D = np.zeros((0, 0), dtype=np.int64)
    assert check_metricity_exact(empty_D) == (True, None)
    assert metricity_via_negtri(empty_D) == (True, None)


# ---------------------------------------------------------------------------
# 6. Saved wave_48.json Artifact Integrity, Schema & KG Validation
# ---------------------------------------------------------------------------


def test_wave48_json_artifact_schema_and_values() -> None:
    assert DEFAULT_OUT_JSON.exists(), f"Missing {DEFAULT_OUT_JSON}"
    payload = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
    assert payload["wave"] == 48
    assert payload["frontier_id"] == "F2-fine-grained-seth-ov"
    assert payload["count"] == 10
    hyps = payload["hypotheses"]
    assert len(hyps) == 10
    assert [h["id"] for h in hyps] == [f"H-{i}" for i in range(513, 523)]

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    kg = yaml.load((REPO_ROOT / "wiki" / "graph" / "knowledge_graph.yaml").read_text(encoding="utf-8"), Loader=loader)
    valid_kg_nodes = {node["id"] for node in kg["nodes"]}

    required_keys = {
        "id", "wave", "date", "title", "domain", "hypothesis", "oracle",
        "status", "outcome_summary", "metrics", "revisited_nodes", "elapsed_ms",
    }
    valid_domains = {"complexity", "algebraic", "quantum", "barriers", "meta-research", "formal-verification"}
    valid_statuses = {"confirmed", "surprising_twist", "partial", "refuted"}

    by_id = {}
    for h in hyps:
        assert required_keys.issubset(h.keys()), f"Missing keys in {h['id']}"
        assert h["wave"] == 48
        assert h["date"] == "2026-12-25"
        assert h["domain"] in valid_domains
        assert h["status"] in valid_statuses
        assert isinstance(h["metrics"], dict) and len(h["metrics"]) >= 1
        assert isinstance(h["revisited_nodes"], list) and len(h["revisited_nodes"]) >= 1
        assert set(h["revisited_nodes"]).issubset(valid_kg_nodes), f"Invalid KG node in {h['id']}: {h['revisited_nodes']}"
        assert isinstance(h["elapsed_ms"], (int, float)) and math.isfinite(h["elapsed_ms"]) and h["elapsed_ms"] >= 0.0
        by_id[h["id"]] = h

    # Key deterministic scientific invariants on saved wave_48.json
    assert by_id["H-513"]["metrics"]["min_noiseless_gf2_rate"] == 1.0
    assert "8 draws/seed" in by_id["H-513"]["oracle"]
    assert by_id["H-514"]["metrics"]["high_deg3_fourier_bias"] == 0.0
    assert by_id["H-514"]["metrics"]["low_deg3_fourier_bias"] == 1.0
    assert by_id["H-514"]["metrics"]["high_regime"]["gf2_heldout_acc"] >= 0.98
    assert by_id["H-514"]["metrics"]["train_test_row_overlap"] == 0
    assert by_id["H-514"]["metrics"]["train_test_secret_overlap"] == 0
    assert by_id["H-514"]["metrics"]["high_regime"]["train_test_row_overlap"] == 0
    assert by_id["H-514"]["metrics"]["high_regime"]["train_test_secret_overlap"] == 0
    assert by_id["H-514"]["metrics"]["low_regime"]["train_test_row_overlap"] == 0
    assert by_id["H-514"]["metrics"]["low_regime"]["train_test_secret_overlap"] == 0
    assert "600 train / 800 held-out" in by_id["H-514"]["oracle"]
    assert "N_samp=2048" in by_id["H-515"]["oracle"]
    assert by_id["H-516"]["metrics"]["forward_decision_matches"] == by_id["H-516"]["metrics"]["forward_total"] == 36
    assert by_id["H-516"]["metrics"]["forward_count_matches"] == 36
    assert by_id["H-516"]["metrics"]["reverse_matches"] == by_id["H-516"]["metrics"]["reverse_total"] == 24
    assert by_id["H-517"]["metrics"]["min_ram_reduction_r2_to_r4"] == 4.0
    assert by_id["H-518"]["metrics"]["ov_matches"] == 30
    assert by_id["H-518"]["metrics"]["sat_chain_matches"] == 16
    assert by_id["H-518"]["metrics"]["two_bfs_hub_miss_rate"] >= 0.85
    assert by_id["H-518"]["metrics"]["two_bfs_random_miss_rate"] >= 0.85
    assert by_id["H-519"]["metrics"]["parity_matches"] == 24
    assert by_id["H-519"]["metrics"]["bp_vs_dp_matches"] == by_id["H-519"]["metrics"]["bp_vs_dp_checks"]
    assert by_id["H-520"]["metrics"]["conv3sum_matches"] == 20
    assert by_id["H-520"]["metrics"]["tsum_false_positives"] == 0
    assert by_id["H-521"]["metrics"]["minplus_reverse_exact_matches"] == 15
    assert by_id["H-521"]["metrics"]["metricity_fwd_matches"] == 20
    assert by_id["H-521"]["metrics"]["metricity_rev_matches"] == 20
    assert by_id["H-522"]["metrics"]["single_hash_L3_recall"] < by_id["H-522"]["metrics"]["boosted_T6_L4_recall"]


# ---------------------------------------------------------------------------
# 7. Static Lean 4.14.0 Hygiene, Prefixing & Cross-File Zero-Collision Audit
# ---------------------------------------------------------------------------


def test_finegrained_seth_lean_hygiene_and_zero_collisions() -> None:
    lean_dir = REPO_ROOT / "lean" / "PnpLab"
    lean_file = lean_dir / "FineGrainedSeth.lean"
    assert lean_file.exists(), "Missing lean/PnpLab/FineGrainedSeth.lean"

    raw_src = lean_file.read_text(encoding="utf-8")
    assert scan_lean_source(raw_src, "lean/PnpLab/FineGrainedSeth.lean") == []

    cleaned = strip_lean_comments(raw_src)
    assert "#print axioms" not in cleaned
    assert "#print axioms" not in raw_src

    imports = re.findall(r"^\s*import\s+([A-Za-z0-9_.]+)", cleaned, flags=re.M)
    assert imports == ["PnpLab.Basic"]
    assert "namespace PnpLab" in cleaned and "end PnpLab" in cleaned

    public_thms = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", cleaned, flags=re.M)
    assert len(public_thms) >= 12
    for req in REQUIRED_LEAN_THEOREMS:
        assert req in public_thms, f"Missing required Lean theorem {req}"

    # Superset collision check matching BOTH cleaned regexes (waves 37,39-43) AND raw wave38 regex
    re_clean = re.compile(
        r"^\s*(?:protected\s+)?(?:theorem|def|abbrev|structure|inductive|lemma|class)\s+([A-Za-z_][A-Za-z0-9_'.]*)",
        re.M,
    )
    re_raw = re.compile(
        r"^\s*(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
        r"(?:theorem|lemma|def|abbrev|structure|inductive|class|axiom)\s+([A-Za-z_][A-Za-z0-9_']*)",
        re.M,
    )

    my_clean = set(re_clean.findall(cleaned))
    my_raw = set(re_raw.findall(raw_src))
    assert my_clean and my_raw

    for sym in my_clean | my_raw:
        assert sym.startswith("c7fg_") or sym.startswith("C7FG"), f"Unprefixed Lean symbol: {sym}"

    my_all = my_clean | my_raw
    for other in sorted(lean_dir.glob("*.lean")):
        if other.name == "FineGrainedSeth.lean":
            continue
        other_raw = other.read_text(encoding="utf-8")
        # re_raw on raw source is a strict superset of both re_raw and re_clean on stripped source
        other_raw_syms = set(re_raw.findall(other_raw))
        overlap_raw = my_all & other_raw_syms
        assert not overlap_raw, f"Raw (wave38) symbol collision with {other.name}: {overlap_raw}"
