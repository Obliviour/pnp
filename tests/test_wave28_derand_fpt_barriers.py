"""Fast (< 2.0s) verification suite for Wave 28 (H-293 .. H-302):

- H-293: Nisan-Wigderson GF(q) design overlap verification & exhaustive PRG bias hierarchy
- H-294: 8-regular Margulis-Gabber-Galil expander symmetry, regularity, spectral gap & exact Markov bounds
- H-295: Pairwise Max-Cut (`|E|/2` exact mean) & 3-wise dual-Hamming `[1|H_4]^T` Max-3SAT (`7m/8` exact mean)
- H-296: FPT Color-Coding `k`-Path witness verification & exact `k`-Clique parity
- H-297: Bounded Treewidth (`tw = 2, 3, 4`) Robertson-Seymour axioms + exact Max-IS & `#3-Coloring` parity
- H-298: Backurs-Indyk `OV -> LCS` exact YES/NO parity + Ukkonen `O(nk)` vs `O(n^2)` Edit Distance parity
- H-299: Baker-Gill-Solovay `P^A = NP^A` (`n` queries) & `P^B != NP^B` 12/12 diagonalization defeat
- H-300: Aaronson-Wigderson multilinear extension `tilde{B}` 100% hypercube agreement & 1-query Sum-Check
- H-301: Goldreich `P_5` Macaulay / XL degree-2 rank deficiency & degree-3 exact seed recovery
- H-302: Exact `U_2` / `MON` / `B_2` circuit synthesis (`Perm_2`, `PM(K_4)`) & verified upper-bound truth tables
- Integrity & schema verification of live-generated `data/campaign_200/wave_28.json`
"""

from __future__ import annotations

import itertools
import json
import math
import random
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave28_derand_fpt_barriers import (
    EXPLICIT_T2_5_MON_10,
    EXPLICIT_T2_6_MON_13,
    EXPLICIT_T3_6_B2_15,
    EXPLICIT_T3_6_MON_17,
    EXPLICIT_TRI_K4_MON_9,
    brute_force_count_3coloring,
    brute_force_max_is,
    build_3wise_independent_dual_hamming,
    build_mgg_expander,
    build_nw_design_gf_q,
    build_pairwise_independent_space,
    deterministic_max_3sat_3wise,
    deterministic_max_cut_pairwise,
    edit_distance_full,
    edit_distance_ukkonen_banded,
    eval_normal_circuit,
    evaluate_nw_prg_exhaustive,
    exact_hitting_prob_curve,
    exact_kclique_count_and_witness,
    exact_majority_bpp_curve,
    execute_bgs_diagonalization,
    expander_spectral_gap,
    find_kpath_color_coding,
    generate_partial_ktree,
    generate_planted_kpath_sparse_graph,
    goldreich_p5_xl_attack,
    is_monotone_tt,
    lcs_bitparallel,
    lcs_dp_textbook,
    ov_brute_force,
    reduce_ov_to_lcs,
    run_sumcheck_over_tilde_b,
    solve_3sat_with_oracle_a,
    synth_normal_circuit_exact,
    treewidth_dp_count_3coloring,
    treewidth_dp_max_is,
    tt_from_minterms,
    tt_threshold,
    verify_3wise_independence,
    verify_circuit_basis,
    verify_independent_set,
    verify_kclique,
    verify_multilinear_boolean_agreement,
    verify_nw_design,
    verify_pairwise_independence,
    verify_simple_kpath,
    verify_tree_decomposition,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import solve_c_cdcl

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE28_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_28.json"


def test_h293_nw_design_and_prg_biases() -> None:
    d5, sets5 = build_nw_design_gf_q(q=5, subset_size=3, degree=1, m_sets=16)
    ver5 = verify_nw_design(d5, sets5, expected_l=3, max_allowed_overlap=1)
    assert ver5["design_verified"] is True
    assert ver5["pairs_checked"] == 120
    assert ver5["exact_max_overlap"] == 1

    # Also verify GF(3) (l=3, a=2) design parameters
    d3, sets3 = build_nw_design_gf_q(q=3, subset_size=3, degree=2, m_sets=12)
    ver3 = verify_nw_design(d3, sets3, expected_l=3, max_allowed_overlap=2)
    assert ver3["design_verified"] is True
    assert ver3["exact_max_overlap"] == 2

    # Exhaustive evaluation over all 2^15 = 32,768 seeds & 65,535 linear tests on GF(5) (l=3, a=1)
    quad = evaluate_nw_prg_exhaustive(d5, sets5, lambda z: (z[:, 0] & z[:, 1]) ^ z[:, 2])
    parity = evaluate_nw_prg_exhaustive(d5, sets5, lambda z: z[:, 0] ^ z[:, 1] ^ z[:, 2])
    dictator = evaluate_nw_prg_exhaustive(d5, sets5, lambda z: z[:, 0])

    assert quad["max_single_bit_bias"] == 0.0
    assert quad["max_linear_parity_bias"] <= 0.1251
    assert quad["n_deterministic_linear_distinguishers"] == 0
    assert parity["max_pairwise_bias"] == 0.0
    assert parity["max_width2_dnf_bias"] == 0.0
    assert parity["max_linear_parity_bias"] == 0.5
    assert dictator["max_pairwise_bias"] == 0.5
    assert dictator["max_width2_dnf_bias"] == 0.25
    assert dictator["max_linear_parity_bias"] == 0.5


def test_h294_mgg_expander_spectral_and_exact_markov() -> None:
    adj = build_mgg_expander(16)
    spec = expander_spectral_gap(adj, d=8)
    assert spec["is_symmetric"] is True
    assert spec["is_exact_d_regular"] is True
    assert abs(spec["lambda_1"] - 1.0) < 1e-9
    assert spec["satisfies_gabber_galil_bound"] is True
    assert 0.0 < spec["spectral_gap"] < 1.0

    p_mat = adj / 8.0
    lam = spec["lambda_2_norm"]
    bad = np.array([(i % 3 == 0) for i in range(256)], dtype=bool)
    mu = float(bad.mean())

    hit = exact_hitting_prob_curve(p_mat, bad, max_t=10)
    for t_idx, prob in enumerate(hit, 1):
        bound = mu * ((mu + lam * (1.0 - mu)) ** (t_idx - 1))
        assert prob <= bound + 1e-12

    maj = exact_majority_bpp_curve(p_mat, bad, max_t=21)
    eps = 0.5 - mu
    for t_idx, prob in enumerate(maj, 1):
        gillman = math.exp(-(1.0 - lam) * (eps ** 2) * t_idx / 2.0)
        assert prob <= gillman + 1e-12


def test_h295_pairwise_maxcut_and_3wise_max3sat() -> None:
    pw_space = build_pairwise_independent_space(16)
    pw_ver = verify_pairwise_independence(pw_space)
    assert pw_ver["exact_pairwise_independent"] is True
    assert pw_ver["pairs_verified"] == 120
    assert pw_ver["sample_space_size"] == 32

    rng = random.Random(282951)
    edges = [(u, v) for u in range(16) for v in range(u + 1, 16) if rng.random() < 0.4]
    mc = deterministic_max_cut_pairwise(16, edges)
    assert mc["exact_mean_matches_half"] is True
    assert mc["mean_abs_error"] == 0.0
    assert mc["meets_half_guarantee"] is True

    space3 = build_3wise_independent_dual_hamming(k=4)
    ver3 = verify_3wise_independence(space3)
    assert ver3["exact_3wise_independent"] is True
    assert ver3["sample_space_size"] == 32
    assert ver3["compression_ratio_x"] == 1024
    assert ver3["triples_verified"] == 455

    clauses = [
        tuple(v if rng.random() < 0.5 else -v for v in rng.sample(range(1, 16), 3))
        for _ in range(60)
    ]
    sat3 = deterministic_max_3sat_3wise(15, clauses, space3)  # type: ignore[arg-type]
    assert sat3["exact_mean_matches_7_8"] is True
    assert sat3["mean_abs_error"] == 0.0
    assert sat3["meets_7_8_guarantee"] is True
    assert sat3["best_satisfied"] >= 53


def test_h296_fpt_color_coding_kpath_and_kclique() -> None:
    adj, _ = generate_planted_kpath_sparse_graph(n=40, k=5, avg_deg=6.0, seed=282961)
    res = find_kpath_color_coding(adj, k=5, seed=282962, max_trials=400)
    assert res["found"] is True
    assert res["valid_witness"] is True
    assert verify_simple_kpath(adj, res["path"], 5) is True

    # Verify exact k-clique count against brute-force combinations on n = 14
    rng = random.Random(282963)
    n = 14
    adj_masks = [0] * n
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < 0.65:
                adj_masks[u] |= 1 << v
                adj_masks[v] |= 1 << u
    cnt, sample, _ = exact_kclique_count_and_witness(adj_masks, 4)
    bf_cnt = sum(
        1 for comb in itertools.combinations(range(n), 4) if verify_kclique(adj_masks, comb, 4)
    )
    assert cnt == bf_cnt
    if sample is not None:
        assert verify_kclique(adj_masks, sample, 4) is True


def test_h297_treewidth_dp_exact_parity_max_is_and_3col() -> None:
    for tw in (2, 3, 4):
        adj, bags, children = generate_partial_ktree(n=10, tw=tw, seed=282971 + tw)
        assert verify_tree_decomposition(10, adj, bags, children, tw) is True
        dp_is, wit = treewidth_dp_max_is(adj, bags, children)
        bf_is = brute_force_max_is(adj)
        assert dp_is == bf_is
        assert len(wit) == dp_is and verify_independent_set(adj, wit) is True

        dp_c3 = treewidth_dp_count_3coloring(adj, bags, children)
        bf_c3 = brute_force_count_3coloring(adj)
        assert dp_c3 == bf_c3 and dp_c3 > 0

    # Fast n = 40 test at tw = 3
    adj40, bags40, ch40 = generate_partial_ktree(n=40, tw=3, seed=282979)
    assert verify_tree_decomposition(40, adj40, bags40, ch40, 3) is True
    dp_is40, wit40 = treewidth_dp_max_is(adj40, bags40, ch40)
    assert len(wit40) == dp_is40 and verify_independent_set(adj40, wit40) is True
    assert treewidth_dp_count_3coloring(adj40, bags40, ch40) > 10 ** 6


def test_h298_backurs_indyk_ov_to_lcs_and_ukkonen_ed() -> None:
    rng = random.Random(282981)
    for _ in range(5):
        s1 = "".join(rng.choice("012456") for _ in range(25))
        s2 = "".join(rng.choice("012456") for _ in range(30))
        assert lcs_bitparallel(s1, s2) == lcs_dp_textbook(s1, s2)

    # 6 balanced YES/NO OV -> LCS checks
    for trial in range(6):
        want_yes = (trial % 2 == 0)
        while True:
            p_one = 0.55 if want_yes else 0.74
            a_vecs = [[1 if rng.random() < p_one else 0 for _ in range(4)] for _ in range(8)]
            b_vecs = [[1 if rng.random() < p_one else 0 for _ in range(4)] for _ in range(8)]
            truth = ov_brute_force(a_vecs, b_vecs)
            if truth == want_yes:
                break
        sa, sb, thresh = reduce_ov_to_lcs(a_vecs, b_vecs)
        assert (lcs_bitparallel(sa, sb) >= thresh) == truth

    # Ukkonen banded Edit Distance exact parity & cell speedup at small k
    base = [rng.choice("ACGT") for _ in range(120)]
    near = list(base)
    near[10] = "A" if near[10] != "A" else "C"
    near.insert(50, "G")
    near.pop(90)
    s_a, s_near = "".join(base), "".join(near)
    d_full, c_full = edit_distance_full(s_a, s_near)
    d_ukk, c_ukk = edit_distance_ukkonen_banded(s_a, s_near)
    assert d_full == d_ukk <= 3
    assert c_full / float(c_ukk) > 5.0

    s_rand = "".join(rng.choice("ACGT") for _ in range(120))
    dr_full, _ = edit_distance_full(s_a, s_rand)
    dr_ukk, _ = edit_distance_ukkonen_banded(s_a, s_rand)
    assert dr_full == dr_ukk


def test_h299_bgs_oracle_a_and_diagonalization_b() -> None:
    seed = 282991
    while True:
        cnf = generate_random_3sat(12, ratio=3.0, seed=seed)
        if solve_c_cdcl(cnf, 12).status == "SAT":
            break
        seed += 1
    asgn, q_used = solve_3sat_with_oracle_a(12, [tuple(c) for c in cnf])  # type: ignore[arg-type]
    assert q_used == 12
    assert asgn is not None and verify_solution(cnf, asgn) is True

    bgs = execute_bgs_diagonalization()
    assert bgs["n_machines"] == 12
    assert bgs["defeated_count"] == 12
    assert bgs["all_defeated"] is True
    for st in bgs["stages"]:
        assert st["defeated_verified"] is True
        assert st["final_queries_made"] <= st["query_budget_n2"] < st["space_2_pow_ni"]


def test_h300_algebrization_multilinear_and_sumcheck() -> None:
    p = 1009
    n = 6
    ag0 = verify_multilinear_boolean_agreement([], n, p)
    ag1 = verify_multilinear_boolean_agreement([42], n, p)
    assert ag0["agreement_100pct"] is True and ag0["points_checked"] == 64
    assert ag1["agreement_100pct"] is True and ag1["points_checked"] == 64

    rng = random.Random(283001)
    for _ in range(10):
        h0 = run_sumcheck_over_tilde_b([], n, p, 0, rng, cheating=False)
        h1 = run_sumcheck_over_tilde_b([42], n, p, 1, rng, cheating=False)
        assert h0["accepted"] is True and h0["tilde_B_queries"] == 1
        assert h1["accepted"] is True and h1["tilde_B_queries"] == 1

    caught = sum(
        1
        for _ in range(50)
        if not run_sumcheck_over_tilde_b([42], n, p, 0, rng, cheating=True)["accepted"]
    )
    assert caught >= 48


def test_h301_goldreich_p5_macaulay_xl() -> None:
    # Underdetermined linear stretch m = 1.0n fails; superlinear stretch m = round(12^1.4) = 32 recovers!
    low = goldreich_p5_xl_attack(n=12, m_eq=12, seed=283011)
    assert low["d3_consistent"] is True
    assert low["d2_rank_ratio"] < 0.5
    assert low["d3_recovered_exact"] is False

    hi = goldreich_p5_xl_attack(n=12, m_eq=round(12 ** 1.4), seed=283012)
    assert hi["d3_consistent"] is True
    assert hi["d2_rank_ratio"] < 0.6
    assert hi["d3_recovered_exact"] is True
    assert hi["d3_output_verified"] is True


def test_h302_u2_vs_monotone_circuit_verification() -> None:
    # Perm_2 (n = 4): exact L_mon = L_{U_2} = L_{B_2} = 3
    perm2_tt = tt_from_minterms(4, [0b1001, 0b0110])
    assert is_monotone_tt(4, perm2_tt) is True
    for basis in ("MON", "U2", "B2"):
        st2, _, _ = synth_normal_circuit_exact(4, perm2_tt, 2, basis=basis, max_conflicts=10000)
        st3, circ3, _ = synth_normal_circuit_exact(4, perm2_tt, 3, basis=basis, max_conflicts=10000)
        assert st2 == "UNSAT"
        assert st3 == "SAT" and circ3 is not None
        assert eval_normal_circuit(4, circ3) == perm2_tt
        assert verify_circuit_basis(circ3, basis) is True

    # PM(K_4) (n = 6): exact L_mon = L_{U_2} = 5
    pm_k4_tt = tt_from_minterms(6, [0b100001, 0b010010, 0b001100])
    st4, _, _ = synth_normal_circuit_exact(6, pm_k4_tt, 4, basis="U2", max_conflicts=15000)
    st5, circ5, _ = synth_normal_circuit_exact(6, pm_k4_tt, 5, basis="U2", max_conflicts=15000)
    assert st4 == "UNSAT"
    assert st5 == "SAT" and circ5 is not None

    # Explicit verified upper-bound circuits
    tri_k4_tt = tt_from_minterms(6, [0b001011, 0b010101, 0b100110, 0b111000])
    assert eval_normal_circuit(6, EXPLICIT_TRI_K4_MON_9) == tri_k4_tt
    assert verify_circuit_basis(EXPLICIT_TRI_K4_MON_9, "MON") is True
    assert eval_normal_circuit(5, EXPLICIT_T2_5_MON_10) == tt_threshold(5, 2)
    assert eval_normal_circuit(6, EXPLICIT_T2_6_MON_13) == tt_threshold(6, 2)
    assert eval_normal_circuit(6, EXPLICIT_T3_6_B2_15) == tt_threshold(6, 3)
    assert verify_circuit_basis(EXPLICIT_T3_6_B2_15, "B2") is True
    assert eval_normal_circuit(6, EXPLICIT_T3_6_MON_17) == tt_threshold(6, 3)
    assert verify_circuit_basis(EXPLICIT_T3_6_MON_17, "MON") is True


def test_wave28_json_integrity_and_schema() -> None:
    assert WAVE28_JSON.exists(), "data/campaign_200/wave_28.json must exist"
    data = json.loads(WAVE28_JSON.read_text(encoding="utf-8"))
    assert data["wave"] == "wave_28"
    assert data["campaign"] == "campaign_200"
    assert data["hypotheses_count"] == 10
    assert data["all_certificates_machine_verified"] is True

    valid_statuses = {"confirmed", "partial", "surprising_twist", "refuted"}
    hyps = data["hypotheses"]
    assert [h["id"] for h in hyps] == [f"H-{i}" for i in range(293, 303)]
    for h in hyps:
        assert h["status"] in valid_statuses
        assert h["metrics"].get("certificate_verified") is True
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 20
        assert h["elapsed_s"] >= 0.0
