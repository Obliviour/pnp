"""Fast (< 2.0s) verification suite for Wave 24 (H-253 .. H-262):
- H-253: LFKN IP Sum-Check completeness vs. brute-force #3-SAT & optimal cheater soundness
- H-254: Goldreich NC^0 P_5 vs. linear 5-XOR inversion & exact G(x') == y verification
- H-255: LPN(n, tau) exact BKW recovery, GF(2) Gauss failure & noise-doubling law
- H-256: LWE exact integer LLL (|det(U)|=1, exact Fraction Lovasz & size-reduction) + Kannan-Babai
- H-257: NP Search-to-Decision (pure YES/NO oracle <= n queries) & Valiant-Vazirani isolation
- H-258: Planted Clique AKS spectral recovery & exact k-clique verification
- H-259: Lipton #P Perm_n mod p self-correction via exact Berlekamp-Welch decoding
- H-260: BLR 3-query exact FWHT identity Pr_rej = 1/2 - 1/2 * sum(f_hat^3), Bent_n law & self-correction
- H-261: Savitch O(log^2 n) parity/depth, RL hitting time scaling & Reingold spectral squaring
- H-262: Blelloch O(log n)-depth prefix adder exact a+b vs. P-complete LFMIS & Luby MIS validity
- Integrity & schema verification of live-generated `data/campaign_200/wave_24.json`
"""

from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np

from pnp_lab.case_studies.algebraic.wave24_crypto_ip_avgcase import (
    P_LARGE,
    arithmetize_3sat_degrees,
    babai_nearest_plane,
    berlekamp_welch_decode_mod_p,
    bfs_reachable,
    bkw_attack_lpn,
    blelloch_prefix_adder_with_depth,
    brute_force_count_3sat,
    build_3regular_expander,
    build_lollipop_graph,
    build_path_graph,
    compute_lfmis_and_depth,
    compute_luby_parallel_mis,
    decode_lwe_lll_kannan_babai,
    encode_goldreich_cnf,
    enumerate_all_3sat_solutions,
    eval_goldreich_prg,
    exact_blr_analysis,
    exact_lll_reduce,
    exact_perm_mod_p,
    exact_rl_hitting_time,
    generate_goldreich_instance,
    generate_lpn_samples,
    generate_lwe_instance,
    generate_planted_clique,
    lazy_walk_spectral_squaring,
    lipton_self_correct_perm,
    make_bent_function,
    make_noisy_linear,
    poly_eval_mod_p,
    recover_clique_aks_spectral,
    run_sumcheck_protocol,
    savitch_exact_call_tracker,
    savitch_live_unmemoized,
    search_to_decision_witness,
    solve_gf2_system,
    valiant_vazirani_experiment,
    verify_exact_clique,
    verify_lll_conditions_exact,
)
from pnp_lab.case_studies.sat3.generator import generate_random_3sat
from pnp_lab.case_studies.sat3.verifier import verify_solution
from pnp_lab.case_studies.sat3.wave12_c_cdcl_frontiers import solve_c_cdcl
from pnp_lab.case_studies.sat3.wave17_c_cdcl_xor_bva import solve_c_cdcl_xor

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE24_JSON = REPO_ROOT / "data" / "campaign_200" / "wave_24.json"


def test_h253_sumcheck_completeness_and_cheater_soundness() -> None:
    clauses = generate_random_3sat(8, ratio=2.5, seed=92531)
    true_cnt = brute_force_count_3sat(clauses, 8)
    honest = run_sumcheck_protocol(
        clauses, 8, P_LARGE, true_cnt, cheating=False, rng=random.Random(101)
    )
    assert honest["accepted"] is True
    assert honest["prover_ops"] > 100 * honest["verifier_ops"]

    # Small prime optimal cheating prover caught with high probability
    c_small = generate_random_3sat(6, ratio=2.5, seed=92532)
    h_small = brute_force_count_3sat(c_small, 6)
    degs = arithmetize_3sat_degrees(c_small, 6)
    assert sum(degs) < 101
    honest_s = run_sumcheck_protocol(
        c_small, 6, 101, h_small % 101, cheating=False, rng=random.Random(202)
    )
    assert honest_s["accepted"] is True

    rng = random.Random(303)
    rej = sum(
        1
        for _ in range(40)
        if not run_sumcheck_protocol(
            c_small, 6, 101, (h_small + 1) % 101, cheating=True, rng=rng
        )["accepted"]
    )
    assert rej >= 15  # theory >= 1 - 45/101 ~ 55%


def test_h254_goldreich_p5_vs_5xor_exact_preimage() -> None:
    inst_lin = generate_goldreich_instance(16, 24, seed=92541, nonlinear=False)
    cnf_lin, xors_lin, nv_lin = encode_goldreich_cnf(inst_lin)
    res_xor = solve_c_cdcl_xor(
        cnf_lin, nv_lin, explicit_xors=xors_lin, auto_extract_xors=False
    )
    assert res_xor.status == "SAT" and res_xor.assignment is not None
    assert int(res_xor.stats["conflicts"]) == 0
    x_lin = [1 if res_xor.assignment[v] else 0 for v in range(1, 17)]
    assert eval_goldreich_prg(inst_lin["hyperedges"], x_lin, nonlinear=False) == inst_lin["y"]
    assert verify_solution(cnf_lin, res_xor.assignment)

    inst_p5 = generate_goldreich_instance(16, 24, seed=92542, nonlinear=True)
    cnf_p5, xors_p5, nv_p5 = encode_goldreich_cnf(inst_p5)
    for res in (
        solve_c_cdcl(cnf_p5, nv_p5),
        solve_c_cdcl_xor(cnf_p5, nv_p5, explicit_xors=xors_p5, auto_extract_xors=False),
    ):
        assert res.status == "SAT" and res.assignment is not None
        x_p5 = [1 if res.assignment[v] else 0 for v in range(1, 17)]
        assert eval_goldreich_prg(inst_p5["hyperedges"], x_p5, nonlinear=True) == inst_p5["y"]
        assert verify_solution(cnf_p5, res.assignment)


def test_h255_lpn_bkw_exact_recovery_and_noise_doubling() -> None:
    secret, A, b = generate_lpn_samples(12, 0.10, 8000, seed=92551)
    # Plain GF(2) Gauss fails on noisy equations
    g_sol = solve_gf2_system([int(A[i]) for i in range(24)], [int(b[i]) for i in range(24)], 12)
    assert g_sol != secret

    out = bkw_attack_lpn(A, b, 12, (4, 4, 4), true_secret_for_diagnostics=secret)
    assert out["recovered_secret"] == secret
    layers = out["layer_stats"]
    assert len(layers) == 3
    # Verify noise-doubling law: 0.10 -> 0.18 -> 0.2952
    assert abs(layers[0]["empirical_tau"] - 0.10) < 0.02
    assert abs(layers[1]["empirical_tau"] - 0.18) < 0.025
    assert abs(layers[2]["empirical_tau"] - 0.2952) < 0.03


def test_h256_lwe_exact_lll_and_kannan_babai() -> None:
    inst_easy = generate_lwe_instance(6, 12, 257, 1.0, seed=92561)
    B_red, U = exact_lll_reduce(inst_easy["basis"])
    ver = verify_lll_conditions_exact(inst_easy["basis"], B_red, U, delta=Fraction(3, 4))
    assert ver["all_verified"] is True
    assert abs(ver["det_u"]) == 1

    dec_easy = decode_lwe_lll_kannan_babai(inst_easy, verify_lll=True)
    assert dec_easy["lll_A_verified"] is True
    assert dec_easy["lll_K_verified"] is True
    assert dec_easy["babai_recovered"] is True
    assert dec_easy["kannan_recovered"] is True
    assert dec_easy["hermite_after"] < dec_easy["hermite_before"]

    # High noise sigma = 8.0 exceeds LLL decoding radius
    inst_hard = generate_lwe_instance(6, 12, 257, 8.0, seed=92562)
    dec_hard = decode_lwe_lll_kannan_babai(inst_hard, verify_lll=False)
    assert dec_hard["kannan_recovered"] is False
    v_b = babai_nearest_plane(B_red, inst_easy["b"])
    assert len(v_b) == 12


def test_h257_search_to_decision_and_valiant_vazirani() -> None:
    def oracle(cnf, nv):
        return solve_c_cdcl(cnf, nv, verify_sat=False).status == "SAT"

    clauses = generate_random_3sat(18, ratio=3.5, seed=92571)
    while not oracle(clauses, 18):
        clauses = generate_random_3sat(18, ratio=3.5, seed=92572)
    model, n_q = search_to_decision_witness(clauses, 18, oracle)
    assert model is not None
    assert n_q == 18
    assert verify_solution(clauses, model)

    # Valiant-Vazirani isolation on multi-solution n=10 instance
    seed = 92575
    while True:
        c10 = generate_random_3sat(10, ratio=3.2, seed=seed)
        sols = enumerate_all_3sat_solutions(c10, 10)
        if 12 <= len(sols) <= 48:
            break
        seed += 1
    vv = valiant_vazirani_experiment(c10, 10, sols, n_trials=60, seed=92579)
    assert vv["exceeds_1_over_8n"] is True
    assert vv["isolated_witness_verified_by_cdcl_xor"] is True
    assert vv["peak_isolation_rate"] >= 0.20


def test_h258_planted_clique_aks_spectral_exact() -> None:
    A, true_clq = generate_planted_clique(96, 20, seed=92581)
    assert verify_exact_clique(A, true_clq, 20)
    rec, lam1 = recover_clique_aks_spectral(A, 20)
    assert lam1 > math.sqrt(96)
    assert verify_exact_clique(A, rec, 20)


def test_h259_lipton_berlekamp_welch_exact() -> None:
    p = 1009
    # Direct Berlekamp-Welch decoding test on deg-5 polynomial with 8 errors out of 25 points
    true_poly = [17, 42, 314, 271, 88, 99]
    xs = list(range(1, 26))
    ys = [poly_eval_mod_p(true_poly, x, p)[0] for x in xs]
    for err_idx in [0, 3, 7, 11, 14, 18, 21, 24]:
        ys[err_idx] = (ys[err_idx] + 55) % p
    dec = berlekamp_welch_decode_mod_p(xs, ys, deg=5, max_errors=9, p=p)
    assert dec == true_poly

    # End-to-end Lipton self-correction on 4x4 Perm_4 mod 1009 with adversarial oracle
    rng = np.random.default_rng(92591)
    targets = [rng.integers(0, p, size=(4, 4), dtype=np.int64) for _ in range(5)]
    t_keys = {M.tobytes() for M in targets}

    def adv_oracle(M: np.ndarray) -> int:
        tv = exact_perm_mod_p(M, p)
        if M.tobytes() in t_keys:
            return (tv + 7) % p
        if (hash(M.tobytes()) & 0xFFFF) < int(0.15 * 65536):
            return (tv + 13) % p
        return tv

    for X in targets:
        truth = exact_perm_mod_p(X, p)
        assert adv_oracle(X) != truth
        est, _ = lipton_self_correct_perm(X, adv_oracle, p, n_points=35, max_errors=15, rng=rng)
        assert est == truth


def test_h260_blr_fwht_identity_and_universal_bent_law() -> None:
    # Check noisy linear + Bent_4/Bent_6/Bent_8 on n=8
    f0 = make_noisy_linear(8, 0.0, 92601)
    f15 = make_noisy_linear(8, 0.15, 92602)
    b4 = make_bent_function(8, 2)
    b6 = make_bent_function(8, 3)
    b8 = make_bent_function(8, 4)

    r0 = exact_blr_analysis(f0, 8)
    r15 = exact_blr_analysis(f15, 8)
    rb4 = exact_blr_analysis(b4, 8)
    rb6 = exact_blr_analysis(b6, 8)
    rb8 = exact_blr_analysis(b8, 8)

    for r in (r0, r15, rb4, rb6, rb8):
        assert r["fwht_identity_exact_match"] is True
        assert r["rej_ge_dist"] is True

    assert r0["exact_dist_fraction"] == "0" and r0["fwht_rej_fraction"] == "0"
    assert r15["self_correction_100pct"] is True
    assert rb4["fwht_rej_fraction"] == "15/32"
    assert rb6["exact_dist_fraction"] == "7/16" and rb6["fwht_rej_fraction"] == "63/128"
    assert rb8["exact_dist_fraction"] == "15/32" and rb8["fwht_rej_fraction"] == "255/512"


def test_h261_savitch_rl_and_reingold_squaring() -> None:
    A_p = build_path_graph(10)
    A_p[4, 5] = 0
    A_p[5, 4] = 0
    assert savitch_live_unmemoized(A_p, 0, 4, 4) == savitch_exact_call_tracker(A_p, 0, 4, 4)
    assert savitch_live_unmemoized(A_p, 0, 9, 4) == savitch_exact_call_tracker(A_p, 0, 9, 4)
    assert savitch_live_unmemoized(A_p, 0, 4, 4)[0] is bfs_reachable(A_p, 0, 4)
    assert savitch_live_unmemoized(A_p, 0, 9, 4)[0] is bfs_reachable(A_p, 0, 9)

    # Exact path hitting time = (n - 1)^2
    A_p16 = build_path_graph(16)
    assert abs(exact_rl_hitting_time(A_p16, 0, 15) - 225.0) < 1e-8

    # Lollipop > Path > Expander at n=24
    A_exp = build_3regular_expander(24, seed=92611)
    A_lol, ls, lt = build_lollipop_graph(24)
    ht_exp = exact_rl_hitting_time(A_exp, 0, 12)
    ht_path = exact_rl_hitting_time(build_path_graph(24), 0, 23)
    ht_lol = exact_rl_hitting_time(A_lol, ls, lt)
    assert ht_lol > ht_path > ht_exp

    sq = lazy_walk_spectral_squaring(A_exp, [1, 2, 4, 8])
    assert sq["exact_squaring_verified"] is True


def test_h262_blelloch_adder_and_lfmis() -> None:
    ratios = []
    for n_bits in (8, 16, 32, 64):
        mask = (1 << n_bits) - 1
        rng = random.Random(92620 + n_bits)
        for a, b in [(0, 0), (mask, 1), (mask, mask), (rng.getrandbits(n_bits), rng.getrandbits(n_bits))]:
            got, bd, rd = blelloch_prefix_adder_with_depth(a, b, n_bits)
            assert got == a + b
        ratios.append(rd / bd)
    assert ratios[0] < ratios[1] < ratios[2] < ratios[3]

    # Adversarial chain n=32: LFMIS depth == 31 while Luby finishes in O(log n) rounds
    adj = [[] for _ in range(32)]
    for i in range(31):
        adj[i].append(i + 1)
        adj[i + 1].append(i)
    lf = compute_lfmis_and_depth(adj)
    assert lf["valid_mis"] is True
    assert lf["causal_sequential_depth"] == 31
    lb = compute_luby_parallel_mis(adj, seed=92629)
    assert lb["valid_mis"] is True
    assert lb["parallel_rounds"] < 10


def test_wave24_json_integrity_and_schema() -> None:
    assert WAVE24_JSON.exists(), "data/campaign_200/wave_24.json must exist"
    payload = json.loads(WAVE24_JSON.read_text(encoding="utf-8"))
    assert payload["wave"] == "wave_24"
    assert payload["campaign"] == "campaign_200"
    assert payload["hypotheses_count"] == 10
    assert len(payload["hypotheses"]) == 10
    assert len(payload["spawned_questions"]) == 3

    expected_ids = [f"H-{i}" for i in range(253, 263)]
    assert [h["id"] for h in payload["hypotheses"]] == expected_ids
    valid_statuses = {"confirmed", "partial", "surprising_twist", "refuted"}
    for h in payload["hypotheses"]:
        assert h["status"] in valid_statuses
        assert isinstance(h["metrics"], dict) and h["metrics"]
        assert isinstance(h["conclusion"], str) and len(h["conclusion"]) > 30

    by_id = {h["id"]: h for h in payload["hypotheses"]}
    assert by_id["H-253"]["metrics"]["honest_passed"] == 10
    assert by_id["H-254"]["metrics"]["all_preimages_verified_G_eq_y"] is True
    assert by_id["H-254"]["metrics"]["linear_5xor_all_zero_conflicts_n12_to_96"] is True
    assert by_id["H-255"]["metrics"]["all_bkw_exact_recovery"] is True
    assert by_id["H-256"]["metrics"]["all_lll_exact_conditions_verified"] is True
    assert by_id["H-257"]["metrics"]["search_to_decision_verified"] == 20
    assert by_id["H-258"]["metrics"]["all_recovered_cliques_verified_exact"] is True
    assert by_id["H-259"]["metrics"]["all_configs_50_of_50_exact"] is True
    assert by_id["H-260"]["metrics"]["all_fwht_identities_exact_fraction_match"] is True
    assert by_id["H-261"]["metrics"]["all_savitch_bfs_parity_and_depth_ok"] is True
    assert by_id["H-262"]["metrics"]["all_adder_pairs_exact"] is True
    assert by_id["H-262"]["metrics"]["all_mis_certificates_valid"] is True
