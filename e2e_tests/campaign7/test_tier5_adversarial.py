"""Tier 5: White-Box Adversarial & Regression Test Suite for Campaign 7 (Waves 47–51).

Covers all 12 white-box bugs and adversarial coverage gaps discovered across:
- Waves 47–51 algorithmic kernels (Challenger 1 BUG-1..BUG-7 + edge coverage)
- `scripts/daily_research_pipeline.py` (`_replace_js_const_block`, `sync_kg_html`),
  `dashboard/knowledge_graph.html` + external mirror, `scripts/run_campaign7_frontier.py`,
  and cross-artifact ledger/KG/HTML/Lean parity (Challenger 2 BUG-1..BUG-5 + GAP-1..GAP-2).

All Campaign 7 wave modules are imported lazily inside test functions per `TEST_INFRA.md`.
"""

from __future__ import annotations

import html as html_lib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from . import conftest as c7


# ---------------------------------------------------------------------------
# Node.js Headless DOM-Stub Helper for Adversarial Dashboard Testing
# ---------------------------------------------------------------------------


def _run_node_dashboard(
    html_path: Path,
    js_body: str,
    custom_nodes: Optional[list[dict[str, Any]]] = None,
    custom_edges: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Evaluate dashboard inline JS (optionally overriding INITIAL_NODES/EDGES) in Node v22 vm."""
    html_text = html_path.read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*?)</script>", html_text)
    assert m is not None, f"Missing inline <script> in {html_path}"
    src = m.group(1)
    if custom_nodes is not None:
        nodes_block = f"// BEGIN_INITIAL_NODES\nconst INITIAL_NODES = {json.dumps(custom_nodes)};\n// END_INITIAL_NODES"
        src = re.sub(
            r"^[ \t]*// BEGIN_INITIAL_NODES[ \t]*$[\s\S]*?^[ \t]*// END_INITIAL_NODES[ \t]*$",
            lambda _: nodes_block,
            src,
            count=1,
            flags=re.MULTILINE,
        )
    if custom_edges is not None:
        edges_block = f"// BEGIN_INITIAL_EDGES\nconst INITIAL_EDGES = {json.dumps(custom_edges)};\n// END_INITIAL_EDGES"
        src = re.sub(
            r"^[ \t]*// BEGIN_INITIAL_EDGES[ \t]*$[\s\S]*?^[ \t]*// END_INITIAL_EDGES[ \t]*$",
            lambda _: edges_block,
            src,
            count=1,
            flags=re.MULTILINE,
        )
    harness = f"""
const vm = require("vm");
const src = {json.dumps(src)} + `
globalThis.__api = {{
  get nodes() {{ return nodes; }},
  get edges() {{ return edges; }},
  renderAll, showRevisited, showOpenFrontiers, resetAll,
  focusNode, focusEdge, populateFromSelect, addCustomTrail
}};`;
const els = {{}};
const mk = (id, v = "") => ({{ id, value: v, textContent: "", innerHTML: "", classList: {{ toggle() {{}} }} }});
["filter-area","filter-status","search-input","graph-stats","graph-svg","inspector-content",
 "composer-panel","new-from","new-question","new-label","new-status","new-answer","yaml-output","copy-btn"]
  .forEach(k => els[k] = mk(k, k.startsWith("filter") ? "all" : ""));
const ctx = vm.createContext({{
  document: {{ documentElement: {{}}, getElementById: id => els[id] || (els[id] = mk(id)) }},
  window: {{ addEventListener() {{}} }},
  getComputedStyle: () => ({{ getPropertyValue: () => "" }}),
  navigator: {{ clipboard: {{ writeText() {{}} }} }},
  setTimeout: () => {{}},
}});
vm.runInContext(src, ctx);
const api = ctx.__api;
const result = (() => {{ {js_body} }})();
process.stdout.write(JSON.stringify(result));
"""
    proc = subprocess.run(["node"], input=harness, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"Node probe failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Part A: Algorithmic White-Box Adversarial Tests (Waves 47–51)
# ---------------------------------------------------------------------------


def test_tier5_adv_wave47_kw_msp_and_d1_adversarial_edges() -> None:
    """Guards W47 BUG-1..BUG-3 + exhaustive 3-var monotone DP + non-monotone + even-entry exact_d1 + dual_msp."""
    import numpy as np
    from pnp_lab.case_studies.algebraic import wave47_karchmer_wigderson as w47

    # BUG-1 regression: build_st_conn_msp for s == t and self-loops over F_2 and F_3
    edges_k3 = w47.complete_graph_edges(3)
    tt_same = w47.truth_table_from_fn(3, lambda m: w47.eval_st_conn(m, 3, edges_k3, 0, 0))
    for p in (2, 3):
        M, L, t = w47.build_st_conn_msp(3, edges_k3, 0, 0, p)
        assert w47.verify_msp(M, L, t, p, 3, tt_same) == (True, 0)

    edges_2l = [(0, 0), (1, 1), (0, 1)]
    tt_2l = w47.truth_table_from_fn(3, lambda m: w47.eval_st_conn(m, 2, edges_2l, 0, 1))
    for p in (2, 3):
        M2, L2, t2 = w47.build_st_conn_msp(2, edges_2l, 0, 1, p)
        assert w47.verify_msp(M2, L2, t2, p, 3, tt_2l) == (True, 0)

    # BUG-2 regression: eval_clique3 on sparse graphs & reversed edge tuples
    assert w47.eval_clique3(0b11, 3, [(0, 1), (1, 2)]) == 0
    assert w47.eval_clique3(0b111, 3, [(1, 0), (0, 2), (1, 2)]) == 1
    assert w47.eval_clique3(0b110, 3, [(1, 0), (0, 2), (1, 2)]) == 0

    # BUG-3 regression: weighted_adv_plus_bound on constant functions & build_parity_formula([])
    assert w47.weighted_adv_plus_bound(3, [], [7]) == {"adv_plus_unique": 0.0, "adv_plus_inv_diff": 0.0}
    assert w47.weighted_adv_plus_bound(3, [0], []) == {"adv_plus_unique": 0.0, "adv_plus_inv_diff": 0.0}
    with pytest.raises(ValueError):
        w47.build_parity_formula([])

    # Exhaustive all-18 non-constant 3-var monotone functions DP consistency
    mon3 = [
        [(m >> x) & 1 for x in range(8)]
        for m in range(1, 255)
        if w47.is_monotone_tt([(m >> x) & 1 for x in range(8)], 3)
    ]
    assert len(mon3) == 18
    for tt in mon3:
        a_min, b_max = w47.minterms_and_maxterms(tt, 3)
        d, f_d, p_d = w47.exact_kw_depth_certified(3, a_min, b_max, monotone=True, max_d=5)
        l_sz, f_l = w47.exact_monotone_formula_size(3, a_min, b_max, max_leaves=8)
        sd = w47.exact_monotone_size_depth_pareto(3, a_min, b_max, max_leaves=8, target_depth=d)
        assert f_d is not None and p_d is not None and f_l is not None
        assert [f_d.eval_int(x) for x in range(8)] == tt
        assert [f_l.eval_int(x) for x in range(8)] == tt
        assert sd["exact_min_leaves_L_plus"] == l_sz
        assert sd["target_depth_witness"] is not None
        assert sd["target_depth_witness"].depth() == d

    # Non-monotone input rejected by monotone=True, solved by monotone=False
    assert w47.exact_kw_depth_certified(2, [1, 2], [0, 3], monotone=True, max_d=4) == (-1, None, None)
    d_xor, f_xor, p_xor = w47.exact_kw_depth_certified(2, [1, 2], [0, 3], monotone=False, max_d=4)
    assert d_xor == 2 and f_xor is not None and p_xor is not None
    assert w47.verify_kw_protocol(p_xor, [1, 2], [0, 3], monotone=False)

    # exact_d1_fast on even-entry matrix (rank_F2 = 0 < rank_R = 4) & constant-function dual_msp
    assert w47.exact_d1_fast(2 * np.eye(4, dtype=np.int64), max_d=5) == 2
    Md0, Ld0, td0 = w47.dual_msp([[0, 0]], [0], [1, 0], 2)
    assert w47.verify_msp(Md0, Ld0, td0, 2, 1, [1, 1]) == (True, 0)
    Md1, Ld1, td1 = w47.dual_msp([[1, 0]], [0], [0, 0], 2)
    assert w47.verify_msp(Md1, Ld1, td1, 2, 1, [0, 0]) == (True, 0)


def test_tier5_adv_wave48_finegrained_boundary_and_degenerate_inputs() -> None:
    """Guards W48 BUG-4 + degenerate CNF->r-OV, minimal OV->Diam/LCS, Conv3SUM/3SUM & APSP/Metricity."""
    import numpy as np
    from pnp_lab.case_studies.algebraic import wave48_finegrained_seth_kx as w48

    # Degenerate CNF -> r-OV parity (empty CNF, empty clause, tautology, duplicate literals, n==r)
    for cnf, nv, r in [
        ([], 4, 2),
        ([()], 4, 2),
        ([(1, -1)], 4, 2),
        ([(1, 1, 2), (-1, -1)], 4, 2),
        ([(1, 2), (-1, 3)], 3, 3),
    ]:
        sets_m, _ = w48.ksat_to_rov(cnf, nv, r)
        _, c_raw, _ = w48.solve_rov_exact(sets_m, count_all=True, dedup=False)
        _, c_ded, _ = w48.solve_rov_exact(sets_m, count_all=True, dedup=True)
        assert c_raw == c_ded == w48.brute_force_count_sat(cnf, nv)

    # Minimal N=1, d=1..2 OV -> Diameter & OV -> LCS round-trip
    for A, B, d, exp_orth in [
        ([0], [0], 1, True),
        ([1], [1], 1, False),
        ([0b01], [0b10], 2, True),
        ([0b11], [0b11], 2, False),
    ]:
        adj, _ = w48.ov_to_diameter_graph(A, B, d)
        diam, _ = w48.exact_graph_diameter(adj)
        assert diam == (3 if exp_orth else 2)
        sa, sb, thr, _ = w48.ov_to_lcs_strings(A, B, d)
        bp = w48.lcs_length_bitparallel(sa, sb)
        dp_len, _, pairs = w48.lcs_dp_with_traceback(sa, sb)
        assert bp == dp_len and (bp >= thr) is exp_orth
        wit = w48.extract_ov_witness_from_lcs_alignment(A, B, d, pairs, sa, sb)
        assert (wit is not None) is exp_orth

    with pytest.raises(RuntimeError):
        w48.exact_graph_diameter([[1], [0], []])

    # Conv3SUM / 3SUM boundary (n=1, block_ell > n, negative ints, empty)
    assert w48.conv3sum_to_zero_triangle_solve([5], [7], [12], block_ell=1)[0] == (0, 0)
    assert w48.conv3sum_to_zero_triangle_solve([5], [7], [13], block_ell=1)[0] is None
    assert w48.conv3sum_to_zero_triangle_solve([1, 2, 3], [4, 5, 6], [0, 0, 0, 8, 0], block_ell=10)[0] == (1, 2)
    wit_neg, _ = w48.three_sum_via_conv3sum_zero_triangle([-100, -50], [-25, 10], [-125, 999], R=5, L=4, n_hashes=4)
    assert wit_neg == (-100, -25, -125)
    assert w48.three_sum_via_conv3sum_zero_triangle([], [], [], R=4, L=2)[0] is None

    # BUG-4 regressions: unsorted scope & n_vars < k in kikuchi (both k=3 and k=4)
    lam_sorted_3 = w48.kikuchi_spectral_stat([((1, 2, 3), 0)], 4, 3)
    lam_unsorted_3 = w48.kikuchi_spectral_stat([((3, 1, 2), 0)], 4, 3)
    assert abs(lam_sorted_3 - lam_unsorted_3) < 1e-12
    lam_sorted_4 = w48.kikuchi_spectral_stat([((1, 2, 3, 4), 1)], 5, 4)
    lam_unsorted_4 = w48.kikuchi_spectral_stat([((4, 2, 1, 3), 1)], 5, 4)
    assert abs(lam_sorted_4 - lam_unsorted_4) < 1e-12
    with pytest.raises(ValueError):
        w48.kikuchi_spectral_stat([], 1, 3)
    with pytest.raises(ValueError):
        w48.kikuchi_spectral_stat([], 3, 4)

    # BUG-4 regressions: 0x0 and shape validation in APSP/Metricity
    empty_m = np.zeros((0, 0), dtype=np.int64)
    res_mp, calls_mp = w48.min_plus_via_negtri_oracle(empty_m, empty_m)
    assert res_mp.shape == (0, 0) and calls_mp == 0
    D0, s0, p0 = w48.negtri_to_metricity(empty_m, empty_m, empty_m)
    assert D0.shape == (0, 0) and (s0, p0) == (6, 3)
    with pytest.raises(ValueError):
        w48.negtri_to_metricity(
            np.zeros((2, 2), dtype=np.int64),
            np.zeros((3, 3), dtype=np.int64),
            np.zeros((2, 2), dtype=np.int64),
        )
    with pytest.raises(ValueError):
        w48.negtri_to_metricity(
            np.zeros((2, 3), dtype=np.int64),
            np.zeros((2, 3), dtype=np.int64),
            np.zeros((2, 3), dtype=np.int64),
        )

    neg_off = np.array([[0, -1], [-1, 0]], dtype=np.int64)
    assert w48.check_metricity_exact(neg_off)[0] is False
    assert w48.metricity_via_negtri(neg_off)[0] is False

    # BUG-4 regressions: train_and_eval_width3_dnf empty test/train/features guards (no NaN / empty argmax)
    with pytest.raises(ValueError):
        w48.train_and_eval_width3_dnf(
            np.zeros((4, 3), dtype=np.int8),
            np.array([1, 1, 0, 0]),
            np.zeros((0, 3), dtype=np.int8),
            np.array([]),
        )
    with pytest.raises(ValueError):
        w48.train_and_eval_width3_dnf(
            np.zeros((0, 3), dtype=np.int8),
            np.array([]),
            np.zeros((2, 3), dtype=np.int8),
            np.array([1, 0]),
        )
    with pytest.raises(ValueError):
        w48.train_and_eval_width3_dnf(
            np.zeros((4, 0), dtype=np.int8),
            np.array([1, 1, 0, 0]),
            np.zeros((2, 0), dtype=np.int8),
            np.array([1, 0]),
        )


def test_tier5_adv_wave49_euclidean_price_degenerate_and_border_eps() -> None:
    """Guards W49 BUG-5 + zero/empty tensors + ky_fan edge k + extreme eps=1e-12 numerical stability."""
    import math
    import numpy as np
    from pnp_lab.case_studies.algebraic import wave49_raz_euclidean_price as w49

    # Zero tensor, zero NCPoly, empty matrix, ky_fan edge k
    st_zero = w49.multi_cut_euclidean_price_stats(np.zeros((2, 2, 2, 2)))
    assert st_zero["min_rank"] == 0 and st_zero["max_op_norm"] == 0.0 and st_zero["self_dual_lower_bound"] == 0.0
    st_nc0 = w49.nc_poly_multi_cut_stats({}, 4)
    assert st_nc0["num_words"] == 0 and st_nc0["min_rank"] == 0
    assert w49.cut_spectral_metrics(np.zeros((0, 3)))["rank"] == 0
    assert w49.ky_fan_norm(np.eye(3), 0) == 0.0
    assert w49.ky_fan_norm(np.eye(3), -2) == 0.0
    assert abs(w49.ky_fan_norm(np.eye(3), 10) - 3.0) < 1e-12

    # BUG-5 regressions: empty cuts / degree <= 1 / 0-size fenchel / eps == 0.0
    st_1d = w49.multi_cut_euclidean_price_stats(np.array([1.0, 2.0]))
    assert st_1d["num_cuts"] == 0 and st_1d["min_rank"] == 0 and st_1d["max_rank"] == 0
    st_empty_cuts = w49.multi_cut_euclidean_price_stats(np.ones((2, 2, 2)), cuts=[])
    assert st_empty_cuts["num_cuts"] == 0 and st_empty_cuts["min_rank"] == 0
    st_nc1 = w49.nc_poly_multi_cut_stats({}, 1)
    assert st_nc1["num_cuts"] == 0 and st_nc1["min_rank"] == 0
    assert w49.fenchel_dual_bound(np.ones((2, 2)), np.ones((2, 2)), []) == 0.0
    assert w49.fenchel_dual_bound(np.zeros((0, 0)), np.zeros((0, 0)), [(0,)]) == 0.0
    with pytest.raises(ValueError):
        w49.x2y_border_tensor(0.0)
    with pytest.raises(ValueError):
        w49.evaluate_laurent_scheme(*w49.get_w3_exact_border_witness(), 0.0)

    # Extreme eps -> 0 numerical stability (finite, no NaN/Inf)
    T_tiny, price_tiny = w49.x2y_border_tensor(1e-12)
    st_tiny = w49.cut_spectral_metrics(w49.flatten_tensor_cut(T_tiny, (0,)))
    assert math.isfinite(price_tiny) and price_tiny > 1e11
    assert all(math.isfinite(float(v)) for v in st_tiny.values())


def test_tier5_adv_wave50_cdcl_full_policy_fuzz_and_timeout_resume() -> None:
    """Guards W50 BUG-6 (consecutive timeout resume on UNSAT & SAT + invalid decay) + 20-config policy fuzz."""
    import random
    from pnp_lab.case_studies.sat3 import wave50_bilevel_cdcl_evolution as w50
    from pnp_lab.case_studies.sat3.cdcl_proof_logger import generate_php_general
    from pnp_lab.case_studies.sat3.hard_instances import xor_equation_to_cnf
    from pnp_lab.case_studies.sat3.solvers.dpll import solve_backtracking
    from pnp_lab.case_studies.sat3.verifier import verify_solution

    # BUG-6 regression: consecutive timeout resume on UNSAT must NEVER corrupt 2-WL state
    cnf_unsat = [(-1, 2), (-1, -2), (1, 2), (1, -2)]
    solver = w50.MechanismCDCLSolver(cnf_unsat, 2, config=w50.MechanismConfig(phase_policy="positive"))
    assert solver.solve(max_conflicts=1).status == "timeout"
    assert solver.solve(max_conflicts=2).status == "timeout"
    r3 = solver.solve(max_conflicts=100)
    assert r3.status == "unsat" and r3.satisfiable is False and r3.assignment is None
    assert r3.stats.decided_by == "cdcl"

    # BUG-6 regression: consecutive timeout resume on SAT produces a verified witness
    cnf_sat = [
        (-1, -2, -3),
        (-1, -2, 3),
        (-1, 2, -3),
        (1, 2, 3),
        (-4, -5, -6),
        (-4, -5, 6),
        (-4, 5, -6),
        (4, 5, 6),
    ]
    solver_sat = w50.MechanismCDCLSolver(cnf_sat, 6, config=w50.MechanismConfig(phase_policy="positive"))
    assert solver_sat.solve(max_conflicts=1).status == "timeout"
    assert solver_sat.solve(max_conflicts=2).status == "timeout"
    rs = solver_sat.solve(max_conflicts=100)
    assert rs.status == "sat" and rs.satisfiable is True and rs.assignment is not None
    assert verify_solution(cnf_sat, rs.assignment)
    assert rs.stats.decided_by == "cdcl"

    # Invalid decay validation
    with pytest.raises(ValueError):
        w50.MechanismCDCLSolver([(1, 2)], 2, config=w50.MechanismConfig(var_decay=0.0))
    with pytest.raises(ValueError):
        w50.MechanismCDCLSolver([(1, 2)], 2, config=w50.MechanismConfig(clause_decay=0.0))
    with pytest.raises(ValueError):
        w50.MechanismCDCLSolver([(1, 2)], 2, config=w50.MechanismConfig(var_decay=1.5))

    # Aggressive 20-config matrix covering all restart x deletion x branching x phase x escalations
    configs = [
        w50.MechanismConfig(
            restart_policy=rp,
            restart_base=1,
            geo_factor=1.1,
            deletion_policy=dp,
            reduce_init=2,
            reduce_inc=2,
            delete_fraction=0.8,
            glue_lbd=1,
            branching_policy="vsids" if (i % 2 == 0) else "lrb",
            phase_policy=w50.PHASE_POLICIES[i % 4],
            rephase_interval=2,
            enable_xor_gf2=True,
            enable_vivification=True,
            vivify_interval=2,
            enable_php_symbreak=True,
            seed=i,
        )
        for i, (rp, dp) in enumerate(
            [(rp, dp) for rp in w50.RESTART_POLICIES for dp in w50.DELETION_POLICIES]
        )
    ]
    p22, nv22 = generate_php_general(2, n_pigeons=2, encoding="naive_pairwise")
    p32, nv32 = generate_php_general(2, n_pigeons=3, encoding="naive_pairwise")
    rng = random.Random(50777)
    mixed_cases = []
    for _ in range(6):
        c = [
            tuple(rng.choice([-1, 1]) * rng.randint(1, 8) for _ in range(rng.choice([1, 2, 3, 4])))
            for _ in range(30)
        ]
        mixed_cases.append((c, 8, solve_backtracking(c, 8)[0] is not None))

    suite = [
        ([], 0, True),
        ([()], 0, False),
        ([(1, -1), (2, -2, 1)], 2, True),
        ([(1, 1), (-1, -1)], 1, False),
        (xor_equation_to_cnf((1, 2, 3), 1) + [(1, 2, 3)], 3, True),
        (
            xor_equation_to_cnf((1, 2), 1)
            + xor_equation_to_cnf((2, 3), 1)
            + xor_equation_to_cnf((1, 3), 1),
            3,
            False,
        ),
        (p22, nv22 + 1, True),
        (p32 + [(1, -1), p32[-1]], nv32, False),
        *mixed_cases,
    ]
    for cnf, nv, gt in suite:
        for cfg in configs:
            res = w50.solve_mechanism_cdcl(cnf, nv, config=cfg)
            assert res.satisfiable is gt
            if gt:
                assert res.assignment is not None and verify_solution(cnf, res.assignment)

    # Statistical primitive boundaries
    assert w50.compute_spearman_rho([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) == 0.0
    assert w50.compute_spearman_rho([], []) == 0.0
    assert w50.paired_permutation_pvalue([])["p_value"] == 1.0


def test_tier5_adv_wave51_qac0_qacf0_boundary_and_gate_guards() -> None:
    """Guards W51 BUG-7 (duplicate-qubit Hadamard parity + bounds checks) + boundary quantum regimes."""
    import numpy as np
    from pnp_lab.case_studies.algebraic import wave51_qac0_qacf0_boundary as w51

    rng = np.random.default_rng(51777)
    st4 = np.zeros(16, dtype=np.complex128)
    st4[0] = 1.0

    # BUG-7 regression: apply_hadamard_qubits_batch consistent semantics across <=2 and >2 qubits
    h_dup2 = w51.apply_hadamard_qubits_batch(st4, [0, 0], 4)
    h_one = w51.apply_hadamard_qubits_batch(st4, [0], 4)
    h_dup4 = w51.apply_hadamard_qubits_batch(st4, [0, 1, 2, 0], 4)
    h_three = w51.apply_hadamard_qubits_batch(st4, [0, 1, 2], 4)
    assert np.allclose(h_dup2, h_one) and np.allclose(h_dup4, h_three)
    with pytest.raises(ValueError):
        w51.apply_hadamard_qubits_batch(st4, [-1], 4)
    with pytest.raises(ValueError):
        w51.apply_hadamard_qubits_batch(st4, [4], 4)

    # BUG-7 regression: bounds checks on apply_fanout_k_batch, parity_tree, structured_d1, choi_state
    with pytest.raises(ValueError):
        w51.apply_fanout_k_batch(st4, 0, [-1], 4)
    with pytest.raises(ValueError):
        w51.apply_fanout_k_batch(st4, 0, [4], 4)
    with pytest.raises(ValueError):
        w51.apply_fanout_k_batch(st4, 4, [0], 4)
    with pytest.raises(ValueError):
        w51.apply_fanout_k_batch(st4, 1, [1], 4)
    with pytest.raises(ValueError):
        w51.eval_qac0_parity_tree(0)
    with pytest.raises(ValueError):
        w51.eval_qac0_structured_d1_wide_cz_parity(0)
    with pytest.raises(ValueError):
        w51.compute_output_choi_state(np.array([[1.0]], dtype=np.complex128), 0, 0)

    # Boundary quantum regimes: depth=0, ancilla=0, total_q=1, k=0/1, cut=0/n, n=0
    spec_d0 = w51.sample_qac0_circuit_spec(total_q=3, depth=0, rng=rng)
    out_d0 = w51.apply_qac0_circuit_batch(np.eye(8)[0], spec_d0)
    assert abs(float(np.vdot(out_d0, out_d0).real) - 1.0) < 1e-12

    spec_1q = w51.sample_qac0_circuit_spec(total_q=1, depth=0, rng=rng)
    v_1q = w51.build_qac0_isometry(spec_1q, n_in=1, n_anc=0)
    assert w51.compute_output_choi_state(v_1q, n_in=1, n_anc=0)["trace_err"] < 1e-12

    assert abs(w51.simulate_fanout_phase_kickback(4, 1, 0.5, two_layers=False)["mean_purity"] - 1.0) < 1e-12
    assert w51.build_fanout_tree_cat_and_parity(3, 2, 0)["reached_qubits"] == 1.0
    assert w51.build_fanout_tree_cat_and_parity(3, 0, 2)["reached_qubits"] == 1.0
    assert w51.compute_bipartite_entanglement_state(st4, 4, cut=0)["entropy_bits"] == 0.0
    assert w51.compute_bipartite_entanglement_state(st4, 4, cut=4)["entropy_bits"] == 0.0
    assert w51.boolean_fourier_metrics(np.zeros(8), 3)["w_gt2"] == 0.0

    # Negative spec verification: overlapping CZ_2 and non-unitary 1q layers
    ov_spec = w51.build_qac0_block_product_cat6_spec(1)
    ov_spec["cz_layers"] = [[[0, 1], [1, 2]]]
    _, valid_ov = w51.verify_cz2_qac0_spec(ov_spec)
    assert valid_ov is False
    bad_u = w51.build_qac0_block_product_cat6_spec(0)
    bad_u["u_layers"] = [[np.zeros((2, 2), dtype=np.complex128)] * 6]
    u_err_bad, _ = w51.verify_cz2_qac0_spec(bad_u)
    assert u_err_bad > 1.0


# ---------------------------------------------------------------------------
# Part B: Pipeline, Dashboard HTML/JS & Cross-Artifact Adversarial Tests
# ---------------------------------------------------------------------------


def test_tier5_sync_kg_html_adversarial_sentinels_html5_and_prose_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guards C2 BUG-1 & BUG-2: embedded sentinels across repeated passes, <!-- <script>,
    indented sentinel-less fallback, banner isolation from <script> JSON, and partial exported_lean."""
    pipe = c7.load_script_module("scripts/daily_research_pipeline.py", "_c7_t5_pipe")
    tmp_html = tmp_path / "knowledge_graph.html"
    shutil.copy2(c7.DASHBOARD_HTML_PATH, tmp_html)
    monkeypatch.setattr(pipe, "KG_HTML_PATH", tmp_html)

    hostile_summary = (
        "Prose with // END_INITIAL_NODES and // BEGIN_INITIAL_EDGES and // END_INITIAL_EDGES, "
        "HTML5 <!-- <script> trap, and historical Inquiry Knowledge Graph v17 "
        "(79 Nodes · 140 Questions · 23 Revisited) with 79 nodes · 140 question edges & CS-06: Lean 4 (473 Thms)."
    )
    hostile_kg = {
        "version": 20,
        "nodes": [
            {
                "id": "n1",
                "label": "Hostile Node",
                "area": "p-vs-np",
                "kind": "concept",
                "depth": "deep",
                "summary": hostile_summary,
                "key_takeaway": "Keep prose intact.",
                "wiki_page": "wiki/index.md",
                "x": 0.5,
                "y": 0.5,
            }
        ],
        "edges": [
            {
                "id": "e1",
                "from": "n1",
                "to": "n1",
                "question": "Survives // END_INITIAL_EDGES?",
                "answer_summary": "Yes <!-- <script>",
                "status": "open",
            }
        ],
    }

    # Pass 1 & Pass 2 must both produce valid JS and preserve exact node/edge prose
    pipe.sync_kg_html(hostile_kg, total_hypotheses=590, exported_lean=600)
    pipe.sync_kg_html(hostile_kg, total_hypotheses=600, exported_lean=600)

    ok, msg = c7.check_html_js_syntax(tmp_html)
    assert ok, f"Post-sync JS invalid: {msg}"

    out_text = tmp_html.read_text(encoding="utf-8")
    script_body = c7.extract_inline_scripts(out_text)[0]
    assert "<!--" not in script_body, "Raw unescaped '<!--' left inside <script>"

    vm_res = c7.evaluate_html_in_node_vm(tmp_html)
    assert vm_res["initialNodes"][0]["summary"] == hostile_summary, (
        "sync_kg_html global regex mutated historical prose inside INITIAL_NODES!"
    )
    assert vm_res["initialEdges"][0]["answer_summary"] == "Yes <!-- <script>"

    # Partial exported_lean=600 must keep all Lean theorem counters in markup consistent
    markup = out_text.split("<script>", 1)[0]
    assert "CS-06: Lean 4 (600 Thms)" in markup
    assert "Lean 4 Kernel (600 Thms)" in markup
    assert "600 Exported" in markup

    # Sentinel-less fallback with indented closing `    ];` must NOT swallow INITIAL_EDGES
    no_sent_html = c7.DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    no_sent_html = re.sub(r"^[ \t]*// BEGIN_INITIAL_NODES[ \t]*\n", "", no_sent_html, flags=re.MULTILINE)
    no_sent_html = re.sub(
        r"\n\];\n[ \t]*// END_INITIAL_NODES", "\n    ];\n", no_sent_html, count=1
    )
    tmp_fallback = tmp_path / "fallback.html"
    tmp_fallback.write_text(no_sent_html, encoding="utf-8")
    monkeypatch.setattr(pipe, "KG_HTML_PATH", tmp_fallback)
    pipe.sync_kg_html(hostile_kg, total_hypotheses=600)
    ok_fb, msg_fb = c7.check_html_js_syntax(tmp_fallback)
    assert ok_fb, f"Indented fallback corrupted JS: {msg_fb}"
    vm_fb = c7.evaluate_html_in_node_vm(tmp_fallback)
    assert vm_fb["nodeCount"] == 1 and vm_fb["edgeCount"] == 1
    assert "// BEGIN_INITIAL_NODES" in tmp_fallback.read_text(encoding="utf-8")
    assert "// END_INITIAL_NODES" in tmp_fallback.read_text(encoding="utf-8")


def test_tier5_dashboard_revisited_filter_no_transitive_cascade_and_honors_search() -> None:
    """Guards C2 BUG-3: revisited filter must not cascade transitively, must be edge-order
    invariant, must honor search-input, and edge search must check dst.revisited."""
    chain_nodes = [
        {
            "id": "A",
            "label": "Alpha",
            "area": "p-vs-np",
            "kind": "concept",
            "depth": "deep",
            "summary": "s",
            "key_takeaway": "k",
            "wiki_page": "w",
            "x": 0.2,
            "y": 0.5,
            "revisited_on": "2026-12-25",
            "revisit_notes": "revA",
        },
        {
            "id": "B",
            "label": "Beta",
            "area": "p-vs-np",
            "kind": "concept",
            "depth": "deep",
            "summary": "s",
            "key_takeaway": "k",
            "wiki_page": "w",
            "x": 0.4,
            "y": 0.5,
        },
        {
            "id": "C",
            "label": "Gamma",
            "area": "p-vs-np",
            "kind": "concept",
            "depth": "deep",
            "summary": "s",
            "key_takeaway": "k",
            "wiki_page": "w",
            "x": 0.6,
            "y": 0.5,
        },
        {
            "id": "D",
            "label": "Delta",
            "area": "p-vs-np",
            "kind": "concept",
            "depth": "deep",
            "summary": "s",
            "key_takeaway": "k",
            "wiki_page": "w",
            "x": 0.8,
            "y": 0.5,
        },
    ]
    edges_fwd = [
        {"id": "e1", "from": "A", "to": "B", "question": "q1?", "answer_summary": "a1", "status": "answered"},
        {"id": "e2", "from": "B", "to": "C", "question": "q2?", "answer_summary": "a2", "status": "answered"},
        {"id": "e3", "from": "C", "to": "D", "question": "q3?", "answer_summary": "a3", "status": "answered"},
    ]
    body = """
      els["filter-status"].value = "revisited";
      api.renderAll();
      const s1 = els["graph-stats"].textContent;
      els["search-input"].value = "NONEXISTENT_TOKEN_999";
      api.renderAll();
      const s2 = els["graph-stats"].textContent;
      return { s1, s2 };
    """
    r_fwd = _run_node_dashboard(c7.DASHBOARD_HTML_PATH, body, chain_nodes, edges_fwd)
    r_rev = _run_node_dashboard(c7.DASHBOARD_HTML_PATH, body, chain_nodes, list(reversed(edges_fwd)))
    assert r_fwd["s1"] == r_rev["s1"] == "2/4 nodes · 1/3 question edges"
    assert r_fwd["s2"] == "0/4 nodes · 0/3 question edges"

    # Symmetric dst.revisited search under non-all statusFilter
    r_dst = _run_node_dashboard(
        c7.DASHBOARD_HTML_PATH,
        'els["filter-status"].value="open"; els["search-input"].value="unique_dst_rev"; api.renderAll(); return { s: els["graph-stats"].textContent };',
        [
            {
                "id": "s",
                "label": "Src",
                "area": "p-vs-np",
                "kind": "concept",
                "depth": "deep",
                "summary": "x",
                "key_takeaway": "k",
                "wiki_page": "w",
                "x": 0.2,
                "y": 0.5,
            },
            {
                "id": "d",
                "label": "Dst",
                "area": "p-vs-np",
                "kind": "concept",
                "depth": "deep",
                "summary": "x",
                "key_takeaway": "k",
                "wiki_page": "w",
                "x": 0.8,
                "y": 0.5,
                "revisit_notes": "UNIQUE_DST_REV",
            },
        ],
        [{"id": "e1", "from": "s", "to": "d", "question": "Q?", "answer_summary": "A", "status": "open"}],
    )
    assert r_dst["s"] == "2/2 nodes · 1/1 question edges"


def test_tier5_dashboard_xss_onclick_and_svg_status_attribute_hardening() -> None:
    """Guards C2 BUG-4: hostile IDs in onclick/onmousedown cannot break out after HTML entity
    decoding, and hostile e.status cannot inject SVG attributes into marker-end."""
    xss_nid = "bad');__XSS_NODE__=1;//\\\""
    xss_eid = "ebad');__XSS_EDGE__=2;//\\\""
    evil_status = 'open" onload="alert(1)" data-x="'
    res = _run_node_dashboard(
        c7.DASHBOARD_HTML_PATH,
        """
        api.focusNode(api.nodes[0].id);
        const inspNode = els["inspector-content"].innerHTML;
        api.focusEdge(api.edges[0].id);
        const inspEdge = els["inspector-content"].innerHTML;
        return { svg: els["graph-svg"].innerHTML, inspNode, inspEdge };
        """,
        [
            {
                "id": xss_nid,
                "label": "<img onerror=alert(1)>",
                "area": "p-vs-np",
                "kind": "concept",
                "depth": "deep",
                "summary": "s",
                "key_takeaway": "k",
                "wiki_page": "w",
                "x": 0.5,
                "y": 0.5,
            }
        ],
        [
            {
                "id": xss_eid,
                "from": xss_nid,
                "to": xss_nid,
                "question": "Q?",
                "answer_summary": "A",
                "status": evil_status,
            }
        ],
    )
    assert 'onload="alert(1)"' not in res["svg"]
    assert "<img onerror=" not in res["svg"]
    assert "<img onerror=" not in res["inspNode"]

    # Decode EVERY onclick/onmousedown attribute as a browser HTML parser does and execute in VM
    all_markup = res["svg"] + "\n" + res["inspNode"] + "\n" + res["inspEdge"]
    handlers = re.findall(r'\b(?:onclick|onmousedown)="([^"]*)"', all_markup)
    assert len(handlers) >= 5
    decoded = [html_lib.unescape(h) for h in handlers]
    check_js = f"""
const vm = require("vm");
const handlers = {json.dumps(decoded)};
let called = 0;
const sb = {{
  event: {{ stopPropagation() {{}} }},
  focusNode(id) {{ called++; }},
  focusEdge(id) {{ called++; }},
  startDrag(_e, id) {{ called++; }},
  __XSS_NODE__: 0, __XSS_EDGE__: 0,
}};
for (const h of handlers) vm.runInNewContext(h, sb);
process.stdout.write(JSON.stringify({{ called, x1: sb.__XSS_NODE__, x2: sb.__XSS_EDGE__ }}));
"""
    proc = subprocess.run(["node", "-e", check_js], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Decoded inline handler SyntaxError/crash:\n{proc.stderr}"
    out = json.loads(proc.stdout)
    assert out["x1"] == 0 and out["x2"] == 0 and out["called"] == len(handlers)


def test_tier5_dashboard_revisited_normalization_and_add_custom_trail_yaml() -> None:
    """Guards C2 BUG-5: boolean revisited does not crash search, revisited_on-only nodes are
    marked revisited, and addCustomTrail deduplicates edge IDs and emits parseable YAML."""
    res = _run_node_dashboard(
        c7.DASHBOARD_HTML_PATH,
        """
        els["search-input"].value = "needle";
        api.renderAll();
        const revOnOnly = api.nodes[1].revisited;
        els["new-from"].value = api.nodes[0].id;
        els["new-question"].value = "Does \\\\Omega work";
        els["new-label"].value = "Extended Resolution A";
        els["new-status"].value = "open";
        els["new-answer"].value = "Answer with \\\\Omega and trailing \\\\";
        api.addCustomTrail();
        const eid1 = api.edges[api.edges.length - 1].id;
        const yaml1 = els["yaml-output"].textContent;
        els["new-label"].value = "Extended Resolution B";
        api.addCustomTrail();
        const eid2 = api.edges[api.edges.length - 1].id;
        return { revOnOnly, eid1, eid2, yaml1 };
        """,
        [
            {
                "id": "n1",
                "label": "N1",
                "area": "p-vs-np",
                "kind": "concept",
                "depth": "deep",
                "summary": "s",
                "key_takeaway": "k",
                "wiki_page": "w",
                "x": 0.3,
                "y": 0.5,
                "revisited": True,
            },
            {
                "id": "n2",
                "label": "N2",
                "area": "p-vs-np",
                "kind": "concept",
                "depth": "deep",
                "summary": "s",
                "key_takeaway": "k",
                "wiki_page": "w",
                "x": 0.7,
                "y": 0.5,
                "revisited_on": "2026-12-25",
            },
        ],
        [{"id": "e1", "from": "n1", "to": "n2", "question": "Q?", "answer_summary": "A", "status": "open"}],
    )
    assert res["revOnOnly"] is not None
    assert res["eid1"] != res["eid2"], f"Duplicate custom edge ID collision: {res['eid1']}"
    parsed_yaml = yaml.safe_load(res["yaml1"])
    assert isinstance(parsed_yaml, list) and len(parsed_yaml) == 2


def test_tier5_run_campaign7_out_of_tree_nested_str_dir(tmp_path: Path) -> None:
    """Guards C2 GAP-1: run_campaign7(out_dir=str(...)) creates nested dirs and matches committed JSONs."""
    runner = c7.load_script_module("scripts/run_campaign7_frontier.py", "_c7_t5_runner")
    nested = tmp_path / "deep" / "nested" / "c7_out"
    res = runner.run_campaign7(out_dir=str(nested))
    assert (nested / "summary.json").exists()
    committed_sum = c7.load_json(c7.SUMMARY_JSON_PATH)
    assert c7.strip_volatile_timing(res["summary"]) == c7.strip_volatile_timing(committed_sum)
    for w in (47, 48, 49, 50, 51):
        assert c7.strip_volatile_timing(c7.load_json(nested / f"wave_{w}.json")) == c7.strip_volatile_timing(
            c7.load_json(c7.DATA_C7_DIR / f"wave_{w}.json")
        )


def test_tier5_cross_artifact_quick_jump_areas_and_exact_ledger_parity() -> None:
    """Guards C2 GAP-2: all static Quick Jump buttons exist in KG v18, all KG areas appear in
    HTML filter dropdown, Lean theorem counts match banner & wiki, and ledger H-503..H-552
    matches wave JSONs on status/date/revisited_nodes."""
    kg = c7.load_yaml(c7.KG_YAML_PATH)
    kg_node_ids = {n["id"] for n in kg["nodes"]}
    kg_areas = {n["area"] for n in kg["nodes"]}

    html_markup = c7.DASHBOARD_HTML_PATH.read_text(encoding="utf-8").split("<script>", 1)[0]
    qj_ids = re.findall(r"onclick=\"focusNode\('([^']+)'\)\"", html_markup)
    assert len(qj_ids) >= 20
    assert not (set(qj_ids) - kg_node_ids), f"Broken Quick Jump node IDs: {set(qj_ids) - kg_node_ids}"

    area_select = html_markup.split('id="filter-area"', 1)[1].split("</select>", 1)[0]
    html_areas = set(re.findall(r'<option value="([^"]+)">', area_select)) - {"all"}
    assert kg_areas <= html_areas, f"KG areas missing from HTML dropdown: {kg_areas - html_areas}"

    # Verify exact Campaign 7 public Lean theorem counts & global exported count match HTML & wiki
    c7_per_wave_thms = [
        len(c7.extract_lean_public_theorems((c7.REPO_ROOT / spec["lean_rel"]).read_text(encoding="utf-8")))
        for spec in c7.WAVE_SPECS
    ]
    assert sum(c7_per_wave_thms) == 92, f"Expected 92 C7 public Lean theorems, got {c7_per_wave_thms}"
    audit_text = c7.AUDIT_LEAN_PATH.read_text(encoding="utf-8")
    exported_count = len(re.findall(r"^#print axioms\s+", audit_text, flags=re.MULTILINE))
    assert exported_count == 565
    assert f"{exported_count} Exported" in html_markup
    assert f"CS-06: Lean 4 ({exported_count} Thms)" in html_markup
    assert f"Lean 4 Kernel ({exported_count} Thms)" in html_markup
    wiki_text = c7.WIKI_C7_PAGE.read_text(encoding="utf-8")
    assert str(exported_count) in wiki_text and "92" in wiki_text

    # Exact status/date/revisited_nodes parity for all 50 hypotheses H-503..H-552
    ledger = c7.load_yaml(c7.LEDGER_PATH)
    l_by_id = {h["id"]: h for h in ledger["hypotheses"]}
    for spec in c7.WAVE_SPECS:
        wdata = c7.load_json(c7.REPO_ROOT / spec["json_rel"])
        for h in wdata["hypotheses"]:
            lh = l_by_id[h["id"]]
            assert lh["status"] == h["status"]
            assert lh["date"] == h["date"]
            assert set(lh["revisited_nodes"]) == set(h["revisited_nodes"])


def test_tier5_dashboard_mirror_parity_and_node_vm_after_hardening() -> None:
    """Verifies BOTH dashboard/knowledge_graph.html and external mirror pass node --check,
    are byte-for-byte identical, and live KG v18 showRevisited() returns the exact non-cascading
    1-hop subgraph (< 83 nodes, matching exact revisitedRoots + 1-hop neighbors)."""
    assert c7.DASHBOARD_HTML_PATH.exists() and c7.ARTIFACT_MIRROR_HTML_PATH.exists()
    assert c7.sha256_file(c7.DASHBOARD_HTML_PATH) == c7.sha256_file(c7.ARTIFACT_MIRROR_HTML_PATH)
    assert c7.DASHBOARD_HTML_PATH.read_bytes() == c7.ARTIFACT_MIRROR_HTML_PATH.read_bytes()

    for path in (c7.DASHBOARD_HTML_PATH, c7.ARTIFACT_MIRROR_HTML_PATH):
        ok, msg = c7.check_html_js_syntax(path)
        assert ok, f"node --check failed for {path}: {msg}"

    # Compute exact expected 1-hop revisited subgraph from knowledge_graph.yaml
    kg = c7.load_yaml(c7.KG_YAML_PATH)
    node_ids = {n["id"] for n in kg["nodes"]}
    rev_roots = {
        n["id"]
        for n in kg["nodes"]
        if n.get("revisited") or n.get("revisit_notes") or n.get("revisited_on")
    }
    expected_nodes = set(rev_roots)
    expected_edges = set()
    for e in kg["edges"]:
        if e["from"] in node_ids and e["to"] in node_ids:
            if e["from"] in rev_roots or e["to"] in rev_roots:
                expected_edges.add(e["id"])
                expected_nodes.add(e["from"])
                expected_nodes.add(e["to"])

    assert len(expected_nodes) < 83, f"Expected strict non-cascading 1-hop subgraph (<83), got {len(expected_nodes)}"

    live_res = _run_node_dashboard(
        c7.DASHBOARD_HTML_PATH,
        """
        api.showRevisited();
        const stats = els["graph-stats"].textContent;
        els["search-input"].value = "NONEXISTENT_XYZ_TOKEN_99999";
        api.renderAll();
        const emptyStats = els["graph-stats"].textContent;
        return { stats, emptyStats };
        """,
    )
    expected_stats = (
        f"{len(expected_nodes)}/{len(kg['nodes'])} nodes · "
        f"{len(expected_edges)}/{len(kg['edges'])} question edges"
    )
    assert live_res["stats"] == expected_stats, (
        f"Live showRevisited() mismatch: got {live_res['stats']!r}, expected {expected_stats!r}"
    )
    assert live_res["emptyStats"] == f"0/{len(kg['nodes'])} nodes · 0/{len(kg['edges'])} question edges"
