"""Fast, deterministic unit & oracle verification suite for Wave 51 (M5).

Budget: strictly < 2.0s total runtime, ZERO `lake`/`lean` subprocesses,
ZERO flaky wall-clock assertions.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from pnp_lab.case_studies.algebraic.wave51_qac0_qacf0_boundary import (
    FRONTIER_ID,
    HYPOTHESIS_IDS,
    REQUIRED_LEAN_THEOREMS,
    WAVE_NUMBER,
    apply_fanout_k_batch,
    apply_hadamard_qubits_batch,
    apply_multi_cz_batch,
    apply_qac0_circuit_batch,
    audit_bpr_ring_lwr_keys,
    boolean_fourier_metrics,
    bpr_ring_element_matrix,
    build_fanout_tree_cat_and_parity,
    build_qac0_block_product_cat6_spec,
    build_qac0_cat6_depth3_spec,
    build_qac0_isometry,
    build_qac0_narrow_cat4_on_6_spec,
    compute_bipartite_entanglement_state,
    compute_output_choi_state,
    eval_bpr_lwr_prf,
    eval_naor_reingold_prf,
    eval_qac0_narrow_d2_parity,
    eval_qac0_parity_tree,
    eval_qac0_structured_d1_wide_cz_parity,
    eval_qac0_structured_d2_wide_cz_parity,
    eval_tc0_majority_exact,
    eval_tc0_parity_exact,
    fast_pauli_transform,
    fwht_normalized,
    hamming_spread_metrics,
    is_cubic_irreducible_mod_q,
    pauli_weight_profile,
    popcount_array,
    random_haar_unitary,
    sample_bpr_ring_lwr_key,
    sample_qac0_circuit_spec,
    simulate_fanout_phase_kickback,
    verify_cz2_qac0_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE_JSON_PATH = REPO_ROOT / "data" / "campaign_7_frontier" / "wave_51.json"
KG_YAML_PATH = REPO_ROOT / "wiki" / "graph" / "knowledge_graph.yaml"
LEAN_DIR = REPO_ROOT / "lean" / "PnpLab"
LEAN_QAC_PATH = LEAN_DIR / "QacLocalization.lean"

VALID_DOMAINS = {
    "complexity",
    "algebraic",
    "quantum",
    "barriers",
    "meta-research",
    "formal-verification",
}
VALID_STATUSES = {"confirmed", "surprising_twist", "partial", "refuted"}


def test_wave51_module_contract_and_fwht_pauli_oracles() -> None:
    """Contract exports, FWHT Parseval/involution, and exact Fast Pauli Transform checks."""
    assert WAVE_NUMBER == 51
    assert FRONTIER_ID == "F4-qac0-vs-qacf0-boundary"
    assert HYPOTHESIS_IDS == [f"H-{i}" for i in range(543, 553)]
    assert len(REQUIRED_LEAN_THEOREMS) == 16

    rng = np.random.default_rng(101)
    n = 4
    dim = 1 << n

    # FWHT Parseval & involution
    f = rng.choice([-1.0, 1.0], size=dim)
    f_hat = fwht_normalized(f)
    assert abs(float(np.sum(f_hat**2)) - 1.0) < 1e-12
    f_roundtrip = dim * fwht_normalized(f_hat)
    assert float(np.max(np.abs(f_roundtrip - f))) < 1e-12

    # Unitarity, Pauli Parseval & exact Z-slice == FWHT(diag(O))
    u = random_haar_unitary(dim, rng)
    assert float(np.linalg.norm(u.conj().T @ u - np.eye(dim))) < 1e-12
    z0 = np.where(((np.arange(dim) >> (n - 1)) & 1) == 0, 1.0, -1.0)
    op = u.conj().T @ (z0[:, np.newaxis] * u)
    coeffs = fast_pauli_transform(op, n)
    masses, infl = pauli_weight_profile(coeffs, n)
    expected_energy = float(np.real(np.trace(op.conj().T @ op)) / dim)
    assert abs(float(np.sum(masses)) - expected_energy) < 1e-12
    assert 0.0 < infl <= float(n)
    z_slice = np.real(coeffs[(slice(None, None, 3),) * n].reshape(-1))
    wht_diag = fwht_normalized(np.real(np.diag(op)))
    assert float(np.max(np.abs(z_slice - wht_diag))) < 1e-12

    # Regression check: fast_pauli_transform must NEVER mutate input `op` in place (n=1 and n=2)
    op1 = np.array([[1.0, 2.0 + 3.0j], [2.0 - 3.0j, 4.0]], dtype=np.complex128)
    orig1 = op1.copy()
    coeffs1 = fast_pauli_transform(op1, 1)
    assert np.array_equal(op1, orig1), "fast_pauli_transform mutated n=1 input in place!"
    assert not np.shares_memory(op1, coeffs1)
    assert np.allclose(coeffs1, np.array([2.5, 2.0, -3.0, -1.5], dtype=np.complex128), atol=1e-12)

    op2 = rng.normal(size=(4, 4)) + 1.0j * rng.normal(size=(4, 4))
    orig2 = op2.copy()
    coeffs2 = fast_pauli_transform(op2, 2)
    assert np.array_equal(op2, orig2), "fast_pauli_transform mutated n=2 input in place!"
    assert not np.shares_memory(op2, coeffs2)


def test_h543_h544_choi_trace_preservation_and_qac0_localization() -> None:
    """Exact Choi trace preservation, PSD check, CAT_6 witnesses, and QAC^0 norm."""
    rng = np.random.default_rng(202)
    spec = sample_qac0_circuit_spec(total_q=5, depth=2, rng=rng)
    v_iso = build_qac0_isometry(spec, n_in=4, n_anc=1)
    assert float(np.linalg.norm(v_iso.conj().T @ v_iso - np.eye(16))) < 1e-12

    choi_res = compute_output_choi_state(v_iso, n_in=4, n_anc=1)
    assert choi_res["trace_err"] < 1e-12
    assert choi_res["partial_trace_err"] < 1e-12
    assert choi_res["min_eigval"] > -1e-12

    cat6 = np.zeros(64, dtype=np.float64)
    cat6[0] = 0.5
    cat6[-1] = 0.5
    spread = hamming_spread_metrics(cat6, 6)
    assert abs(spread["antipodal_pair_mass"] - 0.5) < 1e-12
    assert abs(spread["far_hamming_mass"] - 0.5) < 1e-12
    assert spread["max_hamming_spread"] == 6.0

    # Structured zero-ancilla CZ_2-only witnesses on n=6:
    # (A) Single-component d=2 (CAT_4 otimes |00>) -> 0.0
    # (B) Optimal disjoint block products d=0..3 -> exact 2^{-ceil(6/2^d)}:
    #     d=0 (1/64), d=1 (1/8), d=2 CAT_4 x CAT_2 (1/4 = 0.25), d=3 CAT_6 (1/2 = 0.50)
    st0_6 = np.zeros(64, dtype=np.complex128)
    st0_6[0] = 1.0
    spec_single = build_qac0_narrow_cat4_on_6_spec()
    u_err_s, valid_s = verify_cz2_qac0_spec(spec_single)
    assert u_err_s < 1e-12 and valid_s is True
    st_d2_single = apply_qac0_circuit_batch(st0_6, spec_single)
    assert hamming_spread_metrics(np.abs(st_d2_single) ** 2, 6)["antipodal_pair_mass"] < 1e-12

    expected_block_law = {0: 1.0 / 64.0, 1: 1.0 / 8.0, 2: 0.25, 3: 0.5}
    for d_blk, expected_anti in expected_block_law.items():
        spec_blk = build_qac0_block_product_cat6_spec(d_blk)
        u_err_b, valid_b = verify_cz2_qac0_spec(spec_blk)
        assert u_err_b < 1e-12 and valid_b is True
        st_blk = apply_qac0_circuit_batch(st0_6, spec_blk)
        m_blk = hamming_spread_metrics(np.abs(st_blk) ** 2, 6)
        assert abs(m_blk["antipodal_pair_mass"] - expected_anti) < 1e-12
        assert m_blk["max_hamming_spread"] == 6.0

    # Also verify build_qac0_cat6_depth3_spec directly
    st_d3 = apply_qac0_circuit_batch(st0_6, build_qac0_cat6_depth3_spec())
    assert abs(hamming_spread_metrics(np.abs(st_d3) ** 2, 6)["antipodal_pair_mass"] - 0.5) < 1e-12

    st0 = np.zeros(32, dtype=np.complex128)
    st0[0] = 1.0
    st1 = apply_qac0_circuit_batch(st0, spec)
    assert abs(float(np.vdot(st1, st1).real) - 1.0) < 1e-12


def test_h545_depth3_qac0_binary_tree_exact_parity8() -> None:
    """Four-regime Parity_8 checks: narrow d=2 (0), structured d=1 (1/64) & d=2 (1/4), tree d=3 (1.0)."""
    f_tree, u_err = eval_qac0_parity_tree(8)
    par8 = np.where((popcount_array(8) % 2) == 0, 1.0, -1.0)
    assert u_err < 1e-12
    assert float(np.max(np.abs(f_tree - par8))) < 1e-12

    narrow_c, narrow_u = eval_qac0_narrow_d2_parity(8)
    assert narrow_u < 1e-12 and narrow_c < 1e-12

    d1_c, d1_u = eval_qac0_structured_d1_wide_cz_parity(8)
    assert d1_u < 1e-12 and abs(d1_c - (1.0 / 64.0)) < 1e-12

    d2_c6, d2_u6 = eval_qac0_structured_d2_wide_cz_parity(6)
    d2_c8, d2_u8 = eval_qac0_structured_d2_wide_cz_parity(8)
    assert d2_u6 < 1e-12 and abs(d2_c6 - 0.5) < 1e-12
    assert d2_u8 < 1e-12 and abs(d2_c8 - 0.25) < 1e-12

    # Genuine apply_multi_cz_batch Frobenius check ||CZ_S - I||_F^2 / 2^w == 4 * 2^{-w}
    for w in range(2, 9):
        cz_diag = apply_multi_cz_batch(np.ones(1 << w, dtype=np.complex128), list(range(w)), w)
        emp = float(np.sum(np.abs(cz_diag - 1.0) ** 2) / (1 << w))
        assert abs(emp - 4.0 * (2.0 ** (-w))) < 1e-12


def test_h546_bounded_fanout_unitarity_involution_and_parity_cliff() -> None:
    """Dense n=4 bounded fan-out checks: unitarity, involution, H*F_4*H=PAR_4, and k=2 cliff."""
    total_q = 5
    dim = 1 << total_q
    eye = np.eye(dim, dtype=np.complex128)
    for k in range(1, 5):
        fk = apply_fanout_k_batch(eye, 0, list(range(1, k + 1)), total_q).T
        assert float(np.linalg.norm(fk.conj().T @ fk - eye)) < 1e-12
        assert float(np.linalg.norm(fk @ fk - eye)) < 1e-12

    # Hadamard conjugation on |0, x> for k=4 vs k=2
    idx_x = np.arange(16, dtype=np.uint32)
    basis_0x = np.zeros((16, dim), dtype=np.complex128)
    basis_0x[idx_x, idx_x] = 1.0
    all_qs = list(range(total_q))
    z0_sign = np.where(((np.arange(dim) >> (total_q - 1)) & 1) == 0, 1.0, -1.0)
    x_bits = np.stack([(idx_x >> (3 - q)) & 1 for q in range(4)], axis=1)
    par4 = np.where((np.sum(x_bits, axis=1) % 2) == 0, 1.0, -1.0)
    par2 = np.where((np.sum(x_bits[:, :2], axis=1) % 2) == 0, 1.0, -1.0)

    # Full k=4 gives exact Parity_4
    st4 = apply_hadamard_qubits_batch(
        apply_fanout_k_batch(apply_hadamard_qubits_batch(basis_0x, all_qs, total_q), 0, [1, 2, 3, 4], total_q),
        all_qs,
        total_q,
    )
    f4 = (np.abs(st4) ** 2) @ z0_sign
    assert float(np.max(np.abs(f4 - par4))) < 1e-12

    # Bounded k=2 gives exact Parity_2 and 0.0 correlation with Parity_4
    st2 = apply_hadamard_qubits_batch(
        apply_fanout_k_batch(apply_hadamard_qubits_batch(basis_0x, all_qs, total_q), 0, [1, 2], total_q),
        all_qs,
        total_q,
    )
    f2 = (np.abs(st2) ** 2) @ z0_sign
    assert abs(float(np.mean(f2 * par2)) - 1.0) < 1e-12
    assert abs(float(np.mean(f2 * par4))) < 1e-12


def test_h547_maj_mod3_one_vs_two_fanout_layers_and_coherent_parity() -> None:
    """1-layer fan-out decoheres to purity 0.5; 2-layer restores purity 1.0 & matches coherent 8q."""
    theta = math.pi / 5.0
    bias = -0.5 * 4 * theta + 0.5 * math.pi
    r1 = simulate_fanout_phase_kickback(4, 4, theta, bias=bias, two_layers=False)
    r2 = simulate_fanout_phase_kickback(4, 4, theta, bias=bias, two_layers=True)
    assert abs(r1["mean_purity"] - 0.5) < 1e-12
    assert abs(r2["mean_purity"] - 1.0) < 1e-12
    assert r2["max_ancilla_reset_err"] < 1e-12

    # Full coherent 8-qubit check
    tot_q = 8
    idx8 = np.arange(1 << tot_q, dtype=np.uint32)
    cphase = np.ones(1 << tot_q, dtype=np.complex128)
    for j in range(4):
        cphase *= np.exp(1.0j * theta * (((idx8 >> (7 - j)) & 1) * ((idx8 >> (3 - j)) & 1)))
    cphase *= np.exp(1.0j * bias * ((idx8 >> 3) & 1))
    batch = np.zeros((16, 1 << tot_q), dtype=np.complex128)
    for x in range(16):
        batch[x, x << 4] = 1.0
    batch = apply_hadamard_qubits_batch(batch, [4], tot_q)
    batch = apply_fanout_k_batch(batch, 4, [5, 6, 7], tot_q)
    batch *= cphase[np.newaxis, :]
    batch = apply_fanout_k_batch(batch, 4, [5, 6, 7], tot_q)
    batch = apply_hadamard_qubits_batch(batch, [4], tot_q)
    mask0 = ((idx8 >> 3) & 1) == 0
    coh_p0 = np.sum(np.abs(batch[:, mask0]) ** 2, axis=1)
    assert float(np.max(np.abs(coh_p0 - r2["p0"]))) < 1e-12


def test_h548_depth2_fanout_reach_threshold_n8_vs_n9() -> None:
    """At d=2, k=2 reaches (2+1)^2=9 (n=8 exact CAT/Parity) but fails at n=9 (10>9); k=3 restores."""
    r_n8_k2 = build_fanout_tree_cat_and_parity(n_targets=8, k=2, depth=2)
    r_n9_k2 = build_fanout_tree_cat_and_parity(n_targets=9, k=2, depth=2)
    r_n9_k3 = build_fanout_tree_cat_and_parity(n_targets=9, k=3, depth=2)
    assert abs(r_n8_k2["cat_antipodal_mass"] - 0.5) < 1e-12
    assert abs(r_n8_k2["parity_n_corr"] - 1.0) < 1e-12
    assert r_n9_k2["cat_antipodal_mass"] < 1e-12
    assert r_n9_k2["parity_n_corr"] < 1e-12
    assert abs(r_n9_k3["cat_antipodal_mass"] - 0.5) < 1e-12
    assert abs(r_n9_k3["parity_n_corr"] - 1.0) < 1e-12


def test_h549_h550_tc0_prfs_parseval_and_tc0_exactness() -> None:
    """NR-PRF & BPR-LWR PRF determinism, +-1 outputs, Parseval; depth-2 TC^0 Parity & Majority."""
    nr1 = eval_naor_reingold_prf(6, np.random.default_rng(77))
    nr2 = eval_naor_reingold_prf(6, np.random.default_rng(77))
    assert np.array_equal(nr1, nr2)
    assert set(np.unique(nr1)).issubset({-1.0, 1.0})
    fm_nr = boolean_fourier_metrics(nr1, 6)
    assert fm_nr["parseval_err"] < 1e-12
    assert fm_nr["w_gt2"] > 0.35

    # Authentic TC^0 BPR12 Commutative Ring-LWR PRF over F_{251^3} = Z_251[X]/(X^3 + X + 4)
    assert is_cubic_irreducible_mod_q(4, 1, 0, 251) is True
    a0_vec, key_mats = sample_bpr_ring_lwr_key(8, np.random.default_rng(99))
    all_mats = [bpr_ring_element_matrix(a0_vec), *key_mats]
    ring_audit = audit_bpr_ring_lwr_keys(all_mats)
    assert ring_audit["commutator_violations"] == 0
    assert ring_audit["singular_keys"] == 0
    assert ring_audit["pairs_checked"] == 36

    lwr1, lwr_aud = eval_bpr_lwr_prf(6, np.random.default_rng(88), return_audit=True)
    lwr2 = eval_bpr_lwr_prf(6, np.random.default_rng(88))
    assert lwr_aud["commutator_violations"] == 0
    assert lwr_aud["singular_keys"] == 0
    assert np.array_equal(lwr1, lwr2)
    assert set(np.unique(lwr1)).issubset({-1.0, 1.0})
    fm_lwr = boolean_fourier_metrics(lwr1, 6)
    assert fm_lwr["parseval_err"] < 1e-12
    assert fm_lwr["w_gt2"] > 0.35

    # Exact depth-2 TC^0 Parity & odd self-dual Majority
    for n in (4, 6):
        par = np.where((popcount_array(n) % 2) == 0, 1.0, -1.0)
        assert np.array_equal(eval_tc0_parity_exact(n), par)
    maj5 = eval_tc0_majority_exact(5)
    assert np.array_equal(maj5[::-1], -maj5)


def test_h551_entanglement_bell_parity_and_trace_checks() -> None:
    """Depth-1 QAC^0 4-Bell state hits S_A=4.0 (rank 16); Parity_8 phase state hits S_A=0.0 (rank 1)."""
    n8 = 8
    dim8 = 1 << n8
    st_bell = np.zeros(dim8, dtype=np.complex128)
    st_bell[0] = 1.0
    st_bell = apply_hadamard_qubits_batch(st_bell, list(range(n8)), n8)
    for j in range(4):
        st_bell = apply_multi_cz_batch(st_bell, (j, j + 4), n8)
    ent_bell = compute_bipartite_entanglement_state(st_bell, n8, cut=4)
    assert abs(ent_bell["entropy_bits"] - 4.0) < 1e-12
    assert int(ent_bell["schmidt_rank"]) == 16
    assert ent_bell["trace_err"] < 1e-12

    par_state = np.where((popcount_array(n8) % 2) == 0, 1.0, -1.0).astype(np.complex128) / math.sqrt(dim8)
    ent_par = compute_bipartite_entanglement_state(par_state, n8, cut=4)
    assert abs(ent_par["entropy_bits"]) < 1e-12
    assert int(ent_par["schmidt_rank"]) == 1
    assert ent_par["trace_err"] < 1e-12


def test_wave51_json_artifact_schema_verdicts_and_kg_nodes() -> None:
    """Validate saved data/campaign_7_frontier/wave_51.json schema, verdicts, metrics & KG IDs."""
    assert WAVE_JSON_PATH.exists(), f"Missing {WAVE_JSON_PATH}"
    data = json.loads(WAVE_JSON_PATH.read_text(encoding="utf-8"))
    assert data["wave"] == 51
    assert data["frontier_id"] == "F4-qac0-vs-qacf0-boundary"
    assert data["count"] == 10
    hyps = data["hypotheses"]
    assert len(hyps) == 10
    assert [h["id"] for h in hyps] == [f"H-{i}" for i in range(543, 553)]

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    kg_data = yaml.load(KG_YAML_PATH.read_text(encoding="utf-8"), Loader=loader)
    valid_kg_ids = {node["id"] for node in kg_data["nodes"]}

    required_keys = {
        "id",
        "wave",
        "date",
        "title",
        "domain",
        "hypothesis",
        "oracle",
        "status",
        "outcome_summary",
        "metrics",
        "revisited_nodes",
        "elapsed_ms",
    }
    by_id = {}
    for h in hyps:
        assert required_keys.issubset(h.keys())
        assert h["wave"] == 51
        assert h["domain"] in VALID_DOMAINS
        assert h["status"] in VALID_STATUSES
        assert isinstance(h["elapsed_ms"], (int, float)) and h["elapsed_ms"] >= 0.0
        assert len(h["revisited_nodes"]) >= 1
        for node_id in h["revisited_nodes"]:
            assert node_id in valid_kg_ids, f"Invalid KG node ID {node_id!r} in {h['id']}"
        by_id[h["id"]] = h

    # Key empirical invariants & honest non-trivial verdicts
    assert by_id["H-543"]["status"] == "confirmed"
    assert by_id["H-543"]["metrics"]["min_cat_gap_ratio"] >= 20.0
    assert by_id["H-543"]["metrics"]["haar_n6_antipodal_exact"] == round(1.0 / 65.0, 6)
    assert by_id["H-543"]["metrics"]["worst_cell_mean_antipodal"] < by_id["H-543"]["metrics"]["haar_n6_antipodal_exact"]
    assert by_id["H-543"]["metrics"]["mean_antipodal_a3"] < by_id["H-543"]["metrics"]["mean_antipodal_a0"]
    assert by_id["H-543"]["metrics"]["structured_d2_single_component_antipodal"] == 0.0
    assert by_id["H-543"]["metrics"]["structured_d2_block_product_antipodal"] == 0.25
    assert by_id["H-543"]["metrics"]["structured_d3_cat6_antipodal_mass"] == 0.5
    assert by_id["H-543"]["metrics"]["structured_block_product_max_err"] < 1e-12
    assert by_id["H-543"]["metrics"]["structured_max_unitarity_err"] < 1e-12
    assert by_id["H-543"]["metrics"]["structured_all_cz2_disjoint_valid"] is True
    blk_law = by_id["H-543"]["metrics"]["structured_block_product_antipodal_by_depth"]
    assert blk_law["d0"]["empirical_antipodal"] == 0.015625
    assert blk_law["d1"]["empirical_antipodal"] == 0.125
    assert blk_law["d2"]["empirical_antipodal"] == 0.25
    assert blk_law["d3"]["empirical_antipodal"] == 0.5
    for d_key in ("d0", "d1", "d2", "d3"):
        assert blk_law[d_key]["abs_err"] < 1e-12
        assert blk_law[d_key]["unitarity_err"] < 1e-12
        assert blk_law[d_key]["cz2_disjoint_valid"] is True
    assert by_id["H-544"]["metrics"]["max_z_slice_wht_diff"] < 1e-12
    assert by_id["H-544"]["metrics"]["max_choi_trace_err"] < 1e-12
    assert by_id["H-544"]["metrics"]["qac0_worst_cell"] == "d4_a0"
    assert by_id["H-544"]["metrics"]["qac0_worst_cell_pauli_influence"] < by_id["H-544"]["metrics"]["haar_mean_pauli_influence"]
    assert by_id["H-544"]["metrics"]["par6_choi_mi"] == 2.0
    assert by_id["H-544"]["metrics"]["par6_max_single_input_mi"] == 1.0
    assert by_id["H-544"]["metrics"]["par6_choi_synergy"] == 1.0
    assert by_id["H-544"]["metrics"]["structured_d3_par6_tree_influence"] == 6.0
    assert by_id["H-545"]["status"] == "surprising_twist"
    assert by_id["H-545"]["metrics"]["narrow_d2_parity_corr"] == 0.0
    assert by_id["H-545"]["metrics"]["structured_d1_wide_cz_parity_corr"] == 0.015625
    assert by_id["H-545"]["metrics"]["structured_d2_wide_cz_parity_corr"] == 0.25
    assert by_id["H-545"]["metrics"]["structured_d2_scaling_n4_6_8_10"] == {
        "n4": 1.0,
        "n6": 0.5,
        "n8": 0.25,
        "n10": 0.125,
    }
    assert by_id["H-545"]["metrics"]["max_cz_analytic_err"] < 1e-12
    assert by_id["H-545"]["metrics"]["depth3_tree_exact_matches"] == 256
    assert by_id["H-546"]["metrics"]["far_hamming_threshold_k"] == 4
    assert by_id["H-546"]["metrics"]["antipodal_parity_cliff_k"] == 8
    assert by_id["H-546"]["metrics"]["k_sweep"]["k8"]["parity_8_corr"] == 1.0
    assert by_id["H-546"]["metrics"]["k_sweep"]["k7"]["parity_8_corr"] == 0.0
    assert by_id["H-547"]["metrics"]["maj7_1layer_k7_purity"] == 0.5
    assert by_id["H-547"]["metrics"]["maj7_2layer_k7_accuracy"] == 1.0
    assert by_id["H-547"]["metrics"]["mod3_2layer_k6_qft3_acc"] == 1.0
    assert by_id["H-548"]["status"] == "refuted"
    assert by_id["H-548"]["metrics"]["n8_d2_k2_parity_corr"] == 1.0
    assert by_id["H-548"]["metrics"]["n9_d2_k2_parity_corr"] == 0.0
    assert by_id["H-549"]["metrics"]["bpr_ring_irreducible"] is True
    assert by_id["H-549"]["metrics"]["commutator_violations"] == 0
    assert by_id["H-549"]["metrics"]["singular_keys"] == 0
    assert by_id["H-549"]["metrics"]["n6_adv_qac0_soft"] >= 0.85
    assert by_id["H-549"]["metrics"]["n8_adv_nr_prf"] <= 0.12
    assert by_id["H-549"]["metrics"]["n8_adv_lwr_prf"] <= 0.12
    assert by_id["H-550"]["metrics"]["commutator_violations"] == 0
    assert by_id["H-550"]["metrics"]["singular_keys"] == 0
    assert by_id["H-550"]["metrics"]["adv_qac0"] >= 0.80
    assert by_id["H-551"]["status"] == "refuted"
    assert by_id["H-551"]["metrics"]["commutator_violations"] == 0
    assert by_id["H-551"]["metrics"]["singular_keys"] == 0
    assert by_id["H-551"]["metrics"]["qac0_depth1_bell4_sa_bits"] == 4.0
    assert by_id["H-551"]["metrics"]["parity8_phase_sa_bits"] == 0.0
    assert by_id["H-552"]["metrics"]["predicates_useful_vs_qac0"] == 2
    assert by_id["H-552"]["metrics"]["rr_escaping_predicates"] == 0
    assert by_id["H-552"]["metrics"]["lean_tcb_error_count"] == 0
    assert by_id["H-552"]["metrics"]["lean_public_c7qac_theorem_count"] == 16


def test_lean_qac_localization_hygiene_and_zero_collisions() -> None:
    """Static Lean 4 TCB check + required c7qac_* theorems + zero cross-file symbol collisions."""
    assert LEAN_QAC_PATH.exists(), f"Missing {LEAN_QAC_PATH}"
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    raw_text = LEAN_QAC_PATH.read_text(encoding="utf-8")
    assert agent_gate.scan_lean_source(raw_text, "lean/PnpLab/QacLocalization.lean") == []
    cleaned = agent_gate.strip_lean_comments(raw_text)
    assert "#print axioms" not in cleaned
    assert "Classical.choice" not in cleaned
    assert "native_decide" not in cleaned
    assert not re.search(r"\b(?:sorry|sorryAx|admit)\b", cleaned)
    assert "import PnpLab.Basic" in cleaned

    # Verify all 16 required public c7qac_* theorems are present
    public_thms = set(
        re.findall(r"^(?:protected\s+)?theorem\s+([A-Za-z0-9_']+)", cleaned, flags=re.MULTILINE)
    )
    assert len(public_thms) >= 16
    for thm in REQUIRED_LEAN_THEOREMS:
        assert thm in public_thms, f"Missing required Lean theorem {thm}"

    # Verify ALL top-level declarations (both public and private) strictly use c7qac_ / C7QAC prefix
    all_decl_re = re.compile(
        r"^\s*(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
        r"(?:theorem|lemma|def|abbrev|structure|inductive|class|axiom)\s+([A-Za-z_][A-Za-z0-9_']*)",
        flags=re.MULTILINE,
    )
    non_private_decl_re = re.compile(
        r"^\s*(?:(?:protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
        r"(?:theorem|lemma|def|abbrev|structure|inductive|class|axiom)\s+([A-Za-z_][A-Za-z0-9_']*)",
        flags=re.MULTILINE,
    )
    qac_syms = set(all_decl_re.findall(cleaned))
    non_private_syms = set(non_private_decl_re.findall(cleaned))
    assert len(qac_syms) >= 30
    assert len(non_private_syms) >= 30
    for sym in qac_syms:
        assert sym.startswith("c7qac_") or sym.startswith("C7QAC"), (
            f"Declaration {sym!r} in QacLocalization.lean missing strict c7qac_/C7QAC prefix"
        )
    for sym in non_private_syms:
        assert sym.startswith("c7qac_") or sym.startswith("C7QAC"), (
            f"Non-private declaration {sym!r} in QacLocalization.lean missing strict c7qac_/C7QAC prefix"
        )

    # Zero cross-file symbol collisions across ALL lean/PnpLab/*.lean (public + private)
    for sibling in sorted(LEAN_DIR.glob("*.lean")):
        if sibling.name == "QacLocalization.lean":
            continue
        sib_cleaned = agent_gate.strip_lean_comments(sibling.read_text(encoding="utf-8"))
        sib_syms = set(all_decl_re.findall(sib_cleaned))
        overlap = qac_syms & sib_syms
        assert not overlap, f"Symbol collision with {sibling.name}: {sorted(overlap)}"
