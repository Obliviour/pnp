"""Fast, deterministic test suite for Campaign 7 Wave 49 (`F3-raz-euclidean-price-deep`, H-523..H-532).

Covers Interface Contract #3 (`PROJECT.md:129-132`):
  1. Module exports & Interface Contract #1 constants.
  2. Live deterministic mathematical oracle unit tests for Features #11-#14.
  3. Saved `data/campaign_7_frontier/wave_49.json` schema, KG node validity, and metric invariants.
  4. Static Lean 4 TCB hygiene (`agent_gate.scan_lean_source`), zero `#print axioms` /
     `Classical.choice`, single `PnpLab.Basic` import, `c7ep_` prefix enforcement on ALL
     (public + private) declarations, and strict union cross-file collision check across
     all `lean/PnpLab/*.lean`.

Zero `lake`/`lean` subprocess calls, zero flaky wall-clock assertions, runtime < 2.0s.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pnp_lab.case_studies.algebraic.wave21_border_rank_algebras import (
    build_rect_matmul_tensor,
    build_schonhage_direct_sum_border_witness,
    build_w3_tensor,
    get_w3_exact_border_witness,
    verify_laurent_border_scheme,
)
from pnp_lab.case_studies.algebraic.wave23_algebraic_circuits_gct import (
    build_depth4_sps_poly_n9_deg3,
    build_depth4_sps_poly_n9_deg4,
    build_elem_sym_poly,
    build_nc_det_or_perm,
    build_nc_imm_2_n,
    build_nc_palindrome,
    compute_spd_dim,
    nc_hankel_rank_profile,
)
from pnp_lab.case_studies.algebraic.wave49_raz_euclidean_price import (
    DEFAULT_OUT_JSON,
    FRONTIER_ID,
    HYPOTHESIS_IDS,
    LEAN_FILE,
    REPO_ROOT,
    REQUIRED_LEAN_THEOREMS,
    WAVE_NUMBER,
    balanced_interval_cuts,
    build_hc_poly,
    build_nc_copy,
    cut_spectral_metrics,
    evaluate_laurent_scheme,
    fenchel_dual_bound,
    flatten_tensor_cut,
    ky_fan_norm,
    multi_cut_euclidean_price_stats,
    nc_poly_cut_matrix,
    nc_poly_multi_cut_stats,
    nc_poly_to_dense_tensor,
    poly_to_symmetric_tensor,
    run_wave,
    symmetrize_nc_poly,
    symmetrize_tensor,
)

VALID_DOMAINS = {
    "complexity",
    "algebraic",
    "quantum",
    "barriers",
    "meta-research",
    "formal-verification",
}
VALID_STATUSES = {"confirmed", "surprising_twist", "partial", "refuted"}
REQUIRED_HYP_KEYS = (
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
)


def _assert_all_numbers_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite number at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_numbers_finite(v, f"{path}[{i}]")


def test_wave49_contract_exports() -> None:
    assert WAVE_NUMBER == 49
    assert FRONTIER_ID == "F3-raz-euclidean-price-deep"
    assert HYPOTHESIS_IDS == [f"H-{i}" for i in range(523, 533)]
    assert callable(run_wave)
    assert len(REQUIRED_LEAN_THEOREMS) >= 12
    assert all(t.startswith("c7ep_") for t in REQUIRED_LEAN_THEOREMS)


def test_feature11_multicut_fenchel_and_ky_fan_oracles() -> None:
    # Exact Raz balanced interval counts: ceil(d/3) <= |J| <= floor(2d/3)
    assert len(balanced_interval_cuts(4)) == 3
    assert len(balanced_interval_cuts(6)) == 12
    assert len(balanced_interval_cuts(8)) == 15

    # Fenchel-dual lower bound never exceeds explicit primal rank-1 sum price
    rng = np.random.default_rng(12345)
    cuts = balanced_interval_cuts(6)
    T_sum = np.zeros((2,) * 6, dtype=np.float64)
    for g in range(3):
        cut = cuts[g]
        comp = tuple(i for i in range(6) if i not in set(cut))
        u = rng.normal(size=2 ** len(cut))
        v = rng.normal(size=2 ** len(comp))
        u /= np.linalg.norm(u)
        v /= np.linalg.norm(v)
        mat = np.outer(u, v).reshape((2,) * 6)
        T_sum += np.transpose(mat, tuple(int(x) for x in np.argsort(cut + comp)))
    assert fenchel_dual_bound(T_sum, T_sum, cuts) <= 3.0 + 1e-9

    # Ky Fan k-norm subadditivity across deterministic pairs
    for _ in range(10):
        A = rng.normal(size=(6, 6))
        B = rng.normal(size=(6, 6))
        for k in (1, 2, 4, 6):
            assert ky_fan_norm(A + B, k) <= ky_fan_norm(A, k) + ky_fan_norm(B, k) + 1e-9

    # Copy_{2,4} vs ncIMM_{2,4} separation
    st_copy = nc_poly_multi_cut_stats(build_nc_copy(2, 4), 8)
    st_imm = nc_poly_multi_cut_stats(build_nc_imm_2_n(4), 4)
    assert abs(st_copy["multi_cut_eff_rank"] - 8.0) < 1e-6
    assert abs(st_imm["multi_cut_eff_rank"] - 2.0) < 1e-6


def test_feature11_palindrome_central_collapse_vs_copy_rigidity() -> None:
    pal6 = build_nc_palindrome(3)
    cpy6 = build_nc_copy(2, 3)

    # Identical Nisan prefix-Hankel rank 8
    assert nc_hankel_rank_profile(pal6, 6)["max_layer_width"] == 8
    assert nc_hankel_rank_profile(cpy6, 6)["max_layer_width"] == 8

    # Central intervals collapse Palindrome_6 to exact rank 1 while Copy_6 stays rank 4
    for central in ((2, 3), (1, 2, 3, 4)):
        st_p = cut_spectral_metrics(nc_poly_cut_matrix(pal6, 6, central))
        st_c = cut_spectral_metrics(nc_poly_cut_matrix(cpy6, 6, central))
        assert st_p["rank"] == 1
        assert abs(st_p["nuc_over_op"] - 1.0) < 1e-6
        assert st_c["rank"] == 4
        assert abs(st_c["nuc_over_op"] - 4.0) < 1e-6


def test_feature12_symmetrization_collapse_and_set_multilinear_twist() -> None:
    T_copy, _ = nc_poly_to_dense_tensor(build_nc_copy(2, 3), 6, alphabet=[0, 1])
    T_sym = symmetrize_tensor(T_copy)
    T_sym2 = symmetrize_tensor(T_sym)

    # Idempotence and Frobenius contraction
    assert float(np.linalg.norm(T_sym2 - T_sym)) < 1e-12
    assert float(np.linalg.norm(T_sym)) < float(np.linalg.norm(T_copy))

    st_nc = cut_spectral_metrics(flatten_tensor_cut(T_copy, (0, 1, 2)))
    st_sym = cut_spectral_metrics(flatten_tensor_cut(T_sym, (0, 1, 2)))
    assert st_nc["rank"] == 8
    assert st_sym["rank"] == 4
    assert abs(st_nc["nuc_over_op"] - 8.0) < 1e-6
    assert abs(st_sym["nuc_over_op"] - (8.0 / 3.0)) < 1e-5

    # Set-multilinear twist: Sym(Det_3) and Sym(Perm_3) have identical rank 9 & nuc/op 9.0
    sym_det3 = symmetrize_nc_poly(build_nc_det_or_perm(3, is_perm=False), 3)
    sym_perm3 = symmetrize_nc_poly(build_nc_det_or_perm(3, is_perm=True), 3)
    m_det = cut_spectral_metrics(nc_poly_cut_matrix(sym_det3, 3, (0,)))
    m_perm = cut_spectral_metrics(nc_poly_cut_matrix(sym_perm3, 3, (0,)))
    assert m_det["rank"] == m_perm["rank"] == 9
    assert abs(m_det["nuc_over_op"] - 9.0) < 1e-6
    assert abs(m_perm["nuc_over_op"] - 9.0) < 1e-6


def test_feature13_depth4_hc3_rescue_and_e49_honest_refutation() -> None:
    # H-528: HC_3 SPD(1,1) misranked below SPSP_d3_s2, yet rescued by Euclidean Price nuc/op & sub05
    hc3 = build_hc_poly(3)
    spsp3 = build_depth4_sps_poly_n9_deg3(2, seed=23)
    assert compute_spd_dim(hc3, 9, 1, 1)["total_spd_dim"] == 56
    assert compute_spd_dim(spsp3, 9, 1, 1)["total_spd_dim"] == 71

    st_hc3 = cut_spectral_metrics(poly_to_symmetric_tensor(hc3, 9, 3).reshape((9, 81)))
    st_spsp3 = cut_spectral_metrics(poly_to_symmetric_tensor(spsp3, 9, 3).reshape((9, 81)))
    assert abs(st_hc3["nuc_over_op"] - 6.0) < 1e-6
    assert st_hc3["nuc_over_op"] > st_spsp3["nuc_over_op"] * 2.0
    assert st_hc3["sublevel_05"] == 6 > st_spsp3["sublevel_05"]

    # H-529: Honest falsification on S_9-symmetric e_4_9 vs single-gate SPSP_d4_s1
    e49 = build_elem_sym_poly(9, 4)
    spsp4_1 = build_depth4_sps_poly_n9_deg4(1, seed=24)
    st_e49 = cut_spectral_metrics(poly_to_symmetric_tensor(e49, 9, 4).reshape((81, 81)))
    st_s1 = cut_spectral_metrics(poly_to_symmetric_tensor(spsp4_1, 9, 4).reshape((81, 81)))
    assert abs(st_e49["nuc_over_op"] - (32.0 / 7.0)) < 1e-5
    assert st_e49["nuc_over_op"] < st_s1["nuc_over_op"]
    assert st_e49["sublevel_05"] == 1 < st_s1["sublevel_05"]


def test_feature14_border_laurent_persistence_and_direct_sum_additivity() -> None:
    # Exact Fraction Laurent witness on W_3 (border rank 2 < exact rank 3)
    W3 = build_w3_tensor()
    Uw, Vw, Ww = get_w3_exact_border_witness()
    cert_w3 = verify_laurent_border_scheme(Uw, Vw, Ww, W3)
    assert cert_w3["verified_exact"] is True
    assert cert_w3["border_rank"] == 2
    assert cert_w3["max_pole_order"] == 1

    T_eps, price_1e4 = evaluate_laurent_scheme(Uw, Vw, Ww, 1e-4)
    st_lim = cut_spectral_metrics(flatten_tensor_cut(W3.astype(np.float64), (0,)))
    st_eps = cut_spectral_metrics(flatten_tensor_cut(T_eps, (0,)))
    assert abs(st_eps["nuclear_norm"] - st_lim["nuclear_norm"]) < 1e-4
    assert price_1e4 > 1e4
    assert st_lim["rank"] <= 2 and st_lim["nuc_over_op"] <= 2.0

    # Schonhage (2,3) direct-sum nuclear additivity & pole order 2
    T_ds, Us, Vs, Ws = build_schonhage_direct_sum_border_witness(2, 3)
    cert_s = verify_laurent_border_scheme(Us, Vs, Ws, T_ds)
    assert cert_s["verified_exact"] is True
    assert cert_s["border_rank"] == 7
    assert cert_s["max_pole_order"] == 2
    T_l = build_rect_matmul_tensor(2, 1, 3).astype(np.float64)
    T_r = build_rect_matmul_tensor(1, 2, 1).astype(np.float64)
    for mode in (0, 1, 2):
        n_ds = cut_spectral_metrics(flatten_tensor_cut(T_ds.astype(np.float64), (mode,)))["nuclear_norm"]
        n_l = cut_spectral_metrics(flatten_tensor_cut(T_l, (mode,)))["nuclear_norm"]
        n_r = cut_spectral_metrics(flatten_tensor_cut(T_r, (mode,)))["nuclear_norm"]
        assert abs(n_ds - (n_l + n_r)) < 1e-5


def test_sublevel_boundary_stability_lsc_and_adversarial_2gate() -> None:
    # 1. Exact degenerate boundary stability on Sym(Copy_2_2) and Sym(Palindrome_4):
    #    analytical singular values are (4/3, 2/3, 2/3, 0), with sigma_2 = sigma_3 = 0.5 * sigma_1.
    #    Strict open-set N_{0.5} must equal exact 1 (never ULP-split 2).
    for nc_poly in (build_nc_copy(2, 2), build_nc_palindrome(2)):
        T_nc, _ = nc_poly_to_dense_tensor(nc_poly, 4, alphabet=[0, 1])
        M_sym = flatten_tensor_cut(symmetrize_tensor(T_nc), (0, 1))
        sv = np.linalg.svd(M_sym, compute_uv=False)
        assert np.allclose(sv, [4.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.0], atol=1e-12)
        st = cut_spectral_metrics(M_sym)
        assert st["rank"] == 3
        assert st["sublevel_05"] == 1
        assert st["sublevel_025"] == 3

    # 2. Genuine lower semicontinuity N_{tau}(M_0) <= liminf_{eps -> 0} N_{tau}(M_eps):
    #    both approaching boundary from below (1 -> 1) and from above (4 -> 1).
    M0_05 = np.diag([1.0, 0.5, 0.5, 0.5])
    assert cut_spectral_metrics(M0_05)["sublevel_05"] == 1
    for eps in (1e-2, 1e-4, 1e-6):
        M_below = np.diag([1.0, 0.5 - eps, 0.5 - eps, 0.5 - eps])
        M_above = np.diag([1.0, 0.5 + eps, 0.5 + eps, 0.5 + eps])
        sub_below = cut_spectral_metrics(M_below)["sublevel_05"]
        sub_above = cut_spectral_metrics(M_above)["sublevel_05"]
        assert sub_below == 1 and 1 <= sub_below
        assert sub_above == 4 and 1 <= sub_above

    M0_025 = np.diag([1.0, 0.25, 0.25, 0.25])
    assert cut_spectral_metrics(M0_025)["sublevel_025"] == 1
    for eps in (1e-2, 1e-4, 1e-6):
        assert cut_spectral_metrics(np.diag([1.0, 0.25 - eps, 0.25 - eps, 0.25 - eps]))["sublevel_025"] == 1
        assert cut_spectral_metrics(np.diag([1.0, 0.25 + eps, 0.25 + eps, 0.25 + eps]))["sublevel_025"] == 4

    # 3. H-524 2-gate adversarial tensor T_1 - T_2 (d=4, n=3):
    #    exact singular values (2, 1, 1, 1, 1, 1, 1, 1, 1) on all 3 balanced cuts -> exact min_sub05 == 1.
    I3 = np.eye(3, dtype=np.float64)
    T1 = np.einsum("ab,cd->abcd", I3, I3)
    T2 = np.einsum("bc,ad->abcd", I3, I3)
    T_adv = T1 - T2
    cuts4 = balanced_interval_cuts(4)
    assert len(cuts4) == 3
    for cut in cuts4:
        sv = np.linalg.svd(flatten_tensor_cut(T_adv, cut), compute_uv=False)
        assert np.allclose(sv, [2.0] + [1.0] * 8, atol=1e-12)
    st_adv = multi_cut_euclidean_price_stats(T_adv, cuts4)
    assert st_adv["min_sublevel_05"] == 1
    assert st_adv["max_sublevel_05"] == 1
    assert abs(st_adv["multi_cut_eff_rank"] - 3.0) < 1e-6


def test_wave49_saved_json_artifact_and_kg_nodes() -> None:
    assert DEFAULT_OUT_JSON.exists(), f"Missing wave_49.json at {DEFAULT_OUT_JSON}"
    data = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))

    assert data["wave"] == 49
    assert data["frontier_id"] == "F3-raz-euclidean-price-deep"
    assert data["count"] == 10
    assert isinstance(data["hypotheses"], list) and len(data["hypotheses"]) == 10

    kg_path = REPO_ROOT / "wiki" / "graph" / "knowledge_graph.yaml"
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    kg_data = yaml.load(kg_path.read_text(encoding="utf-8"), Loader=loader)
    valid_kg_ids = {node["id"] for node in kg_data["nodes"]}

    ids = [h["id"] for h in data["hypotheses"]]
    assert ids == [f"H-{i}" for i in range(523, 533)]

    by_id: dict[str, dict[str, Any]] = {}
    for h in data["hypotheses"]:
        for key in REQUIRED_HYP_KEYS:
            assert key in h, f"{h.get('id')} missing required key {key}"
        assert h["wave"] == 49
        assert h["date"] == "2026-12-25"
        assert h["domain"] in VALID_DOMAINS
        assert h["status"] in VALID_STATUSES
        assert isinstance(h["elapsed_ms"], (int, float))
        assert math.isfinite(h["elapsed_ms"]) and h["elapsed_ms"] >= 0.0
        assert isinstance(h["revisited_nodes"], list) and len(h["revisited_nodes"]) >= 1
        for node_id in h["revisited_nodes"]:
            assert node_id not in {"c4-tensor-deep-strike", "strassen-tensor"}
            assert node_id in valid_kg_ids, f"{h['id']} references unknown KG node: {node_id}"
        _assert_all_numbers_finite(h["metrics"], f"{h['id']}.metrics")
        by_id[h["id"]] = h

    # Verify scientific verdicts & headline metrics across H-523..H-532
    assert by_id["H-523"]["status"] == "confirmed"
    assert by_id["H-523"]["metrics"]["duality_violations"] == 0
    assert by_id["H-523"]["metrics"]["copy24_over_ncimm24_half_eff_rank_ratio"] == 8.0

    assert by_id["H-524"]["status"] == "confirmed"
    assert by_id["H-524"]["metrics"]["ky_fan_violations"] == 0

    assert by_id["H-525"]["status"] == "surprising_twist"
    assert by_id["H-525"]["metrics"]["nisan_prefix_ranks_identical"] is True
    assert by_id["H-525"]["metrics"]["palindrome_central_cuts_exact_rank_1"] is True
    assert by_id["H-525"]["metrics"]["copy_100pct_balanced_cuts_rigid"] is True

    assert by_id["H-526"]["status"] == "confirmed"
    assert by_id["H-526"]["metrics"]["frob_contraction_holds_all"] is True
    assert by_id["H-526"]["metrics"]["max_sym_idempotence_error"] < 1e-12
    assert by_id["H-526"]["metrics"]["families"]["Copy_2_2"]["sym_sub05"] == 1
    assert by_id["H-526"]["metrics"]["families"]["Palindrome_4"]["sym_sub05"] == 1

    assert by_id["H-527"]["status"] == "surprising_twist"
    assert by_id["H-527"]["metrics"]["det3_perm3_sym_identical"] is True
    assert by_id["H-527"]["metrics"]["nchc4_ties_ncdet4_on_2v2"] is True

    assert by_id["H-528"]["status"] == "confirmed"
    assert by_id["H-528"]["metrics"]["spd_misranks_hc3"] is True
    assert by_id["H-528"]["metrics"]["euclidean_price_rescues_hc3"] is True

    assert by_id["H-529"]["status"] == "refuted"
    assert by_id["H-529"]["metrics"]["spd_separates_e49_above_s1"] is True
    assert by_id["H-529"]["metrics"]["naive_euclidean_price_fails_below_s1"] is True

    assert by_id["H-530"]["status"] == "confirmed"
    assert by_id["H-530"]["metrics"]["w3_exact_cert"]["verified_exact"] is True
    assert by_id["H-530"]["metrics"]["bini_exact_cert"]["verified_exact"] is True

    assert by_id["H-531"]["status"] == "confirmed"
    assert by_id["H-531"]["metrics"]["Schonhage_2_3"]["max_pole_order"] == 2
    assert by_id["H-531"]["metrics"]["Schonhage_3_3"]["max_pole_order"] == 2

    assert by_id["H-532"]["status"] == "surprising_twist"
    assert by_id["H-532"]["metrics"]["lsc_rank_holds"] is True
    assert by_id["H-532"]["metrics"]["lsc_sublevel_05_holds"] is True
    assert by_id["H-532"]["metrics"]["capped_by_border_rank"] is True


def test_lean_raz_euclidean_price_tcb_hygiene_and_zero_collisions() -> None:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import agent_gate  # type: ignore[import-not-found]

    assert LEAN_FILE.exists(), f"Missing Lean file: {LEAN_FILE}"
    lean_text = LEAN_FILE.read_text(encoding="utf-8")

    # 1. Zero forbidden TCB patterns (sorry, admit, native_decide, custom axiom, unsafe, autoImplicit true)
    assert agent_gate.scan_lean_source(lean_text, "lean/PnpLab/RazEuclideanPrice.lean") == []

    cleaned = agent_gate.strip_lean_comments(lean_text)
    assert "#print axioms" not in cleaned
    assert "Classical.choice" not in cleaned

    # 2. Single import: ONLY PnpLab.Basic (no Mathlib, no other PnpLab modules)
    imports = re.findall(r"^\s*import\s+(\S+)", cleaned, flags=re.MULTILINE)
    assert imports == ["PnpLab.Basic"], f"Unexpected imports: {imports}"

    # 3. All REQUIRED_LEAN_THEOREMS present as public theorems
    public_thms = re.findall(r"^theorem\s+([A-Za-z_][A-Za-z0-9_']*)", cleaned, flags=re.MULTILINE)
    assert len(public_thms) >= 12
    assert set(public_thms) == set(REQUIRED_LEAN_THEOREMS)

    # 4. Strictest union declaration regex (matching test_wave38 raw-text + private scan!)
    all_decl_re = re.compile(
        r"^\s*(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
        r"(?:theorem|lemma|def|abbrev|structure|inductive|class|axiom)\s+([A-Za-z_][A-Za-z0-9_']*)",
        re.MULTILINE,
    )
    my_syms_clean = set(all_decl_re.findall(cleaned))
    my_syms_raw = set(all_decl_re.findall(lean_text))
    assert my_syms_raw == my_syms_clean, (
        f"Comment/docstring line accidentally matched Lean declaration regex: {my_syms_raw ^ my_syms_clean}"
    )
    assert len(my_syms_clean) >= len(REQUIRED_LEAN_THEOREMS)
    assert all(s.startswith("c7ep_") or s.startswith("C7EP") for s in my_syms_clean), (
        f"Unprefixed declarations: {[s for s in my_syms_clean if not (s.startswith('c7ep_') or s.startswith('C7EP'))]}"
    )

    # 5. Zero cross-file symbol collisions against EVERY other lean/PnpLab/*.lean
    lean_dir = REPO_ROOT / "lean" / "PnpLab"
    for other in sorted(lean_dir.glob("*.lean")):
        if other.resolve() == LEAN_FILE.resolve():
            continue
        other_raw = other.read_text(encoding="utf-8")
        other_syms = set(all_decl_re.findall(other_raw))
        if "c7ep_" in other_raw or "C7EP" in other_raw:
            other_clean = agent_gate.strip_lean_comments(other_raw)
            other_syms |= set(all_decl_re.findall(other_clean))
        assert my_syms_clean.isdisjoint(other_syms), (
            f"Symbol collision with {other.name}: {my_syms_clean & other_syms}"
        )
