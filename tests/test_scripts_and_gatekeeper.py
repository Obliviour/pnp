"""Unit, adversarial, and regression tests for scripts, gatekeeper, verifier edge cases, and Lean bridges.

Covers gaps surfaced by the commit `6de2d2d` presubmit failure audit:
- `scripts/agent_gate.py`: nested comment lexer, `-- /-` bypass defense, forbidden Lean patterns,
  `Audit.lean` axiom parser, and build-before-pytest ordering.
- `scripts/research_budget.py`: 40% weekly budget floor enforcement, spend recording, ISO-week rollover.
- `scripts/audit_openai_math_claims.py`: GF(2) formal-vs-functional checks and 5-manuscript scorecard.
- `scripts/certify_unsat_lean.py`: DPLL->Lean certificate emission, SAT rejection, live Lean check.
- `scripts/wiki_lint.py`: negative tests for broken links, missing frontmatter, unknown sources, bad log.
- `lean/PnpLab/LadermanFastCert.lean`: hygiene & live kernel check for the new 23-mul + fast cert module.
- `src/pnp_lab/case_studies/sat3/verifier.py`: edge cases for SAT, XOR, and graph-coloring verifiers.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pnp_lab.case_studies.sat3.hard_instances import generate_php
from pnp_lab.case_studies.sat3.verifier import (
    extract_coloring_from_sat,
    verify_coloring,
    verify_solution,
    verify_xor_solution,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


def _load_script(rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(f"test_loaded_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# 1. Adversarial & Regression Tests for `scripts/agent_gate.py`
# ===========================================================================


class TestAgentGateHygiene:
    def test_strip_lean_comments_handles_nested_blocks_and_blocks_line_comment_bypass(self) -> None:
        gate = _load_script("scripts/agent_gate.py")

        # Nested block comments should be stripped completely
        nested = "theorem ok : True := by\n  /- outer /- inner sorry -/ still comment -/\n  trivial\n"
        cleaned_nested = gate.strip_lean_comments(nested)
        assert "sorry" not in cleaned_nested
        assert "trivial" in cleaned_nested

        # Security regression: `-- /-` on a line comment MUST NOT swallow the next line!
        bypass_attempt = "-- /-\naxiom cheat : False\n-- -/\n"
        cleaned_bypass = gate.strip_lean_comments(bypass_attempt)
        assert "axiom cheat : False" in cleaned_bypass
        errs = gate.scan_lean_source(bypass_attempt, "bypass.lean")
        assert any("axiom" in e for e in errs)

        # String literal containing `--` or `/-` must not break scanning of subsequent code
        with_string = 'def msg : String := "hello /- world -- test"\ntheorem bad : False := sorry\n'
        errs_str = gate.scan_lean_source(with_string, "str.lean")
        assert any("sorry" in e for e in errs_str)

    @pytest.mark.parametrize(
        "snippet,expected_substr",
        [
            ("theorem t : False := by sorry\n", "sorry"),
            ("theorem t : False := sorryAx False false\n", "sorryAx"),
            ("theorem t : False := by admit\n", "admit"),
            ("theorem t : True := by native_decide\n", "native_decide"),
            ("axiom myCheat : False\n", "axiom"),
            ("private axiom hiddenCheat : False\n", "axiom"),
            ("protected axiom protCheat : False\n", "axiom"),
            ("unsafe def bad : Nat := 0\n", "unsafe"),
            ("@[implemented_by bad] def good : Nat := 0\n", "implemented_by"),
            ('@[extern "c_bad"] opaque extFn : Nat -> Nat\n', "extern"),
            ("set_option autoImplicit true\n", "autoImplicit"),
            ("set_option relaxedAutoImplicit true\n", "autoImplicit"),
        ],
    )
    def test_scan_lean_source_catches_all_forbidden_constructs(
        self, snippet: str, expected_substr: str
    ) -> None:
        gate = _load_script("scripts/agent_gate.py")
        errs = gate.scan_lean_source(snippet, "evil.lean")
        assert errs, f"Expected error for snippet: {snippet!r}"
        assert any(expected_substr in e for e in errs)

    def test_scan_lean_source_allows_clean_code_with_comment_mentions(self) -> None:
        gate = _load_script("scripts/agent_gate.py")
        clean = (
            "/- Zero sorry, zero custom axiom, zero native_decide! -/\n"
            "-- Also mentions admit and unsafe only in comments\n"
            "theorem clean_add (n : Nat) : n + 0 = n := Nat.add_zero n\n"
        )
        assert gate.scan_lean_source(clean, "clean.lean") == []

    def test_check_lean_axioms_audit_accepts_standard_and_rejects_custom_or_sorry(
        self, monkeypatch
    ) -> None:
        gate = _load_script("scripts/agent_gate.py")

        def _fake_run(stdout: str, rc: int = 0):
            return lambda *a, **kw: subprocess.CompletedProcess(a[0], rc, stdout=stdout, stderr="")

        good_output = "\n".join(
            [
                "'PnpLab.verifySolution_eq_true' does not depend on any axioms",
                "'PnpLab.strassen_2x2_correct' depends on axioms: [propext, Quot.sound]",
                "'PnpLab.some_classical' depends on axioms: [propext, Classical.choice, Quot.sound]",
            ]
        )
        monkeypatch.setattr(gate.subprocess, "run", _fake_run(good_output))
        ok, errs, count = gate.check_lean_axioms_audit("lake")
        assert ok is True and errs == [] and count == 3

        bad_sorry = "'PnpLab.fake' depends on axioms: [propext, sorryAx]"
        monkeypatch.setattr(gate.subprocess, "run", _fake_run(bad_sorry))
        ok, errs, _ = gate.check_lean_axioms_audit("lake")
        assert ok is False and any("sorryAx" in e for e in errs)

        bad_custom = "'PnpLab.fake' depends on axioms: [propext, PnpLab.myCustomAxiom]"
        monkeypatch.setattr(gate.subprocess, "run", _fake_run(bad_custom))
        ok, errs, _ = gate.check_lean_axioms_audit("lake")
        assert ok is False and any("myCustomAxiom" in e for e in errs)

        monkeypatch.setattr(gate.subprocess, "run", _fake_run(""))
        ok, errs, count = gate.check_lean_axioms_audit("lake")
        assert ok is False and count == 0 and errs != []

    def test_agent_gate_orders_lean_build_before_pytest(self) -> None:
        """Regression test for commit 6de2d2d CI failure: lake build must precede pytest."""
        src = (REPO_ROOT / "scripts" / "agent_gate.py").read_text(encoding="utf-8")
        lake_pos = src.index("[lake_cmd, \"build\"]")
        pytest_pos = src.index("\"-m\", \"pytest\"")
        assert lake_pos < pytest_pos


# ===========================================================================
# 2. Unit Tests for `scripts/research_budget.py`
# ===========================================================================


class TestResearchBudgetGuard:
    def test_budget_check_floor_and_boundary(self, tmp_path: Path, monkeypatch) -> None:
        budget = _load_script("scripts/research_budget.py")
        state_file = tmp_path / "budget_state.json"
        monkeypatch.setattr(budget, "STATE_PATH", state_file)

        # Fresh week ($0/$25 -> 100% remaining >= 40% -> exit 0)
        monkeypatch.setattr(sys, "argv", ["research_budget.py", "check", "--weekly-limit-usd", "25.0"])
        assert budget.main() == 0

        # Spend $15.00 -> exactly 40.0% remaining -> allowed (exit 0)
        monkeypatch.setattr(sys, "argv", ["research_budget.py", "record", "--spent-usd", "15.0", "--note", "run1"])
        assert budget.main() == 0
        monkeypatch.setattr(sys, "argv", ["research_budget.py", "check", "--weekly-limit-usd", "25.0"])
        assert budget.main() == 0

        # Spend $0.01 more -> 39.96% remaining < 40.0% -> STOP (exit 2)
        monkeypatch.setattr(sys, "argv", ["research_budget.py", "record", "--spent-usd", "0.01", "--note", "run2"])
        assert budget.main() == 0
        monkeypatch.setattr(sys, "argv", ["research_budget.py", "check", "--weekly-limit-usd", "25.0"])
        assert budget.main() == 2

        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["runs"] == 2
        assert pytest.approx(saved["spent_usd"], abs=1e-6) == 15.01
        assert len(saved["history"]) == 2

    def test_budget_iso_week_rollover_resets_spend(self, tmp_path: Path, monkeypatch) -> None:
        budget = _load_script("scripts/research_budget.py")
        state_file = tmp_path / "budget_state.json"
        monkeypatch.setattr(budget, "STATE_PATH", state_file)

        # Seed a maxed-out state from a past ISO week
        state_file.write_text(
            json.dumps({"iso_week": "1999-W01", "spent_usd": 999.0, "runs": 50, "history": []}),
            encoding="utf-8",
        )
        state = budget.load_state()
        assert state["iso_week"] == budget.current_iso_week()
        assert state["spent_usd"] == 0.0
        assert state["runs"] == 0


# ===========================================================================
# 3. Unit Tests for `scripts/audit_openai_math_claims.py`
# ===========================================================================


class TestAuditOpenAIMathClaims:
    def test_gf2_formal_vs_functional_gap_and_scorecard(self) -> None:
        audit = _load_script("scripts/audit_openai_math_claims.py")

        gf2 = audit.check_gf2_formal_vs_functional_gap()
        assert gf2["field"] == "GF(2)"
        assert gf2["univariate_formal_nonzero_func_zero"] is True
        assert gf2["matmul_2x2_deg2_vs_deg4_agree_all_256_inputs"] is True
        assert gf2["bivariate_nonzero_formal_vanishes_all_f2_points"] is True

        scorecard = audit.build_forensic_scorecard()
        assert len(scorecard) == 5
        for row in scorecard:
            assert row["definition_loopholes"] == 0
            assert "disputed" in str(row["status"])
            assert row["formalized_in_lean"]
            assert row["unformalized_prose_delta"]


# ===========================================================================
# 4. Unit Tests for `scripts/certify_unsat_lean.py` & `LadermanFastCert.lean`
# ===========================================================================


class TestUnsatBridgeAndLadermanLean:
    def test_certify_unsat_lean_rejects_sat_and_emits_php2(self, tmp_path: Path) -> None:
        cert = _load_script("scripts/certify_unsat_lean.py")

        with pytest.raises(RuntimeError, match="is SAT"):
            cert.certify_formula("satDemo", [(1, 2), (-1, 2)], 2, run_lean=False)

        php2_cnf, php2_n = generate_php(2)
        out_file = tmp_path / "php2_test.lean"
        res = cert.certify_formula("php2Test", php2_cnf, php2_n, output_path=out_file, run_lean=False)
        assert res["n_vars"] == 6
        assert res["n_clauses"] == 9
        assert int(res["trace_steps"]) > 0
        code = out_file.read_text(encoding="utf-8")
        assert "import PnpLab.ProofCert" in code
        assert "checkTrace_sound" in code

        gate = _load_script("scripts/agent_gate.py")
        assert gate.scan_lean_source(code, "php2_test.lean") == []

    def test_certify_unsat_lean_live_k3_2coloring(self) -> None:
        cert = _load_script("scripts/certify_unsat_lean.py")
        k3_2col_cnf = [(1, 2), (-1, -2), (2, 3), (-2, -3), (1, 3), (-1, -3)]
        res = cert.certify_formula("k3TwoColUnitTest", k3_2col_cnf, 3, output_path=None, run_lean=True)
        assert res["lean_verified"] is True
        assert "sorryAx" not in str(res["axioms"])
        assert "Classical.choice" not in str(res["axioms"])

    def test_laderman_fast_cert_lean_hygiene_and_kernel_check(self) -> None:
        gate = _load_script("scripts/agent_gate.py")
        cert_ext = _load_script("scripts/certify_extres_lean.py")

        lean_file = LEAN_DIR / "PnpLab" / "LadermanFastCert.lean"
        assert lean_file.exists()
        src = lean_file.read_text(encoding="utf-8")
        assert gate.scan_lean_source(src, "LadermanFastCert.lean") == []

        for ident in (
            "theorem laderman_3x3_correct",
            "theorem laderman_beats_schoolbook",
            "theorem laderman_rank_pow_bound",
            "theorem checkRevTrace_sound",
            "theorem verified_demo_rev_unsat",
        ):
            assert ident in src

        lake_cmd = cert_ext.ensure_lean_built()
        proc = subprocess.run(
            [
                lake_cmd,
                "env",
                "lean",
                "-DautoImplicit=false",
                "-DrelaxedAutoImplicit=false",
                "PnpLab/LadermanFastCert.lean",
            ],
            cwd=str(LEAN_DIR),
            env=cert_ext._lean_env(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert proc.returncode == 0, f"LadermanFastCert.lean failed:\n{proc.stdout}\n{proc.stderr}"


# ===========================================================================
# 5. Negative Tests for `scripts/wiki_lint.py`
# ===========================================================================


class TestWikiLintNegativeCases:
    def test_wiki_lint_catches_broken_link_unknown_source_and_bad_log(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        wl = _load_script("scripts/wiki_lint.py")
        wiki_dir = tmp_path / "wiki"
        wiki_dir.mkdir()
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        manifest = raw_dir / "sources_manifest.yaml"
        manifest.write_text("sources:\n  - id: known-src\n    kind: paper\n", encoding="utf-8")

        (wiki_dir / "index.md").write_text("# Index\n- [Page](page.md)\n", encoding="utf-8")
        (wiki_dir / "log.md").write_text("# Log\n## BAD LOG HEADER FORMAT\n", encoding="utf-8")
        (wiki_dir / "page.md").write_text(
            "---\n"
            "id: sample-page\n"
            "title: Sample\n"
            "category: overview\n"
            "area: p-vs-np\n"
            "status: active\n"
            "updated: '2026-11-25'\n"
            "sources:\n"
            "  - unknown-source-id\n"
            "---\n"
            "Broken link: [missing](does-not-exist.md)\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(wl, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(wl, "WIKI_DIR", wiki_dir)
        monkeypatch.setattr(wl, "RAW_MANIFEST", manifest)

        ok, errors, _ = wl.lint_wiki()
        assert ok is False
        joined = "\n".join(errors)
        assert "unknown-source-id" in joined
        assert "does-not-exist.md" in joined
        assert "malformed log heading" in joined or "log.md" in joined


# ===========================================================================
# 6. Edge-Case Tests for `src/pnp_lab/case_studies/sat3/verifier.py`
# ===========================================================================


class TestVerifierEdgeCases:
    def test_verify_solution_edge_cases(self) -> None:
        assert verify_solution([], {}) is True
        assert verify_solution([()], {1: True}) is False
        assert verify_solution([(1, -1)], {1: False}) is True
        assert verify_solution([(1, 2), (-1, -2)], {1: True, 2: False}) is True
        assert verify_solution([(1, 2), (-1, -2)], {1: True, 2: True}) is False

    def test_verify_xor_solution_edge_cases(self) -> None:
        assert verify_xor_solution([], {}) is True
        assert verify_xor_solution([((1, 2, 3), 1)], {1: True, 2: False, 3: False}) is True
        assert verify_xor_solution([((1, 2, 3), 1)], {1: True, 2: True, 3: False}) is False
        assert verify_xor_solution([((1, 2), 0)], {1: True, 2: True}) is True

    def test_coloring_extractor_and_verifier_edge_cases(self) -> None:
        # Valid 3-coloring decoding
        valid_assign = {1: True, 2: False, 3: False, 4: False, 5: True, 6: False}
        coloring = extract_coloring_from_sat(2, valid_assign)
        assert coloring == {0: 0, 1: 1}
        assert verify_coloring(2, [(0, 1)], coloring, k=3) is True

        # Adjacent vertices with same color -> False
        assert verify_coloring(2, [(0, 1)], {0: 0, 1: 0}, k=3) is False
        # Self-loop -> False
        assert verify_coloring(1, [(0, 0)], {0: 0}, k=3) is False
        # Out-of-range color -> False
        assert verify_coloring(2, [(0, 1)], {0: 0, 1: 3}, k=3) is False
        # Missing vertex / wrong dict length -> False
        assert verify_coloring(2, [(0, 1)], {0: 0}, k=3) is False

        # Vertex assigned 0 colors or 2 colors raises ValueError
        bad_zero_colors = {1: False, 2: False, 3: False}
        with pytest.raises(ValueError):
            extract_coloring_from_sat(1, bad_zero_colors)
        bad_two_colors = {1: True, 2: True, 3: False}
        with pytest.raises(ValueError):
            extract_coloring_from_sat(1, bad_two_colors)
