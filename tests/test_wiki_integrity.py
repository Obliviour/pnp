"""Automated deterministic tests for the 3-Layer LLM Wiki and Lean 4 TCB hygiene."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_llm_wiki_passes_deterministic_lint() -> None:
    wiki_lint = _load_script("scripts/wiki_lint.py")
    ok, errors, stats = wiki_lint.lint_wiki()
    assert ok, f"LLM Wiki lint failed with errors: {errors}"
    assert stats["content_pages"] >= 10
    assert stats["log_entries"] >= 1
    assert stats["graph_nodes"] >= 15
    assert stats["graph_edges"] >= 15


def test_lean_tcb_hygiene_passes() -> None:
    gate = _load_script("scripts/agent_gate.py")
    ok, errors = gate.check_lean_hygiene()
    assert ok, f"Lean TCB hygiene failed: {errors}"


def test_raw_layer_manifest_integrity() -> None:
    gate = _load_script("scripts/agent_gate.py")
    ok, errors = gate.check_raw_integrity()
    assert ok, f"Raw layer integrity failed: {errors}"


def test_lean_comment_lexer_blocks_bypass_attacks() -> None:
    """Verify agent_gate.py catches comment-ordering bypasses, private axioms, and native_decide."""
    gate = _load_script("scripts/agent_gate.py")

    # Line-comment /- bypass attack must NOT hide `axiom cheat : False`
    bypass_payload = "-- /-\naxiom cheat : False\n-- -/\n"
    assert gate.scan_lean_source(bypass_payload), "Failed to catch `-- /-` axiom bypass!"

    # Nested block comments must not prematurely terminate or hide code
    nested_payload = "/- outer /- inner -/ still comment -/\nprivate axiom hidden : False\n"
    assert gate.scan_lean_source(nested_payload), "Failed to catch private axiom after nested comment!"

    # Additional forbidden constructs
    for payload in [
        "theorem t : True := by native_decide",
        "theorem t : False := sorryAx False",
        "protected axiom p : False",
        "set_option autoImplicit true",
    ]:
        assert gate.scan_lean_source(payload), f"Failed to catch: {payload}"

    # Legitimate comment mentioning sorry/axiom inside /- ... -/ or -- must NOT false-positive
    benign = "-- zero sorry / custom axiom here\n/- nested /- axiom -/ sorry -/\ntheorem ok : True := trivial\n"
    assert gate.scan_lean_source(benign) == []

