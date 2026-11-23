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
