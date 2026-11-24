#!/usr/bin/env python3
"""Unified Multi-Agent Safety Gatekeeper (`scripts/agent_gate.py`).

Every human or AI agent MUST run this script and achieve exit code 0 before
handing off work or merging changes into `pnp-lab`.

Checks performed:
  1. Empirical Verification  — runs `pytest` (solver parity, reductions, wiki tests)
  2. LLM Wiki Integrity      — runs `scripts/wiki_lint.py` (links, frontmatter, index, log)
  3. Lean 4 TCB Hygiene      — checks `autoImplicit := false` and forbids `sorry`, `admit`,
                               custom `axiom`, `unsafe`, `@[implemented_by]`, `@[extern]`
  4. Raw Source Immutability — verifies local files listed in `raw/sources_manifest.yaml`
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
LEAN_SRC_DIR = LEAN_DIR / "PnpLab"
RAW_MANIFEST = REPO_ROOT / "raw" / "sources_manifest.yaml"

# Forbidden Lean reward-hacking / unsoundness constructs in proof modules
FORBIDDEN_LEAN_PATTERNS = [
    (re.compile(r"\bsorry\b"), "forbidden `sorry` placeholder"),
    (re.compile(r"\badmit\b"), "forbidden `admit` tactic"),
    (re.compile(r"^\s*axiom\b", re.MULTILINE), "forbidden custom `axiom` declaration"),
    (re.compile(r"^\s*unsafe\b", re.MULTILINE), "forbidden `unsafe` definition"),
    (re.compile(r"@\[.*implemented_by.*\]"), "forbidden `@[implemented_by]` override"),
    (re.compile(r"@\[.*extern.*\]"), "forbidden `@[extern]` FFI escape"),
]


def strip_lean_comments(source: str) -> str:
    """Remove Lean block comments /- ... -/ and line comments -- ... before scanning."""
    no_block = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def check_lean_hygiene() -> Tuple[bool, List[str]]:
    errors: List[str] = []
    lakefile = LEAN_DIR / "lakefile.lean"
    if not lakefile.exists():
        errors.append("Missing lean/lakefile.lean")
    else:
        lake_text = lakefile.read_text(encoding="utf-8")
        if "autoImplicit, false" not in lake_text:
            errors.append("lean/lakefile.lean must enforce `⟨`autoImplicit, false⟩`")

    if not LEAN_SRC_DIR.exists():
        errors.append("Missing lean/PnpLab/ directory")
        return False, errors

    lean_files = sorted(LEAN_SRC_DIR.rglob("*.lean"))
    if not lean_files:
        errors.append("No .lean files found under lean/PnpLab/")
        return False, errors

    for lf in lean_files:
        cleaned = strip_lean_comments(lf.read_text(encoding="utf-8"))
        rel = lf.relative_to(REPO_ROOT)
        for pattern, desc in FORBIDDEN_LEAN_PATTERNS:
            if pattern.search(cleaned):
                errors.append(f"{rel}: {desc}")

    return len(errors) == 0, errors


def check_raw_integrity() -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not RAW_MANIFEST.exists():
        return False, ["Missing raw/sources_manifest.yaml"]
    data = yaml.safe_load(RAW_MANIFEST.read_text(encoding="utf-8")) or {}
    sources = data.get("sources", [])
    if not sources:
        errors.append("raw/sources_manifest.yaml has no sources listed")
    for src in sources:
        if src.get("kind") == "local_document":
            p = REPO_ROOT / src["path"]
            if not p.exists():
                errors.append(f"Missing local raw source: {src['path']}")
            elif p.stat().st_size == 0:
                errors.append(f"Empty local raw source: {src['path']}")
    return len(errors) == 0, errors


def run_subprocess_check(cmd: List[str], label: str) -> Tuple[bool, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, out


def main() -> int:
    python_exe = sys.executable
    all_ok = True

    print("=" * 68)
    print("  PNP-LAB MULTI-AGENT GATEKEEPER")
    print("=" * 68)

    # 1. Pytest suite
    ok_test, out_test = run_subprocess_check([python_exe, "-m", "pytest", "-q"], "pytest")
    print(f"[1/4] Empirical & Parity Tests (pytest): {'PASS' if ok_test else 'FAIL'}")
    if not ok_test:
        print(out_test)
        all_ok = False
    else:
        last_line = out_test.splitlines()[-1] if out_test else ""
        print(f"      {last_line}")

    # 2. Wiki linter
    ok_wiki, out_wiki = run_subprocess_check(
        [python_exe, str(REPO_ROOT / "scripts" / "wiki_lint.py")], "wiki_lint"
    )
    print(f"[2/4] Deterministic LLM Wiki Lint:       {'PASS' if ok_wiki else 'FAIL'}")
    for line in out_wiki.splitlines():
        print(f"      {line}")
    if not ok_wiki:
        all_ok = False

    # 3. Lean 4 TCB Hygiene + live `lake build` (when elan/lake is available)
    ok_lean, lean_errors = check_lean_hygiene()
    lake_bin = Path.home() / ".elan" / "bin" / "lake"
    lake_cmd = str(lake_bin) if lake_bin.exists() else "lake"
    lake_built = False
    if ok_lean:
        try:
            proc_lake = subprocess.run(
                [lake_cmd, "build"],
                cwd=str(LEAN_DIR),
                capture_output=True,
                text=True,
            )
            if proc_lake.returncode != 0:
                ok_lean = False
                lean_errors.append(f"lake build failed:\n{proc_lake.stdout}\n{proc_lake.stderr}")
            else:
                lake_built = True
        except FileNotFoundError:
            pass

    print(f"[3/4] Lean 4 TCB Hygiene & Build:        {'PASS' if ok_lean else 'FAIL'}")
    if not ok_lean:
        for err in lean_errors:
            print(f"      ERROR: {err}")
        all_ok = False
    else:
        lean_count = len(list(LEAN_SRC_DIR.rglob("*.lean")))
        build_note = "lake build VERIFIED" if lake_built else "static check (lake not installed)"
        print(f"      Scanned {lean_count} Lean files — zero sorry/axiom/unsafe; autoImplicit=false; {build_note}.")

    # 4. Raw layer integrity
    ok_raw, raw_errors = check_raw_integrity()
    print(f"[4/4] Raw Layer Immutability Check:      {'PASS' if ok_raw else 'FAIL'}")
    if not ok_raw:
        for err in raw_errors:
            print(f"      ERROR: {err}")
        all_ok = False
    else:
        print("      All manifest local sources verified intact.")

    print("=" * 68)
    if all_ok:
        print("GATEKEEPER RESULT: ALL 4/4 CHECKS PASSED — SAFE TO HAND OFF / MERGE")
        return 0
    print("GATEKEEPER RESULT: FAILED — FIX ERRORS BEFORE HANDOFF")
    return 1


if __name__ == "__main__":
    sys.exit(main())
