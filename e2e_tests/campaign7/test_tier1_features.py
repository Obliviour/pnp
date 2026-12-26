"""Tier 1 — Feature Coverage (Opaque-Box Happy-Path Contracts, Features #1-#30).

Covers every Campaign 7 feature area in PROJECT.md via strictly opaque-box
interface, schema, Lean TCB, pytest contract, and integration artifact checks.
All Campaign 7 wave modules are imported lazily inside test functions.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, List, Tuple

import pytest

from . import conftest as c7


# ---------------------------------------------------------------------------
# 1. Wave Python Module Contracts (Features #1-#24, Contract #1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec", c7.WAVE_SPECS, ids=[f"wave{s['wave']}" for s in c7.WAVE_SPECS]
)
def test_tier1_wave_module_contract_and_allowed_imports(spec: Dict[str, Any]) -> None:
    """Each wave module exists, imports cleanly lazily, exposes Contract #1 symbols,
    and imports zero forbidden third-party libraries."""
    src_path = c7.REPO_ROOT / spec["src_rel"]
    assert src_path.exists(), f"Missing wave module source: {src_path}"

    imports = c7.collect_ast_top_level_imports(src_path)
    forbidden_found = imports & c7.FORBIDDEN_PYTHON_IMPORTS
    assert not forbidden_found, (
        f"{spec['src_rel']} imports forbidden packages: {sorted(forbidden_found)}"
    )

    mod = c7.load_wave_module(spec["wave"])
    assert getattr(mod, "WAVE_NUMBER", None) == spec["wave"], (
        f"{spec['module']}.WAVE_NUMBER must be {spec['wave']}"
    )
    assert getattr(mod, "FRONTIER_ID", None) == spec["frontier_id"], (
        f"{spec['module']}.FRONTIER_ID must be {spec['frontier_id']!r}"
    )
    hyp_ids = list(getattr(mod, "HYPOTHESIS_IDS", []))
    assert hyp_ids == spec["hypothesis_ids"], (
        f"{spec['module']}.HYPOTHESIS_IDS mismatch: got {hyp_ids}, "
        f"expected {spec['hypothesis_ids']}"
    )
    run_wave_fn = getattr(mod, "run_wave", None)
    assert callable(run_wave_fn), f"{spec['module']}.run_wave must be callable"


def test_tier1_wave_hypothesis_ids_cover_h503_to_h552_contiguously() -> None:
    """All 5 wave modules collectively cover exact contiguous H-503..H-552."""
    collected: List[str] = []
    for spec in c7.WAVE_SPECS:
        mod = c7.load_wave_module(spec["wave"])
        ids = list(getattr(mod, "HYPOTHESIS_IDS", []))
        assert len(ids) == 10, f"Wave {spec['wave']} must declare 10 hypothesis IDs"
        collected.extend(ids)
    assert tuple(collected) == c7.C7_HYPOTHESIS_IDS


# ---------------------------------------------------------------------------
# 2. Wave JSON Artifact Schema Contracts (Contract #1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec", c7.WAVE_SPECS, ids=[f"wave{s['wave']}_json" for s in c7.WAVE_SPECS]
)
def test_tier1_wave_json_schema_and_enums(spec: Dict[str, Any]) -> None:
    """Each wave_<W>.json conforms strictly to Contract #1 schema & enums."""
    json_path = c7.REPO_ROOT / spec["json_rel"]
    assert json_path.exists(), f"Missing wave JSON artifact: {json_path}"

    data = c7.load_json(json_path)
    assert isinstance(data, dict)
    assert data.get("wave") == spec["wave"]
    assert data.get("frontier_id") == spec["frontier_id"]
    assert data.get("count") == 10

    hypotheses = data.get("hypotheses")
    assert isinstance(hypotheses, list) and len(hypotheses) == 10

    got_ids = [h.get("id") for h in hypotheses]
    assert got_ids == spec["hypothesis_ids"], (
        f"{spec['json_rel']} IDs mismatch: {got_ids} != {spec['hypothesis_ids']}"
    )

    for rec in hypotheses:
        assert isinstance(rec, dict)
        missing = c7.REQUIRED_HYPOTHESIS_KEYS - set(rec.keys())
        assert not missing, f"{rec.get('id')} missing keys: {sorted(missing)}"

        assert rec["wave"] == spec["wave"]
        assert isinstance(rec["date"], str) and c7.ISO_DATE_RE.match(rec["date"]), (
            f"{rec['id']} invalid ISO date: {rec['date']!r}"
        )
        assert rec["domain"] in c7.VALID_DOMAINS, (
            f"{rec['id']} invalid domain: {rec['domain']!r}"
        )
        assert rec["status"] in c7.VALID_STATUSES, (
            f"{rec['id']} invalid status: {rec['status']!r}"
        )

        for text_field in ("title", "hypothesis", "oracle", "outcome_summary"):
            val = rec[text_field]
            assert isinstance(val, str) and len(val.strip()) >= 8, (
                f"{rec['id']}.{text_field} must be non-empty descriptive text"
            )

        assert isinstance(rec["metrics"], dict) and len(rec["metrics"]) > 0, (
            f"{rec['id']}.metrics must be a non-empty dict"
        )
        nonfinite = c7.find_nonfinite_numbers(rec["metrics"], f"{rec['id']}.metrics")
        assert not nonfinite, f"Non-finite metrics in {rec['id']}: {nonfinite}"

        revisited = rec["revisited_nodes"]
        assert (
            isinstance(revisited, list)
            and len(revisited) >= 1
            and all(isinstance(n, str) and n.strip() for n in revisited)
        ), f"{rec['id']}.revisited_nodes must be a non-empty list of node IDs"

        elapsed = rec["elapsed_ms"]
        assert (
            isinstance(elapsed, (int, float))
            and not isinstance(elapsed, bool)
            and math.isfinite(elapsed)
            and elapsed >= 0
        ), f"{rec['id']}.elapsed_ms must be finite non-negative number, got {elapsed!r}"

    placeholders = c7.find_placeholder_strings(data, spec["json_rel"])
    assert not placeholders, f"Placeholder strings found: {placeholders}"


# ---------------------------------------------------------------------------
# 3. Opaque-Box Frontier Feature Coverage (Features #1-#4, #6-#9, #11-#14, #16-#19, #21-#23)
# ---------------------------------------------------------------------------


_FRONTIER_SUBFEATURE_PROBES: Tuple[Tuple[int, str, Tuple[str, ...]], ...] = (
    # M1 / Wave 47 (F1-karchmer-wigderson)
    (
        47,
        "Feature #1: KW/KW+ protocol <-> monotone formula round-trip",
        (r"\bkw\b|karchmer|wigderson", r"formula|protocol|round[-_ ]?trip|bijection"),
    ),
    (
        47,
        "Feature #2: Monotone Span Programs (MSP) over F2/F3",
        (
            r"span program|\bmsp\b",
            r"st[-_ ]?conn|maj|clique|odd[-_ ]?factor|f_?2|f_?3|gf\(2\)|gf\(3\)",
        ),
    ),
    (
        47,
        "Feature #3: Raz-McKenzie / Gadget KW lifting",
        (r"lift|raz[-– ]?mckenzie|gadget",),
    ),
    (
        47,
        "Feature #4: Khrapchenko & Razborov rank vs KW+ / non-monotone probe",
        (r"khrapchenko|razborov", r"non[-_ ]?monotone|monotone"),
    ),
    # M2 / Wave 48 (F2-fine-grained-seth-ov)
    (
        48,
        "Feature #6: Planted k-XOR / k-SUM in AC^0 (arXiv:2612.39335)",
        (r"xor|k[-_ ]?sum", r"planted|ac\^?0|fourier|dnf|prg|gf\(2\)"),
    ),
    (
        48,
        "Feature #7: Higher-arity k-OV <-> k-SAT (SETH) & split-and-list",
        (r"\bseth\b|k[-_ ]?ov|orthogonal vector", r"split|k[-_ ]?sat|\bsat\b"),
    ),
    (
        48,
        "Feature #8: OV -> Graph Diameter & OV -> LCS reductions",
        (r"diameter", r"\blcs\b|longest common"),
    ),
    (
        48,
        "Feature #9: 3SUM -> Conv3SUM -> Zero-Triangle & APSP equivalence",
        (r"3sum|zero[-_ ]?triangle|triangle", r"apsp|min[-_ ]?plus|negative[-_ ]?triangle"),
    ),
    # M3 / Wave 49 (F3-raz-euclidean-price-deep)
    (
        49,
        "Feature #11: Explicit Raz Euclidean Price P_Euc(T) (arXiv:2612.06725)",
        (r"euclidean|price", r"sublevel|interval|cut|tensor|non[-_ ]?comm"),
    ),
    (
        49,
        "Feature #12: Commutative symmetrization collapse stress test",
        (r"symmetri|commutativ", r"palindrome|\bimm\b|\bdet|perm|\bhc"),
    ),
    (
        49,
        "Feature #13: Depth-4 Sigma-Pi-Sigma-Pi circuits — Euclidean Price vs SPD",
        (r"depth[-_ ]?4|sigma|spsp|σπσπ", r"\bspd\b|shifted partial"),
    ),
    (
        49,
        "Feature #14: Border-rank persistence & Nisan NC ABP Hankel comparison",
        (r"border|bini|sch[oö]nhage|w_?3", r"nisan|hankel|abp"),
    ),
    # M4 / Wave 50 (F5-bilevel-sat-mechanism-evolution)
    (
        50,
        "Feature #16: Parameterized mechanism-pluggable CDCL engine & parity",
        (r"\bcdcl\b", r"parity|luby|vsids|lbd|restart|deletion|clause"),
    ),
    (
        50,
        "Feature #17: Bilevel outer-loop evolution vs inner-loop tuning",
        (
            r"bilevel|outer[-_ ]?loop|evolution|tournament",
            r"inner[-_ ]?loop|tuning|budget|hyperparam|mutat|keep[-_ ]?or[-_ ]?revert",
        ),
    ),
    (
        50,
        "Feature #18: Strict OOD held-out generalization & reward-hacking audit",
        (
            r"\bood\b|held[-_ ]?out|out[-_ ]?of[-_ ]?distribution|generaliz",
            r"permutation|null|reward|hack|banded|color",
        ),
    ),
    (
        50,
        "Feature #19: Proof-system mechanism escalation on Tseitin / PHP",
        (r"tseitin|\bphp\b|pigeonhole", r"xor|vivif|symmetr|resolution|escalat"),
    ),
    # M5 / Wave 51 (F4-qac0-vs-qacf0-boundary)
    (
        51,
        "Feature #21: Multi-depth & multi-ancilla QAC^0 localization",
        (r"qac", r"ancilla|depth|localiz|antipodal|pauli|lightcone|choi"),
    ),
    (
        51,
        "Feature #22: Bounded-fan-out k-QAC^0 phase transition",
        (r"fan[-_ ]?out|qac_?f", r"parity|\bcat\b|\bmaj|mod_?3"),
    ),
    (
        51,
        "Feature #23: Natural Proofs Razborov-Rudich audit across QAC^0 / TC^0 / QAC_f^0",
        (
            r"natural proof|razborov|rudich|largeness|usefulness",
            r"tc\^?0|\bprfs?\b|naor|reingold|\blwr\b",
        ),
    ),
)


@pytest.mark.parametrize(
    "wave_num,feature_label,patterns",
    _FRONTIER_SUBFEATURE_PROBES,
    ids=[f"w{w}_{lbl.split(':')[0].replace(' ', '_').replace('#', '')}" for w, lbl, _ in _FRONTIER_SUBFEATURE_PROBES],
)
def test_tier1_frontier_subfeature_coverage(
    wave_num: int, feature_label: str, patterns: Tuple[str, ...]
) -> None:
    """Verify opaque-box that each wave JSON genuinely covers every contracted
    sub-feature from PROJECT.md Features #1-#23."""
    spec = c7.WAVE_SPECS_BY_NUM[wave_num]
    data = c7.load_json(c7.REPO_ROOT / spec["json_rel"])
    corpus = c7.wave_text_corpus(data)
    for pat in patterns:
        assert re.search(pat, corpus, flags=re.IGNORECASE), (
            f"Wave {wave_num} ({spec['frontier_id']}) missing coverage for "
            f"{feature_label}: regex {pat!r} not found in wave JSON corpus"
        )


# ---------------------------------------------------------------------------
# 4. Constructive Lean 4.14.0 Module Contracts (Features #5, #10, #15, #20, #24)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec", c7.WAVE_SPECS, ids=[s["lean_module"] for s in c7.WAVE_SPECS]
)
def test_tier1_lean_module_structure_tcb_and_theorem_count(
    spec: Dict[str, Any],
) -> None:
    """Each Campaign 7 Lean module imports ONLY PnpLab.Basic, wraps in
    namespace PnpLab, passes scan_lean_source, omits #print axioms, and
    declares >= 10 public constructive theorems."""
    lean_path = c7.REPO_ROOT / spec["lean_rel"]
    assert lean_path.exists(), f"Missing Campaign 7 Lean module: {lean_path}"

    source = lean_path.read_text(encoding="utf-8")
    gate = c7.load_agent_gate()
    tcb_errors = gate.scan_lean_source(source, rel_label=spec["lean_rel"])
    assert tcb_errors == [], f"TCB scan errors in {spec['lean_rel']}: {tcb_errors}"

    cleaned = gate.strip_lean_comments(source)
    imports = re.findall(r"^\s*import\s+(\S+)", cleaned, flags=re.MULTILINE)
    assert imports == ["PnpLab.Basic"], (
        f"{spec['lean_rel']} must import ONLY PnpLab.Basic, got: {imports}"
    )

    assert re.search(r"^\s*namespace\s+PnpLab\b", cleaned, flags=re.MULTILINE), (
        f"{spec['lean_rel']} missing `namespace PnpLab`"
    )
    assert re.search(r"^\s*end\s+PnpLab\b", cleaned, flags=re.MULTILINE), (
        f"{spec['lean_rel']} missing `end PnpLab`"
    )
    assert not re.search(r"#print\s+axioms\b", cleaned), (
        f"{spec['lean_rel']} must NOT contain `#print axioms` inside proof module"
    )

    theorems = c7.extract_lean_public_theorems(source)
    assert len(theorems) >= 10, (
        f"{spec['lean_rel']} declares only {len(theorems)} public theorems (need >= 10)"
    )


def test_tier1_lean_total_new_theorems_at_least_50() -> None:
    """Total new public constructive theorems across the 5 Campaign 7 Lean modules >= 50."""
    total = 0
    per_file: Dict[str, int] = {}
    for spec in c7.WAVE_SPECS:
        lean_path = c7.REPO_ROOT / spec["lean_rel"]
        assert lean_path.exists(), f"Missing {lean_path}"
        count = len(c7.extract_lean_public_theorems(lean_path.read_text(encoding="utf-8")))
        per_file[spec["lean_module"]] = count
        total += count
    assert total >= 50, f"Expected >= 50 total Campaign 7 theorems, got {total}: {per_file}"


# ---------------------------------------------------------------------------
# 5. Per-Wave & Cross-Wave Pytest File Contracts (Contract #3, Feature #30)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec", c7.WAVE_SPECS, ids=[f"pytest_w{s['wave']}" for s in c7.WAVE_SPECS]
)
def test_tier1_per_wave_pytest_exists_and_no_lake_subprocess(
    spec: Dict[str, Any],
) -> None:
    """Each per-wave pytest file exists, parses cleanly, and invokes zero
    `lake`/`lean` subprocesses (Contract #3 fast-suite guarantee)."""
    test_path = c7.REPO_ROOT / spec["test_rel"]
    assert test_path.exists(), f"Missing per-wave pytest file: {test_path}"
    source = test_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(test_path))

    # Detect any subprocess/os invocation passing lake or lean (including `from subprocess import run`)
    subprocess_aliases = {"subprocess"}
    subprocess_imported_funcs: set[str] = set()
    os_aliases = {"os"}
    os_system_funcs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    subprocess_aliases.add(alias.asname or alias.name)
                elif alias.name == "os":
                    os_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "subprocess":
                for alias in node.names:
                    if alias.name == "*":
                        subprocess_imported_funcs.update(
                            {"run", "Popen", "check_output", "check_call", "call"}
                        )
                    elif alias.name in {"run", "Popen", "check_output", "check_call", "call"}:
                        subprocess_imported_funcs.add(alias.asname or alias.name)
            elif node.module == "os":
                for alias in node.names:
                    if alias.name == "*":
                        os_system_funcs.update({"system", "popen"})
                    elif alias.name in {"system", "popen"}:
                        os_system_funcs.add(alias.asname or alias.name)

    subprocess_calls: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_src = ast.unparse(node.func)
            is_subproc = (
                any(f"{al}." in func_src for al in subprocess_aliases)
                or any(
                    f"{al}.system" in func_src or f"{al}.popen" in func_src
                    for al in os_aliases
                )
                or any(tok in func_src for tok in ("Popen", "check_output", "check_call"))
                or func_src in subprocess_imported_funcs
                or func_src in os_system_funcs
            )
            if is_subproc:
                call_src = ast.unparse(node)
                if re.search(
                    r"""['"](?:[^'"]*/)?(?:lake|lean)['"]|\blake\b|(?:['"\s;&|/])lean(?:\s|['"])""",
                    call_src,
                ):
                    subprocess_calls.append(call_src)
    assert not subprocess_calls, (
        f"{spec['test_rel']} violates Contract #3 by invoking lake/lean subprocess: "
        f"{subprocess_calls}"
    )


def test_tier1_campaign7_regression_pytest_exists() -> None:
    """tests/test_campaign7_frontier.py exists and parses cleanly."""
    assert c7.C7_PYTEST_PATH.exists(), f"Missing {c7.C7_PYTEST_PATH}"
    ast.parse(c7.C7_PYTEST_PATH.read_text(encoding="utf-8"), filename=str(c7.C7_PYTEST_PATH))


# ---------------------------------------------------------------------------
# 6. Integration Artifacts Happy-Path Presence & Schema (Features #25-#29)
# ---------------------------------------------------------------------------


def test_tier1_runner_and_summary_json_contract() -> None:
    """Feature #25: scripts/run_campaign7_frontier.py & summary.json match Contract #4."""
    assert c7.RUNNER_SCRIPT_PATH.exists(), f"Missing {c7.RUNNER_SCRIPT_PATH}"
    ast.parse(
        c7.RUNNER_SCRIPT_PATH.read_text(encoding="utf-8"),
        filename=str(c7.RUNNER_SCRIPT_PATH),
    )

    assert c7.SUMMARY_JSON_PATH.exists(), f"Missing {c7.SUMMARY_JSON_PATH}"
    summary = c7.load_json(c7.SUMMARY_JSON_PATH)
    assert isinstance(summary, dict)
    missing = c7.REQUIRED_SUMMARY_KEYS - set(summary.keys())
    assert not missing, f"summary.json missing keys: {sorted(missing)}"

    assert summary["campaign"] == 7
    assert isinstance(summary["title"], str) and len(summary["title"].strip()) >= 8
    assert isinstance(summary["date"], str) and c7.ISO_DATE_RE.match(summary["date"])
    assert summary["id_range"] == "H-503..H-552"
    assert summary["total_experiments"] == 50

    verdict_counts = summary["verdict_counts"]
    assert isinstance(verdict_counts, dict)
    assert set(verdict_counts.keys()) <= c7.VALID_STATUSES
    assert sum(verdict_counts.values()) == 50

    elapsed = summary["total_elapsed_s"]
    assert (
        isinstance(elapsed, (int, float))
        and not isinstance(elapsed, bool)
        and math.isfinite(elapsed)
        and elapsed >= 0
    )
    nonfinite_summary = c7.find_nonfinite_numbers(summary, "summary.json")
    assert not nonfinite_summary, f"Non-finite values in summary.json: {nonfinite_summary}"

    waves = summary["waves"]
    assert isinstance(waves, dict)
    assert set(waves.keys()) == {"47", "48", "49", "50", "51"}


def test_tier1_wiki_synthesis_ledger_kg_html_and_raw_exist() -> None:
    """Features #27-#29: Integration artifacts exist and satisfy happy-path schema."""
    # Campaign 7 synthesis wiki page
    assert c7.WIKI_C7_PAGE.exists(), f"Missing {c7.WIKI_C7_PAGE}"
    fm, body = c7.parse_markdown_frontmatter(c7.WIKI_C7_PAGE.read_text(encoding="utf-8"))
    assert fm is not None, f"{c7.WIKI_C7_PAGE} missing valid YAML frontmatter"
    missing_fm = c7.REQUIRED_WIKI_FRONTMATTER_KEYS - set(fm.keys())
    assert not missing_fm, f"{c7.WIKI_C7_PAGE} missing frontmatter keys: {sorted(missing_fm)}"
    assert fm["category"] == "research"
    assert fm["status"] == "active"
    assert isinstance(fm["sources"], list) and len(fm["sources"]) >= 1
    assert len(body.strip()) >= 200

    # Hypothesis ledger v17, 552 entries
    assert c7.LEDGER_PATH.exists(), f"Missing {c7.LEDGER_PATH}"
    ledger = c7.load_yaml(c7.LEDGER_PATH)
    assert isinstance(ledger, dict)
    assert int(ledger.get("version", 0)) >= 17
    entries = ledger.get("hypotheses")
    assert isinstance(entries, list) and len(entries) == 552

    # Knowledge graph v18, >= 81 nodes, > 140 edges
    assert c7.KG_YAML_PATH.exists(), f"Missing {c7.KG_YAML_PATH}"
    kg = c7.load_yaml(c7.KG_YAML_PATH)
    assert isinstance(kg, dict)
    assert int(kg.get("version", 0)) >= 18
    assert isinstance(kg.get("nodes"), list) and len(kg["nodes"]) >= 81
    assert isinstance(kg.get("edges"), list) and len(kg["edges"]) > 140

    # Dashboard HTML and artifact mirror exist and non-empty
    assert c7.DASHBOARD_HTML_PATH.exists() and c7.DASHBOARD_HTML_PATH.stat().st_size > 1000
    assert (
        c7.ARTIFACT_MIRROR_HTML_PATH.exists()
        and c7.ARTIFACT_MIRROR_HTML_PATH.stat().st_size > 1000
    )

    # Raw sources manifest has > 70 entries
    assert c7.RAW_MANIFEST_PATH.exists()
    manifest = c7.load_yaml(c7.RAW_MANIFEST_PATH)
    assert isinstance(manifest, dict) and isinstance(manifest.get("sources"), list)
    assert len(manifest["sources"]) > 70
