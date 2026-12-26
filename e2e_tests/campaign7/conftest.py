"""Shared opaque-box constants and pure helper utilities for Campaign 7 E2E tests.

Strictly opaque-box and lazy-importing: zero top-level imports of Campaign 7
wave modules (`wave47`..`wave51`) or Campaign 7 scripts so `pytest --collect-only`
succeeds cleanly at any stage of implementation.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml


# ---------------------------------------------------------------------------
# Repository & Artifact Paths
# ---------------------------------------------------------------------------

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_C7_DIR: Path = REPO_ROOT / "data" / "campaign_7_frontier"
DATA_C6_DIR: Path = REPO_ROOT / "data" / "campaign_6_frontier"
LEAN_DIR: Path = REPO_ROOT / "lean"
LEAN_SRC_DIR: Path = LEAN_DIR / "PnpLab"
LAKEFILE_PATH: Path = LEAN_DIR / "lakefile.lean"
AUDIT_LEAN_PATH: Path = LEAN_SRC_DIR / "Audit.lean"
BASIC_LEAN_PATH: Path = LEAN_SRC_DIR / "Basic.lean"
VERIFIER_PY_PATH: Path = (
    REPO_ROOT / "src" / "pnp_lab" / "case_studies" / "sat3" / "verifier.py"
)
RAW_DIR: Path = REPO_ROOT / "raw"
RAW_HANDOFF_DOC: Path = RAW_DIR / "handoff_google_doc.md"
RAW_MANIFEST_PATH: Path = RAW_DIR / "sources_manifest.yaml"
WIKI_DIR: Path = REPO_ROOT / "wiki"
WIKI_INDEX_PATH: Path = WIKI_DIR / "index.md"
WIKI_LOG_PATH: Path = WIKI_DIR / "log.md"
WIKI_C7_PAGE: Path = WIKI_DIR / "research" / "campaign7-five-frontiers-2026.md"
LEDGER_PATH: Path = WIKI_DIR / "research" / "hypothesis_ledger.yaml"
KG_YAML_PATH: Path = WIKI_DIR / "graph" / "knowledge_graph.yaml"
DASHBOARD_HTML_PATH: Path = REPO_ROOT / "dashboard" / "knowledge_graph.html"
ARTIFACT_MIRROR_HTML_PATH: Path = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/"
    "jetski_remote_agents_3p_devbox/"
    "e2d00b0e-7909-49fe-b3e4-b86858c57eea/pnp_knowledge_graph.html"
)
RUNNER_SCRIPT_PATH: Path = REPO_ROOT / "scripts" / "run_campaign7_frontier.py"
SUMMARY_JSON_PATH: Path = DATA_C7_DIR / "summary.json"
C7_PYTEST_PATH: Path = REPO_ROOT / "tests" / "test_campaign7_frontier.py"
AGENT_GATE_PATH: Path = REPO_ROOT / "scripts" / "agent_gate.py"
WIKI_LINT_PATH: Path = REPO_ROOT / "scripts" / "wiki_lint.py"
DAILY_PIPELINE_PATH: Path = REPO_ROOT / "scripts" / "daily_research_pipeline.py"


# ---------------------------------------------------------------------------
# Campaign 7 Wave Specifications (Exact H-502 Order: W50 = F5, W51 = F4)
# ---------------------------------------------------------------------------

WAVE_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "wave": 47,
        "milestone": "M1",
        "frontier_id": "F1-karchmer-wigderson",
        "priority_score": 0.94,
        "module": "pnp_lab.case_studies.algebraic.wave47_karchmer_wigderson",
        "src_rel": "src/pnp_lab/case_studies/algebraic/wave47_karchmer_wigderson.py",
        "json_rel": "data/campaign_7_frontier/wave_47.json",
        "test_rel": "tests/test_wave47_karchmer_wigderson.py",
        "lean_module": "KarchmerWigderson",
        "lean_rel": "lean/PnpLab/KarchmerWigderson.lean",
        "lean_prefixes": ("c7kw_", "C7KW"),
        "id_start": 503,
        "id_end": 512,
        "hypothesis_ids": [f"H-{i}" for i in range(503, 513)],
    },
    {
        "wave": 48,
        "milestone": "M2",
        "frontier_id": "F2-fine-grained-seth-ov",
        "priority_score": 0.9075,
        "module": "pnp_lab.case_studies.algebraic.wave48_finegrained_seth_kx",
        "src_rel": "src/pnp_lab/case_studies/algebraic/wave48_finegrained_seth_kx.py",
        "json_rel": "data/campaign_7_frontier/wave_48.json",
        "test_rel": "tests/test_wave48_finegrained_seth_kx.py",
        "lean_module": "FineGrainedSeth",
        "lean_rel": "lean/PnpLab/FineGrainedSeth.lean",
        "lean_prefixes": ("c7fg_", "C7FG"),
        "id_start": 513,
        "id_end": 522,
        "hypothesis_ids": [f"H-{i}" for i in range(513, 523)],
    },
    {
        "wave": 49,
        "milestone": "M3",
        "frontier_id": "F3-raz-euclidean-price-deep",
        "priority_score": 0.865,
        "module": "pnp_lab.case_studies.algebraic.wave49_raz_euclidean_price",
        "src_rel": "src/pnp_lab/case_studies/algebraic/wave49_raz_euclidean_price.py",
        "json_rel": "data/campaign_7_frontier/wave_49.json",
        "test_rel": "tests/test_wave49_raz_euclidean_price.py",
        "lean_module": "RazEuclideanPrice",
        "lean_rel": "lean/PnpLab/RazEuclideanPrice.lean",
        "lean_prefixes": ("c7ep_", "C7EP"),
        "id_start": 523,
        "id_end": 532,
        "hypothesis_ids": [f"H-{i}" for i in range(523, 533)],
    },
    {
        "wave": 50,
        "milestone": "M4",
        "frontier_id": "F5-bilevel-sat-mechanism-evolution",
        "priority_score": 0.845,
        "module": "pnp_lab.case_studies.sat3.wave50_bilevel_cdcl_evolution",
        "src_rel": "src/pnp_lab/case_studies/sat3/wave50_bilevel_cdcl_evolution.py",
        "json_rel": "data/campaign_7_frontier/wave_50.json",
        "test_rel": "tests/test_wave50_bilevel_cdcl_evolution.py",
        "lean_module": "BilevelCdcl",
        "lean_rel": "lean/PnpLab/BilevelCdcl.lean",
        "lean_prefixes": ("c7bl_", "C7BL"),
        "id_start": 533,
        "id_end": 542,
        "hypothesis_ids": [f"H-{i}" for i in range(533, 543)],
    },
    {
        "wave": 51,
        "milestone": "M5",
        "frontier_id": "F4-qac0-vs-qacf0-boundary",
        "priority_score": 0.8075,
        "module": "pnp_lab.case_studies.algebraic.wave51_qac0_qacf0_boundary",
        "src_rel": "src/pnp_lab/case_studies/algebraic/wave51_qac0_qacf0_boundary.py",
        "json_rel": "data/campaign_7_frontier/wave_51.json",
        "test_rel": "tests/test_wave51_qac0_qacf0_boundary.py",
        "lean_module": "QacLocalization",
        "lean_rel": "lean/PnpLab/QacLocalization.lean",
        "lean_prefixes": ("c7qac_", "C7QAC"),
        "id_start": 543,
        "id_end": 552,
        "hypothesis_ids": [f"H-{i}" for i in range(543, 553)],
    },
)

WAVE_SPECS_BY_NUM: Dict[int, Dict[str, Any]] = {s["wave"]: s for s in WAVE_SPECS}
C7_HYPOTHESIS_IDS: Tuple[str, ...] = tuple(f"H-{i}" for i in range(503, 553))
C7_LEAN_FILES: Tuple[str, ...] = tuple(f"{s['lean_module']}.lean" for s in WAVE_SPECS)


# ---------------------------------------------------------------------------
# Frozen Baseline Digests & Contract Enums (Baseline Commit c672674)
# ---------------------------------------------------------------------------

FROZEN_BASIC_LEAN_SHA256 = (
    "efdce24669d6c687025c76d894692d0415ed1e12c57fef187c650762dd43a950"
)
FROZEN_VERIFIER_SHA256 = (
    "8525a29528f0e8609903a8236edf01c19bb9935daee0ff01ab6328b5b47c2360"
)
FROZEN_HANDOFF_DOC_SHA256 = (
    "d09e00e3e37525620f3bf8c4216901edbf4cbaa45a6febc4bd21e25b94a5fec0"
)
BROKEN_BASELINE_HTML_SHA256 = (
    "306e2eeebe423140294153b962e35c88310088f148f611121cac200666d6468d"
)

VALID_DOMAINS: frozenset[str] = frozenset(
    {
        "complexity",
        "algebraic",
        "quantum",
        "barriers",
        "meta-research",
        "formal-verification",
    }
)
VALID_STATUSES: frozenset[str] = frozenset(
    {"confirmed", "surprising_twist", "partial", "refuted"}
)
REQUIRED_HYPOTHESIS_KEYS: frozenset[str] = frozenset(
    {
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
)
REQUIRED_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "campaign",
        "title",
        "date",
        "id_range",
        "total_experiments",
        "verdict_counts",
        "total_elapsed_s",
        "waves",
    }
)
REQUIRED_LEDGER_ENTRY_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "date",
        "status",
        "hypothesis",
        "experiment",
        "outcome_summary",
        "revisited_nodes",
    }
)
REQUIRED_WIKI_FRONTMATTER_KEYS: frozenset[str] = frozenset(
    {"id", "title", "category", "area", "status", "updated", "sources"}
)
REQUIRED_KG_VISUAL_KEYS: Tuple[str, ...] = (
    "id",
    "label",
    "area",
    "kind",
    "depth",
    "summary",
    "key_takeaway",
    "wiki_page",
    "x",
    "y",
)
FORBIDDEN_PYTHON_IMPORTS: frozenset[str] = frozenset(
    {"scipy", "sympy", "torch", "networkx"}
)
CONSTRUCTIVE_ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound"})
FORBIDDEN_LIVE_AXIOMS: frozenset[str] = frozenset(
    {"Classical.choice", "sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"}
)
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|placeholder)\b", re.IGNORECASE)
LOG_HEADER_RE = re.compile(
    r"^## \[\d{4}-\d{2}-\d{2}\] (ingest|query|lint|benchmark|decision) \| .+$"
)
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
VOLATILE_TIMING_KEYS: frozenset[str] = frozenset({"elapsed_ms", "total_elapsed_s"})


# ---------------------------------------------------------------------------
# Baseline Snapshots (Commit c672674)
# ---------------------------------------------------------------------------

BASELINE_70_SOURCE_IDS: Tuple[str, ...] = (
    "handoff-google-doc",
    "karpathy-llm-wiki",
    "anthropic-eth-2026",
    "openai-eth-2026",
    "aesat-ijcai-2026",
    "satlution-arxiv-2025",
    "impagliazzo-paturi-2001",
    "cook-1971-karp-1972",
    "cdcl-parity-2026",
    "extended-resolution-sat26",
    "drat-proof-guided-encoding-2026",
    "survey-propagation-mezard-2002",
    "tensor-ftnmp-pre-2024",
    "llm-sat-limits-2026",
    "reddit-3sat-pnp-pulse-2026",
    "anthropic-vp-vnp-2026",
    "openai-vp-vnp-2026",
    "reddit-alpoge-rh-lean-readability-2026",
    "baker-gill-solovay-1975",
    "razborov-rudich-1997",
    "aaronson-wigderson-2009",
    "kabanets-impagliazzo-2004",
    "grochow-algebraic-natural-proofs-2017",
    "fortnow-vp-vnp-blog-2026",
    "openai-omega-nine-fourths-2026",
    "openai-asymptotic-spectrum-geometry-2026",
    "openai-family379-vp-sunflowers-2026",
    "pass-zuiddam-omega-upper-2026",
    "openai-family380-lp-hirsch-2026",
    "razborov-1985-monotone-clique",
    "klee-minty-1972",
    "mira-cult-square-packing-18-2026",
    "cook-1976-extended-resolution",
    "zwick-paterson-1996-mean-payoff",
    "grigoriev-2001-sos-lower-bound",
    "ercsey-ravasz-2011-continuous-sat",
    "pudlak-1997-clique-coloring",
    "laderman-1976-3x3",
    "kauers-moosbauer-2023-flip-graph",
    "heule-2018-schur5",
    "reddit-accelerate-pbqp-crypto-rumours-2026",
    "aaronson-nov2026-crypto-bombshells-blog",
    "scottaaronson-bqp-lives-dec2026",
    "reddit-crypto-subexp-ecdlp-dec2026",
    "hexagon-ecdlp-lhalf-dec2026",
    "reddit-accelerate-1ycpm75-postai-crypto",
    "reddit-accelerate-1yjbz27-galactic-lean",
    "reddit-compsci-thin-matmul-dec2026",
    "reddit-accelerate-1yk0h12-riemann-encabulator",
    "arxiv-lower-bounds-for-the-weisfeiler-lema-20261223",
    "reddit-thin-matrix-multiplication-in-o-n-ti-20261223",
    "arxiv-hitting-is-nullstellensatz-in-disgui-20261223",
    "reddit-microsoft-ceo-shares-update-on-the-c-20261223",
    "arxiv-exact-subexponential-counting-of-lin-20261223",
    "arxiv-complexity-of-real-time-quantum-impu-20261224",
    "arxiv-high-order-unitary-designs-with-opti-20261224",
    "reddit-a-subexponential-quantum-algorithm-f-20261224",
    "arxiv-gradient-descent-is-optimal-for-nonc-20261224",
    "arxiv-euclidean-tensor-geometry-bounds-fid-20261224",
    "reddit-announcing-verified-garbage-an-exper-20261224",
    "reddit-a-statement-from-cryptography-resear-20261224",
    "arxiv-average-case-hardness-of-planted-k-x-20261224",
    "raz-2026-noncommutative-circuits-exp",
    "grier-morris-vasconcelos-2026-parity-qac0",
    "yianni-allahyar-2026-binary-3sat-17-7n",
    "gottweis-natarajan-2025-ai-coscientist",
    "qu-lu-2026-bilevel-autoresearch",
    "tie-et-al-2026-autoresearch-ai-survey",
    "meng-et-al-2026-scientistone-coe",
    "chen-agihouse-2026-autoresearch-brief",
)

BASELINE_79_KG_NODE_IDS: Tuple[str, ...] = (
    "p-vs-np-root",
    "pnp-three-barriers",
    "randomness-pit-bpp",
    "sat3-switches",
    "cliff-2sat",
    "xor-gf2",
    "graph-3coloring",
    "phase-transition",
    "walksat-godsil-randomness",
    "clustering-1rsb-sp",
    "sparse-column-lock",
    "self-attention-analogy",
    "linear-matmul",
    "ram-oom-wall",
    "sharding-limit",
    "dpll-backtracking",
    "cdcl-frontier",
    "php-tseitin-resolution-wall",
    "cdcl-parity-er",
    "drat-encoding-design",
    "ai-guided-sat",
    "tensor-sharp3sat",
    "ftnmp-hybrid",
    "low-rank-open",
    "np-hard-outside-np",
    "vp-vs-vnp",
    "omega-nine-fourths",
    "asymptotic-spectrum-unification",
    "sunflower-monotone-circuits",
    "monotone-not-escape",
    "lp-ilp-family380",
    "vp-vnp-statement-audit",
    "lean-resolution-phase2",
    "lean-algebraic-reduction-cert",
    "sherali-adams-sos",
    "extended-resolution-cook",
    "pudlak-clique-coloring",
    "mean-payoff-np-conp",
    "tilted-angle-sat",
    "backbone-tilted-hybrid",
    "cutting-planes-probe-net",
    "python-lean-cert-bridge",
    "eth-lean-2026",
    "lean-readability-crisis",
    "schur-vdw-proof-guided",
    "openai-nov24-forensic-audit",
    "tensor-rank-3x3-flipgraph",
    "c99-integer-tensor-lifting",
    "stalmarck-gt-and-bitphp",
    "insearch-cdcl-xor-torus",
    "finegrained-seth-ov-apsp",
    "fpt-natural-proofs-lab",
    "lean-101-campaign-kernel",
    "c99-exact-z-tensors-border",
    "c99-cdcl-veripb-comb-landmarks",
    "circuits-gct-spd-threshold",
    "comm-sensitivity-fourier-msp",
    "ppad-sos6-quantum-crypto-ip",
    "lean-180-constructive-kernel",
    "zorn-octonions-lean-tensor-lbs",
    "lean-lrat-kernel-super-cdcl",
    "dedekind5-markov-berkowitz-circuits",
    "gct-syzygies-sos10-bkz-nonstoq",
    "nov2026-pbqp-crypto-rumors",
    "c4-pbqp-crypto-lab",
    "c4-winograd-ut4-tensor-lbs",
    "c4-lean-veripb-php20",
    "c4-schur160-ramsey18-veripb-red",
    "c5-geom-polytope-homology",
    "c5-geom-symmetry-theta",
    "c5-geom-spheres-chaos-h2",
    "c5-geom-spectral-quantum-hodge",
    "c5-geom-fingerprint-theta-atlas",
    "daily-auto-pulse",
    "daily-20261223",
    "daily-20261224",
    "c6-dec2026-noncomm-circuits",
    "c6-dec2026-qac0-binary3sat",
    "c6-bilevel-autoresearch-protocol",
)

BASELINE_11_OPEN_EDGE_IDS: frozenset[str] = frozenset(
    {
        "q-phase-to-1rsb",
        "q-tensors-to-ftnmp",
        "q-matmul-to-lowrank",
        "q-3col-to-drat",
        "q-cdcl-to-drat",
        "q-spectrum-to-sunflowers",
        "q-sunflowers-to-barriers",
        "q-omega-to-tensor-3x3",
        "q-c3-quantum-to-pbqp-rumors",
        "q-c6-open-karchmer-wigderson",
        "q-c6-open-fine-grained-seth",
    }
)

C6_BACKFILL_NODE_IDS: Tuple[str, ...] = (
    "c6-dec2026-noncomm-circuits",
    "c6-dec2026-qac0-binary3sat",
    "c6-bilevel-autoresearch-protocol",
)


# ---------------------------------------------------------------------------
# Pure Reusable Helper Functions
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    """Parse a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_yaml(path: Path) -> Any:
    """Parse a UTF-8 YAML file via safe_load."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_wave_module(wave_num: int) -> ModuleType:
    """Lazily import a Campaign 7 wave Python module by wave number (47..51)."""
    spec = WAVE_SPECS_BY_NUM[wave_num]
    return importlib.import_module(spec["module"])


def load_script_module(rel_path: str, module_name: Optional[str] = None) -> ModuleType:
    """Load a script under REPO_ROOT without mutating sys.path globally."""
    path = REPO_ROOT / rel_path
    assert path.exists(), f"Expected script not found: {path}"
    name = module_name or f"_c7_e2e_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"Failed to load spec: {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_agent_gate() -> ModuleType:
    """Lazily load scripts/agent_gate.py."""
    return load_script_module("scripts/agent_gate.py", "_c7_e2e_agent_gate")


def find_lake_cmd() -> str:
    """Locate the elan lake binary, falling back to PATH."""
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.exists():
        return str(elan_lake)
    return "lake"


def elan_env() -> Dict[str, str]:
    """Return environment dict with $HOME/.elan/bin prepended to PATH."""
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    existing = env.get("PATH", "")
    env["PATH"] = f"{elan_bin}:{existing}" if existing else elan_bin
    return env


def collect_ast_top_level_imports(py_path: Path) -> Set[str]:
    """Return top-level module names imported anywhere in a Python file's AST."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    roots: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def find_nonfinite_numbers(obj: Any, path: str = "$") -> List[str]:
    """Recursively locate any NaN or Inf float values in nested JSON structures."""
    bad: List[str] = []
    if isinstance(obj, bool):
        return bad
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(find_nonfinite_numbers(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            bad.extend(find_nonfinite_numbers(item, f"{path}[{idx}]"))
    return bad


def find_placeholder_strings(obj: Any, path: str = "$") -> List[str]:
    """Recursively locate TODO/TBD/placeholder text inside JSON values."""
    bad: List[str] = []
    if isinstance(obj, str):
        if PLACEHOLDER_RE.search(obj):
            bad.append(f"{path}={obj[:120]!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(find_placeholder_strings(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            bad.extend(find_placeholder_strings(item, f"{path}[{idx}]"))
    return bad


def strip_volatile_timing(obj: Any) -> Any:
    """Return a deep copy of a JSON-like structure with volatile timing keys removed."""
    if isinstance(obj, dict):
        return {
            k: strip_volatile_timing(v)
            for k, v in obj.items()
            if k not in VOLATILE_TIMING_KEYS
        }
    if isinstance(obj, list):
        return [strip_volatile_timing(item) for item in obj]
    return copy.deepcopy(obj)


def flatten_metric_keys(obj: Any) -> List[str]:
    """Collect all nested dict keys from a metrics payload as lowercase strings."""
    keys: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k).lower())
            keys.extend(flatten_metric_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(flatten_metric_keys(item))
    return keys


def wave_text_corpus(wave_data: Dict[str, Any]) -> str:
    """Build a lowercase opaque-box text corpus from a wave JSON's hypotheses."""
    parts: List[str] = [str(wave_data.get("frontier_id", ""))]
    for rec in wave_data.get("hypotheses", []):
        for field in ("title", "hypothesis", "oracle", "outcome_summary"):
            parts.append(str(rec.get(field, "")))
        parts.extend(flatten_metric_keys(rec.get("metrics", {})))
    return "\n".join(parts).lower()


# ---------------------------------------------------------------------------
# Lean 4 Parsing & Audit Helpers
# ---------------------------------------------------------------------------

_LEAN_DECL_RE = re.compile(
    r"^[ \t]*(?:@\[[^\]]*\][ \t]+)*"
    r"((?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)[ \t]+)*)"
    r"(def|abbrev|structure|inductive|theorem|lemma|class|opaque)[ \t]+"
    r"([A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)",
    re.MULTILINE,
)

# Exact regex matching baseline wave38:_extract_all_top_symbols (raw text, incl. private)
_WAVE38_ALL_SYMBOL_RE = re.compile(
    r"^\s*(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|inductive|class|axiom)\s+"
    r"([A-Za-z_][A-Za-z0-9_']*)",
    re.MULTILINE,
)

_LEAN_ALL_SYMBOL_RE = re.compile(
    r"^[ \t]*(?:@\[[^\]]*\][ \t]+)*"
    r"(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)[ \t]+)*"
    r"(?:def|abbrev|structure|inductive|theorem|lemma|class|opaque|axiom)[ \t]+"
    r"([A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)",
    re.MULTILINE,
)

_LEAN_TOP_DECL_BOUNDARY_RE = re.compile(
    r"^[ \t]*(?:@\[[^\]]*\][ \t]+)*"
    r"(?:(?:private|protected|noncomputable|partial|unsafe|scoped|local)[ \t]+)*"
    r"(?:def|abbrev|structure|inductive|theorem|lemma|class|opaque|instance|axiom|end|namespace)\b",
    re.MULTILINE,
)

_LEAN_AXIOM_DEP_RE = re.compile(r"'([^']+)' depends on axioms: \[([^\]]*)\]")
_LEAN_AXIOM_NONE_RE = re.compile(r"'([^']+)' does not depend on any axioms")


def extract_lean_public_declarations(
    lean_source: str,
) -> List[Tuple[str, str]]:
    """Return [(kind, name), ...] for all non-private top-level Lean declarations."""
    gate = load_agent_gate()
    cleaned = gate.strip_lean_comments(lean_source)
    decls: List[Tuple[str, str]] = []
    for m in _LEAN_DECL_RE.finditer(cleaned):
        modifiers, kind, name = m.group(1), m.group(2), m.group(3)
        if re.search(r"\bprivate\b", modifiers):
            continue
        decls.append((kind, name))
    return decls


def extract_lean_public_symbols(lean_source: str) -> Set[str]:
    """Return set of all non-private top-level Lean declaration names (comment-stripped, dotted-aware)."""
    return {name for _, name in extract_lean_public_declarations(lean_source)}


def extract_lean_public_theorems(lean_source: str) -> List[str]:
    """Return all non-private theorem/lemma names declared in a Lean file."""
    return [
        name
        for kind, name in extract_lean_public_declarations(lean_source)
        if kind in {"theorem", "lemma"}
    ]


def extract_lean_wave38_all_symbols(lean_source: str) -> Set[str]:
    """Extract all top-level Lean symbol names (incl. private) using wave38's regex."""
    return set(_WAVE38_ALL_SYMBOL_RE.findall(lean_source))


def extract_lean_all_symbols_comment_stripped(lean_source: str) -> Set[str]:
    """Extract all top-level Lean symbols (incl. private, @[...] attributes, opaque, dotted)
    after stripping Lean comments."""
    gate = load_agent_gate()
    cleaned = gate.strip_lean_comments(lean_source)
    return set(_LEAN_ALL_SYMBOL_RE.findall(cleaned))


_LEAN_CHAR_LITERAL_RE = re.compile(
    r"'(?:\\(?:u[0-9A-Fa-f]{4}|x[0-9A-Fa-f]{2}|.)|[^'\\\n\r])'"
)
_FALSE_ARROW_AT_RE = re.compile(r"False\s*(?:→|->)")
_VACUOUS_PRECEDER_RE = re.compile(r"(?:[:→,]|->)\s*$")


def _lean_char_literal_end(text: str, i: int) -> Optional[int]:
    """If a Lean character literal starts at index `i` (and is not a prime
    suffix on an identifier), return the index immediately past its closing
    quote; otherwise return None."""
    if text[i] != "'":
        return None
    if i > 0 and (text[i - 1].isalnum() or text[i - 1] in "_'"):
        return None
    m = _LEAN_CHAR_LITERAL_RE.match(text, i)
    return m.end() if m is not None else None


def _split_lean_theorem_signature(body: str) -> str:
    """Return the portion of a theorem body before the first depth-0 `:=`,
    `where` keyword, or standalone equation-compiler arm `|` (excluding `||`,
    `|||`, `|>`, and `<|`), respecting string and Lean character literals."""
    depth = 0
    in_str = False
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        char_end = _lean_char_literal_end(body, i)
        if char_end is not None:
            i = char_end
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch in "([{":
            depth += 1
            i += 1
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            if body[i : i + 2] == ":=":
                return body[:i]
            if (
                body[i : i + 5] == "where"
                and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] in "_'"))
                and (i + 5 == n or not (body[i + 5].isalnum() or body[i + 5] in "_'"))
            ):
                return body[:i]
            if (
                ch == "|"
                and body[i : i + 2] not in ("||", "|>")
                and (i == 0 or body[i - 1] in " \t\n\r")
            ):
                return body[:i]
        i += 1
    return body


def has_vacuous_false_arrow(sig: str) -> bool:
    """Return True iff `sig` contains a standalone depth-0 `False →` / `False ->`
    antecedent immediately preceded by `:`, `→`, `->`, or `,`, respecting
    string literals and Lean character literals."""
    depth = 0
    in_str = False
    i = 0
    n = len(sig)
    while i < n:
        ch = sig[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        char_end = _lean_char_literal_end(sig, i)
        if char_end is not None:
            i = char_end
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch in "([{":
            depth += 1
            i += 1
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and sig.startswith("False", i):
            prev_ok = i == 0 or not (sig[i - 1].isalnum() or sig[i - 1] in "_'")
            next_idx = i + 5
            next_ok = next_idx == n or not (
                sig[next_idx].isalnum() or sig[next_idx] in "_'"
            )
            if (
                prev_ok
                and next_ok
                and _FALSE_ARROW_AT_RE.match(sig, i) is not None
                and _VACUOUS_PRECEDER_RE.search(sig[:i]) is not None
            ):
                return True
        i += 1
    return False


def extract_lean_theorem_headers(lean_source: str) -> List[Tuple[str, str]]:
    """Extract (theorem_name, signature_before_proof) pairs from comment-stripped Lean."""
    gate = load_agent_gate()
    cleaned = gate.strip_lean_comments(lean_source)
    headers: List[Tuple[str, str]] = []
    decl_pat = re.compile(
        r"^[ \t]*(?:@\[[^\]]*\][ \t]+)*"
        r"(?:(?:private|protected|noncomputable|scoped|local)[ \t]+)*"
        r"(?:theorem|lemma)[ \t]+"
        r"([A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)",
        re.MULTILINE,
    )
    for m in decl_pat.finditer(cleaned):
        name = m.group(1)
        start = m.end()
        next_decl = _LEAN_TOP_DECL_BOUNDARY_RE.search(cleaned, pos=start)
        end = next_decl.start() if next_decl is not None else len(cleaned)
        body = cleaned[start:end]
        sig = _split_lean_theorem_signature(body)
        headers.append((name, sig))
    return headers


def parse_lean_audit_output(output: str) -> Dict[str, Set[str]]:
    """Parse Lean `#print axioms` output into {theorem_name: set_of_axioms}."""
    axioms_by_thm: Dict[str, Set[str]] = {}
    for line in output.splitlines():
        m_dep = _LEAN_AXIOM_DEP_RE.search(line)
        if m_dep:
            thm = m_dep.group(1)
            raw_list = m_dep.group(2).strip()
            axioms = {a.strip() for a in raw_list.split(",") if a.strip()}
            axioms_by_thm[thm] = axioms
            continue
        m_none = _LEAN_AXIOM_NONE_RE.search(line)
        if m_none:
            axioms_by_thm[m_none.group(1)] = set()
    return axioms_by_thm


def run_live_lean_audit() -> Tuple[int, str, Dict[str, Set[str]], List[str]]:
    """Run read-only `lake env lean -DautoImplicit=false -DrelaxedAutoImplicit=false PnpLab/Audit.lean`."""
    cmd = [
        find_lake_cmd(),
        "env",
        "lean",
        "-DautoImplicit=false",
        "-DrelaxedAutoImplicit=false",
        "PnpLab/Audit.lean",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(LEAN_DIR),
        env=elan_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    axioms_map = parse_lean_audit_output(combined)
    warnings = [
        line
        for line in combined.splitlines()
        if re.search(r"\bwarning:", line)
    ]
    return proc.returncode, combined, axioms_map, warnings


# ---------------------------------------------------------------------------
# Wiki Frontmatter & HTML / Node.js Helpers
# ---------------------------------------------------------------------------


def parse_markdown_frontmatter(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Parse leading YAML frontmatter delimited by `---` lines."""
    if not text.startswith("---\n"):
        return None, text
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        return None, text
    fm = yaml.safe_load(parts[0][4:])
    if not isinstance(fm, dict):
        return None, text
    return fm, parts[1]


def extract_inline_scripts(html_text: str) -> List[str]:
    """Return bodies of all non-empty inline `<script>` tags (excluding `src=` tags)."""
    scripts: List[str] = []
    for attrs, body in re.findall(
        r"<script([^>]*)>([\s\S]*?)</script>", html_text, flags=re.IGNORECASE
    ):
        if re.search(r"\bsrc\s*=", attrs, flags=re.IGNORECASE):
            continue
        if body.strip():
            scripts.append(body)
    return scripts


def check_html_js_syntax(html_path: Path) -> Tuple[bool, str]:
    """Run `node --check` on every inline `<script>` in an HTML file."""
    html_text = html_path.read_text(encoding="utf-8")
    scripts = extract_inline_scripts(html_text)
    if not scripts:
        return False, f"No inline <script> found in {html_path}"
    for idx, js_body in enumerate(scripts):
        proc = subprocess.run(
            ["node", "--check"],
            input=js_body,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            return False, f"{html_path} inline script #{idx} failed node --check: {err}"
    return True, "ok"


_NODE_VM_HARNESS = r"""
const vm = require("vm");
const fs = require("fs");

const htmlPath = process.argv[1];
const html = fs.readFileSync(htmlPath, "utf8");
const scriptRe = /<script([^>]*)>([\s\S]*?)<\/script>/gi;
let inlineJs = null;
let m;
while ((m = scriptRe.exec(html)) !== null) {
  if (/\bsrc\s*=/i.test(m[1])) continue;
  if (m[2].trim().length > 0) {
    inlineJs = m[2];
    break;
  }
}
if (!inlineJs) {
  throw new Error("Missing inline <script> in " + htmlPath);
}

const elems = {};
const makeEl = (id) => ({
  id,
  value: id === "search-input" ? "" : "all",
  innerHTML: "",
  textContent: "",
  style: {},
  dataset: {},
  children: [],
  classList: {
    toggle() {},
    add() {},
    remove() {},
    contains() { return false; },
  },
  addEventListener() {},
  removeEventListener() {},
  querySelector() { return null; },
  querySelectorAll() { return []; },
  appendChild() {},
  setAttribute() {},
  getAttribute() { return null; },
  focus() {},
  select() {},
  createSVGPoint: () => ({
    x: 0,
    y: 0,
    matrixTransform: () => ({ x: 0, y: 0 }),
  }),
  getScreenCTM: () => ({ inverse: () => ({}) }),
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 1120, height: 760 }),
});

const sandbox = {
  console: { log() {}, warn() {}, error() {} },
  Math,
  Set,
  Map,
  Array,
  Object,
  String,
  Number,
  Boolean,
  JSON,
  RegExp,
  Date,
  isFinite,
  isNaN,
  parseFloat,
  parseInt,
  encodeURIComponent,
  decodeURIComponent,
  setTimeout: () => 0,
  clearTimeout: () => {},
  navigator: { clipboard: { writeText: () => Promise.resolve() } },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  window: {
    addEventListener() {},
    removeEventListener() {},
    innerWidth: 1440,
    innerHeight: 900,
  },
  document: {
    documentElement: {},
    body: makeEl("body"),
    getElementById: (id) => (elems[id] ||= makeEl(id)),
    querySelector: () => makeEl("qs"),
    querySelectorAll: () => [],
    createElement: (tag) => makeEl(tag),
    createElementNS: (_ns, tag) => makeEl(tag),
    addEventListener() {},
  },
};

const instrumented =
  inlineJs +
  "\n;globalThis.__EXPORT = {" +
  " W: typeof W !== 'undefined' ? W : 1120," +
  " H: typeof H !== 'undefined' ? H : 760," +
  " INITIAL_NODES: typeof INITIAL_NODES !== 'undefined' ? INITIAL_NODES : []," +
  " INITIAL_EDGES: typeof INITIAL_EDGES !== 'undefined' ? INITIAL_EDGES : []," +
  " nodes: typeof nodes !== 'undefined' ? nodes : []," +
  " edges: typeof edges !== 'undefined' ? edges : []," +
  " focusNode: typeof focusNode === 'function' ? focusNode : null," +
  " focusEdge: typeof focusEdge === 'function' ? focusEdge : null," +
  " renderAll: typeof renderAll === 'function' ? renderAll : null" +
  "};";

vm.runInNewContext(instrumented, sandbox, { filename: htmlPath, timeout: 15000 });
const exp = sandbox.__EXPORT;

if (typeof exp.renderAll === "function") {
  exp.renderAll();
}

const svgHtml = (elems["graph-svg"] && elems["graph-svg"].innerHTML) || "";
const svgHasNaN = svgHtml.includes("NaN");
const svgHasUndefined = svgHtml.includes("undefined");

const badCoords = [];
let maxX = -Infinity;
let maxY = -Infinity;
for (const n of exp.nodes) {
  const x = Number(n.x);
  const y = Number(n.y);
  if (!Number.isFinite(x) || !Number.isFinite(y) || x <= 1 || x > exp.W || y <= 1 || y > exp.H) {
    badCoords.push({ id: n.id, x: n.x, y: n.y });
  }
  if (Number.isFinite(x) && x > maxX) maxX = x;
  if (Number.isFinite(y) && y > maxY) maxY = y;
}

const nodeInspectorErrors = [];
if (typeof exp.focusNode === "function") {
  for (const n of exp.nodes) {
    exp.focusNode(n.id);
    const insp = (elems["inspector-content"] && elems["inspector-content"].innerHTML) || "";
    if (insp.includes("NaN") || insp.includes("undefined")) {
      nodeInspectorErrors.push({
        id: n.id,
        hasNaN: insp.includes("NaN"),
        hasUndefined: insp.includes("undefined"),
        snippet: insp.slice(0, 240),
      });
    }
  }
}

const edgeInspectorErrors = [];
if (typeof exp.focusEdge === "function") {
  for (const e of exp.edges) {
    exp.focusEdge(e.id);
    const insp = (elems["inspector-content"] && elems["inspector-content"].innerHTML) || "";
    if (insp.includes("NaN") || insp.includes("undefined")) {
      edgeInspectorErrors.push({
        id: e.id,
        hasNaN: insp.includes("NaN"),
        hasUndefined: insp.includes("undefined"),
        snippet: insp.slice(0, 240),
      });
    }
  }
}

const result = {
  W: exp.W,
  H: exp.H,
  initialNodeCount: exp.INITIAL_NODES.length,
  initialEdgeCount: exp.INITIAL_EDGES.length,
  nodeCount: exp.nodes.length,
  edgeCount: exp.edges.length,
  nodeIds: exp.nodes.map((n) => n.id),
  edgeIds: exp.edges.map((e) => e.id),
  initialNodes: exp.INITIAL_NODES,
  initialEdges: exp.INITIAL_EDGES,
  maxX,
  maxY,
  badCoords,
  svgLength: svgHtml.length,
  svgHasNaN,
  svgHasUndefined,
  hasRenderAll: typeof exp.renderAll === "function",
  hasFocusNode: typeof exp.focusNode === "function",
  hasFocusEdge: typeof exp.focusEdge === "function",
  nodeInspectorErrors,
  edgeInspectorErrors,
};

process.stdout.write(JSON.stringify(result));
"""


def evaluate_html_in_node_vm(html_path: Path) -> Dict[str, Any]:
    """Execute the inline JS of a KG HTML dashboard in Node.js vm.runInNewContext."""
    proc = subprocess.run(
        ["node", "-e", _NODE_VM_HARNESS, str(html_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Node VM evaluation failed for {html_path}:\n"
        f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    )
    return json.loads(proc.stdout)
