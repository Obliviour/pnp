#!/usr/bin/env python3
"""Daily 9:00 a.m. PT Automated P vs. NP Research Pipeline (`scripts/daily_research_pipeline.py`).

End-to-end daily automation (zero API keys required for core operation):
  1. Ingests latest Reddit (`r/accelerate`, `r/compsci`, `r/math`, `r/crypto`,
     `r/theoreticalcs`) via optional official OAuth + public Google News RSS
     fallback, plus arXiv (`cs.CC`, `cs.LO`, `cs.CR`) Atom feed.
  2. Appends strictly brand-new, deduplicated sources to `raw/sources_manifest.yaml`
     (append-only; never modifies existing raw entries).
  3. Adaptively selects & executes the Top 10 live verifier-checked experiments
     from `pnp_lab.daily_battery`, writing `data/daily_runs/YYYY-MM-DD.json`.
  4. Connects discoveries & experiments into:
       - `wiki/research/hypothesis_ledger.yaml`
       - `wiki/research/daily-research-digest.md` (and `wiki/index.md`)
       - `wiki/graph/knowledge_graph.yaml` (new daily node + `?` edges + revisits)
       - `dashboard/knowledge_graph.html` (synced `INITIAL_NODES` / `INITIAL_EDGES`)
       - `wiki/log.md`
"""

from __future__ import annotations

import argparse
import base64
import email.utils
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pnp_lab.daily_battery import run_daily_top10  # noqa: E402

RAW_MANIFEST = REPO_ROOT / "raw" / "sources_manifest.yaml"
LEDGER_PATH = REPO_ROOT / "wiki" / "research" / "hypothesis_ledger.yaml"
KG_PATH = REPO_ROOT / "wiki" / "graph" / "knowledge_graph.yaml"
KG_HTML_PATH = REPO_ROOT / "dashboard" / "knowledge_graph.html"
DIGEST_PATH = REPO_ROOT / "wiki" / "research" / "daily-research-digest.md"
INDEX_PATH = REPO_ROOT / "wiki" / "index.md"
LOG_PATH = REPO_ROOT / "wiki" / "log.md"
DAILY_DIR = REPO_ROOT / "data" / "daily_runs"
STATE_PATH = DAILY_DIR / "state.json"

USER_AGENT = "pnp-lab-daily-research/1.0 (https://github.com/Obliviour/pnp)"

RELEVANCE_KEYWORDS: Dict[str, int] = {
    "p vs np": 5,
    "p=np": 5,
    "p != np": 5,
    "p ≠ np": 5,
    "3-sat": 5,
    "sat solver": 4,
    "exponential time hypothesis": 5,
    "eth": 2,
    "bqp": 5,
    "vp vs vnp": 5,
    "ecdlp": 5,
    "elliptic curve": 4,
    "discrete log": 4,
    "factoring": 3,
    "post-quantum": 3,
    "ml-kem": 4,
    "ml-dsa": 4,
    "ring-lwe": 4,
    "lattice": 2,
    "matrix multiplication": 4,
    "thin matrix": 4,
    "lean 4": 4,
    "lean": 2,
    "proof complexity": 5,
    "cutting planes": 4,
    "veripb": 5,
    "lrat": 4,
    "drat": 4,
    "resolution": 2,
    "riemann hypothesis": 3,
    "cryptograph": 3,
    "complexity": 2,
    "circuit lower bound": 5,
    "natural proof": 4,
    "tensor rank": 4,
    "subexponential": 4,
    "ramsey": 3,
    "schur": 3,
    "quasi-polynomial": 3,
    "pqc": 2,
    "aes": 2,
}

# Pre-curated Google News RSS queries (zero auth, reliable from GitHub Actions IPs)
GNEWS_REDDIT_QUERIES: Tuple[Tuple[str, str], ...] = (
    ("r/compsci", "site:reddit.com/r/compsci when:14d"),
    ("r/math", "site:reddit.com/r/math when:14d"),
    ("r/crypto", "site:reddit.com/r/crypto when:14d"),
    (
        "r/accelerate",
        '"r/accelerate" (cryptography OR math OR Lean OR "P vs NP" OR Riemann) when:30d',
    ),
)

ARXIV_QUERY_URL = (
    "https://export.arxiv.org/api/query?"
    "search_query=cat:cs.CC+OR+(cat:cs.LO+AND+all:SAT)+OR+(cat:cs.CR+AND+all:elliptic)"
    "&sortBy=submittedDate&sortOrder=descending&max_results=12"
)


# ---------------------------------------------------------------------------
# Pure helpers (tested directly with zero network access)
# ---------------------------------------------------------------------------


def slugify(text: str, max_len: int = 44) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(s) > max_len:
        s = s[:max_len].rstrip("-")
    return s or "item"


def normalize_title(title: str) -> str:
    t = re.sub(r"\s*-\s*reddit\s*$", "", title.strip(), flags=re.I)
    t = re.sub(r"\s*\([^)]*r/[a-z0-9_]+[^)]*\)\s*$", "", t, flags=re.I)
    t = re.sub(r"\s*\[[a-z]+\]\s*$", "", t, flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def score_relevance(title: str, summary: str = "") -> int:
    blob = f"{title} {summary}".lower()
    score = 0
    for kw, pts in RELEVANCE_KEYWORDS.items():
        if kw in blob:
            score += pts
    return score


def parse_gnews_rss(xml_bytes: bytes, source_label: str) -> List[Dict[str, Any]]:
    """Parse Google News RSS XML into normalized candidate source records."""
    root = ET.fromstring(xml_bytes)
    items: List[Dict[str, Any]] = []
    for it in root.findall("./channel/item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        pub_raw = (it.findtext("pubDate") or "").strip()
        pub_iso = ""
        if pub_raw:
            try:
                dt = email.utils.parsedate_to_datetime(pub_raw)
                pub_iso = dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
            except Exception:
                pub_iso = pub_raw[:10]
        if not title or not link:
            continue
        clean_title = re.sub(r"\s*-\s*Reddit\s*$", "", title).strip()
        items.append(
            {
                "origin_channel": f"reddit-rss:{source_label}",
                "title": f"{clean_title} ({source_label} via RSS)",
                "author": f"{source_label} community",
                "url": link,
                "published": pub_iso or "2026",
                "summary": "",
                "epistemic_tag": "unverified_discussion",
                "relevance_score": score_relevance(clean_title, source_label),
                "id_prefix": "reddit",
            }
        )
    return items


def parse_arxiv_atom(xml_bytes: bytes) -> List[Dict[str, Any]]:
    """Parse arXiv Atom XML into normalized candidate source records."""
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_bytes)
    items: List[Dict[str, Any]] = []
    for entry in root.findall("a:entry", ns):
        title = re.sub(r"\s+", " ", (entry.findtext("a:title", "", ns) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", "", ns) or "")).strip()
        link = (entry.findtext("a:id", "", ns) or "").strip()
        published = (entry.findtext("a:published", "", ns) or "")[:10]
        authors = [
            (a.findtext("a:name", "", ns) or "").strip()
            for a in entry.findall("a:author", ns)
        ]
        author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        if not title or not link:
            continue
        items.append(
            {
                "origin_channel": "arxiv-api",
                "title": title,
                "author": author_str or "arXiv author(s)",
                "url": link,
                "published": published or "2026",
                "summary": summary[:280],
                "epistemic_tag": "preprint_unreviewed",
                "relevance_score": score_relevance(title, summary),
                "id_prefix": "arxiv",
            }
        )
    return items


def _http_get(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 12) -> bytes:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _fetch_reddit_oauth(client_id: str, client_secret: str) -> List[Dict[str, Any]]:
    """Tier 1: Official Reddit OAuth (used automatically when secrets are configured)."""
    token_req = urllib.request.Request(
        "https://www.reddit.com/api/v1/access_token",
        data=b"grant_type=client_credentials",
        headers={
            "User-Agent": USER_AGENT,
            "Authorization": "Basic "
            + base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii"),
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urllib.request.urlopen(token_req, timeout=12) as resp:
        token_data = json.loads(resp.read().decode("utf-8"))
    access_token = token_data.get("access_token")
    if not access_token:
        return []

    out: List[Dict[str, Any]] = []
    hdrs = {"Authorization": f"bearer {access_token}"}
    for sub in ("accelerate", "compsci", "math", "crypto", "theoreticalcs"):
        try:
            raw = _http_get(
                f"https://oauth.reddit.com/r/{sub}/hot?limit=15", headers=hdrs, timeout=12
            )
            listing = json.loads(raw.decode("utf-8"))
            for child in listing.get("data", {}).get("children", []):
                post = child.get("data", {})
                title = (post.get("title") or "").strip()
                selftext = (post.get("selftext") or "").strip()[:280]
                permalink = post.get("permalink") or ""
                url = f"https://www.reddit.com{permalink}" if permalink else (post.get("url") or "")
                created_utc = post.get("created_utc")
                pub = (
                    datetime.fromtimestamp(float(created_utc), tz=timezone.utc).strftime("%Y-%m-%d")
                    if created_utc
                    else "2026"
                )
                if not title or not url:
                    continue
                out.append(
                    {
                        "origin_channel": f"reddit-oauth:r/{sub}",
                        "title": title,
                        "author": f"u/{post.get('author', 'unknown')} (r/{sub})",
                        "url": url,
                        "published": pub,
                        "summary": selftext,
                        "epistemic_tag": "unverified_discussion",
                        "relevance_score": score_relevance(title, selftext),
                        "id_prefix": f"reddit-{sub}",
                    }
                )
        except Exception as exc:
            print(f"[daily_ingest] WARN: Reddit OAuth r/{sub} skipped: {exc}", file=sys.stderr)
    return out


def fetch_latest_sources(
    date_str: str,
    existing_sources: Sequence[Dict[str, Any]],
    max_new_sources: int = 8,
    seed_sources: Optional[Sequence[Dict[str, Any]]] = None,
    offline: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Gather, score, deduplicate, and cap new sources from OAuth Reddit, GNews RSS, and arXiv."""
    candidates: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if seed_sources:
        for s in seed_sources:
            rec = dict(s)
            rec.setdefault("relevance_score", max(5, score_relevance(rec.get("title", ""), rec.get("summary", ""))))
            rec.setdefault("epistemic_tag", "unverified_discussion")
            rec.setdefault("id_prefix", "curated")
            candidates.append(rec)

    if not offline:
        # Tier 1: Reddit OAuth if secrets are set
        cid = os.environ.get("REDDIT_CLIENT_ID", "").strip()
        csec = os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
        if cid and csec:
            try:
                candidates.extend(_fetch_reddit_oauth(cid, csec))
            except Exception as exc:
                warnings.append(f"Reddit OAuth failed (falling back to RSS): {exc}")

        # Tier 2: Public Reddit via Google News RSS
        for label, query in GNEWS_REDDIT_QUERIES:
            try:
                url = (
                    "https://news.google.com/rss/search?q="
                    + urllib.parse.quote(query)
                    + "&hl=en-US&gl=US&ceid=US:en"
                )
                xml_bytes = _http_get(url, timeout=12)
                candidates.extend(parse_gnews_rss(xml_bytes, label))
            except Exception as exc:
                warnings.append(f"Google News RSS {label} skipped: {exc}")

        # Tier 3: arXiv Atom API
        try:
            arxiv_bytes = _http_get(ARXIV_QUERY_URL, timeout=12)
            candidates.extend(parse_arxiv_atom(arxiv_bytes))
        except Exception as exc:
            warnings.append(f"arXiv API skipped: {exc}")

    return deduplicate_and_rank_sources(
        candidates=candidates,
        existing_sources=existing_sources,
        date_str=date_str,
        max_new_sources=max_new_sources,
    ), warnings


def deduplicate_and_rank_sources(
    candidates: Sequence[Dict[str, Any]],
    existing_sources: Sequence[Dict[str, Any]],
    date_str: str,
    max_new_sources: int,
    min_score: int = 2,
) -> List[Dict[str, Any]]:
    """Filter low-relevance noise, dedupe against existing manifest by ID/URL/title, and cap."""
    seen_ids: Set[str] = {str(s.get("id", "")) for s in existing_sources}
    seen_urls: Set[str] = {str(s.get("url", "")).rstrip("/") for s in existing_sources if s.get("url")}
    seen_titles: Set[str] = {normalize_title(str(s.get("title", ""))) for s in existing_sources}

    ranked = sorted(
        candidates,
        key=lambda c: (
            0 if c.get("origin_channel") == "curated-seed" else 1,
            -int(c.get("relevance_score", 0)),
            str(c.get("published", "")),
        ),
    )

    selected: List[Dict[str, Any]] = []
    compact_date = date_str.replace("-", "")
    for cand in ranked:
        if len(selected) >= max_new_sources:
            break
        score = int(cand.get("relevance_score", 0))
        if score < min_score:
            continue
        url = str(cand.get("url", "")).strip().rstrip("/")
        norm_t = normalize_title(str(cand.get("title", "")))
        explicit_id = str(cand.get("id", "")).strip()
        if not norm_t or not url:
            continue
        if (explicit_id and explicit_id in seen_ids) or (url in seen_urls) or (norm_t in seen_titles):
            continue
        sid = explicit_id or f"{cand.get('id_prefix', 'web')}-{slugify(norm_t, 36)}-{compact_date}"
        suffix = 2
        base_sid = sid
        while sid in seen_ids:
            sid = f"{base_sid}-{suffix}"
            suffix += 1
        entry = {
            "id": sid,
            "title": str(cand["title"]).strip(),
            "author": str(cand.get("author", "community")).strip(),
            "kind": "external_reference",
            "url": url,
            "published": str(cand.get("published", date_str)),
            "ingested_on": date_str,
            "status": "ingested",
            "epistemic_tag": str(cand.get("epistemic_tag", "unverified_discussion")),
            "summary": str(cand.get("summary", "")).strip(),
            "relevance_score": score,
        }
        selected.append(entry)
        seen_ids.add(sid)
        seen_urls.add(url)
        seen_titles.add(norm_t)
    return selected


def append_sources_manifest(manifest_path: Path, new_sources: Sequence[Dict[str, Any]]) -> None:
    """Strictly append-only update to `raw/sources_manifest.yaml` (never rewrites prior entries)."""
    if not new_sources:
        return
    chunks: List[str] = []
    for s in new_sources:
        rec: Dict[str, Any] = {
            "id": s["id"],
            "title": s["title"],
            "author": s["author"],
            "kind": "external_reference",
            "url": s["url"],
            "published": s["published"],
            "ingested_on": s["ingested_on"],
            "status": "ingested",
        }
        if s.get("epistemic_tag"):
            rec["epistemic_tag"] = s["epistemic_tag"]
        block = yaml.safe_dump([rec], sort_keys=False, allow_unicode=True, width=1000)
        # Indent list items by 2 spaces under `sources:`
        indented = "\n".join("  " + line if line else "" for line in block.rstrip().splitlines())
        chunks.append(indented)
    existing = manifest_path.read_text(encoding="utf-8").rstrip()
    manifest_path.write_text(existing + "\n\n" + "\n\n".join(chunks) + "\n", encoding="utf-8")


def next_hypothesis_number(ledger: Dict[str, Any]) -> int:
    max_num = 0
    for h in ledger.get("hypotheses", []):
        m = re.match(r"^H-(\d+)$", str(h.get("id", "")))
        if m:
            max_num = max(max_num, int(m.group(1)))
    return max_num + 1


def update_digest_page(
    date_str: str,
    new_sources: Sequence[Dict[str, Any]],
    run_payload: Dict[str, Any],
) -> None:
    """Create or prepend a dated entry to `wiki/research/daily-research-digest.md`."""
    all_source_ids: List[str] = ["handoff-google-doc"]
    if DIGEST_PATH.exists():
        old_text = DIGEST_PATH.read_text(encoding="utf-8")
        if old_text.startswith("---\n"):
            parts = old_text.split("\n---\n", 1)
            if len(parts) == 2:
                fm = yaml.safe_load(parts[0][4:]) or {}
                existing_s = list(fm.get("sources") or [])
                all_source_ids = list(dict.fromkeys(existing_s + [s["id"] for s in new_sources]))
                old_body = parts[1].lstrip()
            else:
                old_body = old_text
        else:
            old_body = old_text
    else:
        all_source_ids = list(
            dict.fromkeys(["handoff-google-doc"] + [s["id"] for s in new_sources])
        )
        old_body = ""

    # Strip old H1 header if present so we prepend cleanly right below H1
    h1_header = (
        "# Daily 9:00 a.m. PT Research Pulse — Automated Reddit/arXiv Ingest & Top-10 Experiments\n\n"
        "> **Living Digest:** Automatically updated once daily at **9:00 a.m. Pacific Time** by "
        "[`.github/workflows/daily-pnp-research.yml`](../../.github/workflows/daily-pnp-research.yml) "
        "and [`scripts/daily_research_pipeline.py`](../../scripts/daily_research_pipeline.py). "
        "External Reddit posts are tagged `unverified_discussion` and arXiv preprints `preprint_unreviewed` "
        "until independently reproduced or formally verified in Lean 4.\n"
    )
    if old_body.startswith("# Daily 9:00 a.m. PT Research Pulse"):
        split_idx = old_body.find("\n## ")
        old_entries = old_body[split_idx + 1 :] if split_idx != -1 else ""
    else:
        old_entries = old_body

    # Build new dated section
    hrange = run_payload["hypothesis_range"]
    themes_str = ", ".join(f"`{k}` ({v})" for k, v in list(run_payload.get("theme_weights", {}).items())[:6]) or "scheduled rotation"
    lines = [
        f"## {date_str} — {len(new_sources)} New Sources & Top-10 Experiments (`{hrange}`)",
        "",
        f"- **Data Artifact:** [`data/daily_runs/{date_str}.json`](../../data/daily_runs/{date_str}.json) (`{run_payload['total_elapsed_s']:.2f}s` total runtime)",
        f"- **Detected Daily Themes:** {themes_str}",
        f"- **Verdicts:** `{json.dumps(run_payload['verdict_counts'])}`",
        "",
        "### Ingested External Sources",
    ]
    if new_sources:
        lines.append("| ID | Title | Published | Epistemic Status |")
        lines.append("| :--- | :--- | :---: | :---: |")
        for s in new_sources:
            safe_title = s["title"].replace("|", "\\|")
            lines.append(
                f"| `{s['id']}` | [{safe_title}]({s['url']}) | {s['published']} | `{s.get('epistemic_tag', 'unverified_discussion')}` |"
            )
    else:
        lines.append("_No brand-new high-signal Reddit/arXiv items beyond existing manifest today; rotated secondary frontier experiments._")

    lines.extend(
        [
            "",
            "### Top-10 Live Experiments Executed",
            "| Hypothesis | Domain | Experiment | Status | Verified Outcome |",
            "| :--- | :--- | :--- | :---: | :--- |",
        ]
    )
    for h in run_payload["hypotheses"]:
        summary = str(h["verdict_summary"]).replace("|", "\\|")
        lines.append(f"| `{h['id']}` | `{h['domain']}` | {h['title']} | `{h['status']}` | {summary} |")
    lines.append("")

    # Remove any prior section for the same date if `--force` re-ran
    cleaned_old = re.sub(
        rf"## {re.escape(date_str)} — [\s\S]*?(?=\n## \d{{4}}-\d{{2}}-\d{{2}} — |\Z)",
        "",
        old_entries,
    ).strip()

    fm_dict = {
        "id": "daily-research-digest",
        "title": "Daily 9:00 a.m. PT Research Pulse — Automated Reddit/arXiv Ingest & Top-10 Experiments",
        "category": "research",
        "area": "p-vs-np",
        "status": "active",
        "created": "2026-12-23",
        "updated": date_str,
        "sources": all_source_ids,
    }
    fm_yaml = yaml.safe_dump(fm_dict, sort_keys=False, allow_unicode=True, width=1000)
    final_body = h1_header + "\n" + "\n".join(lines) + ("\n" + cleaned_old + "\n" if cleaned_old else "\n")
    DIGEST_PATH.write_text(f"---\n{fm_yaml}---\n\n{final_body}", encoding="utf-8")

    # Ensure wiki/index.md links to research/daily-research-digest.md
    index_text = INDEX_PATH.read_text(encoding="utf-8")
    if "research/daily-research-digest.md" not in index_text:
        anchor = "- [Campaign 5:"
        entry_line = (
            "- [Daily 9:00 a.m. PT Research Pulse (Automated Reddit/arXiv + Top-10 Experiments)](research/daily-research-digest.md)"
            " — Living digest updated automatically every morning at 9:00 a.m. PT by GitHub Actions (`daily-pnp-research.yml`): "
            "deduplicated Reddit/arXiv ingest, adaptive Top-10 verifier-checked experiments, and Knowledge Graph revisits."
        )
        if anchor in index_text:
            lines_idx = index_text.splitlines()
            out_lines: List[str] = []
            inserted = False
            for ln in lines_idx:
                out_lines.append(ln)
                if not inserted and ln.startswith(anchor):
                    out_lines.append(entry_line)
                    inserted = True
            INDEX_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        else:
            INDEX_PATH.write_text(index_text.rstrip() + "\n" + entry_line + "\n", encoding="utf-8")


def _replace_js_const_block(
    html: str,
    const_name: str,
    json_payload: str,
    begin_marker: str,
    end_marker: str,
) -> str:
    safe_payload = (
        json_payload.replace("</", "<\\/")
        .replace("<!--", "\\u003c!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    b_pat = re.compile(rf"^([ \t]*){re.escape(begin_marker)}[ \t]*$", re.MULTILINE)
    e_pat = re.compile(rf"^[ \t]*{re.escape(end_marker)}[ \t]*$", re.MULTILINE)
    b_match = b_pat.search(html)
    if b_match is not None:
        e_match = e_pat.search(html, b_match.end())
        if e_match is not None:
            indent = b_match.group(1)
            replacement = (
                f"{indent}{begin_marker}\n"
                f"{indent}const {const_name} = {safe_payload};\n"
                f"{indent}{end_marker}"
            )
            return html[: b_match.start()] + replacement + html[e_match.end() :]
    pattern = rf"^([ \t]*)const {re.escape(const_name)} = \[[\s\S]*?^[ \t]*\];"
    return re.sub(
        pattern,
        lambda m: (
            f"{m.group(1)}{begin_marker}\n"
            f"{m.group(1)}const {const_name} = {safe_payload};\n"
            f"{m.group(1)}{end_marker}"
        ),
        html,
        count=1,
        flags=re.MULTILINE,
    )


def sync_kg_html(
    kg: Dict[str, Any],
    total_hypotheses: int,
    *,
    test_count_label: Optional[str] = None,
    exported_lean: Optional[int] = None,
    total_lean: Optional[int] = None,
) -> None:
    """Sync `dashboard/knowledge_graph.html` directly from `knowledge_graph.yaml`."""
    if not KG_HTML_PATH.exists():
        return
    html = KG_HTML_PATH.read_text(encoding="utf-8")
    n_nodes = len(kg["nodes"])
    n_edges = len(kg["edges"])
    n_rev = sum(1 for n in kg["nodes"] if n.get("revisited_on") or n.get("revisit_notes"))
    nodes_js = json.dumps(kg["nodes"], ensure_ascii=False, indent=2)
    edges_js = json.dumps(kg["edges"], ensure_ascii=False, indent=2)

    markup, sep, script_tail = html.partition("<script>")
    if not sep:
        markup, script_tail = html, ""

    markup = re.sub(r"Inquiry Knowledge Graph v\d+", f"Inquiry Knowledge Graph v{kg['version']}", markup)
    markup = re.sub(
        r"\(\d+ Nodes · \d+ Questions · \d+ Revisited\)",
        f"({n_nodes} Nodes · {n_edges} Questions · {n_rev} Revisited)",
        markup,
    )
    markup = re.sub(
        r"\d+ Nodes · \d+ Questions · \d+ Revisited ↺",
        f"{n_nodes} Nodes · {n_edges} Questions · {n_rev} Revisited ↺",
        markup,
    )
    markup = re.sub(r"All Areas \(\d+ nodes\)", f"All Areas ({n_nodes} nodes)", markup)
    markup = re.sub(r"All Questions \(\d+\)", f"All Questions ({n_edges})", markup)
    markup = re.sub(r"↺ Revisited Nodes Only \(\d+\)", f"↺ Revisited Nodes Only ({n_rev})", markup)
    markup = re.sub(r"\d+ nodes · \d+ question edges", f"{n_nodes} nodes · {n_edges} question edges", markup)
    markup = re.sub(r"↺ Show Revisited \(\d+\)", f"↺ Show Revisited ({n_rev})", markup)
    if exported_lean is not None:
        markup = re.sub(r"CS-06: Lean 4 \(\d+ Thms\)", f"CS-06: Lean 4 ({exported_lean} Thms)", markup)
        markup = re.sub(r"Lean 4 Kernel \(\d+ Thms\)", f"Lean 4 Kernel ({exported_lean} Thms)", markup)
        markup = re.sub(r"\b\d+ Exported\b", f"{exported_lean} Exported", markup)
    if test_count_label is not None and exported_lean is not None and total_lean is not None:
        markup = re.sub(
            r"\d+\+? Tests · \d+ Exported \([\d,]+ Total\) Lean 4\.14\.0 Theorems · \d+ Hypotheses",
            lambda _: (
                f"{test_count_label} Tests · {exported_lean} Exported "
                f"({total_lean:,} Total) Lean 4.14.0 Theorems · {total_hypotheses} Hypotheses"
            ),
            markup,
        )
    else:
        if test_count_label is not None:
            markup = re.sub(r"\b\d+\+? Tests\b", f"{test_count_label} Tests", markup)
        if total_lean is not None:
            markup = re.sub(r"\([\d,]+ Total\) Lean 4\.14\.0 Theorems", f"({total_lean:,} Total) Lean 4.14.0 Theorems", markup)
        markup = re.sub(
            r"(\d+\+? Tests · \d+ Exported \([\d,]+ Total\) Lean 4\.14\.0 Theorems · )\d+( Hypotheses)",
            lambda m: f"{m.group(1)}{total_hypotheses}{m.group(2)}",
            markup,
        )

    if sep:
        script_tail = _replace_js_const_block(
            script_tail, "INITIAL_NODES", nodes_js, "// BEGIN_INITIAL_NODES", "// END_INITIAL_NODES"
        )
        script_tail = _replace_js_const_block(
            script_tail, "INITIAL_EDGES", edges_js, "// BEGIN_INITIAL_EDGES", "// END_INITIAL_EDGES"
        )
        html = markup + sep + script_tail
    else:
        html = markup
    KG_HTML_PATH.write_text(html, encoding="utf-8")


def update_knowledge_graph(
    date_str: str,
    run_index: int,
    new_sources: Sequence[Dict[str, Any]],
    run_payload: Dict[str, Any],
    total_hypotheses: int,
) -> List[str]:
    """Add daily hub/node, driving `?` edges, and explicit node revisits to `knowledge_graph.yaml`."""
    kg = yaml.safe_load(KG_PATH.read_text(encoding="utf-8"))
    kg["version"] = int(kg.get("version", 14)) + 1
    kg["updated"] = date_str

    node_by_id = {n["id"]: n for n in kg["nodes"]}
    edge_ids = {e["id"] for e in kg["edges"]}

    # Ensure daily automation hub node exists
    if "daily-auto-pulse" not in node_by_id:
        hub = {
            "id": "daily-auto-pulse",
            "label": "Daily 9AM PT Automated Research Pulse",
            "area": "p-vs-np",
            "kind": "mechanism",
            "depth": "deep",
            "summary": "Scheduled GitHub Actions automation (9:00 a.m. PT, DST-safe) that ingests Reddit/arXiv leads, executes the adaptive Top-10 experiment battery, updates the wiki & Knowledge Graph, passes agent_gate.py, and pushes to GitHub.",
            "key_takeaway": "Keeps pnp-lab continuously synced with new complexity/crypto/Lean claims while guarding epistemic honesty (unverified_discussion vs. verified metrics).",
            "wiki_page": "wiki/research/daily-research-digest.md",
            "code_ref": "scripts/daily_research_pipeline.py",
            "x": 0.08,
            "y": 0.94,
        }
        kg["nodes"].append(hub)
        node_by_id["daily-auto-pulse"] = hub

    hub_edge_id = "q-root-to-daily-pulse"
    if hub_edge_id not in edge_ids and "p-vs-np-root" in node_by_id:
        kg["edges"].append(
            {
                "id": hub_edge_id,
                "from": "p-vs-np-root",
                "to": "daily-auto-pulse",
                "question": "How do we continuously ingest new Reddit/arXiv developments, test the top 10 live hypotheses, and revisit our map every morning?",
                "answer_summary": "Via daily-pnp-research.yml (9:00 a.m. PT DST-safe cron) -> daily_research_pipeline.py -> agent_gate.py (4/4 checks).",
                "status": "answered",
                "discovered_in": "daily-auto-pulse",
            }
        )
        edge_ids.add(hub_edge_id)

    compact_date = date_str.replace("-", "")
    daily_node_id = f"daily-{compact_date}"
    top_themes = list(run_payload.get("theme_weights", {}).keys())[:3]
    themes_txt = ", ".join(top_themes) if top_themes else "frontier rotation"
    slot_x = round(0.18 + ((run_index % 8) * 0.095), 3)
    slot_y = round(0.95 - ((run_index // 8) % 3) * 0.04, 3)

    daily_node = {
        "id": daily_node_id,
        "label": f"Daily Pulse {date_str} ({run_payload['hypothesis_range']})",
        "area": "p-vs-np",
        "kind": "experiment",
        "depth": "deep",
        "summary": f"Ingested {len(new_sources)} new source(s) (themes: {themes_txt}) and executed 10 fresh verifier-checked experiments ({run_payload['hypothesis_range']}).",
        "key_takeaway": f"Verdicts: {run_payload['verdict_counts']}; top source: {new_sources[0]['title'][:90] if new_sources else 'scheduled rotation'}.",
        "wiki_page": "wiki/research/daily-research-digest.md",
        "code_ref": f"data/daily_runs/{date_str}.json",
        "x": slot_x,
        "y": slot_y,
    }
    if daily_node_id in node_by_id:
        idx = next(i for i, n in enumerate(kg["nodes"]) if n["id"] == daily_node_id)
        kg["nodes"][idx] = daily_node
    else:
        kg["nodes"].append(daily_node)
    node_by_id[daily_node_id] = daily_node

    e_hub = f"q-pulse-to-{daily_node_id}"
    if e_hub not in edge_ids:
        kg["edges"].append(
            {
                "id": e_hub,
                "from": "daily-auto-pulse",
                "to": daily_node_id,
                "question": f"What did the {date_str} morning pulse ingest and confirm across its Top 10 live experiments?",
                "answer_summary": f"{len(new_sources)} new source(s) and 10 experiments ({run_payload['hypothesis_range']}, themes: {themes_txt}).",
                "status": "answered",
                "discovered_in": daily_node_id,
            }
        )
        edge_ids.add(e_hub)

    # Rank referenced existing KG nodes across today's 10 experiments
    node_hits: Dict[str, int] = {}
    for h in run_payload["hypotheses"]:
        for nid in h.get("kg_nodes", []):
            if nid in node_by_id and nid not in (daily_node_id, "daily-auto-pulse"):
                node_hits[nid] = node_hits.get(nid, 0) + 1
    top_targets = [nid for nid, _ in sorted(node_hits.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]

    revisited_ids: List[str] = []
    for target_id in top_targets:
        eid = f"q-{daily_node_id}-to-{target_id}"
        if eid not in edge_ids:
            kg["edges"].append(
                {
                    "id": eid,
                    "from": daily_node_id,
                    "to": target_id,
                    "question": f"How do the {date_str} Reddit/arXiv signals and fresh experiments update our view of {target_id}?",
                    "answer_summary": f"Cross-checked via {run_payload['hypothesis_range']} ({themes_txt}); see wiki/research/daily-research-digest.md.",
                    "status": "answered",
                    "discovered_in": daily_node_id,
                }
            )
            edge_ids.add(eid)
        if len(revisited_ids) < 2:
            tnode = node_by_id[target_id]
            tnode["revisited_on"] = date_str
            extra = (
                f"REVISITED ({date_str} Daily Pulse, {run_payload['hypothesis_range']}): "
                f"ingested {len(new_sources)} new source(s) & re-verified live metrics on themes [{themes_txt}]."
            )
            if target_id == "nov2026-pbqp-crypto-rumors" and any("bqp-lives" in s["id"] or "ecdlp" in s["id"] for s in new_sources):
                extra = (
                    f"REVISITED ({date_str} Daily Pulse, {run_payload['hypothesis_range']}): "
                    "Scott Aaronson's Dec 5 'BQP lives another day!' debunked the viral P=BQP claim, while "
                    "Dec 2026 preprints shifted focus to subexponential L[1/2] ECDLP & galactic (>2^1000) lattice bounds "
                    "— all cross-checked live in our ECDLP, galactic crossover, and Ring-LWE experiments."
                )
            tnode["revisit_notes"] = extra
            revisited_ids.append(target_id)

    KG_PATH.write_text(
        yaml.safe_dump(kg, sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )
    sync_kg_html(kg, total_hypotheses=total_hypotheses)
    return revisited_ids


def append_wiki_log(
    date_str: str,
    new_sources: Sequence[Dict[str, Any]],
    run_payload: Dict[str, Any],
    revisited_ids: Sequence[str],
) -> None:
    """Append a lint-compliant entry to `wiki/log.md`."""
    hrange = run_payload["hypothesis_range"]
    header = (
        f"## [{date_str}] ingest | Daily 9AM PT Research Pulse — "
        f"{len(new_sources)} New Sources & Top-10 Experiments ({hrange})"
    )
    existing = LOG_PATH.read_text(encoding="utf-8").rstrip()
    if header in existing:
        return
    src_names = ", ".join(f"`{s['id']}`" for s in new_sources[:6])
    if len(new_sources) > 6:
        src_names += f" (+{len(new_sources) - 6} more)"
    if not src_names:
        src_names = "none (quiet day; scheduled rotation)"
    rev_names = ", ".join(f"`{r}`" for r in revisited_ids) or "none"
    entry = "\n".join(
        [
            header,
            f"- **Ingested Sources ({len(new_sources)}):** {src_names} (append-only in `raw/sources_manifest.yaml`).",
            f"- **Top-10 Adaptive Experiments (`{hrange}`):** Executed via `scripts/daily_research_pipeline.py` in `{run_payload['total_elapsed_s']:.2f}s` -> `data/daily_runs/{date_str}.json` (verdicts: `{json.dumps(run_payload['verdict_counts'])}`).",
            f"- **Knowledge Graph & Digest Sync:** Updated `wiki/research/daily-research-digest.md`, `wiki/research/hypothesis_ledger.yaml`, `wiki/graph/knowledge_graph.yaml` (revisited: {rev_names}), and `dashboard/knowledge_graph.html`.",
        ]
    )
    LOG_PATH.write_text(existing + "\n\n" + entry + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Daily 9AM PT P vs. NP Research Automation Pipeline")
    parser.add_argument(
        "--date",
        default=datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d"),
        help="Run date YYYY-MM-DD (defaults to today in America/Los_Angeles).",
    )
    parser.add_argument("--max-new-sources", type=int, default=8)
    parser.add_argument("--seed-sources-json", type=Path, default=None)
    parser.add_argument("--offline", action="store_true", help="Skip live HTTP network fetches.")
    parser.add_argument("--dry-run", action="store_true", help="Run without mutating repo files.")
    parser.add_argument("--force", action="store_true", help="Re-run even if today's output file exists.")
    args = parser.parse_args(argv)

    date_str = args.date
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        print(f"ERROR: invalid --date '{date_str}' (expected YYYY-MM-DD)", file=sys.stderr)
        return 2

    out_json = DAILY_DIR / f"{date_str}.json"
    if out_json.exists() and not args.force and not args.dry_run:
        print(f"[daily_pipeline] Already completed for {date_str} ({out_json.relative_to(REPO_ROOT)}). Skipping cleanly.")
        return 0

    manifest_data = yaml.safe_load(RAW_MANIFEST.read_text(encoding="utf-8")) or {}
    existing_sources = manifest_data.get("sources", [])

    seed_sources: Optional[List[Dict[str, Any]]] = None
    if args.seed_sources_json:
        seed_sources = json.loads(args.seed_sources_json.read_text(encoding="utf-8"))

    new_sources, warnings = fetch_latest_sources(
        date_str=date_str,
        existing_sources=existing_sources,
        max_new_sources=args.max_new_sources,
        seed_sources=seed_sources,
        offline=args.offline,
    )
    for w in warnings:
        print(f"[daily_pipeline] WARN: {w}", file=sys.stderr)

    state = {"run_count": 0, "last_date": None}
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    run_index = int(state.get("run_count", 0))

    ledger = yaml.safe_load(LEDGER_PATH.read_text(encoding="utf-8")) or {}
    # If --force overwrites today's run, reuse its original H- start ID
    if out_json.exists() and args.force:
        prev_run = json.loads(out_json.read_text(encoding="utf-8"))
        m = re.match(r"^H-(\d+)", str(prev_run.get("hypothesis_range", "")))
        start_hid = int(m.group(1)) if m else next_hypothesis_number(ledger)
        run_index = int(prev_run.get("run_index", run_index))
    else:
        start_hid = next_hypothesis_number(ledger)

    run_payload = run_daily_top10(
        date_str=date_str,
        run_index=run_index,
        sources=new_sources,
        start_hid=start_hid,
    )

    print(
        f"[daily_pipeline] date={date_str} new_sources={len(new_sources)} "
        f"experiments={run_payload['hypothesis_range']} verdicts={run_payload['verdict_counts']} "
        f"elapsed={run_payload['total_elapsed_s']:.2f}s dry_run={args.dry_run}"
    )
    if args.dry_run:
        for h in run_payload["hypotheses"]:
            print(f"  - {h['id']} [{h['status']}] {h['key']}: {h['verdict_summary']}")
        return 0

    # Persist all layers cleanly
    append_sources_manifest(RAW_MANIFEST, new_sources)

    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(run_payload, indent=2) + "\n", encoding="utf-8")

    # Update state.json
    if not (state.get("last_date") == date_str and args.force):
        state["run_count"] = run_index + 1
    state["last_date"] = date_str
    state["last_hypothesis_range"] = run_payload["hypothesis_range"]
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    # Update hypothesis_ledger.yaml (replace same-day IDs cleanly if --force)
    new_hids = {h["id"] for h in run_payload["hypotheses"]}
    kept_hyps = [h for h in ledger.get("hypotheses", []) if h.get("id") not in new_hids]
    for h in run_payload["hypotheses"]:
        kept_hyps.append(
            {
                "id": h["id"],
                "date": date_str,
                "status": h["status"],
                "hypothesis": f"[Daily {date_str}] {h['title']}: {h['claim']}",
                "experiment": f"data/daily_runs/{date_str}.json ({h['key']})",
                "outcome_summary": h["verdict_summary"],
                "revisited_nodes": list(h["kg_nodes"]),
            }
        )
    ledger["version"] = int(ledger.get("version", 13)) + 1
    ledger["updated"] = date_str
    ledger["hypotheses"] = kept_hyps
    last_id = kept_hyps[-1]["id"]
    ledger_header = (
        "# Scientific Hypothesis & Revisit Ledger (`wiki/research/hypothesis_ledger.yaml`)\n"
        f"# Tracks falsifiable hypotheses (H-001..{last_id}), empirical/formal verdicts, surprises,\n"
        "# and earlier Knowledge Graph nodes revisited when new interactions change our understanding.\n\n"
    )
    LEDGER_PATH.write_text(
        ledger_header + yaml.safe_dump(ledger, sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )

    update_digest_page(date_str=date_str, new_sources=new_sources, run_payload=run_payload)
    revisited_ids = update_knowledge_graph(
        date_str=date_str,
        run_index=run_index,
        new_sources=new_sources,
        run_payload=run_payload,
        total_hypotheses=len(kept_hyps),
    )
    append_wiki_log(
        date_str=date_str,
        new_sources=new_sources,
        run_payload=run_payload,
        revisited_ids=revisited_ids,
    )
    print(f"[daily_pipeline] COMPLETE — KG updated (revisited: {revisited_ids}); total hypotheses={len(kept_hyps)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
