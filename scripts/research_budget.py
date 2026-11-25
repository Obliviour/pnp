#!/usr/bin/env python3
"""Weekly Quota & Budget Floor Guard (`scripts/research_budget.py`).

Enforces the user's strict safety rule for automated cloud LLM researcher runs:
  - Never run a new LLM research cycle if remaining weekly budget drops below 40%
    (default `MIN_REMAINING_PCT = 40.0`).
  - Automatically resets weekly spend at ISO week boundaries.

Usage:
  # Check if remaining budget >= 40% (exits 0 = ALLOWED, 2 = BUDGET_FLOOR_STOP)
  python3 scripts/research_budget.py check --weekly-limit-usd 25.0 --min-remaining-pct 40.0

  # Record actual cost spent after a cycle completes
  python3 scripts/research_budget.py record --spent-usd 1.25
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = REPO_ROOT / "data" / "research_budget_state.json"


def current_iso_week() -> str:
    now = datetime.now(timezone.utc)
    iso = now.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def load_state() -> dict:
    week = current_iso_week()
    if STATE_PATH.exists():
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if data.get("iso_week") == week:
            return data
    return {"iso_week": week, "spent_usd": 0.0, "runs": 0, "history": []}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Enforce >= 40% weekly budget floor for LLM researcher cycles.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check")
    p_check.add_argument("--weekly-limit-usd", type=float, default=25.0)
    p_check.add_argument("--min-remaining-pct", type=float, default=40.0)

    p_rec = sub.add_parser("record")
    p_rec.add_argument("--spent-usd", type=float, required=True)
    p_rec.add_argument("--note", type=str, default="autonomous-cycle")

    args = parser.parse_args()
    state = load_state()

    if args.cmd == "check":
        limit = max(args.weekly_limit_usd, 1e-9)
        remaining_usd = max(0.0, limit - state["spent_usd"])
        remaining_pct = (remaining_usd / limit) * 100.0
        print(
            f"[research_budget] week={state['iso_week']} spent=${state['spent_usd']:.2f}/${limit:.2f} "
            f"remaining={remaining_pct:.1f}% (floor={args.min_remaining_pct:.1f}%)"
        )
        if remaining_pct < args.min_remaining_pct:
            print("[research_budget] STOP — Remaining weekly quota is below 40% floor. Skipping LLM run.")
            return 2
        print("[research_budget] ALLOW — Sufficient weekly budget remaining.")
        return 0

    if args.cmd == "record":
        state["spent_usd"] = round(state["spent_usd"] + args.spent_usd, 4)
        state["runs"] += 1
        state["history"].append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "spent_usd": args.spent_usd,
                "note": args.note,
            }
        )
        save_state(state)
        print(f"[research_budget] Recorded ${args.spent_usd:.2f} -> total ${state['spent_usd']:.2f} ({state['iso_week']})")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
