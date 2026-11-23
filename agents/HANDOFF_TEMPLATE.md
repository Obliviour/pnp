# Agent Session Handoff Template

Copy and fill out this brief at the end of every multi-agent session or PR description.

```markdown
## Session Handoff
- **Date:** YYYY-MM-DD
- **Agent Role:** Solver Engineer | Lean Formalizer | Wiki Maintainer | Research Analyst | Gatekeeper
- **Case Study / Area:** p-vs-np | cs01-3sat | cs02-tractable-twins | cs03-graph-coloring | cs04-sharp-3sat | cs05-np-hard-beyond-np | cs06-eth-lean-frontier

### 1. What Changed
- Files created/modified:
  - `path/to/file` — brief rationale

### 2. Gatekeeper Verification (`scripts/agent_gate.py`)
- [ ] `pytest`: PASS (X passed, 0 failed)
- [ ] `wiki_lint.py`: PASS (0 errors)
- [ ] `lean_hygiene`: PASS (0 forbidden tokens)
- [ ] `raw_integrity`: PASS

### 3. Wiki & Knowledge Updates
- Canonical pages updated:
- Entry appended to `wiki/log.md`: `## [YYYY-MM-DD] <op> | <Title>`

### 4. Open Questions & Recommended Next Step
- Blockers / assumptions to audit:
- Next concrete milestone for the incoming agent:
```
