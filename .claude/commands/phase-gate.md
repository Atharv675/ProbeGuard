---
description: Run every acceptance check for the current (or given) phase and print a pass/fail table
argument-hint: "[phase number, default = current phase from docs/PROGRESS.md]"
---

Run the GATE for phase `$ARGUMENTS` (if empty, use the current phase in `docs/PROGRESS.md`).

1. Open `docs/BRIEF.md` §12 and copy that phase's GATE checklist verbatim.
2. For each item, actually verify it — run the command, test, or file inspection that proves it.
   Do not mark anything PASS from memory or from PROGRESS.md alone. Typical evidence:
   - `make check`, `make test`, `make dashboard-check`, `make e2e` output
   - `docker compose -f deploy/docker-compose.yml ps` health columns
   - presence + completeness of named docs (look for `TBD`, `TODO`, `<<`, unsigned signature lines)
   - metric values from `results/` CSVs with their CI columns
3. Statuses: **PASS** (evidence shown), **FAIL** (evidence shown), **BLOCKED** (needs a human
   action, e.g. approval to download, faculty signature, settings value), **N/A** (explain).
4. Before the table, run the reviewer subagent (`.claude/agents/reviewer.md`) for phases ≥ 1.
5. Print:

```
GATE <n> — <phase name>
| # | Check | Status | Evidence |
|---|-------|--------|----------|
...
Overall: PASS / FAIL (<k>/<n> passed, <b> blocked)
Human actions needed: <bullets>
```

6. Update the gate checklist in `docs/PROGRESS.md` to match (this is the only file you may edit).
   Never run git write commands — the human performs all git actions. Never start the next phase.
