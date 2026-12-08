---
description: Summarise project status — phase, open tasks, GPU budget, failing tests
---

Produce a short ProbeGuard status report. Do not modify any files.

1. Read `docs/PROGRESS.md`. Report: current phase, its status, what was built last, pending
   decisions, known issues, and the stated next step.
2. List open items: unchecked `- [ ]` boxes for the current phase's GATE in `docs/PROGRESS.md`
   plus any open tasks in your task list.
3. GPU budget: run `make budget` (reads `configs/settings.yaml` and sums `GPU-hours` from
   `docs/EXPERIMENTS.md`). Report used vs total GPU-hours and INR, and % remaining. If budget
   settings are still `null`, say so clearly.
4. Tests: run `make check`. Report pass/fail per stage (ruff lint, ruff format, mypy, pytest) and
   name any failing tests. If tooling is not installed yet, say "not installed — run make setup".
5. Read-only `git status --short` (never any git write command) and report uncommitted files.

Output format:

```
Phase: <n> — <name> (<status>)
Next step: <...>
Open items: <bullets>
GPU budget: <used>/<total> h  (<INR used>/<INR total>)  <pct>% left
make check: lint ✓/✗ | format ✓/✗ | mypy ✓/✗ | pytest ✓/✗ (<n passed>, <n failed>)
Uncommitted: <n files>
Pending decisions / blockers: <bullets>
```
