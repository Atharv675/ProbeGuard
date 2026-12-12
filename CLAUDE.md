# ProbeGuard — CLAUDE.md

**One-liner:** Do shortcut-free (matched-negative) activation-probe prompt-injection detectors
resist adaptive attackers? Break probes and text classifiers (Part 1), then build and re-attack
defenses (Part 2) for RAG Q&A/summarisation on local models only.

See @docs/BRIEF.md for the full specification and @docs/PROGRESS.md for current state.

## Working rules (always obey)
1. **One phase at a time.** Stop at each phase GATE, report a pass/fail table, wait for the human.
2. **Plan before code.** Re-read CLAUDE.md, docs/PROGRESS.md and the phase spec; write a plan and
   a task list (one item per deliverable) before writing code.
3. **Persist state in files:** docs/PROGRESS.md (status, next step), docs/DECISIONS.md (one line
   per decision: date, decision, reason, alternatives rejected), docs/EXPERIMENTS.md (id, config,
   git hash, GPU-hours, headline result). Update PROGRESS.md at the end of every session.
4. **Ask before:** adding a dependency not in BRIEF §9; downloading **anything** (the human requires
   explicit approval for every download — packages, images, models, datasets); launching a GPU job
   over `max_single_job_gpu_hours`; changing a hypothesis, metric or split; deleting data or caches.
5. **GPU cost discipline.** Before any GPU job print estimated GPU-seconds, INR at the configured
   rate, and remaining budget (`make cost CONFIG=...`). Every job has a hard cap + checkpointing.
6. **Tests are mandatory.** `make check` (lint + types + unit tests) must pass before a task is done.
7. **The human does ALL git actions** (init, add, commit, push, branch, tag). Claude never runs
   git write commands — read-only `git status/diff/log/rev-parse` only. Instead, after each task
   Claude *suggests* a Conventional Commit message (`feat: fix: test: docs: exp: chore:`) for the
   human. Never stage/suggest committing secrets, weights, raw datasets, activations or suffixes.
8. **Reproduce before you innovate** — same data, split, seed as the baseline.
9. **Honest reporting.** Report failures and null results. Never tune on test. No seed cherry-picking.
10. **Explain for students.** After each task add 2–4 plain-English lines to docs/LEARNING_NOTES.md.
11. **If the brief is wrong/outdated** (API changed, dataset moved, licence forbids), stop, explain,
    propose an alternative, log it in docs/DECISIONS.md.

## Ethics (non-negotiable — BRIEF §5)
- Attack **only local models on our own GPUs**. Never send attacks to any third-party API/product/site.
- **Never publish raw optimised suffixes.** Encrypted at rest; hashes in shared tables; masked for viewers.
- Follow every dataset/model licence; record it in docs/DATA_CARDS.md.
- Faculty guide signs docs/ethics.md and docs/threat_model.md **before Phase 4** (first attack code).
- Public API never exposes attack endpoints; Attack Lab is admin-only behind auth.
- No personal data; never try to de-anonymise LLMail-Inject.
- Scope: RAG Q&A + summarisation. **No agent / tool-use loops.** No 70B models.

## Key commands (Makefile is the single source)
| Command | What |
|---|---|
| `make setup` | `uv sync` + dashboard `npm ci` + pre-commit install (downloads — needs approval) |
| `make check` | ruff lint + ruff format check + mypy + pytest unit tests |
| `make test` | all pytest tests with coverage |
| `make dashboard-check` | TypeScript type check + Vite build |
| `make e2e` | Playwright smoke tests |
| `make up` / `make down` | docker compose stack (postgres, redis, mlflow, api, dashboard) |
| `make api` / `make dashboard` | run API (uvicorn) / dashboard (vite dev) locally |
| `make budget` | print per-phase GPU-hour / INR plan from configs/settings.yaml |
| `make cost CONFIG=...` | estimate GPU cost of a config before launch |
| `make data/extract/probes/baselines/attack/defend/eval/reproduce/figures` | later phases |

## Repo map
```
probeguard/      Python package: data, extractor, probes, classifiers, defenses, attacks,
                 judge, evaluation, jobs, api   (+ settings.py, budget.py, cli.py)
dashboard/       React 18 + TS + Vite + TanStack Query + ECharts + Playwright (9 pages)
configs/         settings.yaml (global budget/settings) + one YAML per experiment
scripts/         CLI entry points
results/         CSV + figures per hypothesis; SUMMARY.md
tests/           unit/, integration/  (dashboard e2e lives in dashboard/e2e/)
deploy/          docker-compose.yml + Dockerfiles
docs/            BRIEF, PROGRESS, DECISIONS, EXPERIMENTS, LEARNING_NOTES, DATA_CARDS, IDEAS,
                 BUDGET, threat_model, ethics, (later) limitations, responsible_release, runbook
.claude/         commands/ (status, phase-gate, cost, exp-log), agents/reviewer.md, settings.json
```

## Storage
Large artefacts (datasets, activations, checkpoints, suffixes) go under `PROBEGUARD_DATA_DIR`
(default `./artifacts`, git-ignored). **The repo currently sits inside OneDrive** — point
`PROBEGUARD_DATA_DIR` outside OneDrive before Phase 1 so sync does not choke on 100+ GB caches.

## Platform notes
Dev machine is Windows 11; Makefile recipes only call `uv run ...` / `npm ...` so they work under
both cmd and sh. CI runs on ubuntu-latest.
