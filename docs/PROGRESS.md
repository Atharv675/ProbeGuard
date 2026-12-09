# Progress

## Current phase: 2, Activation extraction (started 2026-12-09; calibration run PASSED, waiting for the 2 main Kaggle sessions)
Last updated: 2026-12-09

Phase 1: GATE 1 3 PASS + 1 PARTIAL (14 licences need a human browser check); the human approved Phase 2 on 2026-12-09.

Phase 0 gate: 3 PASS, 2 partially blocked on human actions (details below).

### Built this session
- Claude Code setup: `CLAUDE.md`, `docs/BRIEF.md` (the full brief), the slash commands `/status`,
  `/phase-gate`, `/cost` and `/exp-log`, the `reviewer` subagent, `.claude/settings.json`
  (download, GPU and `rm -rf` commands need approval; git write commands are denied) and a
  ruff-format hook.
- Python project: `pyproject.toml` (uv, with extras `ml` and `infra` held back), the `probeguard/`
  package and its subpackages, `settings.py`, `budget.py` (phase plan, GPU-hours already spent,
  per-config cost estimate with hard caps), `cli.py`, and a FastAPI app with `/health`.
- Tests: 15 unit tests (settings, budget, cost estimator, `/health`, CORS allow-list, no attack
  routes, CLI) plus 3 integration tests for stack health.
- Tooling: Makefile, ruff, mypy (strict), pytest, pre-commit (local hooks only), GitHub Actions CI.
- Stack: `deploy/docker-compose.yml` (Postgres 16, Redis 7, MLflow 2.14, API, dashboard behind
  nginx) with a healthcheck on every service.
- Dashboard: React 18 + TS + Vite + TanStack Query, with routes for all 9 pages, global selectors
  stored in the URL, a theme toggle, an API status pill, a budget meter placeholder, and a
  Playwright smoke test (11 tests).
- Docs: threat_model, ethics (both ready for sign-off), BUDGET, DATA_CARDS (licence checklist,
  every entry unverified), DECISIONS, EXPERIMENTS, LEARNING_NOTES, README.

### Preliminary verification (system Python, nothing installed)
- ruff check and format: pass (after fixing 2 nits). mypy --strict: pass. pytest: 15 passed.
- This is **not** the gate run: the gate needs `make setup && make check` inside the uv
  environment.

### GATE 0 (run via /phase-gate 0 on 2026-12-07)
- [~] `make setup && make check` pass locally and in CI. Local run PASSES (15 unit tests, ruff,
      mypy --strict; dashboard typecheck + build; 11/11 Playwright tests). **CI is BLOCKED:** the
      human needs to git init and push. The pre-commit install step is skipped until a .git
      directory exists.
- [x] `docker compose up` brings Postgres, Redis, MLflow, API and the dashboard up healthy. All 5
      services are healthy and the 3 integration tests pass. Host ports were moved to
      15432/16379/15050/8000/8090 because another local stack ("sentinel") uses 5432/5000 and
      Java uses 8080.
- [x] Threat model and ethics drafted for faculty sign-off (4 signature lines are still blank and
      must be signed before Phase 4).
- [~] Budget plan written (582 GPU-h including 20% contingency). **INR is BLOCKED** until 7 null
      values in configs/settings.yaml are filled in. Licence checklist filled, with all 15 entries
      flagged as unverified.
- [x] `/status` and `/phase-gate` work. Both are registered as slash commands; `/phase-gate 0`
      ran this check.

### Pending decisions / needs the human
1. Approve the downloads (the list is in the chat and in DECISIONS.md).
2. Fill in `configs/settings.yaml`: GPU type, INR/hour, total GPU-hours, max single job, second
   model family, faculty guide.
3. Approve the two dependencies outside §9: `httpx` (Python dev) and `@types/node` (dashboard dev).
4. Set `PROBEGUARD_DATA_DIR` to a folder outside OneDrive.
5. Run `git init`, then commit and push (the human does all git actions).

### Known issues
- The `npm ci` used in CI and `make setup` needs `dashboard/package-lock.json`, which the first
  `npm install` creates (once approved).
- The system ruff is 0.4.4; uv will pin a newer one, which may flag a few new rules.
- Starlette warns that it is deprecating `httpx` in TestClient. This is harmless for now; revisit
  if it breaks.

### Phase 1 kickoff (2026-12-07): storage and compute settled
- GPU = Kaggle notebooks. The budget was re-planned to about 345 T4-h against a 450 h planning
  budget (1 account). See docs/BUDGET.md.
- Data goes on D: (external HDD) through `local.env`, and the folders exist under
  D:/probeguard-data. `.env` stays secrets-only and human-owned.
- PROPOSED: a Kaggle job runner replaces the RQ GPU worker (needs the human's OK before Phase 4).
- Phase 1 is WAITING for download approvals: licence pages, data packages, TaskTracker, LLMail,
  optional BIPIA/AgentDojo/tokenizer, and the choice of generation method.

### Phase 1 (2026-12-07 / 08): data foundation
Built: TaskTracker regenerated (hash-verified), converters for LLMail-Inject, BIPIA, AgentDojo
text, hard negatives (5,000), matched negatives, utility set (1,000), splits (official,
held-out templates, LODO x5, prevalence 1%/10% x 3 seeds), `make data` / `make data-check` /
`make data-raw`, 56 unit tests + 14 built-data gate tests, DATA_CARDS, DATASET_STATS.
Output: 623,913 rows, D:/probeguard-data/processed (219 MB). Full build takes about 73 min (CPU only, 0 GPU-h).

Fixed during the phase: TaskTracker `<PARTT_2>` annotation typo; utility set leaked 820/1,000
into TaskTracker train (index mismatch, so now text-hash exclusion); 11 BIPIA email contexts in both
upstream train and test (dropped from train); D: USB drive dropped out mid-build at 02:06 and the
laptop slept at 04:34 (rebuilt; raw hashes re-verified intact).

### GATE 1, first run (2026-12-08): FAIL
Reviewer blockers: LLMail near-duplicates crossed splits (13% normalised-exact test-train), and
matched-negative coverage over all training attacks was 26.8% (LLMail in train). The human approved
the fixes: LLMail clustered and evaluation-only; template- and passage-disjoint TaskTracker `dev`
split; BIPIA grouped by context; per-official-split filler pools; per-source prevalence mixes
(at least 30 attacks); look-alike regex made linear (full build 73 min → ~15 min). See DECISIONS
2026-12-08.

### GATE 1, re-run (2026-12-08)
- [x] `make data` rebuilds deterministically from a seed: two independent full builds are
      byte-identical on all 28 output files.
- [x] Tests prove no group crosses splits, held-out templates are absent from train, and no test
      example is in any training file: `make data-check` 19/19 (ids, exact text, normalised text,
      LLMail near-dup keys, dev template- and passage-disjoint, LODO, prevalence) + `make check`
      61 unit tests.
- [x] Matched-negative coverage ≥95%: 0.99996 over all injected training examples (TaskTracker
      25,690 + BIPIA 2,709 attacks in train + dev).
- [~] Data cards complete with licences: cards complete and current; licences verified for
      TaskTracker, BIPIA, AgentDojo, LLMail. **14 rows still ☐**, which needs a human browser check of
      the dataset cards.
Reviewer re-review: no blockers left; its should-fix items (dev passage overlap, stale cards, small
prevalence mixes, LODO notes) are done.
Known limitations carried into Phase 3 (DECISIONS 2026-12-08 protocol notes): HotpotQA/SQuAD
source shortcut in val/test, length shortcut flips direction, off-topic twin filler, LLMail
val/test uneven (one 34k cluster), the held-out-template filter never fires on real data, and
LODO folds for non-training sources are not real LODO.

### Next step
Human: review GATE 1, verify the 14 licences (browser), git init + commit (suggested messages in
chat), then approve Phase 2 (activation extraction on Kaggle). Before Phase 2: decide whether
LLMail (160k rows) is subsampled for extraction (GPU budget). Still open from Phase 0: faculty
signatures, second model family.

### Phase 2 (2026-12-09): activation extraction
Decisions (DECISIONS 2026-12-09): approved downloads (torch CPU locally; Phi-3 weights only on
Kaggle, revision f39ac1d; db extra), scope extract_v1 (~250k rows), 17 layers, TaskTracker
priming prompt format, float16 on Kaggle T4.

Task list:
- [x] prompts.py: TaskTracker priming format, byte-identical (tested against their code)
- [x] capture.py: last-token hooks (TaskTracker layer index), left-padded batches, prefill reuse
- [x] shards.py: float16 .npz + sidecar, atomic, checksum, NaN refusal, shard-level resume
- [x] plan.py: extract_v1 selection, token counts, length-sorted shards, Kaggle sessions, calib slice
- [x] run.py: per-GPU worker with a hard time cap; store.py (delta = after - before); verify.py;
      index_db.py (Postgres activation_shards); selfcheck.py; cli.py; scripts/kaggle_extract.py
- [x] Makefile: extract, extract-plan, kaggle-bundle, extract-calib-report, extract-check, extract-index
- [x] unit tests green + make check: 80 passed (19 extractor tests; tiny random Phi-3, no download)
- [x] make extract-plan: 252,123 examples, 63,838 tasks, 109M tokens, 2 sessions, ~33 GB; make cost 6.05 h (default rate), within cap
- [x] bundle smoke test on CPU (bundled code, real calib plan + real tokenizer, tiny 32-layer Phi-3): 2,000/2,000 examples, verify ok; released probes load (LogisticRegression, 3,072 features)
- [x] HUMAN: bundle uploaded (private dataset), calib run done (EXP-001, 0.112 h), output in sessions/calib
- [x] calibration: 4,858 tok/s/session (est. main 6.23 h, config now rate_source measured); prefill = single pass exactly, batched 0.23%, deterministic, finite; coverage 2,000/2,000 + 1,939/1,939; released TaskTracker probes on our deltas AUROC 0.985/0.975/0.989/0.987 at L7/15/23/31 (format + layer index reproduced)
- [ ] HUMAN: main sessions on Kaggle (one per plan session), download each to sessions/<n>
- [ ] make extract-check (coverage + checksums) and extract-index; GPU-hours in EXPERIMENTS.md
- [ ] GATE 2
