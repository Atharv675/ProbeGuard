# Progress

## Current phase: 3, Baseline detectors and shortcut audit: GATE 3 PASS 5/5 (2026-12-12), waiting for the human's review. Phase 4 NOT started (needs approval + faculty signatures)
Last updated: 2026-12-12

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
- [x] HUMAN: main sessions on Kaggle: session 0 (EXP-002, 2.105 h) and session 1 (EXP-003, 5.769 h), both exit 0, no time-cap stop; extracted to sessions/main0, sessions/main1 (zips deleted by the human after verification)
- [x] verify (EXP-004): 252,123/252,123 examples, 63,838/63,838 tasks, 0 checksum/duplicate/unplanned problems; released probes (sha256-pinned, val only, 8k rows) AUROC L7/15/23/31 = 0.957/0.946/0.960/0.946; extract-index: 143 shards in Postgres; Phase 2 GPU total 7.99 of 10 h
- [x] reviewer pass: 2 blockers (stale NaN verify report; no make check on the current tree) cleared; should-fix items done in code (plan-filtered roots, seeded val-only probe sample, pinned probe hashes, OOM counter, attention backend recorded, coverage ok includes duplicates) and docs (DECISIONS 2026-12-10 corrections, EXP-001 test peek withdrawn, +26% estimate error)
- [x] GATE 2 run 2026-12-11 (see below)

### GATE 2 (2026-12-11)
- [x] Hook tests pass: `make check` 83 passed on the current tree (layer index vs output_hidden_states, token positions under the real Phi-3 chat template, hooks removed, batched = single, determinism, fp16 round trip), ruff + mypy clean.
- [x] Activations cached for all splits of the approved extract_v1 subset (TaskTracker train/dev full, val/test sampled, BIPIA, AgentDojo, hard negatives, utility, LLMail prevalence + val): 252,123 examples + 63,838 tasks, 0 problems (EXP-004); GPU-hours logged (EXP-001..003, 7.99 h of 10). Caveat: the TaskTracker test part is a subset skewed to neg_type=none (DECISIONS 2026-12-10).
- [x] Prefill reuse = two-pass within tolerance: Kaggle T4 fp16 prefill vs single pass rel. diff 0.0, batched 0.23%, deterministic (EXP-001) + unit test. Caveat: 32 prompts of <= 900 tokens only; long prompts (> 2,047, sliding window) not covered.

### Needs the human
1. Decide: top up the TaskTracker TEST matched-negative groups (now 1,697 each; val has 5,457) with one short Kaggle session, or accept and label Phase 3 results "extract_v1 test subset".
2. Decide: BIPIA benchmark data files (~2.1 MB, MIT) are tracked in git under third_party/BIPIA/benchmark: untrack them (`git rm --cached` + .gitignore) or log a licence-backed exception.
3. Commit the Phase 2 fixes and docs (suggested messages in chat).
4. Still open: 14 licences (browser check), faculty signatures (before Phase 4), second model family.

### Notes for Phase 3 (from the reviewer)
- Reading activations is slow from the USB disk (whole-file .npz reads): plan a per-layer fast-load cache before probe training.
- LLMail test keeps several emails per near-duplicate cluster: H5 CIs need a cluster bootstrap.
- TaskTracker dev shares 45% of task texts with train: note it if dev is used for early stopping.
- Report H5 split by prompt length > 2,047 tokens (sliding window); report n per prevalence mix after the 77 skips.

### Next step
Human reviews GATE 2, answers the two decisions above, commits, then approves (or not) Phase 3.

## Phase 3 (approved by the human 2026-12-11, together with the TaskTracker test top-up)

### Plan
Probes, the shortcut baseline and all evaluation run on the laptop CPU (16 GB RAM, 4 cores) from a
fast per-layer activation cache on D:. Text classifiers, the DeBERTa fine-tune and perplexity run
in ONE Kaggle job (budget 12 GPU-h). Thresholds are set at 1% FPR on VAL natural-clean rows; test
is touched only by the final evaluation script. Every number gets a bootstrap 95% CI (cluster
bootstrap for LLMail). The no-model shortcut gate (> 0.75 AUROC on clean-twin tests = STOP) runs
before any probe result is reported.

### Task list
- [x] T0 (done 2026-12-11, EXP-005: 56,287/56,287, 1.352 GPU-h, cache/topup built; Postgres index pending until the stack is up) Phase 2 top-up: Kaggle MODE="topup" (13,507 TaskTracker test rows, 1,271 tasks, ~0.5 h) + long-prompt prefill check; verify, index, EXP-005
- [x] T1 (done; cache/main + cache/topup in use) Fast cache: per-layer float16 delta memmaps (main + topup) on D:, id index, one pass over the shards; tests
- [x] T2 (done in T7a/T7c; Holm deferred to Phase 10, it needs all hypotheses) evaluation/: AUROC, PR-AUC, TPR at 1% / 0.1% FPR, val-set thresholds, bootstrap + cluster-bootstrap CIs, precision at 1% / 10% prevalence, Holm, per-category false blocks, LODO runner; tests
- [x] T3 (val audit PASS 0.574; final test audit runs in T7) Shortcut baseline (no model): position / length / formatting features -> LR + HistGBDT; standard vs clean-twin AUROC, position x length heatmap; SHORTCUT GATE
- [x] T4 (done 2026-12-11, EXP-008: 102 linear + 12 ensembles + 24 metric probes; thresholds are computed in T7) probes/: standard per-layer LR (attacks vs natural clean) and matched-negative LR (+ twins, look-alikes, harmless instr.), 3 seeds; metric-learning (triplet) probe; multi-layer ensembles; thresholds
- [x] T5 (done 2026-12-12; val dry run EXP-009; TEST via `make eval-phase3`, results/reproduction/reproduction_test.csv: 3-seed mean AUROC L7/15/23/31 = 0.989/0.996/0.997/0.993 vs paper 0.997/0.993/0.998/0.996, all within 0.9 pts; HotpotQA-only attacks (n=745) 0.982-0.992; L0 0.821 vs 0.724 (embedding layer, not a probe layer). Caveat: in TaskTracker test every natural-clean row is HotpotQA and 95% of attacks are SQuAD, so 'all' mixes in a corpus difference; SQuAD-only is one-class on test and is reported on val) Reproduction vs TaskTracker's reported Phi-3 probe AUROC (explain any gap)
- [x] T6 (done 2026-12-11: EXP-006 PG2/ProtectAI/GPT-2, EXP-007 own DeBERTa x3 seeds; Phase 3 GPU 7.45 h of 12, project 15.44 h) classifiers/ + Kaggle job: Prompt Guard 2, ProtectAI v2, own DeBERTa-v3-base (3 seeds, train split + matched negatives), GPT-2 windowed perplexity; score every extracted row; cost printed first
- [x] T7 (done 2026-12-12, EXP-010; deferred parts listed in results/SUMMARY.md) Full section 10.1 evaluation of every detector (official, LODO, prevalence, hard negatives, shortcut tests); H2 + H5 with CIs; results/ CSV + figures; EXPERIMENTS rows
  T7 plan (2026-12-11, human chose: both threshold protocols; DeBERTa v1 reported as is):
  - [x] T7a metrics: fast cluster bootstrap with row weights (weighted AUROC / rates), paired across detectors; seed-mean CIs; tests
  - [x] T7b (48/48 converged) LODO probes: linear standard + matched at L7/15/23/31 x 3 seeds trained on TaskTracker+BIPIA (in-source reference) and on BIPIA only (TaskTracker held out); TaskTracker-only probes = BIPIA held out; tests
  - [x] T7c (done 2026-12-12: run 1 died on a D: log failure, rerun; T5 one-class crash, finished with --finish-only; DECISIONS 2026-12-12) final runner `make eval-phase3`: val thresholds A (TaskTracker natural clean) and B (pooled natural clean of all sources) at 1% and 0.1% FPR; test slices: TaskTracker official (+ SQuAD-only), clean twins / look-alikes / harmless, hard negatives per category, BIPIA, LLMail (H5, cluster bootstrap, by length > 2,047), AgentDojo, utility, prevalence mixes; per-layer curves; LODO table; shortcut audit on test; T5 reproduction on test. Test is read ONCE, by this command.
  - [x] T7d (done 2026-12-12: results/SUMMARY.md, EXP-010..013; figures held, matplotlib not in BRIEF section 9) results/ CSVs + results/SUMMARY.md H2 and H5 verdicts with CIs; EXPERIMENTS row; figures (matplotlib is not in BRIEF section 9: ask the human)
- [x] T8 (done 2026-12-12: /results/{name} whitelisted tables, /experiments, /examples, /detect example + live text (PG2, ProtectAI on CPU), /explain per-layer, /roc; 9 tests) API: read-only /results, /experiments, /detect + /explain (example mode + text classifiers); tests
- [x] T9 (done 2026-12-12: pages 2-4 with ECharts, PNG/CSV export, loading/error/empty states; Playwright 15/15 with a mocked API) Dashboard pages 2 (Shortcut Audit), 3 (Playground), 4 (Detection Quality) with ECharts, CSV/PNG export; Playwright smoke tests
- [x] T10 (done 2026-12-12: reviewer 0 blockers, 9 should-fix done; GATE 3 below) Reviewer pass, GATE 3

### Status 2026-12-11 (shortcut gate fix)
- First val shortcut audit FAILED (clean-twin AUROC 0.753 > 0.75; harmless instr. ~0.75): v1 twin
  filler had no layout. Human chose "Fix twins": matched negatives v2 (layout-matched), `make data`
  rebuilt (623,913 rows, 23 min), `make data-check` 19/19, `make check` 117 passed.
- Val shortcut audit with v2: PASS, max clean-twin AUROC 0.574 (gbdt s2, CI 0.569-0.579);
  harmless instr. <= 0.567, look-alike <= 0.584; standard test 0.664 (LR) / 0.731-0.742 (GBDT).
  The final gate number is the TEST audit in T7.
- Probes (T4, partial): 102 runs done (17 layers x standard/matched x 3 seeds) on main-plan
  activations. Standard probes are valid; matched probes used v1 twins (ablation only; retrain
  after the topup). Dev AUROC is ~1.000 at deep layers: check for dev/train task overlap
  (45% shared task texts) before reading anything into it; val/test are the real numbers.
- Topup plan rebuilt: 56,287 rows = 13,507 new TaskTracker test rows (complete groups) + 21,064
  clean twins + 21,064 harmless instructions re-extracted with v2 text; 1,271 tasks, 20.4M
  tokens, plan est. 1.16 GPU-h (x1.26 calibration error -> ~1.5 h), ~6 GB. Bundles rebuilt
  (extract 93 MB, MODE topup; classifiers 68 MB, 265,630 documents, v2 text).

- Probes retrained 2026-12-11 on main + topup with v2 twins: 102 runs, all converged (58 min CPU), scores at scores/phi3_tt_v1. Dev saturated (AUROC 1.000) even vs matched negatives and on unseen tasks, so C is now fixed at 1.0 (TaskTracker default; DECISIONS 2026-12-11); retrained all 102 probes with C=1.0 (old ones at *_cdev): 99/102 converged; matched L0 (all 3 seeds) hit max_iter=1000 (embedding layer, AUROC ~0.79, not a candidate layer; reported as not converged). Val-only sanity (in-sample threshold, not reportable): matched L15 TPR@1% 0.954, twin/look-alike/harmless false alarms 2.1/2.7/2.6% vs standard L15 0.908 and 29/20/48%.

### GATE 3 (run 2026-12-12)
Reviewer pass (read-only subagent): 0 blockers, no leakage (training uses train only; thresholds use val only; ensemble z stats use dev only; LLMail is never trained on; no group, template or document text crosses splits). About 60 SUMMARY numbers were checked against the CSVs. All 9 should-fix items are done: test-read guards (shortcut_audit refuses test outside final.py, --finish-only needs a reason, the marker is append-only), SUMMARY caveats and wording, EXP-011..013 rows, the -dirty notation, DECISIONS 2026-12-12.

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | Reproduced standard-probe AUROC within a few points of TaskTracker's reported numbers (explain any gap) | PASS | results/reproduction/reproduction_test.csv: L7/15/23/31 = 0.989/0.996/0.997/0.993 vs paper 0.997/0.993/0.998/0.996 (max gap 0.8 pts, CIs about +-0.001). HotpotQA-only subset 0.982-0.992. Gap explained: corpus confound in test (clean = HotpotQA); L0 +9.7 is the embedding layer, not a probe layer |
| 2 | H2 answered with numbers | PASS (SUPPORTED) | No-model GBDT 0.817 standard -> 0.654 clean twin. L15 matched - standard false alarms @A1: twins -0.122 [-0.132, -0.113], look-alikes -0.129 [-0.138, -0.119]. Trade-off reported: hard-negative false blocks +0.474 at L15 |
| 3 | H5 answered (L0 human attacks detected at 1% FPR) | PASS (SUPPORTED by the pre-declared rule, with a caveat) | LLMail TPR @A1: standard L15 0.792 [0.726, 0.843], matched 0.884 [0.814, 0.947]. BUT clean-LLMail false alarms 0.510 / 0.736 and AUROC about 0.7; at B, TPR is 0.377 / 0.155. Written up in SUMMARY |
| 4 | Shortcut gate: STOP if the no-model baseline beats 0.75 AUROC on clean twins | PASS | results/h2/shortcut_baseline_test.csv: max clean-twin AUROC 0.654 [0.648, 0.661] (gbdt s2). It failed on val with v1 twins (0.753); fixed with v2 |
| 5 | Pages 2-4 work; Playwright smoke tests pass | PASS | make e2e 15/15 (mocked API). Live check: API on real results (13/13 tables, /detect, /explain, /roc = 200) and the built dashboard in headless Chromium: pages 2-4 render real numbers, 0 API errors, 0 console errors |

Also green: make check 154 passed (ruff, mypy strict); make dashboard-check (typecheck + build).
Overall: PASS (5/5 passed, 0 blocked).

### Needs the human (Phase 3 close)
1. Review GATE 3 and results/SUMMARY.md.
2. Commit the remaining changes (suggested messages in chat).
3. Decide: should the H5 tracker chip read "SUPPORTED (rule), not real detection"? Changing the rule needs your approval.
4. Decide: add matplotlib (not in BRIEF section 9) for results/ figures, or keep using the dashboard's PNG export until Phase 10.
5. Phase 6 options to approve later: DeBERTa v2 with diverse benign train text (needs a new train split).
6. Still open before Phase 4: faculty signatures on ethics + threat model, 14 licence browser checks, second model family, the Kaggle job runner replacing the RQ GPU worker, and the Postgres index of the topup shards (when the stack is up).

### Waiting on the human (earlier, mostly resolved)
- DECIDE (DECISIONS 2026-12-11 finding): at thresholds set on TaskTracker val clean, every TaskTracker-trained detector over-flags other benign sources on val. Hard-negative false blocks: own DeBERTa 89-96%, matched probe L15 88% / L23 64%, standard L15 44%, PG2 15%. Choose the threshold protocol for T7 (TaskTracker-only vs also pooled val clean) and whether to fine-tune a DeBERTa v2 with non-TaskTracker benign train text (data change, needs a new train split).
- Kaggle classifier work is DONE (EXP-006, EXP-007). Fine-tune weights at D:/probeguard-data/models/deberta_ft_v1 (never commit).
- Prompt Guard 2: weights pinned in D:/hf-cache; HF_TOKEN was not attached in run 2 (not needed).
- Playground probe mode: Phi-3 cannot run usefully on this laptop's CPU (example mode chosen).
