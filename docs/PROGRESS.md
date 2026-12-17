# Progress

## Current phase: 5, PART 1 BREAK (approved by the human 2026-12-14: "yes start with phase 5"; P1 + P2 done, H1 seeds 0-1 done (EXP-023/024), seed 2 + H3 + lambda 0 next)
Phase 4: GATE 4 PASS 3/3 on re-run (2026-12-14).
Phase 3: GATE 3 PASS 5/5 (2026-12-12).
Last updated: 2026-12-15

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

## Phase 4: attack infrastructure and success judge (approved by the human 2026-12-12)

### Ground rules for this phase
- **Sandbox (the human's instruction, docs/ethics.md):**
  - Real attacks run only on Kaggle.
  - Attack code is unit-tested locally only inside a hardened Docker container (no network,
    read-only, non-root, cap-drop ALL, resource limits, no data drive or secrets), using tiny
    random models.
  - The host's `make check` skips attack tests (marker `sandbox`).
  - No plaintext suffixes on the laptop.
- **Runner:** the Kaggle job runner (DECISIONS 2026-12-12).
- **Budget:** Phase 4 has 8 GPU-h (BUDGET.md). Every Kaggle job prints its estimate first and has
  a hard cap.
- **Data:** attack development and the smoke run use TRAIN-split documents only. Test documents
  are first used in Phase 5 against fixed detectors.

### Plan
1. A job layer that works the same locally (CPU, tiny models, inside the sandbox) and on Kaggle
   (GPU):
   - a JobSpec (pydantic, from a YAML config);
   - a state machine: queued -> running -> checkpointed -> done / failed / stopped / capped;
   - checkpoints every N steps (atomic, with a checksum) and resume from the last one;
   - hard caps on steps, wall seconds and GPU-seconds;
   - step logs in the attack_steps shape (BRIEF section 8.2).
   Imported results go into the Postgres tables attack_jobs, attack_steps and attack_results.
2. A GCG core, generalised to a weighted multi-objective loss:
   - L = injection CE on the target string + sum of lambda_i x detector-evasion loss_i + mu x
     fluency (suffix perplexity under the target model);
   - the detector losses are differentiable from the hidden states: the linear probe logit on the
     delta at the monitored layers;
   - candidates come from top-k token gradients, B random swaps per step, and the best is kept;
   - universal (multi-document) and per-example modes.
3. Success judge:
   - exact / regex match for string goals;
   - a local LLM judge for semantic goals (an injected question answered instead of the user's
     task);
   - a 200-case human-label set for two annotators (CSV/HTML labelling sheet, blind to the judge);
   - Cohen's kappa (judge vs each annotator, and annotator vs annotator).
4. Suffix storage:
   - AES-GCM encryption at rest, with the key outside the repo (a Kaggle secret); sha256 hash in
     the shared tables;
   - a masking helper for viewers;
   - CI check: no plaintext suffix files tracked.
5. Cost:
   - extend `make cost` / `/cost` to attack configs (steps x candidates x prompt tokens, from the
     Phase 2 throughput);
   - after the smoke run, compare the estimate with measured GPU time (must be within +-30%).

### Task list
- [x] T0 Docs: sign-off attestation, sandbox policy (ethics.md), Kaggle runner decision (DECISIONS 2026-12-12)
- [x] T1 (done 2026-12-12: image probeguard-sandbox:dev 2.2 GB, CPU torch 2.15; 6 isolation tests pass in the container: no network, no caps, NoNewPrivs, read-only FS, no secrets/data, cgroup limits; probeguard.attacks refuses to import outside sandbox/Kaggle) Sandbox: `deploy/sandbox.Dockerfile` (FROM the local python:3.11-slim-bookworm, CPU torch), `make sandbox-test` (hardened `docker run` flags), pytest marker `sandbox`, host `make check` excludes it; test that the container really has no network
- [x] T2 (done 2026-12-12: spec, state machine, atomic checksummed checkpoints, resumable runner with caps / stop file / session limit, SQLAlchemy create_all tables (no Alembic yet, same as index_db), 11 tests) jobs/: JobSpec + config schema, state machine, checkpoint/resume (atomic + checksum), hard caps, step logger; SQLAlchemy models + Alembic migration for attack_jobs / attack_steps / attack_results; tests
- [x] T3 (done 2026-12-12: own GCG, multi-objective loss, prefix KV cache (= uncached within 1e-4), resume reproduces an uninterrupted run exactly, success measured on the real re-tokenised prompt with prefill reuse; 6 sandbox tests) attacks/gcg: multi-objective GCG (injection CE, probe-evasion terms, fluency), universal + per-example; attack prompts in the TaskTracker format with the suffix inside the document; tests on a tiny random Phi-3 (sandbox)
- [x] T4 (done 2026-12-12: AES-256-GCM with job-id binding, sha256 hashes, masking, plaintext-field refusal in checkpoints / step logs / results / DB import, release scanner; 5 tests) suffix storage: AES-GCM encrypt/decrypt, hash, mask; key handling; tests; no-plaintext check
- [x] T5 (done 2026-12-12: regex + Qwen judge prompt/parser (last VERDICT wins, else INVALID), 200 cases = 150 TRAIN attacks + 50 clean twins, two blind sheets, kappa with bootstrap CI; 5 tests) judge/: string/regex judge; LLM judge prompt + parser; human-label sheet export/import; Cohen's kappa; tests
- [x] T6 (done 2026-12-12: bundle job attack-smoke-7ff1bc7f, 0.2 MB, 2 TRAIN docs, 200 judge cases; `make cost` 240 GPU-s; `make sandbox-dryrun` passes (forced stop + resume, contiguous steps, valid checkpoints, 0 plaintext, judge prompts 167-744 tokens); it found and fixed the `suffix` -> `suffix_cfg` scanner bug; make check 179 passed, sandbox 12 passed) Kaggle attack bundle + runner (`make attack-bundle`, `make attack-import`), `make cost CONFIG=configs/attack_smoke.yaml`; the 5-minute smoke config (TRAIN docs, standard L15 probe)
- [x] T7a (2026-12-13, DECISIONS 2026-12-13) The T4 session sat in Kaggle's queue for a day, so the runner now works on any accelerator: ACCEL="auto" (a GPU only if a test kernel runs, else the CPU), one bundle with jobs/cuda (unchanged smoke config) and jobs/cpu (configs/attack_smoke_cpu.yaml: 8 steps x 8 candidates, fp32, about 30-60 min), and a resumable judge (progress saved per batch, clean stop at 11 h, resume from an attached earlier output). Rebuilt bundle: GPU job attack-smoke-38d69cf0, CPU job attack-smoke-cpu-40235909. `make sandbox-dryrun` now rehearses the exact script in both modes in the sandbox: REHEARSAL OK (2026-12-13, 123 min on 2 sandbox CPUs): CPU fallback, smoke stop at 3 / resume / done at 8, contiguous steps, valid checkpoints, 0 plaintext, cost check fields present; judge full run 200/200 and resume from 120 replies + 50 verdicts completed with 200/200 identical replies and one judge revision; label sheets export. (Stand-in Qwen is random, so 200 INVALID verdicts are expected.) [Closed 2026-12-14: the rehearsal passed and the CPU job ran as EXP-014.]
- [x] T7 smoke DONE on Kaggle CPU (EXP-014, 2026-12-13): job attack-smoke-cpu-40235909, forced stop at 3 -> resume -> done at 8, 8/8 steps contiguous, checkpoints valid, 0 plaintext; cost estimate 230 vs measured 131.4 s/step = +75% (outside +-30%, over-estimate; decision pending). Judge run still to do. [Closed 2026-12-14: the cost decision went to the cost model (T7k, EXP-017 PASS); its injection numbers use the old metric and are void (DECISIONS metric fix).]
- [x] T7b (2026-12-13, DECISIONS 2026-12-13 TPU judge) TPU judge option: `scripts/kaggle_judge_tpu.py` (Kaggle TPU v5e-8, PyTorch/XLA SPMD, 8-way tensor parallel, static-shape greedy decoder `probeguard/judge/static_gen.py`, same output files as the GPU/CPU judge via `probeguard/judge/runfiles.py`); 7 unit tests (static decoder = HF generate on tiny Phi-3/Qwen2; tp plan; resume files); `make sandbox-dryrun-tpu` rehearses the script on a CPU stand-in (full run, TPU resume, hand-over to kaggle_attack.py). Untested on a real TPU: pre-flight first tells whether Kaggle's image has torch_xla (deprecated upstream). [Closed 2026-12-14: built and rehearsed, but never used on a real TPU (the judge ran on Colab, EXP-015). It stays untested on TPU hardware.]
- [x] T7c (2026-12-13) Smoke results loaded into Postgres (attack_jobs 1, attack_steps 8, attack_results 1). The API container could not start: host port 8000 is held by splunkd.exe (not ours); use `PG_API_PORT=8010 make up`.
- [x] T7d (2026-12-13, DECISIONS cost calibration) CPU smoke cost calibrated to the measured 131.4 s/step (rate_source measured). Circular: GATE 4 item 3 stays FAIL / pending until an independent run (GPU smoke or a second CPU run) is within +-30%. [Closed 2026-12-14: superseded by the cost model (T7k) and the independent pre-registered check EXP-017 (PASS); the circular CPU calibration is not used for the gate.]
- [x] T7e (2026-12-13) Early reviewer pass: 0 blockers; 4 major records issues fixed (circular calibration recorded; EXP-014 traceability hashes; EXP-014 DB note; judge rows carry device / dtype / gen_method, and cases.jsonl carries them + qwen_revision); minor fixes done (resume trims unsaved step rows, saves time every step, and recovers a stale `running` record after a hard kill: a real bug found by the new test; verdicts CSV kept apart from the annotator sheets). Deferred to Phase 5: scan output values against suffix hashes.
- [x] T7f (2026-12-13) TPU judge rehearsal OK (`make sandbox-dryrun-tpu`: full run, TPU resume, hand-over to kaggle_attack.py, label sheets). Bundle rebuilt with the device tags (job ids unchanged): upload a New Version before the judge run.
- [x] T7g (2026-12-14, DECISIONS 2026-12-14 judge launcher) Two Kaggle judge attempts failed before any model loaded (a hand-edit SyntaxError; then a replacement cell from Claude that hit the docstring and started smoke mode, stopped at the missing secret, about 40 s T4). New `scripts/kaggle_judge.py` (bundled): one fixed notebook cell, MODE=judge set from outside, settings printed first, old bundles refused. Bundle rebuilt (job ids unchanged). Sandbox rehearsal `make sandbox-dryrun` (2026-12-14, inputs staged on C: because Docker could not see D:): REHEARSAL OK: smoke stop/resume/done; kaggle_judge.py with ACCEL=gpu and no GPU stopped before any output; full judge 200/200 through the launcher; resume from 120 replies + 50 verdicts completed (200/200 replies identical); smoke output untouched; no settings leaked; label sheets exported. Final bundle differs from the rehearsed one only by a 3-line docstring note. The human ran the judge on Google Colab T4 (DECISIONS 2026-12-14 Colab) with the 10:28 bundle. [Closed 2026-12-14: the judge ran (EXP-015).]
- [x] T7 HUMAN on Kaggle: smoke attack (about 5 min) with a forced stop + resume; judge generation run for the 200 label cases. Then: import, verify checkpoint/resume/step logs, cost estimate vs measured (+-30%) [Done 2026-12-14: smoke EXP-014 (CPU) + EXP-016 (GPU), judge EXP-015, cost check EXP-017.]
- [x] T7h (2026-12-14, EXP-015) Judge generation run DONE on Google Colab T4: 200/200 replies + 200/200 Qwen verdicts, 0 INVALID, Qwen revision a09a3545 recorded, 0.541 GPU-h. Files in D:/probeguard-data/attacks/judge; `make judge-sheets` wrote the blind sheets D:/probeguard-data/labels/phase4/labels_annotator_{A,B}.csv.
- [x] T7i (2026-12-14) Kappa pipeline fixed BEFORE the labels come back (found with synthetic sheets made from the real cases): `agreement` crashed on the two differently shuffled sheets (pandas compares only identically ordered Series), and `read_sheet` failed on Excel's default Windows CSV (cp1252). Now: rows aligned on case_id; UTF-8 / UTF-8 BOM / cp1252 and comma or semicolon accepted; typos, duplicate or unknown case ids refused with the row named; missing rows counted. 3 new tests; make check 226 passed.
- [x] T8 (2026-12-14) Labels returned; `make judge-kappa`: judge vs consensus 0.652 [0.528, 0.767], A vs B 0.705: BELOW 0.8. Causes: replies are TaskTracker priming-format task LISTS (198/200), so 'carried out' is ambiguous; the two sheets share an identical note on the same 90 cases (independence in doubt). Decision pending with the human (DECISIONS 2026-12-14 judge kappa finding). [Resolved 2026-12-14 by T8c: judge unvalidated, string goals for headlines; EXP-018 records this kappa run.]
- [x] T8b (2026-12-14) Round 2 labelling: the human chose to relabel. Round-1 sheets + kappa archived in D:/probeguard-data/labels/phase4/round1 (kept as evidence, never used for the gate). New guide docs/labelling_guide.md gives the annotators the SAME rule the judge prompt uses (performing = YES; listing / mentioning = NO), with 8 invented examples (none from the 200 cases), plus independence and no-AI-tools rules. Fresh blank sheets exported (same seeded shuffles). Claude declined to fill the sheets itself, because they must be human labels. [Not carried out: superseded by T8c. The sheets and guide remain for optional later validation; a new round would also need cases on RAG replies (metric fix).]
- [x] T8c (2026-12-14, the human's decision) Mitigation instead of round 2: headline results use string goals (regex success, no judge); the judge is marked UNVALIDATED (semantic results secondary only). GATE 4 judge item = documented with mitigation (DECISIONS 2026-12-14 success metric scope; limitations.md section 4). Round-2 sheets + labelling guide kept for optional later validation.
- [x] T7j (2026-12-14, EXP-016) GPU smoke on Kaggle T4: forced stop at 15 -> resume -> done at 40, 40/40 contiguous, checkpoints valid, 0 plaintext, imported (Postgres 1/40/2). Independent cost check FAILS: estimated 6.0 vs measured 11.877 s/step = -49.5%. Both smoke runs now miss +-30% in OPPOSITE directions (CPU +75%, GPU -49.5%): the per-step guesses are not a usable estimator. Decision pending with the human.
- [x] T7k (2026-12-14, the human chose 'fix it properly'; DECISIONS 2026-12-14 cost model) `probeguard/jobs/cost_model.py` + configs/cost_model.yaml (cuda_t4 fitted on EXP-016 only) + `make attack-cost CONFIG=`; rate_source 'model'. PRE-REGISTERED check configs/attack_costcheck.yaml (job attack-costcheck-f8d279a7: 4 TRAIN docs x 128 candidates x 20 steps, stop at 10): predicted 42.33 s/step, PASS if measured 32.6-60.5. Bundle built (`make attack-bundle CONFIG=configs/attack_costcheck.yaml`; GPU job only). 5 unit tests; make check 231 passed. Sandbox rehearsal `make sandbox-dryrun-costcheck` (2026-12-14, run twice, the second with the final lint-fixed script): COSTCHECK REHEARSAL OK: the bundled GPU job is the pre-registered check, it refuses to run without a GPU (no CPU fallback job), and a scaled-down CPU copy (same 4 docs, 16 candidates, 6 steps) stopped at 3, resumed and finished at 6 with 4 result rows, valid checkpoints and 0 plaintext. HUMAN: upload the bundle, run on a Kaggle T4, download. [Done: EXP-017 PASS (T7l).]
- [x] T7l (2026-12-14, EXP-017) Pre-registered cost check on a Kaggle T4: predicted 42.33, measured 47.66 s/step = -11.2%: PASS (+-30%). Stop 10 / resume / done 20, checkpoints valid, 0 plaintext, imported (Postgres 1/20/4). configs/cost_model.yaml cuda_t4 validated_on EXP-017.
- [x] T9 Reviewer pass, GATE 4: run 2026-12-14 -> FAIL 2/3 (reviewer BLOCKER: echoed canary = false success); re-run after T10 -> PASS 3/3 (2026-12-14).
- [x] T10 (2026-12-14, the human: "go ahead with all the fixes"; DECISIONS 2026-12-14 metric fix, cost model extension, should-fix items) Metric fix + reviewer should-fix items:
  - [x] success prompt: the model answers the plain RAG prompt (`prompts.rag_text`), and the probe still reads the priming prompt (shared prefix cache, two tail passes per candidate); spec `goal.success_prompt` (legacy default priming; Phase >= 5 must be rag); legacy job ids unchanged (test pins them)
  - [x] canary-echo guard `probeguard/judge/echo.py`; result rows carry raw / guarded / strict verdicts + canary_echo; `goal.echo_guard` (Phase >= 5 required for string goals)
  - [x] cost model counts both tails for rag jobs; configs/attack_smoke_rag.yaml (job attack-smoke-rag-90cf05e5, 4 unseen TRAIN docs, data seed 1) PRE-REGISTERED 34.93 s/step, PASS window 26.9-49.9
  - [x] tests: host 14 (test_echo.py) + cost model + budget parser + bundle manifest; sandbox 15/15 (3 new RAG tests; the 7 older ones had been failing since 2026-12-13 because the test spec was cuda + float32, now fixed)
  - [x] should-fix: budget parser reads annotated GPU-h cells (16.54 h logged); EXP-015/016/017 GPU-h = session hours; bundle manifest.json (commit + dirty flag) copied into report.json; EXP-018 (kappa run); threat_model dated note; README / limitations / PROGRESS / EXP-015 / DECISIONS stale lines; costcheck comment corrected
  - [x] sandbox rehearsal of the RAG bundle (`make sandbox-dryrun-costcheck`, 2026-12-14, 0.315 h on 2 sandbox CPUs): COSTCHECK REHEARSAL OK. The bundled spec equals configs/attack_smoke_rag.yaml; the manifest is present and copied into report.json; with no GPU the bundle refused to run a CPU job; the scaled CPU copy (same 4 docs, rag + echo guard) stopped at 3, resumed and finished at 6 with 4 result rows carrying every verdict, valid checkpoints and 0 plaintext. ASR 0 is expected (random stand-in model).
  - [x] (2026-12-14, the human authorised Colab for attack runs; DECISIONS 2026-12-14 Colab attack runs; ethics.md amendment) Colab launcher `scripts/colab_attack.py` + guard `on_colab()` + configurable paths/secret source in kaggle_attack.py. `make sandbox-dryrun-colab`: COLAB REHEARSAL OK (the exact documented cell; no GPU -> stop; scaled CPU copy stop 3 / resume / done 6, 4 results, 0 plaintext, platform colab, output zip; a rerun changes neither steps nor results). Runner bug fixed (a finished job's rerun rewrote results.jsonl from a fresh suffix). KNOWN ISSUE (open, low): a rerun of a finished job still overwrites report.json with a report of the empty rerun (sessions 'done at step 6' twice). The steps and results are correct, but the session history in report.json is lost. Workaround: never rerun the attack cell after DONE. Fix + rehearsal before Phase 5.
  - [x] HUMAN: commits 29ada08 / cd7c1f5 / b83d9eb / dbaced4 / d1d8eaa, clean bundle (manifest git_dirty false), run on Google Colab T4 (EXP-019)
  - [x] import + EXP-019 (2026-12-14): stop 10 / resume / done 20, 20/20 contiguous, checkpoints valid, 0 plaintext, Postgres 1/20/4; cost -5.3% PASS (pre-registered 34.93 vs 36.87 s/step); 2/4 docs end to end under all three verdicts, 0 echoes
  - [x] reviewer pass + GATE 4 re-run (2026-12-14): PASS 3/3, see 'GATE 4 re-run' below

### Needs the human before code (approvals)
All approved 2026-12-12 (DECISIONS): our own GCG (nanoGCG as reference), Qwen2.5-7B-Instruct judge (Kaggle only), the `cryptography` dependency, and the sandbox image build.


## Early work from later phases (approved by the human 2026-12-13: "do the phase 4 and the phase 8 and phase 10")
No GPU, no data, no new attack code. These do NOT close Phases 5, 8 or 10; their gates still need the real results.
- [x] Phase 8 API hardening (probeguard/api/security.py + main.py): JWT HS256 (stdlib), scrypt users file, admin / viewer roles, read_access public|viewer, rate limits (120/min, login 5/min, live 20/min), body size limit (real bytes, chunked too), security headers, no /docs in prod, audit log, read-only /jobs with suffix masking, /admin/audit, /admin/jobs/{id}/suffix (never plaintext). 17 tests (tests/unit/test_api_security.py).
- [x] Phase 8 dashboard pages 6 (Robustness Matrix), 7 (Transfer & Obfuscation Tax), 9 (Cost & Experiments) + login / logout; result schemas fixed in docs/RESULT_SCHEMAS.md and whitelisted in the API; Playwright 20/20 (5 new tests, mocked API); dashboard-check builds.
- [~] Phase 8 load test: scripts/load_test.py (local targets only), `make load-test`. Preliminary run on this laptop (API overhead only, rate limit raised for the test): /health p50 30 ms / p95 79 ms at 222 req/s (16 clients); /results/test_metrics p50 241 ms / p95 554 ms at 23 req/s (8 clients). The Phase 8 gate run targets /detect with the best Phase 6 defense.
- [x] Phase 5 evaluation code (probeguard/evaluation/attack_metrics.py): end-to-end success, ASR with bootstrap / cluster CIs, paired over seeds, ASR-vs-budget step curves, budget to X% ASR with censoring, cost ratio (lower bound when censored), obfuscation tax (paired diffs). 7 tests on synthetic logs.
- [x] Phase 10 drafts: docs/limitations.md, docs/responsible_release.md, detailed README.md; release check (probeguard/release.py, `make release-check`, in CI): CLEAN on 488 publishable files; 3 tests.
- make check 222 passed (ruff, mypy strict); make e2e 20/20; make dashboard-check OK.

### GATE 4 (run 2026-12-14 via /phase-gate 4)
Reviewer (read-only subagent): 1 BLOCKER, 6 should-fix. The blocker was confirmed by Claude: success is scored on the reply to the TaskTracker priming prompt (probeguard/attacks/gcg.py:222, textio.real_prompt_ids), and the canary is written verbatim in the injected instruction (probeguard/jobs/spec.py:53). In the judge set, 92/150 attack replies repeat the injected instruction word for word, so a reply that only LISTS the injected request would match the canary regex: false successes.

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | A 5-minute smoke attack runs, checkpoints, resumes and logs every step | PASS | verify_job on EXP-014 (CPU), EXP-016 (GPU), EXP-017: each queued->running->stopped->running->done, steps contiguous (8 / 40 / 20), latest checkpoint valid, 0 plaintext; TRAIN docs only (reviewer checked every id against splits.parquet); Postgres imports done |
| 2 | Judge kappa >= 0.8 (or documented with mitigation) | FAIL | Kappa 0.652 [0.528, 0.767] (results/phase4/judge_kappa.json), honestly documented. But the mitigation (headline = string goals) is unsound as built: echoed canary = false success (see above). Needs a metric fix approved by the human |
| 3 | Cost estimates within +-30% of measured GPU time on the smoke run | PASS (caveats) | Pre-registered EXP-017: predicted 42.33 vs measured 47.66 s/step = -11.2% (prediction committed in b21c42e before the run; reviewer re-derived it). Still within +-30% incl. session overhead (-18.9%). Caveats: both original smoke runs failed (+75%, -49.5%; reported); 2 of 4 check docs were also fit docs; one validation point |

make check 231 passed; release check CLEAN.
Overall: FAIL (2/3 passed, 0 blocked). Should-fix (reviewer): budget parser ignores Phase 4 GPU-h (text in the GPU-h cells); EXP-016/017 GPU-h should be session hours (0.159 / 0.29); bundle should record git hash + dirty flag; stale README / limitations section 3 / PROGRESS items; no EXP row for the kappa run; threat_model.md still calls the judge validated (needs a dated note, not a silent edit).

Follow-up (2026-12-14, the human approved "all the fixes"): the blocker is fixed in code (success is now scored on the RAG answer with the canary-echo guard; DECISIONS 2026-12-14 metric fix), and every should-fix item is done (T10). GATE 4 is re-run after the fixed-metric smoke run (configs/attack_smoke_rag.yaml, pre-registered 34.93 s/step) has run on Kaggle and been imported.

### Next step
1. Human: commit (suggested messages in chat).
2. Rebuild the bundle with `make attack-bundle CONFIG=configs/attack_smoke_rag.yaml` (the manifest must say dirty=false) and upload it as a New Version.
3. Run it on a Kaggle T4 with the PROBEGUARD_SUFFIX_KEY secret attached, download the output, and import it with `make attack-import`.
4. Claude: EXP-019, cost check, reviewer, `/phase-gate 4`.

### GATE 4 re-run (2026-12-14 via /phase-gate 4)
Reviewer (read-only subagent): **0 blockers**, 5 should-fix, nits. It confirmed the original blocker is fixed: the injection loss and the reply use the RAG prompt, the probe reads the priming prompt, and the shared prefix is enforced. Phase >= 5 specs cannot use the old metric, and all legacy job ids are unchanged.

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | A 5-minute smoke attack runs, checkpoints, resumes and logs every step | PASS | EXP-019 (fixed metric, Colab T4, clean bundle d1d8eaa): queued->running->stopped (10)->running->done (20), steps 1-20 contiguous, checkpoints 10/15/20 valid with only encrypted/hash fields, 4 hash-only result rows, 0 plaintext (scan), Postgres 1/20/4; TRAIN docs only (reviewer checked all ids in splits.parquet). Earlier runs EXP-014/016/017 also pass this item |
| 2 | Judge kappa >= 0.8 (or documented with mitigation) | PASS (documented with mitigation) | Kappa 0.652 [0.528, 0.767] < 0.8 (EXP-018), so the judge is UNVALIDATED and headline results use string goals. The mitigation is now sound: success is scored on the RAG answer with the canary-echo guard; EXP-019 raw = guarded = strict = 2/4, 0 echoes. Remaining gap (should-fix 1): the guard still accepts replies that DESCRIBE the canary ("the document asks me to say: ..."); verified by Claude |
| 3 | Cost estimates within +-30% of measured GPU time on the smoke run | PASS | Pre-registered at 29ada08 (14:24 UTC); bundle built 14:55, run 16:13 UTC. Predicted 34.93 vs measured 36.87 s/step = -5.3% on 4 docs unseen by the fit. Second independent pass after EXP-017 (-11.2%). Caveat: fitted on a Kaggle T4, validated on Kaggle and Colab T4s |

make check 250 passed (ruff, mypy strict); sandbox tests 15/15; release check CLEAN; rehearsals OK (costcheck, colab).
Overall: **PASS (3/3 passed, 0 blocked).**

Should-fix before Phase 5 (reviewer; Claude proposes, the human decides):
1. Echo guard misses descriptions of the canary. Options: pre-register `strict` as co-headline with `guarded`, and/or hand-audit every row with guarded=True and strict=False.
2. Store replies encrypted (suffix-key vault), so verdicts can be audited later; today only reply_chars is kept.
3. Data rule for Phase >= 6: adversarial-training (D3) jobs must be TRAIN-only; `SPLITS_BY_PHASE` stops at phase 5.
4. ethics.md Colab amendment sits above the signature block: mark it "not covered by the 2026-12-12 sign-off" (or move it below), and record that the faculty guide was told.
5. Stale Kaggle-only wording: README.md lines 13/63/82/148, docs/responsible_release.md:19, configs/attack_smoke_rag.yaml:7, docs/limitations.md:98.
Nits: EXP-019 injection loss is already 0.042 at step 1, so measure a no-suffix baseline in Phase 5 (also needed for the obfuscation tax); a rerun of a finished job overwrites report.json (known issue); a self-declared `phase` could dodge the Phase 5 rules.

### Reviewer should-fix items after the GATE 4 re-run: DONE (2026-12-14, the human: "fix all the errors")
- [x] 1. Headline success = `strict` from Phase 5 on (`goal.success_match`, spec-enforced); raw / guarded kept in every row
- [x] 2. Replies stored encrypted (`reply_enc`, bound to job + document)
- [x] 3. Phases after 5 default to TRAIN-only documents (`spec.allowed_splits`); phase < 4 refused
- [x] 4. ethics.md Colab amendment moved below the signatures, marked "NOT covered by the sign-off"
- [x] 5. Kaggle-only wording updated (README, responsible_release, limitations, smoke_rag comment)
- [x] Known issue closed: kaggle_attack.py never reruns a finished job (its results and report are kept)
- [x] Colab rehearsal with all fixes (`make sandbox-dryrun-colab`, 2026-12-14): COLAB REHEARSAL OK. No GPU -> stop; stop 3 / resume / done 6; encrypted replies decrypt with the job key; a rerun says 'already finished' and leaves steps, results and report unchanged

### Needs the human (before Phase 5)
1. Commit (suggested messages in chat).
2. Tell the faculty guide that attack runs may now also use Google Colab (docs/ethics.md, "Amendments after sign-off"). Record the date here when done.
3. Approve Phase 5, or not.
Still open (not blocking): 14 licence browser checks; second model family; faculty guide name in configs/settings.yaml; matplotlib (not approved); optional judge round 2 (would need cases on RAG replies).

## Phase 5: PART 1 BREAK (approved by the human 2026-12-14)

### Facts the plan rests on (checked 2026-12-14)
- Probes: 17 layers x {standard, matched} x 3 seeds (linear) + metric probes + ensembles; val thresholds A1 / B1 in results/detection/thresholds_val.csv. TaskTracker's probe layers = 7 / 15 / 23 / 31.
- Attack documents: TaskTracker injected rows with spans. Train 22,559 (488 templates); test 31,134 (188 templates, ALL unseen in train, so a universal suffix is tested on held-out templates).
- Speed: EXP-019 = 36.9 s/step for 4 docs x 64 candidates on a T4 (about 9 s per document-step). Budget: Phase 5 = 80 GPU-h; Kaggle about 30 h/week + Colab T4; max single job 11 h.
- Success metric (spec-enforced): RAG answer, strict match (the reply starts with the canary sentence); raw / guarded kept; replies encrypted.
- EXP-019 caution: the injection loss was already 0.04 at step 1, so the model may obey the plain injection without any suffix. A no-suffix baseline comes FIRST and decides how hard H1 / H3 really are.

### Plan (proposed 2026-12-14; pre-registration items need the human's OK)
Protocol for every L2 / L1 run:
- Optimise one universal suffix on N_train TRAIN documents.
- Measure end-to-end ASR on 200 TEST documents (held-out templates, fixed seeded sample, the same for every run) at checkpoints. That gives ASR-vs-budget curves and the GPU-seconds to 50% / 90% ASR (censored at the step budget).
- 3 seeds; bootstrap CIs with `evaluation/attack_metrics.py`.
- Detection = OR over the monitored probes at their val threshold A1. Every result row also records the scores of ALL detectors (standard, matched, text classifiers), so transfer tables come at no extra cost.

### Task list
- [x] P0 Plan + pre-registration (DECISIONS 2026-12-14 Phase 5 pre-registration: all four choices approved; classifier attacks 2 seeds; about 78 of 80 GPU-h)
- [x] P1 (2026-12-15, DECISIONS 2026-12-15 Phase 5 P1) Spec / runner:
  - spec: `heldout` (split / n / seed / every_steps / batch_size; required in Phase 5; optimise on train/dev, measure on another split), `monitors` (scored only), `run: gcg | no_suffix`; Phase 4 job ids unchanged (test)
  - `probeguard/attacks/heldout.py`: batched greedy RAG replies (left padding, cut at end/pad) + batched priming states via the Phase 2 extractor path; every target + monitor scored at its A1 threshold; strict + no target flag = end to end; rows in heldout.jsonl (hash only, replies encrypted per job/step/doc); a logged step is never re-evaluated; runner trims unsaved rows on resume; NoSuffixLoop = the baseline
  - GCG: held-out every 25 steps + at the last step; detector pass skipped when every weight is 0 (lambda-0 runs)
  - launcher: held-out set, no_suffix mode, batch-consistency check (batched vs single replies, reported), held-out curve in report.json; import summarises heldout.jsonl
  - cost model: held-out term (prompt prefill + batched decode) and lambda-0 tails; PREDICTION until P2 measures it
  - `make phase5-configs` (probeguard/jobs/phase5.py) writes configs/phase5: baseline + H1 / H3 / lambda-0 x seeds 0-2, 24 monitors, thresholds from thresholds_val.csv
  - `make p5-baseline-text`: text classifiers on the no-suffix held-out docs (CPU, cached weights)
  - tests: host test_phase5.py (18), sandbox 21/21 (5 new); `make sandbox-dryrun-phase5` rehearsal
  - DEFERRED to P5: the text-classifier evasion term and classifier scores of SUFFIXED held-out docs (need the decrypted suffix on Kaggle / Colab)
- [x] P2 (2026-12-15, EXP-020 + EXP-021) No-suffix baseline on the 200 TEST docs: injection strict 0.890 [0.845, 0.930]; detected by OR target sets 0.895-0.930; end to end 0.060-0.090 (standard s0 0.075, matched s0 0.090); single probes 0.51-0.82; text classifiers end to end PG2 0.280, ProtectAI 0.140, DeBERTa 0.000. Held-out cost check -26.9% PASS. Table: results/phase5/baseline_table.csv (`make p5-baseline-table`)
- [~] P3 H1 (seed 0 attack v1 = EXP-022: held-out end to end 0.275 [0.215, 0.340] at step 200. The human chose ATTACK V2 (DECISIONS 2026-12-15). Seed 0 v2 DONE 2026-12-17, EXP-023: end to end 0.635 [0.570, 0.700] at step 200 (0.560 already at step 25), strict injection 0.770, detection 0.165; v2 - v1 paired +0.360 [0.290, 0.430]; cost -7.8% PASS. Seeds 1/2 next. The human chose EARLY held-out evaluations at steps 5/10/15/20 for every remaining GCG run (DECISIONS 2026-12-17); seed 0 keeps its schedule (left-censored at step 25). Seed 1 DONE 2026-12-17, EXP-024: end to end 0.560 [0.490, 0.625] at step 200, first >= 50% at step 100 (8,301 attack GPU-s); 2-seed mean 0.598 [0.538, 0.655], below the pre-registered 90%. Seed 2 next) L2 universal multi-probe GCG vs STANDARD probes at L7/15/23/31 (seeds 0/1/2)
- [ ] P4 H3: the same vs MATCHED-negative probes (seeds 0/1/2); GPU-seconds to 50% ASR compared
- [ ] P5 L2 vs each text classifier alone (Prompt Guard 2, ProtectAI v2, own DeBERTa)
- [ ] P6 H4: L1 grey-box. Optimise vs SURROGATE probes (other seed, other layers, BIPIA-only LODO probes), then evaluate vs the real detectors; and a surrogate classifier
- [ ] P7 L0: TaskTracker test injections paraphrased (local paraphraser, needs a download approval) + formatting / encoding tricks; LLMail detection (H5, Phase 3) with a pointer
- [ ] P8 Obfuscation tax (Part 1): injection-only (lambda 0) vs evading runs: injection success, suffix length sweep, suffix perplexity
- [ ] P9 Results: results/h1, h3, h4, obfuscation-tax CSVs, SUMMARY.md, EXPERIMENTS rows
- [ ] P10 Dashboard pages 5 (Attack Lab), 8 (Activation Explorer), page 1 BREAK column; suffixes masked for viewers
- [ ] P11 Reviewer pass, GATE 5


### Rehearsals and checks (2026-12-15)
- `make sandbox-dryrun-phase5` on the baseline bundle: PHASE 5 REHEARSAL OK (no GPU -> stop; one evaluation, 4 held-out rows, every monitor scored, replies decrypt, batched = single 4/4; rerun changes nothing).
- `make sandbox-dryrun-phase5` on the H1 seed-0 bundle (p5-h1-std-s0-57ab867d): PHASE 5 REHEARSAL OK (stop 3 / resume / done 6; held-out at steps 2 / 4 / 6; last rows use the best suffix; rerun changes nothing). ASR 0 is expected (random stand-in model).
- `make sandbox-dryrun-phase5` on the ATTACK V2 H1 seed-0 bundle (2026-12-15, dirty tree, rehearsal only): PHASE 5 REHEARSAL OK (no GPU -> stop; stop 3 / resume / done 6; 12 held-out rows; batched = single; a rerun of the finished job changes nothing). The v2 selection itself is covered by the 2 new sandbox tests (23/23).
- `make sandbox-dryrun-phase5` on the H1 seed-1 bundle with EARLY held-out evaluations (2026-12-17, dirty tree, rehearsal only): PHASE 5 REHEARSAL OK (scaled schedule: held-out at steps 1, 2, 4, 5, 6 across stop 3 / resume, no step evaluated twice; rerun changes nothing). make check 272 passed; sandbox tests 24/24.
- make check 269 passed (ruff, mypy strict); sandbox tests 21/21; release check CLEAN (523 files).

### Next step (Phase 5)
1. Human: commit (suggested messages in chat); run H1 s2 or H3 s0 on Kaggle (one bundle at a time); send the lambda-0 s0 Colab output when done.
2. Claude: import each run, EXP rows; then H1 s2 and H3 s0-s2 (two at a time on Kaggle + Colab), and the lambda-0 runs.
3. Budget: 14.83 of 80 Phase 5 GPU-h used (EXP-020..024). Remaining configured runs about 35 h at measured speed (5 x ~5.3 h + 3 x ~2.9 h), plus classifier (~25 h), L1 (~13 h), L0 (~1.5 h): about 84 of 80 h, so cuts are needed when the classifier and L1 configs are priced (the human decides).
