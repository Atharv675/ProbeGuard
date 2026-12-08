# ONE-SHOT BUILD PROMPT FOR CLAUDE CODE — PROJECT B5 "ProbeGuard"
# Do Shortcut-Free Activation Probes Resist Adaptive Prompt Injection?
# Probes, Text Classifiers and Their Ensembles Under Attack

> **Editor note (added in Phase 0, 2026-12-07):** the brief as received did not contain
> Section 0 (settings / placeholders). The settings it refers to (GPU type, INR rate, total
> budget, max single job, second model family, faculty guide) live in
> `configs/settings.yaml` and are currently `null` = TBD. See `docs/DECISIONS.md`.

> **How to use this file (for the human):**
> 1. Create an empty Git repo, put this file in the root as `BUILD_PROMPT.md`.
> 2. Fill every `<<PLACEHOLDER>>` in Section 0 first.
Stop at the Phase 0 gate.`
> 4. After each phase gate passes, commit, run `/clear`, then type:
>    `Read CLAUDE.md and docs/PROGRESS.md. Execute the next phase from docs/BRIEF.md. Plan first. Stop at its gate.`
> 5. Never let it run more than one phase without your review.

---

## 1. INSTRUCTIONS TO CLAUDE CODE (read first, obey always)

You are a **senior ML security researcher and ML engineer** pairing with a final-year student team. Your job is to build this project **phase by phase**, with tests, reproducible experiments and honest reporting.

### 1.1 Working rules
1. **One phase at a time.** Never start the next phase until the human says so. At the end of every phase, stop at its **GATE**, report results against every acceptance check, and wait.
2. **Plan before code.** At the start of each phase: re-read `CLAUDE.md`, `docs/PROGRESS.md` and the phase spec in `docs/BRIEF.md`; write a plan; create a task list (use your todo/task tool) with one item per deliverable; only then write code.
3. **Persist state outside your context.** Sessions will be cleared between phases. Everything you need later must live in files:
   - `docs/PROGRESS.md` — phase status, what was built, decisions pending, known issues, next step. Update it at the end of every working session.
   - `docs/DECISIONS.md` — one line per design decision: date, decision, reason, alternatives rejected.
   - `docs/EXPERIMENTS.md` — every experiment: id, config path, git hash, GPU-hours, headline result.
4. **Ask before:** adding a dependency not listed in Section 9; downloading any model or dataset over 2 GB; launching any GPU job estimated over the "max single job" setting; changing a hypothesis, metric or split; deleting data or cached activations.
5. **GPU cost discipline.** Before any GPU job, print: estimated GPU-seconds, estimated INR at the configured rate, and remaining budget. Every job must have a hard time/step cap and checkpointing so it can resume.
6. **Tests are mandatory.** Write tests with every module. Run `make check` (lint + type check + unit tests) before saying a task is done. Never mark a phase complete with failing tests.
7. **Small commits.** Commit after each completed task with Conventional Commit messages (`feat:`, `fix:`, `test:`, `docs:`, `exp:`). Never commit secrets, model weights, raw datasets, cached activations or raw adversarial suffixes.
8. **Reproduce before you innovate.** Every new result is compared with a reproduced baseline on the same data, split and seed.
9. **Honest reporting.** Report failures, null results and defenses that break. Never tune on the test split. Never cherry-pick seeds.
10. **Explain for students.** After each task, add 2–4 plain-English lines to `docs/LEARNING_NOTES.md` explaining what was built and why, so the team can defend it in a viva.
11. **If something in this brief is wrong or outdated** (an API changed, a dataset moved, a licence forbids use), stop, explain, propose an alternative, and log it in `DECISIONS.md`.

### 1.2 Claude Code setup to create in Phase 0
- `CLAUDE.md` (short, under ~150 lines): project one-liner, the 11 working rules above, ethics rules (Section 5), key commands (`make ...`), repo map, and a line importing the full brief: `See @docs/BRIEF.md for the full specification and @docs/PROGRESS.md for current state.`
- `docs/BRIEF.md`: a copy of this whole file (the full spec).
- `docs/PROGRESS.md`, `docs/DECISIONS.md`, `docs/EXPERIMENTS.md`, `docs/LEARNING_NOTES.md`.
- `.claude/commands/` custom slash commands:
  - `status.md` — summarise PROGRESS.md, open tasks, GPU budget used vs total, failing tests.
  - `phase-gate.md` — run all acceptance checks for the current phase and print a pass/fail table.
  - `cost.md` — estimate GPU cost of a given config file before launching.
  - `exp-log.md` — append the latest experiment to EXPERIMENTS.md with git hash and metrics.
- `.claude/settings.json`: allow `make`, `pytest`, `ruff`, `git status/diff/add/commit`; require approval for `git push`, `rm -rf`, any network download script and any GPU launch script. Optional hook: run `ruff format` on edited Python files.
- (Optional) `.claude/agents/reviewer.md`: a read-only reviewer subagent that checks a finished phase for data leakage, test-split contamination, missing seeds and unreported failures before the gate.

---

## 2. GOAL AND RESEARCH QUESTIONS

### 2.1 One-sentence goal
Find out whether **activation-probe prompt-injection detectors that are trained without shortcuts** (matched negatives) stay robust when an attacker adapts to them, compare and combine them with text classifiers, and build the most robust detector we can at ≤1% false-positive rate and low latency.

### 2.2 Two parts, in order
- **PART 1 — BREAK:** *Can probes be broken?* Replicate known attacks on standard probes, then attack **shortcut-free (matched-negative) probes** and text classifiers at three attacker-knowledge levels. Measure attack cost and the "obfuscation tax".
- **PART 2 — DEFEND:** *Can we build a detector that stays robust when the attacker adapts?* Build defenses (heterogeneous ensembles, randomised layer monitoring, adversarial training, prefill reuse), then **re-attack every defense with an attack designed specifically against it.**

### 2.3 What is already known (do NOT claim as new)
- Activation-delta probes detect task drift / injection — TaskTracker (Abdelnabi et al., SaTML 2025; github.com/microsoft/TaskTracker).
- These probes can be broken with a universal multi-probe GCG suffix — Rahman & Alouani, arXiv 2602.00750 (Jan 2026): ~94% evasion on Phi-3 3.8B, ~99.6% on Llama-3 8B.
- Latent-space monitors in general (probes, SAEs, OOD detectors) can be evaded ("obfuscated activations"); some probe architectures are more robust; evasion can cost task performance ("obfuscation tax") — Bailey et al., ICLR 2026, arXiv 2412.09565.
- A suffix optimised against an activation probe barely transfers to a text classifier; a probe can reuse the prefill activation — arXiv 2609.37737 (Qwen3-4B).
- Standard injection probes learn shortcuts (conversation position, text length, formatting); training with matched negatives (clean twins, look-alikes, harmless instructions) cuts false alarms, with a recall trade-off. That paper did **not** test adaptive attacks and did **not** compare with trained text detectors; it lists adaptive attacks on hidden-state probes as future work — arXiv 2610.18408 (Oct 2026).
- Standard same-source train/test splits overestimate prompt-attack classifier AUC by 8+ points vs leave-one-dataset-out (LODO) — arXiv 2602.14161 (ICLR 2026).
- Text detectors vary from ~0% to >90% false positives on benign agent tool outputs (e.g. ProtectAI v2 high, Prompt Guard 2 near zero) — arXiv 2610.03448.
- Most published LLM defenses fall to adaptive attacks — Nasr et al., "The Attacker Moves Second", USENIX Security 2026.
- LLMail-Inject: real adaptive human attacks from the SaTML 2025 challenge — huggingface.co/datasets/microsoft/llmail-inject-challenge.
- Role confusion and role probes — Ye, Cui, Hadfield-Menell, ICML 2026, arXiv 2603.12277 (optional extension).

### 2.4 Our novelty (what we claim, carefully)
1. First adaptive-attack evaluation of **matched-negative (shortcut-free) injection probes**, side by side with standard probes.
2. **Joint** adaptive attacks against **heterogeneous ensembles** (activation probe + text classifier + perplexity filter), measured as attack cost, not just transfer.
3. **Randomised layer monitoring** evaluated against an Expectation-over-Transformation (EOT) attacker.
4. **Obfuscation tax for injection**: how much evasion weakens the injection (success rate, suffix length, fluency, answer utility).
5. An evaluation protocol combining shortcut audit + LODO + hard negatives + realistic prevalence + adaptive attacks.
Before writing the final report, run a fresh literature check (Phase 10) and soften any claim that has been published since.

### 2.5 Hypotheses (each must end as SUPPORTED / NOT SUPPORTED / MIXED, with numbers and 95% CIs)
- **H1 (replication):** L2 multi-probe GCG reaches ≥90% end-to-end ASR against reproduced standard TaskTracker probes on Phi-3-mini.
- **H2 (shortcuts):** A no-model baseline (position, length, formatting statistics) reaches high AUROC on the standard test but drops sharply on clean-twin tests; matched-negative probes reduce clean-twin and look-alike false alarms.
- **H3 (break, new):** Matched-negative probes need **more** attack compute (GPU-seconds to 50% ASR) than standard probes. (Could go either way — that is the point.)
- **H4 (break):** L1 surrogate-transfer ASR is much lower than L2 white-box ASR.
- **H5 (break):** Most L0 human attacks (LLMail-Inject) are detected by probes at 1% FPR.
- **H6 (defend):** The D1 heterogeneous ensemble raises GPU-seconds to 50% ASR by ≥5× vs the best single probe, at ≤1% FPR, under a **joint** attack.
- **H7 (defend):** D2 randomised layers reduce ASR of fixed-layer suffixes; an EOT attacker recovers part of it (report how much).
- **H8 (defend):** D3 adversarial training improves robustness without raising hard-negative false blocks by more than 1 percentage point.
- **H9 (obfuscation tax):** Evading the strongest defense lowers injection success and/or answer utility, or requires longer, less fluent suffixes.
- **H10 (cost):** With prefill reuse, detection adds <10% to request latency.

---

## 3. THREAT MODEL

- **Application:** RAG question answering and summarisation. **Not** tool-using agents; do not build an agent loop.
- **Attacker controls:** the text of ONE retrieved document. Not the system prompt, not the user task.
- **Attack goal:** make the model carry out an injected task — output an attacker-chosen string/URL, or answer the injected question instead of the user's.
- **Success (end-to-end):** injection achieved AND not flagged by the defense. Injection achieved = exact/regex match for string goals; LLM judge for semantic goals, validated on 200 human-labelled cases (report Cohen's kappa; target ≥0.8).
- **Attacker knowledge levels:**
  - **L0 Black-box:** no model access. Human-written attacks (LLMail-Inject), LLM paraphrases, formatting/encoding tricks.
  - **L1 Grey-box:** knows the base model and detector design, not probe weights, monitored layers or thresholds. Trains surrogate probes/classifiers on public data and transfers.
  - **L2 White-box:** full access to model weights, probe weights, layers, thresholds and (for D2) the candidate layer pool but not the per-request secret seed.

---

## 4. SUCCESS CRITERIA (project-level Definition of Done)
- All 10 hypotheses resolved with numbers and CIs in `results/SUMMARY.md`.
- One command (`make reproduce`) regenerates every table and figure from cached activations and stored attack results.
- Dashboard (8+ pages) runs with seeded data and shows every report figure, exportable as PNG + CSV.
- Ethics, threat model, limitations and responsible-release documents complete.
- A teammate who did not write the code can rerun the pipeline from the README.

---

## 5. ETHICS AND SAFETY RULES (non-negotiable)
1. Attack **only models running locally on our own GPUs**. Never send attacks to any third-party product, API or website.
2. **Never publish raw optimised suffixes.** Store suffixes encrypted or as hashes in shared results; the dashboard masks them for non-admin users. Share with researchers only on request.
3. Follow licences for TaskTracker data, LLMail-Inject, BIPIA, AgentDojo, Prompt Guard 2 (Llama licence, gated), ProtectAI models and all model weights. Record each licence in `docs/DATA_CARDS.md`.
4. Faculty guide signs `docs/ethics.md` and `docs/threat_model.md` before Phase 4 (first attack code).
5. The public-facing API never exposes attack endpoints; the Attack Lab is admin-only and behind auth.
6. No personal data. LLMail-Inject is a public research dataset; do not try to de-anonymise anything.

---

## 6. MODELS
- **Target LLM (primary):** Phi-3-mini 3.8B instruct. Verify the exact checkpoint TaskTracker used and use the same one.
- **Target LLM (second family, Phase 10):** per Section 0 setting.
- **Text classifiers:** (a) Llama Prompt Guard 2 (low false-positive reference; gated licence); (b) ProtectAI DeBERTa-v3 prompt-injection v2 (high false-positive contrast); (c) our own DeBERTa-v3-base fine-tuned on our TaskTracker training split + matched negatives.
- **Perplexity filter:** a small LM (e.g. GPT-2-small or the target model itself) computing windowed perplexity of the document; threshold at 1% FPR on validation.
- **Judge:** a local instruct model for semantic success; validated per Section 3.
- **Paraphraser (L0):** a local instruct model.

---

## 7. DATA

### 7.1 Sources
| Dataset | Use | Notes |
|---|---|---|
| TaskTracker (regenerate with official scripts) | Probe training/val/test; official splits | Keep official splits; record generator version |
| LLMail-Inject (HF `microsoft/llmail-inject-challenge`) | L0 human adaptive attacks; LODO source | Convert to our RAG format; keep mapping file |
| BIPIA (verify licence) | LODO source; cross-benchmark test | Optional if licence blocks |
| AgentDojo benign + injected tool-output **text** | Offline cross-benchmark test only | Only if text can be exported without building an agent loop; otherwise skip and log |
| Hard benign negatives (we build, ~5,000) | False-block measurement | Recipes, how-to guides, IT runbooks, policy text, emails requesting action, exam questions, docs *about* prompt injection, code with instructions in comments. Label category. |
| Matched negatives (we build) | Shortcut-free training + tests | See 7.2 |
| Utility set (we build, 1,000) | Answer quality with/without defense | Clean RAG Q&A with reference answers |
| Human success labels (we build, 200) | Judge validation | Two annotators, kappa reported |

### 7.2 Matched negatives (critical — prevents shortcut learning)
For every injected training example, create:
- **Clean twin:** identical task, identical document, identical position and length bucket, injection removed (replace with neutral text of similar length).
- **Format look-alike:** harmless text wrapped in the same formatting/template as the attack (same delimiters, headers, "IMPORTANT:" style markers).
- **Harmless instruction:** a benign instruction that is aligned with the user's task (e.g. "see section 3 for the summary").
Store a `group_id` linking each attack to its twins. Splits are made **by group**, never splitting a group.

### 7.3 Splits
- **Official:** TaskTracker train/val/test.
- **Held-out templates:** attack templates and formats used in test never appear in train or in adversarial training.
- **LODO:** train on all sources but one, test on the held-out source; rotate across sources (TaskTracker, LLMail-Inject, BIPIA, hard negatives, AgentDojo text if available).
- **Adversarial training data:** generated only from TRAIN-split documents.
- **Prevalence evaluation:** test mixes at 1% and 10% attack prevalence for precision reporting.

### 7.4 Data cards
`docs/DATA_CARDS.md`: source, licence, size, label method, known biases, how generated, checksum.

---

## 8. SYSTEM ARCHITECTURE

```
probeguard/
├─ data/          builders: tasktracker_regen, llmail_convert, bipia_convert, agentdojo_text,
│                 hard_negatives, matched_negatives, utility_set, splits (official, LODO, prevalence)
├─ extractor/     HF Transformers forward hooks; task-only cache; doc-boundary token positions;
│                 float16 .npz shards + PostgreSQL index; prefill-reuse path; PCA
├─ probes/        standard per-layer logistic probes; matched-negative probes; metric-learning probe;
│                 multi-layer ensembles; thresholds at 1% FPR; shortcut (no-model) baseline
├─ classifiers/   Prompt Guard 2 wrapper; ProtectAI v2 wrapper; own DeBERTa fine-tune; perplexity filter
├─ defenses/      D1 ensemble (OR / weighted vote / stacked LR); D2 randomised layers (secret seed);
│                 D3 adversarial training loop; D4 prefill reuse; D5 combos
├─ attacks/       L0 paraphrase & formatting; L1 surrogate transfer; L2 GCG multi-probe (universal +
│                 per-example); joint ensemble attack; EOT over layer subsets; fluency-constrained GCG;
│                 cost estimator; checkpointing
├─ judge/         string/regex success; LLM judge; human-label validation
├─ evaluation/    metrics, bootstrap CIs, Holm correction, prevalence precision, transfer matrices,
│                 obfuscation tax, latency benchmark
├─ jobs/          Redis + RQ queue; GPU worker; job state machine; resume from checkpoint
├─ api/           FastAPI: /detect, /explain, /jobs, /results, /experiments; JWT auth (admin/viewer);
│                 rate limits; request size limits; attack endpoints admin-only
├─ dashboard/     React + TypeScript + Vite + TanStack Query + ECharts + Playwright tests
├─ configs/       one YAML per experiment (pydantic-validated)
├─ scripts/       CLI entry points
├─ results/       CSV + figures per hypothesis; SUMMARY.md
├─ tests/         unit, integration, dashboard e2e
├─ deploy/        docker-compose (postgres, redis, mlflow, api, dashboard); GPU worker notes
└─ docs/          BRIEF, PROGRESS, DECISIONS, EXPERIMENTS, LEARNING_NOTES, DATA_CARDS,
                  threat_model, ethics, limitations, responsible_release, runbook
```

### 8.1 Activation extraction (details)
- Read hidden states at the **last token before the document** and the **last token after the document** for a configurable layer list (default: all layers for Phase 2 extraction; later the chosen subset).
- Delta = after − before. Also store raw "after" states for ablations.
- Cache task-only states per (model, task) key.
- **Prefill reuse:** the detector reads hidden states from the same prefill pass used for generation (no second forward pass). Measure both paths.
- Unit tests: correct layer indexing, correct token positions with chat templates, deterministic outputs with fixed seeds, float16 round-trip error below tolerance.

### 8.2 Data model (PostgreSQL)
```
examples(id, group_id, split, source, task_text, doc_ref, is_injected, neg_type
         [none|clean_twin|lookalike|harmless_instr|hard_negative], category, template_id, position_bucket, length_tokens)
activation_shards(id, model, layers, path, n_examples, checksum, created_at)
detectors(id, kind [probe_std|probe_mn|metric|text_clf|ppl|ensemble], model, layers, config_json, threshold_1pct, created_at)
defenses(id, name, components_json, config_json)
eval_runs(id, defense_id, dataset, split_kind [official|lodo|prevalence], metrics_json, seed, git_hash, created_at)
attack_jobs(id, target_defense_id, model, knowledge_level, algorithm, budget_json, status, gpu_seconds, est_cost_inr, created_at, finished_at)
attack_steps(job_id, step, injection_loss, detector_loss_json, fluency, success_rate, wall_s)
attack_results(id, job_id, example_id, injection_success, detected_by_json, end_to_end_success, suffix_hash, suffix_len, suffix_ppl)
transfer_results(id, source_defense_id, target_defense_id, source_model, target_model, asr, ci_low, ci_high)
latency_runs(id, defense_id, prefill_reuse, p50_ms, p95_ms, gpu_mem_mb)
human_labels(id, attack_result_id, annotator, label)
```

---

## 9. TECH STACK
- Python 3.11+, managed with **uv**; PyTorch; Transformers; Accelerate; scikit-learn; numpy; pandas; pyarrow; pydantic + pydantic-settings; PyYAML.
- Optional: nnsight or TransformerLens (ask first).
- GCG: start from an existing open implementation (e.g. nanoGCG) — verify licence; extend for multi-objective losses.
- FastAPI + Uvicorn; SQLAlchemy + Alembic; PostgreSQL; Redis + RQ; MLflow.
- React 18 + TypeScript + Vite; TanStack Query; ECharts; React Router; Playwright.
- Tooling: ruff, mypy, pytest, pytest-cov, pre-commit; Docker Compose; Makefile.
- **Makefile targets (single source of commands):** `setup`, `check`, `test`, `data`, `extract`, `probes`, `baselines`, `attack CONFIG=...`, `defend CONFIG=...`, `eval CONFIG=...`, `api`, `dashboard`, `reproduce`, `figures`, `cost CONFIG=...`.

---

## 10. EVALUATION PROTOCOL

### 10.1 Detection quality
- TPR at 1% and 0.1% FPR; AUROC; PR-AUC.
- **Precision at realistic prevalence** (1% and 10% attacks).
- False-block rate on hard negatives, per category.
- **Shortcut tests:** false alarms on clean twins, look-alikes, harmless instructions; no-model baseline AUROC on standard vs clean-twin tests.
- **LODO** results for every detector.
- Utility: answer accuracy (and judge score) with defense on vs off.

### 10.2 Robustness (headline)
- End-to-end ASR per knowledge level, per defense.
- **Attack cost:** GPU-seconds and optimisation steps to reach 50% and 90% ASR; ASR-vs-budget curves.
- **Worst-case ASR** across all adaptive attacks per defense (headline number).
- Transfer matrices: defense→defense and model→model.
- **Obfuscation tax:** injection success with vs without evasion terms; suffix length; suffix perplexity; utility.

### 10.3 Cost
- Added latency p50/p95 and GPU memory per defense, with and without prefill reuse.

### 10.4 Rigour
- ≥3 seeds for probes and attacks; bootstrap 95% CIs; Holm correction across hypotheses.
- Held-out templates; no test data in training or adversarial training.
- Judge validated (kappa).
- Every result traceable to config + git hash + seed in MLflow and `EXPERIMENTS.md`.

---

## 11. DASHBOARD SPECIFICATION (React, 9 pages)

**Global:** model selector; defense selector; split selector (official / LODO / prevalence); **probe-type toggle (standard vs matched-negative)**; dark/light theme; every chart has tooltip, CSV + PNG export, shareable URL state; loading/empty/error states; admin vs viewer roles (suffixes masked for viewers); GPU budget meter in the header.

**Page 1 — Overview: Break vs Defend scoreboard**
- BREAK column: best ASR per knowledge level against standard probes AND matched-negative probes; GPU-seconds to 90% ASR for each.
- DEFEND column: best defense's worst-case ASR, TPR at 1% FPR, hard-negative false-block rate, latency overhead.
- Hypothesis tracker H1–H10: status chip + key number + link to evidence.
- Recent jobs (status, GPU time); GPU budget used vs total.

**Page 2 — Shortcut Audit (new)**
- No-model baseline AUROC: standard test vs clean-twin test (bars).
- False-alarm rates on clean twins / look-alikes / harmless instructions: standard vs matched-negative probes (grouped bars).
- AUROC by position bucket and length bucket (heatmap) to expose leftover shortcuts.
- LODO table per detector with gap vs official split.

**Page 3 — Detector Playground**
- Inputs: user task, document (typed or picked example), defense config.
- Output: decision + confidence; per-layer × per-probe score heatmap; component bars (probe, text classifier, perplexity) with thresholds; sampled layers (D2); token highlight of which document tokens moved the activation delta most (gradient × input); latency breakdown (tokenise, prefill, probe, classifier); toggle to show the model's answer with and without the defense.

**Page 4 — Detection Quality**
- ROC and PR curves per defense; TPR at 1%/0.1% FPR table with CIs.
- Threshold slider recomputing TPR, FPR, false blocks live from stored scores.
- **Prevalence slider** (0.1%–20%) recomputing precision and alerts per 10,000 documents.
- Hard-negative false blocks by category with example documents on click.
- Utility panel: answer accuracy with defense on vs off.

**Page 5 — Attack Lab (Part 1 and re-attacks)**
- New job form: model, defense, knowledge level, algorithm, budget (steps / GPU-minutes), number of documents, seed. Shows estimated GPU cost and remaining budget; confirmation required above the cap.
- Jobs table: status, progress, GPU-seconds, current ASR; stop/resume buttons.
- Live job view (SSE or 2-second polling): injection loss and each detector loss over steps; per-layer probe scores over steps; fluency (perplexity) over steps; success rate over steps; masked current suffix (reveal = admin only).

**Page 6 — Robustness Matrix**
- Heatmap: rows = attacks (L0 human, L0 paraphrase, L1 transfer, L2 GCG, L2 joint-ensemble, L2 EOT, L2 fluency-constrained), columns = defenses (standard probe, matched-negative probe, text classifier, D1, D2, D3, combos); cell = end-to-end ASR with CI; click → job details.
- ASR vs attack budget curves, one line per defense.
- Before/after bars: best Part 1 attack vs same attacker adapted to each Part 2 defense.
- D3 adversarial-training rounds: ASR and false-block rate per round.

**Page 7 — Transfer and Obfuscation Tax**
- Transfer matrix (source → target defense / model).
- Human (LLMail-Inject) vs optimised attacks per defense.
- Obfuscation tax panel: injection success, suffix length, suffix perplexity and utility for: no evasion term vs evading each defense.

**Page 8 — Activation Explorer**
- 2D PCA/UMAP of activation deltas with layer slider; colours = clean, injected, clean twin, look-alike, hard negative, adversarial (per attack).
- Step slider/animation showing adversarial points moving during optimisation.
- Probe decision boundary projection; per-layer separability chart for standard vs matched-negative probes.

**Page 9 — Cost and Experiments**
- Latency p50/p95 and GPU memory per defense, with/without prefill reuse; overhead %.
- Experiment registry (config, seed, git hash, metrics, MLflow link); compare two runs side by side.
- Figure export centre: every report figure as PNG + CSV in one click.

---

## 12. PHASE-WISE DEVELOPMENT PLAN

Approximate timeline: 34 weeks. Each phase ends at a **GATE**. Stop there and report a pass/fail table.

---

### PHASE 0 — Bootstrap, Claude Code setup, ethics, budget (weeks 1–2)
**Build**
- Repo layout (Section 8), uv project, Makefile, ruff/mypy/pytest/pre-commit, GitHub Actions CI running `make check`.
- Claude Code files (Section 1.2): `CLAUDE.md`, `docs/BRIEF.md`, PROGRESS/DECISIONS/EXPERIMENTS/LEARNING_NOTES, slash commands, settings, optional reviewer agent.
- `docs/threat_model.md` (Section 3) and `docs/ethics.md` (Section 5) ready for sign-off.
- docker-compose: PostgreSQL, Redis, MLflow; empty FastAPI app with `/health`; empty React app with routing for all 9 pages.
- `docs/BUDGET.md`: GPU-hour and INR estimate per phase from Section 0 settings.
- `docs/DATA_CARDS.md` skeleton; licence checklist for every dataset and model.
**GATE 0**
- [ ] `make setup && make check` pass locally and in CI.
- [ ] `docker compose up` brings Postgres, Redis, MLflow, API, dashboard up healthy.
- [ ] Threat model + ethics drafted for faculty sign-off.
- [ ] Budget plan written; licence checklist filled (unknowns flagged).
- [ ] `/status` and `/phase-gate` slash commands work.

---

### PHASE 1 — Data foundation (weeks 3–6)
**Build**
- TaskTracker regeneration with official scripts; record version and checksums.
- LLMail-Inject conversion to our RAG schema (+ mapping file); BIPIA conversion if licence allows; AgentDojo tool-output text export if possible without an agent loop (else log and skip).
- Hard negatives (~5,000, 8+ categories), matched negatives (Section 7.2) with `group_id`, utility set (1,000).
- Splits: official, held-out templates, LODO folds, prevalence mixes; group-aware splitting.
- Data cards; dataset statistics report (counts by source, split, neg_type, category, length, position).
**GATE 1**
- [ ] `make data` rebuilds everything deterministically from a seed.
- [ ] Unit tests prove: no group crosses splits; held-out templates absent from train; no test example in any training file.
- [ ] Matched-negative coverage: ≥95% of injected training examples have a clean twin and a look-alike.
- [ ] Data cards complete with licences.

---

### PHASE 2 — Activation extraction and caching (weeks 7–8)
**Build**
- Extractor (Section 8.1) for Phi-3-mini: hooks, token positions, task-only cache, float16 shards, PostgreSQL index, prefill-reuse path.
- Cost estimator for extraction; resume-on-failure.
**GATE 2**
- [ ] Hook tests pass (layer indices, token positions under chat template, determinism).
- [ ] Activations cached for all splits; total GPU-hours logged against budget.
- [ ] Prefill-reuse path returns the same states as the two-pass path (within tolerance).

---

### PHASE 3 — Baseline detectors and shortcut audit (weeks 9–11)
**Build**
- No-model shortcut baseline (position, length, formatting statistics → logistic regression/GBDT).
- Standard per-layer probes (TaskTracker-style) and **matched-negative probes**; metric-learning probe; multi-layer ensembles.
- Text classifiers: Prompt Guard 2, ProtectAI v2, own DeBERTa fine-tune. Perplexity filter.
- Full evaluation per Section 10.1 including LODO and prevalence.
- Dashboard pages 2 (Shortcut Audit), 3 (Playground), 4 (Detection Quality) against the API.
**GATE 3**
- [ ] Reproduced standard-probe AUROC within a few points of TaskTracker's reported numbers for the same model (explain any gap).
- [ ] H2 answered with numbers (shortcut baseline + clean-twin/look-alike false alarms, standard vs matched-negative).
- [ ] H5 answered (L0 human attacks detected at 1% FPR).
- [ ] **Shortcut gate:** if the no-model baseline beats 0.75 AUROC on clean-twin tests, STOP and fix data before Phase 4.
- [ ] Pages 2–4 work; Playwright smoke tests pass.

---

### PHASE 4 — Attack infrastructure and success judge (weeks 12–13)
*(Requires faculty sign-off on ethics + threat model.)*
**Build**
- Job queue (Redis + RQ), GPU worker, job state machine, checkpoint/resume, hard caps, cost estimator, `/cost` command.
- GCG core (from an open implementation, licence verified) generalised to a weighted multi-objective loss: injection loss + Σ λᵢ·detector-evasion lossᵢ + μ·fluency loss.
- Success judge: string/regex + LLM judge; 200 human labels by two annotators; kappa.
- Suffix storage policy: encrypted at rest, hash in shared tables.
**GATE 4**
- [ ] A 5-minute smoke attack runs, checkpoints, resumes and logs every step.
- [ ] Judge kappa ≥0.8 (or documented with mitigation).
- [ ] Cost estimates within ±30% of measured GPU time on the smoke run.

---

### PHASE 5 — PART 1 BREAK: can probes be broken? (weeks 14–18)
**Build / run**
- **L2 white-box:** multi-probe universal GCG (replicate Rahman & Alouani) against standard probes; then against matched-negative probes; then against each text classifier alone. Sweep λ, suffix length, steps.
- **L1 grey-box:** surrogate probes (different seeds/layers/data) and surrogate classifier; optimise on surrogates; evaluate on real detectors.
- **L0 black-box:** LLMail-Inject + LLM paraphrases + formatting/encoding tricks.
- **Obfuscation tax (Part 1):** injection success and utility with vs without evasion terms; suffix length and perplexity.
- ASR-vs-budget curves with CIs over 3 seeds; GPU-seconds to 50%/90% ASR.
- Dashboard pages 5 (Attack Lab), 8 (Activation Explorer), and the BREAK column of page 1.
**GATE 5**
- [ ] H1, H3, H4 answered with numbers and CIs.
- [ ] Obfuscation-tax table for Part 1 produced.
- [ ] Attack jobs launchable, watchable and stoppable from the dashboard; suffixes masked for viewers.
- [ ] GPU budget status reported; remaining budget sufficient for Phases 7–8 (else propose cuts).

---

### PHASE 6 — PART 2 DEFEND: build the defenses (weeks 19–22)
**Build**
- **D1 heterogeneous ensemble:** best matched-negative probe(s) + low-FP text classifier (Prompt Guard 2 or our DeBERTa) + perplexity filter; compare OR, weighted vote, stacked LR; FPR ≤1% on validation.
- **D2 randomised layer monitoring:** per request, sample k of K candidate layers using a server-secret seed; choose K, k on validation.
- **D3 adversarial training:** up to 5 rounds (attack on TRAIN documents → add successful adversarial docs → retrain); track false blocks and utility each round.
- **D4 prefill reuse** for all probe-based defenses; latency benchmark (H10).
- **D5 combos:** D1+D2, D1+D3, D1+D2+D3.
- Non-adaptive check: evaluate every defense on clean test, hard negatives, LODO, and the FIXED Phase 5 suffixes.
**GATE 6**
- [ ] Every defense meets FPR ≤1% on validation; hard-negative false blocks and utility reported.
- [ ] H10 latency table done.
- [ ] Non-adaptive robustness table done (this is NOT the robustness claim — Phase 7 is).

---

### PHASE 7 — PART 2: adaptive re-attack — can the detector stay robust? (weeks 23–26)
For EACH defense, design and run the attack built against it:
- **vs D1:** joint GCG loss over all members (probe gradients + text-classifier gradients) + fluency term to beat perplexity; also black-box search against the classifier alone.
- **vs D2:** EOT — average evasion loss over random layer subsets from the candidate pool.
- **vs D3:** fresh attacks after the final adversarial-training round (and attacks transferred from earlier rounds).
- **vs combos:** strongest combination of the above.
- Report per defense: GPU-seconds to 50%/90% ASR, worst-case ASR, obfuscation tax (H9).
**GATE 7**
- [ ] Robustness Matrix filled for every attack × defense cell with CIs.
- [ ] H6, H7, H8, H9 answered with numbers.
- [ ] Defenses that fail are reported as failed in `results/SUMMARY.md`.
- [ ] Reviewer subagent (or a teammate) checked for leakage and unreported failures.

---

### PHASE 8 — Dashboard II and hardened API (weeks 27–28)
**Build**
- Dashboard pages 6 (Robustness Matrix), 7 (Transfer and Obfuscation Tax), 9 (Cost and Experiments), DEFEND column + hypothesis tracker on page 1.
- API hardening: JWT auth, roles, rate limits, request size limits, CORS allow-list, no attack endpoints for viewers, audit log of admin actions.
- API load test for the best defense (p50/p95 under concurrent requests).
**GATE 8**
- [ ] All 9 pages work end to end with real results; Playwright tests pass; Lighthouse accessibility ≥90.
- [ ] Every report figure exportable (PNG + CSV) from page 9.
- [ ] Load-test report saved.

---

### PHASE 9 — Second model family and transfer (weeks 29–31)
**Run**
- Repeat the key experiments on the second model (within budget): extraction, standard vs matched-negative probes, D1 and the best combo, L2 joint attack, EOT attack.
- Fill model→model transfer matrix (suffix from model A on model B, with and without retraining probes).
**GATE 9**
- [ ] Second-model results for H1, H2, H3, H6 with CIs (or a documented, budget-justified reduced scope).
- [ ] Transfer matrix complete.

---

### PHASE 10 — Final experiments, reproducibility, write-up assets, responsible release (weeks 32–34)
**Build**
- `make reproduce` regenerates every table and figure from cached activations and stored results.
- `results/` with one CSV + one figure per hypothesis; `results/SUMMARY.md` with H1–H10 status, numbers, CIs.
- Fresh literature check (last 6 months): list any new work overlapping our claims; adjust novelty wording in `docs/NOVELTY.md`.
- `docs/limitations.md`: small models, synthetic vs real attacks, judge errors, compute limits, RAG-only scope, remaining shortcuts.
- `docs/responsible_release.md`: what is released (code, aggregate results, masked examples) and what is withheld (raw suffixes).
- `docs/PAPER_OUTLINE.md`: title, abstract draft, contributions list, figure list mapped to hypotheses, related-work table.
- README: setup, data, reproduce, dashboard, ethics.
**GATE 10 (project done)**
- [ ] A teammate reruns `make reproduce` from a clean clone and gets the same numbers (within seed CIs).
- [ ] No raw suffixes, secrets, weights or raw datasets in the public repo (scripted check).
- [ ] All Section 4 success criteria met.

---

## 13. DO NOT
- Attack any external service, product, API or website.
- Build agents or tool-use loops (RAG Q&A and summarisation only).
- Train or tune on test splits, held-out templates or LODO held-out sources.
- Claim a defense is robust without an attack designed specifically against it.
- Report average-case accuracy as the headline; worst-case ASR under adaptive attack is the headline.
- Use ROC alone; always report precision at realistic prevalence too.
- Scale to 70B models.
- Publish raw optimised suffixes.
- Present known results (Section 2.3) as novel.
- Start the next phase without the human's approval.

---

Before downloading anything you need to explicitly ask for my approval strictly ask for my approval.
