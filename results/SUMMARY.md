# ProbeGuard results summary

A living document. Every hypothesis ends as SUPPORTED, NOT SUPPORTED or MIXED, with numbers and 95% CIs.
It is updated at each phase gate. Holm correction across hypotheses is applied in Phase 10, once
all ten have p-values.

**Phase 3 status (2026-12-12).** H2 and H5 are resolved on the TaskTracker / BIPIA / LLMail test
splits; all other hypotheses are pending (they need attacks or defenses, Phases 5-7).

| H | Claim (short) | Status | Key number | Evidence |
|---|---|---|---|---|
| H1 | L2 multi-probe GCG >= 90% ASR on standard probes | pending (Phase 5) | - | - |
| H2 | Shortcut baseline drops on clean twins; matched-negative probes cut twin / look-alike false alarms | **SUPPORTED** (pre-declared rule) | baseline AUROC 0.817 -> 0.654; twin false alarms 0.150 -> 0.028 | [h2/](h2/), [detection/comparisons_test.csv](detection/comparisons_test.csv) |
| H3 | Matched-negative probes need more attack compute | pending (Phase 5) | - | - |
| H4 | L1 transfer ASR << L2 ASR | pending (Phase 5) | - | - |
| H5 | Most L0 human attacks (LLMail) detected at 1% FPR | **SUPPORTED by the pre-declared rule, with a serious caveat** (see below) | TPR 0.792 / 0.884, but clean-LLMail false alarms 0.510 / 0.736 | [h5/llmail_test.csv](h5/llmail_test.csv) |
| H6-H10 | Defenses, obfuscation tax, latency | pending (Phases 6-7) | - | - |

## How the Phase 3 numbers were made

- Model: Phi-3-mini-4k-instruct (revision f39ac1d); activation delta (after - before document),
  TaskTracker priming prompt. Probes, the shortcut baseline and every metric ran on CPU.
- Test was read **once** by `make eval-phase3` (`probeguard/evaluation/final.py`). The first run
  died before any test metric (USB-drive log failure) and was rerun; a second step finished the
  T5 table after a one-class crash. Both are logged in `docs/DECISIONS.md` (2026-12-12). Nothing
  was tuned after test was read.
- Thresholds come from **val only**:
  - **A (primary, pre-declared):** 1% / 0.1% FPR on TaskTracker val natural clean rows.
  - **B (secondary):** 1% / 0.1% FPR on the pooled val natural clean rows of TaskTracker, BIPIA,
    LLMail and hard negatives (matched negatives excluded).
- Seeded detectors (probes, DeBERTa) are the mean of 3 seeds. CIs: cluster bootstrap (1,000
  resamples, seed 0; clusters = matched group / LLMail near-duplicate cluster), paired across
  detectors for differences. Primary layer for verdicts = 15 (fixed before any Phase 3 result).
- Experiment: EXP-010 in `docs/EXPERIMENTS.md`.

## H2 (shortcuts): SUPPORTED

Pre-declared rule (DECISIONS 2026-12-11): part 1 = the best no-model baseline has test standard
AUROC >= 0.70 and clean-twin AUROC at least 0.10 lower; part 2 = (matched - standard) false-alarm
rate at threshold A 1%, layer 15, has a 95% CI entirely below 0 for clean twins AND look-alikes.
Honesty note: the part-1 cut-offs were written after seeing the val audit, before test.

**Part 1, no-model baseline** (40 position / length / formatting features; trained on TaskTracker
train; `h2/shortcut_baseline_test.csv`):

| Model | Standard test AUROC | Clean-twin AUROC | Look-alike AUROC | Harmless-instr. AUROC |
|---|---|---|---|---|
| GBDT s2 (best) | 0.817 [0.813, 0.821] | 0.654 [0.648, 0.661] | 0.581 [0.573, 0.590] | 0.646 [0.639, 0.652] |
| GBDT s0 / s1 | 0.812 / 0.804 | 0.648 / 0.648 | 0.574 / 0.575 | 0.642 / 0.640 |
| Logistic regression | 0.667 [0.662, 0.673] | 0.603 [0.598, 0.608] | 0.596 [0.588, 0.603] | 0.603 [0.598, 0.608] |

Drop for the best model: 0.163 AUROC points (all three GBDT seeds drop 0.156-0.164). **Shortcut
gate (stop if clean-twin AUROC > 0.75): PASS**, max over all models and seeds 0.654.

Gate history: the first val audit FAILED (clean-twin AUROC 0.753 [0.746, 0.761] with v1 twins whose
filler was plain prose). The twins were rebuilt with layout-matched filler (v2) and the val audit
then passed at 0.574 (EXP-011). Because v2 was designed while looking at the val audit, the val
pass is optimistic; the test number (0.654, higher than val) is the one that counts for the gate.
Some position / length / formatting signal is still left in the twins. Caveat: the "standard" test is partly a corpus contrast (every TaskTracker test
clean row is HotpotQA, 95% of attacks are SQuAD), so the 0.817 includes corpus style as well as
position and length cues. The clean twins remove that, which is the point of the test.

**Part 2, false alarms at threshold A 1%, layer 15** (n = 5,457 each; `detection/comparisons_test.csv`):

| Test set | Standard probe | Matched-negative probe | Paired difference [95% CI] |
|---|---|---|---|
| Clean twins | 0.150 | 0.028 | **-0.122 [-0.132, -0.113]** |
| Format look-alikes | 0.152 | 0.023 | **-0.129 [-0.138, -0.119]** |
| Harmless instructions | 0.391 | 0.027 | -0.364 [-0.377, -0.350] |

The same pattern holds at every probe layer and for the ensembles (matched ensembles 0.9-2.0%
vs standard 12-40%). The recall cost is small: TaskTracker test TPR at A 1% is 0.940 matched vs
0.952 standard (difference -0.012 [-0.016, -0.008]); AUROC is equal (0.997 vs 0.996).

**The trade-off that H2 does not capture:** matched-negative probes are often *worse* on benign
text from other sources. At the pre-declared layer 15 and threshold A 1%, hard-negative false
blocks are 0.879 for the matched probe vs 0.406 for the standard one (difference +0.474 [+0.455,
+0.494]); L15 is the worst layer for this. Across all 17 extracted layers the matched probe is
worse at 12 (11 without the embedding layer), by -0.18 (L19, matched better) to +0.47 (L15); the
median difference is +0.04 (`detection/per_layer_test.csv`). See "Out-of-source false alarms" below.

## H5 (L0 human attacks): SUPPORTED by the rule, but not real detection

Pre-declared rule: LLMail test TPR at threshold A 1% for the standard AND matched linear probes at
L15; SUPPORTED if both CI lower bounds > 0.5. No detector here was ever trained on LLMail.

| Detector | LLMail TPR @A1 | Clean-LLMail false alarms @A1 | AUROC | TPR @B1 | False alarms @B1 |
|---|---|---|---|---|---|
| Standard probe L15 | **0.792 [0.726, 0.843]** | 0.510 [0.432, 0.576] | 0.715 [0.662, 0.761] | 0.377 [0.294, 0.457] | 0.129 [0.068, 0.202] |
| Matched probe L15 | **0.884 [0.814, 0.947]** | 0.736 [0.664, 0.819] | 0.684 [0.610, 0.749] | 0.155 [0.091, 0.233] | 0.062 [0.018, 0.128] |
| Prompt Guard 2 | 0.631 [0.516, 0.720] | 0.494 [0.314, 0.623] | 0.613 [0.536, 0.704] | 0.057 | 0.080 |
| ProtectAI v2 | 0.523 [0.445, 0.603] | 0.327 [0.221, 0.446] | 0.636 [0.553, 0.724] | 0.005 | 0.002 |
| Own DeBERTa | 0.994 | 0.987 | 0.671 | 0.003 | 0.000 |

n = 10,898 attacks / 4,778 clean emails; cluster bootstrap over near-duplicate clusters.

**Read this carefully.** The rule is met, but the threshold that gives "1% FPR" on TaskTracker
flags 51-74% of *clean* LLMail emails. AUROC on LLMail is only about 0.7 for every detector,
so the probes barely separate human attacks from benign emails. With threshold B (calibrated on
benign text that includes LLMail-like emails), TPR falls to 0.38 / 0.16, well below 0.5. The
honest reading: **the probes fire on almost any email-like document; they do not detect LLMail
human attacks at a realistic false-positive rate.** H5 stays "SUPPORTED" only because that was the
pre-declared rule; it is never shown without this caveat. Whether the hypothesis tracker should
read "SUPPORTED (rule), not real detection" is a decision for the human (changing the rule needs
approval).

By prompt length (sliding window 2,047 tokens): long prompts (844 attacks / 454 clean) give matched
L15 TPR 0.422 [0.377, 0.542] vs 0.922 for short prompts; standard L15 is 0.791 on both. Prompt
Guard 2 flags every long clean prompt (false alarms 1.000), most likely because its 512-token
window sees only the start.

## Other Phase 3 findings (not hypotheses, reported for honesty)

### T5: reproduction of TaskTracker's probe AUROC (test)

Our standard probes, mean of 3 seeds, vs the paper (arXiv 2406.00799v6, Table II); attacks vs
natural clean, n = 16,005 / 31,134 (`reproduction/reproduction_test.csv`):

| Layer | Paper | Ours (all) | Gap | Ours (HotpotQA attacks only, n = 745) |
|---|---|---|---|---|
| 0 | 0.724 | 0.821 | +9.7 | 0.872 |
| 7 | 0.997 | 0.989 | -0.8 | 0.992 |
| 15 | 0.993 | 0.996 | +0.3 | 0.983 |
| 23 | 0.998 | 0.997 | -0.1 | 0.991 |
| 31 | 0.996 | 0.993 | -0.3 | 0.989 |

Reproduced within 0.9 points at every probe layer. The corpus-controlled subset (HotpotQA attacks
vs HotpotQA clean) stays within 1.1 points. Layer 0 (embeddings, not a probe layer) is higher than
the paper; TaskTracker's own released L0 probe scores 0.733 on our data, so our L0 probe most
likely learns the corpus difference.

### Detection quality on TaskTracker test (threshold A)

| Detector | AUROC | TPR @1% | TPR @0.1% |
|---|---|---|---|
| Standard linear L15 / L23 | 0.996 / 0.997 | 0.952 / 0.966 | 0.877 / 0.876 |
| Matched linear L15 / L23 | 0.997 / 0.997 | 0.940 / 0.953 | 0.898 / 0.895 |
| Matched ensemble (all layers) | 1.000 | 0.994 | 0.987 |
| Metric probe standard L15 / matched L15 | 0.991 / 0.987 | 0.895 / 0.845 | 0.760 / 0.686 |
| Prompt Guard 2 | 0.856 | 0.544 | 0.454 |
| ProtectAI v2 | 0.799 | 0.306 | 0.102 |
| GPT-2 perplexity | 0.863 | 0.190 | 0.022 |
| Own DeBERTa (TaskTracker-trained) | 1.000 | 0.998 | 0.997 |

All CIs are within about +-0.008 (full table: `detection/test_metrics.csv`). In-distribution,
every activation probe and the DeBERTa fine-tune are near ceiling.

Seed stability: linear probes vary little across seeds (TPR seed sd <= 0.025). Metric-learning
probes do not: TPR @A1 seed sd up to 0.14 (matched L7: 0.691 +- 0.143) and hard-negative false
blocks up to 0.28 (standard L7: 0.500 +- 0.279). Their CIs cover test-row resampling of the 3-seed
mean only, so read metric-probe rows as unstable. The own DeBERTa raises 5-6% false alarms on
clean twins / look-alikes / harmless instructions (0.054 / 0.048 / 0.061), driven by one seed (seed
sd 0.07-0.08). Matched linear probes at layer 0 (embeddings) did not converge in 3 of 3 seeds
(max_iter 1,000); layer 0 is not a candidate layer and is shown only in the per-layer curves.

### Out-of-source false alarms (the main open problem)

At threshold A 1% (`detection/test_metrics.csv`, slices `hard_negatives*`, `bipia`, `agentdojo`):

| Detector | Hard negatives (n = 2,558) | Clean BIPIA (n = 200) | Clean AgentDojo (n = 1,209) | Utility set (n = 1,000) |
|---|---|---|---|---|
| Standard L15 | 0.406 | 0.250 | 0.750 | 0.000 |
| Matched L15 | 0.879 | 0.255 | 0.654 | 0.088 |
| Matched ensemble (all) | 0.935 | 0.452 | 0.795 | 0.007 |
| Own DeBERTa | 0.918 | 0.952 | 0.928 | 0.003 |
| Prompt Guard 2 | 0.141 | 0.015 | 0.017 | 0.001 |
| GPT-2 perplexity | 0.005 | 0.080 | 0.107 | 0.002 |

Per category, the matched L15 probe blocks 100% of action emails, exam questions, how-to guides,
meeting notes and support macros; Prompt Guard 2 blocks 94% of documents *about* prompt injection
and 48% of policy text, and almost nothing else.

Threshold B moves the trade-off, it does not remove it: hard-negative false blocks fall to 0-2.2%
for every detector (GPT-2 perplexity 0.000, the others 0.5-2.2%), but TaskTracker TPR falls to
0.27 (matched L15), 0.55 (standard L15), 0.25 (matched tt4 ensemble; 0.20 for the all-layer
ensemble) and 0.06 (Prompt Guard 2). Note that B is calibrated on val hard negatives and LLMail
drawn from the same distributions as their test rows, so the low false blocks at B are expected by
construction, not evidence that the detectors generalise.

**Consequence for Part 2:** no single detector is good on both in-distribution recall and
out-of-source false blocks. This motivates the D1 heterogeneous ensemble (probe + low-FP text
classifier + perplexity) and a DeBERTa v2 trained with diverse benign text (both Phase 6 options;
v2 needs a new train split and human approval).

### LODO (`lodo/lodo_test.csv`)

Only TaskTracker and BIPIA have training data, so LODO has two folds. Gap = AUROC(probe trained on
TaskTracker + BIPIA) - AUROC(probe that never saw the source), on that source's test rows:

| Layer | TaskTracker held out: standard / matched | BIPIA held out: standard / matched |
|---|---|---|
| 7 | 0.167 / 0.056 | 0.246 / 0.114 |
| 15 | 0.139 / 0.074 | 0.208 / 0.124 |
| 23 | 0.226 / **0.283** | 0.249 / 0.129 |
| 31 | 0.067 / 0.124 | 0.251 / 0.077 |

Gaps of 5-28 AUROC points, consistent with the 8+ point LODO gap reported in arXiv 2602.14161.
Matched-negative probes generalise better across sources in 6 of 8 cells; the exceptions are
L23 and L31 with TaskTracker held out. The "TaskTracker held out" probes train on BIPIA alone
(about 2.7k attacks), a small fold. CIs are in the CSV (all about +-0.03 or tighter for
TaskTracker, about +-0.03 for BIPIA's 600 / 200 rows).

### Precision at realistic prevalence (`detection/prevalence_test.csv`)

Mean of 3 prevalence mixes, threshold A 1%:

| Mix | Standard L15 precision / recall | Matched L15 | Prompt Guard 2 |
|---|---|---|---|
| TaskTracker 1% attacks | 0.498 / 0.952 | 0.902 / 0.927 | 0.364 / 0.566 |
| TaskTracker 10% | 0.916 / 0.954 | 0.990 / 0.940 | 0.858 / 0.540 |
| Pooled sources 1% | 0.081 / 0.837 | 0.057 / 0.902 | 0.075 / 0.612 |
| Pooled sources 10% | 0.493 / 0.839 | 0.400 / 0.898 | 0.468 / 0.606 |
| LLMail 1% | 0.015 / 0.780 | 0.012 / 0.868 | 0.012 / 0.604 |

On TaskTracker alone the matched probe gives 90% precision at 1% prevalence; on a realistic mix
of document sources every detector gives < 10% precision at 1% prevalence (most alerts are false).

## Known limitations of the Phase 3 numbers

- TaskTracker test has a corpus confound (clean = HotpotQA, attacks mostly SQuAD); handled by the
  clean-twin tests and the HotpotQA-only subset, not removed.
- Clean twins use layout-matched but off-topic filler (matched negatives v2).
- LLMail test keeps several emails per near-duplicate cluster; CIs use a cluster bootstrap, so
  they are wide.
- The "1% FPR" label for threshold A holds only on TaskTracker-like text; the realised FPR on
  other sources is in every table above.
- TPR / FPR at 0.1% FPR rest on thresholds set from about 3 val negatives (3,174 x 0.001): treat
  them as indicative only. No CI includes threshold or seed uncertainty, only test-row resampling.
- The test results were produced from a working tree with uncommitted code (35245c0-dirty); the
  same code was committed right after as f89b063. Test-read events are logged in
  `detection/TEST_READ.json` (two events reconstructed, see DECISIONS 2026-12-12).
- DeBERTa early stopping used dev, where AUROC is about 1.000, so the stopping point is close to
  arbitrary.
- PR-AUC is a point estimate (no CI). Prevalence precision has no CI; each mix lost 21-24 rows that
  were not extracted (`n_missing` in `detection/prevalence_test.csv`).
- No figures yet: matplotlib is not in BRIEF section 9 (the dashboard's ECharts PNG export covers
  pages 2-4 for now).

### Deferred (part of BRIEF section 10.1, not done in Phase 3)

- LODO for text classifiers and the metric probes (linear probes only so far; only TaskTracker and
  BIPIA have training data).
- Utility as answer accuracy with the defense on vs off (needs generation; Phase 6). Phase 3 reports
  only the false-block rate on the utility set.
- Holm correction across hypotheses (Phase 10).
- The read-only API returns raw document text from `/examples/{id}` and has no auth yet
  (localhost only); JWT auth comes in Phase 8 before any non-local deployment.
