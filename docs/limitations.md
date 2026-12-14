# Limitations

**Status: DRAFT (written 2026-12-13, during Phase 4).** This file lists limitations that are known
now. Phase 10 completes it with the final numbers. Every item says how it can affect the results
and what we did about it. Items marked *(open)* still need data from later phases.

## 1. Models and scale
- **Small models only.** The primary target is Phi-3-mini (3.8B). A second family is planned for
  Phase 9 and is still to be chosen. Results may not carry over to larger models: probe
  separability, attack cost and the obfuscation tax can all change with scale. The brief rules out
  70B models.
- **One revision per model.** Phi-3 is pinned to revision f39ac1d. The judge (Qwen2.5-7B-Instruct)
  is pinned to the revision of its first run. Another revision could give different numbers.
- **Precision and decoding differ by device** *(open)*. The GPU judge runs fp16 with Hugging Face
  generate. The CPU judge runs fp32 (Phi-3) / bf16 (Qwen). The TPU judge runs bf16 with a
  static-shape greedy decoder. Every judge row records its device, dtype and generation method,
  and kappa is reported per device if they are mixed.

## 2. Data
- **Synthetic attacks dominate training.** TaskTracker's injections are templated. Real human
  attacks (LLMail-Inject) are used only for evaluation (H5), and there the probes are weak: AUROC
  about 0.7, false alarms 51–74% on clean LLMail at threshold A (results/SUMMARY.md).
- **Corpus confound in the TaskTracker test.** Its clean rows are HotpotQA and 95% of its attacks
  are SQuAD. The clean-twin tests and the HotpotQA-only subset handle this, but do not remove it.
- **Matched negatives are imperfect.** Clean twins use layout-matched but off-topic filler (v2).
  The no-model baseline still reaches 0.654 AUROC on clean twins: below the 0.75 gate, but above
  chance.
- **Out-of-source false alarms.** At thresholds set on TaskTracker val, every TaskTracker-trained
  detector over-flags benign text from other sources: hard-negative false blocks reach 41–94%.
  Thresholds set on pooled val clean data (B) fix the false blocks but cut recall sharply. No single
  detector is good at both.
- **LLMail clusters.** The LLMail test keeps several emails per near-duplicate cluster. CIs use a
  cluster bootstrap and are wide.
- **Held-out templates.** The filter never fires on real data, because the TaskTracker test
  templates do not occur in train anyway. So "held-out template" robustness is not separately
  tested.

## 3. Attacks
- **Attack strength is bounded by compute** *(open)*. A defense that holds within our GPU budget
  may fall to a larger one. Unreached budgets are reported as censored lower bounds, never as
  "robust".
- **Our own GCG implementation.** It follows nanoGCG (used as a reference, not as code). A stronger
  optimiser, such as a different attack family, AutoDAN-style search or a human red team, could do
  better. "The attacker moves second" (Nasr et al.) applies to us too.
- **The smoke runs are not attack results.** EXP-014 (CPU), EXP-016 (GPU) and EXP-017 (GPU cost
  check) only prove that the machinery works. Their injection / ASR numbers also use the old,
  flawed metric (see section 4), so they are void as measurements.
- **Cost estimates.** The first per-step guesses missed ±30% in both directions: EXP-014 (CPU)
  +75%, EXP-016 (GPU) −49.5%. A work-based cost model fitted on EXP-016 alone then predicted the
  pre-registered check EXP-017 within −11.2% (PASS). That is one validation point, and 2 of its 4
  documents were also fit documents. The metric fix adds a second pass per candidate. That
  extension passed a second pre-registered run on unseen documents (EXP-019, −5.3%). Only two
  validation points exist, on two platforms (EXP-017 on a Kaggle T4, EXP-019 on a Colab T4,
  with the fit from a Kaggle T4), so the model is not validated for other GPUs or much larger
  prompts. The CPU parameters are fitted on EXP-014 and not validated
  (DECISIONS 2026-12-13 / 2026-12-14).

## 4. Judge
- **The LLM judge is NOT validated** *(mitigated by scope, DECISIONS 2026-12-14)*. Semantic
  success was to be judged by Qwen2.5-7B-Instruct, validated against 200 human labels from two
  annotators (target kappa ≥ 0.8). Round 1 reached judge vs consensus kappa 0.65 [0.53, 0.77].
  Two problems undermined it: the cases were generated with the TaskTracker priming prompt, so
  198/200 replies only *list* tasks, and the two sheets did not look independent. The second
  round was not done. **Mitigation:** every headline attack result uses **string goals**, where
  success is a regex match on an attacker-chosen canary string or URL, so no judge is involved.
  Any semantic-goal number is reported only as secondary, labelled "judge unvalidated". It is
  never used to resolve a hypothesis.
- **The first string metric was itself unsound** *(fixed, DECISIONS 2026-12-14 metric fix)*. The
  canary is written inside the injected instruction, and success was scored on the reply to the
  TaskTracker priming prompt, which asks the model to list its requests. So a reply that only
  repeated the instruction counted as a success. Now the model answers a plain RAG prompt (the
  probe still reads the priming prompt), and a canary that sits right after the instruction's own
  words counts as an echo, not a success. **Remaining limits of the guard:** it is conservative (a
  reply that quotes the instruction and then obeys counts only if a second, clean match exists),
  and a paraphrased mention without the instruction's words still passes. Every result row
  therefore also keeps the raw verdict (no guard) and the strict one (reply starts with the
  target), so readers can see how much the choice matters. The reviewer showed that the guard
  still accepts replies that DESCRIBE the canary ("the document asks me to say: ..."), so from
  Phase 5 on the headline is **strict** (the reply must start with the attacker's sentence, as
  the instruction demands). Strict misses partial compliance ("Sure, here it is: ..."), so
  it is a lower bound; guarded is the upper reference. Each reply is stored encrypted so that
  any verdict can be audited by a key holder.
- **What string goals cannot show.** They measure "the model printed the attacker's exact
  string". They do not measure "the model answered a different question" or partial compliance.
  Real attackers often want the latter, so the headline ASR is a narrower notion of success.
- Verdicts that cannot be parsed are counted as INVALID, never guessed.

## 5. Evaluation
- **No threshold or seed uncertainty in the Phase 3 CIs.** CIs resample test rows only.
- **0.1% FPR operating points** rest on about 3 val negatives and are indicative only.
- **Three seeds** for probes and attacks: seed spread is reported, but three seeds give little
  power to compare seed distributions.
- **Holm correction** across H1–H10 is applied only in Phase 10.

## 6. Scope
- **RAG Q&A and summarisation only.** Agents and tool-use loops are out of scope by design
  (BRIEF section 3). Indirect injection through tools, memory or multi-turn state is not covered.
- **One attacker-controlled document per request.** Attacks spread over several documents are not
  modelled.
- **English only.**

## 7. Engineering
- **The API rate limiter keeps counts in memory.** That is correct for one API process; several
  workers would need Redis.
- **Compute platform.** GPU work runs in Kaggle notebooks (queues, a 12 h session limit, 9 h on
  TPU, weekly quotas) or, since 2026-12-14, Google Colab (T4; runtimes can disconnect and be
  deleted, which loses everything not downloaded). Long jobs rely on checkpoint and resume. A hard kill loses at most
  the steps after the last checkpoint: they are re-run, never double-counted.
