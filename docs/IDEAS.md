# Ideas and research from the team

This file holds ideas and outside research that the team suggested during the project. Each entry
records where the idea came from, what we think of it, and its status. An idea becomes project
work only after the human approves it and it is logged in `docs/DECISIONS.md`. Any new hypothesis
also needs that approval, because the brief says hypotheses do not change without the human's OK.

Status values: **proposed** (not yet decided), **planned** (approved, scheduled for a phase),
**adopted** (in the code), **parked** (maybe later), **rejected** (with the reason).

---

## I-1. Escalation cascade ("deep escalator"), proposed defense D6
- **From:** the team, 2026-12-11.
- **Idea (in the team's words):** "sometimes the classifier will be unsure / or not very sure of
  how malicious or benign the query is, so a deep escalator that does more research and gives
  higher accuracy of malicious or benign it is."
- **How it would work here:**
  - The near-free prefill probe decides the confident cases.
  - Documents whose score falls in an uncertainty band go up to the text classifiers and the
    perplexity filter.
  - If needed, they then go to a local LLM judge that reads the document. This is a single model
    call, with no agent or tool loop, to stay in scope.
- **Why it is promising:**
  - Most requests stay cheap, which helps H10 (latency).
  - Hard cases get a stronger, different-kind detector.
- **Risk to test in Phase 7:**
  - An adaptive attacker aims for the probe's confident-benign region, so the escalator is never
    asked.
  - An attacker can also try to inject the judge itself.
- **Mitigations to test:**
  - Escalate a small random share of confident cases.
  - Escalate whenever the detectors disagree.
- **Phase 3 groundwork (no GPU cost):** measure how many examples fall in each detector's
  uncertain band, and how accurate the other detectors are on those examples.
- **Status:** proposed for Phase 6, logged in DECISIONS 2026-12-11. It is not yet a hypothesis;
  the human confirms before Phase 6.

## I-2. DistilBERT as a text classifier
- **From:** the team, 2026-12-11 ("can I use DistilBERT?").
- **Assessment:**
  - DistilBERT is a smaller, faster distilled BERT.
  - In Phase 3 no hypothesis needs it. Our own classifier is DeBERTa-v3-base, which the brief
    names and which is usually stronger.
  - DistilBERT could matter later as a low-latency member of an ensemble or of the escalator (I-1).
- **Status:** parked. Reconsider in Phase 6 for latency (DECISIONS 2026-12-11).

## I-3. Other open-weight injection / safety classifiers (team research)
- **From:** the team, 2026-12-11. The research as provided is below. **These claims are not yet
  verified by us**: check each model card and licence before use.

> - **Qualifire Sentinel:** fine-tuned on ModernBERT-large. This encoder classifier handles much
>   longer context windows than Prompt Guard 2's 512-token limit, which reduces the need to chunk
>   long documents while keeping CPU/GPU inference fast.
> - **PIGuard:** an open-source detector trained specifically to generalise better and to cut
>   false positives on indirect prompt injections, without losing efficiency.
> - **Qwen3Guard and IBM Granite Guardian:** larger generative safety models (Apache 2.0) that act
>   as "LLM-as-a-judge" classifiers. They catch subtle, multi-turn and context-dependent
>   manipulation far better than small DeBERTa models, but they need a GPU and add more latency.
> - **Llama Guard 4:** Meta's 12B multimodal safety model. Prompt Guard 2 only checks for
>   instruction overrides; Llama Guard 4 checks broader policy harms across text and images.

- **Assessment for this project:**

| Model | Fit | Reason | Proposed use |
|---|---|---|---|
| PIGuard | Good | Small encoder, cheap on Kaggle. Its goal (fewer false alarms on indirect injection) is exactly what our 5,000 hard negatives measure. | Extra text classifier in Phase 3 |
| Qualifire Sentinel | Possible | Long context could help on our longest documents (we window Prompt Guard 2 at 512 tokens and take the maximum, so this is not essential). Licence not yet checked. | Extra text classifier, if the licence allows |
| Qwen3Guard / Granite Guardian | Later | LLM-sized judges (0.6B–8B). Too slow to run on every request, and they make white-box attacks much costlier (the attacker needs gradients through every detector). | Judge tier of the escalator (I-1) in Phase 6 |
| Llama Guard 4 | Not a fit | It checks harmful-content policies, not task hijacking. 12B does not fit a T4 for attack work; the brief keeps us to small local models. | None |

- **Decision so far:** keep Prompt Guard 2. The brief names it, it is the published low-false-alarm
  reference (arXiv 2610.03448), and keeping it lets us compare with published results.
- **Status:**
  - PIGuard and Sentinel: **proposed**. They need a licence check in the browser and the human's
    download approval, then a pinned entry in `configs/classifiers.yaml` and a short extra Kaggle
    run.
  - Qwen3Guard and Granite Guardian: **parked** until Phase 6 (I-1).
  - Llama Guard 4: **rejected** (out of scope).

---

## Suggestions raised in discussion (from Claude, for the team to decide)
- **MLP probe:** a small non-linear probe (1–2 hidden layers, scikit-learn, laptop CPU, no new
  dependency or download) next to the logistic-regression probes. H3 could then compare linear
  and non-linear probes under attack. Bailey et al. report that some non-linear probes are harder
  to evade. **Status:** proposed.
- **Second model family (Phase 9):** Qwen3-4B, which fits one T4 in fp16 and has a published
  probe-attack result (arXiv 2609.37737). The alternative is Llama-3-8B-Instruct: it allows direct
  replication of the 99.6% evasion result but needs both T4s and much more GPU time. **Status:**
  open (`configs/settings.yaml`).
