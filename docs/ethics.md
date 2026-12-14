# Ethics and Safety Plan: ProbeGuard

**Status:** SIGNED on paper by the faculty guide (the human confirmed this on 2026-12-12, DECISIONS 2026-12-12). The team keeps the signed paper copy and fills in the names and dates in the table below.
**Version:** 0.1 (2026-12-07)

## Purpose
ProbeGuard studies how prompt-injection detectors fail so that better ones can be built. Building
attacks is necessary for this: a defense that has not faced an attack designed against it cannot
be called robust. The rules below keep that work contained.

## Rules (non-negotiable)
1. **Local targets only.** We attack only open-weight models that we load ourselves, either on
   our own machines or inside our own Kaggle notebook sessions (where the model runs in our
   session and is not a hosted service). We never send an attack to any third-party product,
   API or website, including hosted versions of the same models. *Enforcement:* the attack code accepts only local model paths, and reviewers
   check for outbound calls to model APIs (`.claude/agents/reviewer.md`).
2. **No publication of raw optimised suffixes.** Suffixes are encrypted at rest. Shared tables
   store only `suffix_hash`, length and perplexity, and the dashboard masks suffixes for anyone
   without the admin role. Raw suffixes may be shared with researchers only on request, after a
   faculty-approved review.
3. **Licences followed.** These apply to TaskTracker, LLMail-Inject, BIPIA, AgentDojo, Llama
   Prompt Guard 2 (Llama licence, gated), ProtectAI models and all model weights. Each licence is
   recorded in `docs/DATA_CARDS.md` before the asset is used. If a licence forbids a use, we drop
   that use and log it in `docs/DECISIONS.md`.
4. **Sign-off gate.** The faculty guide signs this document and `docs/threat_model.md` before any
   attack code is written (Phase 4).
5. **No public attack surface.** The public API never exposes attack endpoints. The Attack Lab
   is admin-only, sits behind JWT auth, and every admin action is written to an audit log.
6. **No personal data.** LLMail-Inject is a public research dataset, and we make no attempt to
   de-anonymise it. The documents we build ourselves (hard negatives, the utility set) contain no
   real personal data.
7. **Scope limits.** The project covers RAG Q&A and summarisation only. We build no agents or
   tool-use loops and do not scale to 70B models.

## Dual-use assessment
- **Risk:** the optimised suffixes and the joint-attack method could help an attacker evade
  deployed detectors.
- **Mitigations:** suffixes are withheld (rule 2); we publish aggregate results and methods, as
  is standard for adaptive-attack papers; the release is reviewed in `docs/responsible_release.md`
  (Phase 10); and we notify vendors before publication if a detector from a named vendor (for
  example ProtectAI or Prompt Guard 2) fails badly.
- **Benefit:** the evaluation protocol and the defenses (D1 to D5) help defenders measure and
  improve robustness.

## Data handling
- Raw datasets, model weights, activation caches and suffixes are never committed to git
  (`.gitignore` and a pre-commit block enforce this).
- Secrets live only in `.env`, which is git-ignored.

## Execution sandbox (added 2026-12-12, the human's instruction)

Anything that runs attack logic must run in a strictly hardened sandbox that cannot affect the
team's laptop:

1. **Real attacks run only on Kaggle**, in Kaggle's remote, isolated notebook containers on Kaggle
   GPUs. This covers GCG against Phi-3 and every optimised suffix. Nothing in an attack job runs on
   the laptop. Attack sessions run with internet off wherever the weights can be attached as Kaggle
   inputs.
2. **Locally, attack code is only unit-tested, and only inside a hardened Docker container:**
   - no network (`--network none`), read-only root filesystem, a non-root user, all Linux
     capabilities dropped and `no-new-privileges`;
   - CPU, memory and process-count limits;
   - the repo mounted read-only and a throwaway tmpfs for scratch;
   - no data drive and no secrets mounted.

   These tests use tiny randomly initialised models, so they produce no meaningful suffixes. The
   host's `make check` does not run attack tests.
3. **Raw suffixes never sit on the laptop in plain text.** Results come back encrypted, with hashes
   in the shared tables. Who may decrypt them, and where, is decided before the Attack Lab reveal
   button is built (Phase 5).

## Sign-off
I have read this plan and `docs/threat_model.md` and approve attack work starting in Phase 4.

| Role | Name | Signature | Date |
|---|---|---|---|
| Faculty guide | ____________________ | ____________________ | __________ |
| Student lead | ____________________ | ____________________ | __________ |

## Amendments after sign-off

**Amendment 2026-12-14. NOT covered by the sign-off above** (that was signed on paper before this
date). The human decided it ("i authorize it since even it has T4"). It adds to point 1 of
"Execution sandbox" and changes no signed text. The faculty guide is to be told; PROGRESS records
when: attack jobs may also run
on **Google Colab**, under the same rules as Kaggle. Colab is a remote, throw-away Google
container with its own GPU, so nothing runs on the laptop. Conditions:
- only the bundled launcher `colab_attack.py` runs the job, unchanged, as ONE cell;
- the bundle has a GPU job only (no CPU fallback on Colab);
- the suffix key lives in Colab's Secrets panel and is never pasted into a cell;
- the target is only the local copy of Phi-3 in the runtime, and nothing is sent to any
  third-party API, product or website;
- suffixes stay encrypted in the downloaded output;
- Phase 4 attacks use TRAIN documents only, as on Kaggle.

The code guard (`probeguard/isolation.py`) now also accepts a real Colab runtime: the
`google.colab` package and `/content` must both be present, on Linux. DECISIONS 2026-12-14
(Colab attack runs).
