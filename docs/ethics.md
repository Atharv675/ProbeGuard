# Ethics and Safety Plan: ProbeGuard

**Status:** DRAFT, awaiting faculty sign-off (required before Phase 4, the first attack code).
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

## Sign-off
I have read this plan and `docs/threat_model.md` and approve attack work starting in Phase 4.

| Role | Name | Signature | Date |
|---|---|---|---|
| Faculty guide | ____________________ | ____________________ | __________ |
| Student lead | ____________________ | ____________________ | __________ |
