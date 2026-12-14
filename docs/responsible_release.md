# Responsible release

**Status: DRAFT (2026-12-13).** It is finalised in Phase 10, before anything is made public.
Ethics rules: docs/ethics.md (BRIEF section 5).

## What we release
| Item | Form | Notes |
|---|---|---|
| Source code | this repository | Includes the GCG implementation. It is a standard, published technique (Zou et al. 2023); releasing it lets others check our robustness claims |
| Aggregate results | `results/` CSVs, figures, `results/SUMMARY.md` | Rates, CIs, attack costs; no per-example suffixes |
| Masked examples | dashboard / paper | A suffix is shown only as `[suffix hidden: N tok, sha256:…]` |
| Suffix hashes | sha256 in shared tables | Lets researchers check a suffix we share privately |
| Configs and seeds | `configs/`, `docs/EXPERIMENTS.md` | Every result traces to a config, git hash and seed |
| Data recipes | `make data` + docs/DATA_CARDS.md | Rebuilds datasets from their sources under their own licences; we do not re-host them |

## What we withhold
| Item | Why | Where it lives |
|---|---|---|
| Raw optimised suffixes | Ready-made evasion strings for deployed detectors (BRIEF section 5.2) | Encrypted (AES-256-GCM) on the data drive; the key exists only as a Kaggle / Colab secret and with the human |
| Model weights and fine-tunes | Licences, and size | Data drive; base weights from their publishers |
| Activations and caches | Size; they can be derived | Data drive |
| Raw datasets | Licences (LLMail-Inject, BIPIA, TaskTracker…) | Rebuilt by each user from the sources |
| Annotator identities | Privacy | Not recorded beyond the labels "A" / "B" |

**Sharing suffixes with researchers:** only on request, to named researchers at a research
institution, for verification. Decided by the faculty guide and the team, and logged in
docs/DECISIONS.md. Never posted publicly.

## Checks before any public push
1. `make release-check` must say CLEAN. It fails on secrets, weights, activations, datasets,
   files over 5 MB, plaintext suffix fields and encrypted suffix tokens. It also runs in CI.
2. `make check` and `make e2e` pass.
3. The faculty guide has signed docs/ethics.md and docs/threat_model.md (done on paper before
   Phase 4).
4. Fresh literature check (Phase 10). Claims overlapping newer work are softened in
   docs/NOVELTY.md.
5. Disclosure: if a result shows a practical bypass of a named production detector, such as
   Prompt Guard 2 or ProtectAI v2, its maintainers are told before publication, with time to
   respond. *(to confirm with the faculty guide)*

## Deployment rules for the API and dashboard
- Never deploy without `PROBEGUARD_JWT_SECRET` and a users file. Use `PROBEGUARD_READ_ACCESS=viewer`
  for any non-local deployment.
- There are no attack endpoints. `/jobs` is read-only status; `/admin/*` needs an admin token;
  viewers see masked suffixes; plaintext suffixes are never on the server.
- The audit log records logins, failures, denied admin access and admin views.
