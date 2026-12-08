# GPU Budget Plan (Kaggle)

**Status:** revised on 2026-12-07 for **Kaggle notebooks**. The numbers are rough until we measure
throughput in Phase 2 (extraction) and Phase 4 (GCG). `make budget` prints the live version from
`configs/settings.yaml`.

## Compute we have
| Item | Value | Note |
|---|---|---|
| GPU | Kaggle T4×2 or P100, 16 GB each | No bf16 on these GPUs, so we use fp16. Phi-3-mini fp16 ≈ 7.6 GB, so it fits on one 16 GB GPU. |
| Cost | ₹0 | Free tier. |
| Quota | ~30 GPU-h per week per account | **Verify** on Kaggle; the limit changes. Each real teammate may use their own account. One person running several accounts breaks Kaggle's rules. |
| Session cap | 12 h | Every job must checkpoint and resume. The single-job cap is set to 11 h. |
| Planning budget | **450 GPU-h** (1 account) | 25 GPU-weeks (weeks 7–31) × 30 h × ~60% usable. This scales with the number of accounts. |

## Why the scope is reduced
The brief-sized plan is about 582 A100-hours. A T4 is roughly 3–5× slower than an A100 (about
320 vs 1,555 GB/s of memory bandwidth), so that plan would need **about 1,700–2,300 T4-hours**,
which is far beyond the quota. The reduced plan keeps every hypothesis but trims volume:

| Lever | Saving |
|---|---|
| Subsample the TaskTracker *train* split to ~100–150k examples (val/test kept in full) | Extraction about 3–4× cheaper |
| Extract ~12 candidate layers (chosen on validation), not all 32 | Disk about 2.7× smaller |
| GCG reuses the KV cache for the fixed prefix (task + document before the suffix) | Each step about 5–10× cheaper |
| GCG candidate batch ~128 (not 512); universal suffixes over ~10 prompts | Fits in 16 GB |
| D3 adversarial training: 3 rounds (the brief allows up to 5) | About 40% of Phase 6 |
| Phase 9 second model: probes, D1 and the L2 joint attack only | About half of Phase 9 |

## Per-phase estimate (T4 GPU-hours)
| Phase | GPU-h | What drives it |
|---|---:|---|
| 0 Bootstrap | 0 | |
| 1 Data | 0 | CPU only. Hard negatives and the utility set come from templates and SQuAD (no LLM). |
| 2 Extraction | 10 | ≈0.15–0.2 s per example (600 tokens, fp16) × ~150k examples + other sources. |
| 3 Baselines | 12 | DeBERTa fine-tune (3 seeds), Prompt Guard 2 and ProtectAI inference, perplexity scoring. Probes train on CPU. |
| 4 Attack infra | 8 | Smoke attacks, judge, 200 human-label cases. |
| 5 BREAK | 80 | ~30 GCG runs × ~2 h (std, MN, 3 classifiers, L1 surrogates, sweeps, 3 seeds) + L0 paraphrases. |
| 6 DEFEND | 40 | 3 adversarial-training rounds + latency benchmarks. |
| 7 Re-attack | 80 | Joint ensemble GCG, EOT, attacks on D3 and the combos, 3 seeds. |
| 8 Dashboard/API | 2 | Load test. |
| 9 Second model | 40 | Reduced scope (above). |
| 10 Reproduce | 4 | Spot reruns. |
| **Subtotal** | **276** | |
| +25% contingency | 69 | |
| **Total** | **345** | Fits 450 h with 1 account. Peak weeks are Phases 5 and 7 (about 16–20 h/week). |

If throughput measured in Phase 2 or 4 is more than 30% worse than assumed, we re-plan at that gate.

## Storage
| Where | What | Size |
|---|---|---|
| **D: (WD Elements HDD, 895 GB free)** | Raw datasets, built Parquet files, HF cache, synced Kaggle outputs, run logs | Phase 1 is a few GB; total well under 100 GB |
| Kaggle private Datasets | Activation caches (12 layers × 3072 × fp16 × 2 positions ≈ 147 KB per example → ~150k examples ≈ 22 GB) | Versioned; probes can train on Kaggle CPU |
| C: | Code, virtual environments, Docker volumes | A few GB |

An HDD is fine for this: the files are large and read sequentially, and the heavy random I/O
happens on Kaggle.

## Spending log
Actual GPU-hours are logged per experiment in `docs/EXPERIMENTS.md` (Kaggle session time), and
`make budget` sums them against the quota.
