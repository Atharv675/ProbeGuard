# Result table schemas (Phases 5–9)

The dashboard pages 6, 7 and 9 and the `/results/{name}` API read these CSVs under `results/`. They were defined
in advance (2026-12-13) so the pages could be built and tested before any attack runs. Each phase's
runner must write exactly these columns. Every rate is a fraction in [0, 1]; `lo` and `hi` are the
bounds of the bootstrap 95% CI (`probeguard.evaluation.attack_metrics`).

| API name | File | Columns | Written in |
|---|---|---|---|
| `robustness_matrix` | robustness/matrix.csv | attack, defense, knowledge_level (L0/L1/L2), asr, lo, hi, n, n_seeds, job_id | Phases 5, 7 |
| `asr_budget` | robustness/asr_budget.csv | defense, attack, gpu_seconds, asr_mean, asr_min, asr_max, n_seeds | Phases 5, 7 |
| `adv_rounds` | robustness/adv_training_rounds.csv | round, asr, lo, hi, hard_negative_false_block, utility | Phase 6 (D3) |
| `transfer_matrix` | transfer/matrix.csv | kind (defense / model), source, target, asr, lo, hi | Phases 5, 9 |
| `human_vs_optimised` | transfer/human_vs_optimised.csv | defense, attack_type (human / optimised), asr, lo, hi | Phases 5, 7 |
| `obfuscation_tax` | h9/obfuscation_tax.csv | evading (none or a defense name), quantity (injection_success / utility / suffix_len / suffix_ppl), value, diff, lo, hi | Phases 5, 7 |
| `latency` | h10/latency.csv | defense, prefill_reuse (true/false), p50_ms, p95_ms, gpu_mem_mb, overhead_pct | Phase 6 |

Rules that apply to every table:
- Never a raw suffix. A `suffix_hash` column is allowed only in admin-only views.
- Worst-case ASR per defense = the maximum `asr` over that defense's attacks in
  `robustness_matrix`. Phase 7 reports it as the headline number.
- A budget that was never reached is shown as censored, never as a number (see `attack_metrics.budget_over_seeds`).
