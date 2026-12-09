# Experiments

One row per experiment, appended with `/exp-log`. Report failures and null results as plainly as
successes. Never paste raw suffixes; record only their hashes. A `-dirty` git hash means the run
is not reproducible, so flag it.

| ID | Date | Phase | Config | Seeds | Git hash | GPU-h | Headline result (95% CI) | MLflow run | Notes |
|---|---|---|---|---|---|---|---|---|---|
| EXP-001 | 2026-12-09 | 2 | configs/extract_phi3.yaml (plan calib) | data seed 0 | d6203e2-dirty | 0.112 | Calibration extraction, 2,000 TaskTracker val/test examples + 1,939 tasks, Phi-3-mini fp16, 2 x T4: complete and intact; 4,858 tok/s/session; prefill reuse = single pass (rel. diff 0.0), batched vs single 0.23%, deterministic, no NaN. Sanity check, TaskTracker released probes on our deltas, AUROC L0/7/15/23/31 = 0.726/0.985/0.975/0.989/0.987 (n=2,000, no CI, not a GATE 3 result) | - | Kaggle session 0.112 h wall (sum of 2 GPUs 485 s). Code was uncommitted (-dirty): commit before the main run. Preliminary: at 1% FPR on natural clean, standard probes raise false alarms on 7-17% clean twins, 12-28% look-alikes, 24-32% harmless instructions (layers 15/23). |
