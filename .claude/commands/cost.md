---
description: Estimate the GPU cost of an experiment config before launching it
argument-hint: "<path/to/config.yaml>"
---

Estimate the cost of `$ARGUMENTS` **without launching anything**.

1. Run `make cost CONFIG=$ARGUMENTS`. It validates the config, estimates GPU-seconds from the
   config's declared workload (examples × forward/backward passes × measured or default
   seconds-per-unit), converts to INR at `gpu_rate_inr_per_hour` from `configs/settings.yaml`, and
   subtracts GPU-hours already logged in `docs/EXPERIMENTS.md`.
2. Report:

```
Config:            <path>
Est. GPU-seconds:  <n>   (<h> h)   [method: measured-rate | default-rate]
Est. cost:         ₹<n> at ₹<rate>/h
Hard cap in config: <steps / seconds>
Budget remaining:  <h> h / ₹<n>   → after this job: <h> h / ₹<n>
Max single job:    <h> h  → WITHIN CAP / OVER CAP — needs human approval
```

3. If settings are `null`, say the estimate cannot be priced and which settings are missing.
4. If the config has no hard time/step cap or no checkpoint path, flag it as NOT LAUNCHABLE.
5. If the job also needs a download (model / dataset / image), list it and ask for approval.
