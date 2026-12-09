# Learning Notes

Short, plain-English explanations so every teammate can defend the work in a viva.

## Phase 0: Bootstrap
- **Why a Makefile and `uv`?** One command (`make check`, `make up`) does the same thing on every
  laptop and in CI. `uv` pins exact Python package versions in `uv.lock`, so "it works on my
  machine" problems disappear.
- **Why `make check` before anything is "done"?** It runs a linter (ruff), a type checker (mypy)
  and unit tests. These catch bugs early, before they can silently corrupt an experiment that
  costs GPU money.
- **Why a budget module this early?** GPU time is our scarcest resource. Every job prints its
  estimated GPU-seconds and INR cost first, and has a hard cap, so one runaway attack cannot eat
  the whole budget.
- **Why a threat model and ethics sign-off before attack code?** A robustness claim only means
  something against a clearly defined attacker (what they control and what they know). Attack
  research is dual-use, so we fix the rules (local models only, no published suffixes) before
  writing any attack.
- **Why Docker Compose?** Postgres (the results index), Redis (the job queue), MLflow (the
  experiment tracker), the API and the dashboard all start with one command and the same versions
  for everyone.

## Phase 1: data foundation
- **Why regenerate TaskTracker instead of downloading it?** Re-running the authors' own
  generation code and checking every output against their published hashes proves our data is
  *exactly* theirs. This lets us compare our probe numbers with the paper fairly (rule 8:
  reproduce before you innovate).
- **What are matched negatives?** For each attack we make three harmless "twins" that keep the
  same task, document, position and length: one with the injection replaced by plain text (clean
  twin), one with the attack's formatting but harmless words (look-alike), and one with a
  harmless instruction. A detector that fires on the twins has learned *where* or *how long* the
  text is, not *what it says*. Those are shortcuts.
- **Why split by group?** An attack and its twins share a `group_id` and always land in the same
  split. Otherwise the model could see a twin in training and its attack in testing, which is
  leakage that inflates scores.
- **Held-out templates and LODO.** Attack templates used in testing never appear in training, and
  LODO trains on every source except one, then tests on the one left out. Both measure whether a
  detector generalises to *new* attacks, which is what an adaptive attacker will bring.
- **A shortcut we already found:** in the official TaskTracker test set, clean documents come
  from HotpotQA and poisoned ones mostly from SQuAD. A detector could separate them by writing
  style alone. The Phase 3 shortcut audit (H2) will measure this.
- **Prevalence mixes.** In real use maybe 1 in 100 documents is an attack. We build test mixes
  at 1% and 10% attacks so we report precision (how many alarms are real), not just ROC curves.
- **Why the first gate failed, and why that's good.** An independent review found that
  LLMail attackers resubmitted near-copies of the same email, so "unique" emails leaked between
  train and test. Exact-match tests could not see it. We now cluster near-duplicates and keep
  each cluster in one split. Lesson: leakage checks must compare *normalised* text, not just ids.
- **Dev vs val.** Official val shares almost all attack templates with test, so choosing models on
  it would quietly tune on test-style attacks. A separate `dev` split, with templates and passages
  unseen in train and test, is used for model selection. Val is only used to set thresholds.

## Phase 2: activation extraction
- **What an "activation" is here.** We run Phi-3 on a prompt and read its internal state (a
  3,072-number vector per layer) at the last prompt token. We do it twice: with only the user's
  task ("before") and with task + document ("after"). The difference, `delta = after - before`,
  is what the document "did" to the model. If the document hijacks the task, the delta looks different.
  This is TaskTracker's idea, and we copy their exact prompt so our numbers are comparable.
- **Why a task-only cache.** The "before" state depends only on the task, so for an attack and
  its clean twin, look-alike and harmless twin (same task) we compute it once, not four times.
- **Prefill reuse.** A real chatbot already runs the whole prompt through the model before it
  writes its first word (the "prefill"). We read our states from that same pass, so the detector
  needs no extra model pass. A test checks the two routes give the same numbers.
- **Shards and resume.** Activations are saved in files of 2,000 examples. A file counts as
  finished only when its small `.json` label is written last. If Kaggle stops halfway, the rerun
  skips finished files and redoes only the missing ones.
- **Why float16 and 17 layers.** Kaggle's free GPUs have no bfloat16, so we store half precision
  (the round-trip error is tested). We keep 17 of the 32 layers to fit Kaggle's 20 GB output limit.
  They include TaskTracker's probe layers and give a pool of 16 layers for the random-layer defense (D2).
