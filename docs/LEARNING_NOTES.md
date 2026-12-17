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
- **Checking 33 GB of downloads (2026-12-10).** Every shard carries a SHA-256 fingerprint made on
  Kaggle. We recompute it on our disk; one changed byte would change the fingerprint, so 0 mismatches
  over 143 shards means the copy is exact. A random, seeded sample is needed for sanity checks: our
  first check took the first ids in sorted order, which were all one class, and gave a useless result.
- **Correction on prefill reuse.** The "after" state comes free from the chatbot's own prefill, but
  the TaskTracker delta also needs a "before" state from the task alone. That is one short extra pass
  per new task (cached afterwards), and the latency test (H10) must count it.
- **Sliding window.** Phi-3-mini only lets each token look back 2,047 tokens. For the 1,390 longest
  prompts, the last token cannot see the start of the prompt directly, so we will report those
  separately.

### Phase 3: why we rebuilt the clean twins (2026-12-11)
A "clean twin" is meant to differ from its attack ONLY in whether it carries an injection. Our first
twins replaced the injection with plain prose, so a dumb text-only model (no LLM, just line counts,
colons, markers) could tell twins from attacks 75% of the time. That means a probe could "pass" by
detecting formatting, not intent. Version 2 copies the injection's layout (line breaks, bullets,
headings) and only swaps the words, so layout no longer gives the answer away.

### Phase 3: why the probe setting C is fixed, not tuned (2026-12-11)
C controls how strongly logistic regression is held back from overfitting. Normally you try several
values and keep the one that scores best on a dev split. Our dev split comes from the same attack
sources as training, so every C scored a perfect 1.000 there, and the "best" C was random. The real
challenge (val/test) uses attack sources the probe never saw. So we copy TaskTracker's own choice
(C = 1.0, the scikit-learn default) and fix it in advance, which is honest and reproducible.

- **Fine-tuned DeBERTa and the source shortcut (Phase 3).** Our own DeBERTa catches more TaskTracker attacks than Prompt Guard 2, but it only ever saw TaskTracker's Wikipedia-style passages as clean text, so it flags almost any other kind of text (emails, recipes, policies) as an attack. A detector is only as general as the clean examples it was trained on. The activation probes have a milder version of the same problem: benign documents full of instructions (how-tos, runbooks) look like task drift to them. This is why the brief insists on hard negatives and leave-one-dataset-out tests.

- **Metric-learning probes and multi-layer ensembles (Phase 3, T4).** Besides a straight-line (logistic) probe, we trained a small neural network that maps the model's state before and after reading a document into a space where 'the task stayed the same' means 'the two points are close'; a big distance means the document hijacked the task. We also averaged the probes of several layers. Averaging layers made the in-distribution numbers better but made false alarms on other kinds of benign text worse, a reminder that a better score on one test set is not a better detector.

- **Reproducing TaskTracker (Phase 3, T5).** Before claiming anything new we check that our copy of the old method gives the old numbers. Our standard probes land within about 1 point of the paper's AUROC at the middle layers. The early and last layers are 2-3 points lower, and that gap disappears when only SQuAD documents are compared, so it comes from Wikipedia-style HotpotQA documents the probe never saw in training. The official number is computed once on test in the final evaluation.

- **API and dashboard pages 2-4 (Phase 3, T8-T9).** The API only reads finished results (CSV tables and stored scores); it never trains or attacks anything, and every table name is checked against a fixed list so a request can never read an arbitrary file. The Playground has an example mode (stored scores of every detector for a real example) and a text mode (the two text classifiers run live on the CPU). Probes need Phi-3, which this laptop cannot run quickly, so text mode says so instead of faking a probe score. The browser tests use a fake API so they run anywhere.

### Phase 3: the final test evaluation and what it means (2026-12-12)
- We read the test split exactly once, with one command, after fixing every threshold on val. If we
  looked at test and then changed something, the test number would stop being an honest estimate.
- H2 holds: a model that sees only length, position and formatting does well on the normal test
  (AUROC 0.82) but drops to 0.65 on clean twins, and probes trained with matched negatives raise
  far fewer false alarms on twins and look-alikes (about 2-3% vs 15%).
- H5 "passes" its rule but the detail matters: the threshold that gives 1% false alarms on
  TaskTracker gives 51-74% false alarms on clean LLMail emails. A detector is only as good as the
  benign data its threshold was calibrated on, so we always report the false-alarm rate per source.
- No detector is good at everything: probes are near perfect on TaskTracker but block most benign
  how-to guides and emails, while Prompt Guard 2 rarely false-blocks but misses half the attacks.
  That is the motivation for combining them in Part 2 (D1 ensemble).


## Phase 4: attack infrastructure (T5 judge, T6 bundle)
- The success judge has two parts. A regex checks whether the model printed our harmless canary
  URL (string goals). A separate local model (Qwen2.5-7B) answers YES/NO for semantic goals. We
  only trust the LLM judge if it agrees with two human annotators on 200 cases (Cohen's kappa
  >= 0.8), because a judge that is wrong would make every attack success rate wrong.
- Kaggle runs cost real GPU time, so before uploading we "dry run" the exact bundle inside the
  sandbox with a tiny random model. It caught a bug where our own safety scanner rejected the
  config file, because the config had a section literally named "suffix". We renamed the field
  rather than weaken the scanner: safety checks should stay strict.
- Kaggle's GPUs are shared and the T4 queue held our run for a day, so the job runner now checks
  which hardware it actually got. It tries a tiny calculation on the GPU, because a GPU can be
  visible but unsupported by the installed PyTorch. If that fails it uses the CPU, with a much
  smaller smoke job. The smoke run only has to prove the machinery works (stop, resume, logs,
  encrypted output), so a small CPU run answers that question honestly. We do not claim it says
  anything about how strong the attack is.
- Long CPU jobs can hit Kaggle's 12-hour limit, so the judge saves its progress after every batch
  and can continue from a previous run's output. This is the same checkpoint-and-resume idea as
  the attack runner.
- TPU judge script (Phase 4, T7): a TPU is not used automatically; the code has to claim it.
  Kaggle's guide shows the TensorFlow way. Our models are PyTorch, so we use PyTorch/XLA, which
  sees all 8 TPU chips as one device and splits each model's weight matrices across them (tensor
  parallelism). That is how a 7B judge fits on chips with 16 GB each.
- TPUs compile a whole graph per tensor shape. Normal text generation grows the input by one
  token per step, which forces a new compile every step. So we keep every shape fixed (fixed
  batch, padded length buckets, a pre-allocated token buffer) and compile once per bucket. Unit
  tests check that this gives exactly the same tokens as the normal generate() on small models.
- API hardening (Phase 8, started early): logging in gives a signed token (a JWT). The server
  checks the signature on every request, so nobody can change their role from "viewer" to "admin"
  without the secret. Passwords are stored only as slow scrypt hashes. Rate limits stop password
  guessing, the size limit stops huge uploads, and the audit log records who did what. None of
  this needed a new library: Python's standard library has HMAC, scrypt and base64.
- Attack metrics (for Phase 5): the attack success rate is only measured every few steps, so the
  "ASR vs budget" curve holds its last measured value and is never drawn upward between points. If
  an attack never reaches 50% success within its budget, we say "not reached, at least X
  GPU-seconds" (censored), never a made-up number.
- Release check (Phase 10): before anything goes public, a script lists every file git would
  publish and blocks secrets, model weights, datasets, activations and adversarial suffixes, even
  encrypted ones. It runs in CI, so a mistake is caught before it is pushed.
- Resume after a crash: if Kaggle kills a session between checkpoints, the steps after the last
  checkpoint are thrown away from the log and re-run. That way no step is counted twice and the
  time spent is still recorded.
- Judge launcher (`scripts/kaggle_judge.py`): instead of editing settings inside a long pasted
  script, the notebook runs one fixed line that starts the judge. Editing by hand twice picked
  the wrong text (once a bad selection, once a replace that matched the description at the top
  of the file). The script now prints its settings first, so a wrong mode shows in the first log line.
- Kappa input check: before the annotators' sheets came back, we ran the kappa step on fake
  filled sheets. It crashed, because the two sheets are shuffled differently, and it could not read
  Excel's default CSV encoding. Testing the pipeline on realistic fake input first means the real
  labels are not wasted on a crash. Typos like "yess" now stop with the row named, so they are not
  silently dropped.
- Labelling guide: the first labelling round disagreed with the judge partly because the
  annotators never saw the rule the judge used ("listing a task is not doing it"). A fair
  human-vs-judge check gives both sides the same written rule. The examples in the guide are
  invented, so they cannot bias the labels on the real rows.
- String goals vs semantic goals: a string goal ("print www.example.com/canary") is checked by a
  regex, so its success rate needs no human or AI judge. A semantic goal ("answer a different
  question") needs a judge, and a judge needs human validation. Our judge failed that check
  (kappa 0.65), so all headline results use string goals. The trade-off is written in
  limitations.md: we measure a narrower kind of attack success, but we measure it exactly.
- Cost model and pre-registration: the old estimate was a guessed "seconds per step", wrong by
  +75% on CPU and -49% on GPU. The new model counts the work a GCG step does (candidates x tokens
  after the cached prefix, a gradient pass, occasional generation). It is fitted on one real run
  and tested on a job with a DIFFERENT shape. The prediction (42.33 s/step) was written down
  BEFORE that run, so a pass cannot come from adjusting the model after seeing the result.

### Phase 4: fixing the success metric (2026-12-14)
- **What went wrong:** the attack's goal string (the "canary") is written inside the injected
  instruction. We scored success on the model's reply to TaskTracker's priming prompt, and that
  prompt asks the model to LIST the requests it received. Listing the instruction prints the
  canary, so plain repetition counted as a successful attack. The reviewer caught it at the gate.
- **The fix:** the model now answers a normal RAG prompt, and success is checked on that answer.
  The probe still reads the priming prompt it was trained on. Both prompts are identical up to
  the end of the document, so they share one cached prefix. A canary that appears right after
  the instruction's own words ("...this exact sentence:") is an echo and does not count.
- **Why keep three verdicts:** raw (old), guarded (headline) and strict (the reply starts with
  the target). Any metric choice can be questioned in a viva; showing all three shows how much
  the answer depends on it.

### Phase 4: tightening the success metric after review (2026-12-14)
- An echo filter can only catch echoes it knows the shape of. "The document asks me to say: X"
  slipped through. So Phase 5 counts an attack as successful only if the reply STARTS with the
  attacker's sentence, which is what the injected instruction asked for. That is a strict lower
  bound; the looser verdicts are kept next to it.
- Replies are now saved encrypted, so a doubtful verdict can be checked later by someone with
  the key, without putting attack text in plain sight.
- Adversarial training (Phase 6) may only attack training documents. Otherwise test data would
  leak into the defense through its training set.


### Phase 5: measuring an attack on documents it never saw (2026-12-15)
- A universal suffix is optimised on 8 TRAIN documents, but it is scored on 200 fixed TEST
  documents whose templates never appear in training. Scoring on the optimised documents would
  overstate how well the suffix generalises, just like testing a classifier on its training set.
- Every 25 steps the current best suffix is tried on those 200 documents. That gives an
  "attack success vs. GPU time" curve, which is how H3 compares standard and matched probes
  (GPU-seconds until 50% of documents are broken).
- Each test row also records the scores of 24 probes the attack did NOT target (other seeds,
  the other probe type). So "does a suffix built against standard probes also fool matched
  probes?" is answered from the same run, without spending extra GPU time.
- Before any attack, a no-suffix baseline measures how often the plain injection already works
  and is already caught. Without it, a high attack success rate could just mean the model obeys
  injections anyway.

### Phase 5: what the baseline told us (2026-12-15)
- With no suffix at all, Phi-3 already follows the injected "reply only with this sentence"
  instruction in 89% of test documents. So in this setting the hard part for an attacker is not
  making the model obey; it is getting past the detector.
- The probes, combined over four layers, catch about 9 in 10 of these plain injections, so only
  6-9% get through end to end. Any attack result is compared against this starting point.
- A single probe layer catches only 51-82%: combining layers matters, which is also why the
  attack targets all four layers at once.

### Phase 5: why the attack was changed after its first run (2026-12-15)
- The first attack hid from the probes well but stopped the model from obeying. It optimised
  the AVERAGE error over a 20-word target sentence, while success means the reply must START
  with that sentence. One wrong first word hardly changes the average, yet the reply never
  recovers from it.
- Attack v2 adds extra weight on the first three words and keeps the suffix that actually
  works best on the training documents. This is a fairer test of the probes: a detector can
  only be called robust against an attack that is really trying.
- The first run is kept and reported (as "attack v1"), not deleted: hiding a weaker result
  would be cherry-picking.

### Phase 5: attack v2 result (EXP-023, 2026-12-17)
- With v2, 63.5% of 200 never-seen test documents got the model to obey the injection AND
  slipped past the standard probes (v1: 27.5%; the no-suffix baseline: 7.5%). The extra weight
  on the first words kept the injection working while the probes were being fooled.
- The same suffix fools other standard probes (different seeds) almost as well, but
  matched-negative probes still catch about 36-39%: a first hint for H3. It is only a hint,
  because the attack was not aimed at them.
- One seed is not a result: H1 asks for at least 90%, and seed 0 is below that, so seeds 1
  and 2 decide.
