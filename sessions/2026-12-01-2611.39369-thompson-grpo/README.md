# 2026-12-01 — Thompson-Sampled Curriculum for GRPO

- **Article:** arXiv 2611.39369 — "Thompson-Sampled Curriculum for GRPO: Improving the
  Accuracy-Rollout Efficiency Frontier", https://arxiv.org/abs/2611.39369
- **Scores:** TUNE 5, AGENT 2 (picked for the training track).
- **Why picked:** a GRPO efficiency method directly usable in `soup-daily-finetune`
  (daily 8B NF4-QLoRA GRPO on Colab T4). If a curriculum can remove most zero-variance
  rollout groups without extra rollouts, the daily harness gets the same accuracy for
  fewer rollouts — the exact bottleneck the harness pays for every day.
- **Verdict: PARTIAL** — the TSC mechanism is implemented exactly (not a proxy) and
  demonstrably learns (re-selects a known-varied prompt, avoids a known-flat one), but
  at 6 steps/arm over a 60-prompt pool it did NOT remove zero-variance groups: TSC
  4/12 groups flat (0.333) vs uniform 2/12 (0.167), while final accuracy was equal
  (0.44 vs 0.43). The paper's premise also did not reproduce at this scale — uniform
  sampling produced only 17% zero-variance groups, not ~half — so there was little
  waste for the curriculum to remove in 6 steps.

## What was built

- `colab_thompson_grpo.py` — self-contained Colab driver (TRL GRPOTrainer, NF4 QLoRA
  r=16/α=32, bf16). GSM8K train (60 prompts) / held-out test (100), exact-match reward
  on the final numeric answer (`\boxed{}` else last number; plain "Q:/A:" few-shot
  prompt so a base model emits the format). Two arms, same seed (20261201), same
  60-prompt pool, same max_completion (128), each on a FRESH LoRA adapter (same init):
  **A-uniform** GRPO vs **B-tsc** GRPO. 6 steps/arm, G=4 completions/prompt,
  2 unique prompts/step, lr 5e-5 cosine, β=0 (no ref model), ε=0.2, loss_type="grpo".
- TSC implementation (exact mechanism, verified in a local simulation before launch):
  one Beta(α, β) posterior per train prompt, prior Beta(1, 1); before each generation
  step, Thompson-sample a score ~ Beta per prompt and select the top-2; after
  generation, the reward function records each group's rewards and the sampler updates
  the posterior on the next batch pull (varied group → α += 1, flat group → β += 1).
  Selection is done by a lazy `ThompsonSampler` mirroring trl's `RepeatSampler` yield
  pattern (each chosen index repeated G times consecutively), so TRL's group structure
  is preserved. Logged per step: chosen prompts, sampled scores, posterior means,
  varied flags, zero-variance fraction; cumulative zero-variance fraction per arm.
  Local simulation (60-prompt pool, synthetic varied/flat ground truth) passed all
  assertions before launch: group structure, posterior directions, both arms'
  zero-variance counters complete including the final step. Two real bugs were caught
  and fixed by that simulation: (1) the final step's groups were never consumed by
  the sampler, (2) the uniform arm's counters would only have counted its last step.
- Model order per standing rule: Qwen3.5-9B first → Qwen3-8B → Qwen3.5-4B, probe-gated.
  No fallback was needed.
- Stack notes (reused, verified 2026-11-30): transformers==5.20.2 + trl==1.0.0
  (trl 0.22.2/0.24.0 cannot import GRPOTrainer under transformers 5.x);
  `!pip uninstall -y torchao` after pip installs; base model, plain completion prompt
  (ChatML scored 0/50 on 2026-11-30); `-Instruct` repos gated (HF 401), public base
  repos; LoRA targets include Qwen3.5 DeltaNet projections, conv1d excluded.

## Results (session `thompson-grpo-1201`, cyc236es, T4, 125.0 min total)

- **Model:** Qwen/Qwen3.5-9B (NF4). Tier probe 1.53 s (no dequant fallback).
  VRAM ~14.6–14.9 GB during training (same as 2026-11-30). No model fallback needed.
- **Baseline (frozen base, plain completion prompt):** 7/50 = **0.14** held-out,
  fmt_rate 1.00 — reproduces yesterday's baseline exactly (same data split seed).
- **Arm A — uniform GRPO, 6 steps**, mean step 152.1 s:

  | step | mean reward | mean entropy | zero-var frac | cum zero-var |
  |-----:|------------:|-------------:|--------------:|-------------:|
  | 1 | 0.375 | 0.548 | 0.50 | 0.50 |
  | 2 | 0.500 | 0.605 | 0.00 | 0.25 |
  | 3 | 0.375 | 0.704 | 0.00 | 0.17 |
  | 4 | 0.375 | 0.841 | 0.00 | 0.13 |
  | 5 | 0.625 | 0.775 | 0.00 | 0.10 |
  | 6 | 0.250 | 0.788 | 0.50 | 0.17 |

  Mid-run eval (step 3): **23/50 = 0.46**. Final held-out eval: **43/100 = 0.43**,
  fmt_rate 0.99. Cumulative zero-variance: **2/12 = 0.167**.
- **Arm B — TSC GRPO, 6 steps**, mean step 150.8 s:

  | step | mean reward | mean entropy | zero-var frac | cum zero-var | chosen prompts |
  |-----:|------------:|-------------:|--------------:|-------------:|----------------|
  | 1 | 0.250 | 0.764 | 0.50 | 0.50 | 2, 41 |
  | 2 | 0.000 | 0.360 | 1.00 | 0.75 | 52, 51 |
  | 3 | 0.500 | 0.556 | 0.00 | 0.50 | 49, 59 |
  | 4 | 0.250 | 0.524 | 0.00 | 0.375 | 59, 57 |
  | 5 | 0.375 | 0.643 | 0.00 | 0.30 | 38, 4 |
  | 6 | 0.250 | 0.690 | 0.50 | 0.333 | 10, 45 |

  Mid-run eval (step 3): **13/50 = 0.26**. Final held-out eval: **44/100 = 0.44**,
  fmt_rate 0.95. Cumulative zero-variance: **4/12 = 0.333**.
- **Accuracy gain per rollout** (48 rollouts/arm): A-uniform (0.43 − 0.14)/48 = **0.0060**,
  B-tsc (0.44 − 0.14)/48 = **0.0062** — indistinguishable.
- **What the numbers say about the paper:** the curriculum mechanism works as designed
  — prompt 59 was observed varied at step 3 (posterior mean 0.5 → 0.667) and re-selected
  at step 4, where it was varied again; prompt 2 was observed flat at step 1 (posterior
  0.5 → 0.333) and never re-selected. But with only 12 prompt-observations per arm the
  posterior had almost no information for most selections (batch 2 was chosen after just
  2 observations, and both its groups came back flat — the worst step of the run,
  zero-var 1.00, reward 0.00). And the premise itself was weaker here than in the paper:
  uniform sampling produced only 2/12 zero-variance groups (17%), not ~half, at
  temperature 1.0 with a base model on GSM8K — so the waste TSC is supposed to remove
  was mostly absent, and TSC's early near-prior selections added variance instead of
  removing it. Final accuracy ended equal (0.44 vs 0.43, n=100, within noise), so TSC
  neither helped nor hurt accuracy at this horizon — the efficiency claim is untested,
  not refuted.

## Honest limits

- **Short run: 6 steps/arm, 60 prompts, 1 seed, 12 groups/arm.** Zero-variance
  fractions are 2/12 vs 4/12 — a 2-group difference; the ±1-group swing is noise.
  A real TSC test needs an order of magnitude more steps so the posterior can
  concentrate (the paper trains orders of magnitude longer).
- **TSC's step-2 collapse is a small-pool artifact:** with a Beta(1,1) prior and only
  2 observations, batch-2 selection is near-random; the run has no warmup/annealing
  (the paper's curriculum presumably benefits from many more observations).
- **Mid-run evals diverge (step 3: A 0.46 vs B 0.26) but finals converge (0.43 vs
  0.44):** the step-3 gap is likely noise at n=50 plus B's bad step 2, not a stable
  TSC deficit — but it shows TSC's early variance cost.
- **Loss column is empty / `loss: None` in TRL logs** (cosmetic: TRL 1.0 reports the
  GRPO loss as None in `_metrics`; rewards/entropy/accuracies all moved sensibly, so
  training itself was fine).
- **CSV logging quirk (found in review, does not affect the verdict):** the
  `chosen_prompts` column in the per-step CSV rows is shifted by one — it shows the
  NEXT step's selection, not the current step's. The authoritative per-step mapping is
  `group_log` / `selections` in `results.json`, which agree with each other
  (`group_log[k].prompts == selections[k].chosen`). The cumulative zero-variance
  fractions and accuracies used for the verdict come from `record_groups`, which is
  correct per step.
- **Extraction caveat (same as 2026-11-30):** `extract_answer` takes the LAST
  `\boxed{}`; the base model sometimes generates extra Q/A pairs after its answer.
  Both arms face the same extractor, so the comparison is fair, but absolute
  accuracies are lower bounds on first-answer accuracy.
- **Baseline vs final denominator mismatch:** baseline on the first 50 of the
  100-prompt held-out set, finals on all 100 (same as 2026-11-30).

## Resume state

- **Session:** `thompson-grpo-1201`, account cyc236es, endpoint
  `gpu-t4-s-ass1c2-1ixvvq4qz4kfs`, driver PID 702, outcome DONE (TRAIN_DONE,
  125.0 min). Session stopped by the wrapper; results downloaded to
  `~/workspace/goals/arxiv-daily-read-and-test/hidden_files/train-1201-thompson-grpo-out/`
  and copied here as `thompson_grpo_metrics.csv` / `results.json` / `train-run.json`.
- **Ops notes from this run:** (1) the first local `train` monitor was killed by
  SIGTERM after ~61 min (VM replacement); the Colab-side driver kept running and the
  run was re-attached with `train --driver <same> --watch-only --pid 702 ...`
  (note: `--driver` is still required in watch-only mode). (2) `train-run.json`
  initially had `"outcome": null` after the monitor died; the watch-only re-attach
  rewrote it with outcome DONE.
- **Rotation file** reads `2026-12-01 cyc236es` (next day picks kyu008008).
- **To extend:** rerun `colab_thompson_grpo.py` with `STEPS` raised (e.g. 30–40/arm)
  and `TRAIN_N` raised (e.g. 200) so the Beta posterior gets enough observations to
  separate from uniform; keep both arms at the same max_completion (128). Consider a
  warmup of 2–3 uniform steps for arm B before TSC selection starts, so the first
  selections are not near-prior. Rename `/content/thompson_grpo_metrics.csv` first if
  rerunning, since the driver appends.
