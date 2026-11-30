# 2026-11-30 — Diagnosing and Stabilizing RLVR Training through Entropy Dynamics

- **Article:** arXiv 2611.36306 — "Diagnosing and Stabilizing RLVR Training through Entropy Dynamics"
  (Prasanth YSS, Zhichen Ren, Guangwei Yu, Satya Krishna Gorti), https://arxiv.org/abs/2611.36306
- **Scores:** TUNE 5, AGENT 2 (picked for the training track).
- **Why picked:** directly actionable for the daily fine-tune harness — if entropy dynamics predict RLVR
  collapse, an entropy gate is a cheap stabilizer for RL fine-tuning in `soup-daily-finetune`
  (daily 8B NF4-QLoRA on Colab T4) and the `hermes-gi-egtkg-finetune` medical-LoRA pattern. The claim
  is testable at small scale: two short GRPO arms, same seed/data/prompts, one with the gate.
- **Verdict: PARTIAL** — entropy tracking works and the paper's entropy-rise association is visible in
  both arms, but neither arm collapsed in this short run and the gate never fired (tau-floor
  miscalibration, see below), so the stabilization claim is untested at this scale.

## What was built

- `colab_entropy_rlvr.py` — self-contained Colab driver (TRL GRPOTrainer, NF4 QLoRA r=16/α=32, bf16).
  GSM8K train (200 prompts) / held-out test (100), exact-match reward on the final numeric answer
  (`\boxed{}` else last number; few-shot prompt so a base model emits the format).
  Two arms, same seed (20261130), same data order, each on a FRESH LoRA adapter (same init):
  **A-vanilla** GRPO vs **B-gated** GRPO. Planned 40 steps/arm, G=4 completions/prompt,
  2 unique prompts/step, max_completion_length 160, lr 5e-5 cosine, β=0 (no ref model), ε=0.2,
  loss_type="grpo". Actual: 5 steps/arm (slow-step stop, see Results).
- Entropy-gate proxy (documented, NOT the paper's exact estimator): per step,
  `dH_hat = -eta * <grad_H, grad_L>` over LoRA params, where H = mean token entropy of sampled
  completions and L = GRPO loss (first-order: `dH ≈ grad_H · dtheta`, `dtheta = -eta·grad_L`).
  Arm B calibrates `tau = 3 × mean(|dH_hat|)` over 3 ungated warmup steps (floor 1e-4); if
  `dH_hat > tau` the gradient is scaled by `tau/dH_hat`, and the step is skipped if `dH_hat > 5·tau`.
  The entropy gradient needs a second forward+backward per step (TRL computes entropy under no_grad).
  Limitation: AdamW rescales per parameter, so `dH_hat` is a directional proxy for the SGD-form step,
  not an exact AdamW prediction — the gate acts on relative magnitude vs warmup.
- Model order per standing rule: Qwen3.5-9B first → Qwen3-8B → Qwen3.5-4B bf16. Each tier is
  probe-gated (tiny forward+backward must finish in <45 s; the 2026-11-28 8B NF4 failure was
  minutes/step via the bitsandbytes `_dequant_linear_fallback`).
- Stack notes (verified before launch): Qwen3.5 has no modeling in transformers 4.57.1, so the
  Qwen3.5 tiers use transformers==5.20.2 (2026-11-27 frozen-factor precedent) + trl==1.0.0
  (GRPOTrainer API verified against source; subclass + gate smoke-tested on CPU with a tiny random
  model: 3 gated steps, tau calibrated). trl 0.22.2/0.24.0 were REJECTED by that smoke test: they
  cannot import GRPOTrainer under transformers 5.20.2 (transformers 5.x changed
  `_is_package_available` to return a `(bool, version)` tuple, so every trl optional-import guard
  is always truthy; llm-blender is additionally broken on transformers 5.x). `-Instruct` repos are
  gated (HF 401) with no token available to the driver, so public base repos are used. LoRA targets
  for Qwen3.5 include the DeltaNet projections (`in_proj_qkv/z/b/a`, `out_proj`), conv1d excluded
  (2026-11-25 probe).

## Results (run 2, session `entropy-rlvr-1130b`, ppoppo205, T4, 100.4 min total)

- **Model:** Qwen/Qwen3.5-9B (NF4). Tier probe 1.5 s (no dequant fallback — the 2026-11-28 8B failure
  does not reproduce on this stack). VRAM 7.12 GB at load, ~14.6–14.9 GB during training. No model
  fallback was needed.
- **Baseline (frozen base, plain completion prompt):** 7/50 = **0.14** held-out, fmt_rate 1.00.
  (Run 1 used the tokenizer's ChatML template and scored 0/50 — a base model does not follow ChatML;
  the plain "Q:/A:" few-shot prompt fixed the format completely. See run-1 note below.)
- **Arm A — vanilla GRPO, 5 steps** (stopped: slow steps, mean last-5 243 s > 90 s), max_completion 160,
  mean step 243.3 s:

  | step | mean reward | mean entropy | dH_hat |
  |-----:|------------:|-------------:|-------:|
  | 1 | 0.25 | 0.6577 | -8e-06 |
  | 2 | 0.50 | 0.6565 | -1e-06 |
  | 3 | 0.50 | 0.6405 | 7e-06 |
  | 4 | 0.50 | 0.7603 | -1.1e-05 |
  | 5 | 0.625 | 0.7539 | -2e-05 |

  Final held-out eval: **67/100 = 0.67**, fmt_rate 0.99. Mean entropy 0.694, max 0.760.
- **Arm B — entropy-gated GRPO, 5 steps** (stopped: slow steps, mean last-5 173 s > 90 s),
  shrunk to 25 planned steps / max_completion 96 (arm A was slow), mean step 173.0 s:

  | step | mean reward | mean entropy | dH_hat | gate |
  |-----:|------------:|-------------:|-------:|:----:|
  | 1 | 0.125 | 0.6970 | 3e-06 | warmup |
  | 2 | 0.125 | 0.6018 | -2e-06 | warmup |
  | 3 | 0.25 | 0.4481 | 1e-06 | warmup (tau → 0.0001) |
  | 4 | 0.75 | 0.8458 | 2e-06 | 0 (no fire) |
  | 5 | 0.50 | 0.5057 | -0.0 | 0 (no fire) |

  Final held-out eval: **63/100 = 0.63**, fmt_rate 0.99. Mean entropy 0.620, max 0.846.
  **Gate fires: 0/5.** tau calibrated to the 1e-4 floor, but warmup |dH_hat| was only ~1e-6–3e-6
  (mean 8e-07, max 3e-06) — the floor sits 30–100× above the observed scale, so the gate could
  never fire. Arm B therefore ran effectively ungated; its lower mean entropy (0.62 vs 0.69) is
  confounded by its shorter completions (96 vs 160 tokens), not by gating.
- **What the numbers say about the paper:** the entropy-rise association is visible in both arms —
  A rose 0.64 → 0.76 over steps 3–5 while reward rose 0.50 → 0.625; B spiked 0.45 → 0.85 at step 4
  alongside a reward jump 0.25 → 0.75, then fell back to 0.51. Reward improved in both arms
  (baseline 0.14 → 0.67 / 0.63), so there was **no collapse in either arm** — and with the gate
  never firing, the stabilization claim (gating prevents collapse) is untested, not refuted.
  The 5-step GRPO itself worked strikingly well: 0.14 → 0.67 in 5 steps.

## Run 1 (session `entropy-rlvr-1130`, cyc236ha, BLOCKED, 19.7 min)

- Arm A failed at construction: `TypeError: GRPOConfig.__init__() got an unexpected keyword argument
  'warmup_ratio'` — transformers 5.20.2 removed `warmup_ratio` from TrainingArguments (trl 1.0.0's
  GRPOConfig inherits it). Fixed in the driver (`warmup_steps=0`, verified to construct in the CPU venv).
- Same run's baseline was 0/50 because the prompt was wrapped in the ChatML template; the plain
  completion prompt in run 2 scored 0.14 with fmt_rate 1.00.
- Run-1 artifacts preserved: `metrics_run1.csv`, `results_run1.json`, `train-run_run1.json`.

## Honest limits

- **Short run: 5 steps/arm, 200 prompts, 1 seed** (planned 40; the slow-step stop capped both arms).
  A collapse that needs longer training will not appear.
- **Gate never fired** (tau-floor miscalibration, above). The B-vs-A entropy comparison is therefore
  not a test of gating; it is a comparison of two ungated runs at different completion lengths.
- **Arms differ in max_completion_length** (A 160, B 96, the designed shrink): B's lower reward
  (0.35 vs 0.475 mean) and lower entropy are partly truncation artifacts — 96-token completions cut
  off some solutions. B's final eval (0.63 vs A's 0.67) is within noise at n=100 and confounded.
- **Extraction caveat:** the base model keeps generating past its answer into extra Q/A pairs, and
  `extract_answer` takes the LAST `\boxed{}` — which can belong to a later hallucinated problem and
  overwrite a correct first answer. This deflates the baseline and adds noise to the reward. Both arms
  face the same extractor, so the comparison is fair, but absolute accuracies are lower bounds on
  first-answer accuracy. (After GRPO the model mostly stops after its answer, which is part of why
  the final evals are so much higher than the baseline.)
- **Baseline vs final denominator mismatch:** baseline on the first 50 of the 100-prompt held-out set,
  finals on all 100.
- **Step cost:** ~243 s/step (A, 160 tok) / ~173 s/step (B, 96 tok) on a T4 with reference (non-flash)
  DeltaNet kernels — generation dominates. A longer run needs `flash-linear-attention` /
  `causal-conv1d` (build on sm_75 unverified) or vLLM generation, or smaller G / shorter completions.
- `dH_hat` is a proxy (see "What was built"), not the paper's exact estimator; AdamW rescaling means
  it is directional only.
- Base model + one few-shot example (instruct repos gated): reward signal is weaker than an instruct
  model, though the 0.14 → 0.67 jump shows it is ample at this scale.

## Resume state

- **Run 2 session:** `entropy-rlvr-1130b`, account ppoppo205, endpoint `gpu-t4-s-use1c0-1fu7tjv0xpj4i`,
  driver PID 496, outcome DONE (TRAIN_DONE, 100.4 min). Session stopped; results downloaded to
  `~/workspace/goals/arxiv-daily-read-and-test/hidden_files/train-1130-entropy-rlvr-out/`
  and copied here as `entropy_rlvr_metrics.csv` / `results.json`.
- **Rotation file** now reads `2026-11-30 ppoppo205` (next day picks cyc236es). Note: cyc236ha failed
  to provision twice on 2026-11-30 with `auth-expired` (its OAuth token refreshed fine, expiry
  2026-11-30T06:59Z — the failure was in `colab new`); check cyc236ha before its next rotation turn.
- **To extend:** rerun `colab_entropy_rlvr.py` with `STEPS` raised, **fix the tau floor first**
  (drop the 1e-4 floor; use `tau = 3 × mean(|dH_hat|)` with a floor near 1e-7, i.e. on the observed
  ~1e-6 scale, or normalize dH_hat) so the gate can actually fire; keep both arms at the SAME
  max_completion_length; consider installing `flash-linear-attention` + `causal-conv1d` to cut the
  ~240 s/step generation cost. Rename `/content/entropy_rlvr_metrics.csv` first if rerunning, since
  the driver appends.
- **Ops notes from this run:** (1) first provision attempt failed with
  `ModuleNotFoundError: No module named 'colab_cli'` — the harness sets `PYTHONNOUSERSITE=1`; always
  export `PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"` for `colab.py` (2026-11-24 lesson).
  (2) The monitor process died in a VM/runtime restart mid-run; re-attached with
  `train --driver <same> --watch-only --pid 496 ...` — note `--driver` is still required in
  watch-only mode. (3) `colab.py train` does NOT cross-account retry on `auth-expired` (only on
  gpu-unavailable/capacity/quota-exceeded); moving to the next rotation account is manual.
