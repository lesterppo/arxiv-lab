# CIPS: correct-incorrect prefix score for RLVR (2612.36549)

- Paper: https://arxiv.org/abs/2612.36549 — "CIPS: Correct-Incorrect
  Prefix Score as a Baseline for RL with Verifiable Rewards"
- Track: training. AGENT 3 / TUNE 5.
- Why picked: dense credit assignment for RLVR with no reward model
  and no extra rollouts — directly relevant to small-model
  fine-tuning harnesses. Repo fit: training track / Soup-style LoRA.

## Paper claim

CIPS = log-likelihood of the correct answer at a reasoning prefix
minus that of plausible incorrect answers from the same rollout
group. Claims: robust to spurious prefix content that inflates raw
correct-answer likelihood; distinguishes rollouts within a group and
along the trace; as a prefix-dependent baseline replacing the group
mean, beats outcome-only training, reaching Dr. GRPO final
performance in ~25% less training time at unchanged step time.

## What was built (bounded proxy, Colab T4)

`colab_cips.py`, Qwen/Qwen3-8B NF4 (proven T4 QLoRA model),
few-shot arithmetic word problems, G=8 sampled rollouts (temp 1.0)
x 24 prompts. Prefix fractions {0, 0.5}; score
lp(" Answer: <correct>") vs up to 2 incorrect group answers.
Spurious probe: confident filler + answer-syntax hint appended at
mid-prefix. Training arms (manual LoRA r=16/alpha=32, REINFORCE on
the same rollouts): outcome advantage r - group_mean vs CIPS
per-token advantage r - sigmoid(CIPS_t). Preregistration and all
amendments in the driver docstring, fixed before each attempt.

Attempt history (all disclosed, artifacts kept): v1/v2 tasks hit
the preregistered ceiling gate (rollout acc 0.984 / 0.906, mixed
groups 1/32 and 2/24 -> INCONCLUSIVE, no discriminating signal);
v3 three-product task passed the gate (rollout acc 0.802, mixed
12/24). Scoring completed identically in two attempts; the
training arms then CUDA-OOMed twice (batch 8, then batch 4 with
empty_cache; 13.98 GiB allocated) despite shrinking — arm leg
blocked, resume state below. Accounts: rotation pick kyu009009
gpu-unavailable twice; attempts landed ppoppo205 / cyc236es /
kyu008008 / ppoppo205 / cyc236ha / ppoppo205; sessions stopped.

## Results (`cips_metrics.csv`, `cips_results.json`)

- Base held-out greedy acc 0.8125 (32 problems; 0.906-0.938 in
  earlier attempts — greedy NF4 nondeterminism across sessions).
- Rollouts: acc 0.802, mixed groups 12/24, n=80 scored rollouts.
- Mid-prefix AUROC (correct vs incorrect rollout): CIPS 0.544 vs
  raw lp_correct 0.599 — CIPS advantage -0.055, opposite the
  preregistered +0.03 leg. At prefix 0: 0.533 vs 0.522.
- Spurious-prefix robustness: mean |shift| CIPS 3.07 vs lp_correct
  16.43 (ratio 0.19; mean signed shift +1.87 vs +16.43) — the
  syntax/confidence filler massively inflates raw correct-answer
  likelihood and CIPS cancels most of it, as claimed.
- Training arms: not measured (OOM, above).

## VERDICT: PARTIAL

Robustness leg strongly supported; within-group discrimination leg
not reproduced at this scale (AUROC advantage negative); training
leg blocked. Preregistered SUPPORTED required the arm condition,
so PARTIAL is the honest verdict. Honest limits: one task family
(arithmetic), 80 scored rollouts, incorrect answers limited to
<=2 parsed group answers, prefix = word-fraction of the trace.
Resume: rerun arms only with batch 2 + activation-memory audit
(the 14 GiB allocation at batch 4 is unexplained; scoring state
may be retained), or on a larger GPU; driver is staged as-is.
