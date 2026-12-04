# 2612.04560 — What Standard Evaluation Misses in Small-Model RLVR

**Article:** https://arxiv.org/abs/2612.04560 — *What Standard Evaluation Misses
in Small-Model RLVR: Evidence from 30 Countdown Training Runs* (AGENT 2,
TUNE 5)

## Why picked + repo fit

The paper's thesis is that standard validation accuracy hides what RLVR
training actually does to a small model: run-to-run variation up to 52pp,
early-shortening (18 runs, −26pp), late entropy explosion, format-vs-
correctness confusion, and repeated-sampling coverage loss (22/30
checkpoints worse than base at pass@64 on MATH-500). That is directly
TUNE-relevant to the daily-LoRA harnesses (`soup-daily-finetune`,
`hermes-gi-egtkg-finetune`): if greedy accuracy is a misleading
checkpoint selector, the harnesses need the extra measurements. The test
is a bounded GRPO replication on Countdown: 3 seeds × 8 steps, G=4,
2 prompts/step, Qwen3.5-9B NF4-QLoRA on a Colab T4, with a frozen-base
baseline and per-seed evals (Countdown greedy, GSM8K under 3 promptings
× strict/flexible scoring, pass@4 coverage).

Paper-fit note: the paper trained Qwen2.5-1.5B; per the standing model
rule no 1.5B arm is run — the 9B arm tests the same phenomena at the
mandated scale.

## What was built

`colab_rlvr_countdown.py` (self-contained Colab driver): Countdown
generator + Fraction-exact expression checker (use-each-number-once
enforced), GRPO via trl 1.0.0 / transformers 5.20.2, NF4-QLoRA r=16/a=32
bf16, LR 5e-5, max_completion 128. Metrics written incrementally to
`/content/rlvr_metrics.csv`, `/content/rlvr_results.json`,
`/content/rlvr_progress.json`; `TRAIN_DONE` on completion. Pure-logic
parts smoke-tested locally before launch.

**Eval-cost relaunch (recorded honestly):** the first attempt
(session `rlvr-1204`, account cyc236es) was killed at driver ~1990 s
after live measurement showed a full per-seed eval suite would cost
~105 min/seed (Countdown greedy 920 s/50, GSM8K ~355 s/30 per
condition, pass@8 ~44 min/set) — 3 seeds could not fit a 4 h monitor
budget, and the paper's headline claim (run-to-run variation) would
have been untestable. The driver was slimmed (EVAL_CD_N 50→30,
EVAL_GSM_N 30→20, COVER_N 20→12, COVER_K 8→4; per-seed eval =
Countdown greedy + GSM8K standard/trainfmt + pass@4 Countdown only;
no-format control and pass@4 GSM8K at baseline only) and relaunched as
session `rlvr-1204b`. The first attempt's partial baseline is preserved
as `rlvr_metrics_baseline_partial.csv` and agrees with the relaunched
baseline (see below). Relaunch capacity: the wrapper's cross-account
retry — cyc236es gpu-unavailable, ppoppo205 gpu-unavailable — landed
on **kyu008008**. The VM restarted twice during the run (13:18 and
~15:45 HKT); the Colab driver survived both, the monitor was
re-attached with `train --watch-only --pid 772`.

## Results (all 3 seeds completed; driver time 11,176 s ≈ 3.1 h)

Model: Qwen/Qwen3.5-9B, probe 1.4 s (loss 0.5470), VRAM 7.12 GB at
load. Load reports **5.49B params by `sum(p.numel())`** vs 9.65B total
in the HF repo index (`Qwen3_5ForConditionalGeneration`, 32 text
layers, incl. MTP heads; no vision tensors) — the text backbone is
what trains; same repo + load path as the proven 2026-12-01 run, not
a blocker.

| measurement | baseline (frozen) | seed 20261204 | seed 20261205 | seed 20261206 |
|---|---|---|---|---|
| Countdown greedy acc (N=30) | 0.133 (4/30) | 0.133 (4/30) | 0.100 (3/30) | 0.100 (3/30) |
| Countdown mean words | 70.2 | 71.4 | 72.2 | 66.0 |
| GSM8K standard strict / flex (N=20) | 0.100 / 0.050 | 0.100 / 0.050 | 0.100 / 0.050 | 0.150 / 0.000 |
| GSM8K trainfmt strict / flex (N=20) | 0.150 / 0.100 | 0.200 / 0.150 | 0.150 / 0.100 | 0.150 / 0.150 |
| GSM8K noformat strict / flex | 0.150 / 0.150 | — | — | — |
| pass@4 Countdown (N=12) | 0.333 (4/12) | 0.417 (5/12) | 0.250 (3/12) | 0.667 (8/12) |
| pass@4 GSM8K (N=12) | 0.667 (8/12) | — | — | — |
| zero-variance GRPO groups | — | 81% (13/16) | 75% (12/16) | 69% (11/16) |
| mean reward / entropy | — | 0.047 / 0.616 | 0.078 / 0.608 | 0.094 / 0.569 |

Per-seed training: 8 steps, 64 rollouts, ~140 s/step, train_loss ≈
−2.8e-09 (≈ 0) for all three seeds. Entropy per step flat (0.49–0.70
range, no trend); completion words per step flat (55–63); TRL logs
completions/mean_length 128, clipped_ratio 1, mean_terminated_length
0 — every rollout runs to the 128-token cap without EOS.

## Verdict: PARTIAL

**One of the paper's five phenomena reproduced directionally; the other
four could not be tested at this scale, because the model barely
learned.**

- **Format-vs-correctness confusion — reproduced.** The same checkpoint
  scores differently under strict (boxed-answer) vs flexible
  (last-number) extraction on the same 20 GSM8K problems: standard
  strict 0.100–0.150 vs flex 0.000–0.050, trainfmt strict 0.150–0.200
  vs flex 0.100–0.150 — the scorer alone moves the number by up to
  15pp (seed 20261206 standard: 0.150 vs 0.000). And the no-format
  control (baseline strict 0.150) is equal to the train-format prompt
  (0.150): the format instruction alone does **not** produce a strict
  gain in this base model. The first (killed) attempt's baseline
  agrees: Countdown 0.140 (7/50); GSM8K standard 0.067/0.033,
  trainfmt 0.100/0.067, noformat 0.100/0.100 (N=30).
- **Run-to-run variation — untestable at this scale.** Countdown accs
  [0.133, 0.100, 0.100], spread 3.3pp = ±1 problem at N=30 (noise).
  But 69–81% of GRPO groups had zero reward variance, so almost no
  gradient flowed (train_loss ≈ 0): the three "checkpoints" are
  effectively re-measurements of the same base model, not three
  training runs that diverged. This neither reproduces nor refutes the
  paper's 52pp.
- **Early-shortening — not observed, untestable.** 0/3 seeds; eval
  words 66.0–72.2 vs baseline 70.2, words/step flat. No learning
  happened, and lengths are censored by the 128-token cap anyway.
- **Entropy explosion — not observed, untestable.** Entropy flat
  ~0.57–0.62 across all steps and seeds; 8 steps is far short of the
  paper's late-training regime.
- **Coverage loss — not reproduced, untestable.** pass@4 Countdown
  deltas vs base [+0.083, −0.083, +0.333] (N=12; 1 problem = 8.3pp):
  1 of 3 seeds worse than base, 2 better. The paper's 22/30-worse
  claim needs checkpoints that actually moved and a larger N.

Note: the driver mechanically wrote `"verdict": "SUPPORTED"` in
`rlvr_results.json` (its rule is "all seeds completed → SUPPORTED").
The verdict above **overrides** it: completing the runs is not the
same as reproducing the training-dynamics claims, and the zero-variance
mechanism is measured, not assumed. The results file is preserved
as-downloaded; this README is the verdict carrier.

## Honest limits

- 3 seeds × 8 steps × 2 prompts × G=4 = 192 rollouts total; the paper
  ran 30 runs. N=30 (Countdown greedy), N=20 (GSM8K), N=12 (pass@4):
  1 problem = 3.3pp / 5pp / 8.3pp, so all small differences are noise.
- Base Countdown accuracy is 0.133, so most GRPO groups are
  all-zero-reward: the training signal is near-absent by construction.
  A fairer test needs either more steps/prompts or an easier task
  mix where the base solves often enough for GRPO to have variance.
- max_completion 128 censors the length signal (all rollouts clipped,
  none terminate); pass@4 is a bounded proxy for the paper's pass@64
  on MATH-500 (stated, not silent); GSM8K substitutes for MATH-500.
- "flexible" scoring (last number in the completion) is not a superset
  of strict (boxed answer): a completion can carry the right boxed
  answer and a different trailing number, so flex can score *below*
  strict. The comparison measures scorer disagreement, which is the
  paper's point, but the two scorers are not nested.
- No 1.5B arm (standing model rule); Qwen3.5-9B only, single T4.

## Resume state

- Session `rlvr-1204b` (account kyu008008, endpoint
  gpu-t4-s-use1c0-2sbbcs2apk2w) is torn down; outcome DONE in
  `train-1204b-rlvr-out/train-run.json`. Full numbers in
  `train-1204b-rlvr-out/rlvr_results.json` and
  `train-1204b-rlvr-out/rlvr_metrics.csv` (47 rows).
- To test the training-dynamics claims: rerun
  `colab_rlvr_countdown.py` with STEPS raised (e.g. 24–32) and/or more
  prompts per step, and/or an easier Countdown mix (targets with
  small-number solutions, or a warm-start SFT pass) so GRPO groups
  have reward variance; raise max_completion so lengths are not
  censored. Metrics CSV appends per run — rename
  `/content/rlvr_metrics.csv` first to keep runs separate.
- First-attempt leftovers: session `rlvr-1204` (stopped),
  `train-1204-rlvr-out/train-run.json`,
  `rlvr_metrics_baseline_partial.csv`.
