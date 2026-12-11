# Lock the Start, Soften the Rest: Split-Position KD (SPKD)

- **Paper**: https://arxiv.org/abs/2612.14931
- **Date**: 2026-12-11 · **Track**: training · **Scores**: AGENT 2 / TUNE 5
- **Why picked**: input-free continual learning for LoRA adapters is
  directly relevant to the daily 8–9B NF4-QLoRA harnesses
  (`soup-daily-finetune` / `hermes-gi-egtkg-finetune`), where old-task
  inputs may not be retained; the split-position mechanism (one-sided
  first-token lock + softened continuation KD) is implementable and
  testable end-to-end on one free Colab T4 at 8–9B scale, matching the
  paper's own 8B shared-prompt setting.

## What was built

`colab_spkd.py` (self-contained driver; criteria preregistered in its
docstring). Bounded simplifications vs the paper are documented there.

- Stream: 4 tasks × 2 labels under ONE shared prompt. Labels are two-token
  phrases (red/blue/green/gold × fox/wolf); colours repeat across tasks so
  first tokens compete. Each label has a unique cue word + random filler;
  arbitrary association, task-1 exact match 1.000 both seeds.
- Input-free preservation: no old inputs stored. At task t>0, KD pairs
  current-task inputs (unrelated text) with a forced old label; frozen
  teacher = snapshot of the same arm's adapter after task t−1.
- Arms: sequential (CE only), uniform_kd (KL at every answer position,
  T=1), spkd (first position one-sided valid-mass lock; continuation KL
  at T=2). KD λ=1.0, KD batch 8 vs current 16.
- Qwen/Qwen3.5-9B NF4 QLoRA r16/α32, 20 steps/task, lr 2e-4, 2 seeds,
  Colab T4 (account cyc236es, rotation from ppoppo205), DONE 5,597 s,
  peak VRAM 10.54 GB. Monitor died mid-run (runtime restart); remote
  driver survived and a watch-only resume completed it.
- Eval: forced-prefix exact match on all seen tasks after each task;
  invalid-output rate 0.000 everywhere, all arms.

## Results (mean of 2 seeds; per-seed in `spkd_metrics.csv`)

| after task | sequential old / cur | uniform_kd old / cur | spkd old / cur |
|---|---|---|---|
| 2 | 0.000 / 1.000 | 0.500 / 0.617 | **0.844 / 0.750** |
| 3 | 0.113 / 1.000 | 0.180 / 1.000 | **0.402 / 0.836** |
| 4 (final) | 0.005 / 1.000 | **0.206 / 0.938** | 0.167 / 0.703 |

Final per-seed old-task exact: sequential 0.010/0.000, uniform_kd
0.412/0.000, spkd 0.167/0.167. Final current-task: spkd 0.500/0.906.

## Verdict: NEGATIVE

Preregistered gate passed (barely: spkd final-task mean 0.703 ≥ 0.70;
sequential forgetting near-total, final old 0.005), and the NEGATIVE
criterion fired: final old-task exact spkd 0.167 ≤ uniform_kd 0.206 − 3pp.
SPKD did **not** beat uniform distillation at the full 4-task stream in
this bounded test, though it beat sequential by +16pp.

The trajectory is the interesting part and cuts against a flat reading:
SPKD's advantage was large early (after task 2: old 0.844 vs uniform
0.500; after task 3: 0.402 vs 0.180) and collapsed at task 4 in both
seeds to exactly 0.167 (only task 2 half-retained), while uniform_kd's
final number is one seed rebounding (0.412) and one at 0.000. So at this
scale SPKD delays forgetting rather than preventing it, and pays a
current-task cost (final cur 0.703 vs uniform 0.938, sequential 1.000).

Honest limits: synthetic cue-association tasks with maximal label
competition (2 labels/task, shared first tokens) — far harsher and
narrower than the paper's intent-label streams; 20 steps/task is short
(KD arms may be under-trained on current tasks, λ=1.0 untuned); teacher
is the arm's own previous adapter, not a separately frozen teacher;
forced-prefix exact match, not free generation; 2 seeds with high
variance in the uniform arm. A fairer retry would tune λ/steps and use
more labels per task — recorded as resume state, not run today.
