# EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning

- **Article:** [arXiv:2612.04849](https://arxiv.org/abs/2612.04849) —
  "EWC-IA3: Adapter Geometry Determines Forgetting in Continual
  Parameter-Efficient Fine-Tuning"
- **Date:** 2026-12-06 · **Track:** training · **Verdict: NEGATIVE**
- **Fetch source:** arXiv API worked, newest paper 2612.06322 published
  2026-12-03T18:59:57Z — Sunday, no new announcement batch since the
  2026-12-04 run screened this batch; this pick is a recorded TUNE-4
  near-miss from that screen, reconsidered per protocol.
- **Run:** Colab T4 session `ewc-1206`, account cyc236ha (rotation),
  Qwen3.5-9B NF4 frozen backbone, driver `colab_ewc_ia3.py`, outcome
  DONE, driver wall 5,923 s. (Local wrapper was killed by a VM restart
  mid-run; monitoring resumed with `train --watch-only`, results
  downloaded, session torn down.)

## Why picked (AGENT 1, TUNE 4)

The paper argues adapter *parameterization* determines forgetting in
continual PEFT: pretrained activations have a diagonal-dominant Fisher,
IA3's coordinate-wise log-scale rescaling `h_tilde = exp(a) * h`
preserves it (diagonal Jacobian), while LoRA's factorized `BA` update
introduces cross-factor coupling and off-diagonal Fisher mass. Seq-IA3
(no regularization) is already competitive (ImageNet-R 100 tasks:
65.21% final avg acc vs 66.62% strongest continual baseline), and online
diagonal EWC on the IA3 vector — `L = l_t + (lambda/2) * sum_i
F_tilde_i (a_i - a*_i)^2`, `F_tilde` accumulating per-task diagonal
Fisher, lambda=30 with an exact per-example Fisher estimator (Eq. 26) —
lifts it to 72.02%. Repo fit: `soup-daily-finetune` /
`hermes-gi-egtkg-finetune` daily-LoRA pattern — if IA3+EWC really
forgets less than LoRA at a fraction of the parameters, the daily
adapter choice changes.

## What was built

`colab_ewc_ia3.py` — one shared adapter trained sequentially on 3 tasks
on a frozen Qwen3.5-9B (NF4). Task = arbitrary entity->group
memorization: 192 fake entities, each task an independent balanced
random A/B labelling of the *same* entities (cross-task label agreement
0.45-0.50), prompt carries the task tag, loss/eval on the single answer
token. Retention of earlier labellings = forgetting (a
memorization-retention proxy for class-incremental drift; random labels
have no held-out generalization to claim). Arms, same data order per
task, trained in 40-step blocks until current-task acc >= 0.92 (max 200
steps/task, batch 16, fresh AdamW per task):

- `seq_ia3` — IA3 log-scale vectors (0.573M params, 88 sites: k/v/o-proj
  outputs in full-attention layers, FFN hidden = down-proj input, and
  down-proj output, all layers), lr 2e-3.
- `ewc_ia3` — same + online diagonal EWC, lambda=30 (paper value),
  per-example Fisher via activation-grad capture (Eq. 26), verified
  against a per-example backward loop; batch-gradient Fisher computed
  from the same passes.
- `seq_lora` — manual LoRA r=4/alpha=8 on q/v/gate/down proj (4.75M
  params, 8.3x IA3; paper LoRA baselines ~4.6x), lr 2e-4.
- `ewc_ia3_l300` — pre-registered optional sensitivity arm (lambda=300),
  run because lambda=30 gained <= 1pp.
- Geometry probe after task 1: per-example adapter grads (64 examples,
  1,024 subsampled coordinates) -> parameter-space Fisher off-diagonal
  mass ratio, IA3 vs LoRA (+ LoRA A/B cross-block mass).

Pre-registered verdict checks (in driver): SUPPORTED iff immediate acc
>= 0.85 all core arms AND Seq-IA3 forgetting < Seq-LoRA forgetting AND
EWC-IA3 final avg > Seq-IA3 final avg.

## Results (seed 20261206)

Accuracy matrix `a[stage][task]`, final avg acc `A_T`, avg forgetting
`F_T` (paper definitions):

| arm | after task 1 | after task 2 | after task 3 | A_T | F_T | steps/task |
|---|---|---|---|---|---|---|
| seq_ia3 | [1.000, .479, .453] | [.484, 1.000, .500] | [.448, .500, 1.000] | 0.6493 | 0.5261 | 80/80/80 |
| ewc_ia3 (λ=30) | [1.000, .479, .453] | [.484, 1.000, .500] | [.448, .500, 1.000] | 0.6493 | 0.5261 | 80/80/80 |
| seq_lora | [1.000, .479, .448] | [.484, .974, .495] | [.464, .505, .979] | 0.6493 | 0.5027 | 80/40/40 |
| ewc_ia3_l300 | [1.000, .479, .453] | [.484, .974, .479] | [.458, .547, .990] | 0.6649 | 0.4844 | 80/80/80 |

Base acc 0.500 on every task. Every arm learns each task to
0.97-1.00, then collapses to chance (0.45-0.55) on earlier tasks:
forgetting is near-total for every adapter in this regime.

- **Headline claim does not reproduce here.** Seq-IA3 forgetting
  (0.5261) is *worse* than Seq-LoRA (0.5027) by 2.34pp, and EWC-IA3 at
  the paper's lambda=30 is bit-for-bit the Seq-IA3 trajectory
  (identical acc matrix, 0.00pp gain). Driver checks:
  `learned_immediate_ge_0.85: true`,
  `seq_ia3_forgets_less_than_lora: false`,
  `ewc_ia3_final_gt_seq_ia3: false` -> **NEGATIVE**.
- **Why lambda=30 does nothing here:** the empirical Fisher at the
  saturated task-1 solution is tiny (mean 1.46e-7, max 4.0e-3), so the
  EWC penalty gradient is orders of magnitude below the task gradient —
  the arm is effectively unregularized. Lambda=300 begins to bite
  (task-2 Fisher mean 2.76e-4 after a less-saturated solution) and
  recovers a little: A_T 0.6649 (+1.56pp over Seq-IA3), F_T 0.4844,
  the best forgetting of any arm — directionally the paper's EWC
  effect, but two orders of lambda above the paper value and still
  near-total forgetting.
- **Geometry sub-claim reproduces directionally:** parameter-space
  Fisher off-diagonal mass ratio IA3 0.8157 vs LoRA 0.9297 (64
  per-example grads, 1,024 coords; both high because rank <= 64), with
  LoRA A/B cross-block mass 0.2769 — LoRA's Fisher is measurably more
  coupled, as claimed, but that did not translate into more forgetting
  here.
- **Fisher-estimator sub-claim reproduces:** per-example Fisher mean is
  11.5-16.0x the batch-gradient Fisher mean across tasks/arms (the
  cancellation effect the paper describes), and the single-pass
  activation-grad estimator (Eq. 26) matches a per-example backward loop
  at cosine 0.996-0.999 (rel. err 0.07-0.13, bf16).
- Peak VRAM 12.97 GB (seq_ia3 arm); arm walls 1,044-1,505 s.

## Honest limits

- This is a **transfer test to a different regime**, not a reproduction
  of the paper's setting: arbitrary-label memorization on an LLM vs
  class-incremental vision (ViT-B/16/CLIP, NCM prototypes, structured
  classes sharing pretrained features). Training to saturation
  (acc 1.00, loss ~0.005) drives the empirical Fisher toward zero,
  which is exactly where diagonal EWC at paper lambda cannot act; the
  paper's streams never saturate like this. The negative verdict is
  "the headline adapter-geometry advantage does not transfer to
  saturated sequential memorization at paper hyperparameters", not a
  refutation of the vision results (65.21% -> 72.02% not reproduced,
  not attempted).
- Floor effect: prior-task acc is at chance for all core arms and all
  three core A_T values are identical (0.6493), so the design cannot
  rank adapters finely in this regime. A discriminating rerun would
  stop before saturation (e.g. target acc 0.80-0.85 or fixed small
  steps), use structured tasks with shared features, and sweep lambda
  on a Fisher-normalized scale (here lambda would need ~1e4-1e6 to
  match task-gradient scale after task 1).
- LoRA carries 8.3x IA3's parameters and learns tasks 2-3 in half the
  steps (40 vs 80) — less drift exposure; parameter/step-matched
  variants were not run. Single seed, 3 tasks, one model.
- No graduation to `src/` (verdict is not VERIFIED/SUPPORTED).
