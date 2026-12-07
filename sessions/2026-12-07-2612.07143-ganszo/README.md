# GaNsZO: Gauss-Newton Step-sized Zeroth-Order Optimization — arXiv 2612.07143

Article: https://arxiv.org/abs/2612.07143
Track: training (TUNE 5 / AGENT 2). Fetch: arXiv API, fresh batch newest
2612.07980 published 2026-12-04T18:59:39Z, 200 fresh papers screened.
Why picked / repo fit: forward-only fine-tuning with near-inference memory
would change what fits in the daily adapter training of
`soup-daily-finetune` / `hermes-gi-egtkg-finetune` on a free T4; GaNsZO
claims up to 5x fewer forwards than MeZO to the same train loss at ~MeZO
step time/memory (Llama3.1-8B 10-task AVG MeZO 73.9 -> GaNsZO 76.0).

## What was built

`colab_ganszo.py` — self-contained Colab driver. Composite split faithful to
the paper: h = last hidden state at the answer position (captured at the
lm_head input), g = lm_head rows for answer tokens A/B + CE over 2 classes;
sigma_hat = Delta_o^T Hess(g) Delta_o by autodiff restricted to g
(Delta_o = [h(theta+mu z)-h(theta)]/mu), EMA alpha=0.9 on the new estimate,
sigma_0=1, no clipping (only a non-finite/division guard, never hit).
ZO gradient forward-difference, z regenerated from seed per step, identical
init/data-order/z across arms. Trainable theta: manual LoRA r=8/alpha=16
(paper LoRA variant, mu=1e-2) on q/v/gate/down of the last 6 layers only
(bounded site set; 2.212M params on Qwen3-8B). Task: binary A/B, 1024
train / 512 val, batch 16; prompt = random entity name + 4 binary markers,
label = majority of first 3 (4th distractor), disjoint train/val names.
Arms at equal ZO budget: MeZO eta {2e-3, 5e-4}, GaNsZO eta {1e-2, 1e-3}
(paper LoRA grid), FO-Adam LoRA lr 2e-4 ceiling reference.
`test_sigma_mock.py` — CPU mock: sigma_hat equals the analytic GN quadratic
form and the finite-difference second derivative of g; EMA/update math
checked (MOCK_OK, sigma_hat=2.190018 all three ways).

## Run history (honest)

- Attempt 1 (Qwen3.5-9B NF4, ppoppo205, session ganszo-1207): forward
  3.325 s (hybrid linear-attention reference-kernel fallback), 8.85 s/ZO
  step; MeZO eta {1e-4,1e-5} underfit — val acc pinned at base 0.5039
  through 400 steps (measured |dl| median ~0.66, per-coordinate updates
  ~7e-5, 10-30x too small). BLOCKED (no fair test), torn down; partial
  metrics in `ganszo_metrics_partial.csv`.
- Attempt 2 (automatic fallback, different model Qwen3-8B NF4, MeZO grid
  recalibrated from attempt-1 |dl|): first launch measured forward 3.03 s
  even on the dense model (NF4 dequant-bound) and was stopped; relaunched
  with the budget binding at 200 ZO steps/arm, curve evals on a fixed
  256-example val subset (full 512 at base/final), FO 100 steps.
  Account: `--account ppoppo205` hit gpu-unavailable, wrapper cross-account
  retry also cyc236es gpu-unavailable, landed **kyu008008** (session
  ganszo-1207c, T4). Rotation file still reads `2026-12-07 ppoppo205`.
  The local wrapper was SIGTERM-killed twice by VM restarts; the driver
  kept running detached and was monitored via the VM log. The session was
  **reclaimed after FO step 50**, before TRAIN_DONE/download:
  `/content/ganszo_results.json` + metrics CSV were lost. All numbers below
  are transcribed from driver log lines observed live
  (`ganszo_results.json` in this folder, marked reconstructed). FO final
  point, sigma_hat distribution stats, and mean update norms were lost.

## Results (attempt 2, Qwen3-8B NF4, 200 ZO steps/arm, base val acc 0.5078)

| arm | eta | final val acc (512) | final train loss | peak VRAM | s/step |
|---|---|---|---|---|---|
| mezo_2e3 | 2e-3 | **0.5957** | 0.8727 | 5.893 GB | 6.33 |
| mezo_5e4 | 5e-4 | 0.4590 | 0.7337 | 5.893 GB | 6.32 |
| ganszo_e2 | 1e-2 | 0.4980 | 0.7371 | 5.901 GB | 6.32 |
| ganszo_e3 | 1e-3 | 0.5098 | 0.8641 | 5.901 GB | 6.31 |
| fo_adam | lr 2e-4 | 0.8438 @ step 50 (256 subset; final lost) | 0.6509 @50 | — | ~5.5 |

Sigma (EMA) at eval points: ganszo_e2 27.2 -> 142.6 -> 54.5 -> 47.8;
ganszo_e3 4.0 -> 14.1 -> 6.5 -> 2.1. Effective eta/sigma for GaNsZO was
thus ~7e-5..3.7e-4 (e2) — at/below the MeZO low eta — because sigma_hat
in this LoRA-subset/head setup is O(10-100), far above the O(0.25-2)
estimated from attempt-1 dl. Memory claim holds trivially: GaNsZO peak
VRAM within 0.14% of MeZO, same s/step (2 forwards/iter, head-only
autodiff is free at this scale). Forwards-to-target (MeZO-best final train
loss 0.8727): MeZO-best 100, GaNsZO-best 300. Acc gain GaNsZO-best minus
MeZO-best: -8.6 pp. But neither best arm cleared chance+10pp (0.596 /
0.510 vs 0.60 bar), and the FO arm shows the task is learnable
(0.844 by step 50) — the ZO arms simply underfit at 200 steps: the only
arm that moved acc (mezo_2e3) did so with an unstable train loss
(0.81 -> 1.30 -> 1.06 -> 0.87).

## VERDICT: INCONCLUSIVE

Pre-registered rule: both best arms must exceed chance+10pp, else
INCONCLUSIVE (underfit). MeZO-best 0.5957 and GaNsZO-best 0.5098 both fail
that bar at the 200-step budget the measured 2.79 s forward allowed, so
the directional claims cannot be discriminated. Directionally GaNsZO was
worse on acc and forwards-to-target here, but with sigma O(10-100)
crushing eta/sigma below the MeZO grid, this is an eta/sigma-scale
mismatch at bounded scale, not a fair refutation.

## Honest limits

- Synthetic majority-rule task vs paper GLUE suite; LoRA last-6-layers
  subset (2.2M theta) vs full-FT/all-layer LoRA; 200 steps vs paper 20K;
  single seed; NF4 frozen backbone.
- Forward time 2.8-3.3 s (batch 16, seq 22, NF4 dequant-bound on T4) is
  the binding constraint on every ZO test in this stack — it, not the
  mechanism, set the step budget. A fair retry needs either a faster
  forward path (e.g. merged bf16 on a bigger GPU, or 8-bit/compiled
  kernels) or GaNsZO eta scaled up ~30-100x to offset measured sigma
  (eta ~0.03-0.3), plus >=1000 steps/arm.
- Session reclaimed before download; FO final + sigma_hat distribution
  lost. Resume state: rerun `colab_ganszo.py` with STEPS 1000+ and
  GaNsZO eta {3e-2, 3e-1} on a faster-forward setup; no other changes
  needed. No secrets/surrogates in this session folder.
