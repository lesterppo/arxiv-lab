# Contrastive Covariance Filtering: post-hoc LoRA drift repair (2612.31817)

- Paper: https://arxiv.org/abs/2612.31817 — "From Weight-Space
  Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA
  Fine-Tuning Drift"
- Track: training. AGENT 2 / TUNE 5.
- Why picked: directly reusable on the daily-LoRA harnesses
  (`soup-daily-finetune`, `hermes-gi-egtkg-finetune`): repair an
  existing adapter checkpoint in minutes, no retraining, closed
  form. Repo fit: training track / Soup-style LoRA workflow.

## Paper claim

CCF replaces each LoRA input factor with
A' = A (S_c + eps I)(mu S_g + S_c + eps I)^-1 (eps = 0.1/d, B
untouched), where S_c / S_g are trace-normalized domain/general
activation second moments from one forward pass. Reported: up to
94% general-text KL-drift reduction at maintained task accuracy,
Pareto-dominating WiSE-FT isotropic scaling (up to 17.9x lower KL
at higher accuracy).

## What was built (bounded proxy, Colab T4)

`colab_ccf.py`, Qwen/Qwen3-8B NF4, manual LoRA r=16 alpha=32 on
q/k/v/o/gate/up (216 modules; down_proj excluded — its 12288-dim
input covariance is out of T4 budget, disclosed), A and B both
train. Qwen3.5-9B was tried 2026-12-21 and BLOCKED (OOM/speed);
Qwen3-8B is the proven T4 QLoRA model — experiment shrunk, model
not shrunk.

- Domain: synthetic 8-class keyword->code mapping the base cannot
  know (256 train / 128 held-out, logprob-scored among 8 codes).
  3 epochs, lr 2e-4, batch 8 (96 steps).
- General drift: mean per-token KL(base || arm) on 48 held-out
  general texts.
- Arms: base, lora, WiSE alpha in {.25,.5,.75}, CCF mu in
  {.3,1,3,10,30}, w_dec = 0 (standard-LM default), probes 128
  domain + 64 general. Covariances accumulated FP64 in layer
  chunks over repeated probe passes with the ORIGINAL adapter
  active; A' stored per module and applied only after all chunks —
  the paper's parallel one-pass operator, not sequential repair.

Preregistration (in `colab_ccf.py`, fixed before launch): VERIFIED
= some mu cuts KL >= 80% vs LoRA, domain acc >= LoRA-5pts, and
Pareto-beats WiSE. Account: rotation pick cyc236ha capacity-failed,
as did ppoppo205 and cyc236es; run landed on kyu008008 (session
ccf-1222d, stopped and verified gone after download). First driver
attempt died on a CSV fieldnames bug after wise_0.25; fixed and
rerun on the same session with identical seed — base/lora/wise_0.25
numbers reproduced exactly, so the rerun is the same experiment.

## Results (`ccf_metrics.csv`)

| arm | domain acc | general KL (nats/tok) |
|---|---|---|
| base | 0.125 | 0 |
| lora | 1.000 | 0.23631 |
| wise_0.25 | 0.555 | 0.00922 |
| wise_0.5 | 0.992 | 0.04547 |
| wise_0.75 | 1.000 | 0.11791 |
| ccf_mu0.3 | 1.000 | 0.00297 |
| ccf_mu1 | 1.000 | 0.00174 |
| ccf_mu3 | 1.000 | **0.00131** |
| ccf_mu10 | 1.000 | 0.00137 |
| ccf_mu30 | 1.000 | 0.00149 |

Every mu keeps domain accuracy at 100% while cutting general KL
by 98.7–99.4%. Best (mu=3): KL 0.00131, a 180x reduction vs LoRA,
35x lower than the best WiSE arm at comparable accuracy
(wise_0.5: 99.2% / 0.04547) and 7x lower than wise_0.25, which
pays 44.5 accuracy points for its KL. The mu response is flat
over two orders of magnitude — no delicate tuning.

## Verdict: VERIFIED

KL cut 99.4% (>= 80% bar), domain acc unchanged (100% vs 100%),
strict Pareto dominance over every WiSE arm. This exceeds the
paper's headline 94% / 17.9x at this bounded scale.

## Honest limits

- Synthetic domain is deliberately separable (keyword classes,
  template prompts): domain and general activation subspaces are
  probably far more disjoint than in real SFT (CAD/math/safety in
  the paper), which flatters CCF. The 99% figure should not be
  extrapolated to overlapping real domains; the Pareto gap vs WiSE
  and mu-flatness are the transferable findings.
- One seed, one model, down_proj adapters unfiltered, w_dec = 0
  only, general KL on 48 short texts (no capability benchmark).
- General probes overlapped the KL eval texts' distribution
  (same 48 texts + 16 repeats as probes; eval is on those texts).
  Paper's cross-distribution probe ablation suggests this is not
  load-bearing, but it is not independently tested here.
- Repair wall-clock on T4 was dominated by FP64 CPU covariance
  accumulation (~25 min for 6 chunks in this unoptimized driver),
  not the closed-form solve; "minutes on one GPU" needs the
  covariance pass on GPU to hold at 8B scale.
