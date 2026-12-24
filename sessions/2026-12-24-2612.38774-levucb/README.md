# LevUCB — Data Selection with Sample-Level Semantic Exploration (arXiv:2612.38774)

- Article: https://arxiv.org/abs/2612.38774
- Track: training. AGENT 2 / TUNE 5.
- Why picked: learning-free quality+diversity data selection is directly
  applicable to the daily fine-tune harnesses (`soup-daily-finetune`,
  `hermes-gi-egtkg-finetune`), where a quality scorer can silently
  narrow domain coverage.

## What was built

Colab T4 live test (`colab_levucb.py`, account cyc236es by rotation,
session train-1224-0428, outcome DONE). Qwen/Qwen3-8B NF4, manual
LoRA r=16/alpha=32 (Qwen3.5-9B BLOCKED on T4 2026-12-21; Qwen3-8B is
the proven T4 QLoRA model). Pool: 4000 SFT examples over 8 latent
string-transformation task types (500/type, rule only via [T#] tag).
Quality scorer biased toward low-index types; 10% label-corrupted
examples score low. Semantic features: base-model mean-pooled hidden
states, random-projected to 128-d. LevUCB greedy:
`score = quality + beta*sqrt(x'(A+I)^-1 x)`, A accumulating selected
xx' (Sherman-Morrison rank-1 updates). Beta by preregistered
selection-only rule (smallest beta covering every type >=30): no beta
in [0.5..32] reached it (beta=32 gives min type 28), so beta=32 cap.
Arms at equal budget (600 examples, 2 epochs, bs16, lr 2e-4, same
adapter init): random / quality-only / diversity-only / LevUCB.
Held-out 160 (20/type) exact match.

## Results

Selection: quality covered only 3/8 types ([343,203,54,0,0,0,0,0],
corrupt 0.0%); LevUCB covered 8/8 ([133,45,68,50,129,108,28,39],
corrupt 0.67%); diversity-only 8/8 but corrupt 3.33%; random corrupt
8.33%.

| arm | held-out acc | per-type |
|---|---|---|
| base | 0.0063 | ~0 everywhere |
| random | 0.1625 | scattered |
| quality-only | 0.1688 | [0.50,0.65,0.20,0,0,0,0,0] |
| diversity-only | 0.3500 | broad |
| **LevUCB** | **0.3063** | [0.25,0.60,0.20,0,0.80,0.30,0.15,0.15] |

## VERDICT: SUPPORTED

Preregistered VERIFIED required LevUCB >= quality+0.15: actual
+0.1375, narrowly missed. Other VERIFIED legs passed (random+0.144,
diversity-0.044 within -0.05, corrupt 0.67% <= 2%). Joint
quality+leverage selection massively beat pure quality under scorer
bias and avoided corrupted examples far better than diversity-only,
but at beta=32 the quality term was too weak to beat diversity-only
on accuracy in this proxy — the quality/diversity balance point
matters and our coverage rule pushed beta to its cap.

## Honest limits

Synthetic latent-rule tasks, not pretraining; quality scorer bias is
constructed (though representative of scorer/domain skew); single
seed, single budget; embeddings from the base model itself, not a
dedicated encoder; beta rule hit its cap, so the tested LevUCB is
diversity-leaning. Type 3 (even/odd split) was learned by no arm.
