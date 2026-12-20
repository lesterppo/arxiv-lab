# MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing

- Article: https://arxiv.org/abs/2612.28402
- Track: training (Colab T4, account kyu008008 — daily rotation).
  AGENT 2 / TUNE 5.
- Why picked: data-mixture weighting with repetition harm is exactly
  the daily-LoRA harness question (soup-daily-finetune /
  hermes-gi-egtkg-finetune upweight small domain sets); the paper's
  claim — loss vs source weight is non-monotonic, log-linear mixing
  models cannot represent it, a saturating-benefit + growing-harm
  model can — is testable with proxy mixture arms on one T4.
- Model: Qwen/Qwen3.5-9B NF4 QLoRA (manual LoRA r=16 alpha=32, A
  frozen / B trains — disclosed simplification as in recent
  sessions). Latest feasible 8-9B; proven on T4 2026-12-19.
- Verdict: **PARTIAL** (preregistered criteria in
  `colab_mariner.py`; fit/verdict in `analysis.py` + `analysis.json`).

## Setup

Two sources, fixed budget 160 examples/arm (20 steps x batch 8),
A fraction w in {0, 1/16, 1/8, 1/4, 1/2, 3/4, 1}:
A = small source, 16 nonce clinic-code -> group mappings (held-out:
unseen templates, same codes); B = large source, 512 templated
arithmetic items (held-out: new numbers). A repetitions r_A = 10w
(up to 10 epochs over A). Answer-token CE; objective
L = 0.5*(CE_A + CE_B). Mixing models fit on w in {0, 1/16, 1/4, 1},
scored on held mixtures {1/8, 1/2, 3/4}: log-linear
L = a + b*log(w+1/32) (monotonic) vs MARINER form
L = c - A*(1-exp(-k r_A)) + H*max(0, log r_A)^2.

## Results

| w | r_A | CE_A | CE_B | L |
|---|---|---|---|---|
| 0 | 0 | 10.447 | 0.000 | 5.223 |
| 1/16 | 0.625 | 2.500 | 0.000 | 1.250 |
| 1/8 | 1.25 | 2.318 | 0.000 | 1.159 |
| 1/4 | 2.5 | 2.142 | 0.000 | 1.071 |
| 1/2 | 5 | 1.582 | 0.000 | 0.791 |
| 3/4 | 7.5 | 1.805 | 0.001 | 0.903 |
| 1 | 10 | 0.725 | 0.568 | 0.647 |

(base, untrained: CE_A 10.142, CE_B 0.649, L 5.396. Colab run DONE,
962 s driver time, `train-run.json`.)

- Condition (ii) held: MARINER-form held-mixture RMSE **0.199** vs
  log-linear **0.686**. The log-linear model, forced monotonic in
  log w, badly mispredicts both ends (predicts 2.15 at w=1/8 vs
  actual 1.16; 0.26 at w=3/4 vs actual 0.90) because the real curve
  saturates; the saturating-benefit form tracks it.
- Condition (i) failed: **no repetition harm** in budget. CE_A is
  still lowest at maximum repetition (r_A=10, CE_A 0.725); the
  fitted harm coefficient is ~0 (H=0.003). The w=3/4 bump
  (CE_A 1.805 vs 1.582 at w=1/2) is non-monotonicity but does not
  survive to r_A=10, so it reads as arm noise, not harm.

## Verdict reasoning

PARTIAL per preregistration: exactly one of (i)/(ii) held. The
model-class claim (saturating benefit beats monotonic log-linear at
predicting unseen mixtures) reproduced directionally; the
repetition-harm phenomenon itself was not reached — 10 repetitions
of a 16-item memorization source under LoRA still help held-out
templates, and source B was too easy (CE_B ~ 0 until w=1) for
dilution to bind, so the objective never turned up.

## Honest limits

- Proxy scale: 7 arms x 20 steps, one seed, synthetic sources; the
  paper fits 39 sources at up to 1e21 FLOPs. A harder B (real text)
  and r_A >> 10 (or full fine-tuning, where memorization bites
  harder than LoRA) are the obvious regime where harm should appear.
- MARINER form here is from the abstract (benefit levels off, harm
  grows with repetition), not the paper's exact parameterization;
  with H~0 the win is attributable to saturation alone.
- Single-seed arm noise is visible (w=3/4 bump ~0.22 CE_A); held
  RMSEs are over 3 mixtures only.
