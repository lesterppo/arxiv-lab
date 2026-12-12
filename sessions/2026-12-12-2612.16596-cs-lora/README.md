# CS-LoRA: Gradient-Guided Channel Aggregation and Sparse Output Mapping

- **Paper**: https://arxiv.org/abs/2612.16596
- **Date**: 2026-12-12 · **Track**: training · **Scores**: AGENT 1 / TUNE 5
- **Why picked**: CS-LoRA claims 74.7–83.3% fewer trainable parameters
  than standard LoRA while outperforming it (+0.16–0.67pp) across GLUE,
  math/commonsense reasoning and ViT. If true at 8–9B scale it drops
  straight into the daily NF4-QLoRA harnesses (`soup-daily-finetune` /
  `hermes-gi-egtkg-finetune`): same rank, a fixed structured input
  factor, and a pruned output factor. The mechanism is implementable
  end-to-end on one free Colab T4 and has a sharp fairness test —
  structure vs a merely smaller (param-matched) vanilla LoRA.

## What was built

`colab_cslora.py` (self-contained driver, manual adapters, no peft;
criteria preregistered in its docstring). Qwen/Qwen3.5-9B NF4 (current-gen
8–9B rule; proven QLoRA base in this lab), targets
q/k/v/o/gate/up/down_proj — 128 modules matched (hybrid architecture:
full-attention projections in a subset of layers, MLP projections
throughout), r=16, alpha=32 (scaling 2) in every arm.

Paper-faithful pieces (method section of arXiv HTML v1):

- Calibration signatures `s_i = mean_n x_ni · P_outᵀ g_n` (q=32 random
  projection) from 64 train-pool examples through the frozen base model,
  hooks capturing per-module inputs `X` and output gradients `G`.
- Spherical k-means (25 iters) of normalized signatures into r=16 slots;
  Top-2 overlapping assignment with Gibbs weights `softmax(-d/τ)`,
  τ=0.5 (paper leaves τ unspecified); fixed `A_str`, zero trainable
  input-side parameters.
- Row-energy normalization `D_E^-1/2 A_str`, `E_k = mean_cal (a_k·x)²`
  from a second 32-example pass (ε=1e-6). Measured row energies were
  extremely skewed (mean 5,284, max 474,961), and cluster sizes ranged
  28–2,578 channels (mean 384).
- `B` init N(0, 1e-3), dense warm-up with EMA sensitivity
  `Q = EMA(|B·∂L/∂B|, β=0.9)`, then per-matrix Top-S pruning at density
  ρ=0.5, `S = floor(ρ·r·d_out)` (paper Eq. 36 count), masked `B` after.
  Kept count verified exact in both seeds: 8,257,536.

Bounded simplifications vs the paper: r=16 (paper r=8) to match the
lab's QLoRA baseline; warm-up 30 of 120 total steps (paper 150 steps
within much longer training); lr 2e-4 for all arms (paper 1e-4);
`A_str` shared across seeds (one calibration pass), pruning masks
per-seed; synthetic task instead of GLUE/Math10K/Commonsense170K.

Arms (identical batch order, steps, lr per seed; 2 seeds, 120 steps,
batch 16, AdamW):

1. **vanilla** LoRA r16 — 29,097,984 trainable.
2. **cs** CS-LoRA r16, ρ=0.5 — 8,257,536 trainable post-pruning
   (**71.62% fewer** than vanilla; below the paper's 74.7% floor because
   this model's adapted-module mix is MLP-heavy, where `d_out > d_in`
   on gate/up). Dense-B warm-up trains 16,515,072, still under vanilla.
3. **pm** param-matched vanilla LoRA r5 (rank chosen from exact shapes)
   — 9,093,120 trainable (68.75% fewer; ~10% more than CS-LoRA, the
   closest integer rank).

Task: synthetic 8-class pair association — 384 nonce-word pairs with
fixed arbitrary labels A–H, 6 filler variants/pair for training,
held-out test = same pairs with unseen filler (384 examples).
Single label-token CE; accuracy is argmax restricted to the 8 label
tokens. Colab T4, account kyu008008 (rotation from cyc236es), DONE
5,346 s driver wall, peak VRAM 11.32 GB. The local monitor was killed
mid-run (SIGTERM); the remote driver survived and a watch-only resume
downloaded the results, as on 2026-12-11.

## Results (held-out accuracy, 384 examples)

| arm | trainable | seed 0 | seed 1 | mean | loss first5→last5 (s0/s1) |
|---|---|---|---|---|---|
| base (no adapter) | 0 | — | — | 0.1302 | — |
| vanilla r16 | 29,097,984 | 0.5443 | 0.5234 | **0.5338** | 2.138→1.523 / 2.192→1.443 |
| cs (CS-LoRA) | 8,257,536 | 0.3490 | 0.3438 | **0.3464** | 2.118→1.707 / 2.220→1.800 |
| pm (vanilla r5) | 9,093,120 | 0.4401 | 0.3594 | **0.3997** | 2.162→1.604 / 2.196→1.544 |

Learnability gate passed: vanilla 0.5338 ≥ base 0.1302 + 5pp and
< 95% (no ceiling; base is at 8-class chance).

## Verdict: NEGATIVE

Both preregistered NEGATIVE criteria fired: CS-LoRA mean 0.3464 is
≤ param-matched 0.3997 − 1pp (structure did **not** beat a merely
smaller LoRA — it lost to it in both seeds, by 9.1pp and 1.6pp) and
≤ vanilla r16 0.5338 − 5pp (18.7pp below vanilla, nowhere near the
paper's non-inferior-or-better at ~75% fewer parameters). CS-LoRA did
learn (0.346 vs 0.130 base), so this is a fair-test negative, not a
broken run: the fixed gradient-grouped input aggregation + sparse B
was the weakest of the three arms at matched budget.

Honest limits: one synthetic arbitrary-association task, which rewards
memorization capacity — plausibly the regime where a trainable dense
`A` helps most and channel pooling hurts most; the paper's gains are on
GLUE/reasoning/ViT with pretrained-task structure. 120 steps is short
and CS-LoRA's dense warm-up was compressed to 30 steps, so `B`
sensitivity estimates are noisier than the paper's 150-step warm-up;
lr was shared across arms (CS-LoRA may want a higher lr since only `B`
trains, and its final losses were the highest). Row-energy
normalization divided some slots by ~√474,961 ≈ 689, effectively
switching those slots off — faithful to Eq. 12, but activation-outlier
heavy models may need the ε/clipping treatment the paper does not
specify. τ=0.5 and q=32 were chosen where the paper is silent. A
fairer retry would use a structured real task (e.g. AG News), longer
warm-up, and a CS-specific lr — recorded as resume state, not run today.
