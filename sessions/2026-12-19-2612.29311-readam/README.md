# ReAdam: Reformulating Adam for Low-bit Quantization

- Article: https://arxiv.org/abs/2612.29311
- Track: training (Colab T4). TUNE 5 / AGENT 2.
- Why picked: optimizer-state memory is a direct knob in the daily
  8–9B NF4-QLoRA harnesses (soup-daily-finetune /
  hermes-gi-egtkg-finetune); the claim — Adam's raw moments quantize
  badly, a scale+normalized-update reparameterization quantizes well
  — is measurable in one QLoRA session at equal state bits.
- Verdict: **PARTIAL** (preregistered criteria below; direction
  strongly supported, near-fp32 bar missed).

## Claim tested

Adam's moments (m, v) are unbounded and outlier-prone, so quantizing
them directly needs elaborate schemes. ReAdam reparameterizes state
as (i) gradient scale s = sqrt(v) and (ii) normalized quantity
u = m/(sqrt(v)+eps) — Adam's effective update, bounded near [-1, 1].
The reformulation is equivalent to Adam and its coordinates are much
more compression-friendly (paper: on par with low-bit optimizers,
5.3% less state memory).

Operationalization (from the abstract; the paper's exact variant was
not reproduced): state stored block-wise (block=256) at 4 bits per
coordinate, simulated by quantize-dequantize round trip each step.
`naive4` = m, v each symmetric 4-bit with per-block fp32 scale;
`readam4` = u symmetric 4-bit with fixed scale 1/7 (no per-block
scale), s log-affine 4-bit per block, reconstruct v = s²,
m = u·(s+eps). Both ≈1.031 bytes/elem incl. scale overhead vs 8 for
fp32 — this tests compression-friendliness at equal bits, not the
5.3% memory saving.

## Setup (preregistered in `colab_readam.py`)

- Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA r=16/alpha=32, A frozen /
  B trains (16.5M trainable, 128 modules), Colab T4, account
  cyc236es (daily rotation), session train-1219-0424, outcome DONE.
- Task: deterministic permutation cycle over 64 nonce words, 40-word
  sequences (130 tokens), LM CE; held-out = disjoint cycle offsets.
- Arms identical init/data order: batch 8, lr 3e-4, 48 steps/arm
  (pace 23.1 s/step, no shrink needed).

## Results (held-out CE)

| arm | held CE | train loss last-8 |
|---|---|---|
| base | 6.3159 | — |
| fp32 AdamW | 0.1004 | 0.0209 |
| naive4 (m,v 4-bit) | 9.3591 | 9.1568 |
| readam4 (u,s 4-bit) | 0.3135 | 0.2262 |

- Equivalence diagnostic: unquantized ReAdam coordinates vs Adam on
  real gradients, max update diff 5.8e-10 over 5 frozen-gradient
  steps — the reformulation is exact, as claimed.
- naive4 learned slowly (step-24 loss 1.63 vs fp32 0.17), then
  diverged (step-40 loss 10.03), ending worse than base.
- readam4 tracked fp32's trajectory with a lag (step-24 1.16,
  step-40 0.26, still descending at step 47) and finished 0.21 CE
  above fp32 at equal state bits where naive4 collapsed.

## Verdict reasoning

Preregistered SUPPORTED required readam4 ≤ naive4 − 0.05 (met by
9.05) AND readam4 ≤ fp32 + 0.10 (missed: 0.3135 vs 0.2004 bar).
NEGATIVE branch (readam4 ≥ naive4 − 0.01) did not fire; the test
was discriminating (fp32 drop 6.22, naive4 degradation 9.26). Hence
PARTIAL: the compression-friendliness claim reproduced directionally
and dramatically at 4 bits, but 4-bit ReAdam did not match fp32
within the preregistered margin inside 48 steps.

## Honest limits

- Single seed, synthetic memorization task, A-frozen manual LoRA;
  4-bit is harsher than the paper's operating point and block=256
  per-block scales are a stronger naive baseline than per-tensor.
- Quantization simulated by round trip (values exact, storage not
  actually packed); byte counts are accounting, not measured RSS.
- readam4 was still improving at the step cap; whether it closes
  the 0.21 gap with more steps is untested. An 8-bit arm (where
  naive may survive) was cut for budget.
- Resume state: none needed — run completed DONE; a discriminating
  follow-up would be 8-bit arms + longer horizon on a real SFT mix.
