# 2612.49813 — Tikhonov Adapters (training track, 2027-01-01)

Paper: "Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language
Models via Self-Distillation" (arXiv:2612.49813). TUNE 5 / AGENT 3.
**Track: training** (Colab T4). Why picked: closed-form ridge residual
branches from forward passes alone, frozen base, memory near inference,
context internalization fastest with up to 63% peak-memory cut vs gradient
baselines — directly testable as a cheap-adaptation mechanism for
hermes-colab-cli / soup-daily-finetune if it held.

## What was built

Bounded context-internalization test (PREREG.md, criteria fixed before the
run). Invented registry: 256 entities, random vault colors (16 single-token
colors). Teacher prompt = registry context (target + 3 distractors) +
question; student = question only (exact token suffix). Train 512
(2 phrasings), held 256 (third phrasing, same entities), 64 unseen-entity
control. Model Qwen/Qwen3.5-9B NF4 on Colab T4, one attempt, no fallback.

- `ridge75` (primary): full-rank residual branch A h + b at layer 23/32,
  closed-form ridge mapping student->teacher hidden states over 10,108
  aligned suffix-token rows (d=4096), alpha chosen on a 448/64 split by val
  hidden MSE, refit on all. Forward passes only, no backprop.
- Secondary: `ridge_last` (layer 31), `ridge_both`, `ridge64` (rank-64
  truncation), `ridge_quarter` (25% of rows).
- `lora`: gradient baseline, manual LoRA r=16/alpha=32 (29.1M trainable,
  128 modules), CE on answer+eos, same 512 examples, 2 epochs, batch 8,
  lr 2e-4, bf16, gradient checkpointing. Stack deviation disclosed in
  PREREG: transformers==5.20.2 + manual LoRA (transformers<5 cannot load
  qwen3_5); torchao uninstalled after installs.

Account: `--rotate` picked kyu008008, gpu-unavailable at create; wrapper
fell back to ppoppo205, which ran the session (rotation state now
`2027-01-01 ppoppo205`). Session torn down after DONE. The local monitor
died in a VM runtime restart mid-LoRA; reattached with `--watch-only`
(pid from train-run.json) and recovered DONE + downloads — no rerun.

## Results (held n=256 unless stated)

| arm | acc (16 colors) | answer NLL | KL to teacher | fit s | peak GB (incr) |
|---|---|---|---|---|---|
| teacher (context) | 1.000 | 2.305 | — | — | — |
| base (question only) | 0.043 | 9.342 | 1.891 | — | — |
| ridge75 | 0.121 | 8.869 | 1.378 | 384.3 | 8.978 (1.214) |
| ridge_last | 0.223 | 9.367 | 1.861 | (shared) | — |
| ridge_both | 0.258 | 10.542 | 2.324 | (shared) | — |
| ridge64 | 0.082 | 8.946 | 1.440 | (shared) | — |
| ridge_quarter | 0.086 | 8.948 | 1.419 | (shared) | — |
| lora | 0.262 | 2.402 | 11.767 | 602.2 | 8.732 (0.648) |

Unseen control (n=64): base acc 0.141 / NLL 9.201; ridge75 0.063 / 9.255;
lora 0.094 / 2.907. (Unseen KL values in the raw CSV/JSON are invalid —
compared against the held set's teacher top-k; acc/NLL are valid.)

Criteria vs results (PREREG): task valid (teacher acc 1.0, base 0.043).
- C1 recovery **FAIL**: ridge75 closes 6.7% of the base->teacher NLL gap
  (bar 50%), acc gain +0.078 (bar +0.25).
- C2 vs LoRA pass, narrowly and only via the acc leg: ridge75 acc 0.121 >=
  lora 0.262 - 0.15; on NLL it is nowhere close (8.87 vs 2.40).
- C3 memory **FAIL**: ridge incremental peak 1.214 GB vs LoRA 0.648 GB
  (1.87x, bar <=0.5x); total peak also higher (8.978 vs 8.732 GB).
- C4 speed **FAIL**: ridge fit 384.3s vs LoRA 602.2s (0.64x, bar <=0.5x).
  The closed-form solve itself took 3.9s; 380.4s was teacher+student
  collection forwards (slowed by missing causal_conv1d /
  flash-linear-attention kernels on this stack).
- C5 quarter retention pass: quarter rows keep 0.0559/0.0672 = 83% of an
  already-tiny recovery; spectral coverage barely moves (effective rank
  29.4 vs 30.2, top-64 var frac 0.948 vs 0.946) — consistent with the
  paper's coverage-not-count claim in form, at negligible effect size.

## Verdict: NEGATIVE

Under the preregistered mapping (recovery < 0.25 and acc gain < 0.10 on a
valid task). The ridge adapter does move hidden states toward the teacher
(val hidden MSE 1.693 -> 0.111 at layer 23, KL to teacher 1.89 -> 1.38) and
two-layer ridge matches LoRA's accuracy (0.258 vs 0.262), but it does not
internalize the facts into answer behavior, and in this implementation it
is neither lighter nor 2x faster than gradient LoRA. LoRA's NLL (2.40, near
teacher 2.30) with only 0.262 acc shows most of its NLL win is answer-format
/ color-distribution learning, not fact recall — a format shift the
hidden-state ridge largely fails to induce. No graduation to src/.

## Honest limits

- Single synthetic task, one model, one seed; full-rank ridge at 1-2 layers
  vs the paper's layer-wise branches; LoRA is gold-answer CE, not soft-label
  distillation.
- Chosen alpha hit the top edge of the preregistered grid (0.1) at both
  layers and val MSE was still decreasing there — stronger regularization
  was untested and could change ridge quality. Resume state if revisited:
  extend alpha grid to {0.3, 1, 3}, stream Gram accumulation instead of
  materializing states (our 1.21 GB incremental peak is implementation,
  not intrinsic: X/Y for 2 layers + fp32 Gram/C/A), and weight
  answer-position rows higher.
- Memory increments depend on batch/seq and gradient checkpointing (on for
  LoRA, generous to the baseline); collection forwards dominate ridge time
  and were slowed by fallback kernels.
- Teacher answer NLL 2.30 despite acc 1.0: full-vocab mass is diffuse, so
  NLL recovery is a harsh yardstick here; acc/KL tell the same story.

Files: PREREG.md, colab_tikhonov.py (driver), tikhonov_metrics.csv,
tikhonov_results.json (raw driver output), results.json, train-run.json.
Not pushed (driver serializes pushes).
