# SDD — Self Decision Distillation (arXiv:2612.41022)

- Article: https://arxiv.org/abs/2612.41022 (full text read, §3 methods)
- Track: Training — Colab T4. AGENT 3 / TUNE 4.
- Why picked: single-pass typed-decision adaptation (PostOpt scoring head +
  auxiliary rationale NTP) is directly reusable for fast agent decision
  heads; testable as label-only vs SDD at two data sizes on one T4.
- Preregistration: `PREREG.md` (written before launch, verdict cap
  SUPPORTED; fallback amendment appended before fallback launch).

## What was built
`colab_sdd.py`: synthetic Choice task (K=4), choose ((a*b+c) mod m)*d;
PostOpt-style per-option rows (shared prefix with all options + replayed
option + readout token), shared linear scoring head, softmax CE. SDD arm
adds lambda=1.0 rationale NTP via LM head on ground-truth option branch.
Disclosed simplifications: templated oracle rationale (not self-generated),
no attention-mask bottleneck (Qwen3.5 hybrid linear-attention layers ignore
a 4D mask; coupling via shared LoRA only), manual LoRA r=16/alpha=32 instead
of full FT, transformers==5.20.2 proven Qwen3.5 pin, torchao uninstalled.

## Run history (account kyu009009 by rotation; state file verified
`2026-12-26 kyu009009`)
- Attempt 1: DIED, driver bug (`model.config.text_config` absent on text
  config) — fixed, same model/account rerun (not a fallback).
- Attempt 2: DIED, driver bug (CPU generator for CUDA tensor) — fixed.
- Attempt 3: Qwen/Qwen3.5-9B NF4, outcome RECLAIMED. Banked from log:
  base held acc 0.3167 (chance 0.25), label-only N=128 held acc 0.5875,
  permuted-option acc 0.5542, train CE 1.2154, peak VRAM 9.16GB.
  Speed was ~35s/step: DeltaNet reference-kernel fallback
  (no flash-linear-attention/causal_conv1d on Colab).
- Automatic fallback (standing rule): Qwen/Qwen3.5-4B + shrink fixes
  (try FLA install fail-soft, no grad checkpointing, batch 8, epochs 2,
  N=128/384, held 160). kyu009009 gpu-unavailable at create, wrapper fell
  back to ppoppo205; session RECLAIMED during setup (log reached only
  GPU/model line) before any arm banked. Second block — stop per rule.

## Results
Only the label-only N=128 baseline completed; no SDD arm ran, so the
preregistered delta criteria could not be evaluated. Files:
`sdd_metrics.csv` / `results.json` (elapsed-free), attempt-3 copies,
`train-run*.json` per attempt.

## VERDICT: BLOCKED
No fair SDD-vs-label test was possible: 9B run reclaimed after one arm
(DeltaNet reference kernels made it ~35s/step), 4B fallback reclaimed
during setup. Resume state: rerun `colab_sdd.py` with fallback env
(MODEL_ID=Qwen/Qwen3.5-4B BATCH_EX=8 EPOCHS=2 N_LARGE=384 N_HELD=160
NO_CKPT=1 TRY_FLA=1) on a fresh T4; if FLA install is what killed setup,
drop TRY_FLA and shrink further (epochs 2, N=96/256). Label-only N=128
at 0.5875 on 9B shows the task is learnable and below ceiling, so the
design itself is sound.

## Honest limits
Templated rationale and missing bottleneck already capped the verdict at
SUPPORTED; synthetic arithmetic task, LoRA not full FT, single seed.
The one banked number (label N=128, 9B) is not comparable to any SDD arm.
