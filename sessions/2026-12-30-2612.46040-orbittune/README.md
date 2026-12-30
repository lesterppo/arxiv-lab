# OrbitTune (arXiv:2612.46040) — training track

- Article: https://arxiv.org/abs/2612.46040 (full text read:
  https://arxiv.org/html/2612.46040; anchors in PREREG.md)
- Track: **Training**, Colab T4, TUNE 4. Account ppoppo205 (rotation:
  kyu008008 capacity-failed on create after 2026-12-29 cyc236es, wrapper fell
  back to ppoppo205; rotation file now reads `2026-12-30 ppoppo205`).
- Why picked: task-orbit symmetrization is a directly reusable fine-tuning
  objective for any tabular/text classification LoRA harness (soup-daily-
  finetune shape): equivalent views (feature order/scale, label IDs) with
  decoded supervision, claimed NLL/ECE gains — exactly the calibration
  quantities a daily fine-tune should track. No overlap with today's lanes.

## Design (preregistered, amendments in PREREG.md)
Synthetic 4-feature/3-class Gaussian tabular task (Bayes acc ≈ 0.84) rendered
as text with a 12-row labeled context per prompt (mirrors the paper's
context-conditioned TFM; makes label-ID permutation inferable). Two arms,
same manual-LoRA init/seed/examples/order/steps (r=16, alpha=32, NF4, bf16):
standard = identity view only; orbit = 25% identity + 75% combined equivalent
view (feature-order perm + per-feature positive affine rescale + label-ID
perm, consistent across context/query/target, decoded before loss). Held-out
200, five eval views (identity/perm/scale/label/combined), restricted-softmax
label-token metrics: acc, NLL, ECE-10/15, cross-view agreement. Stack:
transformers==5.20.2 + manual LoRA (transformers<5 cannot load model_type
`qwen3_5` — 2026-12-28 DIED; disclosed in PREREG).

## Runs
1. Qwen/Qwen3.5-9B: **DIED** before model load — driver assertion, tokenizer
   encodes `" 0"` as two tokens [220, 15]. Fixed (prompt ends `-> `, bare
   digit label tokens). Driver bug, not a BLOCKED outcome; same model rerun.
2. Qwen/Qwen3.5-9B (batch 16, 48 steps/arm planned): **DIED**, CUDA OOM in
   base eval — full [32, 334, vocab] logits `.float()` tried to allocate
   9.89 GiB. BLOCKED-class; the ONE automatic fallback fired.
3. Fallback Qwen/Qwen3.5-4B + shrink fixes (`logits_to_keep=1`, chunked
   label logits, batch 8, 64 steps/arm): **RECLAIMED** during base eval
   (combined view), before any training step. No further attempts per the
   standing one-fallback rule. Sessions torn down by `train`.

## Banked numbers (fallback base model, held-out 200, from driver log)
| view | acc | NLL | ECE-10 | ECE-15 | mean conf |
|---|---|---|---|---|---|
| identity | 0.465 | 1.0408 | 0.0960 | 0.0771 | 0.4808 |
| feature-perm | 0.545 | 1.0138 | 0.1011 | 0.1011 | 0.4869 |
| rescale | 0.465 | 1.0348 | 0.0319 | 0.0477 | 0.4933 |
| label-perm | 0.495 | 0.9956 | 0.0854 | 0.0854 | 0.4632 |
| combined | — (reclaimed) | | | | |

Base is well below the Bayes ceiling (0.84) and above chance (0.333), so the
task design is discriminative; no arm was trained, so nothing about
OrbitTune itself was measured. `orbittune_metrics.csv` holds these rows;
`orbittune_results.json` is the attempt-2 partial driver output.

## Criteria vs results
- C1 learnability: **NOT TESTED** (no arm trained).
- C2 NLL, C3 ECE, C4 consistency, C5 accuracy non-inferiority: **NOT TESTED**.
- Criteria passed: 0/5 tested.

## VERDICT: BLOCKED
No fair GPU test completed: a driver bug, then a 9B OOM, then free-tier
reclamation of the 4B fallback during base eval. The OrbitTune claim
(orbit-symmetrized fine-tuning improves NLL/ECE/consistency over standard
fine-tuning) was not tested; only base-model view metrics are banked.

Resume state (exact): rerun `colab_orbittune.py` on a fresh T4 with
`MODEL=Qwen/Qwen3.5-4B BATCH=8 STEPS=64` (driver already carries the
label-token and `logits_to_keep=1` fixes), with one speed shrink — eval
chunk 8 → 16 and/or `N_HELD=120`, or install flash-linear-attention +
causal-conv1d — because 334-token prompts under DeltaNet reference-kernel
fallback made base eval alone outlast the reclaimed session. Sanity check on
resume: base identity acc 0.465 / NLL 1.0408 must reproduce from fixed seeds
before training. Criteria/verdict mapping unchanged (PREREG.md). Honest
limits of the design itself: LLM-as-tabular-model adaptation, not a TFM;
synthetic Gaussian task; LoRA not full FT; restricted-softmax label loss;
single seed; no TabZilla/TabArena.
