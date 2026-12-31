# RPAF (arXiv:2612.48121) — training track, 2026-12-31

- Article: https://arxiv.org/abs/2612.48121 (full text read:
  https://arxiv.org/html/2612.48121; method/anchors in PREREG.md)
- Track: **Training**, Colab T4, TUNE 5. Account **cyc236es** (rotation:
  2026-12-30 ppoppo205 -> today cyc236es; rotation file verified
  `2026-12-31 cyc236es` after the run).
- Why picked: answer-first output ordering + reasoning-privileged
  distillation + zero-decode PSI is a directly reusable decision-task
  fine-tuning recipe for SLM services (soup-daily-finetune shape): if it
  transfers, a daily QLoRA harness gets label decisions from one prefill
  instead of a reasoning decode. No overlap with today's lanes.

## Design (preregistered, amendments in PREREG.md)
Deterministic synthetic 4-class ledger decision task (start s, +a, *k, -b,
+c; label = final mod 4, gold trace = intermediate values), train 384 /
held-out 192 in the final run. Five arms on one shared frozen NF4 base,
manual LoRA r=16/alpha=32 per arm, identical init/order/steps (96 steps,
batch 8, 2 epochs, lr 2e-4, bf16): base zero-shot answer-first (PSI
readout), naive answer-first SFT (A->R), answer-only SFT, RPAF (AF-SFT +
beta=1 correctness-gated restricted-label KL, teacher = frozen
reasoning-first arm fed gold rationale), reasoning-first SFT reference
(greedy decode, n=128). Stack transformers==5.20.2 (transformers<5 cannot
load qwen3_5 — disclosed), torchao uninstalled after installs.

## Run history (all cyc236es, sessions torn down)
1. Qwen3.5-9B n_train=768 batch 4: stopped by driver ~23 min in — step
   pace >6 s (DeltaNet reference kernels; fla needs 96KB shared > T4
   64KB), projecting >3 h. Base PSI acc 0.2135 banked.
2. Qwen3.5-9B n_train=384 batch 4: pace ~10-12 s/step, RF train loss
   0.0000 by step 96; stopped by driver. Base PSI 0.276 banked.
3. Qwen3.5-9B n_train=256 batch 8: CUDA OOM in RF training (499MB alloc,
   220MB free / 15.64GB). BLOCKED-class -> automatic fallback fired.
4. **Fallback Qwen/Qwen3.5-4B n_train=384 batch 8: DONE**, all arms,
   peak VRAM 6.12GB. Numbers below are this run. (Monitor died twice to
   runtime restarts; re-attached watch-only both times, driver unaffected.)

## Results (held-out 192 PSI unless noted; chance acc 0.25)
| arm | acc | NLL | mean conf | top1-in-labelset | tokens-to-decision |
|---|---|---|---|---|---|
| base AF zero-shot | 0.276 | 1.4262 | 0.3888 | 0.0 | 0 |
| reasoning-first SFT (decode, n=128) | **1.000** | — | — | — | 59.81 |
| naive answer-first SFT | 0.2552 | 1.3870 | 0.2572 | 1.0 | 0 |
| answer-only SFT | 0.2500 | 1.3931 | 0.2705 | 1.0 | 0 |
| RPAF | 0.2500 | 1.3929 | 0.2815 | 1.0 | 0 |

Teacher (RF arm + gold rationale): gate rate 1.0, mean conf 1.0 — KD was
effectively a hard-label term. Train losses first24->last24: RF
0.0257->0.0000, AF 0.0557->0.0224 (memorized train, chance held-out),
AO 1.0459->0.6924, RPAF total 1.9546->1.4138 with KD component
1.7049->1.3896 (≈ ln 4: student label distribution stayed ~uniform).

## Criteria vs results (PREREG.md)
- C1 discrimination: **PASS** (RF 1.0 >= 0.70 and >= base+0.15; AF 0.2552
  <= 0.95).
- C2 RPAF gain >= AF+0.03: **FAIL** (0.2500 vs 0.2552).
- C3 RPAF within 0.05 of RF: **FAIL** (0.25 vs 1.0).
- C4 RPAF >= answer-only-0.02: **PASS** (0.2500 vs 0.2500, both chance).
- C5 PSI (top1-in-labelset >= 0.98 and RPAF NLL < AF NLL): **FAIL** on
  NLL (1.3929 vs 1.3870); top1-in-labelset = 1.0 for all trained AF arms,
  so PSI/decode equivalence (Prop. 1) held structurally at 0 tokens vs
  RF's 59.81 tokens-to-decision.
- Criteria passed: 2/5.

## VERDICT: NEGATIVE
Under a fair, discriminative test (reasoning-first perfect, base/naive at
chance), RPAF did not recover any answer-first quality: RPAF PSI acc 0.2500
= chance, no better than naive answer-first SFT (0.2552) in acc or NLL.
The zero-decode PSI interface itself worked exactly as claimed (top-1
always a label token after AF training, 0 vs 59.81 tokens-to-decision),
but the privileged-distillation quality claim did not reproduce here.

## Honest limits
This is a bounded negative, not a refutation of the paper: (1) task is
exact multi-step arithmetic — the answer-first decision requires
internalizing a computation in one forward pass, unlike the paper's
semantic matching/QA where the decision boundary is largely present in
the input representation; naive AF memorized train (loss 0.022) yet stayed
at chance held-out, so the bottleneck is internal computation, not
supervision format. (2) Teacher confidence 1.0 with gold traces made KD a
hard-label term — no soft decision geometry to transfer, unlike the
paper's noisy annotated rationales. (3) Scale: 384 examples / 96 steps /
4B fallback vs paper 32k pairs / 5 epochs; single seed, held-out n=192
(acc SE ~3.1 pts). (4) 9B primary config never completed (pace/OOM), so
the verdict carrier is the 4B fallback. A fairer retest would use a
semantic decision task (matching/classification with ambiguous cases),
a non-saturated teacher, and >=10x data.
