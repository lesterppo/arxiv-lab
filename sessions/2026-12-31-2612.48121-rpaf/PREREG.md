# PREREG — RPAF (arXiv:2612.48121), training track, 2026-12-31

Paper: "Reasoning-Privileged Answer-First Tuning: Zero-Decode Language
Models for Efficient Decision Tasks" (Da et al., Microsoft).
Full text read: https://arxiv.org/html/2612.48121 (2026-12-31).
TUNE 5. Track: Training, Colab T4 mandatory.

## Paper method (anchors)
- Answer-first target: `Answer: <label>\nReasoning: <r>` (eq. 3); naive
  answer-first SFT = plain teacher-forced CE over answer+rationale (eq. 4).
- RPAF (eq. 14): L = L_AF-SFT + beta * L_KD, beta=1.0. Teacher is a frozen
  reasoning-first model fed the annotated rationale as privileged context
  (`x + Reasoning: r + Answer:`), student sees `x + Answer:` only. KD is KL
  over the restricted task-label token set only (eq. 8/11/13), with a
  correctness gate g_i = 1{teacher argmax = gold} (eq. 12); gated-out
  examples still get CE. KD normalized by #gate survivors.
- PSI (eq. 15-19): one prefill forward, restricted softmax over label
  logits, zero autoregressive decode; equals greedy answer-first decode
  when the global top-1 token is a label token (Prop. 1).
- Paper ablation (Table 2, entity matching, macro-F1): reasoning-first
  teacher 94.170 @44.6 tok/query; answer-only SFT 94.691 @3.0; naive
  answer-first SFT 93.665 @44.2; RPAF decode 94.981 @45.6; RPAF PSI 94.934
  @0 tok, 99.959% agreement with decode. RPAF gain over naive AF = +1.316
  macro-F1 pts; naive AF loses 0.506 pts vs reasoning-first.

## Bounded adaptation (documented deviations)
- Model: Qwen/Qwen3.5-9B, NF4 QLoRA manual LoRA r=16/alpha=32, bf16
  compute, all 7 linear targets, batch 4, lr 2e-4 (warmup 3%, cosine),
  2 epochs, grad-clip 1.0, gradient checkpointing. Stack:
  transformers==5.20.2 (transformers<5 cannot load model_type qwen3_5 —
  proven 2026-12-28/30; disclosed deviation from the <5.0 standing recipe),
  bitsandbytes, accelerate; `pip uninstall -y torchao` after installs.
  Manual LoRA (not peft) as in recent proven drivers; identical A-init seed
  per module across arms, B=0, one adapter per arm on the shared frozen
  base, so arms differ only in training objective/order.
- Teacher: the reasoning-first SFT arm itself (same base + its LoRA),
  frozen, fed GOLD rationale traces as privileged context (paper: annotated
  rationale, teacher-forced, no sampling — faithful). Teacher label
  distributions precomputed once on train set; gate rate reported.
- Task (synthetic, deterministic, seed 20261231): 4-class ledger decision.
  Start s, apply +a, *k, -b, +c; label = final mod 4 (A=0,B=1,C=2,D=3).
  Gold rationale = intermediate values. Train 768, held-out 192, disjoint
  draws, balanced-ish labels. Reasoning genuinely helps (multi-step
  arithmetic); answer-first must internalize it in one forward pass.
- Arms (same data/order/steps): (1) base zero-shot answer-first PSI;
  (2) naive answer-first SFT (A->R, paper eq. 4); (3) answer-only SFT
  (strong control, paper Table 2); (4) RPAF (AF-SFT + beta=1 gated
  restricted-label KL from RF teacher); (5) reasoning-first SFT reference
  (R->A, greedy decode eval on first 128 held-out, tokens-to-decision =
  generated tokens up to and including the answer label token).
- Eval: PSI restricted-softmax acc/NLL/mean-conf + top-1-in-labelset rate
  (Prop. 1 condition) on all 192 held-out for arms 1-4; tokens-to-decision
  0 for PSI by construction.

## Criteria (fixed before training)
- C1 discrimination: RF decode acc >= 0.70 AND >= base AF PSI acc + 0.15,
  AND naive AF PSI acc <= 0.95 (headroom). If C1 fails -> INCONCLUSIVE.
- C2 RPAF quality gain: RPAF PSI acc >= naive AF PSI acc + 0.03.
- C3 compete with reasoning-first: RPAF PSI acc >= RF decode acc - 0.05.
- C4 vs strong control: RPAF PSI acc >= answer-only PSI acc - 0.02.
- C5 PSI efficiency/equivalence: RPAF top-1-in-labelset rate >= 0.98 AND
  RPAF PSI NLL < naive AF PSI NLL (tokens-to-decision 0 vs RF mean >= 20
  reported, not gated).
Verdict map: SUPPORTED = C1 + C2 + C5 + (C3 or C4); NEGATIVE = C1 and
RPAF acc <= naive AF acc and RPAF NLL >= naive NLL; PARTIAL = C1 and any
other mix; INCONCLUSIVE = not C1; BLOCKED = no fair GPU test (one
automatic fallback: Qwen3.5-4B + batch 4/shrink, then stop).

## Honest limits (pre-declared)
Synthetic arithmetic != paper's matching/QA/ranking; gold traces are exact
(teacher gate rate will be near 1, unlike noisy annotated rationales);
single seed, n=192 held-out (acc SE ~3.5 pts); 2 epochs/768 examples is far
below paper scale (32k pairs, 5 epochs, LoRA r=256); QLoRA NF4 base shared
across arms. Directional test only — VERIFIED not claimable here.

## Amendment 1 (2026-12-31, before any arm result; only base PSI seen)
Attempt 1 (n_train=768) stopped by driver after ~23 min: base PSI done
(acc 0.2135), RF arm had not reached step 96 — step pace >6 s (DeltaNet
reference kernels, no causal_conv1d/fla on Colab), projecting >3 h for
1,536 steps, beyond safe free-tier tenure. Shrink experiment, not model:
n_train 768 -> 384 (192 steps/arm, 768 total), same model/account
(cyc236es, today's rotation pick), same criteria/arms/held-out. Attempt 1
record: train-run-attempt1.json (outcome RECLAIMED = self-stop).

## Amendment 2 (2026-12-31, still no arm eval seen; base PSI + RF train loss only)
Attempt 2 (n_train=384, batch 4) pace measured ~10-12 s/step (DeltaNet
reference kernels; fla kernel needs 96KB shared > T4 64KB, proven
2026-12-15), projecting ~2 h more; RF train loss already 0.0000 by step 96.
Stopped by driver. Shrink again, criteria/arms/held-out unchanged:
n_train=256, batch=8, epochs=2 (64 steps/arm, 256 total), same model and
account cyc236es. Attempt 2 record: train-run-attempt2.json.

## Amendment 3 — automatic fallback (2026-12-31)
Attempt 3 (9B, n_train=256, batch 8) CUDA OOM in RF training (allocator:
499MB alloc, 220MB free of 15.64GB) after base PSI acc 0.2604; session
stopped by driver. BLOCKED-class on the 9B config (pace at batch 4,
OOM at batch 8) -> the ONE automatic fallback fires: Qwen/Qwen3.5-4B
(next smaller proven), n_train=384, batch=8, epochs=2 (96 steps/arm),
same account cyc236es, criteria/arms/held-out unchanged. If this blocks,
verdict BLOCKED with resume state, no further attempts.
