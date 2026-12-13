# When the Gain Is in the Ruler — criterion written into weights (arXiv:2612.16742)

Paper: https://arxiv.org/abs/2612.16742 — "When the Gain Is in the Ruler:
Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in
Post-Training and Agent Evaluation".

Why picked: AGENT 4 / TUNE 5. Finding (4) is a directly testable controlled
fine-tuning claim: two LoRA adapters differing only in the rubric version
behind their supervision disagree on 74.8% of held-out items vs 4.6% for a
seed-only difference. Repo fit: `soup-daily-finetune` evaluation/rubric
governance — if the adjudication rubric silently rewrites what a daily
fine-tune learns, rubric versioning is a training-input control, not just an
evaluation detail.

## Design (preregistered in `colab_ruler.py` docstring before launch)

- Synthetic audit items: reference facts (capital + main river of a nonce
  country) + candidate response with observable attributes — core
  correctness, completeness, format compliance, citation present.
  Single label token PASS/FAIL; the rubric is never stated in the prompt.
- STRICT rubric: PASS iff all four attributes. LENIENT: PASS iff core
  correctness only. Same item pool (30% clear pass / 40% borderline
  correct-but-incomplete-or-unformatted-or-uncited / 30% incorrect core),
  so strict prior = 30% PASS, lenient = 70% PASS.
- Arms: strict_s0, lenient_s0, strict_s1, lenient_s1 — manual LoRA r16
  alpha32, targets q/k/v/o/gate/up/down, batch 16, lr 2e-4, NF4 base.
  Held-out: 600 items, disjoint nonce-name pool and response templates.
- Criteria: learnability gate = every adapter own-rubric held-out
  accuracy >= 80%; SUPPORTED = gate + mean rubric-pair disagreement
  >= 15pp overall and >= 3x mean seed-pair disagreement; NEGATIVE = gate
  + rubric disagreement <= seed disagreement + 5pp; else INCONCLUSIVE.

## What happened (three launches, no adapter completed)

1. Qwen/Qwen3.5-9B, 120 steps, account kyu009009 (rotation from
   2026-12-12 kyu008008). Base held-out eval completed: accuracy vs
   strict 0.4533, vs lenient 0.8533, PASS rate 0.8467 (borderline PASS
   rate 1.0, clear-fail PASS rate 0.4889). Measured pace 24.3s/step
   projected >3.5h for 4 arms and strict_s0 train loss was already ~0.0
   by step 29, so the run was stopped by the operator and the experiment
   shrunk to 40 steps (model and criteria unchanged; amendment recorded
   in the driver docstring before any adapter held-out result existed).
   Session stopped and verified gone.
2. Relaunch, same account/model, 40 steps: outcome RECLAIMED at
   provision (~25s, before driver start); session verified not found.
3. Automatic fallback (standing rule): Qwen/Qwen3-8B, 40 steps.
   kyu009009 returned capacity error, wrapper cross-account retry landed
   on ppoppo205 (in rotation pool; cyc236de/cyc236hk untouched). Base
   held-out eval: accuracy vs strict 0.5583, vs lenient 0.8483, PASS
   rate 0.575. strict_s0 training: step 0 loss 1.1268, step 9 loss
   0.0131, step 19 loss 1.4475 (grad_norm 155.9 — a late instability
   spike). Session then RECLAIMED mid-arm (~953s driver time); verified
   no active sessions on server, session not found, no result files
   downloaded (incremental CSV/JSON were on the reclaimed VM).

Per the automatic-fallback rule, after the fallback also blocks the day
stops: no further attempts were made.

## Results

No adapter finished training or evaluation, so there are no own-rubric
accuracies and no rubric-vs-seed disagreement numbers. The only measured
numbers are the two base-model held-out evals above (both base models
already behave closer to the lenient rubric: ~0.85 accuracy vs lenient,
0.45–0.56 vs strict) and the partial strict_s0 loss trace.

## VERDICT: BLOCKED

No fair test was possible: launch 1 stopped for experiment-shrink
(pace), launch 2 reclaimed at provision, fallback launch 3 reclaimed
mid-first-arm. Scripts are staged (`colab_ruler.py`, 40-step design);
resume state = rerun the driver as-is on a fresh T4 session
(`colab.py train --driver colab_ruler.py --rotate ...`, Qwen3.5-9B
default; ~24s/step, 4 arms x 40 steps + 5 evals ≈ 100 min). Consider
shortening prompts or disabling gradient checkpointing to cut step time,
and watch the late loss spike seen at step 19 on Qwen3-8B.

## Honest limits

- Synthetic rubric with a 40% borderline share by construction: even a
  completed run would bound, not replicate, the paper's 74.8% vs 4.6%
  (perfect own-rubric fit here caps rubric disagreement at ~40pp).
- Attributes are surface-observable (format/citation/completeness cues),
  so the criterion is far more separable than a production audit rubric;
  train loss hit ~0 by step 9–29 in both partial runs.
- Single model family per attempt; base-eval numbers are the only
  cross-model comparison obtained.
- Nothing here tests findings (1)–(3) (strictness L0→L3 hit-rate,
  label attribution, observation-window sensitivity).
