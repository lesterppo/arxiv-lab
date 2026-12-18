# When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents

- Article: https://arxiv.org/abs/2612.28456
- Track: training (Colab T4). TUNE 5 / AGENT 4.
- Why picked: loss pooling over action vs observation tokens is a
  concrete knob in any trajectory fine-tune (soup-daily-finetune /
  hermes-gi-egtkg-finetune daily LoRA pattern if trajectories are ever
  added), and the mechanism (length-ratio weighting, near-orthogonal
  observation gradients) is measurable in one QLoRA session.
- Verdict: **INCONCLUSIVE** — the synthetic action task was not
  learned by any arm within the step budget, so the test could not
  discriminate pooled vs decoupled normalization.

## Claim tested

Sequence-level token pooling weights observations over actions by
their length ratio; inflated, near-orthogonal observation gradients
crowd out action updates through AdamW's shared second moments.
Decoupling action and observation loss averages restores control
(pooled loss −14.05pp ScienceWorld success in their sealed tasks).

## Setup (preregistered in `colab_loss_norm.py`)

- Synthetic environment: state = 3 nonce words (8 options/position),
  correct action (1 token, A–H) = (i + 2j + 3k) mod 8, held-out state
  combinations disjoint from training. Observation = 32 nonce words
  (115 tokens on Qwen3-8B) hash-determined by (state, action), so
  observation CE stays unsaturated. Length ratio obs:action = 115:1.
- Arms (identical init/data order, batch 8, lr 2e-4, manual LoRA
  r=16/alpha=32, A frozen): pooled token-mean CE; decoupled
  0.5·action-mean + 0.5·obs-mean; action-only reference.
- Attempt 1 (Qwen3.5-9B) died before training on a driver bug
  (in-place `zero_()` on a leaf variable in the gradient diagnostic;
  base acc 0.1172). Per the standing BLOCKED fallback rule, attempt 2
  ran Qwen/Qwen3-8B on the same account (ppoppo205, rotation for
  2026-12-18). Pace rule shrank 60 → 42 steps/arm (26.2 s/step)
  before any arm was evaluated.
- Local monitor died in a VM restart during the last arm; a watch-only
  monitor confirmed DONE/TRAIN_DONE but did not download result
  files, so `lossnorm_results.json`/`lossnorm_metrics.csv` are
  reconstructed verbatim from the driver log tail in `train-run.json`.

## Results (held-out, 256 states)

| arm | action acc | obs CE |
|---|---|---|
| base | 0.1172 | 5.7323 |
| pooled | 0.1523 | 2.5758 |
| decoupled | 0.1094 | 3.044 |
| action_only | 0.1445 | 5.615 |

Mechanism diagnostic at B=0: gradient norm of action-mean loss 12.25
vs obs-mean 1.99, cosine −0.058 (near-orthogonal, as the paper
states); pooled action token share 0.86%. Action train CE plateaued
near 2.0 in every arm (pooled step-41 2.198, decoupled 2.067,
action-only 1.999) while pooled obs CE fell 5.57 → 2.64.

## Verdict reasoning

Preregistered INCONCLUSIVE branch fired: neither decoupled nor
action-only reached base+20pp (best arm +3.5pp), so there was no
learned control for pooling to degrade or decoupling to restore.
Decoupled was nominally worst (−4.29pp vs pooled), but at near-chance
accuracy (chance = 0.125) that ordering carries no signal about the
paper's claim.

## Honest limits / resume state

- The compositional mod-8 mapping over nonce words is too hard for
  42 steps × batch 8 (336 examples) of LoRA; a discriminating rerun
  needs an easier action mapping (e.g. single-feature rule), more
  steps, or larger batch — and would need a fresh instruction, as
  today's fallback attempt is spent.
- Observation tokens here are hash-noise (memorization-only), more
  adversarial than real environment observations, which are partly
  predictable; pooled obs CE still fell sharply, so the "unsaturated
  observation gradient" precondition held only early.
- Single seed, A-frozen manual LoRA, SFT only (paper also covers RL
  drift and target alignment, untested here).
