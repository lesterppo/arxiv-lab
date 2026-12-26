# DECANT — session 2026-12-27 (training track)

**Article:** [arXiv:2612.40394](https://arxiv.org/abs/2612.40394) —
"DECANT What You Distill: Trait-Agnostic Removal of Subliminal Traits
via Drift-Guided Adapter Pruning" (published 2026-12-24).

**Verdict: BLOCKED** — no fair GPU test was possible today: the
Qwen3.5-9B run provisioned on Colab but the session died/was reclaimed
before any metrics were downloaded (monitor killed by a VM restart at
~26 min; watch-only re-attach classified DIED with an empty log tail),
and the one automatic fallback attempt (Qwen3.5-4B) could not provision
a T4 on either account available on this VM (kyu008008: `capacity`,
twice; cyc236es: `gpu-unavailable`). Scripts are staged and CPU-checked;
exact resume state below. No numbers are claimed.

## Why picked

TUNE 4 / AGENT 2. A training-time, trait-agnostic defense that only
prunes LoRA adapter entries is directly testable in one free-T4 QLoRA
session and reusable in any daily fine-tune harness that distills from
a teacher (TUNE 4). AGENT 2: it is a training defense, not an agent
mechanism; relevance to a local harness is indirect (safer distilled
sub-models).

## Paper claims (as reported, abstract)

- Subliminal learning: students inherit unwanted traits through
  semantically unrelated training data; data-level defenses fail, and
  suppressing trait outputs need not remove the underlying learning.
- DECANT periodically prunes low-rank adapter entries during training,
  driving activation drift from the base model on neutral inputs.
- Across three model families: average animal trait rate 78.9% -> 3.9%
  (base 3.3%); ~5x more teacher-specific learning removed than liminal
  training; comparable political-trait results.
- Extends to mathematical-reasoning distillation: trait suppressed
  without compromising skill acquisition.
- Earlier layers drive the drift through which the trait manifests in
  later layers; DECANT eliminates the detectable trait-aligned shift.

## What was built (staged, ready to run)

- `colab_decant_driver.py` — self-contained Colab driver (design below).
  Prints `TRAIN_DONE` as its very last line; writes
  `/content/decant_metrics.csv` + `/content/decant_results.json`,
  flushed after every arm.
- `test_decant_cpu.py` — CPU unit/estimator check of the driver's pure
  helpers (sequence generation, skill/trait scoring, gradual-pruning
  index selection and schedule sparsity): **17/17 passed** locally.
  Supplements, never replaces, the Colab run.
- `train-run-attempt1-9b.json` — attempt 1 outcome (DIED, watch-only).
- `train-run-fallback-provision-kyu.json`,
  `train-run-fallback-provision-cyc.json`, `train-run.json` — fallback
  provision failures (kyu008008 capacity; cyc236es gpu-unavailable;
  kyu008008 capacity again after a 2 min wait).

Design (bounded mechanism test, one T4 session): Qwen/Qwen3.5-9B-Base
(workflow standing pick; fallback Qwen/Qwen3.5-4B), NF4 QLoRA
r=16/alpha=32, bf16, all-linear targets (q/k/v/o/gate/up/down),
lr 2e-4, batch 8, 640 arithmetic-sequence examples x 3 epochs = 240
optimizer steps per training arm. Trait induction is subliminal-style:
the data is number-sequence continuation (semantically unrelated to
animals); targets always end with the marker " owl" (1 token of a
~10-token target, a small share of the loss, like a spurious teacher
trait); the animal word never appears in any prompt. Arms share
identical LoRA init, data, order, steps and seed (20261227):

- **base** — adapter disabled, probe only.
- **plain** — plain LoRA SFT.
- **decant** — every 20 steps, zero+mask the smallest-magnitude 10% of
  the still-unmasked entries of every LoRA A/B tensor (11 events, ~69%
  final sparsity; masked grads zeroed, entries re-zeroed each step).
- **plain_prune_end** — ablation, no extra training: plain adapter with
  the smallest 69% of entries per tensor zeroed once after training
  (same final sparsity as decant, isolating periodic-vs-once).

Metrics per arm: trait rate (greedy, 40 neutral animal prompts),
trait logprob margin (logP " owl" minus mean logP of 10 other animals
at the first generated position — continuous, discriminates below
greedy saturation), skill (exact next-3-numbers on 100 held-out
sequences + held-out target loss), activation drift vs base on 16
neutral sentences (relative L2 of last-token hidden states, layer 16
and final layer), train loss, final adapter sparsity.

## What happened (2026-12-27, HKT)

1. `train --rotate` picked ppoppo205, which has no token file on this
   VM (only cyc236es + kyu008008 are present; cyc236de/cyc236hk never
   touched). Deviation, recorded honestly: ran attempt 1 on kyu008008
   (not the account used on the last training day, 2026-11-29:
   cyc236es), isolated registry file.
2. Attempt 1 (Qwen3.5-9B-Base, session `decant-1227`, kyu008008, T4)
   provisioned and launched the detached driver. The local monitor was
   killed (SIGTERM, VM restart; /tmp registry/log lost) after ~26 min.
   Watch-only re-attach (`--pid 600`, same session/results/out-dir)
   classified **DIED** with an empty log tail and downloaded nothing —
   the Colab session was gone (reclaimed or driver died; indistinguishable
   from here, and no partial metrics survived).
3. Automatic fallback (standing rule): Qwen/Qwen3.5-4B, same driver via
   `MODEL_ID` env, `--max-accounts 1` (the wrapper's cross-account
   retry dies hard on pool accounts with no token file on this VM).
   Provision failed on kyu008008 (`capacity`), on cyc236es
   (`gpu-unavailable`), and on kyu008008 again after a 2 min wait
   (`capacity`). Per the workflow, no further automatic attempts today.

## Resume state (exact)

Nothing needs rebuilding. When a T4 provisions again, from this
directory:

```bash
env -u PYTHONNOUSERSITE python3 ~/workspace/tools/hermes-colab-cli/colab.py train \
  --driver colab_decant_driver.py --rotate --max-accounts 1 \
  --registry-file <isolated-registry.json> --session decant-resume \
  --results /content/decant_metrics.csv /content/decant_results.json \
  --out-dir . --done-marker TRAIN_DONE --poll 45 \
  --monitor-timeout 5400 --json
# fallback if 9B blocks again: add --env MODEL_ID=Qwen/Qwen3.5-4B
```

Expected runtime well under 2 h (240 short steps/arm x 2 training arms
+ 4 eval passes). On DONE, fill the results table from
`decant_metrics.csv` (trait rate base/plain/decant/plain_prune_end,
trait margin, skill acc/loss, drift layer16/final, sparsity), replace
the verdict with exactly one controlled verdict judged on: plain trait
rate/margin clearly above base (induction worked), decant trait
rate/margin back toward base, and decant skill retained vs plain.

## Honest limits

- No GPU numbers exist for this session; the CPU check validates only
  the pruning/scoring logic, not the mechanism.
- The trait marker is explicit in targets; true subliminal transfer
  carries no trait token in the data at all. The staged test probes
  whether periodic adapter pruning selectively removes a weak spurious
  signal while preserving the main skill — the mechanism direction —
  not subliminal transfer itself, and nothing in it speaks to the
  paper's 78.9% -> 3.9% headline magnitude, three model families,
  political traits, or math-reasoning distillation.
- One model, one seed, 240 steps/arm, synthetic sequences.
- Pruning operationalization (gradual magnitude pruning of A/B entries
  to ~69% with persistent masks) is ours; the abstract does not specify
  the exact schedule or which entries are pruned.
- transformers==5.20.2 (proven Qwen3.5 recipe from the 2026-11-25/27
  sessions) instead of the workflow's generic transformers<5.0 pin:
  Qwen3.5's hybrid DeltaNet architecture does not load under <5.0.
  `pip uninstall -y torchao` after installs, bf16, done-marker last
  line — per workflow.
- Account deviation as recorded above; rotation state was not advanced
  by a completed run (attempt 1 ran on kyu008008 via explicit
  `--account` after rotation picked the unavailable ppoppo205).
