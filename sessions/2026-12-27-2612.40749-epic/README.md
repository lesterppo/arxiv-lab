# EpiC / Epistemic Contrast (arXiv:2612.40749) — training track

- Article: https://arxiv.org/abs/2612.40749 (abstract anchors in PREREG.md)
- Track: Training, Colab T4, account cyc236ha (daily rotation). AGENT 2 / TUNE 4.
- Why picked: reflection-contrast direction is testable as direct vs
  deliberative static distillation targets in one T4 QLoRA session;
  reusable for soup/hermes fine-tune target design.
- Note: a parallel Peter-directed run landed a DECANT (2612.40394)
  training session today (BLOCKED); this is an additional training paper.

## Runs
- Attempt 1 Qwen/Qwen3-8B NF4 QLoRA r16/a32: DIED, CUDA OOM in the
  deliberative arm (14.54/14.56 GiB). Banked: contrast ratio 12.95,
  base direct 0.0688, base delib 0.0 (parse 0.0), direct arm 0.125.
- ONE fallback (prereg amendment): Qwen/Qwen3-4B, batch 4, gradient
  checkpointing, N_TRAIN=320, N_HELD=160 (shifted operand ranges),
  epochs 2, outcome DONE.

## Results (fallback, held-out exact match)
| stage | acc | parse |
|---|---|---|
| contrast (pre-training) | delib/direct tokens 89.64/6.92 = 12.95x | — |
| base direct | 0.9812 | 1.0 |
| base deliberative | 0.0000 | 0.0 |
| direct-distill arm | 0.0750 | 1.0 |
| deliberative-distill arm | 0.9938 | 1.0 |

Preregistered criteria C1–C5 formally 5/5 (driver verdict SUPPORTED in
results.json).

## VERDICT: PARTIAL
Downgraded from the driver's formal SUPPORTED, honestly: the
reflection-rich target crushes the direct target (0.9938 vs 0.0750,
direction consistent with the Epistemic Contrast Law), but (1) base
direct is already 0.9812 — deliberative distillation adds only +0.0126
over base, no evidence for EpiC's "improves over base" claim here;
(2) base deliberative 0.0 is a parse artifact (0% parse, generation
never emitted the final-answer marker within budget), so C2's baseline
is meaningless; (3) direct-answer SFT catastrophically destroys the
4B base (0.9812 -> 0.0750), inflating the contrast; (4) targets are
templated-oracle, not self-generated and not EpiC's closed-form
contrast target; synthetic arithmetic, single seed, LoRA not full FT.
Resume: harder task with base acc 0.3–0.7, self-generated deliberative
traces, parse-robust eval, and a true contrast-target arm.
