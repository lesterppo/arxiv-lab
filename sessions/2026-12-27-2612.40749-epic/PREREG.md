# PREREG — EpiC / Epistemic Contrast (arXiv:2612.40749), training track

Written before launch, 2026-12-27. AGENT 2 / TUNE 4.
Paper anchors (abstract): Epistemic Contrast Law — reflection-level
difference between teacher and student, measured before training, strongly
predicts post-training performance; single-context distillation capped by
the teacher; EpiC contrasts a frozen model under deliberative vs direct
contexts into a static target, no reference solutions/verifiers; 14
configurations, six models, three families, four regimes; improves over
base and standard OPSD.

## Design (disclosed simplifications, verdict cap SUPPORTED)
- Model Qwen/Qwen3-8B NF4 QLoRA r=16/alpha=32 bf16 on Colab T4
  (fallback if BLOCKED: Qwen/Qwen3-4B, same design, shrink N).
- Synthetic multi-step arithmetic word problems, deterministic generator,
  train N=320, held-out N=160 with shifted (larger) operand ranges.
- Arms: base (direct + deliberative prompts), direct-distill (SFT on
  final-answer-only targets), deliberative-distill (SFT on step-by-step
  reflection targets). Targets are templated-oracle, NOT self-generated
  and NOT EpiC's closed-form contrast target — this tests the contrast
  direction (reflection-rich vs direct static target), not EpiC itself.
- Greedy decoding, exact final-answer match, parse rate recorded.
- Results banked to CSV after every stage (reclaim-safe).

## Criteria
- C1 pre-training contrast: deliberative target mean tokens >= 3x direct.
- C2 deliberative arm held acc >= base deliberative acc + 0.05.
- C3 deliberative arm held acc >= direct arm held acc + 0.10.
- C4 direct arm held acc <= deliberative arm (single-context cap direction).
- C5 deliberative arm parse rate >= 0.90.
Verdict: SUPPORTED if C1,C2,C3,C5 pass; PARTIAL if C3 passes but others
fail, or C2 only; NEGATIVE if deliberative <= direct; BLOCKED if no arm
completes after one fallback.

## Fallback amendment (before fallback launch, 2026-12-27)
Attempt 1 Qwen3-8B DIED: CUDA OOM in deliberative arm (14.54/14.56 GiB).
Banked: contrast ratio 12.95, base direct 0.0688, base delib 0.0
(parse 0.0), direct arm 0.125 (80 steps, peak 13.66GB). ONE automatic
fallback per standing rule: Qwen/Qwen3-4B, batch 4, gradient
checkpointing, N_TRAIN=320 N_HELD=160 epochs 2, same criteria.
