# PREREG — 2612.49813 Tikhonov Adapters (training track, 2027-01-01)

Paper: "Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language
Models via Self-Distillation" (arXiv:2612.49813). TUNE 5 / AGENT 3.
Track: **training** (Colab T4 mandatory; CPU never substitutes).
Repo fit: arxiv-lab (mechanism test); a GREEN ridge adapter would be a
candidate cheap-adaptation recipe for hermes-colab-cli / soup-daily-finetune.

Abstract anchors under test: layer-wise residual branches solved in closed
form (ridge/Tikhonov) from forward passes alone, frozen base, memory close to
inference; performance tracks spectral coverage of student states, not raw
token count; context internalization fastest, peak memory cut up to 63%,
beats gradient baselines on most benchmarks; drafter up to 3.4x less memory /
5.6x less time than gradient descent.

## Bounded fair test: context internalization by self-distillation

Deterministic invented-registry task (seed 20270101). 256 train entities,
each with a random "vault color" (16 single-token colors, balanced).
- Teacher prompt: registry context (target entry + 3 distractor entries) +
  question. Student prompt: question only (exact token suffix of teacher).
- Train: 512 examples (256 entities x 2 question phrasings).
- Held-out: 256 examples, same entities, a third unseen phrasing.
- Control: 64 unseen entities (student only; no fact to internalize).

Arms (same frozen base, same train facts):
- `teacher` / `base`: with-context / question-only references.
- `ridge75` (primary): residual branch at decoder layer floor(0.75*(L-1)),
  delta = A h + b, A solved in closed form by ridge regression
  (Tikhonov) mapping student hidden states -> teacher hidden states over all
  aligned suffix-token positions, forward passes only, no backprop.
  Alpha in {1e-5..1e-1} (relative to trace(Gram)/d) chosen on a 448/64
  example split by val hidden-state MSE, then refit on all 512.
- `ridge_last`, `ridge_both` (75% + last), `ridge64` (rank-64 truncation of
  ridge75), `ridge_quarter` (random 25% of rows): secondary arms, same
  collected states.
- `lora`: gradient baseline, manual LoRA r=16/alpha=32 on
  q/k/v/o/gate/up/down, CE on answer+eos, question-only prompts, 2 epochs,
  batch 8, lr 2e-4 cosine, bf16, gradient checkpointing (generous to LoRA
  on memory). Same 512 examples.

Model: Qwen/Qwen3.5-9B NF4 (weight-update-class default; shrink experiment,
never model). Stack deviation (disclosed, evidence-based, as 2026-12-30/31):
transformers==5.20.2 + manual LoRA instead of transformers<5.0 + peft —
transformers<5 cannot load model_type qwen3_5. `pip uninstall -y torchao`
after installs regardless.

Metrics (held-out): answer-token NLL (full vocab), restricted accuracy over
the 16 colors, approx KL(teacher||student) at answer position (teacher
top-128 + residual bucket), per-arm peak GPU memory (total + incremental
above arm-start allocation) and fit wall time. Ridge fit time = teacher+
student collection forwards + alpha sweep + closed-form solves (coverage
eigendecomposition excluded, reported separately). LoRA fit time = training
loop. Shared eval time excluded from both. Spectral coverage at layer 75%:
effective rank (exp of eigenvalue entropy) + top-64 variance fraction, full
vs quarter rows.

## Criteria (fixed before the Colab run)

- C1 recovery: ridge75 held NLL recovery fraction
  (base-teacher gap closed) >= 0.50 AND acc >= base acc + 0.25.
- C2 vs gradient baseline: ridge75 NLL <= lora NLL + 0.5 OR
  ridge75 acc >= lora acc - 0.15.
- C3 memory: ridge incremental peak <= 0.50 x LoRA incremental peak AND
  ridge total peak < LoRA total peak. (Paper: up to 63% peak cut; total-peak
  ratio reported but not gated, base weights dilute it.)
- C4 speed: ridge fit wall time <= 0.50 x LoRA fit wall time.
- C5 spectral/token-count (secondary): ridge_quarter retains >= 70% of
  ridge75's NLL recovery fraction on 25% of rows; coverage ratio reported.
- Task validity: teacher acc >= 0.80 and base acc <= 0.30, else
  INCONCLUSIVE (task broken, mechanism untested).

## Verdict mapping

- SUPPORTED: C1-C4 all pass.
- PARTIAL: C1 passes but any of C2-C4 fails; or recovery fraction in
  [0.25, 0.50) with C3+C4 passing.
- NEGATIVE: recovery fraction < 0.25 and acc gain < 0.10 with a valid task.
- INCONCLUSIVE: task-validity gate fails.
- BLOCKED: infra (capacity/OOM/reclaim) after the one automatic fallback:
  Qwen/Qwen3.5-4B + shrink fixes, same run; second block stops with resume
  state. A driver bug fix + rerun does not consume the fallback.

## Honest limits (stated up front)

Single synthetic internalization task, one model, one seed; full-rank d x d
ridge at 1-2 layers (paper: layer-wise branches, low-rank variants); LoRA is
CE-trained on gold answers, not soft-label distillation; memory increments
depend on batch/seq choices (stated); no benchmark suite, no drafter test.
