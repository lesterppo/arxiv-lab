# PREREG — FS-OPSD (arXiv:2612.42611), training track, 2026-12-29

Paper: "When to Use the Solution: Preserving Exploration in On-Policy
Self-Distillation for Reasoning Models". TUNE 4. Claims under test (from
abstract): (i) solution conditioning frequently changes the unprivileged
self-teacher's leading candidate at high-entropy fork states, while the
leading candidate is usually preserved at low-entropy lock states;
(ii) uniformly applying solution-conditioned (privileged) supervision can
degrade performance / inhibit exploration; (iii) Fork-Sensitive OPSD —
unprivileged self-teacher at forks, privileged self-teacher at locks
(source selection) — beats vanilla (uniform) OPSD and preserves exploration.

## Bounded design (fixed before the run)

- Model: `Qwen/Qwen3-8B` (base), NF4 QLoRA r=16/alpha=32, bf16,
  transformers<5.0, all 7 linear targets, lr 1e-4, 2 epochs, batch 4.
  (Qwen3.5-9B load died 2026-12-28 under transformers<5; Qwen3 class proven.)
- Data: synthetic multi-step arithmetic word problems with known step-by-step
  solutions and integer answers, generated in-driver with fixed seeds.
  192 train / 120 held-out, disjoint. Few-shot plain-text prompt ending
  "Solution:", parse `Answer: <int>`.
- Student trajectories: base model (adapter disabled), temp 0.8, 1 sample per
  train problem, max 96 new tokens.
- Teachers (both frozen base, adapter disabled), per-token distributions on
  the student trajectory: privileged = same prompt plus "Known correct
  solution: ..." before "Solution:"; unprivileged = student prompt itself.
  Targets stored as top-32 renormalized distributions; loss = cross-entropy
  to target distribution over trajectory tokens.
- Fork definition (fixed): student base entropy > 1.0 nat at that token;
  lock otherwise.
- Arms: (0) base eval; (1) uniform OPSD — privileged target at every token;
  (2) FS-OPSD source selection — unprivileged target at fork tokens,
  privileged at lock tokens. Same trajectories, same step count/order, LoRA
  reset to identical init between arms, fresh optimizer.
- Eval per arm: held-out n=120, greedy, max 96 tokens; exact-answer accuracy,
  parse rate, mean per-token entropy of generated tokens (exploration proxy),
  mean length. Analysis: teacher-vs-student leading-candidate flip rate at
  fork vs lock tokens on train trajectories; fork fraction.
- Metrics CSV + results JSON flushed after every phase (base, analysis,
  uniform, FS) so reclamation still banks partial numbers.

## Criteria (fixed)

- C1 (mechanism): flip_rate(fork) − flip_rate(lock) ≥ 0.10.
- C2 (exploration inhibition): mean_entropy(uniform) < mean_entropy(base).
- C3 (FS accuracy): acc(FS) ≥ acc(uniform).
- C4 (FS exploration): mean_entropy(FS) > mean_entropy(uniform).
- C5 (no base regression): acc(FS) ≥ acc(base) − 0.02.
- Train loss must decrease (last-10 mean < first-10 mean) in both arms for
  any SUPPORTED claim.

## Verdict mapping (cap SUPPORTED at this scale)

- SUPPORTED: C1, C3, C4 hold, loss decreases both arms, and (C2 or
  acc(FS) > acc(uniform)).
- NEGATIVE: flip difference < 0 with FS worse than uniform on accuracy and
  entropy, or acc(FS) ≤ acc(uniform) − 0.05 with entropy(FS) ≤ entropy(uniform).
- INCONCLUSIVE: base accuracy ≥ 0.95 (ceiling) or ≤ 0.10 (floor), fork
  fraction < 0.05 or > 0.80, or mixed results that meet neither SUPPORTED
  nor NEGATIVE.
- PARTIAL/BLOCKED: infra failure / reclamation; one automatic fallback
  (Qwen3-4B, shrunk counts) per standing rule, then stop with resume state.

## Honest limits (stated up front)

Synthetic arithmetic ≠ paper's math benchmarks; base model, plain few-shot
(non-thinking) format ≠ paper's thinking models; 1 trajectory/problem,
192 problems, 2 epochs, top-32 target approximation, no target-reshaping
component (source selection only, per today's scope); greedy accuracy +
entropy proxy, not avg@16. Directional evidence only.
