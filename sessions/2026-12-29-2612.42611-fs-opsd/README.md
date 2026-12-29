# FS-OPSD — arXiv:2612.42611 (training track, 2026-12-29)

Paper: [When to Use the Solution: Preserving Exploration in On-Policy
Self-Distillation for Reasoning Models](https://arxiv.org/abs/2612.42611)
(TUNE 4). Why picked: on-policy self-distillation with an uncertainty-gated
supervision source is directly adaptable to a daily QLoRA harness, and its
fork/lock mechanism claim is measurable per-token on a single T4.

**Track: training** (Colab T4 via `colab.py train`, account **cyc236es** —
rotation verified: 2026-12-28 ppoppo205 → 2026-12-29 cyc236es; rotation file
updated by the wrapper). Design and criteria preregistered in `PREREG.md`
before any run: synthetic multi-step arithmetic word problems with known
solutions; student trajectories (temp 0.8) from the frozen base; privileged
(solution-conditioned) vs unprivileged self-teacher per-token top-32 targets;
fork = student entropy > 1.0 nat; arms base / uniform OPSD / FS-OPSD source
selection (unprivileged at forks, privileged at locks), NF4 QLoRA r=16/alpha=32.

## What ran (two attempts, both banked incrementally)

### Attempt 1 — Qwen/Qwen3-8B, 192 train / 120 held (STOPPED_BY_DRIVER)

- Base held-out (greedy, n=120): accuracy **0.5917**, parse 0.6417,
  mean token entropy **0.1315**, mean length 87.2.
- Student trajectories: 87/192 correct at temp 0.8.
- Fork/lock analysis (17,133 trajectory tokens): fork fraction 0.0437
  (749 tokens); teacher-vs-student leading-candidate **flip rate 0.470 at
  forks vs 0.0516 at locks** (diff **+0.418**).
- Uniform-arm training did not finish epoch 0 (48 steps) in >23 min
  (gradient checkpointing + NF4 at 14.7 GB, allocator OOM-retry warnings
  during the distribution pass). Driver stopped the session; teardown
  verified (no active sessions). A monitor restart mid-run was recovered via
  `train --watch-only` re-attach (pid from train-run.json).

### Attempt 2 — automatic fallback Qwen/Qwen3-4B, 128 train / 100 held (DIED)

Smaller proven model + shrink/speed fixes (NO_GC=1, BATCH_TRAIN=8,
MAX_NEW=80), same account, isolated registry.

- Base held-out (greedy, n=100): accuracy **0.22**, parse 0.32,
  mean entropy **0.2421**, mean length 76.2.
- Student trajectories: 38/128 correct.
- Fork/lock analysis (9,886 tokens): fork fraction 0.0661 (653 tokens);
  **flip rate 0.4931 at forks vs 0.0602 at locks** (diff **+0.433**).
- CUDA OOM in the uniform-arm training forward (batch 8 without gradient
  checkpointing: 14.50 GiB in use). `train` outcome DIED, metrics/analysis/
  results downloaded, session torn down (verified: no active sessions).
  Second block → stop, per standing rule; no further automatic attempt.

## Criteria vs measured

- **C1 mechanism (flip diff ≥ 0.10): PASS on both models** (+0.418 on 8B,
  +0.433 on 4B). Solution conditioning flips the leading candidate at
  ~47–49% of high-entropy fork tokens but only ~5–6% of lock tokens —
  the paper's central diagnostic reproduced directionally and strongly.
- C2 (uniform entropy < base), C3 (FS acc ≥ uniform), C4 (FS entropy >
  uniform), C5 (FS acc ≥ base − 0.02), loss-decrease: **not measured** —
  no trained arm completed in either attempt.

## VERDICT: PARTIAL

The fork/lock mechanism claim is supported by two independent model sizes,
but the training comparison (uniform vs FS-OPSD accuracy/entropy) never
completed: attempt 1 was time-blocked in training, the one automatic
fallback OOM'd in training. Note also the preregistered fork-fraction guard
(< 0.05 ⇒ INCONCLUSIVE for the *training* comparison) fired on the 8B
attempt (0.0437) — at that fork rate the FS and uniform arms differ on only
~4% of tokens, so even a completed 8B run would have had weak discrimination;
the 4B fork fraction (0.0661) clears the guard.

## Honest limits

Synthetic arithmetic ≠ paper's math benchmarks; base models with plain
few-shot (non-thinking) format ≠ paper's thinking models (parse rates
0.32–0.64 show format is a large part of the base error); 1 trajectory per
problem; top-32 target approximation; source selection only, no target
reshaping; greedy accuracy + entropy proxy, not avg@16. No trained-arm
numbers are claimed.

## Resume state

Rerun `colab_fsopsd.py` on a fresh T4 with
`MODEL=Qwen/Qwen3-4B N_TRAIN=128 N_HELD=100 EPOCHS=2 BATCH_TRAIN=2 MAX_NEW=64`
(gradient checkpointing ON, NO_GC unset); chunk the gathered-token
log_softmax if OOM recurs. Base/analysis numbers reproduce from fixed seeds.
Files: `PREREG.md`, `colab_fsopsd.py`, `results.json` (both attempts),
`fsopsd_metrics.csv` / `fsopsd_analysis.csv` / `fsopsd_results.json`
(fallback attempt, downloaded), `fsopsd_*_attempt1_partial.*`,
`train-run.json` (fallback, DIED), `train-run-attempt1.json`.
