# What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers

**Article:** arXiv 2612.02912 — "What Predicts Forgetting in LoRA Fine-Tuning
Across Optimizers" ([arXiv:2612.02912](https://arxiv.org/abs/2612.02912))

**Verdict: INCONCLUSIVE** — the test design could not discriminate the
paper's central claim. The 24-step micro-run induced no measurable
forgetting (see below), and only 1 of 3 optimizer families produced completed
arms, so the cross-optimizer predictor ranking never ran. This is a verdict
about this test, not a refutation of the paper.

## Why picked

TUNE 5, AGENT 1. The paper asks which property of a fine-tuning update
determines how much a model forgets — and answers that the K-FAC
Fisher-weighted update size tr(ΔWᵀ G ΔW Σ) on general text predicts
held-out-optimizer forgetting (R² 0.55–0.79), while KL divergence and weight
distance do not (R² ≤ 0.11). Directly relevant to the daily fine-tune
harness (`soup-daily-finetune` / `hermes-gi-egtkg-finetune`): every daily
LoRA run is a forgetting event, and a cheap predictor of it would change
which optimizer/LR the harness uses. The causal test (projecting the
principal general-text input subspace out of the update) is a crisp,
cheap-to-run intervention.

## What was built

`colab_forget.py` — self-contained Colab T4 driver (Qwen3.5-9B NF4 QLoRA,
r=16/α=32, bf16, transformers 5.20.2, peft 0.22.0, torchao uninstalled;
batch 2, seq 256, gradient checkpointing, expandable segments). GSM8K SFT,
TRAIN_N=200, 24 steps/arm; forgetting = Δ mean per-token NLL on a fixed
100-passage WikiText-2 test set; predictors per arm: (a) KL(base||tuned) on
32 GSM8K prompts, (b) weight distance ||ΔW||_F, (c) K-FAC tr(ΔWᵀ G ΔW Σ)
estimated **without forming Σ/G** — as E[(gᵀΔWx)²] from forward/backward
hooks on every adapted linear, (d) gradient-free ||ΔW||_Σ² = E||ΔWx||².
Design: 3 optimizers × 2 LRs (AdamW {1e-4, 2e-4}, SGD-mom 0.9 {0.02, 0.05},
Adafactor {5e-4, 1e-3}), 4-step probe gate per arm, leave-one-optimizer-out
isotonic fit + Spearman across arms. Causal test on the AdamW 2e-4 arm:
top-16 principal general-text input directions removed per LoRA matrix
(A ← A(I − VVᵀ)) on 6 sampled layers, plus a random-subspace control.

## Results (Colab T4, session forget-1203d, account ppoppo205, 102.5 min)

Model tier Qwen3.5-9B probed GREEN (3.96 s, no OOM — batch 2/seq 256 +
expandable segments fixed the 2026-12-02 OOM). Baseline: WikiText-2 NLL
2.4529, GSM8K acc 0.14 (7/50).

| arm | steps | mean loss | GSM8K acc | forget ΔNLL | KL | ||ΔW|| | K-FAC | gradfree |
|---|---|---|---|---|---|---|---|---|
| adamw-1e-4 | 24 | 0.5108 | 0.66 (33/50) | −0.0209 | 0.4538 | 1.493 | 2.30e-08 | 4.965 |
| adamw-2e-4 | 24 | 0.4970 | 0.60 (30/50) | −0.0228 | 0.4275 | 2.832 | 5.07e-08 | 14.711 |
| sgd-0.02 / 0.05 | probe only | — | — | — | — | — | — | — |
| adafactor-5e-4 / 1e-3 | 0 | — | — | — | — | — | — | — |

- **No forgetting was induced.** Both AdamW arms slightly *improved*
  general-text NLL (ΔNLL −0.021/−0.023 on 100 passages — a shift within the
  noise of the passage mean). 24 steps over 48 examples is a micro-update;
  the paper's effect needs a real fine-tune.
- **Predictor pipeline works.** All four predictors vary monotonically with
  LR in the expected direction (bigger update → bigger K-FAC/gradfree/
  ||ΔW||, slightly lower KL). The hook-based K-FAC estimator is validated as
  a mechanism — but with forgetting ≈ 0 for both arms, no ranking is
  possible: Spearman undefined (n=2), LOO empty.
- **SGD arms never ran.** The 4-step probe gate skipped them: probe losses
  0.86 → 0.43 → 0.97 → 1.02 (0.02) and 0.86 → 0.39 → 0.90 → 0.92 (0.05) —
  unstable at these LRs on batch 2, not converged. A 4-step probe cannot
  judge SGD.
- **Adafactor arms crashed at construction:**
  `TypeError: Adafactor.__init__() got an unexpected keyword argument
  'relative_step'` — this torch build's Adafactor rejects the kwarg.
- **Causal test half-ran.** Principal projection (top-16, 19 targets):
  acc 0.60 (unchanged), ΔNLL −0.0221 (vs source −0.0228), KL 0.4225 (vs
  0.4275) — all unchanged, as expected when there is no forgetting to
  remove; uninformative, not a refutation. The random-subspace control
  crashed on a CPU/CUDA device mismatch (`torch.randn` with a CPU generator
  produced a CPU basis while A lives on CUDA), so `causal.results` was never
  written to results.json — the principal numbers survive only in
  `forget_metrics.csv` and the run log. The projection also covered only 19
  of the intended 42 layer-targets (name-matching shortfall, not diagnosed
  from the returned logs).
- **Recording gap:** per-target predictor breakdowns were filtered out of
  `forget_results.json` (model-level totals survive); `forget_metrics.csv`
  has all 92 rows (steps + evals + causal-principal).

## Honest limits

- The central claim (K-FAC transfers across optimizers, KL/weight-distance
  do not) is **untested**, not refuted: n=2 arms, one optimizer family, zero
  forgetting signal.
- GSM8K eval is 50 greedy samples; forgetting is 100 WikiText-2 passages.
- The causal restore re-trains the source arm from the same seed — exact
  reproduction holds only up to bf16/cuDNN nondeterminism.
- Step time ~14.5 s (gradient checkpointing + NF4 backward) makes long runs
  expensive: ~300 steps/arm ≈ 72 min/arm.

## Resume state (for a future rerun, not attempted today)

Fixes needed in `colab_forget.py`: (1) Adafactor via version-tolerant
construction (no `relative_step`/`scale_parameter` kwargs); (2) move the
random-subspace basis to CUDA (`.to(A.device)`); (3) SGD probe gate: longer
probe (≥12 steps) or no-skip, with lower SGD LRs (0.005/0.01); (4) keep
`predictors_per_target` in results.json; (5) diagnose the 19-vs-42 causal
target shortfall. Design change needed: induce real forgetting — full GSM8K
epochs (TRAIN_N ≥ 1000, 2–3 epochs, ~300–500 steps/arm) and a larger
general-text set so a ΔNLL of ~0.02 is resolvable; with ~14.5 s/step, use
3 optimizers × 1 LR or split across sessions. Account for the next run:
rotation file says 2026-12-03 ppoppo205, so 2026-12-04 picks cyc236es.
Session `forget-1203d` torn down by the wrapper on DONE (no --keep).

## Run history today

- Attempt 1 (forget-1203): DIED — datasets≥4.x rejects bare
  `load_dataset("wikitext", ...)`; fixed with `Salesforce/wikitext` + S3
  fallback. Attempt 2 (forget-1203b): DIED — `probe_tier()` called with 1
  arg, takes 2; fixed. Attempt 3 (forget-1203c): PROVISION_FAILED
  `auth-expired`; manual `colab.py token refresh` fixed it (new expiry
  05:53 UTC). Attempt 4 (forget-1203d): launched with `--account cyc236ha`
  but the wrapper's train-run.json records ppoppo205 (shared CLI state
  switched by another agent mid-task); local monitor SIGTERM'd at ~56 min
  (VM runtime restart), driver survived detached (PID 432), re-attached via
  `train --watch-only --pid 432` (note: --driver is still required in
  watch-only mode); DONE in 102.5 min driver time.
