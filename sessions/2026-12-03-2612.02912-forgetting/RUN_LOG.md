# RUN_LOG — 2026-12-03-2612.02912-forgetting

## Attempts

1. **forget-1203** (cyc236ha): DIED ~2.4 min. `load_dataset("wikitext",
   "wikitext-2-raw-v1")` → `HfUriError` (datasets≥4.x rejects bare repo id).
   Fix: `load_wikitext()` — try `Salesforce/wikitext`, fall back to the
   upstream S3 zip. No training.
2. **forget-1203b** (cyc236ha): DIED. `probe_tier()` called with 1 arg, takes
   2 (`tok_p`). Both tiers failed at probe; TRAIN_DONE printed; no training.
   Fix: `probe_tier(m_try, t_try)`.
3. **forget-1203c** (cyc236ha): PROVISION_FAILED `auth-expired` at create.
   Token file still had ~59 min of life (expiry 05:51 UTC) — the wrapper's
   pre-flight refresh misjudged/failed. Manual `colab.py token refresh`
   worked at once (new expiry 05:53 UTC). Lesson: on auth-expired, run
   `token refresh` and relaunch immediately.
4. **forget-1203d**: launched with `--account cyc236ha`; wrapper's
   train-run.json records account **ppoppo205** (shared CLI state switched
   by another agent mid-task — known hazard). Local monitor SIGTERM'd at
   ~56 min (VM runtime restart); driver survived detached (PID 432);
   re-attached via `train --watch-only --pid 432` (+ `--driver`, still
   required in watch-only mode). DONE, driver time 102.5 min.

## Driver bugs found live (all in colab_forget.py as run)

- `torch.optim.Adafactor(..., relative_step=False, scale_parameter=False)` →
  `TypeError: unexpected keyword argument 'relative_step'` on this torch
  build. Both Adafactor arms died at construction.
- Causal random-subspace branch: `torch.randn(..., generator=g)` with a CPU
  generator → CPU basis; `A @ V` with A on CUDA → `RuntimeError: Expected
  all tensors to be on the same device`. Principal branch worked (V from
  SVD of CUDA X). Crash aborted the causal block before `causal.results`
  was written; principal numbers survive in forget_metrics.csv only.
- Causal target shortfall: 19 targets collected vs 42 intended (6 layers ×
  7). Name-matching cause not diagnosed from returned logs (remote log lost
  with the VM).
- Recording gap: `predictors_per_target` filtered out of forget_results.json
  (model-level K-FAC/gradfree totals survive).
- Probe gate too aggressive for SGD: 4 steps at lr 0.02/0.05 gave losses
  0.86→0.43→0.97→1.02 / 0.86→0.39→0.90→0.92 — unstable, skipped. A 4-step
  probe cannot judge SGD.

## Numbers (from forget_results.json + forget_metrics.csv)

- Model: Qwen/Qwen3.5-9B, NF4 QLoRA r=16/α=32, probe 3.96 s, no OOM.
- Baseline: WikiText-2 NLL 2.4529 (100 passages), GSM8K 0.14 (7/50).
- adamw-1e-4: 24 steps, loss 0.5108, GSM8K 0.66, ΔNLL −0.0209, KL 0.4538,
  ||ΔW|| 1.493, K-FAC 2.30e-08, gradfree 4.965.
- adamw-2e-4: 24 steps, loss 0.4970, GSM8K 0.60, ΔNLL −0.0228, KL 0.4275,
  ||ΔW|| 2.832, K-FAC 5.07e-08, gradfree 14.711.
- Causal principal (top-16, 19 targets): GSM8K 0.60, ΔNLL −0.0221,
  KL 0.4225 — all unchanged vs source arm.
- Step time ~14.5 s (gradient checkpointing + NF4 backward).

## Verdict rationale

INCONCLUSIVE, not PARTIAL: the phenomenon itself (forgetting) never
appeared at this scale, so the predictor ranking — the paper's claim — could
not be discriminated. Two arms, one optimizer family, forgetting ≈ 0 ±
noise. The measurement pipeline (all four predictors, K-FAC hook estimator,
forgetting NLL, causal projection) is proven to run and varies sensibly with
LR; it needs a real fine-tune (full GSM8K epochs) to say anything about the
paper.
