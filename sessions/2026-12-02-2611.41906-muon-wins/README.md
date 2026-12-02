# When and Why Muon Wins — arXiv 2611.41906

- **Article:** https://arxiv.org/abs/2611.41906 — "When and Why Muon Wins: A Complexity-Theoretic Separation from SGD"
- **Date:** 2026-12-02 · **Track:** training (Colab T4) · **AGENT 1, TUNE 5**
- **Verdict: INCONCLUSIVE** — the separation claim could not be fairly discriminated (see "Why inconclusive"). This is **not** a refutation of the paper. Two subsidiary findings are solid and reported below: (1) the paper's mechanism premise — LLM gradient noise is spectrally concentrated — measured **confirmed**; (2) Muon-on-LoRA vs AdamW is a clear practical **negative** for the daily LoRA harness.

## Why picked + repo fit

Optimizer choice for the daily 8B NF4-QLoRA harness (`soup-daily-finetune` /
`hermes-gi-egtkg-finetune`): if Muon really beats SGD-family optimizers by
Θ(m)–Θ(m²) on LLM layers, swapping the harness's AdamW for Muon on the LoRA
matrices would be a free win. The paper's mechanism (spectral concentration
χ of gradient noise) is directly measurable on the harness, so the test was
designed to check both the premise (measure χ) and the consequence (Muon vs
baseline at equal steps).

## What was built

- `colab_muon.py` — attempt 1 driver (Qwen3.5-9B). Arm A: synthetic quadratic
  with controlled noise spectrum (isotropic χ=1, top-4 χ≈12.1, rank-1 χ≈56.6;
  W ∈ R⁶⁴ˣ¹²⁸, m=64, σ=0.02, 1000 steps, 2 seeds, Muon vs SGD vs SGDM with
  per-method LR grids). Arm B: Qwen3.5-9B NF4 QLoRA SFT on GSM8K (200 train,
  batch 4, seq 512) + per-example-gradient χ measurement.
- `colab_muon_fb.py` — attempt 2 driver (fallback, Qwen3-8B, Arm B only).
- `muon_metrics.csv` / `muon_fb_metrics.csv`, `results.json` (combined),
  `muon_fb_results.json`, `train-run.json` / `train-run-fb.json`.

Muon implementation: standard Keller–Jordan form — momentum 0.95 + Nesterov,
5-step Newton–Schulz quintic (3.4445, −4.7750, 2.0315) in bf16, scaled by
√max(1, rows/cols). Verified numerically before launch: the 5-step NS does
**not** converge to exact orthogonality — singular values land in a ~[0.68,
1.13] band and oscillate there. That is production Muon behaviour, used as-is;
the arms test Muon-as-practiced, not the exact matrix-sign oracle of the theory.

## Results

### Arm A — synthetic separation test (attempt 1, complete)

Best LR per optimizer, mean final loss over 2 seeds at 1000 steps (target 0.5):

| regime | χ | SGD | SGDM | Muon | Muon speedup vs SGD |
|---|---|---|---|---|---|
| isotropic | 1.0 | **0.0417** (lr 0.05, 44 steps to target) | 0.4127 | 0.2826 (110 steps) | 0.15× |
| top-4 | 12.1 | **0.0030** (lr 0.05, 44 steps) | 0.0300 | 0.0338 (104 steps) | 0.09× |
| rank-1 | 56.6 | **0.0006** (lr 0.05, 43 steps) | 0.0068 | 0.0091 (104 steps) | 0.07× |

Muon loses in every regime, and the gap *widens* with χ — the opposite of the
paper's prediction. But this does **not** test the paper's claim, for three
reasons (diagnosed, not hand-waved):
1. **Wrong geometry.** The paper's deterministic Θ(m) separation comes from
   operator-norm smoothness vs Euclidean geometry. My quadratic has H = I, so
   there is no geometry mismatch for SGD to suffer from.
2. **Wrong noise scaling.** I fixed the *largest* noise eigenvalue (λ_max = 1)
   across regimes instead of the trace, so concentrated noise carried *less*
   total power (tr Σ: isotropic 8192σ² vs rank-1 136σ²). SGD's noise floor
   (∝ tr Σ) therefore *shrinks* with concentration — the opposite of the
   paper's fixed-trace χ story. And the loss is Frobenius, while the paper's
   stationarity is nuclear-norm, where χ actually bites.
3. **Wrong regime.** σ = 0.02 is so small that SGD reaches the 0.5 target
   during deterministic convergence (~44 steps, χ-independent) and its noise
   floor sits far below Muon's fixed-step-size floor. Muon's step norm is
   lr·√m ≈ 0.16/step at its best lr (0.02, the grid's lower edge), so it
   cannot converge below ~0.01–0.28 and needs ~104 steps just to traverse the
   ~9-unit distance to the optimum. The experiment never enters the
   noise-dominated regime where the paper's separation lives.

### Arm B — LM arm, Muon vs AdamW on LoRA SFT

Attempt 1 (Qwen3.5-9B, NF4, probe 2.5 s GREEN): **DIED** — hard CUDA OOM in
the B-adamw backward, step 5/24 (1.43 GiB logits allocation, 1.21 GiB free;
allocator had warned repeatedly). Banked before death: baseline eval 0.140
(7/50), all 6 LR probes, χ(LoRA B q_proj L27) = 2.14 (m=16, top eig 27%).

Attempt 2 (automatic fallback, Qwen3-8B, batch 2, seq 256,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`): **DONE** in 52.7 min,
no OOM. Qwen3-8B probe 2.2 s GREEN.

| | baseline (fresh adapter) | AdamW lr 5e-4 | Muon lr 0.005 |
|---|---|---|---|
| mean train loss (24 steps, batch 2) | — | **0.5281** | 0.6066 |
| held-out GSM8K acc (50 prompts, greedy) | 0.500 (25/50) | **0.520 (26/50)** | 0.220 (11/50) |

Muon is clearly worse: higher train loss *and* accuracy collapses to 0.22,
below the untrained baseline. LR probes (4 steps each, same data): AdamW
1e-4 → 0.933, 2e-4 → 0.859, 5e-4 → 0.792; Muon 0.005 → 0.813,
0.02 → 0.925, 0.05 → 6.579 (diverged: loss 13.9, grad norm 307).
Muon 0.02 on Qwen3.5-9B also diverged (loss 0.75→ rising, grad norm 10.7).

Why Muon struggles on LoRA specifically: the standard √max(1, rows/cols)
scaling gives the (4096×16) B matrices a ×16 step multiplier and the
(16×4096) A matrices ×1, so the two factors move at wildly different
effective rates, and nominal lr ≥ 0.02 explodes. Muon was designed for
full-parameter matrices with balanced aspect ratios, not LoRA's 256:1 ones.
Note the paper claims Muon vs **SGD/SGDM**, not vs AdamW — AdamW is a
stronger baseline, and this arm used LoRA SFT (24 steps), not full
pretraining, so the loss does not test the paper's claim either.

### χ — gradient-noise spectral concentration (mechanism premise)

Per-example gradients (K=16), χ = m·Σλ²/(Σλ)² from the Gram spectrum:

| model | layer (LoRA B q_proj, m=16) | χ | top eig share | eff. rank |
|---|---|---|---|---|
| Qwen3.5-9B | L27 | 2.14 | 0.27 | 7.5 |
| Qwen3-8B | L0 | 4.96 | 0.48 | 3.2 |
| Qwen3-8B | L9 | 4.24 | 0.47 | 3.8 |
| Qwen3-8B | L18 | 4.91 | 0.52 | 3.3 |
| Qwen3-8B | L27 | 2.62 | 0.32 | 6.1 |

Median χ ≈ 4.6/16 on Qwen3-8B, top eigenvalue ≈ half the noise variance,
effective rank ≈ 3–4 of 15. **The paper's premise holds directionally: LLM
layer gradient noise is spectrally concentrated, not isotropic.** The
predicted consequence (Muon wins) did not materialize in either arm, for the
reasons above. Caveats: K=16 caps the observable rank at 15; χ is measured
on LoRA-B gradients (a projection of base gradients), not the base weights —
the base-layer χ could not be measured because NF4-quantized weights reject
`requires_grad_` (`RuntimeError: only Tensors of floating point dtype can
require gradients`). On Qwen3.5-9B only L27 yielded a χ target: its hybrid
architecture uses DeltaNet layers without q_proj at L0/L9/L18 (discovery
fixed in the fallback driver).

### Incidental model note

Qwen3-8B base scores 0.500 few-shot GSM8K with the plain "Q:/A:" prompt vs
Qwen3.5-9B's 0.140 — same prompt, same 50 prompts. Qwen3-8B is the stronger
few-shot math base; the 24-step SFT headroom on it is correspondingly small
(AdamW +1/50).

## Verdict: INCONCLUSIVE

The paper's separation claim (Muon beats SGD/SGDM by Θ(m)–Θ(m²)) was not
fairly discriminated: Arm A's geometry never entered the paper's regime, and
Arm B compared Muon against AdamW on LoRA SFT rather than SGD on full
training. What *was* established: (a) LLM gradient noise is genuinely
spectrally concentrated (χ ≈ 4–5/16, top eig ~50%); (b) naive Muon on LoRA
loses to AdamW and can actively harm accuracy (0.22 vs 0.52) — **do not adopt
Muon for the daily NF4-QLoRA harness on this evidence**; a LoRA-aware Muon
variant (per-factor LR, or Muon on full matrices only) would need its own
test. A fair test of the paper would need its exact hard instance (operator-
norm geometry, fixed-trace noise, nuclear-norm target) or a full pretraining
run vs SGDM — both out of this run's budget; no resume state is carried
beyond the staged drivers and the numbers above.

## Run record

- Attempt 1: account kyu008008 (rotation: 2026-12-01 cyc236es → 2026-12-02
  kyu008008), session `muon-1202`, endpoint gpu-t4-s-ass1a0-1sf0mrkxyie1p,
  outcome **DIED** (CUDA OOM, B-adamw step 5/24). ~35 min wall.
- Attempt 2 (automatic fallback, same account, no re-rotation): session
  `muon-1202-fb`, endpoint gpu-t4-s-usw4a2-2hh18a1jojozu, outcome **DONE**,
  52.7 min driver time. The local monitor wrapper died in a VM runtime
  restart mid-run; the driver survived detached (PID 313) and monitoring was
  re-attached with `train --watch-only --pid 313`, which reported DONE and
  downloaded all three result files. Both sessions stopped afterwards; no
  active sessions remain.
- Rotation file left at `2026-12-02 kyu008008` (fallback did not rotate, so
  2026-12-03 correctly picks kyu009009).
- Seeds: data 20261130, train 20261202; GSM8K train 200 / test 50 (seed 777).
  Qwen3.5-9B arm used batch 4 / seq 512; Qwen3-8B arm batch 2 / seq 256.

## Files

- `colab_muon.py` — attempt 1 driver (Qwen3.5-9B, Arms A+B)
- `colab_muon_fb.py` — attempt 2 fallback driver (Qwen3-8B, Arm B only)
- `muon_metrics.csv` — attempt 1 metrics (synthetic grid, χ, probes, partial arm)
- `muon_fb_metrics.csv`, `muon_fb_results.json` — attempt 2 metrics/results
- `results.json` — combined machine-readable summary (both attempts)
- `train-run.json`, `train-run-fb.json` — wrapper outcomes (DIED / DONE)
