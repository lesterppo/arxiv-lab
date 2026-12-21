# LCPO: Towards Addressing Reward Degeneration in Direct Preference Optimization

- Article: https://arxiv.org/abs/2612.30352
- Track: training (Colab T4, account kyu009009 — daily rotation;
  next cyc236ha). AGENT 2 / TUNE 5.
- Why picked: DPO-style preference tuning is the natural next step
  for the daily-LoRA harnesses (soup-daily-finetune /
  hermes-gi-egtkg-finetune), and reward degeneration is its known
  failure mode; LCPO's fix is one hinge term with paper defaults
  (beta=0.1, gamma=0.2, lambda=1), directly testable in one T4
  session against vanilla DPO.
- Model: Qwen/Qwen3-8B NF4 QLoRA (manual LoRA r=16 alpha=32, A
  frozen / B trains — disclosed simplification as in recent
  sessions). Qwen3.5-9B was attempted first (see run history).
- Verdict: **PARTIAL** (preregistered criteria in `colab_lcpo.py`).

## Setup

128 synthetic arithmetic preference pairs (chosen = correct
templated answer, rejected = same template, wrong sum), 64 held-out
pairs. Arms, identical init/data order, 30 steps x batch 8 pairs,
AdamW lr 8e-4 (deliberate overtraining to reach the degeneration
regime): `dpo`, `lcpo` (gamma=0.2), `lcpo_g0` (gamma=0 zero-anchor,
secondary). Held-pair implicit rewards r = beta*log(pi/pi_ref),
margin u = r_w - r_l, level v = (r_w + r_l)/2 at steps 0/10/20/30.

Run history (all 2026-12-21, kyu009009): attempt 1 Qwen3.5-9B at
80 steps/arm measured ~17 s/step, projecting past the monitor
budget (its DPO arm already showed level -6.40 / margin 10.24 at
step 20) — stopped and shrunk to 30 steps/arm. Attempt 2 OOMed on
step 1 with gradient checkpointing off (BLOCKED). Attempt 3 =
standing automatic fallback: Qwen3-8B, checkpointing restored;
session RECLAIMED during `lcpo_g0` steps 20-30, result files not
downloaded — `lcpo_results.json`/`lcpo_metrics.csv` reconstructed
from the driver's EVAL log lines. Both verdict-bearing arms
(dpo, lcpo) completed step 30.

## Results (held pairs)

| arm | step | r_w | r_l | margin | level | pair acc |
|---|---|---|---|---|---|---|
| dpo | 10 | -3.79 | -18.26 | 14.47 | -11.03 | 1.0 |
| dpo | 20 | -4.05 | -19.78 | 15.73 | -11.92 | 1.0 |
| dpo | 30 | -0.57 | -18.37 | 17.80 | -9.47 | 1.0 |
| lcpo | 10 | +1.53 | -10.16 | 11.69 | -4.31 | 1.0 |
| lcpo | 20 | +1.34 | -11.45 | 12.79 | -5.06 | 1.0 |
| lcpo | 30 | +1.33 | -12.60 | 13.93 | -5.64 | 1.0 |
| lcpo_g0 | 20 | +1.03 | -12.77 | 13.80 | -5.87 | 1.0 |

- Degeneration induced decisively in DPO: margin gain 17.80,
  level drop 9.47, chosen reward itself negative (-0.57) despite
  perfect pair accuracy — the paper's pathology, reproduced.
- LCPO arrested most of it: level -5.64 vs DPO -9.47
  (**+3.83 higher**), chosen reward stayed positive (+1.33),
  pair accuracy identical (1.0).
- But LCPO margin 13.93 is **78.2% of DPO's 17.80**, just under
  the preregistered 80% SUPPORTED bar — hence PARTIAL, not
  SUPPORTED. The gamma=0 zero-anchor arm tracked LCPO closely to
  step 20 (level -5.87, margin 13.80 vs LCPO -5.06 / 12.79 at the
  same step), so this proxy does not separate relational from
  absolute anchoring.

## Honest limits

- Synthetic templated pairs, deliberate overtraining (lr 8e-4,
  30 steps over 128 pairs), LoRA-only: degeneration here is far
  more extreme than the paper's UltraFeedback/TL;DR full
  fine-tuning, and pair accuracy saturates at 1.0 in every arm,
  so downstream-quality differences (the paper's win-rate claim)
  are untested.
- Single seed; margin ratio 78.2% vs an 80% bar is within
  plausible seed noise — a second seed or a gamma/lambda sweep
  is the obvious follow-up, not a regrade of this run.
- `lcpo_g0` final step missing (reclamation); secondary arm only.
