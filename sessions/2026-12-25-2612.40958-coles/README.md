# CoLES — Continual Learning Evaluation Suite (arXiv:2612.40958)

- Article: https://arxiv.org/abs/2612.40958
- Track: Training — Colab T4. AGENT 2 / TUNE 5.
- Why picked: forgetting/plasticity under sequential post-training is
  directly relevant to the daily fine-tune harnesses, where tasks are
  added sequentially to a shared adapter.
- Preregistration: `PREREG.md` (written before launch; verdict cap
  SUPPORTED — full-FT arm infeasible for 9B on T4, plasticity metric
  claim (iv) not tested).

## What was built

Colab T4 live test (`colab_coles.py`), account kyu008008 by rotation
(state file verified `2026-12-25 kyu008008`).
Attempt 1: Qwen/Qwen3.5-9B NF4, batch 16 — OOM in first training stage
after base evals banked (outcome DIED, `train-run-attempt1.json`,
`coles_metrics_attempt1_9b.csv`). Automatic fallback (standing rule):
Qwen/Qwen3.5-4B NF4 + batch 8 + eval batch 20, same account, outcome
DONE (session train-1225-0442, driver elapsed 2244s, peak VRAM 8.33GB).
Manual LoRA r=16/alpha=32, targets q/k/v/o/gate/up_proj (96 wrappers),
bf16, lr 2e-4, loss on completion only, transformers==5.20.2 (proven
pin for Qwen3.5 in 2026-12-20..24 sessions), torchao uninstalled.

Three synthetic tasks, distinct output formats, 450 train / 80 held-out
each, exact-match greedy + content-contains lenient score:
T1 CALC (a+b, digits reversed), T2 CLASSIFY (suffix -> [LABEL]),
T3 EXTRACT (record -> <CODE: XX##>).
Arms, same adapter init and total examples: sequential shared LoRA
T1->T2->T3 (2 epochs/task, eval all after each stage) vs joint LoRA on
shuffled union (2 epochs); format-neutral Question/Answer probe after
sequential T3 and joint.

## Results (exact acc; contains in parentheses)

| stage | T1 | T2 | T3 |
|---|---|---|---|
| base | 0.1625 (0.175) | 0 (0) | 0 (0.9875) |
| seq after T1 | **1.0** | 0 | 0 (0.825) |
| seq after T2 | 0 (0.10) | **1.0** | 0 |
| seq after T3 | 0 (0.175) | 0 (0.7625) | **1.0** |
| seq after T3, neutral probe | 0 (0.0625) | **0.5875** (0.65) | 0 (1.0) |
| joint final | 0.9125 (0.9875) | 1.0 | 1.0 |
| joint, neutral probe | 0.9375 | 0 (0.375) | 0 (0.95) |

- Forgetting: T1 1.0->0 and T2 1.0->0 after later stages (mean drop 1.00).
- Joint vs sequential final mean: 0.9708 vs 0.3333 (+0.6375 joint) at
  equal budget — shared-LoRA sequential training is catastrophic here,
  opposite of the paper's sequential-full-FT result (claim ii, untested).
- Format hijacking, textbook samples: after T2, T1 prompts get bracketed
  answers (`[71]`); after T3, T1 gets `<RESULT: 77>` and T2 gets
  `<TOOL: GRU>` — correct label content in 76.25% of T2 generations
  despite 0 exact. Neutral probe recovers T2 to 0.5875 exact (recovery
  +0.5875 on T2, +0.2938 mean over T1/T2; T1 content itself is lost,
  contains only 0.175 native / 0.0625 neutral).

## VERDICT: SUPPORTED

Preregistered SUPPORTED required mean T1/T2 forgetting >= 0.10 (actual
1.00) AND (joint >= sequential OR format recovery >= 0.10): both legs
pass by wide margins. Shared-LoRA sequential forgetting and format
hijacking masking retained capability (T2) reproduce directionally at
bounded scale. Not VERIFIED: no full-FT comparison (claims i/ii), no
plasticity metric (iv), fallback 4B model not the 9B default.

## Honest limits

Synthetic format-distinct tasks engineered so format is a strong cue —
forgetting magnitude (total) is surely larger than CoLES's realistic
tasks; single seed/order (T1->T2->T3 only); tasks saturate at 1.0 after
their stage, so backward transfer cannot be measured above ceiling;
neutral probe is itself a format the adapter was never trained on
(joint arm scores 0 exact on neutral T2/T3 while containing the answer
37.5%/95% — format specificity cuts both ways); 9B attempt OOMed at
batch 16 without gradient checkpointing, so the verdict rests on the
4B fallback. Resume state: none needed; a 9B rerun would need batch
<=8 and/or gradient checkpointing.
