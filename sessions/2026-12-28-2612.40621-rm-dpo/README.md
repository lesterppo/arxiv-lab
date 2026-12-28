# RM-DPO (arXiv:2612.40621) — training track

- Article: https://arxiv.org/abs/2612.40621 (abstract anchors in PREREG.md)
- Track: Training, Colab T4, account ppoppo205 (daily rotation; rotation
  file reads `2026-12-28 ppoppo205`). TUNE 4-5.
- Why picked: schema-risk-scored preference pairs (no gold, no execution)
  are a directly reusable fine-tuning mechanism for soup/hermes; the risk
  scorer is cheap and deterministic. No overlap with today's other lanes.

## Design (preregistered, amendments in PREREG.md)
Synthetic schemas (8-11 tables, distractor names, FK paths), template
join questions; schema-risk scorer (fabricated table/column, wrong-table
column, disconnected join graph, ambiguous unqualified column — schema
alone); candidates = gold + clean variant + minimally edited hallucinated
variants (fabricated column/table, dropped join, wrong-table column),
chosen = random min-risk, rejected = random hallucinated. Honest limit:
chosen is gold or a clean paraphrase of gold by construction — weaker
than the paper's model-sampled, gold-free candidates. Manual DPO
(beta 0.1, adapter-on policy vs adapter-off reference, risk-calibrated
margin; reference retained unlike the paper's reference-free objective).

## Runs
1. Qwen/Qwen3.5-9B NF4 QLoRA: DIED at load — transformers<5.0 does not
   recognize model_type `qwen3_5`.
2. ONE fallback Qwen/Qwen3.5-4B + transformers>=5: loaded; base held
   hallucination 0.025 (ceiling), parse 1.0, margin 17.761, AUC 1.0;
   DPO <40 steps in ~24 min (linear-attention Python fallback kernels),
   projected >2h — stopped by driver.
3. Fallback continued on proven Qwen/Qwen3-4B: base held hallucination
   0.225, in-dist 0.075, parse 1.0, mean risk 1.2, margin 22.039,
   AUC 1.0 (pool 1536); DPO step 40 not reached in ~13 min (gradient
   checkpointing + full-vocab logprob) — stopped, speed-fixed driver
   (NO_GC=1, completion-only logprob slicing).
4. Speed-fixed rerun: base_held reproduced exactly (0.225 / parse 1.0 /
   mean risk 1.2 / margin 22.039), then session RECLAIMED during
   base in-distribution eval, before DPO training. Session stopped/
   torn down (registry retains a stale [?] entry).

## Criteria vs results
- C1 risk AUC >= 0.95: **PASS** (1.0000, pool 1536; by construction the
  scorer's features define the hallucination labels — weak evidence).
- C2 base measured: **PASS** (Qwen3-4B 0.225 held, no ceiling;
  Qwen3.5-4B 0.025, ceiling).
- C3 DPO hallucination reduction: **NOT TESTED** (no completed DPO run).
- C4 margin increase: **NOT TESTED** (base margin 22.039 only).
- C5 post-training parse >= 90%: **NOT TESTED**.

## VERDICT: PARTIAL
The schema-risk scorer and base hallucination rates are measured and
reproduce deterministically across sessions (Qwen3-4B held 0.225 twice),
and the task design is discriminative on Qwen3-4B (no ceiling) while
Qwen3.5-4B is near-ceiling. But the core RM-DPO claim — risk-scored
preference training reduces topological hallucinations — was not tested:
every DPO training attempt was blocked by architecture/kernel speed or
free-tier reclamation. Resume: rerun `colab_rmdpo.py` with
`MODEL=Qwen/Qwen3-4B N_PAIRS=256 NO_GC=1` on a fresh T4 (driver is
speed-fixed; base numbers are banked above for comparison). Further
limits: synthetic templated SQL only, chosen=gold/clean-paraphrase by
construction, reference-based DPO not the paper's reference-free
objective, single seed, LoRA not full FT.
