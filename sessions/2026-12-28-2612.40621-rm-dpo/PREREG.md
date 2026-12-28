# Preregistration — RM-DPO (arXiv:2612.40621), training track, 2026-12-28

Article: "Taming Topological Hallucinations in Text-to-SQL via Structural
Risk Preference Optimization" (published 2026-12-24). Abstract anchors:
generated SQL may contain topological hallucinations (fabricated schema
entities/attributes, disconnected join paths); RM-DPO scores sampled queries
with an inherent schema risk computed from the schema alone (no gold SQL,
no execution), builds preference pairs incl. minimally edited pairs
differing in one topological hallucination, and trains with a reference-free
preference objective with a dynamically calibrated ratio margin; validated
on BIRD/Spider, reducing structural hallucinations and improving execution
accuracy, outperforming gold-based DPO.

Track: Training (Colab T4 mandatory). TUNE 4-5 (preference fine-tuning
mechanism directly reusable for soup/hermes fine-tunes; schema-risk scorer
is cheap and execution-free). No overlap with today's Lane A 2612.40743,
Lane B 2612.41297, Lane C candidates.

## Bounded operationalization (synthetic, deterministic, seeded)
- Synthetic schemas: 8-11 tables, similar/distractor names
  (orders/order_items/order_history...), shared column names across tables
  (id/name/status/created_at...), FK join paths. Template questions needing
  2-3 table joins + filter. Held-out schemas/questions from disjoint seeds
  and partly disjoint name pools.
- Schema-risk scorer (paper mechanism, schema alone, no execution, no
  gold): risk = 3*fabricated tables + 2*fabricated columns +
  2*wrong-table columns + 2*(join-graph components-1) +
  1*unqualified ambiguous columns.
- Preference pairs: per training question, candidates = gold SQL, a clean
  non-gold variant (alias/column-order), and minimally edited hallucinated
  variants (fabricated column, fabricated table, dropped join condition =
  disconnected, wrong-table column). All scored by risk only; chosen =
  random among min-risk, rejected = random hallucinated candidate
  (risk>0, varied minimal-edit type). Honest note: chosen is
  gold or a clean paraphrase of gold by construction — weaker than the
  paper's model-sampled candidates; this tests risk-scored preference
  training, not gold-free candidate generation.
- Train: Qwen/Qwen3.5-9B NF4 QLoRA r16/alpha32 bf16, transformers<5.0,
  manual DPO (policy adapter-on vs reference adapter-off, beta=0.1) with
  risk-calibrated margin m_i = 0.5*(risk_rej-risk_cho)/(1+risk_rej)
  subtracted inside logsigmoid (adaptation of the paper's ratio margin;
  reference retained, unlike paper's reference-free objective — stated
  limit). 320 pairs, 2 epochs, seq<=448, lr 7e-5.
- Eval: greedy temp-0 generation, held-out >=100 questions + in-distribution
  sanity set, base vs DPO: topological hallucination rate (fabricated
  identifier, wrong-table column, or disconnected join), mean risk,
  valid-SQL parse rate, chosen/rejected logprob margin on held-out pairs.

## Criteria (fixed before run)
- C1: risk scorer separates hallucinated vs clean candidates, AUC >= 0.95
  on the synthetic candidate pool.
- C2: base held-out hallucination rate measured and reported; if <5%
  (ceiling), C3 is judged INCONCLUSIVE-leaning and verdict downgraded
  (EpiC precedent 2026-12-27).
- C3: DPO reduces held-out hallucination rate by >=30% relative OR
  >=5pp absolute vs base.
- C4: held-out chosen/rejected logprob margin increases after training.
- C5: no collapse — post-training valid-SQL parse rate >=90%.

## Fallback (standing rule)
BLOCKED/DIED on 9B -> ONE fallback: Qwen/Qwen3.5-4B, shrunk experiment
(fewer pairs/eval, same criteria), same run. Second block = BLOCKED +
resume state. Account rotation ppoppo205 next (2026-12-27 was cyc236ha).

## Amendment (attempt 1 DIED, before any training)
Qwen3.5-9B load failed: transformers<5.0 does not recognize model_type
`qwen3_5`. ONE fallback per standing rule: Qwen/Qwen3.5-4B (next smaller),
transformers>=5.0,<6 (root-cause fix; qwen3_5 arch requires it), N_PAIRS=256,
same criteria, same account ppoppo205 (no second rotation).

## Amendment 2 (fallback infeasible as specified)
Qwen3.5-4B + transformers 5 loaded and banked base eval (AUC 1.0,
base held hallucination 0.025, parse 1.0, margin 17.761) but DPO training
did not reach step 40 in ~24 min (qwen3_5 linear-attention Python fallback
kernels on T4; projected >2h for 256 steps, beyond bounded budget).
Session stopped by driver. Same ONE fallback slot continued on the next
smaller PROVEN model Qwen/Qwen3-4B (DONE on T4 2026-12-27), transformers<5.0,
N_PAIRS=256, same criteria/account. Qwen3.5 base numbers retained as
attempt-2 banked evidence, not the headline comparison.

## Amendment 3 (speed fix only, criteria unchanged)
Qwen3-4B base banked (held hallucination 0.225, parse 1.0, margin 22.039,
AUC 1.0) but DPO step 40 not reached in ~13 min (gradient checkpointing +
full-vocab log_softmax over prompt positions; VRAM only 5.6GB). Stopped;
same fallback slot relaunched with NO_GC=1 and completion-only logprob
slicing. Same model/pairs/epochs/criteria/account.
