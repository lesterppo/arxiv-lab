# Preregistration — CoLES (arXiv:2612.40958), training track, 2026-12-25

Written BEFORE launching the Colab run.

## Paper claims (abstract)
(i) shared LoRA learns less and forgets more than full fine-tuning;
(ii) sequential full FT can yield positive backward transfer, outperforming
joint training by 1.31 pts on Qwen3-4B;
(iii) format hijacking masks retained capabilities (apparent forgetting
without knowledge loss);
(iv) their plasticity metric negatively correlates with performance.

## Bounded operationalization
Full-FT arm is infeasible for a 9B model on a free T4 — claims (i) vs full FT,
(ii) sequential-full-FT > joint, and (iv) plasticity metric are NOT tested.
Testable at bounded scale: sequential shared-LoRA forgetting curve,
joint-vs-sequential shared LoRA at equal budget, and format-hijacking probes.
Verdict cap: SUPPORTED.

Model: Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA r=16/alpha=32 (scaling 2.0),
targets q/k/v/o/gate/up_proj, bf16, lr 2e-4, batch 16, loss on completion
only. Fallback if BLOCKED: Qwen/Qwen3.5-4B + shrink fixes, one attempt.
Note: transformers==5.20.2 (proven pin for Qwen3.5-9B in 2026-12-20..24
sessions) instead of <5.0; torchao uninstalled after installs.

## Tasks (synthetic, self-contained, distinct output formats)
450 train / 80 held-out per task, disjoint instances, exact-match greedy
generation (max 12 new tokens), plus content-contains lenient score.
- T1 CALC: "CALC: a + b =\nRESULT:" -> " <digits of a+b reversed>"
- T2 CLASSIFY: "CLASSIFY: <stem+suffix>\nLABEL:" -> " [ANIMAL|PLANT|TOOL|PLACE]"
  (suffix ka/mi/ru/se determines label; held-out stems)
- T3 EXTRACT: "RECORD: name=..; city=..; code=XX## (shuffled)\nEXTRACT code:"
  -> " <CODE: XX##>"

## Arms (same base, same adapter init, same total examples seen)
1. Sequential shared LoRA T1 -> T2 -> T3, 2 epochs/task, fresh AdamW per
   stage; eval all 3 tasks (native format) after each stage + base.
2. Joint shared LoRA on shuffled union, 2 epochs; eval all 3 native.
3. Format probe: after sequential T3 (and joint, and base), re-eval all
   tasks with format-neutral Question/Answer prompts scoring raw content
   (T1 reversed digits, T2 bare label, T3 bare code). Native-format
   generations also scored content-contains (lenient) vs exact.

## Metrics
Per-task exact acc per stage; forgetting = post-own-stage acc minus
after-T3 acc for T1/T2 (mean); joint-vs-seq final mean acc; format recovery
= neutral-probe acc minus native exact acc on T1/T2 after sequential T3;
lenient-minus-exact gap on native generations.

## Verdict rules (fixed pre-launch)
- INCONCLUSIVE: mean post-own-stage acc (T1,T2,T3 at their stage ends)
  < 0.30 (tasks not learned, forgetting unmeasurable) OR base native mean
  > 0.60 (ceiling).
- SUPPORTED: mean T1/T2 forgetting >= 0.10 AND (joint final mean >=
  sequential final mean OR format recovery >= 0.10 on T1/T2 mean).
- PARTIAL: forgetting in [0.03, 0.10), or forgetting >= 0.10 but neither
  joint nor format leg holds, or only some arms complete.
- NEGATIVE: forgetting < 0.03 AND format recovery < 0.03 (no forgetting /
  format effect at this scale under a fair test).
- BLOCKED: no fair GPU test (provision/OOM/reclaim on both attempts);
  resume state recorded.
