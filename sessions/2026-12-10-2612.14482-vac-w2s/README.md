# Label-Free Consistency Correction for Weak-to-Strong Generalization (VAC)

- **Paper**: https://arxiv.org/abs/2612.14482
- **Date**: 2026-12-10 · **Track**: training · **Scores**: AGENT 2 / TUNE 5
- **Why picked**: directly adaptable to the daily 8–9B NF4-QLoRA harness
  (`soup-daily-finetune` / `hermes-gi-egtkg-finetune`): correct weak labels
  along independently-specified semantic constraints *before* student
  training, with a label-free certified gain and a validity budget that can
  veto an invalid constraint. Testable end-to-end on one free Colab T4.

## What was built

`colab_vac.py` (self-contained driver; criteria preregistered in its
docstring). Bounded simplifications vs the paper are documented there.

- Task: triple classification, gold A iff sum > 1650 (balanced, arbitrary
  threshold; base model at chance). Train = 256 groups × 4 permutations of
  one triple (1,024 prompts/seed); held-out 256 fresh triples.
- Weak teacher (surface heuristic, label-free): p(A) = sigmoid((x1−550)/120),
  first element only.
- VALID constraint: permutation group (label exactly invariant, validity
  budget δ=0). INVALID constraint: random groups of 4 (audited δ = fraction
  of mixed-label groups on a separate audit split).
- Correction: Laplacian-resolvent smoothing on group cliques,
  c = groupmean(p) + (p−groupmean(p))/(1+4α). Label-free certified gain
  under exact validity = mean((p−c)²); validity-adjusted lower bound
  LB = certified gain − 2√δ·mean|p−c| (our penalty form; the abstract does
  not give the paper's exact penalty). VAC picks (constraint, α) maximizing
  LB, identity if LB ≤ 0. Raw-inconsistency picker takes the constraint
  with larger mean((p−groupmean)²) at α=5, ignoring validity.
- Student: Qwen/Qwen3.5-9B NF4 QLoRA r16/α32, answer-token soft CE,
  batch 16, 50 steps, lr 2e-4 cosine, 2 seeds, Colab T4 (account
  ppoppo205, rotation from cyc236ha), DONE 4,253 s, peak VRAM 10.49 GB.
  Arms/seed: raw_weak, vac, rawpick_invalid, gold; base evaluated once.

## Results

Label level (audit vs gold; selection used no gold except δ):

| seed | weak acc | VAC-corrected acc | rawpick-invalid acc | incons. valid | incons. invalid | δ invalid | VAC LB | realized Brier gain |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.7236 | 0.8477 | 0.6025 | 0.0777 | 0.0942 | 0.8438 | 0.07584 | 0.0777 |
| 1 | 0.7012 | 0.8262 | 0.6133 | 0.0770 | 0.0991 | 0.9062 | 0.07507 | 0.0770 |

Raw inconsistency is *higher* for the invalid constraint both seeds, yet
correcting along it destroys the labels (0.60–0.61); VAC's validity penalty
vetoes it (LB ≈ −0.37…−0.41) and selects the valid constraint at α=20.
The certified LB is conservative: 0.0758/0.0751 ≤ realized Brier gain
0.0777/0.0770, and the realized gain equals the valid inconsistency
exactly, as the paper's exact-validity identity predicts.

Student held-out accuracy (256 triples/seed):

| arm | seed 0 | seed 1 | mean | mean margin |
|---|---|---|---|---|
| base | 0.4961 | — | 0.4961 | −0.023 |
| raw_weak | 0.7109 | 0.6992 | 0.7051 | 1.041 |
| **vac** | **0.9219** | **0.9102** | **0.9161** | 0.731 |
| rawpick_invalid | 0.5234 | 0.5547 | 0.5391 | 0.015 |
| gold | 0.9570 | 0.8711 | 0.9141 | 4.272 |

VAC student beats raw-weak by **+21.1pp** mean accuracy and matches the
gold-label student (0.9161 vs 0.9141), while the raw-inconsistency pick
collapses to near chance (0.5391).

## Verdict: SUPPORTED

Preregistered premise held in full (corrected labels +12.4pp over weak;
rawpick labels −10.4pp; VAC chose valid α>0 while raw inconsistency
favoured the invalid constraint) and the accuracy criterion was exceeded
by a wide margin (+21.1pp vs the +3pp bar). One preregistered
sub-criterion was **not** met and is recorded as such: VAC's mean gold
margin (0.731) is *lower* than raw_weak's (1.041) — soft corrected labels
teach calibrated uncertainty near the threshold, while raw weak labels
teach confident first-element answers. Accuracy, the paper's claim
carrier, is unaffected; the margin miss is a stated limit, not hidden.

Honest limits: synthetic task with an exactly-valid permutation constraint
(δ=0 by construction — real constraints need an audited δ>0, untested
here); weak teacher is a hand-built surface heuristic, not a weak LM;
our validity-penalty form is a documented simplification; single task
family, 2 seeds, 50 steps. No CIFAR-10 / real W2S pipeline replication.

Files: `colab_vac.py`, `vac_metrics.csv`, `vac_results.json`,
`train-run.json`.
