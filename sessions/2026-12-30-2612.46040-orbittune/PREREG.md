# PREREG — OrbitTune (arXiv:2612.46040), training track, 2026-12-30

Registered before any GPU run. Paper: "OrbitTune: Input-Output Task-Orbit
Symmetrization for Reliable Fine-Tuning of Tabular Foundation Models"
(https://arxiv.org/abs/2612.46040; full text read at
https://arxiv.org/html/2612.46040).

## Paper claims used as anchors
- Standard fine-tuning optimizes a single representation of a table, though
  feature scales, category codes and class-label IDs are arbitrary
  coordinates of the same task.
- OrbitTune fine-tunes across equivalent task views: it consistently
  reparameterizes query features, context features, context labels and query
  targets (feature-wise positive affine maps for numerical inputs, label-code
  permutations for classification), and evaluates predictions after decoding
  to the original output coordinates. Validation/test use the original view;
  no inference-time ensemble.
- On controlled SCM classification tasks, standard FT shows confidence
  saturation / loss concentration; OrbitTune improves test NLL and 15-bin ECE.
- On TabZilla it improves mean accuracy/AUC/macro-F1 over full-parameter FT
  and augmentation baselines (LimiX-16M, TabPFN-2.5); TabArena Elo highest.

## Adaptation (bounded, disclosed)
- Not a tabular foundation model: Qwen/Qwen3.5-9B NF4 QLoRA (manual LoRA,
  r=16, alpha=32, bf16 compute, targets q/k/v/o/gate/up/down_proj) fine-tuned
  on a synthetic tabular classification task rendered as text. Each prompt
  carries a labeled context (12 rows, 4/class, from 8 fixed context sets) plus
  one query row, mirroring the paper's context-conditioned TFM setting — this
  is what makes label-ID permutation semantically inferable.
- Task: 4 numeric features, 3 classes, class-conditional Gaussians
  (means/covariances fixed in driver; Bayes accuracy ≈ 0.84, Bayes NLL ≈ 0.38
  by Monte Carlo at design time). Train 256 queries, held-out 200 queries,
  disjoint draws, fixed seeds. Answer is one label token (" 0"/" 1"/" 2");
  loss = cross-entropy over the 3 label logits (restricted softmax, disclosed
  simplification vs full-vocab CE).
- Two arms, same LoRA init/seed, same examples/order/steps/batch/lr; only the
  training views differ:
  - standard: identity view only (original feature order/scale/label IDs).
  - orbit: per example, 25% identity, 75% combined equivalent view —
    feature-order permutation + per-feature positive affine rescaling
    (a=exp(u), u~U[-0.7,0.7]; b~U[-0.5,0.5]) + class-label ID permutation,
    applied consistently to context rows, context labels, query and target.
    Predictions decoded to original label coordinates before loss/metrics.
- Training: batch 16, 48 optimizer steps/arm (= 3 epochs over 256), AdamW
  lr 2e-4, 3-step warmup, grad clip 1.0, gradient checkpointing.
- Stack deviation (disclosed, evidence-based): transformers==5.20.2 + manual
  LoRA instead of transformers<5.0 + peft. transformers<5 does not recognize
  model_type `qwen3_5` (2026-12-28 RM-DPO run DIED at load); the tf==5.20.2
  manual-LoRA stack is the proven Qwen3.5-9B T4 recipe (2026-12-15 MARPO,
  DONE). torchao still uninstalled after installs. Model/rank/alpha/bf16/NF4
  unchanged from the standing rule.
- Eval (held-out 200, no generation; restricted-softmax over label tokens,
  decoded to original coordinates): five views per query — identity,
  feature-perm only, rescale only, label-perm only, combined — same fixed
  transformed views for both arms and base. Metrics per view: accuracy, NLL,
  ECE (10-bin primary; 15-bin also recorded, paper uses 15-bin), mean
  confidence. Cross-view consistency = mean agreement of decoded argmax
  between identity view and the 4 transformed views.
- Fallback (standing rule): if the 9B run ends BLOCKED, ONE fallback with
  Qwen/Qwen3.5-4B + shrink fixes, same day; second block = BLOCKED/PARTIAL
  with resume state.

## Criteria (thresholds fixed before the run)
- C1 learnability / no floor-ceiling: both arms identity-view held-out
  accuracy >= 0.55 and <= 0.95, and each arm beats base identity accuracy
  by >= 0.05.
- C2 NLL (paper's headline): orbit identity-view NLL <= standard - 0.02.
- C3 calibration (paper's headline): orbit identity-view ECE-10 <= standard
  ECE-10 - 0.01.
- C4 consistency: orbit cross-view agreement >= standard + 0.05, and orbit
  combined-view NLL < standard combined-view NLL.
- C5 accuracy non-inferiority: orbit identity accuracy >= standard - 0.03.

## Verdict mapping
- SUPPORTED: C1 and C4 and C5 pass, and at least one of C2/C3 passes.
- PARTIAL: C1 passes but the SUPPORTED combination does not (some claims
  hold, others do not), or run completes only in reduced form.
- NEGATIVE: C1 passes and orbit is worse on NLL, ECE and consistency
  (C2, C3, C4 all fail in the adverse direction).
- INCONCLUSIVE: C1 fails (floor/ceiling — test cannot discriminate).
- BLOCKED: no fair GPU test completes (infra/auth/reclamation after the one
  fallback); resume state recorded.
VERIFIED is not attainable at this bounded scale (different backbone class,
synthetic task, LoRA not full FT, no TabZilla/TabArena).

## Amendment (2026-12-30, after attempt 1)
Attempt 1 (account ppoppo205 after kyu008008 capacity failure) DIED before
model load on a driver assertion: Qwen tokenizer encodes " 0" as two tokens
[220, 15]. Fix: prompt ends "-> " and label tokens are the bare digits.
This was a driver bug, not a model/infra BLOCKED outcome, so the same model
is rerun once with the fix; the one automatic fallback (Qwen3.5-4B) is
reserved for a BLOCKED outcome of the fixed run. Criteria unchanged.

## Amendment 2 (2026-12-30, after attempt 2)
Attempt 2 (Qwen3.5-9B, ppoppo205) DIED with CUDA OOM in base eval:
label_logits materialized full [32, seq, vocab] logits and .float() tried
to allocate 9.89 GiB. This is a BLOCKED outcome for the 9B configuration,
so the ONE automatic fallback fires: Qwen/Qwen3.5-4B + shrink fixes
(logits_to_keep=1 with chunked label-logit computation, batch 8, 64 steps/arm
= 512 examples/arm, same data/eval/criteria). No further attempts if the
fallback also blocks.
