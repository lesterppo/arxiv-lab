# arXiv:2612.51113 — Sign-Symmetric Perturbation Credit for RLVR (training track, 2027-01-02)

Article: https://arxiv.org/abs/2612.51113 — "Sign-Symmetric Perturbation Credit for
RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading" (TUNE 5 / AGENT 2).
Why picked: directly T4-testable training mechanism (one frozen-reference pass on an
unlabelled premise edit for per-token credit; sign-symmetry neutrality theorem);
repo fit: daily QLoRA harness (soup-daily-finetune / hermes-colab-cli).

## What was built
Bounded operationalization per PREREG.md (written before training): synthetic
conflict-rule arithmetic `score = (crates + per-crate) x loose - bonus`, templated
reasoning + `Answer: N`; eval shifted / reworded / rule-flip (96/set at 9B, 64/set
at 4B fallback). Arms: uniform-credit weighted SFT vs premise-lift credit
(delta = logp_orig - logp_K-edited from one frozen-reference pass pair;
w = exp(0.5*clip(delta,-2,3)), log-weight antisymmetric, per-sequence mean
renormalized to 1), identical LoRA init/data order/steps, NF4 QLoRA r=16/alpha=32 bf16.
Plus on-model paired reward-free neutrality check (gradient norm + KL after one SGD
step, symmetric vs asymmetric advantages). Deviation: transformers==5.20.2/peft==0.22.0
(proven stack; transformers<5.0 has no qwen3_5 modeling), torchao uninstalled.

## What happened (two attempts, both OOM — driver bugs, not capacity)
- Attempt 1, Qwen/Qwen3.5-9B, account cyc236es (rotation from ppoppo205 on 2027-01-01),
  train 640/eval 96: base eval 0/96 on all three sets (format floor: base model
  rambles in analysis style, no `Answer:` within the 64-token cap — not an arithmetic
  measurement). Died OOM in the credit pass: full-vocab fp32 `log_softmax` at batch 16
  (1.79 GiB alloc, 11.67 GiB already allocated). `train-run-attempt1.json`,
  `premise_lift_*_attempt1.*`.
- Attempt 2 (the one automatic fallback), Qwen/Qwen3.5-4B, same account cyc236es,
  train 384/eval 64, memory fixes applied (per-item logit slicing, chunked token
  logps, credit batch 8): base again 0/64 all sets. Credit pass completed:
  coupled tokens n=9221 mean delta 0.442 nats, boilerplate n=4608 mean delta
  0.024 nats, gap 0.419 nats, AUC 0.5556 — C1 (AUC>=0.70, gap>=0.5) would FAIL as
  preregistered; note the coupled set includes B/C/D numerals invariant under the
  K edit, diluting separation (K-derived tokens only would separate more, but
  narrowing post-hoc is not allowed). Died OOM in the first training arm:
  no gradient checkpointing, DeltaNet activations filled 13.81 GiB even at 4B
  (proven 4B QLoRA peak is ~3.3-3.6 GiB with checkpointing). `train-run-attempt2.json`
  (= `train-run.json`).
- No training arm completed; neutrality/KL check never ran; C2-C5 untested.
  Per standing rule (one fallback, second block stops), no third attempt was made.

## Verdict: BLOCKED
No fair test of the training claim was possible in the two allowed attempts; both
failures were driver memory bugs, root-caused above. The one measured mechanism
number (credit separation AUC 0.5556, gap 0.419 nats on Qwen3.5-4B) is banked in
`premise_lift_results.json` / `premise_lift_metrics.csv` but does not carry a verdict.

## Resume state
`colab_premise_lift.py` now contains the untested fix
(`gradient_checkpointing_enable(use_reentrant=False)` + `enable_input_require_grads()`
after `get_peft_model`). Re-run via `colab.py train` with the next rotation account,
`--env MODEL_ID=Qwen/Qwen3.5-4B N_TRAIN=384 N_EVAL=64` (or 9B defaults), criteria in
PREREG.md unchanged. If re-preregistering, consider: coupled = K-derived numerals only;
base-eval format floor (raise token cap or chat template) so C3 measures arithmetic,
not format. Rotation state after today: `2027-01-02 cyc236es`.

## Honest limits
Synthetic single-rule task, weighted-SFT proxy (no Dr.GRPO/RLVR arm, no rollouts),
paired-construction neutrality check, one seed, base accuracy is a format floor not
capability. Nothing here tests the paper's +6.4pp/+13.4pp or 150x/158x KL claims.
