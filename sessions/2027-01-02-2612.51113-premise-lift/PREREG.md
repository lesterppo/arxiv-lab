# PREREG — arXiv:2612.51113 Premise-Lift / sign-symmetric perturbation credit (training track, 2027-01-02)

Paper: "Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and
Conflict Reasoning Without CoT Grading" (TUNE 5 / AGENT 2). Anchors: Zero-Reward-Free-Bias
theorem (sign symmetry necessary+sufficient for conditional advantage neutrality and zero
expected pre-optimizer on-policy gradient under outcome-independent rewards; PPO clipping
breaks it); 150x/158x asymmetric-noise KL blowups; Premise-Lift RLVR = one frozen-reference
pass on an unlabelled edit, no CoT grading/rollouts/extra weights; Qwen3-8B +6.4pp,
Qwen3-4B +13.4pp vs Dr.GRPO; meaning-preserving edits capture bulk (+7.4pp).

## Bounded operationalization (preregistered before training)
Synthetic conflict-rule arithmetic. Stated premise rule (overrides natural reading):
`score = (crates + per-crate) x loose - bonus`, B in 11..39, K in 12..38, C in 6..19,
D in 15..95. Response = short templated reasoning + `Answer: N`.
Train 640 items (seed 20270102), eval 96/set, disjoint number tuples:
- shifted: train phrasing, new values;
- reworded: meaning-preserving rephrasing, same rule;
- flip: stated rule flipped to `crates x per-crate + loose - bonus` (premise-following
  vs trained habit; never trained).
Model Qwen/Qwen3.5-9B NF4 QLoRA r=16/alpha=32 bf16, all 7 linears, batch 8, lr 1e-4,
2 epochs/arm (160 steps/arm), identical data order + identical LoRA init per arm.
Deviation from brief: transformers==5.20.2 + peft==0.22.0 (proven stack; transformers<5.0
has no qwen3_5 modeling — recorded in prior sessions). `pip uninstall -y torchao` after installs.

Arms (equal steps/data/total credit; per-sequence weights renormalized to mean 1):
1. uniform: weight 1 on every response token.
2. premise-lift: ONE frozen-reference (base, adapter off) pass pair per train item —
   logp(response token | original premise) vs logp(response token | premise with K edited
   to a different unlabelled value). delta = logp_orig - logp_edit;
   w_raw = exp(0.5 * clip(delta, -2, 3)) — log-weight antisymmetric: w(d)*w(-d)=1
   (sign-symmetric construction); clip [0.1, 5], renormalize mean to 1.
No CoT grading, no rollouts, no extra weights for credit.

Neutrality check (on-model, paired construction, labelled as such): 8 train sequences
duplicated; outcome-independent random magnitudes a_i (seeded). Symmetric advantages
[+a_i, -a_i] vs asymmetric [+a_i, -0.2 a_i]. Measure conditional mean advantage, LoRA
gradient norm of -mean(A * mean-token logp), and mean per-token KL of the response
distribution after one SGD step (lr 1e-3 on LoRA params only) vs before, on 32 held items.

Credit separation: coupled tokens = response tokens overlapping numeric substrings;
boilerplate = other alphabetic tokens. AUC of delta for coupled vs boilerplate.

Eval: greedy generation, batch 16, max 64 new tokens, parse last `Answer: N`;
base (adapter disabled) vs uniform vs premise-lift on identical eval sets.

## Criteria (fixed before run)
- C1 separation: AUC >= 0.70 AND mean delta(coupled) - mean delta(boilerplate) >= 0.5 nats.
- C2 neutrality: |mean A_sym| <= 0.05 * mean|a| AND grad_norm_sym <= 0.1 * grad_norm_asym
  AND KL_sym <= 0.1 * KL_asym (requires KL_asym > 1e-6, else KL leg inconclusive).
- C3 validity: uniform shifted acc >= base shifted acc + 10pp AND base shifted acc < 90%
  (else ceiling/floor -> INCONCLUSIVE design).
- C4 primary: premise-lift mean acc over 3 eval sets >= uniform mean acc + 3pp.
- C5 secondary: premise-lift flip acc >= uniform flip acc.

## Verdict mapping
- SUPPORTED: C1 + C2 + C3 + C4 (bounded scale; not VERIFIED — no Dr.GRPO/RLVR arm,
  synthetic rule task, one seed, paired neutrality construction).
- PARTIAL: C1 + C2 + C3 pass, C4 misses but lift >= uniform - 3pp; or C4 passes with
  one of C1/C2 failing.
- NEGATIVE: C3 passes and lift < uniform - 3pp on mean acc.
- INCONCLUSIVE: C3 fails (ceiling/floor/broken operationalization).
- BLOCKED: Colab cannot run a fair test after one fallback (Qwen3.5-4B + shrink);
  resume state recorded. CPU checks never substitute.

Fallback (standing rule): if first attempt BLOCKED (gpu-unavailable/OOM/reclaim),
ONE retry same run with Qwen/Qwen3.5-4B + shrunk experiment (train 384, eval 64/set,
batch 8); second block = BLOCKED + resume state.
