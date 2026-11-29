# When the Proxy Is Wrong: Mismatch-Corrected Bandits for Adaptive Data Sampling

- **Article:** Saadi, Mhanna, Féraud, Lecorvé, "When the Proxy Is Wrong:
  Mismatch-Corrected Bandits for Adaptive Data Sampling",
  arXiv:2611.34707 (submitted 25 Nov 2026),
  https://arxiv.org/abs/2611.34707
- **Track:** training (TUNE 4) — picked 2026-11-29 as the training track.
- **Verdict:** NEGATIVE
- **Session:** `bandits-1129b` (attempt 2; attempt 1 `bandits-1129`
  BLOCKED on the dataset id — see below), account `cyc236es`, GPU T4,
  driver elapsed 73.2 min, outcome DONE.

## Why picked

Adaptive data allocation for training usually trusts a small proxy model
to rank data for a larger target model. This paper shows the proxy can
rank data differently from the target (about one third of per-round
gains have opposite signs for BERT-Small vs BERT-Large), casts the
choice as a multi-fidelity bandit (proxy reward every round, target
reward only on rare paired audits of the same update), and proves a
sliding-window paced policy achieves regret
O(sqrt(Γ_T T log T)) while proxy-only allocation can incur linear
regret. The closed-loop experiment is BERT-based and fits a single
T4, which makes it directly testable at bounded scale — unlike most
training-track papers, no model substitution was needed.

## What was built

- `tests/test_bandits_cpu.py` — deterministic CPU test of the driver's
  pure helpers (15 experiments, all passing): corrected index /
  control variate (Eq. 9), confidence radii (Eq. 15–16), clipped
  intervals (Eq. 10–13), arm selection (Eq. 14), query gate
  (Eq. 17), pacing π_t (Eq. 19), farthest-point audit schedule
  (App. B), discounted statistics, class-balanced CE, WGA-16,
  pseudo-regret, block sampling, and a pacing simulation showing
  paced audits spread over the horizon (median audit at round 69/100
  vs 12/100 unpaced).
- `colab_bandits_driver.py` — the Colab driver (T4). Both models are
  trained on every block in fp32 with fp32 AdamW (the 2026-11-28 WSP
  run showed pure bf16 + raw AdamW rounds lr-1e-5 updates to zero
  and collapses training).
- `bandits_metrics.csv` — per-round metrics, flushed after every round.
- `bandits_results.json` — per-arm WGA-16 / mean accuracy / macro-16
  CE, audit counts, reward traces, contrasts.
- `train-run.json` — wrapper outcome (session, account, GPU, outcome,
  pid, endpoint, log tail).

## Paper setup used (exact)

- Proxy: `google/bert_uncased_L-4_H-512_A-8` (BERT-Small, 4 layers,
  512 hidden, 28.8M — the paper's own proxy id, App. B).
- Target: `google-bert/bert-large-uncased` (BERT-Large, 24 layers,
  1024 hidden, 335M — the paper's own target id, App. B).
- Dataset: CivilComments-WILDS, HF id `pietrolesci/civilcomments-wilds`
  (train 267,516, validation 45,047, test 132,730; columns
  `comment_text`, `toxicity`, `male`, `female`, `LGBTQ`,
  `christian`, `muslim`, `other_religions`, `black`, `white`).
  Attempt 1 failed on the bare id `civil_comments` (invalid under
  datasets>=3 — repository id must be `namespace/name`),
  `SetFit/civil_comments` (does not exist), and `wilds`
  (does not exist); `google/civil_comments` has no identity
  columns. Attempt-1 artifacts kept as
  `bandits_metrics_attempt1.csv` / `bandits_results_attempt1.json` /
  `train-run-1129a.json`.
- Interventions (B8): male, female, LGBTQ, christian, muslim,
  other religions, black, white. Each block: 256 examples (paper:
  512) = 128 from the selected group, label-balanced (64 toxic /
  64 non-toxic), + 128 from the natural pool.
- Warm-up: 4 shared natural blocks train both models from pretrained
  weights; every arm restarts from that same checkpoint (paired
  comparison, App. D).
- Controlled phase per arm: T=32 rounds (paper H64: 64), burn-in
  m0=1 per intervention (8 rounds, all audited), then 24 adaptive
  rounds. Audit budget B=16 per arm (paper H64: B=48). Discount
  half-life 64 rounds (γ=2^(−1/64)); gate threshold ρ_q=1;
  σ_p=σ_β=σ_r=0.02, δ=0.1 (paper Sec. 4.2: scale upper bounds, not
  empirical SDs; set for the CE-decrease reward scale here).
- Arms: (a) `mc_paced` — mismatch-corrected index (Eq. 9–14), query
  gate (Eq. 17), pacing π_t=min(1, b_t/h_t) (Eq. 19); (b)
  `proxy_only` — discounted UCB on proxy rewards only, no audits;
  (c) `sparse_target` — discounted UCB on sparse target rewards
  only, audits on the paper's farthest-point fixed schedule
  (App. B), same B=16. The target model is trained on every block
  in every arm; only the revealed target *information* is budgeted.
- Rewards: decrease in class-balanced cross-entropy — proxy on a
  fixed 500-example proxy val set every round, target on a fixed
  1000-example target val set on audited rounds only (paper:
  2,001 / 20,005).
- Primary metric: WGA-16 (worst-group accuracy over 8 identities ×
  2 labels) on a fixed 6000-example validation slice, plus mean
  accuracy and macro-16 CE as guardrails. The official test set
  stays closed (App. D); validation only.
- Training: lr 2e-5, batch 32 (proxy) / 16 (target), max_len 128,
  single seed 20261129.

## Results

All three arms completed 32 rounds from the same warm-up checkpoint
(proxy CE 1.1202, target CE 1.0779 after 4 shared natural blocks),
WGA-16 on the fixed 6000-example validation slice:

| Arm | WGA-16 | Mean acc. | Macro-16 CE | Audits |
| --- | --- | --- | --- | --- |
| (a) mc_paced (corrected + gate + pacing) | 0.5745 | 0.8823 | 0.5524 | 16/16 |
| (b) proxy_only (proxy UCB, no adaptive audits) | 0.4684 | 0.8775 | 0.5189 | 8/16 (burn-in only) |
| (c) sparse_target (target-only UCB, farthest-point audits) | 0.6246 | 0.8728 | 0.5310 | 16/16 |

Contrasts (WGA points): mc_paced − sparse_target **−5.01**,
mc_paced − proxy_only **+10.61**, sparse_target − proxy_only **+15.62**.

The paper's headline §6.3 claim — mismatch correction improves
WGA-16 over a target-only policy at the same target-model budget
(+2.52 pts in H64, Table 1) — did **not** reproduce here: the
corrected arm finished 5.01 points *below* the target-only arm at
equal audit count (16) and equal target training. The paper's
supporting observation did reproduce: proxy-only allocation was the
worst arm by a wide margin (+10.6 / +15.6 pts behind), consistent
with the paper's Proposition 2 (proxy-only can incur linear regret
once rankings differ). The mismatch itself is real in this run:
proxy and target rewards had opposite signs on 31% of mc_paced's
audited rounds (5/16), 38% for proxy_only (3/8) — matching the
paper's ~one-third figure — so the correction had genuine mismatch
to work with and still lost to sparse target feedback.

Mechanism note: per-round rewards were far noisier than the
controller assumed. Proxy-reward SD ≈ 0.10 and target-reward SD
≈ 0.13–0.14 around means of ≈ 0.02, while the confidence radii
used σ_p=σ_β=σ_r=0.02 — the radii understated the true noise by
roughly 5×, so the corrected index was overconfident and locked
onto a few arms (mc_paced played male 9× and black 7× of 32 rounds).
Pacing itself behaved as designed: mc_paced's adaptive audits fell
at rounds 14, 15, 17, 24, 25, 26, 27, 29 (median 24.5/32), and
sparse_target's farthest-point audits at 8, 13, 16, 19, 22, 25, 28,
31. Worst cells: mc_paced LGBTQ/1 (0.5745, n=47), proxy_only
white/0 (0.4684, n=301), sparse_target white/0 (0.6246, n=301).

Verdict **NEGATIVE**: the tested headline claim (correction beats
target-only at equal budget) reversed at this scale. This is a
single-seed, small-scale result, not a refutation of the paper —
see limits — but the numbers are what they are and the verdict
follows them.

Paper reference numbers (H64, 10 paired seeds, Table 1):
Proxy-only WGA-16 .6564 / Sparse-Target .6563 / Static .6658 /
MC-DUCB .6815 (B=48). Pacing gain at equal audit count: +6.3 to
+10.5 WGA points (Table 3, long regimes).

## Honest limits

- T=32 rounds vs paper 64 (H64) / 520–1040 (long regimes); block
  256 vs 512; val sets 500/1000/6000 vs 2001/20005/24780.
- Single seed (paper: 10 paired seeds H64, 5 long regimes), so no
  significance claim — direction and magnitude only. The 5-point
  mc-vs-sparse gap sits on a noisy WGA: worst cells have n=21–133
  (other_religions/1: n=21), and per-round rewards swing ±0.15.
- No long-regime (n0/n25/n100) pacing contrast and no unpaced-MC
  arm, so the pacing claim (+6.3–10.5 pts) was not isolated — only
  mc_paced vs sparse_target at equal audit count, which conflates
  correction with pacing.
- lr 2e-5 is a standard BERT default; the paper does not state its
  training lr.
- σ_p/σ_β/σ_r are scale parameters for the bounded reward scale,
  not measured noise scales — and the run shows they understated
  the true reward noise ~5× (see Results).
- Burn-in blocks differ slightly across arms: the per-arm RNG is
  seeded with `hash(arm)`, which Python randomizes per process, so
  the 8 burn-in blocks are not identical across arms (same warm-up
  checkpoint, different block samples). Pairing is therefore
  approximate, not exact as in the paper's App. D.
- Attempt 1 (session `bandits-1129`, 06:27 UTC) ended BLOCKED
  before any training on the dataset id. The one automatic fallback
  attempt (session `bandits-1129b`, registry `registry_attempt2.json`)
  fixed the dataset id; the paper's models were kept, because the
  block was the dataset id, not the model — swapping to a smaller
  model would only have added deviation from the paper's setup.
- The local monitor died once in a VM runtime restart mid-run
  (~20 min into attempt 2); the driver kept running detached and
  was re-attached with `train --watch-only --pid 748`, which
  completed the run as DONE. `train-run.json` records the
  watch-only completion.

## Account-rotation deviation

WORKFLOW.md §4.5 requires daily account rotation; this run used
`--account cyc236es` only (no `--rotate`). Rotation-pool token
files do not exist in this VM; only cyc236es is authenticated
(`~/.config/colab-cli/token.json`, auto-refresh verified via
colab-rs whoami). Same deviation as the 2026-11-28 WSP runs.

## Resume state

Nothing unfinished: all three arms completed, results downloaded,
verdict recorded. To re-run at larger scale, use
`colab_bandits_driver.py` as-is with env overrides (it reads
`PROXY_ID`/`TARGET_ID` only; rounds/budget are constants at the
top of the file: `T_ROUNDS`, `BUDGET`, `BLOCK_N`). Suggested
next step if the result is revisited: 3+ seeds, T=64, and σ set
from measured reward noise (or estimated online) before
re-testing the correction-vs-target-only contrast.
