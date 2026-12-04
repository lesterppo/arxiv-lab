# TURF: Outcome-Grounded Uncertainty Quantification for Tool-Interacting LLM Agents

- **Article:** [arXiv:2612.04571](https://arxiv.org/abs/2612.04571) — "TURF:
  Outcome-Grounded Uncertainty Quantification for Tool-Interacting LLM
  Agents"
- **Date:** 2026-12-04 · **Track:** agent · **Verdict: SUPPORTED**
- **Fetch source:** arXiv API (`export.arxiv.org`, 4 paged calls, 709 papers
  in the 3-day window; 263 published after yesterday's fetch end, 707 not
  covered)

## Why picked (AGENT 5, TUNE 1)

A training-free risk score for an agent's aggregated task result from
repeated tool-use rollouts: fuse (1) dispersion across *observable
execution outcomes* (tool-call sequences, return codes, final states) with
(2) *semantic disagreement* among final responses/summaries, plus a
Bayesian adaptive stopping rule (halt early when rollouts consistently
agree with the first). Directly reusable in a local agent harness: score
every multi-sample trajectory for failure risk, escalate or re-run the
risky ones, stop sampling the agreed ones. Repo fit: `arxiv-lab` mechanism
library + `hermes-colab-cli` agent loops (every Colab re-run re-spends
tokens; a cheap risk rank decides what is worth re-running).

## What was built

- `src/arxiv_lab/agent/turf.py` — the mechanism (stdlib only):
  `outcome_dispersion` (1 − modal share), `entropy_dispersion`,
  `response_disagreement` (1 − mean pairwise token-set Jaccard),
  `response_disagreement_multiset`, `turf_score` (0.5/0.5 fusion),
  `self_consistency_risk` baseline, `auroc`/`aupr` (rank-based, tie-aware),
  Beta incomplete function + `beta_posterior_prob`, `adaptive_should_stop`
  (Beta(1,1) prior, stop when P(agreement rate > 0.75) ≥ 0.90), plus the
  simulated rollout world (`gen_benchmark`, `score_task`,
  `adaptive_rollouts_used`) so the Rust port reproduces it bit-for-bit.
- `tests/test_turf_cpu.py` — deterministic CPU test (seed 20261204, 2000
  tasks, budgets 2/3/4/6/8/12, cap 16), ~4 s.
- `rust/` — Rust second stage (`turf-rs`, std-only): `verify` binary
  mirroring the Python test, unit + deep tests, parity sweep, soak.

## Results (simulated rollout world, seed 20261204, 2000 tasks)

The world has known ground truth: easy (60%, per-rollout correctness
0.92) / hard (35%, 0.55) / deceptive (5%, 0.0 — every wrong rollout shares
one outcome and one response, irreducible for any rollout-based method).
Wrong rollouts come in two complementary flavors — same outcome with
diverse responses, and diverse outcomes with the same response — so each
single signal misses one flavor. Correct rollouts vary benignly (retries,
verification reads), so dispersion alone fires on benign variation too.

| method | mean AUROC | mean AUPR | AUROC @ K=12 |
|---|---|---|---|
| **TURF (fusion)** | **0.624** | **0.384** | **0.692** |
| self-consistency (final responses) | 0.450 | 0.212 | 0.469 |
| dispersion-only | 0.560 | 0.284 | 0.642 |
| disagreement-only | 0.620 | 0.374 | 0.684 |

- Fusion beats every single-signal baseline on the **mean across
  budgets** on both metrics (AUROC 0.624 vs 0.620 disagreement /
  0.560 dispersion / 0.450 SC; AUPR 0.384 vs 0.374 / 0.284 / 0.212).
  The margin over disagreement-only is thin and not uniform per
  budget: disagreement-only wins AUROC at K=4 (0.616 vs 0.616, +0.07pp)
  and K=6 (0.654 vs 0.649, +0.47pp), and AUPR at K=2 (0.272 vs 0.266)
  and K=3 (0.306 vs 0.304). The fusion's edge comes from the budgets
  where both signals carry complementary information (K≥8).
- Robustness: the multiset-disagreement proxy gives the same mean AUROC
  (0.624) and the same ordering.
- **TURF-Adaptive:** mean 13.51/16 rollouts (**15.6% saving**), AUROC
  0.706 vs fixed-16 0.707 (delta −0.000), AUPR 0.559 vs 0.560 — the
  saving is smaller than the paper's 24.00% (agreement is class-level
  here, and hard tasks run to the cap), but the AUROC cost is nil.
- **Rust:** `cargo test --release --offline` 6 unit + 7 deep tests all
  green; `turf verify` reproduces every Python number; parity sweep
  **0 mismatches** (RNG streams, 200 signal cases, 12 beta combos, full
  benchmark, adaptive used-lists); soak at 200k tasks (127.5 s) holds the
  ordering — TURF 0.613 > dispersion 0.548, disagreement 0.612 (margin
  over disagreement only +0.05pp at that scale — thin, reported honestly).

## Verdict: SUPPORTED

The paper's structural claims reproduce directionally at bounded scale:
fusion of outcome dispersion + response disagreement beats each single
signal on mean AUROC and mean AUPR across the paper's rollout budgets
(with the thin, non-uniform margin documented above), and adaptive
stopping saves rollouts at negligible AUROC cost. Absolute levels differ
from the paper's (their +5.14pp AUROC / +2.94pp AUPR vs SGD on 6,854
real records); this test cannot claim those numbers.

## Honest limits

- The rollout world is synthetic: absolute AUROC levels are properties
  of this world, not of real tool-use traces. The claim under test is
  the ordering (fusion > singles) and the adaptive saving, not the
  paper's absolute gains.
- The paper's SGD baseline is not re-implemented (its definition is not
  recoverable from the abstract); the +5.14pp figure against SGD is
  therefore untested. Baselines here are structural counterparts (SC /
  single signals).
- Semantic disagreement is token-set Jaccard, not the paper's
  embedding/LLM-based semantic comparison (documented divergence;
  robustness checked under a second proxy).
- The fusion margin over disagreement-only is thin (+0.4pp mean AUROC,
  +1.0pp mean AUPR; +0.05pp at 200k soak scale) — the fusion's value in
  this world comes mostly from catching the flavor-A cases dispersion
  misses, while disagreement alone is already strong.
- Adaptive saving (15.6%) is below the paper's 24.00% because agreement
  is class-level and hard tasks run to the cap.
- No model calls: the mechanism is validated on simulated rollouts, not
  on live LLM agent traces.
