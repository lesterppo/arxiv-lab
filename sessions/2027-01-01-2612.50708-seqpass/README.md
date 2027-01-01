# 2612.50708 — Beyond First-Success Stopping: Unbiased Estimation of Pass@k Curves (SeqPass)

- **Lane:** A (Muse agent + Muse VM, local)
- **Date:** 2027-01-01
- **Scores:** AGENT 4 / TUNE 2
- **Article:** arXiv:2612.50708

## Why picked

Pass@k curves drive agent-eval budget decisions, but the usual
first-success stopping protocol (stop sampling a problem once it
passes, abandon hopeless ones) makes naive curve estimates biased,
and discards post-success information. The paper's Endpoint Coverage
theorem claims unbiased pass@k estimation for every problem/k up to a
horizon regardless of the allocating prior, even when some
first-success times are unobservable, with variance reduction from
sampling after success and a sharp variance lower bound for
nonnegative unbiased estimates when successes are rare. Directly
reusable in a local agent-eval harness (arxiv-lab fit).

## What was built

Full text was not reachable from this VM (web search returned no hit
for the id/title), so the mechanism was operationalized from the
abstract anchors and named as ours in `PREREG.md` (written before
implementation, with one disclosed amendment). Per problem, attempts
are iid Bernoulli(p), true pass@k = 1-(1-p)^k, horizon H=16:

- **Indicator:** first-success stopping, failures always continued to
  H (deterministic endpoint coverage), estimate I(T<=k).
- **Chen subset estimator:** continue past success to N=H attempts,
  estimate 1 - C(N-c,k)/C(N,k).
- **IPW first-success:** randomized futility stopping with known
  continuation probabilities gamma_t; endpoint coverage := every
  gamma_t > 0; observed T=t<=k gives 1/prod_{s<t} gamma_s.
- **Pool mixture:** deep-sample (Chen) with prior-leverage probability
  alpha_i >= 0.05, else indicator; population curve = problem mean.
- Baselines: naive deterministic-futility stopped indicator, FSS
  plug-in, capped dynamic beta-binomial (greedy posterior-uncertainty
  allocation, cap 8/problem, posterior-mean plug-in curve).

Exact legs enumerate full distributions (no Monte Carlo error); pool
leg is seeded Monte Carlo. Stdlib only (`seqpass.py`), unit tests
(`test_seqpass.py`, 61/61), `experiment.py` -> elapsed-free
`results.json`, Rust second stage in `rust/` (zero-dep, cargo test
3/3, parity digest over 2,400 cases identical, 0 mismatches).
Determinism: two experiment runs -> identical results.json sha256
`f3f6ea3c9b92d77be852f0c3e036a80631cd75754a750050bf705b72a3f1275f`.
Randomized sweep: 20,000 draws, 0 violations.

## Criteria vs results

| Criterion | Bar | Result |
|---|---|---|
| C1 unbiasedness under endpoint coverage (p incl. 0.01, k to 16, exact) | max \|bias\| <= 1e-9 | PASS — indicator 0, Chen 8.9e-16, IPW (gamma=0.85) 5.6e-16 |
| C2 naive stopped estimator biased | bias = -(pass@k-pass@3), \|bias\|>=0.05 somewhere k>=8; plug-in >=0.02 | PASS — formula error 0, max \|bias\| 0.544, plug-in max 0.216 |
| C3 post-success variance reduction (exact) | strict for k<H, median >=30% | PASS — median reduction 75.5%; equality at k=H (Chen N=H is then identical to indicator; prereg wording missed this cell, disclosed in amendment) |
| C4 coverage-violation witness | gamma=0 flagged; IPW variance strictly decreasing in gamma; bias <=1e-9 for gamma>0 | PASS — Var at p=0.05,k=16: 1602 (gamma=0.5), 18.1 (0.7), 1.78 (0.85), 0.246 (1.0) |
| C5 matched-budget pool curve RMSE (M=200, good prior, 200 reps) | >=15% median reduction vs capped dynamic beta-binomial, smaller \|bias\|, attempts matched within 2% | **FAIL** — SeqPass median RMSE 0.0205 vs baseline 0.00750 (reduction -174%); SeqPass bias -0.00086 vs baseline +0.00636 (bias sub-bar met); attempt match 5.3% off (alpha tuned on prior, true expected 1580 vs budget 1500), so SeqPass spent more and still lost on RMSE |
| C6 rare-success variance lower bound | indicator attains theta(1-theta); IPW/Chen above bound | PASS — sharpness error 2.8e-17; relative variance at p=0.01,k=8 is 11.94, exactly the (1-theta)/theta floor |

### Why C5 failed, and the exploratory regime probe

With a good per-problem prior (history-shrunk mu_i, strength 10) and
only M=200 problems, the biased beta-binomial plug-in's shrinkage
wins RMSE against any unbiased estimator: unbiasedness costs
variance (C6 floor), and at this pool size that variance
(RMSE ~0.02) swamps the plug-in's bias (~0.006). A clearly labelled
post-hoc exploratory leg (not a criterion, oracle alpha tuning)
probed the paper-like regime — M=1000, prior from the wrong pool
(shuffled mu_i), exactly matched expected attempts 7500: SeqPass
median curve RMSE 0.00976 vs baseline 0.0346, a **71.8% median
reduction** (paper reports 64.6% on real replay), bias -0.00114 vs
+0.0329. The U4-style win is real but regime-dependent: it needs a
misspecified prior and/or a large pool, where plug-in bias dominates.

## Verdict

**PARTIAL** — the estimation theory (endpoint-coverage unbiasedness,
naive-stopping bias, post-success variance reduction, coverage
witness, sharp rare-success bound) reproduced exactly, and the
matched-budget RMSE win reproduced in the exploratory paper-like
regime; but the preregistered C5 pool regime failed, so per the
preregistered verdict rule this session does not claim the full
result. No live-LLM leg was run. Mechanism not graduated to `src/`
(graduation requires a stronger verdict); resume state: retest C5
with a preregistered misspecified-prior/large-pool regime and
prior-only alpha tuning that actually matches expected attempts.

## Honest limits

- Operationalization is ours from abstract anchors; the paper's exact
  endpoint-coverage definition, U4 allocation, and estimator may
  differ in detail. Full text unreachable from this VM.
- Attempts iid Bernoulli(p) per problem; real agent attempts are
  correlated and p drifts with sampling settings.
- Pool p_i from a Beta(2,8) quantile grid; baseline prior strength
  and shrinkage are our choices, and C5's outcome is sensitive to
  them (that sensitivity is itself the finding).
- Alpha tuning on prior-expected attempts missed true expected
  attempts by 5.3% in C5; exact matching needs better prior
  calibration or sequential budget control.
- Paper's 25.3M-attempt replay and 58 pools not reproduced; our pool
  legs are synthetic, M=200 (criterion) and M=1000 (exploratory).
