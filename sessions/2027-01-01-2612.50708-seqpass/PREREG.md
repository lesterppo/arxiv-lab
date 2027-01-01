# Preregistration — 2612.50708 SeqPass (Lane A, 2027-01-01)

Written BEFORE implementation. Paper: "Beyond First-Success Stopping:
Unbiased Estimation of Pass@k Curves" (SeqPass), AGENT 4 / TUNE 2.
Full text was not reachable from this VM at preregistration time (web
search returned no hit for the id/title); the mechanism below is
operationalized from the abstract anchors supplied by the driver:
Endpoint Coverage as a sufficient condition for unbiased pass@k
estimation even when some first-success times are unobservable, for
every problem/k up to a horizon, regardless of the prior allocating
attempts; sampling after success reduces variance; a sharp variance
lower bound for nonnegative unbiased estimates when successes are rare;
U4 policy median 64.6% curve-RMSE reduction vs capped dynamic
beta-binomial at matched expected budgets on a 25.3M-attempt replay.

## Operationalization (ours, named as such)

Per problem, attempts are iid Bernoulli(p); true pass@k = 1-(1-p)^k,
horizon H=16, k in {1,2,4,8,16} for exact legs, curve k=1..16 for the
pool leg. Estimators:

- **Indicator (first-success stopping, FSS):** stop at first success T
  or H; estimate I(T<=k). Failures are always continued to H, so the
  endpoint is covered deterministically.
- **Chen / subset U-statistic (continue past success):** always take
  N=H attempts, c successes; estimate 1 - C(N-c,k)/C(N,k). Uses
  post-success attempts.
- **IPW first-success (randomized futility stopping):** after each
  failure t<H the policy continues with known probability gamma_t
  (endpoint coverage := every gamma_t > 0, so every first-success time
  up to H is observable with positive probability). If T=t<=k is
  observed, estimate 1/prod_{s<t} gamma_s, else 0. Nonnegative.
- **Pool mixture (allocation):** each problem i is deep-sampled
  (N=H, Chen) with known probability alpha_i >= alpha_min > 0 chosen
  from a prior/leverage score, else FSS indicator. Population curve =
  mean over problems. Endpoint coverage = alpha_min > 0 plus FSS
  failure-continuation to H.
- **Naive stopped estimator (baseline):** deterministic futility stop
  after f=3 failures, estimate I(T<=k) with unobserved T treated as
  failure (endpoint coverage violated: gamma=0 beyond f).
- **Capped dynamic beta-binomial (pool baseline):** Beta posterior per
  problem, greedy allocation by posterior curve uncertainty, stop at
  first success, per-problem cap 8 attempts, plug-in curve
  1-(1-p_hat_i)^k from posterior means.

Exact legs enumerate the full distribution (geometric T, binomial c,
randomized-continuation paths) — bias/variance are exact, not Monte
Carlo. Pool leg is Monte Carlo with fixed seeds.

## Criteria (pass bars fixed now)

- **C1 Unbiasedness under endpoint coverage.** For p in
  {0.01,0.02,0.05,0.1,0.3,0.7} (incl. rare success) and
  k in {1,2,4,8,16}: exact |bias| <= 1e-9 for indicator, Chen, and
  IPW (gamma=0.85 constant) estimators vs true 1-(1-p)^k.
- **C2 Naive stopped estimator is biased.** Deterministic futility
  stop f=3: exact bias = -(pass@k - pass@3) for k>3 (within 1e-12),
  and |bias| >= 0.05 for at least one (p,k) cell with k>=8. Also the
  FSS plug-in 1-(1-c/n)^k (c in {0,1}, n=min(T,H)) has exact
  |bias| >= 0.02 somewhere on the grid.
- **C3 Post-success sampling reduces variance.** Exact
  Var(Chen, N=H) < Var(indicator) for every grid cell with k>=2 and
  p<=0.3, with median variance reduction >= 30% over those cells.
- **C4 Endpoint-coverage violation witness.** Coverage check flags
  gamma containing 0 (deterministic stop) and passes gamma>0;
  IPW exact variance is strictly decreasing in gamma over
  gamma in {0.5,0.7,0.85,1.0} at p=0.05,k=16 (variance blow-up as
  coverage thins), while bias stays <=1e-9 for every gamma>0.
- **C5 Matched-budget pool curve RMSE.** Pool M=200 problems,
  heterogeneous p_i (deterministic Beta(2,8)-quantile grid, mean
  ~0.2), curve k=1..16, >=150 reps, fixed seed. SeqPass mixture
  allocation (alpha_i from prior leverage, floor alpha_min=0.05,
  scale tuned so expected attempts match the capped dynamic
  beta-binomial baseline's expected attempts within 2%) achieves
  median curve-RMSE reduction >= 15% vs that baseline, and its
  curve bias (mean signed error averaged over k) is smaller in
  magnitude than the baseline's. (Paper reports 64.6% median on
  real replay; our bar is deliberately lower for a synthetic pool.)
- **C6 Rare-success variance lower bound + sharpness.** For
  nonnegative unbiased estimators that are 0 unless a success is
  observed, Var >= theta^2 (1/pi - 1) with theta=pass@k and
  pi=P(estimate>0) (Cauchy-Schwarz). Check exactly: indicator
  attains Var = theta(1-theta) (sharp, pi=theta); IPW (gamma=0.85)
  satisfies Var >= theta(1-theta) on the whole grid; Chen satisfies
  the general bound with pi=1-(1-p)^H. Relative variance
  Var/theta^2 >= (1-theta)/theta for indicator at p=0.01 (rare).

## Sweep / determinism / parity bars

- Randomized sweep >= 10,000 single-problem draws across policies:
  estimates in valid ranges (indicator/Chen in [0,1], IPW >= 0),
  coverage flags correct, no NaN.
- Determinism: experiment.py run twice -> identical results.json
  sha256. results.json is elapsed-free.
- Rust parity: zero-dependency port; FNV-1a digest over >= 2,000
  deterministic LCG cases (estimator values quantized to 1e-12)
  identical between Python and Rust; cargo test + verify binary run
  live if cargo is available, else source shipped and leg named
  not-run (never faked).

## Verdict rule

Exactly one controlled verdict. No live-LLM leg is run in this lane
session, so the verdict is capped at SUPPORTED. SUPPORTED requires
C1-C4 and C6 exact-pass plus C5 pass; if C5 alone fails, PARTIAL;
if any exact criterion fails, the verdict follows the failure
(NEGATIVE if the mechanism itself is wrong, INCONCLUSIVE if the
operationalization cannot discriminate).

## Amendment (appended before the pool leg was run; original above unchanged)

Two design defects found by exact arithmetic while sanity-checking the
exact legs, disclosed rather than silently edited:

1. **C3 endpoint degeneracy.** Chen with N=H at k=H has exactly one
   k-subset, so it is identical to the indicator and variances are
   equal, not strictly smaller. C3 is therefore judged as: strict
   variance reduction for k<H, equality at k=H, median reduction
   >= 30% as written. The original wording missed this cell.
2. **C5 budget-matching infeasibility.** A baseline that stops at
   first success with cap 8 spends E[min(T,8)] ~ 4.5 attempts/problem
   on this pool, below the SeqPass FSS-to-H floor E[min(T,16)] ~ 6.0,
   so "matched expected attempts" is arithmetically impossible as
   written. Corrected C5 design (same bar: >=15% median curve-RMSE
   reduction, smaller |bias|, match within 2%): the capped dynamic
   beta-binomial baseline estimates p_i and therefore continues past
   success up to its per-problem cap 8, with total budget
   B = 7.5 attempts/problem allocated greedily by posterior curve
   uncertainty (delta-method variance of pass@8); both policies get
   the same per-problem prior Beta(10*mu_i, 10*(1-mu_i)),
   mu_i = 0.7*p_i + 0.3*0.2 (history-shrunk prior); SeqPass deep-arm
   probabilities alpha_i = clip(0.05 + scale * leverage_i, 0.05, 0.95)
   with leverage_i = theta_8(mu_i)(1-theta_8(mu_i)), scale tuned by
   bisection on prior-expected attempts to match B. Reps raised to
   200. Everything else in C5 unchanged.
