# Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents

- Article: https://arxiv.org/abs/2612.28038
- Track: agent. AGENT 5 / TUNE 1.
- Why picked: context-edit scheduling is directly reusable in a local
  agent harness (prefix-cache cost is the dominant serving cost), and
  the claim is a pure algorithm with an exact hindsight oracle — fully
  testable on CPU with no model in the loop. Repo fit: arxiv-lab
  harness/context mechanisms.
- Verdict: **NEGATIVE** (under the preregistered criteria below; see
  honest limits — the pooled near-optimality part of the claim held).

## Claim tested

Separating marking dead context from sweeping it makes sweeping a
rent-or-buy problem: a dead token incurs a cache-read rent every call,
a sweep pays to recompute retained context. LazySweep sweeps once the
rent paid in the current cycle reaches the current sweep price. The
paper reports LazySweep always within 6.8% of the exact optimal
schedule in hindsight across 7,215 sessions and seven price ratios,
while a fixed schedule tuned to each ratio is up to 13.5% off.

## What was built

- `lazysweep.py` — full-sweep cost model (cache-read price rho,
  recompute = 1), LazySweep, fixed/eager/never policies, exact
  hindsight optimum by segment DP, synthetic session generator.
- `test_lazysweep_cpu.py` — DP optimum equals brute-force enumeration
  on 300 random small cases; LazySweep trigger semantics checks.
  (An initial DP indexing bug was caught by this brute-force check
  before the final run and fixed; criteria unchanged.)
- `experiment.py` — preregistered criteria in its docstring: 960
  synthetic sessions (200 calls, tool result per call, lognormal
  median 300 tokens, death lag 1–40 calls out-of-order), base live
  context {20k, 40k, 80k} × rho {0.02, 0.05, 0.1, 0.2}, 60 sessions
  per regime. Fixed-period comparator tuned per (base, rho) on the
  population mean — deliberately stronger than the paper's per-ratio
  tuning. Secondary analysis repeats fixed tuning per rho only.

## Results (total-cost ratio vs exact optimum, mean)

| policy | pooled mean | pooled max |
|---|---|---|
| LazySweep | 1.040 | 1.214 |
| fixed (tuned per base+rho) | 1.031 | 1.109 |
| eager | 8.722 | 23.006 |
| never | 1.319 | 1.959 |

- LazySweep variable-cost ratio mean 1.150; worst regime mean total
  ratio 1.106 (20k base, rho=0.02); best regimes ~1.018–1.023.
- Secondary, fixed tuned per rho only (paper protocol): fixed beats
  LazySweep at rho=0.02 (1.035 vs 1.067) and loses at rho >= 0.05
  (e.g. rho=0.2: 1.035 vs 1.024).

## Verdict reasoning

Preregistered SUPPORTED required pooled mean <= 1.07 (met: 1.040),
every regime mean <= 1.10 (missed: 1.106), and beating the
population-tuned fixed schedule (missed: 1.040 vs 1.031). The
NEGATIVE branch (worse than fixed) therefore fired. No Rust second
stage and no graduation to `src/` under the standing gate for
NEGATIVE verdicts.

## Honest limits

- Synthetic sessions are homogeneous within a regime, which flatters a
  population-tuned fixed period; the paper's real sessions vary in
  length, death pattern and price, where a fixed period cannot adapt.
  The near-optimality claim itself reproduced directionally (pooled
  4.0% off optimum, inside the paper's 6.8%), but not uniformly:
  low-rho/small-context regimes reached 10.6% mean / 21.4% max.
- Full-sweep model only: sweep price = recompute all retained live
  tokens. Partial/suffix sweeps (edit near the end) would lower sweep
  prices and likely favour more frequent sweeping; eager's 8.7x cost
  is an artefact of full sweeps every call.
- Dead-token rent and live cache-read are the only costs; new-token
  prefill (common to all policies) is excluded from both numerator
  and denominator, which if anything inflates ratios vs the paper.
