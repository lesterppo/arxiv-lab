# Decision Certificates Without a Shared Snapshot: Budgeted Evidence Planning for Tool-Using Agents

- Article: https://arxiv.org/abs/2612.31172
- Track: agent. AGENT 5 / TUNE 1.
- Why picked: any tool-using agent deciding a threshold over
  independent systems that expose only aggregates faces exactly
  this planning problem; the fix — an integer DP for the strongest
  optimistic bounds within a request budget, plus a stopping rule
  that abstains when no verdict is reachable — is a pure mechanism,
  fully testable on CPU against brute force. Repo fit: arxiv-lab
  agent harness mechanisms (evidence budgeting / abstention).
- Verdict: **SUPPORTED** (bounded synthetic model; see honest limits).

## Claim tested

An interval verifier over group-count intervals (sharp bounds,
Eq. 6) plus a DP computing the best optimistic endpoint obtainable
by refining selected counts within budget (Eq. 7 + outer allocation)
gives a sound stopping rule: if neither verdict is optimistically
reachable, abstaining loses no verdict reachable in budget
(Theorem 3). Paper: adding the rule to a greedy policy preserved
its verdict on all 6,435 replay tasks and cut additional group
requests by 26.8% / 37.9% at budget 4; every issued verdict agreed
with the reference.

## What was built

- `src/arxiv_lab/agent/decision_certificate.py` (graduated) —
  `m_bound`/`group_bounds`/`total_bounds` (Eqs. 5-6),
  `optimistic_bounds` (Eq. 7 DP + knapsack allocation),
  `reachable`, greedy ratio sensing policy with optional stopping.
- `experiment.py` — preregistered criteria in its docstring,
  including a disclosed design-calibration pilot (first mix settled
  36/6,000 = INCONCLUSIVE by the preregistered non-degeneracy
  criterion; mix recalibrated on pilot settled-rates, main run on a
  fresh seed, criteria unchanged). `results.json` holds the summary.
- `tests/test_agent_decision_certificate_cpu.py` — includes the
  paper's worked example exactly: 3 groups of 5, conjunction,
  threshold 5, budget 1 → best optimistic bounds (3, 6), stop.
- `parity.py` + `rust/` — Rust second stage (see `rust/README.md`).

## Results (budget 4, 6,000 synthetic scenarios)

| quantity | value |
|---|---|
| DP vs brute-force optimistic bounds | 10,000 trials, 0 mismatches |
| verdict preserved (greedy+stopping vs greedy) | 6,000 / 6,000 |
| requests, greedy → +stopping | 20,801 → 3,588 (−82.7%) |
| settled / abstained (greedy) | 839 / 5,161 |
| requests on settled scenarios | 924 → 924 (identical paths) |
| requests on abstained scenarios | 19,877 → 2,664 |
| issued-verdict errors vs truth | 0 / 1,678 |

All preregistered SUPPORTED conditions met. The request reduction
is much larger than the paper's 26.8-37.9% because this synthetic
mix contains far more hopeless tasks (86% abstain even spending the
full budget); all savings come from those, exactly as the theorem
predicts — on tasks greedy can settle, the stopping rule never
fires and the request count is identical.

## Honest limits

- Synthetic scenarios only: conjunction rule (k=m, the paper's
  worked example), 2-5 groups, intervals widened 0-1 around true
  counts, and a query reveals the exact count (singleton reply)
  rather than the paper's fenced min/max over a revision window.
  The temporal/fence machinery and anchor-signature grouping of
  the paper are not tested; no real sources were queried.
- Verdict preservation is a theorem given the interval model, so
  the empirical content is the DP's exactness vs brute force and
  the size of the request saving under a stated mix — not a
  surprise about the rule itself.
- Greedy cell choice uses the paper's ratio form; other policies
  would change the saving, not the preservation.

## Rust second stage

`rust/` port, live extensive test: 5 unit tests incl. thread
identity and budget-monotonicity sweep; verify mirrors Python
aggregates exactly; Python-vs-Rust parity on 2,000 shared-LCG
scenarios (4,000 lines) exact, 0 mismatches; 50,000-scenario soak
preserved 50,000/50,000, requests 172,339 → 29,770. Parity
VERIFIED; no divergences.
