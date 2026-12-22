# Verification loops in agentic workflows (2612.35337)

- Paper: https://arxiv.org/abs/2612.35337 — "Verification Loops in
  Agentic Workflows: When They Help, When They Hurt, and Where to Place
  Them" (Nhan Pham, Harikrishna Sivvala, Manisha Verma, Biswa Sengupta,
  submitted 2026-12-21, `cs.AI`).
- Track: agent. AGENT 5 / TUNE 1.
- Why picked: directly reusable for local agent-harness verification and
  retry placement; the core claims (fixed-round vs accept-stop dynamics,
  chain composition, downstream reversal, non-additivity, DAG conditional
  non-harm, greedy budget allocation, and pooled-check optimism bias) are
  pure closed-form and finite-DAG math, deterministically testable on CPU
  with no LLM in the loop. Graduated to
  `src/arxiv_lab/agent/verification_loops.py`.

## Paper claim

Under binary correctness and stated dependence assumptions (A1
correctness sufficiency, A2 loop Markov property, A3 no-oscillation
$\lambda = 1 - pa - qb \in [0, 1]$, A4 monotone node kernels):

1. Fixed-round gated loops act as affine maps converging monotonically to
   $x^\star = pa/(pa+qb)$ (Theorem 1), while stopping at first acceptance
   protects accepted answers and can diverge sharply from the fixed-round
   limit (Proposition 2).
2. In chains with nonnegative downstream slopes, isolated local non-harm
   checks ($x_v^\emptyset \le x_v^\star$) suffice for joint baseline-relative
   accuracy preservation (Theorem 2(c)), though loops can still interfere
   non-additively (Example 2) and a negative downstream slope reverses any
   local gain (Theorem 2(d), Example 1).
3. In general DAGs with shared ancestors, marginal checks can fail while
   per-parent-configuration non-harm ($h_v(c) \le x_v^\star$ for all $c$)
   guarantees stochastic dominance (Theorem 3, Example 3).
4. Under DR-submodularity (Theorem 6), unit-cost greedy allocation of $B$
   rounds achieves at least $[1 - (1 - 1/B)^B]$ of the optimal gain over
   baseline (Corollary 5).
5. Across heterogeneous task types under shared-difficulty orderings,
   pooled observational slope predictions are systematically optimistic:
   $\sum_j w_j I_j \Delta_j \le \bar{I}\bar{\Delta} \le \hat{I}\bar{\Delta}$
   (Theorem 5(c)).

## What was built

- `src/arxiv_lab/agent/verification_loops.py` — stdlib-only deterministic
  module implementing `LoopParams`, `fixed_round_step`,
  `fixed_round_accuracy`, `fixed_round_kernel`, `fixed_round_optimal_k`,
  `accept_stop_accuracy`, `accept_stop_limit`, `accept_stop_break_even_holds`,
  `ChainNode`, `eval_chain`, `chain_plain_accuracies`, `chain_importance`,
  `best_single_loop`, `greedy_allocate_rounds`, `DagNode`, `eval_dag_exact`,
  `check_dag_conditional_non_harm`, `pooled_prediction_audit`, `SplitMix64`,
  and exact constructors for Examples 1–3.
- `tests/test_verification_loops_cpu.py` — 6 deterministic CPU unit tests.
- `experiment.py` — preregistered experiment (seed `20261222`, runtime
  `0.423s`) covering exact paper examples, Monte Carlo trajectory checks,
  a 10,000-chain sweep, a 2,000-diamond DAG sweep, 500 greedy-allocation
  checks against brute force, and 2,000 pooled-mixture audits.

## Measured results (`results.json`, seed `20261222`)

| Suite | Metric | Measured | Check |
|---|---|---|---|
| A — exact examples | Prop. 2 fixed $x^\star$ / accept-stop $\mathcal{A}_1$ / $\mathcal{A}_\infty$ | `0.84375` / `0.882` / `0.947368` | PASS |
| A — Example 1 | plain $\to$ looped (negative downstream slope) | `0.660` $\to$ `0.62715` | PASS |
| A — Example 2 | plain / both / first-only (non-additivity) | `0.695` / `0.811872` / `0.834613` | PASS |
| A — Example 3 | plain $\to$ looped (node-2 marginal `0.21 <= 0.3`) | `0.1701` $\to$ `0.1215` | PASS |
| B — MC (20k each, $k=5$) | fixed-round exact vs MC (abs err) | `0.851928` vs `0.8507` (`0.00123`) | PASS |
| B — MC (20k each, $k=5$) | accept-stop exact vs MC (abs err) | `0.924081` vs `0.9224` (`0.00168`) | PASS |
| C — 10,000 chains | Thm 2(c) violations / Thm 2(d) violations | `0 / 8,000` / `0 / 2,000` | PASS |
| C — 10,000 chains | Non-additivity hits (both beat base, $< S'$) | `675 / 5,741` (`11.76%`) | PASS |
| D — 2,000 diamonds | Thm 3 violations / marginal-only harmful | `0 / 1,000` / `308 / 1,000` (`30.8%`) | PASS |
| E — 500 chains ($B=4$) | Greedy violations vs `0.683594` (min ratio) | `0 / 500` (`1.000000`) | PASS |
| F — 2,000 mixtures | Thm 5(c) violations (max optimism gap) | `0 / 2,000` (`0.191553`) | PASS |

## Verdict: VERIFIED

All six preregistered suites passed with zero theorem violations across
10,000 chains, 2,000 exact 4-node DAGs, 500 brute-force-checked greedy
allocations, 2,000 heterogeneous mixtures, and 20,000 Monte Carlo
trajectories per loop type.

## Honest limits

- Binary correctness only: graded or continuous rubric scores require
  measure-theoretic stochastic monotonicity, which the paper leaves open.
- No LLM in the loop: the paper's empirical GSM8K and tool-call studies
  are not re-run here; this test verifies the theoretical mechanisms and
  composition/allocation laws directly.
- Assumptions A1 (correctness sufficiency) and A2 (stationary Markov loop
  rates) hold by construction in this deterministic model and must be
  checked empirically on real agent pipelines.
- Exact DAG enumeration is bounded to `n <= 12` nodes.

## Rust second stage

`rust/` contains a zero-dependency Rust port of the mechanism library:
`cargo test` `4/4` passed, independent-seed `verify` (`0` violations across
10,000 chains, 2,000 DAGs, 500 greedy cases, and 2,000 mixtures), and
Python-vs-Rust parity over `3,000` cases (`600` per op across `FR`, `AS`,
`CH`, `DAG`, `POOL`) with `0` mismatches (`max_abs_err = 3.331e-16`).
See `rust/README.md`.
