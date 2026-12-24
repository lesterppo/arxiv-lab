# Preregistration — arXiv:2612.39528 PURL (written before implementation)

Paper: "Provably Unforgettable RL: Formal Guarantees for Mitigating
Catastrophic Forgetting in Continual Reinforcement Learning"
(Anisimov, Wicker, Belardinelli, 2026-12-23). Lane B, 2026-12-24:
Muse agent authors all code; execution in Antigravity VM (devbox) via
`ds_remote.py --bash` only. No DeepSeek, no Gemini message (quota untouched).

## Mechanism as operationalized (from paper text, eqs. 1-13, App. B)

- Finite MDP, horizon T, discount gamma, terminal states, start dist rho.
- Shared neural policy: one-hidden-layer ReLU MLP, input = one-hot state
  (+ one-hot task id in the sequential task-incremental leg, as in the
  paper's main setup), logits over discrete actions; greedy evaluation
  (paper's main experiments certify greedy policies).
- Parameter box Theta = orthotope. Parameter-interval IBP (App. B):
  first layer exact for one-hot input, ReLU interval map, final layer
  bounds pairwise logit differences D_ab directly (tighter than separate
  logit bounds), outward padding 1e-10*(1+|D|).
- Greedy action cover: action a removed only if some b has lower bound
  D_ba > 0 throughout the box; ties retained. Relaxed policy set = any
  distribution supported on the cover, per state (eqs. 3-4).
- Robust certificate L_k(Theta) by backward induction (eqs. 5-7):
  Qbar(s,a) = min over interval-simplex transition uncertainty of
  sum_s' p(s') [r_lower(s,a) + gamma B_{t+1}(s')], B_t(s) = min over
  cover actions of Qbar (0 on terminal states), L = min over rho
  uncertainty of sum rho B_0. Interval-simplex LP solved by the paper's
  greedy residual-mass allocation (App. B).
- Retention threshold J_k^min = J_low + zeta (Jhat_k - J_low), eq. 9,
  Jhat_k = L_k({theta_k}); J_low = adversarial-policy (min-action DP)
  return, J_high = optimal finite-horizon return; scaled returns as in
  the paper. Grow a box with theta_k in Theta_k subseteq Theta^cap_{k-1}
  and L_k(Theta_k) >= J_k^min (eq. 10); heuristic search, soundness from
  final certification; singleton fallback. Our GrowBox variant:
  coordinate-wise greedy halfwidth doubling from a small start, accepting
  an expansion only if re-certification still passes (paper: log-volume
  ascent with augmented-Lagrangian margin constraints — same contract,
  different search; stated as a limit).
- Later training projected coordinate-wise (clamp) onto the intersection
  box Theta^cap (App. B). Old-task data discarded; only boxes/thresholds
  retained.
- Unknown MDP: (s,a)-rectangular transition intervals + reward lower
  bounds from sampled counts (Hoeffding with union bound over all
  intervals; paper uses binomial-KL transitions + Hoeffding rewards —
  same coverage contract eq. 1, stated as a limit), coverage
  P(true MDP in set) >= 1 - delta.
- Metrics AP / AIP / AF on scaled returns and certified bounds eq. 13.

Training of each task: full-batch Adam on cross-entropy to the optimal
greedy actions (exact finite-horizon value iteration), projected after
every step. This substitutes for the paper's PPO/SAC (1M steps/task);
the mechanism under test is certification + box growth + projection,
not the optimizer. Stated as a limit; verdict capped at SUPPORTED.

## Criteria (thresholds fixed before implementation)

- C1 Soundness + singleton tightness (Thm 1): >=150 random MDP/policy/box
  cases, >=100 sampled theta per box (uniform + corner sampling):
  0 violations of L(Theta) <= J(theta_sampled) + 1e-9; sampled greedy
  action inside the IBP cover in 100% of (sample, state) checks;
  singleton box |L({theta}) - J(theta)| <= 1e-9 whenever the greedy
  margin exceeds 1e-6 in every state (known MDP).
- C2 Retention (Cor. 1): sequential 4-task gridworld sequence (5x5,
  slippery, T=50, gamma=0.98, task-id input, zeta=0.9): final theta in
  every certified box; J_i(final) >= J_i^min - 1e-9 for all i;
  AF_PURL <= eq.13 AF bound + 1e-9; AF_PURL <= 0.10 and
  AF_PURL <= AF_unconstrained - 0.10.
- C3 Plasticity: AP_PURL >= 0.55 (scaled), AP_PURL >= AP_frozen-after-
  task-1 + 0.15, and mean per-task scaled-return improvement during its
  own training stage >= 0.10.
- C4 Confidence sets: >=400 trials at delta=0.05: empirical coverage
  (all transition intervals contain truth AND reward lower bound valid)
  >= 0.92; conditional on coverage, 0 violations of
  L_conf(Theta) <= J(theta) + 1e-9 over sampled theta in box; mean gap
  J - L_conf strictly decreasing over n in {100, 1000, 10000, 100000}
  samples per (s,a), and gap(100000) <= gap(1000)/3.
- C5 GrowBox / monotonicity / LP: L(box(scale)) nonincreasing in scale
  (0 violations, >=200 random boxes x 5 scales); interval-simplex LP
  matches brute-force vertex enumeration to <=1e-9 on >=1000 random
  small cases; grown sequential boxes satisfy L >= J^min with >0
  halfwidth on >=50% of parameters and log-volume strictly greater than
  the largest uniform-halfwidth box passing the same threshold.
- C6 Rust parity: >=200 shared deterministic cases (MDP + theta + box +
  uncertainty) evaluated by Python and by the Rust binary:
  max |L_py - L_rs| <= 1e-9, 0 cover mismatches; cargo unit tests pass.

Edge/adversarial unit tests (not criteria): exact ties retained in cover;
terminal-state B=0; infeasible interval simplex rejected; empty/degenerate
box = singleton; projection idempotent and inside box; intersection of
boxes; zeta=1 threshold equals Jhat; gamma=0 and gamma=1 horizons;
unreachable/zero-probability successors in uncertainty sets; large-n soak
(S>=200, T>=100) completes with finite certificate.

Verdict vocabulary: controlled (WORKFLOW.md). Cap SUPPORTED: paper's
PPO/SAC benchmarks (FrozenLake/MountainCar/CartPole/Acrobot, 10 seeds,
64M-12B transition confidence sets) are not reproduced.
