"""First-to-Repeat Sampling (F2R): adaptive majority voting.

Reproduces the core mechanism of arXiv:2612.08857 ("First-to-Repeat
Sampling (F2R): Adaptive Majority Voting at a Fraction of the Cost",
2026):

* Majority voting (MV) samples a fixed budget of N rollouts and returns
  the most frequent answer.  F2R instead draws rollouts one at a time
  and stops the moment some answer has appeared m times (the paper's
  headline rule is m=2: stop at the first repeat), returning that
  answer.  No threshold, confidence estimate, or training.
* The paper reports, across 15 benchmarks and 8 models (4B-120B), that
  m=2 stops after 2.64 rollouts on average and recovers 79.5% of
  MV-64's improvement over pass@1 at ~4% of the cost, while fixed
  MV-3 recovers only 48% -- because F2R spends 2 rollouts on settled
  questions and 3+ on unsettled ones.  The family stopping at the
  m-th repeat reaches parity with 64-vote MV at m=5 using ~11% of
  the rollouts.
* Exact analysis (the paper's, and reproduced here in closed DP form)
  identifies when early stopping is safe: the race is governed by the
  correct answer's mass p against the strongest rival's mass q and
  the diffuse tail r.  Near-tie concentrated rivals (q ~ p) make the
  m=2 race nearly a coin flip while MV-64 still separates them, and
  a very diffuse tail (r -> 1) inflates the expected stopping time.

Answer-distribution model for the exact calculations: each question
has a correct answer with probability p, one concentrated rival wrong
answer with probability q, and a diffuse tail of total mass r spread
over so many distinct wrong answers that tail draws never repeat
(each tail answer has count 1 forever).  This is the analytically
tractable core of the mechanism; finite-alphabet robustness is
checked by Monte Carlo in the session experiment.

Exact results under this model:
* F2R(m): the tail only inflates cost.  Conditional on a non-tail
  draw, the race to m is between p and q renormalised, so accuracy
  depends on p/(p+q) alone, while every step's expected cost is
  multiplied by 1/(1-r).  DP over (correct count, rival count).
* MV(N): plurality over counts (A correct, B rival, C tail singles);
  ties broken uniformly among tied answers (tail singles each count
  as one tied answer when the max score is 1).  Exact sum over the
  (A, B) multinomial grid.

Stdlib only, deterministic.  The Rust port in the session's rust/
subsession reproduces the exact DP and the sequence-level rules.
"""

import math
from functools import lru_cache

__all__ = [
    "first_to_repeat",
    "majority_vote",
    "f2r_exact",
    "mv_exact",
    "recovery_fraction",
]


def _check_pqr(p, q, r):
    if p < 0.0 or q < 0.0 or r < 0.0:
        raise ValueError("probabilities must be non-negative")
    if abs(p + q + r - 1.0) > 1e-9:
        raise ValueError("p + q + r must equal 1")


def first_to_repeat(answers, m=2):
    """F2R stopping rule on a rollout sequence.

    Draws are consumed one at a time; stop as soon as some answer has
    appeared m times and return (answer, rollouts_used).  Returns
    (None, len(answers)) if no answer reaches m within the sequence.
    m=1 returns the first draw (pass@1).
    """
    if m < 1:
        raise ValueError("m must be >= 1")
    counts = {}
    for i, a in enumerate(answers, start=1):
        counts[a] = counts.get(a, 0) + 1
        if counts[a] >= m:
            return a, i
    return None, len(answers)


def majority_vote(answers):
    """Plurality winner of a fixed rollout sequence.

    Ties are broken by first encounter (deterministic sequence-level
    rule).  Note mv_exact() below models uniform tie-breaking in
    expectation; the two differ only on exact ties.
    """
    counts = {}
    order = []
    for a in answers:
        if a not in counts:
            counts[a] = 0
            order.append(a)
        counts[a] += 1
    if not order:
        return None
    return max(order, key=lambda a: counts[a])


def f2r_exact(p, q, r, m=2):
    """Exact (accuracy, expected rollouts) of F2R(m) under (p, q, r).

    DP over (a, b) = counts of correct / rival so far, both < m.
    A tail draw (prob r) leaves the state unchanged but costs one
    rollout, giving the self-loop factor 1/(1-r):

        acc(a,b)  = [p*acc(a+1,b) + q*acc(a,b+1)] / (1-r)
        cost(a,b) = [1 + p*cost(a+1,b) + q*cost(a,b+1)] / (1-r)

    with acc(m,.)=1, acc(.,m)=0, cost(m,.)=cost(.,m)=0.
    Requires p+q > 0 (otherwise no answer ever repeats).
    """
    _check_pqr(p, q, r)
    if m < 1:
        raise ValueError("m must be >= 1")
    if m == 1:
        return p, 1.0
    if p + q <= 0.0:
        raise ValueError("p + q must be > 0 for F2R(m>=2) to stop")
    denom = 1.0 - r

    @lru_cache(maxsize=None)
    def solve(a, b):
        # returns (acc, cost) from state (a, b), a,b < m
        if a + 1 >= m:
            acc_c, cost_c = 1.0, 0.0
        else:
            acc_c, cost_c = solve(a + 1, b)
        if b + 1 >= m:
            acc_q, cost_q = 0.0, 0.0
        else:
            acc_q, cost_q = solve(a, b + 1)
        acc = (p * acc_c + q * acc_q) / denom
        cost = (1.0 + p * cost_c + q * cost_q) / denom
        return acc, cost

    return solve(0, 0)


def mv_exact(p, q, r, n):
    """Exact accuracy of plurality MV(n) under (p, q, r).

    Sum over correct count A and rival count B (C = n-A-B tail draws,
    each a distinct answer with count 1).  The winning score is
    max(A, B, 1 if C>0); if the correct answer is among the tied
    leaders, uniform tie-breaking credits 1/(#tied answers), where
    each tail single counts as a tied answer when the max score is 1.
    """
    _check_pqr(p, q, r)
    if n < 1:
        raise ValueError("n must be >= 1")
    # log factorials for multinomial probabilities
    log_fact = [0.0] * (n + 1)
    for i in range(1, n + 1):
        log_fact[i] = log_fact[i - 1] + math.log(i)

    def log_pow(prob, k):
        if k == 0:
            return 0.0
        if prob <= 0.0:
            return -math.inf
        return k * math.log(prob)

    total = 0.0
    for a in range(n + 1):
        for b in range(n + 1 - a):
            c = n - a - b
            log_prob = (log_fact[n] - log_fact[a] - log_fact[b]
                        - log_fact[c] + log_pow(p, a) + log_pow(q, b)
                        + log_pow(r, c))
            if log_prob == -math.inf:
                continue
            prob = math.exp(log_prob)
            top = max(a, b, 1 if c > 0 else 0)
            if a < top:
                continue
            tied = (1 if a == top else 0) + (1 if b == top else 0)
            if top == 1:
                tied += c  # each tail single is tied at score 1
            total += prob / tied
    return min(1.0, max(0.0, total))


def recovery_fraction(acc, pass_at_1, mv_acc):
    """Fraction of MV's improvement over pass@1 recovered by an arm.

    Returns None when MV does not improve on pass@1 (denominator
    <= 0), where the ratio is meaningless.
    """
    gain = mv_acc - pass_at_1
    if gain <= 0.0:
        return None
    return (acc - pass_at_1) / gain
