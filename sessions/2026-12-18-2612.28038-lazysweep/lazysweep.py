"""LazySweep context-edit scheduling (arXiv:2612.28038).

Claim: separating marking dead context from sweeping it makes sweeping
a rent-or-buy problem -- a dead token incurs a prefix-cache read rent
every call, a sweep pays to recompute the retained context. LazySweep
sweeps once the rent paid in the current cycle reaches the current
sweep price; the paper reports it stays within 6.8% of the exact
optimal schedule in hindsight across 7,215 sessions and seven price
ratios, while a fixed schedule tuned per ratio is up to 13.5% off.

Model (full sweeps): each call t has live[t] retained tokens and
dead_new[t] tokens that became dead before the call. Cache-read price
is rho per token (full recompute = 1). Variable cost = rho * dead
stock per call (rent) + (1-rho) * live[t] per sweep (recompute premium
over cache read). Total cost adds the common rho * live[t] cache read.
"""
import random


def variable_cost(live, dead_new, rho, sweeps):
    stock = 0
    cost = 0.0
    sweep_set = set(sweeps)
    for t in range(len(live)):
        stock += dead_new[t]
        if t in sweep_set and stock > 0:
            cost += (1.0 - rho) * live[t]
            stock = 0
        cost += rho * stock
    return cost


def total_cost(live, dead_new, rho, sweeps):
    return variable_cost(live, dead_new, rho, sweeps) + rho * sum(live)


def optimal_variable_cost(live, dead_new, rho):
    """Exact hindsight optimum via segment DP.

    dp[t] = min variable cost for calls [0, t) ending with a sweep at
    call t (t < n) or cleared stock; the final segment may end without
    a sweep. Segment [s, t) rent uses prefix sums of dead arrivals.
    """
    n = len(live)
    prefix = [0] * (n + 1)
    for t in range(n):
        prefix[t + 1] = prefix[t] + dead_new[t]
    # pp[t] = sum_{u<t} prefix[u+1]
    pp = [0] * (n + 1)
    for t in range(n):
        pp[t + 1] = pp[t] + prefix[t + 1]

    def rent(s, t):
        # Last sweep at call s (s=-1: none); rent on calls s+1..t-1,
        # stock at u = prefix[u+1] - prefix[s+1]. Call t itself pays
        # no rent when it sweeps (stock cleared before the call).
        lo = s + 1
        if t <= lo:
            return 0.0
        return rho * ((pp[t] - pp[lo]) - (t - lo) * prefix[lo])

    INF = float("inf")
    # dp[t] = min cost up to and including a sweep at call t.
    dp = [INF] * n
    for t in range(n):
        price = (1.0 - rho) * live[t]
        best = INF
        for s in range(-1, t):
            prev = 0.0 if s == -1 else dp[s]
            if prev == INF:
                continue
            c = prev + rent(s, t)
            if prefix[t + 1] > prefix[s + 1]:
                c += price
            if c < best:
                best = c
        dp[t] = best
    # Final segment ends without a sweep.
    candidates = [rent(-1, n)] + [dp[s] + rent(s, n)
                                  for s in range(n) if dp[s] < INF]
    return min(candidates)


def lazy_sweep(live, dead_new, rho):
    """Sweep when rent paid this cycle reaches the current sweep price."""
    stock = 0
    rent_paid = 0.0
    sweeps = []
    for t in range(len(live)):
        stock += dead_new[t]
        if stock > 0 and rent_paid >= (1.0 - rho) * live[t]:
            sweeps.append(t)
            stock = 0
            rent_paid = 0.0
        rent_paid += rho * stock
    return sweeps


def fixed_sweep(n, k):
    return list(range(0, n, k))


def generate_session(rng, n=200, base_live=40000, median_result=300.0,
                     sigma=0.9, lag_lo=1, lag_hi=40):
    """Synthetic agent session: a tool result per call, dying after a
    random lag (out-of-order death when the lag range is wide)."""
    import math
    live, dead_new = [], []
    total = base_live
    pending = []
    mu = math.log(median_result)
    for t in range(n):
        size = int(rng.lognormvariate(mu, sigma))
        pending.append((t + rng.randint(lag_lo, lag_hi), size))
        total += size
        dead_new.append(sum(s for dt, s in pending if dt == t))
        live.append(total - sum(s for dt, s in pending if dt <= t))
    return live, dead_new
