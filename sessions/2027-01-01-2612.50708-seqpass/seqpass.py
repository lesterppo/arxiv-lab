"""SeqPass: unbiased pass@k estimation beyond first-success stopping.

Paper: arXiv 2612.50708 "Beyond First-Success Stopping: Unbiased
Estimation of Pass@k Curves" (SeqPass).
One-line claim: under an endpoint-coverage condition on the attempt
allocation policy, pass@k curves can be estimated unbiasedly for every
problem and k up to a horizon even when some first-success times are
unobservable, and sampling after success reduces variance.

Operationalization (full text unreachable from the test VM; built from
the abstract anchors, see session PREREG.md): per problem, attempts are
iid Bernoulli(p), true pass@k = 1-(1-p)^k, horizon H.

Estimators
  indicator   first-success stopping: stop at T or H, estimate I(T<=k).
              Failures always continue to H (deterministic endpoint
              coverage).
  chen        continue past success to a fixed N>=k attempts, c
              successes: 1 - C(N-c,k)/C(N,k) (subset U-statistic; uses
              post-success attempts, lower variance).
  ipw         randomized futility stopping: after failure t<H continue
              with known probability gamma_t. Endpoint coverage :=
              every gamma_t > 0, so each first-success time up to H is
              observable with positive probability. Observed T=t<=k
              gives 1/prod_{s<t} gamma_s, else 0. Nonnegative and
              unbiased for every gamma>0; gamma=0 (deterministic
              futility stop) breaks coverage and biases the naive
              stopped indicator downward by pass@k - pass@f.

Stdlib only, deterministic, no network.
"""

import math

HORIZON = 16


def pass_at_k(p, k):
    """True pass@k for per-attempt success probability p."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p outside [0,1]")
    if k < 0:
        raise ValueError("k negative")
    # repeated multiplication (not **) so the Rust port is bit-identical
    qk = 1.0
    for _ in range(k):
        qk *= 1.0 - p
    return 1.0 - qk


def chen_estimator(n, c, k):
    """Subset U-statistic estimator from n attempts with c successes.

    Unbiased for pass@k when n>=k and attempts are iid. Returns 1.0
    when fewer than k failures were seen (every k-subset contains a
    success) and 0.0 when c==0.
    """
    if k == 0:
        return 0.0
    if n < k:
        raise ValueError("chen estimator needs n>=k")
    if not 0 <= c <= n:
        raise ValueError("c outside [0,n]")
    if n - c < k:
        return 1.0
    # C(n-c,k)/C(n,k) as a product: stable, no huge integers needed
    ratio = 1.0
    for i in range(k):
        ratio *= (n - c - i) / (n - i)
    return 1.0 - ratio


def indicator_estimator(t, k):
    """First-success-stopping estimate; t = first-success time or None."""
    return 1.0 if (t is not None and t <= k) else 0.0


def endpoint_coverage_ok(gammas, horizon=HORIZON, eps=0.0):
    """True iff every continuation probability up to the horizon > eps.

    gammas[s-1] = probability the policy continues after the s-th
    consecutive failure (s=1..horizon-1 needed to observe T<=horizon).
    """
    if len(gammas) < horizon - 1:
        return False
    return all(g > eps for g in gammas[: horizon - 1])


def ipw_estimator(t, k, gammas):
    """IPW first-success estimate under randomized futility stopping.

    gammas[s-1] = known continuation probability after failure s.
    Raises ValueError if a needed continuation probability is 0
    (endpoint coverage violated: that first-success time is
    unobservable, so no finite IPW weight exists).
    """
    if t is None or t > k:
        return 0.0
    weight = 1.0
    for s in range(t - 1):
        g = gammas[s]
        if g <= 0.0:
            raise ValueError("endpoint coverage violated: gamma=0")
        weight /= g
    return weight


def variance_lower_bound(theta, pi):
    """Sharp Var lower bound for a nonnegative unbiased estimator.

    If E[est]=theta, est>=0 and pi=P(est>0), Cauchy-Schwarz gives
    E[est^2] >= theta^2/pi, hence Var >= theta^2 (1/pi - 1). Sharp
    when est is constant on {est>0} (the indicator, pi=theta, attains
    Var = theta(1-theta)). Rare success (theta->0, pi~theta) forces
    relative variance Var/theta^2 >= (1-theta)/theta -> infinity.
    """
    if pi <= 0.0:
        return math.inf
    return theta * theta * (1.0 / pi - 1.0)


# ---- exact moments by full enumeration (no Monte Carlo) ----

def _moments(pairs):
    mean = sum(prob * val for prob, val in pairs)
    var = sum(prob * (val - mean) ** 2 for prob, val in pairs)
    return mean, var


def exact_indicator(p, k):
    theta = pass_at_k(p, k)
    return _moments([(theta, 1.0), (1.0 - theta, 0.0)])


def exact_chen(p, n, k):
    pairs = []
    for c in range(n + 1):
        prob = math.comb(n, c) * p ** c * (1.0 - p) ** (n - c)
        pairs.append((prob, chen_estimator(n, c, k)))
    return _moments(pairs)


def exact_ipw(p, k, gamma):
    """Constant continuation probability gamma after each failure."""
    if gamma <= 0.0:
        raise ValueError("endpoint coverage violated: gamma=0")
    q = 1.0 - p
    pairs = []
    seen = 0.0
    for t in range(1, k + 1):
        # T=t and every earlier failure was continued past
        prob = q ** (t - 1) * p * gamma ** (t - 1)
        pairs.append((prob, gamma ** (-(t - 1))))
        seen += prob
    pairs.append((1.0 - seen, 0.0))
    return _moments(pairs)


def exact_naive_futility(p, k, f):
    """Deterministic stop after f failures; unobserved T counted 0."""
    theta_f = pass_at_k(p, min(k, f))
    return _moments([(theta_f, 1.0), (1.0 - theta_f, 0.0)])


def exact_plugin_fss(p, k, horizon=HORIZON):
    """Plug-in 1-(1-c/n)^k under first-success stopping (c in {0,1})."""
    q = 1.0 - p
    pairs = []
    for t in range(1, horizon + 1):
        prob = q ** (t - 1) * p
        pairs.append((prob, 1.0 - (1.0 - 1.0 / t) ** k))
    pairs.append((q ** horizon, 0.0))
    return _moments(pairs)


def expected_fss_attempts(p, horizon=HORIZON):
    """E[min(T,H)] for first-success stopping."""
    q = 1.0 - p
    return sum(q ** t for t in range(horizon))


# ---- Beta quantiles for the heterogeneous pool (stdlib only) ----

def _betainc_reg(x, a, b):
    """Regularized incomplete beta I_x(a,b), continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(x, a, b) / a
    return 1.0 - front * _betacf(1.0 - x, b, a) / b


def _betacf(x, a, b, iters=200):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def beta_quantile(u, a, b):
    """Inverse CDF of Beta(a,b) at u by bisection on _betainc_reg."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _betainc_reg(mid, a, b) < u:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pool_ps(m=200, a=2.0, b=8.0):
    """Deterministic heterogeneous pool: Beta(a,b) quantile grid."""
    return [beta_quantile((i + 0.5) / m, a, b) for i in range(m)]


# ---- parity digest (mirrored in rust/) ----

def fnv1a_digest(values):
    """FNV-1a 64-bit over quantized estimator values (1e-12 grid)."""
    h = 0xCBF29CE484222325
    for v in values:
        # floor(x+0.5), not round(): matches Rust f64::round half-away
        # for these nonnegative values (banker's rounding diverges)
        q = int(math.floor(v * 1e12 + 0.5))
        for byte in q.to_bytes(8, "little", signed=True):
            h ^= byte
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def parity_cases(n_cases=2400, seed=20270101):
    """Deterministic LCG cases; identical generator in Rust.

    Each case yields (chen, ipw, indicator, pass_at_k) values whose
    quantized digest must match across implementations.
    """
    state = seed & 0xFFFFFFFFFFFFFFFF

    def nxt():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) \
            & 0xFFFFFFFFFFFFFFFF
        return state >> 11

    out = []
    for _ in range(n_cases):
        n = 1 + nxt() % 32
        c = nxt() % (n + 1)
        k = 1 + nxt() % n
        t = 1 + nxt() % 20
        gamma = 0.5 + (nxt() % 50) / 100.0
        p = (nxt() % 1000) / 1000.0
        gammas = [gamma] * 20
        out.append(chen_estimator(n, c, k))
        out.append(ipw_estimator(t, k, gammas))
        out.append(indicator_estimator(t, k))
        out.append(pass_at_k(p, k))
    return out
