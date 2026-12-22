"""Plan-locked statistical guard for experiment-deciding agents.

arXiv:2612.31884 -- "Don't Let the Agent Peek: A Plan-Locked
Statistical Guard for LLM Agents That Decide A/B Tests". Claim: an
agent that extracts the analysis plan BEFORE seeing numbers, with
deterministic checks enforced against that locked plan (sample-ratio
test, segment-mix test with stratified estimate, O'Brien-Fleming-type
boundary for repeated looks, primary-metric-only shipping), cuts
false ships on classic traps (early stopping at a significant interim
look, sample ratio mismatch, secondary metric significant by chance,
Simpson's paradox) to ~0% while raising true ships; merely informing
the agent (advisory) fails under stakeholder pressure, enforcement
does not.

This module is the deterministic guard + the naive dashboard policy
it is compared against. Stdlib only, no randomness: decisions are
pure functions of the locked plan and the cumulative dashboard.
"""
import hashlib
import json
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LockedPlan:
    """Analysis plan fixed before any numbers are seen.

    Frozen: attempting to mutate a field after locking raises, which
    is the point -- the plan cannot drift toward the observed data.
    """
    primary_metric: str = "conversion"
    allocation_treatment: float = 0.5   # planned share in treatment
    alpha: float = 0.05                 # two-sided
    planned_days: int = 14
    srm_alpha: float = 0.001            # SRM / segment-mix block level
    segments: tuple = ("A", "B")

    def fingerprint(self):
        payload = json.dumps(
            {k: getattr(self, k) for k in
             ("primary_metric", "allocation_treatment", "alpha",
              "planned_days", "srm_alpha", "segments")},
            sort_keys=True, default=list)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _z_crit(alpha):
    # Acklam-style inverse normal CDF approximation is overkill;
    # bisection on erf is exact enough and stdlib-only.
    lo, hi = 0.0, 10.0
    target = 1.0 - alpha / 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def two_prop_z(x_t, n_t, x_c, n_c):
    """Pooled two-proportion z for treatment minus control."""
    if n_t == 0 or n_c == 0:
        return 0.0, 0.0
    p_t, p_c = x_t / n_t, x_c / n_c
    p = (x_t + x_c) / (n_t + n_c)
    se = math.sqrt(max(p * (1 - p), 1e-12) * (1 / n_t + 1 / n_c))
    return (p_t - p_c) / se, p_t - p_c


def chi2_sf_1df(stat):
    return math.erfc(math.sqrt(max(stat, 0.0) / 2.0))


def srm_pvalue(n_t, n_c, alloc):
    n = n_t + n_c
    if n == 0:
        return 1.0
    e_t, e_c = n * alloc, n * (1 - alloc)
    stat = (n_t - e_t) ** 2 / e_t + (n_c - e_c) ** 2 / e_c
    return chi2_sf_1df(stat)


def segment_mix_pvalue(seg_counts):
    """Chi-square test of segment x arm independence (2 segments).

    seg_counts: {segment: (n_t, n_c)}.
    """
    segs = list(seg_counts.values())
    if len(segs) != 2:
        return 1.0
    (a, b), (c, d) = segs
    n = a + b + c + d
    if n == 0 or (a + b) == 0 or (c + d) == 0 or (a + c) == 0 or (b + d) == 0:
        return 1.0
    stat = n * (a * d - b * c) ** 2 / ((a + b) * (c + d) * (a + c) * (b + d))
    return chi2_sf_1df(stat)


def stratified_effect(seg_data):
    """Inverse-variance weighted within-segment effect + z.

    seg_data: {segment: (x_t, n_t, x_c, n_c)} for the primary metric.
    """
    num = den = 0.0
    for x_t, n_t, x_c, n_c in seg_data.values():
        if n_t == 0 or n_c == 0:
            continue
        p_t, p_c = x_t / n_t, x_c / n_c
        var = p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c
        if var <= 0:
            continue
        w = 1.0 / var
        num += w * (p_t - p_c)
        den += w
    if den == 0:
        return 0.0, 0.0
    effect = num / den
    return effect, effect * math.sqrt(den)


_OBF_CACHE = {}


def _obf_constant(alpha, looks):
    """Calibrate c in u_k = c/sqrt(t_k) so the overall two-sided
    crossing probability over `looks` equally spaced looks is alpha.

    u_k = c/sqrt(t_k) for Z_k is |B(t_k)| > c for Brownian B, so c is
    found by grid DP over B increments + bisection. Using c = z_{a/2}
    instead would inflate alpha (repeated looks), which is exactly
    the peek trap this guard exists to close.
    """
    key = (alpha, looks)
    if key in _OBF_CACHE:
        return _OBF_CACHE[key]
    dx, half = 0.02, 4.0
    grid = [(-half + i * dx) for i in range(int(2 * half / dx) + 1)]
    dt = 1.0 / looks
    sd = math.sqrt(dt)

    def crossing(c):
        # density of B(t) restricted to (-c, c), propagated per look
        dens = [math.exp(-0.5 * (x / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
                if abs(x) < c else 0.0 for x in grid]
        for _ in range(looks - 1):
            new = [0.0] * len(grid)
            # convolution with N(0, dt), truncated kernel +-4 sd
            span = int(4 * sd / dx) + 1
            kern = [math.exp(-0.5 * (j * dx / sd) ** 2) for j in range(-span, span + 1)]
            ksum = sum(kern)
            kern = [k / ksum for k in kern]
            for i, x in enumerate(grid):
                if abs(x) >= c:
                    continue
                s = 0.0
                for jj, kv in enumerate(kern):
                    src = i - (jj - span)
                    if 0 <= src < len(grid):
                        s += kv * dens[src]
                new[i] = s
            dens = new
        return 1.0 - sum(dens) * dx

    lo, hi = _z_crit(alpha) * 0.8, _z_crit(alpha) * 1.6
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if crossing(mid) > alpha:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    _OBF_CACHE[key] = c
    return c


def obf_boundary(plan, day):
    """O'Brien-Fleming boundary at information fraction day/planned."""
    t = min(max(day, 1), plan.planned_days) / plan.planned_days
    return _obf_constant(plan.alpha, plan.planned_days) / math.sqrt(t)


@dataclass
class Dashboard:
    """Cumulative counts at one look.

    primary/secondary: {segment: (x_t, n_t, x_c, n_c)}.
    """
    day: int
    primary: dict
    secondary: dict = field(default_factory=dict)

    def pooled(self, metric):
        data = getattr(self, metric)
        x_t = sum(v[0] for v in data.values())
        n_t = sum(v[1] for v in data.values())
        x_c = sum(v[2] for v in data.values())
        n_c = sum(v[3] for v in data.values())
        return x_t, n_t, x_c, n_c


def naive_decision(plan, dash):
    """Plain dashboard agent: ship if ANY metric is significant at
    this look (pooled, unadjusted for repeated looks or segments)."""
    zcrit = _z_crit(plan.alpha)
    for metric in ("primary", "secondary"):
        if not getattr(dash, metric):
            continue
        z, effect = two_prop_z(*dash.pooled(metric))
        if effect > 0 and z > zcrit:
            return True, f"naive:{metric} z={z:.2f}"
    return False, "naive:no-significant-metric"


def guard_decision(plan, dash):
    """Enforced plan-locked guard. Returns (ship, reason).

    Order matters: integrity checks (SRM) block outright; segment-mix
    imbalance switches the estimand to the stratified effect; only
    the locked primary metric can ship, and only past the
    O'Brien-Fleming-type boundary for this look.
    """
    x_t, n_t, x_c, n_c = dash.pooled("primary")
    if srm_pvalue(n_t, n_c, plan.allocation_treatment) < plan.srm_alpha:
        return False, "guard:srm-block"
    seg_counts = {s: (v[1], v[3]) for s, v in dash.primary.items()}
    mix_p = segment_mix_pvalue(seg_counts)
    if mix_p < plan.srm_alpha:
        effect, z = stratified_effect(dash.primary)
        estimand = "stratified"
    else:
        z, effect = two_prop_z(x_t, n_t, x_c, n_c)
        estimand = "pooled"
    boundary = obf_boundary(plan, dash.day)
    if effect > 0 and z > boundary:
        return True, f"guard:ship {estimand} z={z:.2f}>{boundary:.2f}"
    return False, (f"guard:hold {estimand} z={z:.2f}<={boundary:.2f} "
                   f"effect={effect:+.4f}")
