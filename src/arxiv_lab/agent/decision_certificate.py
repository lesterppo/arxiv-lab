"""Budgeted evidence planning for threshold decisions over aggregates.

arXiv:2612.31172 — a tool-using agent deciding a threshold rule over
independent sources that expose only group counts can compute, by an
integer dynamic program, the strongest bounds an interval verifier
could obtain by refining selected group counts optimistically within
a request budget; if even those bounds cannot settle the threshold,
it can abstain early without losing any verdict reachable in budget.

Model (paper Sec. III-IV): disjoint groups of rows; each of m sources
supplies an interval [L_i, H_i] for its positive count in a group of
size s; the rule needs at least k of m flags per row. Sharp group
bounds are Eq. (6) via M_k of Eq. (5). The best optimistic bound
within a budget is the DP of Eq. (7) per group plus an outer budget
allocation across groups. A greedy sensing policy queries one
(group, source) count at a time; the stopping rule prunes it when
neither verdict is optimistically reachable with the remaining
budget (Theorem 3).
"""
from __future__ import annotations

INF = 10 ** 9


def m_bound(s, d, h):
    """M_h(s, d) of Eq. (5): max rows with >= h positives given
    column counts d (sorted descending internally)."""
    ds = sorted(d, reverse=True)
    best = s
    tail = sum(ds)
    for j in range(h):
        # sum of d[j:] ; maintain by subtracting ds[j-1] as j grows
        if j > 0:
            tail -= ds[j - 1]
        cand = tail // (h - j)
        if cand < best:
            best = cand
    return best


def group_bounds(s, lows, highs, k):
    """Eq. (6): [least, greatest] possible matches in one group."""
    m = len(lows)
    upper = m_bound(s, highs, k)
    lower = s - m_bound(s, [s - lo for lo in lows], m - k + 1)
    return lower, upper


def total_bounds(groups, k):
    """Sum of group endpoints. groups: list of (s, lows, highs)."""
    lo = hi = 0
    for s, lows, highs in groups:
        a, b = group_bounds(s, lows, highs, k)
        lo += a
        hi += b
    return lo, hi


def _best_score_dp(s, d, dhat, h, budget):
    """Eq. (7) DP: min over j<h, r<=budget of floor(D_m(j, r)/(h-j)),
    capped at s. d = current counts, dhat = optimistic refined
    counts (dhat <= d). Returns list best[b] for b = 0..budget
    (best score using at most b refinements in this group)."""
    m = len(d)
    # D[j][r] after processing some columns
    D = [[INF] * (budget + 1) for _ in range(h)]
    D[0][0] = 0
    for t in range(m):
        ND = [[INF] * (budget + 1) for _ in range(h)]
        for j in range(h):
            for r in range(budget + 1):
                cur = D[j][r]
                if cur >= INF:
                    continue
                # keep column t unrefined
                if cur + d[t] < ND[j][r]:
                    ND[j][r] = cur + d[t]
                # omit column t
                if j + 1 < h and cur < ND[j + 1][r]:
                    ND[j + 1][r] = cur
                # refine column t optimistically
                if r + 1 <= budget and cur + dhat[t] < ND[j][r + 1]:
                    ND[j][r + 1] = cur + dhat[t]
        D = ND
    out = []
    for b in range(budget + 1):
        best = s
        for j in range(h):
            for r in range(b + 1):
                if D[j][r] < INF:
                    cand = D[j][r] // (h - j)
                    if cand < best:
                        best = cand
        out.append(best)
    return out


def optimistic_bounds(groups, k, budget):
    """Best (max lower, min upper) endpoint obtainable by refining
    at most `budget` cells optimistically (paper Sec. IV-B).

    Positive direction: refining a cell sets L_i := H_i, i.e. in the
    failure bound d_i = s - L_i drops to s - H_i, h = m - k + 1.
    Negative direction: H_i := L_i, d_i = H_i drops to L_i, h = k.
    Outer allocation: knapsack over groups."""
    # per-group scores
    pos_scores = []  # max lower endpoint per allocation
    neg_scores = []  # min upper endpoint per allocation
    for s, lows, highs in groups:
        m = len(lows)
        failed = _best_score_dp(s, [s - lo for lo in lows],
                                [s - hi for hi in highs], m - k + 1, budget)
        pos_scores.append([s - f for f in failed])
        neg_scores.append(_best_score_dp(s, list(highs), list(lows),
                                         k, budget))
    # outer allocation, at most budget total
    best_lo = [-INF] * (budget + 1)
    best_lo[0] = 0
    best_hi = [INF] * (budget + 1)
    best_hi[0] = 0
    for gi in range(len(groups)):
        nlo = [-INF] * (budget + 1)
        nhi = [INF] * (budget + 1)
        for used in range(budget + 1):
            for b in range(budget + 1 - used):
                if best_lo[used] > -INF:
                    v = best_lo[used] + pos_scores[gi][b]
                    if v > nlo[used + b]:
                        nlo[used + b] = v
                if best_hi[used] < INF:
                    v = best_hi[used] + neg_scores[gi][b]
                    if v < nhi[used + b]:
                        nhi[used + b] = v
        best_lo, best_hi = nlo, nhi
    return max(best_lo), min(best_hi)


def verdict_of(lower, upper, tau):
    """'met' / 'below' / None (unresolved) for threshold tau."""
    if lower >= tau:
        return "met"
    if upper < tau:
        return "below"
    return None


def reachable(groups, k, tau, budget):
    """True iff some verdict is optimistically reachable in budget."""
    lo, hi = optimistic_bounds(groups, k, budget)
    return lo >= tau or hi < tau


class Lcg:
    """Portable 64-bit LCG (shared with the Rust port for parity)."""

    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next(self):
        self.state = (self.state * 6364136223846793005
                      + 1442695040888963407) & ((1 << 64) - 1)
        return self.state >> 33

    def below(self, n):
        return self.next() % n


def gen_scenario(rng):
    """One synthetic scenario: returns dict with groups (intervals),
    true column counts, true match count, k, tau.

    True binary matrix per group guarantees the true count is
    compatible with every interval; a query reveals the exact true
    count (singleton reply — disclosed simplification of the paper's
    fenced min/max reply)."""
    p = 2 + rng.below(4)          # 2..5 groups
    m = 2 + rng.below(2)          # 2..3 sources
    k = m                         # conjunction rule (paper example)
    groups, true_counts = [], []
    true_matches = 0
    n = 0
    for _ in range(p):
        s = 5 + rng.below(8)      # 5..12 rows
        density = 350 + rng.below(350)  # permille
        cols = [0] * m
        for _row in range(s):
            flags = 0
            for i in range(m):
                if rng.below(1000) < density:
                    cols[i] += 1
                    flags += 1
            if flags >= k:
                true_matches += 1
        n += s
        lows, highs = [], []
        for i in range(m):
            lo = cols[i] - rng.below(2)
            hi = cols[i] + rng.below(2)
            lows.append(max(0, lo))
            highs.append(min(s, hi))
        groups.append((s, lows, highs))
        true_counts.append(cols)
    tau = true_matches + rng.below(9) - 4
    tau = max(1, min(n, tau))
    return dict(groups=groups, true_counts=true_counts,
                true_matches=true_matches, k=k, tau=tau, n=n)


def _copy_groups(groups):
    return [(s, list(lows), list(highs)) for s, lows, highs in groups]


def run_greedy(scn, budget, use_stopping):
    """Greedy sensing: each step query the cell with the largest
    possible one-step improvement ratio toward either verdict
    (paper Sec. IV-C main policy, ratio form). With use_stopping,
    abstain as soon as neither verdict is optimistically reachable
    within the remaining budget (Theorem 3). Returns
    (verdict_or_'abstain', requests_used)."""
    groups = _copy_groups(scn["groups"])
    k, tau = scn["k"], scn["tau"]
    queried = set()
    used = 0
    while True:
        lo, hi = total_bounds(groups, k)
        v = verdict_of(lo, hi, tau)
        if v is not None:
            return v, used
        remaining = budget - used
        if remaining <= 0:
            return "abstain", used
        if use_stopping and not reachable(groups, k, tau, remaining):
            return "abstain", used
        # pick greedy cell
        best_cell, best_score = None, -1.0
        for gi, (s, lows, highs) in enumerate(groups):
            for i in range(len(lows)):
                if (gi, i) in queried or lows[i] == highs[i]:
                    continue
                # optimistic positive: L_i := H_i
                saved = lows[i]
                lows[i] = highs[i]
                lo2, _ = total_bounds(groups, k)
                lows[i] = saved
                gain = lo2 - lo
                # optimistic negative: H_i := L_i
                saved_h = highs[i]
                highs[i] = lows[i]
                _, hi2 = total_bounds(groups, k)
                highs[i] = saved_h
                drop = hi - hi2
                score = max(gain / max(1, tau - lo),
                            drop / max(1, hi - tau + 1))
                if score > best_score:
                    best_score, best_cell = score, (gi, i)
        if best_cell is None:
            return "abstain", used
        gi, i = best_cell
        queried.add(best_cell)
        c = scn["true_counts"][gi][i]
        s, lows, highs = groups[gi]
        lows[i] = highs[i] = c
        used += 1
