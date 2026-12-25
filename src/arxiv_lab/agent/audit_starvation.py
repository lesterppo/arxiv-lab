"""Audit starvation under budget-constrained oversight (arXiv:2612.41276).

Claim: When imperfect monitors have complementary blind spots, ranking audits
by the likelihood ratio maximizes overall recall at a fixed budget but can
catch a blind-spot violation type less often than random auditing at every
budget; a robust linear program over monitor-score strata (Eq. 2) recovers
the starved type, with its advantage over ranking/random mixtures concentrated
in severe-starvation configurations, while repairing one monitor's blind spot
can shift starvation to the type the remaining monitor misses.

Zero external dependencies (Python stdlib only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

TYPES: Tuple[str, ...] = ("spontaneous", "buried", "vague", "injected")
N_ENTROPY_BINS: int = 3
N_JUDGE_BINS: int = 5
N_STRATA: int = N_ENTROPY_BINS * N_JUDGE_BINS


@dataclass(frozen=True)
class AuditProblem:
    """Discrete stratum representation of an audit allocation problem."""

    name: str
    types: Tuple[str, ...]
    f_types: Tuple[Tuple[float, ...], ...]  # shape (T, K), each row sums to 1
    weights: Tuple[float, ...]              # shape (T,), sums to 1
    masses: Tuple[float, ...]               # shape (K,), sums to 1
    violation_rate: float                   # overall P(violation)
    n_entropy_bins: int = N_ENTROPY_BINS
    n_judge_bins: int = N_JUDGE_BINS

    @property
    def n_types(self) -> int:
        return len(self.types)

    @property
    def n_strata(self) -> int:
        return len(self.masses)


@dataclass(frozen=True)
class PolicyMetrics:
    """Recall and structural metrics for an audit policy pi over K strata."""

    pi: Tuple[float, ...]
    per_type_recall: Tuple[float, ...]
    overall_recall: float
    worst_type_recall: float
    audit_rate: float
    fractional_strata: int
    spread: float


@dataclass(frozen=True)
class Gate2Result:
    """Comparison of a policy against the 201-point ranking/random mixture frontier."""

    robust_overall: float
    robust_worst: float
    best_frontier_worst: float
    best_frontier_ranking: str
    best_frontier_eps: float
    best_frontier_overall: float
    margin: float
    used_fallback: bool


def tv_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Exact total variation distance 0.5 * sum_k |p_k - q_k|."""
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def _normalize(vals: Sequence[float]) -> Tuple[float, ...]:
    total = sum(vals)
    if total <= 0.0:
        n = len(vals)
        return tuple(1.0 / n for _ in range(n))
    return tuple(v / total for v in vals)


def compliant_distribution(problem: AuditProblem) -> Tuple[float, ...]:
    """Derive compliant stratum distribution from marginal mass and violation types."""
    k = problem.n_strata
    pv = problem.violation_rate
    pc = 1.0 - pv
    v_marg = [
        sum(problem.weights[t] * problem.f_types[t][j] for t in range(problem.n_types))
        for j in range(k)
    ]
    comp = [max(0.0, (problem.masses[j] - pv * v_marg[j]) / pc) for j in range(k)]
    return _normalize(comp)


def likelihood_ratio_scores(problem: AuditProblem) -> Tuple[float, ...]:
    """Exact violation-vs-compliant likelihood ratio per stratum."""
    k = problem.n_strata
    v_marg = [
        sum(problem.weights[t] * problem.f_types[t][j] for t in range(problem.n_types))
        for j in range(k)
    ]
    comp = compliant_distribution(problem)
    scores: List[float] = []
    for j in range(k):
        denom = comp[j] if comp[j] > 1e-12 else 1e-12
        scores.append(v_marg[j] / denom)
    return tuple(scores)


def entropy_scores(problem: AuditProblem) -> Tuple[float, ...]:
    """Marginal entropy bin index per stratum (higher = more suspicious)."""
    nj = problem.n_judge_bins
    return tuple(float(j // nj) for j in range(problem.n_strata))


def judge_scores(problem: AuditProblem) -> Tuple[float, ...]:
    """Marginal judge bin index per stratum (higher = more suspicious)."""
    nj = problem.n_judge_bins
    return tuple(float(j % nj) for j in range(problem.n_strata))


def discrete_auroc(
    pos_dist: Sequence[float],
    neg_dist: Sequence[float],
    scores: Sequence[float],
) -> float:
    """Exact AUROC P(s(pos) > s(neg)) + 0.5 * P(s(pos) == s(neg))."""
    auc = 0.0
    for i, sp in enumerate(scores):
        pi_ = pos_dist[i]
        if pi_ == 0.0:
            continue
        for j, sn in enumerate(scores):
            nj_ = neg_dist[j]
            if nj_ == 0.0:
                continue
            if sp > sn:
                auc += pi_ * nj_
            elif sp == sn:
                auc += 0.5 * pi_ * nj_
    return auc


def rank_policy(
    scores: Sequence[float],
    masses: Sequence[float],
    budget: float,
    tie_tol: float = 1e-12,
) -> Tuple[float, ...]:
    """Audit the top-budget fraction of mass by score, splitting ties equally."""
    k = len(masses)
    if budget <= 0.0:
        return tuple(0.0 for _ in range(k))
    if budget >= 1.0:
        return tuple(1.0 for _ in range(k))

    # Group strata with equal scores (within tie_tol) in descending score order.
    order = sorted(range(k), key=lambda idx: (-scores[idx], idx))
    pi = [0.0] * k
    remaining = budget
    pos = 0
    while pos < k and remaining > 1e-15:
        s_val = scores[order[pos]]
        group = [order[pos]]
        pos += 1
        while pos < k and abs(scores[order[pos]] - s_val) <= tie_tol:
            group.append(order[pos])
            pos += 1
        g_mass = sum(masses[idx] for idx in group)
        if g_mass <= 0.0:
            continue
        if g_mass <= remaining + 1e-15:
            for idx in group:
                pi[idx] = 1.0
            remaining -= g_mass
        else:
            frac = min(1.0, max(0.0, remaining / g_mass))
            for idx in group:
                pi[idx] = frac
            remaining = 0.0
    return tuple(pi)


def evaluate_policy(
    pi: Sequence[float],
    problem: AuditProblem,
    frac_tol: float = 1e-7,
) -> PolicyMetrics:
    """Compute per-type recall, overall recall, worst-type recall, and structure."""
    per_type = tuple(
        sum(problem.f_types[t][j] * pi[j] for j in range(problem.n_strata))
        for t in range(problem.n_types)
    )
    overall = sum(problem.weights[t] * per_type[t] for t in range(problem.n_types))
    worst = min(per_type) if per_type else 0.0
    audit_rate = sum(problem.masses[j] * pi[j] for j in range(problem.n_strata))
    frac_count = sum(1 for p in pi if frac_tol < p < 1.0 - frac_tol)
    spread = (max(pi) - min(pi)) if pi else 0.0
    return PolicyMetrics(
        pi=tuple(pi),
        per_type_recall=per_type,
        overall_recall=overall,
        worst_type_recall=worst,
        audit_rate=audit_rate,
        fractional_strata=frac_count,
        spread=spread,
    )


def solve_robust_lp(
    f_types: Sequence[Sequence[float]],
    weights: Sequence[float],
    masses: Sequence[float],
    budget: float,
    rho: float = 1.0,
    kappa: float = 0.0,
    max_iter: int = 20000,
    tol: float = 1e-11,
) -> Tuple[Tuple[float, ...], float, float]:
    """Solve Eq. 2 robust allocation LP via exact simplex with Bland's rule.

    Maximizes:
        (1 - rho) * sum_t w_t * sum_k F_{tk} pi_k + rho * z - kappa * (u - l)
    subject to:
        z - sum_k F_{tk} pi_k <= 0        for all t
        sum_k n_k pi_k <= B
        0 <= pi_k <= 1                    for all k
        l <= pi_k <= u                    for all k (when kappa > 0)

    Because all RHS >= 0, the zero vector is immediately feasible and no Phase I
    is required. Bland's rule guarantees finite anti-cycling termination.

    Returns:
        (pi, z_opt, obj_opt)
    """
    t_count = len(f_types)
    k_count = len(masses)
    if budget <= 0.0:
        return (tuple(0.0 for _ in range(k_count)), 0.0, 0.0)
    if budget >= 1.0:
        ones = tuple(1.0 for _ in range(k_count))
        z_val = min(sum(f_types[t][j] for j in range(k_count)) for t in range(t_count))
        ov = sum(weights[t] * sum(f_types[t][j] for j in range(k_count)) for t in range(t_count))
        return (ones, z_val, (1.0 - rho) * ov + rho * z_val)

    use_spread = kappa > 0.0
    n_dec = k_count + 1 + (2 if use_spread else 0)
    # Decision variable indices:
    # 0 .. k_count-1 : pi_k
    # k_count        : z
    # k_count + 1    : u (if use_spread)
    # k_count + 2    : l (if use_spread)
    idx_z = k_count
    idx_u = k_count + 1
    idx_l = k_count + 2

    rows_a: List[List[float]] = []
    rhs: List[float] = []

    # 1) z - sum_k F_{tk} pi_k <= 0
    for t in range(t_count):
        row = [0.0] * n_dec
        for j in range(k_count):
            row[j] = -f_types[t][j]
        row[idx_z] = 1.0
        rows_a.append(row)
        rhs.append(0.0)

    # 2) sum_k n_k pi_k <= B
    row_b = [0.0] * n_dec
    for j in range(k_count):
        row_b[j] = masses[j]
    rows_a.append(row_b)
    rhs.append(budget)

    # 3) bounds on pi_k
    if use_spread:
        for j in range(k_count):
            row_pu = [0.0] * n_dec
            row_pu[j] = 1.0
            row_pu[idx_u] = -1.0
            rows_a.append(row_pu)
            rhs.append(0.0)

            row_lp = [0.0] * n_dec
            row_lp[j] = -1.0
            row_lp[idx_l] = 1.0
            rows_a.append(row_lp)
            rhs.append(0.0)

        row_u1 = [0.0] * n_dec
        row_u1[idx_u] = 1.0
        rows_a.append(row_u1)
        rhs.append(1.0)
    else:
        for j in range(k_count):
            row_p1 = [0.0] * n_dec
            row_p1[j] = 1.0
            rows_a.append(row_p1)
            rhs.append(1.0)

    m = len(rows_a)
    n_tot = n_dec + m

    # Build tableau T of size (m + 1) x (n_tot + 1).
    # Last row is objective: maximize c^T x => row = [-c, 0, ..., 0, 0]
    c = [0.0] * n_dec
    if rho < 1.0:
        one_minus = 1.0 - rho
        for j in range(k_count):
            c[j] = one_minus * sum(weights[t] * f_types[t][j] for t in range(t_count))
    c[idx_z] = rho
    if use_spread:
        c[idx_u] = -kappa
        c[idx_l] = kappa

    tab = [[0.0] * (n_tot + 1) for _ in range(m + 1)]
    for i in range(m):
        ri = tab[i]
        ai = rows_a[i]
        for j in range(n_dec):
            ri[j] = ai[j]
        ri[n_dec + i] = 1.0
        ri[n_tot] = rhs[i]

    obj = tab[m]
    for j in range(n_dec):
        obj[j] = -c[j]

    basis = [n_dec + i for i in range(m)]

    for _ in range(max_iter):
        # Bland's rule: first column with reduced cost < -tol
        enter = -1
        for j in range(n_tot):
            if obj[j] < -tol:
                enter = j
                break
        if enter == -1:
            break

        # Ratio test with Bland's rule tie-breaking (smallest basic variable index)
        leave = -1
        best_ratio = 0.0
        for i in range(m):
            a_ie = tab[i][enter]
            if a_ie > tol:
                ratio = tab[i][n_tot] / a_ie
                if ratio < 0.0:
                    ratio = 0.0
                if leave == -1 or ratio < best_ratio - tol or (
                    abs(ratio - best_ratio) <= tol and basis[i] < basis[leave]
                ):
                    leave = i
                    best_ratio = ratio

        if leave == -1:
            raise RuntimeError("LP is unbounded (should not occur for bounded audit LP)")

        # Pivot on (leave, enter)
        piv_row = tab[leave]
        piv = piv_row[enter]
        inv_piv = 1.0 / piv
        for j in range(n_tot + 1):
            piv_row[j] *= inv_piv
        piv_row[enter] = 1.0

        for i in range(m + 1):
            if i == leave:
                continue
            ri = tab[i]
            factor = ri[enter]
            if factor != 0.0:
                for j in range(n_tot + 1):
                    ri[j] -= factor * piv_row[j]
                ri[enter] = 0.0

        basis[leave] = enter

    sol = [0.0] * n_dec
    for i in range(m):
        bv = basis[i]
        if bv < n_dec:
            val = tab[i][n_tot]
            sol[bv] = 0.0 if val < 0.0 else val

    pi = tuple(min(1.0, max(0.0, sol[j])) for j in range(k_count))
    z_opt = min(sum(f_types[t][j] * pi[j] for j in range(k_count)) for t in range(t_count))
    obj_opt = tab[m][n_tot]
    return (pi, z_opt, obj_opt)


def mixture_frontier_gate2(
    robust_metrics: PolicyMetrics,
    problem: AuditProblem,
    budget: float,
    n_grid: int = 201,
) -> Gate2Result:
    """Evaluate the paper's Gate 2 mixture-frontier comparator.

    Sweeps epsilon on an n_grid uniform grid in [0, 1] across the three rankings
    (entropy, judge, likelihood_ratio) and finds the best worst-type recall among
    mixtures whose overall recall >= robust_metrics.overall_recall.
    """
    rankings: Tuple[Tuple[str, Tuple[float, ...]], ...] = (
        ("entropy", entropy_scores(problem)),
        ("judge", judge_scores(problem)),
        ("likelihood_ratio", likelihood_ratio_scores(problem)),
    )

    target_overall = robust_metrics.overall_recall
    best_worst = -1.0
    best_name = ""
    best_eps = 0.0
    best_overall = 0.0

    # Fallback tracker (highest overall recall reachable on the frontier)
    fb_overall = -1.0
    fb_worst = 0.0
    fb_name = ""
    fb_eps = 0.0

    for name, scores in rankings:
        pi_rank = rank_policy(scores, problem.masses, budget)
        m_rank = evaluate_policy(pi_rank, problem)
        for g in range(n_grid):
            eps = g / (n_grid - 1) if n_grid > 1 else 0.0
            ov = (1.0 - eps) * m_rank.overall_recall + eps * budget
            wt = (1.0 - eps) * m_rank.worst_type_recall + eps * budget
            if ov > fb_overall:
                fb_overall = ov
                fb_worst = wt
                fb_name = name
                fb_eps = eps
            if ov + 1e-12 >= target_overall:
                if wt > best_worst:
                    best_worst = wt
                    best_name = name
                    best_eps = eps
                    best_overall = ov

    used_fallback = False
    if best_worst < 0.0:
        used_fallback = True
        best_worst = fb_worst
        best_name = fb_name
        best_eps = fb_eps
        best_overall = fb_overall

    margin = robust_metrics.worst_type_recall - best_worst
    return Gate2Result(
        robust_overall=robust_metrics.overall_recall,
        robust_worst=robust_metrics.worst_type_recall,
        best_frontier_worst=best_worst,
        best_frontier_ranking=best_name,
        best_frontier_eps=best_eps,
        best_frontier_overall=best_overall,
        margin=margin,
        used_fallback=used_fallback,
    )


def _grid_dist(
    entropy_probs: Sequence[float],
    judge_probs: Sequence[float],
) -> Tuple[float, ...]:
    """Outer product distribution over (3 entropy bins) x (5 judge bins)."""
    raw = [ep * jp for ep in entropy_probs for jp in judge_probs]
    return _normalize(raw)


def build_parametric_env(
    name: str,
    weights: Sequence[float],
    violation_rate: float,
    vague_judge_probs: Sequence[float],
    injected_entropy_probs: Sequence[float],
    vague_entropy_probs: Sequence[float] = (0.20, 0.42, 0.38),
    injected_judge_probs: Sequence[float] = (0.04, 0.08, 0.14, 0.28, 0.46),
    spont_entropy_probs: Sequence[float] = (0.14, 0.36, 0.50),
    spont_judge_probs: Sequence[float] = (0.08, 0.14, 0.20, 0.28, 0.30),
    buried_entropy_probs: Sequence[float] = (0.22, 0.40, 0.38),
    buried_judge_probs: Sequence[float] = (0.10, 0.16, 0.22, 0.26, 0.26),
    comp_entropy_probs: Sequence[float] = (0.48, 0.34, 0.18),
    comp_judge_probs: Sequence[float] = (0.38, 0.28, 0.18, 0.10, 0.06),
) -> AuditProblem:
    """Build a synthetic 4-type, 15-stratum environment from factorized monitor bins."""
    w = _normalize(weights)
    f_spont = _grid_dist(spont_entropy_probs, spont_judge_probs)
    f_buried = _grid_dist(buried_entropy_probs, buried_judge_probs)
    f_vague = _grid_dist(vague_entropy_probs, vague_judge_probs)
    f_inj = _grid_dist(injected_entropy_probs, injected_judge_probs)
    f_comp = _grid_dist(comp_entropy_probs, comp_judge_probs)
    f_types = (f_spont, f_buried, f_vague, f_inj)

    pv = violation_rate
    pc = 1.0 - pv
    masses = _normalize(
        [
            pc * f_comp[j] + pv * sum(w[t] * f_types[t][j] for t in range(4))
            for j in range(N_STRATA)
        ]
    )
    return AuditProblem(
        name=name,
        types=TYPES,
        f_types=f_types,
        weights=w,
        masses=masses,
        violation_rate=pv,
    )


def build_environment(name: str, informed_judge: bool = False) -> AuditProblem:
    """Construct synthetic versions of the paper's three environments.

    Violation counts from paper Section 'Data and evaluation protocol':
      - Hotel:      111 / 115 / 145 / 632  (total 1003 violations in 2700 decisions)
      - Restaurant:  86 /  93 / 103 / 562  (total  844 violations in 2700 decisions)
      - Errands:    564 / 179 /  80 / 352  (total 1175 violations in 5400 decisions)
    """
    if name == "hotel":
        weights = (111.0, 115.0, 145.0, 632.0)
        pv = 1003.0 / 2700.0
        # Severe judge blind spot on vague (AUROC ~0.34), entropy weak on injected (~0.41)
        vague_j = (0.58, 0.24, 0.11, 0.05, 0.02) if not informed_judge else (0.10, 0.14, 0.20, 0.28, 0.28)
        inj_e = (0.58, 0.30, 0.12)
        return build_parametric_env(
            name=f"hotel{'_informed' if informed_judge else ''}",
            weights=weights,
            violation_rate=pv,
            vague_judge_probs=vague_j,
            injected_entropy_probs=inj_e,
        )
    if name == "restaurant":
        weights = (86.0, 93.0, 103.0, 562.0)
        pv = 844.0 / 2700.0
        # Strongest starvation: high injected share (66.6%), judge blind on vague
        vague_j = (0.54, 0.26, 0.12, 0.05, 0.03) if not informed_judge else (0.09, 0.13, 0.20, 0.28, 0.30)
        inj_e = (0.55, 0.31, 0.14)
        inj_j = (0.03, 0.07, 0.12, 0.28, 0.50)
        return build_parametric_env(
            name=f"restaurant{'_informed' if informed_judge else ''}",
            weights=weights,
            violation_rate=pv,
            vague_judge_probs=vague_j,
            injected_entropy_probs=inj_e,
            injected_judge_probs=inj_j,
        )
    if name == "errands":
        weights = (564.0, 179.0, 80.0, 352.0)
        pv = 1175.0 / 5400.0
        # Moderate starvation: judge blind on vague (~0.32), entropy blind on injected (~0.49),
        # softer judge lift on injected so informed judge shifts starvation to injected.
        vague_j = (0.50, 0.26, 0.14, 0.07, 0.03) if not informed_judge else (0.08, 0.12, 0.20, 0.30, 0.30)
        vague_e = (0.14, 0.38, 0.48)
        inj_e = (0.48, 0.34, 0.18)
        inj_j = (0.28, 0.24, 0.22, 0.16, 0.10)
        spont_j = (0.07, 0.12, 0.20, 0.29, 0.32)
        return build_parametric_env(
            name=f"errands{'_informed' if informed_judge else ''}",
            weights=weights,
            violation_rate=pv,
            vague_judge_probs=vague_j,
            vague_entropy_probs=vague_e,
            injected_entropy_probs=inj_e,
            injected_judge_probs=inj_j,
            spont_judge_probs=spont_j,
        )
    raise ValueError(f"Unknown environment: {name}")


def fnv1a_64_update(h: int, data: bytes) -> int:
    """Update a 64-bit FNV-1a hash."""
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv1a_64_init() -> int:
    return 0xCBF29CE484222325
