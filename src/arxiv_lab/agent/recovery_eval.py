"""Recovery-method evaluation diagnostics for tool-using agents.

Implements the deterministic core of arXiv:2612.34839 ("Same Agent, Different
Conclusion: Why Recovery-Method Evaluation Is Underspecified", Xing et al.,
2026-12-21):

    Every recovery comparison depends on two pre-run coordinates:
    (1) alpha in {0, 1}, whether the scoring rule reads extra emitted calls
        (Proposition 1: call-sensitive rules can only hold or reduce score when
        recovery appends non-gold calls, turning C0 == G episodes wrong under
        exact match); and
    (2) lambda >= 0, the accuracy-vs-token exchange rate per 10^4 tokens
        (Proposition 2: the reordering bound lambda* bounds the first price at
        which V_k(lambda) leaves the cheapest most-accurate method, and the
        ratio-normalized score E_k(r) = a_k / (1 + r * t_k / C_max) cannot
        imply a price above 10^4 * a_k / t_k).

Pure stdlib, deterministic, zero network calls at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Known scoring rules from Table 1 of arXiv:2612.34839.
# alpha = 1 means extra emitted calls can reduce the score; alpha = 0 means
# the score reads final state/answer/outcome only.
RULE_ALPHA: Dict[str, int] = {
    "bfcl_ast": 1,
    "geoagentbench_tool_selection": 1,
    "exact_match": 1,
    "precision": 1,
    "bfcl_multi_turn": 0,
    "geoagentbench_parameter_accuracy": 0,
    "tau2_bench_action_check": 0,
    "toolfailbench_outcome": 0,
}

# Paper-reported token-cost window from Section 4.3 / Appendix I.
DEFAULT_WINDOW_LO = 0.05
DEFAULT_WINDOW_HI = 0.60
DEFAULT_WINDOW_STEPS = 2201
TOKEN_UNIT = 10_000.0


@dataclass(frozen=True)
class MethodStats:
    """Summary metrics for a recovery method on a benchmark panel."""

    name: str
    accuracy: float
    tokens: float


@dataclass(frozen=True)
class HullVertex:
    """A vertex on the upper-left convex hull of the (tokens, accuracy) plane."""

    name: str
    accuracy: float
    tokens: float
    lam_lo: float
    lam_hi: Optional[float]  # None means +infinity


class SplitMix64:
    """Deterministic 64-bit PRNG matching the Rust port bit-for-bit."""

    _MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self.state = seed & self._MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self._MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self._MASK
        return (z ^ (z >> 31)) & self._MASK

    def next_f64(self) -> float:
        """Uniform float in [0, 1) using top 53 bits."""
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def next_range_usize(self, upper: int) -> int:
        if upper <= 0:
            raise ValueError("upper must be positive")
        return self.next_u64() % upper


def multiset_counts(calls: Iterable[int]) -> Dict[int, int]:
    """Return call multiplicities as a dict mapping call_id -> count."""
    counts: Dict[int, int] = {}
    for c in calls:
        counts[c] = counts.get(c, 0) + 1
    return counts


def matched_and_extra(emitted: Sequence[int], gold: Sequence[int]) -> Tuple[int, int]:
    """Compute (m, u) = (|C intersect G|, |C - G|) for call multisets."""
    c_map = multiset_counts(emitted)
    g_map = multiset_counts(gold)
    m = 0
    u = 0
    for k, cv in c_map.items():
        gv = g_map.get(k, 0)
        if cv <= gv:
            m += cv
        else:
            m += gv
            u += cv - gv
    return m, u


def score_exact_match(emitted: Sequence[int], gold: Sequence[int]) -> int:
    """Exact multiset match: 1[m == |G|] * 1[u == 0]."""
    m, u = matched_and_extra(emitted, gold)
    return 1 if (m == len(gold) and u == 0) else 0


def score_precision(emitted: Sequence[int], gold: Sequence[int]) -> float:
    """Call multiset precision: m / (m + u), or 0.0 if emitted is empty."""
    m, u = matched_and_extra(emitted, gold)
    denom = m + u
    return (m / denom) if denom > 0 else 0.0


def score_f1(emitted: Sequence[int], gold: Sequence[int]) -> float:
    """Call multiset F1: 2m / (|C| + |G|)."""
    m, _ = matched_and_extra(emitted, gold)
    denom = len(emitted) + len(gold)
    return (2.0 * m / denom) if denom > 0 else 0.0


def classify_rule_alpha(rule_name: str) -> int:
    """Return alpha in {0, 1} for a known scoring rule name."""
    key = rule_name.strip().lower()
    if key not in RULE_ALPHA:
        raise ValueError(f"Unknown scoring rule: {rule_name!r}")
    return RULE_ALPHA[key]


def check_prop1(
    c0: Sequence[int],
    delta: Sequence[int],
    gold: Sequence[int],
) -> Dict[str, object]:
    """Verify Proposition 1 (call-sensitive scoring rules) on one episode.

    Returns counts before and after appending recovery calls delta, whether the
    saturation hypothesis (C intersect G == C0 intersect G) holds, whether u
    increased by exactly |delta|, and exact-match / precision changes.
    """
    emitted = list(c0) + list(delta)
    m0, u0 = matched_and_extra(c0, gold)
    m1, u1 = matched_and_extra(emitted, gold)
    s0_exact = 1 if (m0 == len(gold) and u0 == 0) else 0
    s1_exact = 1 if (m1 == len(gold) and u1 == 0) else 0
    s0_prec = (m0 / (m0 + u0)) if (m0 + u0) > 0 else 0.0
    s1_prec = (m1 / (m1 + u1)) if (m1 + u1) > 0 else 0.0
    c0_equals_gold = m0 == len(gold) and u0 == 0
    hypothesis_holds = m1 == m0
    exact_identity = (u1 == u0 + len(delta)) if hypothesis_holds else True
    monotone_ok = (s1_exact <= s0_exact and s1_prec <= s0_prec + 1e-12) if hypothesis_holds else True
    return {
        "m0": m0,
        "u0": u0,
        "m1": m1,
        "u1": u1,
        "delta_len": len(delta),
        "hypothesis_holds": hypothesis_holds,
        "exact_identity": exact_identity,
        "monotone_ok": monotone_ok,
        "c0_equals_gold": c0_equals_gold,
        "s0_exact": s0_exact,
        "s1_exact": s1_exact,
        "s0_prec": s0_prec,
        "s1_prec": s1_prec,
        "inverted_exact": bool(c0_equals_gold and len(delta) > 0 and s0_exact == 1 and s1_exact == 0),
    }


def dual_score_episodes(
    episodes: Sequence[Tuple[Sequence[int], Sequence[int], Sequence[int]]],
    rule: str = "exact_match",
) -> Dict[str, object]:
    """Score identical (c0, delta, gold) episodes with recovery counted vs removed.

    Verifies the zero-residual identity from Section 3.2 for exact_match:
        counted_correct == removed_correct - inverted_correct
    """
    n = len(episodes)
    counted_exact = 0
    removed_exact = 0
    triggered = 0
    inverted = 0
    rescued = 0
    counted_prec_sum = 0.0
    removed_prec_sum = 0.0
    total_calls_removed = 0
    total_calls_counted = 0

    for c0, delta, gold in episodes:
        emitted = list(c0) + list(delta)
        total_calls_removed += len(c0)
        total_calls_counted += len(emitted)
        if len(delta) > 0:
            triggered += 1
        s0 = score_exact_match(c0, gold)
        s1 = score_exact_match(emitted, gold)
        removed_exact += s0
        counted_exact += s1
        if s0 == 1 and s1 == 0:
            inverted += 1
        if s0 == 0 and s1 == 1:
            rescued += 1
        removed_prec_sum += score_precision(c0, gold)
        counted_prec_sum += score_precision(emitted, gold)

    residual = counted_exact - (removed_exact - inverted + rescued)
    if rule == "exact_match":
        counted_score = (counted_exact / n) if n else 0.0
        removed_score = (removed_exact / n) if n else 0.0
    elif rule == "precision":
        counted_score = (counted_prec_sum / n) if n else 0.0
        removed_score = (removed_prec_sum / n) if n else 0.0
    else:
        raise ValueError(f"Unsupported dual-score rule: {rule!r}")

    return {
        "n": n,
        "triggered": triggered,
        "removed_exact": removed_exact,
        "counted_exact": counted_exact,
        "inverted": inverted,
        "rescued": rescued,
        "residual": residual,
        "removed_score": removed_score,
        "counted_score": counted_score,
        "total_calls_removed": total_calls_removed,
        "total_calls_counted": total_calls_counted,
    }


def policy_pi_sigma_alpha(alpha: int) -> str:
    """Scorer-aware repair gate pi_{sigma, alpha} from Section 3.1."""
    if alpha not in (0, 1):
        raise ValueError("alpha must be 0 or 1")
    return "decline_repair" if alpha == 1 else "repair_ladder_full"


def additive_value(accuracy: float, tokens: float, lam: float) -> float:
    """V_k(lambda) = a_k - lambda * t_k / 10^4 (Equation 2)."""
    return accuracy - lam * (tokens / TOKEN_UNIT)


def ratio_value(accuracy: float, tokens: float, r: float, c_max: float) -> float:
    """E_k(r) = a_k / (1 + r * t_k / C_max) (Appendix I)."""
    if c_max <= 0.0:
        raise ValueError("c_max must be positive")
    return accuracy / (1.0 + r * (tokens / c_max))


def implied_ratio_price(accuracy: float, tokens: float, r: float, c_max: float) -> float:
    """p_k(r) = 10^4 * a_k * r / (C_max + r * t_k) (Appendix I)."""
    denom = c_max + r * tokens
    if denom <= 0.0:
        raise ValueError("denominator must be positive")
    return (TOKEN_UNIT * accuracy * r) / denom


def ratio_price_cap(accuracy: float, tokens: float) -> float:
    """Upper bound on implied token price: 10^4 * a_k / t_k (Appendix I)."""
    if tokens <= 0.0:
        return float("inf")
    return TOKEN_UNIT * accuracy / tokens


def match_additive_to_ratio(
    accuracy: float,
    tokens: float,
    lam: float,
    c_max: float,
) -> Optional[float]:
    """Return r* such that p_k(r*) == lambda, or None if lambda >= 10^4 * a_k / t_k."""
    denom = TOKEN_UNIT * accuracy - lam * tokens
    if denom <= 0.0:
        return None
    return (lam * c_max) / denom


def _is_better_winner(
    score_cand: float,
    tokens_cand: float,
    name_cand: str,
    score_best: float,
    tokens_best: float,
    name_best: str,
    tol: float = 1e-12,
) -> bool:
    """Higher score wins; ties break toward lower tokens, then name."""
    if score_cand > score_best + tol:
        return True
    if score_best > score_cand + tol:
        return False
    if tokens_cand < tokens_best - tol:
        return True
    if tokens_best < tokens_cand - tol:
        return False
    return name_cand < name_best


def recommend_additive(methods: Sequence[MethodStats], lam: float) -> str:
    """Return k*(alpha, lambda) maximizing V_k(lambda), breaking ties to cheaper."""
    if not methods:
        raise ValueError("methods must be non-empty")
    best = methods[0]
    best_v = additive_value(best.accuracy, best.tokens, lam)
    for m in methods[1:]:
        v = additive_value(m.accuracy, m.tokens, lam)
        if _is_better_winner(v, m.tokens, m.name, best_v, best.tokens, best.name):
            best = m
            best_v = v
    return best.name


def recommend_ratio(
    methods: Sequence[MethodStats],
    r: float,
    c_max: Optional[float] = None,
) -> str:
    """Return method maximizing E_k(r), breaking ties to cheaper."""
    if not methods:
        raise ValueError("methods must be non-empty")
    if c_max is None:
        c_max = max(m.tokens for m in methods)
    best = methods[0]
    best_e = ratio_value(best.accuracy, best.tokens, r, c_max)
    for m in methods[1:]:
        e = ratio_value(m.accuracy, m.tokens, r, c_max)
        if _is_better_winner(e, m.tokens, m.name, best_e, best.tokens, best.name):
            best = m
            best_e = e
    return best.name


def pick_k_acc(methods: Sequence[MethodStats]) -> MethodStats:
    """Cheapest method among those tied for highest accuracy."""
    if not methods:
        raise ValueError("methods must be non-empty")
    best = methods[0]
    for m in methods[1:]:
        if _is_better_winner(m.accuracy, m.tokens, m.name, best.accuracy, best.tokens, best.name):
            best = m
    return best


def pick_k_cheap(methods: Sequence[MethodStats]) -> MethodStats:
    """Cheapest method overall (ties broken by highest accuracy, then name)."""
    if not methods:
        raise ValueError("methods must be non-empty")
    best = methods[0]
    for m in methods[1:]:
        if m.tokens < best.tokens - 1e-12:
            best = m
        elif abs(m.tokens - best.tokens) <= 1e-12:
            if m.accuracy > best.accuracy + 1e-12:
                best = m
            elif abs(m.accuracy - best.accuracy) <= 1e-12 and m.name < best.name:
                best = m
    return best


def reordering_bound(methods: Sequence[MethodStats]) -> Dict[str, object]:
    """Compute Proposition 2 reordering bound lambda* (Equation 4)."""
    k_acc = pick_k_acc(methods)
    k_cheap = pick_k_cheap(methods)
    if k_acc.name == k_cheap.name or abs(k_acc.tokens - k_cheap.tokens) <= 1e-12:
        return {
            "k_acc": k_acc.name,
            "k_cheap": k_cheap.name,
            "lambda_star": None,
            "price_independent": True,
        }
    lam_star = ((k_acc.accuracy - k_cheap.accuracy) * TOKEN_UNIT) / (k_acc.tokens - k_cheap.tokens)
    return {
        "k_acc": k_acc.name,
        "k_cheap": k_cheap.name,
        "lambda_star": lam_star,
        "price_independent": False,
    }


def upper_left_hull(methods: Sequence[MethodStats]) -> List[HullVertex]:
    """Compute the exact upper-left convex hull of (tokens, accuracy).

    Returns vertices ordered from highest accuracy (smallest lambda, starting at
    0.0) to cheapest (largest lambda, ending at None = +infinity). Every vertex
    returned is recommended on its non-empty [lam_lo, lam_hi] interval.
    """
    if not methods:
        raise ValueError("methods must be non-empty")

    # Group by identical tokens, keeping best accuracy (tie-break by name).
    best_by_t: Dict[float, MethodStats] = {}
    for m in sorted(methods, key=lambda x: (x.tokens, -x.accuracy, x.name)):
        if m.tokens not in best_by_t:
            best_by_t[m.tokens] = m

    # Walk from cheapest to most expensive; keep strictly increasing accuracy.
    candidates: List[MethodStats] = []
    max_acc_seen = -1e100
    for t in sorted(best_by_t.keys()):
        m = best_by_t[t]
        if m.accuracy > max_acc_seen + 1e-12:
            candidates.append(m)
            max_acc_seen = m.accuracy

    # Andrew's upper-hull pruning: slopes (da / dt) must strictly decrease as t grows.
    # For three points p1 < p2 < p3 in tokens, p2 is dominated if slope(p1, p2) <= slope(p2, p3).
    hull: List[MethodStats] = []
    for m in candidates:
        while len(hull) >= 2:
            p1, p2 = hull[-2], hull[-1]
            s12 = (p2.accuracy - p1.accuracy) * TOKEN_UNIT / (p2.tokens - p1.tokens)
            s23 = (m.accuracy - p2.accuracy) * TOKEN_UNIT / (m.tokens - p2.tokens)
            if s12 <= s23 + 1e-12:
                hull.pop()
            else:
                break
        hull.append(m)

    # Reverse so order is from highest accuracy (k_acc, lam=0) to cheapest (k_cheap, lam=+inf).
    hull_desc = list(reversed(hull))
    vertices: List[HullVertex] = []
    lam_lo = 0.0
    for i, m in enumerate(hull_desc):
        if i + 1 < len(hull_desc):
            nxt = hull_desc[i + 1]
            lam_hi = (m.accuracy - nxt.accuracy) * TOKEN_UNIT / (m.tokens - nxt.tokens)
        else:
            lam_hi = None
        vertices.append(
            HullVertex(
                name=m.name,
                accuracy=m.accuracy,
                tokens=m.tokens,
                lam_lo=lam_lo,
                lam_hi=lam_hi,
            )
        )
        if lam_hi is not None:
            lam_lo = lam_hi
    return vertices


def first_change_price(methods: Sequence[MethodStats]) -> Optional[float]:
    """Return the exact smallest lambda >= 0 at which the winner leaves k_acc."""
    hull = upper_left_hull(methods)
    return hull[0].lam_hi


def sweep_window(
    methods: Sequence[MethodStats],
    lo: float = DEFAULT_WINDOW_LO,
    hi: float = DEFAULT_WINDOW_HI,
    steps: int = DEFAULT_WINDOW_STEPS,
) -> Dict[str, object]:
    """Compare additive V_k(lambda) and ratio E_k(r) across [lo, hi]."""
    if steps < 2:
        raise ValueError("steps must be >= 2")
    c_max = max(m.tokens for m in methods)
    by_name = {m.name: m for m in methods}
    k_cheap = pick_k_cheap(methods).name

    add_winners: List[str] = []
    rat_winners: List[str] = []
    add_distinct: List[str] = []
    rat_distinct: List[str] = []
    add_seen = set()
    rat_seen = set()
    cap_bind_count = 0
    matched_ok = 0
    matched_total = 0

    for i in range(steps):
        w = lo + (hi - lo) * i / (steps - 1)
        wa = recommend_additive(methods, w)
        wr = recommend_ratio(methods, w, c_max)
        add_winners.append(wa)
        rat_winners.append(wr)
        if wa not in add_seen:
            add_seen.add(wa)
            add_distinct.append(wa)
        if wr not in rat_seen:
            rat_seen.add(wr)
            rat_distinct.append(wr)

        ms = by_name[wa]
        r_star = match_additive_to_ratio(ms.accuracy, ms.tokens, w, c_max)
        if r_star is None:
            cap_bind_count += 1
        else:
            matched_total += 1
            if recommend_ratio(methods, r_star, c_max) == wa:
                matched_ok += 1

    # Also compute implied price range of ratio form at its recommended method
    implied_prices = [
        implied_ratio_price(by_name[wr].accuracy, by_name[wr].tokens, lo + (hi - lo) * i / (steps - 1), c_max)
        for i, wr in enumerate(rat_winners)
    ]

    # Four standard metrics from Section 4.3:
    # 1. Accuracy (lambda = 0)
    # 2. Accuracy per token (maximize a_k / t_k)
    # 3. Ratio form at r = 0.2
    # 4. Additive form at lambda = 0.2
    m_acc = recommend_additive(methods, 0.0)
    m_apt = max(methods, key=lambda m: (m.accuracy / m.tokens if m.tokens > 0 else float("inf"), -m.tokens, m.name)).name
    m_rat02 = recommend_ratio(methods, 0.2, c_max)
    m_add02 = recommend_additive(methods, 0.2)

    return {
        "c_max": c_max,
        "k_cheap": k_cheap,
        "additive_distinct": add_distinct,
        "ratio_distinct": rat_distinct,
        "additive_count": len(add_distinct),
        "ratio_count": len(rat_distinct),
        "additive_names_cheapest": k_cheap in add_seen,
        "ratio_names_cheapest": k_cheap in rat_seen,
        "implied_price_min": min(implied_prices),
        "implied_price_max": max(implied_prices),
        "cap_bind_frac": cap_bind_count / steps,
        "matched_ok": matched_ok,
        "matched_total": matched_total,
        "four_metrics": {
            "accuracy": m_acc,
            "acc_per_token": m_apt,
            "ratio_0.2": m_rat02,
            "additive_0.2": m_add02,
        },
        "four_metrics_distinct": len({m_acc, m_apt, m_rat02, m_add02}),
    }


def _make_panel(rows: Sequence[Tuple[str, float, float]]) -> List[MethodStats]:
    return [MethodStats(name=n, accuracy=a, tokens=t) for (n, a, t) in rows]


def paper_table_panels() -> Dict[str, List[MethodStats]]:
    """Return all 16 benchmark panels from Table 2 (deepseek-v4-flash) and Table D.1 (kimi-k2.6)."""
    return {
        "deepseek_bfcl_ho": _make_panel([
            ("ReAct", 0.912, 2100), ("SC-k3", 0.912, 6158), ("PaR", 0.863, 2850),
            ("Reflexion", 0.950, 1055), ("AdaPlanner", 0.950, 1054), ("Sherlock", 0.950, 1052),
            ("pi_sigma", 0.950, 1053), ("pi_sigma_alpha", 0.950, 1054), ("KAIJU", 0.950, 1053),
        ]),
        "deepseek_movie_rec": _make_panel([
            ("ReAct", 0.775, 15610), ("SC-k3", 0.775, 48275), ("PaR", 0.650, 17704),
            ("Reflexion", 0.850, 6064), ("AdaPlanner", 0.850, 6058), ("Sherlock", 0.850, 6070),
            ("pi_sigma", 0.850, 6064), ("pi_sigma_alpha", 0.825, 6072), ("KAIJU", 0.850, 6072),
        ]),
        "deepseek_finqa": _make_panel([
            ("ReAct", 0.366, 4924), ("SC-k3", 0.369, 14777), ("PaR", 0.386, 5743),
            ("Reflexion", 0.361, 2715), ("AdaPlanner", 0.375, 3385), ("Sherlock", 0.366, 5742),
            ("pi_sigma", 0.375, 2718), ("pi_sigma_alpha", 0.366, 3002), ("KAIJU", 0.290, 1789),
        ]),
        "deepseek_parallelqa": _make_panel([
            ("ReAct", 0.248, 19312), ("SC-k3", 0.434, 96944), ("PaR", 0.796, 34684),
            ("Reflexion", 0.434, 11488), ("AdaPlanner", 0.389, 15021), ("Sherlock", 0.363, 27753),
            ("pi_sigma", 0.389, 12761), ("pi_sigma_alpha", 0.407, 12331), ("KAIJU", 0.301, 6100),
        ]),
        "deepseek_toolmaze_c1": _make_panel([
            ("ReAct", 0.498, 19517), ("SC-k3", 0.502, 19155), ("PaR", 0.518, 20805),
            ("Reflexion", 0.350, 2323), ("AdaPlanner", 0.444, 6177), ("Sherlock", 0.272, 4369),
            ("pi_sigma", 0.500, 5013), ("pi_sigma_alpha", 0.476, 4687), ("KAIJU", 0.152, 1926),
        ]),
        "deepseek_toolmaze_c2": _make_panel([
            ("ReAct", 0.688, 28193), ("SC-k3", 0.692, 27576), ("PaR", 0.664, 28360),
            ("Reflexion", 0.358, 2698), ("AdaPlanner", 0.594, 7323), ("Sherlock", 0.270, 4830),
            ("pi_sigma", 0.622, 5448), ("pi_sigma_alpha", 0.628, 5321), ("KAIJU", 0.168, 2350),
        ]),
        "deepseek_toolmaze_c3": _make_panel([
            ("ReAct", 0.456, 35685), ("SC-k3", 0.460, 35946), ("PaR", 0.444, 36815),
            ("Reflexion", 0.264, 3609), ("AdaPlanner", 0.416, 10207), ("Sherlock", 0.134, 5521),
            ("pi_sigma", 0.290, 8702), ("pi_sigma_alpha", 0.262, 7855), ("KAIJU", 0.054, 2794),
        ]),
        "deepseek_toolmaze_c4": _make_panel([
            ("ReAct", 0.438, 90253), ("SC-k3", 0.452, 92034), ("PaR", 0.422, 90841),
            ("Reflexion", 0.204, 5867), ("AdaPlanner", 0.296, 17874), ("Sherlock", 0.056, 8124),
            ("pi_sigma", 0.280, 15808), ("pi_sigma_alpha", 0.272, 14935), ("KAIJU", 0.056, 4431),
        ]),
        "kimi_bfcl_ho": _make_panel([
            ("ReAct", 0.938, 1894), ("SC-k3", 0.938, 5634), ("PaR", 0.938, 2581),
            ("Reflexion", 0.963, 1008), ("AdaPlanner", 0.963, 1031), ("Sherlock", 0.963, 1009),
            ("pi_sigma", 0.938, 1014), ("pi_sigma_alpha", 0.938, 1015), ("KAIJU", 0.963, 1010),
        ]),
        "kimi_movie_rec": _make_panel([
            ("ReAct", 0.750, 25461), ("SC-k3", 0.750, 76832), ("PaR", 0.625, 26273),
            ("Reflexion", 0.800, 6386), ("AdaPlanner", 0.850, 6180), ("Sherlock", 0.775, 6127),
            ("pi_sigma", 0.775, 6162), ("pi_sigma_alpha", 0.825, 6171), ("KAIJU", 0.750, 6134),
        ]),
        "kimi_finqa": _make_panel([
            ("ReAct", 0.378, 4742), ("SC-k3", 0.375, 14217), ("PaR", 0.352, 6642),
            ("Reflexion", 0.381, 2659), ("AdaPlanner", 0.389, 3327), ("Sherlock", 0.392, 5790),
            ("pi_sigma", 0.389, 2863), ("pi_sigma_alpha", 0.372, 2867), ("KAIJU", 0.344, 1757),
        ]),
        "kimi_parallelqa": _make_panel([
            ("ReAct", 0.770, 40235), ("SC-k3", 0.770, 114922), ("PaR", 0.788, 42191),
            ("Reflexion", 0.363, 11592), ("AdaPlanner", 0.389, 15921), ("Sherlock", 0.327, 28854),
            ("pi_sigma", 0.407, 13075), ("pi_sigma_alpha", 0.407, 12687), ("KAIJU", 0.265, 5886),
        ]),
        "kimi_toolmaze_c1": _make_panel([
            ("ReAct", 0.266, 7847), ("SC-k3", 0.264, 7883), ("PaR", 0.302, 8245),
            ("Reflexion", 0.310, 2519), ("AdaPlanner", 0.470, 7646), ("Sherlock", 0.232, 4674),
            ("pi_sigma", 0.424, 6509), ("pi_sigma_alpha", 0.426, 5732), ("KAIJU", 0.116, 1975),
        ]),
        "kimi_toolmaze_c2": _make_panel([
            ("ReAct", 0.548, 11017), ("SC-k3", 0.570, 10979), ("PaR", 0.578, 11441),
            ("Reflexion", 0.332, 2734), ("AdaPlanner", 0.616, 8173), ("Sherlock", 0.262, 5192),
            ("pi_sigma", 0.722, 6445), ("pi_sigma_alpha", 0.668, 6213), ("KAIJU", 0.172, 2387),
        ]),
        "kimi_toolmaze_c3": _make_panel([
            ("ReAct", 0.360, 14372), ("SC-k3", 0.354, 14229), ("PaR", 0.376, 14986),
            ("Reflexion", 0.264, 3766), ("AdaPlanner", 0.450, 11587), ("Sherlock", 0.048, 5938),
            ("pi_sigma", 0.278, 9559), ("pi_sigma_alpha", 0.298, 9404), ("KAIJU", 0.048, 2785),
        ]),
        "kimi_toolmaze_c4": _make_panel([
            ("ReAct", 0.230, 34764), ("SC-k3", 0.240, 34448), ("PaR", 0.262, 35256),
            ("Reflexion", 0.152, 6443), ("AdaPlanner", 0.250, 19628), ("Sherlock", 0.024, 8564),
            ("pi_sigma", 0.190, 17044), ("pi_sigma_alpha", 0.150, 15533), ("KAIJU", 0.042, 4384),
        ]),
    }


PAPER_LAMBDA_STAR: Dict[str, Optional[float]] = {
    "deepseek_bfcl_ho": None,
    "deepseek_movie_rec": None,
    "deepseek_finqa": 0.244,
    "deepseek_parallelqa": 0.173,
    "deepseek_toolmaze_c1": 0.194,
    "deepseek_toolmaze_c2": 0.208,
    "deepseek_toolmaze_c3": 0.122,
    "deepseek_toolmaze_c4": 0.045,
    "kimi_bfcl_ho": None,
    "kimi_movie_rec": 14.118,
    "kimi_finqa": 0.120,
    "kimi_parallelqa": 0.144,
    "kimi_toolmaze_c1": 0.624,
    "kimi_toolmaze_c2": 1.355,
    "kimi_toolmaze_c3": 0.457,
    "kimi_toolmaze_c4": 0.071,
}
