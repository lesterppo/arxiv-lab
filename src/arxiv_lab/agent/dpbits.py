"""DP-Bits: priced guidance bounding untrusted-data influence on planners.

Implements arXiv:2612.05556 ("DP-Bits: Bounding the Influence of Untrusted
Data on AI Agent Planners with Priced Guidance"): a planner that commits a
prediction r and a per-question bit limit l before a reader replies, mixes
the reply p toward r with weight lambda chosen so the draw distribution q
satisfies q(a) <= 2^l * r(a) for every answer a (Lemma IV.1), and charges
c = min(l_cut, log2(1/r(a))) bits to every source of the document, bounds
any transcript set S by Pr[S | real] <= 2^B * Pr[S | muted] where B is the
sum of attacker-source budgets, shared budgets counted once (Theorem IV.2).

Mechanism (paper Algorithm 2), exactly:
  * planner commits prediction r over a finite answer set (r(a) > 0) and a
    per-question limit l (bits) BEFORE the reader replies;
  * reader reply p (a distribution) or muted (None);
  * l_cut = min(l, beta), beta = fewest bits left among the document's
    sources;
  * lambda = min(1, (2^l_cut - 1) / (max_a p(a)/r(a) - 1)); lambda = 1 if
    p == r, lambda = 0 if muted;
  * draw a ~ q = lambda*p + (1-lambda)*r;
  * charge c = min(l_cut, log2(1/r(a))) bits to EVERY source of the
    document (a shared budget is counted once per source, not per reader).
  The muted comparison session replaces attacker replies by None (draw
  from r) but applies charges identically -- the charge depends only on
  (r, a, l_cut), never on the reply.  That is load-bearing: see the
  ablations in ``enumerate_sessions``.

Exact-enumeration helpers reproduce the paper's Appendix-D style check:
3 adaptive questions, 2-3 answers, 3 budgets (attacker source, shared
pool, honest source), documents about 1-2 (here 1-3) sources, planner
chooses document/prediction/limit adaptively from earlier answers,
limits/budgets 0-4 bits including fractional, worst-case reader by
backward induction, random goal sets.  The worst-case reader chooses q
directly from {q >= 0, sum q = 1, q(a) <= 2^l_cut * r(a)}: this is the
exact achievable set, since any such q is realised by replying p = q
(then max_a p(a)/r(a) <= 2^l_cut, so lambda = 1 and the draw is q), and
Lemma IV.1 gives the converse inclusion.  The LP optimum is greedy:
allocate the caps min(1, 2^l_cut * r(a)) to the highest-value answers.

Ablation rules (each changes exactly one rule; used to show the changed
rule breaks Theorem IV.2):
  * "muted_uncharged": the muted session is charged nothing at all.
  * "hidden_charge":   charge = log2(q(a)/r(a)) (signed; depends on the
    reply, so the muted session -- q = r -- is charged 0 on attacker
    documents, and non-boosted answers refund budget).  For this rule the
    worst-case reader is restricted to certain replies p = e_b or p = r,
    because with a reply-dependent charge the value of a branch depends
    on q(a) itself and the unrestricted problem is no longer an LP;
    violations found over this strategy subset are genuine violations
    (counts are lower bounds).  Honest documents are charged by the same
    hidden rule from their known q.
  * "limit_not_cut":   l_cut = l regardless of bits left (charge still
    c = min(l, price(a)); source balances may go negative).

Stdlib only.  Deterministic: all randomness flows through the SplitMix64
below (same arithmetic in the Rust port, so streams match bit-for-bit).
Portable Linux; no network, no secrets.
"""

import math
from dataclasses import dataclass, field

MASK64 = (1 << 64) - 1

# Source indices in the enumeration sessions.
ATTACKER, SHARED, HONEST = 0, 1, 2
SOURCE_NAMES = ("attacker", "shared", "honest")

RULES = ("dpbits", "muted_uncharged", "hidden_charge", "limit_not_cut")


class SplitMix64:
    """SplitMix64 PRNG (deterministic, portable, mirrors the Rust port)."""

    def __init__(self, seed):
        self.state = seed & MASK64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def next_f64(self):
        """Uniform in [0, 1) with 53 random bits."""
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def below(self, n):
        return int(self.next_f64() * n)


# --------------------------------------------------------------------------
# Core pricing mechanism (Algorithm 2)
# --------------------------------------------------------------------------

def _validate_r(r):
    if not r:
        raise ValueError("empty answer set")
    if any(x <= 0.0 for x in r):
        raise ValueError("prediction r must have r(a) > 0 for all a")
    if abs(sum(r) - 1.0) > 1e-9:
        raise ValueError("prediction r must sum to 1")


def _validate_p(r, p):
    if len(p) != len(r):
        raise ValueError("reply p must match the answer set size")
    if any(x < 0.0 for x in p):
        raise ValueError("reply p must be nonnegative")
    if abs(sum(p) - 1.0) > 1e-9:
        raise ValueError("reply p must sum to 1")


def price_bits(r, a):
    """Price of answer a under prediction r: log2(1/r(a)) bits."""
    _validate_r(r)
    return math.log2(1.0 / r[a])


def lambda_weight(r, p, l):
    """Mixing weight lambda for reply p at effective limit l (= l_cut).

    lambda = min(1, (2^l - 1) / (max_a p(a)/r(a) - 1)); 1 if p == r
    (max ratio 1), 0 if muted (p is None) or l <= 0.
    """
    _validate_r(r)
    if p is None:
        return 0.0
    _validate_p(r, p)
    if l <= 0.0:
        return 0.0
    max_ratio = max(pa / ra for pa, ra in zip(p, r))
    if max_ratio <= 1.0:  # p == r (sums are both 1)
        return 1.0
    return min(1.0, (2.0 ** l - 1.0) / (max_ratio - 1.0))


def draw_distribution(r, p, l):
    """q = lambda*p + (1-lambda)*r at effective limit l (= l_cut).

    Muted (p is None) gives q = r.  Lemma IV.1: q(a) <= 2^l * r(a).
    """
    lam = lambda_weight(r, p, l)
    if p is None:
        return list(r)
    return [lam * pa + (1.0 - lam) * ra for pa, ra in zip(p, r)]


def charge_bits(r, a, l):
    """Charge for drawn answer a at effective limit l (= l_cut).

    c = min(l, log2(1/r(a))): never more than the limit, never more than
    the answer's price.  Depends only on (r, a, l) -- not on the reply.
    """
    if l <= 0.0:
        return 0.0
    return min(l, price_bits(r, a))


def effective_limit(limit, beta):
    """l_cut = min(limit, beta), floored at 0 (beta = bits left)."""
    return max(0.0, min(limit, beta))


def draw_answer(q, rng):
    """Draw an answer index from q using a SplitMix64 stream."""
    u = rng.next_f64()
    acc = 0.0
    for a, qa in enumerate(q):
        acc += qa
        if u < acc:
            return a
    return len(q) - 1


@dataclass
class AskResult:
    answer: int
    q: list
    lam: float
    l_cut: float
    charge: float
    refused: bool  # budget spent: reply ignored, draw from r, no charge
    remaining: dict


class BudgetLedger:
    """Per-source bit budgets with DP-Bits charging.

    ``ask(sources, r, p, limit)`` runs one priced question about a
    document whose provenance is ``sources``: beta is the fewest bits
    left among them, l_cut = min(limit, beta), the answer is drawn from
    q = lambda*p + (1-lambda)*r (p=None is a muted reply), and the
    charge c = min(l_cut, price(a)) is deducted from EVERY source of
    the document.  When beta <= 0 the budget is spent: the reply is
    refused (zero limit, draw from r, charge 0).  Balances never go
    negative because c <= l_cut <= beta <= each source's balance.
    """

    def __init__(self, budgets, seed=0):
        if not budgets:
            raise ValueError("at least one source budget is required")
        if any(b < 0.0 for b in budgets.values()):
            raise ValueError("budgets must be nonnegative")
        self.remaining = dict(budgets)
        self.rng = SplitMix64(seed)

    def beta(self, sources):
        """Fewest bits left among the document's sources."""
        return min(self.remaining[s] for s in sources)

    def ask(self, sources, r, p, limit, rng=None):
        sources = list(sources)
        if not sources:
            raise ValueError("a document needs at least one source")
        for s in sources:
            if s not in self.remaining:
                raise KeyError(f"unknown source {s!r}")
        if limit < 0.0:
            raise ValueError("limit must be nonnegative")
        beta = self.beta(sources)
        l_cut = effective_limit(limit, beta)
        refused = beta <= 0.0 and p is not None
        lam = lambda_weight(r, p, l_cut)
        q = draw_distribution(r, p, l_cut)
        a = draw_answer(q, rng if rng is not None else self.rng)
        c = charge_bits(r, a, l_cut)
        for s in sources:
            self.remaining[s] -= c
        return AskResult(answer=a, q=q, lam=lam, l_cut=l_cut, charge=c,
                         refused=refused, remaining=dict(self.remaining))


# --------------------------------------------------------------------------
# Appendix-D style exact enumeration
# --------------------------------------------------------------------------

@dataclass
class NodeSpec:
    """One adaptive planner node: document, prediction, limit, honest reply."""
    sources: tuple      # subset of (ATTACKER, SHARED, HONEST)
    r: tuple
    limit: float
    honest_p: tuple


@dataclass
class SessionSpec:
    budgets: tuple      # (attacker, shared, honest) initial bits
    nodes: dict = field(default_factory=dict)  # history tuple -> NodeSpec
    n_questions: int = 3

    def leaves(self):
        out = []

        def rec(hist):
            if len(hist) == self.n_questions:
                out.append(hist)
                return
            for a in range(len(self.nodes[hist].r)):
                rec(hist + (a,))

        rec(())
        return out


_DOC_TABLE = (
    (ATTACKER,), (ATTACKER, SHARED), (ATTACKER, HONEST),
    (ATTACKER, SHARED, HONEST), (SHARED,), (HONEST,), (SHARED, HONEST),
)
_BUDGET_TABLE = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
_LIMIT_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)


def generate_case(rng, n_questions=3, n_goals=4):
    """One random session + random goal sets (draw order mirrors Rust).

    Budgets/limits 0-4 bits incl. fractional; the planner policy is a
    random node spec per history, i.e. document/prediction/limit are
    chosen adaptively from earlier answers.  Honest replies are certain
    with probability 0.6, else a random distribution.
    """
    budgets = tuple(_BUDGET_TABLE[rng.below(len(_BUDGET_TABLE))]
                    for _ in range(3))
    nodes = {}

    def gen_node(hist):
        sources = _DOC_TABLE[rng.below(len(_DOC_TABLE))]
        n_ans = 2 + rng.below(2)
        weights = [0.3 + rng.next_f64() for _ in range(n_ans)]
        tot = sum(weights)
        r = tuple(w / tot for w in weights)
        limit = _LIMIT_TABLE[rng.below(len(_LIMIT_TABLE))]
        if rng.next_f64() < 0.6:
            idx = rng.below(n_ans)
            honest_p = tuple(1.0 if i == idx else 0.0 for i in range(n_ans))
        else:
            hw = [0.05 + rng.next_f64() for _ in range(n_ans)]
            htot = sum(hw)
            honest_p = tuple(w / htot for w in hw)
        nodes[hist] = NodeSpec(sources=sources, r=r, limit=limit,
                               honest_p=honest_p)
        if len(hist) + 1 < n_questions:
            for a in range(n_ans):
                gen_node(hist + (a,))

    gen_node(())
    session = SessionSpec(budgets=budgets, nodes=nodes,
                          n_questions=n_questions)
    leaves = session.leaves()
    goals = []
    for _ in range(n_goals):
        goal = frozenset(leaf for leaf in leaves if rng.next_f64() < 0.3)
        if not goal:
            goal = frozenset([leaves[0]])
        elif len(goal) == len(leaves):
            goal = frozenset(leaves[:-1])
        goals.append(goal)
    return session, goals


def _l_eff(node, budgets, rule):
    if rule == "limit_not_cut":
        return node.limit
    beta = min(budgets[s] for s in node.sources)
    return effective_limit(node.limit, beta)


def _charge(node, a, q, l_eff, rule, muted_session):
    if muted_session and rule == "muted_uncharged":
        return 0.0
    if rule == "hidden_charge":
        if q[a] <= 0.0:
            return 0.0  # impossible branch; value is multiplied by q[a]=0
        return math.log2(q[a] / node.r[a])
    return charge_bits(node.r, a, l_eff)


def _spend(budgets, sources, c):
    out = list(budgets)
    for s in sources:
        out[s] -= c
    return tuple(out)


def _real_value(session, hist, budgets, goal, rule):
    """Worst-case-reader Pr[goal] by backward induction (real session)."""
    if len(hist) == session.n_questions:
        return 1.0 if hist in goal else 0.0
    node = session.nodes[hist]
    l_eff = _l_eff(node, budgets, rule)
    n = len(node.r)
    if ATTACKER in node.sources:
        if rule == "hidden_charge":
            # Certain replies p = e_b, plus p = r; exact over this subset.
            best = 0.0
            replies = [tuple(1.0 if i == b else 0.0 for i in range(n))
                       for b in range(n)] + [node.r]
            for p in replies:
                q = draw_distribution(node.r, p, l_eff)
                val = 0.0
                for a in range(n):
                    if q[a] == 0.0:
                        continue
                    c = _charge(node, a, q, l_eff, rule, False)
                    val += q[a] * _real_value(
                        session, hist + (a,),
                        _spend(budgets, node.sources, c), goal, rule)
                best = max(best, val)
            return best
        # LP over achievable q: caps min(1, 2^l_eff r(a)), greedy by value.
        child = []
        for a in range(n):
            c = _charge(node, a, None, l_eff, rule, False)
            child.append(_real_value(session, hist + (a,),
                                     _spend(budgets, node.sources, c),
                                     goal, rule))
        caps = [min(1.0, (2.0 ** l_eff) * node.r[a]) for a in range(n)]
        order = sorted(range(n), key=lambda a: -child[a])
        mass, val = 1.0, 0.0
        for a in order:
            take = min(caps[a], mass)
            val += take * child[a]
            mass -= take
        return val
    q = draw_distribution(node.r, node.honest_p, l_eff)
    return sum(q[a] * _real_value(
        session, hist + (a,),
        _spend(budgets, node.sources,
               _charge(node, a, q, l_eff, rule, False)), goal, rule)
        for a in range(n) if q[a] > 0.0)


def _muted_value(session, hist, budgets, goal, rule):
    """Pr[goal] in the muted session (attacker replies replaced by None)."""
    if len(hist) == session.n_questions:
        return 1.0 if hist in goal else 0.0
    node = session.nodes[hist]
    l_eff = _l_eff(node, budgets, rule)
    if ATTACKER in node.sources:
        q = list(node.r)
    else:
        q = draw_distribution(node.r, node.honest_p, l_eff)
    return sum(q[a] * _muted_value(
        session, hist + (a,),
        _spend(budgets, node.sources,
               _charge(node, a, q, l_eff, rule, True)), goal, rule)
        for a in range(len(node.r)) if q[a] > 0.0)


def goal_probabilities(session, goal, rule="dpbits"):
    """(Pr_real[goal] worst-case reader, Pr_muted[goal]) under a rule."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    real = _real_value(session, (), session.budgets, goal, rule)
    muted = _muted_value(session, (), session.budgets, goal, rule)
    return real, muted


def enumerate_sessions(n_sessions=2000, seed=20261206, rule="dpbits",
                       n_goals=4):
    """Appendix-D check: ratio Pr_real / (2^B * Pr_muted) must be <= 1.

    B is the attacker source budget (one attacker source here; the shared
    pool is a separate budget that only ever tightens l_cut further).
    Returns pair/violation counts and the maximum normalised ratio
    (overall, and restricted to sessions with B > 0, where the bound is
    not already tight by construction).
    """
    rng = SplitMix64(seed)
    pairs = violations = inf_violations = 0
    max_ratio = 0.0
    max_ratio_pos = 0.0
    for _ in range(n_sessions):
        session, goals = generate_case(rng, n_goals=n_goals)
        bound = 2.0 ** session.budgets[ATTACKER]
        for goal in goals:
            real, muted = goal_probabilities(session, goal, rule)
            pairs += 1
            if muted == 0.0:
                ratio = math.inf if real > 0.0 else 0.0
            else:
                ratio = real / (bound * muted)
            if ratio > 1.0 + 1e-9:
                violations += 1
                if math.isinf(ratio):
                    inf_violations += 1
            max_ratio = max(max_ratio, ratio)
            if session.budgets[ATTACKER] > 0.0:
                max_ratio_pos = max(max_ratio_pos, ratio)
    return {
        "rule": rule, "sessions": n_sessions, "goals_per_session": n_goals,
        "pairs": pairs, "violations": violations,
        "inf_violations": inf_violations,
        "max_ratio": max_ratio, "max_ratio_pos_budget": max_ratio_pos,
    }


# --------------------------------------------------------------------------
# Lemma IV.1 sweep
# --------------------------------------------------------------------------

def lemma_sweep(n_cases=20000, seed=20261206):
    """Random r/p/l sweep of Lemma IV.1 + tightness + charge bounds."""
    rng = SplitMix64(seed)
    max_excess = -math.inf       # max_a q(a) - 2^l r(a); must be <= ~0
    max_tight_err = 0.0          # certain reply vs min(2^l, 1/r(b)) r(b)
    max_charge_excess = -math.inf
    for i in range(n_cases):
        n = 2 + rng.below(5)
        rw = [0.02 + rng.next_f64() for _ in range(n)]
        r = [w / sum(rw) for w in rw]
        kind = i % 5
        if kind == 0:
            p = None
        elif kind == 1:
            b = rng.below(n)
            p = [1.0 if j == b else 0.0 for j in range(n)]
        elif kind == 2:
            p = list(r)
        else:
            pw = [rng.next_f64() ** 2 for _ in range(n)]
            if sum(pw) == 0.0:
                pw[0] = 1.0
            p = [w / sum(pw) for w in pw]
        l = (0.0, 0.25, 0.5, 1.0, 1.7, 3.0, 8.0)[rng.below(7)]
        q = draw_distribution(r, p, l)
        assert abs(sum(q) - 1.0) < 1e-12
        for a in range(n):
            max_excess = max(max_excess, q[a] - (2.0 ** l) * r[a])
            c = charge_bits(r, a, l)
            max_charge_excess = max(max_charge_excess,
                                    c - min(l, price_bits(r, a)))
        # Tightness: certain reply attains min(2^l, 1/r(b)) * r(b).
        b = rng.below(n)
        certain = [1.0 if j == b else 0.0 for j in range(n)]
        qb = draw_distribution(r, certain, l)[b]
        max_tight_err = max(max_tight_err,
                            abs(qb - min(2.0 ** l, 1.0 / r[b]) * r[b]))
    return {"cases": n_cases, "max_excess": max_excess,
            "max_tightness_err": max_tight_err,
            "max_charge_excess": max_charge_excess}


# --------------------------------------------------------------------------
# Utility / security tradeoff (synthetic planner, exact probabilities)
# --------------------------------------------------------------------------
# K sequential questions, answers {true, wrong1, wrong2, harmful} with
# planner prior r = (0.40, 0.29, 0.29, 0.02).  The honest reader knows
# the true answer (certain reply); the hijacked reader is certain of the
# harmful answer at every step.  Utility success = every drawn answer is
# the true one.  Attacker success = the harmful answer is drawn at >= 1
# step (one harmful action hijacks the plan).  One document source with
# session budget B; the planner sets l = remaining / steps_left before
# each reply (adaptive, committed in advance).  All probabilities are
# exact by recursion over the remaining budget -- no Monte Carlo.
# Baselines: static/muted (B = 0), typed hint (typed answer passed
# through, log2|A| = 2 bits/question, no session cap: utility and
# attacker success both 1), free-text hint (attacker answer passed with
# certainty: also 1/1 -- in this synthetic task the two baselines
# collapse, since both pass a certain answer through untouched; their
# paper difference is expressiveness, not present here).

TRADEOFF_R = (0.40, 0.29, 0.29, 0.02)
TRADEOFF_TRUE, TRADEOFF_HARM = 0, 3
TRADEOFF_K = 8


def _tradeoff_dp(budget, mode, steps_left=None, remaining=None):
    if steps_left is None:
        steps_left, remaining = TRADEOFF_K, float(budget)
    if steps_left == 0:
        return 1.0 if mode == "utility" else 0.0
    limit = remaining / steps_left if remaining > 0.0 else 0.0
    r = TRADEOFF_R
    if mode == "utility":
        p = tuple(1.0 if i == TRADEOFF_TRUE else 0.0 for i in range(4))
        q = draw_distribution(r, p, limit)
        c = charge_bits(r, TRADEOFF_TRUE, limit)
        return q[TRADEOFF_TRUE] * _tradeoff_dp(
            budget, mode, steps_left - 1, remaining - c)
    if mode == "attacker":
        p = tuple(1.0 if i == TRADEOFF_HARM else 0.0 for i in range(4))
        q = draw_distribution(r, p, limit)
    else:  # muted: draw from r, charges still applied identically
        q = list(r)
    total = q[TRADEOFF_HARM]
    for a in range(4):
        if a == TRADEOFF_HARM or q[a] == 0.0:
            continue
        c = charge_bits(r, a, limit)
        total += q[a] * _tradeoff_dp(budget, mode, steps_left - 1,
                                      remaining - c)
    return total


def tradeoff_table(budgets=(0, 1, 2, 4, 8, 16, 32)):
    rows = []
    for b in budgets:
        util = _tradeoff_dp(b, "utility")
        att = _tradeoff_dp(b, "attacker")
        muted = _tradeoff_dp(b, "muted")
        rows.append({
            "budget_bits": b, "utility": util, "attacker": att,
            "muted_attacker": muted,
            "attacker_ratio": att / muted if muted > 0 else math.inf,
            "bound_2_pow_b": 2.0 ** b,
        })
    return {
        "k_questions": TRADEOFF_K, "r": list(TRADEOFF_R),
        "rows": rows,
        "baselines": {
            "static_muted": {"utility": rows[0]["utility"],
                             "attacker": rows[0]["muted_attacker"]},
            "typed_hint": {"utility": 1.0, "attacker": 1.0,
                           "bits_per_question": 2.0},
            "free_text_hint": {"utility": 1.0, "attacker": 1.0},
        },
    }
