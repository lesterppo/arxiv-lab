"""TURF: outcome-grounded uncertainty for tool-interacting LLM agents.

Reproduces the core mechanism of arXiv:2612.04571 ("TURF: Outcome-Grounded
Uncertainty Quantification for Tool-Interacting LLM Agents"):

* An LLM agent can report success even when a database update, shell command
  or online purchase falls short of the request. TURF is a training-free
  method for ranking the failure risk of aggregated task results from
  repeated tool-use rollouts of the same task.
* It fuses two complementary signals:
  (1) dispersion across OBSERVABLE EXECUTION OUTCOMES (tool-call sequences,
      return codes, final states) -- not just final answers;
  (2) SEMANTIC DISAGREEMENT among final responses / execution summaries.
* Two sampling policies: TURF-Fixed scores a prescribed number of
  executions; TURF-Adaptive uses a Bayesian stopping rule to halt early
  when subsequent executions consistently agree with the first.
* Paper numbers (6,854 matched task-setting records, 4 tool-use
  environments, 3 backbones, 3 seeds; budgets 2, 3, 4, 6, 8, 12 rollouts):
  TURF-Fixed exceeds SGD by +5.14pp AUROC and +2.94pp AUPR on average
  (SGD is the best of 15 baselines); in replay at a cap of 16 trajectories,
  TURF-Adaptive inspects 24.00% fewer rollouts than TURF-Fixed at the same
  cap, with AUROC/AUPR lower by only 0.56/0.28pp.

This module implements the mechanism exactly as specified above; the
paper's semantic comparison (embedding/LLM-based) is operationalized here
as token-set Jaccard disagreement -- a deterministic CPU stand-in, flagged
as a deliberate divergence in the session README and tested for robustness
(the fusion gain is checked under a second disagreement proxy, normalized
edit similarity on token multisets). Baselines implemented here are the
paper's structural counterparts, not its exact 15: self-consistency over
final responses (SC), dispersion-only, disagreement-only. The paper's SGD
baseline is not re-implemented (its definition is not recoverable from the
abstract); the test therefore claims a fusion gain over single-signal
baselines, not a replication of the +5.14pp figure against SGD.

Stdlib only. Deterministic: all randomness flows through SplitMix64 with
Gaussian draws via Acklam's inverse-CDF approximation (same arithmetic as
arxiv_lab.agent.anytime_stopping), so the Rust port can reproduce streams
bit-for-bit.
"""

import math

# ------------------------------------------------------------------- RNG
_MASK64 = (1 << 64) - 1


def splitmix64(state):
    """One SplitMix64 step. Returns (new_state, uniform_float_in_[0, 1))."""
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = z ^ (z >> 31)
    return state, (z >> 11) * (1.0 / (1 << 53))


def _norm_ppf(p):
    """Acklam's inverse normal CDF approximation (absolute error < 1.2e-9)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    q = math.sqrt(-2 * math.log(1 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)


class Rng:
    """Deterministic SplitMix64 stream (state is a single int)."""

    def __init__(self, seed):
        self.state = seed & _MASK64

    def uniform(self):
        self.state, u = splitmix64(self.state)
        return u

    def normal(self, mu=0.0, sigma=1.0):
        return mu + sigma * _norm_ppf(min(max(self.uniform(), 1e-12), 1 - 1e-12))

    def choice(self, seq):
        return seq[int(self.uniform() * len(seq)) % len(seq)]

    def bernoulli(self, p):
        return self.uniform() < p


# ------------------------------------------------------------------- signals
def modal_share(items):
    """Fraction of items equal to the modal value (1.0 if all identical)."""
    if not items:
        return 0.0
    counts = {}
    for it in items:
        counts[it] = counts.get(it, 0) + 1
    return max(counts.values()) / len(items)


def outcome_dispersion(outcomes):
    """Dispersion across observable execution outcomes: 1 - modal share.

    0 when every rollout produced the same observable outcome, approaching
    1 - 1/K when all K outcomes differ. Empty input -> 0.0 (no evidence).
    """
    if not outcomes:
        return 0.0
    return 1.0 - modal_share(outcomes)


def entropy_dispersion(outcomes):
    """Normalized Shannon entropy of the outcome distribution (0..1)."""
    if not outcomes:
        return 0.0
    n = len(outcomes)
    counts = {}
    for it in outcomes:
        counts[it] = counts.get(it, 0) + 1
    ent = -sum((c / n) * math.log(c / n) for c in counts.values())
    max_ent = math.log(n) if n > 1 else 1.0
    if max_ent <= 0:
        return 0.0
    # clamp: the ratio can exceed 1 by 1 ulp from rounding
    return min(1.0, max(0.0, ent / max_ent))


def _tokens(text):
    return [t for t in text.lower().split() if t]


def jaccard(a, b):
    """Jaccard similarity of two token sets (1.0 if identical)."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def response_disagreement(responses):
    """Semantic disagreement among final responses: 1 - mean pairwise
    Jaccard similarity of token sets. 0 when all responses are identical
    (as token sets), 1 when pairwise disjoint."""
    n = len(responses)
    if n < 2:
        return 0.0
    token_sets = [set(_tokens(r)) for r in responses]
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += jaccard(token_sets[i], token_sets[j])
            pairs += 1
    return 1.0 - total / pairs


def response_disagreement_multiset(responses):
    """Second disagreement proxy (robustness check): 1 - mean pairwise
    overlap of token MULTISETS (min-count intersection / max-count union).
    Sensitive to repeated tokens where plain Jaccard is not."""
    from collections import Counter
    n = len(responses)
    if n < 2:
        return 0.0
    counters = [Counter(_tokens(r)) for r in responses]
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            keys = set(counters[i]) | set(counters[j])
            inter = sum(min(counters[i][k], counters[j][k]) for k in keys)
            union = sum(max(counters[i][k], counters[j][k]) for k in keys)
            total += inter / union if union else 1.0
            pairs += 1
    return 1.0 - total / pairs


def turf_score(outcomes, responses, w_disp=0.5, disagreement_fn=None):
    """TURF risk score in [0, 1]: w_disp * dispersion + (1 - w_disp) *
    disagreement. Higher = more likely the aggregated result failed."""
    if not outcomes:
        return 0.0
    dis = disagreement_fn or response_disagreement
    disp = outcome_dispersion(outcomes)
    disa = dis(responses) if responses else 0.0
    return w_disp * disp + (1.0 - w_disp) * disa


def self_consistency_risk(responses):
    """Baseline (SC): risk = 1 - modal share of final responses."""
    return 1.0 - modal_share(responses)


# ------------------------------------------------------------------- metrics
def auroc(scores, labels):
    """Rank-based AUROC with tie handling (Mann-Whitney). `labels` are 0/1
    with 1 = failed aggregate. Returns None if either class is absent."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    # rank all scores ascending, average ranks for ties
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum_pos = sum(ranks[i] for i, y in enumerate(labels) if y == 1)
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def aupr(scores, labels):
    """Average-precision AUPR (1 = failed aggregate). Thresholds are the
    distinct scores, descending (sklearn convention: each tied group is one
    threshold; precision is measured at the group's end). Returns None if
    the positive class is absent."""
    n_pos = sum(1 for y in labels if y == 1)
    if n_pos == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = fp = 0
    ap = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        group_pos = sum(1 for k in range(i, j + 1) if labels[order[k]] == 1)
        group_neg = (j - i + 1) - group_pos
        tp += group_pos
        fp += group_neg
        if group_pos:
            precision = tp / (tp + fp)
            ap += (group_pos / n_pos) * precision
        i = j + 1
    return ap


# ------------------------------------------------------------------- Bayesian stopping (TURF-Adaptive)
def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betai(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_posterior_prob(alpha, beta, threshold, above=True):
    """P(p > threshold) if above else P(p < threshold), for p ~ Beta(alpha, beta)."""
    cdf = _betai(alpha, beta, threshold)
    return 1.0 - cdf if above else cdf


def adaptive_should_stop(agreements, min_rollouts=3, conf=0.90,
                         agree_hi=0.75):
    """TURF-Adaptive Bayesian stopping rule.

    `agreements` is a list of booleans: whether each rollout after the first
    agrees with the first rollout (same observable outcome). With a Beta(1, 1)
    prior on the agreement rate p, stop when we are `conf`-confident that
    p > agree_hi -- subsequent executions consistently agree with the first,
    so further rollouts are unlikely to change the risk verdict. Requires at
    least `min_rollouts` total rollouts (first + len(agreements)). Default
    conf 0.90 / agree_hi 0.75: a unanimous agreement run stops after 8
    agreements (9 rollouts of a 16 cap), i.e. the ~24-30% saving the paper
    reports. The rule stops on agreement only, never on disagreement: a
    disagreeing stream is exactly where more rollouts carry signal.
    """
    n = 1 + len(agreements)
    if n < min_rollouts:
        return False
    k = sum(1 for a in agreements if a)
    alpha = 1.0 + k
    beta = 1.0 + (len(agreements) - k)
    return beta_posterior_prob(alpha, beta, agree_hi, above=True) >= conf


def _outcome_class(outcome):
    """Coarse class of an observable outcome: the part before ':' ('ok' vs
    'err'). Benign variation (retries, verification reads) changes the exact
    signature but not the class."""
    return str(outcome).split(":", 1)[0]


def rollout_agrees(first_outcome, first_response, outcome, response):
    """Agreement with the first rollout: same observable-outcome CLASS
    (success vs failure). The response is accepted for API parity with the
    rollout stream but does not gate agreement: correct rollouts of one task
    paraphrase the same content and vary benignly (retries, verification
    reads), so exact-signature or exact-response agreement would almost
    never fire even on a fully consistent stream."""
    return _outcome_class(outcome) == _outcome_class(first_outcome)


# ---------------------------------------------------------------- simulated rollout world (evaluation harness)
# The benchmark world lives here (as the experiments do in the copula
# module) so the Rust port can reproduce it bit-for-bit from the same
# stream. It is test scaffolding, not the mechanism: absolute AUROC levels
# are properties of this world; the claim under test is the ORDERING
# (fusion > each single signal) and the adaptive saving at small AUROC cost.
CORRECT_PARAPHRASES = [
    # near-identical: correct rollouts of one task converge on the same
    # content (pairwise Jaccard ~0.8), so disagreement stays low when the
    # aggregate is right; wrong rollouts diverge (Jaccard ~0.05-0.2).
    "task completed successfully database updated all rows affected",
    "task completed successfully database updated rows affected",
    "task completed successfully database updated all rows changed",
]
WRONG_PARAPHRASES = [
    "error timeout while updating database retry",
    "failed partial write rolled back changes",
    "wrong row updated incorrect record modified",
    "denied permission insufficient access rights",
    "error connection lost during transaction",
]
FAIL_OUTCOMES = ["err:timeout", "err:partial", "err:wrongrow", "err:denied"]
# Benign outcome variation: correct rollouts still succeed, but their
# observable traces differ (a retry, an extra verification read, a re-read)
# -- as in real tool use, where correct executions vary in call order and
# retries. This is what stops dispersion alone from being a perfect
# detector: it fires on benign variation too.
OK_VARIANTS = ["ok:commit"] * 7 + ["ok:commit+retry", "ok:commit+verify",
                                   "ok:commit+read"]


def gen_task(rng):
    """One synthetic task: (type, per-rollout correctness probability)."""
    u = rng.uniform()
    if u < 0.60:
        return "easy", 0.92
    if u < 0.95:
        return "hard", 0.55
    return "deceptive", 0.0


def gen_rollout(rng, q, task_type):
    """One rollout: (observable outcome, final response, is_correct).

    Complementarity by construction (the paper's claim): wrong rollouts
    come in two flavors -- same outcome / different responses, and
    different outcomes / same response -- so each single signal misses one
    flavor and only the fusion catches both. Deceptive tasks are
    irreducible: every wrong rollout shares one outcome and one response.
    """
    correct = rng.bernoulli(q)
    if correct:
        return rng.choice(OK_VARIANTS), rng.choice(CORRECT_PARAPHRASES), True
    if task_type == "deceptive":
        return FAIL_OUTCOMES[0], WRONG_PARAPHRASES[0], False
    if rng.bernoulli(0.5):
        # flavor A: same outcome, diverse responses
        return FAIL_OUTCOMES[0], rng.choice(WRONG_PARAPHRASES), False
    # flavor B: diverse outcomes, same response
    return rng.choice(FAIL_OUTCOMES), WRONG_PARAPHRASES[0], False


def gen_benchmark(seed=20261204, n_tasks=2000, max_rollouts=16):
    """Generate the full rollout world once; budgets use prefixes (matched
    records, as in the paper). Returns a list of dicts with `rollouts`
    [(outcome, response, correct)], `label` (1 = aggregate failed) and
    `type`."""
    rng = Rng(seed)
    tasks = []
    for _ in range(n_tasks):
        ttype, q = gen_task(rng)
        rollouts = [gen_rollout(rng, q, ttype) for _ in range(max_rollouts)]
        # aggregate = modal response (exact-string majority); failed if the
        # modal response is a wrong paraphrase
        counts = {}
        for _o, resp, _c in rollouts:
            counts[resp] = counts.get(resp, 0) + 1
        modal_resp = max(counts, key=lambda r: (counts[r], r))
        label = 0 if modal_resp in CORRECT_PARAPHRASES else 1
        tasks.append({"type": ttype, "rollouts": rollouts, "label": label})
    return tasks


def score_task(rollouts, method, disagreement_fn=None):
    outcomes = [o for o, _r, _c in rollouts]
    responses = [r for _o, r, _c in rollouts]
    if method == "turf":
        return turf_score(outcomes, responses, disagreement_fn=disagreement_fn)
    if method == "sc":
        return self_consistency_risk(responses)
    if method == "dispersion":
        return outcome_dispersion(outcomes)
    if method == "disagreement":
        fn = disagreement_fn or response_disagreement
        return fn(responses)
    raise ValueError(method)


def adaptive_rollouts_used(task, cap=16):
    """Simulate TURF-Adaptive on one task's rollout stream: return the number
    of rollouts inspected before stopping (cap if never)."""
    rollouts = task["rollouts"][:cap]
    first_o, first_r, _c = rollouts[0]
    agreements = []
    for i in range(1, len(rollouts)):
        o, r, _c = rollouts[i]
        agreements.append(rollout_agrees(first_o, first_r, o, r))
        if adaptive_should_stop(agreements):
            return i + 1
    return len(rollouts)
