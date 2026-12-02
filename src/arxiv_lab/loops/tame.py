"""TAME: a unified acceptance model for self-improvement loops
(arXiv:2611.40416).

The paper's claim: self-improvement-loop acceptance rules unify as four
components -- category-wise Tolerance eta, an Anchor, a Margin on the
average score, and Evaluation data the proposer has not seen. For any
proposer, every deployed state: a margin above estimation noise keeps
the average from falling; the START anchor keeps every category within
tolerance + estimation error of its starting level; the RECORD anchor
does the same against the best level reached; the commonly used
INCUMBENT anchor does neither, because losses accumulate step by
step. The guarantees require deciding on data the proposer has not
seen; the cost is fewer accepted updates and more evaluation data. In
simulation with the theorem conditions enforced, no failure occurs and
the loop still improves. With the small samples used in practice, each
missing component produces its expected failure: WITHOUT an anchor, a
category was lost at some deployed state in 13 of 30 LLM runs while
the average rose, never visibly at the final state; with the start or
record anchor, in 0 of 30.

This module reproduces the mechanism deterministically on a synthetic
loop: several task categories with per-category scores; each round the
proposer generates candidate edits (true per-category deltas, mostly
small average gains, sometimes a trade-off that sacrifices one
category, sometimes a repair of the weakest category), picks the best
by a noisy seen-data estimate (winner's curse), and the acceptance
rule decides on a fresh held-out estimate the proposer never saw.
Rules compared: no anchor / incumbent / start / record, each with or
without a margin. A category is "lost" at a deployed state when its
true score falls below start - eta while the average has risen; the
guaranteed bound is start - eta - 2*SE (tolerance + estimation
error, as the theorem states it). The anchor check is conservative:
the held-out estimate must clear the tolerance by one SE (the
per-category analogue of the margin), so the deployed true level stays
within tolerance + estimation error.

Pure stdlib. Determinism flows through SplitMix64 (same u64
arithmetic and draw order as the Rust port); normals use an
Irwin-Hall-12 sum so the only float operations anywhere are +, -, *
and /, which are bit-identical across Python and Rust. Float sums
that feed a decision use `_fsum` (plain left-to-right): CPython
3.12+ built-in sum() uses Neumaier compensated summation for floats,
which can differ by 1 ulp from a naive left-to-right sum -- and 1 ulp
is enough to flip a borderline acceptance decision.
"""

import math

CANONICAL_SEED = 20261202
N_SEEDS = 30

# --- World / TAME parameters -------------------------------------------
# Five task categories, all starting at 70 points.
N_CATEGORIES = 5
START_LEVEL = 70.0
# Tolerance eta: a category may fall at most eta below its anchor.
ETA = 3.0
# Anchor check allows z_anchor standard errors of estimation error
# below the tolerance (the theorem's "tolerance + estimation error").
# The check is applied conservatively: the held-out estimate must
# clear the tolerance by z_anchor SEs (a per-category margin, the
# analogue of the margin on the average) -- i.e. the rule decides on
# the lower confidence bound, not the point estimate. With the point
# estimate the anchor systematically permits losses in the band
# [anchor-eta-z*SE, anchor-eta]; deciding on the lower bound is what
# keeps the deployed true level within tolerance + estimation error.
Z_ANCHOR = 1.0
# Margin: accept only if the estimated average gain exceeds
# z_margin standard errors of the mean-difference estimate.
Z_MARGIN = 1.0
# Item noise; per-category estimate SEs follow from the sample sizes.
SIGMA_ITEM = 10.0
N_SEEN = 16    # items per category the proposer selects on
N_HELD = 32    # items per category the acceptance rule decides on
# The start state is evaluated once, thoroughly (SE 0.5): the anchor
# reference must be precise, and the one-time cost is amortized over
# the whole loop -- this is part of the guarantee's evaluation cost.
N_START = 400
ROUNDS = 120
N_CANDIDATES = 3
# Proposer: base average gain per candidate, plus per-category spread.
# Calibrated so the loop improves slowly (mean gain ~+0.3 per accepted
# update) while per-category steps are volatile enough that a category
# random-walks near the start level: without an anchor it is lost in
# ~half the runs, with the start/record anchor in ~none. See the
# session README for the calibration sweeps.
BASE_GAIN_MEAN = 0.0
BASE_GAIN_SD = 0.2
CAT_SD = 1.0
# With this probability a candidate is a trade-off: one victim category
# loses, the others gain a little, the average still rises.
TRADEOFF_P = 0.5
TRADEOFF_LOSS = (2.0, 3.0)
TRADEOFF_BOOST = 0.0
# With this probability a candidate repairs the currently weakest
# category (self-improvement loops do try to fix regressions); this is
# what makes intermediate losses transient and the final state clean.
REPAIR_P = 0.25
REPAIR_BOOST = (0.5, 1.5)

RULES = ("none", "incumbent", "start", "record")

_MASK64 = (1 << 64) - 1


class SplitMix64:
    """Deterministic RNG; bit-identical to the Rust port."""

    def __init__(self, seed):
        self.state = seed & _MASK64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def uniform(self):
        """Uniform in [0, 1)."""
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def normal01(self):
        """Approx N(0, 1) via Irwin-Hall-12: sum of 12 uniforms minus 6.

        Addition only, so the result is bit-identical in Python and Rust
        (no log/cos/sin, whose libm results need not match bit for bit).
        """
        s = 0.0
        for _ in range(12):
            s += self.uniform()
        return s - 6.0


def _fsum(values):
    """Plain left-to-right float sum (see module docstring)."""
    s = 0.0
    for v in values:
        s += v
    return s


def _mean(values):
    return _fsum(values) / len(values)


def se_seen():
    """Per-category SE of the proposer's seen-data estimate."""
    return SIGMA_ITEM / math.sqrt(N_SEEN)


def se_held(n_held=N_HELD):
    """Per-category SE of the held-out estimate the rule decides on."""
    return SIGMA_ITEM / math.sqrt(n_held)


def _argmax(values):
    best, bi = values[0], 0
    for i in range(1, len(values)):
        if values[i] > best:
            best, bi = values[i], i
    return bi


def _argmin(values):
    best, bi = values[0], 0
    for i in range(1, len(values)):
        if values[i] < best:
            best, bi = values[i], i
    return bi


def _propose(rng, true_state):
    """One candidate's true per-category deltas.

    Draw order (must match the Rust port exactly): one normal for the
    base gain, one normal per category, then -- only when the
    trade-off branch fires -- one uniform for the victim choice and
    one for the loss size; then -- only when the repair branch fires
    -- one uniform for the boost size. The victim/repair branches are
    decided by one uniform each, drawn in that order.
    """
    g = BASE_GAIN_MEAN + BASE_GAIN_SD * rng.normal01()
    delta = [g + CAT_SD * rng.normal01() for _ in range(N_CATEGORIES)]
    if rng.uniform() < TRADEOFF_P:
        victim = int(rng.uniform() * N_CATEGORIES)
        loss = TRADEOFF_LOSS[0] + (TRADEOFF_LOSS[1] - TRADEOFF_LOSS[0]) * rng.uniform()
        for k in range(N_CATEGORIES):
            if k == victim:
                delta[k] -= loss
            else:
                delta[k] += TRADEOFF_BOOST
    if rng.uniform() < REPAIR_P:
        worst = _argmin(true_state)
        boost = REPAIR_BOOST[0] + (REPAIR_BOOST[1] - REPAIR_BOOST[0]) * rng.uniform()
        delta[worst] += boost
    return delta


def run_loop(seed, rule, margin=True, n_held=N_HELD):
    """Run one self-improvement loop; return its deployed-state history.

    `rule` is one of "none", "incumbent", "start", "record".
    `margin` turns the margin on the average score on/off.
    `n_held` is the held-out sample size per category (the evaluation
    data the proposer has not seen).

    Returns a dict: true deployed states (list of per-category lists,
    initial state first), accepted count, eval items consumed, and the
    per-state loss flags used by the experiment aggregator.
    """
    if rule not in RULES:
        raise ValueError("unknown rule: %r" % (rule,))
    rng = SplitMix64(seed)
    se_h = se_held(n_held)
    se_s = se_seen()
    se_start = SIGMA_ITEM / math.sqrt(N_START)
    k = N_CATEGORIES

    true_state = [START_LEVEL] * k
    # Held-out estimate of the start state: anchor reference for the
    # start/record rules. Measured on N_START items, so the anchor
    # reference itself is precise (SE 0.5); the anchor slack below
    # covers only the per-decision held-out noise, not
    # anchor-reference noise.
    est_start = [START_LEVEL + se_start * rng.normal01() for _ in range(k)]
    anchor_start = list(est_start)
    anchor_record = list(est_start)

    margin_abs = Z_MARGIN * math.sqrt(2.0) * se_h / math.sqrt(k) if margin else 0.0
    # Conservative anchor: the estimate must clear anchor - eta by
    # z_anchor SEs (see the Z_ANCHOR comment above).
    anchor_slack = Z_ANCHOR * se_h

    states = [list(true_state)]
    accepted = 0
    for _ in range(ROUNDS):
        candidates = [_propose(rng, true_state) for _ in range(N_CANDIDATES)]
        # Proposer selects on seen data (winner's curse).
        seen_means = []
        for delta in candidates:
            seen = [delta[j] + se_s * rng.normal01() for j in range(k)]
            seen_means.append(_mean(seen))
        winner = _argmax(seen_means)
        delta = candidates[winner]
        # Acceptance decides on fresh held-out data the proposer never
        # saw -- and the incumbent is RE-EVALUATED on that same fresh
        # data. Comparing against the stale estimate that deployed the
        # incumbent would ratchet the bar upward: that estimate won by
        # passing the margin, so it is upward-biased, and every
        # acceptance would raise the bar by a biased amount until
        # nothing passes. A paired fresh evaluation keeps both sides
        # unbiased; it costs one extra held-out evaluation per round,
        # which is part of the guarantee's evaluation cost.
        est_cur = [true_state[j] + se_h * rng.normal01() for j in range(k)]
        est_new = [true_state[j] + delta[j] + se_h * rng.normal01()
                   for j in range(k)]
        mean_gain = _mean(est_new) - _mean(est_cur)
        if mean_gain <= margin_abs:
            continue
        if rule == "incumbent":
            anchor = est_cur
        elif rule == "start":
            anchor = anchor_start
        elif rule == "record":
            anchor = anchor_record
        else:
            anchor = None
        if anchor is not None:
            ok = True
            for j in range(k):
                if est_new[j] < anchor[j] - ETA + anchor_slack:
                    ok = False
                    break
            if not ok:
                continue
        # Accept: deploy the true deltas; the held-out estimate becomes
        # (for record) the new best.
        for j in range(k):
            true_state[j] += delta[j]
        for j in range(k):
            if est_new[j] > anchor_record[j]:
                anchor_record[j] = est_new[j]
        accepted += 1
        states.append(list(true_state))

    # Held-out items: one thorough start evaluation plus, per round,
    # a paired evaluation of incumbent and candidate.
    eval_items = k * (N_START + 2 * ROUNDS * n_held)
    return {
        "seed": seed,
        "rule": rule,
        "margin": margin,
        "n_held": n_held,
        "states": states,
        "accepted": accepted,
        "eval_items": eval_items,
        "final_mean": _mean(true_state),
        "final_state": list(true_state),
    }


def _loss_flags(result, threshold):
    """Category-loss flags for one run at a given loss threshold.

    A state counts as a loss when some category's true score is below
    `threshold` while the state's average has risen above start.
    Returns (loss_at_any_state, loss_at_final_state).
    """
    any_loss = False
    for state in result["states"]:
        if _mean(state) > START_LEVEL and min(state) < threshold:
            any_loss = True
            break
    final = result["final_state"]
    final_loss = _mean(final) > START_LEVEL and min(final) < threshold
    return any_loss, final_loss


def run_experiment(seeds=range(N_SEEDS), rules=None, margin=True,
                   n_held=N_HELD):
    """Run every rule over the given seeds; return aggregated metrics.

    `rules` is a list of (rule, margin) pairs; default is all four
    anchors with the margin on. Metrics per rule: runs (out of n)
    with a category lost at any deployed state / at the final state
    only, under the strict threshold (start - eta) and under the
    guaranteed threshold (start - eta - 2*SE, tolerance + estimation
    error as the theorem states it); runs where the deployed average
    ever fell below start, and where the FINAL average is below start;
    the mean worst dip of the deployed average below start, and the
    mean deepest category shortfall below start (the margin bounds
    the former, the anchor the latter); mean final average gain;
    mean accepted updates; eval items per accepted update.
    """
    if rules is None:
        rules = [(r, margin) for r in RULES]
    se_h = se_held(n_held)
    strict = START_LEVEL - ETA
    guaranteed = START_LEVEL - ETA - 2.0 * se_h
    out = {}
    for rule, use_margin in rules:
        runs = [run_loop(CANONICAL_SEED + s, rule, margin=use_margin,
                         n_held=n_held) for s in seeds]
        n = len(runs)
        ls_any = ls_fin = lg_any = lg_fin = 0
        avg_fell = 0
        final_below = 0
        dips = []
        shortfalls = []
        gains = []
        accs = []
        for r in runs:
            a, f = _loss_flags(r, strict)
            ls_any += a
            ls_fin += f
            a, f = _loss_flags(r, guaranteed)
            lg_any += a
            lg_fin += f
            means = [_mean(s) for s in r["states"]]
            if any(m < START_LEVEL for m in means):
                avg_fell += 1
            if r["final_mean"] < START_LEVEL:
                final_below += 1
            # Worst dip of the deployed average below start (the margin
            # bounds this; without a margin the dip is deeper).
            dips.append(min(means) - START_LEVEL)
            # Deepest shortfall of any category below start at any
            # deployed state (the anchor bounds this).
            shortfalls.append(min(min(s) for s in r["states"]) - START_LEVEL)
            gains.append(r["final_mean"] - START_LEVEL)
            accs.append(r["accepted"])
        mean_acc = _fsum(accs) / n
        out["%s%s" % (rule, "" if use_margin else "_nomargin")] = {
            "n_runs": n,
            "loss_any_strict": ls_any,
            "loss_final_strict": ls_fin,
            "loss_any_guaranteed": lg_any,
            "loss_final_guaranteed": lg_fin,
            "avg_ever_fell_below_start": avg_fell,
            "final_mean_below_start": final_below,
            "mean_worst_avg_dip": _fsum(dips) / n,
            "mean_deepest_category_shortfall": _fsum(shortfalls) / n,
            "mean_final_gain": _fsum(gains) / n,
            "mean_accepted": mean_acc,
            "eval_items_per_run": runs[0]["eval_items"],
            "eval_items_per_accept": (runs[0]["eval_items"] / mean_acc
                                      if mean_acc else None),
        }
    return out
