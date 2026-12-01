"""Shared-resource orchestration: local guarantees do not compose
(arXiv:2611.39149).

The paper's claim: three travel planners (itinerary, budget, packing)
that are each sound alone break one shared money budget when run in
sequence -- on 2,728 requests over 88 trips, sequential composition
breaks the shared limit for 20.7% of the budgeted requests that have a
feasible plan, and frontier LLMs exceed the money limit in 15-30% of
cases even with a verifier. The paper's orchestrator composes the three
capabilities unchanged: (1) a slack gate estimates from one joint cost
model whether a shared resource is at risk, (2) only the components
that draw on such a resource are solved jointly, (3) every released
plan is certified on cost scenarios independent of the gate's sample.
It releases no plan an independent re-simulation rejects, returns a
plan wherever exhaustive search over the same components finds one
(mean utility gap 0.0067), and needs about half as many component
calls as always solving jointly. Four lessons: the margin must be
computed on the joint total; a plan selected on a sample appears safer
on that sample (22% of releases fail without certification);
certification corrects sampling error but not model error; the gate
check itself must be cheap.

This module reproduces the mechanism deterministically on a synthetic
travel world: each request has a money budget and three component
menus; every item has a true (unknown) cost and a utility; planners
see only noisy cost estimates (scenarios). Sequential composition fills
each component against the remaining budget on its own sample, so the
winner's curse on the samples pushes the true joint total over the
budget. The orchestrator gates the sequential plan on the joint total,
solves jointly only when at risk, and certifies every release on fresh
independent scenarios; a plan that fails certification is repaired by
trimming (dropping the lowest-value items, guided by the gate sample
-- zero component calls) rather than by re-solving, which is what
keeps the safe path at 3 calls against always-joint's 6.
Pure stdlib. Determinism flows through SplitMix64, implemented
identically in the Rust port (same u64 arithmetic, same draw order);
normals use an Irwin-Hall-12 sum so the only float operations anywhere
are +, -, *, / and sqrt, which are bit-identical across Python and
Rust. Rounding is round-half-up on non-negative values in both.
Float sums that feed a decision use `_fsum` (plain left-to-right):
CPython 3.12+ built-in sum() uses Neumaier compensated summation for
floats, which can differ by 1 ulp from a naive left-to-right sum --
and 1 ulp is enough to flip a borderline greedy decision, as found
2026-12-01 on seed 49 (always-joint plan differed on one request).
Integer sums are exact either way and keep built-in sum().
"""

import math

CANONICAL_SEED = 20261201

# --- World ---------------------------------------------------------------
# Three components, each with a menu of items (utility, true cost).
# Costs are integer dollars; utilities are integer points.
COMPONENTS = ("itinerary", "budget", "packing")
ITEMS_PER_COMPONENT = (8, 6, 8)
UTILITY_RANGE = (5, 30)
COST_RANGES = ((40, 160), (30, 120), (20, 100))
BUDGET_RANGE = (900, 1600)

# --- Cost model ----------------------------------------------------------
# A scenario is one noisy estimate of every item's true cost:
# estimate = true * (1 + REL_NOISE * z), z ~ approx N(0, 1).
REL_NOISE = 0.15
# Scenarios each component planner sees alone. K_COMPONENT = 2 is a
# calibration choice: with only two scenarios per component the
# cost estimates are noisy enough for the winner's curse to bite
# (sequential overrun ~0.17, matching the paper's 0.207); at
# K_COMPONENT = 16 the same world overruns only ~0.05 because the
# bias is too small to beat the greedy fill's leftover slack.
K_COMPONENT = 2
K_GATE = 24        # scenarios in the gate's one joint cost model
K_CERT = 32        # fresh scenarios used to certify a release
K_RESIM = 32       # fresh scenarios in the independent re-simulation

# --- Orchestrator --------------------------------------------------------
# Gate: at risk iff the joint slack on the gate sample is below
# Z_GATE standard errors of the joint mean (margin on the JOINT total).
# Z_GATE = 0: at risk iff the independent joint evaluation already
# shows the sequential plan over budget (no slack at all).
Z_GATE = 0.0
# Certification: pass iff the fresh-sample mean plus Z_CERT standard
# errors stays within budget.
Z_CERT = 2.5
# Joint re-solve margin (mean + JOINT_Z * sd <= budget on the gate sample).
JOINT_Z = 1.0
# Trim escalation: a plan that fails certification is trimmed until
# its gate-sample mean + target_z * SE <= budget, then re-certified;
# target_z escalates if it still fails. Trimming costs no component
# calls (it reuses the gate sample and drops items, it never replans).
TRIM_ZS = (2.5, 3.0, 3.5, 4.0)
# Always-joint baseline: coordinate-descent passes over the components.
JOINT_PASSES = 2
# Model-error probe: scale every true cost by this much and re-check
# the released plans (certification sees the same model, so it cannot
# catch a shift in the model itself).
MODEL_SHIFT = 1.10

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

    def randint(self, lo, hi):
        """Uniform integer in [lo, hi] (inclusive)."""
        return lo + (self.next_u64() % (hi - lo + 1))


def _round_half_up(x):
    """Round a non-negative float to the nearest int, halves up.

    Python's round() is banker's rounding and Rust's f64::round is
    half-away-from-zero, so both ports use this explicit rule instead.
    """
    return int(x + 0.5)


def _fsum(values):
    """Plain left-to-right float sum, matching Rust's Iterator::sum.

    See the module docstring: CPython 3.12+ sum() compensates
    (Neumaier) and can differ by 1 ulp from a naive fold.
    """
    total = 0.0
    for v in values:
        total += v
    return total


# --- World generation ------------------------------------------------------

class Request:
    """One travel request: a budget and three component menus.

    items: flat list of (utility, true_cost); component c owns the
    slice ITEMS_PER_COMPONENT[c]. A plan is a tuple of item indices.
    """

    __slots__ = ("budget", "items")

    def __init__(self, budget, items):
        self.budget = budget
        self.items = items

    def component_slice(self, c):
        lo = sum(ITEMS_PER_COMPONENT[:c])
        return lo, lo + ITEMS_PER_COMPONENT[c]

    def true_cost(self, plan):
        return sum(self.items[i][1] for i in plan)

    def utility(self, plan):
        return sum(self.items[i][0] for i in plan)


def generate_request(rng):
    """Draw one request: budget, then per-component item menus."""
    budget = rng.randint(*BUDGET_RANGE)
    items = []
    for c in range(len(COMPONENTS)):
        lo, hi = COST_RANGES[c]
        for _ in range(ITEMS_PER_COMPONENT[c]):
            utility = rng.randint(*UTILITY_RANGE)
            cost = rng.randint(lo, hi)
            items.append((utility, cost))
    return Request(budget, items)


# --- Cost scenarios ----------------------------------------------------------

def estimate_cost(rng, true_cost):
    """One noisy scenario estimate of an item's true cost (integer $)."""
    z = rng.normal01()
    return max(1, _round_half_up(true_cost * (1.0 + REL_NOISE * z)))


def sample_estimates(rng, items, n_scenarios):
    """Per-item scenario estimates: list over items of lists over scenarios.

    Draw order is fixed (item-major, then scenario) and shared with the
    Rust port, so the same seed yields the same estimates in both.
    """
    return [[estimate_cost(rng, cost) for _ in range(n_scenarios)]
            for (_utility, cost) in items]


def _item_stats(estimates):
    """Per-item (mean, variance) over its scenario estimates."""
    out = []
    for est in estimates:
        k = len(est)
        mean = sum(est) / k
        var = _fsum((x - mean) * (x - mean) for x in est) / k
        out.append((mean, var))
    return out


def _plan_scenario_totals(plan, estimates):
    """Per-scenario total cost of a plan (one total per scenario)."""
    k = len(estimates[0])
    return [sum(estimates[i][s] for i in plan) for s in range(k)]


def _mean_sd(values):
    k = len(values)
    mean = sum(values) / k
    var = _fsum((v - mean) * (v - mean) for v in values) / k
    return mean, math.sqrt(var)


# --- Component planners (each sound alone) ---------------------------------

def greedy_plan(utils, stats, limit, margin_z):
    """Greedy knapsack by utility / mean-cost ratio.

    Adds items in ratio order (ties by index) while
    mean + margin_z * sd stays within ``limit``. With margin_z == 0
    the returned plan's sample-mean cost is <= limit by construction:
    the component is sound alone, on its own sample.
    Returns a tuple of selected indices (into utils/stats).
    """
    order = sorted(range(len(utils)),
                   key=lambda i: (-utils[i] / stats[i][0], i))
    selected = []
    mean_sum = 0.0
    var_sum = 0.0
    for i in order:
        mean_i, var_i = stats[i]
        new_mean = mean_sum + mean_i
        new_sd = math.sqrt(var_sum + var_i)
        if new_mean + margin_z * new_sd <= limit:
            selected.append(i)
            mean_sum = new_mean
            var_sum += var_i
    return tuple(selected)


def sequential_compose(request, rng):
    """Run the three components in sequence, each on its own sample.

    Component c may spend at most its fair share of the budget still
    left (remaining / components left): this keeps each component
    sound alone within its allotment without letting the first
    component hog the whole shared budget, while the total still
    fills to within one item of the budget -- so the composition
    still breaks the shared limit through the winner's curse on the
    components' own samples. Returns (plan, calls, samples): plan is
    a tuple of global item indices, calls is 3, samples are the
    per-component scenario estimates.
    """
    plan = []
    calls = 0
    samples = []
    remaining = float(request.budget)
    n_comp = len(COMPONENTS)
    for c in range(n_comp):
        lo, hi = request.component_slice(c)
        items = request.items[lo:hi]
        estimates = sample_estimates(rng, items, K_COMPONENT)
        samples.append(estimates)
        stats = _item_stats(estimates)
        utils = [u for (u, _c) in items]
        allotment = remaining / (n_comp - c)
        sel = greedy_plan(utils, stats, allotment, 0.0)
        plan.extend(lo + i for i in sel)
        remaining -= _fsum(stats[i][0] for i in sel)
        calls += 1
    return tuple(plan), calls, samples


# --- Slack gate --------------------------------------------------------------

def slack_gate(request, plan, gate_estimates):
    """Is the shared resource at risk? Margin on the JOINT total.

    Evaluates the plan on the gate's one joint cost model (a shared
    scenario sample, independent of every component's own sample, so
    the evaluation is not optimistically biased by selection).
    Returns (at_risk, slack, sd, se): slack = budget - mean joint
    cost; at risk iff slack < Z_GATE * se, where se is the standard
    error of the joint mean. The gate itself makes no component call.
    """
    totals = _plan_scenario_totals(plan, gate_estimates)
    mean, sd = _mean_sd(totals)
    se = sd / math.sqrt(len(totals))
    slack = request.budget - mean
    return (slack < Z_GATE * se), slack, sd, se


# --- Joint solving -----------------------------------------------------------

def joint_solve(request, gate_estimates, margin_z):
    """Solve all components jointly on the gate sample: one greedy
    pass over every item, constrained by mean + margin_z * sd <= budget.
    Returns (plan, calls): the joint solve invokes each component's
    planner once, so it costs 3 component calls.
    """
    stats = _item_stats(gate_estimates)
    utils = [u for (u, _c) in request.items]
    plan = greedy_plan(utils, stats, float(request.budget), margin_z)
    return plan, len(COMPONENTS)


def always_joint(request, gate_estimates):
    """Always-solve-jointly baseline: coordinate descent.

    Two passes; each pass re-solves each component against the budget
    left by the other components' current selections, all on the joint
    sample. Costs 2 passes x 3 components = 6 component calls. No
    certification is applied (the baseline is the paper's
    always-joint comparison for call counts).
    """
    stats = _item_stats(gate_estimates)
    selections = [() for _ in COMPONENTS]
    calls = 0
    for _ in range(JOINT_PASSES):
        for c in range(len(COMPONENTS)):
            lo, hi = request.component_slice(c)
            others = _fsum(stats[i][0] for d in range(len(COMPONENTS))
                           if d != c for i in selections[d])
            utils = [u for (u, _c) in request.items[lo:hi]]
            sel = greedy_plan(utils, stats[lo:hi],
                              float(request.budget) - others, 0.0)
            selections[c] = tuple(lo + i for i in sel)
            calls += 1
    plan = tuple(i for sel in selections for i in sel)
    return plan, calls


# --- Certification and re-simulation ------------------------------------------

def certify(request, plan, rng):
    """Certify a plan on fresh scenarios independent of the gate sample.

    Draws K_CERT fresh scenarios for the plan's items only and passes
    iff the fresh-sample mean plus Z_CERT standard errors stays within
    budget. Returns True/False.
    """
    if not plan:
        return False
    items = [request.items[i] for i in plan]
    estimates = sample_estimates(rng, items, K_CERT)
    totals = _plan_scenario_totals(tuple(range(len(plan))), estimates)
    mean, sd = _mean_sd(totals)
    se = sd / math.sqrt(len(totals))
    return mean + Z_CERT * se <= request.budget


def resimulate(request, plan, rng):
    """Independent re-simulation: fresh scenarios, plain check.

    Returns True if the re-simulation REJECTS the plan, i.e. the
    fresh-sample mean cost exceeds the budget. This is the plain
    truth check the paper's "releases no plan an independent
    re-simulation rejects" refers to; certification is stricter than
    this check by its Z_CERT margin.
    """
    if not plan:
        return True
    items = [request.items[i] for i in plan]
    estimates = sample_estimates(rng, items, K_RESIM)
    totals = _plan_scenario_totals(tuple(range(len(plan))), estimates)
    mean, _sd = _mean_sd(totals)
    return mean > request.budget


# --- Exhaustive search (oracle) ------------------------------------------------

def exhaustive_optimum(request):
    """Exact DP knapsack on TRUE costs: max utility with true total
    <= budget. Returns (utility, plan). The oracle the orchestrator's
    recovery and utility gap are measured against.
    """
    budget = request.budget
    # dp[b] = (utility, plan) best with true cost exactly b (or less).
    dp = [(-1, ()) for _ in range(budget + 1)]
    dp[0] = (0, ())
    for idx, (utility, cost) in enumerate(request.items):
        for b in range(budget - cost, -1, -1):
            if dp[b][0] >= 0:
                cand = dp[b][0] + utility
                if cand > dp[b + cost][0]:
                    dp[b + cost] = (cand, dp[b][1] + (idx,))
    best = max(dp, key=lambda t: t[0])
    return best


# --- Trim repair (zero component calls) --------------------------------------

def trim_plan(request, plan, gate_estimates, target_z):
    """Drop the lowest-value items until the plan fits on the gate sample.

    Drops items in ascending utility / mean-cost order until
    mean + target_z * SE <= budget, where mean/SE are the plan's
    per-scenario totals on the gate sample. Guided only by the gate
    sample (never by a certification sample, so the later fresh
    certification stays unbiased). Costs no component call: it
    reuses the gate sample and drops items, it never replans.
    Returns the trimmed plan (possibly empty).
    """
    if not plan:
        return plan
    stats = _item_stats(gate_estimates)
    remaining = list(plan)
    while remaining:
        totals = _plan_scenario_totals(tuple(remaining), gate_estimates)
        mean, sd = _mean_sd(totals)
        se = sd / math.sqrt(len(totals))
        if mean + target_z * se <= request.budget:
            break
        # Drop the item with the lowest utility per mean dollar.
        worst = min(remaining,
                    key=lambda i: (request.items[i][0] / stats[i][0], i))
        remaining.remove(worst)
    return tuple(remaining)


# --- The orchestrator ----------------------------------------------------------

def orchestrate(request, rng, seq_plan, gate_estimates):
    """Slack gate + joint-only-if-at-risk + certification + trim repair.

    ``seq_plan`` is the sequential composition (3 component calls,
    already spent by the caller) and ``gate_estimates`` is the one
    joint cost model. The gate (0 component calls) evaluates the
    sequential plan on the joint total; at risk -> one joint re-solve
    (+3 calls); safe -> keep the sequential plan (3 calls total).
    Every release is certified on fresh scenarios drawn from ``rng``;
    a plan that fails is trimmed (0 calls) and re-certified, with the
    trim target escalated, until it passes or empties. Returns a dict
    with the plan (or None), component calls, the path taken, whether
    the gate flagged the request at risk, and how many items trimming
    dropped.
    """
    at_risk, slack, sd, se = slack_gate(request, seq_plan, gate_estimates)
    if at_risk:
        plan, joint_calls = joint_solve(request, gate_estimates, JOINT_Z)
        calls = len(COMPONENTS) + joint_calls
        base_path = "joint-z=%.1f" % JOINT_Z
    else:
        plan = seq_plan
        calls = len(COMPONENTS)
        base_path = "sequential"
    n_dropped = 0
    for target_z in TRIM_ZS:
        trimmed = trim_plan(request, plan, gate_estimates, target_z)
        n_dropped += len(plan) - len(trimmed)
        plan = trimmed
        if not plan:
            break
        if certify(request, plan, rng):
            return {"plan": plan, "calls": calls,
                    "path": "%s+trim-z=%.1f" % (base_path, target_z),
                    "at_risk": at_risk, "slack": slack, "sd": sd, "se": se,
                    "trimmed": n_dropped}
    return {"plan": None, "calls": calls, "path": "no-plan",
            "at_risk": at_risk, "slack": slack, "sd": sd, "se": se,
            "trimmed": n_dropped}


# --- Experiment ------------------------------------------------------------------

def run_experiment(n_requests=300, seed=CANONICAL_SEED):
    """Run all policies on the same requests and compare.

    Returns a dict of measured metrics. Draw order per request is
    fixed and linear (request, sequential samples, gate sample,
    orchestrator certification draws, sequential-certification draw,
    sequential re-simulation draw, released-plan re-simulation draw)
    and shared with the Rust port.
    """
    rng = SplitMix64(seed)
    agg = {
        "n_requests": n_requests,
        "seed": seed,
        "feasible": 0,
        "sequential_overrun": 0,       # true total > budget
        "sequential_cert_fail": 0,     # raw sequential plan fails cert
        "sequential_resim_fail": 0,    # raw sequential plan fails a
                                        # fresh re-simulation (plain check)
        "always_joint_overrun": 0,
        "always_joint_calls": 0,
        "orchestrator_calls": 0,
        "orchestrator_released": 0,
        "orchestrator_resim_reject": 0,
        "orchestrator_true_overrun": 0,
        "orchestrator_recovered": 0,   # released whenever exhaustive finds one
        "utility_gap_sum": 0.0,
        "utility_gap_n": 0,
        "at_risk": 0,
        "at_risk_overrun": 0,          # gate discrimination: sequential
        "at_risk_n": 0,                # overrun rate among flagged vs
        "safe_overrun": 0,             # safe requests
        "safe_n": 0,
        "trimmed_total": 0,
        "model_shift_overrun": 0,      # released plans over budget at +10% costs
        "sequential_utility_sum": 0,
        "exhaustive_utility_sum": 0,
    }
    for _ in range(n_requests):
        request = generate_request(rng)

        # Sequential baseline (own samples) and its truth.
        seq_plan, _seq_calls, _s = sequential_compose(request, rng)
        seq_true = request.true_cost(seq_plan)
        seq_over = seq_true > request.budget

        # One joint cost model for the gate / joint solving.
        gate_estimates = sample_estimates(rng, request.items, K_GATE)

        # Always-joint baseline on the same joint sample.
        aj_plan, aj_calls = always_joint(request, gate_estimates)
        aj_over = request.true_cost(aj_plan) > request.budget

        # Oracle.
        exh_util, _exh_plan = exhaustive_optimum(request)
        feasible = exh_util > 0

        # The orchestrator: gate on the same joint sample, certify on
        # fresh draws from the main stream.
        orch = orchestrate(request, rng, seq_plan, gate_estimates)
        orch_plan = orch["plan"]

        # Certification lesson: does the raw sequential plan fail cert
        # on fresh scenarios, and does it fail a plain fresh
        # re-simulation? (Fresh draws, independent of everything.)
        # The re-simulation failure is the paper's "22% of releases
        # fail without certification" number.
        seq_cert = certify(request, seq_plan, rng)
        seq_resim_fail = resimulate(request, seq_plan, rng)

        # Re-simulation of the released plan, and its true cost.
        orch_reject = None
        orch_true_over = None
        if orch_plan is not None:
            orch_reject = resimulate(request, orch_plan, rng)
            orch_true_over = request.true_cost(orch_plan) > request.budget

        agg["always_joint_calls"] += aj_calls
        agg["orchestrator_calls"] += orch["calls"]
        agg["at_risk"] += 1 if orch["at_risk"] else 0
        agg["trimmed_total"] += orch["trimmed"]
        if feasible:
            agg["feasible"] += 1
            agg["sequential_overrun"] += 1 if seq_over else 0
            agg["sequential_cert_fail"] += 0 if seq_cert else 1
            agg["sequential_resim_fail"] += 1 if seq_resim_fail else 0
            agg["always_joint_overrun"] += 1 if aj_over else 0
            if orch["at_risk"]:
                agg["at_risk_n"] += 1
                agg["at_risk_overrun"] += 1 if seq_over else 0
            else:
                agg["safe_n"] += 1
                agg["safe_overrun"] += 1 if seq_over else 0
            agg["sequential_utility_sum"] += request.utility(seq_plan)
            agg["exhaustive_utility_sum"] += exh_util
            if orch_plan is not None:
                agg["orchestrator_released"] += 1
                agg["orchestrator_recovered"] += 1
                agg["orchestrator_resim_reject"] += 1 if orch_reject else 0
                agg["orchestrator_true_overrun"] += 1 if orch_true_over else 0
                agg["utility_gap_sum"] += (
                    (exh_util - request.utility(orch_plan)) / exh_util
                    if exh_util > 0 else 0.0)
                agg["utility_gap_n"] += 1
                # Model-error probe: +10% on every true cost.
                shifted = sum(
                    _round_half_up(request.items[i][1] * MODEL_SHIFT)
                    for i in orch_plan)
                agg["model_shift_overrun"] += (
                    1 if shifted > request.budget else 0)

    f = agg["feasible"]
    rel = agg["orchestrator_released"]
    return {
        "params": {
            "n_requests": n_requests,
            "seed": seed,
            "rel_noise": REL_NOISE,
            "k_component": K_COMPONENT,
            "k_gate": K_GATE,
            "k_cert": K_CERT,
            "k_resim": K_RESIM,
            "z_gate": Z_GATE,
            "z_cert": Z_CERT,
            "joint_z": JOINT_Z,
            "trim_zs": list(TRIM_ZS),
            "joint_passes": JOINT_PASSES,
            "model_shift": MODEL_SHIFT,
            "budget_range": list(BUDGET_RANGE),
            "items_per_component": list(ITEMS_PER_COMPONENT),
        },
        "n_requests": n_requests,
        "n_feasible": f,
        "sequential_overrun_rate": agg["sequential_overrun"] / f,
        "sequential_cert_fail_rate": agg["sequential_cert_fail"] / f,
        "sequential_resim_fail_rate": agg["sequential_resim_fail"] / f,
        "always_joint_overrun_rate": agg["always_joint_overrun"] / f,
        "always_joint_mean_calls": agg["always_joint_calls"] / n_requests,
        "orchestrator_mean_calls": agg["orchestrator_calls"] / n_requests,
        "orchestrator_call_ratio": (
            agg["orchestrator_calls"] / agg["always_joint_calls"]),
        "at_risk_rate": agg["at_risk"] / n_requests,
        "gate_flagged_overrun_rate": (
            agg["at_risk_overrun"] / agg["at_risk_n"]
            if agg["at_risk_n"] else None),
        "gate_safe_overrun_rate": (
            agg["safe_overrun"] / agg["safe_n"] if agg["safe_n"] else None),
        "mean_items_trimmed": agg["trimmed_total"] / n_requests,
        "orchestrator_released": rel,
        "orchestrator_resim_reject_rate": (
            agg["orchestrator_resim_reject"] / rel if rel else None),
        "orchestrator_true_overrun_rate": (
            agg["orchestrator_true_overrun"] / rel if rel else None),
        "orchestrator_recovery_rate": (
            agg["orchestrator_recovered"] / f),
        "mean_utility_gap": (
            agg["utility_gap_sum"] / agg["utility_gap_n"]
            if agg["utility_gap_n"] else None),
        "model_shift_overrun_rate": (
            agg["model_shift_overrun"] / rel if rel else None),
        "mean_sequential_utility": agg["sequential_utility_sum"] / f,
        "mean_exhaustive_utility": agg["exhaustive_utility_sum"] / f,
    }
