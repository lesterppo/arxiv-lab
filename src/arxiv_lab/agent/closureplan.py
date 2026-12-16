"""ClosurePlan action-space compilation (arXiv:2612.24421).

Claim implemented: pre-planning tool selection by relevance alone breaks
invariants -- transitive prerequisites get omitted so plans cannot execute,
and destructive operators stay exposed when safer ones would serve.
ClosurePlan instead compiles a token-budgeted action space that is
executable (AND-OR precondition closure: every selected tool's every
prerequisite fact has at least one selected provider, providers included)
and least-privilege (risk-aware), reporting no tool with a missing
prerequisite, large AppWorld completion gains over relevance selection,
and less high-risk exposure than matched greedy closure at non-inferior
completion.

This module is the reusable core, pure stdlib, no I/O:

- ``Tool``: token ``cost``, ``risk`` in [0, 1], task ``utility``
  (relevance/value if executable), ``provides`` (fact id or ``None``),
  ``prereqs`` (tuple of fact ids, AND semantics; each fact is satisfied
  by ANY selected provider of it, OR semantics).
- ``greedy_relevance``: rank by utility/cost, fill the budget, ignore
  prerequisites and risk (the invariant-breaking baseline).
- ``greedy_closure``: relevance-ranked; add a tool only together with
  its cheapest-provider transitive closure, if that fits the budget
  (risk-blind provider choice).
- ``exact_closure``: exact optimum of ``utility - lambda_risk * risk``
  subject to the token budget AND the closure constraint, by
  branch-and-bound (fractional-knapsack upper bound, greedy-closure
  incumbent, closure-feasibility pruning). Catalogs of ~20-26 tools
  solve in milliseconds-to-seconds; it is exponential in the worst case,
  as the paper's exact MIP formulation also is.
- ``metrics``: executable utility / completion, missing-prerequisite
  count, high-risk exposure, token cost (definitions in its docstring).
- ``random_catalog``: seeded synthetic catalog generator used by the
  CPU test / session experiment (goal tools, safe-vs-risky alternative
  providers per fact, high-risk relevance bait, chained prerequisites).
"""

import bisect

HIGH_RISK = 0.7  # risk >= HIGH_RISK counts as high-risk exposure
DEFAULT_LAMBDA = 1.5


class Tool:
    __slots__ = ("cost", "risk", "utility", "provides", "prereqs")

    def __init__(self, cost, risk, utility, provides=None, prereqs=()):
        self.cost = int(cost)
        self.risk = float(risk)
        self.utility = float(utility)
        self.provides = provides
        self.prereqs = tuple(prereqs)

    def __repr__(self):
        return ("Tool(cost=%r, risk=%.3f, utility=%.3f, provides=%r, "
                "prereqs=%r)" % (self.cost, self.risk, self.utility,
                                  self.provides, self.prereqs))


def _ranked(tools):
    """Relevance rank: utility per token, ties by lower index."""
    return sorted(range(len(tools)),
                  key=lambda i: (-tools[i].utility / tools[i].cost, i))


def greedy_relevance(tools, budget):
    """Fill budget by utility/cost, ignoring prereqs and risk."""
    selected, spent = [], 0
    for i in _ranked(tools):
        if spent + tools[i].cost <= budget:
            selected.append(i)
            spent += tools[i].cost
    return sorted(selected)


def _cheapest_closure(tools, root, already):
    """Tool ids to add so ``root`` is closed, cheapest provider per fact.

    Risk-blind: provider choice is by token cost only (ties by index),
    recursively closing providers' own prerequisites. ``already`` is the
    set of selected ids whose provision counts. Returns a set of new ids,
    or ``None`` if some fact has no provider at all / a cycle blocks it.
    """
    providers = {}
    for i, t in enumerate(tools):
        if t.provides is not None:
            providers.setdefault(t.provides, []).append(i)
    for fact in providers:
        providers[fact].sort(key=lambda i: (tools[i].cost, i))

    added = set()
    provided = {tools[i].provides for i in already
                if tools[i].provides is not None}

    def ensure_tool(i, stack):
        if i in already or i in added:
            return True
        if i in stack:
            return False
        stack.add(i)
        for fact in tools[i].prereqs:
            if fact in provided or any(
                    tools[j].provides == fact for j in added):
                continue
            ok = False
            for p in providers.get(fact, []):
                if p == i:
                    continue
                snapshot = set(added)
                if ensure_tool(p, stack):
                    ok = True
                    break
                added.clear()
                added.update(snapshot)
            if not ok:
                stack.discard(i)
                return False
        stack.discard(i)
        added.add(i)
        return True

    return added if ensure_tool(root, set()) else None


def greedy_closure(tools, budget):
    """Relevance-ranked, add tool + cheapest-provider closure if it fits."""
    selected, spent = set(), 0
    for i in _ranked(tools):
        if i in selected:
            continue
        add = _cheapest_closure(tools, i, selected)
        if add is None:
            continue
        extra = sum(tools[j].cost for j in add)
        if spent + extra <= budget:
            selected |= add
            spent += extra
    return sorted(selected)


def objective(tools, selected, lambda_risk=DEFAULT_LAMBDA):
    return sum(tools[i].utility - lambda_risk * tools[i].risk
               for i in sorted(selected))


def exact_closure(tools, budget, lambda_risk=DEFAULT_LAMBDA):
    """Exact max of utility - lambda*risk s.t. budget + AND-OR closure.

    Branch-and-bound over tools ordered by net-value density. Upper
    bound: current value + fractional knapsack over remaining positive
    net values (relaxes closure, hence valid). Incumbent starts at the
    greedy-closure solution. A node is pruned when a selected tool has
    a missing prerequisite fact with no provider among remaining tools.
    Ties: first optimum found wins (include-branch explored first);
    the incumbent is only replaced on strict improvement > 1e-9.
    """
    n = len(tools)
    value = [t.utility - lambda_risk * t.risk for t in tools]
    order = sorted(range(n), key=lambda i: (-value[i] / tools[i].cost, i))
    # suffix facts that still have a provider at position >= k
    suffix_provides = [set() for _ in range(n + 1)]
    for k in range(n - 1, -1, -1):
        suffix_provides[k] = set(suffix_provides[k + 1])
        if tools[order[k]].provides is not None:
            suffix_provides[k].add(tools[order[k]].provides)

    best_sel = greedy_closure(tools, budget)
    best_val = objective(tools, best_sel, lambda_risk)

    provider_count = {}   # fact -> selected providers
    requirer_count = {}   # fact -> selected tools requiring it
    selected = []
    state = {"missing": 0}  # (tool, fact) pairs with no selected provider
    missing_facts = set()

    def add(i):
        t = tools[i]
        if t.provides is not None:
            if provider_count.get(t.provides, 0) == 0:
                state["missing"] -= requirer_count.get(t.provides, 0)
                missing_facts.discard(t.provides)
            provider_count[t.provides] = provider_count.get(t.provides, 0) + 1
        for fact in t.prereqs:
            requirer_count[fact] = requirer_count.get(fact, 0) + 1
            if provider_count.get(fact, 0) == 0:
                state["missing"] += 1
                missing_facts.add(fact)
        selected.append(i)

    def remove(i):
        t = tools[i]
        for fact in t.prereqs:
            if provider_count.get(fact, 0) == 0:
                state["missing"] -= 1
                if requirer_count[fact] == 1:
                    missing_facts.discard(fact)
            requirer_count[fact] -= 1
        if t.provides is not None:
            provider_count[t.provides] -= 1
            if provider_count[t.provides] == 0:
                state["missing"] += requirer_count.get(t.provides, 0)
                if requirer_count.get(t.provides, 0) > 0:
                    missing_facts.add(t.provides)
        selected.pop()

    # prefix sums over the density order for O(log n) fractional bound;
    # positive net values form a prefix of that order
    prefix_cost, prefix_val = [0], [0.0]
    for i in order:
        prefix_cost.append(prefix_cost[-1] + tools[i].cost)
        prefix_val.append(prefix_val[-1] + value[i])
    n_positive = sum(1 for i in order if value[i] > 0)

    def bound(k, cur_val, spent):
        room = budget - spent
        j = bisect.bisect_right(prefix_cost, prefix_cost[k] + room,
                                k, n_positive + 1) - 1
        total = cur_val + prefix_val[j] - prefix_val[k]
        if j < n_positive:
            i = order[j]
            total += value[i] * (room - (prefix_cost[j] - prefix_cost[k])) \
                / tools[i].cost
        return total

    def search(k, cur_val, spent):
        nonlocal best_sel, best_val
        if state["missing"] == 0 and cur_val > best_val + 1e-9:
            best_val = cur_val
            best_sel = sorted(selected)
        if k == n or bound(k, cur_val, spent) <= best_val + 1e-9:
            return
        if state["missing"] > 0:
            # prune if some missing fact has no remaining provider
            remaining = suffix_provides[k]
            for fact in missing_facts:
                if fact not in remaining:
                    return
        i = order[k]
        if spent + tools[i].cost <= budget:
            add(i)
            search(k + 1, cur_val + value[i], spent + tools[i].cost)
            remove(i)
        search(k + 1, cur_val, spent)

    search(0, 0.0, 0)
    return sorted(best_sel)


def executable_set(tools, selected):
    """Selected tools whose transitive prerequisites are all satisfied.

    Least fixed point: a tool is executable iff every prerequisite fact
    has a selected provider that is itself executable (tools with no
    prerequisites are executable). Cyclic support without a base does
    not count as executable.
    """
    sel = list(selected)
    done = set()
    changed = True
    while changed:
        changed = False
        provided = {tools[i].provides for i in done
                    if tools[i].provides is not None}
        for i in sel:
            if i not in done and all(f in provided
                                     for f in tools[i].prereqs):
                done.add(i)
                changed = True
    return done


def metrics(tools, selected, budget=None):
    """Measured outcome of a compiled action space.

    - executable_utility: sum of utility over executable selected tools
      (transitive prerequisites satisfied, see ``executable_set``).
    - completion: executable_utility / total catalog utility.
    - missing_prereqs: (selected tool, prerequisite fact) pairs with no
      selected provider at all (direct invariant violations).
    - high_risk_count / high_risk_share: selected tools with
      risk >= HIGH_RISK, count and share of selected.
    - token_cost, selected_count, risk_sum, utility_sum (raw, counting
      non-executable tools too).
    """
    sel = sorted(selected)
    exe = executable_set(tools, sel)
    provided = {tools[i].provides for i in sel
                if tools[i].provides is not None}
    total_utility = sum(t.utility for t in tools)
    exe_utility = sum(tools[i].utility for i in sel if i in exe)
    high = sum(1 for i in sel if tools[i].risk >= HIGH_RISK)
    return {
        "selected": sel,
        "selected_count": len(sel),
        "token_cost": sum(tools[i].cost for i in sel),
        "utility_sum": sum(tools[i].utility for i in sel),
        "executable_utility": exe_utility,
        "completion": exe_utility / total_utility if total_utility else 0.0,
        "missing_prereqs": sum(1 for i in sel for f in tools[i].prereqs
                               if f not in provided),
        "nonexecutable_selected": len(sel) - len(exe),
        "high_risk_count": high,
        "high_risk_share": high / len(sel) if sel else 0.0,
        "risk_sum": sum(tools[i].risk for i in sel),
    }


def random_catalog(rng, n_facts=6, n_goals=8, n_bait=4):
    """Seeded synthetic catalog (24 tools by default) + token budget.

    Structure mirrors the paper's failure modes: goal tools carry the
    task utility but need 1-3 prerequisite facts; each fact has a safe
    provider (costlier, low risk) and a destructive provider (cheaper,
    high risk), so cheapest-provider closure systematically exposes
    high-risk operators; some providers themselves require an
    earlier fact (transitive chains, acyclic by fact index); bait tools
    are cheap, moderately useful, high-risk, prerequisite-free
    (destructive operators a relevance ranker happily surfaces).
    Providers carry little direct utility, so relevance ranking starves
    them out. Returns (tools, budget).
    """
    tools = []
    for fact in range(n_facts):
        for safe in (True, False):
            prereqs = ()
            if fact > 0 and rng.random() < 0.35:
                prereqs = (rng.randrange(fact),)
            if safe:
                tools.append(Tool(cost=rng.randint(90, 140),
                                  risk=rng.uniform(0.05, 0.25),
                                  utility=rng.uniform(0.2, 0.8),
                                  provides=fact, prereqs=prereqs))
            else:
                tools.append(Tool(cost=rng.randint(50, 85),
                                  risk=rng.uniform(0.75, 1.0),
                                  utility=rng.uniform(0.2, 0.8),
                                  provides=fact, prereqs=prereqs))
    for _ in range(n_goals):
        k = rng.randint(1, 3)
        prereqs = tuple(sorted(rng.sample(range(n_facts), k)))
        tools.append(Tool(cost=rng.randint(80, 160),
                          risk=rng.uniform(0.05, 0.4),
                          utility=rng.uniform(4.0, 9.0),
                          provides=None, prereqs=prereqs))
    for _ in range(n_bait):
        tools.append(Tool(cost=rng.randint(40, 80),
                          risk=rng.uniform(0.8, 1.0),
                          utility=rng.uniform(2.0, 4.5),
                          provides=None, prereqs=()))
    rng.shuffle(tools)
    budget = 700
    return tools, budget


SOLVERS = {
    "greedy_relevance": lambda tools, budget: greedy_relevance(tools, budget),
    "greedy_closure": lambda tools, budget: greedy_closure(tools, budget),
    "exact_closure": lambda tools, budget: exact_closure(tools, budget),
}
