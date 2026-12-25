"""Budgeted policy leases for disconnected agents (arXiv:2612.41317).

"When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe
Abstention Under Stale State" (Kurni, Krishnamaneni, 2026-12-24).

Claim implemented: time-bounded, authority-enforced predicate commitments
(policy leases) let a disconnected agent certify ALLOW/DENY decisions under
stale policy state with zero false authorizations; budgeted lease selection
maximizes weighted certifiable decisions under a flexibility floor, and
exact factored inference agrees with brute force.

Operationalization (abstract-level; see PREREG.md incl. amendment):
independent binary policy modules; a proposal is a conjunction of literals;
a lease commits a module to a chosen value (authority-enforced until
expiry: conflicting updates blocked, effective state carries the committed
value). Encoding per module: 0 = no lease, 1 = lease-to-0, 2 = lease-to-1.
Stdlib only, deterministic, integer arithmetic throughout.
"""

ALLOW = "ALLOW"
DENY = "DENY"
ABSTAIN = "ABSTAIN"


def _validate(state, proposals, costs):
    m = len(state)
    if any(v not in (0, 1) for v in state):
        raise ValueError("state values must be 0/1")
    if len(costs) != m or any(not isinstance(c, int) or c <= 0 for c in costs):
        raise ValueError("costs must be positive ints, one per module")
    for lits, w in proposals:
        if not isinstance(w, int) or w <= 0:
            raise ValueError("proposal weights must be positive ints")
        for mod, val in lits:
            if not (0 <= mod < m) or val not in (0, 1):
                raise ValueError("literal out of range")


def true_verdict(literals, state):
    """ALLOW iff every literal matches the current state."""
    return ALLOW if all(state[mod] == val for mod, val in literals) else DENY


def certify(literals, leases, now=0, expiry=10 ** 9):
    """Certified decision under enforced leases, else ABSTAIN.

    leases: dict module -> committed value. Expired leases certify nothing
    except the vacuous proposal.
    """
    if not literals:
        return ALLOW
    if now >= expiry:
        return ABSTAIN
    if any(mod not in leases for mod, _ in literals):
        return ABSTAIN
    return ALLOW if all(leases[mod] == val for mod, val in literals) else DENY


def effective_state(state, leases):
    """State with leased modules at their committed values."""
    return tuple(leases.get(i, state[i]) for i in range(len(state)))


def objective(proposals, leases, alpha, beta):
    """(value, cert_allow_count, cert_deny_count) for a lease dict."""
    value = allow = deny = 0
    for lits, w in proposals:
        c = certify(lits, leases)
        if c == ALLOW:
            value += alpha * w
            allow += 1
        elif c == DENY:
            value += beta * w
            deny += 1
    return value, allow, deny


def _encoding(leases, m):
    return tuple(0 if i not in leases else leases[i] + 1 for i in range(m))


def _leases_of(encoding):
    return {i: c - 1 for i, c in enumerate(encoding) if c}


def _better(cand, best):
    """Canonical order: max value, min cost, lex smallest encoding."""
    if best is None:
        return True
    if cand[0] != best[0]:
        return cand[0] > best[0]
    if cand[1] != best[1]:
        return cand[1] < best[1]
    return cand[2] < best[2]


def _result(state, proposals, leases, costs, alpha, beta, nodes):
    value, allow, deny = objective(proposals, leases, alpha, beta)
    return {
        "value": value,
        "cost": sum(costs[i] for i in leases),
        "encoding": _encoding(leases, len(state)),
        "leases": dict(sorted(leases.items())),
        "cert_allow": allow,
        "cert_deny": deny,
        "nodes": nodes,
    }


def solve_bruteforce(state, proposals, costs, budget, max_leases, alpha, beta):
    """Exact oracle: enumerate every lease assignment (3^M)."""
    _validate(state, proposals, costs)
    m = len(state)
    best = None
    best_enc = (0,) * m
    nodes = 0
    for code in range(3 ** m):
        enc, x = [], code
        for _ in range(m):
            enc.append(x % 3)
            x //= 3
        enc = tuple(enc)
        leases = _leases_of(enc)
        if len(leases) > max_leases:
            continue
        cost = sum(costs[i] for i in leases)
        if cost > budget:
            continue
        nodes += 1
        value, _, _ = objective(proposals, leases, alpha, beta)
        cand = (value, cost, enc)
        if _better(cand, best):
            best, best_enc = cand, enc
    return _result(state, proposals, _leases_of(best_enc), costs, alpha,
                   beta, nodes)


def solve_branch_bound(state, proposals, costs, budget, max_leases,
                       alpha, beta):
    """Exact branch-and-bound; per-proposal optimistic upper bound.

    Given a partial assignment a proposal contributes at most: beta*w if
    already cert-DENY; alpha*w if already cert-ALLOW; max(alpha,beta)*w if
    some literal is undecided (lease it either way); 0 if some literal is
    decided-unleased and no undecided literal remains to force a DENY.
    Budget ignored in the bound (valid). Prune only when bound < incumbent
    value (ties explored for the canonical encoding).
    """
    _validate(state, proposals, costs)
    m = len(state)
    weight_on = [0] * m
    for lits, w in proposals:
        for mod, _ in lits:
            weight_on[mod] += w
    order = sorted(range(m), key=lambda i: (-weight_on[i], i))
    greedy = solve_greedy(state, proposals, costs, budget, max_leases,
                          alpha, beta)
    best = [(greedy["value"], greedy["cost"], greedy["encoding"])]
    best_enc = [greedy["encoding"]]
    nodes = [0]
    prop_max = [max(alpha, beta) * w for _, w in proposals]
    suffix_max = [0] * (len(proposals) + 1)
    for i in range(len(proposals) - 1, -1, -1):
        suffix_max[i] = suffix_max[i + 1] + prop_max[i]

    def upper_bound(assigned):
        # assigned: dict mod -> committed value or None (decided unleased)
        total = 0
        for pi, (lits, w) in enumerate(proposals):
            if total + suffix_max[pi] < best[0][0]:
                return total + suffix_max[pi]
            if not lits:
                total += alpha * w
                continue
            deny = undecided = unleased = False
            for mod, val in lits:
                if mod in assigned:
                    if assigned[mod] is None:
                        unleased = True
                    elif assigned[mod] != val:
                        deny = True
                        break
                else:
                    undecided = True
            if unleased:
                total += 0  # coverage impossible -> never certifiable
            elif deny:
                total += beta * w
            elif undecided:
                total += max(alpha, beta) * w
            else:
                total += alpha * w
        return total

    def rec(idx, leases, cost, assigned):
        nodes[0] += 1
        if best[0] is not None and upper_bound(assigned) < best[0][0]:
            return
        if idx == m:
            value, _, _ = objective(proposals, leases, alpha, beta)
            cand = (value, cost, _encoding(leases, m))
            if _better(cand, best[0]):
                best[0], best_enc[0] = cand, cand[2]
            return
        mod = order[idx]
        if len(leases) < max_leases and cost + costs[mod] <= budget:
            pref = greedy["leases"].get(mod)
            vals = [pref] + [v for v in (0, 1) if v != pref] \
                if pref is not None else [0, 1]
            for val in vals:
                assigned[mod] = val
                leases[mod] = val
                rec(idx + 1, leases, cost + costs[mod], assigned)
                del leases[mod]
                del assigned[mod]
        assigned[mod] = None
        rec(idx + 1, leases, cost, assigned)
        del assigned[mod]

    rec(0, {}, 0, {})
    return _result(state, proposals, _leases_of(best_enc[0]), costs, alpha,
                   beta, nodes[0])


def solve_chain_dp(state, proposals, costs, budget, max_leases, alpha, beta):
    """Exact factored DP (ACFI analogue) for chain interactions.

    Requires every proposal's literals to span at most two adjacent modules.
    DP over modules with state (previous choice 0/1/2, budget used, lease
    count); a proposal is scored when its highest module is assigned,
    retaining the exact correlation with the previous module's choice.
    """
    _validate(state, proposals, costs)
    m = len(state)
    ending = [[] for _ in range(m)]
    base = 0
    for lits, w in proposals:
        if not lits:
            base += alpha * w
            continue
        mods = [mod for mod, _ in lits]
        if max(mods) - min(mods) > 1:
            raise ValueError("chain DP requires adjacent-module proposals")
        ending[max(mods)].append((lits, w))

    def contrib(lits, w, choice):
        # choice: dict mod -> 0/1/2 for the (<=2) modules in lits
        if any(choice[mod] == 0 for mod, _ in lits):
            return 0
        if all(choice[mod] - 1 == val for mod, val in lits):
            return alpha * w
        return beta * w

    dp = {(0, 0, 0): (0, ())}  # (prev choice, budget used, count)
    nodes = 0
    for i in range(m):
        ndp = {}
        for (prev, used, count), (value, enc) in dp.items():
            for choice_i in (0, 1, 2):
                nused = used + (costs[i] if choice_i else 0)
                ncount = count + (1 if choice_i else 0)
                if nused > budget or ncount > max_leases:
                    continue
                add = 0
                for lits, w in ending[i]:
                    choice = {mod: (choice_i if mod == i else prev)
                              for mod, _ in lits}
                    add += contrib(lits, w, choice)
                nodes += 1
                key = (choice_i, nused, ncount)
                cand = (value + add, enc + (choice_i,))
                cur = ndp.get(key)
                if cur is None or cand[0] > cur[0] or (
                        cand[0] == cur[0] and cand[1] < cur[1]):
                    ndp[key] = cand
        dp = ndp
    best = None
    for (prev, used, count), (value, enc) in dp.items():
        cand = (value + base, used, enc)
        if _better(cand, best):
            best = cand
    return _result(state, proposals, _leases_of(best[2]), costs, alpha,
                   beta, nodes)


def solve_greedy(state, proposals, costs, budget, max_leases, alpha, beta):
    """Greedy baseline: repeatedly add the lease (module, value) with the
    best gain/cost."""
    _validate(state, proposals, costs)
    leases = {}
    cost = 0
    cur = objective(proposals, leases, alpha, beta)[0]
    while len(leases) < max_leases:
        best_gain = None
        for mod in range(len(state)):
            if mod in leases or cost + costs[mod] > budget:
                continue
            for val in (0, 1):
                gain = objective(proposals, {**leases, mod: val},
                                 alpha, beta)[0] - cur
                key = (gain * 1000 // costs[mod], gain, -mod, -val)
                if gain > 0 and (best_gain is None or key > best_gain[0]):
                    best_gain = (key, mod, val, gain)
        if best_gain is None:
            break
        _, mod, val, gain = best_gain
        leases[mod] = val
        cost += costs[mod]
        cur += gain
    return _result(state, proposals, leases, costs, alpha, beta, 0)


def apply_updates(state, leases, attempts, now=0, expiry=10 ** 9):
    """Apply attempted updates [(mod, value)] under enforced leases.

    Starts from the effective (committed) state. An attempt setting a
    leased module to a non-committed value while active is blocked;
    consistent attempts and unleased modules proceed.
    Returns (new_state tuple, blocked_count).
    """
    new = list(effective_state(state, leases))
    blocked = 0
    for mod, val in attempts:
        if now < expiry and mod in leases and val != leases[mod]:
            blocked += 1
        else:
            new[mod] = val
    return tuple(new), blocked
