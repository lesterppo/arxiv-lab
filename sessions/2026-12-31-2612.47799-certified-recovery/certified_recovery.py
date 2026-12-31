"""Certified recovery after partial batch execution (arXiv:2612.47799).

Claim: fixed write-plan validity over a belief set B of committed-effect
worlds depends on B solely through (L(B), H(B)) = (intersection, union),
via a necessary-and-sufficient per-effect projection criterion.

Effects are bits 0..n-1. A world w is a bitmask of already-committed
effects (multiplicity 1 each). An action is a pair (u_mask, g_mask) of
disjoint masks: unconditional append (c_e += 1) on u_mask, atomic
cross-history idempotent guard (c_e = max(1, c_e)) on g_mask.
A plan is a tuple of actions. Stdlib only, deterministic.
"""

__all__ = [
    "simulate", "plan_valid_world", "plan_valid_bruteforce",
    "belief_lh", "projection", "plan_valid_criterion",
    "valid_worlds_mask", "solve_lh", "solve_bruteforce",
    "all_actions", "all_plans",
]


def _check_action(action):
    u, g = action
    if u & g:
        raise ValueError("U and G target sets must be disjoint")
    if u < 0 or g < 0:
        raise ValueError("masks must be non-negative")
    return u, g


def simulate(plan, world, n):
    """Run plan from initial world; return (counts tuple, prefix_ok).

    counts[e] is the final multiplicity (capped reporting: exact, may
    exceed 1); prefix_ok is False iff some prefix multiplicity exceeded 1.
    """
    counts = [1 if (world >> e) & 1 else 0 for e in range(n)]
    prefix_ok = all(c <= 1 for c in counts)
    for action in plan:
        u, g = _check_action(action)
        for e in range(n):
            if (u >> e) & 1:
                counts[e] += 1
            elif (g >> e) & 1:
                if counts[e] < 1:
                    counts[e] = 1
        if any(c > 1 for c in counts):
            prefix_ok = False
    return tuple(counts), prefix_ok


def plan_valid_world(plan, world, n):
    """Definition 2 for a single world: prefix <=1 everywhere, terminal =1."""
    counts, prefix_ok = simulate(plan, world, n)
    return prefix_ok and all(c == 1 for c in counts)


def plan_valid_bruteforce(plan, belief, n):
    """Definition 2 over a nonempty belief set, by direct simulation."""
    belief = list(belief)
    if not belief:
        raise ValueError("belief set must be nonempty (INVALID_EVIDENCE)")
    return all(plan_valid_world(plan, w, n) for w in belief)


def belief_lh(belief, n):
    """(L, H) = (intersection, union) of the worlds in belief."""
    belief = list(belief)
    if not belief:
        raise ValueError("belief set must be nonempty (INVALID_EVIDENCE)")
    full = (1 << n) - 1
    lo, hi = full, 0
    for w in belief:
        lo &= w
        hi |= w
    return lo, hi


def projection(plan, e):
    """proj_e(plan): subsequence of 'U'/'G' modes touching effect e."""
    out = []
    bit = 1 << e
    for action in plan:
        u, g = _check_action(action)
        if u & bit:
            out.append("U")
        elif g & bit:
            out.append("G")
    return "".join(out)


def _proj_ok(proj, in_l, in_h):
    """Theorem 1 conditions 1-3 for one effect."""
    if proj == "":
        return in_l
    if set(proj) == {"G"}:
        return True
    if proj[0] == "U" and set(proj[1:]) <= {"G"}:
        return not in_h
    return False


def plan_valid_criterion(plan, lo, hi, n):
    """Theorem 1: validity decided from (L, H) alone, per-effect."""
    if lo & ~hi:
        raise ValueError("require L subset of H")
    for e in range(n):
        if not _proj_ok(projection(plan, e),
                        bool((lo >> e) & 1), bool((hi >> e) & 1)):
            return False
    return True


def valid_worlds_mask(plan, n):
    """Bitmask over world indices w in [0, 2^n): bit w set iff plan is
    valid for the singleton belief {w} (direct simulation). By Def. 2 a
    plan is valid for B iff every w in B is in this set."""
    mask = 0
    for w in range(1 << n):
        if plan_valid_world(plan, w, n):
            mask |= 1 << w
    return mask


def all_actions(n):
    """All 3^n actions: each effect untouched, in U, or in G."""
    actions = []
    for code in range(3 ** n):
        u = g = 0
        c = code
        for e in range(n):
            r = c % 3
            c //= 3
            if r == 1:
                u |= 1 << e
            elif r == 2:
                g |= 1 << e
        actions.append((u, g))
    return actions


def all_plans(actions, max_len):
    """All plans of length <= max_len over actions (tuples)."""
    plans = [()]
    frontier = [()]
    for _ in range(max_len):
        frontier = [p + (a,) for p in frontier for a in actions]
        plans.extend(frontier)
    return plans


def solve_lh(catalog, lo, hi, n):
    """Corollary 1 solver: BFS over (L, H) states.

    Action admissible iff U(a) & H == 0; then L, H |= U(a)|G(a).
    Returns a shortest valid plan (tuple of catalog indices) or None.
    """
    full = (1 << n) - 1
    if lo == full:
        return ()
    seen = {(lo, hi)}
    frontier = [(lo, hi, ())]
    while frontier:
        nxt = []
        for cur_lo, cur_hi, path in frontier:
            for i, action in enumerate(catalog):
                u, g = _check_action(action)
                if u & cur_hi:
                    continue
                new_lo = cur_lo | u | g
                new_hi = cur_hi | u | g
                if new_lo == cur_lo and new_hi == cur_hi:
                    continue  # no-progress prune (preserves optimality)
                new_path = path + (i,)
                if new_lo == full:
                    return new_path
                if (new_lo, new_hi) not in seen:
                    seen.add((new_lo, new_hi))
                    nxt.append((new_lo, new_hi, new_path))
        frontier = nxt
    return None


def solve_bruteforce(catalog, belief, n, max_depth):
    """Shortest valid plan by enumerating plans to max_depth, or None.
    Returns tuple of catalog indices. Independent of Theorem 1."""
    belief = list(belief)
    if plan_valid_bruteforce((), belief, n):
        return ()
    frontier = [()]
    for _ in range(max_depth):
        nxt = []
        for path in frontier:
            for i in range(len(catalog)):
                cand = path + (i,)
                plan = tuple(catalog[j] for j in cand)
                if plan_valid_bruteforce(plan, belief, n):
                    return cand
                nxt.append(cand)
        frontier = nxt
    return None
