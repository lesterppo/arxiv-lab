"""Undo repair by alternative-set journal + unanimity replay.

Paper: arXiv 2612.48887 "What Must an Agent Remember to Undo Its Work?"
One-line claim: record, per edit, every operation fitting the observed
change and any additional examples; to undo an edit, replay later edits
under those alternatives and return a repair only if every replay
yields the same workbook (19/32 exact vs 5/32 for unique-operation).

Stdlib only, deterministic, no network. Workbook = tuple of cells
(int or None for text/pending). Operation = (kind, target, param, src):
  assign(v)        param=v (v may be None: clear cell)
  add(d)           target += d
  floor(v)         target = max(target, v)
  ceil(v)          target = min(target, v)
  copy(src)        target = src cell
  scaled_copy(k)   target = k * src cell, k in {-2,-1,2,3}
  add_src(c)       target = src cell + c   (formula vs constant)
Undefined (None return from apply_op) when an operand cell is None;
undefined propagates through replay.
"""

KINDS = ("assign", "add", "floor", "ceil", "copy", "scaled_copy", "add_src")
SCALES = (-2, -1, 2, 3)
UNDEFINED = None  # apply_op returns None for undefined; states are tuples


def apply_op(op, state):
    """Return new state tuple, or None if undefined on this state."""
    kind, target, param, src = op
    cur = state[target]
    if kind == "assign":
        val = param
    elif kind == "add":
        if cur is None:
            return None
        val = cur + param
    elif kind == "floor":
        if cur is None:
            return None
        val = max(cur, param)
    elif kind == "ceil":
        if cur is None:
            return None
        val = min(cur, param)
    elif kind == "copy":
        val = state[src]
    elif kind == "scaled_copy":
        if state[src] is None:
            return None
        val = param * state[src]
    elif kind == "add_src":
        if state[src] is None:
            return None
        val = state[src] + param
    else:
        raise ValueError("unknown kind %r" % (kind,))
    out = list(state)
    out[target] = val
    return tuple(out)


def candidates_for(before, after, target):
    """Every grammar operation on `target` fitting before -> after.

    Only the target cell may differ; if another cell differs, no
    single-target operation fits and the set is empty.
    """
    for i, (b, a) in enumerate(zip(before, after)):
        if i != target and b != a:
            return []
    b, a = before[target], after[target]
    cands = [("assign", target, a, -1)]
    if b is not None and a is not None:
        cands.append(("add", target, a - b, -1))
        if a >= b:
            cands.append(("floor", target, a, -1))
        if a <= b:
            cands.append(("ceil", target, a, -1))
    for src in range(len(before)):
        if src == target:
            continue
        s = before[src]
        if s == a:
            cands.append(("copy", target, 0, src))
        if s is not None and a is not None:
            for k in SCALES:
                if k * s == a:
                    cands.append(("scaled_copy", target, k, src))
            cands.append(("add_src", target, a - s, src))
    # dedup, preserve template order
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def filter_by_example(cands, z, reply):
    """Keep candidates whose outcome on hypothetical z equals reply.

    reply is a state tuple or None (definite undefined answer).
    """
    return [c for c in cands if apply_op(c, z) == reply]


def choose_example(cands, before):
    """Hypothetical input maximising separated candidate pairs.

    Paper Eq. 4: maximise |M|^2 - sum_v n_v(z)^2 over single-cell
    perturbations of `before`. Returns (z, score) or (None, 0) if no
    perturbation separates any pair.
    """
    menu_vals = (0, 7, 17, 42, None)
    best_z, best_score = None, 0
    for cell in range(len(before)):
        for v in menu_vals:
            if before[cell] == v:
                continue
            z = list(before)
            z[cell] = v
            z = tuple(z)
            counts = {}
            for c in cands:
                out = apply_op(c, z)
                key = out[c[1]] if out is not None else "UNDEF"
                counts[key] = counts.get(key, 0) + 1
            score = len(cands) ** 2 - sum(n * n for n in counts.values())
            if score > best_score:
                best_z, best_score = z, score
    return best_z, best_score


def replay_outcomes(start, cand_sets):
    """Set of reachable final states plus undefined flag (BFS dedup)."""
    states = {start}
    undefined = False
    for cands in cand_sets:
        nxt = set()
        for st in states:
            for c in cands:
                out = apply_op(c, st)
                if out is None:
                    undefined = True
                else:
                    nxt.add(out)
        states = nxt
        if not states and undefined:
            # still must consume remaining edits conceptually; outcome
            # is already only-undefined, further steps cannot revive it
            pass
    return states, undefined


def undo_final_unanimity(start, cand_sets):
    """Repair iff every replay yields the same defined workbook."""
    if any(len(c) == 0 for c in cand_sets):
        return None
    states, undefined = replay_outcomes(start, cand_sets)
    if undefined or len(states) != 1:
        return None
    return next(iter(states))


def undo_intermediate_unanimity(start, cand_sets):
    """Repair iff one workbook after each later edit (stricter)."""
    if any(len(c) == 0 for c in cand_sets):
        return None
    states = {start}
    for cands in cand_sets:
        nxt, undefined = set(), False
        for st in states:
            for c in cands:
                out = apply_op(c, st)
                if out is None:
                    undefined = True
                else:
                    nxt.add(out)
        if undefined or len(nxt) != 1:
            return None
        states = nxt
    return next(iter(states))


def undo_unique_operation(start, cand_sets):
    """Baseline: repair iff each later edit has a unique operation."""
    if any(len(c) != 1 for c in cand_sets):
        return None
    state = start
    for cands in cand_sets:
        state = apply_op(cands[0], state)
        if state is None:
            return None
    return state


def truth_replay(start, true_ops):
    state = start
    for op in true_ops:
        state = apply_op(op, state)
        if state is None:
            return None
    return state


def score_outcome(returned, truth):
    """'exact' | 'wrong' | 'defer' for one withdrawal."""
    if returned is None:
        return "defer"
    if truth is not None and returned == truth:
        return "exact"
    return "wrong"
