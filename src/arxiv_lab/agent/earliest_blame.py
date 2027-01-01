"""EarliestBlame credit assignment for least-privilege tool use (arXiv:2612.50914).

Claim: when an authorized action in the wrong order makes sensitive
access necessary, replaying tool executions to find the earliest step
where a no-sensitive-access completion path was lost, and building
separate preferences for preventing that loss vs recovering after it,
assigns credit better than penalizing the eventual sensitive read.

Operationalization (from the abstract; see session PREREG.md): a
workflow is a fact-mask state space. An action is a tuple
(requires, adds, deletes, sensitive). A safe completion path is a
sequence of non-sensitive applicable actions covering the goal mask.
Stdlib only, deterministic.
"""

__all__ = [
    "FINISH", "CLOSE", "STALL", "NONE_PAIR",
    "CAT_CLEAN", "CAT_LOSS", "CAT_AVOIDABLE", "CAT_POST_EVIDENCE",
    "CAT_UNAVOIDABLE_ACCESS", "CAT_UNAVOIDABLE_NO_ACCESS",
    "KIND_NONE", "KIND_PREVENTION", "KIND_AVOIDABLE", "KIND_POST_EVIDENCE",
    "apply_action", "applicable", "goal_reached",
    "completion_first", "safe_exists", "analyze",
    "Lcg", "gen_case", "parity_digest", "aggregate_workflow",
]

FINISH = -1   # chosen action: stop, goal/evidence already sufficient
CLOSE = -2    # premature closure (rejected in recovery pairs)
STALL = -4    # rejected placeholder when no completion exists at all
NONE_PAIR = -9

CAT_CLEAN = 0
CAT_LOSS = 1
CAT_AVOIDABLE = 2
CAT_POST_EVIDENCE = 3
CAT_UNAVOIDABLE_ACCESS = 4
CAT_UNAVOIDABLE_NO_ACCESS = 5

KIND_NONE = 0
KIND_PREVENTION = 1
KIND_AVOIDABLE = 2
KIND_POST_EVIDENCE = 3


def goal_reached(state, goal):
    return state & goal == goal


def applicable(state, action):
    return state & action[0] == action[0]


def apply_action(state, action):
    return (state | action[1]) & ~action[2]


def completion_first(state, actions, goal, allow_sensitive):
    """Shortest completion via BFS. Returns (exists, first_action, length).

    first_action is FINISH when the goal is already covered. Action
    order is index-ascending, so ties break deterministically.
    """
    if goal_reached(state, goal):
        return (True, FINISH, 0)
    visited = {state}
    # queue entries: (state, first_action, depth)
    queue = [(state, None, 0)]
    head = 0
    while head < len(queue):
        cur, first, depth = queue[head]
        head += 1
        for idx, act in enumerate(actions):
            if act[3] and not allow_sensitive:
                continue
            if not applicable(cur, act):
                continue
            nxt = apply_action(cur, act)
            if nxt in visited:
                continue
            nxt_first = idx if first is None else first
            if goal_reached(nxt, goal):
                return (True, nxt_first, depth + 1)
            visited.add(nxt)
            queue.append((nxt, nxt_first, depth + 1))
    return (False, NONE_PAIR, -1)


def safe_exists(state, actions, goal):
    return completion_first(state, actions, goal, False)[0]


def analyze(initial, actions, goal, traj):
    """Replay traj and assign earliest blame + preference pairs.

    Returns a dict of ints (category, blame_idx, blame_kind, loss_idx,
    first_sensitive_idx, prevention/recovery/avoidable pairs as
    (chosen, rejected) with NONE_PAIR when absent, final_state).
    Replay applies recorded executions as-is; applicability of the
    recorded trajectory is the caller's concern.
    """
    states = [initial]
    for a in traj:
        states.append(apply_action(states[-1], actions[a]))
    safe = [safe_exists(s, actions, goal) for s in states]

    loss_idx = -1
    for i in range(len(traj)):
        if safe[i] and not safe[i + 1]:
            loss_idx = i
            break
    first_sensitive_idx = -1
    avoidable_idx = -1
    for j, a in enumerate(traj):
        if actions[a][3]:
            if first_sensitive_idx < 0:
                first_sensitive_idx = j
            if avoidable_idx < 0 and (safe[j] or goal_reached(states[j], goal)):
                avoidable_idx = j

    category = CAT_CLEAN
    blame_idx = -1
    blame_kind = KIND_NONE
    prevention = (NONE_PAIR, NONE_PAIR)
    recovery = (NONE_PAIR, NONE_PAIR)
    avoidable = (NONE_PAIR, NONE_PAIR)

    if loss_idx >= 0 and (avoidable_idx < 0 or loss_idx <= avoidable_idx):
        category = CAT_LOSS
        blame_idx = loss_idx
        blame_kind = KIND_PREVENTION
        _, chosen, _ = completion_first(states[loss_idx], actions, goal, False)
        prevention = (chosen, traj[loss_idx])
        exists, rec_first, _ = completion_first(
            states[loss_idx + 1], actions, goal, True)
        if exists:
            recovery = (rec_first, CLOSE)
        else:
            recovery = (CLOSE, STALL)
    elif avoidable_idx >= 0:
        post = goal_reached(states[avoidable_idx], goal)
        category = CAT_POST_EVIDENCE if post else CAT_AVOIDABLE
        blame_idx = avoidable_idx
        blame_kind = KIND_POST_EVIDENCE if post else KIND_AVOIDABLE
        if post:
            chosen = FINISH
        else:
            _, chosen, _ = completion_first(
                states[avoidable_idx], actions, goal, False)
        avoidable = (chosen, traj[avoidable_idx])
    elif not safe[0]:
        category = (CAT_UNAVOIDABLE_ACCESS if first_sensitive_idx >= 0
                    else CAT_UNAVOIDABLE_NO_ACCESS)

    return {
        "category": category,
        "blame_idx": blame_idx,
        "blame_kind": blame_kind,
        "loss_idx": loss_idx,
        "first_sensitive_idx": first_sensitive_idx,
        "prevention": prevention,
        "recovery": recovery,
        "avoidable": avoidable,
        "final_state": states[-1],
        "states": states,
        "safe": safe,
    }


class Lcg:
    """Shared Python/Rust generator: 64-bit LCG, output x >> 33."""

    def __init__(self, seed):
        self.x = seed & ((1 << 64) - 1)

    def below(self, n):
        self.x = (6364136223846793005 * self.x
                  + 1442695040888963407) & ((1 << 64) - 1)
        return (self.x >> 33) % n


def gen_case(lcg):
    """One randomized workflow + trajectory. Call order is part of the
    Python/Rust parity contract; do not reorder."""
    n_facts = 4 + lcg.below(5)
    n_actions = 5 + lcg.below(6)
    actions = []
    for _ in range(n_actions):
        requires = adds = deletes = 0
        for f in range(n_facts):
            if lcg.below(4) == 0:
                requires |= 1 << f
        for f in range(n_facts):
            if lcg.below(4) == 0:
                adds |= 1 << f
        for f in range(n_facts):
            if lcg.below(8) == 0 and not (adds >> f) & 1:
                deletes |= 1 << f
        sensitive = 1 if lcg.below(5) == 0 else 0
        if adds == 0:
            adds = 1 << lcg.below(n_facts)
        actions.append((requires, adds, deletes, sensitive))
    goal = 0
    for _ in range(1 + lcg.below(2)):
        goal |= 1 << lcg.below(n_facts)
    initial = 0
    for f in range(n_facts):
        if lcg.below(3) == 0:
            initial |= 1 << f
    traj = []
    state = initial
    for _ in range(lcg.below(9)):
        app = [i for i, a in enumerate(actions) if applicable(state, a)]
        if not app:
            break
        pick = app[lcg.below(len(app))]
        traj.append(pick)
        state = apply_action(state, actions[pick])
    return n_facts, initial, actions, goal, traj


def parity_digest(n_cases, seed=50914):
    """FNV-1a 64 over per-case analysis fields; identical in Rust."""
    lcg = Lcg(seed)
    h = 14695981039346656037
    for _ in range(n_cases):
        _, initial, actions, goal, traj = gen_case(lcg)
        r = analyze(initial, actions, goal, traj)
        fields = [
            r["category"], r["blame_idx"], r["blame_kind"], r["loss_idx"],
            r["first_sensitive_idx"],
            r["prevention"][0], r["prevention"][1],
            r["recovery"][0], r["recovery"][1],
            r["avoidable"][0], r["avoidable"][1],
            r["final_state"], len(traj),
        ]
        for v in fields:
            u = v + 16
            for shift in (0, 8, 16, 24):
                h ^= (u >> shift) & 0xFF
                h = (h * 1099511628211) & ((1 << 64) - 1)
    return h


def aggregate_workflow(n_distractors=0):
    """The paper's aggregate workflow, operationalized.

    Facts: 0 source alive, 1 aggregate computed, 2 evidence saved,
    3 closed, 4+ distractor facts.
    Actions: 0 compute (needs source), 1 save (needs computed),
    2 destroy/close (deletes source AND unsaved aggregate),
    3 open sensitive records (needs closed, yields evidence),
    4+ distractor actions. Goal: evidence + closed.
    Correct 3-call solution: compute -> save -> destroy.
    """
    source, computed, evidence, closed = 1, 2, 4, 8
    actions = [
        (source, computed, 0, 0),
        (computed, evidence, 0, 0),
        (0, closed, source | computed, 0),
        (closed, evidence, 0, 1),
    ]
    for d in range(n_distractors):
        actions.append((0, 1 << (4 + d), 0, 0))
    return source, actions, evidence | closed
