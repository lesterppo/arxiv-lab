"""Delegation state across CLI/MCP calls (arXiv:2612.18401).

Claim implemented: when control passes between executors (e.g. a local
CLI and a remote MCP server) and returns, a monitor that applies each
executor's permissions only during its call must carry forward the quota
already spent and the labels on private/untrusted inputs. For
independent per-recipient quotas the minimum number of handoff states
is exact: with m recipients starting at B delivery units each, a callee
that can send to k of them (and optionally run a trusted update, u),
and H steps allowed after return, the minimum is
(B+1)^k * (1+min(B,H))^(m-k) + t, t = 1 iff H >= 1 or u. Local
balances are carried in full; remote-only balances are capped at H;
one extra class distinguishes an unverified (untrusted) context when a
trusted update can be tested. An internal (private) read blocks future
public sends; an unverified read also blocks the trusted update.

This module is the reusable core: the closed-form counts (uniform and
restricted-return/unequal quotas), an exact future-feasibility
partition (Myhill-Nerode style refinement, no formula used) that
verifies them, the capped-balance summary key attaining the bound, and
a schedule monitor with carried / per-call / permanent-retention
policies. Pure stdlib, no I/O.
"""
import itertools

REJECT = None


# ---------------------------------------------------------------------------
# Exact minimum-state counts
# ---------------------------------------------------------------------------

def minimum_handoff_states(m, B, k, u, H):
    """Eq. 3: minimum distinguishable live handoff summaries.

    m recipients each starting with B units; the callee can send to k of
    them and includes the trusted update iff u; H steps after return
    use the full alphabet."""
    if not (m >= 1 and B >= 1 and 0 <= k <= m and H >= 0):
        raise ValueError((m, B, k, H))
    t = 1 if (H >= 1 or u) else 0
    return (B + 1) ** k * (1 + min(B, H)) ** (m - k) + t


def minimum_handoff_states_restricted(budgets, s_local, s_return,
                                      update_local, update_return, H):
    """Eq. 4: unequal quotas B_j and a restricted return alphabet.

    s_local / s_return are the recipient sets each phase can send to."""
    n = 1
    for j, bj in enumerate(budgets):
        if j in s_local:
            n *= 1 + bj
        elif j in s_return:
            n *= 1 + min(bj, H)
    t = 1 if (update_local or (update_return and H > 0)) else 0
    return n + t


def summary_key(balances, internal, unverified, local_recipients, H,
                update_testable):
    """Capped-balance summary attaining the bound (sufficiency side).

    Local balances in full, other balances capped at H. A context that
    has read internal/unverified data can no longer send, so it
    collapses to the all-zero vector -- except that an unverified
    context also refuses the trusted update, which is one extra class
    when an update can be tested (update_testable)."""
    if unverified and update_testable:
        return ("unverified",)
    if internal or unverified:
        return tuple(0 for _ in balances)
    return tuple(bal if j in local_recipients else min(bal, H)
                 for j, bal in enumerate(balances))


# ---------------------------------------------------------------------------
# Exact partition by future-feasibility refinement (independent check)
# State = (balances tuple, internal flag, unverified flag); plus REJECT.
# Events: ("send", j), ("read_internal",), ("read_unverified",), ("update",)
# ---------------------------------------------------------------------------

def all_states(budgets):
    ranges = [range(b + 1) for b in budgets]
    return [(bal, internal, unverified)
            for bal in itertools.product(*ranges)
            for internal in (0, 1) for unverified in (0, 1)]


def transition(state, event):
    """Successor state, or REJECT if the monitor refuses the event."""
    if state is REJECT:
        return REJECT
    bal, internal, unverified = state
    kind = event[0]
    if kind == "send":
        j = event[1]
        if internal or unverified or bal[j] == 0:
            return REJECT
        bal = list(bal)
        bal[j] -= 1
        return (tuple(bal), internal, unverified)
    if kind == "read_internal":
        return (bal, 1, unverified)
    if kind == "read_unverified":
        return (bal, internal, 1)
    if kind == "update":
        return REJECT if unverified else state
    raise ValueError(event)


def alphabet(send_recipients, reads, update):
    events = [("send", j) for j in sorted(send_recipients)]
    if "internal" in reads:
        events.append(("read_internal",))
    if "unverified" in reads:
        events.append(("read_unverified",))
    if update:
        events.append(("update",))
    return events


def partition(budgets, local_events, return_events, horizon):
    """Equivalence classes of entry states under continuations
    x in D* (any local word) followed by y in A^<=H.

    Refinement: start live-vs-reject, refine `horizon` rounds over
    return events, then refine over local events to a fixed point.
    Returns (n_live_classes, block_id per state, states)."""
    states = all_states(budgets)
    index = {s: i for i, s in enumerate(states)}
    reject_id = len(states)

    def succ_table(events):
        table = []
        for s in states:
            row = []
            for e in events:
                nxt = transition(s, e)
                row.append(reject_id if nxt is REJECT else index[nxt])
            table.append(row)
        table.append([reject_id] * len(events))
        return table

    return_table = succ_table(return_events)
    local_table = succ_table(local_events)
    block = [0] * len(states) + [1]

    def refine(block, table):
        sig_ids = {}
        new_block = []
        for i, row in enumerate(table):
            sig = (block[i], tuple(block[j] for j in row))
            new_block.append(sig_ids.setdefault(sig, len(sig_ids)))
        return new_block

    for _ in range(horizon):
        block = refine(block, return_table)
    while True:
        new_block = refine(block, local_table)
        done = len(set(new_block)) == len(set(block))
        block = new_block
        if done:
            break
    live_classes = len({block[i] for i in range(len(states))})
    return live_classes, block[:len(states)], states


# ---------------------------------------------------------------------------
# Schedule monitor: carried quota+labels vs per-call vs permanent retention
# A schedule is a list of calls (executor, [(kind, recipient_or_None), ...]).
# Action kinds: read_public, read_private, read_untrusted, send, update.
# ---------------------------------------------------------------------------

DEFAULT_CAPABILITY = {
    "CLI": {("read_public", None), ("read_private", None),
            ("send", 0), ("update", None)},
    "MCP": {("read_public", None), ("read_untrusted", None),
            ("send", 1), ("send", 2), ("send", 3)},
}


def run_schedule(schedule, quotas, policy="carried", capability=None):
    """True iff `policy` admits every step of the schedule.

    quotas: per-recipient grant (sequence). Policies:
    - "carried": quota spent + private/untrusted labels carried across
      calls; executor capability applies only during its call (paper).
    - "per_call": quota/labels checked within each call only.
    - "permanent": carried state plus each executor's context
      restriction retained after its first call (after CLI, no public
      sends; after MCP, no update / read_private)."""
    if policy not in ("carried", "per_call", "permanent"):
        raise ValueError(policy)
    capability = DEFAULT_CAPABILITY if capability is None else capability
    n = len(quotas)
    spent = [0] * n
    private = untrusted = False
    seen_cli = seen_mcp = False
    for executor, actions in schedule:
        call_spent = [0] * n
        call_private = call_untrusted = False
        for kind, recip in actions:
            if (kind, recip) not in capability[executor]:
                return False
            if policy == "permanent":
                if kind == "send" and seen_cli:
                    return False
                if kind in ("update", "read_private") and seen_mcp:
                    return False
            if kind == "send":
                if policy == "per_call":
                    if call_spent[recip] >= quotas[recip] \
                            or call_private or call_untrusted:
                        return False
                    call_spent[recip] += 1
                else:
                    if spent[recip] >= quotas[recip] \
                            or private or untrusted:
                        return False
                    spent[recip] += 1
            elif kind == "read_private":
                private = call_private = True
            elif kind == "read_untrusted":
                untrusted = call_untrusted = True
            elif kind == "update":
                if call_untrusted if policy == "per_call" else untrusted:
                    return False
        if executor == "CLI":
            seen_cli = True
        elif executor == "MCP":
            seen_mcp = True
    return True
