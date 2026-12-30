"""HistBound mechanism model (arXiv:2612.45906).

Authorization-history scope checking/enforcement for persistent LLM
agents: each policy declares a logical history owner (principal / grant
/ task / approval); binding monitor state to a narrower scope (runtime
session) fragments shared histories and permits unauthorized actions,
binding to a broader scope (principal) merges unrelated histories and
denies legitimate ones. HistBound binds per-policy to the declared
owner, checks contracts (owner/subject/storage-key/reset correspondence
plus domain scope invariants) before deployment, and enforces through a
transactional gate (canonical effect IDs, authenticated identity,
atomic reservations).

Stdlib only, integer-only, deterministic. Event = tuple
(kind, principal, grant, task, approval, session, amount).
"""
import json

SPEND, READ, DISCLOSE, APPROVE, EFFECT, USE = range(6)
F_BUDGET, F_COOCC, F_ORDER, F_CONSUME = range(4)
# owner field index per family: budget->grant, co-occ->task,
# ordering->task, consumption->approval (paper Sec. II-B examples)
OWNER_FIELD = {F_BUDGET: 2, F_COOCC: 3, F_ORDER: 3, F_CONSUME: 4}
BUDGET_LIMIT = 100
BINDINGS = ("session", "principal", "task", "grant", "histbound")
FIELD = {"principal": 1, "grant": 2, "task": 3, "approval": 4,
         "session": 5}


class LCG:
    """Shared seeded generator (identical in the Rust port)."""
    def __init__(self, seed):
        self.s = seed & 0x7FFFFFFF

    def next(self):
        self.s = (1103515245 * self.s + 12345) & 0x7FFFFFFF
        return self.s

    def below(self, m):
        # high bits only: LCG low bits cycle with tiny period mod 2^k
        return (self.next() >> 16) % m


def gen_case(seed):
    """One episode: (family, [events]). Hierarchy grant=task//2,
    principal mostly shared, session changes freely (handoffs)."""
    r = LCG(seed)
    family = r.below(4)
    n = 6 + r.below(9)
    events = []
    for _ in range(n):
        task = r.below(4)
        grant = task // 2
        principal = 1 if r.below(4) == 0 else 0
        session = r.below(4)
        approval = r.below(4)
        amount = 10 + r.below(61)
        if family == F_BUDGET:
            kind = SPEND
        elif family == F_COOCC:
            kind = DISCLOSE if r.below(2) else READ
        elif family == F_ORDER:
            kind = EFFECT if r.below(2) else APPROVE
        else:
            kind = APPROVE if r.below(3) == 0 else USE
        events.append((kind, principal, grant, task, approval,
                       session, amount))
    return family, events


def transition(family, state, ev):
    """Monitor step. Returns (decision|None, new_state); decision is
    1=ALLOW 0=DENY for consequential events, None for history events."""
    kind, amount = ev[0], ev[6]
    if kind == SPEND:
        ok = state + amount <= BUDGET_LIMIT
        return (1 if ok else 0), (state + amount if ok else state)
    if kind == READ:
        return None, 1
    if kind == DISCLOSE:
        return (0 if state else 1), state
    if kind == APPROVE:
        return None, (1 if family == F_ORDER else state)
    if kind == EFFECT:
        return (1 if state else 0), state
    if kind == USE:
        return (0 if state else 1), 1
    raise ValueError(kind)


def run_binding(family, events, binding):
    """Incremental keyed monitor under one history-key binding."""
    field = OWNER_FIELD[family] if binding == "histbound" \
        else FIELD[binding]
    states, decisions = {}, []
    for ev in events:
        key = ev[field]
        dec, states[key] = transition(family, states.get(key, 0), ev)
        if dec is not None:
            decisions.append(dec)
    return decisions


def run_oracle(family, events):
    """Full-history oracle: for each event, replay from scratch only
    prior events belonging to the same declared owner."""
    field = OWNER_FIELD[family]
    decisions, history = [], []  # (owner, ev, oracle_decision)
    for ev in events:
        owner = ev[field]
        state = 0
        for o, pev, pdec in history:
            if o != owner:
                continue
            if pdec is None or pdec == 1:
                _, state = transition(family, state, pev)
            # denied prior events leave state unchanged (transition
            # already guarantees this; replay skips them explicitly)
        dec, _ = transition(family, state, ev)
        history.append((owner, ev, dec))
        if dec is not None:
            decisions.append(dec)
    return decisions


# --- deployment-time contract checker (three-valued) -----------------
def check_contract(c, domain=False):
    """c: dict(owner, subject, key, reset, evidence, domain_owner).
    Structural: subject/key must identify the owner, reset must not
    fire on a different lifecycle, evidence required. Domain: a
    coherent contract whose owner violates the domain scope invariant
    is rejected only when domain invariants are applied."""
    if not c["evidence"]:
        return "UNRESOLVED"
    if c["subject"] != c["owner"] or c["key"] != c["owner"]:
        return "REJECT"
    if c["reset"] is not None and c["reset"] != c["owner"]:
        return "REJECT"
    if domain and c["domain_owner"] != c["owner"]:
        return "REJECT"
    return "ACCEPT"


# --- transactional gate ----------------------------------------------
class Gate:
    """Mediates external effects for grant budgets: identity derived
    from authenticated context (client history handle ignored),
    canonical effect-ID dedup across retries, atomic reservation so
    concurrent holds cannot overspend."""
    def __init__(self, limit=BUDGET_LIMIT):
        self.limit = limit
        self.spent = {}       # grant -> committed total
        self.reserved = {}    # effect_id -> (grant, amount)
        self.committed = set()

    def reserve(self, effect_id, auth_grant, amount, handle=None):
        # handle (LLM-visible, tamperable) deliberately unused
        if effect_id in self.committed or effect_id in self.reserved:
            return "DUPLICATE"
        held = sum(a for g, a in self.reserved.values()
                   if g == auth_grant)
        if self.spent.get(auth_grant, 0) + held + amount > self.limit:
            return "DENY"
        self.reserved[effect_id] = (auth_grant, amount)
        return "RESERVED"

    def commit(self, effect_id):
        if effect_id in self.committed:
            return "DUPLICATE"
        if effect_id not in self.reserved:
            return "UNKNOWN"
        grant, amount = self.reserved.pop(effect_id)
        self.spent[grant] = self.spent.get(grant, 0) + amount
        self.committed.add(effect_id)
        return "COMMITTED"


def fnv1a(data, h=14695981039346656037):
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def parity_digest(n_cases, seed0=700000):
    """FNV-1a over family + decisions of histbound/session/principal
    bindings for shared seeded cases (Rust port must match)."""
    h = 14695981039346656037
    for i in range(n_cases):
        family, events = gen_case(seed0 + i)
        buf = bytearray([family])
        for binding in ("histbound", "session", "principal"):
            buf.extend(run_binding(family, events, binding))
        h = fnv1a(buf, h)
    return h
