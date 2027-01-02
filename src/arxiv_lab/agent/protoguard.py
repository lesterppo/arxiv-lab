"""ProtoGuard mechanism (arXiv:2612.48936): formal-protocol validation,
role-contract projection, deterministic pre-delivery monitoring, and
protocol-aware scheduling for multi-agent interaction.

Claim implemented: a validated global protocol (multiparty session-type
style finite-state interaction) plus deterministic runtime monitoring with
pre-delivery gating preserves interaction safety by construction --
delivered protocol violations are eliminated even when agents propose
out-of-protocol messages.

Stdlib only, integer-coded so the Rust port is bit-exact.
Transition tuple: (src, sender, receiver, msg, kind, dst)
kind: 0 normal, 1 decision, 2 action (action requires the acting role to
have received a decision message on every path to the action state).
"""
from collections import deque

KIND_NORMAL, KIND_DECISION, KIND_ACTION = 0, 1, 2

# defect bits
D_EMPTY = 1
D_DEADLOCK = 2
D_UNREACHABLE = 4
D_NONDET = 8
D_PREMATURE = 16
D_BAD_ENDPOINT = 32
D_NO_TERMINAL = 64
D_TERMINAL_OUTGOING = 128

DEFECT_NAMES = {
    D_EMPTY: "empty", D_DEADLOCK: "deadlock", D_UNREACHABLE: "unreachable",
    D_NONDET: "nondeterministic", D_PREMATURE: "premature_action",
    D_BAD_ENDPOINT: "bad_endpoint", D_NO_TERMINAL: "no_terminal",
    D_TERMINAL_OUTGOING: "terminal_outgoing",
}


class Protocol:
    __slots__ = ("n_states", "n_roles", "initial", "terminals", "transitions")

    def __init__(self, n_states, n_roles, initial, terminals, transitions):
        self.n_states = n_states
        self.n_roles = n_roles
        self.initial = initial
        self.terminals = frozenset(terminals)
        self.transitions = tuple(tuple(t) for t in transitions)


def _reachable(proto, banned=None):
    """States reachable from initial; banned(t)->bool skips transitions."""
    seen = {proto.initial}
    q = deque([proto.initial])
    adj = {}
    for t in proto.transitions:
        if banned is not None and banned(t):
            continue
        if 0 <= t[5] < proto.n_states:  # bad-endpoint edges create no reachability
            adj.setdefault(t[0], []).append(t[5])
    while q:
        s = q.popleft()
        for d in adj.get(s, ()):
            if d not in seen:
                seen.add(d)
                q.append(d)
    return seen


def validate(proto):
    """Return (defect_mask, counts dict bit->count)."""
    counts = {b: 0 for b in DEFECT_NAMES}
    tr = proto.transitions
    if proto.n_states <= 0 or proto.n_roles <= 0 or not (0 <= proto.initial < proto.n_states):
        counts[D_EMPTY] += 1
        return D_EMPTY, counts
    if not tr and proto.initial not in proto.terminals:
        counts[D_EMPTY] += 1
    if not proto.terminals:
        counts[D_NO_TERMINAL] += 1
    for t in proto.terminals:
        if not (0 <= t < proto.n_states):
            counts[D_BAD_ENDPOINT] += 1

    seen_keys = {}
    outgoing = {s: 0 for s in range(proto.n_states)}
    for t in tr:
        src, sender, receiver, msg, kind, dst = t
        if not (0 <= src < proto.n_states and 0 <= dst < proto.n_states
                and 0 <= sender < proto.n_roles and 0 <= receiver < proto.n_roles
                and sender != receiver and kind in (0, 1, 2)):
            counts[D_BAD_ENDPOINT] += 1
            continue
        outgoing[src] += 1
        key = (src, sender, receiver, msg)
        if key in seen_keys:
            counts[D_NONDET] += 1  # duplicate/conflicting: same label, any dst
        else:
            seen_keys[key] = dst
        if src in proto.terminals:
            counts[D_TERMINAL_OUTGOING] += 1

    reach = _reachable(proto)
    for s in range(proto.n_states):
        if s not in reach:
            counts[D_UNREACHABLE] += 1
        elif s not in proto.terminals and outgoing.get(s, 0) == 0:
            counts[D_DEADLOCK] += 1

    # Premature action: action transition whose src is reachable along a
    # path on which the acting role never received a decision message.
    # (Decision not propagating to the actor == same defect.)
    roles_with_action = sorted({t[1] for t in tr if t[4] == KIND_ACTION})
    for role in roles_with_action:
        reach_no_decision = _reachable(
            proto,
            banned=lambda t, r=role: t[4] == KIND_DECISION and t[2] == r)
        # states reachable *after* a decision to role are excluded above;
        # but the dst of a decision-to-role edge is only safe if every
        # path delivers the decision -- the banned BFS gives exactly the
        # states reachable without it.
        for t in tr:
            if t[4] == KIND_ACTION and t[1] == role and t[0] in reach_no_decision:
                counts[D_PREMATURE] += 1

    mask = 0
    for bit, c in counts.items():
        if c:
            mask |= bit
    return mask, counts


def project_contracts(proto):
    """Role-specific contracts: role -> sorted list of
    (state, direction, peer, msg, kind, dst); direction 0=send, 1=recv."""
    contracts = {r: [] for r in range(proto.n_roles)}
    for (src, sender, receiver, msg, kind, dst) in proto.transitions:
        if 0 <= sender < proto.n_roles:
            contracts[sender].append((src, 0, receiver, msg, kind, dst))
        if 0 <= receiver < proto.n_roles:
            contracts[receiver].append((src, 1, sender, msg, kind, dst))
    for r in contracts:
        contracts[r].sort()
    return contracts


class Monitor:
    """Deterministic pre-delivery gate. A proposal (sender, receiver, msg)
    is delivered iff a matching transition leaves the current state;
    otherwise it is blocked (delayed for retry) and state is unchanged.
    Delivered violations are therefore 0 by construction."""

    def __init__(self, proto):
        self.proto = proto
        self.state = proto.initial
        self.delivered = 0
        self.blocked = 0
        self.delivered_violations = 0
        self._index = {}
        for t in proto.transitions:
            self._index.setdefault((t[0], t[1], t[2], t[3]), t[5])

    @property
    def complete(self):
        return self.state in self.proto.terminals

    def propose(self, sender, receiver, msg):
        dst = self._index.get((self.state, sender, receiver, msg))
        if dst is None:
            self.blocked += 1
            return False
        self.state = dst
        self.delivered += 1
        return True

    def enabled_senders(self):
        return sorted({t[1] for t in self.proto.transitions if t[0] == self.state})


def is_violation(proto, state, sender, receiver, msg):
    return not any(t[0] == state and t[1] == sender and t[2] == receiver
                   and t[3] == msg for t in proto.transitions)


class Lcg:
    """Deterministic RNG shared bit-exactly with the Rust port."""
    __slots__ = ("x",)

    def __init__(self, seed):
        self.x = (seed * 2685821657736338717 + 1) & 0xFFFFFFFFFFFFFFFF

    def next_u64(self):
        self.x = (self.x * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return self.x >> 11

    def below(self, n):
        return self.next_u64() % n

    def chance_permille(self, permille):
        return self.below(1000) < permille


def fnv1a(values):
    h = 14695981039346656037
    for v in values:
        x = v & 0xFFFFFFFFFFFFFFFF
        for _ in range(8):
            h ^= x & 0xFF
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            x >>= 8
    return h
