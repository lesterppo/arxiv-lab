"""Unit/edge tests for protoguard.py (arXiv:2612.48936). Plain asserts."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protoguard import (  # noqa: E402
    D_BAD_ENDPOINT, D_DEADLOCK, D_EMPTY, D_NONDET, D_NO_TERMINAL,
    D_PREMATURE, D_TERMINAL_OUTGOING, D_UNREACHABLE, KIND_ACTION,
    KIND_DECISION, KIND_NORMAL, Lcg, Monitor, Protocol, is_violation,
    project_contracts, validate,
)
from experiment import valid_protocol  # noqa: E402

PASS = 0


def check(cond, name):
    global PASS
    assert cond, name
    PASS += 1


def mask_of(p):
    return validate(p)[0]


# valid chain: decision 0->1, action by 1, normal to terminal
valid = Protocol(4, 3, 0, {3}, [(0, 0, 1, 10, KIND_DECISION, 1),
                                (1, 1, 2, 11, KIND_ACTION, 2),
                                (2, 2, 0, 12, KIND_NORMAL, 3)])
check(mask_of(valid) == 0, "valid chain clean")

# edge: empty / single terminal / self-loop with and without exit
check(mask_of(Protocol(0, 3, 0, set(), [])) & D_EMPTY, "empty protocol")
check(mask_of(Protocol(1, 2, 0, {0}, [])) == 0, "single terminal valid")
check(mask_of(Protocol(2, 2, 0, {1}, [(0, 0, 1, 1, KIND_NORMAL, 0),
                                      (0, 0, 1, 2, KIND_NORMAL, 1)])) == 0,
      "self-loop with exit valid")
m = mask_of(Protocol(1, 2, 0, set(), [(0, 0, 1, 1, KIND_NORMAL, 0)]))
check(m & D_NO_TERMINAL and not (m & D_DEADLOCK), "self-loop no exit: no terminal")
m = mask_of(Protocol(3, 2, 0, {2}, [(0, 0, 1, 1, KIND_NORMAL, 1)]))
check(m & D_DEADLOCK and m & D_UNREACHABLE, "dead-end + unreachable terminal")

# each defect class, minimal instance
check(mask_of(Protocol(3, 2, 0, {2}, [(0, 0, 1, 1, KIND_NORMAL, 1),
                                      (0, 0, 1, 1, KIND_NORMAL, 2),
                                      (1, 1, 0, 2, KIND_NORMAL, 2)])) & D_NONDET,
      "conflicting duplicate label")
check(mask_of(Protocol(3, 2, 0, {2}, [(0, 0, 1, 1, KIND_NORMAL, 1),
                                      (0, 0, 1, 1, KIND_NORMAL, 1),
                                      (1, 1, 0, 2, KIND_NORMAL, 2)])) & D_NONDET,
      "identical duplicate transition")
check(mask_of(Protocol(3, 3, 0, {2}, [(0, 0, 1, 10, KIND_DECISION, 1),
                                      (1, 2, 0, 11, KIND_ACTION, 2)])) & D_PREMATURE,
      "action by role that never received decision")
check(mask_of(Protocol(3, 3, 0, {2}, [(0, 1, 2, 11, KIND_ACTION, 1),
                                      (1, 0, 1, 10, KIND_DECISION, 2)])) & D_PREMATURE,
      "action before decision arrives")
# branch that skips the decision makes the action premature on that path
check(mask_of(Protocol(4, 3, 0, {3}, [(0, 0, 1, 10, KIND_DECISION, 1),
                                      (0, 0, 2, 13, KIND_NORMAL, 1),
                                      (1, 1, 2, 11, KIND_ACTION, 2),
                                      (2, 2, 0, 12, KIND_NORMAL, 3)])) & D_PREMATURE,
      "decision-skipping branch")
check(mask_of(Protocol(2, 2, 0, {1}, [(0, 0, 0, 1, KIND_NORMAL, 1)])) & D_BAD_ENDPOINT,
      "self-message")
check(mask_of(Protocol(2, 2, 0, {1}, [(0, 0, 1, 1, KIND_NORMAL, 9)])) & D_BAD_ENDPOINT,
      "dst out of range")
check(mask_of(Protocol(2, 2, 0, set(), [(0, 0, 1, 1, KIND_NORMAL, 1)])) & D_NO_TERMINAL,
      "no terminal")
check(mask_of(Protocol(2, 2, 0, {1}, [(0, 0, 1, 1, KIND_NORMAL, 1),
                                      (1, 1, 0, 2, KIND_NORMAL, 1)])) & D_TERMINAL_OUTGOING,
      "terminal outgoing")
check(mask_of(Protocol(3, 2, 0, {1}, [(0, 0, 1, 1, KIND_NORMAL, 1)])) & D_UNREACHABLE,
      "unreachable state")

# projection: directions + exact reconstruction on generated valid protocols
contracts = project_contracts(valid)
check((0, 0, 1, 10, KIND_DECISION, 1) in contracts[0], "contract send entry")
check((0, 1, 0, 10, KIND_DECISION, 1) in contracts[1], "contract recv entry")
rng = Lcg(99)
for _ in range(200):
    p = valid_protocol(rng)
    check(mask_of(p) == 0, "generated valid clean")
    rebuilt = set()
    for role, entries in project_contracts(p).items():
        for (src, direction, peer, msg, kind, dst) in entries:
            rebuilt.add((src, role, peer, msg, kind, dst) if direction == 0
                        else (src, peer, role, msg, kind, dst))
    check(rebuilt == set(p.transitions), "projection reconstructs transitions")

# monitor: gating, state unchanged on block, terminal blocks all
mon = Monitor(valid)
check(not mon.propose(1, 2, 11), "premature action blocked pre-delivery")
check(mon.state == 0 and mon.blocked == 1, "state unchanged after block")
check(mon.propose(0, 1, 10) and mon.state == 1, "decision delivered")
check(not mon.propose(0, 1, 10), "duplicate decision blocked")
check(mon.propose(1, 2, 11) and mon.propose(2, 0, 12), "action+normal delivered")
check(mon.complete and mon.delivered_violations == 0, "complete, zero violations")
check(not mon.propose(0, 1, 10), "terminal blocks everything")
check(mon.enabled_senders() == [], "no enabled senders at terminal")
check(is_violation(valid, 0, 1, 2, 11) and not is_violation(valid, 0, 0, 1, 10),
      "is_violation oracle")

# monitor soak: randomized deviation, delivered violations exactly 0
rng = Lcg(31337)
total_blocked = 0
for _ in range(3000):
    p = valid_protocol(rng)
    mon = Monitor(p)
    for _ in range(60):
        if mon.complete:
            break
        if rng.chance_permille(300):
            mon.propose(rng.below(p.n_roles), rng.below(p.n_roles), 5000 + rng.below(99))
        else:
            nxt = [t for t in p.transitions if t[0] == mon.state and t[5] != mon.state]
            t = min(nxt, key=lambda x: x[3])
            mon.propose(t[1], t[2], t[3])
    check(mon.delivered_violations == 0, "soak zero delivered violations")
    total_blocked += mon.blocked
check(total_blocked > 1000, "soak actually blocked deviations")

print(f"ALL PASS ({PASS} checks)")
