#!/usr/bin/env python3
"""CPU test: ProtoGuard formal-protocol monitor (arXiv:2612.48936).

Session: sessions/2027-01-02-2612.48936-protoguard/ (Lane B, SUPPORTED).
Core: static validator catches interaction-safety defects (deadlock,
unreachable, nondeterminism, premature action / decision not propagated);
deterministic pre-delivery monitor delivers zero protocol violations.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.protoguard import (  # noqa: E402
    D_DEADLOCK, D_NONDET, D_PREMATURE, KIND_ACTION, KIND_DECISION,
    KIND_NORMAL, Lcg, Monitor, Protocol, project_contracts, validate,
)

VALID = Protocol(4, 3, 0, {3}, [(0, 0, 1, 10, KIND_DECISION, 1),
                                (1, 1, 2, 11, KIND_ACTION, 2),
                                (2, 2, 0, 12, KIND_NORMAL, 3)])


def main():
    checks = 0
    assert validate(VALID)[0] == 0
    checks += 1
    premature = Protocol(3, 3, 0, {2}, [(0, 0, 1, 10, KIND_DECISION, 1),
                                        (1, 2, 0, 11, KIND_ACTION, 2)])
    assert validate(premature)[0] & D_PREMATURE
    checks += 1
    dead = Protocol(4, 3, 0, {3}, [(0, 0, 1, 1, KIND_NORMAL, 1)])
    assert validate(dead)[0] & D_DEADLOCK
    checks += 1
    nondet = Protocol(3, 2, 0, {2}, [(0, 0, 1, 1, KIND_NORMAL, 1),
                                     (0, 0, 1, 1, KIND_NORMAL, 2),
                                     (1, 1, 0, 2, KIND_NORMAL, 2)])
    assert validate(nondet)[0] & D_NONDET
    checks += 1
    contracts = project_contracts(VALID)
    assert (0, 0, 1, 10, KIND_DECISION, 1) in contracts[0]
    assert (0, 1, 0, 10, KIND_DECISION, 1) in contracts[1]
    checks += 2
    mon = Monitor(VALID)
    assert not mon.propose(1, 2, 11) and mon.state == 0  # premature, gated
    assert mon.propose(0, 1, 10) and mon.propose(1, 2, 11)
    assert mon.propose(2, 0, 12) and mon.complete
    assert mon.delivered_violations == 0
    checks += 4
    rng = Lcg(48936)
    blocked = 0
    for _ in range(2000):
        m = Monitor(VALID)
        for _ in range(30):
            if m.complete:
                break
            if rng.chance_permille(300):
                m.propose(rng.below(3), rng.below(3), 5000 + rng.below(99))
            else:
                nxt = [t for t in VALID.transitions if t[0] == m.state]
                m.propose(nxt[0][1], nxt[0][2], nxt[0][3])
        assert m.delivered_violations == 0
        blocked += m.blocked
        checks += 1
    assert blocked > 0
    checks += 1
    print(f"protoguard cpu test PASS ({checks} checks)")


if __name__ == "__main__":
    main()
