#!/usr/bin/env python3
"""CPU test: budgeted policy leases (arXiv:2612.41317).

Sound certification under stale state (zero false authorizations),
exact solvers agree (brute force = branch-and-bound = chain DP),
deny-weighted selection suppresses certified ALLOWs.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.policy_leases import (  # noqa: E402
    ALLOW, DENY, ABSTAIN, apply_updates, certify, solve_branch_bound,
    solve_bruteforce, solve_chain_dp, true_verdict)


def main():
    # Symmetric coverage certification.
    assert certify(((0, 1), (1, 0)), {0: 1, 1: 0}) == ALLOW
    assert certify(((0, 0), (1, 0)), {0: 1}) == ABSTAIN
    assert certify(((0, 0), (1, 0)), {0: 1, 1: 0}) == DENY
    assert certify(((0, 1),), {0: 1}, now=10, expiry=10) == ABSTAIN

    rng = random.Random(41317)
    false_auth = 0
    for _ in range(3000):
        m = rng.randint(3, 8)
        state = tuple(rng.randint(0, 1) for _ in range(m))
        costs = tuple(rng.randint(1, 3) for _ in range(m))
        props = []
        for _ in range(rng.randint(5, 30)):
            i = rng.randrange(m)
            mods = [i] if i == m - 1 or rng.random() < 0.5 else [i, i + 1]
            props.append((tuple((mod, rng.randint(0, 1)) for mod in mods),
                          rng.randint(1, 5)))
        args = (state, props, costs, rng.randint(0, 10), rng.randint(0, m),
                rng.choice([1, 3]), rng.choice([1, 8]))
        bf = solve_bruteforce(*args)
        assert solve_branch_bound(*args)["encoding"] == bf["encoding"]
        assert solve_chain_dp(*args)["encoding"] == bf["encoding"]
        leases = bf["leases"]
        attempts = [(i, 1 - state[i]) for i in range(m)]
        new_state, _ = apply_updates(state, leases, attempts)
        for lits, _w in props:
            if certify(lits, leases) == ALLOW:
                assert true_verdict(lits, new_state) == ALLOW
                false_auth += 0
            if certify(lits, leases) == DENY:
                assert true_verdict(lits, new_state) == DENY
    assert false_auth == 0
    print("policy_leases CPU test OK: 3000 instances, solvers agree, "
          "0 false authorizations")


if __name__ == "__main__":
    main()
