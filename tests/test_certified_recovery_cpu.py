#!/usr/bin/env python3
"""CPU test: certified recovery (L,H) projection criterion (arXiv:2612.47799)."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.certified_recovery import (  # noqa: E402
    all_actions, belief_lh, plan_valid_bruteforce, plan_valid_criterion,
    plan_valid_world, solve_lh,
)


def main():
    checks = 0
    # T14 order sensitivity: UG valid, GU invalid.
    assert plan_valid_world(((0b1, 0), (0, 0b1)), 0, 1)
    assert not plan_valid_world(((0, 0b1), (0b1, 0)), 0, 1)
    checks += 2
    # Intro case: 2-of-4 committed, shared guards recover in 0 reads;
    # unconditional singles cannot.
    belief = [w for w in range(16) if bin(w).count("1") == 2]
    lo, hi = belief_lh(belief, 4)
    assert (lo, hi) == (0, 0b1111)
    assert solve_lh([(0, 1 << e) for e in range(4)], lo, hi, 4) is not None
    assert solve_lh([(1 << e, 0) for e in range(4)], lo, hi, 4) is None
    checks += 3
    # Proposition 1 non-Helly triple.
    catalog = [(1 << i, 0b111 ^ (1 << i)) for i in range(3)]
    lo, hi = belief_lh([0b001, 0b010, 0b100], 3)
    assert solve_lh(catalog, lo, hi, 3) is None
    checks += 1
    # Criterion == brute force on random instances.
    rng = random.Random(47799)
    for _ in range(2000):
        n = rng.randint(1, 8)
        belief = [rng.randrange(1 << n) for _ in range(rng.randint(1, 10))]
        plan = tuple(rng.choice(all_actions(n))
                     for _ in range(rng.randint(0, 5)))
        lo, hi = belief_lh(belief, n)
        assert plan_valid_bruteforce(plan, belief, n) == \
            plan_valid_criterion(plan, lo, hi, n)
        checks += 1
    print(f"test_certified_recovery_cpu: {checks} checks OK")


if __name__ == "__main__":
    main()
