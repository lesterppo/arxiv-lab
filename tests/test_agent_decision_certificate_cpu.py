#!/usr/bin/env python3
"""CPU test: decision certificates (arXiv:2612.31172)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.decision_certificate import (  # noqa: E402
    Lcg, gen_scenario, group_bounds, optimistic_bounds, reachable,
    run_greedy, total_bounds, verdict_of)


def main():
    # Paper's worked example: 3 groups of 5, conjunction of 2 flags;
    # source 1 has 3 positives per group, source 2 count 0..5.
    # Threshold 5: one request raises best lower bound only to 3 and
    # reduces best upper bound only to 6 -> stop immediately.
    groups = [(5, [3, 0], [3, 5]) for _ in range(3)]
    assert total_bounds(groups, 2) == (0, 9)
    lo, hi = optimistic_bounds(groups, 2, 1)
    assert (lo, hi) == (3, 6), (lo, hi)
    assert not reachable(groups, 2, 5, 1)
    assert reachable(groups, 2, 5, 2)  # two requests can suffice

    # Sharp bounds sanity: exact counts, conjunction.
    assert group_bounds(10, [7, 6], [7, 6], 2) == (3, 6)
    assert group_bounds(10, [10, 10], [10, 10], 2) == (10, 10)
    assert group_bounds(10, [0, 9], [0, 9], 2) == (0, 0)
    # at-least-1 (union)
    assert group_bounds(10, [3, 4], [3, 4], 1) == (4, 7)

    assert verdict_of(5, 9, 5) == "met"
    assert verdict_of(0, 4, 5) == "below"
    assert verdict_of(0, 9, 5) is None

    # Stopping never changes the greedy verdict (Theorem 3), and
    # never uses more requests.
    rng = Lcg(12345)
    for _ in range(500):
        scn = gen_scenario(rng)
        v_g, r_g = run_greedy(scn, 4, use_stopping=False)
        v_s, r_s = run_greedy(scn, 4, use_stopping=True)
        assert v_g == v_s, (v_g, v_s)
        assert r_s <= r_g
        if v_g != "abstain":
            truth = "met" if scn["true_matches"] >= scn["tau"] else "below"
            assert v_g == truth
    print("test_agent_decision_certificate_cpu: OK")


if __name__ == "__main__":
    main()
