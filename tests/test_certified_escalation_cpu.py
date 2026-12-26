#!/usr/bin/env python3
"""CPU test: Certified Escalation context selection (arXiv:2612.41020).

Certificate acceptance => optimal window for monotone submodular
retained-information objectives; audit recovers optimum on recap and
disjoint copy-plus-recap families; surface 1/K and pairwise r/K limits;
selection-omission / compression-loss separation.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.certified_escalation import (  # noqa: E402
    brute_optimum, certified_escalation, compress_decomposition, gf2_rank,
    pairwise_select, surface_select)


def main():
    # XOR triple + private: pairs INDEP, joint rejects, audit optimal.
    items = [(0, 1), (0, 2), (0, 3), (1, 0)]
    res = certified_escalation(items, (1,), 3)
    assert res["valid_partition"] and not res["accepted"]
    assert res["value"] == 3 == brute_optimum(items, (1,), 3)[0]
    assert pairwise_select(items, (1,), 3)[1] == 2

    # Copy blocks: certificate accepts, weighted top-K reps optimal.
    items = [(1, 0), (1, 0), (2, 0), (4, 0), (4, 0)]
    res = certified_escalation(items, (3, 2, 1), 2)
    assert res["accepted"] and res["value"] == 5
    assert res["queries"]["joint"] == 1 and res["queries"]["audit"] == 0

    # Surface limit 1/K, CE ratio 1.
    for k in (2, 4, 8):
        items = [(1, 0)] * k + [(1 << (i + 1), 0) for i in range(k)]
        w = tuple(1 for _ in range(k + 1))
        assert surface_select(items, w, k)[1] == 1
        assert certified_escalation(items, w, k)["value"] == k

    # Recap menu r=3, K=6: pairwise r/K, audit optimum.
    items = [(0, m) for m in (1, 2, 3, 4, 5, 6)] + \
        [(1, 0), (2, 0), (4, 0)]
    res = certified_escalation(items, (1, 1, 1), 6)
    assert not res["accepted"] and res["value"] == 6
    assert pairwise_select(items, (1, 1, 1), 6)[1] == 3

    # Compression separation (paper K=B=4 example).
    d = compress_decomposition(4, 1, 1)
    assert d["omission"] == 3 and d["compression"] == 0
    d = compress_decomposition(4, 4, 2)
    assert d["omission"] == 0 and d["compression"] == 2

    # Accept => optimal sweep over random coverage+rank objectives.
    rng = random.Random(20261226)
    accepts = 0
    for _ in range(3000):
        if rng.random() < 0.4:  # copy-block family: accepts
            b = rng.randint(2, 5)
            w = tuple(rng.randint(1, 3) for _ in range(b))
            items = []
            for blk in range(b):
                items += [(1 << blk, 0)] * rng.randint(1, 2)
            rng.shuffle(items)
            k = rng.randint(1, b + 1)
        else:
            f = rng.randint(4, 7)
            w = tuple(rng.randint(1, 3) for _ in range(f))
            items = [(rng.randint(0, (1 << f) - 1), rng.randint(0, 15))
                     for _ in range(rng.randint(6, 10))]
            k = rng.randint(2, 5)
        res = certified_escalation(items, w, k)
        if res["accepted"]:
            accepts += 1
            assert res["value"] == brute_optimum(items, w, k)[0]
    assert accepts >= 500, accepts
    assert gf2_rank([1, 2, 3]) == 2
    print(f"test_certified_escalation_cpu: OK ({accepts} accepts optimal)")


if __name__ == "__main__":
    main()
