"""Unit/edge tests for Certified Escalation mechanism (arXiv:2612.41020)."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism import (COPY, INDEP, PARTIAL, brute_optimum,
                       certified_escalation, compress_decomposition,
                       gf2_rank, pair_label, pairwise_select, singletons,
                       surface_select, value)

PASSED = 0


def check(cond, name):
    global PASSED
    assert cond, name
    PASSED += 1


def main():
    # GF(2) rank basics
    check(gf2_rank([]) == 0, "rank empty")
    check(gf2_rank([1, 2, 3]) == 2, "rank xor triple")
    check(gf2_rank([5, 5]) == 1, "rank duplicate")

    # XOR triple + private fact, K=3 (paper RQ1): pairs INDEP, joint
    # rejects, audit recovers optimum 3; pairwise wastes a slot (2).
    items = [(0, 1), (0, 2), (0, 3), (1, 0)]
    w = (1,)
    sing = singletons(items, w)
    check(all(pair_label(items, w, sing, i, j) == INDEP
              for i in range(4) for j in range(i + 1, 4)), "xor indep")
    res = certified_escalation(items, w, 3)
    check(res["valid_partition"] and not res["accepted"], "xor rejects")
    check(res["value"] == 3 == brute_optimum(items, w, 3)[0], "xor audit opt")
    check(pairwise_select(items, w, 3)[1] == 2, "xor pairwise 2/3")

    # Running example Fig.1: e1,e2 copies; e3,e4 facts; e5 consistency
    # (xor of e3,e4 masks); e6 private. K=4 -> optimum 4, certificate rejects.
    items = [(1, 0), (1, 0), (0, 1), (0, 2), (0, 3), (2, 0)]
    w = (1, 1)
    res = certified_escalation(items, w, 4)
    check(not res["accepted"] and res["value"] == 4, "fig1 audit")
    check(4 not in res["selected"], "fig1 skips consistency check")

    # Pure copy blocks: certificate accepts, top-K reps optimal, weighted.
    items = [(1, 0), (1, 0), (2, 0), (4, 0), (4, 0)]
    w = (3, 2, 1)
    res = certified_escalation(items, w, 2)
    check(res["accepted"] and res["value"] == 5, "copy accept weighted")
    check(res["queries"] == {"singleton": 5, "pair": 10, "joint": 1,
                             "audit": 0}, "copy query counts")
    check(res["selected"] == [0, 2], "copy reps max singleton")

    # Surface trap: copies first, surface ratio 1/K.
    k = 4
    items = [(1, 0)] * k + [(1 << (i + 1), 0) for i in range(k)]
    w = tuple(1 for _ in range(k + 1))
    check(surface_select(items, w, k)[1] == 1, "surface 1/K")
    check(certified_escalation(items, w, k)["value"] == k, "ce copy opt")

    # PARTIAL overlap: shared fact -> invalid partition, audit path.
    items = [(0b011, 0), (0b110, 0), (0b1000, 0)]
    w = (1, 1, 1, 1)
    sing = singletons(items, w)
    check(pair_label(items, w, sing, 0, 1) == PARTIAL, "partial label")
    res = certified_escalation(items, w, 2)
    check(not res["valid_partition"] and res["queries"]["joint"] == 0,
          "partial invalid, no joint spent")
    check(res["value"] == brute_optimum(items, w, 2)[0], "partial audit")

    # COPY chain with non-COPY ends -> invalid (clique condition).
    # A covers {a}, B covers {a} via rank? construct: A=(fact0), B=(fact0
    # + mask) singleton2... simpler: A mask1, B mask1|fact, C fact:
    items = [(0, 1), (1, 1), (1, 0)]
    w = (1,)
    sing = singletons(items, w)  # 1,2,1 ; A-B pair=2=max COPY; B-C=2 COPY;
    # A-C pair=2 = sum INDEP, same component -> invalid clique.
    check(pair_label(items, w, sing, 0, 1) == COPY, "chain AB copy")
    check(pair_label(items, w, sing, 1, 2) == COPY, "chain BC copy")
    res = certified_escalation(items, w, 2)
    check(not res["valid_partition"], "chain invalid partition")
    check(res["value"] == brute_optimum(items, w, 2)[0], "chain audit opt")

    # Edges: K=0, K>=n, empty pool, all zero-singleton.
    check(certified_escalation([(1, 0)], (1,), 0)["selected"] == [], "K=0")
    check(certified_escalation([(1, 0), (2, 0)], (1, 1), 5)["value"] == 2,
          "K>=n")
    check(certified_escalation([], (), 3)["value"] == 0, "empty pool")
    res = certified_escalation([(0, 0), (0, 0)], (1,), 2)
    check(res["selected"] == [] and res["accepted"], "all zero singleton")

    # Zero-singleton never selected even when slots free.
    res = certified_escalation([(0, 0), (1, 0)], (1,), 2)
    check(res["selected"] == [1], "zero dropped")

    # Validation.
    for bad in [lambda: certified_escalation([(1, 0)], (1,), -1),
                lambda: certified_escalation([(1, 0)], (-1,), 1),
                lambda: certified_escalation([(4, 0)], (1,), 1)]:
        try:
            bad()
            check(False, "validation raises")
        except ValueError:
            check(True, "validation raises")

    # Compression decomposition identity + paper example.
    d = compress_decomposition(4, 1, 1)
    check(d == {"omission": 3, "compression": 0, "total": 3}, "decomp")
    d = compress_decomposition(4, 4, 2)
    check(d["omission"] == 0 and d["compression"] == 2, "decomp distinct")

    # Monotone submodular sanity + accept=>optimal on random small cases.
    rng = random.Random(7)
    accepts = 0
    for _ in range(600):
        f = rng.randint(2, 5)
        w = tuple(rng.randint(1, 3) for _ in range(f))
        items = [(rng.randint(0, (1 << f) - 1), rng.randint(0, 7))
                 for _ in range(rng.randint(2, 8))]
        k = rng.randint(1, 4)
        res = certified_escalation(items, w, k)
        if res["accepted"]:
            accepts += 1
            check(res["value"] == brute_optimum(items, w, k)[0],
                  "accept optimal random")
        # submodularity spot check: marginals diminish
        a, b, e = rng.sample(range(len(items)), 3) \
            if len(items) >= 3 else (0, 0, 0)
        if len(items) >= 3:
            m1 = value(items, w, (a, e)) - value(items, w, (a,))
            m2 = value(items, w, (a, b, e)) - value(items, w, (a, b))
            check(m1 >= m2 >= 0, "diminishing returns")
    check(accepts > 0, "some accepts in random sweep")

    # Determinism: same input, same output.
    items = [(3, 1), (5, 2), (6, 3), (8, 0)]
    w = (1, 2, 1, 1)
    check(certified_escalation(items, w, 2)
          == certified_escalation(items, w, 2), "deterministic")

    print(f"test_mechanism: {PASSED} checks passed")


if __name__ == "__main__":
    main()
