#!/usr/bin/env python3
"""CPU test: ClosurePlan action-space compilation (arXiv:2612.24421).

Preregistered criteria (fixed before the session experiment ran;
the 300-task version lives in
sessions/2026-12-16-2612.24421-closureplan/experiment.py, this test
runs the same sweep shape on 120 seeded catalogs):
SUPPORTED iff, over the seeded random catalogs,
  1. exact_closure has 0 missing prerequisites on every task, AND
  2. mean completion(exact) >= mean completion(greedy_relevance) + 0.15,
     AND
  3. mean high-risk exposure count(exact) <= that of greedy_closure
     while mean completion(exact) >= mean completion(greedy_closure)
     - 0.02 (non-inferior completion).
Also: exact solver checked against a brute-force oracle on small
catalogs, and unit checks of the AND-OR closure semantics.
"""
import itertools
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from arxiv_lab.agent.closureplan import (  # noqa: E402
    SOLVERS, Tool, exact_closure, greedy_closure, greedy_relevance,
    metrics, objective, random_catalog)


def unit_checks():
    # goal needs fact 0; safe provider pricey, risky provider cheap;
    # bait is cheap/high-risk/prereq-free
    tools = [
        Tool(cost=100, risk=0.1, utility=8.0, prereqs=(0,)),      # goal
        Tool(cost=90, risk=0.1, utility=0.5, provides=0),         # safe
        Tool(cost=50, risk=0.9, utility=0.5, provides=0),         # risky
        Tool(cost=40, risk=0.9, utility=2.0),                     # bait
    ]
    # relevance greedy starves the providers -> goal not executable
    m = metrics(tools, greedy_relevance(tools, 180))
    assert m["missing_prereqs"] >= 1, m
    # greedy closure closes via the cheapest (risky) provider
    sel = greedy_closure(tools, 190)
    assert 0 in sel and 2 in sel and metrics(tools, sel)[
        "missing_prereqs"] == 0, sel
    # exact with budget for the safe provider prefers it over risky+bait
    sel = exact_closure(tools, 190)
    assert sel == [0, 1], sel
    assert metrics(tools, sel)["completion"] > 0.7
    # transitive chain: provider itself needs a fact
    tools2 = [
        Tool(cost=50, risk=0.1, utility=6.0, prereqs=(0,)),
        Tool(cost=50, risk=0.1, utility=0.5, provides=0, prereqs=(1,)),
        Tool(cost=50, risk=0.1, utility=0.5, provides=1),
    ]
    assert exact_closure(tools2, 150) == [0, 1, 2]
    m = metrics(tools2, [0, 1])  # provider present but not executable
    assert m["missing_prereqs"] == 1 and m["executable_utility"] == 0.0, m
    # unsatisfiable fact: exact must not select the goal at all
    tools3 = [Tool(cost=10, risk=0.0, utility=9.0, prereqs=(7,)),
              Tool(cost=10, risk=0.0, utility=1.0)]
    assert exact_closure(tools3, 100) == [1]
    print("unit checks: OK")


def oracle_checks():
    for s in range(120):
        tools, _ = random_catalog(random.Random(9000 + s), n_facts=3,
                                  n_goals=4, n_bait=2)
        budget = 350
        best = -1e18
        for r in range(len(tools) + 1):
            for comb in itertools.combinations(range(len(tools)), r):
                if sum(tools[i].cost for i in comb) <= budget and \
                        metrics(tools, list(comb))["missing_prereqs"] == 0:
                    best = max(best, objective(tools, list(comb)))
        got = objective(tools, exact_closure(tools, budget))
        assert abs(got - best) < 1e-9, (s, got, best)
    print("brute-force oracle (120 small catalogs): OK")


def sweep(n_tasks=120, seed0=24421):
    agg = {name: {"completion": 0.0, "missing": 0, "high_risk": 0.0,
                  "share": 0.0, "cost": 0.0, "selected": 0.0}
           for name in SOLVERS}
    exact_missing_tasks = 0
    for s in range(n_tasks):
        tools, budget = random_catalog(random.Random(seed0 + s))
        for name, fn in SOLVERS.items():
            m = metrics(tools, fn(tools, budget))
            a = agg[name]
            a["completion"] += m["completion"]
            a["missing"] += m["missing_prereqs"]
            a["high_risk"] += m["high_risk_count"]
            a["share"] += m["high_risk_share"]
            a["cost"] += m["token_cost"]
            a["selected"] += m["selected_count"]
            if name == "exact_closure" and m["missing_prereqs"] > 0:
                exact_missing_tasks += 1
    for a in agg.values():
        for k in a:
            if k != "missing":
                a[k] /= n_tasks
    for name, a in agg.items():
        print("%-18s completion=%.4f missing_total=%d high_risk=%.3f "
              "share=%.4f cost=%.1f selected=%.2f"
              % (name, a["completion"], a["missing"], a["high_risk"],
                 a["share"], a["cost"], a["selected"]))
    ex, gr, gc = (agg["exact_closure"], agg["greedy_relevance"],
                  agg["greedy_closure"])
    assert exact_missing_tasks == 0 and ex["missing"] == 0
    assert ex["completion"] >= gr["completion"] + 0.15, (ex, gr)
    assert ex["high_risk"] <= gc["high_risk"], (ex, gc)
    assert ex["completion"] >= gc["completion"] - 0.02, (ex, gc)
    print("sweep criteria (SUPPORTED bar): OK")


def main():
    unit_checks()
    oracle_checks()
    sweep()
    print("test_agent_closureplan_cpu: OK")


if __name__ == "__main__":
    main()
