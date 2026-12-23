"""CPU tests for BeliefGraph (arXiv:2612.36217): write-time conflict
detection + contract resolution for shared agent memory.
Run: python3 tests/test_memory_beliefgraph_cpu.py"""
import os, sys
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from arxiv_lab.memory.beliefgraph import BeliefGraph, values_equal

def main():
    assert values_equal("$1.2M", 1200000) and values_equal("Q3", "2026-Q3")
    assert not values_equal("green", "red") and not values_equal("$800k", "$1.2M")
    bg = BeliefGraph(owners={"finance": "alice"},
                     implications=[("budget_cap", "vendor_cost",
                                    lambda cap, cost: cost > cap)])
    bg.write("p", "finance", "budget_cap", "$1.2M", "alice", 1)
    bg.write("p", "procurement", "vendor_cost", 900000, "bob", 2)
    _, hits = bg.write("p", "finance", "budget_cap", "$800k", "alice", 3)
    assert len(hits) == 2, hits  # same-attribute + cross-topic, at write time
    assert bg.serve("p", "vendor_cost") == []
    assert bg.answer("p", "budget_cap") == "$800k"
    # cross-author, no owner: both stay contested
    bg.write("q", "ops", "status", "green", "alice", 4)
    bg.write("q", "ops", "status", "red", "bob", 5)
    served = bg.serve("q", "status")
    assert len(served) == 2 and all(s == "contested" for _, _, s in served)
    assert bg.answer("q", "status") is None
    # same value in another format: no conflict
    _, hits = bg.write("p", "finance", "budget_cap", 800000, "bob", 6)
    assert hits == [], hits
    print("beliefgraph CPU tests PASS")

if __name__ == "__main__":
    main()
