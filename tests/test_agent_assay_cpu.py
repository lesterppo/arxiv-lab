#!/usr/bin/env python3
"""CPU tests for ASSAY harness-edit testing (arXiv:2612.17171)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.assay import (PairedSPRT, PrefixTree, naive_keep,
                                   selection_metrics, sign_test_p)

# prefix tree: divergence nodes are prefixes with both outcomes below them
tree = PrefixTree()
tree.add((1, 1, 0, 1), True)
tree.add((1, 1, 0, 0), False)
tree.add((1, 0, 0, 0), False)
tree.add((0, 0, 0, 0), False)
assert tree.n_trajectories == 4
assert tree.node_counts((1, 1)) == (2, 1)
assert tree.node_counts((9,)) == (0, 0)
div2 = tree.divergence_nodes(2)
assert div2 == [((1, 1), 2, 1)], div2          # (1,0)/(0,0) are all-fail
assert tree.divergence_nodes(2, min_count=3) == []
assert ((1,), 3, 1) in tree.divergence_nodes(1)

# SPRT: ties never move the LLR (placebo edits cannot accumulate evidence)
s = PairedSPRT()
for _ in range(50):
    assert s.update(True, True) is None
    assert s.update(False, False) is None
assert s.llr == 0.0 and s.ties == 100 and s.pairs == 100

# SPRT: consistent wins accept, consistent losses reject, early stopping
s = PairedSPRT(alpha=0.10, beta=0.15, theta1=0.75)
keep, used = s.run([(True, False)] * 100)
assert keep and used <= 8, (keep, used)        # log(8.5)/log(1.5) ~ 5.3
s = PairedSPRT(alpha=0.10, beta=0.15, theta1=0.75)
keep, used = s.run([(False, True)] * 100)
assert not keep and used <= 5, (keep, used)
# exhaustion without accept is not a keep
s = PairedSPRT()
keep, used = s.run([(True, True)] * 10)
assert not keep and used == 10
# decision is sticky
s = PairedSPRT()
s.run([(True, False)] * 20)
assert s.decision is True and s.update(False, True) is True
# invalid params rejected
for kw in ({"alpha": 0.0}, {"beta": 1.0}, {"theta1": 0.5}, {"theta1": 1.0}):
    try:
        PairedSPRT(**kw); raise AssertionError(kw)
    except ValueError:
        pass

# sign test exact values
assert sign_test_p(0, 0) == 1.0
assert abs(sign_test_p(10, 0) - 1 / 1024) < 1e-12
assert abs(sign_test_p(5, 5) - 0.623046875) < 1e-12
assert sign_test_p(9, 1) < 0.02 < sign_test_p(6, 4)

# naive baseline: clear improvement keeps, noise/harm does not
assert naive_keep(0.40, 120, 0.60, 120)[0]
assert not naive_keep(0.50, 120, 0.52, 120)[0]
assert not naive_keep(0.60, 120, 0.40, 120)[0]
assert naive_keep(0.4, 120, 0.6, 120)[1] > 3.0

# selection metrics
m = selection_metrics([True, True, False, False], [True, False, True, False])
assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
assert m["precision"] == m["recall"] == m["f1"] == 0.5
assert m["false_keep_rate"] == m["true_keep_rate"] == 0.5
assert selection_metrics([], [])["f1"] == 0.0

print("test_agent_assay_cpu: OK")
