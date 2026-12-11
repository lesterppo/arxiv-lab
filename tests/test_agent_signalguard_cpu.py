#!/usr/bin/env python3
"""CPU tests for SignalGuard ledger (arXiv:2612.15333)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.signalguard import (HypothesisLedger, bh_reject, certify,
                                         effective_tests_liji,
                                         fisher_exact_greater)

# ledger counts everything, append-only view
led = HypothesisLedger()
for i in range(92):
    led.record(f"h{i}", 0.0001 if i == 3 else 0.5)
assert led.count == 92
out = certify(led)  # no eigenvalues -> full Bonferroni breadth
assert out["m"] == 92 and out["m_eff"] == 92.0
assert abs(out["threshold"] - 0.05 / 92) < 1e-12
assert out["certified"] == ["h3"]

# Li-Ji: independent tests (all eigenvalues 1) -> m_eff = m
assert effective_tests_liji([1.0] * 10) == 10.0
# perfectly correlated (one eigenvalue = m, rest 0) -> m_eff = 1
assert effective_tests_liji([10.0] + [0.0] * 9) == 1.0
# intermediate correlation shrinks breadth but stays in [1, m]
me = effective_tests_liji([4.0, 3.0, 2.0, 1.0, 0.0])
assert 1.0 < me < 5.0, me

# correlation-adjusted certification is less strict than Bonferroni
led2 = HypothesisLedger()
led2.record("a", 0.0008)  # > 0.05/92=0.000543, < 0.05/48=0.00104
for i in range(91):
    led2.record(f"x{i}", 0.9)
assert certify(led2)["certified"] == []
ev = [2.0] * 44 + [0.1] * 48  # m_eff = 44 + 4.8 = 48.8
out2 = certify(led2, eigenvalues=ev)
assert abs(out2["m_eff"] - 48.8) < 1e-9
assert out2["certified"] == ["a"]

# BH known example
assert bh_reject([0.001, 0.01, 0.04, 0.5], 0.05) == [True, True, False, False]
assert bh_reject([0.9, 0.95], 0.05) == [False, False]
assert bh_reject([], 0.05) == []

# Fisher exact sanity: paper's 18/28 vs 0/28 is highly significant
p = fisher_exact_greater(18, 10, 0, 28)
assert p < 1e-5, p
assert fisher_exact_greater(5, 23, 5, 23) > 0.3

# invalid p rejected
try:
    HypothesisLedger().record("bad", 1.5)
    raise AssertionError("should have raised")
except ValueError:
    pass

print("test_agent_signalguard_cpu: ALL PASS")
