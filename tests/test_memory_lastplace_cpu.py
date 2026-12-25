"""CPU tests for arxiv_lab.memory.last_place (arXiv:2612.41406).

Claims: accepted solution never replaced by a record (Prop. 1);
oracle selector gains at most one attempt cost + false-acceptance
delta per failed issue (Thm. 3); prepaid account keeps cumulative
net loss within budget in every run, N >= -B - Z (Thm. 7), also with
delayed/missing/incorrect assessments.
Run: python3 tests/test_memory_lastplace_cpu.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from arxiv_lab.memory.last_place import (  # noqa: E402
    LastPlaceRule, PrepaidAccount, break_even, net_gain_v, selector_values)


def main():
    # worked example, paper §2.5: B=5 c=0.05 a=2 e=0.02
    acc = PrepaidAccount(5.0)
    aid = acc.try_start(0.05, 2.0)
    acc.end_attempt(aid, 0.02, False)
    assert abs(acc.U - 4.98) < 1e-12
    aid = acc.try_start(0.05, 2.0)
    acc.end_attempt(aid, 0.02, True, 1.0)
    assert abs(acc.U - 2.96) < 1e-12
    acc.assess(aid, 1.0)
    assert abs(acc.U - 5.96) < 1e-12

    # preservation: adversarial record cannot replace accepted solution
    rule = LastPlaceRule(5.0, retry_budget=5.0, worst_harm=5.0)
    out = rule.process_issue(True, 1.0, True, retry=(True, -5.0, 0.02),
                             record=(True, -5.0, 0.02))
    assert out["origin"] == "baseline" and not out["record_retrieved"]
    assert rule.net_gain == 0.0

    # last attempt only after memory-free failures, kept only if accepted
    rule = LastPlaceRule(5.0, retry_budget=5.0)
    out = rule.process_issue(False, 0.0, False, retry=(False, 0.0, 0.02),
                             record=(True, 1.0, 0.02))
    assert out["origin"] == "record"
    assert abs(rule.record_account.N - 0.98) < 1e-12  # identified gain 1-e

    # oracle-selector bound, exhaustive outcomes
    outcomes = [(False, 0.0), (True, 1.0), (True, -1.0)]
    for b in (0.0, 1.0):
        for qp, yp in outcomes:
            for q, y in outcomes:
                v = selector_values(b, (qp, yp, 0.02), (q, y, 0.02))
                assert v["oracle_gain"] <= v["bound"] + 1e-12

    # account invariant on seeded dirty streams
    rng = random.Random(41406)
    for _ in range(500):
        acc = PrepaidAccount(rng.choice([2.05, 5.0, 10.0]))
        pending = []
        for _ in range(60):
            if pending and rng.random() < 0.4:
                aid, d = pending.pop(0)
                acc.assess(aid, d + rng.choice([0.0, 1.0, -1.0]))
            else:
                aid = acc.try_start(0.05, 2.0)
                if aid is None:
                    continue
                returned = rng.random() < 0.6
                d = rng.choice([-2.0, -1.0, 0.0, 1.0])
                acc.end_attempt(aid, rng.choice([0.02, 0.05, 0.2]),
                                returned, d if returned else None)
                if returned:
                    pending.append((aid, d))
            assert acc.U >= -1e-12
            assert acc.invariant_error() < 1e-9
            assert acc.bound_slack() >= -1e-9

    # Prop. 6 anchors from Table 6 rates
    assert abs(net_gain_v(0.638, 0.014, 0.0, 1.0, 0.02) - 0.604) < 1e-12
    assert abs(net_gain_v(0.292, 0.354, 0.0, 1.0, 0.02) + 0.082) < 1e-12
    assert 0.0 < break_even(-0.082, 0.604) < 1.0
    print("test_memory_lastplace_cpu OK")


if __name__ == "__main__":
    main()
