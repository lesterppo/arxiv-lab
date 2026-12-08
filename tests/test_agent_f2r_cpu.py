"""CPU test for First-to-Repeat Sampling (arXiv:2612.08857).

Exact DP/enumeration checks (no sampling): sequence-level stopping
rule, closed-form special cases, monotonicity/boundary properties of
the exact race, and the benchmark-like regime numbers from the
session experiment (F2R m=2 recovers most of MV-65's gain over
pass@1 at ~2.6 rollouts and beats MV-3; m=5 near-parity at ~11% of
the rollouts; near-tie rival and diffuse-tail failure boundaries).

Run: python3 tests/test_agent_f2r_cpu.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.f2r import (  # noqa: E402
    f2r_exact,
    first_to_repeat,
    majority_vote,
    mv_exact,
    recovery_fraction,
)


def test_sequence_rule():
    assert first_to_repeat(["a", "b", "a"], 2) == ("a", 3)
    assert first_to_repeat(["a", "a", "b"], 2) == ("a", 2)
    assert first_to_repeat(["a", "b", "c"], 2) == (None, 3)
    assert first_to_repeat(["x", "y", "x", "y", "x"], 3) == ("x", 5)
    assert first_to_repeat(["x"], 1) == ("x", 1)
    assert majority_vote(["a", "b", "a"]) == "a"
    assert majority_vote(["b", "a"]) == "b"  # tie: first encountered
    assert majority_vote([]) is None


def test_closed_forms():
    # Binary case r=0, m=2: acc = p^2 (3 - 2p); identical to MV-3.
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        acc, cost = f2r_exact(p, 1.0 - p, 0.0, 2)
        assert abs(acc - p * p * (3 - 2 * p)) < 1e-12
        assert abs(acc - mv_exact(p, 1.0 - p, 0.0, 3)) < 1e-12
        assert 2.0 <= cost <= 3.0
    # m=1 is pass@1.
    assert f2r_exact(0.4, 0.35, 0.25, 1) == (0.4, 1.0)
    # Tail mass does not change accuracy (race renormalises p vs q),
    # only inflates cost by 1/(1-r) per step.
    acc0, cost0 = f2r_exact(0.6, 0.4, 0.0, 3)
    acc1, cost1 = f2r_exact(0.3, 0.2, 0.5, 3)
    assert abs(acc0 - acc1) < 1e-12
    assert abs(cost1 - 2.0 * cost0) < 1e-9
    # Symmetric race p=q: accuracy exactly 1/2 for every m.
    for m in (2, 3, 4, 5):
        acc, _ = f2r_exact(0.4, 0.4, 0.2, m)
        assert abs(acc - 0.5) < 1e-12
    # MV-1 is pass@1 even with a tail.
    assert abs(mv_exact(0.4, 0.35, 0.25, 1) - 0.4) < 1e-12
    assert abs(recovery_fraction(0.8, 0.7, 0.9) - 0.5) < 1e-12
    assert recovery_fraction(0.8, 0.9, 0.9) is None


def test_properties_random():
    rng = random.Random(20261208)
    for _ in range(500):
        x, y, z = rng.random(), rng.random(), rng.random() * 0.9
        s = x + y + z
        p, q, r = x / s, y / s, z / s
        accs = [f2r_exact(p, q, r, m)[0] for m in (2, 3, 4, 5)]
        costs = [f2r_exact(p, q, r, m)[1] for m in (2, 3, 4, 5)]
        # cost strictly increases with m; accuracy moves away from
        # 1/2 in the direction of sign(p - q) as m grows
        assert all(costs[i] < costs[i + 1] for i in range(3))
        if p > q + 1e-9:
            assert all(accs[i] <= accs[i + 1] + 1e-12 for i in range(3))
            assert accs[-1] > 0.5
        elif q > p + 1e-9:
            assert all(accs[i] >= accs[i + 1] - 1e-12 for i in range(3))
            assert accs[-1] < 0.5
        # MV accuracy is a probability; large-N MV concentrates on
        # the mode (correct iff p is the strict mode vs rival/tail)
        mv65 = mv_exact(p, q, r, 65)
        assert 0.0 <= mv65 <= 1.0


def _regime(archetypes):
    pass1 = sum(w * p for w, p, q, r in archetypes)
    mv3 = sum(w * mv_exact(p, q, r, 3) for w, p, q, r in archetypes)
    mv65 = sum(w * mv_exact(p, q, r, 65) for w, p, q, r in archetypes)
    out = {"pass1": pass1, "mv3": mv3, "mv65": mv65}
    for m in (2, 5):
        acc = cost = 0.0
        for w, p, q, r in archetypes:
            a, c = f2r_exact(p, q, r, m)
            acc += w * a
            cost += w * c
        out[f"f2r{m}"] = (acc, cost)
    return out


def test_regime_numbers():
    # Benchmark-like regime (session experiment, regime A)
    a = _regime([(0.60, 0.88, 0.07, 0.05), (0.20, 0.62, 0.20, 0.18),
                 (0.12, 0.38, 0.30, 0.32), (0.08, 0.18, 0.52, 0.30)])
    acc2, cost2 = a["f2r2"]
    acc5, cost5 = a["f2r5"]
    rec2 = recovery_fraction(acc2, a["pass1"], a["mv65"])
    rec_mv3 = recovery_fraction(a["mv3"], a["pass1"], a["mv65"])
    assert cost2 <= 3.0 and rec2 >= 0.60
    assert rec2 >= rec_mv3 + 0.05 and acc2 > a["mv3"]
    assert a["mv65"] - acc5 <= 0.03 and cost5 / 65.0 <= 0.15
    # Near-tie rival boundary: recovery collapses vs regime A
    c = _regime([(0.50, 0.44, 0.40, 0.16), (0.50, 0.52, 0.44, 0.04)])
    rec_c = recovery_fraction(c["f2r2"][0], c["pass1"], c["mv65"])
    assert rec_c <= rec2 - 0.20
    # Diffuse-tail boundary: mean stopping time blows up
    d = _regime([(0.50, 0.20, 0.04, 0.76), (0.50, 0.35, 0.06, 0.59)])
    assert d["f2r2"][1] > 5.0
    print(f"regime A: pass@1={a['pass1']:.4f} MV3={a['mv3']:.4f} "
          f"MV65={a['mv65']:.4f} F2R m2={acc2:.4f}@{cost2:.3f} "
          f"(recovery {100 * rec2:.1f}% vs MV3 {100 * rec_mv3:.1f}%) "
          f"m5={acc5:.4f}@{cost5:.3f}")


def main():
    test_sequence_rule()
    test_closed_forms()
    test_properties_random()
    test_regime_numbers()
    assert math.isfinite(f2r_exact(0.01, 0.01, 0.98, 2)[1])
    print("PASS test_agent_f2r_cpu")


if __name__ == "__main__":
    main()
