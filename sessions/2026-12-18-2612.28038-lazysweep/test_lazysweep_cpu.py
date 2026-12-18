#!/usr/bin/env python3
"""CPU checks: DP optimum vs brute force; LazySweep trigger semantics."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lazysweep import lazy_sweep, optimal_variable_cost, variable_cost

rng = random.Random(1)
for _ in range(300):
    n = rng.randint(1, 12)
    live = [rng.randint(0, 5000) for _ in range(n)]
    dead = [rng.randint(0, 500) for _ in range(n)]
    rho = rng.choice([0.02, 0.1, 0.5])
    brute = min(variable_cost(live, dead, rho,
                              [t for t in range(n) if mask >> t & 1])
                for mask in range(1 << n))
    assert abs(brute - optimal_variable_cost(live, dead, rho)) < 1e-6
print("DP == brute force on 300 random small cases")

# No dead tokens -> never sweep. Rent reaching price -> sweep.
assert lazy_sweep([1000] * 10, [0] * 10, 0.1) == []
sweeps = lazy_sweep([1000] * 50, [100] + [0] * 49, 0.1)
# stock 100, rent 10/call, price 900 -> sweep at t=90 > horizon: none
assert sweeps == [], sweeps
sweeps = lazy_sweep([1000] * 50, [1000] + [0] * 49, 0.1)
# rent 100/call, price 900 -> rent_paid reaches 900 after t=8, sweep t=9
assert sweeps == [9], sweeps
print("LazySweep trigger checks passed")
