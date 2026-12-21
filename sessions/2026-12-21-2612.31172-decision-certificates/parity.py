#!/usr/bin/env python3
"""Python side of the Python-vs-Rust parity sweep: prints the same
per-scenario lines as `cargo run --release -- parity` (seed 777000,
2000 scenarios). Diff the two outputs; 0 mismatches required."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.decision_certificate import (  # noqa: E402
    Lcg, gen_scenario, optimistic_bounds, run_greedy, total_bounds)

rng = Lcg(777000)
for _ in range(2000):
    scn = gen_scenario(rng)
    lo, hi = total_bounds(scn["groups"], scn["k"])
    olo, ohi = optimistic_bounds(scn["groups"], scn["k"], 4)
    v_g, r_g = run_greedy(scn, 4, use_stopping=False)
    v_s, r_s = run_greedy(scn, 4, use_stopping=True)
    print(lo, hi, olo, ohi, scn["tau"], scn["true_matches"], v_g, r_g, v_s)
    print(r_s)
