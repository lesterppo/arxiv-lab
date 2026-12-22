#!/usr/bin/env python3
"""Python-vs-Rust parity: 2,000 random dashboards, decisions must match.

Usage: parity.py <path-to-plan-guard-binary>
"""
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from arxiv_lab.agent.plan_guard import (  # noqa: E402
    Dashboard, LockedPlan, guard_decision, naive_decision)

PLAN = LockedPlan()


def main():
    binary = sys.argv[1]
    rng = random.Random(987654)
    cases, lines = [], []
    for _ in range(2000):
        day = rng.randint(1, 14)
        prim, sec = {}, {}
        flat = [day]
        for seg in ("A", "B"):
            n_t = rng.randint(50, 8000)
            n_c = rng.randint(50, 8000)
            p_t = rng.uniform(0.01, 0.30)
            p_c = rng.uniform(0.01, 0.30)
            prim[seg] = (int(n_t * p_t), n_t, int(n_c * p_c), n_c)
            sec[seg] = (int(n_t * rng.uniform(0.05, 0.35)), n_t,
                        int(n_c * rng.uniform(0.05, 0.35)), n_c)
            flat += list(prim[seg])
        for seg in ("A", "B"):
            flat += list(sec[seg])
        cases.append(Dashboard(day=day, primary=prim, secondary=sec))
        lines.append(" ".join(map(str, flat)))
    out = subprocess.run([binary, "parity"], input="\n".join(lines),
                         capture_output=True, text=True, check=True).stdout
    rust = [tuple(map(int, ln.split())) for ln in out.strip().splitlines()]
    assert len(rust) == len(cases), (len(rust), len(cases))
    mismatches = 0
    for dash, (r_naive, r_guard) in zip(cases, rust):
        p_naive = int(naive_decision(PLAN, dash)[0])
        p_guard = int(guard_decision(PLAN, dash)[0])
        if (p_naive, p_guard) != (r_naive, r_guard):
            mismatches += 1
    print(f"parity: {len(cases)} cases, {mismatches} mismatches")
    assert mismatches == 0


if __name__ == "__main__":
    main()
