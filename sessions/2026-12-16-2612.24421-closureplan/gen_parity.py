#!/usr/bin/env python3
"""Generate Python-vs-Rust parity cases for ClosurePlan (arXiv:2612.24421).

Writes rust/parity_cases.txt: 200 full-size (24-tool, budget 700) and
50 small (12-tool, budget 350) seeded catalogs, each with the Python
solvers' selected sets and metrics. The Rust verify binary replays
every case and requires exact selected-set equality and metric
agreement within 1e-6.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "src"))
from arxiv_lab.agent.closureplan import (  # noqa: E402
    DEFAULT_LAMBDA, SOLVERS, metrics, random_catalog)


def emit(f, case_id, tools, budget):
    f.write("CASE %d %d %d %.10f\n" % (case_id, len(tools), budget,
                                       DEFAULT_LAMBDA))
    for i, t in enumerate(tools):
        prereqs = ",".join(str(x) for x in t.prereqs) or "-"
        provides = -1 if t.provides is None else t.provides
        f.write("TOOL %d %d %.10f %.10f %d %s\n"
                % (i, t.cost, t.risk, t.utility, provides, prereqs))
    for name, fn in SOLVERS.items():
        m = metrics(tools, fn(tools, budget))
        sel = ",".join(str(x) for x in m["selected"]) or "-"
        f.write("EXPECT %s %s %.10f %.10f %d %d %d\n"
                % (name, sel, m["executable_utility"], m["completion"],
                   m["missing_prereqs"], m["high_risk_count"],
                   m["token_cost"]))
    f.write("END\n")


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "rust", "parity_cases.txt")
    case_id = 0
    with open(out, "w") as f:
        for s in range(200):
            tools, budget = random_catalog(random.Random(555000 + s))
            emit(f, case_id, tools, budget)
            case_id += 1
        for s in range(50):
            tools, _ = random_catalog(random.Random(777000 + s),
                                      n_facts=3, n_goals=4, n_bait=2)
            emit(f, case_id, tools, 350)
            case_id += 1
    print("wrote %d parity cases to %s" % (case_id, out))


if __name__ == "__main__":
    main()
