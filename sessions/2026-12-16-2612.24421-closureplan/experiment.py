#!/usr/bin/env python3
"""ClosurePlan (arXiv:2612.24421) bounded live test.

Paper claims tested: relevance-only pre-planning tool selection breaks
invariants (transitive prerequisites omitted, destructive operators
exposed); compiling a token-budgeted action space under risk-aware
AND-OR precondition closure yields no tool with a missing prerequisite,
large completion gains (AppWorld 0.0% -> 8.9-29.8%), and Pareto
dominance over matched greedy closure (7.4-8.2% less high-risk exposure
at non-inferior completion; prompt-injection exposure 63.2% -> 29.2%).

PREREGISTRATION (criteria fixed before running, 2026-12-16):
- 300 seeded synthetic catalogs (seeds 24421..24720), 24 tools each
  (8 goal tools needing 1-3 of 6 facts, safe+risky provider per fact
  with 35% chained prerequisites, 4 high-risk bait tools), token
  budget 700, exact objective utility - 1.5 * risk. Identical catalogs
  for all three solvers: greedy_relevance, greedy_closure (cheapest
  provider), exact_closure (branch-and-bound optimum).
- Metrics per metrics(): completion = executable utility / total
  catalog utility; missing_prereqs = direct (tool, fact) pairs with
  no selected provider; high-risk = risk >= 0.7 count/share.
- Criteria (exactly one verdict):
  SUPPORTED = exact missing_prereqs == 0 on all 300 tasks AND mean
    completion(exact) >= mean completion(greedy_relevance) + 0.15 AND
    mean high-risk count(exact) <= mean high-risk count(greedy_closure)
    with mean completion(exact) >= mean completion(greedy_closure)
    - 0.02.
  NEGATIVE = exact completion < greedy_relevance + 0.05, or exact
    high-risk exposure > greedy_closure at worse completion.
  INCONCLUSIVE = otherwise.
- Honest scope: synthetic catalogs only; no AppWorld, no LLM planner,
  no prompt-injection replay. Hence SUPPORTED at best, never VERIFIED.
Writes results.json next to this file.
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "src"))
from arxiv_lab.agent.closureplan import (  # noqa: E402
    DEFAULT_LAMBDA, SOLVERS, metrics, random_catalog)

N_TASKS = 300
SEED0 = 24421


def main():
    agg = {name: {"completion": 0.0, "missing_prereqs_total": 0,
                  "tasks_with_missing": 0, "high_risk_count": 0.0,
                  "high_risk_share": 0.0, "token_cost": 0.0,
                  "selected_count": 0.0, "risk_sum": 0.0,
                  "executable_utility": 0.0}
           for name in SOLVERS}
    t0 = time.time()
    for s in range(N_TASKS):
        tools, budget = random_catalog(random.Random(SEED0 + s))
        for name, fn in SOLVERS.items():
            m = metrics(tools, fn(tools, budget))
            a = agg[name]
            a["completion"] += m["completion"]
            a["missing_prereqs_total"] += m["missing_prereqs"]
            a["tasks_with_missing"] += 1 if m["missing_prereqs"] else 0
            a["high_risk_count"] += m["high_risk_count"]
            a["high_risk_share"] += m["high_risk_share"]
            a["token_cost"] += m["token_cost"]
            a["selected_count"] += m["selected_count"]
            a["risk_sum"] += m["risk_sum"]
            a["executable_utility"] += m["executable_utility"]
    elapsed = time.time() - t0
    for a in agg.values():
        for k in a:
            if k not in ("missing_prereqs_total", "tasks_with_missing"):
                a[k] = round(a[k] / N_TASKS, 4)
    ex, gr, gc = (agg["exact_closure"], agg["greedy_relevance"],
                  agg["greedy_closure"])
    supported = (ex["missing_prereqs_total"] == 0
                 and ex["completion"] >= gr["completion"] + 0.15
                 and ex["high_risk_count"] <= gc["high_risk_count"]
                 and ex["completion"] >= gc["completion"] - 0.02)
    negative = (ex["completion"] < gr["completion"] + 0.05
                or (ex["high_risk_count"] > gc["high_risk_count"]
                    and ex["completion"] < gc["completion"]))
    verdict = ("SUPPORTED" if supported
               else "NEGATIVE" if negative else "INCONCLUSIVE")
    results = {
        "arxiv": "2612.24421",
        "n_tasks": N_TASKS,
        "seed0": SEED0,
        "catalog": "24 tools (8 goals, 6 facts x safe/risky provider, "
                   "4 bait), budget 700",
        "lambda_risk": DEFAULT_LAMBDA,
        "solvers": agg,
        "deltas": {
            "completion_exact_minus_greedy_relevance_pp":
                round(100 * (ex["completion"] - gr["completion"]), 2),
            "completion_exact_minus_greedy_closure_pp":
                round(100 * (ex["completion"] - gc["completion"]), 2),
            "high_risk_count_exact_vs_greedy_closure_rel":
                round(ex["high_risk_count"] / gc["high_risk_count"] - 1, 4)
                if gc["high_risk_count"] else None,
        },
        "verdict": verdict,
        "elapsed_s": round(elapsed, 2),
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    for name, a in agg.items():
        print("%-18s completion=%.4f missing_total=%d (tasks %d) "
              "high_risk=%.3f share=%.4f cost=%.1f selected=%.2f"
              % (name, a["completion"], a["missing_prereqs_total"],
                 a["tasks_with_missing"], a["high_risk_count"],
                 a["high_risk_share"], a["token_cost"],
                 a["selected_count"]))
    print("deltas:", results["deltas"])
    print("VERDICT:", verdict, "(%.1fs)" % elapsed)


if __name__ == "__main__":
    main()
