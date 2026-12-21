#!/usr/bin/env python3
"""Decision Certificates (arXiv:2612.31172) bounded live test.

Claims tested (from abstract + Sec. III-IV):
 (a) The integer DP (Eq. 7 + outer allocation) computes the exact
     best optimistic bounds within a request budget (checked against
     brute-force subset enumeration, the paper's own planner check).
 (b) Adding the Theorem-3 stopping rule to a greedy observation
     policy preserves its verdict on every task while reducing
     additional group requests (paper: 26.8% / 37.9% at budget 4 on
     6,435 replay scenarios; every issued verdict agreed with the
     reference).

Operationalization: synthetic scenarios (see gen_scenario): 2-5
groups, m=2-3 sources, conjunction rule (k=m, the paper's worked
example), intervals widened by 0-1 around true column counts from a
true binary matrix; a query reveals the exact true count (singleton
reply; paper replies are fenced min/max). Budget 4, greedy ratio
policy (Sec. IV-C).

Design calibration (disclosed): a first mix (4-8 groups, m=3,
at-least-k, widen 0-3) settled only 36/6000 scenarios — INCONCLUSIVE
by criterion (v) below, as preregistered. The mix above was chosen
from pilot settled-rates only (target: both outcomes common, as in
the paper's replay), then the main run used a fresh seed; criteria
unchanged.

PREREGISTRATION (fixed before running, 2026-12-21):
 SUPPORTED = (i) DP optimistic bounds == brute force on every one of
   2,000 random small instances (budgets 0..4); (ii) over 6,000
   scenarios, greedy+stopping verdict == greedy verdict on 100%
   (abstain counts as a verdict); (iii) total requests reduced by
   >= 10% vs greedy alone; (iv) every issued (non-abstain) verdict
   agrees with the true threshold outcome; (v) non-degenerate:
   >= 5% of scenarios settle and >= 5% abstain under greedy.
 NEGATIVE = verdict preservation < 100% or request reduction <= 0
   with (i) holding.
 INCONCLUSIVE = (v) fails (scenario mix cannot discriminate).
 PARTIAL = anything else (e.g. reduction in (0, 10%)).
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.decision_certificate import (  # noqa: E402
    Lcg, gen_scenario, optimistic_bounds, run_greedy, total_bounds)


def brute_optimistic(groups, k, budget):
    cells = [(gi, i) for gi, (s, lows, highs) in enumerate(groups)
             for i in range(len(lows))]
    best_lo, best_hi = -10 ** 9, 10 ** 9
    for r in range(budget + 1):
        for subset in itertools.combinations(cells, r):
            for direction in ("pos", "neg"):
                g = [(s, list(lows), list(highs))
                     for s, lows, highs in groups]
                for gi, i in subset:
                    if direction == "pos":
                        g[gi][1][i] = g[gi][2][i]
                    else:
                        g[gi][2][i] = g[gi][1][i]
                lo, hi = total_bounds(g, k)
                if direction == "pos":
                    best_lo = max(best_lo, lo)
                else:
                    best_hi = min(best_hi, hi)
    return best_lo, best_hi


def main():
    # (a) DP vs brute force on small instances
    rng = Lcg(20261221)
    mismatches = 0
    trials = 0
    for _ in range(2000):
        scn = gen_scenario(rng)
        # shrink to <= 3 groups so brute force stays cheap
        groups = scn["groups"][:3]
        for budget in range(5):
            trials += 1
            if optimistic_bounds(groups, scn["k"], budget) != \
                    brute_optimistic(groups, scn["k"], budget):
                mismatches += 1
    # (b) greedy vs greedy+stopping, budget 4
    rng = Lcg(4242424242)
    n = 6000
    preserved = 0
    req_greedy = req_stop = 0
    settled = abstained = 0
    req_settled_g = req_settled_s = req_abstain_g = req_abstain_s = 0
    verdict_errors = 0
    issued = 0
    for _ in range(n):
        scn = gen_scenario(rng)
        v_g, r_g = run_greedy(scn, 4, use_stopping=False)
        v_s, r_s = run_greedy(scn, 4, use_stopping=True)
        if v_g == v_s:
            preserved += 1
        req_greedy += r_g
        req_stop += r_s
        if v_g == "abstain":
            abstained += 1
            req_abstain_g += r_g; req_abstain_s += r_s
        else:
            settled += 1
            req_settled_g += r_g; req_settled_s += r_s
        for v in (v_g, v_s):
            if v != "abstain":
                issued += 1
                truth = "met" if scn["true_matches"] >= scn["tau"] \
                    else "below"
                if v != truth:
                    verdict_errors += 1
    reduction = 1.0 - req_stop / req_greedy if req_greedy else 0.0
    res = dict(
        dp_brute_trials=trials, dp_brute_mismatches=mismatches,
        scenarios=n, budget=4,
        verdict_preserved=preserved,
        requests_greedy=req_greedy, requests_stopping=req_stop,
        request_reduction=round(reduction, 4),
        settled=settled, abstained=abstained,
        issued_verdicts=issued, verdict_errors=verdict_errors,
        requests_on_settled=[req_settled_g, req_settled_s],
        requests_on_abstained=[req_abstain_g, req_abstain_s],
    )
    if settled < 0.05 * n or abstained < 0.05 * n:
        verdict = "INCONCLUSIVE"
    elif mismatches == 0 and preserved == n and reduction >= 0.10 \
            and verdict_errors == 0:
        verdict = "SUPPORTED"
    elif mismatches == 0 and (preserved < n or reduction <= 0):
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    res["verdict"] = verdict
    print(json.dumps(res, indent=2))
    with open(os.path.join(os.path.dirname(__file__), "results.json"),
              "w") as f:
        json.dump(res, f, indent=2)
    assert verdict == "SUPPORTED", verdict


if __name__ == "__main__":
    main()
