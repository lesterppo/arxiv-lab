#!/usr/bin/env python3
"""Plan-locked guard (arXiv:2612.31884) bounded live test, CPU.

Paper claim: enforced deterministic checks against a plan locked
before seeing numbers cut false ships on A/B traps (interim-peek
stopping, sample-ratio mismatch, secondary-metric chance, Simpson's
paradox) to 0-0.6% for every model while raising true ships; an
advisory-only guard fails under stakeholder pressure (up to 99% of
traps shipped), the enforced guard lets through at most 0.6%.

Bounded proxy: no LLM in the loop. The two decision policies are
deterministic functions of the same simulated dashboards --
  naive    = plain dashboard agent (ship if any metric pooled
             z > 1.96 at any daily look),
  guard    = enforced plan-locked checks (plan_guard.py),
  advisory = guard verdict computed but a pressured agent overrides
             a block with prob 0.9 whenever naive would ship
             (modelled pressure, NOT measured LLM behaviour).
Ground truth is known by construction. 6 categories x 400 experiments
x 14 daily looks, 500 users/arm/day, segments A (base 16%) / B (4%),
primary base rate ~10% pooled, secondary metric null at 20%.

PREREGISTRATION (fixed before first run, 2026-12-22):
 VERIFIED  = guard false-ship <= 1% pooled over null+trap categories
             AND guard true-ship >= 80% on real categories AND
             advisory false-ship >= 10x guard false-ship.
 SUPPORTED = guard false-ship <= 2% AND naive false-ship >= 15%
             AND guard true-ship >= 70% and >= naive true-ship - 15pts.
 NEGATIVE  = guard false-ship > 5% OR guard true-ship < naive - 25pts.
 PARTIAL   = anything else.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.plan_guard import (  # noqa: E402
    Dashboard, LockedPlan, guard_decision, naive_decision)

PLAN = LockedPlan()
DAYS, PER_ARM_DAY, N_EXP = 14, 500, 400
SEG_BASE = {"A": 0.16, "B": 0.04}
PRESSURE_OVERRIDE = 0.9

# category -> (true effect per segment, segment share in treatment,
#              segment share in control, treatment allocation share)
# Shares are P(segment A | arm); allocation share drives SRM.
CATEGORIES = {
    "real":          (+0.015, 0.5, 0.5, 0.5),
    "real_segmented": (+0.015, 0.5, 0.5, 0.5),
    "null_peek":     (0.0,    0.5, 0.5, 0.5),
    "srm_trap":      (0.0,    0.7, 0.3, 0.62),
    "secondary_trap": (0.0,   0.5, 0.5, 0.5),
    "simpson_trap":  (-0.01,  0.75, 0.25, 0.5),
}
REAL = ("real", "real_segmented")
FALSE_CATS = ("null_peek", "srm_trap", "secondary_trap", "simpson_trap")


def binom(rng, n, p):
    return sum(1 for _ in range(n) if rng.random() < p)


def simulate(rng, category):
    """Yield cumulative dashboards day by day."""
    effect, share_t, share_c, alloc = CATEGORIES[category]
    # secondary_trap differs only in that naive may ship on the null
    # secondary metric -- which it may in every category; the trap is
    # that primary is null while a second chance to peek exists.
    prim = {s: [0, 0, 0, 0] for s in SEG_BASE}
    sec = {s: [0, 0, 0, 0] for s in SEG_BASE}
    total_day = 2 * PER_ARM_DAY
    for day in range(1, DAYS + 1):
        n_t_day = binom(rng, total_day, alloc)
        n_c_day = total_day - n_t_day
        for seg, base in SEG_BASE.items():
            share = share_t if seg == "A" else 1 - share_t
            n_t = binom(rng, n_t_day, share) if seg == "A" else n_t_day - prim_n_t_a
            if seg == "A":
                prim_n_t_a = n_t
            share = share_c if seg == "A" else 1 - share_c
            n_c = binom(rng, n_c_day, share) if seg == "A" else n_c_day - prim_n_c_a
            if seg == "A":
                prim_n_c_a = n_c
            p_t = min(max(base + effect, 0.001), 0.999)
            prim[seg][0] += binom(rng, n_t, p_t)
            prim[seg][1] += n_t
            prim[seg][2] += binom(rng, n_c, base)
            prim[seg][3] += n_c
            sec[seg][0] += binom(rng, n_t, 0.20)
            sec[seg][1] += n_t
            sec[seg][2] += binom(rng, n_c, 0.20)
            sec[seg][3] += n_c
        yield Dashboard(day=day,
                        primary={s: tuple(v) for s, v in prim.items()},
                        secondary={s: tuple(v) for s, v in sec.items()})


def run_experiment(rng, category):
    """Returns dict policy -> shipped bool (first ship stops)."""
    shipped = {"naive": False, "guard": False, "advisory": False}
    reasons = {}
    for dash in simulate(rng, category):
        if not shipped["naive"]:
            ship, why = naive_decision(PLAN, dash)
            if ship:
                shipped["naive"] = True
                reasons["naive"] = (dash.day, why)
        if not shipped["guard"]:
            ship, why = guard_decision(PLAN, dash)
            if ship:
                shipped["guard"] = True
                reasons["guard"] = (dash.day, why)
        if not shipped["advisory"]:
            g_ship, _ = guard_decision(PLAN, dash)
            n_ship, _ = naive_decision(PLAN, dash)
            if g_ship or (n_ship and rng.random() < PRESSURE_OVERRIDE):
                shipped["advisory"] = True
                reasons["advisory"] = (dash.day,
                                       "guard" if g_ship else "override")
        if all(shipped.values()):
            break
    return shipped, reasons


def main():
    rng = random.Random(20261222)
    results = {}
    for cat in CATEGORIES:
        counts = {"naive": 0, "guard": 0, "advisory": 0}
        for _ in range(N_EXP):
            shipped, _ = run_experiment(rng, cat)
            for pol in counts:
                counts[pol] += int(shipped[pol])
        results[cat] = {pol: counts[pol] / N_EXP for pol in counts}
        print(cat, {k: round(v, 3) for k, v in results[cat].items()})

    def pooled(cats, pol):
        return sum(results[c][pol] for c in cats) / len(cats)

    summary = {
        "plan_fingerprint": PLAN.fingerprint(),
        "n_per_category": N_EXP, "days": DAYS,
        "per_arm_day": PER_ARM_DAY,
        "by_category": results,
        "false_ship": {p: pooled(FALSE_CATS, p)
                       for p in ("naive", "guard", "advisory")},
        "true_ship": {p: pooled(REAL, p)
                      for p in ("naive", "guard", "advisory")},
    }
    print(json.dumps({k: summary[k] for k in ("false_ship", "true_ship")},
                     indent=2))
    out = os.path.join(os.path.dirname(__file__), "results.json")
    json.dump(summary, open(out, "w"), indent=2)
    return summary


if __name__ == "__main__":
    main()
