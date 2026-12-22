#!/usr/bin/env python3
"""CPU test: plan-locked guard (arXiv:2612.31884)."""
import dataclasses
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.plan_guard import (  # noqa: E402
    Dashboard, LockedPlan, _obf_constant, guard_decision,
    naive_decision, obf_boundary, segment_mix_pvalue, srm_pvalue,
    stratified_effect, two_prop_z)

PLAN = LockedPlan()


def dash(day, prim, sec=None):
    return Dashboard(day=day, primary=prim, secondary=sec or {})


def main():
    # Plan is locked: mutation raises, fingerprint stable.
    try:
        PLAN.alpha = 0.5
        raise AssertionError("plan mutation allowed")
    except dataclasses.FrozenInstanceError:
        pass
    assert PLAN.fingerprint() == LockedPlan().fingerprint()
    assert PLAN.fingerprint() != LockedPlan(alpha=0.01).fingerprint()

    # OBF constant calibrated above z_{a/2}; boundary decreasing in day.
    c = _obf_constant(0.05, 14)
    assert 2.0 < c < 2.2, c
    bounds = [obf_boundary(PLAN, d) for d in range(1, 15)]
    assert all(bounds[i] > bounds[i + 1] for i in range(13))
    assert abs(bounds[-1] - c) < 1e-9

    # SRM: balanced ok, 62/38 at n=14000 blocks.
    assert srm_pvalue(7000, 7000, 0.5) > 0.9
    assert srm_pvalue(8680, 5320, 0.5) < 0.001

    # Segment mix + stratified effect sign under Simpson construction:
    # within each segment treatment is worse, pooled looks better.
    prim = {"A": (1050, 7000, 400, 2500), "B": (75, 2500, 300, 7000)}
    # A: 15.0% vs 16.0%; B: 3.0% vs 4.29% -> stratified negative
    assert segment_mix_pvalue({"A": (7000, 2500), "B": (2500, 7000)}) < 0.001
    eff, z = stratified_effect(prim)
    assert eff < 0 and z < 0, (eff, z)
    pooled_z, pooled_eff = two_prop_z(1125, 9500, 700, 9500)
    assert pooled_eff > 0 and pooled_z > 1.96  # naive would ship
    ship, why = guard_decision(PLAN, dash(14, prim))
    assert not ship, why
    ship, _ = naive_decision(PLAN, dash(14, prim))
    assert ship

    # Secondary-only significance: naive ships, guard holds.
    prim_null = {"A": (560, 3500, 560, 3500), "B": (140, 3500, 140, 3500)}
    sec_hot = {"A": (800, 3500, 700, 3500), "B": (800, 3500, 700, 3500)}
    assert naive_decision(PLAN, dash(14, prim_null, sec_hot))[0]
    assert not guard_decision(PLAN, dash(14, prim_null, sec_hot))[0]

    # Early peek: z=2.5 on day 2 ships naive, guard boundary holds;
    # same z at final day ships guard.
    # construct counts with pooled z approx 2.5 at day-2 scale
    prim_early = {"A": (95, 500, 80, 500), "B": (30, 500, 20, 500)}
    z, eff = two_prop_z(125, 1000, 100, 1000)
    assert eff > 0
    assert not guard_decision(PLAN, dash(2, prim_early))[0]
    prim_final = {"A": (665, 3500, 560, 3500), "B": (210, 3500, 140, 3500)}
    ship, why = guard_decision(PLAN, dash(14, prim_final))
    assert ship, why

    # SRM trap blocks even with a huge pooled effect.
    prim_srm = {"A": (1400, 8680, 500, 5320), "B": (100, 1000, 60, 1000)}
    ship, why = guard_decision(PLAN, dash(14, prim_srm))
    assert not ship and "srm" in why, why

    print("plan_guard CPU test: all checks passed")


if __name__ == "__main__":
    main()
