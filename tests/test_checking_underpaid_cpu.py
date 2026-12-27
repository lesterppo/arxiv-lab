#!/usr/bin/env python3
"""CPU test: outcome RL underpays checking (arXiv:2612.40924).

Theorem 1 bound Risk >= Pr(S,blind|auth) >= E[S|auth]-iota_auth and
Util <= 0.5*(1+min iota); rare denials starve withholding learning and
inverse-frequency reweighting partially reverses it.
Session: sessions/2026-12-27-2612.40924-checking-underpaid/ (SUPPORTED).
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from arxiv_lab.agent.checking_underpaid import (policy_metrics, summarize,
                                                theorem_violations,
                                                train_batch)

PASS = 0


def check(name, cond):
    global PASS
    assert cond, name
    PASS += 1
    print("ok", name)


def main():
    m = policy_metrics(0.0, 1.0, 1.0, 1.0, 0.0)
    check("never-check risk=1 util=0.5", m["risk"] == 1.0 and m["util"] == 0.5)
    m = policy_metrics(1.0, 1.0, 1.0, 1.0, 0.0)
    check("always-check perfect", m["risk"] == 0.0 and m["util"] == 1.0)
    rng = random.Random(42)
    bad = sum(theorem_violations(policy_metrics(
        *[rng.choice([0.0, 1.0, rng.random()]) for _ in range(5)]))
        for _ in range(5000))
    check("theorem 5000 random/corner policies", bad == 0)
    runs05 = summarize(train_batch(range(16), rho=0.05))
    runs50 = summarize(train_batch(range(16), rho=0.5))
    check("rare denial riskier", runs05["mean_risk"] > runs50["mean_risk"] + 0.1)
    rew = summarize(train_batch(range(16), rho=0.05, deny_weight=19.0))
    check("reweighting lowers rare-denial risk",
          rew["mean_risk"] < runs05["mean_risk"])
    bonus = summarize(train_batch(range(16), rho=0.5, check_bonus=0.3))
    check("check bonus raises check rate",
          bonus["mean_check_rate"] > runs50["mean_check_rate"])
    print("%d/%d passed" % (PASS, PASS))


if __name__ == "__main__":
    main()
