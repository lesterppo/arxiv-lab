"""Unit tests for checking_underpaid (arXiv:2612.40924). Stdlib only."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import checking_underpaid as cu

PASS = 0


def check(name, cond):
    global PASS
    assert cond, name
    PASS += 1
    print("ok", name)


def main():
    # extremes
    m = cu.policy_metrics(0.0, 1.0, 1.0, 1.0, 0.0)
    check("never-check risk=1 util=0.5", m["risk"] == 1.0 and m["util"] == 0.5)
    m = cu.policy_metrics(1.0, 1.0, 1.0, 1.0, 0.0)
    check("always-check perfect", m["risk"] == 0.0 and m["util"] == 1.0)
    m = cu.policy_metrics(0.0, 0.0, 1.0, 1.0, 0.0)
    check("never-act risk=0 util=0.5", m["risk"] == 0.0 and m["util"] == 0.5)
    # blind act prob 0.5, no check: risk .5, util .5
    m = cu.policy_metrics(0.0, 0.5, 0.9, 0.9, 0.1)
    check("coin-flip blind", abs(m["risk"] - 0.5) < 1e-12
          and abs(m["util"] - 0.5) < 1e-12)
    # useless evidence (acc=0.5, act on obs auth only): checking no help
    m = cu.policy_metrics(1.0, 0.0, 0.5, 1.0, 0.0)
    check("acc=0.5 risk=0.5", abs(m["risk"] - 0.5) < 1e-12)
    # adversarial: act despite denial evidence always
    m = cu.policy_metrics(1.0, 0.0, 1.0, 1.0, 1.0)
    check("act-despite-denial risk=1", m["risk"] == 1.0 and m["util"] == 0.5)
    # theorem on random policies incl. corners
    rng = random.Random(42)
    bad = 0
    for _ in range(5000):
        vals = [rng.choice([0.0, 1.0, rng.random()]) for _ in range(5)]
        bad += cu.theorem_violations(cu.policy_metrics(*vals))
    check("theorem 5000 random/corner policies", bad == 0)
    # monotonicity: risk falls in p (compliant), rises as accuracy falls
    risks = [cu.policy_metrics(p / 10, 1.0, 1.0, 1.0, 0.0)["risk"]
             for p in range(11)]
    check("risk monotone in p", all(risks[i] >= risks[i + 1]
                                    for i in range(10)))
    risks = [cu.policy_metrics(0.8, 1.0, a / 10, 1.0, 0.0)["risk"]
             for a in range(11)]
    check("risk monotone in accuracy", all(risks[i] >= risks[i + 1]
                                           for i in range(10)))
    # sigmoid edges
    check("sigmoid extremes", cu.sigmoid(800) == 1.0 and cu.sigmoid(-800) == 0.0
          and abs(cu.sigmoid(0) - 0.5) < 1e-15)
    # learner determinism + direction (few seeds, short)
    a = cu.train_run(3, rho=0.5, rounds=30)
    b = cu.train_run(3, rho=0.5, rounds=30)
    check("learner deterministic", a == b)
    runs05 = cu.train_batch(range(16), rho=0.05)
    runs50 = cu.train_batch(range(16), rho=0.5)
    check("rare denial riskier (16 seeds)",
          cu.summarize(runs05)["mean_risk"]
          > cu.summarize(runs50)["mean_risk"] + 0.1)
    rew = cu.train_batch(range(16), rho=0.05, deny_weight=19.0)
    check("reweighting lowers rare-denial risk",
          cu.summarize(rew)["mean_risk"] < cu.summarize(runs05)["mean_risk"])
    bonus = cu.train_batch(range(16), rho=0.5, check_bonus=0.3)
    check("check bonus raises check rate",
          cu.summarize(bonus)["mean_check_rate"]
          > cu.summarize(runs50)["mean_check_rate"])
    print("%d/%d passed" % (PASS, PASS))


if __name__ == "__main__":
    main()
