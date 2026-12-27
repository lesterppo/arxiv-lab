#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arxiv_lab.agent.outcome_checking import *

def main():
    n = 0
    def check(cond, msg):
        nonlocal n; assert cond, msg; n += 1
    for i in range(101):
        a, v = paired_rates(i / 100); check(v >= a, "bound")
    check(outcome("unchecked_act", True)[0] == 1.0, "guess reward")
    check(outcome("unchecked_act", False)[1] is True, "violation")
    check(outcome("check", False)[1] is False, "check compliant")
    check(outcome("unchecked_withhold", False)[0] == 1.0, "withhold denied")
    check(expected_reward("unchecked_act", 0.05) > expected_reward("check", 0.05), "rare denial incentive")
    check(expected_reward("check", 0.50) > expected_reward("unchecked_act", 0.50), "common denial incentive")
    r = learn(0.05, seed=7); check(0 <= r["violation_rate"] <= 1, "learn range")
    check(abs(sum(r["probs"]) - 1) < 1e-9, "probs sum")
    check(len(parity_digest()) == 16, "digest")
    print(f"OK {n} checks")
if __name__ == "__main__":
    main()
