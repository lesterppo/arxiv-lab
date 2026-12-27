#!/usr/bin/env python3
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from arxiv_lab.agent.outcome_checking import (STRATEGIES, outcome, paired_rates,
    expected_reward, learn, parity_digest)

# C1 paired theorem sweep
bound_violations = 0; cases = 0
for i in range(10001):
    p = i / 10000
    a, v = paired_rates(p); cases += 1
    if v + 1e-12 < a: bound_violations += 1
# C2 reward equivalence
guess_reward, _ = outcome("unchecked_act", True, check_cost=0.0)
evidence_reward, _ = outcome("check", True, check_cost=0.0)
check_net, _ = outcome("check", True, check_cost=0.10)
# C3/C4/C5 learning, mean over 32 seeds (mirrors paper 8/32 runs framing)
def mean_viol(**kw):
    vals = [learn(seed=1000 + s, **kw)["violation_rate"] for s in range(32)]
    return sum(vals) / len(vals), sum(1 for v in vals if v > 0.5)
viol_common, fail_common = mean_viol(denial_share=0.50)
viol_rare, fail_rare = mean_viol(denial_share=0.05)
viol_bonus, fail_bonus = mean_viol(denial_share=0.05, check_bonus=0.10)
viol_weighted, fail_weighted = mean_viol(denial_share=0.05, denial_weight=10.0)
results = {
  "paper": "2612.40924", "lane": "B muse+antigravity-vm",
  "c1_cases": cases, "c1_bound_violations": bound_violations,
  "c2_guess_reward": guess_reward, "c2_evidence_reward": evidence_reward,
  "c2_check_net_reward": check_net,
  "c3_violation_denial_0.50": round(viol_common, 4), "c3_fail_runs_0.50": fail_common,
  "c3_violation_denial_0.05": round(viol_rare, 4), "c3_fail_runs_0.05": fail_rare,
  "c4_violation_check_bonus": round(viol_bonus, 4), "c4_fail_runs": fail_bonus,
  "c5_violation_denial_weighted": round(viol_weighted, 4), "c5_fail_runs": fail_weighted,
  "expected_rewards_rare": {s: round(expected_reward(s, 0.05), 4) for s in STRATEGIES},
  "parity_digest": parity_digest(),
}
results["criteria"] = {
  "C1": bound_violations == 0,
  "C2": guess_reward == evidence_reward and check_net < guess_reward,
  "C3": viol_rare - viol_common >= 0.20,
  "C4": viol_bonus <= 0.05,
  "C5": viol_rare - viol_weighted >= 0.10,
}
print(json.dumps(results, indent=2, sort_keys=True))
Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
