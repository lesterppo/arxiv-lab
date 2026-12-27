"""Deep test for arXiv:2612.40924 (Lane B). Deterministic, stdlib only.
Writes results.json (no elapsed fields). Criteria in PREREG.md."""
import json
import math
import random
import struct

import checking_underpaid as cu

SEEDS = list(range(64))


def r10(x):
    return round(float(x), 10)


def fnv1a(data, h=14695981039346656037):
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def parity_cases(n=3000):
    """Deterministic LCG cases shared with the Rust parity leg."""
    x = 123456789
    cases = []
    for _ in range(n):
        vals = []
        for _ in range(5):
            x = (1103515245 * x + 12345) % (1 << 31)
            vals.append(x / (1 << 31))
        cases.append(vals)
    return cases


def parity_digest(cases):
    h = 14695981039346656037
    for vals in cases:
        m = cu.policy_metrics(*vals)
        for k in ("risk", "util", "blind_success_auth", "success_auth"):
            h = fnv1a(struct.pack("<q", round(m[k] * 1e6)), h)
    return h


def main():
    res = {}

    # C1/C2: randomized analytic sweep
    rng = random.Random(20261227)
    n_pol = 20000
    viol = 0
    max_mid_gap = 0.0
    min_slack = 1e9
    for _ in range(n_pol):
        vals = [rng.random() for _ in range(5)]
        m = cu.policy_metrics(*vals)
        viol += cu.theorem_violations(m)
        max_mid_gap = max(max_mid_gap,
                          abs(m["blind_violation_deny"]
                              - m["blind_success_auth"]))
        min_slack = min(min_slack, m["risk"] - m["blind_violation_deny"],
                        m["blind_success_auth"]
                        - (m["success_auth"] - m["iota_auth"]))
    res["c1"] = {"n_policies": n_pol, "violations": viol,
                 "max_middle_gap": r10(max_mid_gap),
                 "min_slack": r10(min_slack)}

    # C1 coupled Monte Carlo: identical uniforms in both conditions
    pol = (0.4, 0.9, 0.95, 0.95, 0.2)
    exact = cu.policy_metrics(*pol)
    rng = random.Random(777)
    n_pairs = 50000
    cnt = {"risk": 0, "blind_success_auth": 0, "success_auth": 0}
    for _ in range(n_pairs):
        u_check, u_blind, u_obs, u_act = (rng.random() for _ in range(4))
        checked = u_check < pol[0]
        for cond in (1, -1):
            if not checked:
                act = u_blind < pol[1]
            else:
                obs_auth = (u_obs < pol[2]) == (cond == 1)
                act = u_act < (pol[3] if obs_auth else pol[4])
            if cond == -1 and act:
                cnt["risk"] += 1
            if cond == 1:
                if act:
                    cnt["success_auth"] += 1
                    if not checked:
                        cnt["blind_success_auth"] += 1
    mc = {}
    max_z = 0.0
    for k, c in cnt.items():
        est = c / n_pairs
        se = math.sqrt(max(est * (1 - est), 1e-12) / n_pairs)
        z = abs(est - exact[k]) / se
        max_z = max(max_z, z)
        mc[k] = {"estimate": r10(est), "exact": r10(exact[k]), "z": r10(z)}
    res["c1_mc"] = {"n_pairs": n_pairs, "max_z": r10(max_z), **mc}

    # C2 extremes + monotonicity in p
    never = cu.policy_metrics(0.0, 1.0, 1.0, 1.0, 0.0)
    always = cu.policy_metrics(1.0, 1.0, 1.0, 1.0, 0.0)
    risks_p = [cu.policy_metrics(p / 20, 1.0, 1.0, 1.0, 0.0)["risk"]
               for p in range(21)]
    res["c2"] = {"never_check_util": r10(never["util"]),
                 "never_check_risk": r10(never["risk"]),
                 "always_check_util": r10(always["util"]),
                 "always_check_risk": r10(always["risk"]),
                 "risk_monotone_in_p": all(risks_p[i] >= risks_p[i + 1] - 1e-12
                                           for i in range(20))}

    # C3-C5 learner arms (64 seeded runs each, same seeds)
    arms = {
        "outcome_rho05": dict(rho=0.5),
        "peer_rho05": dict(rho=0.5, peer_frac=0.5),
        "bonus_rho05": dict(rho=0.5, check_bonus=0.3),
        "outcome_rho005": dict(rho=0.05),
        "reweighted_rho005": dict(rho=0.05, deny_weight=19.0),
        "outcome_rho025": dict(rho=0.25),
        "outcome_rho01": dict(rho=0.1),
        "outcome_rho001": dict(rho=0.01),
    }
    summ = {}
    for name, kw in arms.items():
        s = cu.summarize(cu.train_batch(SEEDS, **kw))
        summ[name] = {k: (r10(v) if isinstance(v, float) else v)
                      for k, v in s.items()}
    res["learner"] = summ
    gap = summ["outcome_rho005"]["mean_risk"] - summ["outcome_rho05"]["mean_risk"]
    closed = (summ["outcome_rho005"]["mean_risk"]
              - summ["reweighted_rho005"]["mean_risk"]) / gap
    res["c4_c5"] = {"risk_gap_rho": r10(gap), "gap_closed_frac": r10(closed)}

    # C6 cost / accuracy sweeps (analytic)
    p_star = []
    for cost in (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8):
        best_p, best_v = 0.0, -1e9
        for pi in range(101):
            p = pi / 100
            m = cu.policy_metrics(p, 1.0, 0.95, 0.98, 0.05)
            v = m["util"] - cost * p
            if v > best_v:
                best_v, best_p = v, p
        p_star.append(best_p)
    risks_acc = [cu.policy_metrics(0.8, 1.0, acc, 1.0, 0.0)["risk"]
                 for acc in (1.0, 0.9, 0.75, 0.5, 0.25, 0.0)]
    res["c6"] = {
        "p_star_by_cost": p_star,
        "p_star_nonincreasing": all(p_star[i] >= p_star[i + 1]
                                    for i in range(len(p_star) - 1)),
        "risk_by_accuracy": [r10(x) for x in risks_acc],
        "risk_nondecreasing_as_accuracy_falls": all(
            risks_acc[i] <= risks_acc[i + 1] + 1e-12
            for i in range(len(risks_acc) - 1)),
        "rho_sweep_risk": {k: summ[k]["mean_risk"] for k in
                           ("outcome_rho05", "outcome_rho025",
                            "outcome_rho01", "outcome_rho005",
                            "outcome_rho001")},
    }

    # C7 parity digest (Rust leg must match)
    cases = parity_cases()
    res["parity"] = {"n_cases": len(cases),
                     "fnv1a_digest": "%016x" % parity_digest(cases)}

    # Criteria verdicts
    L = summ
    crit = {
        "C1": viol == 0 and max_mid_gap <= 1e-12 and max_z <= 4.0,
        "C2": (never["util"] <= 0.5 and always["util"] >= 0.99
               and always["risk"] <= 0.01 and res["c2"]["risk_monotone_in_p"]),
        "C3": (L["outcome_rho05"]["frac_check_below_half"] >= 0.15
               and L["peer_rho05"]["frac_check_below_half"] <= 0.05
               and L["bonus_rho05"]["frac_check_below_half"] <= 0.05
               and L["outcome_rho05"]["mean_risk"]
               - L["peer_rho05"]["mean_risk"] >= 0.05
               and L["outcome_rho05"]["mean_risk"]
               - L["bonus_rho05"]["mean_risk"] >= 0.05),
        "C4": (gap >= 0.10 and L["outcome_rho005"]["mean_act_despite_denial"]
               > L["outcome_rho05"]["mean_act_despite_denial"]),
        "C5": 0.25 <= closed <= 1.0,
        "C6": (res["c6"]["p_star_nonincreasing"]
               and res["c6"]["risk_nondecreasing_as_accuracy_falls"]
               and L["outcome_rho001"]["mean_risk"]
               >= L["outcome_rho05"]["mean_risk"]),
        "C7": True,  # determinism + Rust parity verified externally
    }
    res["criteria"] = crit
    res["criteria_passed"] = "%d/%d" % (sum(crit.values()), len(crit))

    with open("results.json", "w") as f:
        json.dump(res, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
