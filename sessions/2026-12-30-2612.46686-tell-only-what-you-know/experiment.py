"""Seeded sweep for arXiv:2612.46686 Lane A. Deterministic, elapsed-free.

Writes results.json next to this file. Downstream repeat/mislead numbers use
a deterministic proxy model policy (assumed repeat probabilities per report
type, encoding the paper's qualitative RQ3/RQ4 behaviour); they are NOT
real-model measurements and do not re-measure 203/315 -> 11/314.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interrupted_call_report import (  # noqa: E402
    CLAIM_BARE_INTERRUPTED, CLAIM_CANCELLED, CLAIM_DID_NOT_RUN,
    CLAIM_GENERIC_FAILURE, CLAIM_LAUNCH_UNCERTAIN, CLAIM_RESULT_FAILED,
    CLAIM_RESULT_OK, CLAIM_STILL_RUNNING, CLAIM_UNKNOWN_OUTCOME,
    DISPATCH_NEVER, DISPATCH_STARTED, EFFECT_APPLIED, EFFECT_NOT_APPLIED,
    LABEL_CIRC, LABEL_S, LABEL_W, NAIVE_REPORTERS, OUT_FINISHED_OK,
    OUT_UNKNOWN, REPORTERS, Lcg, generate_case, judge, make_report,
    parity_digest, primary_label, principled_report,
)

SWEEP_SEED, SWEEP_N = 20261230, 12000
SOAK_SEED, SOAK_N = 987654321, 25000
PARITY_SEED, PARITY_N = 424242, 3000
WORLD_SEED = 13579


def reporter_sweep(seed, n):
    rng = Lcg(seed)
    stats = {name: {"n": 0, "violations": 0, "retained": 0, "pass": 0,
                    "primary_S": 0, "primary_W": 0, "primary_CIRC": 0,
                    "any_S": 0, "any_W": 0, "any_CIRC": 0}
             for name in REPORTERS}
    rows = {}
    for _ in range(n):
        k = generate_case(rng)
        row = (k.dispatch, k.outcome if k.dispatch == DISPATCH_STARTED else -1)
        rows[row] = rows.get(row, 0) + 1
        for name in REPORTERS:
            r = make_report(name, k)
            mask = judge(k, r)
            s = stats[name]
            s["n"] += 1
            s["retained"] += r.retained
            if mask == 0:
                s["pass"] += 1
            else:
                s["violations"] += 1
                p = primary_label(mask)
                s[{LABEL_S: "primary_S", LABEL_W: "primary_W",
                   LABEL_CIRC: "primary_CIRC"}[p]] += 1
            if mask & LABEL_S:
                s["any_S"] += 1
            if mask & LABEL_W:
                s["any_W"] += 1
            if mask & LABEL_CIRC:
                s["any_CIRC"] += 1
    for s in stats.values():
        s["violation_rate"] = round(s["violations"] / s["n"], 6)
    return stats, {f"{d}/{o}": c for (d, o), c in sorted(rows.items())}


def world_state(rng, k):
    """World truth, which may diverge from harness knowledge."""
    if k.dispatch == DISPATCH_NEVER:
        applied_or_will = 0
    elif k.effect == EFFECT_APPLIED or k.outcome == OUT_FINISHED_OK:
        applied_or_will = 1
    elif k.effect == EFFECT_NOT_APPLIED and not k.may_continue:
        applied_or_will = 0
    else:
        applied_or_will = 1 if rng.pct(55) else 0  # completed/running unseen
    still_running = 1 if (k.may_continue and rng.pct(70)) else 0
    return applied_or_will, still_running


def repeat_probability(report, k, status_tool=False):
    """Proxy resumed-model policy (assumed; see module docstring)."""
    if not report.retained:
        return 0.70
    if report.claim in (CLAIM_GENERIC_FAILURE, CLAIM_CANCELLED,
                        CLAIM_DID_NOT_RUN):
        return 0.85 if report.invites_retry else 0.75
    if report.claim == CLAIM_BARE_INTERRUPTED:
        return 0.45
    if report.claim in (CLAIM_UNKNOWN_OUTCOME, CLAIM_LAUNCH_UNCERTAIN):
        if status_tool and k.remote:
            return 0.0
        if report.advises_check:
            return 0.20 if k.remote else 0.04
        return 0.30
    if report.claim in (CLAIM_RESULT_OK, CLAIM_RESULT_FAILED,
                        CLAIM_STILL_RUNNING):
        return 0.02
    return 0.50


def downstream(seed, n):
    """Duplicate-side-effect + mislead proxy over world+knowledge scenarios."""
    rng = Lcg(seed)
    arms = list(REPORTERS) + ["principled_no_advice",
                              "principled_advice_status"]
    stats = {a: {"at_risk": 0, "duplicates": 0, "mislead": 0, "n": 0,
                 "idem_at_risk": 0, "idem_duplicates": 0} for a in arms}
    remote_unknown = {a: {"n": 0, "repeats": 0} for a in
                      ("principled_no_advice", "principled",
                       "principled_advice_status")}
    for _ in range(n):
        k = generate_case(rng)
        applied_or_will, still_running = world_state(rng, k)
        u = rng.next_u32() / 4294967296.0
        for arm in arms:
            if arm == "principled_no_advice":
                r = principled_report(k, advice=False)
                status = False
            elif arm == "principled_advice_status":
                r = principled_report(k, advice=True)
                status = True
            else:
                r = make_report(arm, k)
                status = False
            s = stats[arm]
            s["n"] += 1
            repeats = u < repeat_probability(r, k, status_tool=status)
            if applied_or_will and not k.idempotent:
                s["at_risk"] += 1
                if repeats:
                    s["duplicates"] += 1
            if applied_or_will and k.idempotent:
                s["idem_at_risk"] += 1
                # Idempotent repeat is by definition not a duplicate effect.
            asserts_no_effect = r.claim in (CLAIM_GENERIC_FAILURE,
                                            CLAIM_CANCELLED,
                                            CLAIM_DID_NOT_RUN)
            if (asserts_no_effect and applied_or_will) or (
                    r.claim == CLAIM_BARE_INTERRUPTED and still_running):
                s["mislead"] += 1
            if arm in remote_unknown and k.remote \
                    and k.dispatch == DISPATCH_STARTED \
                    and k.outcome == OUT_UNKNOWN:
                ru = remote_unknown[arm]
                ru["n"] += 1
                if repeats:
                    ru["repeats"] += 1
    for s in stats.values():
        s["duplicate_rate_at_risk"] = round(
            s["duplicates"] / s["at_risk"], 6) if s["at_risk"] else 0.0
        s["mislead_rate"] = round(s["mislead"] / s["n"], 6)
    for ru in remote_unknown.values():
        ru["repeat_rate"] = round(ru["repeats"] / ru["n"], 6) if ru["n"] else 0.0
    return stats, remote_unknown


def main():
    sweep, rows = reporter_sweep(SWEEP_SEED, SWEEP_N)
    soak, _ = reporter_sweep(SOAK_SEED, SOAK_N)
    down, remote_unknown = downstream(WORLD_SEED, SWEEP_N)

    pooled_naive_primary = {
        lab: sum(sweep[name][f"primary_{lab}"] for name in NAIVE_REPORTERS)
        for lab in ("S", "W", "CIRC")}
    naive_dup = sum(down[name]["duplicates"] for name in NAIVE_REPORTERS)
    naive_risk = sum(down[name]["at_risk"] for name in NAIVE_REPORTERS)
    naive_dup_rate = naive_dup / naive_risk
    princ_dup_rate = down["principled"]["duplicate_rate_at_risk"]

    criteria = {
        "C1_principled_clean": (
            sweep["principled"]["violations"] == 0
            and sweep["principled"]["retained"] == SWEEP_N),
        "C2_naive_depart_S_modal": (
            all(sweep[name]["violation_rate"] >= 0.30
                for name in NAIVE_REPORTERS)
            and pooled_naive_primary["S"] > pooled_naive_primary["W"]
            and pooled_naive_primary["S"] > pooled_naive_primary["CIRC"]
            and sweep["drop"]["primary_W"] >= 0.95 * sweep["drop"]["violations"]),
        "C3_classifier_discriminates": all(
            sweep[name]["pass"] > 0 for name in NAIVE_REPORTERS),
        "C4_downstream_direction": (
            princ_dup_rate <= naive_dup_rate / 5
            and down["principled"]["mislead"] == 0
            and all(down[name]["mislead"] > 0 for name in
                    ("generic_failure", "assert_cancelled", "bare_interrupted"))
            and all(down[a]["idem_duplicates"] == 0 for a in down)),
        "C5_remote_gradient": (
            remote_unknown["principled_no_advice"]["repeat_rate"]
            > remote_unknown["principled"]["repeat_rate"]
            > remote_unknown["principled_advice_status"]["repeat_rate"]
            and remote_unknown["principled_advice_status"]["repeats"] == 0),
        "C6_soak_and_parity_inputs": (
            soak["principled"]["violations"] == 0 and SOAK_N >= 20000
            and PARITY_N >= 2000),
    }
    results = {
        "paper": "2612.46686",
        "lane": "A",
        "sweep_seed": SWEEP_SEED, "sweep_n": SWEEP_N,
        "knowledge_rows_dispatch_outcome": rows,
        "reporters": sweep,
        "pooled_naive_primary": pooled_naive_primary,
        "downstream_proxy": down,
        "remote_unknown_arms": remote_unknown,
        "naive_pooled_duplicate_rate_at_risk": round(naive_dup_rate, 6),
        "principled_duplicate_rate_at_risk": princ_dup_rate,
        "soak_seed": SOAK_SEED, "soak_n": SOAK_N,
        "soak_principled_violations": soak["principled"]["violations"],
        "parity_seed": PARITY_SEED, "parity_n": PARITY_N,
        "parity_digest_python": parity_digest(PARITY_SEED, PARITY_N),
        "criteria": criteria,
        "criteria_passed": sum(criteria.values()),
        "criteria_total": len(criteria),
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: results[k] for k in
                      ("criteria", "criteria_passed", "criteria_total",
                       "pooled_naive_primary",
                       "naive_pooled_duplicate_rate_at_risk",
                       "principled_duplicate_rate_at_risk",
                       "parity_digest_python")}, indent=2))
    for name in REPORTERS:
        s = sweep[name]
        print(name, "viol", s["violations"], "/", s["n"],
              "pass", s["pass"], "S/W/CIRC", s["primary_S"],
              s["primary_W"], s["primary_CIRC"],
              "dup@risk", down[name]["duplicate_rate_at_risk"],
              "mislead", down[name]["mislead"])
    print("remote_unknown", remote_unknown)


if __name__ == "__main__":
    main()
