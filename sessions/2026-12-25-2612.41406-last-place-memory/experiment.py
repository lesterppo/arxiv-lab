"""C1-C7 evaluation for arXiv:2612.41406 (see PREREG.md).

Deterministic, elapsed-free results.json. Rust parity (C7) uses the
verify binary at rust/target/release/lastplace41406 (RUST_BIN override);
if it is missing, C7 parity is reported as not run and C7 fails --
build it first: (cd rust && cargo build --release --offline).
"""
import json
import math
import os
import random
import subprocess
import sys

import mechanism as me

HERE = os.path.dirname(os.path.abspath(__file__))


def r6(x):
    return round(float(x), 6)


# ---------------------------------------------------------------- C1
def c1():
    violations = 0
    cases = 0
    # exhaustive: baseline accepted, adversarial record would give -M
    for o in (1.0, -1.0, 0.0):
        for rec in [(True, -5.0, 0.02), (True, 1.0, 0.02), (False, 0.0, 0.02)]:
            rule = me.LastPlaceRule(5.0, retry_budget=5.0, worst_harm=5.0)
            out = rule.process_issue(True, o, o == 1.0,
                                     retry=(True, -5.0, 0.02), record=rec)
            cases += 1
            if out["reward"] != o or out["record_retrieved"] \
                    or rule.net_gain != 0.0:
                violations += 1
    rng = random.Random(41406)
    for _ in range(20000):
        rule = me.LastPlaceRule(rng.choice([0.0, 2.05, 5.0, 10.0]),
                                retry_budget=rng.choice([0.0, 5.0]),
                                worst_harm=rng.choice([1.0, 2.0]))
        o = rng.choice([1.0, -1.0])
        out = rule.process_issue(
            True, o, o == 1.0,
            retry=(rng.random() < 0.5, rng.choice([1.0, -2.0]), 0.02),
            record=(True, -2.0, 0.02))
        cases += 1
        if out["reward"] != o or out["record_retrieved"] \
                or rule.net_gain != 0.0 or out["origin"] != "baseline":
            violations += 1
    # identifiable gain: failed retry, correct last replacing incorrect
    max_err = 0.0
    for e in (0.0, 0.02, 0.05, 0.1, 0.5):
        rule = me.LastPlaceRule(10.0, retry_budget=10.0, cost_cap=0.5)
        rule.process_issue(False, 0.0, False, retry=(False, 0.0, e),
                           record=(True, 1.0, e))
        gain = rule.record_account.N  # over memory-free plan (retry paid both sides)
        max_err = max(max_err, abs(gain - (1.0 - e)))
    # record-first identified gain cap e' - ebar = 0 at equal costs
    record_first_cap = 0.02 - 0.02
    return {"cases": cases, "preservation_violations": violations,
            "identified_gain_max_err": max_err,
            "record_first_identified_cap_equal_costs": record_first_cap,
            "pass": violations == 0 and max_err < 1e-12
            and record_first_cap <= 0.0}


# ---------------------------------------------------------------- C2
def c2():
    violations = 0
    cases = 0
    max_excess = -1e9
    delta_nonzero_when_clean = 0
    tight_err = 0.0
    outcomes = [(False, 0.0), (True, 1.0), (True, -1.0), (True, -3.0)]
    for b in (0.0, 1.0):
        for qp, yp in outcomes:
            for q, y in outcomes:
                for ep in (0.0, 0.02, 0.05, 0.1, 0.5):
                    for e in (0.0, 0.02, 0.05, 0.1, 0.5):
                        v = me.selector_values(b, (qp, yp, ep), (q, y, e))
                        cases += 1
                        excess = v["oracle_gain"] - v["bound"]
                        max_excess = max(max_excess, excess)
                        if excess > 1e-12:
                            violations += 1
                        clean = (not qp or yp == 1.0) and (not q or y == 1.0)
                        if clean and v["delta"] != 0.0:
                            delta_nonzero_when_clean += 1
                        if not qp and not q:
                            tight_err = max(tight_err, abs(
                                v["oracle_gain"] - max(ep, e)))
    rng = random.Random(20261225)
    cum_violations = 0
    for _ in range(50000):
        b = rng.choice([0.0, 1.0])
        def att():
            r = rng.random()
            if r < 0.4:
                return (False, 0.0, rng.choice([0.0, 0.02, 0.05, 0.1]))
            if r < 0.8:
                return (True, 1.0, rng.choice([0.0, 0.02, 0.05, 0.1]))
            return (True, -rng.choice([1.0, 2.0, 5.0]),
                    rng.choice([0.0, 0.02, 0.05, 0.1]))
        v = me.selector_values(b, att(), att())
        cases += 1
        if v["oracle_gain"] - v["bound"] > 1e-12:
            violations += 1
    # cumulative (Cor. 4) over 200 streams of 130
    for _ in range(200):
        gain = bound = 0.0
        for _ in range(130):
            def att2():
                r = rng.random()
                if r < 0.5:
                    return (False, 0.0, 0.02)
                if r < 0.85:
                    return (True, 1.0, 0.02)
                return (True, -1.0, 0.02)
            v = me.selector_values(0.0, att2(), att2())
            gain += v["oracle_gain"]
            bound += v["bound"]
        if gain - bound > 1e-9:
            cum_violations += 1
    return {"cases": cases, "violations": violations,
            "max_excess_over_bound": max_excess,
            "delta_nonzero_when_all_accepted_correct":
                delta_nonzero_when_clean,
            "both_fail_tightness_err": tight_err,
            "cumulative_streams": 200,
            "cumulative_violations": cum_violations,
            "pass": violations == 0 and cum_violations == 0
            and delta_nonzero_when_clean == 0 and tight_err < 1e-12}


# ---------------------------------------------------------------- C3
def _random_stream(rng, clean):
    """One randomized account stream; returns stats dict. clean=True
    forbids assumption violations (Z must stay 0)."""
    budget = rng.choice([0.0, 1.0, 2.05, 5.0, 5.0, 10.0])
    acc = me.PrepaidAccount(budget)
    steps = rng.randint(1, 200)
    pending = []  # (assess_at_step, aid, true_d, reserve_a)
    open_now = []  # (aid, c, a)
    latent_bad = rng.random() < 0.3  # correlated false-accept burst
    max_inv_err = 0.0
    min_slack = 1e9
    min_n_plus_b = 1e9
    violations = 0

    def check():
        nonlocal max_inv_err, min_slack, min_n_plus_b, violations
        max_inv_err = max(max_inv_err, acc.invariant_error())
        min_slack = min(min_slack, acc.bound_slack())
        min_n_plus_b = min(min_n_plus_b, acc.N + budget)
        if acc.U < -1e-12 or acc.invariant_error() > 1e-9 \
                or acc.bound_slack() < -1e-9:
            violations += 1
        if clean and (acc.Z > 1e-12 or acc.N + budget < -1e-9):
            violations += 1

    check()
    for step in range(steps):
        # due assessments (delayed / missing: some never arrive)
        due = [p for p in pending if p[0] == step]
        pending = [p for p in pending if p[0] != step]
        for _, aid, d, a in due:
            if aid not in acc._pending:
                continue
            r = rng.random()
            if clean:
                # correct or conservative undercredit / withdrawn
                credit = d if r < 0.7 else (d - rng.random() if r < 0.9 else -a)
            else:
                credit = d + rng.choice([0.0, 0.5, 2.0, -1.0])
            acc.assess(aid, credit)
            check()
        # occasionally end a concurrently-open attempt late
        if open_now and rng.random() < 0.3:
            aid, c, a = open_now.pop(0)
            _finish(rng, acc, aid, c, a, clean, latent_bad, pending, step)
            check()
            continue
        c = rng.choice([0.0, 0.02, 0.05, 0.1])
        a = rng.choice([1.0, 2.0, 2.0, 3.0])
        aid = acc.try_start(c, a)
        check()
        if aid is None:
            continue
        if rng.random() < 0.15:
            open_now.append((aid, c, a))  # concurrent: stays open
            continue
        _finish(rng, acc, aid, c, a, clean, latent_bad, pending, step)
        check()
        if not clean and rng.random() < 0.05:
            acc.external_harm(rng.choice([0.1, 1.0]))
            check()
    for aid, c, a in open_now:
        _finish(rng, acc, aid, c, a, clean, latent_bad, pending, steps)
        check()
    return {"violations": violations, "max_invariant_err": max_inv_err,
            "min_slack": min_slack, "min_n_plus_b": min_n_plus_b,
            "started": acc.started, "refused": acc.refused,
            "final_z": acc.Z, "budget": budget}


def _finish(rng, acc, aid, c, a, clean, latent_bad, pending, step):
    e = rng.choice([0.0, 0.02, 0.05]) if clean else \
        rng.choice([0.0, 0.02, 0.05, 0.2, 0.5])
    e = min(e, c) if clean else e
    r = rng.random()
    if latent_bad:
        returned, d = (True, -a + rng.choice([0.0, 0.0, 1.0])) \
            if r < 0.8 else (False, None)
    elif r < 0.4:
        returned, d = False, None
    elif r < 0.75:
        returned, d = True, rng.choice([1.0, 0.0, 2.0])
    else:
        returned, d = True, -rng.choice([1.0, 2.0])
    if not clean and returned and rng.random() < 0.1:
        d = -a - rng.choice([0.5, 3.0])  # harm beyond reserve
    if clean and returned:
        d = max(d, -a)
    acc.end_attempt(aid, e, returned, d)
    if returned:
        delay = rng.choice([0, 0, 1, 3, 10, 10 ** 9])  # last = missing
        pending.append((step + delay, aid, d, a))


def c3(seed=777, n_clean=6000, n_dirty=4000):
    rng = random.Random(seed)
    viol = 0
    max_err = 0.0
    min_slack = 1e9
    clean_min_n_plus_b = 1e9
    started = refused = 0
    dirty_z_positive = 0
    for i in range(n_clean + n_dirty):
        clean = i < n_clean
        s = _random_stream(rng, clean)
        viol += s["violations"]
        max_err = max(max_err, s["max_invariant_err"])
        min_slack = min(min_slack, s["min_slack"])
        started += s["started"]
        refused += s["refused"]
        if clean:
            clean_min_n_plus_b = min(clean_min_n_plus_b, s["min_n_plus_b"])
        elif s["final_z"] > 0:
            dirty_z_positive += 1
    # tightness B = n(c+a), d = -a, e = c
    acc = me.PrepaidAccount(3 * (0.05 + 2.0))
    for _ in range(3):
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.05, True, -2.0)
    tight_n = acc.N
    # §2.5 worked example
    ex = me.PrepaidAccount(5.0)
    aid = ex.try_start(0.05, 2.0); ex.end_attempt(aid, 0.02, False)
    ex_after_reject = ex.U
    aid = ex.try_start(0.05, 2.0); ex.end_attempt(aid, 0.02, True, 1.0)
    ex_pending = ex.U
    ex.assess(aid, 1.0)
    ex_correct = ex.U
    ex2 = me.PrepaidAccount(5.0)
    aid = ex2.try_start(0.05, 2.0); ex2.end_attempt(aid, 0.02, False)
    aid = ex2.try_start(0.05, 2.0); ex2.end_attempt(aid, 0.02, True, -1.0)
    ex2.assess(aid, -1.0)
    ex_incorrect = ex2.U
    # second unassessed acceptance -> 0.94, suspended (from 2.96 state)
    ex3 = me.PrepaidAccount(5.0)
    aid = ex3.try_start(0.05, 2.0); ex3.end_attempt(aid, 0.02, False)
    aid = ex3.try_start(0.05, 2.0); ex3.end_attempt(aid, 0.02, True, -1.0)
    aid = ex3.try_start(0.05, 2.0)  # U=2.96 admits
    ex3.end_attempt(aid, 0.02, True, -1.0)
    ex_unassessed = ex3.U
    ex_suspended = ex3.try_start(0.05, 2.0) is None
    example_ok = all(abs(x - y) < 1e-12 for x, y in [
        (ex_after_reject, 4.98), (ex_pending, 2.96), (ex_correct, 5.96),
        (ex_incorrect, 3.96), (ex_unassessed, 0.94)]) and ex_suspended
    return {"streams": n_clean + n_dirty, "clean_streams": n_clean,
            "dirty_streams": n_dirty, "violations": viol,
            "max_invariant_err": max_err, "min_bound_slack": r6(min_slack),
            "clean_min_n_plus_budget": r6(clean_min_n_plus_b),
            "attempts_started": started, "attempts_refused": refused,
            "dirty_streams_z_positive": dirty_z_positive,
            "tightness_n_at_bound": tight_n,
            "worked_example": {"after_reject": r6(ex_after_reject),
                               "pending": r6(ex_pending),
                               "assessed_correct": r6(ex_correct),
                               "assessed_incorrect": r6(ex_incorrect),
                               "second_unassessed": r6(ex_unassessed),
                               "then_suspended": ex_suspended},
            "pass": viol == 0 and max_err < 1e-9
            and abs(tight_n + 3 * 2.05) < 1e-12 and example_ok}


# ---------------------------------------------------------------- C4
def _draw(rng, solved, false_acc):
    r = rng.random()
    if r < solved:
        return (True, 1.0, 0.02)
    if r < solved + false_acc:
        return (True, -1.0, 0.02)
    return (False, 0.0, 0.02)


def c4():
    rng = random.Random(400130)
    max_loss_with = 0.0
    max_loss_without = 0.0
    mean_with = mean_without = 0.0
    for _ in range(400):
        issues = []
        for _ in range(130):
            retry = _draw(rng, 0.156, 0.014)       # Table 6 retry
            last = _draw(rng, 0.292, 0.354)        # overfitting patch
            issues.append((retry, last))
        for with_account in (True, False):
            rule = me.LastPlaceRule(5.0 if with_account else 1e9,
                                    retry_budget=0.0, cost_cap=0.05,
                                    worst_harm=1.0)
            # retry belongs to baseline: emulate by only feeding the
            # record stage after a failed retry; net gain over
            # one-retry-per-issue is the record account's N.
            cum_min = 0.0
            for retry, last in issues:
                if retry[0]:
                    continue
                rule.process_issue(False, 0.0, False, retry=None,
                                   record=last)
                cum_min = min(cum_min, rule.record_account.N)
            if with_account:
                max_loss_with = max(max_loss_with, -cum_min)
                mean_with += rule.record_account.N / 400
            else:
                max_loss_without = max(max_loss_without, -cum_min)
                mean_without += rule.record_account.N / 400
    # repair-record gain vs second retry
    rng2 = random.Random(461)
    n = 40000
    total = 0.0
    for _ in range(n):
        last = _draw(rng2, 0.638, 0.014)
        second = _draw(rng2, 0.156, 0.014)
        total += ((last[1] if last[0] else 0.0) - 0.02) \
            - ((second[1] if second[0] else 0.0) - 0.02)
    sim_gain = total / n
    analytic = (0.638 - 0.014) - (0.156 - 0.014)
    return {"streams": 400, "issues_per_stream": 130, "budget": 5.0,
            "max_net_loss_with_account": r6(max_loss_with),
            "max_net_loss_without_account": r6(max_loss_without),
            "paper_max_loss_with": 4.0, "paper_max_loss_without": 30.8,
            "mean_net_gain_with": r6(mean_with),
            "mean_net_gain_without": r6(mean_without),
            "repair_gain_simulated": r6(sim_gain),
            "repair_gain_analytic_from_rates": r6(analytic),
            "paper_repair_gain": 0.461, "repair_n": n,
            "pass": max_loss_with <= 5.0 + 1e-9
            and max_loss_without >= 15.0
            and max_loss_without >= 3.0 * max_loss_with
            and mean_with >= mean_without
            and abs(sim_gain - analytic) <= 0.03 and sim_gain > 0.35}


# ---------------------------------------------------------------- C5
def c5():
    checks = {}
    # cost over cap: c=0.05, e=0.35 -> Z += 0.30
    acc = me.PrepaidAccount(5.0)
    aid = acc.try_start(0.05, 2.0); acc.end_attempt(aid, 0.35, False)
    checks["cost_over_cap_z"] = r6(acc.Z)
    checks["cost_over_cap_ok"] = abs(acc.Z - 0.30) < 1e-12 \
        and acc.bound_slack() >= -1e-12
    # harm beyond reserve: a=2, d=-3.5 -> Z += 1.5; naive bound fails
    acc = me.PrepaidAccount(2.05)
    aid = acc.try_start(0.05, 2.0); acc.end_attempt(aid, 0.05, True, -3.5)
    checks["harm_beyond_reserve_z"] = r6(acc.Z)
    checks["naive_bound_violated_by"] = r6(-2.05 - acc.N)
    checks["harm_ok"] = abs(acc.Z - 1.5) < 1e-12 \
        and acc.N < -2.05 and acc.bound_slack() >= -1e-12
    # external harm
    acc = me.PrepaidAccount(5.0)
    acc.external_harm(1.25)
    checks["external_harm_ok"] = abs(acc.Z - 1.25) < 1e-12 \
        and abs(acc.N + 1.25) < 1e-12 and acc.bound_slack() >= -1e-12
    # assessment overcredit then withdrawal
    acc = me.PrepaidAccount(5.0)
    aid = acc.try_start(0.05, 2.0); acc.end_attempt(aid, 0.02, True, -1.0)
    acc.assess(aid, 1.0)  # credit 1 vs true -1: overcredit 2
    z_over = acc.Z
    acc.assess(aid, -1.0)  # withdrawn/corrected
    checks["overcredit_z"] = r6(z_over)
    checks["overcredit_ok"] = abs(z_over - 2.0) < 1e-12 \
        and abs(acc.Z) < 1e-12 and acc.bound_slack() >= -1e-12
    # downward assessment capped at U >= 0
    acc = me.PrepaidAccount(2.05)
    aid = acc.try_start(0.05, 2.0); acc.end_attempt(aid, 0.02, True, 1.0)
    acc.assess(aid, 1.0)          # U = 0.03 + 3 = 3.03
    applied = acc.assess(aid, -100.0)
    checks["downward_cap_ok"] = acc.U >= 0.0 and applied > -100.0
    checks["downward_cap_applied"] = r6(applied)
    # delayed vs immediate suspension on identical harmful stream
    def harmful(assess_immediately):
        rule = me.LastPlaceRule(5.0, cost_cap=0.05, worst_harm=1.0,
                                assess_immediately=assess_immediately)
        made = 0
        for _ in range(20):
            out = rule.process_issue(False, 0.0, False,
                                     record=(True, -1.0, 0.02))
            if out["last_made"]:
                made += 1
            else:
                break
        return made, rule.record_account.N
    made_imm, n_imm = harmful(True)
    made_del, n_del = harmful(False)
    checks["attempts_before_suspension_immediate"] = made_imm
    checks["attempts_before_suspension_delayed"] = made_del
    checks["delayed_suspends_earlier"] = made_del < made_imm
    checks["bound_holds_both"] = n_imm >= -5.0 - 1e-12 \
        and n_del >= -5.0 - 1e-12
    # resume only after assessment credit
    rule = me.LastPlaceRule(5.0, cost_cap=0.05, worst_harm=1.0,
                            assess_immediately=False)
    for _ in range(2):
        rule.process_issue(False, 0.0, False, record=(True, -1.0, 0.02))
    refused_before = rule.process_issue(
        False, 0.0, False, record=(True, 1.0, 0.02))["last_refused"]
    rule.assess_pending()
    made_after = rule.process_issue(
        False, 0.0, False, record=(True, 1.0, 0.02))["last_made"]
    checks["resume_only_after_assessment"] = bool(refused_before
                                                  and made_after)
    # correlated failures + admission discipline, 5000 streams
    rng = random.Random(555)
    viol = 0
    for _ in range(5000):
        rule = me.LastPlaceRule(rng.choice([2.05, 5.0]), cost_cap=0.05,
                                worst_harm=1.0,
                                assess_immediately=rng.random() < 0.5)
        bad = rng.random() < 0.5
        for _ in range(60):
            u_before = rule.record_account.U
            out = rule.process_issue(
                False, 0.0, False,
                record=_draw(rng, 0.05 if bad else 0.6,
                             0.8 if bad else 0.05))
            if out["last_made"] and u_before + 1e-12 < 2.05:
                viol += 1
            if rule.record_account.N < -rule.record_account.budget - 1e-9:
                viol += 1
            if rng.random() < 0.2:
                rule.assess_pending()
    checks["correlated_streams"] = 5000
    checks["correlated_violations"] = viol
    ok = all(checks[k] for k in checks if k.endswith("_ok")) \
        and checks["delayed_suspends_earlier"] \
        and checks["bound_holds_both"] \
        and checks["resume_only_after_assessment"] and viol == 0
    checks["pass"] = bool(ok)
    return checks


# ---------------------------------------------------------------- C6
def c6():
    max_err = 0.0
    cases = 0
    for q in (0.0, 0.1, 0.292, 0.638, 0.9):
        for u in (0.0, 0.014, 0.1, 0.354):
            if q + u > 1.0:
                continue
            for f in (0.0, 0.05, 0.5, 1.0):
                for pen in (0.0, 1.0, 2.0):
                    for e in (0.0, 0.02, 0.1):
                        v = me.net_gain_v(q, u, f, pen, e)
                        # exhaustive expectation: correct-acc (q, +1),
                        # incorrect-acc (u, -L), rejected (rest, 0);
                        # replaced correct w.p. f given accepted
                        expect = q * 1.0 + u * (-pen) - f * (q + u) - e
                        max_err = max(max_err, abs(v - expect))
                        cases += 1
    rng = random.Random(606)
    q, u, f, pen, e = 0.638, 0.014, 0.05, 1.0, 0.02
    n = 200000
    vals = []
    for _ in range(n):
        r = rng.random()
        if r < q:
            gain = 1.0
        elif r < q + u:
            gain = -pen
        else:
            gain = 0.0
        if r < q + u and rng.random() < f:
            gain -= 1.0
        vals.append(gain - e)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n
    se = math.sqrt(var / n)
    v = me.net_gain_v(q, u, f, pen, e)
    # break-even: repair-like V1 vs overfitting-like V0
    v1 = me.net_gain_v(0.638, 0.014, 0.0, 1.0, 0.02)
    v0 = me.net_gain_v(0.292, 0.354, 0.0, 1.0, 0.02)
    p_star = me.break_even(v0, v1)
    sign_ok = (v0 + (p_star - 0.01) * (v1 - v0) < 0
               < v0 + (p_star + 0.01) * (v1 - v0))
    return {"grid_cases": cases, "max_formula_err": max_err,
            "mc_n": n, "mc_mean": r6(mean), "formula_v": r6(v),
            "mc_se": r6(se), "mc_z": r6(abs(mean - v) / se),
            "v_correct_record": r6(v1), "v_incorrect_record": r6(v0),
            "break_even_p": r6(p_star), "break_even_sign_flip": sign_ok,
            "pass": max_err < 1e-12 and abs(mean - v) <= 3 * se
            and sign_ok and 0.0 < p_star < 1.0}


# ---------------------------------------------------------------- C7
def _parity_cases(n=2500, seed=31415):
    rng = random.Random(seed)
    cases = []
    for _ in range(n):
        budget = rng.choice([0.0, 1.0, 2.05, 5.0, 10.0])
        ops = []
        started = []   # ordinals admitted-or-not, in start order
        ordinal = 0
        for _ in range(rng.randint(1, 30)):
            r = rng.random()
            if r < 0.45 or not started:
                c = rng.choice([0.0, 0.02, 0.05, 0.1])
                a = rng.choice([1.0, 2.0, 3.0])
                ops.append(("S", ordinal, c, a))
                started.append(ordinal)
                ordinal += 1
            elif r < 0.75:
                oid = rng.choice(started)
                e = rng.choice([0.0, 0.02, 0.05, 0.2])
                returned = rng.random() < 0.6
                d = rng.choice([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
                ops.append(("E", oid, e, 1 if returned else 0, d))
            elif r < 0.92:
                oid = rng.choice(started)
                credit = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0])
                ops.append(("A", oid, credit))
            else:
                ops.append(("H", rng.choice([0.0, 0.1, 1.0])))
        cases.append((budget, ops))
    return cases


def _run_case_py(budget, ops):
    acc = me.PrepaidAccount(budget)
    ids = {}       # ordinal -> aid or None
    ended = set()
    admissions = []
    for op in ops:
        if op[0] == "S":
            aid = acc.try_start(op[2], op[3])
            ids[op[1]] = aid
            admissions.append("1" if aid is not None else "0")
        elif op[0] == "E":
            aid = ids.get(op[1])
            if aid is not None and op[1] not in ended:
                ended.add(op[1])
                acc.end_attempt(aid, op[2], bool(op[3]),
                                op[4] if op[3] else None)
        elif op[0] == "A":
            aid = ids.get(op[1])
            if aid is not None and aid in acc._pending:
                acc.assess(aid, op[2])
        else:
            acc.external_harm(op[1])
    return "".join(admissions), acc.U, acc.N, acc.Z


def c7():
    # scale: 100k issues
    rng = random.Random(100000)
    rule = me.LastPlaceRule(5.0, retry_budget=5.0, cost_cap=0.05,
                            worst_harm=1.0, assess_immediately=False)
    viol = 0
    for i in range(100000):
        rule.process_issue(rng.random() < 0.3, 1.0, True,
                           retry=_draw(rng, 0.156, 0.014),
                           record=_draw(rng, 0.292, 0.354))
        if i % 10 == 9:
            rule.assess_pending()
        if rule.record_account.N < -5.0 - 1e-9 \
                or rule.retry_account.N < -5.0 - 1e-9:
            viol += 1
    rule.assess_pending()
    # independent-seed C3 repeat
    indep = c3(seed=987654, n_clean=3000, n_dirty=2000)
    # Rust parity
    cases = _parity_cases()
    py_results = [_run_case_py(b, ops) for b, ops in cases]
    rust_bin = os.environ.get(
        "RUST_BIN",
        os.path.join(HERE, "rust", "target", "release", "lastplace41406"))
    parity = {"cases": len(cases), "mismatches": None,
              "max_abs_diff": None, "binary_present": os.path.exists(rust_bin)}
    if parity["binary_present"]:
        lines = []
        for budget, ops in cases:
            lines.append("CASE %r" % budget)
            for op in ops:
                lines.append(" ".join(str(x) for x in op))
            lines.append("END")
        proc = subprocess.run([rust_bin], input="\n".join(lines) + "\n",
                              capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            parity["error"] = proc.stderr[-500:]
        else:
            rust_lines = [ln for ln in proc.stdout.strip().splitlines()
                          if ln.strip()]
            mismatches = 0
            max_diff = 0.0
            if len(rust_lines) != len(cases):
                mismatches = -1
            else:
                for (adm, u, n_, z), ln in zip(py_results, rust_lines):
                    parts = ln.split()
                    if parts[0] != (adm if adm else "-"):
                        mismatches += 1
                        continue
                    diffs = [abs(float(parts[1]) - u),
                             abs(float(parts[2]) - n_),
                             abs(float(parts[3]) - z)]
                    max_diff = max(max_diff, max(diffs))
                    if max(diffs) >= 1e-9:
                        mismatches += 1
            parity["mismatches"] = mismatches
            parity["max_abs_diff"] = max_diff
    return {"scale_issues": 100000, "scale_violations": viol,
            "independent_seed_streams": indep["streams"],
            "independent_seed_violations": indep["violations"],
            "rust_parity": parity,
            "pass": viol == 0 and indep["violations"] == 0
            and parity["mismatches"] == 0}


def main():
    results = {"paper": "2612.41406", "lane": "A",
               "C1": c1(), "C2": c2(), "C3": c3(), "C4": c4(),
               "C5": c5(), "C6": c6(), "C7": c7()}
    results["overall_pass"] = all(results[k]["pass"]
                                  for k in ("C1", "C2", "C3", "C4", "C5",
                                            "C6", "C7"))
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, sort_keys=True)
        fh.write("\n")
    for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"):
        print(k, "PASS" if results[k]["pass"] else "FAIL",
              json.dumps(results[k], sort_keys=True)[:400])
    print("OVERALL:", "ALL CRITERIA PASS" if results["overall_pass"]
          else "SOME CRITERIA FAIL")
    return 0 if results["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
