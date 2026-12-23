"""Preregistered experiment runner for arXiv:2612.37674v1.

Fixed seed (20261223), 12,000-case randomized invariant sweep, exact
rational arithmetic, deterministic results.json (no timing/elapsed fields).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from arxiv_lab.agent.defeasible_responsibility import (
    History,
    ICSG,
    Record,
    act_causal_contribution,
    adjudicate,
    all_s0_class_verdict,
    blind_partition,
    build_knapsack_reduction,
    build_subset_sum_reduction,
    eq_class,
    expected_risk_for_action,
    harm_certainty_time,
    identity_partition,
    is_jointly_responsible,
    make_dispatcher_robot_game,
    make_emergency_game,
    make_example5_game,
    make_junction_game,
    make_partition,
    policy_causal_contribution,
    policy_char_fn_coalition,
    reach_outcome,
    value_after_action,
    value_at_history,
)

SEED = 20261223
SESSION_DIR = Path(__file__).resolve().parent


def _rand_prob(rng: random.Random, den: int = 10) -> Fraction:
    return Fraction(rng.randint(0, den), den)


def _rand_one_step_game(
    rng: random.Random,
    num_agents: int = 2,
) -> Tuple[ICSG, History, Dict[str, Fraction], Dict[int, Dict[str, Dict[str, Fraction]]], List]:
    states = ("s0", "s1", "bad", "good")
    acts = ("a", "b")
    avail = {}
    for i in range(num_agents):
        for s in ("s0", "s1"):
            avail[(i, s)] = acts
        for s in ("bad", "good"):
            avail[(i, s)] = ("a",)

    trans: Dict[Tuple[str, Tuple[str, ...]], Dict[str, Fraction]] = {}
    if num_agents == 2:
        for a0 in acts:
            for a1 in acts:
                for s in ("s0", "s1"):
                    p = _rand_prob(rng, 10)
                    trans[(s, (a0, a1))] = {"bad": p, "good": Fraction(1) - p}
        for s in ("bad", "good"):
            trans[(s, ("a", "a"))] = {s: Fraction(1)}
    else:
        for a0 in acts:
            for s in ("s0", "s1"):
                p = _rand_prob(rng, 10)
                trans[(s, (a0,))] = {"bad": p, "good": Fraction(1) - p}
        for s in ("bad", "good"):
            trans[(s, ("a",))] = {s: Fraction(1)}

    blind = make_partition([["s0", "s1"], ["bad"], ["good"]])
    seeing = identity_partition(states)
    true_obs = {i: (seeing if rng.random() < 0.5 else blind) for i in range(num_agents)}
    game = ICSG(
        agents=tuple(range(num_agents)),
        states=states,
        available_actions=avail,
        transitions=trans,
        true_obs=true_obs,
        labels={"bad": frozenset({"bad"})},
    )
    act0 = tuple(rng.choice(acts) for _ in range(num_agents))
    run = History(states=("s0", "bad"), actions=(act0,))
    p0 = Fraction(rng.randint(1, 9), 10)
    prior = {"s0": p0, "s1": Fraction(1) - p0}
    ref = {}
    for i in range(num_agents):
        ref[i] = {}
        pa = Fraction(rng.randint(1, 9), 10)
        for s in ("s0", "s1"):
            ref[i][s] = {"a": pa, "b": Fraction(1) - pa}
    return game, run, prior, ref, [blind, seeing]


def _rand_two_step_game(
    rng: random.Random,
) -> Tuple[ICSG, History, Dict[str, Fraction], Dict[int, Dict[str, Dict[str, Fraction]]], Dict[int, List]]:
    # 2 agents, horizon 2: start -> {m0, m1} -> {bad, good}
    states = ("start", "m0", "m1", "bad", "good")
    avail = {
        (0, "start"): ("a", "b"),
        (0, "m0"): ("a",),
        (0, "m1"): ("a",),
        (0, "bad"): ("a",),
        (0, "good"): ("a",),
        (1, "start"): ("a",),
        (1, "m0"): ("a", "b"),
        (1, "m1"): ("a", "b"),
        (1, "bad"): ("a",),
        (1, "good"): ("a",),
    }
    trans = {}
    for a0 in ("a", "b"):
        p = Fraction(rng.randint(1, 9), 10)
        trans[("start", (a0, "a"))] = {"m0": p, "m1": Fraction(1) - p}
    for m in ("m0", "m1"):
        for a1 in ("a", "b"):
            p = Fraction(rng.randint(0, 10), 10)
            trans[(m, ("a", a1))] = {"bad": p, "good": Fraction(1) - p}
    trans[("bad", ("a", "a"))] = {"bad": Fraction(1)}
    trans[("good", ("a", "a"))] = {"good": Fraction(1)}

    blind = make_partition([["start"], ["m0", "m1"], ["bad"], ["good"]])
    seeing = identity_partition(states)
    true_obs = {0: seeing, 1: seeing if rng.random() < 0.5 else blind}
    game = ICSG(
        agents=(0, 1),
        states=states,
        available_actions=avail,
        transitions=trans,
        true_obs=true_obs,
        labels={"bad": frozenset({"bad"}), "beta": frozenset({"beta"})},
    )
    a0 = rng.choice(("a", "b"))
    m = rng.choice(("m0", "m1"))
    a1 = rng.choice(("a", "b"))
    run = History(states=("start", m, "bad"), actions=((a0, "a"), ("a", a1)))
    prior = {"start": Fraction(1)}
    pa0 = Fraction(rng.randint(1, 9), 10)
    pa1 = Fraction(rng.randint(1, 9), 10)
    ref = {
        0: {"start": {"a": pa0, "b": Fraction(1) - pa0}, "m0": {"a": Fraction(1)}, "m1": {"a": Fraction(1)}},
        1: {"start": {"a": Fraction(1)}, "m0": {"a": pa1, "b": Fraction(1) - pa1}, "m1": {"a": pa1, "b": Fraction(1) - pa1}},
    }
    menus = {0: [seeing], 1: [blind, seeing]}
    return game, run, prior, ref, menus


def run_c1() -> Dict:
    """C1: Exact rational anchor fidelity across worked examples."""
    checks = []

    def check(name: str, got, expected) -> None:
        checks.append((name, got == expected, str(got), str(expected)))

    # Junction (Ex 3, 4, 6, 7, 10)
    g, run, out, prior, ref, menus = make_junction_game()
    blind, seeing = menus[0]
    pcr = policy_causal_contribution(
        g, "icy", 1, out,
        {
            0: lambda _h: {"p": Fraction(1, 2), "g": Fraction(1, 2)},
            1: lambda h: {"p": Fraction(4, 5), "g": Fraction(1, 5)} if h.last_state == "icy" else {"p": Fraction(1), "g": Fraction(0)},
        },
    )
    check("ex4_policy_cr0", pcr[0], Fraction(18, 100))
    check("ex4_policy_cr1", pcr[1], Fraction(18, 100))
    acr = act_causal_contribution(g, run, 0, 1, out, {0: blind, 1: seeing})
    check("ex6_act_cr0", acr[0], Fraction(9, 20))
    check("ex6_act_cr1", acr[1], Fraction(9, 20))
    check("ex7_risk_seeing", expected_risk_for_action(g, 1, seeing, run, 0, "p", 1, out, prior, ref), Fraction(54, 100))
    check("ex7_risk_blind", expected_risk_for_action(g, 0, blind, run, 0, "p", 1, out, prior, ref), Fraction(27, 100))

    r1 = Record("r1", 0, 0, frozenset({"icy", "dry"}), complete=True, certified=True)
    r2 = Record("r2", 1, 0, frozenset({"icy"}), complete=True, certified=True)
    v1 = adjudicate(g, run, 1, out, menus, [r1, r2], prior, ref, Fraction(3, 10), Fraction(0), 0)
    v2 = adjudicate(g, run, 1, out, menus, [r1, r2], prior, ref, Fraction(3, 10), Fraction(0), 1)
    check("ex10_theta03_a1", v1.verdict, "not_responsible")
    check("ex10_theta03_a2", v2.verdict, "responsible")
    check("ex10_theta03_a2_dr", v2.degree, Fraction(9, 20))
    r2_u = Record("r2", 1, 0, frozenset({"icy"}), complete=True, certified=False)
    d2_u = Record("d2", 1, 0, frozenset({"icy", "dry"}), complete=True, certified=False)
    check("ex10_conflict_theta03", adjudicate(g, run, 1, out, menus, [r1, r2_u, d2_u], prior, ref, Fraction(3, 10), Fraction(0), 1).verdict, "contested")
    check("ex10_conflict_theta06", adjudicate(g, run, 1, out, menus, [r1, r2_u, d2_u], prior, ref, Fraction(6, 10), Fraction(0), 1).verdict, "not_responsible")

    # Example 5 (perfect observation exact values)
    gp, rp = make_example5_game(perfect_obs=True)
    op = reach_outcome(gp, "hazard", 2)
    crp = policy_causal_contribution(gp, "u", 2, op, rp)
    check("ex5_perf_cr0", crp[0], Fraction(1, 8))
    check("ex5_perf_cr1", crp[1], Fraction(5, 8))

    # Example 11 (Dispatcher & Robot)
    g11, r11, o11, p11, ref11, m11 = make_dispatcher_robot_game(nature_first=False)
    b11, s11 = m11[1]
    check("ex11_blind_cr0", act_causal_contribution(g11, r11, 0, 2, o11, {0: s11, 1: b11})[0], Fraction(1, 2))
    check("ex11_see_cr0", act_causal_contribution(g11, r11, 0, 2, o11, {0: s11, 1: s11})[0], Fraction(0))
    check("ex11_t1_cr1", act_causal_contribution(g11, r11, 1, 2, o11, {0: s11, 1: b11})[1], Fraction(1))
    check("ex11_joint_resp_void", is_jointly_responsible(g11, r11, 2, o11, m11, [], p11, ref11, Fraction(3, 10), Fraction(0), frozenset({0, 1})), True)
    check("ex11_adverse_dr", adjudicate(g11, r11, 2, o11, m11, [], p11, ref11, Fraction(3, 10), Fraction(0), 1, retention_duty=frozenset({1})).degree, Fraction(1))

    # Example 12 (Emergency)
    gs, rs, os_, ps, refs, ms = make_emergency_game(fast=False)
    gf, rf, of, pf, reff, mf = make_emergency_game(fast=True)
    check("ex12_slow_verdict", adjudicate(gs, rs, 2, os_, ms, [], ps, refs, Fraction(3, 10), Fraction(0), 0, beta_prop="beta").verdict, "not_responsible")
    vf = adjudicate(gf, rf, 2, of, mf, [], pf, reff, Fraction(3, 10), Fraction(0), 0, beta_prop="beta")
    check("ex12_fast_verdict", vf.verdict, "responsible")
    check("ex12_fast_dr", vf.degree, Fraction(3, 4))
    check("ex12_fast_cr0", vf.scenario_outcomes[0][0].cr_bar, Fraction(7, 20))
    check("ex12_fast_cr1", vf.scenario_outcomes[0][1].cr_bar, Fraction(2, 5))

    passed = sum(1 for _, ok, _, _ in checks if ok)
    total = len(checks)
    return {
        "criterion": "C1",
        "description": "Exact rational anchor fidelity on worked examples (Ex 3-7, 10-12)",
        "cases": total,
        "passed_cases": passed,
        "violations": total - passed,
        "threshold": "0 violations",
        "status": "PASS" if passed == total else "FAIL",
        "details": [{"name": n, "ok": ok, "got": g_, "expected": e_} for n, ok, g_, e_ in checks],
    }


def run_c2(rng: random.Random, n: int = 2500) -> Dict:
    """C2: Horizon-1 Shapley axioms (Prop 2, Lemma 3, Prop 4)."""
    violations = 0
    for _ in range(n):
        g, run, prior, ref, menu = _rand_one_step_game(rng, num_agents=2)
        out = reach_outcome(g, "bad", 1)
        blind, seeing = menu
        pa0 = Fraction(rng.randint(0, 4), 4)
        pa1 = Fraction(rng.randint(0, 4), 4)
        strats = {
            0: lambda _h, p=pa0: {"a": p, "b": Fraction(1) - p},
            1: lambda _h, p=pa1: {"a": p, "b": Fraction(1) - p},
        }
        cr_true = policy_causal_contribution(g, "s0", 1, out, strats, {0: blind, 1: blind})
        cr_perf = policy_causal_contribution(g, "s0", 1, out, strats, {0: seeing, 1: seeing})
        # Prop 4: horizon-1 observation invariance
        if cr_true != cr_perf:
            violations += 1
            continue
        # Lemma 3: non-negativity
        if cr_true[0] < 0 or cr_true[1] < 0:
            violations += 1
            continue
        # Prop 2: efficiency
        v_ag = policy_char_fn_coalition(g, "s0", 1, out, strats, frozenset({0, 1}), {0: seeing, 1: seeing})
        v_empty = policy_char_fn_coalition(g, "s0", 1, out, strats, frozenset(), {0: seeing, 1: seeing})
        if cr_true[0] + cr_true[1] != v_ag - v_empty:
            violations += 1
            continue
    return {
        "criterion": "C2",
        "description": "Horizon-1 Shapley efficiency, non-negativity, and obs-invariance (Prop 2, Lemma 3, Prop 4)",
        "cases": n,
        "violations": violations,
        "threshold": "0 violations",
        "status": "PASS" if violations == 0 else "FAIL",
    }


def run_c3(rng: random.Random, n: int = 3000) -> Dict:
    """C3: Harm decomposition (Proposition 5) + non-positive expected residual."""
    violations = 0
    for _ in range(n):
        g, run, prior, ref, menus = _rand_two_step_game(rng)
        out = reach_outcome(g, "bad", 2)
        h = harm_certainty_time(g, run, 2, out)
        obs = g.true_obs
        v0 = value_at_history(g, run.prefix(0), 2, out, obs)
        lhs = Fraction(1) - v0
        sum_cr = Fraction(0)
        sum_chi = Fraction(0)
        for t in range(h):
            crs = act_causal_contribution(g, run, t, 2, out, obs)
            sum_cr += sum(crs.values(), Fraction(0))
            v_ta = value_after_action(g, run.prefix(t), run.actions[t], 2, out, obs)
            v_next = value_at_history(g, run.prefix(t + 1), 2, out, obs)
            sum_chi += (v_next - v_ta)
        if lhs != sum_cr + sum_chi:
            violations += 1
            continue
        # Check E[chi_0] <= 0
        v0_a = value_after_action(g, run.prefix(0), run.actions[0], 2, out, obs)
        exp_v1 = Fraction(0)
        for ns, p in g.dist(run.states[0], run.actions[0]).items():
            if p > 0:
                exp_v1 += p * value_at_history(g, run.prefix(0).extend(run.actions[0], ns), 2, out, obs)
        if exp_v1 - v0_a > 0:
            violations += 1
    return {
        "criterion": "C3",
        "description": "Exact harm decomposition and non-positive expected residual (Prop 5)",
        "cases": n,
        "violations": violations,
        "threshold": "0 violations",
        "status": "PASS" if violations == 0 else "FAIL",
    }


def run_c4(rng: random.Random, n: int = 3000) -> Dict:
    """C4: Threshold down-set monotonicity and critical values (Proposition 8)."""
    violations = 0
    for _ in range(n):
        g, run, prior, ref, menu = _rand_one_step_game(rng, num_agents=2)
        out = reach_outcome(g, "bad", 1)
        menus = {0: menu, 1: menu}
        # Randomly include 0-2 records
        recs: List[Record] = []
        for idx in range(rng.randint(0, 2)):
            ag = rng.choice([0, 1])
            rel = rng.choice(menu)
            recs.append(Record(
                f"r{idx}", ag, 0, eq_class(rel, run.states[0]),
                complete=rng.random() < 0.7, certified=rng.random() < 0.5
            ))
        th_hi = Fraction(rng.randint(1, 10), 10)
        th_lo = Fraction(rng.randint(0, int(th_hi * 10)), 10)
        if th_lo == 0:
            th_lo = Fraction(1, 20)
        ep_hi = Fraction(rng.randint(0, 5), 10)
        ep_lo = Fraction(rng.randint(0, int(ep_hi * 10)), 10)
        ag = rng.choice([0, 1])
        v_hi = adjudicate(g, run, 1, out, menus, recs, prior, ref, th_hi, ep_hi, ag)
        v_lo = adjudicate(g, run, 1, out, menus, recs, prior, ref, th_lo, ep_lo, ag)
        if v_hi.verdict == "responsible":
            if v_lo.verdict != "responsible" or v_lo.degree < v_hi.degree:
                violations += 1
                continue
        # Check closed-form critical values on first scenario
        pt = v_hi.scenario_outcomes[0][0]
        if pt.cr_bar > 0 and pt.theta_star is not None and pt.epsilon_star is not None:
            expect_grounded = (th_hi <= pt.theta_star) and (ep_hi < pt.epsilon_star)
            if pt.blame_grounded != expect_grounded:
                violations += 1
    return {
        "criterion": "C4",
        "description": "Threshold down-set monotonicity and critical values (Prop 8)",
        "cases": n,
        "violations": violations,
        "threshold": "0 violations",
        "status": "PASS" if violations == 0 else "FAIL",
    }


def run_c5(rng: random.Random, n: int = 2500) -> Dict:
    """C5: Soundness (Prop 9), avoidability (Prop 10), and record-retention dominance (Prop 11)."""
    violations = 0
    for _ in range(n):
        g, run, prior, ref, menu = _rand_one_step_game(rng, num_agents=2)
        out = reach_outcome(g, "bad", 1)
        menus = {0: menu, 1: menu}
        ag = rng.choice([0, 1])
        th = Fraction(rng.randint(1, 9), 10)
        ep = Fraction(rng.randint(0, 3), 10)
        # Certified complete faithful records for both agents
        r_ag = Record("rag", ag, 0, eq_class(g.true_obs[ag], run.states[0]), complete=True, certified=True)
        other = 1 - ag
        r_ot = Record("rot", other, 0, eq_class(g.true_obs[other], run.states[0]), complete=True, certified=True)

        # Prop 9 (i): soundness with faithful records
        v_ev = adjudicate(g, run, 1, out, menus, [r_ag, r_ot], prior, ref, th, ep, ag)
        full_menus = {0: [g.true_obs[0]], 1: [g.true_obs[1]]}
        v_full = adjudicate(g, run, 1, out, full_menus, [], prior, ref, th, ep, ag)
        if v_ev.verdict == "responsible" and (v_full.verdict != "responsible" or v_full.degree < v_ev.degree):
            violations += 1
            continue

        # Prop 11: withholding certified complete record under retention duty never weakens DCR or lowers DR
        v_with_rec = adjudicate(g, run, 1, out, menus, [r_ag, r_ot], prior, ref, th, ep, ag, retention_duty=frozenset({ag}))
        v_without = adjudicate(g, run, 1, out, menus, [r_ot], prior, ref, th, ep, ag, retention_duty=frozenset({ag}))
        if v_with_rec.verdict == "responsible":
            if v_without.verdict != "responsible" or v_without.degree < v_with_rec.degree:
                violations += 1
                continue

        # Prop 10: if agent chose risk-minimizing action under true_obs, never responsible with faithful records
        risks = {
            a: expected_risk_for_action(g, ag, g.true_obs[ag], run, 0, a, 1, out, prior, ref)
            for a in g.actions_of(ag, run.states[0])
        }
        best_a = min(risks, key=lambda a: risks[a])
        opt_act = list(run.actions[0])
        opt_act[ag] = best_a
        opt_run = History(states=run.states, actions=(tuple(opt_act),))
        v_opt = adjudicate(g, opt_run, 1, out, menus, [r_ag], prior, ref, th, ep, ag)
        if v_opt.verdict != "not_responsible":
            violations += 1
    return {
        "criterion": "C5",
        "description": "Soundness, optimal-risk avoidability, and retention dominance (Props 9-11)",
        "cases": n,
        "violations": violations,
        "threshold": "0 violations",
        "status": "PASS" if violations == 0 else "FAIL",
    }


def _solve_subset_sum(weights: Sequence[int], target: int) -> bool:
    dp = {0}
    for w in weights:
        dp = dp | {x + w for x in dp if x + w <= target}
    return target in dp


def _solve_knapsack(weights: Sequence[int], values: Sequence[int], cap: int, target_val: int) -> bool:
    m = len(weights)
    for mask in range(1 << m):
        tw = sum(weights[j] for j in range(m) if (mask >> j) & 1)
        tv = sum(values[j] for j in range(m) if (mask >> j) & 1)
        if tw <= cap and tv >= target_val:
            return True
    return False


def run_c6(rng: random.Random, n: int = 1000) -> Dict:
    """C6: Theorem 13 exact equivalence for Subset-Sum and Knapsack reductions."""
    violations = 0
    half = n // 2
    for _ in range(half):
        m = rng.randint(2, 5)
        ws = [rng.randint(1, 9) for _ in range(m)]
        target = rng.randint(1, sum(ws))
        oracle_yes = _solve_subset_sum(ws, target)
        g, r, o, p, ref, theta = build_subset_sum_reduction(ws, target)
        verdict = all_s0_class_verdict(g, r, 1, o, p, ref, theta, Fraction(0), adverse=False)
        # Theorem 13: verdict fails iff Subset-Sum is positive
        if verdict != (not oracle_yes):
            violations += 1
    for _ in range(n - half):
        m = rng.randint(2, 5)
        ws = [rng.randint(1, 7) for _ in range(m)]
        vs = [rng.randint(1, 7) for _ in range(m)]
        cap = rng.randint(1, sum(ws))
        u = rng.randint(1, sum(vs))
        oracle_yes = _solve_knapsack(ws, vs, cap, u)
        g, r, o, p, ref, theta = build_knapsack_reduction(ws, vs, cap, u)
        verdict = all_s0_class_verdict(g, r, 1, o, p, ref, theta, Fraction(0), adverse=True)
        # Theorem 13: verdict holds iff Knapsack is positive
        if verdict != oracle_yes:
            violations += 1
    return {
        "criterion": "C6",
        "description": "Theorem 13 Subset-Sum (coNP) and Knapsack (NP) reduction equivalence",
        "cases": n,
        "violations": violations,
        "threshold": "0 violations",
        "status": "PASS" if violations == 0 else "FAIL",
    }


def main() -> None:
    rng = random.Random(SEED)
    c1 = run_c1()
    c2 = run_c2(rng, 2500)
    c3 = run_c3(rng, 3000)
    c4 = run_c4(rng, 3000)
    c5 = run_c5(rng, 2500)
    c6 = run_c6(rng, 1000)

    criteria = [c1, c2, c3, c4, c5, c6]
    passed = sum(1 for c in criteria if c["status"] == "PASS")
    total_random_cases = sum(c["cases"] for c in criteria[1:])

    payload = {
        "paper": "2612.37674v1",
        "title": "Arguing about Responsibility: Defeasible Responsibility Attribution in Probabilistic Multiagent Systems with Imperfect Information",
        "seed": SEED,
        "total_randomized_cases": total_random_cases,
        "criteria_passed": f"{passed}/{len(criteria)}",
        "verdict": "VERIFIED" if passed == len(criteria) else "PARTIAL",
        "criteria": criteria,
    }

    out_path = SESSION_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(f"criteria_passed={payload['criteria_passed']} total_randomized_cases={total_random_cases} verdict={payload['verdict']}")
    for c in criteria:
        print(f"  {c['criterion']}: {c['status']} ({c['cases']} cases, {c['violations']} violations)")


if __name__ == "__main__":
    main()
