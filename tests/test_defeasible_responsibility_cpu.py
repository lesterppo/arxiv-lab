"""CPU unit tests for defeasible_responsibility (arXiv:2612.37674v1)."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arxiv_lab.agent.defeasible_responsibility import (
    History,
    Record,
    act_causal_contribution,
    adjudicate,
    all_s0_class_verdict,
    build_knapsack_reduction,
    build_subset_sum_reduction,
    compute_scenarios,
    expected_risk_for_action,
    is_jointly_responsible,
    make_dispatcher_robot_game,
    make_emergency_game,
    make_example5_game,
    make_junction_game,
    make_partition,
    identity_partition,
    policy_causal_contribution,
    policy_char_fn_coalition,
    reach_outcome,
    value_after_action,
    value_at_history,
)


class TestWorkedExamples(unittest.TestCase):
    def test_example3_4_6_7_10_junction(self) -> None:
        game, run, outcome, prior, ref, menus = make_junction_game()
        blind, seeing = menus[0]

        # Example 4: Policy-level CR with realized mixed profile
        def realized_0(_h):
            return {"p": Fraction(1, 2), "g": Fraction(1, 2)}

        def realized_1(h):
            if h.last_state == "icy":
                return {"p": Fraction(4, 5), "g": Fraction(1, 5)}
            return {"p": Fraction(1), "g": Fraction(0)}

        pcr = policy_causal_contribution(game, "icy", 1, outcome, {0: realized_0, 1: realized_1})
        self.assertEqual(pcr[0], Fraction(18, 100))
        self.assertEqual(pcr[1], Fraction(18, 100))

        # Example 6: Act-level CR on run icy (p, p) coll
        acr = act_causal_contribution(game, run, 0, 1, outcome, {0: blind, 1: seeing})
        self.assertEqual(acr[0], Fraction(9, 20))  # 0.45
        self.assertEqual(acr[1], Fraction(9, 20))  # 0.45

        # Example 7: Expected risk under blind vs seeing
        r_seeing = expected_risk_for_action(game, 1, seeing, run, 0, "p", 1, outcome, prior, ref)
        r_blind = expected_risk_for_action(game, 0, blind, run, 0, "p", 1, outcome, prior, ref)
        self.assertEqual(r_seeing, Fraction(54, 100))  # 0.54
        self.assertEqual(r_blind, Fraction(27, 100))   # 0.27

        # Example 10a: Both certified complete frames retained
        r1 = Record("r1", 0, 0, frozenset({"icy", "dry"}), complete=True, certified=True)
        r2 = Record("r2", 1, 0, frozenset({"icy"}), complete=True, certified=True)
        v1_03 = adjudicate(game, run, 1, outcome, menus, [r1, r2], prior, ref, Fraction(3, 10), Fraction(0), 0)
        v2_03 = adjudicate(game, run, 1, outcome, menus, [r1, r2], prior, ref, Fraction(3, 10), Fraction(0), 1)
        self.assertEqual(v1_03.verdict, "not_responsible")
        self.assertEqual(v2_03.verdict, "responsible")
        self.assertEqual(v2_03.degree, Fraction(9, 20))
        self.assertEqual(v1_03.scenario_outcomes[0][0].theta_star, Fraction(27, 100))
        self.assertEqual(v2_03.scenario_outcomes[0][0].theta_star, Fraction(54, 100))

        # At theta = 0.2, both responsible
        v1_02 = adjudicate(game, run, 1, outcome, menus, [r1, r2], prior, ref, Fraction(2, 10), Fraction(0), 0)
        v2_02 = adjudicate(game, run, 1, outcome, menus, [r1, r2], prior, ref, Fraction(2, 10), Fraction(0), 1)
        self.assertEqual(v1_02.verdict, "responsible")
        self.assertEqual(v2_02.verdict, "responsible")

        # Example 10b: Only r1 retained -> agent 2 excused, or responsible under retention duty
        v2_miss = adjudicate(game, run, 1, outcome, menus, [r1], prior, ref, Fraction(3, 10), Fraction(0), 1)
        self.assertEqual(v2_miss.verdict, "not_responsible")
        v2_adv = adjudicate(
            game, run, 1, outcome, menus, [r1], prior, ref, Fraction(3, 10), Fraction(0), 1,
            retention_duty=frozenset({1}),
        )
        self.assertEqual(v2_adv.verdict, "responsible")
        self.assertTrue(v2_adv.adverse_inference)

        # Example 10c: Conflicting uncertified r2 and d2 -> contested at theta=0.3, not_responsible at theta=0.6
        r2_u = Record("r2", 1, 0, frozenset({"icy"}), complete=True, certified=False)
        d2_u = Record("d2", 1, 0, frozenset({"icy", "dry"}), complete=True, certified=False)
        v2_c03 = adjudicate(game, run, 1, outcome, menus, [r1, r2_u, d2_u], prior, ref, Fraction(3, 10), Fraction(0), 1)
        self.assertEqual(v2_c03.verdict, "contested")
        self.assertEqual(v2_c03.num_scenarios, 2)
        v2_c06 = adjudicate(game, run, 1, outcome, menus, [r1, r2_u, d2_u], prior, ref, Fraction(6, 10), Fraction(0), 1)
        self.assertEqual(v2_c06.verdict, "not_responsible")

        # Certified r2 rejects d2
        v2_cert = adjudicate(game, run, 1, outcome, menus, [r1, r2, d2_u], prior, ref, Fraction(3, 10), Fraction(0), 1)
        self.assertEqual(v2_cert.verdict, "responsible")
        self.assertEqual(v2_cert.num_scenarios, 1)

    def test_example5_binding_constraint_policy_level(self) -> None:
        g_blind, r_blind = make_example5_game(perfect_obs=False)
        out_b = reach_outcome(g_blind, "hazard", 2)
        self.assertEqual(policy_char_fn_coalition(g_blind, "u", 2, out_b, r_blind, frozenset()), Fraction(0))
        self.assertEqual(policy_char_fn_coalition(g_blind, "u", 2, out_b, r_blind, frozenset({1})), Fraction(1, 2))
        self.assertEqual(policy_char_fn_coalition(g_blind, "u", 2, out_b, r_blind, frozenset({0, 1})), Fraction(3, 4))

        g_perf, r_perf = make_example5_game(perfect_obs=True)
        out_p = reach_outcome(g_perf, "hazard", 2)
        cr_p = policy_causal_contribution(g_perf, "u", 2, out_p, r_perf)
        self.assertEqual(cr_p[0], Fraction(1, 8))
        self.assertEqual(cr_p[1], Fraction(5, 8))

    def test_example11_dispatcher_robot(self) -> None:
        game, run, outcome, prior, ref, menus = make_dispatcher_robot_game(nature_first=False)
        blind, seeing = menus[1]
        # Act-level CR under blind vs seeing robot
        cr_blind = act_causal_contribution(game, run, 0, 2, outcome, {0: seeing, 1: blind})
        cr_see = act_causal_contribution(game, run, 0, 2, outcome, {0: seeing, 1: seeing})
        self.assertEqual(cr_blind[0], Fraction(1, 2))
        self.assertEqual(cr_see[0], Fraction(0))
        cr_t1 = act_causal_contribution(game, run, 1, 2, outcome, {0: seeing, 1: blind})
        self.assertEqual(cr_t1[1], Fraction(1))

        # Prop 5 decomposition: 1 - V(pi_0) = 1 = 1/2 + 1 + (-1/2)
        v0 = value_at_history(game, run.prefix(0), 2, outcome, {0: seeing, 1: blind})
        v0_a = value_after_action(game, run.prefix(0), run.actions[0], 2, outcome, {0: seeing, 1: blind})
        v1 = value_at_history(game, run.prefix(1), 2, outcome, {0: seeing, 1: blind})
        v1_a = value_after_action(game, run.prefix(1), run.actions[1], 2, outcome, {0: seeing, 1: blind})
        chi0 = v1 - v0_a
        chi1 = Fraction(1) - v1_a
        self.assertEqual(v0, Fraction(0))
        self.assertEqual(chi0, Fraction(-1, 2))
        self.assertEqual(chi1, Fraction(0))
        self.assertEqual(Fraction(1) - v0, cr_blind[0] + cr_blind[1] + cr_t1[0] + cr_t1[1] + chi0 + chi1)

        # With certified complete record r showing featureless corridor
        r = Record("r", 1, 1, frozenset({"uL", "uR"}), complete=True, certified=True)
        vd = adjudicate(game, run, 2, outcome, menus, [r], prior, ref, Fraction(3, 10), Fraction(0), 0)
        vr = adjudicate(game, run, 2, outcome, menus, [r], prior, ref, Fraction(3, 10), Fraction(0), 1)
        self.assertEqual(vd.verdict, "responsible")
        self.assertEqual(vd.degree, Fraction(1, 2))
        self.assertEqual(vr.verdict, "not_responsible")

        # Without r: evidential void!
        vd0 = adjudicate(game, run, 2, outcome, menus, [], prior, ref, Fraction(3, 10), Fraction(0), 0)
        vr0 = adjudicate(game, run, 2, outcome, menus, [], prior, ref, Fraction(3, 10), Fraction(0), 1)
        self.assertEqual(vd0.verdict, "not_responsible")
        self.assertEqual(vd0.culpability, "culpable")
        self.assertEqual(vr0.verdict, "not_responsible")
        self.assertTrue(is_jointly_responsible(game, run, 2, outcome, menus, [], prior, ref, Fraction(3, 10), Fraction(0), frozenset({0, 1})))

        # Retention duty on robot -> adverse inference makes robot responsible with DR_2 = 1
        vr_adv = adjudicate(
            game, run, 2, outcome, menus, [], prior, ref, Fraction(3, 10), Fraction(0), 1,
            retention_duty=frozenset({1}),
        )
        self.assertEqual(vr_adv.verdict, "responsible")
        self.assertEqual(vr_adv.degree, Fraction(1))

        # Conflicting uncertified records
        r_u = Record("r", 1, 1, frozenset({"uL", "uR"}), complete=True, certified=False)
        r_see = Record("r_see", 1, 1, frozenset({"uL"}), complete=True, certified=False)
        vr_conf = adjudicate(game, run, 2, outcome, menus, [r_u, r_see], prior, ref, Fraction(3, 10), Fraction(0), 1)
        vd_conf = adjudicate(game, run, 2, outcome, menus, [r_u, r_see], prior, ref, Fraction(3, 10), Fraction(0), 0)
        self.assertEqual(vr_conf.verdict, "contested")
        self.assertEqual(vd_conf.verdict, "not_responsible")
        self.assertEqual(vd_conf.culpability, "culpable")

        # Nature-first variant: CR_{1,0} = 0 even for blind robot
        gn, rn, outn, priorn, refn, menusn = make_dispatcher_robot_game(nature_first=True)
        blind_n, seeing_n = menusn[1]
        cr_nf = act_causal_contribution(gn, rn, 0, 2, outn, {0: seeing_n, 1: blind_n})
        self.assertEqual(cr_nf[0], Fraction(0))
        vd_nf = adjudicate(gn, rn, 2, outn, menusn, [], priorn, refn, Fraction(3, 10), Fraction(0), 0)
        self.assertEqual(vd_nf.verdict, "not_responsible")
        self.assertEqual(vd_nf.culpability, "culpable")

    def test_example12_emergency(self) -> None:
        # Slow run: justified at t=1
        gs, rs, outs, priors, refs, menuss = make_emergency_game(fast=False)
        vs = adjudicate(gs, rs, 2, outs, menuss, [], priors, refs, Fraction(3, 10), Fraction(0), 0, beta_prop="beta")
        self.assertEqual(vs.verdict, "not_responsible")
        pts_s = vs.scenario_outcomes[0]
        self.assertTrue(pts_s[1].justification_present)
        self.assertFalse(pts_s[1].antecedent_fault)
        self.assertTrue(pts_s[1].justification_effective)

        # Fast run: antecedent fault defeats justification at t=1, DR_1 = 0.35 + 0.40 = 0.75
        gf, rf, outf, priorf, reff, menusf = make_emergency_game(fast=True)
        vf = adjudicate(gf, rf, 2, outf, menusf, [], priorf, reff, Fraction(3, 10), Fraction(0), 0, beta_prop="beta")
        self.assertEqual(vf.verdict, "responsible")
        self.assertEqual(vf.degree, Fraction(3, 4))  # 0.75
        pts_f = vf.scenario_outcomes[0]
        self.assertEqual(pts_f[0].cr_bar, Fraction(7, 20))  # 0.35
        self.assertEqual(pts_f[1].cr_bar, Fraction(2, 5))   # 0.40
        self.assertTrue(pts_f[1].antecedent_fault)
        self.assertFalse(pts_f[1].justification_effective)

    def test_trust_failure_fallback(self) -> None:
        game, run, outcome, prior, ref, menus = make_junction_game()
        # Impossible certified record excluding actual state icy
        bad = Record("bad", 0, 0, frozenset({"dry"}), complete=True, certified=True)
        sc, oc, trust_failed = compute_scenarios(0, menus[0], [bad], run, 1)
        self.assertTrue(trust_failed)
        self.assertEqual(len(oc), 2)
        self.assertEqual(len(sc), 1)
        self.assertEqual(sc[0].record_ids, frozenset())

    def test_theorem13_reductions(self) -> None:
        # Subset-Sum positive instance: {2, 3, 5}, T = 5 -> verdict False (excused)
        g, r, o, p, ref, theta = build_subset_sum_reduction([2, 3, 5], 5)
        self.assertFalse(all_s0_class_verdict(g, r, 1, o, p, ref, theta, Fraction(0), adverse=False))
        # Subset-Sum negative instance: {2, 4, 6}, T = 5 -> verdict True (responsible)
        g2, r2, o2, p2, ref2, theta2 = build_subset_sum_reduction([2, 4, 6], 5)
        self.assertTrue(all_s0_class_verdict(g2, r2, 1, o2, p2, ref2, theta2, Fraction(0), adverse=False))

        # Knapsack positive: w=[2,3], v=[4,5], K=3, U=5 -> True
        gk, rk, ok, pk, refk, thetak = build_knapsack_reduction([2, 3], [4, 5], 3, 5)
        self.assertTrue(all_s0_class_verdict(gk, rk, 1, ok, pk, refk, thetak, Fraction(0), adverse=True))
        # Knapsack negative: w=[4,5], v=[4,5], K=3, U=5 -> False
        gk2, rk2, ok2, pk2, refk2, thetak2 = build_knapsack_reduction([4, 5], [4, 5], 3, 5)
        self.assertFalse(all_s0_class_verdict(gk2, rk2, 1, ok2, pk2, refk2, thetak2, Fraction(0), adverse=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
