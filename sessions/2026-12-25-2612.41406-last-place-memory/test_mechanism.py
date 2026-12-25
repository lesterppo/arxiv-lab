"""Unit tests for mechanism.py (arXiv:2612.41406). Stdlib unittest."""
import math
import random
import unittest

import mechanism as me


class TestAccountBasics(unittest.TestCase):
    def test_worked_example_correct(self):
        acc = me.PrepaidAccount(5.0)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.02, False)
        self.assertAlmostEqual(acc.U, 4.98, places=12)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.02, True, 1.0)
        self.assertAlmostEqual(acc.U, 2.96, places=12)
        acc.assess(aid, 1.0)
        self.assertAlmostEqual(acc.U, 5.96, places=12)

    def test_worked_example_incorrect(self):
        acc = me.PrepaidAccount(5.0)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.02, False)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.02, True, -1.0)
        acc.assess(aid, -1.0)
        self.assertAlmostEqual(acc.U, 3.96, places=12)

    def test_suspension_and_exact_funding(self):
        acc = me.PrepaidAccount(2.05)
        self.assertIsNotNone(acc.try_start(0.05, 2.0))
        self.assertIsNone(acc.try_start(0.05, 2.0))
        acc2 = me.PrepaidAccount(2.049)
        self.assertIsNone(acc2.try_start(0.05, 2.0))

    def test_rejected_attempt_costs_only_e(self):
        acc = me.PrepaidAccount(5.0)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.02, False)
        self.assertAlmostEqual(acc.N, -0.02, places=12)
        self.assertAlmostEqual(acc.Z, 0.0, places=12)
        self.assertAlmostEqual(acc.invariant_error(), 0.0, places=12)

    def test_returned_pending_at_worst_case(self):
        acc = me.PrepaidAccount(5.0)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.02, True, 1.0)
        self.assertEqual(acc.pending_count, 1)
        self.assertAlmostEqual(acc.hold, 3.0, places=12)  # (d-ell)+ = 1-(-2)
        self.assertAlmostEqual(acc.invariant_error(), 0.0, places=12)

    def test_tightness(self):
        acc = me.PrepaidAccount(3 * 2.05)
        for _ in range(3):
            aid = acc.try_start(0.05, 2.0)
            acc.end_attempt(aid, 0.05, True, -2.0)
        self.assertAlmostEqual(acc.N, -3 * 2.05, places=12)
        self.assertAlmostEqual(acc.Z, 0.0, places=12)
        self.assertIsNone(acc.try_start(0.05, 2.0))

    def test_zero_budget_never_admits_positive_reserve(self):
        acc = me.PrepaidAccount(0.0)
        self.assertIsNone(acc.try_start(0.0, 2.0))
        self.assertIsNotNone(acc.try_start(0.0, 0.0))

    def test_concurrent_attempts(self):
        acc = me.PrepaidAccount(10.0)
        a1 = acc.try_start(0.05, 2.0)
        a2 = acc.try_start(0.05, 2.0)
        self.assertAlmostEqual(acc.U, 10.0 - 4.10, places=12)
        acc.end_attempt(a2, 0.02, True, -1.0)
        acc.end_attempt(a1, 0.02, False)
        self.assertAlmostEqual(acc.invariant_error(), 0.0, places=12)
        self.assertGreaterEqual(acc.bound_slack(), -1e-12)


class TestViolationsPriced(unittest.TestCase):
    def test_cost_over_cap(self):
        acc = me.PrepaidAccount(5.0)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.35, False)
        self.assertAlmostEqual(acc.Z, 0.30, places=12)
        self.assertGreaterEqual(acc.bound_slack(), -1e-12)

    def test_harm_beyond_reserve(self):
        acc = me.PrepaidAccount(2.05)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.05, True, -3.5)
        self.assertAlmostEqual(acc.Z, 1.5, places=12)
        self.assertLess(acc.N, -2.05)  # naive bound fails
        self.assertGreaterEqual(acc.bound_slack(), -1e-12)  # Thm 7 holds

    def test_external_harm(self):
        acc = me.PrepaidAccount(5.0)
        acc.external_harm(1.25)
        self.assertAlmostEqual(acc.Z, 1.25, places=12)
        self.assertAlmostEqual(acc.N, -1.25, places=12)

    def test_overcredit_and_withdrawal(self):
        acc = me.PrepaidAccount(5.0)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.02, True, -1.0)
        acc.assess(aid, 1.0)
        self.assertAlmostEqual(acc.Z, 2.0, places=12)
        acc.assess(aid, -1.0)
        self.assertAlmostEqual(acc.Z, 0.0, places=12)

    def test_downward_assessment_capped(self):
        acc = me.PrepaidAccount(2.05)
        aid = acc.try_start(0.05, 2.0)
        acc.end_attempt(aid, 0.02, True, 1.0)
        acc.assess(aid, 1.0)
        applied = acc.assess(aid, -100.0)
        self.assertGreaterEqual(acc.U, 0.0)
        self.assertGreater(applied, -100.0)
        self.assertAlmostEqual(acc.invariant_error(), 0.0, places=9)

    def test_missing_assessment_keeps_reserve_blocked(self):
        acc = me.PrepaidAccount(5.0)
        for _ in range(2):
            aid = acc.try_start(0.05, 2.0)
            self.assertIsNotNone(aid)
            acc.end_attempt(aid, 0.02, True, -1.0)
        self.assertIsNone(acc.try_start(0.05, 2.0))


class TestRule(unittest.TestCase):
    def test_preservation_adversarial_record(self):
        rule = me.LastPlaceRule(5.0, retry_budget=5.0, worst_harm=5.0)
        out = rule.process_issue(True, 1.0, True,
                                 retry=(True, -5.0, 0.02),
                                 record=(True, -5.0, 0.02))
        self.assertEqual(out["origin"], "baseline")
        self.assertFalse(out["record_retrieved"])
        self.assertEqual(rule.net_gain, 0.0)

    def test_last_attempt_only_after_failures(self):
        rule = me.LastPlaceRule(5.0, retry_budget=5.0)
        out = rule.process_issue(False, 0.0, False,
                                 retry=(True, 1.0, 0.02),
                                 record=(True, -1.0, 0.02))
        self.assertEqual(out["origin"], "retry")
        self.assertFalse(out["record_retrieved"])

    def test_last_attempt_kept_only_if_accepted(self):
        rule = me.LastPlaceRule(5.0, retry_budget=5.0)
        out = rule.process_issue(False, 0.0, False,
                                 retry=(False, 0.0, 0.02),
                                 record=(False, 0.0, 0.02))
        self.assertEqual(out["origin"], "baseline")
        self.assertTrue(out["last_made"])
        self.assertAlmostEqual(rule.record_account.N, -0.02, places=12)

    def test_no_record_no_charge(self):
        rule = me.LastPlaceRule(5.0, retry_budget=5.0)
        out = rule.process_issue(False, 0.0, False,
                                 retry=(False, 0.0, 0.02), record=None)
        self.assertFalse(out["record_retrieved"])
        self.assertEqual(rule.record_account.started, 0)

    def test_record_attempt_after_retry_refused(self):
        rule = me.LastPlaceRule(5.0, retry_budget=0.0)
        out = rule.process_issue(False, 0.0, False,
                                 retry=(True, 1.0, 0.02),
                                 record=(True, 1.0, 0.02))
        self.assertTrue(out["retry_refused"])
        self.assertEqual(out["origin"], "record")

    def test_unassessed_replaced_counts_correct(self):
        # baseline actually incorrect (g=0) but not assessed: credit
        # counts it correct, so a correct last attempt credits 0, not 1
        rule = me.LastPlaceRule(5.0)
        rule.process_issue(False, 0.0, False, record=(True, 1.0, 0.02),
                           replaced_assessed=False)
        # credit 0 (not 1): U ends at B - e, the uncredited gain stays held
        self.assertAlmostEqual(rule.record_account.U, 5.0 - 0.02, places=12)
        self.assertAlmostEqual(rule.record_account.Z, 0.0, places=12)
        self.assertAlmostEqual(rule.record_account.N, 0.98, places=12)

    def test_delayed_assessment_suspends_earlier(self):
        def made(immediate):
            rule = me.LastPlaceRule(5.0, assess_immediately=immediate)
            n = 0
            for _ in range(20):
                if rule.process_issue(False, 0.0, False,
                                      record=(True, -1.0, 0.02))["last_made"]:
                    n += 1
                else:
                    break
            return n
        self.assertLess(made(False), made(True))

    def test_two_accounts_sum_bound(self):
        rng = random.Random(9)
        rule = me.LastPlaceRule(5.0, retry_budget=3.0,
                                assess_immediately=False)
        for i in range(500):
            def att():
                r = rng.random()
                return (r < 0.5, 1.0 if r < 0.3 else -1.0, 0.02)
            rule.process_issue(False, 0.0, False, retry=att(), record=att())
            if i % 7 == 6:
                rule.assess_pending()
            self.assertGreaterEqual(rule.net_gain, -8.0 - 1e-9)


class TestSelectorAndGain(unittest.TestCase):
    def test_both_fail_tight(self):
        v = me.selector_values(0.0, (False, 0.0, 0.02), (False, 0.0, 0.05))
        self.assertAlmostEqual(v["oracle_gain"], 0.05, places=12)
        self.assertAlmostEqual(v["delta"], 0.0, places=12)

    def test_delta_zero_when_accepted_correct(self):
        v = me.selector_values(1.0, (True, 1.0, 0.02), (True, 1.0, 0.02))
        self.assertAlmostEqual(v["delta"], 0.0, places=12)
        self.assertLessEqual(v["oracle_gain"], 0.02 + 1e-12)

    def test_delta_false_acceptance(self):
        v = me.selector_values(0.0, (False, 0.0, 0.02), (True, -1.0, 0.02))
        self.assertAlmostEqual(v["delta"], 1.0, places=12)
        self.assertLessEqual(v["oracle_gain"], v["bound"] + 1e-12)

    def test_net_gain_v(self):
        self.assertAlmostEqual(me.net_gain_v(0.638, 0.014, 0.0, 1.0, 0.02),
                               0.604, places=12)
        self.assertAlmostEqual(me.net_gain_v(0.292, 0.354, 0.0, 1.0, 0.02),
                               -0.082, places=12)

    def test_break_even(self):
        p = me.break_even(-0.082, 0.604)
        self.assertAlmostEqual(p, 0.082 / 0.686, places=12)
        self.assertLess(-0.082 + (p - 0.01) * 0.686, 0.0)
        self.assertGreater(-0.082 + (p + 0.01) * 0.686, 0.0)

    def test_reward(self):
        self.assertEqual(me.solution_reward(True, False), 1.0)
        self.assertEqual(me.solution_reward(False, False), 0.0)
        self.assertEqual(me.solution_reward(False, True, penalty=2.0), -2.0)
        self.assertEqual(me.reserve(1.0), 2.0)


class TestValidation(unittest.TestCase):
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            me.PrepaidAccount(-1.0)
        with self.assertRaises(ValueError):
            me.PrepaidAccount(float("nan"))
        acc = me.PrepaidAccount(5.0)
        with self.assertRaises(ValueError):
            acc.try_start(-0.1, 2.0)
        with self.assertRaises(ValueError):
            acc.end_attempt(999, 0.02, False)
        aid = acc.try_start(0.05, 2.0)
        with self.assertRaises(ValueError):
            acc.end_attempt(aid, 0.02, True)  # missing reward_diff
        acc.end_attempt(aid, 0.02, False)
        with self.assertRaises(ValueError):
            acc.end_attempt(aid, 0.02, False)  # twice
        with self.assertRaises(ValueError):
            acc.assess(aid, 0.0)  # not pending
        with self.assertRaises(ValueError):
            me.net_gain_v(0.8, 0.5, 0.0)
        with self.assertRaises(ValueError):
            me.net_gain_v(1.5, 0.0, 0.0)
        with self.assertRaises(ValueError):
            me.LastPlaceRule(5.0, worst_harm=0.5, penalty=1.0)
        with self.assertRaises(ValueError):
            acc.external_harm(-1.0)
        with self.assertRaises(ValueError):
            me.selector_values(0.0, (True, 1.0, -0.02), (True, 1.0, 0.02))


class TestRandomInvariant(unittest.TestCase):
    def test_seeded_streams(self):
        rng = random.Random(1234)
        for _ in range(300):
            budget = rng.choice([2.05, 5.0, 10.0])
            acc = me.PrepaidAccount(budget)
            pending = []
            for _ in range(80):
                if pending and rng.random() < 0.4:
                    aid, d = pending.pop(0)
                    acc.assess(aid, d + rng.choice([0.0, 0.0, 1.0, -1.0]))
                else:
                    aid = acc.try_start(0.05, 2.0)
                    if aid is None:
                        continue
                    returned = rng.random() < 0.6
                    d = rng.choice([-2.0, -1.0, 0.0, 1.0])
                    acc.end_attempt(aid, rng.choice([0.02, 0.05, 0.2]),
                                    returned, d if returned else None)
                    if returned:
                        pending.append((aid, d))
                self.assertGreaterEqual(acc.U, -1e-12)
                self.assertLess(acc.invariant_error(), 1e-9)
                self.assertGreaterEqual(acc.bound_slack(), -1e-9)
                self.assertTrue(math.isfinite(acc.N))


if __name__ == "__main__":
    unittest.main(verbosity=2)
