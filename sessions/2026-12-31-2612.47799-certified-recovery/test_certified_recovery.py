"""Unit tests for certified_recovery (arXiv:2612.47799). Stdlib unittest."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from certified_recovery import (  # noqa: E402
    all_actions, all_plans, belief_lh, plan_valid_bruteforce,
    plan_valid_criterion, plan_valid_world, projection, simulate,
    solve_bruteforce, solve_lh, valid_worlds_mask,
)


class TestSimulate(unittest.TestCase):
    def test_u_appends_and_duplicates(self):
        counts, ok = simulate(((0b01, 0),), 0b01, 2)
        self.assertEqual(counts, (2, 0))
        self.assertFalse(ok)

    def test_g_is_idempotent_guard(self):
        counts, ok = simulate(((0, 0b01), (0, 0b01)), 0b01, 2)
        self.assertEqual(counts, (1, 0))
        self.assertTrue(ok)

    def test_ug_valid_gu_invalid_t14(self):
        ug = ((0b1, 0), (0, 0b1))
        gu = ((0, 0b1), (0b1, 0))
        self.assertTrue(plan_valid_world(ug, 0, 1))
        self.assertFalse(plan_valid_world(gu, 0, 1))
        self.assertFalse(plan_valid_world(gu, 1, 1))

    def test_disjoint_enforced(self):
        with self.assertRaises(ValueError):
            simulate(((0b1, 0b1),), 0, 1)

    def test_empty_belief_rejected(self):
        with self.assertRaises(ValueError):
            plan_valid_bruteforce((), [], 2)
        with self.assertRaises(ValueError):
            belief_lh([], 2)


class TestCriterion(unittest.TestCase):
    def test_intro_example_guarded_singles_zero_reads(self):
        # Paper intro case 4: |w*|=2 of 4, shared guards -> 0 reads.
        belief = [w for w in range(16) if bin(w).count("1") == 2]
        plan = tuple((0, 1 << e) for e in range(4))
        lo, hi = belief_lh(belief, 4)
        self.assertEqual((lo, hi), (0, 0b1111))
        self.assertTrue(plan_valid_bruteforce(plan, belief, 4))
        self.assertTrue(plan_valid_criterion(plan, lo, hi, 4))

    def test_intro_example_unconditional_singles_impossible(self):
        belief = [w for w in range(16) if bin(w).count("1") == 2]
        catalog = [(1 << e, 0) for e in range(4)]
        lo, hi = belief_lh(belief, 4)
        self.assertIsNone(solve_lh(catalog, lo, hi, 4))

    def test_projection(self):
        plan = ((0b01, 0b10), (0, 0b01), (0b10, 0))
        self.assertEqual(projection(plan, 0), "UG")
        self.assertEqual(projection(plan, 1), "GU")

    def test_singleton_decomposition_matches_direct(self):
        rng = random.Random(7)
        for _ in range(500):
            n = rng.randint(1, 6)
            belief = [rng.randrange(1 << n)
                      for _ in range(rng.randint(1, 8))]
            plan = tuple(rng.choice(all_actions(n))
                         for _ in range(rng.randint(0, 4)))
            s = valid_worlds_mask(plan, n)
            via_singletons = all((s >> w) & 1 for w in belief)
            self.assertEqual(via_singletons,
                             plan_valid_bruteforce(plan, belief, n))

    def test_criterion_matches_brute_random(self):
        rng = random.Random(11)
        for _ in range(1000):
            n = rng.randint(1, 8)
            belief = [rng.randrange(1 << n)
                      for _ in range(rng.randint(1, 10))]
            plan = tuple(rng.choice(all_actions(n))
                         for _ in range(rng.randint(0, 5)))
            lo, hi = belief_lh(belief, n)
            self.assertEqual(plan_valid_bruteforce(plan, belief, n),
                             plan_valid_criterion(plan, lo, hi, n))


class TestSolver(unittest.TestCase):
    def test_already_complete(self):
        self.assertEqual(solve_lh([(0b1, 0)], 0b1, 0b1, 1), ())

    def test_u_blocked_by_h(self):
        # e possibly done (in H) -> U inadmissible, no other action.
        self.assertIsNone(solve_lh([(0b1, 0)], 0, 0b1, 1))
        self.assertEqual(solve_lh([(0b1, 0)], 0, 0, 1), (0,))

    def test_prop1_non_helly(self):
        catalog = [(1 << i, 0b111 ^ (1 << i)) for i in range(3)]
        belief = [0b001, 0b010, 0b100]
        lo, hi = belief_lh(belief, 3)
        self.assertIsNone(solve_lh(catalog, lo, hi, 3))
        self.assertIsNone(solve_bruteforce(catalog, belief, 3, 4))
        for drop in range(3):
            sub = [w for j, w in enumerate(belief) if j != drop]
            slo, shi = belief_lh(sub, 3)
            plan = solve_lh(catalog, slo, shi, 3)
            self.assertIsNotNone(plan)
            self.assertEqual(len(plan), 1)

    def test_solver_agrees_bruteforce_small_exhaustive(self):
        n = 3
        catalog = [(0b001, 0b110), (0b010, 0), (0, 0b100), (0b100, 0b001)]
        for b in range(1, 1 << (1 << n)):
            belief = [w for w in range(1 << n) if (b >> w) & 1]
            lo, hi = belief_lh(belief, n)
            a = solve_lh(catalog, lo, hi, n)
            c = solve_bruteforce(catalog, belief, n, max_depth=n)
            self.assertEqual(a is None, c is None)
            if a is not None:
                self.assertEqual(len(a), len(c))

    def test_all_actions_plans_counts(self):
        self.assertEqual(len(all_actions(3)), 27)
        self.assertEqual(len(all_plans(all_actions(3), 2)), 757)


if __name__ == "__main__":
    unittest.main(verbosity=2)
