"""Unit tests for budgeted policy leases (arXiv:2612.41317)."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism import (ALLOW, DENY, ABSTAIN, apply_updates, certify,
                       effective_state, objective, solve_branch_bound,
                       solve_bruteforce, solve_chain_dp, solve_greedy,
                       true_verdict)


class TestCertify(unittest.TestCase):
    def test_vacuous_allow(self):
        self.assertEqual(certify((), {}), ALLOW)
        self.assertEqual(certify((), {}, now=99, expiry=10), ALLOW)

    def test_allow_requires_full_coverage_matching(self):
        self.assertEqual(certify(((0, 1), (1, 0)), {0: 1, 1: 0}), ALLOW)
        self.assertEqual(certify(((0, 1), (1, 0)), {0: 1}), ABSTAIN)
        self.assertEqual(certify(((0, 1),), {}), ABSTAIN)

    def test_deny_requires_full_coverage(self):
        # symmetric coverage: one opposite lease is not enough to certify
        self.assertEqual(certify(((0, 0), (1, 0)), {0: 1}), ABSTAIN)
        self.assertEqual(certify(((0, 0), (1, 0)), {0: 1, 1: 0}), DENY)
        self.assertEqual(certify(((0, 0),), {0: 1}), DENY)

    def test_contradictory_literals(self):
        lits = ((0, 0), (0, 1))
        self.assertEqual(true_verdict(lits, (0,)), DENY)
        self.assertEqual(certify(lits, {0: 0}), DENY)
        self.assertEqual(certify(lits, {0: 1}), DENY)
        self.assertEqual(certify(lits, {}), ABSTAIN)

    def test_duplicate_literals(self):
        self.assertEqual(certify(((0, 1), (0, 1)), {0: 1}), ALLOW)

    def test_expiry_boundary(self):
        self.assertEqual(certify(((0, 1),), {0: 1}, now=9, expiry=10), ALLOW)
        self.assertEqual(certify(((0, 1),), {0: 1}, now=10, expiry=10),
                         ABSTAIN)

    def test_committed_value_may_differ_from_state(self):
        # lease commits module 0 to 0 although current state is 1
        self.assertEqual(certify(((0, 0),), {0: 0}), ALLOW)
        self.assertEqual(effective_state((1, 1), {0: 0}), (0, 1))


class TestUpdates(unittest.TestCase):
    def test_blocked_conflicting_update(self):
        new, blocked = apply_updates((1, 0), {0: 1}, [(0, 0), (1, 1)])
        self.assertEqual(new, (1, 1))
        self.assertEqual(blocked, 1)

    def test_consistent_update_not_blocked(self):
        new, blocked = apply_updates((1,), {0: 0}, [(0, 0)])
        self.assertEqual((new, blocked), ((0,), 0))

    def test_expired_lease_does_not_block(self):
        new, blocked = apply_updates((1,), {0: 1}, [(0, 0)], now=10,
                                     expiry=10)
        self.assertEqual((new, blocked), ((0,), 0))


class TestSolvers(unittest.TestCase):
    def test_zero_budget(self):
        sol = solve_bruteforce((1, 0), [(((0, 1),), 5)], (1, 1), 0, 2, 1, 1)
        self.assertEqual(sol["leases"], {})
        self.assertEqual(sol["value"], 0)

    def test_zero_max_leases(self):
        sol = solve_bruteforce((1,), [(((0, 1),), 5), ((), 3)], (1,), 9, 0,
                               2, 1)
        self.assertEqual(sol["value"], 6)  # vacuous proposal only
        self.assertEqual(sol["cert_allow"], 1)

    def test_unaffordable_never_selected(self):
        sol = solve_bruteforce((1, 1), [(((0, 1),), 9), (((1, 1),), 1)],
                               (5, 1), 3, 2, 1, 1)
        # alpha=beta: lease-to-0 certifies DENY for same value, lex wins
        self.assertEqual(sol["leases"], {1: 0})

    def test_flexibility_floor_binds(self):
        props = [(((i, 1),), 10 - i) for i in range(4)]
        sol = solve_bruteforce((1, 1, 1, 1), props, (1, 1, 1, 1), 99, 2,
                               1, 1)
        self.assertEqual(len(sol["leases"]), 2)
        self.assertEqual(sol["value"], 19)

    def test_deny_weighted_prefers_deny_certification(self):
        state = (1, 1)
        props = [(((0, 0),), 5), (((0, 1),), 5), (((1, 1),), 4)]
        sol = solve_bruteforce(state, props, (1, 1), 1, 2, 1, 8)
        # lease module 0 to 1: certifies DENY on first (beta*5) + ALLOW
        # on second (alpha*5) = 45, beating lease-to-0 (5 + 40 = 45 tie,
        # canonical encoding (1,0) < (2,0) wins)
        self.assertEqual(sol["value"], 45)
        self.assertEqual(sol["encoding"], (1, 0))
        self.assertEqual(sol["cert_deny"], 1)
        self.assertEqual(sol["cert_allow"], 1)

    def test_canonical_tiebreak(self):
        props = [(((0, 1),), 5), (((1, 1),), 5)]
        for solver in (solve_bruteforce, solve_branch_bound, solve_chain_dp):
            sol = solver((1, 1), props, (1, 1), 1, 2, 1, 1)
            # lease-to-0 (DENY) ties lease-to-1 (ALLOW) at alpha=beta;
            # lex smallest encoding wins
            self.assertEqual(sol["encoding"], (0, 1), solver.__name__)

    def test_chain_dp_rejects_nonadjacent(self):
        with self.assertRaises(ValueError):
            solve_chain_dp((1, 1, 1), [(((0, 1), (2, 1)), 1)], (1, 1, 1),
                           3, 3, 1, 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            solve_bruteforce((2,), [], (1,), 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            solve_bruteforce((1,), [(((0, 1),), 0)], (1,), 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            solve_bruteforce((1,), [], (0,), 1, 1, 1, 1)

    def test_solvers_agree_random(self):
        rng = random.Random(7)
        for _ in range(120):
            m = rng.randint(2, 7)
            state = tuple(rng.randint(0, 1) for _ in range(m))
            costs = tuple(rng.randint(1, 3) for _ in range(m))
            props = []
            for _ in range(rng.randint(1, 25)):
                i = rng.randrange(m)
                mods = [i] if i == m - 1 or rng.random() < 0.5 else [i, i + 1]
                props.append((tuple((mod, rng.randint(0, 1)) for mod in mods),
                              rng.randint(1, 5)))
            args = (state, props, costs, rng.randint(0, 8), rng.randint(0, m),
                    rng.choice([1, 3]), rng.choice([1, 8]))
            bf = solve_bruteforce(*args)
            self.assertEqual(solve_branch_bound(*args)["encoding"],
                             bf["encoding"])
            self.assertEqual(solve_chain_dp(*args)["encoding"],
                             bf["encoding"])
            self.assertLessEqual(solve_greedy(*args)["value"], bf["value"])

    def test_objective_counts(self):
        value, allow, deny = objective(
            [(((0, 1),), 2), (((1, 1),), 3), (((0, 1), (1, 0)), 4)],
            {0: 1, 1: 0}, 3, 10)
        self.assertEqual((value, allow, deny), (3 * 2 + 10 * 3 + 3 * 4, 2, 1))


if __name__ == "__main__":
    unittest.main(verbosity=1)
