"""Deterministic CPU unit tests for S1bylSense (arXiv:2612.39510)."""

from __future__ import annotations

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.s1bylsense import (
    asymmetric_regret_bound,
    brier_decomposition_grouped,
    canonical_parity_lines,
    compute_cutoff,
    estimated_invest,
    expected_improvement,
    expected_loss_reduction,
    gate_step,
    net_return,
    oracle_invest,
    parity_fnv1a_hex,
    pointwise_regret,
    schervish_integrated_regret,
    should_finalize,
    simulate_grounding_episode,
    stopping_thresholds,
)


class TestS1bylSense(unittest.TestCase):
    def test_expected_improvement_and_cutoff(self) -> None:
        self.assertAlmostEqual(expected_improvement(0.0, 0.4, 0.1), 0.4, places=12)
        self.assertAlmostEqual(expected_improvement(1.0, 0.4, 0.1), -0.1, places=12)
        self.assertAlmostEqual(expected_improvement(0.8, 0.4, 0.1), 0.0, places=12)
        self.assertAlmostEqual(compute_cutoff(0.4, 0.1, 0.0), 0.8, places=12)
        self.assertAlmostEqual(compute_cutoff(0.4, 0.1, 0.15), 0.5, places=12)
        with self.assertRaises(ValueError):
            compute_cutoff(0.0, 0.0, 0.1)

    def test_pointwise_regret_bounds(self) -> None:
        rng = random.Random(42)
        for _ in range(2000):
            p = rng.random()
            ph = rng.random()
            a = rng.uniform(0.01, 1.0)
            b = rng.uniform(0.0, 1.0)
            lam = rng.uniform(0.0, 1.5 * a)
            reg = pointwise_regret(p, ph, a, b, lam)
            bound = (a + b) * abs(p - ph)
            self.assertGreaterEqual(reg, -1e-12)
            self.assertLessEqual(reg, bound + 1e-12)
            if lam > a:
                self.assertEqual(reg, 0.0)

    def test_net_return_oracle_dominates(self) -> None:
        rng = random.Random(99)
        probs = [rng.random() for _ in range(500)]
        p_hats = [min(1.0, max(0.0, p + rng.gauss(0.0, 0.15))) for p in probs]
        a, b, lam = 0.5, 0.2, 0.1
        pi_star = [oracle_invest(p, a, b, lam) for p in probs]
        pi_hat = [estimated_invest(ph, a, b, lam) for ph in p_hats]
        j_star = net_return(probs, pi_star, a, b, lam)
        j_hat = net_return(probs, pi_hat, a, b, lam)
        mae = sum(abs(p - ph) for p, ph in zip(probs, p_hats)) / len(probs)
        rmse = math.sqrt(sum((p - ph) ** 2 for p, ph in zip(probs, p_hats)) / len(probs))
        self.assertGreaterEqual(j_star - j_hat, -1e-12)
        self.assertLessEqual(j_star - j_hat, (a + b) * mae + 1e-12)
        self.assertLessEqual(mae, rmse + 1e-12)

    def test_brier_decomposition_exact(self) -> None:
        rng = random.Random(7)
        levels = [0.1, 0.3, 0.5, 0.7, 0.9]
        p_hat = [rng.choice(levels) for _ in range(1000)]
        true_p = [min(1.0, max(0.0, ph + rng.gauss(0.0, 0.12))) for ph in p_hat]
        d = brier_decomposition_grouped(true_p, p_hat)
        self.assertLess(d["decomp_error"], 1e-12)
        self.assertLess(d["mse_sum_error"], 1e-12)
        self.assertLess(d["resolution_var_error"], 1e-12)

    def test_schervish_identity(self) -> None:
        rng = random.Random(123)
        true_p = [rng.random() for _ in range(200)]
        p_hat = [min(1.0, max(0.0, p + rng.gauss(0.0, 0.2))) for p in true_p]
        res = schervish_integrated_regret(true_p, p_hat, a=0.6, b=0.2, grid_steps=1500)
        self.assertLess(res["rel_error"], 0.01)

    def test_stopping_thresholds_and_loss_reduction(self) -> None:
        rng = random.Random(321)
        for _ in range(1000):
            a = rng.uniform(0.05, 1.0)
            b = rng.uniform(0.0, 1.0)
            ap = rng.uniform(0.2, 5.0)
            am = rng.uniform(0.2, 5.0)
            lam = rng.uniform(0.0, 0.8)
            s = rng.random()
            tp, tm = stopping_thresholds(a, b, ap, am, lam)
            for vt in (1, -1):
                lhs = expected_loss_reduction(vt, s, a, b, ap, am) <= lam + 1e-12
                rhs = should_finalize(vt, s, tp, tm)
                # Guard exact floating boundary tie
                if abs(expected_loss_reduction(vt, s, a, b, ap, am) - lam) > 1e-10:
                    self.assertEqual(lhs, rhs)
            bound = asymmetric_regret_bound(0.1, a, b, ap, am)
            self.assertGreater(bound, 0.0)

    def test_threshold_monotonicity_and_crossing_edge_case(self) -> None:
        tp1, tm1 = stopping_thresholds(0.4, 0.1, 1.5, 1.0, 0.05)
        tp2, tm2 = stopping_thresholds(0.4, 0.1, 1.5, 1.0, 0.20)
        self.assertLess(tp2, tp1)
        self.assertGreater(tm2, tm1)
        # When lambda is high enough, theta_minus can exceed theta_plus
        tp_hi, tm_hi = stopping_thresholds(0.4, 0.1, 1.0, 1.0, 0.35)
        self.assertGreater(tm_hi, tp_hi)

        # Alpha+ raises both thresholds; alpha- lowers both
        tp_a1, tm_a1 = stopping_thresholds(0.4, 0.1, 1.0, 1.0, 0.05)
        tp_a2, tm_a2 = stopping_thresholds(0.4, 0.1, 3.0, 1.0, 0.05)
        self.assertGreater(tp_a2, tp_a1)
        self.assertGreater(tm_a2, tm_a1)
        tp_m2, tm_m2 = stopping_thresholds(0.4, 0.1, 1.0, 3.0, 0.05)
        self.assertLess(tp_m2, tp_a1)
        self.assertLess(tm_m2, tm_a1)

    def test_gate_step_pretest_and_early_reject(self) -> None:
        # Syntactically broken draft at t=0 must ALWAYS route to S2
        self.assertEqual(gate_step(0, False, 1, 0.01, 0.8, 0.2, 4), "invest_s2")
        self.assertEqual(gate_step(0, False, 1, 0.99, 0.8, 0.2, 4), "invest_s2")
        # Valid pre-test with low S1 score triggers early reject
        self.assertEqual(gate_step(0, True, 1, 0.15, 0.8, 0.2, 4), "early_reject")
        # Valid pre-test with high S1 score finalizes accept
        self.assertEqual(gate_step(0, True, 1, 0.85, 0.8, 0.2, 4), "finalize_accept")
        # Middle band invests S2
        self.assertEqual(gate_step(0, True, 1, 0.50, 0.8, 0.2, 4), "invest_s2")
        # At cap, force finalize in direction of v_t
        self.assertEqual(gate_step(4, True, 1, 0.50, 0.8, 0.2, 4), "finalize_accept")
        self.assertEqual(gate_step(4, True, -1, 0.50, 0.8, 0.2, 4), "finalize_reject")

    def test_simulation_and_parity_digest_determinism(self) -> None:
        ep1 = simulate_grounding_episode(200, 1234, "s1bylsense")
        ep2 = simulate_grounding_episode(200, 1234, "s1bylsense")
        self.assertEqual(ep1, ep2)
        self.assertEqual(ep1.pretest_bypasses, 0)

        d1 = parity_fnv1a_hex(canonical_parity_lines(20261224, 100))
        d2 = parity_fnv1a_hex(canonical_parity_lines(20261224, 100))
        self.assertEqual(d1, d2)
        self.assertEqual(len(d1), 16)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestS1bylSense)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
