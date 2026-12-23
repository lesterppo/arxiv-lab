"""CPU unit tests for arxiv_lab.agent.certifiable_progress (arXiv:2612.36344)."""

import math
import unittest

from arxiv_lab.agent.certifiable_progress import (
    SplitMix64,
    certify_hierarchical,
    chernoff_kl_lower_bound,
    chernoff_kl_paired_lower_bound,
    generate_parity_case,
    kl_bernoulli,
    max_selection_bits,
    min_certifiable_uniform_gain,
    selection_penalty,
    waudby_smith_ramdas_betting_lower_bound,
)


class TestCertifiableProgress(unittest.TestCase):
    def test_kl_bernoulli_properties(self) -> None:
        self.assertEqual(kl_bernoulli(0.5, 0.5), 0.0)
        self.assertEqual(kl_bernoulli(0.0, 0.0), 0.0)
        self.assertEqual(kl_bernoulli(1.0, 1.0), 0.0)
        self.assertTrue(math.isinf(kl_bernoulli(0.5, 0.0)))
        self.assertTrue(math.isinf(kl_bernoulli(0.5, 1.0)))
        self.assertAlmostEqual(kl_bernoulli(1.0, 0.5), math.log(2.0), places=12)
        self.assertAlmostEqual(kl_bernoulli(0.0, 0.5), math.log(2.0), places=12)

    def test_paper_snippet_mean_0_6_anchor(self) -> None:
        """Matches paper snippet: mean 0.6 certifies 0.546 (500 tasks), 0.263 (12 repos)."""
        lb_500 = chernoff_kl_lower_bound(0.6, n=500, delta=0.05, b_bits=0.0)
        lb_12 = chernoff_kl_lower_bound(0.6, n=12, delta=0.05, b_bits=0.0)
        self.assertAlmostEqual(lb_500, 0.546, places=3)
        self.assertAlmostEqual(lb_12, 0.263, places=3)

    def test_paired_all_ones_closed_form(self) -> None:
        """Matches Theorem 7(b) snippet: all-ones sample equals 2*exp(-c) - 1."""
        for n in (12, 41, 72, 240):
            for b in (0.0, 4.0, 7.51, 8.0, 15.0):
                diffs = [1.0] * n
                c = selection_penalty(n, delta=0.05, b_bits=b)
                expected = 2.0 * math.exp(-c) - 1.0
                actual = chernoff_kl_paired_lower_bound(diffs, delta=0.05, b_bits=b)
                self.assertAlmostEqual(actual, expected, places=12)

    def test_selection_bit_capacity_swe_verified(self) -> None:
        """At n=12, delta=0.05: b=7.51 (log2 182) is inside b_max, b=8.0 is outside."""
        b_max = max_selection_bits(12, delta=0.05)
        self.assertAlmostEqual(b_max, 12.0 - math.log2(20.0), places=12)
        self.assertLess(math.log2(182.0), b_max)
        self.assertGreater(8.0, b_max)
        self.assertIsNotNone(min_certifiable_uniform_gain(12, delta=0.05, b_bits=7.51))
        self.assertIsNone(min_certifiable_uniform_gain(12, delta=0.05, b_bits=8.0))
        self.assertIsNone(min_certifiable_uniform_gain(12, delta=0.05, b_bits=15.0))

    def test_monotonicity_in_selection_bits_and_n(self) -> None:
        diffs = [0.6] * 24
        prev = chernoff_kl_paired_lower_bound(diffs, delta=0.05, b_bits=0.0)
        for b in (2.0, 4.0, 8.0, 12.0):
            cur = chernoff_kl_paired_lower_bound(diffs, delta=0.05, b_bits=b)
            self.assertLessEqual(cur, prev)
            prev = cur

        lb_small = chernoff_kl_paired_lower_bound([0.5] * 12, delta=0.05, b_bits=4.0)
        lb_large = chernoff_kl_paired_lower_bound([0.5] * 72, delta=0.05, b_bits=4.0)
        self.assertGreater(lb_large, lb_small)

    def test_betting_bound_validity_and_monotonicity(self) -> None:
        diffs = [0.8] * 40
        lb0 = waudby_smith_ramdas_betting_lower_bound(diffs, delta=0.05, b_bits=0.0)
        lb4 = waudby_smith_ramdas_betting_lower_bound(diffs, delta=0.05, b_bits=4.0)
        lb15 = waudby_smith_ramdas_betting_lower_bound(diffs, delta=0.05, b_bits=15.0)
        self.assertLessEqual(lb0, 0.8 + 1e-9)
        self.assertGreaterEqual(lb0, lb4)
        self.assertGreaterEqual(lb4, lb15)
        self.assertGreater(lb0, 0.0)

    def test_hierarchical_report_structure(self) -> None:
        # 72 tasks concentrated in 6 environments vs spread across 24 environments
        data_6 = {f"env_{i}": [0.4] * 12 for i in range(6)}
        data_24 = {f"env_{i}": [0.4] * 3 for i in range(24)}
        rep_6 = certify_hierarchical(data_6, delta=0.05, b_bits=4.0)
        rep_24 = certify_hierarchical(data_24, delta=0.05, b_bits=4.0)
        self.assertEqual(rep_6.num_tasks, 72)
        self.assertEqual(rep_24.num_tasks, 72)
        self.assertAlmostEqual(rep_6.task_kl_lower, rep_24.task_kl_lower, places=12)
        self.assertGreater(rep_24.env_kl_lower, rep_6.env_kl_lower)

    def test_splitmix64_determinism(self) -> None:
        r1 = SplitMix64(261236344)
        r2 = SplitMix64(261236344)
        for _ in range(10):
            self.assertEqual(generate_parity_case(r1), generate_parity_case(r2))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            selection_penalty(0)
        with self.assertRaises(ValueError):
            chernoff_kl_lower_bound(1.2, 10)
        with self.assertRaises(ValueError):
            chernoff_kl_paired_lower_bound([])
        with self.assertRaises(ValueError):
            chernoff_kl_paired_lower_bound([1.5], bound=1.0)
        with self.assertRaises(ValueError):
            waudby_smith_ramdas_betting_lower_bound([0.1], delta=0.0)


if __name__ == "__main__":
    unittest.main()
