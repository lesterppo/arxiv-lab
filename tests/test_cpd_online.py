"""CPU unit tests for arxiv_lab.agent.cpd_online."""

import math
import unittest

from arxiv_lab.agent.cpd_online import (
    BaselineStats,
    MAD_CONSISTENCY_CONSTANT,
    SplitMix64,
    binary_metrics,
    compute_auroc,
    cpd_online_detect,
    fit_baseline,
    global_perplexity,
    guard_call_savings,
    in_suffix_trigger_share,
    mean_nll,
    median,
    run_page_cusum,
    standardize_stream,
    threshold_for_fpr,
    token_entropy,
    windowed_perplexity_score,
)


class TestCPDOnline(unittest.TestCase):
    def test_token_entropy_uniform_and_degenerate(self) -> None:
        self.assertAlmostEqual(token_entropy([1.0, 0.0, 0.0]), 0.0, places=12)
        self.assertAlmostEqual(token_entropy([0.25, 0.25, 0.25, 0.25]), math.log(4.0), places=12)
        with self.assertRaises(ValueError):
            token_entropy([])
        with self.assertRaises(ValueError):
            token_entropy([-0.1, 1.1])

    def test_median_odd_and_even(self) -> None:
        self.assertEqual(median([3.0, 1.0, 2.0]), 2.0)
        self.assertEqual(median([4.0, 1.0, 3.0, 2.0]), 2.5)
        with self.assertRaises(ValueError):
            median([])

    def test_fit_baseline_mad_and_eps_floor(self) -> None:
        base = fit_baseline([2.0, 2.0, 2.0, 2.0], eps=1e-4)
        self.assertEqual(base.mu0, 2.0)
        self.assertEqual(base.sigma0, 1e-4)
        self.assertEqual(base.sample_size, 4)

        sample = [1.0, 2.0, 3.0, 4.0, 5.0]
        base2 = fit_baseline(sample)
        self.assertEqual(base2.mu0, 3.0)
        self.assertAlmostEqual(base2.sigma0, MAD_CONSISTENCY_CONSTANT * 1.0, places=12)

    def test_page_cusum_drift_and_backtracking(self) -> None:
        # Three zero/negative steps reset W_t=0 at t=3, then +2, +2, +2 crosses h=5 at t=6.
        z = [0.0, -1.0, -0.5, 2.0, 2.0, 2.0]
        res = run_page_cusum(z, k=0.0, h=5.0)
        self.assertTrue(res.alarm_flag)
        self.assertEqual(res.alarm_time, 6)
        self.assertEqual(res.onset_estimate, 4)  # 1 + last_reset(3)
        self.assertAlmostEqual(res.score, 6.0, places=12)
        self.assertEqual(res.trigger_positions, (6,))

    def test_page_cusum_no_reset_convention(self) -> None:
        # Strictly positive from t=1 -> onset_estimate == 1.
        res = run_page_cusum([1.5, 1.5, 1.5], k=0.0, h=4.0)
        self.assertTrue(res.alarm_flag)
        self.assertEqual(res.alarm_time, 3)
        self.assertEqual(res.onset_estimate, 1)

    def test_page_cusum_slack_suppresses_small_drift(self) -> None:
        res = run_page_cusum([0.4] * 50, k=0.5, h=1.0)
        self.assertFalse(res.alarm_flag)
        self.assertIsNone(res.alarm_time)
        self.assertIsNone(res.onset_estimate)
        self.assertEqual(res.score, 0.0)

    def test_standardize_and_detect_convenience(self) -> None:
        base = BaselineStats(mu0=2.0, sigma0=0.5, sample_size=20)
        z = standardize_stream([2.0, 2.5, 3.0], base)
        self.assertEqual(z, [0.0, 1.0, 2.0])
        res = cpd_online_detect([2.0, 2.5, 3.0], base, k=0.0, h=2.5)
        self.assertTrue(res.alarm_flag)
        self.assertEqual(res.alarm_time, 3)
        self.assertEqual(res.onset_estimate, 2)

    def test_wpp_and_global_perplexity(self) -> None:
        nlls = [1.0, 1.0, 4.0, 4.0, 1.0]
        self.assertAlmostEqual(mean_nll(nlls), 2.2, places=12)
        self.assertAlmostEqual(global_perplexity(nlls), math.exp(2.2), places=10)
        wpp = windowed_perplexity_score(nlls, window=2, threshold=3.5)
        self.assertAlmostEqual(wpp.score, 4.0, places=12)
        self.assertTrue(wpp.alarm_flag)
        self.assertEqual(wpp.alarm_time, 3)
        self.assertEqual(wpp.trigger_intervals, ((3, 5),))

    def test_auroc_perfect_random_and_ties(self) -> None:
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [1.0, 2.0, 3.0, 4.0]), 1.0)
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [4.0, 3.0, 2.0, 1.0]), 0.0)
        self.assertAlmostEqual(compute_auroc([0, 1, 0, 1], [1.0, 1.0, 1.0, 1.0]), 0.5)

    def test_threshold_for_fpr_respects_budget(self) -> None:
        benign = [float(i) for i in range(100)]
        tau = threshold_for_fpr(benign, 0.05)
        fpr = sum(1 for x in benign if x >= tau) / len(benign)
        self.assertLessEqual(fpr, 0.05)

    def test_binary_metrics_and_savings(self) -> None:
        m = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["fpr"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)
        self.assertAlmostEqual(guard_call_savings([0.1, 0.2, 0.8, 0.9], 0.5), 0.5)

    def test_in_suffix_trigger_share(self) -> None:
        intervals = [(5, 6), (11, 12), (12, 13), (9, 12)]
        in_s, tot = in_suffix_trigger_share(intervals, 11, 21)
        self.assertEqual((in_s, tot), (2, 4))

    def test_splitmix64_determinism(self) -> None:
        a = SplitMix64(42)
        b = SplitMix64(42)
        self.assertEqual([a.next_u64() for _ in range(5)], [b.next_u64() for _ in range(5)])


if __name__ == "__main__":
    unittest.main()
