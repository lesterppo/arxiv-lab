"""Unit tests, adversarial edge cases, and >=12,000-case invariant sweep for arXiv:2612.49782."""

from __future__ import annotations

import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import memory_instability as mi
import experiment


class TestMemoryInstability(unittest.TestCase):
    def test_eq1_to_eq3_exact_identities(self) -> None:
        # Constant identical labels => cross=0, same=0, d=0
        a = [2, 2, 2, 2, 2]
        b = [2, 2, 2, 2, 2]
        self.assertEqual(mi.cross_condition_disagreement(a, b), 0.0)
        self.assertEqual(mi.same_memory_disagreement(a, b), 0.0)
        self.assertEqual(mi.target_contrast(a, b), 0.0)

        # Constant opposite labels => cross=1, same=0, d=1
        c = [0, 0, 0, 0, 0]
        d = [1, 1, 1, 1, 1]
        self.assertEqual(mi.cross_condition_disagreement(c, d), 1.0)
        self.assertEqual(mi.same_memory_disagreement(c, d), 0.0)
        self.assertEqual(mi.target_contrast(c, d), 1.0)

        # Pure symmetric noise: A=[0,0,1,1], B=[0,0,1,1]
        # cross = 8/16 = 0.5, within = 4/6 = 2/3, d = 0.5 - 2/3 = -1/6
        e = [0, 0, 1, 1]
        self.assertAlmostEqual(mi.cross_condition_disagreement(e, e), 0.5, places=12)
        self.assertAlmostEqual(mi.same_memory_disagreement(e, e), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(mi.target_contrast(e, e), -1.0 / 6.0, places=12)

    def test_symmetry_and_validation(self) -> None:
        a = [0, 1, 0, 2, 1]
        b = [1, 1, 2, 0, 1]
        self.assertAlmostEqual(
            mi.cross_condition_disagreement(a, b),
            mi.cross_condition_disagreement(b, a),
            places=12,
        )
        self.assertAlmostEqual(
            mi.same_memory_disagreement(a, b),
            mi.same_memory_disagreement(b, a),
            places=12,
        )
        with self.assertRaises(ValueError):
            mi.cross_condition_disagreement([], [1])
        with self.assertRaises(ValueError):
            mi.same_memory_disagreement([1], [1, 2])

    def test_matched_repeat_estimator(self) -> None:
        targets_a = [[0, 0], [0, 1], [1, 1]]
        targets_b = [[1, 1], [1, 1], [1, 1]]
        mc, ms, md, vuln = mi.matched_repeat_delta(targets_a, targets_b)
        self.assertAlmostEqual(mc, (1.0 + 0.5 + 0.0) / 3.0, places=12)
        self.assertAlmostEqual(ms, (0.0 + 0.5 + 0.0) / 3.0, places=12)
        self.assertAlmostEqual(md, mc - ms, places=12)
        self.assertEqual(vuln, [True, False, False])

    def test_hypergeometric_edge_cases(self) -> None:
        # Zero draws or zero positives
        self.assertEqual(mi.exact_hypergeometric_tail(10, 0, 3, 0), 1.0)
        self.assertEqual(mi.exact_hypergeometric_tail(10, 0, 3, 1), 0.0)
        # Perfect overlap possible
        self.assertAlmostEqual(mi.exact_hypergeometric_tail(5, 5, 3, 3), 1.0, places=12)
        # Obs exceeds min(k_a, k_b)
        self.assertEqual(mi.exact_hypergeometric_tail(10, 2, 3, 3), 0.0)

    def test_paper_table4_convolution_exactness(self) -> None:
        pmf = mi.convolution_pmf_from_table(mi.PAPER_TABLE4_TAU05)
        self.assertAlmostEqual(sum(pmf), 1.0, places=12)
        obs, exp, enr, p = mi.exact_category_convolution_pvalue_from_table(
            mi.PAPER_TABLE4_TAU05
        )
        self.assertEqual(obs, 13)
        self.assertAlmostEqual(exp, 3.347, delta=0.002)
        self.assertAlmostEqual(enr, 3.88, delta=0.02)
        self.assertLess(abs(p - 9.35e-9) / 9.35e-9, 0.05)

    def test_paper_table_c3_convolution_exactness(self) -> None:
        pmf = mi.convolution_pmf_from_table(mi.PAPER_TABLE_C3_RETRIEVER)
        self.assertAlmostEqual(sum(pmf), 1.0, places=12)
        obs, exp, enr, p = mi.exact_category_convolution_pvalue_from_table(
            mi.PAPER_TABLE_C3_RETRIEVER
        )
        self.assertEqual(obs, 11)
        self.assertAlmostEqual(exp, 2.009, delta=0.002)
        self.assertAlmostEqual(enr, 5.48, delta=0.02)
        self.assertLess(abs(p - 1.01e-8) / 1.01e-8, 0.05)

    def test_mcnemar_and_spearman(self) -> None:
        self.assertEqual(mi.mcnemar_chi2_cc(0, 0), 0.0)
        self.assertAlmostEqual(mi.mcnemar_chi2_cc(27, 27), 1.0 / 54.0, places=12)
        self.assertAlmostEqual(mi.spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=12)
        self.assertAlmostEqual(mi.spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=12)
        self.assertEqual(mi.spearman_rho([5, 5, 5], [1, 2, 3]), 0.0)

    def test_cosine_and_retrieve_topk_exclude(self) -> None:
        bank = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]]
        top2 = mi.retrieve_topk([1.0, 0.0], bank, k=2, exclude_idx=0)
        self.assertEqual(top2, [1, 2])
        self.assertEqual(mi.cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)

    def test_randomized_invariant_sweep_12000(self) -> None:
        rng = random.Random(20270199)
        for case in range(12_000):
            r = 2 + (case % 5)  # 2..6 repeats
            k_lbl = 2 + (case % 8)  # 2..9 labels
            a = [rng.randrange(k_lbl) for _ in range(r)]
            b = [rng.randrange(k_lbl) for _ in range(r)]
            dc = mi.cross_condition_disagreement(a, b)
            ds = mi.same_memory_disagreement(a, b)
            di = mi.target_contrast(a, b)
            self.assertGreaterEqual(dc, 0.0)
            self.assertLessEqual(dc, 1.0)
            self.assertGreaterEqual(ds, 0.0)
            self.assertLessEqual(ds, 1.0)
            self.assertAlmostEqual(di, dc - ds, places=12)
            self.assertGreaterEqual(di, -1.0)
            self.assertLessEqual(di, 1.0)
            # Symmetry
            self.assertAlmostEqual(dc, mi.cross_condition_disagreement(b, a), places=12)
            self.assertAlmostEqual(ds, mi.same_memory_disagreement(b, a), places=12)
            # Every 400th case check hypergeometric PMF normalization + tail monotonicity
            if case % 400 == 0:
                n = 10 + rng.randrange(30)
                ka = rng.randrange(n + 1)
                kb = rng.randrange(n + 1)
                pmf = mi.hypergeometric_pmf(n, ka, kb)
                self.assertAlmostEqual(sum(pmf), 1.0, places=10)
                p_prev = 1.0
                for obs in range(0, min(ka, kb) + 2):
                    p_cur = mi.exact_hypergeometric_tail(n, ka, kb, obs)
                    self.assertGreaterEqual(p_cur, 0.0)
                    self.assertLessEqual(p_cur, 1.0)
                    self.assertLessEqual(p_cur, p_prev + 1e-12)
                    p_prev = p_cur

    def test_determinism_rerun(self) -> None:
        r1 = json.dumps(experiment.run_experiment(), sort_keys=True)
        r2 = json.dumps(experiment.run_experiment(), sort_keys=True)
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
