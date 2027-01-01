"""CPU tests for graduated src/arxiv_lab/agent/memory_instability.py (arXiv:2612.49782)."""

from __future__ import annotations

import os
import random
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from arxiv_lab.agent import memory_instability as mi


class TestMemoryInstabilityCPU(unittest.TestCase):
    def test_exact_identities(self) -> None:
        a = [2, 2, 2, 2, 2]
        b = [1, 1, 1, 1, 1]
        self.assertEqual(mi.target_contrast(a, a), 0.0)
        self.assertEqual(mi.target_contrast(a, b), 1.0)
        self.assertAlmostEqual(
            mi.cross_condition_disagreement(a, b),
            mi.cross_condition_disagreement(b, a),
            places=12,
        )

    def test_paper_tables_exact_convolution(self) -> None:
        obs4, exp4, enr4, p4 = mi.exact_category_convolution_pvalue_from_table(
            mi.PAPER_TABLE4_TAU05
        )
        self.assertEqual(obs4, 13)
        self.assertAlmostEqual(exp4, 3.347, delta=0.002)
        self.assertAlmostEqual(enr4, 3.88, delta=0.02)
        self.assertLess(abs(p4 - 9.35e-9) / 9.35e-9, 0.05)

        obsc3, expc3, enrc3, pc3 = mi.exact_category_convolution_pvalue_from_table(
            mi.PAPER_TABLE_C3_RETRIEVER
        )
        self.assertEqual(obsc3, 11)
        self.assertAlmostEqual(expc3, 2.009, delta=0.002)
        self.assertAlmostEqual(enrc3, 5.48, delta=0.02)
        self.assertLess(abs(pc3 - 1.01e-8) / 1.01e-8, 0.05)

    def test_mcnemar_edwards_cc(self) -> None:
        self.assertEqual(mi.mcnemar_chi2_cc(0, 0), 0.0)
        self.assertAlmostEqual(mi.mcnemar_chi2_cc(27, 27), 1.0 / 54.0, places=12)

    def test_small_invariant_sweep(self) -> None:
        rng = random.Random(42)
        for _ in range(1000):
            a = [rng.randrange(5) for _ in range(5)]
            b = [rng.randrange(5) for _ in range(5)]
            dc = mi.cross_condition_disagreement(a, b)
            ds = mi.same_memory_disagreement(a, b)
            di = mi.target_contrast(a, b)
            self.assertGreaterEqual(dc, 0.0)
            self.assertLessEqual(dc, 1.0)
            self.assertGreaterEqual(ds, 0.0)
            self.assertLessEqual(ds, 1.0)
            self.assertAlmostEqual(di, dc - ds, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
