"""Unit tests for arxiv_lab.agent.mo_gepa (arXiv:2612.41428).

Self-contained: inserts src/ on sys.path; runnable as:
    python3 tests/test_mo_gepa_cpu.py
"""

from __future__ import annotations

import math
import os
import random
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from mechanism import (  # noqa: E402
    Candidate,
    DEFAULT_EPSILON,
    DiversityArchive,
    MODEL_PRICING,
    accepts_minibatch,
    call_cost,
    compute_minmax_bounds,
    dominates,
    fnv1a_64,
    front_hypervolume,
    hypervolume_2d_min,
    mean_dataset_cost,
    naive_scalar_score,
    near_duplicate_fraction,
    noisy_r2,
    normalize_to_min_unit_square,
    optimistic_pessimistic_hv,
    pareto_front,
    rms_distance,
    select_best_by_train_perf,
    simulate_search,
    test_pareto_survivors,
)


class TestPricingAndDominance(unittest.TestCase):
    def test_pricing_equations(self) -> None:
        w_in, w_out = MODEL_PRICING["qwen3-30b"]
        self.assertAlmostEqual(w_in, 0.11, places=12)
        self.assertAlmostEqual(w_out, 0.41, places=12)
        c = call_cost(100.0, 50.0, w_in, w_out)
        self.assertAlmostEqual(c, 100.0 * 0.11 + 50.0 * 0.41, places=12)

        wm_in, wm_out = MODEL_PRICING["mistral-3.2-24b"]
        self.assertAlmostEqual(wm_in, 0.08, places=12)
        self.assertAlmostEqual(wm_out, 0.32, places=12)
        mc = mean_dataset_cost([(100.0, 50.0), (200.0, 100.0)], wm_in, wm_out)
        self.assertAlmostEqual(mc, (16.0 + 8.0 + 32.0 + 16.0) / 2.0, places=12)

    def test_dominance_and_minibatch_acceptance(self) -> None:
        # Strict dominance
        self.assertTrue(dominates((0.9, -10.0), (0.8, -12.0)))
        self.assertTrue(dominates((0.9, -10.0), (0.9, -12.0)))
        self.assertTrue(dominates((0.9, -10.0), (0.8, -10.0)))
        # Identical: no dominance
        self.assertFalse(dominates((0.9, -10.0), (0.9, -10.0)))
        # Trade-off: mutual non-dominance
        self.assertFalse(dominates((0.9, -12.0), (0.8, -10.0)))
        self.assertFalse(dominates((0.8, -10.0), (0.9, -12.0)))

        # Eq. (5): accept iff parent does NOT dominate child
        self.assertTrue(accepts_minibatch((0.8, -10.0), (0.9, -9.0)))   # child dominates
        self.assertTrue(accepts_minibatch((0.8, -10.0), (0.9, -15.0)))  # trade-off
        self.assertTrue(accepts_minibatch((0.8, -10.0), (0.7, -8.0)))   # trade-off
        self.assertTrue(accepts_minibatch((0.8, -10.0), (0.8, -10.0)))  # tie accepted
        self.assertFalse(accepts_minibatch((0.8, -10.0), (0.7, -12.0))) # parent dominates
        self.assertFalse(accepts_minibatch((0.8, -10.0), (0.8, -12.0))) # parent dominates
        self.assertFalse(accepts_minibatch((0.8, -10.0), (0.7, -10.0))) # parent dominates

    def test_pareto_front_exactness(self) -> None:
        cands = [
            Candidate(0, 0.90, 50.0),
            Candidate(1, 0.85, 20.0),
            Candidate(2, 0.70, 10.0),
            Candidate(3, 0.80, 30.0),  # dominated by 1
            Candidate(4, 0.90, 60.0),  # dominated by 0
            Candidate(5, 0.85, 20.0),  # duplicate of 1 (non-dominated)
        ]
        pf = pareto_front(cands)
        ids = {c.cid for c in pf}
        self.assertEqual(ids, {0, 1, 2, 5})


class TestDiversityArchive(unittest.TestCase):
    def test_front_widening_produces_near_duplicate(self) -> None:
        """Paper explicitly notes archive members are NOT re-checked as front widens."""
        arch = DiversityArchive(epsilon=0.05)
        # First establish a narrow front [0.5, 0.6] x [10, 20]
        c0 = Candidate(0, 0.50, 10.0)
        c1 = Candidate(1, 0.60, 20.0)
        self.assertTrue(arch.add(c0))
        self.assertTrue(arch.add(c1))
        # Add an intermediate trade-off spaced far apart in the narrow range
        c2 = Candidate(2, 0.55, 15.0)
        self.assertTrue(arch.add(c2))
        # Now drastically widen the front with two far extremes -> c0, c1, c2 collapse close
        c3 = Candidate(3, 0.05, 1.0)
        c4 = Candidate(4, 0.99, 200.0)
        arch.add(c3)
        arch.add(c4)
        nd_frac = near_duplicate_fraction(arch.archive, epsilon=0.05)
        self.assertGreater(nd_frac, 0.0)

    def test_order_dependence_witness(self) -> None:
        """Admission is greedy, so insertion order changes the resulting archive."""
        a = Candidate(0, 0.50, 10.0)
        b = Candidate(1, 0.51, 10.2)  # very close trade-off to a
        c = Candidate(2, 0.90, 50.0)

        arch1 = DiversityArchive(epsilon=0.05)
        for x in (a, c, b):
            arch1.add(x)

        arch2 = DiversityArchive(epsilon=0.05)
        for x in (b, c, a):
            arch2.add(x)

        self.assertNotEqual(
            {x.cid for x in arch1.archive},
            {x.cid for x in arch2.archive},
        )

    def test_archive_domination_eviction(self) -> None:
        arch = DiversityArchive(epsilon=0.05)
        self.assertTrue(arch.add(Candidate(0, 0.60, 30.0)))
        self.assertTrue(arch.add(Candidate(1, 0.80, 60.0)))
        # Dominated candidate rejected
        self.assertFalse(arch.add(Candidate(2, 0.55, 35.0)))
        # Candidate dominating c0 evicts c0
        self.assertTrue(arch.add(Candidate(3, 0.65, 25.0)))
        self.assertNotIn(0, {c.cid for c in arch.archive})
        self.assertIn(3, {c.cid for c in arch.archive})

    def test_zero_span_normalization(self) -> None:
        c0 = Candidate(0, 0.80, 20.0)
        c1 = Candidate(1, 0.80, 20.0)
        bounds = compute_minmax_bounds([c0, c1])
        self.assertEqual(rms_distance(c0.objective_vector(), c1.objective_vector(), bounds), 0.0)
        self.assertEqual(near_duplicate_fraction([c0]), 0.0)


class TestHypervolumeAndMetrics(unittest.TestCase):
    def test_exact_2d_hypervolume(self) -> None:
        # Single point (0, 0) with ref (1.1, 1.1) -> area 1.21
        self.assertAlmostEqual(hypervolume_2d_min([(0.0, 0.0)], (1.1, 1.1)), 1.21, places=12)
        # Two points (0, 1) and (1, 0) with ref (2, 2):
        # Region = [0,2]x[1,2] (area 2) + [1,2]x[0,1] (area 1) = 3.0
        self.assertAlmostEqual(hypervolume_2d_min([(0.0, 1.0), (1.0, 0.0)], (2.0, 2.0)), 3.0, places=12)
        # Dominated point does not increase HV
        hv_base = hypervolume_2d_min([(0.2, 0.5), (0.6, 0.1)], (1.1, 1.1))
        hv_dom = hypervolume_2d_min([(0.2, 0.5), (0.6, 0.1), (0.7, 0.8)], (1.1, 1.1))
        self.assertAlmostEqual(hv_base, hv_dom, places=12)
        # Point outside ref box contributes 0
        self.assertAlmostEqual(hypervolume_2d_min([(1.2, 0.1), (0.1, 1.5)], (1.1, 1.1)), 0.0, places=12)

    def test_opt_pes_hv_gap_nonnegative(self) -> None:
        front = [
            Candidate(0, 0.90, 50.0, test_perf=0.87, test_cost=55.0),
            Candidate(1, 0.78, 18.0, test_perf=0.80, test_cost=17.0),
            Candidate(2, 0.65, 9.0, test_perf=0.63, test_cost=9.5),
        ]
        hv_opt, hv_pes, gap = optimistic_pessimistic_hv(front, (0.6, 0.95), (8.0, 60.0))
        self.assertGreaterEqual(hv_opt, hv_pes)
        self.assertAlmostEqual(gap, hv_opt - hv_pes, places=12)
        self.assertGreater(gap, 0.0)

    def test_nr2_monotonic_with_dominance(self) -> None:
        better = [
            Candidate(0, 0.92, 12.0, test_perf=0.92, test_cost=12.0),
            Candidate(1, 0.80, 5.0, test_perf=0.80, test_cost=5.0),
        ]
        worse = [
            Candidate(0, 0.75, 40.0, test_perf=0.75, test_cost=40.0),
            Candidate(1, 0.60, 25.0, test_perf=0.60, test_cost=25.0),
        ]
        r2_b = noisy_r2(better, (0.5, 1.0), (1.0, 50.0))
        r2_w = noisy_r2(worse, (0.5, 1.0), (1.0, 50.0))
        self.assertLess(r2_b, r2_w)

    def test_selection_and_survival(self) -> None:
        front = [
            Candidate(0, 0.90, 40.0, test_perf=0.88, test_cost=42.0),
            Candidate(1, 0.90, 25.0, test_perf=0.89, test_cost=24.0),  # wins tie-break
            Candidate(2, 0.70, 8.0, test_perf=0.71, test_cost=8.0),
        ]
        pick = select_best_by_train_perf(front)
        self.assertEqual(pick.cid, 1)
        surv = test_pareto_survivors(front)
        self.assertEqual({c.cid for c in surv}, {1, 2})

    def test_naive_scalar_score(self) -> None:
        s_hi = naive_scalar_score(0.9, 10.0, 10.0, 110.0)
        s_lo = naive_scalar_score(0.9, 110.0, 10.0, 110.0)
        self.assertAlmostEqual(s_hi, 0.95, places=12)
        self.assertAlmostEqual(s_lo, 0.45, places=12)

    def test_randomized_invariant_sweep_2000(self) -> None:
        rng = random.Random(20261226)
        for trial in range(2000):
            n = rng.randint(1, 20)
            arch = DiversityArchive(epsilon=DEFAULT_EPSILON)
            cands = [
                Candidate(i, rng.uniform(0.0, 1.0), rng.uniform(1.0, 200.0))
                for i in range(n)
            ]
            for c in cands:
                arch.add(c)
            # No archive member dominates another
            m = len(arch.archive)
            for i in range(m):
                for j in range(m):
                    if i != j:
                        self.assertFalse(
                            dominates(
                                arch.archive[i].objective_vector(),
                                arch.archive[j].objective_vector(),
                            ),
                            f"trial {trial}: archive domination violation",
                        )
            # Every pool point is either in pool_front or dominated by one in pool_front
            pf = pareto_front(cands)
            pf_ids = {c.cid for c in pf}
            for c in cands:
                if c.cid not in pf_ids:
                    self.assertTrue(
                        any(dominates(q.objective_vector(), c.objective_vector()) for q in pf)
                    )

    def test_fnv1a_known_vector(self) -> None:
        self.assertEqual(fnv1a_64(b""), 0xCBF29CE484222325)
        self.assertEqual(fnv1a_64(b"a"), 0xAF63DC4C8601EC8C)

    def test_simulation_determinism(self) -> None:
        r1 = simulate_search("d_mo_gepa", seed=42, n_iters=40)
        r2 = simulate_search("d_mo_gepa", seed=42, n_iters=40)
        self.assertEqual(
            [(c.cid, c.perf, c.cost) for c in r1["archive"]],
            [(c.cid, c.perf, c.cost) for c in r2["archive"]],
        )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
