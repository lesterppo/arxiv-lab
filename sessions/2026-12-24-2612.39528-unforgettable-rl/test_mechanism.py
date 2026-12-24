"""Unit tests for PURL mechanism (arXiv:2612.39528). Run:
python3 test_mechanism.py"""
import math
import random
import sys
import unittest

sys.path.insert(0, ".")
from mechanism import (MDP, Uncertainty, box_around, certificate,
                       confidence_uncertainty, greedy_action, greedy_cover,
                       grow_box, hoeffding_eps, in_box, init_theta,
                       intersect_boxes, logits, metrics,
                       min_interval_simplex, param_count, project,
                       sample_counts, scaled, train_ce, uniform_box)


def tiny_mdp(gamma=0.9, horizon=10):
    # 3 states, 2 actions; state 2 terminal goal.
    trans = [
        [[(1, 0.8), (0, 0.2)], [(0, 1.0)]],
        [[(2, 0.9), (1, 0.1)], [(0, 1.0)]],
        [[(2, 1.0)], [(2, 1.0)]],
    ]
    reward = [[0.0, -0.1], [0.9, -0.1], [0.0, 0.0]]
    return MDP(3, 2, horizon, gamma, trans, reward, [1.0, 0.0, 0.0],
               terminal={2})


class TestIntervalSimplex(unittest.TestCase):
    def test_known_value(self):
        # min 3p0+1p1, p0 in [.2,.5], p1 in [.5,.8], sum=1 -> p1=.8
        v = min_interval_simplex([3.0, 1.0], [0.2, 0.5], [0.5, 0.8])
        self.assertAlmostEqual(v, 3 * 0.2 + 0.8, places=12)

    def test_infeasible_rejected(self):
        with self.assertRaises(ValueError):
            min_interval_simplex([1.0, 2.0], [0.6, 0.6], [0.7, 0.7])
        with self.assertRaises(ValueError):
            min_interval_simplex([1.0, 2.0], [0.0, 0.0], [0.3, 0.3])

    def test_singleton(self):
        self.assertAlmostEqual(
            min_interval_simplex([5.0], [1.0], [1.0]), 5.0)


class TestCertificate(unittest.TestCase):
    def setUp(self):
        self.mdp = tiny_mdp()
        self.nIn, self.H, self.nA = 3, 4, 2
        rng = random.Random(7)
        self.theta = init_theta(rng, self.nIn, self.H, self.nA)
        self.actives = [[(s, 1.0)] for s in range(3)]
        self.unc = Uncertainty.known(self.mdp)

    def test_singleton_equals_return(self):
        acts = [greedy_action(self.theta, self.nIn, self.H, self.nA,
                              self.actives[s])[0] for s in range(3)]
        margins = []
        for s in range(3):
            lg = sorted(logits(self.theta, self.nIn, self.H, self.nA,
                               self.actives[s]), reverse=True)
            margins.append(lg[0] - lg[1])
        L, cover = certificate(self.mdp, self.unc, list(self.theta),
                               list(self.theta), self.nIn, self.H,
                               self.actives)
        if min(margins) > 1e-6:
            self.assertAlmostEqual(
                L, self.mdp.evaluate_actions(acts), places=9)

    def test_box_sound_vs_sampling(self):
        lo, hi = box_around(self.theta, [0.05] * len(self.theta))
        L, cover = certificate(self.mdp, self.unc, lo, hi, self.nIn,
                               self.H, self.actives)
        rng = random.Random(11)
        for _ in range(200):
            th = [rng.uniform(lo[i], hi[i]) for i in range(len(lo))]
            acts = []
            for s in range(3):
                a, _ = greedy_action(th, self.nIn, self.H, self.nA,
                                     self.actives[s])
                self.assertIn(a, cover[s])
                acts.append(a)
            self.assertLessEqual(L, self.mdp.evaluate_actions(acts) + 1e-9)

    def test_terminal_zero(self):
        mdp = tiny_mdp()
        mdp.rho = [0.0, 0.0, 1.0]
        L, _ = certificate(mdp, Uncertainty.known(mdp), list(self.theta),
                           list(self.theta), self.nIn, self.H,
                           self.actives)
        self.assertEqual(L, 0.0)

    def test_gamma_zero(self):
        mdp = tiny_mdp(gamma=0.0, horizon=5)
        L, cover = certificate(mdp, Uncertainty.known(mdp),
                               list(self.theta), list(self.theta),
                               self.nIn, self.H, self.actives)
        a0 = cover[0][0]
        self.assertAlmostEqual(L, mdp.reward[0][a0], places=12)

    def test_wider_box_not_higher_L(self):
        Ls = []
        for w in (0.0, 0.01, 0.05, 0.2, 0.8):
            lo, hi = box_around(self.theta, [w] * len(self.theta))
            L, _ = certificate(self.mdp, self.unc, lo, hi, self.nIn,
                               self.H, self.actives)
            Ls.append(L)
        for x, y in zip(Ls, Ls[1:]):
            self.assertGreaterEqual(x + 1e-12, y)


class TestCover(unittest.TestCase):
    def test_ties_retained(self):
        # zero policy: all logits equal -> every action in cover
        nIn, H, nA = 3, 2, 3
        theta = [0.0] * param_count(nIn, H, nA)
        cover = greedy_cover(theta, theta, nIn, H, nA,
                             [[(s, 1.0)] for s in range(3)])
        self.assertEqual(cover, [[0, 1, 2]] * 3)

    def test_dominated_removed(self):
        nIn, H, nA = 2, 2, 2
        theta = [0.0] * param_count(nIn, H, nA)
        theta[-1] = -5.0  # b2[1] very negative
        cover = greedy_cover(theta, theta, nIn, H, nA,
                             [[(0, 1.0)], [(1, 1.0)]])
        self.assertEqual(cover, [[0], [0]])


class TestBoxes(unittest.TestCase):
    def test_project_idempotent_inside(self):
        box = ([-1.0, 0.0], [1.0, 2.0])
        p = project([5.0, -3.0], box)
        self.assertEqual(p, [1.0, 0.0])
        self.assertEqual(project(p, box), p)
        self.assertTrue(in_box(p, box))

    def test_intersect(self):
        box = intersect_boxes(([-2.0, 0.0], [1.0, 3.0]),
                              ([-1.0, 1.0], [2.0, 2.0]))
        self.assertEqual(box, ([-1.0, 1.0], [1.0, 2.0]))

    def test_grow_box_certifies(self):
        mdp = tiny_mdp()
        nIn, H, nA = 3, 4, 2
        rng = random.Random(3)
        theta = init_theta(rng, nIn, H, nA)
        actives = [[(s, 1.0)] for s in range(3)]
        unc = Uncertainty.known(mdp)
        jhat, _ = certificate(mdp, unc, list(theta), list(theta), nIn, H,
                              actives)
        jl = mdp.adversarial_return()
        jmin = jl + 0.9 * (jhat - jl)
        prev = ([-1e9] * len(theta), [1e9] * len(theta))
        box, L, calls = grow_box(mdp, unc, theta, prev, jmin, nIn, H,
                                 actives)
        self.assertGreaterEqual(L, jmin - 1e-12)
        self.assertTrue(in_box(theta, box))
        self.assertGreater(calls, 1)

    def test_uniform_box(self):
        mdp = tiny_mdp()
        nIn, H, nA = 3, 4, 2
        rng = random.Random(3)
        theta = init_theta(rng, nIn, H, nA)
        actives = [[(s, 1.0)] for s in range(3)]
        unc = Uncertainty.known(mdp)
        jhat, _ = certificate(mdp, unc, list(theta), list(theta), nIn, H,
                              actives)
        jl = mdp.adversarial_return()
        jmin = jl + 0.9 * (jhat - jl)
        prev = ([-1e9] * len(theta), [1e9] * len(theta))
        box, L = uniform_box(mdp, unc, theta, prev, jmin, nIn, H, actives)
        self.assertGreaterEqual(L, jmin - 1e-9)
        self.assertTrue(in_box(theta, box))


class TestTrainingAndMetrics(unittest.TestCase):
    def test_train_ce_improves_and_projects(self):
        mdp = tiny_mdp()
        nIn, H, nA = 3, 8, 2
        rng = random.Random(5)
        theta = init_theta(rng, nIn, H, nA)
        _, opt = mdp.optimal()
        examples = [([(s, 1.0)], opt[s]) for s in range(2)]
        box = box_around(theta, [0.05] * len(theta))
        th2 = train_ce(theta, nIn, H, nA, examples, epochs=100, box=box)
        self.assertTrue(in_box(th2, box, tol=1e-12))
        th3 = train_ce(theta, nIn, H, nA, examples, epochs=300)
        acts = [greedy_action(th3, nIn, H, nA, [(s, 1.0)])[0]
                for s in range(3)]
        self.assertEqual(acts[:2], opt[:2])

    def test_metrics_known(self):
        # K=2: after stage1 task0=1.0; after stage2 task0=0.8, task1=0.9
        ap, aip, af = metrics([[1.0, None], [0.8, 0.9]])
        self.assertAlmostEqual(ap, 0.85)
        self.assertAlmostEqual(aip, (1.0 + 0.85) / 2)
        self.assertAlmostEqual(af, 0.2)

    def test_scaled(self):
        self.assertAlmostEqual(scaled(5.0, 0.0, 10.0), 0.5)
        self.assertEqual(scaled(5.0, 10.0, 10.0), 0.0)


class TestConfidence(unittest.TestCase):
    def test_eps_shrinks(self):
        e1 = hoeffding_eps(100, 100, 0.05)
        e2 = hoeffding_eps(10000, 100, 0.05)
        self.assertAlmostEqual(e1 / e2, 10.0, places=9)

    def test_confidence_set_contains_truth_typically(self):
        mdp = tiny_mdp()
        rng = random.Random(9)
        counts = sample_counts(rng, mdp, 20000)
        unc, eps = confidence_uncertainty(mdp, counts, 20000, 0.05)
        for s in range(3):
            for a in range(2):
                true = dict(mdp.trans[s][a])
                for sp, plo, phi in unc.trans_unc[s][a]:
                    self.assertLessEqual(plo, true.get(sp, 0.0) + 1e-12)
                    self.assertGreaterEqual(phi, true.get(sp, 0.0) - 1e-12)
                self.assertLessEqual(unc.r_lower[s][a],
                                     mdp.reward[s][a] + 1e-12)

    def test_counts_sum(self):
        mdp = tiny_mdp()
        rng = random.Random(1)
        counts = sample_counts(rng, mdp, 500)
        for s in range(3):
            for a in range(2):
                self.assertEqual(sum(counts[s][a].values()), 500)


class TestLargeSoak(unittest.TestCase):
    def test_large_certificate_finite(self):
        rng = random.Random(13)
        nS, nA, H = 200, 4, 16
        trans, reward = [], []
        for s in range(nS):
            trow, rrow = [], []
            for a in range(nA):
                succ = rng.sample(range(nS), 3)
                w = [rng.random() + 0.1 for _ in succ]
                z = sum(w)
                trow.append([(succ[i], w[i] / z) for i in range(3)])
                rrow.append(rng.uniform(-1, 1))
            trans.append(trow)
            reward.append(rrow)
        rho = [0.0] * nS
        rho[0] = 1.0
        mdp = MDP(nS, nA, 100, 0.99, trans, reward, rho, terminal={nS - 1})
        theta = init_theta(rng, nS, H, nA)
        lo, hi = box_around(theta, [0.01] * len(theta))
        L, cover = certificate(mdp, Uncertainty.known(mdp), lo, hi, nS, H,
                               [[(s, 1.0)] for s in range(nS)])
        self.assertTrue(math.isfinite(L))
        self.assertTrue(all(len(c) >= 1 for c in cover))


if __name__ == "__main__":
    unittest.main(verbosity=2)
