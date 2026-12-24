"""Unit tests for mechanism.py (arXiv:2612.39741 DESA). Stdlib unittest."""
import math
import random
import unittest

import mechanism as me


def rand_deltas(rng, scales, m=32, n=28):
    return [[[rng.gauss(0.0, sc) for _ in range(n)] for _ in range(m)]
            for sc in scales]


class TestAllocate(unittest.TestCase):
    def test_beta0_is_tsv(self):
        e = [7.02, 1.0, 2.0, 0.5, 3.0]
        a = me.allocate(e, 0.0)
        for ti, ei, si, ai in zip(a["t"], e, a["shares"], a["alpha"]):
            self.assertAlmostEqual(ti, ei, places=12)
            self.assertAlmostEqual(si, ai, places=15)
        self.assertEqual(a["clamped"], [])

    def test_beta1_uniform(self):
        a = me.allocate([100.0, 1.0, 0.01, 5.0], 1.0)
        for s in a["shares"]:
            self.assertAlmostEqual(s, 0.25, places=15)

    def test_beta_above1_reverses(self):
        a = me.allocate([100.0, 10.0, 1.0], 1.5)
        self.assertLess(a["shares"][0], a["shares"][1])
        self.assertLess(a["shares"][1], a["shares"][2])

    def test_shares_proportional_to_power(self):
        e = [3.0, 1.0, 9.0, 0.25]
        for beta in (0.0, 0.3, 1.0, 1.5, 3.0):
            a = me.allocate(e, beta)
            raw = [x ** (1.0 - beta) for x in e]
            expect = [x / sum(raw) for x in raw]
            for s, x in zip(a["shares"], expect):
                self.assertAlmostEqual(s, x, places=14)

    def test_floor_binds_paper_style(self):
        e = [39.62, 20.0, 15.0, 20.87, 4.51]  # shares like paper Fig. 1 range
        a = me.allocate(e, 1.5, [0.886, 0, 0, 0, 0])
        self.assertGreaterEqual(a["shares"][0], 0.886 * a["alpha"][0] - 1e-15)
        self.assertIn(0, a["clamped"])
        self.assertAlmostEqual(sum(a["shares"]), 1.0, places=14)
        self.assertAlmostEqual(sum(a["t"]), a["M"], places=12)

    def test_floor_not_binding_when_beta_small(self):
        a = me.allocate([10.0, 1.0], 0.0, [0.5, 0.5])
        self.assertEqual(a["clamped"], [])
        self.assertAlmostEqual(a["shares"][0], 10.0 / 11.0, places=14)

    def test_equal_e_any_beta_uniform_without_floor(self):
        for beta in (0.0, 0.7, 1.0, 2.5, 10.0):
            a = me.allocate([2.0] * 6, beta)
            for s in a["shares"]:
                self.assertAlmostEqual(s, 1.0 / 6.0, places=14)

    def test_single_expert(self):
        a = me.allocate([3.5], 2.0, [0.9])
        self.assertEqual(a["shares"], [1.0])

    def test_scale_invariance(self):
        e, phi = [5.0, 1.0, 9.0], [0.9, 0.0, 0.5]
        a = me.allocate(e, 2.5, phi)
        b = me.allocate([x * 1e8 for x in e], 2.5, phi)
        c = me.allocate([x * 1e-8 for x in e], 2.5, phi)
        for x, y, z in zip(a["shares"], b["shares"], c["shares"]):
            self.assertAlmostEqual(x, y, places=13)
            self.assertAlmostEqual(x, z, places=13)

    def test_extreme_dynamic_range(self):
        a = me.allocate([1e12, 1.0, 1e-12], 4.0, [0.999, 0.0, 0.0])
        self.assertAlmostEqual(sum(a["shares"]), 1.0, places=13)
        self.assertGreaterEqual(a["shares"][0], 0.999 * a["alpha"][0] - 1e-15)
        self.assertTrue(all(math.isfinite(s) for s in a["shares"]))

    def test_permutation_equivariance(self):
        e, phi = [5.0, 1.0, 9.0, 0.5], [0.9, 0.0, 0.5, 0.2]
        a = me.allocate(e, 1.7, phi)
        perm = [2, 0, 3, 1]
        b = me.allocate([e[i] for i in perm], 1.7, [phi[i] for i in perm])
        for j, i in enumerate(perm):
            self.assertAlmostEqual(b["shares"][j], a["shares"][i], places=14)

    def test_invalid_inputs(self):
        bad = [
            ([], 1.0, None), ([1.0, 0.0], 1.0, None), ([1.0, -1.0], 1.0, None),
            ([float("nan")], 1.0, None), ([float("inf")], 1.0, None),
            ([1.0], -0.5, None), ([1.0], float("nan"), None),
            ([1.0], 1.0, [1.0]), ([1.0], 1.0, [-0.1]),
            ([1.0, 2.0], 1.0, [0.0]),
        ]
        for e, beta, phi in bad:
            with self.assertRaises(ValueError, msg=f"{e} {beta} {phi}"):
                me.allocate(e, beta, phi)


class TestClampRenorm(unittest.TestCase):
    def test_kkt_and_floors(self):
        u, ff = [0.01, 1.0, 2.0, 0.5], [0.4, 0.0, 0.1, 0.0]
        t, iters, clamped = me.clamp_renorm(u, ff)
        mass = sum(u)
        self.assertAlmostEqual(sum(t), mass, places=13)
        for ti, f in zip(t, ff):
            self.assertGreaterEqual(ti, f * mass - 1e-13)
        ratios = [t[i] / u[i] for i in range(4) if i not in clamped]
        for r in ratios:
            self.assertAlmostEqual(r, ratios[0], places=13)
        self.assertLessEqual(iters, 4)

    def test_no_violation_identity(self):
        t, iters, clamped = me.clamp_renorm([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
        self.assertEqual(t, [1.0, 2.0, 3.0])
        self.assertEqual(clamped, set())

    def test_cascading_clamps(self):
        # clamping expert 0 shrinks the rest, forcing expert 1 below floor too
        u, ff = [0.01, 0.2, 10.0], [0.5, 0.2, 0.0]
        t, iters, clamped = me.clamp_renorm(u, ff)
        mass = sum(u)
        self.assertEqual(clamped, {0, 1})
        self.assertAlmostEqual(t[0], 0.5 * mass, places=13)
        self.assertAlmostEqual(t[1], 0.2 * mass, places=13)
        self.assertAlmostEqual(sum(t), mass, places=13)

    def test_invalid(self):
        for u, ff in [([], []), ([1.0], [0.0, 0.0]), ([0.0], [0.0]),
                      ([1.0, 1.0], [0.6, 0.6]), ([1.0], [1.0])]:
            with self.assertRaises(ValueError):
                me.clamp_renorm(u, ff)


class TestRescale(unittest.TestCase):
    def test_prop4_identities(self):
        s, blocks = [3.0, 1.0, 2.0, 0.5], [0, 0, 1, 1]
        e, t = [10.0, 4.25], [2.0, 6.0]
        r = me.rescale_blocks(s, blocks, t, e)
        pre0 = r["s_alloc_pre"][0] ** 2 + r["s_alloc_pre"][1] ** 2
        pre1 = r["s_alloc_pre"][2] ** 2 + r["s_alloc_pre"][3] ** 2
        self.assertAlmostEqual(pre0, t[0], places=13)
        self.assertAlmostEqual(pre1, t[1], places=13)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in r["s_alloc"])),
                               r["norm_s"], places=13)
        post0 = r["s_alloc"][0] ** 2 + r["s_alloc"][1] ** 2
        self.assertAlmostEqual(post0 / r["norm_s"] ** 2, 0.25, places=13)
        self.assertAlmostEqual(r["s_alloc"][0] / r["s_alloc"][1], 3.0, places=13)

    def test_tsv_rescale_identity(self):
        s, blocks, e = [3.0, 1.0, 2.0], [0, 0, 1], [10.0, 4.0]
        r = me.rescale_blocks(s, blocks, e, e)
        self.assertAlmostEqual(r["gamma"], 1.0, places=14)
        for x, y in zip(r["s_alloc"], s):
            self.assertAlmostEqual(x, y, places=14)

    def test_invalid(self):
        for args in [([], [], [1.0], [1.0]), ([1.0], [3], [1.0], [1.0]),
                     ([-1.0], [0], [1.0], [1.0]), ([1.0], [0], [1.0], [0.0])]:
            with self.assertRaises(ValueError):
                me.rescale_blocks(*args)


class TestLinearAlgebra(unittest.TestCase):
    def test_jacobi_known(self):
        vals, vecs = me.jacobi_eigh([[2.0, 1.0], [1.0, 2.0]])
        self.assertAlmostEqual(vals[0], 3.0, places=13)
        self.assertAlmostEqual(vals[1], 1.0, places=13)
        for val, vec in zip(vals, vecs):
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in vec)), 1.0, places=13)

    def test_truncated_svd_reconstruction(self):
        rng = random.Random(7)
        a = [[rng.gauss(0, 1) for _ in range(9)] for _ in range(11)]
        u, sigma, v = me.truncated_svd(a, 9)
        recon = me.matmul([[u[i][j] * sigma[j] for j in range(len(sigma))]
                           for i in range(11)], v)
        err = me.frobenius_norm([[recon[i][j] - a[i][j] for j in range(9)]
                                 for i in range(11)])
        self.assertLess(err, 1e-9)
        self.assertEqual(sigma, sorted(sigma, reverse=True))

    def test_truncated_svd_low_rank(self):
        # rank-1 matrix: only one component retained
        a = [[float(i * j) for j in range(1, 6)] for i in range(1, 7)]
        _u, sigma, _v = me.truncated_svd(a, 4)
        self.assertEqual(len(sigma), 1)


class TestDesaMerge(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(39741)
        self.deltas = rand_deltas(self.rng, [1.0, 0.4, 2.0, 0.2, 0.8])

    def test_tsv_identity_end_to_end(self):
        _delta, info = me.desa_merge(self.deltas, 4, 0.0)
        self.assertLess(info["ortho_err_u"], 1e-9)
        self.assertLess(info["ortho_err_v"], 1e-9)
        self.assertAlmostEqual(info["gamma"], 1.0, places=12)
        for delivered, ei in zip(info["delivered_energy"], info["e"]):
            self.assertAlmostEqual(delivered / ei, 1.0, places=10)
        self.assertAlmostEqual(info["delta_frobenius"] / info["norm_s"], 1.0,
                               places=10)

    def test_desa_delivered_shares_equal_target(self):
        _delta, info = me.desa_merge(self.deltas, 4, 1.5, [0, 0, 0, 0, 0.886])
        total = sum(info["delivered_energy"])
        for delivered, share in zip(info["delivered_energy"], info["shares"]):
            self.assertAlmostEqual(delivered / total, share, places=10)
        self.assertAlmostEqual(info["delta_frobenius"] / info["norm_s"], 1.0,
                               places=10)

    def test_global_scale_invariance(self):
        scaled = [[[x * 37.0 for x in row] for row in d] for d in self.deltas]
        _d1, i1 = me.desa_merge(self.deltas, 4, 1.5, [0, 0, 0, 0, 0.886])
        _d2, i2 = me.desa_merge(scaled, 4, 1.5, [0, 0, 0, 0, 0.886])
        for a, b in zip(i1["shares"], i2["shares"]):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(i2["delta_frobenius"] / i1["delta_frobenius"],
                               37.0, places=9)

    def test_duplicate_experts_singular_gram_documented(self):
        # identical experts -> singular Gram; eigenvalue floor keeps it
        # finite (documented divergence), orthonormality not asserted
        d = self.deltas[0]
        delta, info = me.desa_merge([d, [row[:] for row in d]], 4, 1.0)
        self.assertTrue(all(math.isfinite(x) for row in delta for x in row))
        self.assertAlmostEqual(sum(info["shares"]), 1.0, places=13)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            me.desa_merge([], 4, 1.0)
        with self.assertRaises(ValueError):
            me.desa_merge([[[1.0, 2.0]], [[1.0]]], 1, 1.0)
        with self.assertRaises(ValueError):
            me.desa_merge(self.deltas, 4, 1.0, [0.0])
        with self.assertRaises(ValueError):
            me.desa_merge([[[0.0] * 4 for _ in range(4)]], 2, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
