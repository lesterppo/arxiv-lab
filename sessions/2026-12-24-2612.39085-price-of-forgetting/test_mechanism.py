#!/usr/bin/env python3
"""Unit tests for mechanism.py (arXiv:2612.39085 exact mechanism)."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from mechanism import (
    POLICIES,
    d_distribution,
    default_grid,
    delete_split,
    expected_distinct,
    falling_factorial,
    frac_str,
    leakage_bits,
    log2_comb,
    price_of_forgetting_bits,
    stirling2_table,
)


class TestExpectedDistinct(unittest.TestCase):
    def test_keep_and_seed_expected_distinct_one(self):
        for N, k, T in default_grid():
            self.assertEqual(expected_distinct("KEEP", N, k, T), Fraction(1))
            self.assertEqual(expected_distinct("SEED", N, k, T), Fraction(1))

    def test_delete_minus_keep_equals_one_minus_one_over_k(self):
        for N in (10, 20, 50):
            for k in (2, 3, 4, 5, 10):
                if k >= N:
                    continue
                for T in (2, 15, 30):
                    diff = expected_distinct("DELETE", N, k, T) - expected_distinct(
                        "KEEP", N, k, T
                    )
                    self.assertEqual(diff, Fraction(1) - Fraction(1, k), (N, k, T))

    def test_delete_expected_distinct_closed_form(self):
        for N, k, T in default_grid():
            # T >= 2 on the grid: E[d|DELETE] = 2 - 1/k = (2k-1)/k.
            self.assertEqual(
                expected_distinct("DELETE", N, k, T), Fraction(2 * k - 1, k)
            )

    def test_delete_split(self):
        self.assertEqual(delete_split(2), (1, 1))
        self.assertEqual(delete_split(15), (7, 8))
        self.assertEqual(delete_split(30), (15, 15))
        self.assertEqual(delete_split(1), (1, 0))
        self.assertEqual(delete_split(3), (1, 2))

    def test_delete_equals_nomem_at_t2(self):
        for N, k, T in default_grid():
            if T != 2:
                continue
            self.assertEqual(
                d_distribution("DELETE", N, k, T),
                d_distribution("NOMEM", N, k, T),
            )
            self.assertEqual(
                expected_distinct("DELETE", N, k, T),
                expected_distinct("NOMEM", N, k, T),
            )


class TestNomem(unittest.TestCase):
    def test_nomem_distribution_sums_to_one(self):
        for N, k, T in default_grid():
            dist = d_distribution("NOMEM", N, k, T)
            self.assertEqual(sum(dist.values(), Fraction(0)), Fraction(1), (N, k, T))
            self.assertTrue(all(p > 0 for p in dist.values()))
            self.assertEqual(sorted(dist.keys()), list(range(1, min(k, T) + 1)))

    def test_nomem_distribution_known_values(self):
        self.assertEqual(
            d_distribution("NOMEM", 10, 3, 2),
            {1: Fraction(1, 3), 2: Fraction(2, 3)},
        )
        self.assertEqual(
            d_distribution("NOMEM", 10, 2, 3),
            {1: Fraction(1, 4), 2: Fraction(3, 4)},
        )
        self.assertEqual(
            d_distribution("NOMEM", 10, 3, 3),
            {1: Fraction(1, 9), 2: Fraction(2, 3), 3: Fraction(2, 9)},
        )

    def test_stirling_and_falling_factorial(self):
        table = stirling2_table(4)
        self.assertEqual(table[4][1], 1)
        self.assertEqual(table[4][2], 7)
        self.assertEqual(table[4][3], 6)
        self.assertEqual(table[4][4], 1)
        self.assertEqual(falling_factorial(5, 3), 60)
        self.assertEqual(falling_factorial(5, 0), 1)


class TestLeakage(unittest.TestCase):
    def test_keep_leakage_closed_form(self):
        for N, k, T in default_grid():
            self.assertAlmostEqual(
                leakage_bits("KEEP", N, k, T), math.log2(N / k), places=12
            )

    def test_seed_leakage_equals_keep_exactly(self):
        for N, k, T in default_grid():
            self.assertEqual(
                leakage_bits("SEED", N, k, T), leakage_bits("KEEP", N, k, T)
            )
            self.assertEqual(
                d_distribution("SEED", N, k, T), d_distribution("KEEP", N, k, T)
            )

    def test_delete_leakage_closed_form_and_price_formula(self):
        for N, k, T in default_grid():
            i_del = leakage_bits("DELETE", N, k, T)
            p1 = float(Fraction(1, k))
            p2 = float(Fraction(k - 1, k))
            expected_i = log2_comb(N, k) - (
                p1 * log2_comb(N - 1, k - 1) + p2 * log2_comb(N - 2, k - 2)
            )
            self.assertAlmostEqual(i_del, expected_i, places=12)
            price = i_del - leakage_bits("KEEP", N, k, T)
            closed = ((k - 1) / k) * math.log2((N - 1) / (k - 1))
            self.assertAlmostEqual(price, closed, places=10, msg=f"N={N} k={k} T={T}")

    def test_price_of_forgetting_positive_all_grid(self):
        for N, k, T in default_grid():
            self.assertGreater(price_of_forgetting_bits(N, k, T), 0.0, (N, k, T))

    def test_delete_not_worse_than_nomem_all_grid(self):
        for N, k, T in default_grid():
            i_del = leakage_bits("DELETE", N, k, T)
            i_nomem = leakage_bits("NOMEM", N, k, T)
            self.assertLessEqual(i_del, i_nomem + 1e-12, (N, k, T))
            if T == 2:
                self.assertAlmostEqual(i_del, i_nomem, places=12)


class TestEdges(unittest.TestCase):
    def test_edge_k1(self):
        for N in (10, 20, 50):
            for T in (1, 2, 15, 30):
                for pol in POLICIES:
                    self.assertEqual(expected_distinct(pol, N, 1, T), Fraction(1))
                    self.assertEqual(d_distribution(pol, N, 1, T), {1: Fraction(1)})
                    self.assertAlmostEqual(
                        leakage_bits(pol, N, 1, T), math.log2(N), places=12
                    )
                self.assertEqual(
                    expected_distinct("DELETE", N, 1, T),
                    expected_distinct("KEEP", N, 1, T),
                )

    def test_edge_kN(self):
        for N in (10, 20):
            for T in (1, 2, 15, 30):
                for pol in POLICIES:
                    self.assertEqual(leakage_bits(pol, N, N, T), 0.0)
                self.assertEqual(expected_distinct("KEEP", N, N, T), Fraction(1))
                self.assertEqual(expected_distinct("SEED", N, N, T), Fraction(1))
                if T >= 2:
                    self.assertEqual(
                        expected_distinct("DELETE", N, N, T),
                        Fraction(2 * N - 1, N),
                    )
                    # DELETE replicates NOMEM t=2 only; NOMEM T>=2 equals both at T=2.
                    if T == 2:
                        self.assertEqual(
                            expected_distinct("NOMEM", N, N, T),
                            Fraction(2 * N - 1, N),
                        )
                else:
                    self.assertEqual(
                        expected_distinct("DELETE", N, N, T), Fraction(1)
                    )

    def test_edge_T1(self):
        for N in (10, 20, 50):
            for k in (2, 5, 10):
                if k > N:
                    continue
                base = leakage_bits("KEEP", N, k, 1)
                for pol in POLICIES:
                    self.assertEqual(expected_distinct(pol, N, k, 1), Fraction(1))
                    self.assertEqual(d_distribution(pol, N, k, 1), {1: Fraction(1)})
                    self.assertEqual(leakage_bits(pol, N, k, 1), base)
                self.assertAlmostEqual(base, math.log2(N / k), places=12)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            d_distribution("KEEP", 10, 0, 5)
        with self.assertRaises(ValueError):
            d_distribution("KEEP", 10, 11, 5)
        with self.assertRaises(ValueError):
            d_distribution("KEEP", 0, 1, 5)
        with self.assertRaises(ValueError):
            d_distribution("KEEP", 10, 2, 0)
        with self.assertRaises(ValueError):
            d_distribution("BOGUS", 10, 2, 5)
        with self.assertRaises(ValueError):
            log2_comb(5, 6)
        with self.assertRaises(ValueError):
            falling_factorial(3, 4)
        with self.assertRaises(ValueError):
            delete_split(0)

    def test_frac_str(self):
        self.assertEqual(frac_str(Fraction(1)), "1/1")
        self.assertEqual(frac_str(Fraction(4, 6)), "2/3")
        self.assertEqual(frac_str(Fraction(0, 5)), "0/1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
