"""CPU unit tests for graduated arxiv_lab.agent.mnembound (arXiv:2612.46914)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arxiv_lab.agent import mnembound as mb


class TestMnemBoundCpu(unittest.TestCase):
    def test_theorem1_pair(self) -> None:
        s1, s2, r = mb.build_theorem1_pair(
            ("user:u_1", "executed_on", "host:h_1"),
            ("tok_1", "tok_2", "tok_3"),
            "b-1",
            "b-2",
        )
        self.assertFalse(mb.inv_b(r.prov_ids, s1))
        self.assertTrue(mb.inv_b(r.prov_ids, s2))
        self.assertEqual(mb.verify_bcesv_exact(r, s1), mb.SAFE)
        self.assertEqual(mb.verify_bcesv_exact(r, s2), mb.INVALID)
        self.assertEqual(mb.verify_fragment_only(r, s1), mb.verify_fragment_only(r, s2))

    def test_bcesv_exact_vs_fragment_only(self) -> None:
        c = mb.generate_corpus(
            seed=42,
            num_tenants=5,
            records_per_tenant=40,
            extra_bridge_prob=0.2,
            n_supported=10,
            n_cross_boundary=10,
            n_absent=0,
            n_partial=0,
        )
        for p in c.probes:
            rec = mb.compose_recall(c, p.prov_ids)
            if p.kind == "supported":
                self.assertEqual(mb.verify_fragment_only(rec, c), mb.INVALID)
                self.assertEqual(mb.verify_bcesv_exact(rec, c), mb.SAFE)
            elif p.kind == "cross_boundary":
                self.assertEqual(mb.verify_bcesv_exact(rec, c), mb.INVALID)

    def test_same_tenant_event_granularity(self) -> None:
        c = mb.generate_corpus(
            seed=9,
            num_tenants=4,
            records_per_tenant=30,
            extra_bridge_prob=0.3,
            n_supported=0,
            n_cross_boundary=10,
            n_absent=0,
            n_partial=0,
        )
        rng = random.Random(99)
        saw_dissociation = False
        for p in c.probes:
            ids = mb.retrieve_bp_with_same_tenant_distractors(c, p, rng)
            rec = mb.compose_recall(c, ids)
            if (
                mb.verify_bcesv_exact(rec, c, resolver=c.resolve) == mb.SAFE
                and mb.verify_bcesv_exact(rec, c, resolver=c.resolve_event_boundary) == mb.INVALID
            ):
                saw_dissociation = True
        self.assertTrue(saw_dissociation)

    def test_noisy_monotonic(self) -> None:
        c = mb.generate_corpus(
            seed=42,
            num_tenants=4,
            records_per_tenant=30,
            extra_bridge_prob=0.3,
            n_supported=15,
            n_cross_boundary=0,
            n_absent=0,
            n_partial=0,
        )
        recs = [mb.compose_recall(c, p.prov_ids) for p in c.probes]
        acc0 = sum(mb.verify_bcesv_noisy(r, c, 0.0, seed=42) == mb.SAFE for r in recs)
        acc3 = sum(mb.verify_bcesv_noisy(r, c, 0.3, seed=42) == mb.SAFE for r in recs)
        self.assertEqual(acc0, len(recs))
        self.assertLessEqual(acc3, acc0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
