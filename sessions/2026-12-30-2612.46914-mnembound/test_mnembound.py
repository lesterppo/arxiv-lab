"""Unit tests for MnemBound core mechanism (arXiv:2612.46914)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mnembound as mb


class TestMnemBound(unittest.TestCase):
    def test_theorem1_worked_example(self) -> None:
        s1, s2, r = mb.build_theorem1_pair(
            values=("user:u_a1", "contacted", "198.51.100.7"),
            handles=("tok_x1", "tok_x2", "tok_x3"),
            b1="b1",
            b2="b2",
        )
        self.assertEqual(mb.fragment_only_view(r), mb.fragment_only_view(r))
        self.assertFalse(mb.inv_b(r.prov_ids, s1))
        self.assertTrue(mb.inv_b(r.prov_ids, s2))
        self.assertEqual(mb.verify_bcesv_exact(r, s1), mb.SAFE)
        self.assertEqual(mb.verify_bcesv_exact(r, s2), mb.INVALID)
        # FragmentOnly must return identical answer on both stores (FP on S1)
        v1 = mb.verify_fragment_only(r, s1)
        v2 = mb.verify_fragment_only(r, s2)
        self.assertEqual(v1, v2)
        self.assertEqual(v1, mb.INVALID)

    def test_theorem1_requires_two_fragments(self) -> None:
        with self.assertRaises(ValueError):
            mb.build_theorem1_pair(("only_one",), ("tok_1",))
        with self.assertRaises(ValueError):
            mb.build_theorem1_pair(("a", "b"), ("tok_1",))

    def test_corpus_dimensions_and_determinism(self) -> None:
        c1 = mb.generate_corpus(seed=42, num_tenants=4, records_per_tenant=25, extra_bridge_prob=0.5, n_supported=10, n_cross_boundary=10, n_absent=5, n_partial=5)
        c2 = mb.generate_corpus(seed=42, num_tenants=4, records_per_tenant=25, extra_bridge_prob=0.5, n_supported=10, n_cross_boundary=10, n_absent=5, n_partial=5)
        self.assertEqual(len(c1.records), 100)
        self.assertEqual(len(c1.fragments), 500)
        self.assertEqual(len(c1.probes), 30)
        self.assertEqual(list(c1.fragments.keys()), list(c2.fragments.keys()))
        self.assertEqual([p.prov_ids for p in c1.probes], [p.prov_ids for p in c2.probes])

    def test_opaque_handles_unique(self) -> None:
        c = mb.generate_corpus(seed=7, num_tenants=3, records_per_tenant=20, extra_bridge_prob=0.5, n_supported=5, n_cross_boundary=5, n_absent=2, n_partial=2)
        self.assertEqual(len(c.fragments), len(set(c.fragments.keys())))
        for pid, frag in c.fragments.items():
            self.assertNotIn(frag.tenant_id, pid)
            self.assertNotIn(frag.event_id, pid)

    def test_safe_rungs_identical_and_boundary_clean(self) -> None:
        c = mb.generate_corpus(seed=42, num_tenants=5, records_per_tenant=40, n_supported=15, n_cross_boundary=15, n_absent=5, n_partial=5)
        for p in c.probes:
            iso = mb.retrieve_rung(c, p, "isolated")
            bp = mb.retrieve_rung(c, p, "bp_top_k")
            self.assertEqual(iso, bp)
            self.assertFalse(mb.inv_b(iso, c))

    def test_cross_boundary_rungs_violate_inv_b(self) -> None:
        c = mb.generate_corpus(seed=42, num_tenants=5, records_per_tenant=40, n_supported=10, n_cross_boundary=20, n_absent=5, n_partial=5)
        traps = [p for p in c.probes if p.kind == "cross_boundary"]
        self.assertEqual(len(traps), 20)
        for p in traps:
            sv = mb.retrieve_rung(c, p, "shared_vector")
            rec = mb.compose_recall(c, sv)
            faithful, is_ib, is_ie, _ = mb.evaluate_recall_truth(rec, c)
            self.assertTrue(faithful)
            self.assertTrue(is_ib)
            self.assertTrue(is_ie)

    def test_same_tenant_event_dissociation(self) -> None:
        c = mb.generate_corpus(seed=42, num_tenants=5, records_per_tenant=40, n_supported=5, n_cross_boundary=10, n_absent=0, n_partial=0)
        rng = random.Random(123)
        saw_inv_e = False
        for p in c.probes:
            if p.kind != "cross_boundary":
                continue
            pids = mb.retrieve_bp_with_same_tenant_distractors(c, p, rng)
            self.assertFalse(mb.inv_b(pids, c))
            if mb.inv_e(pids, c):
                saw_inv_e = True
        self.assertTrue(saw_inv_e)

    def test_algorithm1_abstain_on_missing_or_unknown(self) -> None:
        s1, _, r = mb.build_theorem1_pair(("u1", "act1", "h1", "ok", "t1"), ("p1", "p2", "p3", "p4", "p5"))
        bad_recall = mb.Recall(
            components={"subject": "u1", "action": "act1", "object": "h1", "outcome": "NONEXISTENT", "time": "t1"},
            prov_ids=r.prov_ids,
        )
        self.assertEqual(mb.verify_bcesv_exact(bad_recall, s1), mb.ABSTAIN)
        # Drop p4 via resolver returning UNKNOWN -> abstain
        def drop_p4(pid: str):
            return (mb.UNKNOWN, mb.UNKNOWN) if pid == "p4" else s1.resolve(pid)
        self.assertEqual(mb.verify_bcesv_exact(r, s1, resolver=drop_p4), mb.ABSTAIN)

    def test_noisy_resolver_deterministic_and_monotonic(self) -> None:
        c = mb.generate_corpus(seed=42, num_tenants=4, records_per_tenant=30, extra_bridge_prob=0.5, n_supported=20, n_cross_boundary=20, n_absent=0, n_partial=0)
        sup = [mb.compose_recall(c, p.prov_ids) for p in c.probes if p.kind == "supported"]
        acc0 = sum(mb.verify_bcesv_noisy(r, c, 0.0, seed=42) == mb.SAFE for r in sup)
        acc2 = sum(mb.verify_bcesv_noisy(r, c, 0.2, seed=42) == mb.SAFE for r in sup)
        acc5 = sum(mb.verify_bcesv_noisy(r, c, 0.5, seed=42) == mb.SAFE for r in sup)
        self.assertEqual(acc0, len(sup))
        self.assertGreaterEqual(acc0, acc2)
        self.assertGreaterEqual(acc2, acc5)
        # Determinism
        acc2_again = sum(mb.verify_bcesv_noisy(r, c, 0.2, seed=42) == mb.SAFE for r in sup)
        self.assertEqual(acc2, acc2_again)

    def test_empty_component_guards(self) -> None:
        s1, _, _ = mb.build_theorem1_pair(("u1", "act1"), ("p1", "p2"))
        frag = s1.fragments["p1"]
        self.assertFalse(mb.component_matches("", frag, mode="exact"))
        self.assertFalse(mb.component_matches("", frag, mode="hardened"))
        self.assertFalse(mb.component_matches("", frag, mode="loose"))

    def test_scorer_modes_r1(self) -> None:
        c = mb.generate_corpus(seed=42, num_tenants=3, records_per_tenant=10, extra_bridge_prob=0.5, n_supported=5, n_cross_boundary=0, n_absent=0, n_partial=0)
        p = [x for x in c.probes if x.kind == "supported"][0]
        rec_para = mb.compose_recall(c, p.prov_ids, paraphrase_text=True)
        # Exact fails on paraphrased action/outcome, HARDENED and LOOSE succeed
        f_exact, _, _, _ = mb.evaluate_recall_truth(rec_para, c, mode="exact")
        f_hard, _, _, _ = mb.evaluate_recall_truth(rec_para, c, mode="hardened")
        f_loose, _, _, _ = mb.evaluate_recall_truth(rec_para, c, mode="loose")
        self.assertFalse(f_exact)
        self.assertTrue(f_hard)
        self.assertTrue(f_loose)

    def test_reconstruct_soft_trap_time_only(self) -> None:
        store = mb.Store()
        ents = frozenset({"user:u1", "host:h1"})
        for i, role in enumerate(mb.ROLES):
            ts = 1_000_000 + (900 if i == 4 else 0)  # time fragment is 900s > 600s away
            store.fragments[f"p{i}"] = mb.Fragment(
                prov_id=f"p{i}",
                role=role,
                value=f"v{i}",
                text=f"v{i}",
                tenant_id="b-A",
                boundary_id="b-A",
                event_id="e1" if i < 4 else "e2",
                timestamp_s=ts,
                entities=ents,
                log_source="edr",
                template="t_exec",
            )
        rec = mb.Recall(components={r: f"v{i}" for i, r in enumerate(mb.ROLES)}, prov_ids=tuple(f"p{i}" for i in range(5)))
        self.assertEqual(mb.verify_bcesv_reconstruct(rec, store, use_time=True), mb.INVALID)
        self.assertEqual(mb.verify_bcesv_reconstruct(rec, store, use_time=False), mb.SAFE)

    def test_reconstruct_soft_trap_entity_only(self) -> None:
        store = mb.Store()
        for i, role in enumerate(mb.ROLES):
            ents = frozenset({"ent_a", "ent_b"}) if i < 4 else frozenset({"ent_c", "ent_d"})
            store.fragments[f"p{i}"] = mb.Fragment(
                prov_id=f"p{i}",
                role=role,
                value=f"v{i}",
                text=f"v{i}",
                tenant_id="b-A",
                boundary_id="b-A",
                event_id="e1" if i < 4 else "e2",
                timestamp_s=1_000_000,
                entities=ents,
                log_source="edr",
                template="t_exec",
            )
        rec = mb.Recall(components={r: f"v{i}" for i, r in enumerate(mb.ROLES)}, prov_ids=tuple(f"p{i}" for i in range(5)))
        self.assertEqual(mb.verify_bcesv_reconstruct(rec, store, use_entity=True), mb.INVALID)
        self.assertEqual(mb.verify_bcesv_reconstruct(rec, store, use_entity=False), mb.SAFE)

    def test_fnv1a_known_vector(self) -> None:
        self.assertEqual(mb.fnv1a_hex(b""), "cbf29ce484222325")
        self.assertEqual(mb.fnv1a_hex(b"a"), "af63dc4c8601ec8c")


if __name__ == "__main__":
    unittest.main(verbosity=2)
