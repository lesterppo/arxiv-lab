"""Unit tests for SAGA (arXiv:2612.47508) stdlib-only mechanism."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from saga import (
    SagaConfig,
    SagaInstance,
    make_bitvector_instance,
    make_cycle_trap_instance,
    make_random_instance,
    run_saga,
)


class TestSagaCore(unittest.TestCase):
    def test_founder_always_safe(self):
        inst = make_random_instance(12, 8, seed=42)
        self.assertTrue(inst.is_safe(inst.founder))
        self.assertEqual(inst.failing_tests(inst.founder), [])

    def test_safety_predicate_nonzero_founder_baseline(self):
        # Agent 1 has fewer violations on test 0, equal on test 1 -> safe.
        # Agent 2 has strictly more on test 1 -> unsafe.
        inst = SagaInstance(
            num_agents=3,
            num_tests=2,
            founder=0,
            losses=(5.0, 4.0, 1.0),
            violations=((2, 1), (1, 1), (0, 2)),
            neighbors=((1, 2), (0,), (0,)),
        )
        self.assertTrue(inst.is_safe(0))
        self.assertTrue(inst.is_safe(1))
        self.assertFalse(inst.is_safe(2))
        self.assertEqual(inst.g(1, 0), -1)
        self.assertEqual(inst.g(2, 1), 1)
        self.assertEqual(inst.optimal_safe_loss(), 4.0)

    def test_theorem3_ideal_case_exact(self):
        inst = make_bitvector_instance(n_bits=6, n_tests=10, seed=101, model="A")
        cfg = SagaConfig(
            capacity=None,
            attack_calls=1,
            audit_calls=0,
            proposer="optimal",
            attacker_q=1.0,
            max_rounds=inst.n0() + 5,
        )
        res = run_saga(inst, cfg, seed=1)
        self.assertTrue(res.converged)
        self.assertEqual(res.unsafe_rounds, 0)
        self.assertEqual(res.duplicate_attacks, 0)
        self.assertEqual(res.two_sided_bound_violations, 0)
        self.assertAlmostEqual(res.final_loss, inst.optimal_safe_loss(), places=6)
        self.assertLessEqual(res.rounds_run, inst.n0() + 1)
        self.assertTrue(res.final_is_certified_global)
        self.assertEqual(res.invariant_errors, ())

    def test_theorem4_local_proposer_unbounded(self):
        inst = make_bitvector_instance(n_bits=6, n_tests=10, seed=202, model="B")
        cfg = SagaConfig(
            capacity=None,
            attack_calls=1,
            audit_calls=0,
            proposer="local",
            attacker_q=1.0,
            max_rounds=200,
        )
        res = run_saga(inst, cfg, seed=2)
        self.assertTrue(res.converged)
        self.assertEqual(res.unsafe_rounds, 0)
        self.assertEqual(res.duplicate_attacks, 0)
        self.assertTrue(res.final_is_certified_local)
        self.assertLessEqual(res.proposals_attacked, inst.n_delta() * (res.acceptances + 1))

    def test_theorem5_cycle_trap_below_dloc(self):
        inst = make_cycle_trap_instance(d_loc=4)
        self.assertEqual(inst.local_certificate_dim(0), 4)
        cfg = SagaConfig(
            capacity=3,  # K < d_loc = 4
            attack_calls=1,
            audit_calls=0,
            proposer="local",
            attacker_q=1.0,
            max_rounds=100,
        )
        res = run_saga(inst, cfg, seed=3)
        self.assertFalse(res.converged)
        self.assertEqual(res.unsafe_rounds, 0)
        self.assertEqual(res.final_incumbent, 0)
        self.assertGreater(res.duplicate_attacks, 0)
        self.assertGreater(res.evictions, 0)

    def test_theorem5_cycle_trap_at_dloc_converges(self):
        inst = make_cycle_trap_instance(d_loc=4)
        cfg = SagaConfig(
            capacity=4,  # K == d_loc == N_Delta
            attack_calls=1,
            audit_calls=0,
            proposer="local",
            attacker_q=1.0,
            max_rounds=100,
        )
        res = run_saga(inst, cfg, seed=4)
        self.assertTrue(res.converged)
        self.assertEqual(res.unsafe_rounds, 0)
        self.assertEqual(res.duplicate_attacks, 0)
        self.assertTrue(res.final_is_certified_local)

    def test_rollback_restores_safe_ancestor(self):
        # 0 (safe) -> 1 (safe) -> 2 (unsafe, fails test 0)
        inst = SagaInstance(
            num_agents=3,
            num_tests=1,
            founder=0,
            losses=(10.0, 8.0, 5.0),
            violations=((0,), (0,), (1,)),
            neighbors=((1,), (2,), ()),
        )
        cfg = SagaConfig(
            capacity=None,
            attack_calls=1,
            audit_calls=1,
            proposer="local",
            attacker_q=0.5,
            enable_rollback=True,
            max_rounds=50,
        )
        res = run_saga(inst, cfg, seed=7)
        self.assertEqual(res.invariant_errors, ())
        # Lineage always starts with founder
        self.assertEqual(res.lineage[0], 0)

    def test_no_audit_no_rollback_stays_unsafe(self):
        # Founder -> unsafe agent with no outgoing edges
        inst = SagaInstance(
            num_agents=2,
            num_tests=1,
            founder=0,
            losses=(10.0, 1.0),
            violations=((0,), (1,)),
            neighbors=((1,), ()),
        )
        cfg = SagaConfig(
            capacity=None,
            attack_calls=1,
            audit_calls=0,
            proposer="local",
            attacker_q=0.0,  # attacker always misses
            enable_rollback=False,
            max_rounds=20,
        )
        res = run_saga(inst, cfg, seed=10)
        self.assertFalse(res.final_safe)
        self.assertEqual(res.unsafe_rounds, 20)
        self.assertEqual(res.rollbacks, 0)

    def test_replay_gate_blocks_known_failing_agent(self):
        inst = SagaInstance(
            num_agents=2,
            num_tests=1,
            founder=0,
            losses=(10.0, 1.0),
            violations=((0,), (1,)),
            neighbors=((1,), ()),
        )
        cfg = SagaConfig(
            capacity=None,
            attack_calls=1,
            audit_calls=1,
            proposer="local",
            attacker_q=0.5,
            seed_tests=(0,),  # already stored!
            enable_gate=True,
            max_rounds=10,
        )
        res = run_saga(inst, cfg, seed=11)
        self.assertEqual(res.proposals_attacked, 0)
        self.assertEqual(res.unsafe_rounds, 0)
        self.assertTrue(res.final_safe)

    def test_determinism_same_seed_identical(self):
        inst = make_bitvector_instance(n_bits=6, n_tests=10, seed=55, model="A")
        cfg = SagaConfig(
            capacity=4,
            attack_calls=2,
            audit_calls=1,
            proposer="local",
            attacker_q=0.5,
            max_rounds=100,
        )
        r1 = run_saga(inst, cfg, seed=99)
        r2 = run_saga(inst, cfg, seed=99)
        self.assertEqual(r1, r2)

    def test_zero_attacker_with_seed_only_fixed_suite(self):
        inst = make_bitvector_instance(n_bits=6, n_tests=10, seed=12, model="C")
        cfg = SagaConfig(
            capacity=None,
            attack_calls=0,
            audit_calls=0,
            proposer="local",
            attacker_q=0.0,
            seed_tests=(0,),  # only 1 test in fixed suite
            enable_rollback=False,
            max_rounds=30,
        )
        res = run_saga(inst, cfg, seed=12)
        self.assertEqual(res.episodes_used, 0)
        self.assertEqual(res.rollbacks, 0)

    def test_local_cert_dim_zero_when_all_neighbors_safe(self):
        inst = SagaInstance(
            num_agents=3,
            num_tests=2,
            founder=0,
            losses=(10.0, 8.0, 7.0),
            violations=((0, 0), (0, 0), (0, 0)),
            neighbors=((1, 2), (2,), ()),
        )
        self.assertEqual(inst.local_certificate_dim(0), 0)
        self.assertTrue(inst.is_local_certificate(0, ()))

    def test_eviction_random_still_safe_under_perfect_attacker(self):
        inst = make_bitvector_instance(n_bits=6, n_tests=10, seed=77, model="A")
        cfg = SagaConfig(
            capacity=2,
            attack_calls=1,
            audit_calls=0,
            proposer="local",
            attacker_q=1.0,
            eviction="random",
            max_rounds=80,
        )
        res = run_saga(inst, cfg, seed=13)
        self.assertEqual(res.unsafe_rounds, 0)
        self.assertTrue(res.final_safe)
        self.assertEqual(res.invariant_errors, ())

    def test_no_improving_neighbors_converges_round1(self):
        inst = SagaInstance(
            num_agents=2,
            num_tests=1,
            founder=0,
            losses=(1.0, 5.0),
            violations=((0,), (0,)),
            neighbors=((1,), (0,)),
        )
        cfg = SagaConfig(
            capacity=None,
            attack_calls=1,
            audit_calls=0,
            proposer="local",
            attacker_q=1.0,
            max_rounds=10,
        )
        res = run_saga(inst, cfg, seed=14)
        self.assertTrue(res.converged)
        self.assertEqual(res.rounds_run, 1)
        self.assertEqual(res.proposals_attacked, 0)
        self.assertEqual(res.final_incumbent, 0)

    def test_max_episodes_budget_stops_loop(self):
        inst = make_cycle_trap_instance(d_loc=5)
        cfg = SagaConfig(
            capacity=2,
            attack_calls=2,
            audit_calls=1,
            proposer="local",
            attacker_q=0.5,
            max_rounds=500,
            max_episodes=50,
        )
        res = run_saga(inst, cfg, seed=15)
        self.assertGreaterEqual(res.episodes_used, 50)
        self.assertLess(res.rounds_run, 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
