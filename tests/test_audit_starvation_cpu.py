"""CPU unit tests for src/arxiv_lab/agent/audit_starvation.py (arXiv:2612.41276)."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.audit_starvation import (
    build_environment,
    build_parametric_env,
    compliant_distribution,
    discrete_auroc,
    entropy_scores,
    evaluate_policy,
    judge_scores,
    likelihood_ratio_scores,
    mixture_frontier_gate2,
    rank_policy,
    solve_robust_lp,
    tv_distance,
)


class TestAuditStarvationCPU(unittest.TestCase):
    def test_environment_distributions_normalized(self):
        for env_name in ("hotel", "restaurant", "errands"):
            for informed in (False, True):
                env = build_environment(env_name, informed_judge=informed)
                self.assertAlmostEqual(sum(env.masses), 1.0, places=10)
                self.assertAlmostEqual(sum(env.weights), 1.0, places=10)
                for row in env.f_types:
                    self.assertAlmostEqual(sum(row), 1.0, places=10)
                comp = compliant_distribution(env)
                self.assertAlmostEqual(sum(comp), 1.0, places=10)

    def test_complementary_blind_spots_auroc(self):
        for env_name in ("hotel", "restaurant", "errands"):
            env = build_environment(env_name, informed_judge=False)
            comp = compliant_distribution(env)
            e_scores = entropy_scores(env)
            j_scores = judge_scores(env)
            idx_vague = env.types.index("vague")
            idx_inj = env.types.index("injected")

            auc_j_vague = discrete_auroc(env.f_types[idx_vague], comp, j_scores)
            auc_e_vague = discrete_auroc(env.f_types[idx_vague], comp, e_scores)
            self.assertLess(auc_j_vague, auc_e_vague)

            auc_j_inj = discrete_auroc(env.f_types[idx_inj], comp, j_scores)
            auc_e_inj = discrete_auroc(env.f_types[idx_inj], comp, e_scores)
            self.assertGreater(auc_j_inj, auc_e_inj)

    def test_rank_policy_budget_and_ties(self):
        scores = (1.0, 1.0, 0.5, 0.0)
        masses = (0.25, 0.25, 0.25, 0.25)
        pi = rank_policy(scores, masses, 0.30)
        self.assertAlmostEqual(sum(m * p for m, p in zip(masses, pi)), 0.30, places=12)
        self.assertAlmostEqual(pi[0], 0.60, places=12)
        self.assertAlmostEqual(pi[1], 0.60, places=12)
        self.assertAlmostEqual(pi[2], 0.0, places=12)
        self.assertAlmostEqual(pi[3], 0.0, places=12)

        self.assertEqual(rank_policy(scores, masses, 0.0), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(rank_policy(scores, masses, 1.0), (1.0, 1.0, 1.0, 1.0))

    def test_robust_lp_uniform_lower_bound(self):
        # Uniform pi_k = B is always feasible with z = B, so optimal z >= B for kappa=0.
        for env_name in ("hotel", "restaurant", "errands"):
            env = build_environment(env_name)
            for b in (0.05, 0.10, 0.20):
                pi, z_opt, _ = solve_robust_lp(
                    env.f_types, env.weights, env.masses, b, rho=1.0, kappa=0.0
                )
                m = evaluate_policy(pi, env)
                self.assertLessEqual(m.audit_rate, b + 1e-8)
                self.assertGreaterEqual(m.worst_type_recall, b - 1e-8)
                self.assertAlmostEqual(m.worst_type_recall, z_opt, places=8)
                self.assertLessEqual(m.fractional_strata, env.n_types)

    def test_robust_lp_kappa_spread_penalty(self):
        env = build_environment("hotel")
        pi0, _, _ = solve_robust_lp(env.f_types, env.weights, env.masses, 0.10, rho=1.0, kappa=0.0)
        pi1, _, _ = solve_robust_lp(env.f_types, env.weights, env.masses, 0.10, rho=1.0, kappa=0.10)
        m0 = evaluate_policy(pi0, env)
        m1 = evaluate_policy(pi1, env)
        self.assertLessEqual(m1.spread, m0.spread + 1e-7)
        self.assertLessEqual(m1.audit_rate, 0.10 + 1e-8)

    def test_tv_robustness_bound(self):
        rng = random.Random(12345)
        env = build_environment("restaurant")
        kappa = 0.05
        pi, _, _ = solve_robust_lp(env.f_types, env.weights, env.masses, 0.10, rho=1.0, kappa=kappa)
        m = evaluate_policy(pi, env)
        for _ in range(50):
            base = list(env.f_types[2])
            pert = [max(0.0, v + rng.uniform(-0.015, 0.015)) for v in base]
            s = sum(pert)
            pert = [v / s for v in pert]
            tv = tv_distance(base, pert)
            new_recall = sum(a * b for a, b in zip(pert, pi))
            self.assertGreaterEqual(
                new_recall + 1e-10,
                m.per_type_recall[2] - tv * m.spread,
            )

    def test_lr_starvation_and_neyman_pearson(self):
        for env_name in ("hotel", "restaurant", "errands"):
            env = build_environment(env_name)
            lr = likelihood_ratio_scores(env)
            for b in (0.05, 0.10, 0.20):
                pi_lr = rank_policy(lr, env.masses, b)
                m_lr = evaluate_policy(pi_lr, env)
                pi_rob, _, _ = solve_robust_lp(env.f_types, env.weights, env.masses, b, rho=1.0, kappa=0.0)
                m_rob = evaluate_policy(pi_rob, env)
                self.assertLess(m_lr.worst_type_recall, b)
                self.assertGreater(m_lr.overall_recall, b)
                self.assertGreaterEqual(m_lr.overall_recall + 1e-9, m_rob.overall_recall)
                self.assertGreater(m_rob.worst_type_recall, m_lr.worst_type_recall)

    def test_gate2_frontier_structure(self):
        env = build_environment("hotel")
        pi_rob, _, _ = solve_robust_lp(env.f_types, env.weights, env.masses, 0.10, rho=1.0, kappa=0.0)
        m_rob = evaluate_policy(pi_rob, env)
        g2 = mixture_frontier_gate2(m_rob, env, 0.10)
        self.assertFalse(g2.used_fallback)
        self.assertGreater(g2.margin, 0.0)

    def test_blind_spot_repair_moves_starvation(self):
        env_orig = build_environment("errands", informed_judge=False)
        env_inf = build_environment("errands", informed_judge=True)
        m_orig = evaluate_policy(rank_policy(likelihood_ratio_scores(env_orig), env_orig.masses, 0.10), env_orig)
        m_inf = evaluate_policy(rank_policy(likelihood_ratio_scores(env_inf), env_inf.masses, 0.10), env_inf)
        idx_vague = env_orig.types.index("vague")
        idx_inj = env_orig.types.index("injected")
        self.assertGreater(m_inf.per_type_recall[idx_vague], m_orig.per_type_recall[idx_vague] + 0.05)
        self.assertLess(m_inf.per_type_recall[idx_inj], 0.10)
        self.assertAlmostEqual(m_inf.worst_type_recall, m_inf.per_type_recall[idx_inj], places=10)

    def test_randomized_lp_vertex_invariant_200(self):
        rng = random.Random(999)
        for _ in range(200):
            t_count = rng.randint(2, 5)
            k_count = rng.randint(4, 15)
            f_types = []
            for _t in range(t_count):
                raw = [rng.random() + 0.01 for _k in range(k_count)]
                s = sum(raw)
                f_types.append(tuple(v / s for v in raw))
            raw_m = [rng.random() + 0.05 for _k in range(k_count)]
            sm = sum(raw_m)
            masses = tuple(v / sm for v in raw_m)
            weights = tuple(1.0 / t_count for _t in range(t_count))
            budget = rng.uniform(0.05, 0.85)
            pi, z_opt, _ = solve_robust_lp(f_types, weights, masses, budget, rho=1.0, kappa=0.0)
            audit_rate = sum(m * p for m, p in zip(masses, pi))
            self.assertLessEqual(audit_rate, budget + 1e-8)
            self.assertGreaterEqual(z_opt, budget - 1e-8)
            frac = sum(1 for p in pi if 1e-7 < p < 1.0 - 1e-7)
            self.assertLessEqual(frac, t_count)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAuditStarvationCPU)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
