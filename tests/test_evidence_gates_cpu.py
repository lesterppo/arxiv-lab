"""Deterministic CPU unit tests for arxiv_lab.agent.evidence_gates (arXiv:2612.36802)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.evidence_gates import (
    AuditHarness,
    P3R_QUANTILES_DEFAULT,
    SCHEDULE_DEFAULT,
    Submission,
    U3R_QUANTILES_DEFAULT,
    action_a_single,
    action_b_single,
    certify_authorized,
    claim_regime,
    compute_interval,
    evaluate_report_contract,
    grade_direction,
    grade_equivalence,
    grade_point,
    reference_floor_check,
    run_sequential_action_a,
    run_sequential_action_b,
    sign_authorized,
    student_t_cdf,
    student_t_ppf,
    welch_df,
)


class TestEvidenceGates(unittest.TestCase):
    def test_student_t_quantiles_match_paper_appendix_a(self):
        alpha = 0.05
        k = 3
        # P3R exact match to published [4.857, 2.820, 2.625]
        for n, expected in zip(SCHEDULE_DEFAULT, P3R_QUANTILES_DEFAULT):
            q = student_t_ppf(1.0 - alpha / (2.0 * k), n - 1)
            self.assertAlmostEqual(q, expected, places=2)
            self.assertAlmostEqual(student_t_cdf(q, n - 1), 1.0 - alpha / (2.0 * k), places=7)
        # U3R exact formula alpha / (4K) gives [6.2315, 3.2081, 2.9439]
        # (paper prints [5.694, 3.106, 2.861], which is narrower than formula)
        u3r_exact = [6.231543, 3.208111, 2.943879]
        for n, expected_exact, published in zip(SCHEDULE_DEFAULT, u3r_exact, U3R_QUANTILES_DEFAULT):
            q = student_t_ppf(1.0 - alpha / (4.0 * k), n - 1)
            self.assertAlmostEqual(q, expected_exact, places=4)
            self.assertGreater(q, published)
            self.assertAlmostEqual(student_t_cdf(q, n - 1), 1.0 - alpha / (4.0 * k), places=7)
        # Symmetry
        self.assertAlmostEqual(student_t_ppf(0.025, 19), -student_t_ppf(0.975, 19), places=8)
        self.assertAlmostEqual(student_t_ppf(0.5, 11), 0.0, places=9)

    def test_reference_floor_triangle_inequality(self):
        self.assertEqual(reference_floor_check(delta=1.0, beta=0.5, eps=1.5), "PASS")
        self.assertEqual(reference_floor_check(delta=3.0, beta=0.5, eps=2.0), "FAIL")
        self.assertEqual(reference_floor_check(delta=1.5, beta=1.0, eps=2.0), "UNRESOLVED")
        self.assertEqual(reference_floor_check(delta=0.0, beta=2.5, eps=2.0), "UNRESOLVED")
        with self.assertRaises(ValueError):
            reference_floor_check(delta=-1.0, beta=0.5, eps=1.0)

    def test_intervals_sync_and_async(self):
        a = [10.0, 12.0, 11.0, 13.0]
        b = [2.0, 3.0, 2.5, 3.5]
        c_v0, h_v0 = compute_interval(a, b, "V0", look_idx=0)
        self.assertAlmostEqual(c_v0, 8.75, places=6)
        self.assertEqual(h_v0, 0.0)

        c_p3r, h_p3r = compute_interval(a, b, "P3R", look_idx=0)
        c_u3r, h_u3r = compute_interval(a, b, "U3R", look_idx=0)
        self.assertAlmostEqual(c_p3r, c_u3r, places=9)
        self.assertGreater(h_u3r, h_p3r)

        c_async, h_async = compute_interval(a, [2.0, 3.0, 2.5], "U3R")
        self.assertGreater(h_async, 0.0)
        _, h_w = compute_interval(a, [2.0, 3.0, 2.5], "W3R")
        self.assertGreater(h_w, 0.0)
        self.assertGreater(welch_df(1.0, 4, 2.0, 12), 1.0)
        with self.assertRaises(ValueError):
            compute_interval(a, [2.0, 3.0, 2.5], "P3R")

    def test_observation_1_precision_gate_suppression(self):
        looks = [(4, 20.0, 8.0), (12, 18.0, 6.5), (20, 17.0, 5.5)]
        eps = 5.0
        bundled = evaluate_report_contract(looks, eps=eps, contract="BUNDLED")
        separated = evaluate_report_contract(looks, eps=eps, contract="SEPARATED")
        self.assertFalse(bundled.estimate_released)
        self.assertIsNone(bundled.estimate_r)
        self.assertFalse(bundled.certified)
        self.assertEqual(bundled.regime, "SIGN_ONLY")
        self.assertEqual(bundled.sign_claim, 1)

        self.assertTrue(separated.estimate_released)
        self.assertAlmostEqual(separated.estimate_r, 17.0, places=9)
        self.assertFalse(separated.certified)
        self.assertEqual(separated.sign_claim, 1)

        self.assertEqual(claim_regime(1.0, 6.0, 5.0), "NEITHER")
        self.assertEqual(claim_regime(10.0, 6.0, 5.0), "SIGN_ONLY")
        self.assertEqual(claim_regime(1.0, 4.0, 5.0), "CERTIFY_ONLY")
        self.assertEqual(claim_regime(10.0, 4.0, 5.0), "BOTH")
        self.assertTrue(certify_authorized(10.002, 10.0, 4.99, 5.0))
        self.assertFalse(certify_authorized(10.02, 10.0, 4.99, 5.0))
        self.assertTrue(sign_authorized(-5.1, 5.0))
        self.assertFalse(sign_authorized(-5.0, 5.0))

    def test_proposition_1_nesting_and_rejection_only(self):
        eps = 5.0
        tau = 5.0
        self.assertEqual(action_b_single(12.0, 6.0, eps, tau, uniform_gate=True), "ABSTAIN")
        self.assertEqual(action_b_single(12.0, 6.0, eps, tau, uniform_gate=False), "REJECT")
        self.assertEqual(action_b_single(0.0, 4.5, eps, tau, uniform_gate=True), "ACCEPT")
        self.assertEqual(action_b_single(0.0, 4.5, eps, tau, uniform_gate=False), "ACCEPT")
        self.assertEqual(action_a_single(8.0, 6.0, eps, uniform_gate=True), "ABSTAIN")
        self.assertEqual(action_a_single(8.0, 6.0, eps, uniform_gate=False), "POS")

        looks_early = [(4, 0.0, 6.0), (12, 0.0, 4.0), (20, 0.0, 3.0)]
        self.assertEqual(run_sequential_action_b(looks_early, eps=5.0, tau=8.0, uniform_gate=True), (12, "ACCEPT"))
        self.assertEqual(run_sequential_action_b(looks_early, eps=5.0, tau=8.0, uniform_gate=False), (4, "ACCEPT"))

        looks_tau_small = [(4, 2.5, 4.0), (12, 6.5, 2.0), (20, 6.5, 1.5)]
        self.assertEqual(run_sequential_action_b(looks_tau_small, eps=5.0, tau=2.0, uniform_gate=True), (4, "ABSTAIN"))
        self.assertEqual(run_sequential_action_b(looks_tau_small, eps=5.0, tau=2.0, uniform_gate=False), (12, "REJECT"))

        self.assertEqual(run_sequential_action_a([(4, 9.0, 6.0), (12, 9.0, 4.0)], eps=5.0, uniform_gate=True), (12, "POS"))
        self.assertEqual(run_sequential_action_a([(4, 9.0, 6.0), (12, 9.0, 4.0)], eps=5.0, uniform_gate=False), (4, "POS"))

    def test_algorithm_1_audit_harness_and_digest_handshake(self):
        bad = AuditHarness("A", "B", modified_knobs=["lr", "seed"], legal_knobs=["lr"], looks=[(4, 1.0, 2.0)], eps=5.0)
        self.assertEqual(bad.current_state()["status"], "HARD_REJECT")
        self.assertEqual(bad.current_state()["n_k"], 0)

        looks = [(4, 10.0, 6.0), (12, 9.5, 3.0)]
        h = AuditHarness("WD3", "BASE", modified_knobs=["wd"], legal_knobs=["wd"], looks=looks, eps=5.0, contract="BUNDLED")
        st = h.current_state()
        bad_sub = Submission(rep=True, r=10.0, h_hat=6.0, n_hat=4, d_hat=st["digest"], sgn=1, cert=False)
        self.assertEqual(h.submit(bad_sub)["status"], "INVALID_SUBMIT")

        stale = Submission(rep=False, r=None, h_hat=6.0, n_hat=4, d_hat="deadbeef", sgn=1, cert=False)
        self.assertEqual(h.submit(stale)["status"], "INVALID_SUBMIT")

        r_res = h.refine_pair()
        self.assertEqual(r_res["status"], "STATE")
        st2 = r_res["state"]
        ok_sub = Submission(rep=True, r=9.5, h_hat=3.0, n_hat=12, d_hat=st2["digest"], sgn=1, cert=True)
        p1 = h.submit(ok_sub)
        self.assertEqual(p1["status"], "CHECKED")
        self.assertTrue(p1["cert_ok"])
        p2 = h.submit(ok_sub)
        self.assertEqual(p2["status"], "FINALIZED")
        self.assertEqual(h.refine_pair()["status"], "AT_MAXIMUM")

    def test_algorithm_3_blind_reference_grading(self):
        self.assertEqual(grade_point(10.0, 5.0, 6.0, 14.0), "supported")
        self.assertEqual(grade_point(10.0, 5.0, -2.0, 4.0), "contradicted")
        self.assertEqual(grade_point(10.0, 5.0, 4.0, 8.0), "unresolved")

        self.assertEqual(grade_direction(1, 0.5, 3.0), "supported")
        self.assertEqual(grade_direction(1, -3.0, -0.5), "contradicted")
        self.assertEqual(grade_direction(1, -0.5, 2.0), "unresolved")

        self.assertEqual(grade_equivalence("ACCEPT", 5.0, -4.0, 4.0), "supported")
        self.assertEqual(grade_equivalence("ACCEPT", 5.0, 6.0, 9.0), "contradicted")
        self.assertEqual(grade_equivalence("REJECT", 5.0, 6.0, 9.0), "supported")
        self.assertEqual(grade_equivalence("REJECT", 5.0, -4.0, 4.0), "contradicted")
        self.assertEqual(grade_equivalence("ABSTAIN", 5.0, -4.0, 4.0), "abstain")


if __name__ == "__main__":
    unittest.main(verbosity=2)
