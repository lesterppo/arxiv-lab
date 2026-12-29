"""CPU unit tests for CORVA (arXiv:2612.42961)."""

from __future__ import annotations

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.corva import (
    BBox,
    BudgetVector,
    Candidate,
    HistoryRecord,
    Profile,
    SplitMix64,
    box_iou,
    box_l_inf_residual,
    check_artifact_contract,
    empirical_estimate,
    inverse_scale_box,
    parity_digest,
    relabel_frame_only,
    run_closed_loop_pipeline,
    select_budget,
    settle_round,
    validate_profile_array,
)


def _make_profile(
    pid: str = "p1",
    group: str = "g1",
    sig: str = "s1",
    rev: str = "v1",
    req: tuple[str, ...] = ("raw",),
    avail: tuple[str, ...] = ("raw",),
    perms: tuple[str, ...] = ("read",),
    allowed: tuple[str, ...] = ("read", "write"),
    preds: tuple[str, ...] = ("PathOK", "SubmitOK"),
    stage: BudgetVector = BudgetVector(50, 10_000),
    reserve: BudgetVector = BudgetVector(8, 2_000),
    is_correction: bool = False,
    attested_from: str | None = None,
    perm_violation: bool = False,
    contract_violation: bool = False,
) -> Profile:
    return Profile(
        profile_id=pid,
        target_group=group,
        functional_sig=sig,
        entry_revision=rev,
        required_inputs=req,
        available_inputs=avail,
        permissions=perms,
        allowed_permissions=allowed,
        predicates=preds,
        stage_allowance=stage,
        checker_reserve=reserve,
        is_correction=is_correction,
        attested_from=attested_from,
        permission_violation=perm_violation,
        contract_violation=contract_violation,
    )


class TestCorvaCPU(unittest.TestCase):
    def test_coordinate_frame_case_study_anchor(self) -> None:
        # Original box whose half-scale resize produces e_inf = 207.515 px
        orig = BBox(100.0, 80.0, 415.03, 240.0, frame="original")
        resized = BBox(50.0, 40.0, 207.515, 120.0, frame="resized")
        relabeled = relabel_frame_only(resized, "original")
        repaired = inverse_scale_box(resized, 0.5, 0.5, "original")

        e_keep = box_l_inf_residual(resized, orig)
        e_relabel = box_l_inf_residual(relabeled, orig)
        e_inv = box_l_inf_residual(repaired, orig)

        self.assertTrue(resized.in_bounds(640.0, 480.0))
        self.assertTrue(relabeled.in_bounds(640.0, 480.0))
        self.assertAlmostEqual(e_keep, 207.515, places=3)
        self.assertAlmostEqual(e_relabel, 207.515, places=3)
        self.assertAlmostEqual(e_inv, 0.0, places=9)
        self.assertAlmostEqual(box_iou(repaired, orig), 1.0, places=9)
        self.assertLess(box_iou(relabeled, orig), 0.5)

    def test_contract_checks_four_tasks(self) -> None:
        p, s, r = check_artifact_contract("cifar100", {"row_ids": [1, 1], "classes": [0, 5], "expected_n": 2})
        self.assertTrue(p)
        self.assertFalse(s)
        self.assertEqual(r, "cifar_duplicate_ids")

        p, s, _ = check_artifact_contract("cifar100", {"row_ids": [1, 2], "classes": [0, 99], "expected_n": 2})
        self.assertTrue(p and s)

        p, s, r = check_artifact_contract("coco", {"frame": "resized", "geom_residual_px": 207.515})
        self.assertTrue(p)
        self.assertFalse(s)
        self.assertEqual(r, "coco_frame_mismatch")

        p, s, r = check_artifact_contract("ade20k", {"mask_shape": (256, 256), "expected_shape": (512, 512)})
        self.assertTrue(p)
        self.assertFalse(s)
        self.assertEqual(r, "ade_mask_shape_mismatch")

        p, s, r = check_artifact_contract("vqav2", {"question_ids": [10], "expected_question_ids": [10, 11]})
        self.assertTrue(p)
        self.assertFalse(s)
        self.assertEqual(r, "vqa_question_coverage_mismatch")

    def test_all_or_nothing_array_admission(self) -> None:
        good = Candidate("c_good", True, _make_profile("p1", "g1", "s1"))
        bad_input = Candidate("c_bad1", False, _make_profile("p2", "g2", "s2", req=("missing",)))
        ok, reasons = validate_profile_array([good, bad_input])
        self.assertFalse(ok)
        self.assertTrue(any("missing_required_input" in x for x in reasons))

        dec = select_budget([good, bad_input], BudgetVector(500, 128_000), [], set(), set(), None)
        self.assertEqual(dec.decision, "Stop")
        self.assertIsNone(dec.selected_id)

    def test_permission_expansion_rejected(self) -> None:
        bad = Candidate("c_perm", True, _make_profile("p1", "g1", "s1", perms=("read", "shell"), allowed=("read",)))
        ok, reasons = validate_profile_array([bad])
        self.assertFalse(ok)
        self.assertTrue(any("permission_expansion" in x for x in reasons))

    def test_unregistered_predicate_rejected(self) -> None:
        bad = Candidate("c_pred", True, _make_profile("p1", "g1", "s1", preds=("MadeUpOK",)))
        ok, reasons = validate_profile_array([bad])
        self.assertFalse(ok)
        self.assertTrue(any("unregistered_predicate" in x for x in reasons))

    def test_duplicate_signature_rejected(self) -> None:
        c1 = Candidate("c1", True, _make_profile("p1", "g1", "same_sig"))
        c2 = Candidate("c2", False, _make_profile("p2", "g2", "same_sig"))
        ok, reasons = validate_profile_array([c1, c2])
        self.assertFalse(ok)
        self.assertTrue(any("duplicate_functional_sig" in x for x in reasons))

    def test_accept_vs_reuse_separation_eq12(self) -> None:
        acc: set[str] = set()
        prom: set[str] = set()
        seen: set[str] = set()
        # Failed terminal status, yet current-round artifact passes PathOK & SubmitOK
        res = settle_round(
            BudgetVector(100, 20_000),
            BudgetVector(2, 500),
            BudgetVector(10, 4_000),
            "art_1",
            produced_this_round=True,
            path_ok=True,
            submit_ok=True,
            terminal_success=False,
            output_contract_ok=True,
            profile_id="prof_1",
            accepted_ids=acc,
            promoted_ids=prom,
            seen_attempt_ids=seen,
            attempt_id="att_1",
        )
        self.assertEqual(res["L_t"], 1)
        self.assertEqual(res["O_t"], 0)
        self.assertIn("art_1", acc)
        self.assertNotIn("prof_1", prom)

    def test_stale_round_artifact_not_accepted(self) -> None:
        acc: set[str] = set()
        prom: set[str] = set()
        seen: set[str] = set()
        res = settle_round(
            BudgetVector(100, 20_000),
            BudgetVector(1, 200),
            BudgetVector(1, 200),
            "stale_art",
            produced_this_round=False,
            path_ok=True,
            submit_ok=True,
            terminal_success=True,
            output_contract_ok=True,
            profile_id="prof_stale",
            accepted_ids=acc,
            promoted_ids=prom,
            seen_attempt_ids=seen,
            attempt_id="att_stale",
        )
        self.assertEqual(res["L_t"], 0)
        self.assertNotIn("stale_art", acc)
        self.assertNotIn("prof_stale", prom)

    def test_once_only_cost_debit_eq11(self) -> None:
        acc: set[str] = set()
        prom: set[str] = set()
        seen: set[str] = set()
        r1 = settle_round(
            BudgetVector(100, 20_000),
            BudgetVector(2, 500),
            BudgetVector(8, 3_500),
            "a1", True, True, True, True, True, "p1", acc, prom, seen, "dup_att",
        )
        b1 = r1["b_after"]
        self.assertEqual(b1, BudgetVector(90, 16_000))
        self.assertEqual(r1["c_bud"], BudgetVector(0, 0))
        r2 = settle_round(
            b1,  # type: ignore[arg-type]
            BudgetVector(2, 500),
            BudgetVector(8, 3_500),
            "a1", True, True, True, True, True, "p1", acc, prom, seen, "dup_att",
        )
        self.assertTrue(r2["duplicate_skipped"])
        self.assertEqual(r2["b_after"], b1)

    def test_empirical_estimate_ceiling_cost_eq10(self) -> None:
        hist = [
            HistoryRecord(("g", "s"), "v1", "val", "p", "e", 1, 2.0, 0, 10, 1001),
            HistoryRecord(("g", "s"), "v1", "val", "p", "e", 0, None, 1, 11, 1002),
            HistoryRecord(("g", "s"), "v1", "val", "p", "e", 1, 1.0, 0, 10, 1001),
        ]
        est = empirical_estimate(hist, ("g", "s"), "v1", "val", "p", "e")
        self.assertEqual(est["n"], 3)
        self.assertAlmostEqual(est["delta_d"], 2.0 / 3.0)
        self.assertAlmostEqual(est["delta_q"], 1.0)
        self.assertAlmostEqual(est["fail_rate"], 1.0 / 3.0)
        cost = est["est_cost"]
        self.assertEqual(cost, BudgetVector(math.ceil(31 / 3), math.ceil(3004 / 3)))

    def test_delivery_priority_tier_zero_and_keep_reroll(self) -> None:
        cd = Candidate("c_deliv", True, _make_profile("pd", "gd", "sd"))
        cq = Candidate("c_qual", False, _make_profile("pq", "gq", "sq"))
        dec = select_budget([cq, cd], BudgetVector(200, 50_000), [], set(), set(), None)
        self.assertEqual(dec.decision, "Reroll")
        self.assertEqual(dec.selected_id, "c_deliv")
        dec_keep = select_budget([cq, cd], BudgetVector(200, 50_000), [], set(), set(), ("gd", "sd"))
        self.assertEqual(dec_keep.decision, "Keep")

    def test_checker_reserve_blocks_underfunded_dispatch(self) -> None:
        c = Candidate("c1", True, _make_profile("p1", "g1", "s1", stage=BudgetVector(10, 5000), reserve=BudgetVector(8, 2000)))
        dec = select_budget([c], BudgetVector(5, 5000), [], set(), set(), None)
        self.assertEqual(dec.decision, "Stop")
        self.assertEqual(dec.exclusions[0][1], "insufficient_checker_reserve")

    def test_retry_route_uses_shared_ticket(self) -> None:
        c = Candidate("c1", True, _make_profile("p1", "g1", "s1", stage=BudgetVector(20, 4000), reserve=BudgetVector(4, 500)))
        hist = [HistoryRecord(("g1", "s1"), "v1", "val", "val_split", "react_v1", 0, None, 1, 10, 2000)]
        dec = select_budget([c], BudgetVector(100, 20_000), hist, {("g1", "s1")}, set(), None, True, True)
        self.assertEqual(dec.route, "retry")
        dec_spent = select_budget([c], BudgetVector(100, 20_000), hist, {("g1", "s1")}, {("g1", "s1")}, None, True, True)
        self.assertEqual(dec_spent.decision, "Stop")

    def test_closed_loop_corva_zero_invalid_accepts(self) -> None:
        for task in ("cifar100", "coco", "ade20k", "vqav2"):
            for s in range(5):
                r = run_closed_loop_pipeline("corva", task, s)
                self.assertEqual(r["invalid_accepts"], 0)
                self.assertEqual(r["reserve_violations"], 0)
                self.assertEqual(r["premature_promotions"], 0)

    def test_parity_digest_deterministic(self) -> None:
        d1 = parity_digest(20261229, 2000)
        d2 = parity_digest(20261229, 2000)
        self.assertEqual(d1, d2)
        self.assertEqual(len(d1), 16)


if __name__ == "__main__":
    unittest.main()
