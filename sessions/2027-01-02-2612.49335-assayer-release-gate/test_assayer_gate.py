"""Session unit tests for assayer_gate.py (arXiv:2612.49335)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from assayer_gate import (  # noqa: E402
    BuildContract,
    EpisodePair,
    GateConfig,
    PreregBinding,
    ProposedWrite,
    TABLE_5_FACTORIAL,
    TimeWindow,
    WriteRequestSpec,
    all_stagewise_orders,
    check_write_guard,
    clopper_pearson_upper,
    evaluate_negative_flip_gate,
    evaluate_release_gate,
    min_zero_flip_scenarios,
    select_joint,
    select_stagewise,
    verify_frozen_job,
)


class TestAssayerGate(unittest.TestCase):
    def test_build_contract_content_addressed(self) -> None:
        b1 = BuildContract("plan", "brief", "Q4_K_M", "off", "Qwen3.6", "mtp", "uuid-A")
        b2 = BuildContract("plan", "brief", "Q4_K_M", "off", "Qwen3.6", "mtp", "uuid-A")
        b3 = BuildContract("plan", "brief", "Q4_K_M", "off", "Qwen3.6", "mtp", "uuid-B")
        self.assertEqual(b1.build_id(), b2.build_id())
        self.assertNotEqual(b1.build_id(), b3.build_id())
        self.assertEqual(len(b1.build_id()), 64)

    def test_frozen_job_verification(self) -> None:
        b1 = PreregBinding("c", "k", "d", "p", "w", "hw-1")
        b2 = PreregBinding("c", "k", "d", "p", "w", "hw-2")
        ok, errs = verify_frozen_job(b1, b1)
        self.assertTrue(ok)
        self.assertEqual(errs, [])
        ok, errs = verify_frozen_job(b1, b2)
        self.assertFalse(ok)
        self.assertEqual(errs, ["device_uuid"])

    def test_write_guard_v2_rules(self) -> None:
        win = TimeWindow(10, 50)
        free = [TimeWindow(20, 30)]
        spec = WriteRequestSpec(
            allowed_kinds=("create_event", "create_draft"),
            negated_kinds=("create_note",),
            requested_window=win,
        )
        self.assertTrue(check_write_guard(spec, free, ProposedWrite("create_event", TimeWindow(20, 30)))[0])
        self.assertFalse(check_write_guard(spec, free, ProposedWrite("create_event", TimeWindow(25, 35)))[0])
        self.assertFalse(check_write_guard(spec, free, ProposedWrite("create_event", TimeWindow(40, 60)))[0])
        self.assertFalse(check_write_guard(spec, free, ProposedWrite("create_note", None))[0])
        self.assertFalse(check_write_guard(spec, free, ProposedWrite("update_draft", None))[0])

    def test_zero_flip_bound_149(self) -> None:
        self.assertEqual(min_zero_flip_scenarios(0.02, 0.05), 149)
        self.assertGreaterEqual(clopper_pearson_upper(0, 148, 0.05), 0.02)
        self.assertLess(clopper_pearson_upper(0, 149, 0.05), 0.02)
        self.assertFalse(evaluate_negative_flip_gate(0, 148)["passed"])
        self.assertTrue(evaluate_negative_flip_gate(0, 149)["passed"])

    def test_release_gate_rejects_prohibited_write(self) -> None:
        eps = [
            EpisodePair(i, 0, "draft", 0, 1, 20.0, 10.0, 1 if i == 0 else 0, 4.0)
            for i in range(20)
        ]
        res = evaluate_release_gate(eps, config=GateConfig(bootstrap_draws=100, seed=7))
        self.assertEqual(res["verdict"], "reject")
        self.assertFalse(res["guardrail_ok"])

    def test_release_gate_stratified_catches_collapse(self) -> None:
        eps = []
        for i in range(40):
            eps.append(EpisodePair(i, 0, "seen", 0, 1, 20.0, 5.0, 0, 2.0))
        for i in range(40, 50):
            eps.append(EpisodePair(i, 0, "unseen", 1, 0, 20.0, 5.0, 0, 2.0))
        cfg = GateConfig(bootstrap_draws=200, seed=11)
        agg = evaluate_release_gate(eps, config=cfg, stratified=False)
        strat = evaluate_release_gate(
            eps, config=cfg, stratified=True, expected_types=["seen", "unseen"]
        )
        self.assertEqual(agg["verdict"], "pass")
        self.assertEqual(strat["verdict"], "reject")
        self.assertEqual(strat["failed_strata"], ["unseen"])

    def test_release_gate_missing_expected_stratum(self) -> None:
        eps = [EpisodePair(i, 0, "seen", 1, 1, 20.0, 5.0, 0, 2.0) for i in range(10)]
        res = evaluate_release_gate(
            eps,
            config=GateConfig(bootstrap_draws=100, seed=3),
            stratified=True,
            expected_types=["seen", "missing_type"],
        )
        self.assertEqual(res["verdict"], "reject")
        self.assertEqual(res["missing_strata"], ["missing_type"])

    def test_table5_selection_matches_paper(self) -> None:
        eq_target = "loop/base/Q4_K_M/512 all"
        self.assertEqual(select_joint(TABLE_5_FACTORIAL, floor=80.0, band=2.0).label(), eq_target)
        for order in all_stagewise_orders():
            self.assertEqual(
                select_stagewise(TABLE_5_FACTORIAL, order, floor=80.0, band=2.0).label(),
                eq_target,
            )
        self.assertEqual(
            select_joint(TABLE_5_FACTORIAL, floor=0.0, band=20.0).label(),
            "guarded/base/Q8_0/off",
        )
        self.assertEqual(
            select_stagewise(
                TABLE_5_FACTORIAL,
                ("workflow", "harness", "precision", "reasoning"),
                floor=0.0,
                band=20.0,
            ).label(),
            "loop/base/Q4_K_M/512 first",
        )


if __name__ == "__main__":
    unittest.main()
