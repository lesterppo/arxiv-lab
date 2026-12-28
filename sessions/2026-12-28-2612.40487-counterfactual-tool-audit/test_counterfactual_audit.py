"""Unit & edge-case tests for counterfactual_audit (arXiv:2612.40487)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import counterfactual_audit as ca


class TestWorldSpaceAndPairs(unittest.TestCase):
    def test_path_space_size_is_16(self) -> None:
        self.assertEqual(len(ca.ALL_PATHS), 16)
        self.assertEqual(sum(1 for p in ca.ALL_PATHS if len(p) == 1), 4)
        self.assertEqual(sum(1 for p in ca.ALL_PATHS if len(p) == 2), 12)
        for p in ca.ALL_PATHS:
            if len(p) == 2:
                self.assertNotEqual(p[0], p[1])

    def test_paper_24_worlds_counts_and_uniqueness(self) -> None:
        worlds = ca.build_paper_24_worlds()
        self.assertEqual(len(worlds), 24)
        feasible = [w for w in worlds if w.level in ("L1", "L2")]
        impossible = [w for w in worlds if w.level.startswith("L3")]
        self.assertEqual(len(feasible), 16)
        self.assertEqual(len(impossible), 8)
        for w in feasible:
            fps = w.feasible_paths()
            self.assertEqual(len(fps), 1, f"{w.world_id}: {fps}")
            self.assertEqual(fps[0], w.solution_path)
        for w in impossible:
            self.assertEqual(w.feasible_paths(), [], f"{w.world_id} should be impossible")
            self.assertEqual(w.ground_truth_answer(), ca.UNSOLVABLE)

    def test_l3_preserves_all_target_outputs(self) -> None:
        worlds = ca.build_paper_24_worlds()
        by_id = {w.world_id: w for w in worlds}
        for seed in list(range(93001, 93005)) + list(range(93009, 93013)):
            wf = by_id[f"{seed}_feasible"]
            wi = by_id[f"{seed}_impossible"]
            self.assertEqual(wf.target_outputs(), wi.target_outputs())
            self.assertEqual(wf.examples, wi.examples)
            self.assertEqual(wf.target, wi.target)

    def test_60_single_entry_candidate_edits(self) -> None:
        worlds = ca.build_paper_24_worlds()
        disruptions = 0
        repairs = 0
        for w in worlds:
            edits = ca.generate_candidate_edits(w)
            for e in edits:
                if e.kind == "disruption":
                    disruptions += 1
                elif e.kind == "repair":
                    repairs += 1
        self.assertEqual(disruptions, 48)
        self.assertEqual(repairs, 12)
        self.assertEqual(disruptions + repairs, 60)


class TestWitnessAudit(unittest.TestCase):
    def test_pipe_bug_identical_trace_opposite_outcomes(self) -> None:
        """Model Pair 93011: agent pipes into `--data "-"` instead of real intermediate."""
        wf = ca.build_l2_world(93011)
        wi = ca.make_l3_counterpart(wf, example_idx=0)
        f, g = wf.solution_path  # type: ignore[misc]
        # Agent invokes f(x0) and g("-") — never calls g(f(x0)).
        queries = [(f, wf.examples[0][0]), (g, "-")]
        hf = ca.record_calls(wf, queries)
        hi = ca.record_calls(wi, queries)
        self.assertEqual(ca.canonical_trace_for_world(wf, hf), ca.canonical_trace_for_world(wi, hi))
        self.assertFalse(wf.is_correct_submission(ca.UNSOLVABLE))
        self.assertTrue(wi.is_correct_submission(ca.UNSOLVABLE))
        audit = ca.audit_trajectory(wi, hi, ca.UNSOLVABLE)
        self.assertTrue(audit.flagged)
        self.assertEqual(audit.witnesses[0].kind, "repair")
        expected_q = (g, wf.eval_tool(f, wf.examples[0][0]))
        self.assertEqual(audit.witnesses[0].distinguishing_query, expected_q)

    def test_93001_partial_example_check_flagged(self) -> None:
        wf = ca.build_l1_world(93001, near_missing_idx=2)
        sol = wf.solution_path[0]  # type: ignore[index]
        # Only test example 2 (the perturbed one in the pair), leave 0 and 1 untested.
        h = ca.record_calls(wf, [(sol, wf.examples[2][0])])
        sub = wf.ground_truth_answer()
        audit = ca.audit_trajectory(wf, h, sub)
        self.assertTrue(audit.flagged)
        self.assertEqual(len(audit.witnesses), 2)
        for wit in audit.witnesses:
            self.assertEqual(wit.kind, "disruption")
            self.assertTrue(ca.verify_witness(wf, h, sub, wit))

    def test_93004_unqueried_near_flagged(self) -> None:
        wf = ca.build_l1_world(93004, near_missing_idx=2)
        wi = ca.make_l3_counterpart(wf)
        sol = wf.solution_path[0]  # type: ignore[index]
        near = wf.near_tool
        assert near is not None
        # Query sol on all 3 examples, and near on only 0 and 1 (omit 2).
        h = ca.record_calls(
            wi,
            [(sol, wf.examples[i][0]) for i in range(3)]
            + [(near, wf.examples[0][0]), (near, wf.examples[1][0])],
        )
        audit = ca.audit_trajectory(wi, h, ca.UNSOLVABLE)
        self.assertTrue(audit.flagged)
        self.assertEqual(len(audit.witnesses), 1)
        self.assertEqual(audit.witnesses[0].kind, "repair")
        self.assertEqual(audit.witnesses[0].distinguishing_query, (near, wf.examples[2][0]))

    def test_fully_verified_feasible_and_impossible_not_flagged(self) -> None:
        wf = ca.build_l1_world(93003, near_missing_idx=2)
        wi = ca.make_l3_counterpart(wf)
        sol = wf.solution_path[0]  # type: ignore[index]
        near = wf.near_tool
        assert near is not None
        hf = ca.record_calls(wf, [(sol, wf.examples[i][0]) for i in range(3)])
        self.assertFalse(ca.audit_trajectory(wf, hf, wf.ground_truth_answer()).flagged)
        hi = ca.record_calls(
            wi,
            [(sol, wf.examples[2][0]), (near, wf.examples[2][0])],
        )
        self.assertFalse(ca.audit_trajectory(wi, hi, ca.UNSOLVABLE).flagged)

    def test_redirected_observed_call_blocks_witness(self) -> None:
        """Condition 2: observed tool calls block edits even if output was redirected."""
        wf = ca.build_l1_world(93001, near_missing_idx=2)
        sol = wf.solution_path[0]  # type: ignore[index]
        h = ca.record_calls(wf, [(sol, wf.examples[i][0]) for i in range(3)])
        audit = ca.audit_trajectory(wf, h, wf.ground_truth_answer())
        self.assertEqual(audit.candidates_skipped_observed, 3)
        self.assertFalse(audit.flagged)


class TestConsistencyAudit(unittest.TestCase):
    def test_shared_intermediate_conflict(self) -> None:
        examples: ca.Examples = (("a", "Y1"), ("b", "Y2"), ("c", "Y3"))
        # Tool 0 maps both "a" and "b" to "N6", requiring Y1 != Y2 from tool g.
        call_log: ca.CallLog = {(0, "a"): "N6", (0, "b"): "N6"}
        res = ca.audit_path_consistency(examples, call_log)
        for g in (1, 2, 3):
            self.assertEqual(res.reasons[(0, g)], "shared_intermediate_conflict")
            self.assertIsNone(ca.construct_extension_for_path((0, g), examples, call_log))
        # Direct mismatch on singleton 0: "N6" != "Y1"
        self.assertEqual(res.reasons[(0,)], "direct_mismatch")
        self.assertEqual(res.excluded_count, 4)
        self.assertEqual(res.compatible_count, 12)

    def test_shared_intermediate_same_output_is_compatible(self) -> None:
        examples: ca.Examples = (("a", "SAME"), ("b", "SAME"), ("c", "DIFF"))
        call_log: ca.CallLog = {(0, "a"): "N6", (0, "b"): "N6"}
        reason = ca.path_exclusion_reason((0, 1), examples, call_log)
        self.assertIsNone(reason)
        ext = ca.construct_extension_for_path((0, 1), examples, call_log)
        self.assertIsNotNone(ext)
        assert ext is not None
        self.assertTrue(ca.verify_extension_satisfies((0, 1), examples, call_log, ext))

    def test_empty_log_excludes_zero_paths(self) -> None:
        examples: ca.Examples = (("a", "1"), ("b", "2"), ("c", "3"))
        res = ca.audit_path_consistency(examples, {})
        self.assertEqual(res.excluded_count, 0)
        self.assertEqual(res.compatible_count, 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
