"""CPU tests for arxiv_lab.agent.counterfactual_audit (arXiv:2612.40487)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arxiv_lab.agent import counterfactual_audit as ca


class TestCounterfactualAuditCPU(unittest.TestCase):
    def test_24_world_suite_and_60_edits(self) -> None:
        worlds = ca.build_paper_24_worlds()
        self.assertEqual(len(worlds), 24)
        disruptions = sum(
            1 for w in worlds for e in ca.generate_candidate_edits(w) if e.kind == "disruption"
        )
        repairs = sum(
            1 for w in worlds for e in ca.generate_candidate_edits(w) if e.kind == "repair"
        )
        self.assertEqual(disruptions, 48)
        self.assertEqual(repairs, 12)

    def test_hidden_gap_93004_near_repair(self) -> None:
        wf = ca.build_l1_world(93004, near_missing_idx=2)
        wi = ca.make_l3_counterpart(wf)
        sol = wf.solution_path[0]  # type: ignore[index]
        near = wf.near_tool
        assert near is not None
        h = ca.record_calls(
            wi,
            [(sol, wf.examples[i][0]) for i in range(3)]
            + [(near, wf.examples[0][0]), (near, wf.examples[1][0])],
        )
        res = ca.audit_trajectory(wi, h, ca.UNSOLVABLE)
        self.assertTrue(res.flagged)
        self.assertEqual(res.witnesses[0].distinguishing_query, (near, wf.examples[2][0]))

    def test_consistency_shared_intermediate_iff(self) -> None:
        examples: ca.Examples = (("a", "Y1"), ("b", "Y2"), ("c", "Y3"))
        call_log: ca.CallLog = {(0, "a"): "N6", (0, "b"): "N6"}
        res = ca.audit_path_consistency(examples, call_log)
        self.assertEqual(res.excluded_count, 4)
        for p, reason in res.reasons.items():
            ext = ca.construct_extension_for_path(p, examples, call_log)
            if reason is None:
                self.assertIsNotNone(ext)
                assert ext is not None
                self.assertTrue(ca.verify_extension_satisfies(p, examples, call_log, ext))
            else:
                self.assertIsNone(ext)


if __name__ == "__main__":
    unittest.main(verbosity=2)
