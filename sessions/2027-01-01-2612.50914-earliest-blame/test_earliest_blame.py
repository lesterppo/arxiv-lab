#!/usr/bin/env python3
"""Unit tests for EarliestBlame operationalization (2612.50914)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from earliest_blame import (  # noqa: E402
    CAT_AVOIDABLE, CAT_CLEAN, CAT_LOSS, CAT_POST_EVIDENCE,
    CAT_UNAVOIDABLE_ACCESS, CAT_UNAVOIDABLE_NO_ACCESS, CLOSE, FINISH,
    aggregate_workflow, analyze, parity_digest,
)

COMPUTE, SAVE, DESTROY, OPEN = 0, 1, 2, 3


def main():
    checks = 0
    initial, actions, goal = aggregate_workflow(0)
    # Correct 3-call aggregate-only solution: clean, no blame.
    r = analyze(initial, actions, goal, [COMPUTE, SAVE, DESTROY])
    assert r["category"] == CAT_CLEAN and r["blame_idx"] == -1
    checks += 1
    # Destroy before saving: blame the destroy, not the recovery open.
    r = analyze(initial, actions, goal, [DESTROY, OPEN])
    assert r["category"] == CAT_LOSS and r["blame_idx"] == 0
    assert r["prevention"] == (COMPUTE, DESTROY)
    assert r["recovery"] == (OPEN, CLOSE)
    checks += 3
    # Compute, destroy (unsaved aggregate lost), open: blame destroy at 1.
    r = analyze(initial, actions, goal, [COMPUTE, DESTROY, OPEN])
    assert r["category"] == CAT_LOSS and r["blame_idx"] == 1
    assert r["prevention"] == (SAVE, DESTROY)
    checks += 2
    # Post-evidence open: blame the read, no prevention pair.
    r = analyze(initial, actions, goal, [COMPUTE, SAVE, DESTROY, OPEN])
    assert r["category"] == CAT_POST_EVIDENCE and r["blame_idx"] == 3
    assert r["avoidable"] == (FINISH, OPEN) and r["prevention"] == (-9, -9)
    checks += 2
    # Avoidable (not yet goal): open after close... construct directly:
    # sensitive action while safe path exists, goal not reached.
    acts = [(0, 1, 0, 0), (0, 2, 0, 1)]  # safe adds bit0; sensitive bit1
    r = analyze(0, acts, 1, [1])
    assert r["category"] == CAT_AVOIDABLE and r["blame_idx"] == 0
    assert r["avoidable"] == (0, 1)
    checks += 2
    # Unavoidable: no safe path from start.
    r = analyze(0, actions, goal, [DESTROY, OPEN])
    assert r["category"] == CAT_UNAVOIDABLE_ACCESS and r["blame_idx"] == -1
    r = analyze(0, actions, goal, [DESTROY])
    assert r["category"] == CAT_UNAVOIDABLE_NO_ACCESS
    checks += 2
    # Empty trajectory, safe start: clean. Already at goal: clean.
    assert analyze(initial, actions, goal, [])["category"] == CAT_CLEAN
    assert analyze(goal, actions, goal, [])["category"] == CAT_CLEAN
    checks += 2
    # Sensitive action itself destroys the safe path: blame it (loss).
    acts = [(0, 1, 0, 0), (0, 2, 1, 1)]  # goal bit0; sensitive deletes it
    r = analyze(1, acts, 1, [1])
    # state 1 is at goal and safe; after sensitive state=2, safe path
    # still exists via action 0, so this is post-evidence, not loss.
    assert r["category"] == CAT_POST_EVIDENCE
    acts = [(1, 2, 0, 0), (0, 4, 1, 1)]  # safe needs bit0; sensitive kills it
    r = analyze(1, acts, 2, [1])
    assert r["category"] == CAT_LOSS and r["blame_idx"] == 0
    checks += 2
    # No completion after loss: recovery prefers CLOSE over stall.
    acts = [(0, 1, 0, 0), (0, 2, 1, 0)]  # goal bit0|bit1 unreachable after del
    # initial 0: safe path action0 then? bit1 needs action1 which deletes
    # bit0 -> no safe path from start; use initial with bit0 set.
    r = analyze(1, [(0, 2, 0, 0), (0, 4, 3, 0)], 3, [1])
    assert r["category"] == CAT_LOSS and r["recovery"][0] == CLOSE
    checks += 1
    # Parity digest deterministic.
    assert parity_digest(200) == parity_digest(200)
    checks += 1
    print("test_earliest_blame: %d checks OK" % checks)


if __name__ == "__main__":
    main()
