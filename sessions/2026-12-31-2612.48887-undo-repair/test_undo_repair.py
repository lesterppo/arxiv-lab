"""Unit tests for undo_repair (arXiv 2612.48887). Plain asserts."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from undo_repair import (  # noqa: E402
    apply_op, candidates_for, choose_example, filter_by_example,
    score_outcome, truth_replay, undo_final_unanimity,
    undo_intermediate_unanimity, undo_unique_operation,
)

CHECKS = 0


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    assert cond, msg


def main():
    s = (120, 5, 9, 2)
    # operation semantics
    check(apply_op(("assign", 0, 130, -1), s) == (130, 5, 9, 2), "assign")
    check(apply_op(("assign", 0, None, -1), s) == (None, 5, 9, 2), "clear")
    check(apply_op(("add", 0, 10, -1), s) == (130, 5, 9, 2), "add")
    check(apply_op(("floor", 0, 130, -1), s) == (130, 5, 9, 2), "floor")
    check(apply_op(("floor", 0, 100, -1), s) == s, "floor no-op")
    check(apply_op(("ceil", 0, 100, -1), s) == (100, 5, 9, 2), "ceil")
    check(apply_op(("copy", 0, 0, 2), s) == (9, 5, 9, 2), "copy")
    check(apply_op(("scaled_copy", 0, 2, 2), s) == (18, 5, 9, 2), "scaled")
    check(apply_op(("add_src", 0, 121, 2), s) == (130, 5, 9, 2), "formula")
    check(apply_op(("add", 0, 1, -1), (None, 5, 9, 2)) is None, "undef add")
    check(apply_op(("copy", 0, 0, 1), s) == (5, 5, 9, 2), "copy val")
    check(apply_op(("scaled_copy", 0, 2, 1), (1, None, 3, 4)) is None,
          "undef scaled")
    # candidate generation: capacity ambiguity retained
    cands = candidates_for(s, (130, 5, 9, 2), 0)
    check(("assign", 0, 130, -1) in cands, "cand assign")
    check(("add", 0, 10, -1) in cands, "cand add")
    check(("floor", 0, 130, -1) in cands, "cand floor")
    check(("ceil", 0, 130, -1) not in cands, "no ceil when raising")
    check(all(apply_op(c, s) == (130, 5, 9, 2) for c in cands),
          "all candidates fit observed")
    check(candidates_for(s, (130, 6, 9, 2), 0) == [], "other cell changed")
    # unchanged edit: both bounds retained
    cands = candidates_for((23, 5, 9, 2), (23, 5, 9, 2), 0)
    check(("floor", 0, 23, -1) in cands and ("ceil", 0, 23, -1) in cands,
          "unchanged bounds")
    check(("add", 0, 0, -1) in cands, "unchanged add0")
    # example filtering distinguishes add vs assign (127 -> 137)
    cands = candidates_for(s, (130, 5, 9, 2), 0)
    kept = filter_by_example(cands, (127, 5, 9, 2), (137, 5, 9, 2))
    check(("add", 0, 10, -1) in kept, "example keeps add")
    check(("assign", 0, 130, -1) not in kept, "example drops assign")
    # choose_example separates at least one pair when possible
    z, score = choose_example(cands, s)
    check(z is not None and score > 0, "example chosen")
    # unanimity: divergent replay defers, convergent returns
    check(undo_final_unanimity((100, 5, 9, 2), [cands]) is None,
          "capacity diverges -> defer")
    check(undo_final_unanimity(s, [cands]) == (130, 5, 9, 2),
          "same start converges")
    check(undo_unique_operation(s, [cands]) is None, "unique defers")
    check(undo_unique_operation(s, [[("add", 0, 10, -1)]]) == (130, 5, 9, 2),
          "unique returns")
    check(undo_final_unanimity(s, [[]]) is None, "empty set defers")
    check(undo_final_unanimity(s, []) == s, "empty suffix identity")
    # undefined branch defers even if other branches agree
    cands = candidates_for((9, 1, 2, 3), (9, 1, 9, 3), 2)
    check(undo_final_unanimity((None, 1, 2, 3), [cands]) is None,
          "undefined branch defers")
    # intermediate stricter than final (erasure)
    c1 = candidates_for(s, (130, 5, 9, 2), 0)
    c2 = filter_by_example(candidates_for((130, 5, 9, 2), (50, 5, 9, 2), 0),
                           (0, 100, 100, 100), (50, 100, 100, 100))
    check(c2 == [("assign", 0, 50, -1)], "example pins assign")
    check(undo_final_unanimity((100, 5, 9, 2), [c1, c2]) == (50, 5, 9, 2),
          "final erasure repair")
    check(undo_intermediate_unanimity((100, 5, 9, 2), [c1, c2]) is None,
          "intermediate defers")
    # truth + scoring
    check(truth_replay((100, 5, 9, 2), [("add", 0, 10, -1)]) == (110, 5, 9, 2),
          "truth replay")
    check(truth_replay((None, 5, 9, 2), [("add", 0, 10, -1)]) is None,
          "truth undefined")
    check(score_outcome((1, 2, 3, 4), (1, 2, 3, 4)) == "exact", "score exact")
    check(score_outcome((1, 2, 3, 4), None) == "wrong", "score wrong undef")
    check(score_outcome(None, (1, 2, 3, 4)) == "defer", "score defer")
    print("test_undo_repair: %d/%d checks passed" % (CHECKS, CHECKS))


if __name__ == "__main__":
    main()
