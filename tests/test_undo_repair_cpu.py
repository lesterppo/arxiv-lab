"""CPU test for undo repair (arXiv 2612.48887): alternative-set journal
+ unanimity replay vs unique-operation baseline. Deterministic."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.undo_repair import (  # noqa: E402
    KINDS, SCALES, apply_op, candidates_for, choose_example,
    filter_by_example, score_outcome, truth_replay,
    undo_final_unanimity, undo_intermediate_unanimity,
    undo_unique_operation,
)

CHECKS = 0


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    assert cond, msg


def main():
    s = (120, 5, 9, 2)
    cands = candidates_for(s, (130, 5, 9, 2), 0)
    check(("add", 0, 10, -1) in cands and ("assign", 0, 130, -1) in cands,
          "capacity ambiguity retained")
    check(undo_final_unanimity((100, 5, 9, 2), [cands]) is None,
          "divergent replay defers")
    check(undo_final_unanimity(s, [cands]) == (130, 5, 9, 2), "convergent")
    check(undo_unique_operation(s, [cands]) is None, "unique defers")
    cands_u = candidates_for((9, 1, 2, 3), (9, 1, 9, 3), 2)
    check(undo_final_unanimity((None, 1, 2, 3), [cands_u]) is None,
          "undefined branch defers")

    rng = random.Random(20261231)
    arms = {"final": [0, 0], "intermediate": [0, 0], "unique": [0, 0]}
    n = 3000
    for _ in range(n):
        initial = tuple(None if rng.random() < 0.1 else rng.randrange(31)
                        for _ in range(4))
        total = rng.randrange(4, 7)
        withdraw = rng.randrange(total - 2)
        states, true_ops = [initial], []
        for _t in range(total):
            op = out = None
            for _a in range(20):
                kind = rng.choice(KINDS)
                target, src = rng.randrange(4), rng.randrange(4)
                if src == target:
                    src = (src + 1) % 4
                cur = states[-1][target]
                if kind == "assign":
                    param = None if rng.random() < 0.125 else rng.randrange(41)
                elif kind == "add":
                    param = rng.randrange(-10, 11) or 3
                elif kind == "floor":
                    param = cur + rng.randrange(1, 16) if cur is not None else 0
                elif kind == "ceil":
                    param = cur - rng.randrange(1, 16) if cur is not None else 0
                elif kind == "copy":
                    param = 0
                elif kind == "scaled_copy":
                    param = rng.choice(SCALES)
                else:
                    param = rng.randrange(-10, 11)
                cand = (kind, target, param,
                        src if kind in ("copy", "scaled_copy", "add_src") else -1)
                out = apply_op(cand, states[-1])
                if out is not None:
                    op = cand
                    break
            if op is None:
                op, out = ("assign", 0, 7, -1), apply_op(("assign", 0, 7, -1),
                                                        states[-1])
            true_ops.append(op)
            states.append(out)
        cand_sets = []
        for t in range(withdraw + 1, total):
            cs = candidates_for(states[t], states[t + 1], true_ops[t][1])
            if rng.random() < 0.7 and rng.random() >= 0.2:
                z, _ = choose_example(cs, states[t])
                if z is not None:
                    cs = filter_by_example(cs, z, apply_op(true_ops[t], z))
            cand_sets.append(cs)
        start = states[withdraw]
        truth = truth_replay(start, true_ops[withdraw + 1:])
        for name, fn in (("final", undo_final_unanimity),
                         ("intermediate", undo_intermediate_unanimity),
                         ("unique", undo_unique_operation)):
            outcome = score_outcome(fn(start, cand_sets), truth)
            if outcome == "exact":
                arms[name][0] += 1
            elif outcome == "wrong":
                arms[name][1] += 1
    check(arms["final"][1] == 0, "final wrong=0: %s" % arms)
    check(arms["final"][0] >= arms["intermediate"][0] >= arms["unique"][0],
          "ordering final>=intermediate>=unique: %s" % arms)
    check(arms["final"][0] >= 2 * arms["unique"][0],
          "final >=2x unique: %s" % arms)
    print("test_undo_repair_cpu: %d/%d checks passed; arms=%s n=%d"
          % (CHECKS, CHECKS, arms, n))


if __name__ == "__main__":
    main()
