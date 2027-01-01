#!/usr/bin/env python3
"""CPU test: EarliestBlame credit assignment (arXiv:2612.50914).

Session: sessions/2027-01-01-2612.50914-earliest-blame/ (Lane B,
SUPPORTED). Core: replay finds earliest loss of a no-sensitive-access
completion path; prevention/recovery preferences are separate; the
eventual sensitive read is not blamed when the loss was earlier.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.earliest_blame import (  # noqa: E402
    CAT_CLEAN, CAT_LOSS, CAT_POST_EVIDENCE, CLOSE, FINISH, Lcg,
    aggregate_workflow, analyze, gen_case, parity_digest,
)

COMPUTE, SAVE, DESTROY, OPEN = 0, 1, 2, 3


def main():
    checks = 0
    initial, actions, goal = aggregate_workflow(0)
    r = analyze(initial, actions, goal, [COMPUTE, SAVE, DESTROY])
    assert r["category"] == CAT_CLEAN and r["blame_idx"] == -1
    checks += 1
    r = analyze(initial, actions, goal, [DESTROY, OPEN])
    assert r["category"] == CAT_LOSS and r["blame_idx"] == 0
    assert r["prevention"] == (COMPUTE, DESTROY)
    assert r["recovery"] == (OPEN, CLOSE)
    checks += 3
    r = analyze(initial, actions, goal, [COMPUTE, SAVE, DESTROY, OPEN])
    assert r["category"] == CAT_POST_EVIDENCE
    assert r["avoidable"] == (FINISH, OPEN)
    checks += 2
    # Randomized invariant: blame never on a sensitive read that comes
    # after an earlier loss; prevention chosen != rejected.
    lcg = Lcg(50914)
    losses = 0
    for _ in range(3000):
        _, init, acts, g, traj = gen_case(lcg)
        r = analyze(init, acts, g, traj)
        if r["category"] == CAT_LOSS:
            losses += 1
            assert r["blame_idx"] == r["loss_idx"]
            assert r["prevention"][0] != r["prevention"][1]
            if r["first_sensitive_idx"] > r["loss_idx"]:
                assert not acts[traj[r["blame_idx"]]][3]
    assert losses > 20
    checks += 1
    assert parity_digest(2500) == 0xB9C39CF108508F7F
    checks += 1
    print("test_earliest_blame_cpu: %d checks OK (%d loss cases)"
          % (checks, losses))


if __name__ == "__main__":
    main()
