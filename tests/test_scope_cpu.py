#!/usr/bin/env python3
"""CPU test: SCOPE answer-space solver (arXiv:2612.50002).

Session: sessions/2027-01-02-2612.50002-scope/ (Lane A, SUPPORTED).
Core: executable predicates filter a consistent-answer set; split-balance
selector asks distinguishing questions; solver stopping stops iff exactly
one answer remains. Baselines in the session are simulations (no live
LLM): noisy stopping and a random selector.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.scope import (  # noqa: E402
    CONTRADICTION, INDETERMINABLE, SOLVED, Solver, SplitMix64,
    code_answers, code_predicates, eval_predicate, parity_digest,
    run_episode,
)


def main():
    checks = 0
    answers, preds = code_answers(), code_predicates()
    assert len(answers) == 256 and len(preds) == 65
    checks += 1
    solver = Solver(answers, preds)
    pid = solver.select_query()
    assert solver.split_sizes(pid) == (128, 128)
    checks += 1

    # Symbolic selector + solver stopping solves every code in 8 queries.
    for truth in range(256):
        r = run_episode(solver, truth, "symbolic", "solver",
                        SplitMix64(truth))
        assert r["reason"] == SOLVED and r["guess"] == truth
        assert r["evidence_supported_completion"]
        assert r["n_queries"] == 8
        checks += 3

    # Truthful evidence never eliminates the truth; stop iff singleton.
    rng = SplitMix64(42)
    for _ in range(300):
        truth = rng.randbelow(256)
        solver.reset()
        prev = 256
        for _ in range(12):
            p = rng.randbelow(65)
            solver.apply(p, eval_predicate(preds[p], answers[truth]))
            idx = solver.consistent_indices()
            assert truth in idx and len(idx) <= prev
            assert solver.should_stop() == (len(idx) == 1)
            prev = len(idx)
            checks += 2

    # Noisy stopping (simulation) completes far fewer paired episodes.
    rng = SplitMix64(99)
    truths = [rng.randbelow(256) for _ in range(500)]
    solver_done = sum(
        run_episode(solver, t, "symbolic", "solver",
                    SplitMix64(1000 + i))["evidence_supported_completion"]
        for i, t in enumerate(truths))
    noisy_done = sum(
        run_episode(solver, t, "symbolic", "noisy",
                    SplitMix64(2000 + i))["evidence_supported_completion"]
        for i, t in enumerate(truths))
    assert solver_done == 500 and noisy_done < 0.75 * solver_done
    checks += 1

    # Random selector asks more queries on average than symbolic's 8.
    counts = [run_episode(solver, t, "random", "solver",
                          SplitMix64(3000 + i))["n_queries"]
              for i, t in enumerate(truths)]
    assert sum(counts) / len(counts) > 12.0
    checks += 1

    # Edge cases: contradiction, already-singleton, indistinguishable.
    solver.reset()
    solver.apply(0, True)
    solver.apply(1, True)
    assert solver.consistent_count() == 0
    assert solver.status() == CONTRADICTION and not solver.should_stop()
    checks += 2
    single = Solver([(1, 2, 3, 0)], preds)
    r = run_episode(single, 0, "symbolic", "solver", SplitMix64(1))
    assert r["n_queries"] == 0 and r["evidence_supported_completion"]
    checks += 1
    dup = Solver([(1, 1, 1, 1), (1, 1, 1, 1), (2, 2, 2, 2)], preds)
    r = run_episode(dup, 0, "symbolic", "solver", SplitMix64(1))
    assert r["reason"] == INDETERMINABLE and r["remaining"] == [0, 1]
    checks += 1

    # Parity digest pinned to the Rust-verified value (2,000 cases).
    assert parity_digest(2000) == "55e97c83c4b4bc76"
    checks += 1

    print("test_scope_cpu: %d checks passed" % checks)


if __name__ == "__main__":
    main()
