#!/usr/bin/env python3
"""Unit + adversarial tests for scope.py (arXiv:2612.50002, Lane A)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import scope  # noqa: E402
from scope import (  # noqa: E402
    CONTRADICTION, EQ, INDETERMINABLE, LT, PARITY, SOLVED, Solver,
    SplitMix64, code_answers, code_predicates, eval_predicate, run_episode,
)

CHECKS = 0


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    assert cond, msg


def main():
    answers, preds = code_answers(), code_predicates()
    check(len(answers) == 256 and len(preds) == 65, "space/pool sizes")
    check(answers[137] == (2, 0, 2, 1), "base-4 index layout")

    solver = Solver(answers, preds)
    check(solver.consistent_count() == 256, "initial consistent set")
    check(solver.status() == "OPEN" and not solver.should_stop(), "open")
    pid = solver.select_query()
    check(solver.split_sizes(pid) == (128, 128), "first query balanced")

    # Truthful evidence never eliminates the truth; set shrinks monotone.
    rng = SplitMix64(42)
    for _ in range(200):
        truth = rng.randbelow(256)
        solver.reset()
        prev = 256
        for _ in range(12):
            p = rng.randbelow(65)
            solver.apply(p, eval_predicate(preds[p], answers[truth]))
            idx = solver.consistent_indices()
            check(truth in idx, "truth retained under truthful evidence")
            check(len(idx) <= prev, "consistent set monotone")
            prev = len(idx)
            check(solver.should_stop() == (len(idx) == 1),
                  "stop iff singleton")

    # Symbolic selector solves every code in exactly 8 queries (2 bits x
    # 4 attributes), always picking a splitting predicate.
    for truth in range(256):
        r = run_episode(solver, truth, "symbolic", "solver",
                        SplitMix64(truth))
        check(r["reason"] == SOLVED and r["guess"] == truth
              and r["evidence_supported_completion"], "symbolic solves")
        check(r["n_queries"] == 8, "symbolic query count == 8")

    # Selector never returns a non-splitting predicate while one splits.
    rng = SplitMix64(7)
    for _ in range(300):
        truth = rng.randbelow(256)
        solver.reset()
        for _ in range(rng.randbelow(9)):
            p = rng.randbelow(65)
            solver.apply(p, eval_predicate(preds[p], answers[truth]))
        sel = solver.select_query()
        any_split = any(
            0 < solver.split_sizes(p)[0] < solver.consistent_count()
            for p in range(65))
        if solver.consistent_count() > 1 and any_split:
            check(sel is not None
                  and 0 < solver.split_sizes(sel)[0]
                  < solver.consistent_count(), "selector splits")
        if sel is not None:
            # Balance is maximal: no predicate beats it.
            bal = min(solver.split_sizes(sel))
            check(all(min(solver.split_sizes(p)) <= bal
                      for p in range(65)), "selector balance maximal")

    # Edge: contradictory evidence -> empty set, CONTRADICTION, no crash,
    # and not mistaken for a singleton stop.
    solver.reset()
    solver.apply(0, True)    # attr0 == 0
    solver.apply(1, True)    # attr0 == 1  (contradiction)
    check(solver.consistent_count() == 0, "contradiction empties set")
    check(solver.status() == CONTRADICTION, "contradiction status")
    check(not solver.should_stop(), "empty set is not a stop")
    check(solver.select_query() is None, "no query on empty set")

    # Edge: already-singleton space stops with 0 queries.
    single = Solver([(1, 2, 3, 0)], preds)
    check(single.should_stop() and single.status() == SOLVED, "singleton")
    r = run_episode(single, 0, "symbolic", "solver", SplitMix64(1))
    check(r["n_queries"] == 0 and r["evidence_supported_completion"],
          "singleton needs no queries")

    # Edge: indistinguishable answers (duplicate vectors) terminate as
    # INDETERMINABLE, bounded steps, no infinite loop -- both selectors.
    dup_answers = [(1, 1, 1, 1), (1, 1, 1, 1), (2, 2, 2, 2)]
    dup = Solver(dup_answers, preds)
    r = run_episode(dup, 0, "symbolic", "solver", SplitMix64(1))
    check(r["reason"] == INDETERMINABLE and r["remaining"] == [0, 1],
          "indistinguishable pair reported")
    check(r["n_queries"] <= 60, "indistinguishable terminates bounded")
    r = run_episode(dup, 0, "random", "solver", SplitMix64(1), budget=60)
    check(r["n_queries"] <= 60, "random selector bounded by budget")

    # Edge: empty answer space / single predicate pool degenerate cases.
    empty = Solver([], preds)
    check(empty.status() == CONTRADICTION
          and empty.select_query() is None, "empty space handled")
    tiny = Solver([(0,), (1,)], [(EQ, 0, 0, 0, 0)])
    r = run_episode(tiny, 1, "symbolic", "solver", SplitMix64(0))
    check(r["reason"] == SOLVED and r["guess"] == 1
          and r["n_queries"] == 1, "tiny space solved in one query")

    # Noisy stopping simulation: premature stops happen, are never
    # evidence-supported, and solver stopping dominates on paired truths.
    rng = SplitMix64(99)
    truths = [rng.randbelow(256) for _ in range(500)]
    solver_done = sum(
        run_episode(solver, t, "symbolic", "solver",
                    SplitMix64(1000 + i))["evidence_supported_completion"]
        for i, t in enumerate(truths))
    noisy = [run_episode(solver, t, "symbolic", "noisy",
                         SplitMix64(2000 + i))
             for i, t in enumerate(truths)]
    noisy_done = sum(r["evidence_supported_completion"] for r in noisy)
    check(solver_done == 500, "solver stopping completes all")
    check(noisy_done < solver_done, "noisy stopping completes fewer")
    check(all(not r["evidence_supported_completion"]
              for r in noisy if r["premature"]),
          "premature stop never evidence-supported")
    check(any(r["premature"] for r in noisy), "premature stops occur")
    check(all(r["n_queries"] <= 60 for r in noisy), "noisy within budget")

    # Random selector: solves (budget permitting) but asks more queries
    # on average than the symbolic selector's fixed 8.
    counts = [run_episode(solver, t, "random", "solver",
                          SplitMix64(3000 + i))["n_queries"]
              for i, t in enumerate(truths)]
    check(sum(counts) / len(counts) > 8.0,
          "random selector asks more than symbolic")

    # Determinism of the mechanism itself.
    a = run_episode(solver, 137, "random", "noisy", SplitMix64(5))
    b = run_episode(solver, 137, "random", "noisy", SplitMix64(5))
    check(a == b, "same seed, same episode")

    # Generic-space predicates (EQ/LT/PARITY) evaluate as documented.
    check(eval_predicate((EQ, 0, 2, 0, 0), (2, 9)) is True, "EQ")
    check(eval_predicate((LT, 1, 3, 0, 0), (2, 9)) is False, "LT")
    check(eval_predicate((PARITY, 0, 0, 0, 0), (2, 9)) is True, "PARITY")

    print("test_scope: %d checks passed" % CHECKS)


if __name__ == "__main__":
    main()
