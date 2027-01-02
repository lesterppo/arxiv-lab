#!/usr/bin/env python3
"""Experiment for SCOPE (arXiv:2612.50002), Lane A. See PREREG.md.

Deterministic, stdlib only, no elapsed/time fields. Writes results.json
next to this file and prints a summary. Baselines are simulations with
assumed parameters (no live LLM): noisy stopping p_early=0.10 /
p_late=0.30; random selector uniform over the predicate pool.
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import scope  # noqa: E402
from scope import (  # noqa: E402
    EQ, LT, PARITY, Solver, SplitMix64, code_answers, code_predicates,
    eval_predicate, parity_digest, run_episode,
)

EPISODES = 2000
BUDGET = 60
P_EARLY = 0.10
P_LATE = 0.30
INVARIANT_CASES = 10000
PARITY_CASES = 2000


def r6(x):
    return round(float(x), 6)


def arm_stats(rows):
    n = len(rows)
    qs = [r["n_queries"] for r in rows]
    return {
        "episodes": n,
        "evidence_supported_completion_rate": r6(
            sum(r["evidence_supported_completion"] for r in rows) / n),
        "correct_guess_rate": r6(
            sum(r["correct_guess"] for r in rows) / n),
        "mean_queries": r6(statistics.fmean(qs)),
        "median_queries": r6(statistics.median(qs)),
        "max_queries": max(qs),
        "premature_stop_rate": r6(
            sum(r["premature"] for r in rows) / n),
        "mean_late_queries": r6(
            statistics.fmean([r["late_queries"] for r in rows])),
        "budget_hit_rate": r6(
            sum(r["reason"] == scope.BUDGET for r in rows) / n),
    }


def invariant_sweep(cases=INVARIANT_CASES):
    """C1/C4: random hypothesis spaces, truthful evidence step by step.

    Checks per step: truth never eliminated, consistent set monotone,
    stop iff singleton, selector splits iff a splitting predicate exists.
    """
    rng = SplitMix64(20270102)
    violations = 0
    stop_mismatches = 0
    selector_violations = 0
    steps_checked = 0
    singleton_reached = 0
    for _ in range(cases):
        n_answers = 8 + rng.randbelow(33)          # 8..40 answers
        n_attrs = 4
        answers = [tuple(rng.randbelow(4) for _ in range(n_attrs))
                   for _ in range(n_answers)]
        preds = []
        for i in range(n_attrs):
            for v in range(4):
                preds.append((EQ, i, v, 0, 0))
        for i in range(n_attrs):
            for k in (1, 2, 3):
                preds.append((LT, i, k, 0, 0))
        for i in range(n_attrs):
            preds.append((PARITY, i, 0, 0, 0))
        truth = rng.randbelow(n_answers)
        solver = Solver(answers, preds)
        prev = n_answers
        for _step in range(8):
            pid = rng.randbelow(len(preds))
            solver.apply(pid, eval_predicate(preds[pid], answers[truth]))
            steps_checked += 1
            count = solver.consistent_count()
            if not (solver.mask >> truth) & 1:
                violations += 1
            if count > prev:
                violations += 1
            prev = count
            if solver.should_stop() != (count == 1):
                stop_mismatches += 1
            sel = solver.select_query()
            if count > 1:
                any_split = any(
                    0 < solver.split_sizes(p)[0] < count
                    for p in range(len(preds)))
                if any_split:
                    if sel is None or not (
                            0 < solver.split_sizes(sel)[0] < count):
                        selector_violations += 1
                elif sel is not None:
                    selector_violations += 1
            elif sel is not None:
                selector_violations += 1
        if solver.consistent_count() == 1:
            singleton_reached += 1
    return {
        "cases": cases,
        "steps_checked": steps_checked,
        "truth_eliminated_or_nonmonotone_violations": violations,
        "stop_iff_singleton_mismatches": stop_mismatches,
        "selector_violations": selector_violations,
        "cases_ending_singleton": singleton_reached,
    }


def edge_cases():
    answers, preds = code_answers(), code_predicates()
    solver = Solver(answers, preds)
    solver.apply(0, True)
    solver.apply(1, True)
    contradiction = {
        "consistent_count": solver.consistent_count(),
        "status": solver.status(),
        "should_stop": solver.should_stop(),
    }
    single = Solver([(1, 2, 3, 0)], preds)
    r_single = run_episode(single, 0, "symbolic", "solver", SplitMix64(1))
    dup = Solver([(1, 1, 1, 1), (1, 1, 1, 1), (2, 2, 2, 2)], preds)
    r_dup = run_episode(dup, 0, "symbolic", "solver", SplitMix64(1))
    r_dup_random = run_episode(dup, 0, "random", "solver",
                               SplitMix64(1), budget=BUDGET)
    return {
        "contradictory_evidence": contradiction,
        "already_singleton": {
            "n_queries": r_single["n_queries"],
            "reason": r_single["reason"],
            "evidence_supported_completion":
                r_single["evidence_supported_completion"],
        },
        "indistinguishable_answers": {
            "symbolic_reason": r_dup["reason"],
            "symbolic_n_queries": r_dup["n_queries"],
            "symbolic_remaining": r_dup["remaining"],
            "random_n_queries_capped": r_dup_random["n_queries"],
        },
    }


def main():
    answers, preds = code_answers(), code_predicates()
    solver = Solver(answers, preds)

    truth_rng = SplitMix64(20270102)
    truths = [truth_rng.randbelow(256) for _ in range(EPISODES)]

    arms = {}
    # Distinct seeded streams per arm/episode; identical paired truths.
    arms["symbolic_solver_stopping"] = [
        run_episode(solver, t, "symbolic", "solver",
                    SplitMix64(11000000 + i), budget=BUDGET)
        for i, t in enumerate(truths)]
    arms["symbolic_noisy_stopping"] = [
        run_episode(solver, t, "symbolic", "noisy",
                    SplitMix64(22000000 + i), budget=BUDGET,
                    p_early=P_EARLY, p_late=P_LATE)
        for i, t in enumerate(truths)]
    arms["random_solver_stopping"] = [
        run_episode(solver, t, "random", "solver",
                    SplitMix64(33000000 + i), budget=BUDGET)
        for i, t in enumerate(truths)]
    arms["random_noisy_stopping"] = [
        run_episode(solver, t, "random", "noisy",
                    SplitMix64(44000000 + i), budget=BUDGET,
                    p_early=P_EARLY, p_late=P_LATE)
        for i, t in enumerate(truths)]
    stats = {name: arm_stats(rows) for name, rows in arms.items()}

    gain_pp = 100.0 * (
        stats["symbolic_solver_stopping"]
        ["evidence_supported_completion_rate"]
        - stats["symbolic_noisy_stopping"]
        ["evidence_supported_completion_rate"])
    gain_pp_random_policy = 100.0 * (
        stats["random_solver_stopping"]
        ["evidence_supported_completion_rate"]
        - stats["random_noisy_stopping"]
        ["evidence_supported_completion_rate"])
    query_ratio = (stats["symbolic_solver_stopping"]["mean_queries"]
                   / stats["random_solver_stopping"]["mean_queries"])

    sweep = invariant_sweep()
    edges = edge_cases()
    digest = parity_digest(PARITY_CASES)

    criteria = {
        "C1_solver_soundness": (
            sweep["cases"] >= 10000
            and sweep["truth_eliminated_or_nonmonotone_violations"] == 0
            and sweep["stop_iff_singleton_mismatches"] == 0),
        "C2_stopping_gain": (
            stats["symbolic_solver_stopping"]
            ["evidence_supported_completion_rate"] >= 0.99
            and gain_pp >= 20.0),
        "C3_selector_efficiency": query_ratio <= 0.65,
        "C4_edge_cases": (
            edges["contradictory_evidence"]["status"] == "CONTRADICTION"
            and edges["contradictory_evidence"]["consistent_count"] == 0
            and edges["already_singleton"]["n_queries"] == 0
            and edges["indistinguishable_answers"]["symbolic_reason"]
            == "INDETERMINABLE"
            and sweep["selector_violations"] == 0),
        # C5 determinism and C6 Rust parity are verified outside this
        # script (byte-identical rerun; rust/results.json digest match)
        # and recorded in README.md.
    }

    results = {
        "paper": "arXiv:2612.50002",
        "lane": "A",
        "task": {
            "answer_space": "4 attributes x {0,1,2,3} = 256 codes",
            "predicate_pool_size": len(preds),
            "episodes_per_arm": EPISODES,
            "budget_queries": BUDGET,
            "paired_truths": True,
            "baselines_are_simulations": True,
            "noisy_stopping_p_early": P_EARLY,
            "noisy_stopping_p_late": P_LATE,
        },
        "arms": stats,
        "stopping_gain_pp_symbolic_policy": r6(gain_pp),
        "stopping_gain_pp_random_policy": r6(gain_pp_random_policy),
        "mean_query_ratio_symbolic_over_random": r6(query_ratio),
        "invariant_sweep": sweep,
        "edge_cases": edges,
        "parity": {
            "cases": PARITY_CASES,
            "fnv1a64_digest": digest,
        },
        "criteria_C1_C4": criteria,
        "all_C1_C4_pass": all(criteria.values()),
    }

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
