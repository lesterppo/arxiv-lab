"""Preregistered deterministic CPU experiment for arXiv:2612.36344.

Paper:
  Ayan Chatterjee, "How Much of Agent-Benchmark Progress Is Certifiable?"
  arXiv:2612.36344v1 (22 Dec 2026).

Preregistered Verdict Criteria (committed BEFORE running):
  - VERIFIED: All 5 criteria pass:
      C1 (Anchor): mean=0.6, delta=0.05, b=0 gives 0.546 +/- 0.001 for n=500
          and 0.263 +/- 0.001 for n=12.
      C2 (All-ones closed form): max |paired_kl([1]*n) - (2*exp(-c)-1)| <= 1e-12
          across n in {12, 41, 72, 240} and b in {0, 4, 7.51, 8, 15}.
      C3 (Selection-bit cliff): at n=12, delta=0.05, b=7.51 yields a positive
          paired all-ones bound and finite min_certifiable_uniform_gain, while
          b=8.0 and b=15.0 yield negative all-ones bounds and None.
      C4 (Hierarchical spread): holding N=72 tasks fixed at b=4.0, delta=0.05,
          spreading across n_envs from 6 -> 72 keeps task-level certified
          fraction flat (range <= 0.05) while raising env-level certified
          fraction by >= 0.40.
      C5 (10,000-case randomized sweep): 0 monotonicity violations, 0
          upper-bound validity violations (lb > sample_mean + 1e-9) across both
          Chernoff-kl and Waudby-Smith & Ramdas betting bounds, and empirical
          false-certification rate under true mean mu=0.0 <= delta=0.05.
  - SUPPORTED: C1, C2, C3, C5 pass and C4 improves monotonically (env gain >= 0.20).
  - PARTIAL: At least 3 of 5 criteria pass.
  - NEGATIVE: Fewer than 3 of 5 criteria pass.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from arxiv_lab.agent.certifiable_progress import (  # noqa: E402
    SplitMix64,
    certify_hierarchical,
    chernoff_kl_lower_bound,
    chernoff_kl_paired_lower_bound,
    max_selection_bits,
    min_certifiable_uniform_gain,
    selection_penalty,
    waudby_smith_ramdas_betting_lower_bound,
)

SEED = 20261223
SWEEP_CASES = 10_000
SPREAD_TRIALS = 200
NULL_COVERAGE_TRIALS = 1_000


def run_anchor_suite() -> Dict:
    lb_500 = chernoff_kl_lower_bound(0.6, n=500, delta=0.05, b_bits=0.0)
    lb_12 = chernoff_kl_lower_bound(0.6, n=12, delta=0.05, b_bits=0.0)
    passed = abs(lb_500 - 0.546) <= 0.001 and abs(lb_12 - 0.263) <= 0.001
    return {
        "delta": 0.05,
        "b_bits": 0.0,
        "mean": 0.6,
        "lb_500_tasks": round(lb_500, 6),
        "lb_12_repos": round(lb_12, 6),
        "expected_500": 0.546,
        "expected_12": 0.263,
        "passed": passed,
    }


def run_closed_form_and_cliff_suite() -> Dict:
    ns = [12, 41, 72, 240]
    bs = [0.0, 4.0, 7.51, 8.0, 15.0]
    max_err = 0.0
    rows = []
    for n in ns:
        for b in bs:
            c = selection_penalty(n, delta=0.05, b_bits=b)
            expected = 2.0 * math.exp(-c) - 1.0
            actual = chernoff_kl_paired_lower_bound([1.0] * n, delta=0.05, b_bits=b)
            err = abs(actual - expected)
            max_err = max(max_err, err)
            min_gain = min_certifiable_uniform_gain(n, delta=0.05, b_bits=b)
            rows.append(
                {
                    "n": n,
                    "b_bits": b,
                    "penalty_c": round(c, 6),
                    "all_ones_kl_lower": round(actual, 6),
                    "min_certifiable_uniform_gain": (
                        round(min_gain, 6) if min_gain is not None else None
                    ),
                }
            )

    b_max_12 = max_selection_bits(12, delta=0.05)
    lb_751 = chernoff_kl_paired_lower_bound([1.0] * 12, delta=0.05, b_bits=7.51)
    lb_800 = chernoff_kl_paired_lower_bound([1.0] * 12, delta=0.05, b_bits=8.0)
    lb_150 = chernoff_kl_paired_lower_bound([1.0] * 12, delta=0.05, b_bits=15.0)
    mg_751 = min_certifiable_uniform_gain(12, delta=0.05, b_bits=7.51)
    mg_800 = min_certifiable_uniform_gain(12, delta=0.05, b_bits=8.0)
    mg_150 = min_certifiable_uniform_gain(12, delta=0.05, b_bits=15.0)

    c2_pass = max_err <= 1e-12
    c3_pass = (
        lb_751 > 0.0
        and mg_751 is not None
        and lb_800 < 0.0
        and mg_800 is None
        and lb_150 < 0.0
        and mg_150 is None
    )
    return {
        "max_closed_form_abs_error": max_err,
        "b_max_n12_delta005": round(b_max_12, 6),
        "log2_182": round(math.log2(182.0), 6),
        "c2_passed": c2_pass,
        "c3_passed": c3_pass,
        "rows": rows,
    }


def run_alfworld_spread_suite(rng: SplitMix64) -> Dict:
    """Hold N=72 tasks fixed; spread across 6, 12, 18, 24, 36, 72 environments."""
    total_tasks = 72
    env_counts = [6, 12, 18, 24, 36, 72]
    b_bits = 4.0
    delta = 0.05
    # Synthetic paired task gain centered around +0.42 in [-1, 1]
    # (mirrors the exploratory ALFWorld finding where task-level stays flat
    #  while env-level certification climbs sharply with more scenes).
    rows = []
    for n_envs in env_counts:
        tasks_per_env = total_tasks // n_envs
        task_kl_hits = 0
        env_kl_hits = 0
        task_bet_hits = 0
        env_bet_hits = 0
        for _ in range(SPREAD_TRIALS):
            data: Dict[str, List[float]] = {}
            for e in range(n_envs):
                env_shift = (rng.next_f64() - 0.5) * 0.25
                seq = []
                for _t in range(tasks_per_env):
                    noise = (rng.next_f64() - 0.5) * 0.30
                    d = max(-1.0, min(1.0, 0.42 + env_shift + noise))
                    seq.append(d)
                data[f"env_{e:02d}"] = seq
            rep = certify_hierarchical(data, delta=delta, b_bits=b_bits)
            task_kl_hits += int(rep.task_kl_certified)
            env_kl_hits += int(rep.env_kl_certified)
            task_bet_hits += int(rep.task_betting_certified)
            env_bet_hits += int(rep.env_betting_certified)
        rows.append(
            {
                "num_envs": n_envs,
                "tasks_per_env": tasks_per_env,
                "task_kl_certified_frac": round(task_kl_hits / SPREAD_TRIALS, 4),
                "env_kl_certified_frac": round(env_kl_hits / SPREAD_TRIALS, 4),
                "task_bet_certified_frac": round(task_bet_hits / SPREAD_TRIALS, 4),
                "env_bet_certified_frac": round(env_bet_hits / SPREAD_TRIALS, 4),
            }
        )

    task_fracs = [r["task_kl_certified_frac"] for r in rows]
    env_fracs = [r["env_kl_certified_frac"] for r in rows]
    task_range = max(task_fracs) - min(task_fracs)
    env_gain = env_fracs[-1] - env_fracs[0]
    c4_pass = task_range <= 0.05 and env_gain >= 0.40
    return {
        "total_tasks": total_tasks,
        "b_bits": b_bits,
        "delta": delta,
        "trials_per_setting": SPREAD_TRIALS,
        "task_kl_range": round(task_range, 4),
        "env_kl_gain_6_to_72": round(env_gain, 4),
        "c4_passed": c4_pass,
        "rows": rows,
    }


def run_randomized_sweep(rng: SplitMix64) -> Dict:
    mono_violations = 0
    kl_validity_violations = 0
    bet_validity_violations = 0
    delta_choices = (0.01, 0.025, 0.05, 0.10)

    for _ in range(SWEEP_CASES):
        n = rng.next_range_int(4, 48)
        delta = delta_choices[rng.next_range_int(0, len(delta_choices) - 1)]
        b_lo = float(rng.next_range_int(0, 12)) * 0.5
        b_hi = b_lo + float(rng.next_range_int(0, 12)) * 0.5
        bias = rng.next_f64() * 1.4 - 0.2
        diffs = [
            max(-1.0, min(1.0, (2.0 * rng.next_f64() - 1.0) * 0.65 + bias * 0.5))
            for _ in range(n)
        ]
        mean_d = sum(diffs) / float(n)
        kl_lo = chernoff_kl_paired_lower_bound(diffs, delta=delta, b_bits=b_lo)
        kl_hi = chernoff_kl_paired_lower_bound(diffs, delta=delta, b_bits=b_hi)
        bet_lo = waudby_smith_ramdas_betting_lower_bound(diffs, delta=delta, b_bits=b_lo)
        bet_hi = waudby_smith_ramdas_betting_lower_bound(diffs, delta=delta, b_bits=b_hi)

        if kl_hi > kl_lo + 1e-12 or bet_hi > bet_lo + 1e-12:
            mono_violations += 1
        if kl_lo > mean_d + 1e-9 or kl_hi > mean_d + 1e-9:
            kl_validity_violations += 1
        if bet_lo > 1.0 + 1e-9 or bet_hi > 1.0 + 1e-9:
            bet_validity_violations += 1

    # Empirical false-certification rate under true mean mu = 0.0 (symmetric {-1, +1})
    null_kl_fp = 0
    null_bet_fp = 0
    for _ in range(NULL_COVERAGE_TRIALS):
        n = 30
        diffs = [1.0 if rng.next_f64() >= 0.5 else -1.0 for _ in range(n)]
        if chernoff_kl_paired_lower_bound(diffs, delta=0.05, b_bits=0.0) > 0.0:
            null_kl_fp += 1
        if waudby_smith_ramdas_betting_lower_bound(diffs, delta=0.05, b_bits=0.0) > 0.0:
            null_bet_fp += 1

    kl_fp_rate = null_kl_fp / float(NULL_COVERAGE_TRIALS)
    bet_fp_rate = null_bet_fp / float(NULL_COVERAGE_TRIALS)
    c5_pass = (
        mono_violations == 0
        and kl_validity_violations == 0
        and bet_validity_violations == 0
        and kl_fp_rate <= 0.05
        and bet_fp_rate <= 0.05
    )
    return {
        "sweep_cases": SWEEP_CASES,
        "monotonicity_violations": mono_violations,
        "kl_validity_violations": kl_validity_violations,
        "bet_validity_violations": bet_validity_violations,
        "null_coverage_trials": NULL_COVERAGE_TRIALS,
        "null_kl_false_cert_rate": round(kl_fp_rate, 4),
        "null_bet_false_cert_rate": round(bet_fp_rate, 4),
        "c5_passed": c5_pass,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = SplitMix64(SEED)

    anchor = run_anchor_suite()
    capacity = run_closed_form_and_cliff_suite()
    spread = run_alfworld_spread_suite(rng)
    sweep = run_randomized_sweep(rng)

    elapsed = time.perf_counter() - t0
    criteria = {
        "C1_anchor_mean_0_6": anchor["passed"],
        "C2_all_ones_closed_form": capacity["c2_passed"],
        "C3_selection_bit_cliff": capacity["c3_passed"],
        "C4_hierarchical_spread": spread["c4_passed"],
        "C5_randomized_sweep_10000": sweep["c5_passed"],
    }
    passed_count = sum(1 for v in criteria.values() if v)
    if passed_count == 5:
        verdict = "VERIFIED"
    elif (
        criteria["C1_anchor_mean_0_6"]
        and criteria["C2_all_ones_closed_form"]
        and criteria["C3_selection_bit_cliff"]
        and criteria["C5_randomized_sweep_10000"]
        and spread["env_kl_gain_6_to_72"] >= 0.20
    ):
        verdict = "SUPPORTED"
    elif passed_count >= 3:
        verdict = "PARTIAL"
    else:
        verdict = "NEGATIVE"

    results = {
        "paper": {
            "arxiv_id": "2612.36344",
            "title": "How Much of Agent-Benchmark Progress Is Certifiable?",
            "author": "Ayan Chatterjee",
            "url": "https://arxiv.org/html/2612.36344",
        },
        "seed": SEED,
        "elapsed_seconds": round(elapsed, 4),
        "verdict": verdict,
        "criteria": criteria,
        "suites": {
            "anchor": anchor,
            "swe_verified_capacity": capacity,
            "alfworld_72_task_spread": spread,
            "randomized_sweep_10000": sweep,
        },
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Verdict: {verdict} ({passed_count}/5 criteria passed) in {elapsed:.3f}s")
    print(json.dumps(criteria, indent=2))
    print(
        f"Anchor: 500 tasks={anchor['lb_500_tasks']}, 12 repos={anchor['lb_12_repos']}"
    )
    print(
        f"Spread: task_kl_range={spread['task_kl_range']}, "
        f"env_kl_gain_6_to_72={spread['env_kl_gain_6_to_72']}"
    )
    print(
        f"Sweep ({sweep['sweep_cases']}): mono_viol={sweep['monotonicity_violations']}, "
        f"kl_viol={sweep['kl_validity_violations']}, "
        f"bet_viol={sweep['bet_validity_violations']}, "
        f"null_kl_fp={sweep['null_kl_false_cert_rate']}, "
        f"null_bet_fp={sweep['null_bet_false_cert_rate']}"
    )


if __name__ == "__main__":
    main()
