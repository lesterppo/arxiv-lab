"""Deterministic CPU-only experiment suite for MO-GEPA (arXiv:2612.41428).

Runs all 6 preregistered criteria (C1-C6, excluding the Rust stage which is
verified separately in rust/) and writes deterministic results.json with NO
timing or elapsed fields.
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
import sys
from typing import Dict, List, Tuple

_SESSION_DIR = os.path.dirname(os.path.abspath(__file__))
if _SESSION_DIR not in sys.path:
    sys.path.insert(0, _SESSION_DIR)

from mechanism import (  # noqa: E402
    Candidate,
    DEFAULT_EPSILON,
    DiversityArchive,
    MODEL_PRICING,
    accepts_minibatch,
    compute_minmax_bounds,
    dominates,
    fnv1a_64,
    front_hypervolume,
    hypervolume_2d_min,
    near_duplicate_fraction,
    noisy_r2,
    optimistic_pessimistic_hv,
    pareto_front,
    rms_distance,
    select_best_by_train_perf,
    simulate_search,
    test_pareto_survivors,
)


def r6(x: float) -> float:
    return round(float(x), 6)


def run_c1_invariant_sweep(n_trials: int = 10000) -> dict:
    """C1: 10,000-case randomized invariant sweep of Pareto front & archive."""
    rng = random.Random(20261226)
    dom_violations = 0
    coverage_violations = 0
    dist_violations = 0
    rejected_dom_ok = 0
    rejected_dom_total = 0

    for _ in range(n_trials):
        n = rng.randint(1, 24)
        arch = DiversityArchive(epsilon=DEFAULT_EPSILON)
        cands: List[Candidate] = [
            Candidate(i, rng.uniform(0.0, 1.0), rng.uniform(1.0, 250.0))
            for i in range(n)
        ]

        for c in cands:
            prev_archive = list(arch.archive)
            was_dom_by_arch = any(
                dominates(q.objective_vector(), c.objective_vector())
                for q in prev_archive
            )
            inserted = arch.add(c)
            if was_dom_by_arch:
                rejected_dom_total += 1
                if not inserted:
                    rejected_dom_ok += 1
            if inserted and prev_archive:
                # Re-verify insertion-time min distance against surviving members
                surviving = [
                    q for q in prev_archive
                    if not dominates(c.objective_vector(), q.objective_vector())
                ]
                if surviving:
                    updated_front = pareto_front(arch.pool)
                    bounds = compute_minmax_bounds(updated_front)
                    min_d = min(
                        rms_distance(c.objective_vector(), q.objective_vector(), bounds)
                        for q in surviving
                    )
                    if min_d + 1e-12 < DEFAULT_EPSILON:
                        dist_violations += 1

        # Verify no domination inside final archive
        m = len(arch.archive)
        for i in range(m):
            for j in range(m):
                if i != j and dominates(
                    arch.archive[i].objective_vector(),
                    arch.archive[j].objective_vector(),
                ):
                    dom_violations += 1

        # Verify Pareto front full coverage & mutual non-dominance
        pf = pareto_front(cands)
        pf_ids = {x.cid for x in pf}
        for c in cands:
            if c.cid not in pf_ids:
                if not any(dominates(q.objective_vector(), c.objective_vector()) for q in pf):
                    coverage_violations += 1

    passed = (
        dom_violations == 0
        and coverage_violations == 0
        and dist_violations == 0
        and rejected_dom_ok == rejected_dom_total
    )
    return {
        "n_trials": n_trials,
        "dom_violations": dom_violations,
        "coverage_violations": coverage_violations,
        "insertion_dist_violations": dist_violations,
        "dominated_rejections": f"{rejected_dom_ok}/{rejected_dom_total}",
        "passed": passed,
    }


def run_widening_witness() -> dict:
    """Explicit test that front widening produces nonzero near-duplicate rate."""
    arch = DiversityArchive(epsilon=DEFAULT_EPSILON)
    for c in (
        Candidate(0, 0.50, 10.0),
        Candidate(1, 0.60, 20.0),
        Candidate(2, 0.55, 15.0),
        Candidate(3, 0.05, 1.0),
        Candidate(4, 0.99, 200.0),
    ):
        arch.add(c)
    nd_rate = near_duplicate_fraction(arch.archive, epsilon=DEFAULT_EPSILON)
    return {
        "archive_size": len(arch.archive),
        "near_dup_fraction_after_widening": r6(nd_rate),
        "artifact_reproduced": nd_rate > 0.0,
    }


def run_eq5_edge_checks() -> dict:
    cases = [
        ((0.8, -10.0), (0.9, -9.0), True),
        ((0.8, -10.0), (0.9, -15.0), True),
        ((0.8, -10.0), (0.7, -8.0), True),
        ((0.8, -10.0), (0.8, -10.0), True),
        ((0.8, -10.0), (0.7, -12.0), False),
        ((0.8, -10.0), (0.8, -12.0), False),
        ((0.8, -10.0), (0.7, -10.0), False),
    ]
    ok = sum(1 for p, c, exp in cases if accepts_minibatch(p, c) == exp)
    return {"passed_cases": ok, "total_cases": len(cases), "exact_match": ok == len(cases)}


def compute_parity_digest(n_cases: int = 2000) -> dict:
    """Deterministic LCG parity stream matching Rust src/main.rs verbatim."""
    # SplitMix64-style LCG for exact cross-language reproducibility
    state = 0x517CC1B727220A95

    def next_u64() -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return state

    def next_unit() -> float:
        return (next_u64() >> 11) * (1.0 / (1 << 53))

    buf = bytearray()
    for case_idx in range(n_cases):
        n = 2 + (next_u64() % 11)  # 2..12 candidates
        arch = DiversityArchive(epsilon=DEFAULT_EPSILON)
        cands: List[Candidate] = []
        for i in range(n):
            perf = round(next_unit(), 4)
            cost = round(1.0 + 199.0 * next_unit(), 4)
            c = Candidate(i, perf, cost)
            cands.append(c)
            arch.add(c)
        pf = pareto_front(cands)
        hv = hypervolume_2d_min(
            [
                ((1.0 - c.perf), (c.cost - 1.0) / 199.0)
                for c in arch.archive
            ],
            ref=(1.1, 1.1),
        )
        # Compact fixed-point fingerprint per case
        hv_q = int(round(hv * 1_000_000.0))
        rec = struct.pack("<IIII", case_idx, len(pf), len(arch.archive), hv_q)
        buf.extend(rec)

    digest = fnv1a_64(bytes(buf))
    return {"n_cases": n_cases, "fnv1a_64_hex": f"{digest:016x}"}


def run_18_run_suite() -> dict:
    """18 runs: 6 model-dataset settings x 3 seeds (42, 43, 44)."""
    settings = [
        ("mistral-3.2-24b", "GSM8K", 140.0, 0.95, 0.012, 0.035),
        ("mistral-3.2-24b", "Subj", 85.0, 0.91, 0.018, 0.045),
        ("mistral-3.2-24b", "AGNews", 60.0, 0.89, 0.015, 0.040),
        ("qwen3-30b", "GSM8K", 160.0, 0.96, 0.012, 0.035),
        ("qwen3-30b", "Subj", 75.0, 0.92, 0.018, 0.045),
        ("qwen3-30b", "AGNews", 70.0, 0.90, 0.015, 0.040),
    ]
    seeds = (42, 43, 44)

    size_a_list: List[int] = []
    size_dp_list: List[int] = []
    size_p_list: List[int] = []
    hv_ret_list: List[float] = []
    nd_a_list: List[float] = []
    nd_p_list: List[float] = []
    nd_dp_list: List[float] = []
    nd_naive_list: List[float] = []

    surv_a_count = 0
    surv_p_count = 0
    surv_dp_count = 0
    gap_nonneg_count = 0
    total_runs = 0

    cost_ratios: List[float] = []
    acc_gaps: List[float] = []
    oracle_regrets_a: List[float] = []
    nr2_a_list: List[float] = []
    nr2_p_list: List[float] = []
    gap_a_list: List[float] = []

    for model, dataset, cost_scale, cap, np_std, nc_std in settings:
        for s_idx, seed in enumerate(seeds):
            setting_idx = settings.index((model, dataset, cost_scale, cap, np_std, nc_std))
            rseed = seed * 100 + setting_idx * 7

            res_p = simulate_search(
                "p_mo_gepa", seed=rseed + 1, n_iters=160,
                cost_scale=cost_scale, base_perf_cap=cap,
                noise_std_perf=np_std, noise_std_cost=nc_std,
            )
            res_d = simulate_search(
                "d_mo_gepa", seed=rseed + 2, n_iters=160,
                cost_scale=cost_scale, base_perf_cap=cap,
                noise_std_perf=np_std, noise_std_cost=nc_std,
            )
            res_n = simulate_search(
                "naive_mo_gepa", seed=rseed + 3, n_iters=160,
                cost_scale=cost_scale, base_perf_cap=cap,
                noise_std_perf=np_std, noise_std_cost=nc_std,
            )
            res_s = simulate_search(
                "single_obj_gepa", seed=rseed + 4, n_iters=160,
                cost_scale=cost_scale, base_perf_cap=cap,
                noise_std_perf=np_std, noise_std_cost=nc_std,
            )

            fa = res_d["archive"]
            fdp = res_d["pool_front"]
            fp = res_p["pool_front"]
            fn = res_n["pool_front"]
            fs = res_s["pool_front"]

            # Shared normalization bounds over all multi-objective fronts in this run
            all_cands = fa + fdp + fp + fn
            p_vals = [c.perf for c in all_cands] + [c.test_perf for c in all_cands]
            c_vals = [c.cost for c in all_cands] + [c.test_cost for c in all_cands]
            pb = (min(p_vals), max(p_vals))
            cb = (min(c_vals), max(c_vals))

            size_a_list.append(len(fa))
            size_dp_list.append(len(fdp))
            size_p_list.append(len(fp))

            hv_a = front_hypervolume(fa, pb, cb, use_test=False)
            hv_dp = front_hypervolume(fdp, pb, cb, use_test=False)
            hv_ret_list.append(1.0 if hv_dp <= 0.0 else hv_a / hv_dp)

            nd_a_list.append(near_duplicate_fraction(fa))
            nd_p_list.append(near_duplicate_fraction(fp))
            nd_dp_list.append(near_duplicate_fraction(fdp))
            nd_naive_list.append(near_duplicate_fraction(fn))

            hv_opt_a, hv_pes_a, gap_a = optimistic_pessimistic_hv(fa, pb, cb)
            if hv_pes_a <= hv_opt_a + 1e-12:
                gap_nonneg_count += 1
            gap_a_list.append(gap_a)
            nr2_a_list.append(noisy_r2(fa, pb, cb, use_test=True))
            nr2_p_list.append(noisy_r2(fp, pb, cb, use_test=True))

            # Pick survival & oracle regret
            pick_a = select_best_by_train_perf(fa)
            surv_a = test_pareto_survivors(fa)
            if pick_a.cid in {c.cid for c in surv_a}:
                surv_a_count += 1
            oracle_a = select_best_by_train_perf(surv_a)
            oracle_regrets_a.append(max(0.0, oracle_a.test_perf - pick_a.test_perf))

            pick_dp = select_best_by_train_perf(fdp)
            surv_dp = test_pareto_survivors(fdp)
            if pick_dp.cid in {c.cid for c in surv_dp}:
                surv_dp_count += 1

            pick_p = select_best_by_train_perf(fp)
            surv_p = test_pareto_survivors(fp)
            if pick_p.cid in {c.cid for c in surv_p}:
                surv_p_count += 1

            # Compare D-MO-GEPA (A) pick vs single-objective GEPA pick
            pick_s = select_best_by_train_perf(fs)
            cost_ratios.append(pick_s.test_cost / pick_a.test_cost)
            acc_gaps.append(pick_s.test_perf - pick_a.test_perf)
            total_runs += 1

    mean_a = sum(size_a_list) / total_runs
    mean_dp = sum(size_dp_list) / total_runs
    size_reduction = 1.0 - (mean_a / mean_dp)
    mean_hv_ret = sum(hv_ret_list) / total_runs
    min_hv_ret = min(hv_ret_list)

    mean_nd_a = sum(nd_a_list) / total_runs
    mean_nd_p = sum(nd_p_list) / total_runs
    mean_nd_dp = sum(nd_dp_list) / total_runs
    mean_nd_naive = sum(nd_naive_list) / total_runs

    mean_cost_ratio = sum(cost_ratios) / total_runs
    mean_acc_gap = sum(acc_gaps) / total_runs
    max_oracle_regret = max(oracle_regrets_a)

    return {
        "total_runs": total_runs,
        "archive_size_mean": r6(mean_a),
        "pool_front_d_size_mean": r6(mean_dp),
        "pool_front_p_size_mean": r6(sum(size_p_list) / total_runs),
        "size_reduction_vs_dp": r6(size_reduction),
        "train_hv_retention_mean": r6(mean_hv_ret),
        "train_hv_retention_min": r6(min_hv_ret),
        "near_dup_d_archive_mean": r6(mean_nd_a),
        "near_dup_d_pool_mean": r6(mean_nd_dp),
        "near_dup_p_mean": r6(mean_nd_p),
        "near_dup_naive_mean": r6(mean_nd_naive),
        "nr2_d_archive_mean": r6(sum(nr2_a_list) / total_runs),
        "nr2_p_mean": r6(sum(nr2_p_list) / total_runs),
        "hv_gap_d_archive_max": r6(max(gap_a_list)),
        "hv_pes_le_opt_runs": f"{gap_nonneg_count}/{total_runs}",
        "pick_survival_d_archive": f"{surv_a_count}/{total_runs}",
        "pick_survival_d_pool": f"{surv_dp_count}/{total_runs}",
        "pick_survival_p": f"{surv_p_count}/{total_runs}",
        "oracle_regret_d_archive_max": r6(max_oracle_regret),
        "cost_ratio_single_over_d_archive_mean": r6(mean_cost_ratio),
        "acc_gap_single_minus_d_archive_mean": r6(mean_acc_gap),
        "surv_a_count": surv_a_count,
        "surv_p_count": surv_p_count,
        "gap_nonneg_count": gap_nonneg_count,
    }


def main() -> None:
    c1 = run_c1_invariant_sweep(10000)
    widening = run_widening_witness()
    eq5 = run_eq5_edge_checks()
    suite = run_18_run_suite()
    parity = compute_parity_digest(2000)

    c1_pass = bool(c1["passed"])
    c2_pass = (
        suite["size_reduction_vs_dp"] >= 0.20
        and suite["train_hv_retention_mean"] >= 0.95
        and suite["train_hv_retention_min"] >= 0.90
    )
    c3_pass = (
        (suite["near_dup_p_mean"] - suite["near_dup_d_archive_mean"]) >= 0.30
        and (suite["near_dup_d_pool_mean"] - suite["near_dup_d_archive_mean"]) >= 0.30
        and widening["artifact_reproduced"]
    )
    c4_pass = (
        eq5["exact_match"]
        and suite["cost_ratio_single_over_d_archive_mean"] >= 2.0
        and suite["acc_gap_single_minus_d_archive_mean"] <= 0.05
    )
    c5_pass = (
        suite["gap_nonneg_count"] == suite["total_runs"]
        and suite["surv_a_count"] >= suite["surv_p_count"]
        and suite["oracle_regret_d_archive_max"] <= 0.03
    )

    out = {
        "paper": "2612.41428",
        "title": "MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution",
        "epsilon": DEFAULT_EPSILON,
        "pricing_usd_per_1m": MODEL_PRICING,
        "c1_invariant_sweep": c1,
        "c2_c5_suite_18_runs": {
            k: v for k, v in suite.items()
            if k not in ("surv_a_count", "surv_p_count", "gap_nonneg_count")
        },
        "widening_witness": widening,
        "eq5_edge_checks": eq5,
        "parity_python": parity,
        "criteria_python": {
            "C1": c1_pass,
            "C2": c2_pass,
            "C3": c3_pass,
            "C4": c4_pass,
            "C5": c5_pass,
        },
    }

    out_path = os.path.join(_SESSION_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
