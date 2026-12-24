"""Deterministic CPU experiment for S1bylSense (arXiv:2612.39510).

Preregistered criteria (fixed BEFORE running):
  C1 (Prop. 2.1): >=12,000 randomized cases + 200 population batches.
      0 violations of 0 <= rho_lambda <= (a+b)|p - p_hat| (tol 1e-12),
      0 violations of 0 <= J* - J^ <= (a+b)*E|p - p_hat| <= (a+b)*sqrt(E(p-p_hat)^2),
      and regret == 0.0 whenever lambda > a.
  C2 (Prop. 2.2): 100 discrete-confidence populations (10,000 states total).
      Max error of Brier decomposition, cal+res == MSE, and
      resolution == Var(p) - Var(r(p_hat)) all <= 1e-10.
  C3 (App. A.1 Schervish identity): 50 randomized populations, 2,000-step
      midpoint quadrature over c in [0, 1]. Max relative error <= 0.01 (1%).
  C4 (Prop. 3.1): 12,000 randomized (alpha+, alpha-, a, b, lambda, s) cases.
      0 mismatches between should_finalize and direct loss-reduction <= lambda
      (tol 1e-12 outside 1e-10 boundary ties), 0 monotonicity violations for
      lambda, alpha+, and alpha-. Also records threshold-crossing rate
      (theta- > theta+) when lambda is high (honest boundary characterization).
  C5 (Calibration & resolution vs standalone accuracy, Sec. 2.2):
      Compare a lower-accuracy but calibrated/resolved S1 estimator against a
      higher-accuracy extreme/miscalibrated S2-style estimator over lambda in [0, a].
      Pass requires strictly lower binary decision accuracy at 0.5 for S1,
      strictly lower Brier MSE, and mean regret advantage >= 0.02.
  C6 (Algorithm 1 synthetic gate): 2,000 deterministic verifier drafts.
      Compare s1bylsense vs fixed_min, fixed_max, overconfident_s2.
      Pass requires >=25% S2 round reduction vs fixed_max, strictly higher
      net utility than fixed_min and overconfident_s2, and 0 pre-test bypasses.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from dataclasses import asdict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from arxiv_lab.agent.s1bylsense import (
    asymmetric_regret_bound,
    brier_decomposition_grouped,
    canonical_parity_lines,
    estimated_invest,
    expected_improvement,
    expected_loss_reduction,
    net_return,
    oracle_invest,
    parity_fnv1a_hex,
    pointwise_regret,
    schervish_integrated_regret,
    should_finalize,
    simulate_grounding_episode,
    stopping_thresholds,
)

SEED = 20261224
PARITY_COUNT = 2500


def run_c1(rng: random.Random) -> dict:
    n_cases = 12000
    pt_violations = 0
    zero_when_high_lam_violations = 0
    high_lam_cases = 0
    max_pt_excess = 0.0

    for _ in range(n_cases):
        p = rng.random()
        ph = rng.random()
        a = rng.uniform(0.01, 1.0)
        b = rng.uniform(0.0, 1.0)
        lam = rng.uniform(0.0, 1.5 * a)
        reg = pointwise_regret(p, ph, a, b, lam)
        bound = (a + b) * abs(p - ph)
        if reg < -1e-12 or reg > bound + 1e-12:
            pt_violations += 1
        max_pt_excess = max(max_pt_excess, reg - bound)
        if lam > a:
            high_lam_cases += 1
            if reg != 0.0:
                zero_when_high_lam_violations += 1

    n_batches = 200
    batch_violations = 0
    max_batch_regret = 0.0
    max_batch_ratio = 0.0
    for _ in range(n_batches):
        k = 100
        probs = [rng.random() for _ in range(k)]
        p_hats = [min(1.0, max(0.0, p + rng.gauss(0.0, 0.2))) for p in probs]
        a = rng.uniform(0.05, 1.0)
        b = rng.uniform(0.0, 1.0)
        lam = rng.uniform(0.0, a)
        pi_s = [oracle_invest(p, a, b, lam) for p in probs]
        pi_h = [estimated_invest(ph, a, b, lam) for ph in p_hats]
        reg = net_return(probs, pi_s, a, b, lam) - net_return(probs, pi_h, a, b, lam)
        mae = sum(abs(p - ph) for p, ph in zip(probs, p_hats)) / k
        rmse = math.sqrt(sum((p - ph) ** 2 for p, ph in zip(probs, p_hats)) / k)
        b1 = (a + b) * mae
        b2 = (a + b) * rmse
        if reg < -1e-12 or reg > b1 + 1e-12 or b1 > b2 + 1e-12:
            batch_violations += 1
        max_batch_regret = max(max_batch_regret, reg)
        if b1 > 0.0:
            max_batch_ratio = max(max_batch_ratio, reg / b1)

    passed = (
        pt_violations == 0
        and batch_violations == 0
        and zero_when_high_lam_violations == 0
    )
    return {
        "criterion": "C1",
        "name": "Proposition 2.1 regret bounds (randomized sweep)",
        "cases": n_cases,
        "batches": n_batches,
        "high_lam_cases": high_lam_cases,
        "pointwise_violations": pt_violations,
        "batch_violations": batch_violations,
        "high_lam_nonzero_violations": zero_when_high_lam_violations,
        "max_pointwise_excess": round(max_pt_excess, 15),
        "max_batch_regret": round(max_batch_regret, 8),
        "max_regret_to_mae_bound_ratio": round(max_batch_ratio, 8),
        "passed": passed,
    }


def run_c2(rng: random.Random) -> dict:
    n_pops = 100
    pop_size = 100
    max_decomp_err = 0.0
    max_mse_sum_err = 0.0
    max_res_var_err = 0.0
    levels = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]

    for _ in range(n_pops):
        p_hat = [rng.choice(levels) for _ in range(pop_size)]
        bias = rng.uniform(-0.15, 0.15)
        noise = rng.uniform(0.02, 0.25)
        true_p = [min(1.0, max(0.0, ph + bias + rng.gauss(0.0, noise))) for ph in p_hat]
        d = brier_decomposition_grouped(true_p, p_hat)
        max_decomp_err = max(max_decomp_err, d["decomp_error"])
        max_mse_sum_err = max(max_mse_sum_err, d["mse_sum_error"])
        max_res_var_err = max(max_res_var_err, d["resolution_var_error"])

    passed = (
        max_decomp_err <= 1e-10
        and max_mse_sum_err <= 1e-10
        and max_res_var_err <= 1e-10
    )
    return {
        "criterion": "C2",
        "name": "Proposition 2.2 Brier calibration-resolution decomposition",
        "populations": n_pops,
        "total_states": n_pops * pop_size,
        "max_decomp_error": max_decomp_err,
        "max_mse_sum_error": max_mse_sum_err,
        "max_resolution_var_error": max_res_var_err,
        "passed": passed,
    }


def run_c3(rng: random.Random) -> dict:
    n_pops = 50
    max_rel_err = 0.0
    mean_rel_err = 0.0
    for _ in range(n_pops):
        true_p = [rng.random() for _ in range(120)]
        p_hat = [min(1.0, max(0.0, p + rng.gauss(0.0, 0.25))) for p in true_p]
        a = rng.uniform(0.1, 1.0)
        b = rng.uniform(0.0, 0.8)
        r = schervish_integrated_regret(true_p, p_hat, a, b, grid_steps=2000)
        max_rel_err = max(max_rel_err, r["rel_error"])
        mean_rel_err += r["rel_error"]
    mean_rel_err /= n_pops
    return {
        "criterion": "C3",
        "name": "Appendix A.1 Schervish threshold-averaged identity",
        "populations": n_pops,
        "grid_steps": 2000,
        "mean_rel_error": round(mean_rel_err, 8),
        "max_rel_error": round(max_rel_err, 8),
        "threshold": 0.01,
        "passed": max_rel_err <= 0.01,
    }


def run_c4(rng: random.Random) -> dict:
    n_cases = 12000
    branch_mismatches = 0
    lam_mono_violations = 0
    ap_mono_violations = 0
    am_mono_violations = 0
    crossed_count = 0
    oob_theta_plus = 0
    oob_theta_minus = 0

    for _ in range(n_cases):
        a = rng.uniform(0.05, 1.0)
        b = rng.uniform(0.0, 1.0)
        ap = rng.uniform(0.2, 5.0)
        am = rng.uniform(0.2, 5.0)
        lam = rng.uniform(0.0, 0.8 * a)
        s = rng.random()

        tp, tm = stopping_thresholds(a, b, ap, am, lam)
        if tm > tp:
            crossed_count += 1
        if tp < 0.0 or tp > 1.0:
            oob_theta_plus += 1
        if tm < 0.0 or tm > 1.0:
            oob_theta_minus += 1

        for vt in (1, -1):
            elr = expected_loss_reduction(vt, s, a, b, ap, am)
            if abs(elr - lam) > 1e-10:
                if (elr <= lam) != should_finalize(vt, s, tp, tm):
                    branch_mismatches += 1

        # Monotonicity checks
        delta_lam = rng.uniform(0.01, 0.2)
        tp_l, tm_l = stopping_thresholds(a, b, ap, am, lam + delta_lam)
        if tp_l > tp + 1e-12 or tm_l < tm - 1e-12:
            lam_mono_violations += 1

        delta_ap = rng.uniform(0.1, 1.0)
        tp_ap, tm_ap = stopping_thresholds(a, b, ap + delta_ap, am, lam)
        if tp_ap < tp - 1e-12 or tm_ap < tm - 1e-12:
            ap_mono_violations += 1

        delta_am = rng.uniform(0.1, 1.0)
        tp_am, tm_am = stopping_thresholds(a, b, ap, am + delta_am, lam)
        if tp_am > tp + 1e-12 or tm_am > tm - 1e-12:
            am_mono_violations += 1

    # Sanity verify asymmetric regret bound function on sample
    sample_bound = asymmetric_regret_bound(0.1, 0.4, 0.1, 1.5, 1.0)

    passed = (
        branch_mismatches == 0
        and lam_mono_violations == 0
        and ap_mono_violations == 0
        and am_mono_violations == 0
    )
    return {
        "criterion": "C4",
        "name": "Proposition 3.1 stopping thresholds optimality and monotonicity",
        "cases": n_cases,
        "branch_mismatches": branch_mismatches,
        "lambda_monotonicity_violations": lam_mono_violations,
        "alpha_plus_monotonicity_violations": ap_mono_violations,
        "alpha_minus_monotonicity_violations": am_mono_violations,
        "crossed_thresholds_count": crossed_count,
        "crossed_thresholds_fraction": round(crossed_count / n_cases, 6),
        "theta_plus_out_of_unit_interval": oob_theta_plus,
        "theta_minus_out_of_unit_interval": oob_theta_minus,
        "sample_asymmetric_regret_bound": round(sample_bound, 8),
        "passed": passed,
    }


def run_c5() -> dict:
    """Constructive counterexample illustrating Sec. 2.2:

    A calibrated, well-resolved investor with LOWER standalone binary accuracy
    (at threshold 0.5) beats a HIGHER-accuracy but extreme/miscalibrated
    estimator in expected compute-investment regret across operating prices.
    """
    # Exact 6-state population with equal weight:
    # States 0..2 have true p in {0.10, 0.25, 0.52}
    # States 3..5 have true p in {0.48, 0.75, 0.90}
    # Note: binary Bayes accuracy of a model predicting 1 iff score >= 0.5:
    #   S1 (calibrated, slightly flipped near 0.5):
    #     true_p = [0.10, 0.25, 0.45, 0.55, 0.75, 0.90]
    #     Let's assign exact true_p where S1 gets the borderline states
    #     (0.42 vs 0.58) slightly on the wrong side of 0.5 OR better:
    #     Use discrete groups with exact calibration!
    true_p = [0.05, 0.20, 0.44, 0.44, 0.56, 0.56, 0.80, 0.95]
    # S1 calibrated investor: exact probability on every state EXCEPT
    # slightly swapped near boundary? No, to keep exact calibration AND lower
    # 0.5-accuracy, let S1 merge the middle 4 states into their exact conditional
    # mean r = 0.50 (so it abstains/assigns 0.50 -> exact 0.50 expected accuracy
    # on those 4 states if predicting 0, vs 0.56 if predicting true side!).
    # Wait: even simpler! Give S2 (extreme overconfident) predictions in {0.0, 1.0}
    # that get ALL 8 signs right! Then S2 has 100% binary decision accuracy
    # (Bayes-optimal at threshold 0.5!), while S1 predicts 0.50 on the 4 middle
    # states (well-calibrated, 0 calibration error) and exact on outer 4 states.
    s1_calibrated = [0.05, 0.20, 0.50, 0.50, 0.50, 0.50, 0.80, 0.95]
    s2_extreme = [0.00, 0.00, 0.00, 0.00, 1.00, 1.00, 1.00, 1.00]

    # Expected binary decision accuracy E[1[pred==1]*p + 1[pred==0]*(1-p)]
    def expected_bin_acc(preds: list[float]) -> float:
        tot = 0.0
        for p, ph in zip(true_p, preds):
            pred = 1 if ph >= 0.5 else 0
            tot += p if pred == 1 else (1.0 - p)
        return tot / len(true_p)

    # Break tie at 0.5 with conservative drop (0) for S1
    def expected_bin_acc_strict(preds: list[float]) -> float:
        tot = 0.0
        for p, ph in zip(true_p, preds):
            pred = 1 if ph > 0.5 else 0
            tot += p if pred == 1 else (1.0 - p)
        return tot / len(true_p)

    # Verify with strict tie-break S1 has lower accuracy than S2's Bayes-optimal 1.0
    s1_acc = expected_bin_acc_strict(s1_calibrated)
    s2_acc = expected_bin_acc_strict(s2_extreme)
    d1 = brier_decomposition_grouped(true_p, s1_calibrated)
    d2 = brier_decomposition_grouped(true_p, s2_extreme)

    # Sweep lambda in [0, a] with a=0.6, b=0.4
    a, b = 0.6, 0.4
    n_grid = 201
    s1_reg_sum = 0.0
    s2_reg_sum = 0.0
    for k in range(n_grid):
        lam = a * k / (n_grid - 1)
        pi_star = [oracle_invest(p, a, b, lam) for p in true_p]
        pi_s1 = [estimated_invest(ph, a, b, lam) for ph in s1_calibrated]
        pi_s2 = [estimated_invest(ph, a, b, lam) for ph in s2_extreme]
        j_star = net_return(true_p, pi_star, a, b, lam)
        s1_reg_sum += j_star - net_return(true_p, pi_s1, a, b, lam)
        s2_reg_sum += j_star - net_return(true_p, pi_s2, a, b, lam)

    s1_mean_reg = s1_reg_sum / n_grid
    s2_mean_reg = s2_reg_sum / n_grid
    reg_adv = s2_mean_reg - s1_mean_reg

    passed = (
        s1_acc < s2_acc
        and d1["prob_mse"] < d2["prob_mse"]
        and reg_adv >= 0.02
    )
    return {
        "criterion": "C5",
        "name": "Calibration & resolution beat standalone accuracy (Sec. 2.2)",
        "s1_binary_accuracy": round(s1_acc, 6),
        "s2_binary_accuracy": round(s2_acc, 6),
        "s1_calibration_error": round(d1["calibration_error"], 8),
        "s2_calibration_error": round(d2["calibration_error"], 8),
        "s1_resolution_gap": round(d1["resolution_gap"], 8),
        "s2_resolution_gap": round(d2["resolution_gap"], 8),
        "s1_prob_mse": round(d1["prob_mse"], 8),
        "s2_prob_mse": round(d2["prob_mse"], 8),
        "s1_mean_regret": round(s1_mean_reg, 8),
        "s2_mean_regret": round(s2_mean_reg, 8),
        "regret_advantage_s2_minus_s1": round(reg_adv, 8),
        "threshold_regret_advantage": 0.02,
        "passed": passed,
    }


def run_c6() -> dict:
    n_verifiers = 2000
    modes = ["s1bylsense", "fixed_min", "fixed_max", "overconfident_s2"]
    summaries = {
        m: simulate_grounding_episode(
            n_verifiers,
            seed=SEED + 1000,
            investor_mode=m,
            cap=4,
            a=0.35,
            b=0.08,
            alpha_plus=1.5,
            alpha_minus=1.0,
            lam=0.12,
            s1_sigma=0.08,
        )
        for m in modes
    }
    s1 = summaries["s1bylsense"]
    fmin = summaries["fixed_min"]
    fmax = summaries["fixed_max"]
    os2 = summaries["overconfident_s2"]

    compute_saving = (fmax.mean_s2_rounds - s1.mean_s2_rounds) / fmax.mean_s2_rounds
    passed = (
        compute_saving >= 0.25
        and s1.net_utility > fmin.net_utility
        and s1.net_utility > os2.net_utility
        and s1.pretest_bypasses == 0
    )
    return {
        "criterion": "C6",
        "name": "Algorithm 1 synthetic grounding gate & compute-allocation frontier",
        "num_verifiers": n_verifiers,
        "compute_saving_vs_fixed_max": round(compute_saving, 6),
        "pretest_bypasses": s1.pretest_bypasses,
        "episodes": {
            m: {
                k: round(v, 6) if isinstance(v, float) else v
                for k, v in asdict(s).items()
            }
            for m, s in summaries.items()
        },
        "passed": passed,
    }


def main() -> None:
    rng = random.Random(SEED)
    c1 = run_c1(rng)
    c2 = run_c2(rng)
    c3 = run_c3(rng)
    c4 = run_c4(rng)
    c5 = run_c5()
    c6 = run_c6()

    criteria = [c1, c2, c3, c4, c5, c6]
    passed_count = sum(1 for c in criteria if c["passed"])
    total_count = len(criteria)

    digest = parity_fnv1a_hex(canonical_parity_lines(SEED, PARITY_COUNT))

    # Capped at SUPPORTED because the live-LLM/AutomationBench sandbox leg was not run
    verdict = "SUPPORTED" if passed_count == total_count else "PARTIAL"

    out = {
        "paper": "2612.39510",
        "title": "S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor",
        "lane": "Gemini Task (cyc236ha)",
        "date": "2026-12-24",
        "seed": SEED,
        "parity_seed": SEED,
        "parity_count": PARITY_COUNT,
        "parity_fnv1a_hex": digest,
        "criteria_passed": f"{passed_count}/{total_count}",
        "verdict": verdict,
        "paper_anchors_not_run_cpu": {
            "automationbench_tasks": 600,
            "domains": 6,
            "s1bylsense_bon_pct": 53.93,
            "s1bylsense_roc_auc_pct": 77.7,
            "s1bylsense_ba_norm_pct": 37.3,
            "s1bylsense_pearson_r": 0.491,
            "s1bylsense_build_cost_usd_per_task": 1.70,
            "s1bylsense_guided_pass_pct": 55.49,
            "s1bylsense_guided_delta_pp": 10.15,
            "fixed_max_build_cost_usd_per_task": 2.72,
            "fixed_max_guided_pass_pct": 52.67,
            "s2_investor_bon_pct": 50.36,
            "s2_investor_roc_auc_pct": 72.1,
            "s2_investor_guided_pass_pct": 52.07,
        },
        "criteria": criteria,
    }

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=False)
        f.write("\n")

    print(f"criteria_passed={passed_count}/{total_count} verdict={verdict} parity={digest}")
    for c in criteria:
        print(f"  {c['criterion']}: {'PASS' if c['passed'] else 'FAIL'} — {c['name']}")


if __name__ == "__main__":
    main()
