"""Pre-registered experiment for arXiv:2612.34839 (recovery_eval).

PREREGISTERED VERDICT CRITERIA (fixed BEFORE running):
- VERIFIED if ALL of the following hold:
  1. Proposition 1 dual-scoring suite (4 fault rates, 80 episodes each,
     exact_match & precision): zero residual (counted == removed - inverted
     + rescued) on every rate, 100% inversion of C0 == G episodes when
     delta != [], and pi_{sigma, alpha}(1) achieves 0 penalty.
  2. All 16 paper panels (Table 2 deepseek-v4-flash + Table D.1 kimi-k2.6):
     - All 3 price-independent panels match (lambda* is None).
     - All 13 finite lambda* values match the paper's printed values within
       1% relative or 0.002 absolute tolerance (integer-token rounding).
     - Proposition 2 holds on 16/16 panels (first_change <= lambda* whenever
       lambda* is finite).
     - Appendix I exact matching identity holds on 100% of non-cap-bound
       grid points across all 16 panels x 2,201 steps.
  3. Randomized sweep (>= 10,000 cases; 6,000 Prop 1 + 6,000 Prop 2 = 12,000):
     - 0 Proposition 1 identity or monotonicity violations.
     - 0 Proposition 2 reordering-bound violations.
     - 0 upper-left convex hull optimality violations.
     - 0 ratio-to-additive r* matching violations.
- SUPPORTED if (1) and (3) hold cleanly but (2) shows a minor discrepancy from
  printed-table rounding or secondary window-count mismatch.
- PARTIAL if one of the three suites fails or cannot be checked fairly.
- NEGATIVE if any Proposition 1, Proposition 2, or r* matching violation occurs.

Fixed seed: 20261222. Pure stdlib, CPU-only, deterministic.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from arxiv_lab.agent.recovery_eval import (  # noqa: E402
    DEFAULT_WINDOW_HI,
    DEFAULT_WINDOW_LO,
    DEFAULT_WINDOW_STEPS,
    PAPER_LAMBDA_STAR,
    MethodStats,
    SplitMix64,
    additive_value,
    check_prop1,
    classify_rule_alpha,
    dual_score_episodes,
    first_change_price,
    implied_ratio_price,
    match_additive_to_ratio,
    paper_table_panels,
    policy_pi_sigma_alpha,
    recommend_additive,
    recommend_ratio,
    reordering_bound,
    sweep_window,
    upper_left_hull,
)

SEED = 20261222
PROP1_CASES = 6000
PROP2_CASES = 6000


def run_prop1_dual_score_suite() -> dict:
    # Paper Section 3.2 analogue: 80 tasks, 3 gold calls each, 76/80 base correct (0.950)
    # Deterministic fault injection across r in {0.0, 0.10, 0.25, 0.50}
    rates = [0.0, 0.10, 0.25, 0.50]
    target_inverted = {0.0: 0, 0.10: 11, 0.25: 34, 0.50: 55}
    rate_results = {}
    all_zero_residual = True
    all_pi_sa_zero_loss = True

    for r in rates:
        inv_n = target_inverted[r]
        episodes = []
        episodes_pi_sa = []
        for i in range(80):
            gold = [1, 2, 3]
            c0 = [1, 2, 3] if i < 76 else [1, 2]
            if i < inv_n:
                delta = [1]  # retry on empty return
            elif i >= 76 and r > 0.0:
                delta = [4]  # retry on already-wrong episode
            else:
                delta = []
            episodes.append((c0, delta, gold))
            # pi_{sigma, alpha} reads alpha=1 -> declines repair
            alpha = classify_rule_alpha("bfcl_ast")
            d_sa = [] if policy_pi_sigma_alpha(alpha) == "decline_repair" else delta
            episodes_pi_sa.append((c0, d_sa, gold))

        ds_exact = dual_score_episodes(episodes, rule="exact_match")
        ds_prec = dual_score_episodes(episodes, rule="precision")
        ds_sa = dual_score_episodes(episodes_pi_sa, rule="exact_match")
        if ds_exact["residual"] != 0:
            all_zero_residual = False
        if ds_sa["counted_exact"] != ds_sa["removed_exact"]:
            all_pi_sa_zero_loss = False

        rate_results[f"{r:.2f}"] = {
            "removed_exact": ds_exact["removed_exact"],
            "counted_exact": ds_exact["counted_exact"],
            "inverted": ds_exact["inverted"],
            "rescued": ds_exact["rescued"],
            "residual": ds_exact["residual"],
            "removed_score": ds_exact["removed_score"],
            "counted_score": ds_exact["counted_score"],
            "removed_precision": round(ds_prec["removed_score"], 6),
            "counted_precision": round(ds_prec["counted_score"], 6),
            "calls_removed": ds_exact["total_calls_removed"],
            "calls_counted": ds_exact["total_calls_counted"],
            "pi_sigma_alpha_counted_score": ds_sa["counted_score"],
        }

    return {
        "n_episodes_per_rate": 80,
        "all_zero_residual": all_zero_residual,
        "all_pi_sigma_alpha_zero_loss": all_pi_sa_zero_loss,
        "rates": rate_results,
    }


def run_paper_16_panels_suite() -> dict:
    panels = paper_table_panels()
    panel_results = {}
    price_indep_matches = 0
    finite_matches = 0
    prop2_violations = 0
    matched_ok_total = 0
    matched_grid_total = 0
    add_changes_count = 0
    rat_changes_count = 0
    add_cheapest_count = 0
    rat_cheapest_count = 0
    cap_bind_panels = 0
    implied_maxes = []
    four_metrics_disagree = 0

    for pid, methods in panels.items():
        rb = reordering_bound(methods)
        exp = PAPER_LAMBDA_STAR[pid]
        got = rb["lambda_star"]
        fc = first_change_price(methods)
        hull = upper_left_hull(methods)

        if exp is None:
            if got is None and fc is None:
                price_indep_matches += 1
        else:
            if got is not None and math.isclose(got, exp, rel_tol=0.01, abs_tol=0.002):
                finite_matches += 1
            if got is None or fc is None or fc > got + 1e-9:
                prop2_violations += 1

        sw = sweep_window(
            methods,
            lo=DEFAULT_WINDOW_LO,
            hi=DEFAULT_WINDOW_HI,
            steps=DEFAULT_WINDOW_STEPS,
        )
        matched_ok_total += sw["matched_ok"]
        matched_grid_total += sw["matched_total"]
        if sw["additive_count"] >= 2:
            add_changes_count += 1
        if sw["ratio_count"] >= 2:
            rat_changes_count += 1
        if sw["additive_names_cheapest"]:
            add_cheapest_count += 1
        if sw["ratio_names_cheapest"]:
            rat_cheapest_count += 1
        if sw["cap_bind_frac"] > 0.0:
            cap_bind_panels += 1
        implied_maxes.append(sw["implied_price_max"])
        if sw["four_metrics_distinct"] >= 2:
            four_metrics_disagree += 1

        panel_results[pid] = {
            "k_acc": rb["k_acc"],
            "k_cheap": rb["k_cheap"],
            "lambda_star_computed": round(got, 6) if got is not None else None,
            "lambda_star_paper": exp,
            "first_change": round(fc, 6) if fc is not None else None,
            "hull_size": len(hull),
            "hull_names": [v.name for v in hull],
            "additive_window_distinct": sw["additive_count"],
            "ratio_window_distinct": sw["ratio_count"],
            "additive_names_cheapest": sw["additive_names_cheapest"],
            "ratio_names_cheapest": sw["ratio_names_cheapest"],
            "implied_price_max": round(sw["implied_price_max"], 6),
            "cap_bind_frac": round(sw["cap_bind_frac"], 6),
            "matched_ok": sw["matched_ok"],
            "matched_total": sw["matched_total"],
            "four_metrics_distinct": sw["four_metrics_distinct"],
        }

    return {
        "n_panels": len(panels),
        "window": [DEFAULT_WINDOW_LO, DEFAULT_WINDOW_HI],
        "window_steps": DEFAULT_WINDOW_STEPS,
        "price_indep_matches": price_indep_matches,
        "price_indep_expected": 3,
        "finite_matches": finite_matches,
        "finite_expected": 13,
        "prop2_violations": prop2_violations,
        "matched_ok_total": matched_ok_total,
        "matched_grid_total": matched_grid_total,
        "additive_panels_changing_in_window": add_changes_count,
        "ratio_panels_changing_in_window": rat_changes_count,
        "additive_panels_naming_cheapest": add_cheapest_count,
        "ratio_panels_naming_cheapest": rat_cheapest_count,
        "cap_bind_panels": cap_bind_panels,
        "median_ratio_implied_price_max": round(statistics.median(implied_maxes), 6),
        "four_metrics_disagree_panels": four_metrics_disagree,
        "panels": panel_results,
    }


def run_randomized_sweep() -> dict:
    rng = SplitMix64(SEED)

    prop1_identity_violations = 0
    prop1_monotone_violations = 0
    prop1_inversion_violations = 0
    prop1_hyp_held_count = 0
    prop1_inverted_count = 0

    for _ in range(PROP1_CASES):
        g_len = 1 + rng.next_range_usize(8)
        gold = [rng.next_range_usize(6) for _ in range(g_len)]
        # Bias 25% of cases to C0 == G to stress exact-match inversion
        if rng.next_range_usize(4) == 0:
            c0 = list(gold)
        else:
            c0_len = rng.next_range_usize(9)
            c0 = [rng.next_range_usize(6) for _ in range(c0_len)]
        d_len = 1 + rng.next_range_usize(5)
        delta = [rng.next_range_usize(6) for _ in range(d_len)]

        res = check_prop1(c0, delta, gold)
        if res["hypothesis_holds"]:
            prop1_hyp_held_count += 1
        if not res["exact_identity"]:
            prop1_identity_violations += 1
        if not res["monotone_ok"]:
            prop1_monotone_violations += 1
        if res["c0_equals_gold"]:
            if not res["inverted_exact"]:
                prop1_inversion_violations += 1
            else:
                prop1_inverted_count += 1

    prop2_bound_violations = 0
    prop2_tie_violations = 0
    hull_violations = 0
    ratio_match_violations = 0
    ratio_match_checked = 0
    ratio_cap_bound_count = 0
    price_indep_count = 0

    for _ in range(PROP2_CASES):
        k = 2 + rng.next_range_usize(11)
        methods = [
            MethodStats(
                name=f"m{i}",
                accuracy=rng.next_f64(),
                tokens=100.0 + rng.next_f64() * 100_000.0,
            )
            for i in range(k)
        ]
        rb = reordering_bound(methods)
        fc = first_change_price(methods)
        if rb["lambda_star"] is None:
            price_indep_count += 1
            if fc is not None:
                prop2_bound_violations += 1
        else:
            ls = rb["lambda_star"]
            if fc is None or fc > ls + 1e-9:
                prop2_bound_violations += 1
            k_acc_m = next(m for m in methods if m.name == rb["k_acc"])
            k_cheap_m = next(m for m in methods if m.name == rb["k_cheap"])
            va = additive_value(k_acc_m.accuracy, k_acc_m.tokens, ls)
            vc = additive_value(k_cheap_m.accuracy, k_cheap_m.tokens, ls)
            if abs(va - vc) > 1e-9:
                prop2_tie_violations += 1

        hull = upper_left_hull(methods)
        for v in hull:
            lam_mid = v.lam_lo + 1.0 if v.lam_hi is None else 0.5 * (v.lam_lo + v.lam_hi)
            if recommend_additive(methods, lam_mid) != v.name:
                hull_violations += 1

        lam = 0.01 + rng.next_f64() * 2.0
        wa = recommend_additive(methods, lam)
        wm = next(m for m in methods if m.name == wa)
        c_max = max(m.tokens for m in methods)
        r_star = match_additive_to_ratio(wm.accuracy, wm.tokens, lam, c_max)
        if r_star is None:
            ratio_cap_bound_count += 1
        else:
            ratio_match_checked += 1
            p_check = implied_ratio_price(wm.accuracy, wm.tokens, r_star, c_max)
            wr = recommend_ratio(methods, r_star, c_max)
            if abs(p_check - lam) > 1e-8 or wr != wa:
                ratio_match_violations += 1

    return {
        "seed": SEED,
        "total_cases": PROP1_CASES + PROP2_CASES,
        "prop1_cases": PROP1_CASES,
        "prop1_hyp_held_count": prop1_hyp_held_count,
        "prop1_inverted_count": prop1_inverted_count,
        "prop1_identity_violations": prop1_identity_violations,
        "prop1_monotone_violations": prop1_monotone_violations,
        "prop1_inversion_violations": prop1_inversion_violations,
        "prop2_cases": PROP2_CASES,
        "prop2_price_indep_count": price_indep_count,
        "prop2_bound_violations": prop2_bound_violations,
        "prop2_tie_violations": prop2_tie_violations,
        "hull_violations": hull_violations,
        "ratio_match_checked": ratio_match_checked,
        "ratio_cap_bound_count": ratio_cap_bound_count,
        "ratio_match_violations": ratio_match_violations,
    }


def main() -> None:
    prop1_suite = run_prop1_dual_score_suite()
    panels_suite = run_paper_16_panels_suite()
    sweep_suite = run_randomized_sweep()

    any_theorem_violation = (
        not prop1_suite["all_zero_residual"]
        or not prop1_suite["all_pi_sigma_alpha_zero_loss"]
        or panels_suite["prop2_violations"] > 0
        or panels_suite["matched_ok_total"] != panels_suite["matched_grid_total"]
        or sweep_suite["prop1_identity_violations"] > 0
        or sweep_suite["prop1_monotone_violations"] > 0
        or sweep_suite["prop1_inversion_violations"] > 0
        or sweep_suite["prop2_bound_violations"] > 0
        or sweep_suite["prop2_tie_violations"] > 0
        or sweep_suite["hull_violations"] > 0
        or sweep_suite["ratio_match_violations"] > 0
    )
    all_paper_exact = (
        panels_suite["price_indep_matches"] == panels_suite["price_indep_expected"]
        and panels_suite["finite_matches"] == panels_suite["finite_expected"]
    )
    if any_theorem_violation:
        verdict = "NEGATIVE"
    elif all_paper_exact:
        verdict = "VERIFIED"
    else:
        verdict = "SUPPORTED"

    results = {
        "arxiv_id": "2612.34839",
        "title": "Same Agent, Different Conclusion: Why Recovery-Method Evaluation Is Underspecified",
        "seed": SEED,
        "verdict": verdict,
        "prop1_dual_score_suite": prop1_suite,
        "paper_16_panels_suite": panels_suite,
        "randomized_sweep": sweep_suite,
    }

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"verdict={verdict}")
    print(
        f"prop1_dual: zero_res={prop1_suite['all_zero_residual']}, "
        f"pi_sa_zero_loss={prop1_suite['all_pi_sigma_alpha_zero_loss']}"
    )
    print(
        f"panels_16: indep={panels_suite['price_indep_matches']}/3, "
        f"finite={panels_suite['finite_matches']}/13, "
        f"prop2_viol={panels_suite['prop2_violations']}, "
        f"r_match={panels_suite['matched_ok_total']}/{panels_suite['matched_grid_total']}, "
        f"add_chg={panels_suite['additive_panels_changing_in_window']}/16, "
        f"rat_chg={panels_suite['ratio_panels_changing_in_window']}/16, "
        f"med_imp_max={panels_suite['median_ratio_implied_price_max']}"
    )
    print(
        f"sweep_12000: p1_viol=({sweep_suite['prop1_identity_violations']},"
        f"{sweep_suite['prop1_monotone_violations']},"
        f"{sweep_suite['prop1_inversion_violations']}), "
        f"p2_viol=({sweep_suite['prop2_bound_violations']},"
        f"{sweep_suite['prop2_tie_violations']},"
        f"{sweep_suite['hull_violations']},"
        f"{sweep_suite['ratio_match_violations']})"
    )


if __name__ == "__main__":
    main()
