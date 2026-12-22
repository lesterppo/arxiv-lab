"""Deterministic CPU tests for arXiv:2612.34839 recovery_eval module."""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.recovery_eval import (  # noqa: E402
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
    matched_and_extra,
    paper_table_panels,
    policy_pi_sigma_alpha,
    ratio_price_cap,
    ratio_value,
    recommend_additive,
    recommend_ratio,
    reordering_bound,
    score_exact_match,
    score_f1,
    score_precision,
    sweep_window,
    upper_left_hull,
)


def test_rule_alpha_and_policy():
    assert classify_rule_alpha("bfcl_ast") == 1
    assert classify_rule_alpha("geoagentbench_tool_selection") == 1
    assert classify_rule_alpha("bfcl_multi_turn") == 0
    assert classify_rule_alpha("geoagentbench_parameter_accuracy") == 0
    assert classify_rule_alpha("tau2_bench_action_check") == 0
    assert classify_rule_alpha("toolfailbench_outcome") == 0
    assert policy_pi_sigma_alpha(1) == "decline_repair"
    assert policy_pi_sigma_alpha(0) == "repair_ladder_full"


def test_multiset_and_prop1_example():
    # Paper Section 2.1: gold = [A, B], retry emits [A, B, A]
    gold = [1, 2]
    c0 = [1, 2]
    delta = [1]
    assert matched_and_extra(c0 + delta, gold) == (2, 1)
    assert score_exact_match(c0, gold) == 1
    assert score_exact_match(c0 + delta, gold) == 0
    assert math.isclose(score_precision(c0 + delta, gold), 2.0 / 3.0)
    assert math.isclose(score_f1(c0 + delta, gold), 4.0 / 5.0)
    res = check_prop1(c0, delta, gold)
    assert res["hypothesis_holds"] is True
    assert res["exact_identity"] is True
    assert res["monotone_ok"] is True
    assert res["inverted_exact"] is True


def test_dual_score_zero_residual():
    # 80-episode analogue of Section 3.2: 76 base correct, 55 inverted when delta != []
    episodes = []
    for i in range(80):
        gold = [1, 2, 3]
        c0 = [1, 2, 3] if i < 76 else [1, 2]
        delta = [1] if i < 55 else ([] if i < 76 else [4])
        episodes.append((c0, delta, gold))
    ds = dual_score_episodes(episodes, rule="exact_match")
    assert ds["removed_exact"] == 76
    assert ds["counted_exact"] == 21
    assert ds["inverted"] == 55
    assert ds["rescued"] == 0
    assert ds["residual"] == 0
    assert math.isclose(ds["removed_score"], 0.950)
    assert math.isclose(ds["counted_score"], 0.2625)


def test_paper_lambda_star_and_hull_all_16_panels():
    panels = paper_table_panels()
    assert len(panels) == 16
    for pid, methods in panels.items():
        rb = reordering_bound(methods)
        expected = PAPER_LAMBDA_STAR[pid]
        if expected is None:
            assert rb["lambda_star"] is None, f"{pid}: expected None, got {rb['lambda_star']}"
            assert rb["price_independent"] is True
            assert first_change_price(methods) is None
        else:
            assert rb["lambda_star"] is not None, f"{pid}: unexpected None"
            # Printed tables round accuracy to 3 decimals and tokens to integers.
            assert math.isclose(rb["lambda_star"], expected, rel_tol=0.01, abs_tol=0.002), (
                f"{pid}: got {rb['lambda_star']:.6f} vs paper {expected:.6f}"
            )
            fc = first_change_price(methods)
            assert fc is not None and fc <= rb["lambda_star"] + 1e-9, (
                f"{pid}: first change {fc} > lambda* {rb['lambda_star']}"
            )
            # Proposition 2: at lambda*, k_acc is NOT the sole maximizer
            k_acc_m = next(m for m in methods if m.name == rb["k_acc"])
            k_cheap_m = next(m for m in methods if m.name == rb["k_cheap"])
            va = additive_value(k_acc_m.accuracy, k_acc_m.tokens, rb["lambda_star"])
            vc = additive_value(k_cheap_m.accuracy, k_cheap_m.tokens, rb["lambda_star"])
            assert math.isclose(va, vc, abs_tol=1e-9)

        # Verify upper-left hull vertices are genuinely recommended at their midpoints
        hull = upper_left_hull(methods)
        assert len(hull) >= 1
        for v in hull:
            lam_test = v.lam_lo + 1.0 if v.lam_hi is None else 0.5 * (v.lam_lo + v.lam_hi)
            assert recommend_additive(methods, lam_test) == v.name


def test_ratio_additive_matching_identity():
    panels = paper_table_panels()
    for pid, methods in panels.items():
        sw = sweep_window(methods, lo=0.05, hi=0.60, steps=221)
        assert sw["matched_ok"] == sw["matched_total"], f"{pid}: ratio matching mismatch"
        c_max = sw["c_max"]
        for m in methods:
            cap = ratio_price_cap(m.accuracy, m.tokens)
            assert implied_ratio_price(m.accuracy, m.tokens, 1.0, c_max) < cap + 1e-9
            assert match_additive_to_ratio(m.accuracy, m.tokens, cap + 1.0, c_max) is None


def test_randomized_prop1_and_prop2():
    rng = SplitMix64(20261222)
    for _ in range(500):
        # Prop 1 random check
        g_len = 1 + rng.next_range_usize(6)
        gold = [rng.next_range_usize(5) for _ in range(g_len)]
        c0_len = rng.next_range_usize(7)
        c0 = [rng.next_range_usize(5) for _ in range(c0_len)]
        d_len = 1 + rng.next_range_usize(4)
        delta = [rng.next_range_usize(5) for _ in range(d_len)]
        res = check_prop1(c0, delta, gold)
        assert res["exact_identity"] is True
        assert res["monotone_ok"] is True

        # Prop 2 random check
        k = 2 + rng.next_range_usize(8)
        methods = [
            MethodStats(
                name=f"m{i}",
                accuracy=rng.next_f64(),
                tokens=100.0 + rng.next_f64() * 50000.0,
            )
            for i in range(k)
        ]
        rb = reordering_bound(methods)
        fc = first_change_price(methods)
        if rb["lambda_star"] is None:
            assert fc is None
        else:
            assert fc is not None and fc <= rb["lambda_star"] + 1e-9
            # Test ratio identity at a random price
            lam = 0.01 + rng.next_f64() * 2.0
            wa = recommend_additive(methods, lam)
            wm = next(m for m in methods if m.name == wa)
            c_max = max(m.tokens for m in methods)
            r_star = match_additive_to_ratio(wm.accuracy, wm.tokens, lam, c_max)
            if r_star is not None:
                assert math.isclose(
                    implied_ratio_price(wm.accuracy, wm.tokens, r_star, c_max),
                    lam,
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                )
                assert recommend_ratio(methods, r_star, c_max) == wa


def run_all() -> None:
    test_rule_alpha_and_policy()
    test_multiset_and_prop1_example()
    test_dual_score_zero_residual()
    test_paper_lambda_star_and_hull_all_16_panels()
    test_ratio_additive_matching_identity()
    test_randomized_prop1_and_prop2()
    print("OK: all 6 recovery_eval CPU tests passed")


if __name__ == "__main__":
    run_all()
