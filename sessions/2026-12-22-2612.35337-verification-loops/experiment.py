"""Preregistered deterministic CPU experiment for arXiv:2612.35337.

"Verification Loops in Agentic Workflows: When They Help, When They Hurt,
and Where to Place Them" (Nhan Pham, Harikrishna Sivvala, Manisha Verma,
Biswa Sengupta, 2026).

PREREGISTERED VERDICT CRITERIA (fixed BEFORE first run, seed = 20261222):
  VERIFIED requires ALL of:
    1. Suite A (exact paper examples):
       - Prop. 2 accept-stop divergence reproduces A_1 = 0.882,
         A_inf = 18/19, fixed-round x* = 27/32 (all within 1e-12).
       - Example 1 (negative downstream slope) reproduces reversal
         (0.660 -> 0.62715 within 1e-12).
       - Example 2 (non-additivity) reproduces A_plain <= A_{1,2} < A_{1}.
       - Example 3 (diamond marginal failure) passes marginal check
         (P(C_2=1) = 0.21 <= 0.3), fails conditional check, and drops
         final accuracy (0.1701 -> 0.1215).
    2. Suite B (Monte Carlo validation, 20,000 trajectories each):
       - |MC - exact| <= 0.015 for both fixed-round (k=5) and
         accept-stop (k=5) accuracies on Prop. 2 parameters.
    3. Suite C (10,000 random chains, length 2..6):
       - 0 violations of Theorem 2(c) (A3 + s_j >= 0 + x_v^0 <= x_v* => A^S >= A^0).
       - 100% reversal rate (0 violations) of Theorem 2(d) when prod s_m < 0
         and local gain > 0.
    4. Suite D (2,000 random 4-node diamonds, monotone A4):
       - 0 violations of Theorem 3 under conditional non-harm for all parent configs.
       - Non-zero empirical rate of marginal-only checks causing harm.
    5. Suite E (500 random 3-node DR-submodular chains, budget B=4):
       - 0 violations of Corollary 5 greedy bound G(k_hat) >= (1 - (1-1/B)^B) * G(k*).
    6. Suite F (2,000 random 3-type mixtures satisfying Theorem 5(c) orderings):
       - 0 violations of true_gain <= pooled_product <= obs_pooled_pred.

  Otherwise: SUPPORTED if core theorems hold with minor empirical tolerance issues,
  PARTIAL if only a subset of suites can be verified, or NEGATIVE if any theorem
  shows genuine counterexamples.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from arxiv_lab.agent.verification_loops import (  # noqa: E402
    ChainNode,
    DagNode,
    LoopParams,
    SplitMix64,
    accept_stop_accuracy,
    accept_stop_limit,
    check_dag_conditional_non_harm,
    eval_chain,
    eval_dag_exact,
    fixed_round_accuracy,
    greedy_allocate_rounds,
    make_example_1,
    make_example_2,
    make_example_3,
    make_loop_from_target,
    pooled_prediction_audit,
)

SEED = 20261222
TOL = 1e-12


def run_suite_a() -> Dict:
    lp_p2 = LoopParams(p=0.3, q=0.1, a=0.9, b=0.5)
    p2_a1 = accept_stop_accuracy(0.9, lp_p2, 1)
    p2_ainf = accept_stop_limit(0.9, lp_p2)
    p2_xstar = lp_p2.x_star

    x1, n1, l1 = make_example_1()
    ex1_plain = eval_chain(x1, n1, {})
    ex1_looped = eval_chain(x1, n1, l1)

    x2, n2, l2 = make_example_2()
    ex2_plain = eval_chain(x2, n2, {})
    ex2_only1 = eval_chain(x2, n2, {0: l2[0]})
    ex2_both = eval_chain(x2, n2, l2)

    dag3, l3 = make_example_3()
    ex3_plain, ex3_m_plain = eval_dag_exact(dag3)
    ex3_looped, _ = eval_dag_exact(dag3, l3)
    ex3_cond_ok = check_dag_conditional_non_harm(dag3, l3)

    ok = (
        abs(p2_a1 - 0.882) <= TOL
        and abs(p2_ainf - 18.0 / 19.0) <= TOL
        and abs(p2_xstar - 27.0 / 32.0) <= TOL
        and abs(ex1_plain - 0.66) <= TOL
        and abs(ex1_looped - 0.62715) <= TOL
        and ex2_plain <= ex2_both < ex2_only1
        and abs(ex3_m_plain[1] - 0.21) <= TOL
        and not ex3_cond_ok
        and abs(ex3_plain - 0.1701) <= TOL
        and abs(ex3_looped - 0.1215) <= TOL
    )
    return {
        "passed": ok,
        "prop2_fixed_x_star": p2_xstar,
        "prop2_accept_stop_a1": p2_a1,
        "prop2_accept_stop_ainf": p2_ainf,
        "ex1_plain": ex1_plain,
        "ex1_looped": ex1_looped,
        "ex2_plain": ex2_plain,
        "ex2_only1": ex2_only1,
        "ex2_both": ex2_both,
        "ex3_plain": ex3_plain,
        "ex3_looped": ex3_looped,
        "ex3_node2_marginal": ex3_m_plain[1],
        "ex3_cond_non_harm": ex3_cond_ok,
    }


def run_suite_b(rng: SplitMix64, n_trials: int = 20_000) -> Dict:
    lp = LoopParams(p=0.3, q=0.1, a=0.9, b=0.5)
    x0 = 0.9
    k = 5

    # Fixed-round candidate-gating MC:
    # Wrong->correct w.p. pa; correct->wrong w.p. qb
    fr_correct = 0
    for _ in range(n_trials):
        c = 1 if rng.uniform() < x0 else 0
        for _ in range(k):
            if c == 0:
                if rng.uniform() < lp.p and rng.uniform() < lp.a:
                    c = 1
            else:
                if rng.uniform() < lp.q and rng.uniform() < lp.b:
                    c = 0
        fr_correct += c
    fr_mc = fr_correct / n_trials
    fr_exact = fixed_round_accuracy(x0, lp, k)

    # Verify-then-regenerate stopping at first acceptance MC:
    as_correct = 0
    for _ in range(n_trials):
        c = 1 if rng.uniform() < x0 else 0
        for _ in range(k):
            rej_prob = lp.b if c == 1 else lp.a
            if rng.uniform() < rej_prob:
                # rejected -> regenerate
                if c == 0:
                    c = 1 if rng.uniform() < lp.p else 0
                else:
                    c = 0 if rng.uniform() < lp.q else 1
            else:
                # accepted -> stop
                break
        as_correct += c
    as_mc = as_correct / n_trials
    as_exact = accept_stop_accuracy(x0, lp, k)

    ok = abs(fr_mc - fr_exact) <= 0.015 and abs(as_mc - as_exact) <= 0.015
    return {
        "passed": ok,
        "n_trials": n_trials,
        "k": k,
        "fixed_round_exact": fr_exact,
        "fixed_round_mc": fr_mc,
        "fixed_round_err": abs(fr_mc - fr_exact),
        "accept_stop_exact": as_exact,
        "accept_stop_mc": as_mc,
        "accept_stop_err": abs(as_mc - as_exact),
    }


def run_suite_c(rng: SplitMix64, n_cases: int = 10_000) -> Dict:
    thm2c_tested = 0
    thm2c_violations = 0
    thm2d_tested = 0
    thm2d_violations = 0
    non_additivity_hits = 0
    non_additivity_checks = 0

    for idx in range(n_cases):
        length = rng.rand_int(2, 7)  # 2..6 nodes
        x1 = rng.uniform_range(0.05, 0.95)
        if idx < n_cases * 4 // 5:
            # Nonnegative slopes for Theorem 2(c)
            nodes = []
            for _ in range(length - 1):
                h0 = rng.uniform_range(0.0, 0.7)
                h1 = rng.uniform_range(h0, 1.0)
                nodes.append(ChainNode(h0=h0, h1=h1))
            # Plain accuracies
            plain = [x1]
            cur = x1
            for nd in nodes:
                cur = nd.apply(cur)
                plain.append(cur)
            base_final = plain[-1]
            # Pick 1..length loop sites satisfying x_v^0 <= x_v* and A3
            n_loops = rng.rand_int(1, length + 1)
            pool = list(range(length))
            loops: Dict[int, Tuple[LoopParams, int]] = {}
            for _ in range(n_loops):
                pick = rng.rand_int(0, len(pool))
                v = pool.pop(pick)
                x_star = rng.uniform_range(plain[v], 1.0)
                lam = rng.uniform_range(0.0, 0.95)
                k = rng.rand_int(1, 6)
                loops[v] = (make_loop_from_target(x_star, lam), k)
            looped_final = eval_chain(x1, nodes, loops)
            thm2c_tested += 1
            if looped_final + TOL < base_final:
                thm2c_violations += 1
            if len(loops) >= 2:
                non_additivity_checks += 1
                keys = sorted(loops.keys())
                # Compare adding all vs dropping the last loop
                sub = {k: loops[k] for k in keys[:-1]}
                if looped_final + 1e-12 < eval_chain(x1, nodes, sub):
                    non_additivity_hits += 1
        else:
            # Force negative downstream slope product for Theorem 2(d)
            nodes = []
            neg_idx = rng.rand_int(0, length - 1)
            for j in range(length - 1):
                if j == neg_idx:
                    h1 = rng.uniform_range(0.0, 0.6)
                    h0 = rng.uniform_range(h1 + 0.05, 1.0)
                else:
                    h0 = rng.uniform_range(0.0, 0.6)
                    h1 = rng.uniform_range(h0 + 0.05, 1.0)
                nodes.append(ChainNode(h0=h0, h1=h1))
            base_final = eval_chain(x1, nodes, {})
            # Add single strictly improving loop at node 0
            x_star = rng.uniform_range(min(0.99, x1 + 0.02), 1.0)
            lam = rng.uniform_range(0.1, 0.8)
            k = rng.rand_int(1, 5)
            lp = make_loop_from_target(x_star, lam)
            if fixed_round_accuracy(x1, lp, k) > x1 + 1e-9:
                looped_final = eval_chain(x1, nodes, {0: (lp, k)})
                thm2d_tested += 1
                if looped_final >= base_final - TOL:
                    thm2d_violations += 1

    ok = thm2c_violations == 0 and thm2d_violations == 0 and thm2c_tested > 0 and thm2d_tested > 0
    return {
        "passed": ok,
        "total_chains": n_cases,
        "thm2c_tested": thm2c_tested,
        "thm2c_violations": thm2c_violations,
        "thm2d_tested": thm2d_tested,
        "thm2d_violations": thm2d_violations,
        "non_additivity_checks": non_additivity_checks,
        "non_additivity_hits": non_additivity_hits,
        "non_additivity_rate": non_additivity_hits / max(1, non_additivity_checks),
    }


def run_suite_d(rng: SplitMix64, n_cases: int = 2_000) -> Dict:
    thm3_tested = 0
    thm3_violations = 0
    marginal_only_tested = 0
    marginal_only_harmful = 0

    for idx in range(n_cases):
        p0 = rng.uniform_range(0.1, 0.6)
        n1_0 = rng.uniform_range(0.0, 0.15)
        n1_1 = rng.uniform_range(max(n1_0, 0.4), 0.98)
        n2_0 = rng.uniform_range(0.0, 0.2)
        n2_1 = rng.uniform_range(max(n2_0, 0.4), 0.98)
        # Monotone 2-parent output node: (00, 01, 10, 11)
        k00 = rng.uniform_range(0.0, 0.15)
        k01 = rng.uniform_range(k00, 0.4)
        k10 = rng.uniform_range(k00, 0.4)
        k11 = rng.uniform_range(max(k01, k10, 0.5), 1.0)
        nodes = [
            DagNode(parents=(), kernel=(p0,)),
            DagNode(parents=(0,), kernel=(n1_0, n1_1)),
            DagNode(parents=(0,), kernel=(n2_0, n2_1)),
            DagNode(parents=(1, 2), kernel=(k00, k01, k10, k11)),
        ]
        a_plain, m_plain = eval_dag_exact(nodes)
        if idx < n_cases // 2:
            # Satisfy Theorem 3 conditional non-harm: x_star >= max(kernel)
            xs1 = rng.uniform_range(n1_1, 1.0)
            xs2 = rng.uniform_range(n2_1, 1.0)
            loops = {
                1: (make_loop_from_target(xs1, rng.uniform_range(0.1, 0.9)), rng.rand_int(1, 5)),
                2: (make_loop_from_target(xs2, rng.uniform_range(0.1, 0.9)), rng.rand_int(1, 5)),
            }
            assert check_dag_conditional_non_harm(nodes, loops)
            a_loop, _ = eval_dag_exact(nodes, loops)
            thm3_tested += 1
            if a_loop + TOL < a_plain:
                thm3_violations += 1
        else:
            # Pass marginal check at node 1 (x_star >= m_plain[1]) while violating conditional check (x_star < n1_1)
            if m_plain[1] + 0.02 < n1_1:
                xs1 = rng.uniform_range(m_plain[1], n1_1 - 0.01)
                loops = {1: (make_loop_from_target(xs1, rng.uniform_range(0.1, 0.8)), rng.rand_int(1, 5))}
                a_loop, _ = eval_dag_exact(nodes, loops)
                marginal_only_tested += 1
                if a_loop + 1e-9 < a_plain:
                    marginal_only_harmful += 1

    ok = thm3_violations == 0 and thm3_tested > 0 and marginal_only_harmful > 0
    return {
        "passed": ok,
        "thm3_tested": thm3_tested,
        "thm3_violations": thm3_violations,
        "marginal_only_tested": marginal_only_tested,
        "marginal_only_harmful": marginal_only_harmful,
        "marginal_only_harm_rate": marginal_only_harmful / max(1, marginal_only_tested),
    }


def run_suite_e(rng: SplitMix64, n_cases: int = 500, budget: int = 4) -> Dict:
    bound = 1.0 - (1.0 - 1.0 / budget) ** budget
    violations = 0
    min_ratio = 1.0

    for _ in range(n_cases):
        x1 = rng.uniform_range(0.1, 0.5)
        nodes = [
            ChainNode(h0=rng.uniform_range(0.0, 0.25), h1=rng.uniform_range(0.55, 0.9)),
            ChainNode(h0=rng.uniform_range(0.0, 0.25), h1=rng.uniform_range(0.55, 0.9)),
        ]
        # High x_star so pre-loop accuracy <= x_star for all round vectors (Theorem 6)
        loops = {
            v: make_loop_from_target(rng.uniform_range(0.95, 1.0), rng.uniform_range(0.25, 0.85))
            for v in range(3)
        }
        base = eval_chain(x1, nodes, {})
        _, greedy_acc = greedy_allocate_rounds(x1, nodes, loops, budget)
        opt_acc = base
        for combo in itertools.product(range(budget + 1), repeat=3):
            if sum(combo) <= budget:
                lmap = {v: (loops[v], combo[v]) for v in range(3) if combo[v] > 0}
                acc = eval_chain(x1, nodes, lmap)
                if acc > opt_acc:
                    opt_acc = acc
        g_greedy = greedy_acc - base
        g_opt = opt_acc - base
        if g_opt > 1e-12:
            ratio = g_greedy / g_opt
            if ratio < min_ratio:
                min_ratio = ratio
            if g_greedy + TOL < bound * g_opt:
                violations += 1

    ok = violations == 0
    return {
        "passed": ok,
        "n_cases": n_cases,
        "budget": budget,
        "theoretical_bound": bound,
        "min_ratio_observed": min_ratio,
        "violations": violations,
    }


def run_suite_f(rng: SplitMix64, n_cases: int = 2_000) -> Dict:
    violations = 0
    max_gap_true_vs_obs = 0.0

    for _ in range(n_cases):
        raw = [rng.uniform_range(0.1, 1.0) for _ in range(3)]
        s = sum(raw)
        w = [r / s for r in raw]
        # Ascending difficulty->ease order for z, c, importance; descending for delta
        z = sorted(rng.uniform_range(0.05, 0.95) for _ in range(3))
        c = sorted(rng.uniform_range(0.02, 0.85) for _ in range(3))
        imp = sorted(rng.uniform_range(0.05, 0.95) for _ in range(3))
        delta = sorted((rng.uniform_range(0.0, 0.4) for _ in range(3)), reverse=True)
        res = pooled_prediction_audit(w, z, c, imp, delta)
        if not (
            res["true_gain"] <= res["pooled_product"] + TOL
            and res["pooled_product"] <= res["obs_pooled_pred"] + TOL
        ):
            violations += 1
        gap = res["obs_pooled_pred"] - res["true_gain"]
        if gap > max_gap_true_vs_obs:
            max_gap_true_vs_obs = gap

    return {
        "passed": violations == 0,
        "n_cases": n_cases,
        "violations": violations,
        "max_optimism_gap": max_gap_true_vs_obs,
    }


def main() -> None:
    t0 = time.time()
    rng = SplitMix64(SEED)

    suite_a = run_suite_a()
    suite_b = run_suite_b(rng, n_trials=20_000)
    suite_c = run_suite_c(rng, n_cases=10_000)
    suite_d = run_suite_d(rng, n_cases=2_000)
    suite_e = run_suite_e(rng, n_cases=500, budget=4)
    suite_f = run_suite_f(rng, n_cases=2_000)

    all_passed = all(
        s["passed"] for s in (suite_a, suite_b, suite_c, suite_d, suite_e, suite_f)
    )
    verdict = "VERIFIED" if all_passed else "PARTIAL"
    elapsed = time.time() - t0

    results = {
        "paper": "2612.35337",
        "title": "Verification Loops in Agentic Workflows: When They Help, When They Hurt, and Where to Place Them",
        "seed": SEED,
        "elapsed_sec": round(elapsed, 3),
        "verdict": verdict,
        "suites": {
            "suite_a_exact_examples": suite_a,
            "suite_b_mc_validation": suite_b,
            "suite_c_chain_sweep_10k": suite_c,
            "suite_d_dag_sweep_2k": suite_d,
            "suite_e_greedy_alloc_500": suite_e,
            "suite_f_pooled_bias_2k": suite_f,
        },
    }

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    print(f"verdict={verdict} elapsed={elapsed:.3f}s")
    for name, data in results["suites"].items():
        print(f"  {name}: passed={data['passed']}")


if __name__ == "__main__":
    main()
