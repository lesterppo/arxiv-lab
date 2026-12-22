"""Deterministic CPU tests for arXiv:2612.35337 verification_loops module."""

import itertools
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.verification_loops import (  # noqa: E402
    ChainNode,
    LoopParams,
    SplitMix64,
    accept_stop_accuracy,
    accept_stop_break_even_holds,
    accept_stop_limit,
    best_single_loop,
    chain_importance,
    chain_plain_accuracies,
    check_dag_conditional_non_harm,
    eval_chain,
    eval_dag_exact,
    fixed_round_accuracy,
    fixed_round_kernel,
    fixed_round_optimal_k,
    fixed_round_step,
    greedy_allocate_rounds,
    make_example_1,
    make_example_2,
    make_example_3,
    make_loop_from_target,
    pooled_prediction_audit,
)


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) <= tol


def test_theorem_1_fixed_round() -> None:
    lp = LoopParams(p=0.3, q=0.1, a=0.9, b=0.5)
    assert close(lp.pa, 0.27)
    assert close(lp.qb, 0.05)
    assert close(lp.lam, 0.68)
    assert close(lp.x_star, 27.0 / 32.0)
    assert lp.is_no_oscillation

    x = 0.9
    for k in range(1, 15):
        x = fixed_round_step(x, lp)
        assert close(x, fixed_round_accuracy(0.9, lp, k), 1e-12)
    h0, h1 = fixed_round_kernel(lp, 3)
    assert close(h0 + (h1 - h0) * 0.9, fixed_round_accuracy(0.9, lp, 3), 1e-12)

    # Proposition 1 optimal k
    lp2 = make_loop_from_target(0.9, 0.6)
    cost = 0.05
    k_star = fixed_round_optimal_k(0.4, lp2, cost)
    best_val = fixed_round_accuracy(0.4, lp2, k_star) - cost * k_star
    for k in range(0, 20):
        val = fixed_round_accuracy(0.4, lp2, k) - cost * k
        assert best_val + 1e-12 >= val


def test_proposition_2_accept_stop_divergence() -> None:
    # Paper's exact example after Proposition 2
    lp = LoopParams(p=0.3, q=0.1, a=0.9, b=0.5)
    x0 = 0.9
    assert close(lp.x_star, 27.0 / 32.0, 1e-12)  # fixed-round goes DOWN to 84.375%
    a1 = accept_stop_accuracy(x0, lp, 1)
    a_inf = accept_stop_limit(x0, lp)
    assert close(a1, 0.882, 1e-12)
    assert close(a_inf, 18.0 / 19.0, 1e-12)
    assert a1 < x0 < a_inf  # dips first, then climbs above baseline
    assert accept_stop_break_even_holds(x0, lp)
    a50 = accept_stop_accuracy(x0, lp, 50)
    assert abs(a50 - a_inf) <= max(lp.a, lp.b) ** 50 + 1e-12


def test_examples_1_2_3() -> None:
    # Example 1: reversal
    x1, nodes1, loops1 = make_example_1()
    plain1 = eval_chain(x1, nodes1, {})
    looped1 = eval_chain(x1, nodes1, loops1)
    assert close(plain1, 0.66, 1e-12)
    assert close(looped1, 0.62715, 1e-12)
    assert looped1 < plain1

    # Example 2: non-additivity
    x2, nodes2, loops2 = make_example_2()
    plain2 = eval_chain(x2, nodes2, {})
    only1 = eval_chain(x2, nodes2, {0: loops2[0]})
    both = eval_chain(x2, nodes2, loops2)
    assert close(plain2, 0.695, 1e-12)
    assert plain2 <= both < only1
    assert close(only1, 0.8346125, 1e-7)
    assert close(both, 0.8118720875, 1e-9)

    # Example 3: diamond marginal check fails
    dag, dloops = make_example_3()
    a_plain, m_plain = eval_dag_exact(dag)
    a_loop, _ = eval_dag_exact(dag, dloops)
    assert close(a_plain, 0.1701, 1e-12)
    assert close(m_plain[1], 0.21, 1e-12)  # passes marginal check <= 0.3
    assert not check_dag_conditional_non_harm(dag, dloops)  # fails conditional check
    assert close(a_loop, 0.3 * 0.5 * 0.9 * 0.9, 1e-12)
    assert a_loop < a_plain


def test_importance_and_greedy_allocation() -> None:
    x1 = 0.3
    nodes = [
        ChainNode(h0=0.1, h1=0.8),
        ChainNode(h0=0.2, h1=0.9),
    ]
    loops = {
        0: make_loop_from_target(0.95, 0.6),
        1: make_loop_from_target(0.95, 0.5),
        2: make_loop_from_target(0.95, 0.7),
    }
    plain = chain_plain_accuracies(x1, nodes)
    assert all(plain[v] <= loops[v].x_star for v in range(3))

    # Importance matches finite difference
    lmap = {1: (loops[1], 2), 2: (loops[2], 1)}
    imp0 = chain_importance(nodes, lmap, 0)
    eps = 1e-6
    fd = (eval_chain(x1 + eps, nodes, lmap) - eval_chain(x1, nodes, lmap)) / eps
    # Since node 0 has no loop here, finite diff is exact importance
    assert close(imp0, fd, 1e-6)

    # Best single loop matches brute force
    cands = {v: (loops[v], 2) for v in range(3)}
    bv, bf = best_single_loop(x1, nodes, cands)
    brute = max((eval_chain(x1, nodes, {v: cands[v]}), v) for v in range(3))
    assert bv == brute[1] and close(bf, brute[0], 1e-12)

    # Greedy satisfies Corollary 5 bound
    budget = 4
    _, greedy_acc = greedy_allocate_rounds(x1, nodes, loops, budget)
    base = plain[-1]
    opt_acc = base
    for combo in itertools.product(range(budget + 1), repeat=3):
        if sum(combo) <= budget:
            acc = eval_chain(x1, nodes, {v: (loops[v], combo[v]) for v in range(3) if combo[v] > 0})
            if acc > opt_acc:
                opt_acc = acc
    g_greedy = greedy_acc - base
    g_opt = opt_acc - base
    bound = 1.0 - (1.0 - 1.0 / budget) ** budget
    assert g_greedy + 1e-12 >= bound * g_opt


def test_pooled_prediction_audit() -> None:
    # Shared difficulty: type 0 hard, type 1 easy
    weights = [0.5, 0.5]
    z = [0.3, 0.8]
    c = [0.1, 0.4]
    imp = [0.3, 0.7]
    delta = [0.25, 0.05]
    res = pooled_prediction_audit(weights, z, c, imp, delta)
    assert res["true_gain"] <= res["pooled_product"] + 1e-12
    assert res["pooled_product"] <= res["obs_pooled_pred"] + 1e-12


def test_splitmix64_determinism() -> None:
    r1 = SplitMix64(123456)
    r2 = SplitMix64(123456)
    for _ in range(100):
        assert r1.next_u64() == r2.next_u64()


def main() -> None:
    test_theorem_1_fixed_round()
    test_proposition_2_accept_stop_divergence()
    test_examples_1_2_3()
    test_importance_and_greedy_allocation()
    test_pooled_prediction_audit()
    test_splitmix64_determinism()
    print("PASS: all verification_loops CPU tests passed (6/6).")


if __name__ == "__main__":
    main()
