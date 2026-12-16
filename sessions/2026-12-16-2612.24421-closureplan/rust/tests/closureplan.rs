//! Unit + property tests for the ClosurePlan Rust port (arXiv:2612.24421).

use closureplan_rs::*;

#[test]
fn relevance_greedy_breaks_closure_exact_does_not() {
    let tools = vec![
        Tool::new(100, 0.1, 8.0, None, vec![0]),
        Tool::new(90, 0.1, 0.5, Some(0), vec![]),
        Tool::new(50, 0.9, 0.5, Some(0), vec![]),
        Tool::new(40, 0.9, 2.0, None, vec![]),
    ];
    assert!(metrics(&tools, &greedy_relevance(&tools, 180)).missing_prereqs >= 1);
    // exact prefers the safe provider over risky provider + bait
    assert_eq!(exact_closure(&tools, 190, DEFAULT_LAMBDA), vec![0, 1]);
    assert_eq!(metrics(&tools, &[0, 1]).high_risk_count, 0);
}

#[test]
fn greedy_closure_picks_cheapest_risky_provider() {
    let tools = vec![
        Tool::new(100, 0.1, 8.0, None, vec![0]),
        Tool::new(90, 0.1, 0.5, Some(0), vec![]),
        Tool::new(50, 0.9, 0.5, Some(0), vec![]),
    ];
    let sel = greedy_closure(&tools, 190);
    assert!(sel.contains(&0) && sel.contains(&2));
    assert_eq!(metrics(&tools, &sel).missing_prereqs, 0);
}

#[test]
fn transitive_chain_and_unsatisfiable() {
    let chain = vec![
        Tool::new(50, 0.1, 6.0, None, vec![0]),
        Tool::new(50, 0.1, 0.5, Some(0), vec![1]),
        Tool::new(50, 0.1, 0.5, Some(1), vec![]),
    ];
    assert_eq!(exact_closure(&chain, 150, DEFAULT_LAMBDA), vec![0, 1, 2]);
    // provider selected but itself not executable -> nothing executable
    let m = metrics(&chain, &[0, 1]);
    assert_eq!(m.missing_prereqs, 1);
    assert_eq!(m.executable_utility, 0.0);
    assert_eq!(m.nonexecutable_selected, 2);

    let unsat = vec![
        Tool::new(10, 0.0, 9.0, None, vec![7]),
        Tool::new(10, 0.0, 1.0, None, vec![]),
    ];
    assert_eq!(exact_closure(&unsat, 100, DEFAULT_LAMBDA), vec![1]);
}

#[test]
fn or_semantics_any_provider_satisfies() {
    // two providers for fact 0, either alone closes the goal
    let tools = vec![
        Tool::new(50, 0.1, 6.0, None, vec![0]),
        Tool::new(50, 0.1, 0.5, Some(0), vec![]),
        Tool::new(50, 0.1, 0.5, Some(0), vec![]),
    ];
    assert_eq!(metrics(&tools, &[0, 2]).missing_prereqs, 0);
    assert!(metrics(&tools, &[0, 2]).executable_utility > 6.0);
}

#[test]
fn exact_matches_brute_force_oracle_small() {
    for s in 0..200u64 {
        let mut rng = Rng::new(12345 + s * 97);
        let (tools, _) = random_catalog(&mut rng, 3, 4, 2);
        let budget = 350;
        let mut best = f64::NEG_INFINITY;
        for mask in 0..(1u64 << tools.len()) {
            let sel: Vec<usize> = (0..tools.len())
                .filter(|i| mask >> i & 1 == 1).collect();
            if sel.iter().map(|&i| tools[i].cost).sum::<i64>() <= budget
                && metrics(&tools, &sel).missing_prereqs == 0 {
                best = best.max(objective(&tools, &sel, DEFAULT_LAMBDA));
            }
        }
        let got = objective(&tools,
                            &exact_closure(&tools, budget, DEFAULT_LAMBDA),
                            DEFAULT_LAMBDA);
        assert!((got - best).abs() < 1e-9, "seed {} {} vs {}", s, got, best);
    }
}

#[test]
fn exact_always_closed_within_budget_and_dominates_greedy_objective() {
    for s in 0..300u64 {
        let mut rng = Rng::new(987654 + s * 13);
        let (tools, budget) = random_catalog(&mut rng, 6, 8, 4);
        let ex = exact_closure(&tools, budget, DEFAULT_LAMBDA);
        let m = metrics(&tools, &ex);
        assert_eq!(m.missing_prereqs, 0);
        assert!(m.token_cost <= budget);
        let gc = greedy_closure(&tools, budget);
        assert!(objective(&tools, &ex, DEFAULT_LAMBDA)
                >= objective(&tools, &gc, DEFAULT_LAMBDA) - 1e-9);
    }
}

#[test]
fn larger_lambda_never_increases_risk_sum_at_optimum() {
    // risk-aversion monotonicity of the exact optimum (exchange argument)
    for s in 0..60u64 {
        let mut rng = Rng::new(13579 + s * 7);
        let (tools, budget) = random_catalog(&mut rng, 6, 8, 4);
        let lo = metrics(&tools, &exact_closure(&tools, budget, 0.5));
        let hi = metrics(&tools, &exact_closure(&tools, budget, 4.0));
        assert!(hi.risk_sum <= lo.risk_sum + 1e-9,
                "seed {} {} > {}", s, hi.risk_sum, lo.risk_sum);
    }
}
