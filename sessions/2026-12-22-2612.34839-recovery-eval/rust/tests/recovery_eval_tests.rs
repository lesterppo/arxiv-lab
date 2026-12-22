use recovery_eval::{
    additive_value, check_prop1, classify_rule_alpha, dual_score_episodes, first_change_price,
    implied_ratio_price, match_additive_to_ratio, matched_and_extra, paper_table_panels,
    policy_pi_sigma_alpha, recommend_additive, recommend_ratio, reordering_bound,
    score_exact_match, score_f1, score_precision, upper_left_hull, OwnedMethodStats, SplitMix64,
};

#[test]
fn test_rule_alpha_and_policy() {
    assert_eq!(classify_rule_alpha("bfcl_ast").unwrap(), 1);
    assert_eq!(classify_rule_alpha("geoagentbench_tool_selection").unwrap(), 1);
    assert_eq!(classify_rule_alpha("bfcl_multi_turn").unwrap(), 0);
    assert_eq!(classify_rule_alpha("geoagentbench_parameter_accuracy").unwrap(), 0);
    assert_eq!(classify_rule_alpha("tau2_bench_action_check").unwrap(), 0);
    assert_eq!(classify_rule_alpha("toolfailbench_outcome").unwrap(), 0);
    assert_eq!(policy_pi_sigma_alpha(1).unwrap(), "decline_repair");
    assert_eq!(policy_pi_sigma_alpha(0).unwrap(), "repair_ladder_full");
}

#[test]
fn test_prop1_paper_example() {
    let gold = vec![1u32, 2];
    let c0 = vec![1u32, 2];
    let delta = vec![1u32];
    let mut emitted = c0.clone();
    emitted.extend_from_slice(&delta);
    assert_eq!(matched_and_extra(&emitted, &gold), (2, 1));
    assert_eq!(score_exact_match(&c0, &gold), 1);
    assert_eq!(score_exact_match(&emitted, &gold), 0);
    assert!((score_precision(&emitted, &gold) - (2.0 / 3.0)).abs() < 1e-12);
    assert!((score_f1(&emitted, &gold) - (4.0 / 5.0)).abs() < 1e-12);
    let res = check_prop1(&c0, &delta, &gold);
    assert!(res.hypothesis_holds);
    assert!(res.exact_identity);
    assert!(res.monotone_ok);
    assert!(res.inverted_exact);
}

#[test]
fn test_dual_score_zero_residual() {
    let mut episodes = Vec::new();
    for i in 0..80 {
        let gold = vec![1u32, 2, 3];
        let c0 = if i < 76 { vec![1, 2, 3] } else { vec![1, 2] };
        let delta = if i < 55 {
            vec![1]
        } else if i >= 76 {
            vec![4]
        } else {
            vec![]
        };
        episodes.push((c0, delta, gold));
    }
    let ds = dual_score_episodes(&episodes);
    assert_eq!(ds.removed_exact, 76);
    assert_eq!(ds.counted_exact, 21);
    assert_eq!(ds.inverted, 55);
    assert_eq!(ds.rescued, 0);
    assert_eq!(ds.residual, 0);
}

#[test]
fn test_paper_16_panels() {
    let panels = paper_table_panels();
    assert_eq!(panels.len(), 16);
    for (pid, methods, exp) in &panels {
        let rb = reordering_bound(methods);
        let fc = first_change_price(methods);
        match (rb.lambda_star, *exp) {
            (None, None) => assert!(fc.is_none(), "{pid}"),
            (Some(got), Some(e)) => {
                let rel = (got - e).abs() / e.max(1e-12);
                assert!(rel <= 0.01 || (got - e).abs() <= 0.002, "{pid}: {got} vs {e}");
                assert!(fc.unwrap() <= got + 1e-9, "{pid}");
                let ka = methods.iter().find(|m| m.name == rb.k_acc).unwrap();
                let kc = methods.iter().find(|m| m.name == rb.k_cheap).unwrap();
                assert!(
                    (additive_value(ka.accuracy, ka.tokens, got)
                        - additive_value(kc.accuracy, kc.tokens, got))
                    .abs()
                        < 1e-9
                );
            }
            _ => panic!("{pid}: mismatch None/Some"),
        }
        let hull = upper_left_hull(methods);
        for v in &hull {
            let lam_mid = v.lam_hi.map(|hi| 0.5 * (v.lam_lo + hi)).unwrap_or(v.lam_lo + 1.0);
            assert_eq!(recommend_additive(methods, lam_mid), v.name);
        }
    }
}

#[test]
fn test_soak_5000_random_cases() {
    let mut rng = SplitMix64::new(314_159_265);
    for _ in 0..2500 {
        let g_len = 1 + rng.next_range_usize(7);
        let gold: Vec<u32> = (0..g_len).map(|_| rng.next_range_usize(6) as u32).collect();
        let c0_len = rng.next_range_usize(8);
        let c0: Vec<u32> = (0..c0_len).map(|_| rng.next_range_usize(6) as u32).collect();
        let d_len = 1 + rng.next_range_usize(4);
        let delta: Vec<u32> = (0..d_len).map(|_| rng.next_range_usize(6) as u32).collect();
        let res = check_prop1(&c0, &delta, &gold);
        assert!(res.exact_identity);
        assert!(res.monotone_ok);
    }
    for _ in 0..2500 {
        let k = 2 + rng.next_range_usize(10);
        let methods: Vec<OwnedMethodStats> = (0..k)
            .map(|i| OwnedMethodStats {
                name: format!("m{i}"),
                accuracy: rng.next_f64(),
                tokens: 100.0 + rng.next_f64() * 80_000.0,
            })
            .collect();
        let rb = reordering_bound(&methods);
        let fc = first_change_price(&methods);
        if let Some(ls) = rb.lambda_star {
            assert!(fc.unwrap() <= ls + 1e-9);
        } else {
            assert!(fc.is_none());
        }
        let lam = 0.01 + rng.next_f64() * 1.5;
        let wa = recommend_additive(&methods, lam);
        let wm = methods.iter().find(|m| m.name == wa).unwrap();
        let c_max = methods.iter().map(|m| m.tokens).fold(0.0f64, f64::max);
        if let Some(r_star) = match_additive_to_ratio(wm.accuracy, wm.tokens, lam, c_max) {
            let p_check = implied_ratio_price(wm.accuracy, wm.tokens, r_star, c_max);
            assert!((p_check - lam).abs() < 1e-8);
            assert_eq!(recommend_ratio(&methods, r_star, c_max), wa);
        }
    }
}
