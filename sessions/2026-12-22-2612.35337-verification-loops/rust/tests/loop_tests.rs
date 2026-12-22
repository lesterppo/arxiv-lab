use verification_loops::{
    accept_stop_accuracy, accept_stop_break_even_holds, accept_stop_limit,
    check_dag_conditional_non_harm, eval_chain, eval_dag_exact, fixed_round_accuracy,
    fixed_round_optimal_k, fixed_round_step, make_loop_from_target, pooled_prediction_audit,
    ChainNode, DagNode, LoopParams, SplitMix64,
};

#[test]
fn test_fixed_round_and_opt_k() {
    let lp = LoopParams::new(0.3, 0.1, 0.9, 0.5);
    assert!((lp.x_star().unwrap() - 27.0 / 32.0).abs() < 1e-12);
    let mut x = 0.9;
    for k in 1..=10 {
        x = fixed_round_step(x, lp);
        assert!((x - fixed_round_accuracy(0.9, lp, k)).abs() < 1e-12);
    }
    let lp2 = make_loop_from_target(0.9, 0.6);
    let c = 0.05;
    let ks = fixed_round_optimal_k(0.4, lp2, c);
    let best = fixed_round_accuracy(0.4, lp2, ks) - c * (ks as f64);
    for k in 0..20 {
        let v = fixed_round_accuracy(0.4, lp2, k) - c * (k as f64);
        assert!(best + 1e-12 >= v);
    }
}

#[test]
fn test_accept_stop_prop2() {
    let lp = LoopParams::new(0.3, 0.1, 0.9, 0.5);
    let a1 = accept_stop_accuracy(0.9, lp, 1);
    let a_inf = accept_stop_limit(0.9, lp).unwrap();
    assert!((a1 - 0.882).abs() < 1e-12);
    assert!((a_inf - 18.0 / 19.0).abs() < 1e-12);
    assert!(accept_stop_break_even_holds(0.9, lp));
}

#[test]
fn test_examples_1_2_3() {
    let ex1_nodes = [ChainNode::new(0.8, 0.6)];
    assert!((eval_chain(0.7, &ex1_nodes, &[None, None]) - 0.66).abs() < 1e-12);
    assert!(
        (eval_chain(
            0.7,
            &ex1_nodes,
            &[Some((make_loop_from_target(0.95, 0.7), 3)), None]
        ) - 0.62715)
            .abs()
            < 1e-12
    );

    let ex2_nodes = [ChainNode::new(0.1, 0.95)];
    let plain2 = eval_chain(0.7, &ex2_nodes, &[None, None]);
    let only1 = eval_chain(
        0.7,
        &ex2_nodes,
        &[Some((make_loop_from_target(0.95, 0.7), 3)), None],
    );
    let both = eval_chain(
        0.7,
        &ex2_nodes,
        &[
            Some((make_loop_from_target(0.95, 0.7), 3)),
            Some((make_loop_from_target(0.80, 0.7), 3)),
        ],
    );
    assert!(plain2 <= both && both < only1);

    let ex3_nodes = [
        DagNode::new(vec![], vec![0.3]),
        DagNode::new(vec![0], vec![0.0, 0.7]),
        DagNode::new(vec![0], vec![0.0, 0.9]),
        DagNode::new(vec![1, 2], vec![0.0, 0.0, 0.0, 0.9]),
    ];
    let loops = [None, Some((make_loop_from_target(0.3, 0.5), 1)), None, None];
    let (ap, mp) = eval_dag_exact(&ex3_nodes, &[None, None, None, None]);
    let (al, _) = eval_dag_exact(&ex3_nodes, &loops);
    assert!((ap - 0.1701).abs() < 1e-12);
    assert!((mp[1] - 0.21).abs() < 1e-12);
    assert!(!check_dag_conditional_non_harm(&ex3_nodes, &loops));
    assert!((al - 0.1215).abs() < 1e-12);
}

#[test]
fn test_pooled_bias_and_rng() {
    let res = pooled_prediction_audit(
        &[0.5, 0.5],
        &[0.3, 0.8],
        &[0.1, 0.4],
        &[0.3, 0.7],
        &[0.25, 0.05],
    );
    assert!(res.true_gain <= res.pooled_product + 1e-12);
    assert!(res.pooled_product <= res.obs_pooled_pred + 1e-12);

    let mut r1 = SplitMix64::new(42);
    let mut r2 = SplitMix64::new(42);
    for _ in 0..50 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
}
