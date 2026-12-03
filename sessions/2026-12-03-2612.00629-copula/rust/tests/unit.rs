//! Unit tests for the Copula port: one mechanism at a time.

use copula_rs::*;

#[test]
fn rng_is_deterministic() {
    let mut a = SplitMix64::new(12345);
    let mut b = SplitMix64::new(12345);
    for _ in 0..100 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
    let mut c = SplitMix64::new(12346);
    assert_ne!(SplitMix64::new(12345).next_u64(), c.next_u64());
}

#[test]
fn uniform_in_unit_interval() {
    let mut rng = SplitMix64::new(7);
    for _ in 0..1000 {
        let u = rng.uniform();
        assert!(u >= 0.0 && u < 1.0, "uniform out of [0,1): {}", u);
    }
}

#[test]
fn normal01_irwin_hall_range() {
    // Sum of 12 uniforms minus 6: always in [-6, 6].
    let mut rng = SplitMix64::new(99);
    for _ in 0..1000 {
        let z = rng.normal01();
        assert!(z >= -6.0 && z <= 6.0, "normal01 out of range: {}", z);
    }
}

#[test]
fn fsum_is_plain_left_to_right() {
    // 0.1 added ten times left-to-right is 0.9999999999999999, not 1.0.
    let vals = [0.1; 10];
    assert_eq!(fsum(&vals), 0.9999999999999999);
    assert_eq!(mean(&[1.0, 2.0, 3.0, 4.0, 5.0]), 3.0);
}

#[test]
fn run_dag_is_deterministic_and_costed() {
    let dag = ab_dag();
    let mut s1 = Store::new(CANONICAL_SEED);
    let r1 = run_dag(&dag, Policy::Shared, Some(&mut s1), CANONICAL_SEED, &[], &[], None);
    let mut s2 = Store::new(CANONICAL_SEED);
    let r2 = run_dag(&dag, Policy::Shared, Some(&mut s2), CANONICAL_SEED, &[], &[], None);
    assert_eq!(r1, r2);
    assert_eq!(r1.cost_tokens, 400);
    assert_eq!(r1.hits, 0);
    assert!(r1.executed.iter().all(|e| *e));
    // A second run on the same store is a pure cache hit.
    let r3 = run_dag(&dag, Policy::Shared, Some(&mut s1), CANONICAL_SEED, &[], &[], None);
    assert_eq!(r3.values, r1.values);
    assert_eq!(r3.cost_tokens, 0);
    assert_eq!(r3.hits, 4);
}

#[test]
fn repeated_call_semantics_per_policy() {
    // Plan [0, 0]: the same node called twice with identical inputs
    // in one run. Numbered keeps the calls independent (k-th call
    // reads the k-th stored sample); Shared returns the same sample
    // (one sample per key); Independent/Replicate draw fresh twice.
    let dag = ab_dag();
    for (policy, same) in [
        (Policy::Numbered, false),
        (Policy::Shared, true),
        (Policy::Independent, false),
        (Policy::Replicate, false),
    ] {
        let mut store = Store::new(CANONICAL_SEED);
        let r = run_dag(&dag, policy, Some(&mut store), CANONICAL_SEED, &[], &[], Some(&[0, 0]));
        assert_eq!(r.call_values[0] == r.call_values[1], same, "{:?}", policy);
    }
}

#[test]
fn seeding_rule_run_must_not_share_store_seed() {
    // A run seeded like its store re-draws the store's first sample
    // as its own first fresh draw (identical SplitMix64 streams);
    // with the 1000003 offset the values differ.
    let dag = ab_dag();
    let mut store = Store::new(CANONICAL_SEED);
    let r = run_dag(&dag, Policy::Numbered, Some(&mut store), CANONICAL_SEED, &[], &[], Some(&[0, 1]));
    assert_eq!(r.values[0], r.values[1], "same-seed run/store should collide on the first draw");
    let mut store = Store::new(CANONICAL_SEED);
    let r = run_dag(&dag, Policy::Numbered, Some(&mut store), CANONICAL_SEED + 1000003, &[], &[], Some(&[0, 1]));
    assert_ne!(r.values[0], r.values[1], "offset run seed should not collide with the store stream");
}

#[test]
fn purpose_mapping() {
    assert_eq!(policy_for_purpose("single"), Some(Policy::Shared));
    assert_eq!(policy_for_purpose("ab"), Some(Policy::Shared));
    assert_eq!(policy_for_purpose("replicate"), Some(Policy::Replicate));
    assert_eq!(policy_for_purpose("bogus"), None);
}

#[test]
fn analytic_oracles() {
    let dag = ab_dag();
    assert!((analytic_ab_var_ratio(&dag, &[AB_CHANGED]) - 4.0 / 7.0).abs() < 1e-12);
    assert!((analytic_replicate_ratio(&dag, Policy::Numbered, 8) - 7.0).abs() < 1e-12);
    assert!((analytic_replicate_ratio(&dag, Policy::Shared, 8) - 8.0).abs() < 1e-12);
    assert!((analytic_replicate_ratio(&dag, Policy::Replicate, 8) - 1.0).abs() < 1e-12);
}

#[test]
fn ks_statistic_basics() {
    let a = vec![1.0, 2.0, 3.0, 4.0];
    assert_eq!(ks_statistic(&a, &a), 0.0);
    let b = vec![10.0, 20.0, 30.0, 40.0];
    assert_eq!(ks_statistic(&a, &b), 1.0);
    // Interleaved samples: max gap is 1/4.
    let c = vec![1.5, 2.5, 3.5, 4.5];
    assert!((ks_statistic(&a, &c) - 0.25).abs() < 1e-12);
}

#[test]
fn output_skips_unexecuted_nodes() {
    let dag = ab_dag();
    let mut store = Store::new(CANONICAL_SEED);
    let r = run_dag(&dag, Policy::Shared, Some(&mut store), CANONICAL_SEED, &[], &[], Some(&[0]));
    assert_eq!(r.values[0], Some(r.call_values[0]));
    assert_eq!(r.values[1], None);
    assert_eq!(r.output, r.values[0].unwrap());
}

#[test]
#[should_panic]
fn dag_rejects_forward_dependency() {
    Dag::new(vec![
        Node::new("a", NodeKind::Model, 0.0, 1.0, 100, 10, &[1], 0.0, 1.0),
        Node::new("b", NodeKind::Model, 0.0, 1.0, 100, 10, &[], 0.0, 1.0),
    ]);
}

#[test]
#[should_panic]
fn run_rejects_node_before_dependency() {
    let dag = pipeline_dag();
    let mut store = Store::new(CANONICAL_SEED);
    run_dag(&dag, Policy::Shared, Some(&mut store), CANONICAL_SEED, &[], &[], Some(&[1]));
}

#[test]
fn ab_pair_shares_only_unchanged_nodes() {
    let dag = ab_dag();
    let (base, edit) = run_ab_pair(&dag, CANONICAL_SEED, &[AB_CHANGED], AB_DELTA, Policy::Shared);
    // Base run: 4 executions. Edit run: only the changed node.
    assert_eq!(base.cost_tokens, 400);
    assert_eq!(edit.cost_tokens, 100);
    assert_eq!(edit.hits, 3);
    // Unchanged nodes are bit-identical between base and edit.
    for i in 0..4 {
        if i != AB_CHANGED {
            assert_eq!(base.values[i], edit.values[i]);
        }
    }
    // Independent pair: nothing shared.
    let (base, edit) = run_ab_pair(&dag, CANONICAL_SEED, &[AB_CHANGED], AB_DELTA, Policy::Independent);
    assert_eq!(base.cost_tokens, 400);
    assert_eq!(edit.cost_tokens, 400);
    assert_eq!(base.hits, 0);
    assert_eq!(edit.hits, 0);
}

#[test]
fn nonmodel_second_run_costs() {
    let dag = nonmodel_dag();
    for (policy, ratio) in [(Policy::Numbered, 1.0), (Policy::Shared, 0.0)] {
        let mut store = Store::new(CANONICAL_SEED);
        let r1 = run_dag(&dag, policy, Some(&mut store), CANONICAL_SEED, &[], &[], None);
        let r2 = run_dag(&dag, policy, Some(&mut store), CANONICAL_SEED + 1, &[], &[], None);
        assert_eq!(r2.cost_tokens as f64 / r1.cost_tokens as f64, ratio, "{:?}", policy);
    }
}
