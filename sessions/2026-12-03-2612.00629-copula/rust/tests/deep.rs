//! Deep tests for the Copula port: property sweeps against the
//! analytic oracles, exhaustive changed-subsets, and thread
//! identity (the code is stateless: stores are explicit objects,
//! no globals, so the same experiment on several threads must give
//! bit-identical results).

use copula_rs::*;

/// Build a random parallel DAG (no dependencies, so the analytic
/// oracles are exact) from a seeded RNG.
fn random_dag(rng: &mut SplitMix64) -> (Dag, Vec<usize>) {
    let n_nodes = 3 + (rng.uniform() * 4.0) as usize;
    let mut nodes = Vec::new();
    for j in 0..n_nodes {
        let sd = 0.5 + rng.uniform() * 2.0;
        let kind = if rng.uniform() < 0.25 { NodeKind::NonModel } else { NodeKind::Model };
        nodes.push(Node::new(
            match kind {
                NodeKind::Model => "model",
                NodeKind::NonModel => "nonmodel",
            },
            kind, 0.0, sd, 100, 10, &[], 0.0, 1.0,
        ));
        let _ = j;
    }
    let mut changed: Vec<usize> = (0..n_nodes).filter(|_| rng.uniform() < 0.5).collect();
    if changed.is_empty() {
        changed.push(0);
    }
    (Dag::new(nodes), changed)
}

#[test]
fn property_ab_var_ratio_matches_oracle() {
    // 20 random DAGs x 5000 pairs: the measured shared-vs-independent
    // difference-variance ratio must track the analytic
    // changed-variance fraction within 0.05 (at n=5000 the ratio's
    // sampling SD is ~0.015, so 0.05 is a ~3-sigma band).
    let mut rng = SplitMix64::new(CANONICAL_SEED + 7);
    for trial in 0..20 {
        let (dag, changed) = random_dag(&mut rng);
        let analytic = analytic_ab_var_ratio(&dag, &changed);
        let mut d_s = Vec::new();
        let mut d_i = Vec::new();
        for i in 0..5000 {
            let seed = CANONICAL_SEED + 10000 * trial as u64 + i as u64;
            let (b, e) = run_ab_pair(&dag, seed, &changed, 0.5, Policy::Shared);
            d_s.push(e.output - b.output);
            let (b, e) = run_ab_pair(&dag, seed, &changed, 0.5, Policy::Independent);
            d_i.push(e.output - b.output);
        }
        let measured = var(&d_s) / var(&d_i);
        assert!(
            (measured - analytic).abs() < 0.05,
            "trial {}: measured {:.4} vs analytic {:.4}",
            trial, measured, analytic
        );
    }
}

#[test]
fn exhaustive_changed_subsets_match_oracle() {
    // All 15 nonempty changed-subsets of the 4-node AB DAG, 10000
    // pairs each: the measured variance ratio must track the
    // analytic fraction within 0.05 (~3 sigma at this n).
    let dag = ab_dag();
    for mask in 1..16usize {
        let changed: Vec<usize> = (0..4).filter(|j| mask & (1 << j) != 0).collect();
        let analytic = analytic_ab_var_ratio(&dag, &changed);
        let mut d_s = Vec::new();
        let mut d_i = Vec::new();
        for i in 0..10000 {
            let seed = CANONICAL_SEED + 50000 + mask as u64 * 10000 + i as u64;
            let (b, e) = run_ab_pair(&dag, seed, &changed, 0.5, Policy::Shared);
            d_s.push(e.output - b.output);
            let (b, e) = run_ab_pair(&dag, seed, &changed, 0.5, Policy::Independent);
            d_i.push(e.output - b.output);
        }
        let measured = var(&d_s) / var(&d_i);
        assert!(
            (measured - analytic).abs() < 0.05,
            "subset {:?}: measured {:.4} vs analytic {:.4}",
            changed, measured, analytic
        );
    }
}

#[test]
fn replicate_ratio_oracle_all_policies() {
    // The analytic replicate-mean ratio, recomputed from first
    // principles in the test, must match the library oracle for
    // every policy on random DAGs.
    let mut rng = SplitMix64::new(CANONICAL_SEED + 99);
    for _ in 0..10 {
        let (dag, _) = random_dag(&mut rng);
        let total: f64 = fsum(&dag.nodes.iter().map(|nd| nd.sd * nd.sd).collect::<Vec<_>>());
        for (policy, shared_nodes) in [
            (Policy::Shared, dag.nodes.iter().map(|_| true).collect::<Vec<_>>()),
            (Policy::Numbered, dag.nodes.iter().map(|nd| nd.kind == NodeKind::Model).collect::<Vec<_>>()),
            (Policy::Replicate, dag.nodes.iter().map(|_| false).collect::<Vec<_>>()),
        ] {
            let shared_var: f64 = fsum(
                &dag.nodes.iter().zip(shared_nodes.iter())
                    .filter(|(_, s)| **s)
                    .map(|(nd, _)| nd.sd * nd.sd)
                    .collect::<Vec<_>>(),
            );
            let expected = (shared_var + (total - shared_var) / N_REPS as f64)
                / (total / N_REPS as f64);
            let got = analytic_replicate_ratio(&dag, policy, N_REPS);
            assert!((got - expected).abs() < 1e-12, "{:?}: {} vs {}", policy, got, expected);
        }
    }
}

#[test]
fn ks_two_independent_samples_small() {
    // Two independent samples of 2000 from the same marginal: the KS
    // statistic stays well under the 0.05 threshold the verify
    // command asserts at n=5000.
    let dag = ab_dag();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for i in 0..2000 {
        let mut store = Store::new(CANONICAL_SEED + i as u64);
        run_dag(&dag, Policy::Shared, Some(&mut store), CANONICAL_SEED + i as u64, &[], &[], None);
        let subj = run_dag(&dag, Policy::Shared, Some(&mut store), CANONICAL_SEED + i as u64, &[], &[], None);
        a.push(subj.output);
        let ind = run_dag(&dag, Policy::Independent, None, CANONICAL_SEED + 1000003 + i as u64, &[], &[], None);
        b.push(ind.output);
    }
    assert!(ks_statistic(&a, &b) < 0.05, "KS={}", ks_statistic(&a, &b));
}

#[test]
fn thread_identity() {
    // The mechanism is stateless (stores are explicit objects, no
    // globals): the same experiment on four threads must be
    // bit-identical.
    let handles: Vec<_> = (0..4)
        .map(|_| std::thread::spawn(|| experiment_ab(2000, CANONICAL_SEED)))
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
    let handles: Vec<_> = (0..4)
        .map(|_| std::thread::spawn(|| experiment_replicates(2000, N_REPS, CANONICAL_SEED)))
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
}

#[test]
fn experiments_are_deterministic() {
    assert_eq!(
        experiment_distribution(500, CANONICAL_SEED),
        experiment_distribution(500, CANONICAL_SEED)
    );
    assert_eq!(
        experiment_savings(CANONICAL_SEED),
        experiment_savings(CANONICAL_SEED)
    );
    assert_eq!(
        experiment_nonmodel(CANONICAL_SEED),
        experiment_nonmodel(CANONICAL_SEED)
    );
}
