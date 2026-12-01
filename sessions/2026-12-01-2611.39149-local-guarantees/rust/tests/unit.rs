//! Unit tests for each mechanism of the shared-resource orchestrator.
//! Mirrors the Python CPU test's unit tests (same cases, same bounds).

use shared_resource_rs::*;

#[test]
fn rng_determinism() {
    let mut a = SplitMix64::new(12345);
    let mut b = SplitMix64::new(12345);
    let draws_a: Vec<u64> = (0..100).map(|_| a.next_u64()).collect();
    let draws_b: Vec<u64> = (0..100).map(|_| b.next_u64()).collect();
    assert_eq!(draws_a, draws_b);
    assert_eq!(draws_a.iter().collect::<std::collections::HashSet<_>>().len(), 100);
    let mut rng = SplitMix64::new(7);
    assert!((0..50).all(|_| (0.0..1.0).contains(&rng.uniform())));
    // Irwin-Hall normal: mean ~0, sd ~1.
    let mut rng = SplitMix64::new(99);
    let zs: Vec<f64> = (0..20000).map(|_| rng.normal01()).collect();
    let mean = zs.iter().sum::<f64>() / zs.len() as f64;
    let var = zs.iter().map(|z| (z - mean) * (z - mean)).sum::<f64>() / zs.len() as f64;
    assert!(mean.abs() < 0.05, "mean {mean}");
    assert!((0.9..1.1).contains(&var), "var {var}");
    // Same stream position, randint stays in range.
    let mut rng = SplitMix64::new(5);
    assert!((0..200).all(|_| (900..=1600).contains(&rng.randint(900, 1600))));
}

#[test]
fn greedy_sound_alone() {
    let mut rng = SplitMix64::new(42);
    let req = generate_request(&mut rng);
    for c in 0..COMPONENTS.len() {
        let (lo, hi) = req.component_slice(c);
        let items = &req.items[lo..hi];
        let est = sample_estimates(&mut rng, items, 16);
        let stats = item_stats(&est);
        let utils: Vec<i64> = items.iter().map(|&(u, _)| u).collect();
        let sel = greedy_plan(&utils, &stats, 500.0, 0.0);
        let mean_cost: f64 = sel.iter().map(|&i| stats[i].0).sum();
        assert!(
            mean_cost <= 500.0 + 1e-9,
            "component sound alone: sample-mean cost must fit its allotment"
        );
        let mut sorted = sel.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), sel.len(), "no item twice");
    }
    assert_eq!(greedy_plan(&[10, 10], &[(100.0, 0.0), (100.0, 0.0)], 0.0, 0.0), Vec::<usize>::new());
    assert_eq!(
        greedy_plan(&[10, 10], &[(100.0, 0.0), (100.0, 0.0)], 1000.0, 0.0),
        vec![0, 1]
    );
}

#[test]
fn sequential_compose_counts_calls() {
    let mut rng = SplitMix64::new(11);
    let req = generate_request(&mut rng);
    let (plan, calls, samples) = sequential_compose(&req, &mut rng);
    assert_eq!(calls, 3);
    assert_eq!(samples.len(), 3);
    assert!(plan.iter().all(|&i| i < req.items.len()));
    let mut sorted = plan.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), plan.len());
}

#[test]
fn slack_gate_extremes() {
    let mut rng = SplitMix64::new(21);
    let req = generate_request(&mut rng);
    let (plan, _, _) = sequential_compose(&req, &mut rng);
    let gate_est = sample_estimates(&mut rng, &req.items, K_GATE);
    let (at_risk, _slack, sd, se) = slack_gate(&req, &plan, &gate_est);
    let _ = at_risk;
    assert!(sd >= 0.0 && se >= 0.0);
    let rich = Request { budget: 100000, items: req.items.clone() };
    assert!(!slack_gate(&rich, &plan, &gate_est).0);
    let poor = Request { budget: 1, items: req.items.clone() };
    assert!(slack_gate(&poor, &plan, &gate_est).0);
}

#[test]
fn joint_solve_near_optimal_on_true_costs() {
    let mut rng = SplitMix64::new(31);
    let mut gaps = Vec::new();
    for _ in 0..100 {
        let req = generate_request(&mut rng);
        let stats: Vec<(f64, f64)> =
            req.items.iter().map(|&(_, c)| (c as f64, 0.0)).collect();
        let utils: Vec<i64> = req.items.iter().map(|&(u, _)| u).collect();
        let plan = greedy_plan(&utils, &stats, req.budget as f64, 0.0);
        let (exh_util, _) = exhaustive_optimum(&req);
        gaps.push((exh_util - req.utility(&plan)) as f64 / exh_util as f64);
    }
    let mean_gap = gaps.iter().sum::<f64>() / gaps.len() as f64;
    assert!(mean_gap < 0.02, "mean gap {mean_gap}");
}

#[test]
fn exhaustive_optimum_small_case() {
    let req = Request { budget: 10, items: vec![(6, 5), (10, 6), (5, 4)] };
    let (util, plan) = exhaustive_optimum(&req);
    assert_eq!(util, 15);
    assert_eq!(plan, vec![1, 2]);
    assert_eq!(exhaustive_optimum(&Request { budget: 3, items: vec![(6, 5)] }).0, 0);
}

#[test]
fn joint_and_always_joint_call_counts() {
    let mut rng = SplitMix64::new(41);
    let req = generate_request(&mut rng);
    let gate_est = sample_estimates(&mut rng, &req.items, K_GATE);
    let (plan, calls) = joint_solve(&req, &gate_est, JOINT_Z);
    assert_eq!(calls, 3);
    let mut sorted = plan.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), plan.len());
    let (_, aj_calls) = always_joint(&req, &gate_est);
    assert_eq!(aj_calls, 6);
}

#[test]
fn trim_plan_fits_gate_sample() {
    let mut rng = SplitMix64::new(61);
    let req = generate_request(&mut rng);
    let (plan, _, _) = sequential_compose(&req, &mut rng);
    let gate_est = sample_estimates(&mut rng, &req.items, K_GATE);
    let trimmed = trim_plan(&req, &plan, &gate_est, 2.5);
    assert!(trimmed.iter().all(|i| plan.contains(i)));
    if !trimmed.is_empty() {
        let totals = plan_scenario_totals(&trimmed, &gate_est);
        let (mean, sd) = mean_sd(&totals);
        let se = sd / (totals.len() as f64).sqrt();
        assert!(mean + 2.5 * se <= req.budget as f64 + 1e-9);
    }
    assert!(trim_plan(&req, &[], &gate_est, 2.5).is_empty());
}

#[test]
fn certify_extremes() {
    let mut rng = SplitMix64::new(71);
    let req = generate_request(&mut rng);
    let cheapest = req
        .items
        .iter()
        .enumerate()
        .min_by_key(|(_, &(_, c))| c)
        .unwrap()
        .0;
    let rich = Request { budget: 100000, items: req.items.clone() };
    assert!(certify(&rich, &[cheapest], &mut rng));
    let poor = Request { budget: 1, items: req.items.clone() };
    let all: Vec<usize> = (0..req.items.len()).collect();
    assert!(!certify(&poor, &all, &mut rng));
    assert!(!resimulate(&rich, &[cheapest], &mut rng));
    assert!(resimulate(&poor, &all, &mut rng));
}

#[test]
fn orchestrate_cheap_gate_path() {
    let mut rng = SplitMix64::new(81);
    let req = generate_request(&mut rng);
    let rich = Request { budget: 100000, items: req.items.clone() };
    let (seq_plan, _, _) = sequential_compose(&rich, &mut rng);
    let gate_est = sample_estimates(&mut rng, &rich.items, K_GATE);
    let orch = orchestrate(&rich, &mut rng, &seq_plan, &gate_est);
    assert_eq!(orch.calls, 3);
    assert!(orch.plan.is_some());
    assert!(!orch.at_risk);
}
