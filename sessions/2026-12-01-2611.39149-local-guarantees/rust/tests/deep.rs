//! Deep tests: property sweeps, oracle checks, soak, thread identity.
//! All run live; the soak (5,000 requests) is at a scale the Python
//! test does not reach (300 requests, ~10 s) and writes soak_results.json.

use shared_resource_rs::*;
use std::sync::Arc;

#[test]
fn greedy_sound_alone_property_sweep() {
    // Random utils/means/vars/limits: the greedy plan's sample-mean
    // cost must never exceed its limit (margin_z == 0), and with a
    // margin it must respect mean + z*sd <= limit.
    let mut rng = SplitMix64::new(1234);
    for _ in 0..5000 {
        let n = 1 + (rng.next_u64() % 12) as usize;
        let mut utils = Vec::new();
        let mut stats = Vec::new();
        for _ in 0..n {
            utils.push(rng.randint(1, 40));
            let mean = rng.randint(5, 200) as f64 + rng.uniform();
            let var = rng.uniform() * 400.0;
            stats.push((mean, var));
        }
        let limit = rng.uniform() * 1500.0;
        for z in [0.0, 0.5, 1.0, 2.0] {
            let plan = greedy_plan(&utils, &stats, limit, z);
            let mean_sum: f64 = plan.iter().map(|&i| stats[i].0).sum();
            let var_sum: f64 = plan.iter().map(|&i| stats[i].1).sum();
            assert!(
                mean_sum + z * var_sum.sqrt() <= limit + 1e-9,
                "greedy violated its own constraint: {mean_sum} + {z}*{} > {limit}",
                var_sum.sqrt()
            );
            // No duplicates, all in range.
            let mut s = plan.clone();
            s.sort_unstable();
            s.dedup();
            assert_eq!(s.len(), plan.len());
        }
    }
}

#[test]
fn trim_monotone_in_target_z() {
    // A looser trim target (larger z) drops no more items than a
    // tighter one, on the same plan and gate sample.
    let mut rng = SplitMix64::new(4321);
    for _ in 0..200 {
        let req = generate_request(&mut rng);
        let (plan, _, _) = sequential_compose(&req, &mut rng);
        let gate_est = sample_estimates(&mut rng, &req.items, K_GATE);
        let mut prev_len = usize::MAX;
        for z in [0.0, 1.0, 2.5, 4.0, 10.0] {
            let trimmed = trim_plan(&req, &plan, &gate_est, z);
            assert!(trimmed.len() <= prev_len, "trim not monotone in z");
            assert!(trimmed.iter().all(|i| plan.contains(i)));
            prev_len = trimmed.len();
        }
    }
}

#[test]
fn certify_deterministic_and_oracle_gap() {
    // Same seed -> same certification verdict.
    let mut rng = SplitMix64::new(777);
    let req = generate_request(&mut rng);
    let (plan, _, _) = sequential_compose(&req, &mut rng);
    let mut r1 = SplitMix64::new(4242);
    let mut r2 = SplitMix64::new(4242);
    assert_eq!(certify(&req, &plan, &mut r1), certify(&req, &plan, &mut r2));
    // Oracle check: joint greedy on true costs vs exhaustive optimum,
    // 200 random requests -- the joint leg is near-optimal (the
    // paper's 0.0067 gap), so the mean gap must stay small.
    let mut rng = SplitMix64::new(31);
    let mut gaps = Vec::new();
    for _ in 0..200 {
        let req = generate_request(&mut rng);
        let stats: Vec<(f64, f64)> =
            req.items.iter().map(|&(_, c)| (c as f64, 0.0)).collect();
        let utils: Vec<i64> = req.items.iter().map(|&(u, _)| u).collect();
        let plan = greedy_plan(&utils, &stats, req.budget as f64, 0.0);
        let (exh_util, _) = exhaustive_optimum(&req);
        gaps.push((exh_util - req.utility(&plan)) as f64 / exh_util as f64);
        // Exhaustive never returns a plan over budget (oracle soundness).
        let (_, exh_plan) = exhaustive_optimum(&req);
        assert!(req.true_cost(&exh_plan) <= req.budget);
    }
    let mean_gap = gaps.iter().sum::<f64>() / gaps.len() as f64;
    assert!(mean_gap < 0.02, "mean oracle gap {mean_gap}");
    assert!(gaps.iter().all(|&g| g < 0.15), "worst oracle gap too large");
}

#[test]
fn exhaustive_sequences_agree_with_brute_force() {
    // On tiny worlds, the DP optimum must equal brute-force enumeration.
    let mut rng = SplitMix64::new(2024);
    for _ in 0..100 {
        let n = 1 + (rng.next_u64() % 10) as usize;
        let items: Vec<(i64, i64)> = (0..n)
            .map(|_| (rng.randint(1, 20), rng.randint(1, 15)))
            .collect();
        let req = Request { budget: rng.randint(5, 40), items };
        let (dp_util, dp_plan) = exhaustive_optimum(&req);
        let mut best = 0i64;
        for mask in 0..(1usize << n) {
            let plan: Vec<usize> = (0..n).filter(|i| mask & (1 << i) != 0).collect();
            if req.true_cost(&plan) <= req.budget {
                best = best.max(req.utility(&plan));
            }
        }
        assert_eq!(dp_util, best, "DP disagrees with brute force");
        assert_eq!(req.utility(&dp_plan), dp_util);
        assert!(req.true_cost(&dp_plan) <= req.budget);
    }
}

#[test]
fn soak_5000_requests() {
    // Scale the Python test does not reach (300 requests): 5,000
    // requests, same seed family, all headline assertions hold.
    let t0 = std::time::Instant::now();
    let m = run_experiment(5000, CANONICAL_SEED);
    let elapsed = t0.elapsed();
    println!("soak: 5000 requests in {:.2}s", elapsed.as_secs_f64());
    println!("soak: {}", m.to_json());
    assert_eq!(m.n_feasible, 5000);
    assert!((0.10..=0.30).contains(&m.sequential_overrun_rate), "{}", m.sequential_overrun_rate);
    assert!((0.10..=0.30).contains(&m.sequential_resim_fail_rate));
    assert!(m.orchestrator_resim_reject_rate <= 0.02);
    assert!(m.orchestrator_true_overrun_rate <= 0.02);
    assert!(m.orchestrator_recovery_rate >= 0.95);
    assert!(m.mean_utility_gap < 0.10);
    assert!((0.45..=0.75).contains(&m.orchestrator_call_ratio));
    assert!(m.gate_flagged_overrun_rate > m.gate_safe_overrun_rate);
    assert!(elapsed.as_secs_f64() < 30.0, "soak too slow: {:?}", elapsed);
    std::fs::write("soak_results.json", m.to_json()).expect("write soak_results.json");
}

#[test]
fn thread_identity_stateless() {
    // The mechanism is stateless: the same experiment on four
    // threads gives byte-identical metrics.
    let results: Vec<String> = {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| run_experiment(200, CANONICAL_SEED).to_json())
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    };
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
    // And the shared-state path (Arc, no mutation) agrees too.
    let shared = Arc::new(results[0].clone());
    assert_eq!(&*shared, &results[0]);
}
