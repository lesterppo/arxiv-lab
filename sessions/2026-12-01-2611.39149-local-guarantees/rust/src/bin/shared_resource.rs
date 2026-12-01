//! Agent-facing CLI for the shared-resource Rust port.
//!
//! ```text
//! shared-resource verify
//!     Runs the full experiment (300 requests, seed 20261201) and checks
//!     every assertion the Python CPU test checks, then prints
//!     ALL CHECKS PASSED plus the metrics as one JSON object.
//! shared-resource parity rng <seed> <n>
//!     Prints the first n SplitMix64 u64s (one per line) for a seed.
//! shared-resource parity request <seed>
//!     Prints one generated request: budget, then utility,cost per item.
//! shared-resource parity experiment <seed> <n>
//!     Prints the full experiment metrics as one JSON object.
//! shared-resource parity case <seed>
//!     One random request plus every mechanism's output on it, as
//!     key=value lines (used by tests/parity_sweep.py).
//! ```

use shared_resource_rs::*;
use std::process::exit;

fn print_f64(x: f64) -> String {
    format!("{:.17e}", x)
}

fn verify() -> i32 {
    let m = run_experiment(300, CANONICAL_SEED);
    let mut failures: Vec<String> = Vec::new();
    let check = |ok: bool, name: &str, failures: &mut Vec<String>| {
        if !ok {
            failures.push(name.to_string());
        }
    };
    check(m.n_feasible == 300, "n_feasible == 300", &mut failures);
    check(
        (0.10..=0.30).contains(&m.sequential_overrun_rate),
        "sequential_overrun_rate in [0.10, 0.30]",
        &mut failures,
    );
    check(
        (0.10..=0.30).contains(&m.sequential_resim_fail_rate),
        "sequential_resim_fail_rate in [0.10, 0.30]",
        &mut failures,
    );
    check(
        m.sequential_cert_fail_rate > 0.10,
        "sequential_cert_fail_rate > 0.10",
        &mut failures,
    );
    check(
        m.orchestrator_resim_reject_rate <= 0.02,
        "orchestrator_resim_reject_rate <= 0.02",
        &mut failures,
    );
    check(
        m.orchestrator_true_overrun_rate <= 0.02,
        "orchestrator_true_overrun_rate <= 0.02",
        &mut failures,
    );
    check(
        m.orchestrator_recovery_rate >= 0.95,
        "orchestrator_recovery_rate >= 0.95",
        &mut failures,
    );
    check(
        m.mean_utility_gap < 0.10,
        "mean_utility_gap < 0.10",
        &mut failures,
    );
    check(
        (0.45..=0.75).contains(&m.orchestrator_call_ratio),
        "orchestrator_call_ratio in [0.45, 0.75]",
        &mut failures,
    );
    check(
        (m.always_joint_mean_calls - 6.0).abs() < 1e-9,
        "always_joint_mean_calls == 6.0",
        &mut failures,
    );
    check(
        m.gate_flagged_overrun_rate > m.gate_safe_overrun_rate,
        "gate discriminates",
        &mut failures,
    );
    check(
        m.gate_flagged_overrun_rate > 0.3,
        "gate_flagged_overrun_rate > 0.3",
        &mut failures,
    );
    check(
        m.model_shift_overrun_rate > 0.3,
        "model_shift_overrun_rate > 0.3",
        &mut failures,
    );
    check(
        m.model_shift_overrun_rate > m.orchestrator_true_overrun_rate,
        "model shift worse than unshifted",
        &mut failures,
    );
    check(
        m.always_joint_overrun_rate > 0.05,
        "always_joint_overrun_rate > 0.05",
        &mut failures,
    );
    if failures.is_empty() {
        println!("ALL CHECKS PASSED");
        println!("RESULTS_JSON {}", m.to_json());
        0
    } else {
        println!("CHECKS FAILED:");
        for f in &failures {
            println!("  - {}", f);
        }
        println!("RESULTS_JSON {}", m.to_json());
        1
    }
}

/// One random request plus every mechanism's output, as key=value
/// lines. The Python parity sweep regenerates the same request from
/// the same seed and compares every line.
fn parity_case(seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let req = generate_request(&mut rng);
    println!("budget={}", req.budget);
    let items: Vec<String> = req
        .items
        .iter()
        .map(|&(u, c)| format!("{},{}", u, c))
        .collect();
    println!("items={}", items.join(";"));
    let (seq_plan, seq_calls, _samples) = sequential_compose(&req, &mut rng);
    println!("seq_plan={}", idx_list(&seq_plan));
    println!("seq_calls={}", seq_calls);
    println!("seq_true_cost={}", req.true_cost(&seq_plan));
    println!("seq_utility={}", req.utility(&seq_plan));
    let gate_est = sample_estimates(&mut rng, &req.items, K_GATE);
    let (at_risk, slack, sd, se) = slack_gate(&req, &seq_plan, &gate_est);
    println!("at_risk={}", at_risk);
    println!("slack={}", print_f64(slack));
    println!("gate_sd={}", print_f64(sd));
    println!("gate_se={}", print_f64(se));
    let (joint_plan, joint_calls) = joint_solve(&req, &gate_est, JOINT_Z);
    println!("joint_plan={}", idx_list(&joint_plan));
    println!("joint_calls={}", joint_calls);
    let (aj_plan, aj_calls) = always_joint(&req, &gate_est);
    println!("aj_plan={}", idx_list(&aj_plan));
    println!("aj_calls={}", aj_calls);
    let (exh_util, exh_plan) = exhaustive_optimum(&req);
    println!("exh_util={}", exh_util);
    println!("exh_plan={}", idx_list(&exh_plan));
    let trimmed = trim_plan(&req, &seq_plan, &gate_est, Z_CERT);
    println!("trimmed_plan={}", idx_list(&trimmed));
    let orch = orchestrate(&req, &mut rng, &seq_plan, &gate_est);
    println!(
        "orch_plan={}",
        orch.plan
            .as_ref()
            .map(|p| idx_list(p))
            .unwrap_or_else(|| "-".to_string())
    );
    println!("orch_calls={}", orch.calls);
    println!("orch_path={}", orch.path);
    println!("orch_trimmed={}", orch.trimmed);
    let seq_cert = certify(&req, &seq_plan, &mut rng);
    println!("seq_cert={}", seq_cert);
    let seq_resim = resimulate(&req, &seq_plan, &mut rng);
    println!("seq_resim_fail={}", seq_resim);
    if let Some(ref plan) = orch.plan {
        let orch_reject = resimulate(&req, plan, &mut rng);
        println!("orch_resim_reject={}", orch_reject);
        println!("orch_true_over={}", req.true_cost(plan) > req.budget);
    }
}

fn idx_list(plan: &[usize]) -> String {
    plan.iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: shared-resource <verify|parity ...>");
        exit(2);
    }
    match args[1].as_str() {
        "verify" => exit(verify()),
        "parity" => {
            if args.len() < 3 {
                eprintln!("usage: shared-resource parity <rng|request|experiment|case> ...");
                exit(2);
            }
            match args[2].as_str() {
                "rng" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    let n: usize = args[4].parse().expect("n");
                    let mut rng = SplitMix64::new(seed);
                    for _ in 0..n {
                        println!("{}", rng.next_u64());
                    }
                }
                "request" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    let mut rng = SplitMix64::new(seed);
                    let req = generate_request(&mut rng);
                    println!("budget={}", req.budget);
                    for &(u, c) in &req.items {
                        println!("{},{}", u, c);
                    }
                }
                "experiment" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    let n: usize = args[4].parse().expect("n");
                    let m = run_experiment(n, seed);
                    println!("{}", m.to_json());
                }
                "case" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    parity_case(seed);
                }
                other => {
                    eprintln!("unknown parity subcommand: {}", other);
                    exit(2);
                }
            }
        }
        other => {
            eprintln!("unknown subcommand: {}", other);
            exit(2);
        }
    }
}
