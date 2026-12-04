//! `turf` CLI: live-test verification (mirrors the Python CPU test's
//! experiments and assertions) plus machine-readable parity subcommands
//! for `tests/parity_sweep.py` and a soak.
//!
//! ```bash
//! turf verify
//! turf soak
//! turf parity rng <seed> <n>
//! turf parity signals <seed> <n_cases>
//! turf parity beta <alpha> <beta> <threshold>
//! turf parity benchmark <seed> <n_tasks> <budget>
//! turf parity adaptive <seed> <n_tasks> <cap>
//! ```

use std::process::exit;
use turf_rs::*;

fn fmt_f64(v: f64) -> String {
    format!("{}", v)
}

fn fmt_arr(a: &[f64]) -> String {
    let parts: Vec<String> = a.iter().map(|v| fmt_f64(*v)).collect();
    format!("[{}]", parts.join(", "))
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

const BUDGETS: [usize; 6] = [2, 3, 4, 6, 8, 12];
const METHODS: [&str; 4] = ["turf", "sc", "dispersion", "disagreement"];

struct BenchSummary {
    n_tasks: usize,
    n_failed: usize,
    mean_auroc: [f64; 4],
    mean_aupr: [f64; 4],
    auroc_by_budget: [[f64; 6]; 4],
    aupr_by_budget: [[f64; 6]; 4],
    multiset_mean_auroc: f64,
    adaptive_mean_rollouts: f64,
    adaptive_saving: f64,
    adaptive_auroc: f64,
    adaptive_auroc_fixed: f64,
    adaptive_aupr: f64,
    adaptive_aupr_fixed: f64,
}

fn run_benchmark(seed: u64, n_tasks: usize, cap: usize) -> BenchSummary {
    let tasks = gen_benchmark(seed, n_tasks, cap);
    let labels: Vec<u8> = tasks.iter().map(|t| t.label).collect();
    let n_failed = labels.iter().filter(|&&y| y == 1).count();
    let mut auroc_by_budget = [[0.0f64; 6]; 4];
    let mut aupr_by_budget = [[0.0f64; 6]; 4];
    for (mi, m) in METHODS.iter().enumerate() {
        for (bi, &k) in BUDGETS.iter().enumerate() {
            let scores: Vec<f64> = tasks
                .iter()
                .map(|t| score_task(&t.rollouts[..k], m))
                .collect();
            auroc_by_budget[mi][bi] = auroc(&scores, &labels).unwrap();
            aupr_by_budget[mi][bi] = aupr(&scores, &labels).unwrap();
        }
    }
    // multiset-disagreement proxy robustness check
    let mut ms_aurocs = Vec::new();
    for &k in BUDGETS.iter() {
        let scores: Vec<f64> = tasks
            .iter()
            .map(|t| {
                let outcomes: Vec<String> =
                    t.rollouts[..k].iter().map(|r| r.outcome.clone()).collect();
                let responses: Vec<String> =
                    t.rollouts[..k].iter().map(|r| r.response.clone()).collect();
                0.5 * outcome_dispersion(&outcomes)
                    + 0.5 * response_disagreement_multiset(&responses)
            })
            .collect();
        ms_aurocs.push(auroc(&scores, &labels).unwrap());
    }
    // adaptive vs fixed-cap
    let used: Vec<usize> = tasks.iter().map(|t| adaptive_rollouts_used(t, cap)).collect();
    let mean_used = used.iter().sum::<usize>() as f64 / used.len() as f64;
    let saving = 1.0 - mean_used / cap as f64;
    let adapt_scores: Vec<f64> = tasks
        .iter()
        .zip(used.iter())
        .map(|(t, &n)| score_task(&t.rollouts[..n], "turf"))
        .collect();
    let fixed_scores: Vec<f64> = tasks
        .iter()
        .map(|t| score_task(&t.rollouts[..cap], "turf"))
        .collect();
    let mut mean_auroc = [0.0f64; 4];
    let mut mean_aupr = [0.0f64; 4];
    for mi in 0..4 {
        mean_auroc[mi] = mean(&auroc_by_budget[mi]);
        mean_aupr[mi] = mean(&aupr_by_budget[mi]);
    }
    BenchSummary {
        n_tasks,
        n_failed,
        mean_auroc,
        mean_aupr,
        auroc_by_budget,
        aupr_by_budget,
        multiset_mean_auroc: mean(&ms_aurocs),
        adaptive_mean_rollouts: mean_used,
        adaptive_saving: saving,
        adaptive_auroc: auroc(&adapt_scores, &labels).unwrap(),
        adaptive_auroc_fixed: auroc(&fixed_scores, &labels).unwrap(),
        adaptive_aupr: aupr(&adapt_scores, &labels).unwrap(),
        adaptive_aupr_fixed: aupr(&fixed_scores, &labels).unwrap(),
    }
}

fn bench_json(s: &BenchSummary) -> String {
    let mut out = String::from("{");
    out += &format!("\"n_tasks\": {}, \"n_failed\": {}, ", s.n_tasks, s.n_failed);
    out += "\"mean_auroc\": {";
    for (i, m) in METHODS.iter().enumerate() {
        if i > 0 {
            out += ", ";
        }
        out += &format!("\"{}\": {}", m, fmt_f64(s.mean_auroc[i]));
    }
    out += "}, \"mean_aupr\": {";
    for (i, m) in METHODS.iter().enumerate() {
        if i > 0 {
            out += ", ";
        }
        out += &format!("\"{}\": {}", m, fmt_f64(s.mean_aupr[i]));
    }
    out += "}, \"auroc_by_budget\": {";
    for (i, m) in METHODS.iter().enumerate() {
        if i > 0 {
            out += ", ";
        }
        out += &format!("\"{}\": {}", m, fmt_arr(&s.auroc_by_budget[i]));
    }
    out += "}, \"aupr_by_budget\": {";
    for (i, m) in METHODS.iter().enumerate() {
        if i > 0 {
            out += ", ";
        }
        out += &format!("\"{}\": {}", m, fmt_arr(&s.aupr_by_budget[i]));
    }
    out += &format!(
        "}}, \"multiset_proxy_mean_auroc\": {}, \"adaptive\": {{\"cap\": 16, \
         \"mean_rollouts_used\": {}, \"saving_frac\": {}, \"auroc\": {}, \
         \"auroc_fixed16\": {}, \"aupr\": {}, \"aupr_fixed16\": {}}}}}",
        fmt_f64(s.multiset_mean_auroc),
        fmt_f64(s.adaptive_mean_rollouts),
        fmt_f64(s.adaptive_saving),
        fmt_f64(s.adaptive_auroc),
        fmt_f64(s.adaptive_auroc_fixed),
        fmt_f64(s.adaptive_aupr),
        fmt_f64(s.adaptive_aupr_fixed),
    );
    out
}

fn check(cond: bool, msg: &str, failures: &mut usize) {
    if cond {
        println!("  ok: {}", msg);
    } else {
        println!("  FAIL: {}", msg);
        *failures += 1;
    }
}

fn cmd_verify() -> i32 {
    let mut failures = 0usize;
    println!("TURF verify: unit checks");
    check(outcome_dispersion(&["a", "a", "a"]) == 0.0, "dispersion identical = 0", &mut failures);
    check(
        (outcome_dispersion(&["a", "b", "c", "d"]) - 0.75).abs() < 1e-12,
        "dispersion all-distinct = 0.75",
        &mut failures,
    );
    check(outcome_dispersion::<&str>(&[]) == 0.0, "dispersion empty = 0", &mut failures);
    check(
        (entropy_dispersion(&["a", "b"]) - 1.0).abs() < 1e-12,
        "entropy dispersion binary = 1",
        &mut failures,
    );
    check(
        response_disagreement(&["same words here".to_string(), "same words here".to_string()]) == 0.0,
        "disagreement identical = 0",
        &mut failures,
    );
    check(
        response_disagreement(&["a b c".to_string(), "d e f".to_string()]) == 1.0,
        "disagreement disjoint = 1",
        &mut failures,
    );
    check(
        (turf_score(&["a".to_string(), "b".to_string()], &["x y".to_string(), "p q".to_string()], 0.5) - 0.75).abs() < 1e-12,
        "turf fusion 0.5/0.5 = 0.75",
        &mut failures,
    );
    check(
        (auroc(&[0.1, 0.2, 0.9, 0.8], &[0, 0, 1, 1]).unwrap() - 1.0).abs() < 1e-12,
        "auroc perfect = 1",
        &mut failures,
    );
    check(
        (aupr(&[0.9, 0.8, 0.7, 0.1], &[1, 0, 1, 0]).unwrap() - (0.5 + 0.5 * 2.0 / 3.0)).abs() < 1e-12,
        "aupr known value",
        &mut failures,
    );
    check(
        beta_posterior_prob(15.0, 1.0, 0.8, true) > 0.95,
        "beta posterior concentrated",
        &mut failures,
    );
    check(adaptive_should_stop(&[true; 8], 3, 0.90, 0.75), "adaptive stops on 8 agreements", &mut failures);
    check(!adaptive_should_stop(&[true; 5], 3, 0.90, 0.75), "adaptive does not stop on 5 agreements", &mut failures);
    check(
        !adaptive_should_stop(&[false, false, false, false, false], 3, 0.90, 0.75),
        "adaptive never stops on disagreement",
        &mut failures,
    );

    println!("TURF verify: benchmark (seed 20261204, 2000 tasks, cap 16)");
    let s = run_benchmark(20261204, 2000, 16);
    println!(
        "  tasks={} failed={} ({:.1}%)",
        s.n_tasks,
        s.n_failed,
        100.0 * s.n_failed as f64 / s.n_tasks as f64
    );
    for (bi, &k) in BUDGETS.iter().enumerate() {
        println!(
            "  K={:2}: {}",
            k,
            METHODS
                .iter()
                .enumerate()
                .map(|(mi, m)| format!(
                    "{} AUROC {:.3} AUPR {:.3}",
                    m, s.auroc_by_budget[mi][bi], s.aupr_by_budget[mi][bi]
                ))
                .collect::<Vec<_>>()
                .join("  ")
        );
    }
    println!(
        "  mean AUROC: turf {:.3} sc {:.3} dispersion {:.3} disagreement {:.3}",
        s.mean_auroc[0], s.mean_auroc[1], s.mean_auroc[2], s.mean_auroc[3]
    );
    println!(
        "  mean AUPR:  turf {:.3} sc {:.3} dispersion {:.3} disagreement {:.3}",
        s.mean_aupr[0], s.mean_aupr[1], s.mean_aupr[2], s.mean_aupr[3]
    );
    println!(
        "  multiset-proxy mean AUROC {:.3}",
        s.multiset_mean_auroc
    );
    println!(
        "  adaptive: mean rollouts {:.2}/16 (saving {:.1}%), AUROC {:.3} vs fixed-16 {:.3} (delta {:+.3}), AUPR {:.3} vs {:.3}",
        s.adaptive_mean_rollouts,
        100.0 * s.adaptive_saving,
        s.adaptive_auroc,
        s.adaptive_auroc_fixed,
        s.adaptive_auroc - s.adaptive_auroc_fixed,
        s.adaptive_aupr,
        s.adaptive_aupr_fixed,
    );
    // core claim: fusion beats every single-signal baseline on both metrics
    check(s.mean_auroc[0] > s.mean_auroc[2], "fusion AUROC > dispersion-only", &mut failures);
    check(s.mean_auroc[0] > s.mean_auroc[3], "fusion AUROC > disagreement-only", &mut failures);
    check(s.mean_auroc[0] > s.mean_auroc[1], "fusion AUROC > SC", &mut failures);
    check(s.mean_aupr[0] > s.mean_aupr[2], "fusion AUPR > dispersion-only", &mut failures);
    check(s.mean_aupr[0] > s.mean_aupr[3], "fusion AUPR > disagreement-only", &mut failures);
    check(s.mean_aupr[0] > s.mean_aupr[1], "fusion AUPR > SC", &mut failures);
    check(
        s.multiset_mean_auroc > s.mean_auroc[2],
        "multiset-proxy fusion AUROC > dispersion-only",
        &mut failures,
    );
    check(
        s.multiset_mean_auroc > s.mean_auroc[3],
        "multiset-proxy fusion AUROC > disagreement-only",
        &mut failures,
    );
    check(s.adaptive_saving >= 0.15, "adaptive saves >= 15% rollouts", &mut failures);
    check(
        s.adaptive_auroc >= s.adaptive_auroc_fixed - 0.02,
        "adaptive AUROC cost <= 2pp",
        &mut failures,
    );
    println!("RESULTS_JSON {}", bench_json(&s));
    if failures == 0 {
        println!("ALL CHECKS PASSED");
        0
    } else {
        println!("{} CHECK(S) FAILED", failures);
        1
    }
}

fn cmd_soak() -> i32 {
    // Scale the Python test does not reach: 200k tasks at K=12 + 100k
    // adaptive runs, timed.
    use std::time::Instant;
    let t0 = Instant::now();
    let s = run_benchmark(20261204, 200_000, 16);
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "SOAK_JSON {{\"n_tasks\": {}, \"seconds\": {}, \"mean_auroc_turf\": {}, \
         \"mean_auroc_dispersion\": {}, \"mean_auroc_disagreement\": {}, \
         \"adaptive_mean_rollouts\": {}, \"adaptive_saving\": {}, \
         \"adaptive_auroc\": {}, \"adaptive_auroc_fixed16\": {}}}",
        s.n_tasks,
        fmt_f64(dt),
        fmt_f64(s.mean_auroc[0]),
        fmt_f64(s.mean_auroc[2]),
        fmt_f64(s.mean_auroc[3]),
        fmt_f64(s.adaptive_mean_rollouts),
        fmt_f64(s.adaptive_saving),
        fmt_f64(s.adaptive_auroc),
        fmt_f64(s.adaptive_auroc_fixed),
    );
    // the ordering must hold at soak scale too
    if s.mean_auroc[0] > s.mean_auroc[2] && s.mean_auroc[0] > s.mean_auroc[3] {
        println!("SOAK ORDERING HOLDS (fusion > each single signal)");
        0
    } else {
        println!("SOAK ORDERING FAILED");
        1
    }
}

fn cmd_parity(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("parity needs a subcommand");
        return 2;
    }
    match args[0].as_str() {
        "rng" => {
            let seed: u64 = args[1].parse().unwrap();
            let n: usize = args[2].parse().unwrap();
            let mut rng = Rng::new(seed);
            let mut us = Vec::new();
            let mut ints = Vec::new();
            for _ in 0..n {
                us.push(rng.uniform());
                ints.push(rng.choice_idx(7));
            }
            // regenerate normals on a fresh stream for exact comparison
            let mut rng2 = Rng::new(seed);
            let mut normals = Vec::new();
            for _ in 0..n {
                normals.push(rng2.normal(0.0, 1.0));
            }
            println!(
                "{{\"uniforms\": {}, \"choice_idx_7\": {:?}, \"normals\": {}}}",
                fmt_arr(&us),
                ints,
                fmt_arr(&normals)
            );
            0
        }
        "signals" => {
            // random outcome/response lists; emit exact scores
            let seed: u64 = args[1].parse().unwrap();
            let n: usize = args[2].parse().unwrap();
            let mut rng = Rng::new(seed);
            let outcomes_pool = ["ok:commit", "ok:commit+retry", "err:timeout", "err:denied"];
            let responses_pool = [
                "task completed successfully database updated",
                "error timeout while updating database retry",
                "failed partial write rolled back changes",
                "task completed successfully database updated rows affected",
            ];
            let mut rows = Vec::new();
            for _ in 0..n {
                let k = 2 + rng.choice_idx(11);
                let outcomes: Vec<String> = (0..k)
                    .map(|_| outcomes_pool[rng.choice_idx(outcomes_pool.len())].to_string())
                    .collect();
                let responses: Vec<String> = (0..k)
                    .map(|_| responses_pool[rng.choice_idx(responses_pool.len())].to_string())
                    .collect();
                rows.push(format!(
                    "{{\"dispersion\": {}, \"entropy_dispersion\": {}, \
                     \"disagreement\": {}, \"disagreement_multiset\": {}, \
                     \"turf\": {}, \"sc\": {}}}",
                    fmt_f64(outcome_dispersion(&outcomes)),
                    fmt_f64(entropy_dispersion(&outcomes)),
                    fmt_f64(response_disagreement(&responses)),
                    fmt_f64(response_disagreement_multiset(&responses)),
                    fmt_f64(turf_score(&outcomes, &responses, 0.5)),
                    fmt_f64(self_consistency_risk(&responses)),
                ));
            }
            println!("[{}]", rows.join(", "));
            0
        }
        "beta" => {
            let alpha: f64 = args[1].parse().unwrap();
            let beta: f64 = args[2].parse().unwrap();
            let thr: f64 = args[3].parse().unwrap();
            println!(
                "{{\"p_above\": {}, \"p_below\": {}}}",
                fmt_f64(beta_posterior_prob(alpha, beta, thr, true)),
                fmt_f64(beta_posterior_prob(alpha, beta, thr, false)),
            );
            0
        }
        "benchmark" => {
            let seed: u64 = args[1].parse().unwrap();
            let n: usize = args[2].parse().unwrap();
            let k: usize = args[3].parse().unwrap();
            let tasks = gen_benchmark(seed, n, 16);
            let labels: Vec<u8> = tasks.iter().map(|t| t.label).collect();
            let mut parts = Vec::new();
            for m in METHODS {
                let scores: Vec<f64> =
                    tasks.iter().map(|t| score_task(&t.rollouts[..k], m)).collect();
                parts.push(format!(
                    "\"{}\": {{\"auroc\": {}, \"aupr\": {}}}",
                    m,
                    fmt_f64(auroc(&scores, &labels).unwrap()),
                    fmt_f64(aupr(&scores, &labels).unwrap()),
                ));
            }
            let n_failed = labels.iter().filter(|&&y| y == 1).count();
            println!(
                "{{\"n_tasks\": {}, \"n_failed\": {}, {}}}",
                n,
                n_failed,
                parts.join(", ")
            );
            0
        }
        "adaptive" => {
            let seed: u64 = args[1].parse().unwrap();
            let n: usize = args[2].parse().unwrap();
            let cap: usize = args[3].parse().unwrap();
            let tasks = gen_benchmark(seed, n, cap);
            let labels: Vec<u8> = tasks.iter().map(|t| t.label).collect();
            let used: Vec<usize> =
                tasks.iter().map(|t| adaptive_rollouts_used(t, cap)).collect();
            let mean_used = used.iter().sum::<usize>() as f64 / used.len() as f64;
            let adapt_scores: Vec<f64> = tasks
                .iter()
                .zip(used.iter())
                .map(|(t, &nn)| score_task(&t.rollouts[..nn], "turf"))
                .collect();
            let fixed_scores: Vec<f64> = tasks
                .iter()
                .map(|t| score_task(&t.rollouts[..cap], "turf"))
                .collect();
            println!(
                "{{\"mean_rollouts_used\": {}, \"saving_frac\": {}, \
                 \"auroc\": {}, \"auroc_fixed\": {}, \"aupr\": {}, \"aupr_fixed\": {}, \
                 \"used\": {:?}}}",
                fmt_f64(mean_used),
                fmt_f64(1.0 - mean_used / cap as f64),
                fmt_f64(auroc(&adapt_scores, &labels).unwrap()),
                fmt_f64(auroc(&fixed_scores, &labels).unwrap()),
                fmt_f64(aupr(&adapt_scores, &labels).unwrap()),
                fmt_f64(aupr(&fixed_scores, &labels).unwrap()),
                used,
            );
            0
        }
        _ => {
            eprintln!("unknown parity subcommand {}", args[0]);
            2
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = if args.is_empty() {
        eprintln!("usage: turf <verify|soak|parity ...>");
        2
    } else {
        match args[0].as_str() {
            "verify" => cmd_verify(),
            "soak" => cmd_soak(),
            "parity" => cmd_parity(&args[1..]),
            _ => {
                eprintln!("unknown command {}", args[0]);
                2
            }
        }
    };
    exit(code);
}
