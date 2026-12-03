//! `copula` CLI: live-test verification (mirrors the Python CPU
//! test's experiments and assertions) plus machine-readable parity
//! subcommands for `tests/parity_sweep.py` and a soak.
//!
//! ```bash
//! copula verify
//! copula parity rng <seed> <n>
//! copula parity run <seed> <policy> [dag] [plan...]
//! copula parity ab <seed> <policy>
//! copula parity replicates <seed> <policy> <n_rep>
//! copula parity experiment <dist|ab|replicates|savings|nonmodel> <seed0> <n>
//! copula soak
//! ```

use std::process::exit;
use copula_rs::*;

fn fmt_f64(v: f64) -> String {
    // Shortest round-trip representation, like Python repr().
    format!("{}", v)
}

fn fmt_opt(v: &Option<f64>) -> String {
    match v {
        Some(x) => fmt_f64(*x),
        None => "null".to_string(),
    }
}

fn fmt_arr(a: &[f64]) -> String {
    let parts: Vec<String> = a.iter().map(|v| fmt_f64(*v)).collect();
    format!("[{}]", parts.join(", "))
}

fn fmt_opt_arr(a: &[Option<f64>]) -> String {
    let parts: Vec<String> = a.iter().map(fmt_opt).collect();
    format!("[{}]", parts.join(", "))
}

fn dist_json(m: &DistMetrics) -> String {
    format!(
        "{{\"n_runs\": {}, \"ks\": {}, \"mean_shared\": {}, \"mean_indep\": {}, \
         \"var_shared\": {}, \"var_indep\": {}, \"var_ratio\": {}, \
         \"shared_runs_identical\": {}, \"second_run_cost_tokens\": {}, \
         \"second_run_hits\": {}}}",
        m.n_runs, fmt_f64(m.ks), fmt_f64(m.mean_shared), fmt_f64(m.mean_indep),
        fmt_f64(m.var_shared), fmt_f64(m.var_indep), fmt_f64(m.var_ratio),
        m.shared_runs_identical, m.second_run_cost_tokens, m.second_run_hits
    )
}

fn ab_json(m: &AbMetrics) -> String {
    format!(
        "{{\"n_pairs\": {}, \"true_delta\": {}, \"mean_diff_shared\": {}, \
         \"mean_diff_indep\": {}, \"var_diff_shared\": {}, \
         \"var_diff_indep\": {}, \"var_ratio\": {}, \
         \"analytic_var_ratio\": {}, \"pair_cost_ratio\": {}, \
         \"pairs_needed_ratio\": {}, \"matched_precision_cost_ratio\": {}}}",
        m.n_pairs, fmt_f64(m.true_delta), fmt_f64(m.mean_diff_shared),
        fmt_f64(m.mean_diff_indep), fmt_f64(m.var_diff_shared),
        fmt_f64(m.var_diff_indep), fmt_f64(m.var_ratio),
        fmt_f64(m.analytic_var_ratio), fmt_f64(m.pair_cost_ratio),
        fmt_f64(m.pairs_needed_ratio), fmt_f64(m.matched_precision_cost_ratio)
    )
}

fn rep_json(m: &RepMetrics) -> String {
    format!(
        "{{\"n_sets\": {}, \"n_reps\": {}, \"var_mean_numbered\": {}, \
         \"var_mean_shared\": {}, \"var_mean_replicate\": {}, \
         \"var_mean_independent\": {}, \"ratio_numbered\": {}, \
         \"ratio_shared\": {}, \"ratio_replicate\": {}, \
         \"frac_sets_all_identical_numbered\": {}, \
         \"frac_sets_all_identical_shared\": {}, \
         \"frac_sets_all_identical_replicate\": {}, \
         \"frac_sets_all_identical_independent\": {}, \
         \"analytic_ratio_numbered\": {}, \"analytic_ratio_shared\": {}}}",
        m.n_sets, m.n_reps, fmt_f64(m.var_mean_numbered),
        fmt_f64(m.var_mean_shared), fmt_f64(m.var_mean_replicate),
        fmt_f64(m.var_mean_independent), fmt_f64(m.ratio_numbered),
        fmt_f64(m.ratio_shared), fmt_f64(m.ratio_replicate),
        fmt_f64(m.frac_sets_all_identical_numbered),
        fmt_f64(m.frac_sets_all_identical_shared),
        fmt_f64(m.frac_sets_all_identical_replicate),
        fmt_f64(m.frac_sets_all_identical_independent),
        fmt_f64(m.analytic_ratio_numbered), fmt_f64(m.analytic_ratio_shared)
    )
}

fn savings_json(m: &SavingsMetrics) -> String {
    let one = |s: &EditSavings| -> String {
        format!(
            "{{\"full_tokens\": {}, \"edit_tokens\": {}, \"token_ratio\": {}, \
             \"full_cpu\": {}, \"edit_cpu\": {}, \"cpu_ratio\": {}, \
             \"speedup\": {}, \"executed_edit\": [{}]}}",
            s.full_tokens, s.edit_tokens, fmt_f64(s.token_ratio),
            s.full_cpu, s.edit_cpu, fmt_f64(s.cpu_ratio),
            fmt_f64(s.speedup),
            s.executed_edit.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")
        )
    };
    format!("{{\"pipeline\": {}, \"repair\": {}}}", one(&m.pipeline), one(&m.repair))
}

fn nonmodel_json(m: &NonmodelMetrics) -> String {
    let one = |p: &NonmodelPolicy| -> String {
        format!(
            "{{\"run1_tokens\": {}, \"run2_tokens\": {}, \
             \"run2_cost_ratio\": {}, \"a_identical\": {}, \
             \"b_identical\": {}}}",
            p.run1_tokens, p.run2_tokens, fmt_f64(p.run2_cost_ratio),
            p.a_identical, p.b_identical
        )
    };
    format!("{{\"numbered\": {}, \"shared\": {}}}", one(&m.numbered), one(&m.shared))
}

fn check(cond: bool, msg: &str, failures: &mut Vec<String>) {
    if !cond {
        failures.push(msg.to_string());
    }
}

fn verify() -> i32 {
    let mut failures: Vec<String> = Vec::new();

    let dist = experiment_distribution(N_DIST, CANONICAL_SEED);
    check(dist.ks < 0.05, &format!("KS={} expected < 0.05", dist.ks), &mut failures);
    check((dist.mean_shared - dist.mean_indep).abs() < 0.15,
          &format!("mean gap={} expected < 0.15", (dist.mean_shared - dist.mean_indep).abs()), &mut failures);
    check(0.90 < dist.var_ratio && dist.var_ratio < 1.10,
          &format!("var_ratio={} expected ~1.0", dist.var_ratio), &mut failures);
    check(dist.shared_runs_identical, "two runs sharing one store should be identical", &mut failures);
    check(dist.second_run_cost_tokens == 0 && dist.second_run_hits == 4,
          "second shared run should cost 0 tokens with 4 hits", &mut failures);

    let ab = experiment_ab(N_AB_PAIRS, CANONICAL_SEED);
    check(0.48 < ab.var_ratio && ab.var_ratio < 0.66,
          &format!("A/B var_ratio={} expected ~0.57 (paper 0.51-0.59)", ab.var_ratio), &mut failures);
    check((ab.mean_diff_shared - AB_DELTA).abs() < 0.15,
          &format!("shared mean diff={} expected ~0.5", ab.mean_diff_shared), &mut failures);
    check((ab.mean_diff_indep - AB_DELTA).abs() < 0.15,
          &format!("independent mean diff={} expected ~0.5", ab.mean_diff_indep), &mut failures);
    check(ab.pair_cost_ratio == 0.625,
          "shared pair should cost 5/8 of an independent pair", &mut failures);
    check(0.28 < ab.matched_precision_cost_ratio && ab.matched_precision_cost_ratio < 0.45,
          &format!("matched-precision cost ratio={}", ab.matched_precision_cost_ratio), &mut failures);

    let rep = experiment_replicates(N_REP_SETS, N_REPS, CANONICAL_SEED);
    check(5.5 < rep.ratio_numbered && rep.ratio_numbered < 8.5,
          &format!("numbered replicate ratio={} expected ~7.0", rep.ratio_numbered), &mut failures);
    check(6.5 < rep.ratio_shared && rep.ratio_shared < 9.5,
          &format!("shared replicate ratio={} expected ~8.0", rep.ratio_shared), &mut failures);
    check(0.85 < rep.ratio_replicate && rep.ratio_replicate < 1.20,
          &format!("replicate ratio={} expected ~1.0", rep.ratio_replicate), &mut failures);
    check(rep.frac_sets_all_identical_shared == 1.0,
          "all shared replicate sets should be identical", &mut failures);
    check(rep.frac_sets_all_identical_replicate == 0.0,
          "no replicate-purpose set should be identical", &mut failures);
    check(rep.frac_sets_all_identical_independent == 0.0,
          "no independent set should be identical", &mut failures);

    let sav = experiment_savings(CANONICAL_SEED);
    check(0.39 < sav.pipeline.token_ratio && sav.pipeline.token_ratio < 0.49,
          &format!("pipeline token ratio={} expected in paper band 0.39-0.49", sav.pipeline.token_ratio), &mut failures);
    check(sav.pipeline.executed_edit == vec![5, 6, 7, 8],
          "pipeline edit should re-execute nodes 5-8", &mut failures);
    check(2.0 < sav.pipeline.speedup && sav.pipeline.speedup < 2.5,
          &format!("pipeline speedup={} expected ~2.25x", sav.pipeline.speedup), &mut failures);
    check(0.25 < sav.repair.token_ratio && sav.repair.token_ratio < 0.45,
          &format!("repair token ratio={} expected ~0.35", sav.repair.token_ratio), &mut failures);
    check(0.30 < sav.repair.cpu_ratio && sav.repair.cpu_ratio < 0.50,
          &format!("repair cpu ratio={} expected ~0.40", sav.repair.cpu_ratio), &mut failures);
    check(sav.repair.executed_edit == vec![3, 5],
          "repair edit should re-execute nodes 3,5", &mut failures);

    let nm = experiment_nonmodel(CANONICAL_SEED);
    check(nm.numbered.run2_cost_ratio == 1.0,
          "numbered second run should cost the full run (ratio 1.0)", &mut failures);
    check(!nm.numbered.a_identical, "numbered non-model node should be re-drawn", &mut failures);
    check(!nm.numbered.b_identical, "numbered downstream model call should re-execute", &mut failures);
    check(nm.shared.run2_cost_ratio == 0.0, "shared second run should cost 0.0", &mut failures);
    check(nm.shared.a_identical && nm.shared.b_identical,
          "shared non-model and downstream nodes should be identical", &mut failures);

    println!(
        "RESULTS_JSON {{\"distribution\": {}, \"ab\": {}, \"replicates\": {}, \"savings\": {}, \"nonmodel\": {}}}",
        dist_json(&dist), ab_json(&ab), rep_json(&rep), savings_json(&sav), nonmodel_json(&nm)
    );
    println!(
        "  A distribution: KS={:.4} mean {:.4} vs {:.4} var ratio {:.4}; shared runs identical, 2nd run 0 tokens",
        dist.ks, dist.mean_shared, dist.mean_indep, dist.var_ratio
    );
    println!(
        "  B A/B: Var(D) ratio {:.4} (analytic {:.4}, paper 0.51-0.59); mean diff {:.4} vs {:.4} (true {:.1}); pair cost {:.3}; matched-precision cost {:.4}",
        ab.var_ratio, ab.analytic_var_ratio, ab.mean_diff_shared, ab.mean_diff_indep,
        ab.true_delta, ab.pair_cost_ratio, ab.matched_precision_cost_ratio
    );
    println!(
        "  C replicates (R={}): Var(mean) ratio numbered {:.2} (analytic {:.1}), shared {:.2} (analytic {:.1}), replicate {:.2}; identical sets shared {:.1} replicate {:.1}",
        rep.n_reps, rep.ratio_numbered, rep.analytic_ratio_numbered, rep.ratio_shared,
        rep.analytic_ratio_shared, rep.ratio_replicate,
        rep.frac_sets_all_identical_shared, rep.frac_sets_all_identical_replicate
    );
    println!(
        "  D savings: pipeline token ratio {:.4} (paper 0.39-0.49), speedup {:.2}x (paper 2.8x); repair tokens {:.2} CPU {:.2} (paper 0.34 / 0.39)",
        sav.pipeline.token_ratio, sav.pipeline.speedup, sav.repair.token_ratio, sav.repair.cpu_ratio
    );
    println!(
        "  E non-model: numbered 2nd-run cost ratio {:.1}, shared {:.1}",
        nm.numbered.run2_cost_ratio, nm.shared.run2_cost_ratio
    );
    if failures.is_empty() {
        println!("ALL CHECKS PASSED");
        0
    } else {
        for f in &failures {
            println!("FAIL: {}", f);
        }
        1
    }
}

fn soak() {
    // 40x the Python test's A/B scale, 20x its replicate scale.
    let ab = experiment_ab(200_000, CANONICAL_SEED);
    let rep = experiment_replicates(100_000, N_REPS, CANONICAL_SEED);
    println!(
        "SOAK_JSON {{\"ab_200k\": {}, \"replicates_100k\": {}}}",
        ab_json(&ab),
        rep_json(&rep)
    );
    println!(
        "  soak A/B (200k pairs): Var(D) ratio {:.4} (analytic {:.4}); matched-precision cost {:.4}",
        ab.var_ratio, ab.analytic_var_ratio, ab.matched_precision_cost_ratio
    );
    println!(
        "  soak replicates (100k sets): numbered {:.2}, shared {:.2}, replicate {:.2}",
        rep.ratio_numbered, rep.ratio_shared, rep.ratio_replicate
    );
}

fn parity_rng(seed: u64, n: usize) {
    let mut rng = SplitMix64::new(seed);
    let mut ints = Vec::new();
    for _ in 0..n {
        ints.push(rng.next_u64());
    }
    let mut rng = SplitMix64::new(seed);
    let mut unis = Vec::new();
    for _ in 0..n {
        unis.push(fmt_f64(rng.uniform()));
    }
    let mut rng = SplitMix64::new(seed);
    let mut norms = Vec::new();
    for _ in 0..n {
        norms.push(fmt_f64(rng.normal01()));
    }
    println!("{{\"u64\": [{}], \"uniform\": [{}], \"normal\": [{}]}}",
             ints.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", "),
             unis.join(", "), norms.join(", "));
}

fn parse_policy(s: &str) -> Option<Policy> {
    match s {
        "independent" => Some(Policy::Independent),
        "numbered" => Some(Policy::Numbered),
        "shared" => Some(Policy::Shared),
        "replicate" => Some(Policy::Replicate),
        _ => None,
    }
}

fn parse_dag(s: &str) -> Dag {
    match s {
        "ab" => ab_dag(),
        "pipeline" => pipeline_dag(),
        "repair" => repair_dag(),
        "nonmodel" => nonmodel_dag(),
        _ => panic!("unknown dag: {}", s),
    }
}

fn run_json(r: &RunResult) -> String {
    format!(
        "{{\"values\": {}, \"call_values\": {}, \"output\": {}, \
         \"cost_tokens\": {}, \"cost_cpu\": {}, \
         \"executed\": [{}], \"hits\": {}}}",
        fmt_opt_arr(&r.values), fmt_arr(&r.call_values), fmt_f64(r.output),
        r.cost_tokens, r.cost_cpu,
        r.executed.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(", "),
        r.hits
    )
}

fn parity_run(seed: u64, policy: Policy, dag_name: &str, plan: Option<Vec<usize>>) {
    let dag = parse_dag(dag_name);
    let mut store = Store::new(seed);
    let r = run_dag(&dag, policy, Some(&mut store), seed, &[], &[], plan.as_deref());
    println!("{}", run_json(&r));
}

fn parity_ab(seed: u64, policy: Policy) {
    let dag = ab_dag();
    let (base, edit) = run_ab_pair(&dag, seed, &[AB_CHANGED], AB_DELTA, policy);
    println!(
        "{{\"base\": {}, \"edit\": {}, \"difference\": {}}}",
        run_json(&base), run_json(&edit), fmt_f64(edit.output - base.output)
    );
}

fn parity_replicates(seed: u64, policy: Policy, n_rep: usize) {
    let dag = ab_dag();
    let outs = run_replicate_set(&dag, seed, policy, n_rep);
    println!("{{\"outputs\": {}, \"mean\": {}}}", fmt_arr(&outs), fmt_f64(mean(&outs)));
}

fn parity_experiment(which: &str, seed0: u64, n: usize) {
    match which {
        "dist" => println!("{}", dist_json(&experiment_distribution(n, seed0))),
        "ab" => println!("{}", ab_json(&experiment_ab(n, seed0))),
        "replicates" => println!("{}", rep_json(&experiment_replicates(n, N_REPS, seed0))),
        "savings" => println!("{}", savings_json(&experiment_savings(seed0))),
        "nonmodel" => println!("{}", nonmodel_json(&experiment_nonmodel(seed0))),
        _ => {
            eprintln!("unknown experiment: {}", which);
            exit(2);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: copula verify | copula soak | copula parity rng|run|ab|replicates|experiment ...");
        exit(2);
    }
    match args[1].as_str() {
        "verify" => exit(verify()),
        "soak" => soak(),
        "parity" => {
            if args.len() < 3 {
                eprintln!("usage: copula parity rng|run|ab|replicates|experiment ...");
                exit(2);
            }
            match args[2].as_str() {
                "rng" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    let n: usize = args[4].parse().expect("n");
                    parity_rng(seed, n);
                }
                "run" => {
                    // copula parity run <seed> <policy> [dag] [plan idx...]
                    let seed: u64 = args[3].parse().expect("seed");
                    let policy = parse_policy(&args[4]).expect("policy");
                    let dag_name = args.get(5).map(|s| s.as_str()).unwrap_or("ab");
                    let plan: Option<Vec<usize>> = if args.len() > 6 {
                        Some(args[6..].iter().map(|s| s.parse().expect("plan idx")).collect())
                    } else {
                        None
                    };
                    parity_run(seed, policy, dag_name, plan);
                }
                "ab" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    let policy = parse_policy(&args[4]).expect("policy");
                    parity_ab(seed, policy);
                }
                "replicates" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    let policy = parse_policy(&args[4]).expect("policy");
                    let n_rep: usize = args[5].parse().expect("n_rep");
                    parity_replicates(seed, policy, n_rep);
                }
                "experiment" => {
                    let which = args[3].as_str();
                    let seed0: u64 = args[4].parse().expect("seed0");
                    let n: usize = args[5].parse().expect("n");
                    parity_experiment(which, seed0, n);
                }
                _ => {
                    eprintln!("unknown parity subcommand: {}", args[2]);
                    exit(2);
                }
            }
        }
        _ => {
            eprintln!("unknown command: {}", args[1]);
            exit(2);
        }
    }
}
