//! `tame` CLI: live-test verification (mirrors the Python CPU test's
//! experiments and assertions) plus machine-readable parity
//! subcommands for `tests/parity_sweep.py`.
//!
//! ```bash
//! tame verify
//! tame parity rng <seed> <n>
//! tame parity propose <seed>
//! tame parity loop <seed> <rule> <margin 0|1> <n_held>
//! tame parity experiment <seed0> <n_seeds> <n_held>
//! ```

use std::process::exit;
use tame_rs::*;

fn fmt_f64(v: f64) -> String {
    // Shortest round-trip representation, like Python repr().
    format!("{}", v)
}

fn fmt_arr(a: &[f64; N_CATEGORIES]) -> String {
    let parts: Vec<String> = a.iter().map(|v| fmt_f64(*v)).collect();
    format!("[{}]", parts.join(", "))
}

fn metrics_json(m: &RuleMetrics) -> String {
    format!(
        "{{\"n_runs\": {}, \"loss_any_strict\": {}, \"loss_final_strict\": {}, \
         \"loss_any_guaranteed\": {}, \"loss_final_guaranteed\": {}, \
         \"avg_ever_fell_below_start\": {}, \"final_mean_below_start\": {}, \
         \"mean_worst_avg_dip\": {}, \"mean_deepest_category_shortfall\": {}, \
         \"mean_final_gain\": {}, \"mean_accepted\": {}, \
         \"eval_items_per_run\": {}, \"eval_items_per_accept\": {}}}",
        m.n_runs,
        m.loss_any_strict,
        m.loss_final_strict,
        m.loss_any_guaranteed,
        m.loss_final_guaranteed,
        m.avg_ever_fell_below_start,
        m.final_mean_below_start,
        fmt_f64(m.mean_worst_avg_dip),
        fmt_f64(m.mean_deepest_category_shortfall),
        fmt_f64(m.mean_final_gain),
        fmt_f64(m.mean_accepted),
        m.eval_items_per_run,
        fmt_f64(m.eval_items_per_accept)
    )
}

fn check(cond: bool, msg: &str, failures: &mut Vec<String>) {
    if !cond {
        failures.push(msg.to_string());
    }
}

fn verify() -> i32 {
    let mut failures: Vec<String> = Vec::new();
    let seeds: Vec<u64> = (0..N_SEEDS as u64).collect();
    let main = run_experiment(
        &seeds,
        &[(Rule::None, true), (Rule::Incumbent, true), (Rule::Start, true), (Rule::Record, true)],
        N_HELD,
    );
    let get = |name: &str| -> &RuleMetrics {
        main.iter().find(|(n, _)| n == name).map(|(_, m)| m).unwrap()
    };
    let none = get("none");
    let inc = get("incumbent");
    let start = get("start");
    let record = get("record");

    check((10..=22).contains(&none.loss_any_strict),
          &format!("no-anchor loss_any_strict={} expected ~13/30", none.loss_any_strict), &mut failures);
    check(inc.loss_any_strict >= 8,
          &format!("incumbent loss_any_strict={} expected substantial", inc.loss_any_strict), &mut failures);
    check(start.loss_any_strict <= 3,
          &format!("start loss_any_strict={} expected ~0/30", start.loss_any_strict), &mut failures);
    check(record.loss_any_strict <= 3,
          &format!("record loss_any_strict={} expected ~0/30", record.loss_any_strict), &mut failures);
    check(start.loss_any_guaranteed == 0, "start loss_any_guaranteed != 0", &mut failures);
    check(record.loss_any_guaranteed == 0, "record loss_any_guaranteed != 0", &mut failures);
    check(none.loss_any_guaranteed >= 3,
          &format!("no-anchor loss_any_guaranteed={} expected several", none.loss_any_guaranteed), &mut failures);
    check(none.loss_final_strict <= 5,
          &format!("no-anchor loss_final_strict={} expected ~0", none.loss_final_strict), &mut failures);
    check(start.loss_final_strict == 0 && record.loss_final_strict == 0,
          "start/record final-state losses, expected 0", &mut failures);
    check(start.mean_final_gain > 0.0, "start mean_final_gain <= 0", &mut failures);
    check(record.mean_final_gain > 0.0, "record mean_final_gain <= 0", &mut failures);
    check(record.mean_accepted < start.mean_accepted && start.mean_accepted < none.mean_accepted,
          "accepted ordering record/start/none broken", &mut failures);
    check(start.eval_items_per_accept > none.eval_items_per_accept,
          "start eval/accept should exceed none", &mut failures);
    check(record.eval_items_per_accept > start.eval_items_per_accept,
          "record eval/accept should exceed start", &mut failures);
    check(start.mean_deepest_category_shortfall > none.mean_deepest_category_shortfall,
          "start shortfall should be shallower than none", &mut failures);

    let marg = run_experiment(
        &seeds,
        &[(Rule::None, true), (Rule::None, false), (Rule::Start, false)],
        N_HELD,
    );
    let mget = |name: &str| -> &RuleMetrics {
        marg.iter().find(|(n, _)| n == name).map(|(_, m)| m).unwrap()
    };
    let m_none = mget("none");
    let m_none_nm = mget("none_nomargin");
    check(m_none.mean_worst_avg_dip > m_none_nm.mean_worst_avg_dip,
          "margin should bound the worst average dip", &mut failures);
    check(m_none.avg_ever_fell_below_start < m_none_nm.avg_ever_fell_below_start,
          "margin should cut runs where the average falls below start", &mut failures);
    check(m_none_nm.loss_any_strict > m_none.loss_any_strict,
          "without a margin the loop accepts more harmful updates", &mut failures);

    let small = run_experiment(
        &seeds,
        &[(Rule::None, true), (Rule::Start, true), (Rule::Record, true)],
        8,
    );
    let sget = |name: &str| -> &RuleMetrics {
        small.iter().find(|(n, _)| n == name).map(|(_, m)| m).unwrap()
    };
    let s_none = sget("none");
    let s_start = sget("start");
    check(s_none.loss_any_strict >= 18,
          &format!("small-sample no-anchor loss_any_strict={} expected worse", s_none.loss_any_strict), &mut failures);
    check(s_none.loss_final_strict >= 8,
          &format!("small-sample no-anchor final loss={} expected common", s_none.loss_final_strict), &mut failures);
    check(s_start.mean_accepted < 3.0,
          &format!("small-sample start accepts={} expected the loop stalls", s_start.mean_accepted), &mut failures);

    // Results JSON (hand-rolled; numbers only), grouped like the
    // Python test's results.json: main / margin / small_sample_n8.
    let group = |res: &Vec<(String, RuleMetrics)>| -> String {
        let parts: Vec<String> = res
            .iter()
            .map(|(n, m)| format!("\"{}\": {}", n, metrics_json(m)))
            .collect();
        format!("{{{}}}", parts.join(", "))
    };
    println!(
        "RESULTS_JSON {{\"main\": {}, \"margin\": {}, \"small_sample_n8\": {}}}",
        group(&main),
        group(&marg),
        group(&small)
    );
    for (name, m) in &main {
        println!(
            "  {:<10} loss_any={:2}/{} (guaranteed {}) final={} gain={:+.2} acc={:.2} ev/acc={:.0}",
            name, m.loss_any_strict, m.n_runs, m.loss_any_guaranteed,
            m.loss_final_strict, m.mean_final_gain, m.mean_accepted, m.eval_items_per_accept
        );
    }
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

fn parity_propose(seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let state = [START_LEVEL; N_CATEGORIES];
    let d = propose(&mut rng, &state);
    println!("{{\"delta\": {}}}", fmt_arr(&d));
}

fn parity_loop(seed: u64, rule: Rule, margin: bool, n_held: usize) {
    let r = run_loop(seed, rule, margin, n_held);
    let states: Vec<String> = r.states.iter().map(|s| fmt_arr(s)).collect();
    println!(
        "{{\"accepted\": {}, \"eval_items\": {}, \"final_mean\": {}, \"final_state\": {}, \"states\": [{}]}}",
        r.accepted, r.eval_items, fmt_f64(r.final_mean), fmt_arr(&r.final_state), states.join(", ")
    );
}

fn parity_experiment(seed0: u64, n_seeds: usize, n_held: usize) {
    // run_experiment adds CANONICAL_SEED to each seed, so pass the
    // offsets that reproduce seed0..seed0+n_seeds.
    let seeds: Vec<u64> = (0..n_seeds as u64).map(|i| seed0 - CANONICAL_SEED + i).collect();
    let res = run_experiment(
        &seeds,
        &[(Rule::None, true), (Rule::Incumbent, true), (Rule::Start, true), (Rule::Record, true)],
        n_held,
    );
    let parts: Vec<String> = res.iter().map(|(n, m)| format!("\"{}\": {}", n, metrics_json(m))).collect();
    println!("{{{}}}", parts.join(", "));
}

fn parse_rule(s: &str) -> Option<Rule> {
    match s {
        "none" => Some(Rule::None),
        "incumbent" => Some(Rule::Incumbent),
        "start" => Some(Rule::Start),
        "record" => Some(Rule::Record),
        _ => None,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: tame verify | tame parity rng|propose|loop|experiment ...");
        exit(2);
    }
    match args[1].as_str() {
        "verify" => exit(verify()),
        "parity" => {
            if args.len() < 3 {
                eprintln!("usage: tame parity rng|propose|loop|experiment ...");
                exit(2);
            }
            match args[2].as_str() {
                "rng" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    let n: usize = args[4].parse().expect("n");
                    parity_rng(seed, n);
                }
                "propose" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    parity_propose(seed);
                }
                "loop" => {
                    let seed: u64 = args[3].parse().expect("seed");
                    let rule = parse_rule(&args[4]).expect("rule");
                    let margin: bool = args[5] == "1";
                    let n_held: usize = args[6].parse().expect("n_held");
                    parity_loop(seed, rule, margin, n_held);
                }
                "experiment" => {
                    let seed0: u64 = args[3].parse().expect("seed0");
                    let n: usize = args[4].parse().expect("n");
                    let n_held: usize = args[5].parse().expect("n_held");
                    parity_experiment(seed0, n, n_held);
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
