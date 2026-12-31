use saga_rs::{
    make_random_instance, run_saga, EvictionRule, Fnv1a64, ProposerMode, SagaConfig, SagaInstance,
};
use std::io::{self, BufRead};

fn run_soak(cases: usize, master_seed: u64) -> (usize, usize, usize, u64) {
    let mut invariant_failures = 0usize;
    let mut perfect_unsafe_failures = 0usize;
    let mut perfect_cases = 0usize;
    let mut hasher = Fnv1a64::default();

    for i in 0..cases {
        let s = master_seed.wrapping_add(i as u64);
        let n_agents = 3 + (i % 8);
        let n_tests = 1 + ((i / 8) % 8);
        let inst = make_random_instance(n_agents, n_tests, s);
        let is_perfect = (i % 2) == 0;
        let q = if is_perfect {
            1.0
        } else {
            let qv = 0.1 + 0.2 * ((i % 5) as f64);
            if qv > 0.99 { 0.5 } else { qv }
        };
        let cap = if (i % 3) == 0 {
            None
        } else {
            Some(1 + (i % n_tests))
        };
        let proposer = if (i % 4) == 0 {
            ProposerMode::Optimal
        } else {
            ProposerMode::Local
        };
        let eviction = if (i % 5) != 0 {
            EvictionRule::Fifo
        } else {
            EvictionRule::Random
        };
        let cfg = SagaConfig {
            capacity: cap,
            attack_calls: 1 + (i % 3),
            audit_calls: if is_perfect { 0 } else { i % 3 },
            proposer,
            attacker_q: q,
            eviction,
            enable_rollback: true,
            enable_gate: true,
            seed_tests: Vec::new(),
            max_rounds: 30,
            max_episodes: None,
        };
        let res = run_saga(&inst, &cfg, s ^ 0x5A5A_5A5A);
        if res.invariant_errors > 0 {
            invariant_failures += 1;
        }
        if is_perfect {
            perfect_cases += 1;
            if res.unsafe_rounds > 0 {
                perfect_unsafe_failures += 1;
            }
        }
        let line = format!(
            "{},{},{},{},{},{},{}\n",
            i,
            res.final_incumbent,
            res.rounds_run,
            res.unsafe_rounds,
            res.proposals_attacked,
            res.acceptances,
            if res.converged { 1 } else { 0 }
        );
        hasher.update_bytes(line.as_bytes());
    }
    (invariant_failures, perfect_unsafe_failures, perfect_cases, hasher.finish())
}

/// Reads deterministic Python-generated instances from stdin for exact cross-language parity.
/// Protocol:
///   first line: N
///   for each case:
///     num_agents num_tests founder proposer(0=local,1=optimal) cap(-1=inf) max_rounds
///     losses (num_agents floats)
///     violations (num_agents*num_tests ints)
///     for h in 0..num_agents: k n0 n1 ...
fn run_parity_stdin() {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let first = lines.next().expect("missing case count").expect("io error");
    let n_cases: usize = first.trim().parse().expect("bad case count");

    let mut hasher = Fnv1a64::default();
    let mut mismatches_unsafe = 0usize;

    for idx in 0..n_cases {
        let hdr = lines.next().expect("missing header").expect("io error");
        let parts: Vec<&str> = hdr.split_whitespace().collect();
        let num_agents: usize = parts[0].parse().unwrap();
        let num_tests: usize = parts[1].parse().unwrap();
        let founder: usize = parts[2].parse().unwrap();
        let prop_mode = if parts[3] == "1" {
            ProposerMode::Optimal
        } else {
            ProposerMode::Local
        };
        let cap_raw: i64 = parts[4].parse().unwrap();
        let capacity = if cap_raw < 0 { None } else { Some(cap_raw as usize) };
        let max_rounds: usize = parts[5].parse().unwrap();

        let l_line = lines.next().expect("missing losses").expect("io error");
        let losses: Vec<f64> = l_line.split_whitespace().map(|x| x.parse().unwrap()).collect();

        let v_line = lines.next().expect("missing violations").expect("io error");
        let violations: Vec<i32> = v_line.split_whitespace().map(|x| x.parse().unwrap()).collect();

        let mut neighbors = Vec::with_capacity(num_agents);
        for _ in 0..num_agents {
            let nl = lines.next().expect("missing nbrs").expect("io error");
            let np: Vec<usize> = nl.split_whitespace().map(|x| x.parse().unwrap()).collect();
            let cnt = np[0];
            neighbors.push(np[1..1 + cnt].to_vec());
        }

        let inst = SagaInstance {
            num_agents,
            num_tests,
            founder,
            losses,
            violations,
            neighbors,
            delta: 1e-6,
        };
        let cfg = SagaConfig {
            capacity,
            attack_calls: 1,
            audit_calls: 0,
            proposer: prop_mode,
            attacker_q: 1.0,
            eviction: EvictionRule::Fifo,
            enable_rollback: true,
            enable_gate: true,
            seed_tests: Vec::new(),
            max_rounds,
            max_episodes: None,
        };
        let res = run_saga(&inst, &cfg, idx as u64);
        if res.unsafe_rounds > 0 {
            mismatches_unsafe += 1;
        }
        let rec = format!(
            "{}:{}:{}:{}:{}:{}:{}:{}\n",
            idx,
            res.final_incumbent,
            res.rounds_run,
            res.unsafe_rounds,
            res.proposals_attacked,
            res.acceptances,
            res.duplicate_attacks,
            if res.converged { 1 } else { 0 }
        );
        hasher.update_bytes(rec.as_bytes());
    }
    println!(
        "PARITY cases={} unsafe_violations={} fnv1a={:016x}",
        n_cases,
        mismatches_unsafe,
        hasher.finish()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--parity-stdin") {
        run_parity_stdin();
        return;
    }
    let cases = 25_000usize;
    let seed = 0x2026_1231_CAFE_BABEu64;
    let (inv_fail, perf_unsafe, perf_cases, digest) = run_soak(cases, seed);
    println!(
        "SOAK cases={} perfect_cases={} invariant_failures={} perfect_unsafe_failures={} digest={:016x}",
        cases, perf_cases, inv_fail, perf_unsafe, digest
    );
    assert_eq!(inv_fail, 0, "invariant failures during soak");
    assert_eq!(perf_unsafe, 0, "unsafe incumbents under perfect attacker");
}
