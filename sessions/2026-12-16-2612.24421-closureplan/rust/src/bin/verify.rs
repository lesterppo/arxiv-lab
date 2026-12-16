//! Live extensive test for the ClosurePlan Rust port (arXiv:2612.24421).
//! Usage: cargo run --release --bin verify -- parity_cases.txt
//! Mirrors the Python experiment's assertions, then: brute-force oracle
//! on small catalogs, a larger-catalog soak, 8-thread identity, and the
//! Python-vs-Rust parity sweep. Writes results.json next to the parity
//! file. Exits non-zero on any failure.

use closureplan_rs::*;
use std::collections::HashSet;
use std::process::exit;

fn unit_checks() {
    let tools = vec![
        Tool::new(100, 0.1, 8.0, None, vec![0]),
        Tool::new(90, 0.1, 0.5, Some(0), vec![]),
        Tool::new(50, 0.9, 0.5, Some(0), vec![]),
        Tool::new(40, 0.9, 2.0, None, vec![]),
    ];
    assert!(metrics(&tools, &greedy_relevance(&tools, 180)).missing_prereqs >= 1);
    let sel = greedy_closure(&tools, 190);
    assert!(sel.contains(&0) && sel.contains(&2));
    assert_eq!(metrics(&tools, &sel).missing_prereqs, 0);
    assert_eq!(exact_closure(&tools, 190, DEFAULT_LAMBDA), vec![0, 1]);
    let chain = vec![
        Tool::new(50, 0.1, 6.0, None, vec![0]),
        Tool::new(50, 0.1, 0.5, Some(0), vec![1]),
        Tool::new(50, 0.1, 0.5, Some(1), vec![]),
    ];
    assert_eq!(exact_closure(&chain, 150, DEFAULT_LAMBDA), vec![0, 1, 2]);
    let m = metrics(&chain, &[0, 1]);
    assert_eq!(m.missing_prereqs, 1);
    assert_eq!(m.executable_utility, 0.0);
    let unsat = vec![
        Tool::new(10, 0.0, 9.0, None, vec![7]),
        Tool::new(10, 0.0, 1.0, None, vec![]),
    ];
    assert_eq!(exact_closure(&unsat, 100, DEFAULT_LAMBDA), vec![1]);
    println!("unit checks: OK");
}

struct Agg {
    completion: f64,
    missing: usize,
    high_risk: f64,
    share: f64,
    cost: f64,
    selected: f64,
}

fn sweep(n: u64, seed0: u64, n_facts: i32, n_goals: usize, n_bait: usize,
         budget_override: Option<i64>) -> Vec<(&'static str, Agg)> {
    let names = ["greedy_relevance", "greedy_closure", "exact_closure"];
    let mut aggs: Vec<Agg> = names.iter().map(|_| Agg {
        completion: 0.0, missing: 0, high_risk: 0.0, share: 0.0,
        cost: 0.0, selected: 0.0,
    }).collect();
    for s in 0..n {
        let mut rng = Rng::new(seed0 + s * 0x9E3779B97F4A7C15);
        let (tools, budget) = random_catalog(&mut rng, n_facts, n_goals, n_bait);
        let budget = budget_override.unwrap_or(budget);
        let sels = [
            greedy_relevance(&tools, budget),
            greedy_closure(&tools, budget),
            exact_closure(&tools, budget, DEFAULT_LAMBDA),
        ];
        for (a, sel) in aggs.iter_mut().zip(sels.iter()) {
            let m = metrics(&tools, sel);
            assert!(m.token_cost <= budget, "over budget");
            a.completion += m.completion;
            a.missing += m.missing_prereqs;
            a.high_risk += m.high_risk_count as f64;
            a.share += m.high_risk_share;
            a.cost += m.token_cost as f64;
            a.selected += m.selected_count as f64;
        }
    }
    for a in aggs.iter_mut() {
        a.completion /= n as f64;
        a.high_risk /= n as f64;
        a.share /= n as f64;
        a.cost /= n as f64;
        a.selected /= n as f64;
    }
    names.into_iter().zip(aggs).collect()
}

fn oracle_checks(n: u64) {
    for s in 0..n {
        let mut rng = Rng::new(9000 + s * 7919);
        let (tools, _) = random_catalog(&mut rng, 3, 4, 2);
        let budget = 350;
        let mut best = f64::NEG_INFINITY;
        for mask in 0..(1u64 << tools.len()) {
            let sel: Vec<usize> = (0..tools.len())
                .filter(|i| mask >> i & 1 == 1).collect();
            if sel.iter().map(|&i| tools[i].cost).sum::<i64>() <= budget
                && metrics(&tools, &sel).missing_prereqs == 0 {
                best = best.max(objective(&tools, &sel, DEFAULT_LAMBDA));
            }
        }
        let got = objective(&tools,
                            &exact_closure(&tools, budget, DEFAULT_LAMBDA),
                            DEFAULT_LAMBDA);
        assert!((got - best).abs() < 1e-9, "oracle mismatch seed {} {} {}",
                s, got, best);
    }
    println!("brute-force oracle ({} small catalogs): OK", n);
}

fn thread_identity() {
    let catalogs: Vec<(Vec<Tool>, i64)> = (0..40u64).map(|s| {
        let mut rng = Rng::new(424242 + s * 104729);
        random_catalog(&mut rng, 6, 8, 4)
    }).collect();
    let run = |cats: &[(Vec<Tool>, i64)]| -> Vec<Vec<usize>> {
        cats.iter().map(|(t, b)| exact_closure(t, *b, DEFAULT_LAMBDA)).collect()
    };
    let expected = run(&catalogs);
    let handles: Vec<_> = (0..8).map(|_| {
        let cats = catalogs.clone();
        std::thread::spawn(move || run(&cats))
    }).collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected);
    }
    println!("thread identity (8 threads x 40 catalogs): OK");
}

fn parity(path: &str) -> (usize, usize) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| { eprintln!("cannot read {}: {}", path, e); exit(2) });
    let mut lines = text.lines().peekable();
    let (mut cases, mut mismatches) = (0usize, 0usize);
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let p: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(p[0], "CASE", "bad line: {}", line);
        let n: usize = p[2].parse().unwrap();
        let budget: i64 = p[3].parse().unwrap();
        let lambda: f64 = p[4].parse().unwrap();
        let mut tools = Vec::new();
        for _ in 0..n {
            let l = lines.next().unwrap();
            let q: Vec<&str> = l.split_whitespace().collect();
            assert_eq!(q[0], "TOOL");
            let provides: i32 = q[5].parse().unwrap();
            let prereqs: Vec<i32> = if q[6] == "-" {
                Vec::new()
            } else {
                q[6].split(',').map(|x| x.parse().unwrap()).collect()
            };
            tools.push(Tool::new(q[2].parse().unwrap(), q[3].parse().unwrap(),
                                 q[4].parse().unwrap(),
                                 if provides < 0 { None } else { Some(provides) },
                                 prereqs));
        }
        for _ in 0..3 {
            let l = lines.next().unwrap();
            let q: Vec<&str> = l.split_whitespace().collect();
            assert_eq!(q[0], "EXPECT");
            let expected: Vec<usize> = if q[2] == "-" {
                Vec::new()
            } else {
                q[2].split(',').map(|x| x.parse().unwrap()).collect()
            };
            let sel = match q[1] {
                "greedy_relevance" => greedy_relevance(&tools, budget),
                "greedy_closure" => greedy_closure(&tools, budget),
                "exact_closure" => exact_closure(&tools, budget, lambda),
                other => panic!("unknown solver {}", other),
            };
            let m = metrics(&tools, &sel);
            let ok = sel == expected
                && (m.executable_utility - q[3].parse::<f64>().unwrap()).abs() < 1e-6
                && (m.completion - q[4].parse::<f64>().unwrap()).abs() < 1e-6
                && m.missing_prereqs == q[5].parse::<usize>().unwrap()
                && m.high_risk_count == q[6].parse::<usize>().unwrap()
                && m.token_cost == q[7].parse::<i64>().unwrap();
            if !ok {
                mismatches += 1;
                eprintln!("parity mismatch case {} solver {}: rust {:?} vs \
                           python {:?}", cases, q[1], sel, expected);
            }
        }
        assert_eq!(lines.next().unwrap(), "END");
        cases += 1;
    }
    println!("parity: {} cases x 3 solvers, {} mismatches", cases, mismatches);
    (cases, mismatches)
}

fn main() {
    let parity_path = std::env::args().nth(1)
        .unwrap_or_else(|| "parity_cases.txt".to_string());
    unit_checks();

    // mirror of the Python preregistered sweep (Rust RNG catalogs)
    let res = sweep(300, 24421, 6, 8, 4, None);
    for (name, a) in &res {
        println!("{:<18} completion={:.4} missing_total={} high_risk={:.3} \
                  share={:.4} cost={:.1} selected={:.2}",
                 name, a.completion, a.missing, a.high_risk, a.share,
                 a.cost, a.selected);
    }
    let (gr, gc, ex) = (&res[0].1, &res[1].1, &res[2].1);
    assert_eq!(ex.missing, 0);
    assert!(ex.completion >= gr.completion + 0.15);
    assert!(ex.high_risk <= gc.high_risk);
    assert!(ex.completion >= gc.completion - 0.02);
    println!("sweep criteria (SUPPORTED bar): OK");

    oracle_checks(300);

    // soak: larger catalogs than the Python test reaches
    // (28 tools, budget 800; 34-tool exact B&B node counts explode on
    // some seeds -- measured, see README), invariants + dominance
    let soak = sweep(200, 31337, 7, 10, 4, Some(800));
    for (name, a) in &soak {
        println!("soak {:<18} completion={:.4} missing_total={} \
                  high_risk={:.3} share={:.4}",
                 name, a.completion, a.missing, a.high_risk, a.share);
    }
    assert_eq!(soak[2].1.missing, 0);
    assert!(soak[2].1.completion >= soak[0].1.completion + 0.15);
    assert!(soak[2].1.high_risk <= soak[1].1.high_risk);
    assert!(soak[2].1.completion >= soak[1].1.completion - 0.02);
    println!("soak criteria: OK");

    thread_identity();
    let (cases, mismatches) = parity(&parity_path);
    assert_eq!(mismatches, 0);

    // property: exact objective dominates both greedy objectives'
    // feasible repairs -- exact >= greedy_closure objective always,
    // and exact selection is always closed + within budget
    let mut checked = 0usize;
    let mut seen = HashSet::new();
    for s in 0..500u64 {
        let mut rng = Rng::new(606060 + s * 31);
        let (tools, budget) = random_catalog(&mut rng, 6, 8, 4);
        let ex_sel = exact_closure(&tools, budget, DEFAULT_LAMBDA);
        let gc_sel = greedy_closure(&tools, budget);
        assert!(objective(&tools, &ex_sel, DEFAULT_LAMBDA)
                >= objective(&tools, &gc_sel, DEFAULT_LAMBDA) - 1e-9);
        assert_eq!(metrics(&tools, &ex_sel).missing_prereqs, 0);
        seen.insert(ex_sel);
        checked += 1;
    }
    println!("property sweep ({} catalogs, {} distinct optima): OK",
             checked, seen.len());

    let dir = std::path::Path::new(&parity_path).parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let json = format!(
        "{{\n  \"arxiv\": \"2612.24421\",\n  \"sweep_300\": {{\n{}\n  }},\n  \
         \"soak_200_28tools\": {{\n{}\n  }},\n  \"oracle_small_catalogs\": 300,\n  \
         \"thread_identity\": \"8 threads x 40 catalogs, identical\",\n  \
         \"parity_cases\": {},\n  \"parity_mismatches\": {},\n  \
         \"property_catalogs\": {}\n}}\n",
        res.iter().map(|(name, a)| format!(
            "    \"{}\": {{\"completion\": {:.4}, \"missing_total\": {}, \
             \"high_risk_count\": {:.3}, \"high_risk_share\": {:.4}, \
             \"token_cost\": {:.1}, \"selected_count\": {:.2}}}",
            name, a.completion, a.missing, a.high_risk, a.share, a.cost,
            a.selected)).collect::<Vec<_>>().join(",\n"),
        soak.iter().map(|(name, a)| format!(
            "    \"{}\": {{\"completion\": {:.4}, \"missing_total\": {}, \
             \"high_risk_count\": {:.3}, \"high_risk_share\": {:.4}}}",
            name, a.completion, a.missing, a.high_risk, a.share))
            .collect::<Vec<_>>().join(",\n"),
        cases, mismatches, checked);
    std::fs::write(dir.join("results.json"), json).unwrap();
    println!("verify: ALL OK");
}
