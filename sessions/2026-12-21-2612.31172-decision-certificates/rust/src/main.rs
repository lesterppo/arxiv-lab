//! verify binary: mirrors the Python experiment's assertions, plus
//! a parity dump mode and a soak beyond the Python scale.
//! Usage: decision-certificate [verify|parity|soak]
use decision_certificate::*;

fn brute_optimistic(groups: &[Group], k: usize, budget: usize) -> (i64, i64) {
    let cells: Vec<(usize, usize)> = groups
        .iter()
        .enumerate()
        .flat_map(|(gi, g)| (0..g.lows.len()).map(move |i| (gi, i)))
        .collect();
    let mut best_lo = -INF;
    let mut best_hi = INF;
    for mask in 0u32..(1 << cells.len()) {
        if mask.count_ones() as usize > budget {
            continue;
        }
        for direction in 0..2 {
            let mut g = groups.to_vec();
            for (idx, &(gi, i)) in cells.iter().enumerate() {
                if mask >> idx & 1 == 1 {
                    if direction == 0 {
                        g[gi].lows[i] = g[gi].highs[i];
                    } else {
                        g[gi].highs[i] = g[gi].lows[i];
                    }
                }
            }
            let (lo, hi) = total_bounds(&g, k);
            if direction == 0 {
                best_lo = best_lo.max(lo);
            } else {
                best_hi = best_hi.min(hi);
            }
        }
    }
    (best_lo, best_hi)
}

fn verify() {
    // Paper's worked example.
    let groups: Vec<Group> = (0..3)
        .map(|_| Group {
            s: 5,
            lows: vec![3, 0],
            highs: vec![3, 5],
        })
        .collect();
    assert_eq!(total_bounds(&groups, 2), (0, 9));
    assert_eq!(optimistic_bounds(&groups, 2, 1), (3, 6));
    assert!(!reachable(&groups, 2, 5, 1));
    assert!(reachable(&groups, 2, 5, 2));

    // DP vs brute force, same seed/scale as Python.
    let mut rng = Lcg::new(20261221);
    let mut mismatches = 0;
    let mut trials = 0;
    for _ in 0..2000 {
        let scn = gen_scenario(&mut rng);
        let groups = &scn.groups[..3.min(scn.groups.len())];
        for budget in 0..5 {
            trials += 1;
            if optimistic_bounds(groups, scn.k, budget)
                != brute_optimistic(groups, scn.k, budget)
            {
                mismatches += 1;
            }
        }
    }
    assert_eq!(mismatches, 0);

    // Greedy vs greedy+stopping, same seed/scale as Python main run.
    let mut rng = Lcg::new(4242424242);
    let n = 6000;
    let (mut preserved, mut req_g, mut req_s) = (0usize, 0usize, 0usize);
    let (mut settled, mut errors) = (0usize, 0usize);
    for _ in 0..n {
        let scn = gen_scenario(&mut rng);
        let (v_g, r_g) = run_greedy(&scn, 4, false);
        let (v_s, r_s) = run_greedy(&scn, 4, true);
        if v_g == v_s {
            preserved += 1;
        }
        req_g += r_g;
        req_s += r_s;
        if v_g != "abstain" {
            settled += 1;
            let truth = if scn.true_matches >= scn.tau {
                "met"
            } else {
                "below"
            };
            if v_g != truth {
                errors += 1;
            }
        }
    }
    assert_eq!(preserved, n);
    assert_eq!(errors, 0);
    println!(
        "{{\"dp_brute_trials\":{},\"dp_brute_mismatches\":{},\"scenarios\":{},\"verdict_preserved\":{},\"requests_greedy\":{},\"requests_stopping\":{},\"settled\":{},\"verdict_errors\":{}}}",
        trials, mismatches, n, preserved, req_g, req_s, settled, errors
    );
}

fn parity() {
    // Per-scenario dump for Python-vs-Rust comparison (seed 777000,
    // 2000 scenarios, budget 4): verdicts, requests, bounds.
    let mut rng = Lcg::new(777000);
    for _ in 0..2000 {
        let scn = gen_scenario(&mut rng);
        let (lo, hi) = total_bounds(&scn.groups, scn.k);
        let (olo, ohi) = optimistic_bounds(&scn.groups, scn.k, 4);
        let (v_g, r_g) = run_greedy(&scn, 4, false);
        let (v_s, r_s) = run_greedy(&scn, 4, true);
        println!(
            "{} {} {} {} {} {} {} {} {}",
            lo, hi, olo, ohi, scn.tau, scn.true_matches, v_g, r_g, v_s
        );
        // second line carries r_s to keep columns simple for diff
        println!("{}", r_s);
    }
}

fn soak() {
    let mut rng = Lcg::new(20261222);
    let n = 50_000;
    let (mut preserved, mut req_g, mut req_s, mut errors) = (0usize, 0usize, 0usize, 0usize);
    for _ in 0..n {
        let scn = gen_scenario(&mut rng);
        let (v_g, r_g) = run_greedy(&scn, 4, false);
        let (v_s, r_s) = run_greedy(&scn, 4, true);
        if v_g == v_s {
            preserved += 1;
        }
        req_g += r_g;
        req_s += r_s;
        if v_g != "abstain" {
            let truth = if scn.true_matches >= scn.tau {
                "met"
            } else {
                "below"
            };
            if v_g != truth {
                errors += 1;
            }
        }
    }
    assert_eq!(preserved, n);
    assert_eq!(errors, 0);
    println!(
        "{{\"soak_scenarios\":{},\"preserved\":{},\"requests_greedy\":{},\"requests_stopping\":{},\"verdict_errors\":{}}}",
        n, preserved, req_g, req_s, errors
    );
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("parity") => parity(),
        Some("soak") => soak(),
        _ => verify(),
    }
}
