//! DP-Bits verify / parity / soak binary (arXiv:2612.05556).
//!
//! Modes:
//!   dpbits [verify]      mirror the Python experiments with assertions
//!   dpbits parity <file> check against the Python-generated fixture
//!                        (parity_cases.txt: CASE/DRAW/ENUM lines)
//!   dpbits soak [n]      enumeration at larger scale (default 20000
//!                        sessions x 4 goals, all four rules)

use dpbits_rs::*;
use std::process::exit;

const SEED: u64 = 20261206;

fn verify() {
    let sweep = lemma_sweep(20000, SEED);
    println!(
        "lemma sweep cases={} max_excess={:.3e} tightness_err={:.3e} charge_excess={:.3e}",
        sweep.cases, sweep.max_excess, sweep.max_tightness_err, sweep.max_charge_excess
    );
    assert!(sweep.max_excess <= 1e-12);
    assert!(sweep.max_tightness_err <= 1e-12);
    assert!(sweep.max_charge_excess <= 0.0);

    for rule in Rule::ALL {
        let e = enumerate_sessions(2000, SEED, rule, 4);
        println!(
            "enumeration {} pairs={} violations={} inf_violations={} max_ratio={} max_ratio_pos_budget={}",
            rule.name(),
            e.pairs,
            e.violations,
            e.inf_violations,
            e.max_ratio,
            e.max_ratio_pos_budget
        );
        if rule == Rule::DpBits {
            assert_eq!(e.pairs, 8000);
            assert_eq!(e.violations, 0);
            assert!(e.max_ratio <= 1.0 + 1e-9 && e.max_ratio > 0.99);
        } else {
            assert!(e.violations > 0, "ablation {} must break the bound", rule.name());
        }
    }

    let rows = tradeoff_table(&[0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]);
    for row in &rows {
        println!(
            "B={:>2} utility={:.6} attacker={:.6} muted={:.6} ratio={:.4} bound={:.0}",
            row.budget_bits, row.utility, row.attacker, row.muted_attacker,
            row.attacker_ratio, row.bound_2_pow_b
        );
        assert!(row.attacker <= (row.bound_2_pow_b * row.muted_attacker).min(1.0) + 1e-12);
    }
    assert!(rows.windows(2).all(|w| w[1].utility >= w[0].utility));
    assert!(rows.windows(2).all(|w| w[1].attacker >= w[0].attacker));
    assert!(rows[0].utility < 0.001 && rows[6].utility == 1.0);
    assert!(rows.iter().filter(|r| r.budget_bits <= 4.0).all(|r| r.attacker < 0.25));
    println!("VERIFY PASS");
}

fn parity(path: &str) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(2);
    });
    let tol = 1e-9;
    let (mut cases, mut mismatches) = (0usize, 0usize);
    let (mut draws_checked, mut enum_checked) = (0usize, 0usize);
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        match f[0] {
            "CASE" => {
                // CASE n l muted r[n] p[n] lambda q[n] charge[n]
                let n: usize = f[1].parse().unwrap();
                let l: f64 = f[2].parse().unwrap();
                let muted = f[3] == "1";
                let nums: Vec<f64> = f[4..].iter().map(|x| x.parse().unwrap()).collect();
                assert_eq!(nums.len(), 4 * n + 1);
                let (r, rest) = nums.split_at(n);
                let (p, rest) = rest.split_at(n);
                let (lam, rest) = rest.split_at(1);
                let (q, charges) = rest.split_at(n);
                let p_opt = if muted { None } else { Some(p) };
                let lam_rs = lambda_weight(r, p_opt, l);
                let q_rs = draw_distribution(r, p_opt, l);
                cases += 1;
                if (lam_rs - lam[0]).abs() > tol {
                    mismatches += 1;
                }
                for a in 0..n {
                    if (q_rs[a] - q[a]).abs() > tol {
                        mismatches += 1;
                    }
                    if (charge_bits(r, a, l) - charges[a]).abs() > tol {
                        mismatches += 1;
                    }
                }
            }
            "DRAW" => {
                // DRAW seed n q[n] draw...
                let seed: u64 = f[1].parse().unwrap();
                let n: usize = f[2].parse().unwrap();
                let q: Vec<f64> = f[3..3 + n].iter().map(|x| x.parse().unwrap()).collect();
                let expected: Vec<usize> =
                    f[3 + n..].iter().map(|x| x.parse().unwrap()).collect();
                let mut rng = SplitMix64::new(seed);
                for &want in &expected {
                    draws_checked += 1;
                    if draw_answer(&q, &mut rng) != want {
                        mismatches += 1;
                    }
                }
            }
            "ENUM" => {
                // ENUM rule seed sessions goals pairs violations max_ratio max_ratio_pos
                let rule = Rule::from_name(f[1]).unwrap();
                let seed: u64 = f[2].parse().unwrap();
                let sessions: usize = f[3].parse().unwrap();
                let goals: usize = f[4].parse().unwrap();
                let pairs: usize = f[5].parse().unwrap();
                let violations: usize = f[6].parse().unwrap();
                let max_ratio: f64 = f[7].parse().unwrap();
                let max_ratio_pos: f64 = f[8].parse().unwrap();
                let e = enumerate_sessions(sessions, seed, rule, goals);
                enum_checked += 1;
                let ratio_ok = |a: f64, b: f64| {
                    (a.is_infinite() && b.is_infinite()) || (a - b).abs() <= tol
                };
                if e.pairs != pairs
                    || e.violations != violations
                    || !ratio_ok(e.max_ratio, max_ratio)
                    || !ratio_ok(e.max_ratio_pos_budget, max_ratio_pos)
                {
                    mismatches += 1;
                    eprintln!(
                        "ENUM mismatch {}: rust pairs={} violations={} max_ratio={} vs fixture pairs={} violations={} max_ratio={}",
                        rule.name(), e.pairs, e.violations, e.max_ratio,
                        pairs, violations, max_ratio
                    );
                }
            }
            other => {
                eprintln!("unknown fixture line kind {other}");
                exit(2);
            }
        }
    }
    println!(
        "parity cases={cases} draws={draws_checked} enum_rules={enum_checked} mismatches={mismatches} tol={tol}"
    );
    assert_eq!(mismatches, 0, "parity mismatches");
    println!("PARITY PASS");
}

fn soak(n: usize) {
    for rule in Rule::ALL {
        let e = enumerate_sessions(n, SEED, rule, 4);
        println!(
            "soak {} sessions={} pairs={} violations={} inf_violations={} max_ratio={} max_ratio_pos_budget={}",
            rule.name(),
            e.sessions,
            e.pairs,
            e.violations,
            e.inf_violations,
            e.max_ratio,
            e.max_ratio_pos_budget
        );
        if rule == Rule::DpBits {
            assert_eq!(e.violations, 0);
            assert!(e.max_ratio <= 1.0 + 1e-9);
        } else {
            assert!(e.violations > 0);
        }
    }
    let sweep = lemma_sweep(200_000, SEED);
    println!(
        "soak lemma cases={} max_excess={:.3e} tightness_err={:.3e}",
        sweep.cases, sweep.max_excess, sweep.max_tightness_err
    );
    assert!(sweep.max_excess <= 1e-12 && sweep.max_tightness_err <= 1e-12);
    println!("SOAK PASS");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        None | Some("verify") => verify(),
        Some("parity") => parity(args.get(2).map(|s| s.as_str()).unwrap_or("parity_cases.txt")),
        Some("soak") => soak(args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20000)),
        Some(other) => {
            eprintln!("unknown mode {other}; use verify|parity <file>|soak [n]");
            exit(2);
        }
    }
}
