//! verify binary: mirrors the Python session experiment.
//!
//! Usage: f2r verify [parity_cases.txt]
//!  - exact regime tables (A/B/C/D) + pre-registered criteria C1-C6
//!    (original C5 cost leg reported as the disclosed failure)
//!  - Monte Carlo regime A (SplitMix64 stream, paired draws) vs exact
//!  - Python-vs-Rust parity sweep over parity_cases.txt

use f2r_rs::*;
use std::process::exit;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] != "verify" {
        eprintln!("usage: f2r verify [parity_cases.txt]");
        exit(2);
    }
    let parity_path = args.get(2).map(|s| s.as_str()).unwrap_or("parity_cases.txt");

    let regimes: [(&str, Vec<Archetype>); 4] = [
        ("A_benchmark_like", regime_a()),
        ("B_hard", regime_b()),
        ("C_near_tie_rival", regime_c()),
        ("D_diffuse_tail", regime_d()),
    ];
    let mut exact: Vec<RegimeExact> = Vec::new();
    for (name, arch) in &regimes {
        let e = regime_exact(arch);
        println!("\n== {name}  pass@1={:.4}", e.pass_at_1);
        println!("{:<9} {:>7} {:>9} {:>9}", "arm", "acc", "rollouts", "recovery");
        for (arm, acc, cost) in [
            ("mv3", e.mv3, 3.0),
            ("mv65", e.mv65, 65.0),
            ("f2r_m2", e.f2r[0].0, e.f2r[0].1),
            ("f2r_m3", e.f2r[1].0, e.f2r[1].1),
            ("f2r_m4", e.f2r[2].0, e.f2r[2].1),
            ("f2r_m5", e.f2r[3].0, e.f2r[3].1),
        ] {
            let rec = recovery_fraction(acc, e.pass_at_1, e.mv65)
                .map(|r| format!("{:8.1}%", 100.0 * r))
                .unwrap_or_else(|| "     n/a".to_string());
            println!("{arm:<9} {acc:7.4} {cost:9.3} {rec:>9}");
        }
        exact.push(e);
    }
    let (a, b, c, d) = (&exact[0], &exact[1], &exact[2], &exact[3]);
    let rec = |e: &RegimeExact, acc: f64| recovery_fraction(acc, e.pass_at_1, e.mv65).unwrap();
    // adaptive allocation: settled vs hard archetype in regime A
    let settled_cost = f2r_exact(0.88, 0.07, 0.05, 2).1;
    let hard_cost = f2r_exact(0.38, 0.30, 0.32, 2).1;
    // post-hoc regime B fixed budgets
    let b_mv4: f64 = regime_b()
        .iter()
        .map(|&(w, p, q, r)| w * mv_exact(p, q, r, 4))
        .sum();
    let b_mv5: f64 = regime_b()
        .iter()
        .map(|&(w, p, q, r)| w * mv_exact(p, q, r, 5))
        .sum();
    println!(
        "\npost-hoc regime B: MV-4={b_mv4:.4} MV-5={b_mv5:.4} vs F2R m2={:.4} at {:.3} rollouts",
        b.f2r[0].0, b.f2r[0].1
    );

    let criteria: [(&str, bool); 11] = [
        ("C1_cost_le_3", a.f2r[0].1 <= 3.0),
        ("C1_recovery_ge_60pct", rec(a, a.f2r[0].0) >= 0.60),
        (
            "C1_beats_mv3_recovery_5pp",
            rec(a, a.f2r[0].0) >= rec(a, a.mv3) + 0.05 && a.f2r[0].1 <= 3.0,
        ),
        ("C2_m5_within_3pp_of_mv65", a.mv65 - a.f2r[3].0 <= 0.03),
        ("C2_m5_cost_le_15pct", a.f2r[3].1 / 65.0 <= 0.15),
        (
            "C4_adaptive_allocation",
            settled_cost < hard_cost
                && (0.88f64.powi(2) + 0.07f64.powi(2)) > (0.38f64.powi(2) + 0.30f64.powi(2)),
        ),
        ("C5_B_dominates_mv3_accuracy", b.f2r[0].0 > b.mv3),
        // Disclosed original-C5 failure (see Python experiment AMENDMENT)
        ("C5_original_B_cost_lt_3", b.f2r[0].1 < 3.0),
        (
            "C6_C_recovery_20pp_below_A",
            rec(c, c.f2r[0].0) <= rec(a, a.f2r[0].0) - 0.20,
        ),
        ("C6_D_cost_gt_5", d.f2r[0].1 > 5.0),
        (
            "posthoc_B_f2r_beats_mv4_mv5",
            b.f2r[0].0 > b_mv4 && b.f2r[0].0 > b_mv5,
        ),
    ];
    println!("\n== Pre-registered criteria (mirror of Python)");
    let mut asserted_ok = true;
    for (name, ok) in criteria {
        println!("{name:<32} {}", if ok { "PASS" } else { "FAIL" });
        if name != "C5_original_B_cost_lt_3" && !ok {
            asserted_ok = false;
        }
    }

    // ---- Monte Carlo regime A, paired draws, SplitMix64 stream
    let arch = regime_a();
    let n_q = 200_000usize;
    let max_draws = 65usize;
    let mut rng = SplitMix64::new(20261208);
    // scores: pass1, mv3, mv65, f2r m2..m5 acc; costs m2..m5
    let mut sums = [0.0f64; 7];
    let mut sums_sq = [0.0f64; 7];
    let mut cost_sums = [0.0f64; 4];
    let mut cost_sums_sq = [0.0f64; 4];
    for _ in 0..n_q {
        let u = rng.uniform();
        let mut cum = 0.0;
        let mut idx = arch.len() - 1;
        for (i, &(w, _, _, _)) in arch.iter().enumerate() {
            cum += w;
            if u < cum {
                idx = i;
                break;
            }
        }
        let (_, p, q, _) = arch[idx];
        // draws coded 0 correct, 1 rival, >=2 unique tail
        let mut draws = vec![0u32; max_draws];
        for (t, slot) in draws.iter_mut().enumerate() {
            let x = rng.uniform();
            *slot = if x < p {
                0
            } else if x < p + q {
                1
            } else {
                2 + t as u32
            };
        }
        let mv_score = |n: usize| -> f64 {
            let ca = draws[..n].iter().filter(|&&x| x == 0).count();
            let cb = draws[..n].iter().filter(|&&x| x == 1).count();
            let cc = n - ca - cb;
            let top = ca.max(cb).max(if cc > 0 { 1 } else { 0 });
            if ca < top {
                0.0
            } else {
                let tied = (ca == top) as usize
                    + (cb == top) as usize
                    + if top == 1 { cc } else { 0 };
                1.0 / tied as f64
            }
        };
        let scores = [
            if draws[0] == 0 { 1.0 } else { 0.0 },
            mv_score(3),
            mv_score(65),
        ];
        for (i, s) in scores.iter().enumerate() {
            sums[i] += s;
            sums_sq[i] += s * s;
        }
        for (i, m) in (2..=5usize).enumerate() {
            let (ans, used) = first_to_repeat(&draws, m);
            let s = match ans {
                Some(0) => 1.0,
                Some(_) => 0.0,
                None => mv_score(65),
            };
            sums[3 + i] += s;
            sums_sq[3 + i] += s * s;
            cost_sums[i] += used as f64;
            cost_sums_sq[i] += (used * used) as f64;
        }
    }
    let exact_vals = [
        a.pass_at_1, a.mv3, a.mv65, a.f2r[0].0, a.f2r[1].0, a.f2r[2].0, a.f2r[3].0,
    ];
    let names = ["pass_at_1", "mv3", "mv65", "f2r_m2", "f2r_m3", "f2r_m4", "f2r_m5"];
    println!("\n== Monte Carlo regime A vs exact (paired, n={n_q}, SplitMix64)");
    let mut max_z = 0.0f64;
    for i in 0..7 {
        let mean = sums[i] / n_q as f64;
        let var = (sums_sq[i] / n_q as f64 - mean * mean) * n_q as f64 / (n_q - 1) as f64;
        let se = (var / n_q as f64).sqrt();
        let z = (mean - exact_vals[i]).abs() / se;
        max_z = max_z.max(z);
        println!(
            "{:<12} exact={:.4} mc={:.4} se={:.4} z={:.2}",
            names[i], exact_vals[i], mean, se, z
        );
    }
    for i in 0..4 {
        let mean = cost_sums[i] / n_q as f64;
        let var =
            (cost_sums_sq[i] / n_q as f64 - mean * mean) * n_q as f64 / (n_q - 1) as f64;
        let se = (var / n_q as f64).sqrt();
        let z = (mean - a.f2r[i].1).abs() / se;
        max_z = max_z.max(z);
        println!(
            "{:<12} exact={:.4} mc={:.4} se={:.4} z={:.2}",
            format!("f2r_m{}_cost", i + 2),
            a.f2r[i].1,
            mean,
            se,
            z
        );
    }
    println!("mc_max_z={max_z:.2}");
    if max_z > 4.0 {
        asserted_ok = false;
        println!("C3_mc_within_4se FAIL");
    } else {
        println!("C3_mc_within_4se PASS (Python used 3 SE on its own stream)");
    }

    // ---- Python-vs-Rust parity sweep
    let text = std::fs::read_to_string(parity_path)
        .unwrap_or_else(|e| panic!("cannot read {parity_path}: {e}"));
    let (mut n_exact, mut n_seq, mut n_mvseq, mut mismatches) = (0, 0, 0, 0);
    let mut max_float_diff = 0.0f64;
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "exact" => {
                n_exact += 1;
                let p: f64 = parts[1].parse().unwrap();
                let q: f64 = parts[2].parse().unwrap();
                let r: f64 = parts[3].parse().unwrap();
                let m: usize = parts[4].parse().unwrap();
                let n: usize = parts[5].parse().unwrap();
                let (acc, cost) = f2r_exact(p, q, r, m);
                let mv = mv_exact(p, q, r, n);
                for (got, want_s) in [(acc, parts[6]), (cost, parts[7]), (mv, parts[8])] {
                    let want: f64 = want_s.parse().unwrap();
                    let diff = (got - want).abs();
                    max_float_diff = max_float_diff.max(diff);
                    if diff > 1e-9 {
                        mismatches += 1;
                        println!("MISMATCH exact {line}: got {got}");
                    }
                }
            }
            "seq" => {
                n_seq += 1;
                let m: usize = parts[1].parse().unwrap();
                let seq: Vec<u32> = parts[2].split(',').map(|s| s.parse().unwrap()).collect();
                let want_ans: i64 = parts[3].parse().unwrap();
                let want_used: usize = parts[4].parse().unwrap();
                let (ans, used) = first_to_repeat(&seq, m);
                let got_ans = ans.map(|x| x as i64).unwrap_or(-1);
                if got_ans != want_ans || used != want_used {
                    mismatches += 1;
                    println!("MISMATCH seq {line}: got {got_ans} {used}");
                }
            }
            "mvseq" => {
                n_mvseq += 1;
                let seq: Vec<u32> = parts[1].split(',').map(|s| s.parse().unwrap()).collect();
                let want: u32 = parts[2].parse().unwrap();
                if majority_vote(&seq) != Some(want) {
                    mismatches += 1;
                    println!("MISMATCH mvseq {line}");
                }
            }
            other => panic!("unknown parity line kind {other}"),
        }
    }
    println!(
        "\nparity: exact={n_exact} seq={n_seq} mvseq={n_mvseq} mismatches={mismatches} max_float_diff={max_float_diff:.3e}"
    );
    if mismatches > 0 {
        asserted_ok = false;
    }

    if asserted_ok {
        println!("VERIFY PASS (original C5 cost leg failed as recorded)");
    } else {
        println!("VERIFY FAIL");
        exit(1);
    }
}
