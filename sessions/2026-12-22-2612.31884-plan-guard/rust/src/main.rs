//! verify: rerun the 6-category simulation (own LCG, same design as
//! experiment.py) + deterministic checks; prints JSON.
//! parity: read dashboards from stdin, one per line:
//!   day xtA ntA xcA ncA xtB ntB xcB ncB sxtA sntA sxcA sncA sxtB sntB sxcB sncB
//! print "naive guard" as 0/1 per line.
use plan_guard::*;
use std::io::{BufRead, Read};

struct Lcg(u64);
impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn binom(&mut self, n: i64, p: f64) -> i64 {
        (0..n).filter(|_| self.next_f64() < p).count() as i64
    }
}

const CATS: [(&str, f64, f64, f64, f64); 6] = [
    ("real", 0.015, 0.5, 0.5, 0.5),
    ("real_segmented", 0.015, 0.5, 0.5, 0.5),
    ("null_peek", 0.0, 0.5, 0.5, 0.5),
    ("srm_trap", 0.0, 0.7, 0.3, 0.62),
    ("secondary_trap", 0.0, 0.5, 0.5, 0.5),
    ("simpson_trap", -0.01, 0.75, 0.25, 0.5),
];

fn verify() {
    let plan = LockedPlan::default();
    let c = obf_constant(plan.alpha, plan.planned_days);
    assert!(c > 2.0 && c < 2.2, "obf c={c}");
    // deterministic checks mirroring the Python CPU test
    let simpson = Dashboard {
        day: 14,
        primary: [(1050, 7000, 400, 2500), (75, 2500, 300, 7000)],
        secondary: [(0, 0, 0, 0); 2],
        has_secondary: false,
    };
    assert!(!guard_decision(&plan, &simpson, c).0);
    assert!(naive_decision(&plan, &simpson));

    let mut rng = Lcg(20261222);
    let n_exp = 400;
    println!("{{\"obf_constant\": {c:.6}, \"categories\": {{");
    let mut false_g = 0.0;
    let mut false_n = 0.0;
    let mut true_g = 0.0;
    let mut true_n = 0.0;
    for (ci, (name, effect, share_t, share_c, alloc)) in CATS.iter().enumerate() {
        let (mut ship_n, mut ship_g) = (0, 0);
        for _ in 0..n_exp {
            let mut prim = [(0i64, 0i64, 0i64, 0i64); 2];
            let mut sec = [(0i64, 0i64, 0i64, 0i64); 2];
            let (mut done_n, mut done_g) = (false, false);
            for day in 1..=14u32 {
                let n_t_day = rng.binom(1000, *alloc);
                let n_c_day = 1000 - n_t_day;
                let nt_a = rng.binom(n_t_day, *share_t);
                let nc_a = rng.binom(n_c_day, *share_c);
                let ns = [(nt_a, nc_a), (n_t_day - nt_a, n_c_day - nc_a)];
                for (s, base) in [0.16f64, 0.04].iter().enumerate() {
                    let (n_t, n_c) = ns[s];
                    prim[s].0 += rng.binom(n_t, (base + effect).clamp(0.001, 0.999));
                    prim[s].1 += n_t;
                    prim[s].2 += rng.binom(n_c, *base);
                    prim[s].3 += n_c;
                    sec[s].0 += rng.binom(n_t, 0.20);
                    sec[s].1 += n_t;
                    sec[s].2 += rng.binom(n_c, 0.20);
                    sec[s].3 += n_c;
                }
                let dash = Dashboard { day, primary: prim, secondary: sec, has_secondary: true };
                if !done_n && naive_decision(&plan, &dash) {
                    done_n = true;
                    ship_n += 1;
                }
                if !done_g && guard_decision(&plan, &dash, c).0 {
                    done_g = true;
                    ship_g += 1;
                }
                if done_n && done_g {
                    break;
                }
            }
        }
        let (rn, rg) = (ship_n as f64 / n_exp as f64, ship_g as f64 / n_exp as f64);
        if ci < 2 {
            true_n += rn / 2.0;
            true_g += rg / 2.0;
        } else {
            false_n += rn / 4.0;
            false_g += rg / 4.0;
        }
        let comma = if ci < 5 { "," } else { "" };
        println!("  \"{name}\": {{\"naive\": {rn:.3}, \"guard\": {rg:.3}}}{comma}");
    }
    println!("}}, \"false_ship\": {{\"naive\": {false_n:.4}, \"guard\": {false_g:.4}}}, \"true_ship\": {{\"naive\": {true_n:.4}, \"guard\": {true_g:.4}}}}}");
}

fn parity() {
    let plan = LockedPlan::default();
    let c = obf_constant(plan.alpha, plan.planned_days);
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let v: Vec<i64> = line.split_whitespace().map(|s| s.parse().unwrap()).collect();
        if v.len() != 17 {
            continue;
        }
        let dash = Dashboard {
            day: v[0] as u32,
            primary: [(v[1], v[2], v[3], v[4]), (v[5], v[6], v[7], v[8])],
            secondary: [(v[9], v[10], v[11], v[12]), (v[13], v[14], v[15], v[16])],
            has_secondary: true,
        };
        println!(
            "{} {}",
            naive_decision(&plan, &dash) as u8,
            guard_decision(&plan, &dash, c).0 as u8
        );
    }
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "verify".into());
    match arg.as_str() {
        "verify" => verify(),
        "parity" => parity(),
        _ => {
            let mut s = String::new();
            let _ = std::io::stdin().read_to_string(&mut s);
            eprintln!("usage: plan-guard [verify|parity]");
            std::process::exit(2);
        }
    }
}
