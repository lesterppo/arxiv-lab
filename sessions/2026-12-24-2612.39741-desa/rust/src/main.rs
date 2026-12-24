//! Parity driver: reads cases on stdin, one per line:
//!   beta;e1,e2,...;phi1,phi2,...
//! writes one line per case: shares comma-separated with 17 sig digits,
//! then ";clamped_count;iterations". Blank lines ignored.
use desa39741::allocate;
use std::io::{self, BufRead};

fn parse_list(s: &str) -> Vec<f64> {
    if s.trim().is_empty() {
        return Vec::new();
    }
    s.split(',').map(|x| x.trim().parse::<f64>().expect("float")).collect()
}

fn main() {
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line.expect("stdin line");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(';').collect();
        assert_eq!(parts.len(), 3, "case format beta;e...;phi...");
        let beta: f64 = parts[0].trim().parse().expect("beta");
        let e = parse_list(parts[1]);
        let phi = parse_list(parts[2]);
        let a = allocate(&e, beta, &phi).expect("allocate");
        let shares: Vec<String> = a.shares.iter().map(|x| format!("{:.17e}", x)).collect();
        println!("{};{};{}", shares.join(","), a.clamped.len(), a.iterations);
    }
}
