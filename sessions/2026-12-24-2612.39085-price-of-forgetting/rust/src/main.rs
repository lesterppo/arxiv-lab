//! Prints the arXiv:2612.39085 exact-mechanism grid as deterministic JSON
//! (no external crates, no timestamps or elapsed times).

use arxiv39085::{default_grid, expected_distinct, leakage_bits, POLICIES};

fn main() {
    let grid = default_grid();
    let mut out = String::new();
    out.push_str("{\"paper\":\"arXiv:2612.39085\",\"rows\":[");
    for (idx, (n, k, t)) in grid.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!("{{\"N\":{},\"k\":{},\"T\":{},\"policies\":{{", n, k, t));
        for (pidx, pol) in POLICIES.iter().enumerate() {
            if pidx > 0 {
                out.push(',');
            }
            let ed = expected_distinct(pol, *n, *k, *t);
            let lb = leakage_bits(pol, *n, *k, *t);
            out.push_str(&format!(
                "\"{}\":{{\"expected_distinct\":\"{}\",\"leakage_bits\":{}}}",
                pol, ed, lb
            ));
        }
        out.push_str("}}");
    }
    out.push_str("]}");
    println!("{}", out);
}
