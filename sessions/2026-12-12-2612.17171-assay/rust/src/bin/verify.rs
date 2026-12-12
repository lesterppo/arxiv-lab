//! Parity verify: reads parity_cases.txt (from gen_parity.py), prints one
//! SIG line per case mirroring the Python signature format.
use assay_rs::{naive_keep, selection_metrics, sign_test_p, PairedSprt, PrefixTree};
use std::env;
use std::fs;

fn main() {
    let path = env::args().nth(1).expect("usage: verify <parity_cases.txt>");
    let text = fs::read_to_string(&path).expect("read cases");
    let mut lines = text.lines().peekable();
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let head: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(head[0], "CASE");
        let n_traj: usize = head[1].parse().unwrap();
        let depth: usize = head[2].parse().unwrap();
        let min_count: u64 = head[3].parse().unwrap();
        let mut tree = PrefixTree::new();
        for _ in 0..n_traj {
            let l = lines.next().unwrap();
            let parts: Vec<&str> = l.split_whitespace().collect();
            assert_eq!(parts[0], "T");
            let traj: Vec<u8> = parts[1].bytes().map(|b| b - b'0').collect();
            tree.add(&traj, parts[2] == "1");
        }
        let div = tree.divergence_nodes(depth, min_count);
        let div_sig = if div.is_empty() {
            "-".to_string()
        } else {
            div.iter()
                .map(|(pfx, n, s)| {
                    let bits: String = pfx.iter().map(|b| (b'0' + b) as char).collect();
                    format!("{}:{}:{}", bits, n, s)
                })
                .collect::<Vec<_>>()
                .join(";")
        };
        let l = lines.next().unwrap();
        let mut it = l.split_whitespace();
        assert_eq!(it.next().unwrap(), "PAIRS");
        let pairs: Vec<(bool, bool)> = it
            .map(|c| {
                let c: i32 = c.parse().unwrap();
                (c == 1, c == -1)
            })
            .collect();
        let mut sprt = PairedSprt::new(0.10, 0.15, 0.75);
        let (keep, used) = sprt.run(&pairs);
        let l = lines.next().unwrap();
        let p: Vec<&str> = l.split_whitespace().collect();
        let wins: u64 = p[1].parse().unwrap();
        let losses: u64 = p[2].parse().unwrap();
        let l = lines.next().unwrap();
        let p: Vec<&str> = l.split_whitespace().collect();
        let (nkeep, z) = naive_keep(
            p[1].parse().unwrap(),
            p[2].parse().unwrap(),
            p[3].parse().unwrap(),
            p[4].parse().unwrap(),
            1.645,
        );
        let l = lines.next().unwrap();
        let p: Vec<&str> = l.split_whitespace().collect();
        let kept: Vec<bool> = p[1].bytes().map(|b| b == b'1').collect();
        let ben: Vec<bool> = p[2].bytes().map(|b| b == b'1').collect();
        let met = selection_metrics(&kept, &ben);
        println!(
            "SIG {} {} {} {:.12e} {} {} {} {:.12e} {} {:.12e} {:.12e} {:.12e} {:.12e}",
            div_sig,
            keep as u8,
            used,
            sprt.llr,
            sprt.wins,
            sprt.losses,
            sprt.ties,
            sign_test_p(wins, losses),
            nkeep as u8,
            z,
            met.precision,
            met.f1,
            met.false_keep_rate
        );
    }
}
