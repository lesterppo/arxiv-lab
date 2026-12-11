//! Parity verify: reads parity_cases.txt, prints one signature line per case.
//! Format per case:
//!   CASE <m>
//!   P <p0> <p1> ...        (m p-values)
//!   EV <e0> <e1> ...       (m eigenvalues)
//!   FISHER <a> <b> <c> <d>
//! Output: SIG <m_eff:.10> <thr:.12e> <n_certified> <certified_idx_csv>
//!         <n_bh> <bh_idx_csv> <fisher:.12e>
use signalguard_rs::{bh_reject, certify, fisher_exact_greater, HypothesisLedger};
use std::io::Read;

fn main() {
    let path = std::env::args().nth(1).expect("usage: verify <parity_cases.txt>");
    let mut text = String::new();
    std::fs::File::open(&path).unwrap().read_to_string(&mut text).unwrap();
    let mut lines = text.lines().peekable();
    let mut n_cases = 0;
    while let Some(line) = lines.next() {
        if line.trim().is_empty() {
            continue;
        }
        let m: usize = line.split_whitespace().nth(1).unwrap().parse().unwrap();
        let p_line = lines.next().unwrap();
        let ps: Vec<f64> = p_line.split_whitespace().skip(1).map(|s| s.parse().unwrap()).collect();
        assert_eq!(ps.len(), m);
        let ev_line = lines.next().unwrap();
        let ev: Vec<f64> = ev_line.split_whitespace().skip(1).map(|s| s.parse().unwrap()).collect();
        assert_eq!(ev.len(), m);
        let f_line = lines.next().unwrap();
        let f: Vec<i64> = f_line.split_whitespace().skip(1).map(|s| s.parse().unwrap()).collect();
        let mut led = HypothesisLedger::new();
        for (i, &p) in ps.iter().enumerate() {
            led.record(&i.to_string(), p);
        }
        let out = certify(&led, Some(&ev), 0.05);
        let bh = bh_reject(&ps, 0.05);
        let bh_idx: Vec<String> = bh.iter().enumerate()
            .filter(|(_, &r)| r).map(|(i, _)| i.to_string()).collect();
        println!("SIG {:.10} {:.12e} {} {} {} {} {:.12e}",
                 out.m_eff, out.threshold, out.certified.len(),
                 if out.certified.is_empty() { "-".into() } else { out.certified.join(",") },
                 bh_idx.len(),
                 if bh_idx.is_empty() { "-".into() } else { bh_idx.join(",") },
                 fisher_exact_greater(f[0], f[1], f[2], f[3]));
        n_cases += 1;
    }
    eprintln!("verify: {n_cases} cases");
}
