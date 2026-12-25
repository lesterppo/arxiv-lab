//! Verify / parity binary for arXiv:2612.41406 Rust port.
//!
//! `--verify`: run self-checks mirroring the Python criteria anchors
//! and print PASS lines. No argument: read parity cases on stdin,
//! one block per case:
//!   CASE <budget>
//!   S <ordinal> <cost_cap> <reserve>      start attempt
//!   E <ordinal> <cost> <returned 0/1> <d> end attempt (no-op if refused/ended)
//!   A <ordinal> <credit>                  assess (no-op if not pending)
//!   H <z>                                 external harm
//!   END
//! and print per case: <admissions bitstring or -> <U> <N> <Z>.

use lastplace41406::{break_even, net_gain_v, selector_gain_bound, PrepaidAccount};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead};

fn verify() {
    // §2.5 worked example
    let mut acc = PrepaidAccount::new(5.0);
    let aid = acc.try_start(0.05, 2.0).unwrap();
    acc.end_attempt(aid, 0.02, false, None);
    assert!((acc.u - 4.98).abs() < 1e-12);
    let aid = acc.try_start(0.05, 2.0).unwrap();
    acc.end_attempt(aid, 0.02, true, Some(1.0));
    assert!((acc.u - 2.96).abs() < 1e-12);
    acc.assess(aid, 1.0);
    assert!((acc.u - 5.96).abs() < 1e-12);
    println!("worked_example PASS U={:.2}", acc.u);

    // tightness N = -B
    let mut acc = PrepaidAccount::new(3.0 * 2.05);
    for _ in 0..3 {
        let aid = acc.try_start(0.05, 2.0).unwrap();
        acc.end_attempt(aid, 0.05, true, Some(-2.0));
    }
    assert!((acc.n + 3.0 * 2.05).abs() < 1e-12 && acc.z.abs() < 1e-12);
    println!("tightness PASS N={:.4}", acc.n);

    // oracle bound exhaustive grid
    let outcomes = [(false, 0.0), (true, 1.0), (true, -1.0), (true, -3.0)];
    let mut cases = 0u64;
    for b in [0.0, 1.0] {
        for (qp, yp) in outcomes {
            for (q, y) in outcomes {
                for ep in [0.0, 0.02, 0.05, 0.1, 0.5] {
                    for e in [0.0, 0.02, 0.05, 0.1, 0.5] {
                        let (gain, bound) =
                            selector_gain_bound(b, (qp, yp, ep), (q, y, e));
                        assert!(gain - bound <= 1e-12);
                        cases += 1;
                    }
                }
            }
        }
    }
    println!("selector_bound PASS cases={}", cases);

    assert!((net_gain_v(0.638, 0.014, 0.0, 1.0, 0.02) - 0.604).abs() < 1e-12);
    assert!((break_even(-0.082, 0.604) - 0.082 / 0.686).abs() < 1e-12);
    println!("net_gain PASS");
    println!("ALL VERIFY PASS");
}

fn parity() {
    let stdin = io::stdin();
    let mut acc: Option<PrepaidAccount> = None;
    let mut ids: HashMap<u64, Option<u64>> = HashMap::new();
    let mut ended: HashSet<u64> = HashSet::new();
    let mut admissions = String::new();
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "CASE" => {
                acc = Some(PrepaidAccount::new(parts[1].parse().unwrap()));
                ids.clear();
                ended.clear();
                admissions.clear();
            }
            "S" => {
                let ordinal: u64 = parts[1].parse().unwrap();
                let aid = acc.as_mut().unwrap().try_start(
                    parts[2].parse().unwrap(),
                    parts[3].parse().unwrap(),
                );
                admissions.push(if aid.is_some() { '1' } else { '0' });
                ids.insert(ordinal, aid);
            }
            "E" => {
                let ordinal: u64 = parts[1].parse().unwrap();
                if let Some(Some(aid)) = ids.get(&ordinal) {
                    if !ended.contains(&ordinal) {
                        ended.insert(ordinal);
                        let returned = parts[3] == "1";
                        acc.as_mut().unwrap().end_attempt(
                            *aid,
                            parts[2].parse().unwrap(),
                            returned,
                            if returned {
                                Some(parts[4].parse().unwrap())
                            } else {
                                None
                            },
                        );
                    }
                }
            }
            "A" => {
                let ordinal: u64 = parts[1].parse().unwrap();
                if let Some(Some(aid)) = ids.get(&ordinal) {
                    let a = acc.as_mut().unwrap();
                    if a.is_pending(*aid) {
                        a.assess(*aid, parts[2].parse().unwrap());
                    }
                }
            }
            "H" => {
                acc.as_mut()
                    .unwrap()
                    .external_harm(parts[1].parse().unwrap());
            }
            "END" => {
                let a = acc.as_ref().unwrap();
                let adm = if admissions.is_empty() {
                    "-".to_string()
                } else {
                    admissions.clone()
                };
                println!("{} {:.17} {:.17} {:.17}", adm, a.u, a.n, a.z);
            }
            other => panic!("unknown op {}", other),
        }
    }
}

fn main() {
    if std::env::args().any(|a| a == "--verify") {
        verify();
    } else {
        parity();
    }
}
